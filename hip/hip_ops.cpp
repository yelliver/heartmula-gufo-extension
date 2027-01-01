#include "hip/hip_ops.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "hip/kernels.hpp"

namespace gufo::models::heartmula::hip {
namespace {

void Require(hipError_t status, const char* operation) {
  if (status != hipSuccess)
    throw std::runtime_error("HeartMuLa " + std::string(operation) + ": " +
                             hipGetErrorString(status));
}

void RequireBlas(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("HeartMuLa " + std::string(operation) +
                             ": hipBLAS status " +
                             std::to_string(static_cast<int>(status)));
}

void RequireLt(hipblasStatus_t status, const char* operation) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("HeartMuLa " + std::string(operation) +
                             ": hipBLASLt status " +
                             std::to_string(static_cast<int>(status)));
}

int Int(std::size_t value) { return static_cast<int>(value); }

/// Column-major FP32 `C = W^T X + beta * C` through a fixed hipBLASLt plan
/// per shape, the trick YuE2's VAE uses on gfx1151: hipBLAS's FP32 GEMM runs
/// these shapes near 3 TFLOP/s, while one of hipBLASLt's heuristic candidates
/// runs the same math a few times faster. No online tuning and no workspace;
/// a shape hipBLASLt has no plan for falls back to hipBLAS.
class Fp32Gemm {
 public:
  Fp32Gemm() {
    RequireLt(hipblasLtCreate(&handle_), "hipblasLtCreate");
    RequireLt(hipblasLtMatmulDescCreate(&operation_, HIPBLAS_COMPUTE_32F,
                                        HIP_R_32F),
              "hipblasLtMatmulDescCreate");
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    RequireLt(hipblasLtMatmulDescSetAttribute(
                  operation_, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
                  sizeof(transpose)),
              "hipblasLtMatmulDescSetAttribute");
  }
  ~Fp32Gemm() {
    plans_.clear();
    if (operation_ != nullptr)
      (void)hipblasLtMatmulDescDestroy(operation_);
    if (handle_ != nullptr)
      (void)hipblasLtDestroy(handle_);
  }
  Fp32Gemm(const Fp32Gemm&) = delete;
  Fp32Gemm& operator=(const Fp32Gemm&) = delete;

  /// `W` is outputs by inputs, `X` rows by inputs, `Y` rows by outputs, all
  /// row-major, which is the column-major product `Y^T = W^T X^T`. Returns
  /// false without launching when hipBLASLt has no plan for the shape.
  bool Run(int outputs, int rows, int inputs, const float* w, const float* x,
           float beta, float* y, hipStream_t stream) {
    if (outputs <= 0 || rows <= 0 || inputs <= 0)
      return false;
    const Plan& plan = Resolve(outputs, rows, inputs);
    if (!plan.usable)
      return false;
    const float alpha = 1.0F;
    RequireLt(hipblasLtMatmul(handle_, operation_, &alpha, w, plan.w, x,
                              plan.x, &beta, y, plan.y, y, plan.y,
                              &plan.algorithm, nullptr, 0, stream),
              "hipblasLtMatmul");
    return true;
  }

 private:
  struct Plan {
    hipblasLtMatrixLayout_t w{}, x{}, y{};
    hipblasLtMatmulAlgo_t algorithm{};
    bool usable{false};
    ~Plan() {
      for (auto layout : {y, x, w})
        if (layout != nullptr)
          (void)hipblasLtMatrixLayoutDestroy(layout);
    }
  };

  const Plan& Resolve(int outputs, int rows, int inputs) {
    const auto key = std::make_tuple(outputs, rows, inputs);
    if (const auto found = plans_.find(key); found != plans_.end())
      return *found->second;
    // Prompts differ in length; a long-lived server must not keep the plans
    // of all of them.
    constexpr std::size_t kMaxPlans = 512;
    if (plans_.size() >= kMaxPlans)
      plans_.clear();
    auto plan = std::make_unique<Plan>();
    // Stored column-major: W inputs by outputs (transposed), X inputs by
    // rows, Y outputs by rows. The leading dimensions follow the shapes.
    RequireLt(hipblasLtMatrixLayoutCreate(&plan->w, HIP_R_32F, inputs, outputs,
                                          inputs),
              "hipblasLtMatrixLayoutCreate");
    RequireLt(hipblasLtMatrixLayoutCreate(&plan->x, HIP_R_32F, inputs, rows,
                                          inputs),
              "hipblasLtMatrixLayoutCreate");
    RequireLt(hipblasLtMatrixLayoutCreate(&plan->y, HIP_R_32F, outputs, rows,
                                          outputs),
              "hipblasLtMatrixLayoutCreate");
    hipblasLtMatmulPreference_t preference{};
    RequireLt(hipblasLtMatmulPreferenceCreate(&preference),
              "hipblasLtMatmulPreferenceCreate");
    const std::size_t workspace = 0;
    RequireLt(hipblasLtMatmulPreferenceSetAttribute(
                  preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                  &workspace, sizeof(workspace)),
              "hipblasLtMatmulPreferenceSetAttribute");
    std::array<hipblasLtMatmulHeuristicResult_t, 32> candidates{};
    int count = 0;
    const auto status = hipblasLtMatmulAlgoGetHeuristic(
        handle_, operation_, plan->w, plan->x, plan->y, plan->y, preference,
        static_cast<int>(candidates.size()), candidates.data(), &count);
    (void)hipblasLtMatmulPreferenceDestroy(preference);
    // YuE2 measured its 29th candidate (a 112x64 macro tile) the fastest of
    // the returned plans on gfx1151 for FP32 shapes of this kind. The order
    // belongs to one hipBLASLt release: measure again after an update.
    constexpr int kRank = 29;
    if (status == HIPBLAS_STATUS_SUCCESS && count > kRank) {
      const auto& selected = candidates[kRank];
      plan->usable = selected.state == HIPBLAS_STATUS_SUCCESS &&
                     selected.workspaceSize == 0;
      plan->algorithm = selected.algo;
    }
    auto& result = *plan;
    plans_.emplace(key, std::move(plan));
    return result;
  }

  hipblasLtHandle_t handle_{nullptr};
  hipblasLtMatmulDesc_t operation_{nullptr};
  std::map<std::tuple<int, int, int>, std::unique_ptr<Plan>> plans_;
};

class HipOps final : public Ops {
public:
  HipOps() {
    try {
      Require(hipStreamCreate(&stream_), "hipStreamCreate");
      RequireBlas(hipblasCreate(&blas_), "hipblasCreate");
      RequireBlas(hipblasSetStream(blas_, stream_), "hipblasSetStream");
      lt_ = std::make_unique<Fp32Gemm>();
    } catch (...) {
      Destroy();
      throw;
    }
  }
  ~HipOps() override { Destroy(); }
  HipOps(const HipOps&) = delete;
  HipOps& operator=(const HipOps&) = delete;

  float* Allocate(std::size_t count) override {
    void* data = nullptr;
    Require(hipMalloc(&data, count * sizeof(float)), "hipMalloc");
    const hipError_t status = hipMemset(data, 0, count * sizeof(float));
    if (status != hipSuccess) {
      (void)hipFree(data);
      Require(status, "hipMemset");
    }
    return static_cast<float*>(data);
  }
  void Release(float* data) noexcept override {
    (void)hipStreamSynchronize(stream_);
    (void)hipFree(data);
  }
  // Host copies do not run in the stream, so earlier work must finish first.
  void Upload(float* target, std::span<const float> source) override {
    Synchronize();
    Require(hipMemcpy(target, source.data(), source.size_bytes(),
                      hipMemcpyHostToDevice),
            "upload");
  }
  void Download(std::span<float> target, const float* source) override {
    Synchronize();
    Require(hipMemcpy(target.data(), source, target.size_bytes(),
                      hipMemcpyDeviceToHost),
            "download");
  }
  void Zero(float* x, std::size_t count) override {
    const Measure measure(*this, "Zero");
    Require(hipMemsetAsync(x, 0, count * sizeof(float), stream_), "zero");
  }

  void Copy(float* target, const float* source, std::size_t count) override {
    const Measure measure(*this, "Copy");
    Require(hipMemcpyAsync(target, source, count * sizeof(float),
                           hipMemcpyDeviceToDevice, stream_),
            "copy");
  }

  void MatMulPacked(const float* x, std::size_t rows,
                    std::span<const PackedProduct> products) override {
    const Measure measure(*this, "MatMulPacked");
    if (rows <= kMaxPackedRows) {
      LaunchMatMulPacked(x, rows, products, stream_);
      return;
    }
    // A prompt: the FP32 product, over an unpacked copy of one weight.
    for (const auto& [w, y] : products) {
      const std::size_t count = w.inputs * w.outputs;
      if (widened_.size() < count)
        widened_ = Buffer(*this, count);
      LaunchUnpack(w, widened_.get(), stream_);
      MatMul(x, rows, w.inputs, widened_.get(), w.outputs, y, false);
    }
  }
  void MatMul(const float* x, std::size_t rows, std::size_t inputs,
              const float* w, std::size_t outputs, float* y,
              bool accumulate) override {
    const Measure measure(*this, "MatMul");
    // Row-major Y = X W^T is column-major Y^T = W X^T. The hipBLASLt plan,
    // when there is one for the shape, runs the same FP32 math faster.
    if (lt_ != nullptr &&
        lt_->Run(Int(outputs), Int(rows), Int(inputs), w, x,
                 accumulate ? 1.0F : 0.0F, y, stream_))
      return;
    const float alpha = 1.0F;
    const float beta = accumulate ? 1.0F : 0.0F;
    RequireBlas(
        hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, Int(outputs), Int(rows),
                     Int(inputs), &alpha, w, Int(inputs), x, Int(inputs), &beta,
                     y, Int(outputs)),
        "matrix product");
  }
  void AddBias(float* y, std::size_t rows, std::size_t cols,
               const float* bias) override {
    const Measure measure(*this, "AddBias");
    LaunchAddBias(y, rows, cols, bias, stream_);
  }
  void AddGated(float* x, const float* h, const float* gate, std::size_t rows,
                std::size_t cols) override {
    const Measure measure(*this, "AddGated");
    LaunchAddGated(x, h, gate, rows, cols, stream_);
  }
  void Add(float* x, const float* h, std::size_t count) override {
    const Measure measure(*this, "Add");
    LaunchAdd(x, h, count, stream_);
  }

  void RmsNorm(const float* x, const float* gain, const float* shift, float* y,
               std::size_t rows, std::size_t cols, float eps) override {
    const Measure measure(*this, "RmsNorm");
    LaunchNorm(x, gain, shift, y, rows, cols, eps, false, stream_);
  }
  void LayerNorm(const float* x, const float* gain, const float* shift,
                 float* y, std::size_t rows, std::size_t cols,
                 float eps) override {
    const Measure measure(*this, "LayerNorm");
    LaunchNorm(x, gain, shift, y, rows, cols, eps, true, stream_);
  }

  void Rope(float* x, std::size_t rows, std::size_t heads, std::size_t head_dim,
            const float* table, std::size_t period) override {
    const Measure measure(*this, "Rope");
    LaunchRope(x, rows, heads, head_dim, table, period, stream_);
  }
  void Attention(const float* q, const float* k, const float* v, float* y,
                 std::size_t rows, std::size_t heads,
                 std::size_t head_dim) override {
    const Measure measure(*this, "Attention");
    const std::size_t count = heads * rows * rows;
    if (scores_.size() < count)
      scores_ = Buffer(*this, count);
    // One product per head: heads lie side by side in each row, so the batch
    // stride is the head width, within the leading dimension.
    const int pitch = Int(heads * head_dim);
    const auto stride = static_cast<long long>(head_dim);
    const auto square = static_cast<long long>(rows * rows);
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    const float one = 1.0F;
    const float zero = 0.0F;
    RequireBlas(hipblasSgemmStridedBatched(
                    blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, Int(rows), Int(rows),
                    Int(head_dim), &scale, k, pitch, stride, q, pitch, stride,
                    &zero, scores_.get(), Int(rows), square, Int(heads)),
                "attention scores");
    LaunchSoftmax(scores_.get(), heads * rows, rows, stream_);
    RequireBlas(hipblasSgemmStridedBatched(
                    blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, Int(head_dim), Int(rows),
                    Int(rows), &one, v, pitch, stride, scores_.get(), Int(rows),
                    square, &zero, y, pitch, stride, Int(heads)),
                "attention values");
  }

  void CachedAttention(const float* q, const float* keys, const float* values,
                       float* y, std::size_t first, std::size_t rows,
                       std::size_t heads, std::size_t kv_heads,
                       std::size_t head_dim) override {
    const Measure measure(*this, "CachedAttention");
    LaunchCachedAttention(q, keys, values, y, first, rows, heads, kv_heads,
                          head_dim, stream_);
  }

  void SiluGate(float* x, const float* up, std::size_t count) override {
    const Measure measure(*this, "SiluGate");
    LaunchSiluGate(x, up, count, stream_);
  }
  void PRelu(float* x, float slope, std::size_t count) override {
    const Measure measure(*this, "PRelu");
    LaunchPRelu(x, slope, count, stream_);
  }
  void Window3(const float* x, std::size_t rows, std::size_t cols,
               std::size_t period, float* y) override {
    const Measure measure(*this, "Window3");
    LaunchWindow3(x, rows, cols, period, y, stream_);
  }
  void RepeatRows(const float* x, std::size_t rows, std::size_t cols,
                  std::size_t times, float* y) override {
    const Measure measure(*this, "RepeatRows");
    LaunchRepeatRows(x, rows, cols, times, y, stream_);
  }
  void ConvolveToOne(const float* x, std::size_t rows, std::size_t cols,
                     const float* w, std::size_t kernel, float bias,
                     float* y) override {
    const Measure measure(*this, "ConvolveToOne");
    LaunchConvolveToOne(x, rows, cols, w, kernel, bias, y, stream_);
  }

  std::string TakeProfile() override {
    if (!profiling_)
      return {};
    std::string text = "{";
    for (const auto& [name, cost] : profile_) {
      char item[128];
      std::snprintf(item, sizeof(item), "%s\"%s\":{\"calls\":%zu,\"ms\":%.1f}",
                    text.size() > 1 ? "," : "", name.c_str(), cost.calls,
                    cost.ms);
      text += item;
    }
    profile_.clear();
    return text + "}";
  }

private:
  struct Cost {
    std::size_t calls{0};
    double ms{0.0};
  };
  /// Adds the time of the outermost operator to the profile. Waiting for
  /// each one slows the run, so the shares matter, not the sum.
  class Measure {
  public:
    Measure(HipOps& ops, const char* name) : ops_(ops), name_(name) {
      if (ops_.profiling_ && ops_.depth_++ == 0)
        start_ = std::chrono::steady_clock::now();
    }
    ~Measure() {
      if (!ops_.profiling_ || --ops_.depth_ != 0)
        return;
      (void)hipStreamSynchronize(ops_.stream_);
      Cost& cost = ops_.profile_[name_];
      ++cost.calls;
      cost.ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - start_)
                     .count();
    }
    Measure(const Measure&) = delete;
    Measure& operator=(const Measure&) = delete;

  private:
    HipOps& ops_;
    const char* name_;
    std::chrono::steady_clock::time_point start_;
  };

  void Synchronize() { Require(hipStreamSynchronize(stream_), "device work"); }
  void Destroy() noexcept {
    scores_ = Buffer();
    widened_ = Buffer();
    lt_.reset();
    if (blas_ != nullptr)
      (void)hipblasDestroy(blas_);
    if (stream_ != nullptr)
      (void)hipStreamDestroy(stream_);
  }

  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  std::unique_ptr<Fp32Gemm> lt_;
  Buffer scores_, widened_;
  const bool profiling_{std::getenv("HEARTMULA_PROFILE") != nullptr};
  int depth_{0};
  std::map<std::string, Cost> profile_;
};

}  // namespace

std::unique_ptr<Ops> MakeHipOps() { return std::make_unique<HipOps>(); }

}  // namespace gufo::models::heartmula::hip
