#ifndef GUFO_MODELS_HEARTMULA_OPS_HPP_
#define GUFO_MODELS_HEARTMULA_OPS_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>

#include "packed.hpp"

namespace gufo::models::heartmula {

/// One of several products of the same input.
struct PackedProduct {
  PackedMatrix w;
  float* y;
};
/// The most products in one call.
inline constexpr std::size_t kMaxPackedProducts = 3;

/// The operators both models are written in, with FP32 activations. The product runs
/// hip/hip_ops.cpp; the tests also run a CPU implementation, so the graphs are
/// checked against upstream without a GPU and each GPU operator against its
/// CPU twin without the model.
///
/// Matrices are row-major with contiguous rows. Pointers other than the host
/// spans are device memory from `Allocate` and may point inside a buffer.
/// Calls run in order and may return before the work is done; `Download`
/// waits. Every call throws std::runtime_error on failure.
class Ops {
public:
  virtual ~Ops() = default;

  /// Zero-filled memory for `count` floats.
  [[nodiscard]] virtual float* Allocate(std::size_t count) = 0;
  virtual void Release(float* data) noexcept = 0;
  virtual void Upload(float* target, std::span<const float> source) = 0;
  virtual void Download(std::span<float> target, const float* source) = 0;
  virtual void Zero(float* x, std::size_t count) = 0;
  virtual void Copy(float* target, const float* source, std::size_t count) = 0;

  /// `y[r][o] = sum_i w[o][i] x[r][i]`, added to `y` when `accumulate`.
  /// `outputs` must be above one: rocBLAS has no loadable FP32 kernel for a
  /// vector result on gfx1151.
  virtual void MatMul(const float* x, std::size_t rows, std::size_t inputs,
                      const float* w, std::size_t outputs, float* y,
                      bool accumulate) = 0;
  /// MatMul without accumulation over each packed weight, all with the same
  /// number of inputs. A few rows are as fast as the weights can be read.
  virtual void MatMulPacked(const float* x, std::size_t rows,
                            std::span<const PackedProduct> products) = 0;
  /// `y[r][c] += bias[c]`.
  virtual void AddBias(float* y, std::size_t rows, std::size_t cols,
                       const float* bias) = 0;
  /// `x[r][c] += gate[c] h[r][c]`.
  virtual void AddGated(float* x, const float* h, const float* gate,
                        std::size_t rows, std::size_t cols) = 0;
  /// `x[i] += h[i]`.
  virtual void Add(float* x, const float* h, std::size_t count) = 0;

  /// `y` may be `x` in both norms.
  /// `y[r][c] = x[r][c] / sqrt(mean_c(x[r]^2) + eps) * gain[c] + shift[c]`.
  virtual void RmsNorm(const float* x, const float* gain, const float* shift,
                       float* y, std::size_t rows, std::size_t cols,
                       float eps) = 0;
  /// As RmsNorm, over `x[r] - mean_c(x[r])`.
  virtual void LayerNorm(const float* x, const float* gain, const float* shift,
                         float* y, std::size_t rows, std::size_t cols,
                         float eps) = 0;

  /// Rotates the pairs `(2i, 2i + 1)` of every head of `[rows][heads *
  /// head_dim]` in place by the angle of row `r % period`; `table` is
  /// `[period][head_dim / 2][cos, sin]`.
  virtual void Rope(float* x, std::size_t rows, std::size_t heads,
                    std::size_t head_dim, const float* table,
                    std::size_t period) = 0;
  /// Unmasked scaled dot-product attention over `[rows][heads * head_dim]`.
  virtual void Attention(const float* q, const float* k, const float* v,
                         float* y, std::size_t rows, std::size_t heads,
                         std::size_t head_dim) = 0;

  /// Causal attention of `rows` new queries, `[rows][heads * head_dim]`, over
  /// cached keys and values, `[position][kv_heads * head_dim]`: query r sees
  /// the positions up to `first + r`, its own included. Query head h reads
  /// key head `h / (heads / kv_heads)`. `head_dim` must be a multiple of 32.
  virtual void CachedAttention(const float* q, const float* keys,
                               const float* values, float* y,
                               std::size_t first, std::size_t rows,
                               std::size_t heads, std::size_t kv_heads,
                               std::size_t head_dim) = 0;

  /// `x[i] = silu(x[i]) * up[i]`.
  virtual void SiluGate(float* x, const float* up, std::size_t count) = 0;
  /// `x[i] = x[i] < 0 ? slope * x[i] : x[i]`.
  virtual void PRelu(float* x, float slope, std::size_t count) = 0;

  /// The neighbours of a kernel-3 convolution side by side: `y[r] = [x[r - 1],
  /// x[r], x[r + 1]]`, zeros outside each run of `period` rows.
  virtual void Window3(const float* x, std::size_t rows, std::size_t cols,
                       std::size_t period, float* y) = 0;
  /// `y[r * times + j] = x[r]` for each `j < times`.
  virtual void RepeatRows(const float* x, std::size_t rows, std::size_t cols,
                          std::size_t times, float* y) = 0;
  /// `y[r] = bias + sum_k sum_c w[k][c] x[r - kernel + 1 + k][c]`: a causal
  /// convolution to one channel. The `kernel - 1` rows before `x` are read.
  virtual void ConvolveToOne(const float* x, std::size_t rows,
                             std::size_t cols, const float* w,
                             std::size_t kernel, float bias, float* y) = 0;

  /// JSON with the calls and milliseconds of every operator since the last
  /// call, or empty when they are not being measured.
  [[nodiscard]] virtual std::string TakeProfile() { return {}; }
};

/// Device memory owned by an `Ops`, which must outlive it.
class Buffer {
public:
  Buffer() = default;
  Buffer(Ops& ops, std::size_t count)
      : ops_(&ops), data_(ops.Allocate(count)), count_(count) {}
  Buffer(Ops& ops, std::span<const float> values)
      : Buffer(ops, values.size()) {
    ops.Upload(data_, values);
  }
  ~Buffer() {
    if (data_ != nullptr)
      ops_->Release(data_);
  }
  Buffer(Buffer&& other) noexcept
      : ops_(other.ops_),
        data_(std::exchange(other.data_, nullptr)),
        count_(std::exchange(other.count_, 0)) {}
  Buffer& operator=(Buffer&& other) noexcept {
    std::swap(ops_, other.ops_);
    std::swap(data_, other.data_);
    std::swap(count_, other.count_);
    return *this;
  }

  [[nodiscard]] float* get() const { return data_; }
  [[nodiscard]] std::size_t size() const { return count_; }

private:
  Ops* ops_{nullptr};
  float* data_{nullptr};
  std::size_t count_{0};
};

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_OPS_HPP_
