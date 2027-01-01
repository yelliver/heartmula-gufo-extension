#include "tests/support/cpu_ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(HEARTMULA_CBLAS)
#include HEARTMULA_CBLAS
#endif

namespace gufo::models::heartmula::testing {
namespace {

// c[r][o] = beta * c + scale * sum_i b[o][i] a[r][i], with row pitches.
void Product(const float* a, std::size_t rows, std::size_t inputs,
             std::size_t a_pitch, const float* b, std::size_t outputs,
             std::size_t b_pitch, float scale, float beta, float* c,
             std::size_t c_pitch) {
#if defined(HEARTMULA_CBLAS)
  const auto i = [](std::size_t value) { return static_cast<int>(value); };
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, i(rows), i(outputs),
              i(inputs), scale, a, i(a_pitch), b, i(b_pitch), beta, c,
              i(c_pitch));
#else
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t o = 0; o < outputs; ++o) {
      float sum = 0.0F;
      for (std::size_t i = 0; i < inputs; ++i)
        sum += a[r * a_pitch + i] * b[o * b_pitch + i];
      float& target = c[r * c_pitch + o];
      target = scale * sum + (beta == 0.0F ? 0.0F : beta * target);
    }
#endif
}

class CpuOps final : public Ops {
public:
  float* Allocate(std::size_t count) override { return new float[count](); }
  void Release(float* data) noexcept override { delete[] data; }
  void Upload(float* target, std::span<const float> source) override {
    std::memcpy(target, source.data(), source.size_bytes());
  }
  void Download(std::span<float> target, const float* source) override {
    std::memcpy(target.data(), source, target.size_bytes());
  }
  void Zero(float* x, std::size_t count) override {
    std::fill_n(x, count, 0.0F);
  }

  void Copy(float* target, const float* source, std::size_t count) override {
    std::memcpy(target, source, count * sizeof(float));
  }

  void MatMulPacked(const float* x, std::size_t rows,
                    std::span<const PackedProduct> products) override {
    for (const PackedProduct& product : products)
      MatMul(x, rows, product.w.inputs, Unpack(product.w).data(),
             product.w.outputs, product.y, false);
  }
  void MatMul(const float* x, std::size_t rows, std::size_t inputs,
              const float* w, std::size_t outputs, float* y,
              bool accumulate) override {
    Product(x, rows, inputs, inputs, w, outputs, inputs, 1.0F,
            accumulate ? 1.0F : 0.0F, y, outputs);
  }
  void AddBias(float* y, std::size_t rows, std::size_t cols,
               const float* bias) override {
    for (std::size_t i = 0; i < rows * cols; ++i)
      y[i] += bias[i % cols];
  }
  void AddGated(float* x, const float* h, const float* gate, std::size_t rows,
                std::size_t cols) override {
    for (std::size_t i = 0; i < rows * cols; ++i)
      x[i] += gate[i % cols] * h[i];
  }
  void Add(float* x, const float* h, std::size_t count) override {
    for (std::size_t i = 0; i < count; ++i)
      x[i] += h[i];
  }

  void RmsNorm(const float* x, const float* gain, const float* shift, float* y,
               std::size_t rows, std::size_t cols, float eps) override {
    Norm(x, gain, shift, y, rows, cols, eps, false);
  }
  void LayerNorm(const float* x, const float* gain, const float* shift,
                 float* y, std::size_t rows, std::size_t cols,
                 float eps) override {
    Norm(x, gain, shift, y, rows, cols, eps, true);
  }

  void Rope(float* x, std::size_t rows, std::size_t heads, std::size_t head_dim,
            const float* table, std::size_t period) override {
    const std::size_t pairs = head_dim / 2;
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t p = 0; p < heads * pairs; ++p) {
        float* pair = x + (r * heads * pairs + p) * 2;
        const float* turn = table + ((r % period) * pairs + p % pairs) * 2;
        const float even = pair[0];
        const float odd = pair[1];
        pair[0] = even * turn[0] - odd * turn[1];
        pair[1] = even * turn[1] + odd * turn[0];
      }
  }
  void Attention(const float* q, const float* k, const float* v, float* y,
                 std::size_t rows, std::size_t heads,
                 std::size_t head_dim) override {
    const std::size_t pitch = heads * head_dim;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(rows * rows);
    std::vector<float> values(head_dim * rows);
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t at = h * head_dim;
      Product(q + at, rows, head_dim, pitch, k + at, rows, pitch, scale, 0.0F,
              scores.data(), rows);
      for (std::size_t r = 0; r < rows; ++r) {
        float* row = scores.data() + r * rows;
        const float top = *std::max_element(row, row + rows);
        double sum = 0.0;
        for (std::size_t i = 0; i < rows; ++i)
          sum += row[i] = std::exp(row[i] - top);
        for (std::size_t i = 0; i < rows; ++i)
          row[i] = static_cast<float>(row[i] / sum);
      }
      for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t d = 0; d < head_dim; ++d)
          values[d * rows + r] = v[r * pitch + at + d];
      Product(scores.data(), rows, rows, rows, values.data(), head_dim, rows,
              1.0F, 0.0F, y + at, pitch);
    }
  }

  void CachedAttention(const float* q, const float* keys, const float* values,
                       float* y, std::size_t first, std::size_t rows,
                       std::size_t heads, std::size_t kv_heads,
                       std::size_t head_dim) override {
    const std::size_t pitch = kv_heads * head_dim;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t h = 0; h < heads; ++h) {
        const float* query = q + (r * heads + h) * head_dim;
        const std::size_t at = h / (heads / kv_heads) * head_dim;
        std::vector<double> scores(first + r + 1);
        for (std::size_t j = 0; j < scores.size(); ++j) {
          double sum = 0.0;
          for (std::size_t d = 0; d < head_dim; ++d)
            sum += double{query[d]} * keys[j * pitch + at + d];
          scores[j] = sum * scale;
        }
        const double top = *std::ranges::max_element(scores);
        double total = 0.0;
        for (double& score : scores)
          total += score = std::exp(score - top);
        for (std::size_t d = 0; d < head_dim; ++d) {
          double sum = 0.0;
          for (std::size_t j = 0; j < scores.size(); ++j)
            sum += scores[j] * values[j * pitch + at + d];
          y[(r * heads + h) * head_dim + d] = static_cast<float>(sum / total);
        }
      }
  }

  void SiluGate(float* x, const float* up, std::size_t count) override {
    for (std::size_t i = 0; i < count; ++i)
      x[i] = x[i] / (1.0F + std::exp(-x[i])) * up[i];
  }
  void PRelu(float* x, float slope, std::size_t count) override {
    for (std::size_t i = 0; i < count; ++i)
      x[i] = x[i] < 0.0F ? slope * x[i] : x[i];
  }

  void Window3(const float* x, std::size_t rows, std::size_t cols,
               std::size_t period, float* y) override {
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t k = 0; k < 3; ++k) {
        const std::size_t at = r % period + k;
        float* target = y + (r * 3 + k) * cols;
        if (at == 0 || at > period)
          std::fill_n(target, cols, 0.0F);
        else
          std::copy_n(x + (r + k - 1) * cols, cols, target);
      }
  }
  void RepeatRows(const float* x, std::size_t rows, std::size_t cols,
                  std::size_t times, float* y) override {
    for (std::size_t r = 0; r < rows * times; ++r)
      std::copy_n(x + r / times * cols, cols, y + r * cols);
  }
  void ConvolveToOne(const float* x, std::size_t rows, std::size_t cols,
                     const float* w, std::size_t kernel, float bias,
                     float* y) override {
    for (std::size_t r = 0; r < rows; ++r) {
      const float* first = x + r * cols - (kernel - 1) * cols;
      float sum = bias;
      for (std::size_t i = 0; i < kernel * cols; ++i)
        sum += w[i] * first[i];
      y[r] = sum;
    }
  }

private:
  static void Norm(const float* x, const float* gain, const float* shift,
                   float* y, std::size_t rows, std::size_t cols, float eps,
                   bool center) {
    for (std::size_t r = 0; r < rows; ++r) {
      const float* row = x + r * cols;
      double mean = 0.0;
      if (center) {
        for (std::size_t c = 0; c < cols; ++c)
          mean += row[c];
        mean /= static_cast<double>(cols);
      }
      double square = 0.0;
      for (std::size_t c = 0; c < cols; ++c)
        square += (row[c] - mean) * (row[c] - mean);
      const double scale =
          1.0 / std::sqrt(square / static_cast<double>(cols) + eps);
      for (std::size_t c = 0; c < cols; ++c)
        y[r * cols + c] =
            static_cast<float>((row[c] - mean) * scale) * gain[c] + shift[c];
    }
  }
};

}  // namespace

std::unique_ptr<Ops> MakeCpuOps() { return std::make_unique<CpuOps>(); }

}  // namespace gufo::models::heartmula::testing
