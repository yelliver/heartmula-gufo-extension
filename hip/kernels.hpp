#ifndef GUFO_MODELS_HEARTMULA_HIP_KERNELS_HPP_
#define GUFO_MODELS_HEARTMULA_HIP_KERNELS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "ops.hpp"

namespace gufo::models::heartmula::hip {

// The kernels behind the operators of ops.hpp with the same names and
// contracts. Launchers throw std::runtime_error on a HIP failure.

/// The most rows LaunchMatMulPacked takes.
inline constexpr std::size_t kMaxPackedRows = 4;
/// All `products` in one launch.
void LaunchMatMulPacked(const float* x, std::size_t rows,
                        std::span<const PackedProduct> products,
                        hipStream_t stream);
/// The FP32 matrix behind a packed one.
void LaunchUnpack(const PackedMatrix& w, float* y, hipStream_t stream);
void LaunchCachedAttention(const float* q, const float* keys,
                           const float* values, float* y, std::size_t first,
                           std::size_t rows, std::size_t heads,
                           std::size_t kv_heads, std::size_t head_dim,
                           hipStream_t stream);
void LaunchAddBias(float* y, std::size_t rows, std::size_t cols,
                   const float* bias, hipStream_t stream);
void LaunchAddGated(float* x, const float* h, const float* gate,
                    std::size_t rows, std::size_t cols, hipStream_t stream);
void LaunchAdd(float* x, const float* h, std::size_t count, hipStream_t stream);
/// LayerNorm when `center`, else RmsNorm.
void LaunchNorm(const float* x, const float* gain, const float* shift,
                float* y, std::size_t rows, std::size_t cols, float eps,
                bool center, hipStream_t stream);
void LaunchRope(float* x, std::size_t rows, std::size_t heads,
                std::size_t head_dim, const float* table, std::size_t period,
                hipStream_t stream);
/// Softmax over each row, in place.
void LaunchSoftmax(float* x, std::size_t rows, std::size_t cols,
                   hipStream_t stream);
void LaunchSiluGate(float* x, const float* up, std::size_t count,
                    hipStream_t stream);
void LaunchPRelu(float* x, float slope, std::size_t count, hipStream_t stream);
void LaunchWindow3(const float* x, std::size_t rows, std::size_t cols,
                   std::size_t period, float* y, hipStream_t stream);
void LaunchRepeatRows(const float* x, std::size_t rows, std::size_t cols,
                      std::size_t times, float* y, hipStream_t stream);
void LaunchConvolveToOne(const float* x, std::size_t rows, std::size_t cols,
                         const float* w, std::size_t kernel, float bias,
                         float* y, hipStream_t stream);

}  // namespace gufo::models::heartmula::hip

#endif  // GUFO_MODELS_HEARTMULA_HIP_KERNELS_HPP_
