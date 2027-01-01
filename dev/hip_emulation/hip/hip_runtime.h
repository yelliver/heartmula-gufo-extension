#pragma once
#include <hip/hip_runtime_api.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>

struct dim3 {
  dim3(unsigned x_, unsigned y_ = 1) : x(x_), y(y_) {}
  unsigned x, y;
};
struct Index {
  unsigned x, y;
};

namespace hip_emulation {
extern Index block;
extern Index grid;
extern Index thread;
extern float* dynamic_shared;
extern float lanes[1024];
void Synchronize();
/// Waits for the 32 threads of this wave only.
void SynchronizeWave();
/// Runs `body` for every thread of every block.
void Launch(dim3 blocks, unsigned threads, std::size_t shared_bytes,
            hipStream_t stream, const std::function<void()>& body);
}  // namespace hip_emulation

#define __global__
#define __device__
#define __forceinline__ inline
// Blocks run one after another, so a static serves all of them.
#define __shared__ static
#define blockIdx (hip_emulation::block)
#define gridDim (hip_emulation::grid)
#define threadIdx (hip_emulation::thread)
#define __syncthreads() hip_emulation::Synchronize()

inline float __shfl_xor(float value, unsigned offset) {
  const unsigned me = threadIdx.x;
  hip_emulation::lanes[me] = value;
  hip_emulation::SynchronizeWave();
  const float other = hip_emulation::lanes[me ^ offset];
  hip_emulation::SynchronizeWave();
  return other;
}
inline float __uint_as_float(unsigned bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits));
}
inline float rsqrtf(float x) { return 1.0F / std::sqrt(x); }
#if defined(__APPLE__)
inline void sincosf(float x, float* sine, float* cosine) {
  *sine = std::sin(x);
  *cosine = std::cos(x);
}
#endif
