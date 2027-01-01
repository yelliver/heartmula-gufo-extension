#include "hip/kernels.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace gufo::models::heartmula::hip {
namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kLanes = 32;
constexpr unsigned kWarps = kThreads / kLanes;

void RequireLaunch(const char* operation) {
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error("HeartMuLa " + std::string(operation) + ": " +
                             hipGetErrorString(status));
}

dim3 Blocks(std::size_t elements) {
  return dim3(static_cast<unsigned>((elements + kThreads - 1) / kThreads));
}

__device__ __forceinline__ std::size_t GlobalIndex() {
  return static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
}

struct Sum {
  __device__ static float Apply(float a, float b) { return a + b; }
};
struct Maximum {
  __device__ static float Apply(float a, float b) { return fmaxf(a, b); }
};

/// One value per thread reduced over the block. `scratch` holds kWarps
/// floats that nothing else uses.
template<typename Operation>
__device__ float BlockReduce(float value, float* scratch) {
  for (unsigned offset = kLanes / 2; offset > 0; offset /= 2)
    value = Operation::Apply(value, __shfl_xor(value, offset));
  if (threadIdx.x % kLanes == 0)
    scratch[threadIdx.x / kLanes] = value;
  __syncthreads();
  value = scratch[0];
  for (unsigned warp = 1; warp < kWarps; ++warp)
    value = Operation::Apply(value, scratch[warp]);
  // The next reduction must not overwrite what a slower warp still reads.
  __syncthreads();
  return value;
}

/// As UnpackBits in packed.hpp.
__device__ __forceinline__ float UnpackValue(unsigned value, unsigned base) {
  const unsigned bits = ((value & 0x800U) << 20U) |
                        (((value & 0x7FFU) << 16U) + (base << 23U));
  return __uint_as_float((value & 0x780U) == 0 ? 0U : bits);
}

struct PackedGroup {
  PackedMatrix w[kMaxPackedProducts];
  float* y[kMaxPackedProducts];
  unsigned blocks[kMaxPackedProducts];
};

// One warp per output: its lanes read 12 bytes of the weight row each, so a
// warp streams 384 contiguous bytes, and every input row shares that read.
template<unsigned Rows>
__global__ void MatMulPackedKernel(const float* x, PackedGroup group) {
  unsigned block = blockIdx.x;
  unsigned member = 0;
  while (block >= group.blocks[member])
    block -= group.blocks[member++];
  const PackedMatrix& w = group.w[member];
  const std::size_t inputs = w.inputs;
  const unsigned lane = threadIdx.x % kLanes;
  const std::size_t o =
      static_cast<std::size_t>(block) * kWarps + threadIdx.x / kLanes;
  if (o >= w.outputs)
    return;
  const std::uint32_t* row = w.words + o * (inputs / 8) * 3;
  const unsigned base = w.bases[o];
  float sums[Rows] = {};
  for (std::size_t part = lane; part < inputs / 8; part += kLanes) {
    const unsigned a = row[3 * part];
    const unsigned b = row[3 * part + 1];
    const unsigned c = row[3 * part + 2];
    const float weight[8] = {UnpackValue(a, base),
                             UnpackValue(a >> 12U, base),
                             UnpackValue((a >> 24U) | (b << 8U), base),
                             UnpackValue(b >> 4U, base),
                             UnpackValue(b >> 16U, base),
                             UnpackValue((b >> 28U) | (c << 4U), base),
                             UnpackValue(c >> 8U, base),
                             UnpackValue(c >> 20U, base)};
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
      const float* source = x + r * inputs + 8 * part;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        sums[r] = __builtin_fmaf(weight[j], source[j], sums[r]);
    }
  }
  const unsigned last = w.starts[o + 1];
  for (unsigned e = w.starts[o] + lane; e < last; e += kLanes)
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r)
      sums[r] = __builtin_fmaf(__uint_as_float(w.escapes[2 * e + 1]),
                               x[r * inputs + w.escapes[2 * e]], sums[r]);
#pragma unroll
  for (unsigned r = 0; r < Rows; ++r) {
    float sum = sums[r];
    for (unsigned offset = kLanes / 2; offset > 0; offset /= 2)
      sum += __shfl_xor(sum, offset);
    if (lane == 0)
      group.y[member][r * w.outputs + o] = sum;
  }
}

__global__ void UnpackKernel(PackedMatrix w, float* y) {
  const std::size_t i = GlobalIndex();
  if (i >= w.outputs * w.inputs)
    return;
  const std::uint32_t* part = w.words + i / 8 * 3;
  const unsigned bit = static_cast<unsigned>(i % 8) * 12;
  unsigned value = part[bit / 32] >> (bit % 32);
  if (bit % 32 > 20)
    value |= part[bit / 32 + 1] << (32 - bit % 32);
  y[i] = UnpackValue(value, w.bases[i / w.inputs]);
}

// One thread per row, after UnpackKernel.
__global__ void UnpackEscapesKernel(PackedMatrix w, float* y) {
  const std::size_t o = GlobalIndex();
  if (o >= w.outputs)
    return;
  for (unsigned e = w.starts[o]; e < w.starts[o + 1]; ++e)
    y[o * w.inputs + w.escapes[2 * e]] = __uint_as_float(w.escapes[2 * e + 1]);
}

// One block per query head. Each warp takes every eighth position and splits
// the head's dimensions over its lanes. LDS holds one score per position and
// one partial output per warp.
__global__ void CachedAttentionKernel(const float* q, const float* keys,
                                      const float* values, float* y,
                                      std::size_t first, std::size_t kv_heads,
                                      std::size_t group, std::size_t head_dim,
                                      float scale) {
  extern __shared__ float shared[];
  constexpr unsigned kMaxSteps = 384 / kLanes;
  float* partial = shared + kWarps;
  float* scores = partial + kWarps * head_dim;
  const std::size_t heads = gridDim.x;
  const std::size_t head = blockIdx.x;
  const std::size_t row = blockIdx.y;
  const std::size_t length = first + row + 1;
  const std::size_t pitch = kv_heads * head_dim;
  const std::size_t offset = head / group * head_dim;
  const unsigned lane = threadIdx.x % kLanes;
  const unsigned warp = threadIdx.x / kLanes;
  const unsigned steps = static_cast<unsigned>(head_dim) / kLanes;

  float query[kMaxSteps];
  for (unsigned s = 0; s < steps; ++s)
    query[s] = q[(row * heads + head) * head_dim + s * kLanes + lane];
  float top = -INFINITY;
  for (std::size_t j = warp; j < length; j += kWarps) {
    const float* key = keys + j * pitch + offset + lane;
    float sum = 0.0F;
    for (unsigned s = 0; s < steps; ++s)
      sum = __builtin_fmaf(query[s], key[s * kLanes], sum);
    for (unsigned shift = kLanes / 2; shift > 0; shift /= 2)
      sum += __shfl_xor(sum, shift);
    sum *= scale;
    if (lane == 0)
      scores[j] = sum;
    top = fmaxf(top, sum);
  }
  top = BlockReduce<Maximum>(top, shared);

  float mine[kMaxSteps] = {};
  float total = 0.0F;
  for (std::size_t j = warp; j < length; j += kWarps) {
    const float weight = expf(scores[j] - top);
    const float* value = values + j * pitch + offset + lane;
    total += weight;
    for (unsigned s = 0; s < steps; ++s)
      mine[s] = __builtin_fmaf(weight, value[s * kLanes], mine[s]);
  }
  // Every lane of a warp holds the same total: count one of them.
  total = BlockReduce<Sum>(lane == 0 ? total : 0.0F, shared);
  for (unsigned s = 0; s < steps; ++s)
    partial[warp * head_dim + s * kLanes + lane] = mine[s];
  __syncthreads();
  for (std::size_t d = threadIdx.x; d < head_dim; d += kThreads) {
    float sum = 0.0F;
    for (unsigned w = 0; w < kWarps; ++w)
      sum += partial[w * head_dim + d];
    y[(row * heads + head) * head_dim + d] = sum / total;
  }
}

__global__ void AddBiasKernel(float* y, const float* bias, std::size_t count,
                              std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] += bias[i % cols];
}

__global__ void AddGatedKernel(float* x, const float* h, const float* gate,
                               std::size_t count, std::size_t cols) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    x[i] += gate[i % cols] * h[i];
}

__global__ void AddKernel(float* x, const float* h, std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    x[i] += h[i];
}

// One block per row. The row is staged in LDS, so `y` may be `x`.
__global__ void NormKernel(const float* x, const float* gain,
                           const float* shift, float* y, std::size_t cols,
                           float eps, bool center) {
  extern __shared__ float shared[];
  float* row = shared + kWarps;
  const std::size_t offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float sum = 0.0F;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    row[c] = x[offset + c];
    sum += row[c];
  }
  const float mean =
      center ? BlockReduce<Sum>(sum, shared) / static_cast<float>(cols) : 0.0F;
  float square = 0.0F;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    row[c] -= mean;
    square += row[c] * row[c];
  }
  const float scale = rsqrtf(
      BlockReduce<Sum>(square, shared) / static_cast<float>(cols) + eps);
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    y[offset + c] = row[c] * scale * gain[c] + shift[c];
}

__global__ void RopeKernel(float* x, const float* table, std::size_t count,
                           std::size_t row_pairs, std::size_t head_pairs,
                           std::size_t period) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t row = i / row_pairs;
  const std::size_t pair = i % row_pairs % head_pairs;
  const float* turn = table + ((row % period) * head_pairs + pair) * 2;
  const float even = x[2 * i];
  const float odd = x[2 * i + 1];
  x[2 * i] = even * turn[0] - odd * turn[1];
  x[2 * i + 1] = even * turn[1] + odd * turn[0];
}

// One block per row.
__global__ void SoftmaxKernel(float* x, std::size_t cols) {
  __shared__ float scratch[kWarps];
  float* row = x + static_cast<std::size_t>(blockIdx.x) * cols;
  float top = -INFINITY;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    top = fmaxf(top, row[c]);
  top = BlockReduce<Maximum>(top, scratch);
  float sum = 0.0F;
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads) {
    const float value = expf(row[c] - top);
    row[c] = value;
    sum += value;
  }
  const float scale = 1.0F / BlockReduce<Sum>(sum, scratch);
  for (std::size_t c = threadIdx.x; c < cols; c += kThreads)
    row[c] *= scale;
}

__global__ void SiluGateKernel(float* x, const float* up, std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    x[i] = x[i] / (1.0F + expf(-x[i])) * up[i];
}

__global__ void PReluKernel(float* x, float slope, std::size_t count) {
  const std::size_t i = GlobalIndex();
  if (i < count && x[i] < 0.0F)
    x[i] *= slope;
}

__global__ void Window3Kernel(const float* x, float* y, std::size_t count,
                              std::size_t cols, std::size_t period) {
  const std::size_t i = GlobalIndex();
  if (i >= count)
    return;
  const std::size_t row = i / (3 * cols);
  const std::size_t tap = i % (3 * cols) / cols;
  const std::size_t at = row % period + tap;
  y[i] = at == 0 || at > period ? 0.0F : x[(row + tap - 1) * cols + i % cols];
}

__global__ void RepeatRowsKernel(const float* x, float* y, std::size_t count,
                                 std::size_t cols, std::size_t times) {
  const std::size_t i = GlobalIndex();
  if (i < count)
    y[i] = x[i / cols / times * cols + i % cols];
}

__global__ void ConvolveToOneKernel(const float* x, const float* w, float* y,
                                    std::size_t rows, std::size_t cols,
                                    std::size_t kernel, float bias) {
  const std::size_t r = GlobalIndex();
  if (r >= rows)
    return;
  const float* first = x + r * cols - (kernel - 1) * cols;
  float sum = bias;
  for (std::size_t i = 0; i < kernel * cols; ++i)
    sum += w[i] * first[i];
  y[r] = sum;
}

}  // namespace

void LaunchMatMulPacked(const float* x, std::size_t rows,
                        std::span<const PackedProduct> products,
                        hipStream_t stream) {
  if (products.empty() || products.size() > kMaxPackedProducts)
    throw std::runtime_error("HeartMuLa packed product: bad group");
  PackedGroup group{};
  unsigned total = 0;
  for (std::size_t i = 0; i < products.size(); ++i) {
    if (products[i].w.inputs != products[0].w.inputs)
      throw std::runtime_error("HeartMuLa packed product: inputs differ");
    group.w[i] = products[i].w;
    group.y[i] = products[i].y;
    group.blocks[i] =
        static_cast<unsigned>((products[i].w.outputs + kWarps - 1) / kWarps);
    total += group.blocks[i];
  }
  const dim3 blocks(total);
  switch (rows) {
  case 1:
    MatMulPackedKernel<1><<<blocks, kThreads, 0, stream>>>(x, group);
    break;
  case 2:
    MatMulPackedKernel<2><<<blocks, kThreads, 0, stream>>>(x, group);
    break;
  case 3:
    MatMulPackedKernel<3><<<blocks, kThreads, 0, stream>>>(x, group);
    break;
  case 4:
    MatMulPackedKernel<4><<<blocks, kThreads, 0, stream>>>(x, group);
    break;
  default:
    throw std::runtime_error("HeartMuLa packed product: too many rows");
  }
  RequireLaunch("packed product");
}

void LaunchUnpack(const PackedMatrix& w, float* y, hipStream_t stream) {
  UnpackKernel<<<Blocks(w.outputs * w.inputs), kThreads, 0, stream>>>(w, y);
  RequireLaunch("unpack");
  UnpackEscapesKernel<<<Blocks(w.outputs), kThreads, 0, stream>>>(w, y);
  RequireLaunch("unpack escapes");
}

void LaunchCachedAttention(const float* q, const float* keys,
                           const float* values, float* y, std::size_t first,
                           std::size_t rows, std::size_t heads,
                           std::size_t kv_heads, std::size_t head_dim,
                           hipStream_t stream) {
  const std::size_t shared =
      (kWarps + kWarps * head_dim + first + rows) * sizeof(float);
  if (head_dim % kLanes != 0 || head_dim > 384 || shared > 65536)
    throw std::runtime_error("HeartMuLa cached attention: unsupported shape");
  CachedAttentionKernel<<<dim3(static_cast<unsigned>(heads),
                               static_cast<unsigned>(rows)),
                          kThreads, shared, stream>>>(
      q, keys, values, y, first, kv_heads, heads / kv_heads, head_dim,
      1.0F / std::sqrt(static_cast<float>(head_dim)));
  RequireLaunch("cached attention");
}

void LaunchAddBias(float* y, std::size_t rows, std::size_t cols,
                   const float* bias, hipStream_t stream) {
  AddBiasKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      y, bias, rows * cols, cols);
  RequireLaunch("add bias");
}

void LaunchAddGated(float* x, const float* h, const float* gate,
                    std::size_t rows, std::size_t cols, hipStream_t stream) {
  AddGatedKernel<<<Blocks(rows * cols), kThreads, 0, stream>>>(
      x, h, gate, rows * cols, cols);
  RequireLaunch("add gated");
}

void LaunchAdd(float* x, const float* h, std::size_t count,
               hipStream_t stream) {
  AddKernel<<<Blocks(count), kThreads, 0, stream>>>(x, h, count);
  RequireLaunch("add");
}

void LaunchNorm(const float* x, const float* gain, const float* shift,
                float* y, std::size_t rows, std::size_t cols, float eps,
                bool center, hipStream_t stream) {
  NormKernel<<<dim3(static_cast<unsigned>(rows)), kThreads,
               (kWarps + cols) * sizeof(float), stream>>>(x, gain, shift, y,
                                                          cols, eps, center);
  RequireLaunch("norm");
}

void LaunchRope(float* x, std::size_t rows, std::size_t heads,
                std::size_t head_dim, const float* table, std::size_t period,
                hipStream_t stream) {
  const std::size_t head_pairs = head_dim / 2;
  const std::size_t row_pairs = heads * head_pairs;
  RopeKernel<<<Blocks(rows * row_pairs), kThreads, 0, stream>>>(
      x, table, rows * row_pairs, row_pairs, head_pairs, period);
  RequireLaunch("rope");
}

void LaunchSoftmax(float* x, std::size_t rows, std::size_t cols,
                   hipStream_t stream) {
  SoftmaxKernel<<<dim3(static_cast<unsigned>(rows)), kThreads, 0, stream>>>(
      x, cols);
  RequireLaunch("softmax");
}

void LaunchSiluGate(float* x, const float* up, std::size_t count,
                    hipStream_t stream) {
  SiluGateKernel<<<Blocks(count), kThreads, 0, stream>>>(x, up, count);
  RequireLaunch("silu gate");
}

void LaunchPRelu(float* x, float slope, std::size_t count,
                 hipStream_t stream) {
  PReluKernel<<<Blocks(count), kThreads, 0, stream>>>(x, slope, count);
  RequireLaunch("prelu");
}

void LaunchWindow3(const float* x, std::size_t rows, std::size_t cols,
                   std::size_t period, float* y, hipStream_t stream) {
  Window3Kernel<<<Blocks(rows * 3 * cols), kThreads, 0, stream>>>(
      x, y, rows * 3 * cols, cols, period);
  RequireLaunch("window");
}

void LaunchRepeatRows(const float* x, std::size_t rows, std::size_t cols,
                      std::size_t times, float* y, hipStream_t stream) {
  RepeatRowsKernel<<<Blocks(rows * times * cols), kThreads, 0, stream>>>(
      x, y, rows * times * cols, cols, times);
  RequireLaunch("repeat");
}

void LaunchConvolveToOne(const float* x, std::size_t rows, std::size_t cols,
                         const float* w, std::size_t kernel, float bias,
                         float* y, hipStream_t stream) {
  ConvolveToOneKernel<<<Blocks(rows), kThreads, 0, stream>>>(
      x, w, y, rows, cols, kernel, bias);
  RequireLaunch("output convolution");
}

}  // namespace gufo::models::heartmula::hip
