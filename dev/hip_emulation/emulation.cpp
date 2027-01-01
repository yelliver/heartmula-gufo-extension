#define _XOPEN_SOURCE 700
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <setjmp.h>
#include <ucontext.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace hip_emulation {

Index block{0, 0};
Index grid{0, 0};
Index thread{0, 0};
float* dynamic_shared = nullptr;
float lanes[1024];

namespace {

constexpr std::size_t kStack = std::size_t{64} << 10U;
struct Fiber {
  ucontext_t start;
  jmp_buf at;
  std::unique_ptr<char[]> stack;
  bool started{false};
  enum State { kRunning, kAtWave, kAtBlock, kDone } state{kRunning};
};
constexpr unsigned kLanes = 32;
// Fibers enter through ucontext once; the jumps between them skip its signal
// mask calls.
ucontext_t entry;
jmp_buf scheduler;
std::vector<Fiber> fibers;
const std::function<void()>* current = nullptr;

void Yield(Fiber& fiber, Fiber::State state) {
  fiber.state = state;
  if (_setjmp(fiber.at) == 0)
    _longjmp(scheduler, 1);
}

/// A fiber serves every block of every launch.
void Enter() {
  Fiber& fiber = fibers[thread.x];
  while (true) {
    (*current)();
    Yield(fiber, Fiber::kDone);
  }
}

void Resume(Fiber& fiber) {
  if (_setjmp(scheduler) != 0)
    return;
  if (fiber.started)
    _longjmp(fiber.at, 1);
  fiber.started = true;
  fiber.stack = std::make_unique<char[]>(kStack);
  getcontext(&fiber.start);
  fiber.start.uc_stack.ss_sp = fiber.stack.get();
  fiber.start.uc_stack.ss_size = kStack;
  fiber.start.uc_link = nullptr;
  makecontext(&fiber.start, Enter, 0);
  swapcontext(&entry, &fiber.start);
}

}  // namespace

void Synchronize() { Yield(fibers[thread.x], Fiber::kAtBlock); }
void SynchronizeWave() { Yield(fibers[thread.x], Fiber::kAtWave); }

/// Runs one wave to its next block barrier or its end and returns which. Its
/// threads must agree at every step.
Fiber::State RunWave(unsigned first, unsigned last) {
  while (true) {
    for (thread.x = first; thread.x < last; ++thread.x)
      Resume(fibers[thread.x]);
    const Fiber::State state = fibers[first].state;
    for (unsigned t = first; t < last; ++t)
      if (fibers[t].state != state)
        throw std::runtime_error("the threads of a wave part at a barrier");
    if (state != Fiber::kAtWave)
      return state;
  }
}

void Launch(dim3 blocks, unsigned threads, std::size_t shared_bytes,
            hipStream_t, const std::function<void()>& body) {
  if (threads > 1024 || shared_bytes > 65536)
    throw std::runtime_error("a launch exceeds the device limits");
  std::vector<float> shared(shared_bytes / sizeof(float) + 1);
  dynamic_shared = shared.data();
  current = &body;
  if (fibers.empty())
    fibers.resize(1024);
  grid = {blocks.x, blocks.y};
  for (unsigned b = 0; b < blocks.x * blocks.y; ++b) {
    block = {b % blocks.x, b / blocks.x};
    while (true) {
      const Fiber::State state = RunWave(0, std::min(threads, kLanes));
      for (unsigned first = kLanes; first < threads; first += kLanes)
        if (RunWave(first, std::min(threads, first + kLanes)) != state)
          throw std::runtime_error("the waves of a block part at a barrier");
      if (state == Fiber::kDone)
        break;
    }
  }
}

}  // namespace hip_emulation

hipblasStatus_t hipblasSgemm(hipblasHandle_t, hipblasOperation_t op_a,
                             hipblasOperation_t op_b, int m, int n, int k,
                             const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta,
                             float* c, int ldc) {
  if (m == 1 || n == 1)
    throw std::runtime_error("rocBLAS has no FP32 kernel for a vector result");
  if (lda < (op_a == HIPBLAS_OP_N ? m : k) ||
      ldb < (op_b == HIPBLAS_OP_N ? k : n) || ldc < m)
    throw std::runtime_error("a leading dimension is too small");
  for (long j = 0; j < n; ++j)
    for (long i = 0; i < m; ++i) {
      float sum = 0.0F;
      for (long l = 0; l < k; ++l)
        sum += (op_a == HIPBLAS_OP_N ? a[i + l * lda] : a[l + i * lda]) *
               (op_b == HIPBLAS_OP_N ? b[l + j * ldb] : b[j + l * ldb]);
      c[i + j * ldc] =
          *alpha * sum + (*beta == 0.0F ? 0.0F : *beta * c[i + j * ldc]);
    }
  return HIPBLAS_STATUS_SUCCESS;
}

hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t op_a, hipblasOperation_t op_b,
    int m, int n, int k, const float* alpha, const float* a, int lda,
    long long stride_a, const float* b, int ldb, long long stride_b,
    const float* beta, float* c, int ldc, long long stride_c, int count) {
  for (long long i = 0; i < count; ++i)
    (void)hipblasSgemm(handle, op_a, op_b, m, n, k, alpha, a + i * stride_a,
                       lda, b + i * stride_b, ldb, beta, c + i * stride_c, ldc);
  return HIPBLAS_STATUS_SUCCESS;
}
