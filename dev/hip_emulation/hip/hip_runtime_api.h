// Enough of the HIP runtime to run this repository's kernels on the CPU, one
// block at a time with a fiber per thread. For checking kernel logic without a
// GPU; it says nothing about speed, wave size or the real compiler.
#pragma once
#include <cstdlib>
#include <cstring>

enum hipError_t { hipSuccess = 0, hipErrorUnknown = 999 };
enum hipMemcpyKind {
  hipMemcpyHostToDevice,
  hipMemcpyDeviceToHost,
  hipMemcpyDeviceToDevice
};
using hipStream_t = int*;

inline const char* hipGetErrorString(hipError_t) { return "emulated"; }
inline hipError_t hipGetLastError() { return hipSuccess; }
inline hipError_t hipStreamCreate(hipStream_t* stream) {
  *stream = new int(0);
  return hipSuccess;
}
inline hipError_t hipStreamDestroy(hipStream_t stream) {
  delete stream;
  return hipSuccess;
}
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipMalloc(void** data, std::size_t bytes) {
  *data = std::malloc(bytes);
  return hipSuccess;
}
inline hipError_t hipFree(void* data) {
  std::free(data);
  return hipSuccess;
}
inline hipError_t hipMemset(void* data, int value, std::size_t bytes) {
  std::memset(data, value, bytes);
  return hipSuccess;
}
inline hipError_t hipMemsetAsync(void* data, int value, std::size_t bytes,
                                 hipStream_t) {
  return hipMemset(data, value, bytes);
}
inline hipError_t hipMemcpy(void* target, const void* source,
                            std::size_t bytes, hipMemcpyKind) {
  std::memcpy(target, source, bytes);
  return hipSuccess;
}
inline hipError_t hipMemcpyAsync(void* target, const void* source,
                                 std::size_t bytes, hipMemcpyKind kind,
                                 hipStream_t) {
  return hipMemcpy(target, source, bytes, kind);
}
