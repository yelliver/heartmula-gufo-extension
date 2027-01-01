#pragma once
#include <hip/hip_runtime_api.h>

using hipblasHandle_t = int*;
enum hipblasStatus_t { HIPBLAS_STATUS_SUCCESS = 0 };
enum hipblasOperation_t { HIPBLAS_OP_N, HIPBLAS_OP_T };

inline hipblasStatus_t hipblasCreate(hipblasHandle_t* handle) {
  *handle = new int(0);
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasDestroy(hipblasHandle_t handle) {
  delete handle;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasSetStream(hipblasHandle_t, hipStream_t) {
  return HIPBLAS_STATUS_SUCCESS;
}
hipblasStatus_t hipblasSgemm(hipblasHandle_t handle, hipblasOperation_t op_a,
                             hipblasOperation_t op_b, int m, int n, int k,
                             const float* alpha, const float* a, int lda,
                             const float* b, int ldb, const float* beta,
                             float* c, int ldc);
hipblasStatus_t hipblasSgemmStridedBatched(
    hipblasHandle_t handle, hipblasOperation_t op_a, hipblasOperation_t op_b,
    int m, int n, int k, const float* alpha, const float* a, int lda,
    long long stride_a, const float* b, int ldb, long long stride_b,
    const float* beta, float* c, int ldc, long long stride_c, int count);
