// The planned FP32 products hip_ops.cpp makes, over the emulated hipBLAS.
#pragma once
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

enum hipDataType { HIP_R_32F, HIP_R_16BF };
enum hipblasComputeType_t { HIPBLAS_COMPUTE_32F };
enum hipblasLtMatmulDescAttributes_t { HIPBLASLT_MATMUL_DESC_TRANSA };
enum hipblasLtMatmulPreferenceAttributes_t {
  HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
};
struct LtLayout {
  hipDataType type;
  std::int64_t rows, cols, pitch;
};
using hipblasLtHandle_t = int*;
using hipblasLtMatmulDesc_t = hipblasOperation_t*;
using hipblasLtMatrixLayout_t = LtLayout*;
using hipblasLtMatmulPreference_t = int*;
struct hipblasLtMatmulAlgo_t {};
struct hipblasLtMatmulHeuristicResult_t {
  hipblasLtMatmulAlgo_t algo;
  std::size_t workspaceSize;
  hipblasStatus_t state;
};

inline hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t* handle) {
  *handle = new int(0);
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtDestroy(hipblasLtHandle_t handle) {
  delete handle;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t* desc,
                                                 hipblasComputeType_t,
                                                 hipDataType) {
  *desc = new hipblasOperation_t(HIPBLAS_OP_N);
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmulDescDestroy(hipblasLtMatmulDesc_t desc) {
  delete desc;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmulDescSetAttribute(
    hipblasLtMatmulDesc_t desc, hipblasLtMatmulDescAttributes_t,
    const void* value, std::size_t) {
  *desc = *static_cast<const hipblasOperation_t*>(value);
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatrixLayoutCreate(
    hipblasLtMatrixLayout_t* layout, hipDataType type, std::int64_t rows,
    std::int64_t cols, std::int64_t pitch) {
  *layout = new LtLayout{type, rows, cols, pitch};
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatrixLayoutDestroy(
    hipblasLtMatrixLayout_t layout) {
  delete layout;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmulPreferenceCreate(
    hipblasLtMatmulPreference_t* preference) {
  *preference = new int(0);
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmulPreferenceDestroy(
    hipblasLtMatmulPreference_t preference) {
  delete preference;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmulPreferenceSetAttribute(
    hipblasLtMatmulPreference_t, hipblasLtMatmulPreferenceAttributes_t,
    const void*, std::size_t) {
  return HIPBLAS_STATUS_SUCCESS;
}
/// Every shape has every plan, so a test takes the planned path.
inline hipblasStatus_t hipblasLtMatmulAlgoGetHeuristic(
    hipblasLtHandle_t, hipblasLtMatmulDesc_t, hipblasLtMatrixLayout_t,
    hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t, hipblasLtMatrixLayout_t,
    hipblasLtMatmulPreference_t, int wanted,
    hipblasLtMatmulHeuristicResult_t* results, int* count) {
  for (int i = 0; i < wanted; ++i)
    results[i] = {{}, 0, HIPBLAS_STATUS_SUCCESS};
  *count = wanted;
  return HIPBLAS_STATUS_SUCCESS;
}
inline hipblasStatus_t hipblasLtMatmul(
    hipblasLtHandle_t, hipblasLtMatmulDesc_t desc, const void* alpha,
    const void* a, hipblasLtMatrixLayout_t a_layout, const void* b,
    hipblasLtMatrixLayout_t b_layout, const void* beta, const void*,
    hipblasLtMatrixLayout_t, void* c, hipblasLtMatrixLayout_t c_layout,
    const hipblasLtMatmulAlgo_t*, void*, std::size_t, hipStream_t) {
  if (a_layout->type != HIP_R_32F || b_layout->type != HIP_R_32F ||
      c_layout->type != HIP_R_32F || *desc != HIPBLAS_OP_T ||
      a_layout->rows != b_layout->rows || a_layout->cols != c_layout->rows ||
      b_layout->cols != c_layout->cols)
    throw std::runtime_error("the emulation has no such planned product");
  return hipblasSgemm(
      nullptr, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(c_layout->rows),
      static_cast<int>(c_layout->cols), static_cast<int>(a_layout->rows),
      static_cast<const float*>(alpha), static_cast<const float*>(a),
      static_cast<int>(a_layout->pitch), static_cast<const float*>(b),
      static_cast<int>(b_layout->pitch), static_cast<const float*>(beta),
      static_cast<float*>(c), static_cast<int>(c_layout->pitch));
}
