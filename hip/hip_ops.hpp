#ifndef GUFO_MODELS_HEARTMULA_HIP_HIP_OPS_HPP_
#define GUFO_MODELS_HEARTMULA_HIP_HIP_OPS_HPP_

#include <memory>

#include "ops.hpp"

namespace gufo::models::heartmula::hip {

/// The operators on the current HIP device, in one stream: matrix products
/// through hipBLAS, the others in kernels.hip. Throws std::runtime_error when
/// the device cannot be used.
[[nodiscard]] std::unique_ptr<Ops> MakeHipOps();

}  // namespace gufo::models::heartmula::hip

#endif  // GUFO_MODELS_HEARTMULA_HIP_HIP_OPS_HPP_
