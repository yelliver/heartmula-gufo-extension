#ifndef GUFO_MODELS_HEARTMULA_TESTS_SUPPORT_CPU_OPS_HPP_
#define GUFO_MODELS_HEARTMULA_TESTS_SUPPORT_CPU_OPS_HPP_

#include <memory>

#include "ops.hpp"

namespace gufo::models::heartmula::testing {

/// Straightforward host versions of every operator, the reference of the GPU
/// ones. Matrix products use CBLAS when built with HEARTMULA_CBLAS; without
/// it a whole codec segment is too slow to be useful.
[[nodiscard]] std::unique_ptr<Ops> MakeCpuOps();

}  // namespace gufo::models::heartmula::testing

#endif  // GUFO_MODELS_HEARTMULA_TESTS_SUPPORT_CPU_OPS_HPP_
