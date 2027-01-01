#ifndef GUFO_MODELS_HEARTMULA_PROBE_HPP_
#define GUFO_MODELS_HEARTMULA_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::heartmula {

[[nodiscard]] bool ProbeHeartMula(std::string_view model_root);
[[nodiscard]] bool ResolveHeartMulaArtifacts(std::string_view model_root,
                                             std::string* error);

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_PROBE_HPP_
