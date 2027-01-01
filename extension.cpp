#include <gufo/ext/experimental/audio_generation.hpp>
#include <gufo/ext/registry.hpp>

#include <filesystem>
#include <string>
#include <string_view>

#include "config.hpp"
#include "probe.hpp"

namespace gufo::models::heartmula {

bool ProbeHeartMula(std::string_view model_root) {
  return FindModelDirectory(std::filesystem::path(model_root)).has_value();
}

bool ResolveHeartMulaArtifacts(std::string_view model_root,
                               std::string* error) {
  // The codec and tokenizer directories may come from options, which only
  // reach the runner factory, so only the language model is checked here.
  const auto model = FindModelDirectory(std::filesystem::path(model_root));
  if (!model) {
    if (error != nullptr)
      *error = "not a HeartMuLa model directory: " + std::string(model_root);
    return false;
  }
  return CheckLanguageModelConfig(*model, error);
}

}  // namespace gufo::models::heartmula

void heartmula_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::heartmula;
  (void)registry;
  // The GPU target (provider.cpp) registers the same ID with its factory.
  gufo::ext::experimental::RegisterAudioGenerationProvider({
      .id = "heartmula",
      .probe = &ProbeHeartMula,
      .resolve = &ResolveHeartMulaArtifacts,
      .create = nullptr,
  });
}
