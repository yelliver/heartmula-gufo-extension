// The language model against `reference/run_official.py --stages lm` or
// `reference/run_tiny_language_model.py`. Needs HEARTMULA_LM_DIR (the
// checkpoint) and HEARTMULA_LM_ORACLE_DIR (the export); exits 77 (skip)
// without them. Built with ENGINE_ENABLE_HIP it runs on the GPU, else on the
// CPU operators.
//
// Every step replays upstream's sampled tokens, so the comparison never
// depends on a random draw.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "config.hpp"
#include "language_model.hpp"
#include "protocol.hpp"
#include "tests/support/oracle.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "hip/hip_ops.hpp"
#else
#include "tests/support/cpu_ops.hpp"
#endif

namespace heartmula = gufo::models::heartmula;
namespace fs = std::filesystem;

namespace {

gufo::json::Value ReadJson(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  return gufo::json::parse(text);
}

}  // namespace

int main() {
  const char* model = std::getenv("HEARTMULA_LM_DIR");
  const char* oracle = std::getenv("HEARTMULA_LM_ORACLE_DIR");
  if (model == nullptr || oracle == nullptr || *model == '\0' ||
      *oracle == '\0') {
    std::cout << "skip: HEARTMULA_LM_DIR and HEARTMULA_LM_ORACLE_DIR are not "
                 "both set\n";
    return 77;
  }
  try {
    const fs::path root(oracle);
    heartmula::LanguageModelConfig config;
    const bool tiny = ReadJson(fs::path(model) / "config.json")
                          .member_str("backbone_flavor") == "tiny-backbone";
    if (tiny) {
      config.backbone = {.layers = 3, .heads = 4, .kv_heads = 2, .hidden = 256,
                         .intermediate = 512, .max_positions = 8192};
      config.decoder = {.layers = 2, .heads = 2, .kv_heads = 1, .hidden = 256,
                        .intermediate = 512, .max_positions = 2048};
    }
    const gufo::json::Value meta = ReadJson(root / "meta.json");
    const gufo::json::Value* settings = meta.find("lm");
    if (settings == nullptr)
      throw std::runtime_error("the export has no language model stage");
    const auto guidance =
        static_cast<float>(settings->member_double("cfg_scale"));
    // Upstream in BF16 rounds every activation; the port does not.
    const double limit =
        settings->member_str("dtype") == "float32" && tiny ? 1e-4 : 5e-2;

    const gufo::json::Value saved = ReadJson(root / "prompt.json");
    heartmula::Prompt prompt;
    for (const auto& id : saved.find("ids")->items())
      prompt.text.push_back(static_cast<std::uint32_t>(id.as_size(0)));
    prompt.style_row = saved.member_size("style_row");

#if defined(ENGINE_ENABLE_HIP)
    const auto ops = heartmula::hip::MakeHipOps();
#else
    const auto ops = heartmula::testing::MakeCpuOps();
#endif
    std::string error;
    const auto lm =
        heartmula::LanguageModel::Create(*ops, model, config, &error);
    if (!lm)
      throw std::runtime_error(error);

    using heartmula::testing::ReadNpy;
    const auto tokens = ReadNpy<std::int32_t>(root / "lm_tokens.npy");
    const std::size_t steps = tokens.size() / config.codebooks;
    const auto start = std::chrono::steady_clock::now();
    lm->Begin(prompt, steps);
    std::vector<float> hidden, logits;
    for (std::size_t step = 0; step < steps; ++step) {
      hidden.insert(hidden.end(), lm->hidden().begin(), lm->hidden().end());
      const auto frame = lm->NextFrame(
          guidance, [&](std::size_t codebook, std::span<const float> guided) {
            logits.insert(logits.end(), guided.begin(), guided.end());
            return static_cast<std::uint32_t>(
                tokens[step * config.codebooks + codebook]);
          });
      if (step + 1 < steps)
        lm->Feed(frame);
    }
    std::cout << steps << " frames after " << prompt.text.size()
              << " prompt rows in "
              << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - start)
                     .count()
              << " s\n";

    int failures = 0;
    const auto check = [&](const char* name, const std::vector<float>& actual,
                           const char* file, double gate) {
      failures += !heartmula::testing::Check(
          name, actual, ReadNpy<float>(root / file), gate);
    };
    check("prompt embeddings", lm->EmbedPrompt(prompt),
          "lm_prompt_embeds.npy", tiny ? 0.0 : 1e-2);
    check("backbone output", hidden, "lm_hidden.npy", limit);
    check("guided logits", logits, "lm_logits.npy", limit);
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& exception) {
    std::cout << "FAIL " << exception.what() << '\n';
    return 1;
  }
}
