// CPU contracts that need no model files: the split pattern, the prompt
// wrapping, the frame budget, and how model directories are found and checked.
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "codec.hpp"
#include "config.hpp"
#include "packed.hpp"
#include "protocol.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

namespace heartmula = gufo::models::heartmula;
namespace fs = std::filesystem;

namespace {

int failures = 0;

void Expect(bool condition, const std::string& message) {
  std::cout << (condition ? "ok   " : "FAIL ") << message << '\n';
  if (!condition)
    ++failures;
}

void TestSplit() {
  using Pieces = std::vector<std::string_view>;
  Expect(heartmula::SplitLlama3("it's 12345") ==
             Pieces{"it", "'s", " ", "123", "45"},
         "digits split in threes, contractions apart");
  Expect(heartmula::SplitLlama3("a  b\n\n c!\n") ==
             Pieces{"a", " ", " b", "\n\n", " c", "!\n"},
         "whitespace runs leave one space to the next word");
  Expect(heartmula::SplitLlama3("").empty(), "no text, no pieces");
}

/// Every finite BF16 value must come back bit for bit, whatever row it is in.
void TestPacking() {
  constexpr std::size_t kInputs = 3072;
  constexpr std::size_t kOutputs = 200;
  std::mt19937 generator(5);
  std::normal_distribution<float> normal(0.0F, 0.02F);
  std::vector<float> values(kInputs * kOutputs);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::size_t row = i / kInputs;
    if (row < 22) {
      // All 65280 finite patterns: largest next to subnormal.
      const auto pattern = static_cast<std::uint32_t>(i * 7919 % 65536);
      values[i] = (pattern & 0x7F80U) == 0x7F80U
                      ? 0.0F
                      : std::bit_cast<float>(pattern << 16U);
    } else if (row > 22) {
      values[i] = normal(generator);
    }
  }
  const auto at = [&](std::size_t o, std::size_t i) {
    return values[o * kInputs + i];
  };
  const std::vector<float> packed =
      heartmula::PackBf16(kInputs, kOutputs, at);
  const heartmula::PackedMatrix view =
      heartmula::PackedView(packed.data(), kInputs, kOutputs);
  const std::vector<float> unpacked = heartmula::Unpack(view);
  std::size_t wrong = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint32_t want = heartmula::RoundToBf16(values[i]);
    // The sign of a zero cannot change a product's sum.
    wrong += (want & 0x7FFFFFFFU) != 0 &&
             want != std::bit_cast<std::uint32_t>(unpacked[i]);
    wrong += (want & 0x7FFFFFFFU) == 0 && unpacked[i] != 0.0F;
  }
  Expect(wrong == 0, "packed weights unpack to the same values");
  const std::uint32_t ordinary = view.starts[kOutputs] - view.starts[23];
  Expect(ordinary < (kOutputs - 23) * 4,
         "ordinary weights have few escapes: " + std::to_string(ordinary));
  const auto throws = [](float value) {
    try {
      (void)heartmula::PackBf16(8, 1, [&](std::size_t, std::size_t) {
        return value;
      });
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  Expect(throws(std::numeric_limits<float>::infinity()) &&
             throws(std::numeric_limits<float>::quiet_NaN()),
         "weights that are not finite are refused");
}

void TestPrompt() {
  Expect(heartmula::WrapTags("Piano,HAPPY") == "<tag>piano,happy</tag>",
         "tags are lowercased and wrapped");
  Expect(heartmula::WrapTags("<TAG>jazz</Tag>") == "<tag>jazz</tag>",
         "wrapped tags stay wrapped once");
  Expect(heartmula::Lowercase("\xCE\x9F\xCE\xA3") == "\xCE\xBF\xCF\x82",
         "a final sigma is lowercased as Python does");
}

void TestFrameBudget() {
  Expect(heartmula::FrameBudget(100, 240.0) == 3000U, "240 s is 3000 frames");
  Expect(heartmula::FrameBudget(100, 0.24) == 3U, "0.24 s is three frames");
  Expect(heartmula::FrameBudget(100, 0.0) == 1U, "never below one frame");
  Expect(heartmula::FrameBudget(8000, 240.0) == 193U,
         "the context bounds the song; the last frame takes no row");
  Expect(heartmula::FrameBudget(8192, 240.0) == 1U, "a full context");
  Expect(!heartmula::FrameBudget(8193, 240.0), "a prompt beyond the context");
}

void TestSegments() {
  // Upstream: ceil((max(frames, 372) - 52) / 320).
  bool same = true;
  for (std::size_t frames = 1; frames <= 8192; ++frames) {
    const std::size_t padded = frames < 372 ? 372 : frames;
    same = same && heartmula::SegmentCount(frames) == (padded - 52 + 319) / 320;
  }
  Expect(same, "songs split into as many segments as upstream's");
}

void TestSampler() {
  // Shares e^0 : e^-1 : e^-2 of the three highest; the rest never drawn.
  const std::vector<float> logits{-9.0F, 1.0F, 3.0F, 0.9F, 2.0F};
  heartmula::TokenSampler sampler({.top_k = 3, .temperature = 1.0F}, 7);
  std::vector<double> counts(logits.size());
  constexpr int kDraws = 20000;
  for (int i = 0; i < kDraws; ++i)
    counts[sampler.Next(logits)] += 1.0 / kDraws;
  const double total = 1.0 + std::exp(-1.0) + std::exp(-2.0);
  Expect(counts[0] == 0.0 && counts[3] == 0.0 &&
             std::abs(counts[2] - 1.0 / total) < 0.02 &&
             std::abs(counts[4] - std::exp(-1.0) / total) < 0.02 &&
             std::abs(counts[1] - std::exp(-2.0) / total) < 0.02,
         "draws follow the softmax of the top k");
  std::vector<float> audio(8197, 0.0F);
  audio[heartmula::kUnusedAudioToken] = 50.0F;
  audio[8193] = 40.0F;
  Expect(sampler.Next(audio) == 8193U,
         "the unused token is never drawn, the end token is");
  heartmula::TokenSampler first({}, 3), second({}, 3);
  bool same = true;
  for (int i = 0; i < 100; ++i)
    same = same && first.Next(logits) == second.Next(logits);
  Expect(same, "a seed repeats its draws");

  std::vector<float> noise(100001);
  heartmula::FillNoise(1, noise);
  double sum = 0.0;
  double square = 0.0;
  for (const float value : noise) {
    sum += value;
    square += double{value} * value;
  }
  const auto size = static_cast<double>(noise.size());
  Expect(std::abs(sum / size) < 0.02 && std::abs(square / size - 1.0) < 0.02,
         "the noise is standard normal");
}

void Write(const fs::path& path, std::string_view text) {
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

constexpr std::string_view kLanguageModel =
    R"({"model_type":"heartmula","backbone_flavor":"llama-3B",)"
    R"("decoder_flavor":"llama-300M","text_vocab_size":128256,)"
    R"("audio_vocab_size":8197,"audio_num_codebooks":8,"muq_dim":512})";
constexpr std::string_view kCodec =
    R"({"model_type":"heartcodec","attention_head_dim":64,"causal":true,)"
    R"("codebook_dim":32,"codebook_size":8192,"default_kernel_size":7,)"
    R"("delay_kernel_size":5,"dim":512,"in_channels":1024,"init_channel":64,)"
    R"("latent_hidden_dim":128,"norm_type":"ada_norm_single",)"
    R"("num_attention_heads":24,"num_bands":1,"num_layers":24,)"
    R"("num_layers_2":6,"num_quantizers":8,"num_samples":2,)"
    R"("out_channels":256,"res_kernel_size":7,"sample_rate":48000,)"
    R"("upsample_factors":[5,4,4,4,3],"upsample_kernel_sizes":[10,8,8,8,6],)"
    R"("use_cosine_sim":false})";
constexpr std::string_view kGeneration =
    R"({"text_bos_id":128000,"text_eos_id":128001,"audio_eos_id":8193,)"
    R"("empty_id":0})";

void WriteCheckpoint(const fs::path& root, std::string_view config) {
  Write(root / "config.json", config);
  Write(root / "model.safetensors.index.json", "{}");
}

void WriteTokenizer(const fs::path& root) {
  Write(root / "tokenizer.json", "{}");
  Write(root / "gen_config.json", kGeneration);
}

void TestDirectories(const fs::path& scratch) {
  std::string error;
  // `gufo model install`: the components inside the model directory.
  const fs::path installed = scratch / "store" / "heartmula-3b";
  WriteCheckpoint(installed, kLanguageModel);
  Expect(!heartmula::ResolveModelPaths(installed, {}, {}, &error) &&
             error.find("--heartcodec-model") != std::string::npos,
         "a missing codec names its option");
  WriteCheckpoint(installed / "codec", kCodec);
  Expect(!heartmula::ResolveModelPaths(installed, {}, {}, &error) &&
             error.find("--heartmula-tokenizer") != std::string::npos,
         "a missing tokenizer names its option");
  WriteTokenizer(installed / "tokenizer");
  auto paths = heartmula::ResolveModelPaths(installed, {}, {}, &error);
  Expect(paths && paths->codec.filename() == "codec" &&
             paths->tokenizer.filename() == "tokenizer",
         "an installed model holds its components");
  Expect(heartmula::ResolveModelPaths(installed / "", {}, {}, &error)
             .has_value(),
         "a trailing separator changes nothing");

  // Upstream's ckpt directory, named itself or by its language model.
  const fs::path ckpt = scratch / "ckpt";
  WriteCheckpoint(ckpt / "HeartMuLa-oss-3B", kLanguageModel);
  WriteCheckpoint(ckpt / "HeartCodec-oss", kCodec);
  WriteTokenizer(ckpt);
  Write(ckpt / "config.json", kGeneration);
  for (const fs::path& root : {ckpt, ckpt / "HeartMuLa-oss-3B"}) {
    paths = heartmula::ResolveModelPaths(root, {}, {}, &error);
    Expect(paths && paths->model.filename() == "HeartMuLa-oss-3B" &&
               paths->codec.filename() == "HeartCodec-oss" &&
               fs::equivalent(paths->tokenizer, ckpt),
           "upstream's ckpt layout, from " + root.filename().string());
  }
  Expect(!heartmula::ResolveModelPaths(ckpt, ckpt, {}, &error) &&
             error.find("not a HeartCodec directory") != std::string::npos,
         "a wrong codec option is an error, not a fallback");
  Expect(!heartmula::FindModelDirectory(ckpt / "HeartCodec-oss"),
         "the codec is not a language model");

  Expect(heartmula::CheckLanguageModelConfig(installed, &error) &&
             heartmula::CheckCodecConfig(installed / "codec", &error) &&
             heartmula::CheckGenerationConfig(installed / "tokenizer", &error),
         "the released configs pass");
  std::string changed(kLanguageModel);
  changed.replace(changed.find("llama-3B"), 8, "llama-7B");
  Write(scratch / "7b" / "config.json", changed);
  Expect(!heartmula::CheckLanguageModelConfig(scratch / "7b", &error) &&
             error.find("llama-7B") != std::string::npos,
         "another flavor is refused by name");
  changed = kCodec;
  changed.replace(changed.find("[5,4"), 4, "[4,5");
  Write(scratch / "codec" / "config.json", changed);
  Expect(!heartmula::CheckCodecConfig(scratch / "codec", &error) &&
             error.find("upsample_factors") != std::string::npos,
         "another codec shape is refused by field");
}

}  // namespace

int main() {
  TestSplit();
  TestPacking();
  TestPrompt();
  TestFrameBudget();
  TestSegments();
  TestSampler();
  const fs::path scratch =
      fs::temp_directory_path() /
      ("heartmula_cpu_test_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  TestDirectories(scratch);
  std::error_code ignored;
  fs::remove_all(scratch, ignored);
  std::cout << failures << " failure(s)\n";
  return failures == 0 ? 0 : 1;
}
