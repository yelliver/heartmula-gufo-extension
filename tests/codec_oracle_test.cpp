// The codec stage by stage against `reference/run_official.py --stages codec`.
// Needs HEARTMULA_CODEC_DIR (the released checkpoint) and
// HEARTMULA_CODEC_ORACLE_DIR (the export); exits 77 (skip) without them.
// Built with ENGINE_ENABLE_HIP it runs on the GPU, else on the CPU operators.
//
// Arguments select stages: condition estimator solve wave decode (default:
// all). Each stage reads upstream's recorded inputs, so errors do not add up;
// decode runs the whole song from codes and recorded noise.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "codec.hpp"
#include "ops.hpp"
#include "tests/support/oracle.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "hip/hip_ops.hpp"
#else
#include "tests/support/cpu_ops.hpp"
#endif

namespace heartmula = gufo::models::heartmula;
namespace fs = std::filesystem;

namespace {

int failures = 0;

using heartmula::testing::ReadNpy;

void Check(const std::string& name, std::span<const float> actual,
           std::span<const float> expected, double limit) {
  failures += !heartmula::testing::Check(name, actual, expected, limit);
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = std::getenv("HEARTMULA_CODEC_DIR");
  const char* oracle = std::getenv("HEARTMULA_CODEC_ORACLE_DIR");
  if (model == nullptr || oracle == nullptr || *model == '\0' ||
      *oracle == '\0') {
    std::cout << "skip: HEARTMULA_CODEC_DIR and HEARTMULA_CODEC_ORACLE_DIR "
                 "are not both set\n";
    return 77;
  }
  const std::set<std::string> known{"condition", "estimator", "solve", "wave",
                                    "decode"};
  std::set<std::string> stages(argv + 1, argv + argc);
  if (!std::ranges::includes(known, stages)) {
    std::cerr << "stages: condition estimator solve wave decode\n";
    return 2;
  }
  if (stages.empty())
    stages = known;

  try {
    const fs::path root(oracle);
    const auto start = std::chrono::steady_clock::now();
    const auto seconds = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           start)
          .count();
    };
#if defined(ENGINE_ENABLE_HIP)
    const auto ops = heartmula::hip::MakeHipOps();
#else
    const auto ops = heartmula::testing::MakeCpuOps();
#endif
    std::string error;
    const auto codec = heartmula::CodecDecoder::Create(*ops, model, &error);
    if (!codec) {
      std::cout << "FAIL " << error << '\n';
      return 1;
    }
    std::cout << "loaded in " << seconds() << " s" << std::endl;

    const auto signed_codes = ReadNpy<std::int32_t>(root / "codec_codes.npy");
    const std::vector<std::uint32_t> codes(signed_codes.begin(),
                                           signed_codes.end());
    const std::size_t frames = codes.size() / 8;
    const std::size_t segments = heartmula::SegmentCount(frames);
    const std::size_t total = frames * heartmula::kSamplesPerCode;
    constexpr int kSteps = heartmula::kDefaultCodecSteps;
    constexpr float kGuidance = heartmula::kDefaultCodecGuidance;
    const auto read = [&](std::size_t segment, const char* name) {
      return ReadNpy<float>(root / ("codec_segment" + std::to_string(segment) +
                                    "_" + name + ".npy"));
    };
    if (fs::exists(root / ("codec_segment" + std::to_string(segments) +
                           "_mu.npy"))) {
      std::cout << "FAIL upstream used more than " << segments << " segments\n";
      return 1;
    }

    for (std::size_t s = 0; s < segments; ++s) {
      const std::string label = "segment " + std::to_string(s) + " ";
      if (stages.contains("condition"))
        Check(label + "condition",
              codec->Condition(codes, frames, s * heartmula::kSegmentHopCodes),
              read(s, "mu"), 1e-5);
      if (stages.contains("estimator"))
        Check(label + "estimator, first step",
              codec->Estimate(read(s, "estimator_input"), kSteps, 0),
              read(s, "estimator_output"), 1e-3);
      if (stages.contains("solve")) {
        std::vector<float> latents;
        const bool done = codec->Solve(
            read(s, "noise"), read(s, "context"),
            s == 0 ? 0 : heartmula::kContextLatents, read(s, "mu"), kSteps,
            kGuidance, {}, &latents);
        Check(label + "latents", latents, read(s, "latents"),
              done ? 1e-2 : -1.0);
      }
      if (stages.contains("wave")) {
        // Upstream decodes the latents with the context put back.
        std::vector<float> latents = read(s, "latents");
        const std::vector<float> context = read(s, "context");
        if (s > 0)
          std::copy_n(context.begin(), heartmula::kContextLatents * 256,
                      latents.begin());
        const std::vector<float> expected = read(s, "wave");
        const std::size_t length = expected.size() / 2;
        const std::size_t samples = std::min(
            total - s * heartmula::kSegmentHopCodes * heartmula::kSamplesPerCode,
            length);
        // Upstream decodes the whole segment; the port stops at the song's
        // end, which must not change a sample before it.
        std::vector<float> cut(expected.begin(),
                               expected.begin() +
                                   static_cast<std::ptrdiff_t>(samples));
        cut.insert(cut.end(),
                   expected.begin() + static_cast<std::ptrdiff_t>(length),
                   expected.begin() +
                       static_cast<std::ptrdiff_t>(length + samples));
        Check(label + "waveform", codec->DecodeWave(latents, samples), cut,
              1e-3);
      }
    }
    if (stages.contains("decode")) {
      std::vector<float> audio;
      const bool done = codec->Decode(
          codes, frames, kSteps, kGuidance,
          [&](std::size_t segment, std::span<float> noise) {
            std::ranges::copy(read(segment, "noise"), noise.begin());
          },
          {}, &audio);
      Check("whole song", audio, ReadNpy<float>(root / "codec_audio.npy"),
            done ? 5e-2 : -1.0);
    }
    std::cout << failures << " failure(s) after " << seconds() << " s\n";
  } catch (const std::exception& exception) {
    std::cout << "FAIL " << exception.what() << '\n';
    return 1;
  }
  return failures == 0 ? 0 : 1;
}
