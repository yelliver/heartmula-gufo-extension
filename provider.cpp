#include <gufo/ext/device_probe.hpp>
#include <gufo/ext/experimental/audio_generation.hpp>
#include <gufo/ext/generated/heartmula_constants.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/memory_need.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "codec.hpp"
#include "config.hpp"
#include "hip/hip_ops.hpp"
#include "language_model.hpp"
#include "probe.hpp"
#include "protocol.hpp"
#include "sampler.hpp"
#include "tokenizer.hpp"

namespace gufo::models::heartmula {
namespace {

namespace experimental = ext::experimental;
using Clock = std::chrono::steady_clock;

/// Upstream's default length limit; the context would allow more.
constexpr double kMaxSeconds = 240.0;
constexpr float kDefaultGuidance = 1.5F;
constexpr int kMaxCodecSteps = 100;

double Milliseconds(Clock::time_point since) {
  return std::chrono::duration<double, std::milli>(Clock::now() - since)
      .count();
}

/// The device-global use in MiB, or a negative value when the runtime does
/// not answer. gufo logs it once at the load; a request reports it beside
/// its telemetry, which a separate process cannot read on Windows.
double DeviceUsedMib() {
  std::size_t free = 0, total = 0;
  if (hipMemGetInfo(&free, &total) != hipSuccess)
    return -1.0;
  return static_cast<double>((total - free) / (1024 * 1024));
}

/// The floats `PackBf16` holds for an `[outputs][inputs]` matrix: the packed
/// words, the row bases and the escape bounds. The escapes the few too-small
/// values keep beside their row are not counted.
constexpr std::uint64_t PackedFloats(std::size_t inputs, std::size_t outputs) {
  return outputs * (inputs / 8 * 3 + 3) + 2;
}

/// The device floats one Llama stack holds at the load: its packed weights,
/// norm scales and rope table. The embedding tables stay in the mapped files.
std::uint64_t StackFloats(const LlamaConfig& config) {
  const std::size_t hidden = config.hidden;
  const std::size_t kv = hidden / config.heads * config.kv_heads;
  std::uint64_t floats = 0;
  for (std::size_t layer = 0; layer < config.layers; ++layer) {
    floats += 2 * PackedFloats(hidden, hidden) +  // q, output
              2 * PackedFloats(hidden, kv) +      // k, v
              2 * PackedFloats(hidden, config.intermediate) +  // gate, up
              PackedFloats(config.intermediate, hidden) +      // down
              2 * hidden;                                     // the norms
  }
  return floats + hidden + config.max_positions * hidden / config.heads / 2 * 2;
}

/// Reports what the load will hold, and what a default request takes on top. Files that cannot be used are left to the load,
/// which gives the reason. Weights and buffers are computed from the
/// validated configs and the codec's index; sub-MiB tables are left out.
void AnnounceNeed(const std::filesystem::path& codec_root) {
  const LanguageModelConfig language;
  const CodecConfig codec;
  std::uint64_t codec_weights = 0;
  try {
    // The codec uploads its whole FP32 checkpoint, windowed convolutions and
    // all; the codebook tables stay in the mapped file like the LM's
    // embeddings.
    std::ifstream input(codec_root / "model.safetensors.index.json");
    std::string text{std::istreambuf_iterator<char>(input), {}};
    const auto index = json::parse(text);
    const auto* metadata = index.find("metadata");
    const auto* total =
        metadata != nullptr ? metadata->find("total_size") : nullptr;
    if (total == nullptr || !total->is_number())
      return;
    codec_weights =
        static_cast<std::uint64_t>(total->as_double()) -
        codec.codebooks * codec.codebook_size * codec.codebook_dim *
            sizeof(float);
  } catch (const std::exception&) {
    return;
  }
  const std::uint64_t language_weights =
      StackFloats(language.backbone) + StackFloats(language.decoder) +
      PackedFloats(language.backbone.hidden,
                   language.backbone.hidden) +  // projection
      PackedFloats(language.backbone.hidden,
                   language.audio_vocabulary) * language.codebooks;
  // The codec's solver buffers, allocated at the load and reused per segment.
  const std::size_t rows = 2 * kSegmentLatents;
  const std::size_t narrow = codec.estimator_heads * codec.estimator_head_dim;
  const std::size_t wide = 2 * narrow;
  const std::uint64_t flow_buffers =
      static_cast<std::uint64_t>(rows) *
      (codec.estimator_input_dim + 3 * wide + narrow + 5 * wide +
       2 * wide * 8 / 3) *
      sizeof(float);
  // The waveform decoder's segment buffers. Every level at least doubles its
  // rows and halves its channels, so the last level bounds them; the overlap
  // margins and the latent stage are left out.
  std::size_t channels =
      codec.waveform_channels << codec.upsample_factors.size();
  std::size_t wave_rows = kSegmentLatents;
  std::size_t largest = 0;
  for (const std::size_t factor : codec.upsample_factors) {
    channels /= 2;
    wave_rows *= factor;
    largest = std::max(largest, wave_rows * channels);
  }
  const std::uint64_t wave_buffers =
      2 * wave_rows * codec.waveform_repeat * channels + 2 * largest;
  // The decoder cache the load reserves, and the LM's logits and shift.
  const std::uint64_t load_buffers =
      language.decoder.layers * 2 * language.codebooks *
          language.decoder.hidden / language.decoder.heads *
          language.decoder.kv_heads * 2 * sizeof(float) +
      (2 * language.audio_vocabulary + language.backbone.hidden) *
          sizeof(float);
  // A default request: the backbone cache for the longest song, which is
  // reserved before the model decides to end earlier, and the prompt's scratch
  // rows. The codec reuses the buffers of the load.
  constexpr std::size_t kUsualPromptRows = 512;
  const std::size_t positions =
      static_cast<std::size_t>(kMaxSeconds * kFrameRate) + kUsualPromptRows;
  const std::uint64_t request =
      language.backbone.layers * 2 * positions *
          language.backbone.hidden / language.backbone.heads *
          language.backbone.kv_heads * 2 * sizeof(float) +
      2 * kUsualPromptRows *
          (5 * language.backbone.hidden +
           2 * language.backbone.intermediate) *
          sizeof(float);
  ext::AnnounceNeed({.weight_bytes = language_weights * sizeof(float) +
                                     codec_weights,
                     .buffer_bytes = flow_buffers + wave_buffers +
                                     load_buffers,
                     .later_bytes = request});
}

experimental::MediaRequestOptions RequestOptions() {
  return {{.name = "top_k",
           .type = ext::OptionType::kInteger,
           .commands = {},
           .help = "audio tokens each draw chooses from (default 50)"},
          {.name = "temperature",
           .type = ext::OptionType::kNumber,
           .commands = {},
           .help = "sampling temperature (default 1.0)"}};
}

bool ParseSampling(const ext::ParsedOptions& options, Sampling* sampling,
                   std::string* field, std::string* error) {
  if (const auto* top_k = ext::FindOption<std::int64_t>(options, "top_k")) {
    if (*top_k < 1 || *top_k > 8192) {
      *field = "gufo.top_k";
      *error = "gufo.top_k must be in [1, 8192]";
      return false;
    }
    sampling->top_k = static_cast<std::size_t>(*top_k);
  }
  if (const auto* value = ext::FindOption<double>(options, "temperature")) {
    if (!(*value >= 0.01 && *value <= 10.0)) {
      *field = "gufo.temperature";
      *error = "gufo.temperature must be in [0.01, 10]";
      return false;
    }
    sampling->temperature = static_cast<float>(*value);
  }
  return true;
}

class HeartMulaRunner final : public experimental::AudioGenerationRunner {
public:
  HeartMulaRunner(std::unique_ptr<Ops> ops,
                  std::unique_ptr<TextTokenizer> tokenizer,
                  std::unique_ptr<LanguageModel> model,
                  std::unique_ptr<CodecDecoder> codec)
      : ops_(std::move(ops)),
        tokenizer_(std::move(tokenizer)),
        model_(std::move(model)),
        codec_(std::move(codec)) {}

  experimental::AudioGenerationCapabilities Capabilities() const override {
    experimental::AudioGenerationCapabilities capabilities;
    capabilities.music = true;
    capabilities.prompt = experimental::MediaSupport::kRequired;
    capabilities.lyrics = experimental::MediaSupport::kOptional;
    capabilities.guidance = true;
    capabilities.steps = true;
    capabilities.seed = true;
    capabilities.duration = experimental::AudioDurationControl::kMaximum;
    capabilities.max_seconds = kMaxSeconds;
    capabilities.request_options = RequestOptions();
    return capabilities;
  }

  bool ValidateRequest(const experimental::AudioGenerationRequest& request,
                       std::string* field, std::string* error) const override {
    std::string ignored_field;
    std::string ignored_error;
    if (field == nullptr)
      field = &ignored_field;
    if (error == nullptr)
      error = &ignored_error;
    Sampling sampling;
    if (!ParseSampling(request.options, &sampling, field, error))
      return false;
    if (request.guidance &&
        !(*request.guidance >= 1.0F && *request.guidance <= 20.0F)) {
      *field = "guidance";
      *error = "guidance must be in [1, 20]";
      return false;
    }
    if (request.steps &&
        (*request.steps < 1 || *request.steps > kMaxCodecSteps)) {
      *field = "steps";
      *error = "steps must be in [1, 100]";
      return false;
    }
    // Before tokenizing, whose cost grows with the square of a word's length.
    // No lyrics of 8192 tokens come near this.
    constexpr std::size_t kMaxBytes = 65536;
    const bool too_long =
        request.prompt.size() + request.lyrics.size() > kMaxBytes ||
        !FrameBudget(BuildPrompt(*tokenizer_, request.prompt, request.lyrics)
                         .text.size(),
                     kMaxSeconds);
    if (too_long) {
      *field = "lyrics";
      *error = "prompt and lyrics exceed the model's 8192-token context";
      return false;
    }
    return true;
  }

  std::uint32_t SampleRate() const override {
    return CodecConfig{}.sample_rate;
  }
  std::uint32_t Channels() const override { return 2; }
  std::string ModelId() const override { return "heartmula-3b"; }
  /// True after a failure left the device unusable; gufo then stops sending
  /// work and shuts the server down.
  bool DeviceLost() const override { return device_lost_.load(); }

  bool Generate(const experimental::AudioGenerationRequest& request,
                const ext::CancellationCheck& is_cancelled,
                const experimental::MediaProgress& progress,
                experimental::AudioGenerationResult* result,
                std::string* error) override {
    try {
      return Run(request, is_cancelled, progress, result, error);
    } catch (const std::exception& exception) {
      *error = exception.what();
      // Any failure may come from a lost device; its message does not say.
      if (!probe_.WaitUsable(std::chrono::seconds(5), "heartmula"))
        device_lost_ = true;
      return false;
    }
  }

private:
  bool Run(const experimental::AudioGenerationRequest& request,
           const ext::CancellationCheck& is_cancelled,
           const experimental::MediaProgress& progress,
           experimental::AudioGenerationResult* result, std::string* error) {
    const auto start = Clock::now();
    std::string field;
    Sampling sampling;
    if (!ParseSampling(request.options, &sampling, &field, error))
      return false;
    const std::uint64_t seed = request.seed.value_or(0);
    const float guidance = request.guidance.value_or(kDefaultGuidance);
    const int steps = request.steps.value_or(kDefaultCodecSteps);
    const auto report = [&](std::string_view phase, std::size_t completed,
                            std::size_t total) {
      if ((is_cancelled && is_cancelled()) ||
          (progress && !progress(phase, completed, total))) {
        *error = "cancelled";
        return false;
      }
      return true;
    };

    // 1. The song as audio tokens.
    const Prompt prompt =
        BuildPrompt(*tokenizer_, request.prompt, request.lyrics);
    const auto budget = FrameBudget(
        prompt.text.size(), std::min(request.duration_seconds.value_or(
                                         kMaxSeconds),
                                     kMaxSeconds));
    if (!budget) {
      *error = "prompt and lyrics exceed the model's 8192-token context";
      return false;
    }
    TokenSampler sampler(sampling, seed);
    std::vector<std::vector<std::uint32_t>> song;
    bool ended = false;
    model_->Begin(prompt, *budget);
    const double prompt_ms = Milliseconds(start);
    json::Value telemetry = json::Value::object();
    const auto add_profile = [&](const char* name) {
      if (const std::string profile = ops_->TakeProfile(); !profile.empty())
        telemetry[name] = json::parse(profile);
    };
    add_profile("prompt_profile");
    while (true) {
      auto frame = model_->NextFrame(
          guidance, [&](std::size_t, std::span<const float> logits) {
            return sampler.Next(logits);
          });
      ended = std::ranges::any_of(
          frame, [](std::uint32_t token) { return token >= kAudioEos; });
      if (ended)
        break;
      song.push_back(std::move(frame));
      if (!report("tokens", song.size(), *budget))
        return false;
      if (song.size() == *budget)
        break;
      model_->Feed(song.back());
    }
    const double tokens_ms = Milliseconds(start) - prompt_ms;
    add_profile("tokens_profile");
    if (song.empty()) {
      *error = "the model ended the song before any music";
      return false;
    }

    // 2. The waveform.
    const auto codec_start = Clock::now();
    const std::size_t frames = song.size();
    const std::size_t codebooks = song.front().size();
    std::vector<std::uint32_t> codes(codebooks * frames);
    for (std::size_t t = 0; t < frames; ++t)
      for (std::size_t c = 0; c < codebooks; ++c)
        codes[c * frames + t] = song[t][c];
    std::vector<float> planar;
    if (!codec_->Decode(
            codes, frames, steps, kDefaultCodecGuidance,
            [&](std::size_t segment, std::span<float> noise) {
              FillNoise(seed + 0x9E3779B97F4A7C15ULL * (segment + 1), noise);
            },
            [&](std::size_t completed, std::size_t total) {
              return report("decode", completed, total);
            },
            &planar))
      return false;
    const double codec_ms = Milliseconds(codec_start);
    add_profile("codec_profile");

    const std::size_t samples = planar.size() / 2;
    std::vector<float> audio(planar.size());
    for (std::size_t i = 0; i < samples; ++i)
      for (std::size_t channel = 0; channel < 2; ++channel)
        audio[2 * i + channel] =
            std::clamp(planar[channel * samples + i], -1.0F, 1.0F);
    result->audio.sample_rate = SampleRate();
    result->audio.channels = 2;
    result->audio.samples = std::move(audio);
    result->finish = ended ? experimental::AudioGenerationFinish::kComplete
                           : experimental::AudioGenerationFinish::kTruncated;
    result->seed = seed;

    telemetry["prompt_tokens"] = prompt.text.size();
    telemetry["prompt_ms"] = prompt_ms;
    telemetry["audio_frames"] = frames;
    telemetry["tokens_ms"] = tokens_ms;
    telemetry["codec_ms"] = codec_ms;
    telemetry["audio_seconds"] = static_cast<double>(frames) / kFrameRate;
    const double used_mib = DeviceUsedMib();
    if (used_mib >= 0.0)
      telemetry["device_used_mib"] = used_mib;
    telemetry["total_ms"] = Milliseconds(start);
    result->telemetry_json = telemetry.dump();
    return true;
  }

  // The models release their memory through `ops_`, so it goes last.
  std::unique_ptr<Ops> ops_;
  std::unique_ptr<TextTokenizer> tokenizer_;
  std::unique_ptr<LanguageModel> model_;
  std::unique_ptr<CodecDecoder> codec_;
  ext::DeviceProbe probe_;
  std::atomic<bool> device_lost_{false};
};

std::filesystem::path PathOption(const ext::ParsedOptions& options,
                                 const char* name) {
  const std::string* value = ext::FindOption<std::string>(options, name);
  return value != nullptr ? std::filesystem::path(*value)
                          : std::filesystem::path();
}

std::unique_ptr<experimental::AudioGenerationRunner> CreateHeartMulaRunner(
    const experimental::AudioGenerationRunnerOptions& options,
    std::string* error) {
  const auto paths =
      ResolveModelPaths(options.model_root,
                        PathOption(options.options, "--heartcodec-model"),
                        PathOption(options.options, "--heartmula-tokenizer"),
                        error);
  if (!paths || !CheckLanguageModelConfig(paths->model, error) ||
      !CheckCodecConfig(paths->codec, error) ||
      !CheckGenerationConfig(paths->tokenizer, error))
    return nullptr;
  AnnounceNeed(paths->codec);
  auto tokenizer =
      TextTokenizer::Load(paths->tokenizer / "tokenizer.json", error);
  if (!tokenizer)
    return nullptr;
  try {
    auto ops = hip::MakeHipOps();
    auto model =
        LanguageModel::Create(*ops, paths->model, LanguageModelConfig{}, error);
    if (!model)
      return nullptr;
    auto codec = CodecDecoder::Create(*ops, paths->codec, error);
    if (!codec)
      return nullptr;
    return std::make_unique<HeartMulaRunner>(std::move(ops),
                                             std::move(tokenizer),
                                             std::move(model),
                                             std::move(codec));
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = exception.what();
    return nullptr;
  }
}

}  // namespace
}  // namespace gufo::models::heartmula

void heartmula_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_heartmula::kProvider_heartmula);
  using namespace gufo::models::heartmula;
  gufo::ext::experimental::RegisterAudioGenerationProvider({
      .id = "heartmula",
      .probe = &ProbeHeartMula,
      .resolve = &ResolveHeartMulaArtifacts,
      .create = &CreateHeartMulaRunner,
  });
}
