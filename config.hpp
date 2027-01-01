#ifndef GUFO_MODELS_HEARTMULA_CONFIG_HPP_
#define GUFO_MODELS_HEARTMULA_CONFIG_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace gufo::models::heartmula {

/// One torchtune Llama 3.2 stack without its embedding and output head.
struct LlamaConfig {
  std::size_t layers;
  std::size_t heads;
  std::size_t kv_heads;
  std::size_t hidden{3072};
  std::size_t intermediate{8192};
  std::size_t max_positions;
  float norm_epsilon{1e-5F};
  /// Llama 3 scaled RoPE.
  float rope_base{500000.0F};
  float rope_scale{32.0F};
};

/// The released HeartMuLa 3B; config.json names only the two flavors, so the
/// shapes behind them are upstream's `FLAVORS` table.
struct LanguageModelConfig {
  /// `llama-3B`: one step per 80 ms audio frame.
  LlamaConfig backbone{
      .layers = 28, .heads = 24, .kv_heads = 8, .max_positions = 8192};
  /// `llama-300M`: codebooks 1..7 of one frame, its cache reset every frame.
  LlamaConfig decoder{
      .layers = 3, .heads = 8, .kv_heads = 4, .max_positions = 2048};
  std::size_t text_vocabulary{128256};
  /// Rows per codebook: 8192 codes and the audio special tokens.
  std::size_t audio_vocabulary{8197};
  std::size_t codebooks{8};
  /// Width of the unused reference-audio embedding (`muq_linear` input).
  std::size_t style_dim{512};
};

/// The HeartCodec decoder: RVQ codes at 12.5 Hz to flow-matching latents at
/// 25 Hz to 48 kHz audio.
struct CodecConfig {
  std::size_t condition_dim{512};
  std::size_t codebook_size{8192};
  std::size_t codebook_dim{32};
  std::size_t codebooks{8};
  /// The latent of both channels; each channel owns half of it.
  std::size_t latent_dim{256};
  std::size_t channel_latent_dim{128};
  std::size_t estimator_input_dim{1024};
  std::size_t estimator_heads{24};
  std::size_t estimator_head_dim{64};
  /// Blocks of width heads * head_dim, then blocks of twice that width.
  std::size_t estimator_layers{24};
  std::size_t estimator_wide_layers{6};
  std::size_t waveform_channels{64};
  std::array<std::size_t, 5> upsample_factors{5, 4, 4, 4, 3};
  std::array<std::size_t, 5> upsample_kernels{10, 8, 8, 8, 6};
  /// Sample repetition of the last stage.
  std::size_t waveform_repeat{2};
  std::uint32_t sample_rate{48000};
};

/// Token ids of gen_config.json.
inline constexpr std::uint32_t kTextBos = 128000;
inline constexpr std::uint32_t kTextEos = 128001;
/// Any codebook at or above this id ends the song.
inline constexpr std::uint32_t kAudioEos = 8193;
/// The one audio id between the codes and the end tokens.
inline constexpr std::uint32_t kUnusedAudioToken = 8192;
inline constexpr std::uint32_t kEmptyToken = 0;

/// Audio frames per second.
inline constexpr double kFrameRate = 12.5;

/// The three directories a song needs.
struct ModelPaths {
  std::filesystem::path model;
  std::filesystem::path codec;
  std::filesystem::path tokenizer;
};

/// The language model directory `root` names: `root` itself, or its
/// `HeartMuLa-oss-3B` when `root` is upstream's `ckpt` layout. Reads only
/// config.json.
[[nodiscard]] std::optional<std::filesystem::path> FindModelDirectory(
    const std::filesystem::path& root);

/// Finds the codec and tokenizer beside the language model: `codec/` and
/// `tokenizer/` inside it (`gufo model install`), or siblings under their
/// Hugging Face or upstream `ckpt` names. Non-empty roots (options) win.
[[nodiscard]] std::optional<ModelPaths> ResolveModelPaths(
    const std::filesystem::path& root, const std::filesystem::path& codec_root,
    const std::filesystem::path& tokenizer_root, std::string* error);

/// Each fails on anything but the released shape or token ids.
[[nodiscard]] bool CheckLanguageModelConfig(const std::filesystem::path& root,
                                            std::string* error);
[[nodiscard]] bool CheckCodecConfig(const std::filesystem::path& root,
                                    std::string* error);
[[nodiscard]] bool CheckGenerationConfig(const std::filesystem::path& root,
                                         std::string* error);

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_CONFIG_HPP_
