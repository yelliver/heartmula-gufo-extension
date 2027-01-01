#include "config.hpp"

#include <fstream>
#include <gufo/ext/json.hpp>
#include <initializer_list>
#include <iterator>
#include <span>
#include <system_error>
#include <utility>

namespace gufo::models::heartmula {
namespace {

std::optional<json::Value> ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return std::nullopt;
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  try {
    json::Value value = json::parse(text);
    if (!value.is_object())
      return std::nullopt;
    return value;
  } catch (...) {
    return std::nullopt;
  }
}

bool IsFile(const std::filesystem::path& path) {
  std::error_code error;
  return std::filesystem::is_regular_file(path, error);
}

bool Fail(std::string* error, std::string message) {
  if (error != nullptr)
    *error = std::move(message);
  return false;
}

/// A sharded checkpoint of this model type.
bool IsCheckpoint(const std::filesystem::path& root, const char* model_type) {
  const auto config = ReadJson(root / "config.json");
  return config && config->member_str("model_type") == model_type &&
         IsFile(root / "model.safetensors.index.json");
}

bool IsTokenizerDirectory(const std::filesystem::path& root) {
  return IsFile(root / "tokenizer.json") && IsFile(root / "gen_config.json");
}

struct Size {
  const char* key;
  std::size_t value;
};

/// The first of `sizes` that `config` does not hold, or null.
const char* FirstMismatch(const json::Value& config,
                          std::initializer_list<Size> sizes) {
  for (const Size& size : sizes) {
    if (config.member_size(size.key, ~std::size_t{0}) != size.value)
      return size.key;
  }
  return nullptr;
}

bool HoldsSizes(const json::Value& config, const char* key,
                std::span<const std::size_t> expected) {
  const json::Value* array = config.find(key);
  if (array == nullptr || !array->is_array() ||
      array->size() != expected.size())
    return false;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (array->items()[i].as_size(0) != expected[i])
      return false;
  }
  return true;
}

template<typename Predicate>
std::filesystem::path FirstMatch(
    std::initializer_list<std::filesystem::path> candidates,
    Predicate predicate) {
  for (const auto& candidate : candidates) {
    if (predicate(candidate))
      return candidate;
  }
  return {};
}

}  // namespace

std::optional<std::filesystem::path> FindModelDirectory(
    const std::filesystem::path& root) {
  for (const auto& candidate : {root, root / "HeartMuLa-oss-3B"}) {
    if (IsCheckpoint(candidate, "heartmula"))
      return candidate;
  }
  return std::nullopt;
}

std::optional<ModelPaths> ResolveModelPaths(
    const std::filesystem::path& root, const std::filesystem::path& codec_root,
    const std::filesystem::path& tokenizer_root, std::string* error) {
  const auto model = FindModelDirectory(root);
  if (!model) {
    Fail(error, "not a HeartMuLa model directory: " + root.string());
    return std::nullopt;
  }
  // Absolute, so "." has siblings too; "dir/" has an empty filename, and its
  // parent_path() is "dir" itself.
  std::filesystem::path base =
      std::filesystem::absolute(*model).lexically_normal();
  if (!base.has_filename())
    base = base.parent_path();
  const std::filesystem::path beside = base.parent_path();
  ModelPaths paths{*model, codec_root, tokenizer_root};

  const auto is_codec = [](const std::filesystem::path& path) {
    return IsCheckpoint(path, "heartcodec");
  };
  if (paths.codec.empty())
    paths.codec = FirstMatch({base / "codec",
                              beside / "HeartCodec-oss-20260123",
                              beside / "HeartCodec-oss"},
                             is_codec);
  if (paths.codec.empty() || !is_codec(paths.codec)) {
    Fail(error, (codec_root.empty()
                     ? "no HeartCodec decoder in or beside " + base.string()
                     : "not a HeartCodec directory: " + codec_root.string()) +
                    "; pass --heartcodec-model DIR");
    return std::nullopt;
  }

  if (paths.tokenizer.empty())
    paths.tokenizer =
        FirstMatch({base / "tokenizer", beside / "HeartMuLaGen", beside},
                   IsTokenizerDirectory);
  if (paths.tokenizer.empty() || !IsTokenizerDirectory(paths.tokenizer)) {
    Fail(error,
         (tokenizer_root.empty()
              ? "no tokenizer.json and gen_config.json in or beside " +
                    base.string()
              : "no tokenizer.json and gen_config.json in " +
                    tokenizer_root.string()) +
             "; pass --heartmula-tokenizer DIR");
    return std::nullopt;
  }
  return paths;
}

bool CheckLanguageModelConfig(const std::filesystem::path& root,
                              std::string* error) {
  const auto value = ReadJson(root / "config.json");
  if (!value || value->member_str("model_type") != "heartmula")
    return Fail(error, "invalid HeartMuLa config.json");
  if (value->member_str("backbone_flavor") != "llama-3B" ||
      value->member_str("decoder_flavor") != "llama-300M")
    return Fail(error, "unsupported HeartMuLa flavor \"" +
                           value->member_str("backbone_flavor") + "\" with \"" +
                           value->member_str("decoder_flavor") +
                           "\": only the 3B release is supported");
  const LanguageModelConfig released;
  if (const char* key = FirstMismatch(
          *value, {{"text_vocab_size", released.text_vocabulary},
                   {"audio_vocab_size", released.audio_vocabulary},
                   {"audio_num_codebooks", released.codebooks},
                   {"muq_dim", released.style_dim}}))
    return Fail(error, std::string("unsupported HeartMuLa config.json: ") + key);
  return true;
}

bool CheckCodecConfig(const std::filesystem::path& root, std::string* error) {
  const auto value = ReadJson(root / "config.json");
  if (!value || value->member_str("model_type") != "heartcodec")
    return Fail(error, "invalid HeartCodec config.json");
  const CodecConfig released;
  const char* key = FirstMismatch(
      *value, {{"dim", released.condition_dim},
               {"codebook_size", released.codebook_size},
               {"codebook_dim", released.codebook_dim},
               {"num_quantizers", released.codebooks},
               {"out_channels", released.latent_dim},
               {"latent_hidden_dim", released.channel_latent_dim},
               {"in_channels", released.estimator_input_dim},
               {"num_attention_heads", released.estimator_heads},
               {"attention_head_dim", released.estimator_head_dim},
               {"num_layers", released.estimator_layers},
               {"num_layers_2", released.estimator_wide_layers},
               {"init_channel", released.waveform_channels},
               {"num_samples", released.waveform_repeat},
               {"sample_rate", released.sample_rate},
               {"num_bands", 1},
               {"default_kernel_size", 7},
               {"delay_kernel_size", 5},
               {"res_kernel_size", 7}});
  if (key == nullptr &&
      !HoldsSizes(*value, "upsample_factors", released.upsample_factors))
    key = "upsample_factors";
  if (key == nullptr &&
      !HoldsSizes(*value, "upsample_kernel_sizes", released.upsample_kernels))
    key = "upsample_kernel_sizes";
  if (key == nullptr && value->member_str("norm_type") != "ada_norm_single")
    key = "norm_type";
  const auto flag = [&](const char* name, bool expected) {
    const json::Value* member = value->find(name);
    return member != nullptr && member->is_bool() &&
           member->as_bool() == expected;
  };
  if (key == nullptr && !flag("causal", true))
    key = "causal";
  if (key == nullptr && !flag("use_cosine_sim", false))
    key = "use_cosine_sim";
  if (key != nullptr)
    return Fail(error,
                std::string("unsupported HeartCodec config.json: ") + key);
  return true;
}

bool CheckGenerationConfig(const std::filesystem::path& root,
                           std::string* error) {
  const auto value = ReadJson(root / "gen_config.json");
  if (!value)
    return Fail(error, "invalid HeartMuLa gen_config.json");
  if (const char* key = FirstMismatch(*value, {{"text_bos_id", kTextBos},
                                               {"text_eos_id", kTextEos},
                                               {"audio_eos_id", kAudioEos},
                                               {"empty_id", kEmptyToken}}))
    return Fail(error,
                std::string("unsupported HeartMuLa gen_config.json: ") + key);
  return true;
}

}  // namespace gufo::models::heartmula
