#ifndef GUFO_MODELS_HEARTMULA_TOKENIZER_HPP_
#define GUFO_MODELS_HEARTMULA_TOKENIZER_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::heartmula {

/// The Llama 3 byte-level BPE of the released `tokenizer.json`, with the
/// merge order of Hugging Face `tokenizers`. It adds no begin or end token,
/// and text never produces a special token: upstream turns a literal
/// `<|end_of_text|>` in the lyrics into one, this tokenizer spells it.
class TextTokenizer {
public:
  /// Ordinary tokens; the 256 special tokens follow them.
  static constexpr std::uint32_t kOrdinaryTokens = 128000;

  /// Fails unless the file has the released model type, vocabulary size and
  /// split pattern.
  [[nodiscard]] static std::unique_ptr<TextTokenizer> Load(
      const std::filesystem::path& tokenizer_json, std::string* error);

  [[nodiscard]] std::vector<std::uint32_t> Encode(std::string_view text) const;

private:
  struct Merge {
    std::uint32_t rank;
    std::uint32_t token;
  };

  TextTokenizer() = default;
  void EncodePiece(std::string_view piece,
                   std::vector<std::uint32_t>* output) const;

  /// Keyed by the byte-level spelling, such as "Ġthe".
  std::unordered_map<std::string, std::uint32_t> vocabulary_;
  /// Keyed by the left token in the high and the right in the low 32 bits.
  std::unordered_map<std::uint64_t, Merge> merges_;
};

/// Splits text with the Llama 3 pattern
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
///  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`. Exposed for tests.
[[nodiscard]] std::vector<std::string_view> SplitLlama3(std::string_view text);

/// Python's `str.lower()`: full Unicode lowercase, without a locale.
[[nodiscard]] std::string Lowercase(std::string_view text);

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_TOKENIZER_HPP_
