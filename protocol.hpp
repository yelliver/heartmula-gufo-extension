#ifndef GUFO_MODELS_HEARTMULA_PROTOCOL_HPP_
#define GUFO_MODELS_HEARTMULA_PROTOCOL_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "tokenizer.hpp"

namespace gufo::models::heartmula {

/// The backbone's input rows before the first audio frame:
/// `<bos> <tag>tags</tag> <eos>`, the style row, `<bos> lyrics <eos>`.
///
/// The conditional branch embeds `text`; the unconditional one replaces every
/// text row by `unconditional_text_embedding`. At `style_row` the text id is a
/// placeholder: the row holds `muq_linear` of the reference-audio embedding,
/// which upstream leaves at zero, so it is that layer's bias (and again the
/// unconditional embedding in the other branch).
struct Prompt {
  std::vector<std::uint32_t> text;
  std::size_t style_row{0};
};

/// `<tag>...</tag>` around the lowercase tags, unless they carry it already.
[[nodiscard]] std::string WrapTags(std::string_view tags);

/// Upstream `HeartMuLaGenPipeline.preprocess`: both texts are lowercased and
/// otherwise kept as given, line breaks included. Empty lyrics are allowed.
[[nodiscard]] Prompt BuildPrompt(const TextTokenizer& tokenizer,
                                 std::string_view tags,
                                 std::string_view lyrics);

/// The most audio frames a song of `seconds` after `prompt_rows` rows may
/// have, or nullopt when the prompt leaves no room in the backbone's context.
/// The last frame is never fed back, so it takes no row.
[[nodiscard]] std::optional<std::size_t> FrameBudget(std::size_t prompt_rows,
                                                     double seconds);

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_PROTOCOL_HPP_
