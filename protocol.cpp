#include "protocol.hpp"

#include <algorithm>
#include <cmath>

#include "config.hpp"

namespace gufo::models::heartmula {

std::string WrapTags(std::string_view tags) {
  constexpr std::string_view kOpen = "<tag>";
  constexpr std::string_view kClose = "</tag>";
  std::string text = Lowercase(tags);
  if (!text.starts_with(kOpen))
    text.insert(0, kOpen);
  if (!text.ends_with(kClose))
    text.append(kClose);
  return text;
}

Prompt BuildPrompt(const TextTokenizer& tokenizer, std::string_view tags,
                   std::string_view lyrics) {
  Prompt prompt;
  const auto append = [&](const std::string& text) {
    const std::vector<std::uint32_t> ids = tokenizer.Encode(text);
    prompt.text.push_back(kTextBos);
    prompt.text.insert(prompt.text.end(), ids.begin(), ids.end());
    prompt.text.push_back(kTextEos);
  };
  append(WrapTags(tags));
  prompt.style_row = prompt.text.size();
  prompt.text.push_back(kEmptyToken);
  append(Lowercase(lyrics));
  return prompt;
}

std::optional<std::size_t> FrameBudget(std::size_t prompt_rows,
                                       double seconds) {
  const std::size_t context = LanguageModelConfig{}.backbone.max_positions;
  if (prompt_rows > context)
    return std::nullopt;
  const std::size_t room = context - prompt_rows + 1;
  // The tolerance keeps 0.24 s at three frames.
  const double frames =
      std::floor(std::max(seconds, 0.0) * kFrameRate + 1e-6);
  if (frames >= static_cast<double>(room))
    return room;
  return std::max<std::size_t>(static_cast<std::size_t>(frames), 1);
}

}  // namespace gufo::models::heartmula
