// The tokenizer and the prompt rows against the ids of the official Python
// path (reference/prompt_cases.json). Needs the released tokenizer directory
// in HEARTMULA_TOKENIZER_DIR; exits 77 (skip) without it.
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
#include "protocol.hpp"
#include "tokenizer.hpp"

namespace heartmula = gufo::models::heartmula;

namespace {

std::vector<std::uint32_t> Ids(const gufo::json::Value& value) {
  std::vector<std::uint32_t> ids;
  for (const auto& id : value.find("ids")->items())
    ids.push_back(static_cast<std::uint32_t>(id.as_size(0)));
  return ids;
}

bool Same(const std::string& label, const std::vector<std::uint32_t>& actual,
          const std::vector<std::uint32_t>& expected) {
  if (actual == expected)
    return true;
  std::size_t at = 0;
  while (at < actual.size() && at < expected.size() &&
         actual[at] == expected[at])
    ++at;
  std::cout << "FAIL " << label << ": " << actual.size() << " ids, expected "
            << expected.size() << ", first difference at " << at << '\n';
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: heartmula_tokenizer_test prompt_cases.json\n";
    return 2;
  }
  const char* directory = std::getenv("HEARTMULA_TOKENIZER_DIR");
  if (directory == nullptr || *directory == '\0') {
    std::cout << "skip: HEARTMULA_TOKENIZER_DIR is not set\n";
    return 77;
  }
  const std::filesystem::path root(directory);
  std::string error;
  if (!heartmula::CheckGenerationConfig(root, &error)) {
    std::cout << "FAIL " << error << '\n';
    return 1;
  }
  const auto tokenizer =
      heartmula::TextTokenizer::Load(root / "tokenizer.json", &error);
  if (!tokenizer) {
    std::cout << "FAIL " << error << '\n';
    return 1;
  }
  std::ifstream input(argv[1], std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  const gufo::json::Value cases = gufo::json::parse(text);

  std::size_t checked = 0;
  std::size_t failures = 0;
  for (const auto& item : cases.find("texts")->items()) {
    const std::string value = item.member_str("text");
    failures += !Same("text " + std::to_string(checked++),
                      tokenizer->Encode(value), Ids(item));
  }
  for (const auto& item : cases.find("prompts")->items()) {
    const heartmula::Prompt prompt = heartmula::BuildPrompt(
        *tokenizer, item.member_str("tags"), item.member_str("lyrics"));
    const std::string label = "prompt case " + std::to_string(checked++);
    failures += !Same(label, prompt.text, Ids(item));
    if (prompt.style_row != item.member_size("style_row")) {
      std::cout << "FAIL " << label << ": style row " << prompt.style_row
                << '\n';
      ++failures;
    }
  }
  if (checked == 0) {
    std::cout << "FAIL no cases in " << argv[1] << '\n';
    return 1;
  }
  std::cout << checked << " cases, " << failures << " failure(s)\n";
  return failures == 0 ? 0 : 1;
}
