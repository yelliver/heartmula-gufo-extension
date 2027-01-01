// The pattern splitter is adapted from gufo's YuE2 tokenizer (MIT, see
// THIRD_PARTY_NOTICES.md): Llama 3 groups up to three digits, Qwen2 one.
#include "tokenizer.hpp"

#include <unicode/locid.h>
#include <unicode/stringpiece.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <unicode/utf8.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <limits>
#include <utility>

namespace gufo::models::heartmula {
namespace {

constexpr std::string_view kPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|)"
    R"( ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

enum class Kind : std::uint8_t { kLetter, kNumber, kNewline, kSpace, kOther };

struct CodePoint {
  std::size_t offset;
  UChar32 value;
  Kind kind;
};

Kind Classify(UChar32 value) {
  if (value == '\r' || value == '\n')
    return Kind::kNewline;
  // `\s` is the Unicode White_Space property.
  if (u_hasBinaryProperty(value, UCHAR_WHITE_SPACE))
    return Kind::kSpace;
  const auto mask = U_GET_GC_MASK(value);
  if ((mask & U_GC_L_MASK) != 0)
    return Kind::kLetter;
  if ((mask & U_GC_N_MASK) != 0)
    return Kind::kNumber;
  return Kind::kOther;
}

bool IsSpace(Kind kind) {
  return kind == Kind::kSpace || kind == Kind::kNewline;
}

std::vector<CodePoint> CodePoints(std::string_view text) {
  std::vector<CodePoint> points;
  points.reserve(text.size());
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(text.data());
  const auto length = static_cast<std::int32_t>(text.size());
  for (std::int32_t index = 0; index < length;) {
    const std::int32_t start = index;
    UChar32 value = 0;
    U8_NEXT(bytes, index, length, value);
    if (value < 0)
      value = 0xFFFD;
    points.push_back({static_cast<std::size_t>(start), value, Classify(value)});
  }
  return points;
}

// `(?i:s)` also matches U+017F under Unicode simple case folding.
bool FoldsTo(UChar32 value, char ascii) {
  return value == ascii || value == ascii - 'a' + 'A' ||
         (ascii == 's' && value == 0x017F);
}

std::size_t ContractionEnd(const std::vector<CodePoint>& points,
                           std::size_t i) {
  if (points[i].value != '\'' || i + 1 >= points.size())
    return 0;
  const UChar32 first = points[i + 1].value;
  for (const char single : {'s', 't', 'm', 'd'}) {
    if (FoldsTo(first, single))
      return i + 2;
  }
  if (i + 2 >= points.size())
    return 0;
  const UChar32 second = points[i + 2].value;
  for (const auto& [left, right] : {std::pair{'r', 'e'}, std::pair{'v', 'e'},
                                    std::pair{'l', 'l'}}) {
    if (FoldsTo(first, left) && FoldsTo(second, right))
      return i + 3;
  }
  return 0;
}

// One match of the pattern at `i`, as an exclusive code point index.
std::size_t PieceEnd(const std::vector<CodePoint>& points, std::size_t i) {
  const std::size_t n = points.size();
  if (const std::size_t end = ContractionEnd(points, i); end != 0)
    return end;
  const auto run = [&](std::size_t from, auto predicate) {
    while (from < n && predicate(points[from].kind))
      ++from;
    return from;
  };
  const auto is = [](Kind wanted) {
    return [wanted](Kind kind) { return kind == wanted; };
  };
  // [^\r\n\p{L}\p{N}]?\p{L}+
  if (points[i].kind == Kind::kLetter)
    return run(i, is(Kind::kLetter));
  if ((points[i].kind == Kind::kSpace || points[i].kind == Kind::kOther) &&
      i + 1 < n && points[i + 1].kind == Kind::kLetter)
    return run(i + 1, is(Kind::kLetter));
  // \p{N}{1,3}
  if (points[i].kind == Kind::kNumber)
    return std::min(run(i, is(Kind::kNumber)), i + 3);
  // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
  std::size_t start = i;
  if (points[i].value == ' ' && i + 1 < n && points[i + 1].kind == Kind::kOther)
    start = i + 1;
  if (points[start].kind == Kind::kOther)
    return run(run(start, is(Kind::kOther)), is(Kind::kNewline));
  // Only whitespace remains.
  const std::size_t space_end = run(i, IsSpace);
  // \s*[\r\n]+: backtracking ends right after the run's last newline.
  for (std::size_t k = space_end; k > i; --k) {
    if (points[k - 1].kind == Kind::kNewline)
      return k;
  }
  // \s+(?!\S), then \s+.
  if (space_end == n || space_end - i < 2)
    return space_end;
  return space_end - 1;
}

/// GPT-2's printable spelling of each byte, UTF-8 encoded.
const std::array<std::string, 256>& ByteSpellings() {
  static const auto kSpellings = [] {
    std::array<std::string, 256> spellings;
    unsigned next = 256;
    for (unsigned byte = 0; byte < 256; ++byte) {
      const bool printable = (byte >= 0x21 && byte <= 0x7E) ||
                             (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
      const unsigned value = printable ? byte : next++;
      if (value < 0x80) {
        spellings[byte] = std::string(1, static_cast<char>(value));
      } else {
        spellings[byte] = {static_cast<char>(0xC0U | (value >> 6U)),
                           static_cast<char>(0x80U | (value & 0x3FU))};
      }
    }
    return spellings;
  }();
  return kSpellings;
}

std::uint64_t PairKey(std::uint32_t left, std::uint32_t right) {
  return (std::uint64_t{left} << 32U) | right;
}

/// The regular expression of the first pre-tokenizer.
std::string SplitPattern(const json::Value& root) {
  const json::Value* pre = root.find("pre_tokenizer");
  const json::Value* steps =
      pre != nullptr ? pre->find("pretokenizers") : nullptr;
  if (steps == nullptr || !steps->is_array() || steps->empty())
    return {};
  const json::Value* pattern = steps->items().front().find("pattern");
  return pattern != nullptr ? pattern->member_str("Regex") : std::string();
}

}  // namespace

std::vector<std::string_view> SplitLlama3(std::string_view text) {
  const std::vector<CodePoint> points = CodePoints(text);
  std::vector<std::string_view> pieces;
  for (std::size_t i = 0; i < points.size();) {
    const std::size_t end = PieceEnd(points, i);
    const std::size_t begin_byte = points[i].offset;
    const std::size_t end_byte =
        end < points.size() ? points[end].offset : text.size();
    pieces.push_back(text.substr(begin_byte, end_byte - begin_byte));
    i = end;
  }
  return pieces;
}

std::string Lowercase(std::string_view text) {
  std::string result;
  icu::UnicodeString::fromUTF8(
      icu::StringPiece(text.data(), static_cast<std::int32_t>(text.size())))
      .toLower(icu::Locale::getRoot())
      .toUTF8String(result);
  return result;
}

std::unique_ptr<TextTokenizer> TextTokenizer::Load(
    const std::filesystem::path& tokenizer_json, std::string* error) {
  const auto fail = [&](const std::string& message) {
    if (error != nullptr)
      *error = tokenizer_json.string() + ": " + message;
    return nullptr;
  };
  std::ifstream input(tokenizer_json, std::ios::binary);
  if (!input)
    return fail("cannot open");
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  json::Value root;
  try {
    root = json::parse(text);
  } catch (const std::exception& exception) {
    return fail(exception.what());
  }
  const json::Value* model = root.find("model");
  const json::Value* vocabulary =
      model != nullptr ? model->find("vocab") : nullptr;
  const json::Value* merges =
      model != nullptr ? model->find("merges") : nullptr;
  const json::Value* ignore_merges =
      model != nullptr ? model->find("ignore_merges") : nullptr;
  if (vocabulary == nullptr || !vocabulary->is_object() || merges == nullptr ||
      !merges->is_array() || model->member_str("type") != "BPE" ||
      vocabulary->size() != kOrdinaryTokens || ignore_merges == nullptr ||
      !ignore_merges->as_bool() || SplitPattern(root) != kPattern)
    return fail("not the released HeartMuLa tokenizer");

  std::unique_ptr<TextTokenizer> tokenizer(new TextTokenizer());
  tokenizer->vocabulary_.reserve(vocabulary->size());
  for (const auto& [spelling, id] : vocabulary->members()) {
    const std::size_t value = id.as_size(kOrdinaryTokens);
    if (value >= kOrdinaryTokens)
      return fail("a token id is outside the vocabulary");
    tokenizer->vocabulary_.emplace(spelling, static_cast<std::uint32_t>(value));
  }
  const auto find = [&](const std::string& spelling) {
    const auto found = tokenizer->vocabulary_.find(spelling);
    return found == tokenizer->vocabulary_.end() ? kOrdinaryTokens
                                                 : found->second;
  };
  for (const std::string& byte : ByteSpellings()) {
    if (find(byte) == kOrdinaryTokens)
      return fail("the vocabulary misses a byte");
  }
  tokenizer->merges_.reserve(merges->size());
  std::uint32_t rank = 0;
  for (const json::Value& merge : merges->items()) {
    const std::string pair = merge.is_string() ? merge.str() : std::string();
    const std::size_t space = pair.find(' ');
    if (space == std::string::npos)
      return fail("malformed merge");
    const std::string left = pair.substr(0, space);
    const std::string right = pair.substr(space + 1);
    const std::uint32_t left_id = find(left);
    const std::uint32_t right_id = find(right);
    const std::uint32_t merged = find(left + right);
    if (left_id == kOrdinaryTokens || right_id == kOrdinaryTokens ||
        merged == kOrdinaryTokens)
      return fail("a merge names an unknown token");
    tokenizer->merges_.emplace(PairKey(left_id, right_id),
                               Merge{rank++, merged});
  }
  return tokenizer;
}

void TextTokenizer::EncodePiece(std::string_view piece,
                                std::vector<std::uint32_t>* output) const {
  const auto& spellings = ByteSpellings();
  std::string spelled;
  spelled.reserve(piece.size() * 2);
  for (const char byte : piece)
    spelled += spellings[static_cast<unsigned char>(byte)];
  // `ignore_merges`: a piece that is a token needs no merging.
  if (const auto found = vocabulary_.find(spelled);
      found != vocabulary_.end()) {
    output->push_back(found->second);
    return;
  }
  constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
  // `next` is the merge of a symbol with the one after it.
  struct Symbol {
    std::uint32_t token;
    Merge next;
  };
  std::vector<Symbol> symbols;
  symbols.reserve(piece.size());
  for (const char byte : piece)
    symbols.push_back(
        {vocabulary_.at(spellings[static_cast<unsigned char>(byte)]),
         {kNone, 0}});
  const auto refresh = [&](std::size_t i) {
    symbols[i].next = {kNone, 0};
    if (i + 1 >= symbols.size())
      return;
    const auto found =
        merges_.find(PairKey(symbols[i].token, symbols[i + 1].token));
    if (found != merges_.end())
      symbols[i].next = found->second;
  };
  for (std::size_t i = 0; i < symbols.size(); ++i)
    refresh(i);
  // The lowest rank first, leftmost on ties, until no pair merges.
  while (true) {
    const auto best = std::ranges::min_element(
        symbols, {}, [](const Symbol& symbol) { return symbol.next.rank; });
    if (best == symbols.end() || best->next.rank == kNone)
      break;
    const auto index = static_cast<std::size_t>(best - symbols.begin());
    best->token = best->next.token;
    symbols.erase(best + 1);
    refresh(index);
    if (index > 0)
      refresh(index - 1);
  }
  for (const Symbol& symbol : symbols)
    output->push_back(symbol.token);
}

std::vector<std::uint32_t> TextTokenizer::Encode(std::string_view text) const {
  std::vector<std::uint32_t> ids;
  ids.reserve(text.size() / 3 + 1);
  for (const std::string_view piece : SplitLlama3(text))
    EncodePiece(piece, &ids);
  return ids;
}

}  // namespace gufo::models::heartmula
