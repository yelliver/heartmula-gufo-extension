#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "config.hpp"

namespace gufo::models::heartmula {
namespace {

/// Uniform in [0, 1) with 53 bits.
double Uniform(std::mt19937_64& generator) {
  return static_cast<double>(generator() >> 11U) * 0x1.0p-53;
}

}  // namespace

std::uint32_t TokenSampler::Next(std::span<const float> logits) {
  scores_.assign(logits.begin(), logits.end());
  if (scores_.size() > kUnusedAudioToken)
    scores_[kUnusedAudioToken] = -std::numeric_limits<float>::infinity();
  for (const float score : scores_) {
    if (std::isnan(score))
      throw std::runtime_error("HeartMuLa: the logits are not numbers");
  }
  sorted_ = scores_;
  const std::size_t keep = std::clamp<std::size_t>(sampling_.top_k, 1,
                                                   sorted_.size());
  const auto last = sorted_.begin() + static_cast<std::ptrdiff_t>(keep - 1);
  std::nth_element(sorted_.begin(), last, sorted_.end(), std::greater<>());
  const float threshold = *last;
  const float top = *std::max_element(scores_.begin(), scores_.end());
  double total = 0.0;
  const auto weight = [&](float score) {
    return score < threshold
               ? 0.0
               : std::exp((double{score} - top) / sampling_.temperature);
  };
  for (const float score : scores_)
    total += weight(score);
  double draw = Uniform(generator_) * total;
  std::uint32_t token = 0;
  for (std::size_t i = 0; i < scores_.size(); ++i) {
    const double share = weight(scores_[i]);
    if (share <= 0.0)
      continue;
    // Rounding can leave the draw above the last share; that one wins then.
    token = static_cast<std::uint32_t>(i);
    draw -= share;
    if (draw < 0.0)
      break;
  }
  return token;
}

void FillNoise(std::uint64_t seed, std::span<float> values) {
  std::mt19937_64 generator(seed);
  for (std::size_t i = 0; i < values.size(); i += 2) {
    const double radius = std::sqrt(-2.0 * std::log(1.0 - Uniform(generator)));
    const double angle = 2.0 * std::numbers::pi * Uniform(generator);
    values[i] = static_cast<float>(radius * std::cos(angle));
    if (i + 1 < values.size())
      values[i + 1] = static_cast<float>(radius * std::sin(angle));
  }
}

}  // namespace gufo::models::heartmula
