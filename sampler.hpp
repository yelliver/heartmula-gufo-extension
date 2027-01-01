#ifndef GUFO_MODELS_HEARTMULA_SAMPLER_HPP_
#define GUFO_MODELS_HEARTMULA_SAMPLER_HPP_

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace gufo::models::heartmula {

struct Sampling {
  std::size_t top_k{50};
  float temperature{1.0F};
};

/// Upstream's `sample_topk`: temperature, then a draw among the `top_k`
/// highest logits and their ties. The same seed gives the same tokens for the
/// same logits, but not torch's.
///
/// Token 8192 is never drawn: it is neither a code nor, upstream, the end of
/// the song, so the codec has nothing to decode it to.
class TokenSampler {
public:
  TokenSampler(const Sampling& sampling, std::uint64_t seed)
      : sampling_(sampling), generator_(seed) {}

  [[nodiscard]] std::uint32_t Next(std::span<const float> logits);

private:
  Sampling sampling_;
  std::mt19937_64 generator_;
  std::vector<float> scores_, sorted_;
};

/// Standard normal noise that depends only on the seed: Box-Muller, since
/// std::normal_distribution differs between standard libraries.
void FillNoise(std::uint64_t seed, std::span<float> values);

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_SAMPLER_HPP_
