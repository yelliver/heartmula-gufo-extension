#ifndef GUFO_MODELS_HEARTMULA_CODEC_HPP_
#define GUFO_MODELS_HEARTMULA_CODEC_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
#include "ops.hpp"

namespace gufo::models::heartmula {

/// The fixed windows the codec decodes a song in: 29.76 s, stepping 25.6 s.
inline constexpr std::size_t kSegmentCodes = 372;
inline constexpr std::size_t kSegmentHopCodes = 320;
/// Latent frames per code, and of one segment and its context.
inline constexpr std::size_t kLatentsPerCode = 2;
inline constexpr std::size_t kSegmentLatents = kSegmentCodes * kLatentsPerCode;
inline constexpr std::size_t kContextLatents =
    (kSegmentCodes - kSegmentHopCodes) * kLatentsPerCode;
inline constexpr std::size_t kSamplesPerLatent = 1920;
inline constexpr std::size_t kSamplesPerCode =
    kSamplesPerLatent * kLatentsPerCode;

inline constexpr int kDefaultCodecSteps = 10;
inline constexpr float kDefaultCodecGuidance = 1.25F;

/// How many segments a song of `frames` code frames takes.
[[nodiscard]] std::size_t SegmentCount(std::size_t frames);

/// Fills the noise a segment starts from, `[kSegmentLatents][256]`.
using NoiseSource =
    std::function<void(std::size_t segment, std::span<float> noise)>;
/// Called after each Euler step over all segments; returning false cancels.
using CodecProgress =
    std::function<bool(std::size_t completed, std::size_t total)>;

/// The HeartCodec decoder: codes at 12.5 Hz to 48 kHz stereo. Every segment
/// solves a flow-matching ODE over 25 Hz latents, conditioned on its codes
/// and on the end of the previous segment, and a causal convolutional decoder
/// turns the latents into samples. One request at a time.
class CodecDecoder {
public:
  /// `ops` must outlive the decoder.
  [[nodiscard]] static std::unique_ptr<CodecDecoder> Create(
      Ops& ops, const std::filesystem::path& root, std::string* error);

  /// `codes` is `[codebook][frame]`; `audio` receives `[2][frames *
  /// kSamplesPerCode]`, not clamped. Returns false when cancelled; throws on
  /// invalid codes and device failures.
  [[nodiscard]] bool Decode(std::span<const std::uint32_t> codes,
                            std::size_t frames, int steps, float guidance,
                            const NoiseSource& noise,
                            const CodecProgress& progress,
                            std::vector<float>* audio);

  // The stages of Decode, public for the oracle test.

  /// `[kSegmentLatents][512]` conditioning of the segment that starts at code
  /// frame `first`; the song repeats past its end.
  [[nodiscard]] std::vector<float> Condition(
      std::span<const std::uint32_t> codes, std::size_t frames,
      std::size_t first) const;
  /// The velocities at step `step` of `steps` for `[2][kSegmentLatents]
  /// [1024]` inputs: state, context latents and conditioning side by side.
  [[nodiscard]] std::vector<float> Estimate(std::span<const float> input,
                                            int steps, int step);
  /// Solves one segment. The first `context_rows` rows of `context` hold the
  /// end of the previous segment, the others zeros. False when cancelled.
  [[nodiscard]] bool Solve(std::span<const float> noise,
                           std::span<const float> context,
                           std::size_t context_rows,
                           std::span<const float> condition, int steps,
                           float guidance, const std::function<bool()>& on_step,
                           std::vector<float>* latents);
  /// The first `samples` samples of both channels, `[2][samples]`, from
  /// `[kSegmentLatents][256]` latents.
  [[nodiscard]] std::vector<float> DecodeWave(std::span<const float> latents,
                                              std::size_t samples);

private:
  /// A linear layer, or a convolution as one `[outputs][inputs]` matrix per
  /// tap.
  struct Layer {
    std::size_t inputs{0}, outputs{0}, taps{1};
    Buffer weight, bias;
  };
  /// A kernel-3 convolution over side-by-side neighbours, then a linear.
  struct Projection {
    Layer convolution;
    Layer linear;
  };
  struct Block {
    Layer q, k, v, o, gate, up, down;
  };
  /// Transformer blocks of one width with what is specific to it.
  struct Stack {
    std::size_t width{0}, intermediate{0}, head_dim{0};
    std::vector<Block> blocks;
    Buffer rope;
    /// The prefix of its timestep network and the name of its final table.
    std::string timestep, table, block_prefix;
  };
  struct Residual {
    Layer dilated, pointwise;
    std::size_t dilation{1};
    float slope1{0.0F}, slope2{0.0F};
  };
  struct UpBlock {
    /// Taps r and r + stride of the transposed kernel, for every phase r.
    Layer upsample;
    std::size_t stride{0}, outputs{0};
    std::array<Residual, 5> residuals;
  };
  /// Per step and stack: for each block the gain, shift and gate of the
  /// attention and of the MLP, then the final gain and shift.
  struct Modulation {
    std::array<Buffer, 2> stacks;
    std::array<std::size_t, 2> stride{};
  };

  explicit CodecDecoder(Ops& ops) : ops_(ops) {}
  void Load();
  void LoadFlow();
  void LoadWave();
  [[nodiscard]] Layer LoadLinear(const std::string& name, std::size_t inputs,
                                 std::size_t outputs, bool bias);
  [[nodiscard]] Layer LoadWindowed(const std::string& name, std::size_t inputs,
                                   std::size_t first, std::size_t count,
                                   std::size_t outputs, bool bias);
  [[nodiscard]] Layer LoadConvolution(const std::string& name,
                                      std::size_t inputs, std::size_t outputs,
                                      std::size_t kernel);
  [[nodiscard]] Layer LoadUpsample(const std::string& name, std::size_t inputs,
                                   std::size_t outputs, std::size_t stride);
  const Modulation& ModulationFor(int steps);
  void Apply(const Layer& layer, const float* x, std::size_t rows, float* y);
  void RunStack(const Stack& stack, const float* modulation, float* x);
  void Convolve(const Layer& layer, std::size_t dilation, const float* first,
                std::size_t rows, float* y);

  Ops& ops_;
  CodecConfig config_;
  std::unique_ptr<Checkpoint> checkpoint_;

  /// Conditioning, folded on the host: `[512][32]` and its bias.
  std::vector<float> condition_weight_, condition_bias_;
  std::vector<std::span<const float>> codebooks_;

  std::array<Stack, 2> stacks_;
  Projection input_, connection_, output_;
  /// The half of the connection's convolution that reads the first stack.
  Layer connection_hidden_;
  std::map<int, Modulation> modulations_;
  Buffer estimator_input_, window_, narrow_, wide_, normed_, q_, k_, v_, gate_,
      up_;

  Layer wave_input_, wave_repeat_;
  std::vector<UpBlock> wave_blocks_;
  float wave_repeat_slope_{0.0F}, wave_output_bias_{0.0F};
  Buffer wave_output_;
  Buffer wave_latent_, wave_a_, wave_b_, wave_c_, wave_d_;
};

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_CODEC_HPP_
