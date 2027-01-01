#ifndef GUFO_MODELS_HEARTMULA_LANGUAGE_MODEL_HPP_
#define GUFO_MODELS_HEARTMULA_LANGUAGE_MODEL_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "checkpoint.hpp"
#include "config.hpp"
#include "ops.hpp"
#include "protocol.hpp"

namespace gufo::models::heartmula {

/// Picks the token of `codebook` from its guided logits.
using TokenPicker = std::function<std::uint32_t(std::size_t codebook,
                                                std::span<const float> logits)>;

/// HeartMuLa: a Llama backbone that takes one step per 80 ms audio frame and
/// a small Llama decoder that writes the frame's codebooks one after another.
/// Conditional and unconditional branches run side by side for guidance.
///
/// Weights are BF16 (packed without loss), the precision upstream runs, and activations FP32, which
/// upstream rounds to BF16. The embedding tables stay in the mapped files,
/// where a frame reads eight rows. One song at a time.
class LanguageModel {
public:
  /// `ops` must outlive the model.
  [[nodiscard]] static std::unique_ptr<LanguageModel> Create(
      Ops& ops, const std::filesystem::path& root,
      const LanguageModelConfig& config, std::string* error);

  /// Starts a song: runs the prompt and reserves room for `frames` frames.
  void Begin(const Prompt& prompt, std::size_t frames);
  /// The next frame, one token per codebook. It is not fed back.
  [[nodiscard]] std::vector<std::uint32_t> NextFrame(float guidance,
                                                     const TokenPicker& pick);
  /// Runs the backbone on a finished frame.
  void Feed(std::span<const std::uint32_t> frame);

  /// The backbone's last output, `[branch][hidden]`, conditional first.
  [[nodiscard]] std::span<const float> hidden() const { return hidden_; }
  /// `[branch][row][hidden]` backbone input of a prompt, for the oracle test.
  [[nodiscard]] std::vector<float> EmbedPrompt(const Prompt& prompt) const;

private:
  /// A BF16 weight, packed to 12 bits.
  struct Weight {
    Buffer data;
    std::size_t inputs{0}, outputs{0};
    [[nodiscard]] PackedMatrix get() const {
      return PackedView(data.get(), inputs, outputs);
    }
  };
  struct Layer {
    Buffer attention_norm, mlp_norm;
    Weight q, k, v, o, gate, down, up;
  };
  struct Stack {
    LlamaConfig config{};
    std::vector<Layer> layers;
    Buffer norm, rope;
    /// `[layer][branch][capacity][kv_heads * head_dim]` each.
    Buffer keys, values;
    std::size_t capacity{0};
    std::size_t length{0};
  };

  LanguageModel(Ops& ops, const LanguageModelConfig& config)
      : ops_(ops), config_(config) {}
  void Load();
  [[nodiscard]] Weight LoadWeight(const std::string& name, std::size_t outputs,
                                  std::size_t inputs);
  void LoadStack(const std::string& prefix, const LlamaConfig& config,
                 Stack* stack);
  void ReserveCache(Stack& stack, std::size_t capacity);
  void ReserveScratch(std::size_t rows);
  void Project(const float* x, std::size_t rows, const Weight& weight,
               float* y);
  /// Appends `rows` rows per branch from `state_` and leaves the normalized
  /// output there.
  void Run(Stack& stack, std::size_t rows);
  /// Runs `[branch][rows][hidden]` rows; returns the last one of each branch.
  [[nodiscard]] std::vector<float> Step(Stack& stack,
                                        std::span<const float> input);
  [[nodiscard]] std::vector<float> Guided(const float* logits,
                                          float guidance);
  void AddCode(std::size_t codebook, std::uint32_t token, float* row) const;

  Ops& ops_;
  LanguageModelConfig config_;
  std::unique_ptr<Checkpoint> checkpoint_;
  std::span<const float> text_embeddings_, audio_embeddings_,
      unconditional_embedding_, style_bias_;
  Stack backbone_, decoder_;
  Weight projection_, first_head_;
  Buffer no_shift_;
  std::vector<Weight> heads_;
  Buffer state_, normed_, q_, k_, v_, gate_, up_, logits_;
  std::size_t scratch_rows_{0};
  std::vector<float> hidden_;
};

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_LANGUAGE_MODEL_HPP_
