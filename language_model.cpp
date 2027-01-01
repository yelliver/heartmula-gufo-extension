#include "language_model.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace gufo::models::heartmula {
namespace {

constexpr std::size_t kBranches = 2;

/// `[position][pair][cos, sin]` of torchtune's Llama3ScaledRoPE, in FP32 as
/// there: large angles keep its rounding.
std::vector<float> RopeTable(const LlamaConfig& config) {
  constexpr double kOldContext = 8192.0;
  constexpr double kLowFactor = 1.0;
  constexpr double kHighFactor = 4.0;
  const std::size_t head_dim = config.hidden / config.heads;
  const std::size_t pairs = head_dim / 2;
  std::vector<float> frequency(pairs);
  for (std::size_t i = 0; i < pairs; ++i) {
    const float exponent =
        static_cast<float>(2 * i) / static_cast<float>(head_dim);
    double value = 1.0F / std::pow(config.rope_base, exponent);
    const double wavelength = 2.0 * std::numbers::pi / value;
    if (wavelength > kOldContext / kLowFactor) {
      value /= config.rope_scale;
    } else if (wavelength >= kOldContext / kHighFactor) {
      const double smooth =
          (kOldContext / wavelength - kLowFactor) / (kHighFactor - kLowFactor);
      value = (1.0 - smooth) * value / config.rope_scale + smooth * value;
    }
    frequency[i] = static_cast<float>(value);
  }
  std::vector<float> table(config.max_positions * pairs * 2);
  for (std::size_t t = 0; t < config.max_positions; ++t)
    for (std::size_t i = 0; i < pairs; ++i) {
      const float angle = static_cast<float>(t) * frequency[i];
      table[(t * pairs + i) * 2] = std::cos(angle);
      table[(t * pairs + i) * 2 + 1] = std::sin(angle);
    }
  return table;
}

}  // namespace

std::unique_ptr<LanguageModel> LanguageModel::Create(
    Ops& ops, const std::filesystem::path& root,
    const LanguageModelConfig& config, std::string* error) {
  std::unique_ptr<LanguageModel> model(new LanguageModel(ops, config));
  model->checkpoint_ = Checkpoint::Open(root, error);
  if (!model->checkpoint_)
    return nullptr;
  try {
    model->Load();
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = "HeartMuLa: " + std::string(exception.what());
    return nullptr;
  }
  return model;
}

LanguageModel::Weight LanguageModel::LoadWeight(const std::string& name,
                                                std::size_t outputs,
                                                std::size_t inputs) {
  const auto source = checkpoint_->Read(name, {outputs, inputs});
  return {Buffer(ops_, PackBf16(inputs, outputs,
                                [&](std::size_t o, std::size_t i) {
                                  return source[o * inputs + i];
                                })),
          inputs, outputs};
}

void LanguageModel::LoadStack(const std::string& prefix,
                              const LlamaConfig& config, Stack* stack) {
  stack->config = config;
  const std::size_t hidden = config.hidden;
  const std::size_t kv = hidden / config.heads * config.kv_heads;
  for (std::size_t l = 0; l < config.layers; ++l) {
    const std::string name = prefix + "layers." + std::to_string(l) + ".";
    const auto load = [&](const char* part, std::size_t outputs,
                          std::size_t inputs) {
      return LoadWeight(name + part + ".weight", outputs, inputs);
    };
    stack->layers.push_back(
        {.attention_norm = Buffer(
             ops_, checkpoint_->Read(name + "sa_norm.scale", {hidden})),
         .mlp_norm = Buffer(
             ops_, checkpoint_->Read(name + "mlp_norm.scale", {hidden})),
         .q = load("attn.q_proj", hidden, hidden),
         .k = load("attn.k_proj", kv, hidden),
         .v = load("attn.v_proj", kv, hidden),
         .o = load("attn.output_proj", hidden, hidden),
         .gate = load("mlp.w1", config.intermediate, hidden),
         .down = load("mlp.w2", hidden, config.intermediate),
         .up = load("mlp.w3", config.intermediate, hidden)});
  }
  stack->norm =
      Buffer(ops_, checkpoint_->Read(prefix + "norm.scale", {hidden}));
  stack->rope = Buffer(ops_, RopeTable(config));
}

void LanguageModel::Load() {
  const std::size_t hidden = config_.backbone.hidden;
  const std::size_t vocabulary = config_.audio_vocabulary;
  // One buffer set serves both stacks.
  if (config_.decoder.hidden != hidden ||
      config_.decoder.intermediate != config_.backbone.intermediate)
    throw std::runtime_error("backbone and decoder differ in width");
  text_embeddings_ = checkpoint_->Read("text_embeddings.weight",
                                       {config_.text_vocabulary, hidden});
  audio_embeddings_ = checkpoint_->Read(
      "audio_embeddings.weight", {vocabulary * config_.codebooks, hidden});
  unconditional_embedding_ =
      checkpoint_->Read("unconditional_text_embedding.weight", {1, hidden});
  // The style embedding is always zero, so its layer adds only the bias.
  (void)checkpoint_->Read("muq_linear.weight", {hidden, config_.style_dim});
  style_bias_ = checkpoint_->Read("muq_linear.bias", {hidden});

  LoadStack("backbone.", config_.backbone, &backbone_);
  LoadStack("decoder.", config_.decoder, &decoder_);
  projection_ = LoadWeight("projection.weight", hidden, hidden);
  first_head_ = LoadWeight("codebook0_head.weight", vocabulary, hidden);
  // The other heads are stored as [codebook][input][output].
  const auto heads = checkpoint_->Read(
      "audio_head", {config_.codebooks - 1, hidden, vocabulary});
  for (std::size_t c = 0; c + 1 < config_.codebooks; ++c)
    heads_.push_back(
        {Buffer(ops_, PackBf16(hidden, vocabulary,
                               [&](std::size_t o, std::size_t i) {
                                 return heads[(c * hidden + i) * vocabulary +
                                              o];
                               })),
         hidden, vocabulary});
  no_shift_ = Buffer(ops_, hidden);
  logits_ = Buffer(ops_, kBranches * vocabulary);
  ReserveCache(decoder_, config_.codebooks);
}

void LanguageModel::ReserveCache(Stack& stack, std::size_t capacity) {
  stack.length = 0;
  if (stack.capacity >= capacity)
    return;
  const std::size_t width =
      stack.config.hidden / stack.config.heads * stack.config.kv_heads;
  const std::size_t count = stack.config.layers * kBranches * capacity * width;
  // The old cache goes first, so the two never exist together.
  stack.capacity = 0;
  stack.keys = Buffer();
  stack.values = Buffer();
  stack.keys = Buffer(ops_, count);
  stack.values = Buffer(ops_, count);
  stack.capacity = capacity;
}

void LanguageModel::ReserveScratch(std::size_t rows) {
  if (rows <= scratch_rows_)
    return;
  const std::size_t hidden = config_.backbone.hidden;
  for (Buffer* buffer : {&state_, &normed_, &q_, &k_, &v_})
    *buffer = Buffer(ops_, rows * hidden);
  for (Buffer* buffer : {&gate_, &up_})
    *buffer = Buffer(ops_, rows * config_.backbone.intermediate);
  scratch_rows_ = rows;
}

void LanguageModel::Project(const float* x, std::size_t rows,
                            const Weight& weight, float* y) {
  const PackedProduct product{weight.get(), y};
  ops_.MatMulPacked(x, rows, {&product, 1});
}

void LanguageModel::Run(Stack& stack, std::size_t rows) {
  const LlamaConfig& config = stack.config;
  const std::size_t hidden = config.hidden;
  const std::size_t head_dim = hidden / config.heads;
  const std::size_t kv = head_dim * config.kv_heads;
  const std::size_t total = kBranches * rows;
  const std::size_t first = stack.length;
  if (first + rows > stack.capacity)
    throw std::runtime_error("HeartMuLa: the song exceeds its cache");
  const float* turn = stack.rope.get() + first * head_dim;
  float* x = state_.get();
  const auto norm = [&](const Buffer& scale, float* y) {
    ops_.RmsNorm(x, scale.get(), no_shift_.get(), y, total, hidden,
                 config.norm_epsilon);
  };
  for (std::size_t l = 0; l < stack.layers.size(); ++l) {
    const Layer& layer = stack.layers[l];
    norm(layer.attention_norm, normed_.get());
    const PackedProduct attention[] = {{layer.q.get(), q_.get()},
                                       {layer.k.get(), k_.get()},
                                       {layer.v.get(), v_.get()}};
    ops_.MatMulPacked(normed_.get(), total, attention);
    ops_.Rope(q_.get(), total, config.heads, head_dim, turn, rows);
    ops_.Rope(k_.get(), total, config.kv_heads, head_dim, turn, rows);
    for (std::size_t branch = 0; branch < kBranches; ++branch) {
      const std::size_t at = (l * kBranches + branch) * stack.capacity * kv;
      float* keys = stack.keys.get() + at;
      float* values = stack.values.get() + at;
      ops_.Copy(keys + first * kv, k_.get() + branch * rows * kv, rows * kv);
      ops_.Copy(values + first * kv, v_.get() + branch * rows * kv, rows * kv);
      ops_.CachedAttention(q_.get() + branch * rows * hidden, keys, values,
                           normed_.get() + branch * rows * hidden, first, rows,
                           config.heads, config.kv_heads, head_dim);
    }
    Project(normed_.get(), total, layer.o, q_.get());
    ops_.Add(x, q_.get(), total * hidden);

    norm(layer.mlp_norm, normed_.get());
    const PackedProduct gates[] = {{layer.gate.get(), gate_.get()},
                                   {layer.up.get(), up_.get()}};
    ops_.MatMulPacked(normed_.get(), total, gates);
    ops_.SiluGate(gate_.get(), up_.get(), total * config.intermediate);
    Project(gate_.get(), total, layer.down, q_.get());
    ops_.Add(x, q_.get(), total * hidden);
  }
  norm(stack.norm, x);
  stack.length += rows;
}

std::vector<float> LanguageModel::Step(Stack& stack,
                                       std::span<const float> input) {
  const std::size_t hidden = stack.config.hidden;
  const std::size_t rows = input.size() / (kBranches * hidden);
  ReserveScratch(kBranches * rows);
  ops_.Upload(state_.get(), input);
  Run(stack, rows);
  std::vector<float> last(kBranches * hidden);
  for (std::size_t branch = 0; branch < kBranches; ++branch)
    ops_.Download(std::span(last).subspan(branch * hidden, hidden),
                  state_.get() + ((branch + 1) * rows - 1) * hidden);
  return last;
}

std::vector<float> LanguageModel::EmbedPrompt(const Prompt& prompt) const {
  const std::size_t hidden = config_.backbone.hidden;
  const std::size_t rows = prompt.text.size();
  if (prompt.style_row >= rows)
    throw std::invalid_argument("HeartMuLa prompt without a style row");
  std::vector<float> embedded(kBranches * rows * hidden);
  for (std::size_t r = 0; r < rows; ++r) {
    if (prompt.text[r] >= config_.text_vocabulary)
      throw std::invalid_argument("HeartMuLa text token out of range");
    const auto row = r == prompt.style_row
                         ? style_bias_
                         : text_embeddings_.subspan(
                               prompt.text[r] * hidden, hidden);
    std::ranges::copy(row, embedded.begin() +
                               static_cast<std::ptrdiff_t>(r * hidden));
    std::ranges::copy(unconditional_embedding_,
                      embedded.begin() +
                          static_cast<std::ptrdiff_t>((rows + r) * hidden));
  }
  return embedded;
}

void LanguageModel::Begin(const Prompt& prompt, std::size_t frames) {
  const std::size_t capacity = prompt.text.size() + std::max<std::size_t>(
                                                        frames, 1) - 1;
  if (capacity > config_.backbone.max_positions)
    throw std::invalid_argument("HeartMuLa: the song exceeds the context");
  const std::vector<float> embedded = EmbedPrompt(prompt);
  ReserveCache(backbone_, capacity);
  hidden_ = Step(backbone_, embedded);
}

void LanguageModel::AddCode(std::size_t codebook, std::uint32_t token,
                            float* row) const {
  const std::size_t hidden = config_.backbone.hidden;
  if (token >= config_.audio_vocabulary)
    throw std::invalid_argument("HeartMuLa audio token out of range");
  const float* source =
      audio_embeddings_.data() +
      (codebook * config_.audio_vocabulary + token) * hidden;
  for (std::size_t i = 0; i < hidden; ++i)
    row[i] += source[i];
}

void LanguageModel::Feed(std::span<const std::uint32_t> frame) {
  const std::size_t hidden = config_.backbone.hidden;
  if (hidden_.empty() || frame.size() != config_.codebooks)
    throw std::invalid_argument("HeartMuLa frame");
  std::vector<float> input(kBranches * hidden, 0.0F);
  for (std::size_t c = 0; c < frame.size(); ++c)
    AddCode(c, frame[c], input.data());
  // Audio frames are the same in both branches; only their caches differ.
  std::copy_n(input.data(), hidden, input.data() + hidden);
  hidden_ = Step(backbone_, input);
}

std::vector<float> LanguageModel::Guided(const float* logits, float guidance) {
  const std::size_t vocabulary = config_.audio_vocabulary;
  std::vector<float> both(kBranches * vocabulary);
  ops_.Download(both, logits);
  std::vector<float> guided(vocabulary);
  for (std::size_t i = 0; i < vocabulary; ++i) {
    const float unconditional = both[vocabulary + i];
    guided[i] = unconditional + (both[i] - unconditional) * guidance;
  }
  return guided;
}

std::vector<std::uint32_t> LanguageModel::NextFrame(float guidance,
                                                    const TokenPicker& pick) {
  const std::size_t hidden = config_.backbone.hidden;
  if (hidden_.empty())
    throw std::logic_error("HeartMuLa: no song was started");
  std::vector<std::uint32_t> frame;
  ReserveScratch(2 * kBranches);
  ops_.Upload(normed_.get(), hidden_);
  Project(normed_.get(), kBranches, first_head_, logits_.get());
  frame.push_back(pick(0, Guided(logits_.get(), guidance)));

  // The decoder starts from the backbone's output and the first token.
  std::vector<float> input(2 * kBranches * hidden, 0.0F);
  for (std::size_t branch = 0; branch < kBranches; ++branch) {
    std::copy_n(hidden_.data() + branch * hidden, hidden,
                input.data() + 2 * branch * hidden);
    AddCode(0, frame[0], input.data() + (2 * branch + 1) * hidden);
  }
  decoder_.length = 0;
  for (std::size_t c = 1; c < config_.codebooks; ++c) {
    const std::size_t rows = input.size() / (kBranches * hidden);
    ops_.Upload(normed_.get(), input);
    Project(normed_.get(), kBranches * rows, projection_, state_.get());
    Run(decoder_, rows);
    // The last row of each branch, side by side.
    for (std::size_t branch = 0; branch < kBranches; ++branch)
      ops_.Copy(normed_.get() + branch * hidden,
                state_.get() + ((branch + 1) * rows - 1) * hidden, hidden);
    Project(normed_.get(), kBranches, heads_[c - 1], logits_.get());
    frame.push_back(pick(c, Guided(logits_.get(), guidance)));
    input.assign(kBranches * hidden, 0.0F);
    for (std::size_t branch = 0; branch < kBranches; ++branch)
      AddCode(c, frame[c], input.data() + branch * hidden);
  }
  return frame;
}

}  // namespace gufo::models::heartmula
