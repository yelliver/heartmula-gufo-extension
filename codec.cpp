#include "codec.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace gufo::models::heartmula {
namespace {

constexpr std::size_t kBranches = 2;
constexpr std::size_t kRows = kBranches * kSegmentLatents;
constexpr std::size_t kNarrow = 0;
constexpr std::size_t kWide = 1;
constexpr std::size_t kTimestepDim = 512;
constexpr float kNormEpsilon = 1e-6F;

/// Zero rows ahead of a waveform buffer: kernel 7 at dilation 9.
constexpr std::size_t kMargin = 54;
constexpr std::array<std::size_t, 5> kDilations{1, 3, 5, 7, 9};
/// The latent convolution alone looks ahead, by two frames.
constexpr std::size_t kLookahead = 2;

constexpr std::size_t kOverlapSamples = kContextLatents * kSamplesPerLatent;

float Silu(float x) { return x / (1.0F + std::exp(-x)); }

/// Folds PyTorch's weight norm over the first dimension of `[count][...]`.
std::vector<float> FoldWeightNorm(std::span<const float> magnitude,
                                  std::span<const float> direction) {
  const std::size_t count = magnitude.size();
  const std::size_t size = direction.size() / count;
  std::vector<float> weight(direction.size());
  for (std::size_t o = 0; o < count; ++o) {
    const auto row = direction.subspan(o * size, size);
    double square = 0.0;
    for (const float value : row)
      square += static_cast<double>(value) * value;
    const double scale = magnitude[o] / std::sqrt(square);
    for (std::size_t i = 0; i < size; ++i)
      weight[o * size + i] = static_cast<float>(row[i] * scale);
  }
  return weight;
}

}  // namespace

std::size_t SegmentCount(std::size_t frames) {
  constexpr std::size_t kOverlap = kSegmentCodes - kSegmentHopCodes;
  if (frames <= kSegmentCodes)
    return 1;
  return (frames - kOverlap + kSegmentHopCodes - 1) / kSegmentHopCodes;
}

std::unique_ptr<CodecDecoder> CodecDecoder::Create(
    Ops& ops, const std::filesystem::path& root, std::string* error) {
  if (!CheckCodecConfig(root, error))
    return nullptr;
  std::unique_ptr<CodecDecoder> decoder(new CodecDecoder(ops));
  decoder->checkpoint_ = Checkpoint::Open(root, error);
  if (!decoder->checkpoint_)
    return nullptr;
  try {
    decoder->Load();
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = "HeartCodec: " + std::string(exception.what());
    return nullptr;
  }
  return decoder;
}

// ---- Loading ----

CodecDecoder::Layer CodecDecoder::LoadLinear(const std::string& name,
                                             std::size_t inputs,
                                             std::size_t outputs, bool bias) {
  Layer layer;
  layer.inputs = inputs;
  layer.outputs = outputs;
  layer.weight =
      Buffer(ops_, checkpoint_->Read(name + ".weight", {outputs, inputs}));
  if (bias)
    layer.bias = Buffer(ops_, checkpoint_->Read(name + ".bias", {outputs}));
  return layer;
}

// Input channels [first, first + count) of a kernel-3 convolution as a matrix
// over `Window3` rows, with upstream's division by sqrt(3) folded in.
CodecDecoder::Layer CodecDecoder::LoadWindowed(
    const std::string& name, std::size_t inputs, std::size_t first,
    std::size_t count, std::size_t outputs, bool bias) {
  const float scale = std::numbers::inv_sqrt3_v<float>;
  const auto source = checkpoint_->Read(name + ".weight", {outputs, inputs, 3});
  std::vector<float> weight(outputs * 3 * count);
  for (std::size_t o = 0; o < outputs; ++o)
    for (std::size_t i = 0; i < count; ++i)
      for (std::size_t k = 0; k < 3; ++k)
        weight[(o * 3 + k) * count + i] =
            source[(o * inputs + first + i) * 3 + k] * scale;
  Layer layer;
  layer.inputs = 3 * count;
  layer.outputs = outputs;
  layer.weight = Buffer(ops_, weight);
  if (bias) {
    const auto values = checkpoint_->Read(name + ".bias", {outputs});
    std::vector<float> scaled(values.begin(), values.end());
    for (float& value : scaled)
      value *= scale;
    layer.bias = Buffer(ops_, scaled);
  }
  return layer;
}

CodecDecoder::Layer CodecDecoder::LoadConvolution(const std::string& name,
                                                  std::size_t inputs,
                                                  std::size_t outputs,
                                                  std::size_t kernel) {
  const std::string norm = name + ".parametrizations.weight.original";
  const std::vector<float> source = FoldWeightNorm(
      checkpoint_->Read(norm + "0", {outputs, 1, 1}),
      checkpoint_->Read(norm + "1", {outputs, inputs, kernel}));
  std::vector<float> weight(source.size());
  for (std::size_t k = 0; k < kernel; ++k)
    for (std::size_t o = 0; o < outputs; ++o)
      for (std::size_t i = 0; i < inputs; ++i)
        weight[(k * outputs + o) * inputs + i] =
            source[(o * inputs + i) * kernel + k];
  Layer layer;
  layer.inputs = inputs;
  layer.outputs = outputs;
  layer.taps = kernel;
  layer.weight = Buffer(ops_, weight);
  layer.bias = Buffer(ops_, checkpoint_->Read(name + ".bias", {outputs}));
  return layer;
}

// Output sample t * stride + r is tap r at input t plus tap r + stride at
// t - 1. With the `stride` phases as extra output channels both are plain
// matrices, and the output rows are already in time order.
CodecDecoder::Layer CodecDecoder::LoadUpsample(const std::string& name,
                                               std::size_t inputs,
                                               std::size_t outputs,
                                               std::size_t stride) {
  const std::size_t kernel = 2 * stride;
  const std::string norm = name + ".parametrizations.weight.original";
  // PyTorch normalizes the first dimension: the inputs of a transpose.
  const std::vector<float> source = FoldWeightNorm(
      checkpoint_->Read(norm + "0", {inputs, 1, 1}),
      checkpoint_->Read(norm + "1", {inputs, outputs, kernel}));
  const std::size_t phases = stride * outputs;
  std::vector<float> weight(source.size());
  // Tap 0 reads the earlier input, as in `Convolve`.
  for (std::size_t tap = 0; tap < 2; ++tap)
    for (std::size_t r = 0; r < stride; ++r)
      for (std::size_t o = 0; o < outputs; ++o)
        for (std::size_t i = 0; i < inputs; ++i)
          weight[(tap * phases + r * outputs + o) * inputs + i] =
              source[(i * outputs + o) * kernel + r + (1 - tap) * stride];
  Layer layer;
  layer.inputs = inputs;
  layer.outputs = phases;
  layer.taps = 2;
  layer.weight = Buffer(ops_, weight);
  const auto bias = checkpoint_->Read(name + ".bias", {outputs});
  std::vector<float> repeated;
  for (std::size_t r = 0; r < stride; ++r)
    repeated.insert(repeated.end(), bias.begin(), bias.end());
  layer.bias = Buffer(ops_, repeated);
  return layer;
}

void CodecDecoder::Load() {
  LoadFlow();
  LoadWave();
  (void)ModulationFor(kDefaultCodecSteps);
}

void CodecDecoder::LoadFlow() {
  const std::string flow = "flow_matching.";
  const std::size_t dim = config_.condition_dim;
  const std::size_t code_dim = config_.codebook_dim;
  for (std::size_t c = 0; c < config_.codebooks; ++c)
    codebooks_.push_back(checkpoint_->Read(
        flow + "vq_embed.layers." + std::to_string(c) + "._codebook.embed",
        {1, config_.codebook_size, code_dim}));
  // cond_feature_emb(project_out(sum of codes)) as one affine map.
  const auto project =
      checkpoint_->Read(flow + "vq_embed.project_out.weight", {dim, code_dim});
  const auto project_bias =
      checkpoint_->Read(flow + "vq_embed.project_out.bias", {dim});
  const auto embed =
      checkpoint_->Read(flow + "cond_feature_emb.weight", {dim, dim});
  const auto embed_bias =
      checkpoint_->Read(flow + "cond_feature_emb.bias", {dim});
  condition_weight_.resize(dim * code_dim);
  condition_bias_.resize(dim);
  for (std::size_t o = 0; o < dim; ++o) {
    std::vector<double> row(code_dim, 0.0);
    double bias = embed_bias[o];
    for (std::size_t m = 0; m < dim; ++m) {
      const double factor = embed[o * dim + m];
      for (std::size_t i = 0; i < code_dim; ++i)
        row[i] += factor * project[m * code_dim + i];
      bias += factor * project_bias[m];
    }
    for (std::size_t i = 0; i < code_dim; ++i)
      condition_weight_[o * code_dim + i] = static_cast<float>(row[i]);
    condition_bias_[o] = static_cast<float>(bias);
  }

  const std::string estimator = flow + "estimator.";
  const std::size_t inputs = config_.estimator_input_dim;
  const std::size_t heads = config_.estimator_heads;
  for (const std::size_t s : {kNarrow, kWide}) {
    Stack& stack = stacks_[s];
    const std::string suffix = s == kNarrow ? "" : "_2";
    stack.head_dim = config_.estimator_head_dim * (s + 1);
    stack.width = heads * stack.head_dim;
    // Two thirds of four times the width; both are multiples of 256 already.
    stack.intermediate = stack.width * 8 / 3;
    stack.timestep = estimator + "adaln_single" + suffix + ".";
    stack.table = estimator + "scale_shift_table" + suffix;
    stack.block_prefix = estimator + "transformer_blocks" + suffix + ".";
    const std::size_t layers =
        s == kNarrow ? config_.estimator_layers : config_.estimator_wide_layers;
    for (std::size_t b = 0; b < layers; ++b) {
      const std::string name = stack.block_prefix + std::to_string(b) + ".";
      const auto load = [&](const char* part, std::size_t in, std::size_t out) {
        return LoadLinear(name + part, in, out, false);
      };
      stack.blocks.push_back(
          {.q = load("attn.q_proj", stack.width, stack.width),
           .k = load("attn.k_proj", stack.width, stack.width),
           .v = load("attn.v_proj", stack.width, stack.width),
           .o = load("attn.o_proj", stack.width, stack.width),
           .gate = load("mlp.gate", stack.width, stack.intermediate),
           .up = load("mlp.up", stack.width, stack.intermediate),
           .down = load("mlp.down", stack.intermediate, stack.width)});
    }
    const std::size_t pairs = stack.head_dim / 2;
    std::vector<float> rope(kSegmentLatents * pairs * 2);
    for (std::size_t t = 0; t < kSegmentLatents; ++t)
      for (std::size_t i = 0; i < pairs; ++i) {
        const double angle =
            static_cast<double>(t) *
            std::pow(10000.0, -static_cast<double>(2 * i) /
                                  static_cast<double>(stack.head_dim));
        rope[(t * pairs + i) * 2] = static_cast<float>(std::cos(angle));
        rope[(t * pairs + i) * 2 + 1] = static_cast<float>(std::sin(angle));
      }
    stack.rope = Buffer(ops_, rope);
  }
  const std::size_t narrow = stacks_[kNarrow].width;
  const std::size_t wide = stacks_[kWide].width;
  const std::string connection = estimator + "connection_proj.";
  input_ = {LoadWindowed(estimator + "proj_in.ffn_1", inputs, 0, inputs, narrow,
                         true),
            LoadLinear(estimator + "proj_in.ffn_2", narrow, narrow, true)};
  connection_ = {LoadWindowed(connection + "ffn_1", inputs + narrow, 0, inputs,
                              wide, true),
                 LoadLinear(connection + "ffn_2", wide, wide, true)};
  connection_hidden_ = LoadWindowed(connection + "ffn_1", inputs + narrow,
                                    inputs, narrow, wide, false);
  output_ = {LoadWindowed(estimator + "proj_out.ffn_1", wide, 0, wide,
                          config_.latent_dim, true),
             LoadLinear(estimator + "proj_out.ffn_2", config_.latent_dim,
                        config_.latent_dim, true)};

  estimator_input_ = Buffer(ops_, kRows * inputs);
  window_ = Buffer(ops_, kRows * 3 * wide);
  narrow_ = Buffer(ops_, kRows * narrow);
  wide_ = Buffer(ops_, kRows * wide);
  for (Buffer* buffer : {&normed_, &q_, &k_, &v_})
    *buffer = Buffer(ops_, kRows * wide);
  gate_ = Buffer(ops_, kRows * stacks_[kWide].intermediate);
  up_ = Buffer(ops_, kRows * stacks_[kWide].intermediate);
}

void CodecDecoder::LoadWave() {
  const std::string scalar = "scalar_model.decoder.";
  const std::size_t levels = config_.upsample_factors.size();
  std::size_t channels = config_.waveform_channels << levels;
  wave_input_ =
      LoadConvolution(scalar + "0", config_.channel_latent_dim, channels, 5);
  std::size_t rows = kSegmentLatents;
  std::size_t largest = 0;
  for (std::size_t b = 0; b < levels; ++b) {
    const std::string name = scalar + std::to_string(b + 1) + ".";
    UpBlock block;
    block.stride = config_.upsample_factors[b];
    block.outputs = channels / 2;
    block.upsample =
        LoadUpsample(name + "up_conv.layer", channels, block.outputs,
                     block.stride);
    for (std::size_t r = 0; r < kDilations.size(); ++r) {
      const std::string unit = name + "convs." + std::to_string(r) + ".";
      Residual& residual = block.residuals[r];
      residual.dilation = kDilations[r];
      residual.dilated =
          LoadConvolution(unit + "conv1", block.outputs, block.outputs, 7);
      residual.pointwise =
          LoadConvolution(unit + "conv2", block.outputs, block.outputs, 1);
      residual.slope1 =
          checkpoint_->Read(unit + "activation1.weight", {1}).front();
      residual.slope2 =
          checkpoint_->Read(unit + "activation2.weight", {1}).front();
    }
    channels = block.outputs;
    rows *= block.stride;
    largest = std::max(largest, rows * channels);
    wave_blocks_.push_back(std::move(block));
  }

  const std::string repeat = scalar + std::to_string(levels + 1) + ".";
  const auto weight =
      checkpoint_->Read(repeat + "conv.weight", {channels, channels, 7});
  std::vector<float> taps(weight.size());
  for (std::size_t k = 0; k < 7; ++k)
    for (std::size_t o = 0; o < channels; ++o)
      for (std::size_t i = 0; i < channels; ++i)
        taps[(k * channels + o) * channels + i] =
            weight[(o * channels + i) * 7 + k];
  wave_repeat_.inputs = wave_repeat_.outputs = channels;
  wave_repeat_.taps = 7;
  wave_repeat_.weight = Buffer(ops_, taps);
  wave_repeat_.bias =
      Buffer(ops_, checkpoint_->Read(repeat + "conv.bias", {channels}));
  wave_repeat_slope_ =
      checkpoint_->Read(repeat + "activation.weight", {1}).front();

  const std::string last = scalar + std::to_string(levels + 2);
  const std::string norm = last + ".parametrizations.weight.original";
  const std::vector<float> folded =
      FoldWeightNorm(checkpoint_->Read(norm + "0", {1, 1, 1}),
                     checkpoint_->Read(norm + "1", {1, channels, 7}));
  std::vector<float> output(folded.size());
  for (std::size_t k = 0; k < 7; ++k)
    for (std::size_t i = 0; i < channels; ++i)
      output[k * channels + i] = folded[i * 7 + k];
  wave_output_ = Buffer(ops_, output);
  wave_output_bias_ = checkpoint_->Read(last + ".bias", {1}).front();

  // Every level doubles at least once, so the last buffers are the largest.
  const std::size_t repeated =
      (rows * config_.waveform_repeat + kMargin) * channels;
  const std::size_t margin = kMargin * (config_.waveform_channels << levels);
  wave_latent_ = Buffer(ops_, (kSegmentLatents + 2 * kLookahead) *
                                  config_.channel_latent_dim);
  wave_a_ = Buffer(ops_, repeated + margin);
  wave_b_ = Buffer(ops_, repeated + margin);
  wave_c_ = Buffer(ops_, largest);
  wave_d_ = Buffer(ops_, largest);
}

// ---- Flow matching ----

// The step times depend only on the step count, so the timestep networks run
// once per count, over all steps as rows.
const CodecDecoder::Modulation& CodecDecoder::ModulationFor(int steps) {
  if (const auto found = modulations_.find(steps); found != modulations_.end())
    return found->second;
  const auto count = static_cast<std::size_t>(steps);
  // MatMul has no single-row form on every device.
  const std::size_t rows = std::max<std::size_t>(count, 2);
  std::vector<float> waves(rows * kTimestepDim, 0.0F);
  constexpr std::size_t kHalf = kTimestepDim / 2;
  for (std::size_t s = 0; s < count; ++s) {
    const double time = static_cast<double>(s) / steps;
    for (std::size_t i = 0; i < kHalf; ++i) {
      const double angle =
          1000.0 * time *
          std::exp(-std::log(10000.0) * static_cast<double>(i) / kHalf);
      waves[s * kTimestepDim + i] = static_cast<float>(std::cos(angle));
      waves[s * kTimestepDim + kHalf + i] = static_cast<float>(std::sin(angle));
    }
  }

  Modulation result;
  for (const std::size_t s : {kNarrow, kWide}) {
    const Stack& stack = stacks_[s];
    const std::size_t width = stack.width;
    const auto run = [&](const std::string& name, std::size_t inputs,
                         std::size_t outputs, const std::vector<float>& x) {
      const Layer layer =
          LoadLinear(stack.timestep + name, inputs, outputs, true);
      const Buffer source(ops_, x);
      const Buffer target(ops_, rows * outputs);
      Apply(layer, source.get(), rows, target.get());
      std::vector<float> y(rows * outputs);
      ops_.Download(y, target.get());
      return y;
    };
    const auto silu = [](std::vector<float> x) {
      for (float& value : x)
        value = Silu(value);
      return x;
    };
    const std::vector<float> embedded =
        run("emb.timestep_embedder.linear_2", width, width,
            silu(run("emb.timestep_embedder.linear_1", kTimestepDim, width,
                     waves)));
    const std::vector<float> shared =
        run("linear", width, 6 * width, silu(embedded));

    const std::size_t layers = stack.blocks.size();
    const std::size_t stride = (layers * 6 + 2) * width;
    std::vector<float> values(count * stride);
    for (std::size_t b = 0; b < layers; ++b) {
      const std::string name = stack.block_prefix + std::to_string(b) + ".";
      const auto table =
          checkpoint_->Read(name + "scale_shift_table", {6, width});
      const std::array norms{
          checkpoint_->Read(name + "attn_norm.weight", {width}),
          checkpoint_->Read(name + "mlp_norm.weight", {width})};
      for (std::size_t step = 0; step < count; ++step)
        for (std::size_t half = 0; half < 2; ++half)
          for (std::size_t c = 0; c < width; ++c) {
            // Upstream's order: shift, scale, gate.
            const auto at = [&](std::size_t part) {
              const std::size_t index = (half * 3 + part) * width + c;
              return table[index] + shared[step * 6 * width + index];
            };
            float* target =
                values.data() + step * stride + (b * 6 + half * 3) * width + c;
            target[0] = norms[half][c] * (1.0F + at(1));
            target[width] = at(0);
            target[2 * width] = at(2);
          }
    }
    const auto table = checkpoint_->Read(stack.table, {2, width});
    for (std::size_t step = 0; step < count; ++step)
      for (std::size_t c = 0; c < width; ++c) {
        const float time = embedded[step * width + c];
        float* target =
            values.data() + step * stride + layers * 6 * width + c;
        target[0] = 1.0F + table[width + c] + time;
        target[width] = table[c] + time;
      }
    result.stacks[s] = Buffer(ops_, values);
    result.stride[s] = stride;
  }
  // Only the released step count stays beside the latest other one.
  std::erase_if(modulations_, [](const auto& entry) {
    return entry.first != kDefaultCodecSteps;
  });
  return modulations_.emplace(steps, std::move(result)).first->second;
}

void CodecDecoder::Apply(const Layer& layer, const float* x, std::size_t rows,
                         float* y) {
  ops_.MatMul(x, rows, layer.inputs, layer.weight.get(), layer.outputs, y,
              false);
  if (layer.bias.get() != nullptr)
    ops_.AddBias(y, rows, layer.outputs, layer.bias.get());
}

// The blocks and the final modulated norm of one stack, in place.
void CodecDecoder::RunStack(const Stack& stack, const float* modulation,
                            float* x) {
  const std::size_t width = stack.width;
  const std::size_t heads = config_.estimator_heads;
  const float* part = modulation;
  for (const Block& block : stack.blocks) {
    ops_.RmsNorm(x, part, part + width, normed_.get(), kRows, width,
                 kNormEpsilon);
    Apply(block.q, normed_.get(), kRows, q_.get());
    Apply(block.k, normed_.get(), kRows, k_.get());
    Apply(block.v, normed_.get(), kRows, v_.get());
    for (const Buffer* buffer : {&q_, &k_})
      ops_.Rope(buffer->get(), kRows, heads, stack.head_dim, stack.rope.get(),
                kSegmentLatents);
    for (std::size_t branch = 0; branch < kBranches; ++branch) {
      const std::size_t offset = branch * kSegmentLatents * width;
      ops_.Attention(q_.get() + offset, k_.get() + offset, v_.get() + offset,
                     normed_.get() + offset, kSegmentLatents, heads,
                     stack.head_dim);
    }
    Apply(block.o, normed_.get(), kRows, q_.get());
    ops_.AddGated(x, q_.get(), part + 2 * width, kRows, width);
    part += 3 * width;

    ops_.RmsNorm(x, part, part + width, normed_.get(), kRows, width,
                 kNormEpsilon);
    Apply(block.gate, normed_.get(), kRows, gate_.get());
    Apply(block.up, normed_.get(), kRows, up_.get());
    ops_.SiluGate(gate_.get(), up_.get(), kRows * stack.intermediate);
    Apply(block.down, gate_.get(), kRows, q_.get());
    ops_.AddGated(x, q_.get(), part + 2 * width, kRows, width);
    part += 3 * width;
  }
  ops_.LayerNorm(x, part, part + width, x, kRows, width, kNormEpsilon);
}

std::vector<float> CodecDecoder::Estimate(std::span<const float> input,
                                          int steps, int step) {
  const std::size_t inputs = config_.estimator_input_dim;
  const std::size_t narrow = stacks_[kNarrow].width;
  const std::size_t wide = stacks_[kWide].width;
  if (steps < 1 || step < 0 || step >= steps || input.size() != kRows * inputs)
    throw std::invalid_argument("HeartCodec estimator input");
  const Modulation& modulation = ModulationFor(steps);
  const auto at = [&](std::size_t s) {
    return modulation.stacks[s].get() +
           static_cast<std::size_t>(step) * modulation.stride[s];
  };

  ops_.Upload(estimator_input_.get(), input);
  ops_.Window3(estimator_input_.get(), kRows, inputs, kSegmentLatents,
               window_.get());
  Apply(input_.convolution, window_.get(), kRows, q_.get());
  Apply(input_.linear, q_.get(), kRows, narrow_.get());
  // The connection convolves the input and the first stack side by side; its
  // two halves are added instead, and the first one reuses this window.
  Apply(connection_.convolution, window_.get(), kRows, wide_.get());
  RunStack(stacks_[kNarrow], at(kNarrow), narrow_.get());

  ops_.Window3(narrow_.get(), kRows, narrow, kSegmentLatents, window_.get());
  ops_.MatMul(window_.get(), kRows, connection_hidden_.inputs,
              connection_hidden_.weight.get(), wide, wide_.get(), true);
  // `normed_` is scratch here; the stack overwrites it before reading.
  Apply(connection_.linear, wide_.get(), kRows, normed_.get());
  std::swap(wide_, normed_);
  RunStack(stacks_[kWide], at(kWide), wide_.get());

  ops_.Window3(wide_.get(), kRows, wide, kSegmentLatents, window_.get());
  Apply(output_.convolution, window_.get(), kRows, q_.get());
  Apply(output_.linear, q_.get(), kRows, k_.get());
  std::vector<float> velocity(kRows * config_.latent_dim);
  ops_.Download(velocity, k_.get());
  return velocity;
}

std::vector<float> CodecDecoder::Condition(std::span<const std::uint32_t> codes,
                                           std::size_t frames,
                                           std::size_t first) const {
  if (frames == 0 || codes.size() != config_.codebooks * frames)
    throw std::invalid_argument("HeartCodec needs eight codes per frame");
  const std::size_t dim = config_.condition_dim;
  const std::size_t code_dim = config_.codebook_dim;
  std::vector<float> condition(kSegmentLatents * dim);
  std::vector<float> sum(code_dim);
  for (std::size_t t = 0; t < kSegmentCodes; ++t) {
    std::ranges::fill(sum, 0.0F);
    for (std::size_t c = 0; c < config_.codebooks; ++c) {
      const std::uint32_t code = codes[c * frames + (first + t) % frames];
      if (code >= config_.codebook_size)
        throw std::invalid_argument("HeartCodec code " + std::to_string(code) +
                                    " is outside the codebook");
      for (std::size_t i = 0; i < code_dim; ++i)
        sum[i] += codebooks_[c][code * code_dim + i];
    }
    float* row = condition.data() + t * kLatentsPerCode * dim;
    for (std::size_t o = 0; o < dim; ++o) {
      float value = condition_bias_[o];
      for (std::size_t i = 0; i < code_dim; ++i)
        value += condition_weight_[o * code_dim + i] * sum[i];
      row[o] = value;
    }
    for (std::size_t j = 1; j < kLatentsPerCode; ++j)
      std::copy_n(row, dim, row + j * dim);
  }
  return condition;
}

bool CodecDecoder::Solve(std::span<const float> noise,
                         std::span<const float> context,
                         std::size_t context_rows,
                         std::span<const float> condition, int steps,
                         float guidance, const std::function<bool()>& on_step,
                         std::vector<float>* latents) {
  const std::size_t dim = config_.latent_dim;
  const std::size_t inputs = config_.estimator_input_dim;
  const std::size_t condition_dim = config_.condition_dim;
  const std::size_t size = kSegmentLatents * dim;
  if (steps < 1 || noise.size() != size || context.size() != size ||
      condition.size() != kSegmentLatents * condition_dim ||
      context_rows > kSegmentLatents)
    throw std::invalid_argument("HeartCodec segment");
  std::vector<float> x(noise.begin(), noise.end());
  // Branch 0 is unconditional: its conditioning stays zero.
  std::vector<float> input(kRows * inputs, 0.0F);
  for (std::size_t branch = 0; branch < kBranches; ++branch)
    for (std::size_t t = 0; t < kSegmentLatents; ++t) {
      float* row = input.data() + (branch * kSegmentLatents + t) * inputs;
      std::copy_n(context.data() + t * dim, dim, row + dim);
      if (branch == 1)
        std::copy_n(condition.data() + t * condition_dim, condition_dim,
                    row + 2 * dim);
    }
  for (int step = 0; step < steps; ++step) {
    const float time = static_cast<float>(step) / static_cast<float>(steps);
    const float next = static_cast<float>(step + 1) / static_cast<float>(steps);
    // The context follows its known path instead of the solver's.
    for (std::size_t i = 0; i < context_rows * dim; ++i)
      x[i] = (1.0F - (1.0F - 1e-6F) * time) * noise[i] + time * context[i];
    for (std::size_t branch = 0; branch < kBranches; ++branch)
      for (std::size_t t = 0; t < kSegmentLatents; ++t)
        std::copy_n(x.data() + t * dim, dim,
                    input.data() + (branch * kSegmentLatents + t) * inputs);
    const std::vector<float> velocity = Estimate(input, steps, step);
    for (std::size_t i = 0; i < size; ++i) {
      const float unconditional = velocity[i];
      x[i] += (next - time) *
              (unconditional + guidance * (velocity[size + i] - unconditional));
    }
    if (on_step && !on_step())
      return false;
  }
  *latents = std::move(x);
  return true;
}

// ---- Waveform ----

// `first` points at the row tap 0 reads for output row 0.
void CodecDecoder::Convolve(const Layer& layer, std::size_t dilation,
                            const float* first, std::size_t rows, float* y) {
  for (std::size_t tap = 0; tap < layer.taps; ++tap)
    ops_.MatMul(first + tap * dilation * layer.inputs, rows, layer.inputs,
                layer.weight.get() + tap * layer.outputs * layer.inputs,
                layer.outputs, y, tap > 0);
  ops_.AddBias(y, rows, layer.outputs, layer.bias.get());
}

std::vector<float> CodecDecoder::DecodeWave(std::span<const float> latents,
                                            std::size_t samples) {
  const std::size_t dim = config_.channel_latent_dim;
  if (latents.size() != kSegmentLatents * config_.latent_dim || samples == 0 ||
      samples > kSegmentLatents * kSamplesPerLatent)
    throw std::invalid_argument("HeartCodec latents");
  // Everything after the first convolution is causal, so later latents than
  // its lookahead cannot reach the samples asked for.
  const std::size_t frames =
      (samples + kSamplesPerLatent - 1) / kSamplesPerLatent;
  std::vector<float> audio(2 * samples);
  std::vector<float> padded((frames + 2 * kLookahead) * dim);
  for (std::size_t channel = 0; channel < 2; ++channel) {
    std::ranges::fill(padded, 0.0F);
    for (std::size_t t = 0; t < std::min(frames + kLookahead, kSegmentLatents);
         ++t)
      for (std::size_t i = 0; i < dim; ++i)
        // The scalar quantizer: ninths, rounded half to even as torch.round.
        padded[(t + kLookahead) * dim + i] =
            std::nearbyint(9.0F * latents[(t * 2 + channel) * dim + i]) / 9.0F;
    ops_.Upload(wave_latent_.get(), padded);

    std::size_t rows = frames;
    std::size_t channels = wave_input_.outputs;
    ops_.Zero(wave_a_.get(), kMargin * channels);
    Convolve(wave_input_, 1, wave_latent_.get(), rows,
             wave_a_.get() + kMargin * channels);
    for (const UpBlock& block : wave_blocks_) {
      const float* source = wave_a_.get() + (kMargin - 1) * channels;
      channels = block.outputs;
      float* x = wave_b_.get() + kMargin * channels;
      ops_.Zero(wave_b_.get(), kMargin * channels);
      Convolve(block.upsample, 1, source, rows, x);
      rows *= block.stride;
      for (const Residual& residual : block.residuals) {
        Convolve(residual.dilated, residual.dilation,
                 x - 6 * residual.dilation * channels, rows, wave_c_.get());
        ops_.PRelu(wave_c_.get(), residual.slope1, rows * channels);
        Convolve(residual.pointwise, 1, wave_c_.get(), rows, wave_d_.get());
        ops_.PRelu(wave_d_.get(), residual.slope2, rows * channels);
        ops_.Add(x, wave_d_.get(), rows * channels);
      }
      std::swap(wave_a_, wave_b_);
    }
    ops_.Zero(wave_b_.get(), kMargin * channels);
    ops_.RepeatRows(wave_a_.get() + kMargin * channels, rows, channels,
                    config_.waveform_repeat,
                    wave_b_.get() + kMargin * channels);
    rows *= config_.waveform_repeat;
    float* x = wave_a_.get() + kMargin * channels;
    ops_.Zero(wave_a_.get(), kMargin * channels);
    Convolve(wave_repeat_, 1, wave_b_.get() + (kMargin - 6) * channels, rows,
             x);
    ops_.PRelu(x, wave_repeat_slope_, rows * channels);
    ops_.ConvolveToOne(x, rows, channels, wave_output_.get(), 7,
                       wave_output_bias_, wave_c_.get());
    ops_.Download(std::span(audio).subspan(channel * samples, samples),
                  wave_c_.get());
  }
  return audio;
}

bool CodecDecoder::Decode(std::span<const std::uint32_t> codes,
                          std::size_t frames, int steps, float guidance,
                          const NoiseSource& noise,
                          const CodecProgress& progress,
                          std::vector<float>* audio) {
  const std::size_t segments = SegmentCount(frames);
  const std::size_t dim = config_.latent_dim;
  const std::size_t total = frames * kSamplesPerCode;
  const std::size_t hop = kSegmentHopCodes * kSamplesPerCode;
  audio->assign(2 * total, 0.0F);
  std::vector<float> start(kSegmentLatents * dim);
  std::vector<float> latents;
  std::size_t completed = 0;
  const auto on_step = [&] {
    ++completed;
    return !progress ||
           progress(completed, segments * static_cast<std::size_t>(steps));
  };
  for (std::size_t s = 0; s < segments; ++s) {
    const std::vector<float> condition =
        Condition(codes, frames, s * kSegmentHopCodes);
    std::vector<float> context(kSegmentLatents * dim, 0.0F);
    const std::size_t context_rows = s == 0 ? 0 : kContextLatents;
    std::copy_n(latents.end() - static_cast<std::ptrdiff_t>(
                                    std::min(context_rows * dim,
                                             latents.size())),
                context_rows * dim, context.begin());
    noise(s, start);
    if (!Solve(start, context, context_rows, condition, steps, guidance,
               on_step, &latents))
      return false;
    std::copy_n(context.begin(), context_rows * dim, latents.begin());

    const std::size_t offset = s * hop;
    const std::size_t samples =
        std::min(total - offset, kSegmentLatents * kSamplesPerLatent);
    const std::vector<float> wave = DecodeWave(latents, samples);
    for (std::size_t channel = 0; channel < 2; ++channel) {
      const float* source = wave.data() + channel * samples;
      float* target = audio->data() + channel * total + offset;
      std::size_t i = 0;
      // A linear crossfade over what the previous segment also covers.
      for (; s > 0 && i < std::min(kOverlapSamples, samples); ++i) {
        const double weight =
            static_cast<double>(i) / static_cast<double>(kOverlapSamples - 1);
        target[i] = static_cast<float>(target[i] * (1.0 - weight) +
                                       source[i] * weight);
      }
      std::copy(source + i, source + samples, target + i);
    }
  }
  return true;
}

}  // namespace gufo::models::heartmula
