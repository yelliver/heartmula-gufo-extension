#ifndef GUFO_MODELS_HEARTMULA_PACKED_HPP_
#define GUFO_MODELS_HEARTMULA_PACKED_HPP_

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace gufo::models::heartmula {

// BF16 weights in 12 bits without loss. A row's exponents lie close together,
// so four bits name each one relative to the row's largest:
//
//   sign (1) | code (4) | mantissa (7),  exponent = code + base[row]
//
// Code 0 marks a zero. The few values too small for the code are also stored
// as 0, and listed beside the row with their column: the escapes.
//
// The language model reads its weights once per step, and that read takes
// most of the step, so a quarter fewer bytes is time saved.

/// A packed matrix `[outputs][inputs]` in device or host memory.
struct PackedMatrix {
  /// `[outputs][inputs / 8][3]`: eight values, the first in the low bits.
  const std::uint32_t* words{nullptr};
  /// `[outputs]`, added to the codes modulo 2^32.
  const std::uint32_t* bases{nullptr};
  /// `[outputs + 1]` bounds of each row's escapes.
  const std::uint32_t* starts{nullptr};
  /// `[...][column, FP32 bits]`.
  const std::uint32_t* escapes{nullptr};
  std::size_t inputs{0};
  std::size_t outputs{0};
};

/// Where the parts of a packed matrix start in its one block of 32-bit words.
[[nodiscard]] inline PackedMatrix PackedView(const float* data,
                                             std::size_t inputs,
                                             std::size_t outputs) {
  const auto* words = reinterpret_cast<const std::uint32_t*>(data);
  const std::uint32_t* bases = words + outputs * (inputs / 8) * 3;
  const std::uint32_t* starts = bases + outputs;
  return {words, bases, starts, starts + outputs + 1, inputs, outputs};
}

/// The FP32 bits of a 12-bit value that is no escape.
[[nodiscard]] constexpr std::uint32_t UnpackBits(std::uint32_t value,
                                                 std::uint32_t base) {
  return (value & 0x780U) == 0
             ? 0U
             : ((value & 0x800U) << 20U) |
                   (((value & 0x7FFU) << 16U) + (base << 23U));
}

/// Round to nearest even, as PyTorch's conversion.
[[nodiscard]] inline std::uint32_t RoundToBf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return (bits + 0x7FFFU + ((bits >> 16U) & 1U)) & 0xFFFF0000U;
}

/// Packs `value(output, input)`, rounded to BF16. `value` runs on several
/// threads. The result holds 32-bit words for `PackedView`, as the operators'
/// memory is counted in floats.
template<typename Value>
[[nodiscard]] std::vector<float> PackBf16(std::size_t inputs,
                                          std::size_t outputs,
                                          const Value& value) {
  if (inputs == 0 || inputs % 8 != 0 || outputs == 0)
    throw std::runtime_error("a packed matrix needs a multiple of 8 inputs");
  const std::size_t stride = inputs / 8 * 3;
  std::vector<std::uint32_t> words(outputs * stride + 2 * outputs + 1);
  std::uint32_t* const bases = words.data() + outputs * stride;
  std::uint32_t* const starts = bases + outputs;
  std::vector<std::vector<std::uint32_t>> escapes(outputs);
  std::atomic<bool> finite{true};
  const auto pack_rows = [&](std::size_t first, std::size_t last) {
    std::vector<std::uint32_t> row(inputs);
    for (std::size_t o = first; o < last; ++o) {
      std::uint32_t largest = 0;
      for (std::size_t i = 0; i < inputs; ++i) {
        row[i] = RoundToBf16(value(o, i));
        largest = std::max(largest, (row[i] >> 23U) & 0xFFU);
      }
      if (largest == 0xFFU)
        finite = false;
      const std::uint32_t base = largest - 15U;
      bases[o] = base;
      std::uint32_t* const target = words.data() + o * stride;
      for (std::size_t i = 0; i < inputs; ++i) {
        const std::uint32_t exponent = (row[i] >> 23U) & 0xFFU;
        const std::uint32_t code = exponent - base;
        if (exponent == 0 || code == 0 || code > 15) {
          if ((row[i] & 0x7FFFFFFFU) != 0) {
            escapes[o].push_back(static_cast<std::uint32_t>(i));
            escapes[o].push_back(row[i]);
          }
          continue;
        }
        const std::uint32_t packed = (row[i] >> 31U << 11U) | (code << 7U) |
                                     ((row[i] >> 16U) & 0x7FU);
        const std::size_t bit = i % 8 * 12;
        std::uint32_t* const group = target + i / 8 * 3;
        group[bit / 32] |= packed << (bit % 32);
        if (bit % 32 > 20)
          group[bit / 32 + 1] |= packed >> (32 - bit % 32);
      }
    }
  };
  const std::size_t count = std::clamp<std::size_t>(
      std::thread::hardware_concurrency(), 1, std::min<std::size_t>(outputs, 16));
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < count; ++t)
    threads.emplace_back(pack_rows, outputs * t / count,
                         outputs * (t + 1) / count);
  for (std::thread& thread : threads)
    thread.join();
  if (!finite)
    throw std::runtime_error("a weight is not finite");
  for (std::size_t o = 0; o < outputs; ++o)
    starts[o + 1] =
        starts[o] + static_cast<std::uint32_t>(escapes[o].size() / 2);
  for (const auto& row : escapes)
    words.insert(words.end(), row.begin(), row.end());
  std::vector<float> packed(words.size());
  std::memcpy(packed.data(), words.data(), words.size() * sizeof(float));
  return packed;
}

/// The FP32 matrix behind a packed one in host memory.
[[nodiscard]] inline std::vector<float> Unpack(const PackedMatrix& matrix) {
  std::vector<float> values(matrix.outputs * matrix.inputs);
  for (std::size_t o = 0; o < matrix.outputs; ++o) {
    for (std::size_t i = 0; i < matrix.inputs; ++i) {
      const std::uint32_t* group =
          matrix.words + (o * (matrix.inputs / 8) + i / 8) * 3;
      const std::size_t bit = i % 8 * 12;
      std::uint32_t value = group[bit / 32] >> (bit % 32);
      if (bit % 32 > 20)
        value |= group[bit / 32 + 1] << (32 - bit % 32);
      values[o * matrix.inputs + i] =
          std::bit_cast<float>(UnpackBits(value & 0xFFFU, matrix.bases[o]));
    }
    for (std::uint32_t e = matrix.starts[o]; e < matrix.starts[o + 1]; ++e)
      values[o * matrix.inputs + matrix.escapes[2 * e]] =
          std::bit_cast<float>(matrix.escapes[2 * e + 1]);
  }
  return values;
}

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_PACKED_HPP_
