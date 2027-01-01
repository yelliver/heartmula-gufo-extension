// Every GPU operator against its CPU twin on random data, in the shapes the
// codec uses or close to them. Needs a GPU but no model files.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "hip/hip_ops.hpp"
#include "ops.hpp"
#include "tests/support/cpu_ops.hpp"

namespace heartmula = gufo::models::heartmula;
using heartmula::Buffer;
using heartmula::Ops;

namespace {

int failures = 0;

std::vector<float> Random(std::size_t count, unsigned seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<float> distribution(-2.0F, 2.0F);
  std::vector<float> values(count);
  for (float& value : values)
    value = distribution(generator);
  return values;
}

/// Runs `body` on both devices; it returns the output buffer to compare.
void Compare(const std::string& name, Ops& cpu, Ops& gpu, double limit,
             const std::function<std::vector<float>(Ops&)>& body) {
  const std::vector<float> expected = body(cpu);
  const std::vector<float> actual = body(gpu);
  double worst = 0.0;
  double largest = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    finite = finite && std::isfinite(actual[i]);
    worst = std::max(worst, std::abs(double{actual[i]} - expected[i]));
    largest = std::max(largest, std::abs(double{expected[i]}));
  }
  const bool ok = finite && worst <= limit * largest;
  std::cout << (ok ? "ok   " : "FAIL ") << name << ": worst difference "
            << worst << " of " << largest << '\n';
  failures += !ok;
}

std::vector<float> Read(Ops& ops, const Buffer& buffer) {
  std::vector<float> values(buffer.size());
  ops.Download(values, buffer.get());
  return values;
}

}  // namespace

int main() {
  const std::unique_ptr<Ops> cpu = heartmula::testing::MakeCpuOps();
  std::unique_ptr<Ops> gpu;
  try {
    gpu = heartmula::hip::MakeHipOps();
  } catch (const std::exception& exception) {
    std::cout << "skip: " << exception.what() << '\n';
    return 77;
  }
  const auto compare = [&](const std::string& name, double limit,
                           const std::function<std::vector<float>(Ops&)>& body) {
    try {
      Compare(name, *cpu, *gpu, limit, body);
    } catch (const std::exception& exception) {
      std::cout << "FAIL " << name << ": " << exception.what() << '\n';
      ++failures;
    }
  };

  struct Shape {
    std::size_t rows, inputs, outputs;
  };
  // Transformer, timestep network, upsampling and waveform shapes.
  for (const Shape& s : {Shape{149, 1536, 4096}, Shape{2, 512, 1536},
                         Shape{74, 2048, 5120}, Shape{5000, 64, 64},
                         Shape{74, 128, 2048}})
    for (const bool accumulate : {false, true})
      compare("matmul " + std::to_string(s.rows) + "x" +
                  std::to_string(s.inputs) + "x" + std::to_string(s.outputs) +
                  (accumulate ? " accumulated" : ""),
              1e-4, [&](Ops& ops) {
                const Buffer x(ops, Random(s.rows * s.inputs, 1));
                const Buffer w(ops, Random(s.inputs * s.outputs, 2));
                const Buffer y(ops, Random(s.rows * s.outputs, 3));
                ops.MatMul(x.get(), s.rows, s.inputs, w.get(), s.outputs,
                           y.get(), accumulate);
                return Read(ops, y);
              });
  for (const std::size_t cols : {1536U, 3072U, 7U}) {
    const std::size_t rows = 33;
    const std::string label = " of " + std::to_string(cols);
    for (const bool center : {false, true})
      compare((center ? "layer norm" : "rms norm") + label, 1e-5,
              [&](Ops& ops) {
                const Buffer x(ops, Random(rows * cols, 1));
                const Buffer gain(ops, Random(cols, 2));
                const Buffer shift(ops, Random(cols, 3));
                if (center)
                  ops.LayerNorm(x.get(), gain.get(), shift.get(), x.get(), rows,
                                cols, 1e-6F);
                else
                  ops.RmsNorm(x.get(), gain.get(), shift.get(), x.get(), rows,
                              cols, 1e-6F);
                return Read(ops, x);
              });
    compare("bias, gated and plain add" + label, 1e-6, [&](Ops& ops) {
      const Buffer x(ops, Random(rows * cols, 1));
      const Buffer h(ops, Random(rows * cols, 2));
      const Buffer row(ops, Random(cols, 3));
      ops.AddBias(x.get(), rows, cols, row.get());
      ops.AddGated(x.get(), h.get(), row.get(), rows, cols);
      ops.Add(x.get(), h.get(), rows * cols);
      return Read(ops, x);
    });
  }
  for (const std::size_t head_dim : {64U, 128U}) {
    const std::size_t rows = 744;
    const std::size_t heads = 24;
    const std::string label = " with heads of " + std::to_string(head_dim);
    compare("rope" + label, 1e-6, [&](Ops& ops) {
      const Buffer x(ops, Random(rows * heads * head_dim, 1));
      const Buffer table(ops, Random(rows / 2 * head_dim, 2));
      ops.Rope(x.get(), rows, heads, head_dim, table.get(), rows / 2);
      return Read(ops, x);
    });
    compare("attention" + label, 1e-4, [&](Ops& ops) {
      const std::size_t size = rows * heads * head_dim;
      const Buffer q(ops, Random(size, 1));
      const Buffer k(ops, Random(size, 2));
      const Buffer v(ops, Random(size, 3));
      const Buffer y(ops, size);
      ops.Attention(q.get(), k.get(), v.get(), y.get(), rows, heads, head_dim);
      return Read(ops, y);
    });
  }
  for (const std::size_t rows : {1U, 2U, 3U, 4U, 130U})
    compare("packed products of " + std::to_string(rows) + " rows", 1e-4,
            [&](Ops& ops) {
              // The prompt path has no product with one output.
              constexpr std::size_t kInputs = 776;
              constexpr std::size_t kOutputs[] = {1029, 64, 7};
              std::vector<Buffer> weights;
              std::vector<Buffer> targets;
              std::vector<heartmula::PackedProduct> products;
              for (const std::size_t outputs : kOutputs) {
                std::vector<float> values =
                    Random(kInputs * outputs, static_cast<unsigned>(outputs));
                // Small ones that only fit as escapes, many in one row.
                for (std::size_t i = 0; i < values.size(); i += 97)
                  values[i] *= 1e-6F;
                for (std::size_t i = 1; i < 90; ++i)
                  values[i] *= 1e-7F;
                weights.emplace_back(
                    ops, heartmula::PackBf16(
                             kInputs, outputs,
                             [&](std::size_t o, std::size_t i) {
                               return values[o * kInputs + i];
                             }));
                targets.emplace_back(ops, rows * outputs);
                products.push_back(
                    {heartmula::PackedView(weights.back().get(), kInputs,
                                           outputs),
                     targets.back().get()});
              }
              const Buffer x(ops, Random(rows * kInputs, 2));
              ops.MatMulPacked(x.get(), rows, products);
              std::vector<float> all;
              for (const Buffer& target : targets) {
                const std::vector<float> part = Read(ops, target);
                all.insert(all.end(), part.begin(), part.end());
              }
              return all;
            });
  struct Cached {
    std::size_t first, rows, heads, kv_heads, head_dim;
  };
  for (const Cached& c :
       {Cached{0, 1, 8, 4, 384}, Cached{0, 2, 8, 4, 384},
        Cached{0, 70, 24, 8, 128}, Cached{8191, 1, 24, 8, 128}})
    compare("cached attention, " + std::to_string(c.rows) + " rows after " +
                std::to_string(c.first),
            1e-4, [&](Ops& ops) {
              const std::size_t length = c.first + c.rows;
              const std::size_t width = c.heads * c.head_dim;
              const Buffer q(ops, Random(c.rows * width, 1));
              const Buffer k(ops, Random(length * c.kv_heads * c.head_dim, 2));
              const Buffer v(ops, Random(length * c.kv_heads * c.head_dim, 3));
              const Buffer y(ops, c.rows * width);
              ops.CachedAttention(q.get(), k.get(), v.get(), y.get(), c.first,
                                  c.rows, c.heads, c.kv_heads, c.head_dim);
              return Read(ops, y);
            });
  compare("copy", 0.0, [](Ops& ops) {
    const Buffer x(ops, Random(1000, 1));
    const Buffer y(ops, 1000);
    ops.Copy(y.get() + 100, x.get(), 900);
    return Read(ops, y);
  });
  compare("silu gate and prelu", 1e-6, [](Ops& ops) {
    const Buffer x(ops, Random(100003, 1));
    const Buffer up(ops, Random(100003, 2));
    ops.SiluGate(x.get(), up.get(), x.size());
    ops.PRelu(x.get(), 0.25F, x.size());
    return Read(ops, x);
  });
  compare("window", 0.0, [](Ops& ops) {
    const Buffer x(ops, Random(20 * 37, 1));
    const Buffer y(ops, 20 * 3 * 37);
    ops.Window3(x.get(), 20, 37, 10, y.get());
    return Read(ops, y);
  });
  compare("repeated rows", 0.0, [](Ops& ops) {
    const Buffer x(ops, Random(101 * 64, 1));
    const Buffer y(ops, 101 * 2 * 64);
    ops.RepeatRows(x.get(), 101, 64, 2, y.get());
    return Read(ops, y);
  });
  compare("output convolution", 1e-5, [](Ops& ops) {
    const Buffer x(ops, Random((5000 + 6) * 64, 1));
    const Buffer w(ops, Random(7 * 64, 2));
    const Buffer y(ops, 5000);
    ops.ConvolveToOne(x.get() + 6 * 64, 5000, 64, w.get(), 7, 0.5F, y.get());
    return Read(ops, y);
  });
  std::cout << failures << " failure(s)\n";
  return failures == 0 ? 0 : 1;
}
