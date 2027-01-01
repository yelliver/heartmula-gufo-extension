#ifndef GUFO_MODELS_HEARTMULA_CHECKPOINT_HPP_
#define GUFO_MODELS_HEARTMULA_CHECKPOINT_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/platform/mapped_file.hpp>
#include <initializer_list>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::heartmula {

/// The memory-mapped FP32 tensors of a sharded safetensors checkpoint.
class Checkpoint {
public:
  /// Maps the shards `model.safetensors.index.json` names in `root`.
  [[nodiscard]] static std::unique_ptr<Checkpoint> Open(
      const std::filesystem::path& root, std::string* error);

  /// The values of a tensor, valid while the checkpoint lives. Throws
  /// std::runtime_error unless it is F32 with this shape.
  [[nodiscard]] std::span<const float> Read(
      std::string_view name, std::initializer_list<std::size_t> shape) const;

private:
  struct Tensor {
    std::vector<std::uint64_t> shape;
    bool is_f32{false};
    const std::uint8_t* data{nullptr};
    std::size_t bytes{0};
  };

  Checkpoint() = default;

  std::vector<platform::ReadOnlyMappedFile> files_;
  std::map<std::string, Tensor, std::less<>> tensors_;
};

}  // namespace gufo::models::heartmula

#endif  // GUFO_MODELS_HEARTMULA_CHECKPOINT_HPP_
