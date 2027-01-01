#include "checkpoint.hpp"

#include <algorithm>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>

namespace gufo::models::heartmula {

std::unique_ptr<Checkpoint> Checkpoint::Open(const std::filesystem::path& root,
                                             std::string* error) {
  std::unique_ptr<Checkpoint> result(new Checkpoint());
  std::filesystem::path current = root / "model.safetensors.index.json";
  try {
    std::ifstream input(current, std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open");
    const std::string text((std::istreambuf_iterator<char>(input)),
                           std::istreambuf_iterator<char>());
    const json::Value index = json::parse(text);
    const json::Value* map = index.find("weight_map");
    if (map == nullptr || !map->is_object())
      throw std::runtime_error("no weight_map");
    std::set<std::string> shards;
    for (const auto& [name, shard] : map->members()) {
      const std::filesystem::path file =
          shard.is_string() ? shard.str() : std::string();
      // Only plain names: the index must not point outside the directory.
      if (file.empty() || file.has_parent_path() || file == "..")
        throw std::runtime_error("bad shard name for " + name);
      shards.insert(file.string());
    }
    for (const std::string& shard : shards) {
      current = root / shard;
      std::string open_error;
      auto file = platform::ReadOnlyMappedFile::Open(current, &open_error);
      if (!file.valid())
        throw std::runtime_error(open_error.empty() ? "cannot map"
                                                    : open_error);
      const auto header =
          safetensors::Parse(std::as_bytes(std::span(file.data(), file.size())));
      for (const auto& tensor : header.tensors) {
        Tensor entry;
        entry.shape = tensor.shape;
        entry.is_f32 = tensor.dtype == safetensors::Dtype::kF32;
        entry.data = file.data() + header.payload_offset + tensor.begin;
        entry.bytes = static_cast<std::size_t>(tensor.end - tensor.begin);
        if (!result->tensors_.emplace(tensor.name, std::move(entry)).second)
          throw std::runtime_error("repeats tensor " + tensor.name);
      }
      result->files_.push_back(std::move(file));
    }
  } catch (const std::exception& exception) {
    if (error != nullptr)
      *error = current.string() + ": " + exception.what();
    return nullptr;
  }
  return result;
}

std::span<const float> Checkpoint::Read(
    std::string_view name, std::initializer_list<std::size_t> shape) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end())
    throw std::runtime_error("missing tensor " + std::string(name));
  const Tensor& tensor = found->second;
  if (!tensor.is_f32 || !std::ranges::equal(tensor.shape, shape) ||
      reinterpret_cast<std::uintptr_t>(tensor.data) % alignof(float) != 0)
    throw std::runtime_error("unexpected type or shape of tensor " +
                             std::string(name));
  return {reinterpret_cast<const float*>(tensor.data),
          tensor.bytes / sizeof(float)};
}

}  // namespace gufo::models::heartmula
