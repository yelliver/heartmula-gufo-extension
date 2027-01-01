#ifndef GUFO_MODELS_HEARTMULA_TESTS_SUPPORT_ORACLE_HPP_
#define GUFO_MODELS_HEARTMULA_TESTS_SUPPORT_ORACLE_HPP_

// Reading and comparing the arrays reference/run_official.py writes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace gufo::models::heartmula::testing {

/// The payload of a little-endian C-order .npy of four-byte elements.
template<typename T>
std::vector<T> ReadNpy(const std::filesystem::path& path) {
  static_assert(sizeof(T) == 4);
  std::ifstream input(path, std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(input)),
                          std::istreambuf_iterator<char>());
  if (bytes.size() < 10 || bytes.compare(0, 7, "\x93NUMPY\x01") != 0)
    throw std::runtime_error("cannot read " + path.string());
  const std::size_t start = 10 + static_cast<unsigned char>(bytes[8]) +
                            256 * static_cast<unsigned char>(bytes[9]);
  const std::string header = bytes.substr(10, start - 10);
  const std::string type = std::is_same_v<T, float> ? "'<f4'" : "'<i4'";
  if (header.find(type) == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos)
    throw std::runtime_error("unexpected type or order in " + path.string());
  std::vector<T> values((bytes.size() - start) / sizeof(T));
  std::memcpy(values.data(), bytes.data() + start, values.size() * sizeof(T));
  return values;
}

/// Gates on the norm of the error relative to the reference's.
inline bool Check(const std::string& name, std::span<const float> actual,
                  std::span<const float> expected, double limit) {
  double error = 0.0;
  double energy = 0.0;
  double worst = 0.0;
  if (actual.size() == expected.size()) {
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const double difference = double{actual[i]} - expected[i];
      error += difference * difference;
      energy += double{expected[i]} * expected[i];
      worst = std::max(worst, std::abs(difference));
    }
  }
  const double relative = std::sqrt(error / energy);
  // Also false for NaN and for arrays of different sizes.
  const bool ok = actual.size() == expected.size() && relative <= limit;
  // Some linked library puts cout on fixed(2); the errors of interest are
  // far smaller, so print the ratio in scientific notation.
  std::cout << (ok ? "ok   " : "FAIL ") << name << ": relative error "
            << std::scientific << std::setprecision(2) << relative
            << std::defaultfloat << std::setprecision(6) << " (limit " << limit
            << "), worst " << worst << ", " << actual.size() << " values"
            << std::endl;
  return ok;
}

}  // namespace gufo::models::heartmula::testing

#endif  // GUFO_MODELS_HEARTMULA_TESTS_SUPPORT_ORACLE_HPP_
