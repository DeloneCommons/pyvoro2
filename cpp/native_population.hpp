#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace pyvoro2::native_population {

// LoopT must enumerate primary particles (c_loop_all[_2d], or
// c_loop_all_periodic). In particular, never sum periodic image blocks.
template <class LoopT, class ContainerT>
std::size_t primary_population(ContainerT& con) {
  LoopT loop(con);
  std::size_t count = 0;
  if (loop.start()) do { ++count; } while (loop.inc());
  return count;
}

template <class LoopT, class ContainerT>
void require_primary_population(ContainerT& con, std::size_t expected,
                                const char* operation) {
  const auto actual = primary_population<LoopT>(con);
  if (actual != expected) {
    throw std::runtime_error(
        std::string("pyvoro2 ") + operation +
        ": primary insertion population mismatch (expected " +
        std::to_string(expected) + ", actual " + std::to_string(actual) + ")");
  }
}

}  // namespace pyvoro2::native_population
