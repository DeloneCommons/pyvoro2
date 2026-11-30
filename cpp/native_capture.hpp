#pragma once

#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>

namespace pyvoro2::native_capture {

template <int Dimension, class CellT>
pybind11::tuple local_vertices(CellT& cell) {
  std::vector<double> positions;
  // This overload reads direct native-local offsets, before global rounding.
  cell.vertices(positions);
  if (positions.size() != static_cast<std::size_t>(cell.p) * Dimension)
    throw std::runtime_error("malformed native evidence: local vertex count");
  pybind11::tuple vertices(cell.p);
  for (int i = 0; i < cell.p; ++i) {
    pybind11::tuple vertex(Dimension);
    for (int axis = 0; axis < Dimension; ++axis)
      vertex[axis] = positions[Dimension * i + axis];
    vertices[i] = std::move(vertex);
  }
  return vertices;
}

}  // namespace pyvoro2::native_capture
