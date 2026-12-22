#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "voro++_2d.hh"
#include "native_preconditions.hpp"
#include "native_population.hpp"
#include "native_capture.hpp"

namespace py = pybind11;
using namespace voro;
namespace native = pyvoro2::native_preconditions;

namespace {

static_assert(wl_fgrid_2d == 8 && wl_hgrid_2d == 4 && wl_seq_length_2d == 64,
              "review locate admission when changing the native worklist");

struct OutputOpts {
  bool vertices;
  bool adjacency;
  bool edges;
};

OutputOpts parse_opts(const std::tuple<bool, bool, bool>& opts) {
  return OutputOpts{std::get<0>(opts), std::get<1>(opts), std::get<2>(opts)};
}

py::dict build_cell_dict(
    voronoicell_neighbor_2d& cell,
    int pid,
    double x,
    double y,
    const OutputOpts& opts
) {
  py::dict out;
  out["id"] = pid;
  out["area"] = cell.area();

  py::list site;
  site.append(x);
  site.append(y);
  out["site"] = site;

  if (opts.vertices) {
    std::vector<double> positions;
    cell.vertices(x, y, positions);
    py::list verts;
    for (std::size_t i = 0; i + 1 < positions.size(); i += 2) {
      py::list v;
      v.append(positions[i]);
      v.append(positions[i + 1]);
      verts.append(v);
    }
    out["vertices"] = verts;
  }

  if (opts.adjacency) {
    py::list adj;
    for (int i = 0; i < cell.p; ++i) {
      py::list row;
      row.append(cell.ed[2 * i]);
      row.append(cell.ed[2 * i + 1]);
      adj.append(row);
    }
    out["adjacency"] = adj;
  }

  if (opts.edges) {
    std::vector<int> neigh;
    cell.neighbors(neigh);
    if (neigh.size() != static_cast<std::size_t>(cell.p)) {
      throw std::runtime_error(
          "pyvoro2 internal error: mismatch between planar neighbors and vertices"
      );
    }

    py::list edges;
    for (int i = 0; i < cell.p; ++i) {
      py::dict edge;
      edge["adjacent_cell"] = neigh[static_cast<std::size_t>(i)];
      py::list vids;
      vids.append(i);
      vids.append(cell.ed[2 * i]);
      edge["vertices"] = vids;
      edges.append(edge);
    }
    out["edges"] = edges;
  }

  return out;
}

py::dict build_empty_ghost_dict(
    int query_index,
    double x,
    double y,
    const OutputOpts& opts
) {
  py::dict out;
  out["id"] = -1;
  out["empty"] = true;
  out["area"] = 0.0;

  py::list site;
  site.append(x);
  site.append(y);
  out["site"] = site;
  out["query_index"] = query_index;

  if (opts.vertices) out["vertices"] = py::list();
  if (opts.adjacency) out["adjacency"] = py::list();
  if (opts.edges) out["edges"] = py::list();
  return out;
}

py::tuple capture_boundaries(voronoicell_neighbor_2d& cell) {
  std::vector<int> labels;
  cell.neighbors(labels);
  if (labels.size() != static_cast<std::size_t>(cell.p))
    throw std::runtime_error("malformed native evidence: edge/label count");
  py::tuple boundaries(cell.p);
  for (int i = 0; i < cell.p; ++i) {
    const int end = cell.ed[2 * i];
    if (end < 0 || end >= cell.p)
      throw std::runtime_error("malformed native evidence: edge index");
    boundaries[i] = py::make_tuple(labels[i], py::make_tuple(i, end));
  }
  return boundaries;
}

py::tuple local_adjacency(voronoicell_neighbor_2d& cell) {
  py::tuple adjacency(cell.p);
  for (int i = 0; i < cell.p; ++i) {
    py::tuple row(2);
    for (int j = 0; j < 2; ++j) {
      const int index = cell.ed[2 * i + j];
      if (index < 0 || index >= cell.p)
        throw std::runtime_error("malformed native evidence: adjacency index");
      row[j] = index;
    }
    adjacency[i] = std::move(row);
  }
  return adjacency;
}

template <class ContainerT>
py::list compute_cells_impl(ContainerT& con, const OutputOpts& opts,
                           std::optional<py::list>& capture, bool local) {
  if (local && capture)
    throw std::invalid_argument("local output already owns native geometry");
  py::list cells;
  voronoicell_neighbor_2d cell;
  c_loop_all_2d loop(con);
  if (loop.start()) do {
    int pid;
    double x, y, r;
    // Read the live primary record independently of its cell disposition.
    loop.pos(pid, x, y, r);
    const bool computed = con.compute_cell(cell, loop);
    if (local || capture) {
      auto anchor = py::make_tuple(x, y);
      py::object radius = loop.ps == 3 ? py::object(py::float_(r)) : py::none();
      auto vertices = computed && (capture || opts.vertices)
          ? pyvoro2::native_capture::local_vertices<2>(cell) : py::tuple();
      auto boundaries = computed && (capture || opts.edges)
          ? capture_boundaries(cell) : py::tuple();
      if (local) {
        // One row per insertion, including genuine native-empty anchors.
        cells.append(py::make_tuple(
            pid, anchor, radius, computed, vertices, boundaries,
            computed && opts.adjacency ? local_adjacency(cell) : py::tuple(),
            computed ? cell.area() : 0.0));
        continue;
      }
      capture->append(py::make_tuple(
          pid, anchor, radius, computed, vertices, boundaries));
    }
    if (computed) cells.append(build_cell_dict(cell, pid, x, y, opts));
  } while (loop.inc());
  return cells;
}

template <class ContainerT>
bool append_ghost_cell(
    ContainerT& con,
    int ghost_id,
    int query_index,
    double x,
    double y,
    const OutputOpts& opts,
    py::list& out
) {
  c_loop_all_2d loop(con);
  voronoicell_neighbor_2d cell;
  if (loop.start()) {
    do {
      if (loop.pid() != ghost_id) {
        continue;
      }
      if (con.compute_cell(cell, loop)) {
        py::dict d = build_cell_dict(cell, -1, x, y, opts);
        d["empty"] = false;
        d["query_index"] = query_index;
        out.append(d);
      } else {
        out.append(build_empty_ghost_dict(query_index, x, y, opts));
      }
      return true;
    } while (loop.inc());
  }
  return false;
}

}  // namespace

PYBIND11_MODULE(_core2d, m) {
  m.doc() = "pyvoro2 planar core bindings (legacy 2D Voro++)";

  m.def(
      "compute_box_standard",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         std::array<std::array<double, 2>, 2> bounds,
         std::array<int, 2> blocks,
         std::array<bool, 2> periodic,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         std::optional<py::list> capture, bool local) {
        native::preflight_box<2>(points, ids, nullptr, bounds, blocks,
                                 periodic, init_mem, 2);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();

        container_2d con(bounds[0][0],
                         bounds[0][1],
                         bounds[1][0],
                         bounds[1][1],
                         blocks[0],
                         blocks[1],
                         periodic[0],
                         periodic[1],
                         init_mem);

        for (py::ssize_t i = 0; i < n; ++i) {
          con.put(id(i), p(i, 0), p(i, 1));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all_2d>(
            con, static_cast<std::size_t>(n), "compute_box_standard");

        return compute_cells_impl(con, opts, capture, local);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 2>{false, false},
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("_capture") = py::none(),
      py::arg("_local") = false);

  m.def(
      "compute_box_power",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         py::array_t<double, py::array::c_style | py::array::forcecast> radii,
         std::array<std::array<double, 2>, 2> bounds,
         std::array<int, 2> blocks,
         std::array<bool, 2> periodic,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         std::optional<py::list> capture, bool local) {
        native::preflight_box<2>(points, ids, &radii, bounds, blocks,
                                 periodic, init_mem, 3);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto r = radii.unchecked<1>();

        container_poly_2d con(bounds[0][0],
                              bounds[0][1],
                              bounds[1][0],
                              bounds[1][1],
                              blocks[0],
                              blocks[1],
                              periodic[0],
                              periodic[1],
                              init_mem);

        for (py::ssize_t i = 0; i < n; ++i) {
          con.put(id(i), p(i, 0), p(i, 1), r(i));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all_2d>(
            con, static_cast<std::size_t>(n), "compute_box_power");

        return compute_cells_impl(con, opts, capture, local);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("radii"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 2>{false, false},
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("_capture") = py::none(),
      py::arg("_local") = false);

  m.def(
      "locate_box_standard",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         std::array<std::array<double, 2>, 2> bounds,
         std::array<int, 2> blocks,
         std::array<bool, 2> periodic,
         int init_mem,
         py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
        native::preflight_box<2>(points, ids, nullptr, bounds, blocks,
                                 periodic, init_mem, 2, &queries);
        native::preflight_locate_box<2>(queries, bounds, blocks, periodic);
        const auto n = points.shape(0);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto q = queries.unchecked<2>();
        const py::ssize_t m_q = queries.shape(0);

        container_2d con(bounds[0][0],
                         bounds[0][1],
                         bounds[1][0],
                         bounds[1][1],
                         blocks[0],
                         blocks[1],
                         periodic[0],
                         periodic[1],
                         init_mem);

        for (py::ssize_t i = 0; i < n; ++i) {
          con.put(id(i), p(i, 0), p(i, 1));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all_2d>(
            con, static_cast<std::size_t>(n), "locate_box_standard");

        py::array_t<bool> found_arr(m_q);
        py::array_t<int> pid_arr(m_q);
        py::array_t<double> pos_arr({m_q, py::ssize_t(2)});

        auto found = found_arr.mutable_unchecked<1>();
        auto pid_out = pid_arr.mutable_unchecked<1>();
        auto pos_out = pos_arr.mutable_unchecked<2>();

        const double nan = std::numeric_limits<double>::quiet_NaN();

        for (py::ssize_t i = 0; i < m_q; ++i) {
          double rx = nan;
          double ry = nan;
          int pid = -1;
          const bool ok = con.find_voronoi_cell(q(i, 0), q(i, 1), rx, ry, pid);
          found(i) = ok;
          pid_out(i) = ok ? pid : -1;
          pos_out(i, 0) = rx;
          pos_out(i, 1) = ry;
        }

        return py::make_tuple(found_arr, pid_arr, pos_arr);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 2>{false, false},
      py::arg("init_mem"),
      py::arg("queries"));

  m.def(
      "locate_box_power",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         py::array_t<double, py::array::c_style | py::array::forcecast> radii,
         std::array<std::array<double, 2>, 2> bounds,
         std::array<int, 2> blocks,
         std::array<bool, 2> periodic,
         int init_mem,
         py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
        native::preflight_box<2>(points, ids, &radii, bounds, blocks,
                                 periodic, init_mem, 3, &queries);
        native::preflight_locate_box<2>(queries, bounds, blocks, periodic);
        const auto n = points.shape(0);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto r = radii.unchecked<1>();
        auto q = queries.unchecked<2>();
        const py::ssize_t m_q = queries.shape(0);

        container_poly_2d con(bounds[0][0],
                              bounds[0][1],
                              bounds[1][0],
                              bounds[1][1],
                              blocks[0],
                              blocks[1],
                              periodic[0],
                              periodic[1],
                              init_mem);

        for (py::ssize_t i = 0; i < n; ++i) {
          con.put(id(i), p(i, 0), p(i, 1), r(i));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all_2d>(
            con, static_cast<std::size_t>(n), "locate_box_power");

        py::array_t<bool> found_arr(m_q);
        py::array_t<int> pid_arr(m_q);
        py::array_t<double> pos_arr({m_q, py::ssize_t(2)});

        auto found = found_arr.mutable_unchecked<1>();
        auto pid_out = pid_arr.mutable_unchecked<1>();
        auto pos_out = pos_arr.mutable_unchecked<2>();

        const double nan = std::numeric_limits<double>::quiet_NaN();

        for (py::ssize_t i = 0; i < m_q; ++i) {
          double rx = nan;
          double ry = nan;
          int pid = -1;
          const bool ok = con.find_voronoi_cell(q(i, 0), q(i, 1), rx, ry, pid);
          found(i) = ok;
          pid_out(i) = ok ? pid : -1;
          pos_out(i, 0) = rx;
          pos_out(i, 1) = ry;
        }

        return py::make_tuple(found_arr, pid_arr, pos_arr);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("radii"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 2>{false, false},
      py::arg("init_mem"),
      py::arg("queries"));

  m.def(
      "ghost_box_standard",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         std::array<std::array<double, 2>, 2> bounds,
         std::array<int, 2> blocks,
         std::array<bool, 2> periodic,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
        native::preflight_box<2>(points, ids, nullptr, bounds, blocks,
                                 periodic, init_mem, 2, &queries, nullptr,
                                 true, true);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto q = queries.unchecked<2>();
        const py::ssize_t m_q = queries.shape(0);
        const int ghost_id = std::numeric_limits<int>::max();

        py::list out;
        for (py::ssize_t qi = 0; qi < m_q; ++qi) {
          container_2d con(bounds[0][0],
                           bounds[0][1],
                           bounds[1][0],
                           bounds[1][1],
                           blocks[0],
                           blocks[1],
                           periodic[0],
                           periodic[1],
                           init_mem);
          for (py::ssize_t i = 0; i < n; ++i) {
            con.put(id(i), p(i, 0), p(i, 1));
          }

          const double x = q(qi, 0);
          const double y = q(qi, 1);
          con.put(ghost_id, x, y);
          pyvoro2::native_population::require_primary_population<c_loop_all_2d>(
              con, static_cast<std::size_t>(n) + 1, "ghost_box_standard");
          if (!append_ghost_cell(con, ghost_id, static_cast<int>(qi), x, y, opts, out)) {
            throw std::runtime_error("pyvoro2 internal error: inserted ghost not found");
          }
        }

        return out;
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 2>{false, false},
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("queries"));

  m.def(
      "ghost_box_power",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         py::array_t<double, py::array::c_style | py::array::forcecast> radii,
         std::array<std::array<double, 2>, 2> bounds,
         std::array<int, 2> blocks,
         std::array<bool, 2> periodic,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         py::array_t<double, py::array::c_style | py::array::forcecast> queries,
         py::array_t<double, py::array::c_style | py::array::forcecast> ghost_radii) {
        native::preflight_box<2>(points, ids, &radii, bounds, blocks,
                                 periodic, init_mem, 3, &queries,
                                 &ghost_radii, true, true);
        const auto n = points.shape(0);
        const py::ssize_t m_q = queries.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto r = radii.unchecked<1>();
        auto q = queries.unchecked<2>();
        auto gr = ghost_radii.unchecked<1>();
        const int ghost_id = std::numeric_limits<int>::max();

        py::list out;
        for (py::ssize_t qi = 0; qi < m_q; ++qi) {
          container_poly_2d con(bounds[0][0],
                                bounds[0][1],
                                bounds[1][0],
                                bounds[1][1],
                                blocks[0],
                                blocks[1],
                                periodic[0],
                                periodic[1],
                                init_mem);
          for (py::ssize_t i = 0; i < n; ++i) {
            con.put(id(i), p(i, 0), p(i, 1), r(i));
          }

          const double x = q(qi, 0);
          const double y = q(qi, 1);
          con.put(ghost_id, x, y, gr(qi));
          pyvoro2::native_population::require_primary_population<c_loop_all_2d>(
              con, static_cast<std::size_t>(n) + 1, "ghost_box_power");
          if (!append_ghost_cell(con, ghost_id, static_cast<int>(qi), x, y, opts, out)) {
            throw std::runtime_error("pyvoro2 internal error: inserted ghost not found");
          }
        }

        return out;
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("radii"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 2>{false, false},
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("queries"),
      py::arg("ghost_radii"));
}
