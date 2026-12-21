#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "voro++.hh"
#include "native_preconditions.hpp"
#include "native_population.hpp"
#include "native_capture.hpp"

namespace py = pybind11;
using namespace voro;
namespace native = pyvoro2::native_preconditions;

namespace {

static_assert(wl_fgrid == 8 && wl_hgrid == 4 && wl_seq_length == 64,
              "review locate admission when changing the native worklist");

struct OutputOpts {
  bool vertices;
  bool adjacency;
  bool faces;
};

OutputOpts parse_opts(const std::tuple<bool, bool, bool>& opts) {
  return OutputOpts{std::get<0>(opts), std::get<1>(opts), std::get<2>(opts)};
}

py::dict build_cell_dict(voronoicell_neighbor& cell,
                        int pid,
                        double x,
                        double y,
                        double z,
                        const OutputOpts& opts) {
  py::dict out;
  out["id"] = pid;
  out["volume"] = cell.volume();

  // Include the caller's reporting anchor: stored particle position for
  // compute, submitted query position for ghosts. PeriodicCell coordinates
  // are native here; Python converts them back to Cartesian.
  py::list site;
  site.append(x);
  site.append(y);
  site.append(z);
  out["site"] = site;

  if (opts.vertices) {
    std::vector<double> positions;
    cell.vertices(x, y, z, positions);
    py::list verts;
    for (std::size_t i = 0; i + 2 < positions.size(); i += 3) {
      py::list v;
      v.append(positions[i]);
      v.append(positions[i + 1]);
      v.append(positions[i + 2]);
      verts.append(v);
    }
    out["vertices"] = verts;
  }

  if (opts.adjacency) {
    py::list adj;
    for (int i = 0; i < cell.p; i++) {
      py::list row;
      for (int j = 0; j < cell.nu[i]; j++) row.append(cell.ed[i][j]);
      adj.append(row);
    }
    out["adjacency"] = adj;
  }

  if (opts.faces) {
    auto parse_face_vertices = [](const std::vector<int>& fflat)
        -> std::vector<std::vector<int>> {
      std::vector<std::vector<int>> face_vs;
      std::size_t k = 0;
      while (k < fflat.size()) {
        int nv = fflat[k++];
        if (nv < 0) nv = 0;
        const std::size_t nvu = static_cast<std::size_t>(nv);
        if (k + nvu > fflat.size()) {
          throw std::runtime_error("face_vertices encoding overflow");
        }
        std::vector<int> fv;
        fv.reserve(nvu);
        for (std::size_t j = 0; j < nvu; ++j) {
          fv.push_back(fflat[k++]);
        }
        face_vs.emplace_back(std::move(fv));
      }
      return face_vs;
    };

    // Voro++ face traversal methods should agree on face ordering, but we have
    // seen rare platform-dependent inconsistencies. Try both call orders.
    std::vector<int> neigh;
    std::vector<int> fflat;

    cell.face_vertices(fflat);
    cell.neighbors(neigh);
    std::vector<std::vector<int>> face_vs = parse_face_vertices(fflat);

    if (face_vs.size() != neigh.size()) {
      neigh.clear();
      fflat.clear();
      cell.neighbors(neigh);
      cell.face_vertices(fflat);
      face_vs = parse_face_vertices(fflat);
    }

    if (face_vs.size() != neigh.size()) {
      throw std::runtime_error(
          std::string("pyvoro2 internal error: mismatch between neighbors and "
                      "face_vertices counts (neighbors=") +
          std::to_string(neigh.size()) + ", faces=" +
          std::to_string(face_vs.size()) + ")");
    }

    py::list faces;
    for (std::size_t i = 0; i < face_vs.size(); ++i) {
      py::dict fd;
      fd["adjacent_cell"] = neigh[i];
      py::list fv;
      for (int vid : face_vs[i]) {
        fv.append(vid);
      }
      fd["vertices"] = fv;
      faces.append(fd);
    }

    out["faces"] = faces;
  }

  return out;
}


py::dict build_empty_ghost_dict(int query_index,
                               double x,
                               double y,
                               double z,
                               const OutputOpts& opts) {
  py::dict out;
  out["id"] = -1;
  out["empty"] = true;
  out["volume"] = 0.0;

  py::list site;
  site.append(x);
  site.append(y);
  site.append(z);
  out["site"] = site;

  out["query_index"] = query_index;

  if (opts.vertices) out["vertices"] = py::list();
  if (opts.adjacency) out["adjacency"] = py::list();
  if (opts.faces) out["faces"] = py::list();

  return out;
}

py::tuple capture_boundaries(voronoicell_neighbor& cell) {
  std::vector<int> flat, labels;
  cell.face_vertices(flat);
  cell.neighbors(labels);
  py::tuple boundaries(labels.size());
  std::size_t cursor = 0;
  for (std::size_t ordinal = 0; ordinal < labels.size(); ++ordinal) {
    if (cursor >= flat.size() || flat[cursor] < 0)
      throw std::runtime_error("malformed native evidence: face encoding");
    const auto count = static_cast<std::size_t>(flat[cursor++]);
    if (count > flat.size() - cursor)
      throw std::runtime_error("malformed native evidence: face encoding");
    py::tuple indices(count);
    for (std::size_t j = 0; j < count; ++j) {
      const int index = flat[cursor++];
      if (index < 0 || index >= cell.p)
        throw std::runtime_error("malformed native evidence: face index");
      indices[j] = index;
    }
    boundaries[ordinal] = py::make_tuple(labels[ordinal], indices);
  }
  if (cursor != flat.size())
    throw std::runtime_error("malformed native evidence: face/label count");
  return boundaries;
}

py::tuple local_adjacency(voronoicell_neighbor& cell) {
  py::tuple adjacency(cell.p);
  for (int i = 0; i < cell.p; ++i) {
    py::tuple row(cell.nu[i]);
    for (int j = 0; j < cell.nu[i]; ++j) {
      const int index = cell.ed[i][j];
      if (index < 0 || index >= cell.p)
        throw std::runtime_error("malformed native evidence: adjacency index");
      row[j] = index;
    }
    adjacency[i] = std::move(row);
  }
  return adjacency;
}

template <class ContainerT, class LoopT>
py::list compute_cells_impl(ContainerT& con, LoopT& loop, const OutputOpts& opts,
                           std::optional<py::list>& capture, bool local) {
  if (local && capture)
    throw std::invalid_argument("local output already owns native geometry");
  py::list cells;
  voronoicell_neighbor cell;
  if (loop.start()) do {
    int pid;
    double x, y, z, r;
    // Read the live primary record independently of its cell disposition.
    loop.pos(pid, x, y, z, r);
    const bool computed = con.compute_cell(cell, loop);
    if (local || capture) {
      auto anchor = py::make_tuple(x, y, z);
      py::object radius = loop.ps == 4 ? py::object(py::float_(r)) : py::none();
      auto vertices = computed && (capture || opts.vertices)
          ? pyvoro2::native_capture::local_vertices<3>(cell) : py::tuple();
      auto boundaries = computed && (capture || opts.faces)
          ? capture_boundaries(cell) : py::tuple();
      if (local) {
        // One row per insertion, including genuine native-empty anchors.
        cells.append(py::make_tuple(
            pid, anchor, radius, computed, vertices, boundaries,
            computed && opts.adjacency ? local_adjacency(cell) : py::tuple(),
            computed ? cell.volume() : 0.0));
        continue;
      }
      capture->append(py::make_tuple(
          pid, anchor, radius, computed, vertices, boundaries));
    }
    if (computed) cells.append(build_cell_dict(cell, pid, x, y, z, opts));
  } while (loop.inc());
  return cells;
}

constexpr int ghost_id = std::numeric_limits<int>::max();

template <class LoopT, class ContainerT>
py::dict inserted_ghost_cell(ContainerT& con, int query_index,
                            double x, double y, double z,
                            const OutputOpts& opts) {
  // Scan primary particles only; no particle_order allocation is needed.
  LoopT loop(con);
  voronoicell_neighbor cell;
  if (loop.start())
    do {
      if (loop.pid() != ghost_id) continue;
      if (!con.compute_cell(cell, loop))
        return build_empty_ghost_dict(query_index, x, y, z, opts);
      // Preserve the submitted-query reporting chart, including when normal
      // insertion changes its stored representative. Output owns all data.
      py::dict out = build_cell_dict(cell, -1, x, y, z, opts);
      out["empty"] = false;
      out["query_index"] = query_index;
      return out;
    } while (loop.inc());
  // A dropped insertion is not a geometrically empty (dominated) power cell.
  throw std::runtime_error("pyvoro2 internal error: inserted ghost not found");
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "pyvoro2 core bindings (Voro++)";
  m.attr("_EAGER_ALLOCATION_LIMIT_BYTES") =
      py::int_(native::eager_allocation_limit_bytes);
  m.def("_test_checked_count", [](py::ssize_t value) {
    return native::checked_int(value, "test count");
  });
  m.def("_test_checked_int_add", [](int lhs, int rhs) {
    return native::checked_int_add(lhs, rhs, "test addition");
  });
  m.def("_test_checked_int_multiply", [](int lhs, int rhs) {
    return native::checked_int_multiply(lhs, rhs, "test multiplication");
  });
  m.def("_test_allocation_estimate", [](std::size_t bytes) {
    native::ByteEstimate estimate;
    estimate.add_bytes(bytes, "test byte accumulation");
    estimate.enforce_limit();
    return estimate.total();
  });
  m.def(
      "_test_rectangular_safety_candidate_count",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         std::array<std::array<double, 2>, 3> bounds,
         std::array<bool, 3> periodic,
         py::array_t<double, py::array::c_style | py::array::forcecast>
             inserted_queries) {
        native::require_matrix_shape(points, 3, "points");
        native::require_matrix_shape(inserted_queries, 3, "queries");
        native::require_finite_array(points, "points");
        native::require_finite_array(inserted_queries, "queries");
        native::require_primary_containment(points, bounds, "points");
        native::require_primary_containment(inserted_queries, bounds,
                                            "queries");
        return native::require_rectangular_duplicate_safety<3>(
            points, bounds, periodic, &inserted_queries);
      },
      py::arg("points"),
      py::arg("bounds"),
      py::arg("periodic"),
      py::arg("inserted_queries"));
  m.def(
      "_test_periodic_safety_candidate_count",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         std::array<double, 6> cell_params,
         py::array_t<double, py::array::c_style | py::array::forcecast>
             inserted_queries) {
        native::require_matrix_shape(points, 3, "points");
        native::require_matrix_shape(inserted_queries, 3, "queries");
        native::require_finite_array(points, "points");
        native::require_finite_array(inserted_queries, "queries");
        native::require_periodic_primary_containment(points, cell_params,
                                                     "points");
        native::require_periodic_primary_containment(
            inserted_queries, cell_params, "queries");
        return native::require_periodic_duplicate_safety(
            points, cell_params, &inserted_queries);
      },
      py::arg("points"),
      py::arg("cell_params"),
      py::arg("inserted_queries"));
  m.def(
      "_test_periodic_safety_certificate",
      [](std::array<double, 6> cell_params) {
        const native::PeriodicSafetyGeometry geometry =
            native::periodic_safety_geometry(cell_params);
        return py::make_tuple(geometry.coefficient_bound_upper,
                              geometry.bins);
      },
      py::arg("cell_params"));
  m.def(
      "_test_periodic_safety_keys",
      [](std::array<double, 3> point,
         std::array<double, 6> cell_params) {
        const native::PeriodicSafetyGeometry geometry =
            native::periodic_safety_geometry(cell_params);
        return native::periodic_safety_keys(point.data(), geometry);
      },
      py::arg("point"),
      py::arg("cell_params"));
  m.def(
      "_test_periodic_pair_is_unsafe",
      [](std::array<double, 3> left,
         std::array<double, 3> right,
         std::array<double, 6> cell_params) {
        const native::PeriodicSafetyGeometry geometry =
            native::periodic_safety_geometry(cell_params);
        return native::periodic_pair_is_unsafe(
            left.data(), right.data(), geometry);
      },
      py::arg("left"),
      py::arg("right"),
      py::arg("cell_params"));
  m.def(
      "_test_periodic_key_alias_budget",
      [](std::vector<std::size_t> key_counts) {
        std::size_t cumulative_aliases = 0;
        for (const std::size_t key_count : key_counts) {
          native::count_triclinic_key_aliases(
              key_count, cumulative_aliases);
        }
        return cumulative_aliases;
      },
      py::arg("key_counts"));
  m.def(
      "_test_periodic_resource_estimate",
      [](std::array<double, 6> cell_params,
         std::array<int, 3> blocks,
         int init_mem,
         int particle_stride) {
        native::require_positive_controls(blocks.data(), blocks.size(),
                                          init_mem);
        for (std::size_t i = 0; i < cell_params.size(); ++i) {
          if (!std::isfinite(cell_params[i])) {
            native::fail("cell_params[" + std::to_string(i) + "]",
                         "must be finite");
          }
        }
        for (const std::size_t i : {std::size_t{0}, std::size_t{2},
                                    std::size_t{5}}) {
          if (!(cell_params[i] > 0.0)) {
            native::fail("cell_params[" + std::to_string(i) + "]",
                         "must be a positive finite periodic length");
          }
        }
        const native::Periodic3DResourceEstimate estimate =
            native::estimate_periodic_3d_resources(
                cell_params, blocks, init_mem, particle_stride);
        py::dict result;
        result["primary_blocks"] = estimate.primary_blocks;
        result["ey_bound"] = estimate.ey_bound;
        result["ez_bound"] = estimate.ez_bound;
        result["oy"] = estimate.oy;
        result["oz"] = estimate.oz;
        result["extended_blocks"] = estimate.extended_blocks;
        result["hx"] = estimate.hx;
        result["hy"] = estimate.hy;
        result["hz"] = estimate.hz;
        result["mask_size"] = estimate.mask_size;
        result["queue_size"] = estimate.queue_size;
        result["known_eager_bytes"] =
            estimate.known_eager_allocation.total();
        return result;
      },
      py::arg("cell_params"),
      py::arg("blocks"),
      py::arg("init_mem"),
      py::arg("particle_stride"));

  m.def(
      "compute_box_standard",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         std::array<std::array<double, 2>, 3> bounds,
         std::array<int, 3> blocks,
         std::array<bool, 3> periodic,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         std::optional<py::list> capture, bool local) {
        native::preflight_box<3>(points, ids, nullptr, bounds, blocks,
                                 periodic, init_mem, 3);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();

        container con(bounds[0][0],
                      bounds[0][1],
                      bounds[1][0],
                      bounds[1][1],
                      bounds[2][0],
                      bounds[2][1],
                      blocks[0],
                      blocks[1],
                      blocks[2],
                      periodic[0],
                      periodic[1],
                      periodic[2],
                      init_mem);

        for (py::ssize_t i = 0; i < n; i++) {
          con.put(id(i), p(i, 0), p(i, 1), p(i, 2));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all>(
            con, static_cast<std::size_t>(n), "compute_box_standard");

        c_loop_all loop(con);
        return compute_cells_impl(con, loop, opts, capture, local);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 3>{false, false, false},
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("_capture") = py::none(),
      py::arg("_local") = false);

  m.def(
      "compute_box_power",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         py::array_t<double, py::array::c_style | py::array::forcecast> radii,
         std::array<std::array<double, 2>, 3> bounds,
         std::array<int, 3> blocks,
         std::array<bool, 3> periodic,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         std::optional<py::list> capture, bool local) {
        native::preflight_box<3>(points, ids, &radii, bounds, blocks,
                                 periodic, init_mem, 4);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto r = radii.unchecked<1>();

        container_poly con(bounds[0][0],
                           bounds[0][1],
                           bounds[1][0],
                           bounds[1][1],
                           bounds[2][0],
                           bounds[2][1],
                           blocks[0],
                           blocks[1],
                           blocks[2],
                           periodic[0],
                           periodic[1],
                           periodic[2],
                           init_mem);

        for (py::ssize_t i = 0; i < n; i++) {
          con.put(id(i), p(i, 0), p(i, 1), p(i, 2), r(i));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all>(
            con, static_cast<std::size_t>(n), "compute_box_power");

        c_loop_all loop(con);
        return compute_cells_impl(con, loop, opts, capture, local);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("radii"),
      py::arg("bounds"),
      py::arg("blocks"),
      py::arg("periodic") = std::array<bool, 3>{false, false, false},
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("_capture") = py::none(),
      py::arg("_local") = false);

  // Periodic cell variants
  m.def(
      "compute_periodic_standard",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         std::array<double, 6> cell_params,
         std::array<int, 3> blocks,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         std::optional<py::list> capture, bool local) {
        native::preflight_periodic_3d(points, ids, nullptr, cell_params,
                                      blocks, init_mem, 3);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();

        container_periodic con(cell_params[0],
                               cell_params[1],
                               cell_params[2],
                               cell_params[3],
                               cell_params[4],
                               cell_params[5],
                               blocks[0],
                               blocks[1],
                               blocks[2],
                               init_mem);

        for (py::ssize_t i = 0; i < n; i++) {
          con.put(id(i), p(i, 0), p(i, 1), p(i, 2));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all_periodic>(
            con, static_cast<std::size_t>(n), "compute_periodic_standard");

        c_loop_all_periodic loop(con);
        return compute_cells_impl(con, loop, opts, capture, local);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("cell_params"),
      py::arg("blocks"),
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("_capture") = py::none(),
      py::arg("_local") = false);

  m.def(
      "compute_periodic_power",
      [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
         py::array_t<int, py::array::c_style | py::array::forcecast> ids,
         py::array_t<double, py::array::c_style | py::array::forcecast> radii,
         std::array<double, 6> cell_params,
         std::array<int, 3> blocks,
         int init_mem,
         std::tuple<bool, bool, bool> opts_tuple,
         std::optional<py::list> capture, bool local) {
        native::preflight_periodic_3d(points, ids, &radii, cell_params,
                                      blocks, init_mem, 4);
        const auto n = points.shape(0);
        const auto opts = parse_opts(opts_tuple);

        auto p = points.unchecked<2>();
        auto id = ids.unchecked<1>();
        auto r = radii.unchecked<1>();

        container_periodic_poly con(cell_params[0],
                                    cell_params[1],
                                    cell_params[2],
                                    cell_params[3],
                                    cell_params[4],
                                    cell_params[5],
                                    blocks[0],
                                    blocks[1],
                                    blocks[2],
                                    init_mem);

        for (py::ssize_t i = 0; i < n; i++) {
          con.put(id(i), p(i, 0), p(i, 1), p(i, 2), r(i));
        }
        pyvoro2::native_population::require_primary_population<c_loop_all_periodic>(
            con, static_cast<std::size_t>(n), "compute_periodic_power");

        c_loop_all_periodic loop(con);
        return compute_cells_impl(con, loop, opts, capture, local);
      },
      py::arg("points"),
      py::arg("ids"),
      py::arg("radii"),
      py::arg("cell_params"),
      py::arg("blocks"),
      py::arg("init_mem"),
      py::arg("opts"),
      py::arg("_capture") = py::none(),
      py::arg("_local") = false);

// Batch point-location queries (find_voronoi_cell)
m.def(
    "locate_box_standard",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       std::array<std::array<double, 2>, 3> bounds,
       std::array<int, 3> blocks,
       std::array<bool, 3> periodic,
       int init_mem,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
      native::preflight_box<3>(points, ids, nullptr, bounds, blocks, periodic,
                               init_mem, 3, &queries);
      native::preflight_locate_box<3>(queries, bounds, blocks, periodic);
      const auto n = points.shape(0);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto q = queries.unchecked<2>();
      const py::ssize_t m = queries.shape(0);

      container con(bounds[0][0],
                    bounds[0][1],
                    bounds[1][0],
                    bounds[1][1],
                    bounds[2][0],
                    bounds[2][1],
                    blocks[0],
                    blocks[1],
                    blocks[2],
                    periodic[0],
                    periodic[1],
                    periodic[2],
                    init_mem);

      for (py::ssize_t i = 0; i < n; i++) {
        con.put(id(i), p(i, 0), p(i, 1), p(i, 2));
      }
      pyvoro2::native_population::require_primary_population<c_loop_all>(
          con, static_cast<std::size_t>(n), "locate_box_standard");

      py::array_t<bool> found_arr(m);
      py::array_t<int> pid_arr(m);
      py::array_t<double> pos_arr({m, py::ssize_t(3)});

      auto found = found_arr.mutable_unchecked<1>();
      auto pid_out = pid_arr.mutable_unchecked<1>();
      auto pos_out = pos_arr.mutable_unchecked<2>();

      const double nan = std::numeric_limits<double>::quiet_NaN();

      for (py::ssize_t i = 0; i < m; i++) {
        double rx = nan, ry = nan, rz = nan;
        int pid = -1;
        const bool ok = con.find_voronoi_cell(q(i, 0), q(i, 1), q(i, 2), rx, ry, rz, pid);
        found(i) = ok;
        pid_out(i) = ok ? pid : -1;
        pos_out(i, 0) = rx;
        pos_out(i, 1) = ry;
        pos_out(i, 2) = rz;
      }

      return py::make_tuple(found_arr, pid_arr, pos_arr);
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("bounds"),
    py::arg("blocks"),
    py::arg("periodic") = std::array<bool, 3>{false, false, false},
    py::arg("init_mem"),
    py::arg("queries"));

m.def(
    "locate_box_power",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       py::array_t<double, py::array::c_style | py::array::forcecast> radii,
       std::array<std::array<double, 2>, 3> bounds,
       std::array<int, 3> blocks,
       std::array<bool, 3> periodic,
       int init_mem,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
      native::preflight_box<3>(points, ids, &radii, bounds, blocks, periodic,
                               init_mem, 4, &queries);
      native::preflight_locate_box<3>(queries, bounds, blocks, periodic);
      const auto n = points.shape(0);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto r = radii.unchecked<1>();
      auto q = queries.unchecked<2>();
      const py::ssize_t m = queries.shape(0);

      container_poly con(bounds[0][0],
                         bounds[0][1],
                         bounds[1][0],
                         bounds[1][1],
                         bounds[2][0],
                         bounds[2][1],
                         blocks[0],
                         blocks[1],
                         blocks[2],
                         periodic[0],
                         periodic[1],
                         periodic[2],
                         init_mem);

      for (py::ssize_t i = 0; i < n; i++) {
        con.put(id(i), p(i, 0), p(i, 1), p(i, 2), r(i));
      }
      pyvoro2::native_population::require_primary_population<c_loop_all>(
          con, static_cast<std::size_t>(n), "locate_box_power");

      py::array_t<bool> found_arr(m);
      py::array_t<int> pid_arr(m);
      py::array_t<double> pos_arr({m, py::ssize_t(3)});

      auto found = found_arr.mutable_unchecked<1>();
      auto pid_out = pid_arr.mutable_unchecked<1>();
      auto pos_out = pos_arr.mutable_unchecked<2>();

      const double nan = std::numeric_limits<double>::quiet_NaN();

      for (py::ssize_t i = 0; i < m; i++) {
        double rx = nan, ry = nan, rz = nan;
        int pid = -1;
        const bool ok = con.find_voronoi_cell(q(i, 0), q(i, 1), q(i, 2), rx, ry, rz, pid);
        found(i) = ok;
        pid_out(i) = ok ? pid : -1;
        pos_out(i, 0) = rx;
        pos_out(i, 1) = ry;
        pos_out(i, 2) = rz;
      }

      return py::make_tuple(found_arr, pid_arr, pos_arr);
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("radii"),
    py::arg("bounds"),
    py::arg("blocks"),
    py::arg("periodic") = std::array<bool, 3>{false, false, false},
    py::arg("init_mem"),
    py::arg("queries"));

m.def(
    "locate_periodic_standard",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       std::array<double, 6> cell_params,
       std::array<int, 3> blocks,
       int init_mem,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
      const auto resources = native::preflight_periodic_3d(
          points, ids, nullptr, cell_params, blocks, init_mem, 3, &queries);
      native::preflight_locate_periodic_3d(queries, cell_params, blocks, resources);
      const auto n = points.shape(0);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto q = queries.unchecked<2>();
      const py::ssize_t m = queries.shape(0);

      container_periodic con(cell_params[0],
                             cell_params[1],
                             cell_params[2],
                             cell_params[3],
                             cell_params[4],
                             cell_params[5],
                             blocks[0],
                             blocks[1],
                             blocks[2],
                             init_mem);

      for (py::ssize_t i = 0; i < n; i++) {
        con.put(id(i), p(i, 0), p(i, 1), p(i, 2));
      }
      pyvoro2::native_population::require_primary_population<c_loop_all_periodic>(
          con, static_cast<std::size_t>(n), "locate_periodic_standard");

      py::array_t<bool> found_arr(m);
      py::array_t<int> pid_arr(m);
      py::array_t<double> pos_arr({m, py::ssize_t(3)});

      auto found = found_arr.mutable_unchecked<1>();
      auto pid_out = pid_arr.mutable_unchecked<1>();
      auto pos_out = pos_arr.mutable_unchecked<2>();

      const double nan = std::numeric_limits<double>::quiet_NaN();

      for (py::ssize_t i = 0; i < m; i++) {
        double rx = nan, ry = nan, rz = nan;
        int pid = -1;
        const bool ok = con.find_voronoi_cell(q(i, 0), q(i, 1), q(i, 2), rx, ry, rz, pid);
        found(i) = ok;
        pid_out(i) = ok ? pid : -1;
        pos_out(i, 0) = rx;
        pos_out(i, 1) = ry;
        pos_out(i, 2) = rz;
      }

      return py::make_tuple(found_arr, pid_arr, pos_arr);
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("cell_params"),
    py::arg("blocks"),
    py::arg("init_mem"),
    py::arg("queries"));

m.def(
    "locate_periodic_power",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       py::array_t<double, py::array::c_style | py::array::forcecast> radii,
       std::array<double, 6> cell_params,
       std::array<int, 3> blocks,
       int init_mem,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
      const auto resources = native::preflight_periodic_3d(
          points, ids, &radii, cell_params, blocks, init_mem, 4, &queries);
      native::preflight_locate_periodic_3d(queries, cell_params, blocks, resources);
      const auto n = points.shape(0);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto r = radii.unchecked<1>();
      auto q = queries.unchecked<2>();
      const py::ssize_t m = queries.shape(0);

      container_periodic_poly con(cell_params[0],
                                  cell_params[1],
                                  cell_params[2],
                                  cell_params[3],
                                  cell_params[4],
                                  cell_params[5],
                                  blocks[0],
                                  blocks[1],
                                  blocks[2],
                                  init_mem);

      for (py::ssize_t i = 0; i < n; i++) {
        con.put(id(i), p(i, 0), p(i, 1), p(i, 2), r(i));
      }
      pyvoro2::native_population::require_primary_population<c_loop_all_periodic>(
          con, static_cast<std::size_t>(n), "locate_periodic_power");

      py::array_t<bool> found_arr(m);
      py::array_t<int> pid_arr(m);
      py::array_t<double> pos_arr({m, py::ssize_t(3)});

      auto found = found_arr.mutable_unchecked<1>();
      auto pid_out = pid_arr.mutable_unchecked<1>();
      auto pos_out = pos_arr.mutable_unchecked<2>();

      const double nan = std::numeric_limits<double>::quiet_NaN();

      for (py::ssize_t i = 0; i < m; i++) {
        double rx = nan, ry = nan, rz = nan;
        int pid = -1;
        const bool ok = con.find_voronoi_cell(q(i, 0), q(i, 1), q(i, 2), rx, ry, rz, pid);
        found(i) = ok;
        pid_out(i) = ok ? pid : -1;
        pos_out(i, 0) = rx;
        pos_out(i, 1) = ry;
        pos_out(i, 2) = rz;
      }

      return py::make_tuple(found_arr, pid_arr, pos_arr);
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("radii"),
    py::arg("cell_params"),
    py::arg("blocks"),
    py::arg("init_mem"),
    py::arg("queries"));


// Independent ghost cells through initialized ordinary insertion.
m.def(
    "ghost_box_standard",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       std::array<std::array<double, 2>, 3> bounds,
       std::array<int, 3> blocks,
       std::array<bool, 3> periodic,
       int init_mem,
       std::tuple<bool, bool, bool> opts_tuple,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
      native::preflight_box<3>(points, ids, nullptr, bounds, blocks, periodic,
                               init_mem, 3, &queries, nullptr, true, true);
      const auto n = points.shape(0);

      const auto opts = parse_opts(opts_tuple);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto q = queries.unchecked<2>();
      const py::ssize_t m = queries.shape(0);

      py::list out;
      for (py::ssize_t i = 0; i < m; i++) {
        // Each query owns its container, images, radii and search workspace.
        container con(bounds[0][0],
                      bounds[0][1],
                      bounds[1][0],
                      bounds[1][1],
                      bounds[2][0],
                      bounds[2][1],
                      blocks[0],
                      blocks[1],
                      blocks[2],
                      periodic[0],
                      periodic[1],
                      periodic[2],
                      init_mem);

        for (py::ssize_t j = 0; j < n; j++) {
          con.put(id(j), p(j, 0), p(j, 1), p(j, 2));
        }

        const double x = q(i, 0);
        const double y = q(i, 1);
        const double z = q(i, 2);
        con.put(ghost_id, x, y, z);
        pyvoro2::native_population::require_primary_population<c_loop_all>(
            con, static_cast<std::size_t>(n) + 1, "ghost_box_standard");
        out.append(inserted_ghost_cell<c_loop_all>(
            con, static_cast<int>(i), x, y, z, opts));
      }

      return out;
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("bounds"),
    py::arg("blocks"),
    py::arg("periodic") = std::array<bool, 3>{false, false, false},
    py::arg("init_mem"),
    py::arg("opts"),
    py::arg("queries"));

m.def(
    "ghost_box_power",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       py::array_t<double, py::array::c_style | py::array::forcecast> radii,
       std::array<std::array<double, 2>, 3> bounds,
       std::array<int, 3> blocks,
       std::array<bool, 3> periodic,
       int init_mem,
       std::tuple<bool, bool, bool> opts_tuple,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries,
       py::array_t<double, py::array::c_style | py::array::forcecast> ghost_radii) {
      native::preflight_box<3>(points, ids, &radii, bounds, blocks, periodic,
                               init_mem, 4, &queries, &ghost_radii, true,
                               true);
      const auto n = points.shape(0);
      const py::ssize_t m = queries.shape(0);

      const auto opts = parse_opts(opts_tuple);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto r = radii.unchecked<1>();
      auto q = queries.unchecked<2>();
      auto gr = ghost_radii.unchecked<1>();

      py::list out;
      for (py::ssize_t i = 0; i < m; i++) {
        // Each query owns its container, images, radii and search workspace.
        container_poly con(bounds[0][0],
                           bounds[0][1],
                           bounds[1][0],
                           bounds[1][1],
                           bounds[2][0],
                           bounds[2][1],
                           blocks[0],
                           blocks[1],
                           blocks[2],
                           periodic[0],
                           periodic[1],
                           periodic[2],
                           init_mem);

        for (py::ssize_t j = 0; j < n; j++) {
          con.put(id(j), p(j, 0), p(j, 1), p(j, 2), r(j));
        }

        const double x = q(i, 0);
        const double y = q(i, 1);
        const double z = q(i, 2);
        con.put(ghost_id, x, y, z, gr(i));
        pyvoro2::native_population::require_primary_population<c_loop_all>(
            con, static_cast<std::size_t>(n) + 1, "ghost_box_power");
        out.append(inserted_ghost_cell<c_loop_all>(
            con, static_cast<int>(i), x, y, z, opts));
      }

      return out;
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("radii"),
    py::arg("bounds"),
    py::arg("blocks"),
    py::arg("periodic") = std::array<bool, 3>{false, false, false},
    py::arg("init_mem"),
    py::arg("opts"),
    py::arg("queries"),
    py::arg("ghost_radii"));

// Periodic container variants
m.def(
    "ghost_periodic_standard",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       std::array<double, 6> cell_params,
       std::array<int, 3> blocks,
       int init_mem,
       std::tuple<bool, bool, bool> opts_tuple,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries) {
      native::preflight_periodic_3d(points, ids, nullptr, cell_params, blocks,
                                    init_mem, 3, &queries, nullptr, true,
                                    true);
      const auto n = points.shape(0);

      const auto opts = parse_opts(opts_tuple);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto q = queries.unchecked<2>();
      const py::ssize_t m = queries.shape(0);

      py::list out;
      for (py::ssize_t i = 0; i < m; i++) {
        // Each query owns its container, images, radii and search workspace.
        container_periodic con(cell_params[0],
                               cell_params[1],
                               cell_params[2],
                               cell_params[3],
                               cell_params[4],
                               cell_params[5],
                               blocks[0],
                               blocks[1],
                               blocks[2],
                               init_mem);

        for (py::ssize_t j = 0; j < n; j++) {
          con.put(id(j), p(j, 0), p(j, 1), p(j, 2));
        }

        const double x = q(i, 0);
        const double y = q(i, 1);
        const double z = q(i, 2);
        con.put(ghost_id, x, y, z);
        pyvoro2::native_population::require_primary_population<c_loop_all_periodic>(
            con, static_cast<std::size_t>(n) + 1, "ghost_periodic_standard");
        out.append(inserted_ghost_cell<c_loop_all_periodic>(
            con, static_cast<int>(i), x, y, z, opts));
      }

      return out;
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("cell_params"),
    py::arg("blocks"),
    py::arg("init_mem"),
    py::arg("opts"),
    py::arg("queries"));

m.def(
    "ghost_periodic_power",
    [](py::array_t<double, py::array::c_style | py::array::forcecast> points,
       py::array_t<int, py::array::c_style | py::array::forcecast> ids,
       py::array_t<double, py::array::c_style | py::array::forcecast> radii,
       std::array<double, 6> cell_params,
       std::array<int, 3> blocks,
       int init_mem,
       std::tuple<bool, bool, bool> opts_tuple,
       py::array_t<double, py::array::c_style | py::array::forcecast> queries,
       py::array_t<double, py::array::c_style | py::array::forcecast> ghost_radii) {
      native::preflight_periodic_3d(points, ids, &radii, cell_params, blocks,
                                    init_mem, 4, &queries, &ghost_radii, true,
                                    true);
      const auto n = points.shape(0);
      const py::ssize_t m = queries.shape(0);

      const auto opts = parse_opts(opts_tuple);

      auto p = points.unchecked<2>();
      auto id = ids.unchecked<1>();
      auto r = radii.unchecked<1>();
      auto q = queries.unchecked<2>();
      auto gr = ghost_radii.unchecked<1>();

      py::list out;
      for (py::ssize_t i = 0; i < m; i++) {
        // Each query owns its container, images, radii and search workspace.
        container_periodic_poly con(cell_params[0],
                                    cell_params[1],
                                    cell_params[2],
                                    cell_params[3],
                                    cell_params[4],
                                    cell_params[5],
                                    blocks[0],
                                    blocks[1],
                                    blocks[2],
                                    init_mem);

        for (py::ssize_t j = 0; j < n; j++) {
          con.put(id(j), p(j, 0), p(j, 1), p(j, 2), r(j));
        }

        const double x = q(i, 0);
        const double y = q(i, 1);
        const double z = q(i, 2);
        con.put(ghost_id, x, y, z, gr(i));
        pyvoro2::native_population::require_primary_population<c_loop_all_periodic>(
            con, static_cast<std::size_t>(n) + 1, "ghost_periodic_power");
        out.append(inserted_ghost_cell<c_loop_all_periodic>(
            con, static_cast<int>(i), x, y, z, opts));
      }

      return out;
    },
    py::arg("points"),
    py::arg("ids"),
    py::arg("radii"),
    py::arg("cell_params"),
    py::arg("blocks"),
    py::arg("init_mem"),
    py::arg("opts"),
    py::arg("queries"),
    py::arg("ghost_radii"));

}
