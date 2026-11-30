// Compile separately with -DDIM=2 or -DDIM=3 and the corresponding vendor sources.
// Direct-native controls: missing insertion is independent of the corrected witness.
#include "native_population.hpp"
#if DIM == 2
#include "voro++_2d.hh"
#elif DIM == 3
#include "voro++.hh"
#else
#error "DIM must be 2 or 3"
#endif
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace voro;
using pyvoro2::native_population::primary_population;
using pyvoro2::native_population::require_primary_population;
#if DIM == 2
using Loop = c_loop_all_2d;
using Cell = voronoicell_2d;
template <bool Power>
using Rect = typename std::conditional<Power, container_poly_2d, container_2d>::type;
#else
using Loop = c_loop_all;
using Cell = voronoicell;
template <bool Power>
using Rect = typename std::conditional<Power, container_poly, container>::type;
#endif
using Point = std::array<double, DIM>;
constexpr double radius = 0.25;
constexpr int sentinel = std::numeric_limits<int>::max();
int checks = 0;

void check(bool condition, const char* message) {
  ++checks;
  if (!condition) throw std::runtime_error(message);
}

bool same_bits(double lhs, double rhs) {
  return std::memcmp(&lhs, &rhs, sizeof(double)) == 0;
}

template <bool Power>
std::unique_ptr<Rect<Power>> rectangular(int mask) {
#if DIM == 2
  return std::unique_ptr<Rect<Power>>(
      new Rect<Power>(-1, 1, -1, 1, 1, 1, mask & 1, mask & 2, 8));
#else
  return std::unique_ptr<Rect<Power>>(
      new Rect<Power>(-1, 1, -1, 1, -1, 1, 1, 1, 1,
                      mask & 1, mask & 2, mask & 4, 8));
#endif
}

template <bool Power, class Container>
void put(Container& c, int id, const Point& p) {
#if DIM == 2
  if constexpr (Power) c.put(id, p[0], p[1], radius);
  else c.put(id, p[0], p[1]);
#else
  if constexpr (Power) c.put(id, p[0], p[1], p[2], radius);
  else c.put(id, p[0], p[1], p[2]);
#endif
}

template <class LoopT, class Container>
void missing_must_raise(Container& c, std::size_t expected) {
  bool raised = false;
  try {
    require_primary_population<LoopT>(c, expected, "native insertion test");
  } catch (const std::runtime_error&) {
    raised = true;
  }
  check(raised, "missing primary record did not raise std::runtime_error");
}

double measure(Cell& cell) {
#if DIM == 2
  return cell.area();
#else
  return cell.volume();
#endif
}

void positive_measure(double actual, long double expected) {
  check(std::isfinite(actual) && actual > 0, "nonpositive native measure");
  check(std::abs(static_cast<long double>(actual) - expected) <= 1e-14L,
        "individual analytic slab measure differs");
}

template <bool Power>
void stored(Rect<Power>& c, int slot, int id, const Point& expected) {
  check(c.id[0][slot] == id, "stored ID changed");
  for (int axis = 0; axis < DIM; ++axis) {
    check(same_bits(c.p[0][(DIM + Power) * slot + axis], expected[axis]),
          "stored coordinate changed");
  }
  if constexpr (Power) {
    check(same_bits(c.p[0][(DIM + Power) * slot + DIM], radius),
          "stored radius changed");
  }
}

template <bool Power>
void rectangular_controls() {
  // Ordinary out-of-bounds x=2 remains a true native missing-put control even
  // after fixing the nextafter witness. No fault injection or production hook.
  auto missing = rectangular<Power>(0);
  Point zero{}, outside{};
  outside[0] = 2;
  put<Power>(*missing, 7, zero);
  put<Power>(*missing, 19, outside);
  check(primary_population<Loop>(*missing) == 1, "outside put was admitted");
  missing_must_raise<Loop>(*missing, 2);
  require_primary_population<Loop>(*missing, 1, "one admitted primary");

  const double t = std::nextafter(1.0, 0.0);
  for (int mask = 0; mask < (1 << DIM); ++mask) {
    for (int axis = 0; axis < DIM; ++axis) {
      if (mask & (1 << axis)) continue;  // Only inactive-axis correction.
      auto c = rectangular<Power>(mask);
      Point site{}, query{};
      site[axis] = t;
      query[axis] = 0.75;
      put<Power>(*c, 7, zero);
      put<Power>(*c, 19, site);
      require_primary_population<Loop>(*c, 2, "corrected slab insertion");
      stored<Power>(*c, 0, 7, zero);
      stored<Power>(*c, 1, 19, site);
      Cell first, second;
      check(c->compute_cell(first, 0, 0), "zero-site cell missing");
      check(c->compute_cell(second, 0, 1), "t-site cell missing");
      const long double span = std::ldexp(1.0L, DIM - 1);
      positive_measure(measure(first), (1 + static_cast<long double>(t) / 2) * span);
      positive_measure(measure(second), (1 - static_cast<long double>(t) / 2) * span);
      require_primary_population<Loop>(*c, 2, "after slab computation");

      // A fresh normal augmented container models one independent ghost query.
      auto ghost = rectangular<Power>(mask);
      put<Power>(*ghost, 7, zero);
      put<Power>(*ghost, 19, site);
      put<Power>(*ghost, sentinel, query);
      require_primary_population<Loop>(*ghost, 3, "augmented ghost insertion");
      stored<Power>(*ghost, 0, 7, zero);
      stored<Power>(*ghost, 1, 19, site);
      stored<Power>(*ghost, 2, sentinel, query);
      Cell ghost_cell;
      check(ghost->compute_cell(ghost_cell, 0, 2), "ghost cell missing");
      positive_measure(measure(ghost_cell),
                       static_cast<long double>(t) * std::ldexp(1.0L, DIM - 2));
    }
  }
}

#if DIM == 3
template <bool Power>
void periodic_controls() {
  using Periodic = typename std::conditional<Power, container_periodic_poly,
                                             container_periodic>::type;
  Periodic c(2, 0.25, 2, 0.125, 0.25, 2, 1, 1, 1, 8);
  put<Power>(c, 7, Point{0.25, 0.25, 0.25});
  // Deliberately omit the second call: periodic puts remap outside coordinates.
  missing_must_raise<c_loop_all_periodic>(c, 2);
  require_primary_population<c_loop_all_periodic>(c, 1, "one periodic primary");
  put<Power>(c, 19, Point{1.25, 0.5, 0.75});
  require_primary_population<c_loop_all_periodic>(c, 2, "periodic primaries");
  put<Power>(c, sentinel, Point{1.5, 1.5, 1.5});
  require_primary_population<c_loop_all_periodic>(c, 3, "periodic ghost sentinel");
  c_loop_all_periodic loop(c);
  if (loop.start()) do {
    Cell cell;
    check(c.compute_cell(cell, loop), "ordinary periodic cell missing");
  } while (loop.inc());
  c.create_all_images();
  std::size_t records = 0;
  for (int block = 0; block < c.oxyz; ++block) records += c.co[block];
  check(records > 3, "periodic image control did not create extra records");
  check(primary_population<c_loop_all_periodic>(c) == 3,
        "periodic images were counted as primaries");
  require_primary_population<c_loop_all_periodic>(c, 3, "after periodic images");
  missing_must_raise<c_loop_all_periodic>(c, 4);
}
#endif
}  // namespace

int main() {
  try {
    rectangular_controls<false>();
    rectangular_controls<true>();
#if DIM == 3
    periodic_controls<false>();
    periodic_controls<true>();
#endif
    std::cout << "PASS DIM=" << DIM << " checks=" << checks << '\n';
  } catch (const std::exception& error) {
    std::cerr << "FAIL DIM=" << DIM << ": " << error.what() << '\n';
    return 1;
  }
}
