# Local Voro++ patch inventory

The snapshot remains in place under [ADR 0028](../../docs/development/decisions/0028-upstream-voro-vendor-policy.md).
This inventory covers the narrow downstream changes, not a vendor migration.

## Contained inactive-axis upper block (G1a package 1)

- Baseline: pyvoro2 `129e217e4c00dec41adbefbdb13afe00493ff54b`.
- Upstream correction: chr1shr/voro
  [`61099f682c6672a275b6be7de5923f2a1a7bf05e`](https://github.com/chr1shr/voro/tree/61099f682c6672a275b6be7de5923f2a1a7bf05e),
  modern `src/container_2d.cc` and `src/container_3d.cc` `put_locate_block`.
- Downstream delta: `src/container.cc` and `2d/src/container_2d.cc`
  `put_remap`, all axes. After ordinary block arithmetic, an upper
  out-of-range index on a nonperiodic axis uses the last block **only if
  `lower <= coordinate < upper`**. Negative indices still refuse. Coordinates
  and the active-axis remapping branch are unchanged. Upstream's closed upper
  wall is deliberately not adopted.
- Affected paths: rectangular standard/power compute, locate persistent
  insertion, and independent ghost persistent/sentinel insertion, in both
  dimensions and on inactive axes of mixed-periodic domains.

For `[-1,1)^d`, one block per axis, sites `0` and `t=nextafter(1,0)` on
one inactive axis, the subtraction `t-(-1)` rounds to 2 and previously lost
the second site. The exact bisector is `t/2`; the individual cell measures
are `(1+t/2)*2^(d-1)` and `(1-t/2)*2^(d-1)`. A fresh augmented ghost at
`0.75` has measure `t*2^(d-2)`. Equal radii cancel. These are individual
analytic controls, not merely a total-measure check.

Fresh baseline execution reproduced missing standard IDs, synthetic empty
power cells, wrong owner zero at `0.75`, ghost measures `1.25`/`2.5`, and
the false-empty planar sentinel (spatial sentinel raised). The focused
Python tests had 80 failures and 60 passes before the patch. The corrected
tests cover every inactive axis/mask, equal weights/radii, ordinary nearby
coordinates, owners, ghosts and half-open refusal.

The pinned **modern** upstream was separately compiled and executed with
GCC 14.2.0: 96 geometry cases and 128 wall/outside controls passed 5,592
native assertions. Direct primary counts and bitwise stored anchors/radii
were checked before geometric evaluation. An independent rational checker
passed 288 individual measure comparisons, maximum absolute error `2^-51`.
The upstream probe is retained in
[`tests/native/upstream_insertion.cc`](../../tests/native/upstream_insertion.cc).
For a checkout at that pinned revision, use:

```bash
upstream=/path/to/pinned/voro
sources=(cell_2d cell_3d common container_2d container_3d container_tri
         iter_2d iter_3d particle_list unitcell v_base_2d v_base_3d
         v_compute_2d v_compute_3d wall wall_2d wall_3d)
files=()
for source in "${sources[@]}"; do files+=("$upstream/src/$source.cc"); done
g++ -std=c++17 -O2 -fopenmp -I"$upstream/src" \
  tests/native/upstream_insertion.cc "${files[@]}" -o /tmp/upstream_insertion
/tmp/upstream_insertion > /tmp/upstream_insertion.csv
```

The PR records the independent rational comparison and execution details.

Limitations: this patch does not correct the separate locate **query** remap;
the upstream probe still observes not-found for a query at `t` itself.
It does not change active-axis remapping, native admission, half-open public
containment, power arithmetic, source preparation, or lazy periodic images.
Actual primary-population validation remains independently required. This
bounded evidence is not qualification of modern upstream as a replacement
backend. Reassess/remove the patch on a separately approved upstream migration.
