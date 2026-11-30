# NOTICE

pyvoro2 now uses a dual historical/current licensing story:

- Starting with version **0.6.0**, the pyvoro2-authored code in this repository
  is distributed under the **GNU Lesser General Public License v3.0 or later**
  (**LGPLv3+**). See `LICENSE`.
- Versions **before 0.6.0** were released under the **MIT License**. Those
  already-published historical releases remain available under MIT.

This repository also vendors third-party code under separate licenses.

## Vendored code

### Voro++ (packaged as `LICENSE.voro++`)

- Upstream: Voro++ (Chris Rycroft)
- Purpose: 3D Voronoi / radical Voronoi (Laguerre) cell computations, plus the
  legacy 2D Voro++ sources used for the planar backend work
- License: See `LICENSE.voro++` in source and binary distributions. The source
  tree also retains the byte-identical upstream file at `vendor/voro++/LICENSE`.

The vendored Voro++ snapshot remains under its original upstream license.
The narrow downstream changes are listed in `vendor/voro++/PATCHES.md`.
