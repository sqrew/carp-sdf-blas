# carp-sdf-blas

Top-down Lipschitz-pruned SDF -> `64-tree` `BLAS` baker and live CSG sphere brushes for Carp, bridging [`carp-csg`](../carp-csg) (`MatSDF`) directly into [`carp-blas`](../carp-blas) (`TreeBlas64` & `PyramidBlas64`) and [`carp-fvm`](../carp-fvm) (`FvmMatter`):

- **`SdfCodec`**: Sign-preserving narrow-band `u8` SDF quantization (`[-1.25 .. +1.25]` voxels -> `1..255`, `128 == 0.0` surface) packed alongside `u8` material ID, plus smooth cut-cell `u16` (`0..65535`) continuum volume-fraction conversion.
- **`SdfBaker.bake-tree!`**: Bakes any analytic CSG `MatSDF` function into `TreeBlas64` (`4³` up to `4096³`), pruning outside air in `O(1)` and folding deep solid sub-cubes straight into `CBLAS_FOLD_BIT` (`0` node/leaf pool allocations for deep interiors).
- **`SdfBaker.bake-fvm-pyramid!`**: Bakes any CSG `MatSDF` assembly (mixed solid rock + liquid lakes/magma!) directly into a `carp-fvm` `PyramidBlas64`, writing inline `FOLD_BIT` `16³`/`4³` interior bricks and smooth `0..65535` cut-cell boundary fills.
- **`SdfBaker.edit-sphere-fvm!`**: Brick-AABB-pruned live 3D sphere stamp & carve brush with automatic `FOLD_BIT` unfolding and re-folding.

## Usage

```clojure
(load "../carp-sdf-blas/carp-sdf-blas.carp")
```
