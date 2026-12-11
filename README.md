# carp-sdf-blas

Top-down Lipschitz SDF -> `64-tree` `BLAS` baker, procedural `BaseSDF ⊕ SparseDeltaBlas` hybrid destructible/additive CSG volume, and gridless Monte Carlo **Walk-on-Spheres (`WoS`)** elliptic & implicit-heat PDE solver (+ Radeon RX 580 WGSL) for Carp, bridging [`carp-csg`](../carp-csg) (`MatSDF`), [`carp-blas`](../carp-blas) (`TreeBlas64` & `PyramidBlas64`), and [`carp-fvm`](../carp-fvm) (`FvmMatter`):

- **`SdfCodec`**: Sign-preserving narrow-band `u8` SDF quantization (`[-1.25 .. +1.25]` voxels -> `1..255`, `128 == 0.0` surface) packed alongside `u8` material ID, plus smooth cut-cell `u16` (`0..65535`) continuum volume-fraction conversion.
- **`SdfBaker`**:
  - `bake-tree!`: Bakes any analytic CSG `MatSDF` function into `TreeBlas64` (`4³` up to `4096³`), pruning empty air in `O(1)` and folding deep solid sub-cubes straight into `CBLAS_FOLD_BIT`.
  - `bake-fvm-pyramid!` & `edit-sphere-fvm!`: Bakes mixed solid/liquid CSG assemblies straight into a `carp-fvm` `PyramidBlas64` and applies live AABB-pruned sphere brushes.
- **`SdfDeltaBlas` (`BaseSDF ⊕ SparseDeltaBlas`)**:
  - Composes an infinite zero-RAM procedural/fractal `BaseSDF` with a sparse `1-u32` `PyramidBlas64` overlay using a `FOLD_BIT`-compatible **30-bit dual-channel `(mat8 | carve_q11 << 8 | add_q11 << 19)`** narrow-band (`±4.0` vox) codec.
  - Supports arbitrary order-independent sequences of carves and stamps (`carve-sphere!`, `stamp-sphere!`, `carve-box!`, `stamp-box!`, `apply-brush-sdf!`), trilinear sub-voxel evaluation (`eval`), tetrahedral normals (`eval-normal`), and `O(1)` zero-overshoot Lipschitz sphere tracing (`sphere-trace`).
- **`SdfWos` & `SdfWosWGSL` (Gridless Walk-on-Spheres PDE Solver + GPU WGSL)**:
  - Solves 3D Laplace, Poisson, Screened-Poisson / Yukawa, and unconditionally-stable Backward-Euler Implicit Heat Diffusion (`(-∇² + σ)u = f`) at arbitrary points with **zero mesh and zero grid** over both pure `MatSDF` scenes (`solve-point`) and destructible `SdfDeltaBlas` worlds (`solve-hybrid-point`).
  - Includes stratified antithetic Fibonacci 1st-ball pairing, singularity-free `Beta(2, 2)` (`median(U₁, U₂, U₃)`) Green's sampling, exact 3D Yukawa Wronskian 1-step gradient `∇u`, Newton boundary projection, and Dawn/Tint/Naga-strict WebGPU compute WGSL (`delta-overlay-wgsl` + `solver-wgsl`).

## Usage

```clojure
(load "../carp-sdf-blas/carp-sdf-blas.carp")
```
