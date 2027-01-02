# Architecture and portable Loopty kernels

*Enforced by `test/test_architecture_and_loopty.py`. All runtime CPU/GPU
kernels in Volumential are authored as polymorphic `loopty` `@kernel`
definitions paired with statically checked Native-C (`StageBundle`) and OpenCL
`Schedule` builders — with zero raw `loopy`, zero raw embedded C99 solver
modules or ad-hoc compiler harnesses, and typed `@loopty.foreign` FFI for
external libraries.*

## Six-layer acyclic architecture

Volumential is organized into six strictly acyclic library layers (ranks `0`
through `5`, plus the rank-`6` CLI entry point `volumential.__main__`). Every
module may import only from strictly lower layers or from its own sibling
group, and no subpackage may import the root `volumential` package:

```text
Layer 5  [5A] solvers        [5B] source        [5C] extensions
                    \              |              /
Layer 4              [4A] fmm            [4B] dmk
                           \              /
Layer 3                         tables
                                  |
Layer 2                          mesh
                             /          \
Layer 1              [1A] kernels    [1B] tree
                             \          /
Layer 0            [0A] _runtime/_native   [0B] version
```

| Layer | Package / module | Sibling group | Responsibility |
| --- | --- | --- | --- |
| `0` | `volumential._runtime`, `volumential._native`, {mod}`volumential.version` | `_runtime`, `version` | Declarative `PrecisionBudget` / `BoxCodePrecisionModel`, OpenCL device/event helpers, Loopty tensor & particle primitives, AOT `StageBundle` cache/CLI, version constants |
| `1` | {mod}`volumential.kernels`, {mod}`volumential.tree` | `kernels`, `tree` | Canonical kernel & capability registry ({mod}`volumential.kernels.registry`), analytic kernel fixtures, symmetry/scaling policies; pure-CPU 2D/3D tree geometry, adaptive List-1/2/3/4 builders, and sparse {class}`~volumential.tree.occupied.OccupiedBoxTree` |
| `2` | {mod}`volumential.mesh` | `mesh` | 1D/2D/3D box meshes, 2:1 adaptive {class}`~volumential.mesh.tree.BoxTree`, barycentric & `meshmode` interpolation |
| `3` | {mod}`volumential.tables` | `tables` | Duffy singular quadrature, dimension-reducing identity tables, hyperoctahedral orbits, windowed & unwindowed RKE assembly, SQLite v5.0 cache, List 1 evaluator |
| `4` | {mod}`volumential.fmm`, {mod}`volumential.dmk` | `fmm`, `dmk` | Unified Loopty M2L (`TaylorM2L` / `ExpM2L`), `FastNativeVolumeFMM`, Wideband Helmholtz, Surface BIE / OMG / Cut-Cell / RCIP, PDE-conforming & folded List 1 engines, Sumpy/FMMLib/Flatiron wranglers; DMK & table-free Box-DMK solvers |
| `5` | {mod}`volumential.solvers`, {mod}`volumential.source`, {mod}`volumential.extensions` | `solvers`, `source`, `extensions` | Mixed-precision FGMRES & iterative refinement; {class}`~volumential.source.VolumePotentialSource` / {mod}`pytential` integration; curved-domain density extension |

CI invariants in `test/test_architecture_and_loopty.py` run without an OpenCL
device on every pull request:

1. **Strict acyclic layering** (`test_strict_acyclic_layering`): AST-parses
   every `.py` file under `volumential/` and rejects upward or cross-sibling
   imports.
2. **Zero raw `loopy` and zero private Loopty imports**
   (`test_zero_raw_loopy_across_volumential`,
   `test_zero_private_loopty_imports_across_volumential`,
   `test_zero_raw_reduction_kernel_across_volumential`): forbids `import loopy`,
   `.make_kernel`, private `loopty._*` imports, and raw reduction boilerplate
   everywhere in `volumential/`.
3. **Zero raw embedded C99 solver modules or ad-hoc `ctypes.CDLL` harnesses**
   (`test_legacy_native_c_allowlist_ratchet`,
   `test_zero_raw_embedded_c99_solver_modules`): forbids ad-hoc C99 compiler
   subprocesses, raw `ctypes.CDLL` glue, and raw embedded C99 inside every
   solver module across `volumential/`; Native-C solver families compile purely
   from idiomatic Loopty `@kernel` definitions via single-`cc` `StageBundle`
   libraries, and external shared libraries such as Flatiron `BoxDMK` bind
   through typed `@loopty.foreign` FFI.
4. **Permanent `<1,500`-LOC module ceiling**
   (`test_no_monolith_modules_across_volumential`): keeps every Python module
   under `volumential/` strictly below 1,500 lines.
5. **Complete Loopty obligation discharge**
   (`test_all_volumential_loopty_kernels_discharged` and solver-family
   discharge suites): verifies with `IslOracle` that every top-level `@kernel`
   and every CPU/GPU `Schedule` has **zero `REFUTED` facts** and every
   obligation is `DECIDED`, plus an exhaustiveness check so newly added
   `@kernel` definitions cannot bypass the gate.

## How to read a Volumential `@kernel`

Every device computation in Volumential is split into two parts: a **pure
mathematical `@kernel`** describing *what* is computed over typed index
domains, and a **target `Schedule`** describing *how* loops map to OpenCL
workgroups, work-items, and private memory on CPUs and GPUs.

The `loopty` type and schedule vocabulary used across Volumential is small
and consistent:

- `Fin[N]` — statically bounded integer index in $\{0, \dots, N-1\}$. Using
  `Fin[n_src]` as the element type of an index array (for example
  `gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]]`) declares that every
  stored index is in bounds for `values[:, idx]`, enabling static bounds
  checking and eliminating unchecked pointer arithmetic.
- `Distinct[Fin[N]]` — proves that all stored destination indices in an index
  array are pairwise distinct (for example
  `tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]]`). This allows
  parallel scatter-add across OpenCL workgroups and work-items with **zero
  atomics** and statically discharged race-freedom.
- `Ragged["pairs"]` and `Rows(values, offsets=starts)` — count-free compressed
  sparse row (CSR) ragged iteration. In a kernel signature,
  `pair_sbox: Arr[Fin[n_tboxes], Ragged["pairs"], Fin[n_active_boxes]]` pairs
  an outer box index with a variable-length inner domain `pair_sbox.dom[ti]`;
  at launch time, the wrapper passes `Rows(vals_dev, offsets=starts_dev)` so
  bounds and shared ragged lengths are checked directly from CSR offsets.
- `Const[T]` and `DType(...)` — compile-time specialization. Flags like
  `accumulate: Const[bool]`, `take_real: Const[bool]`, and `dim: Const[int]`
  specialize branches out at compile time (zero runtime branching), while
  `DType("T_x", default=Real, kind="inexact")` makes a single `@kernel`
  polymorphic across `float32`, `float64`, `complex64`, and `complex128`.
- `scratch(...)` — body-local kernel workspace array whose scope is narrowed by
  `Schedule.contract(..., memory="private" | "local")` into per-work-item
  registers, L1 private arrays, or cooperative workgroup `__local` tiles (used
  for CPU/GPU List 1 staging windows and barycentric interpolation temporaries).
- `reduce_sum(...)` / `reduce_min(...)` — declarative associative reductions
  over one or more typed domains (e.g., `for p in pair_sbox.dom[ti] for s in ...`).
- `Schedule(k, target="opencl")` — separates scheduling from math:
  - `.on_groups(loop, axis=...)` maps an independent loop across OpenCL
    workgroups;
  - `.split(loop, wg_size)` followed by `.on_groups(loop.outer, axis=0)` and
    `.on_items(loop.inner)` tiles an inner axis across GPU work-items;
  - `.assume(...)` and `.contract(..., memory="private")` encode static extent
    assumptions and scratch contraction;
  - `sched.compiled(ctx).checking_once("indices", ...)` caches the compiled
    OpenCL program per context and verifies static index-array preconditions
    (bounds, monotonicity, distinctness) once per immutable array layout rather
    than on every warm launch.

## Worked example: sum-factorized contraction and leaf marshalling

Tensor-product discretizations in Volumential — Chebyshev encoding in
PDE-conforming FMM ({doc}`pde-conforming-fmm`), P2Proxy/Proxy2PW/M2M/L2L
transforms in DMK ({doc}`../user-guide/dmk-solver`), and separable box
operators — apply a $d$-dimensional Kronecker product
$(M_0 \otimes \cdots \otimes M_{d-1})$ as $d$ sequential 1D sweeps via
`tensor_contract_nd` in `volumential._runtime.tensor_ops`.

Each sweep reshapes the tensor to `(outer, n_in, inner)` and computes

$$
\mathrm{out}[b, o, r] \;\mathrel{+\!=}\; \sum_{p=0}^{n_{\mathrm{in}}-1} M[o, p]\, x[b, p, r],
$$

reducing $O(q^{2d})$ work per box to $O(d \, q^{d+1})$. A single polymorphic
kernel handles overwrite vs. accumulation (`accumulate: Const[bool]`) and
fused complex-to-real projection (`take_real: Const[bool]`):

```{literalinclude} ../../../volumential/_runtime/tensor_ops/kernels.py
:language: python
:pyobject: contract_axis_kernel
:caption: volumential/_runtime/tensor_ops/kernels.py — contract_axis_kernel
```

The exact same `@kernel` is scheduled differently for OpenCL CPUs (one
workgroup per outer batch slice `b`, keeping the inner `o`/`r` loops contiguous
for SIMD vectorization) and GPUs (3D workgroup grid over `(r.outer, b, o)` with
work-items tiling `r.inner` for coalesced memory access):

```{literalinclude} ../../../volumential/_runtime/tensor_ops/schedules.py
:language: python
:pyobject: contract_axis_schedule
:caption: volumential/_runtime/tensor_ops/schedules.py — contract_axis_schedule
```

Before entering tensor-product sweeps, leaf quadrature values stored in flat
tree order `(n_ch, n_pts)` are marshalled into contiguous per-leaf tensors
`(n_leaves, n_ch, n_q)` — optionally fusing the quadrature-weight product
in-kernel without an intermediate buffer:

```{literalinclude} ../../../volumential/_runtime/tensor_ops/kernels.py
:language: python
:pyobject: gather_leaf_particles_weighted_kernel
:caption: volumential/_runtime/tensor_ops/kernels.py — gather_leaf_particles_weighted_kernel
```

The inverse scatter (`scatter_add_leaf_particles_kernel`) declares
`gather_idx: Arr[Fin[n_leaves], Fin[n_q], Distinct[Fin[n_pts]]]`, so Loopty
proves that parallel scatter across leaves and quadrature modes is race-free
without atomics.

## Core OpenCL / CPU kernel catalog

The table below maps Volumential's foundational kernel modules (all
discharged under `test/test_architecture_and_loopty.py` alongside the
higher-level `StageBundle` solver families in `taylor_m2l`, `exp_m2l`,
`fast_native_fmm`, `wideband_helmholtz_{2,3}d`, `octree_bie_multigrid`, and
`cutcell_local_fit`) to the pages explaining their mathematics:

| Module | Layer | Key `loopty` patterns | Computation explained in |
| --- | --- | --- | --- |
| `volumential._runtime.tensor_ops` | `0` | `DType`, `Const[bool]`, `Distinct`, `reduce_sum`, CPU/GPU `Schedule` | This page (`contract_axis_kernel`, `gather_leaf_particles_weighted_kernel`, plus `pack_int_to_inexact_kernel`, `gather_boxes_kernel`, `scatter_boxes_kernel`, `gather_leaf_particles_kernel`, `scatter_add_leaf_particles_kernel`) |
| {mod}`volumential.mesh.interpolation` | `2` | `Const[int]` (`dim`), `Ragged["near"]`/`Ragged["lsrc"]`, `scratch(...)`, `reduce_min`, `Distinct` | {doc}`../user-guide/pytential-interop` (`volume_interp_pair`, `volume_interp_reduce`, `from_meshmode_resampling`, `from_meshmode_map`, `from_meshmode_basis`, `simplex_lookup`) |
| {mod}`volumential.tables.list1` | `3` | `scratch(...)` contracted to `private`/`local` memory, count-free `Ragged["pairs"]` CSR (GPU), `Distinct` | {doc}`orbit-canonicalization` (`list1_canon_csr_cpu_staged`, `list1_canon_csr_gpu`, `list1_box_disp_mass`, `list1_add_disp`, `list1_add_ext`, `list1_zero_targets`) |
| {mod}`volumential.tables.orbit_kernels` | `3` | `reduce_sum`/`reduce_min` over `Fin[n_dim]` and padded visiting lists, index arrays typed `Fin[n_cases]`/`Fin[n_g]`/`Fin[n_red]`, CPU/GPU `Schedule` | {doc}`orbit-canonicalization` (`orbit_axis_codes_kernel`, `orbit_fold_product_kernel`, `orbit_fold_coset_kernel`, `orbit_rank_to_position_kernel`, `orbit_unfold_kernel`) |
| {mod}`volumential.fmm.list4` | `4A` | `Ragged["pairs"]` CSR, octant `perms`/`signs`, `Distinct` | {doc}`../user-guide/near-field-anatomy` (`list4_geometry_apply`) |
| {mod}`volumential.fmm.pde_conforming.kernels` | `4A` | `Ragged["nnz"]` parity-blocked CSR, `Ragged["pairs"]` compressed List 1, octant butterfly scatter, zero-copy strided L2P, single-`cc` `StageBundle` | {doc}`pde-conforming-fmm` (`pde_parity_matvec*`, `pde_octant_butterfly_scatter`, `pde_compressed_list1_csr`, `pde_compressed_list1_add_disp`, `pde_direct_add_l2p`, `pde_extract_modes`, `pde_box_disp_mass`, `pde_gather_scale_slice`) |
| {mod}`volumential.dmk.ops` | `4B` | `Ragged["pairs"]` scalar/dyadic PW translation, 3-point directional shifts, separable Box-DMK SOG sweeps, fused leaf Laplacian | {doc}`../user-guide/dmk-solver` (`pw_axis_shift*`, `pw_colleague_translate_{2,3}d_kernel`, `box_dmk_sog_*`, `box_dmk_csr_sog_*`, `box_dmk_laplacian_{2,3}d_*`, `box_dmk_scaled_add_kernel`, `split_optional_index_kernel`) |
