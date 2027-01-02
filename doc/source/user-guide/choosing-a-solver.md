# Choosing a solver (quick decision guide)

This page is a fast, decision-oriented reference for human users and coding
agents picking a Volumential solver, precision tier, threading setup, install
profile, or kernel authoring pattern. For deep dives, follow the linked user
guide pages below.

## 30-second triage

1. **Volume potential on a box mesh (2D/3D, uniform or 2:1 adaptive)**:
   call {func}`~volumential.fmm.engine_selection.select_far_field_engine` for a
   deterministic recommendation, or use the [Volume potential solver matrix](#volume-potential-solver-matrix) below.
2. **Second-kind volume integral equation** ($(I + c\,K)\sigma = f$):
   use {func}`~volumential.solvers.mixed_precision.solve_volume_ie_mixed_precision`
   or {func}`~volumential.solvers.mixed_precision.mixed_precision_fgmres` to reach
   full `FP64` accuracy in 2–5 outer `FP64` applies ({doc}`mixed-precision-solvers`).
3. **3D curved surface BIE, cut-cell BVP, or corner/edge/vertex singularities**:
   use the {ref}`surface-bie-matrix`.
4. **Coupled volume–boundary symbolic expressions (`pytential`)**:
   wrap your mesh in {class}`~volumential.source.VolumePotentialSource` and
   {func}`~volumential.source.V` ({doc}`pytential-interop`; requires optional
   `volumential[bie]` or `volumential[inducer]`).

:::{note} Which near-field table am I using?
From `q >= 4` in 3D (`q >= 3` in 2D), supported volume-FMM solvers and
wranglers default to **PDE-conforming projected near-field tables** (which
assume a density resolved by degree-$(q-1)$ polynomials on each box). To
request exact unprojected near-field tables — for noisy data, jumps across box
faces, or reference checks — pass `near_field="plain"` (or
`pde_conforming=False` on wranglers and `VolumePotentialSource`, or
`density="any"` on {class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM`).
Call `solver.near_field_report()` / `wrangler.near_field_report()` to inspect
the active table method, memory footprint, and any automatic fallback
({doc}`near-field-selection`).
:::

---

## Volume potential solver matrix

| Solver / engine | Primary module & entry points | Dims & trees | Tolerance sweet spot | Best for | Honest tradeoffs |
| --- | --- | --- | --- | --- | --- |
| **`ExpM2L`** | {mod}`volumential.fmm.exp_m2l` (`ExpM2LFarFieldEngine`, `ExpM2LPDEConformingEngine`, `make_exp_m2l_solver`) | 3D; uniform & 2:1 adaptive | `1e-3 .. 1e-12` (Laplace); `1e-3 .. 1e-9`, $\kappa H < 4$ (Yukawa) | Fastest production 3D Laplace and weakly/moderately screened Yukawa volume FMM on CPU (`loopty-c`) and GPU (OpenCL). | 3D Laplace/Yukawa only; requires a List 1 near-field table (cached and amortized over repeated solves). For strong Yukawa screening ($\kappa H \ge 4$) or Yukawa at `tol <= 1e-10`, switch to `TaylorM2L(..., basis="legendre")`. |
| **`TaylorM2L`** / Orthonormal PDE M2L | {mod}`volumential.fmm.taylor_m2l` ({class}`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`, {class}`~volumential.fmm.taylor_m2l.engine.TaylorM2LPDEConformingEngine`, {func}`~volumential.fmm.taylor_m2l.engine.make_taylor_m2l_solver`) | 1D, 2D, 3D; uniform & 2:1 adaptive | `1e-3 .. 1e-12` (`basis="legendre"` for `<= 1e-10`) | Dimension-generic PDE-compressed FMM for Laplace, Yukawa, low/mid-frequency Helmholtz ($kH < 4$), Biharmonic, Stokes, Navier, non-classical PDEs (anisotropic, convection–diffusion), and arbitrary symbolic kernels (`m2l_mode="svd"`). | Slightly more per-box far-field work than 3D spherical-harmonic `ExpM2L` on 3D Laplace; requires List 1 tables unless paired with a table-free local evaluator. Use `basis="legendre"` ($\kappa_2(Q) = 1$) for high accuracy (`tol <= 1e-10`) or $1 \le kH < 4$. |
| **`DMK` & Table-Free `Box-DMK`** | {mod}`volumential.dmk` ({class}`~volumential.dmk.solver.DMKBoxTreeSolver`, {func}`~volumential.dmk.box_dmk.make_box_dmk_solver`, {func}`~volumential.dmk.volume_list1.make_volume_dmk_solver`) | 2D, 3D; uniform & 2:1 adaptive | `1e-3 .. 1e-12` | **`Box-DMK`**: single-shot solves, changing parameters, or high quadrature order ($q \ge 8$) where building $q^d \times q^d$ Duffy List 1 tables would dominate runtime. **`DMK`**: general kernel splittings (Laplace, Yukawa, Stokes, Helmholtz, 3D Maxwell) and low-precision inner preconditioners. | `Box-DMK` eliminates List 1 tables via separable Sum-of-Gaussians sweeps + heat-semigroup tail (currently 2D/3D Laplace and Yukawa); for long repeated-RHS Krylov runs at moderate $q$, a warmed PDE-conforming `ExpM2L`/`TaylorM2L` engine is typically faster per matvec. |
| **`PDE-Conforming` leaf acceleration** | {mod}`volumential.fmm.pde_conforming` ({class}`~volumential.fmm.pde_conforming.config.PDEConformingConfig`, {class}`~volumential.fmm.pde_conforming.engine.PDEConformingBoxcodeEngine`) | 2D, 3D; uniform & 2:1 adaptive | `1e-3 .. 1e-12` | Orthogonal **leaf-stage accelerator** paired with `ExpM2L`, `TaylorM2L`, `sumpy`, or `pyfmmlib`. Strips muted interior bubbles ($O(q^6) \to O(q^4)$ in 3D), applies $2^d$-way parity blocking, and fuses L2P. Largest speedup at $q \ge 6$ and repeated solves. | One-time basis/projected-table setup cost; minimal benefit at very low order ($q \le 3$) or single-shot solves where `Box-DMK` avoids tables altogether. At $q \ge 14$ in 3D, `fp32` hits the harmonic nodal floor (see [Precision rules](#precision-modes-and-automatic-safeguards)). |
| **`UnifiedBoxCode`** | {mod}`volumential.fmm.unified_boxcode` ({class}`~volumential.fmm.unified_boxcode.solver.UnifiedBoxCodeSolver`, {func}`~volumential.fmm.unified_boxcode.solver.make_unified_boxcode_solver`, {class}`~volumential.fmm.unified_boxcode.local_ball_layer.LocalBallLayerSolver`) | 1D, 2D, 3D; unified point, layer & volume | `1e-3 .. 1e-10` | Unified Loopty engine (`loopty-c` and OpenCL) handling **point clouds, boundary layer potentials, and volume potentials** in one framework via leaf-scale radial mollifiers (`pswf0`, Kaiser–Bessel), smooth proxy-volume List 1, and branchless short-range Horner P2P (`list1_mode="auto"`). | Adds proxy-volume smoothing + short-range P2P overhead compared to specialized tensor-product box solvers. Prefer `UnifiedBoxCode` for irregular point clouds or mixed point/layer/volume workloads; prefer `ExpM2L`/`TaylorM2L`/`Box-DMK` for pure tensor-product box meshes. |

### Rule-of-thumb shortcuts for volume potentials

- **Single solve vs. repeated solves (Krylov / time-stepping)**:
  - **1–3 solves** (cold start dominates): prefer table-free **`Box-DMK`** for 2D/3D Laplace/Yukawa so you pay zero Duffy List 1 table build time.
  - **Many solves ($\gtrsim 5\text{--}10$ applies on a fixed geometry)**: use **`ExpM2L`** (3D Laplace/Yukawa) or **`TaylorM2L`** (1D/2D/general) with **PDE-conforming** leaf acceleration and cached canonical-orbit List 1 tables.
- **Tolerance regimes**:
  - `tol = 1e-3 .. 1e-5`: set `precision="auto"` (`fp32` on CPU; `fp32` or `fp16_mixed` on GPU). Ideal for fast inner preconditioners inside {func}`~volumential.solvers.mixed_precision.mixed_precision_fgmres`.
  - `tol = 1e-6 .. 1e-9`: standard scientific accuracy in `fp64` (or `precision="auto"` at `tol < 1e-6`).
  - `tol = 1e-10 .. 1e-12`: `fp64` with `ExpM2L` (3D Laplace) or `TaylorM2L(..., basis="legendre")` (`orthonormal_pde_m2l`, unit condition number $\kappa_2(Q) = 1$).
- **High-frequency Helmholtz ($kH \ge 4$)**:
  - On CPU, use {mod}`volumential.fmm.wideband_helmholtz_2d` ({class}`~volumential.fmm.wideband_helmholtz_2d.WidebandHelmholtz2DFMM`) or {mod}`volumential.fmm.wideband_helmholtz_3d` ({class}`~volumential.fmm.wideband_helmholtz_3d.WidebandHelmholtz3DFMM`).
  - On GPU, use `TaylorM2L(..., basis="legendre")` with resonance-free 2-shell collocation.
- **Programmatic selection**:
  let {func}`~volumential.fmm.engine_selection.select_far_field_engine` pick for you:

  ```python
  from volumential.fmm.engine_selection import select_far_field_engine

  choice = select_far_field_engine(
      "laplace", dim=3, tol=1e-9, target="cpu", table_free=False
  )
  print(choice.engine, choice.entry_point, choice.config_hints)
  ```

See also {doc}`engine-selection`, {doc}`near-field-selection`, {doc}`directional-m2l`,
{doc}`dmk-solver`, and {doc}`choosing-a-wrangler`.

---

(surface-bie-matrix)=
## Surface BIE, cut-cell, and corner/vertex matrix

| Problem class | Module & entry points | Supported kernels / BCs | When to pick it | Honest tradeoffs |
| --- | --- | --- | --- | --- |
| **Fast BBQ** (3D curved surface potentials) | {mod}`volumential.fmm.bbq_fast_eval` ({class}`~volumential.fmm.bbq_fast_eval.FastBBQEvaluator`, {class}`~volumential.fmm.bbq_fast_eval.BallLocalExpansionBBQ`, {class}`~volumential.fmm.bbq_fast_eval.TargetSpecificBBQ`, {class}`~volumential.fmm.bbq_fast_eval.HybridPrecomputeBBQ`), {mod}`volumential.fmm.fast_surface_bie` ({class}`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator`) | 3D Laplace, Yukawa, Helmholtz SL / DL / CFIE on smooth intrinsic patches | Use `mode="auto"` (backed by {func}`~volumential.fmm.bbq_fast_eval.estimate_breakeven_evals`): picks `"ball_local"` or $O(p)$ `"target_specific"` for single evaluations and `"hybrid_precompute"` (+ `TwoLevelSpectralPreconditioner`) for repeated GMRES applies with zero runtime near-field kernel evaluations. Call {meth}`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator.check_constant_dl_identity` to verify $D[1] = -1/2$ and catch under-resolved rows on Laplace double-layer operators. | `"hybrid_precompute"` trades setup time and near-field memory for much faster matvecs; use `"ball_local"` or `"target_specific"` when you only need a few evaluations or have tight RAM. |
| **Universal Target-Specific $O(p)$** | {mod}`volumential.fmm.universal_target_specific` ({func}`~volumential.fmm.universal_target_specific.evaluate_target_specific`, {func}`~volumential.fmm.universal_target_specific.select_local_expansion_strategy`, {class}`~volumential.fmm.universal_target_specific.AutomaticZonalExtractor`) | 3D Laplace, Yukawa, Helmholtz, Biharmonic, Brinkman, rotated anisotropic diffusion, advection–diffusion, 3D Stokes/Navier, fractional Laplacian, and black-box radial kernels (windowed RKE / DMK smooth) | Collapses $O(p^2)$ local sphere expansions to $O(p)$ via the zonal addition theorem (with exact whitening / exponential gauge maps or formula-free 1D meridian extraction). Use {func}`~volumential.fmm.universal_target_specific.select_local_expansion_strategy` to decide between $O(p)$ target-specific and $O(p^2)$ shared-ball expansions. | Requires rotational ($O(3)$) or affine/gauge reducibility; genuinely non-reducible anisotropic kernels (e.g., cubic anisotropy) stay in the $O(p^2)$ shared-ball basis. |
| **Octree BIE Multigrid (OMG)** | {mod}`volumential.fmm.octree_bie_multigrid` ({class}`~volumential.fmm.octree_bie_multigrid.OctreeBIEMultigrid`, {func}`~volumential.fmm.octree_bie_multigrid.auto_multigrid_config`, {func}`~volumential.fmm.octree_bie_multigrid.solve_bie_gmres_mg`, {func}`~volumential.fmm.octree_bie_multigrid.solve_bie_pcg_mg`) | All three BIE orders ($2s = -1$ SL FKIE, $2s = 0$ DL/CFIE SKIE, $2s = +1$ hypersingular FKIE); Laplace, Yukawa, Helmholtz CFIE, anisotropic diffusion, 3D Stokes, 3D Navier | Coarse-mesh-free $O(N)$ algebraic–geometric preconditioner built directly on a sparse occupied 2D quadtree / 3D octree ({class}`~volumential.tree.occupied.OccupiedBoxTree`) with dipole-separated skeleton List-2 interactions, local sheet splitting for thin/close surfaces, and direct coupling to RCIP corner/edge/vertex compression (building on FMM-box/hierarchical rank-structured multigrid literature, including $\mathcal{H}^2$-MG, Sushnikova, Turkiyyah, Chow & Keyes 2026, *SIAM Journal on Scientific Computing* 48(1):A286–A308, `arXiv:2501.17656`). | Setup builds box-local orthonormal or sheet-split trilinear hat hierarchies; worth it whenever unpreconditioned Krylov counts grow with $N$ or geometric aspect ratio (especially $2s = \pm 1$ first-kind operators and multi-sheet surfaces). |
| **Curved Cut-Cells: High-Order Implicit BVP** | {mod}`volumential.fmm.cutcell_high_order_bvp` ({func}`~volumential.fmm.cutcell_high_order_bvp.solve_cutcell_bvp_3d`) | 3D Laplace, Yukawa, Helmholtz interior Dirichlet BVP on smooth implicit domains up to $q = 10$ | Orthogonal Legendre extension with inscribed host-box agglomeration for tiny slivers ($\theta_K$ down to $10^{-6}$), closed-form particular solutions, $\theta = 0.5$ dual-switch Green reduction, and composite-sinh near-wall quadrature. | Choose `mode="fused_cap_bie"` for exact cut-cell volume potentials and a $C^\infty$ boundary trace; choose `mode="extension_only"` only when you accept resolving a staircase boundary trace in the homogeneous BIE. |
| **Curved Cut-Cells: Local Fit & Adaptive Octrees** | {mod}`volumential.fmm.cutcell_local_fit` ({class}`~volumential.fmm.cutcell_local_fit.LocalCutCellExtension`, {class}`~volumential.fmm.cutcell_local_fit.AdaptiveCutCellExtension`, {func}`~volumential.fmm.cutcell_local_fit.solve_cutcell_bvp`, {func}`~volumential.fmm.cutcell_local_fit.solve_cutcell_laplace_bvp`, {func}`~volumential.fmm.cutcell_local_fit.solve_adaptive_cutcell_laplace_bvp`) | 3D Laplace, Yukawa, and Helmholtz volume potentials (with gradients) and Dirichlet, Neumann, and Mixed/Robin BVPs on parametric 3D surfaces, curved-edge lenses, and 2:1 balanced adaptive octrees | Rounding-aware nearest boundary foot search, noise-gain-screened local fits ($S \le 10$), oversampled Roberts $R_3$ interior cut-cell fits (Fryklund & Greengard 2023, *SIAM Journal on Scientific Computing* 45(6):A3001–A3019), tiny-leaf lender rule ($v < 0.03$), and jump-driven / direct-misfit adaptive surface panel splitting. Fast options on `LocalCutCellExtension`: `mode="normal_hybrid"` ($O(p_t^2 q_n)$ tangent-normal Chebyshev collars on smooth cut cells with automatic 3D fallback), order-adaptive `tol` (deg 7 / 9 / 11 via {func}`~volumential.fmm.cutcell_local_fit.select_order_adaptive_params`), and pickle-free `.npz` geometry disk cache (`save_geometry` / `load_geometry`). | Targets parametric 3D surfaces and adaptive octrees; for smooth implicit level-set domains, use {mod}`volumential.fmm.cutcell_high_order_bvp`. |
| **Corner / Vertex RCIP: `dyadic_rcip` & 3D Recursive RCIP** | {mod}`volumential.fmm.corner_power_band` ({func}`~volumential.fmm.corner_power_band.build_dyadic_rcip_corner_operator`), {mod}`volumential.fmm.recursive_3d_rcip` ({func}`~volumential.fmm.recursive_3d_rcip.solve_2d_corner_recursive_rcip`, {func}`~volumential.fmm.recursive_3d_rcip.solve_3d_curved_edge_recursive_rcip`, {func}`~volumential.fmm.recursive_3d_rcip.solve_3d_vertex_recursive_rcip`), {mod}`volumential.fmm.vertex_rcip_hardening` ({func}`~volumential.fmm.vertex_rcip_hardening.solve_hardened_3d_vertex_rcip`) | 2D/3D Laplace, Yukawa, Helmholtz on straight or curved corners, variable-dihedral 3D curved edges, and polyhedral / skewed 3D vertices | **Default choice** for kernel-agnostic corners, curved edges, and all 3D vertices. Uses shell-by-shell recursive compression + Redheffer star-product doubling ($2^m$ levels in $m$ LU steps), Chebyshev-in-dihedral-angle curved-ridge tables, and midpoint strip-width matching for skewed 3D vertices. | Uses graded dyadic shells (more fine-level reconstruction bookkeeping than a single-panel power band on pure 2D straight corners). |
| **Corner RCIP: `power_band`** | {mod}`volumential.fmm.corner_power_band` ({func}`~volumential.fmm.corner_power_band.build_power_band_corner_operator`, {func}`~volumential.fmm.corner_power_band.solve_polygon_laplace_power_band`, {func}`~volumential.fmm.corner_power_band.solve_polygon_laplace_mixed`) | 2D polygonal & curved-arc Laplace, Yukawa, and Helmholtz (Dirichlet, Neumann, and mixed BCs) | Universal fixed-band-of-powers basis ($\beta \in [1/2, 50]$) requiring no angle knowledge or exponent search, with corner value splitting for near-corner gradients down to $r = 10^{-12}$ across Dirichlet, Neumann, and mixed corners. Can also plug in as the inner core $R_0$ inside $m \ge 0$ outer dyadic RCIP shells for curved corners. | 2D corners only (use {mod}`volumential.fmm.recursive_3d_rcip` for 3D curved edges and vertices). |

---

## Precision, threading, and install gotchas

### Precision modes and automatic safeguards

Volumential's precision policy (`volumential.select_precision`,
`volumential.resolve_precision`, `volumential.PrecisionPolicy`) is backed by a
single declarative `PrecisionBudget` model (`BoxCodePrecisionModel` and
`PrecisionBudgetEvaluation` in `volumential._runtime.precision`, with direct
`loopty >= 0.22.0` `PrecisionBudget` export via `to_loopty_budget`) and accepts
`precision in {"auto", "fp64", "fp32", "mixed", "fp16_mixed"}`:

| Mode | Storage / far-field / near-field | Accuracy regime | Notes |
| --- | --- | --- | --- |
| `"auto"` | Tolerance-driven (`tol < 1e-6 -> fp64`; `1e-6 <= tol < 1e-3 -> fp32`; `tol >= 1e-3 -> fp16_mixed` on GPU, `fp32` on CPU) | Matches requested `tol` | Recommended default; applies all safety guards below automatically. |
| `"fp64"` | `float64` / `complex128` throughout | 10–14 digits | Required for `tol < 1e-6` and for high-order 3D PDE-conforming solves ($q \ge 14$). |
| `"fp32"` | `float32` / `complex64` throughout | 5–6 digits | Fast CPU/GPU compute and half the memory footprint; ideal inner preconditioner for mixed-precision FGMRES. |
| `"mixed"` | `fp32` far field + `fp64` near field & output accumulation | ~6–7 digits | Keeps singular List 1 accumulation in `fp64` while shrinking far-field bandwidth. |
| `"fp16_mixed"` (`"fp16"`) | Per-box rescaled IEEE-754 binary16 storage + `fp32` accumulation | 2–3 digits | ~4x persistent VRAM reduction on GPUs; automatically falls back to `fp32`/`fp64` if dynamic-range bounds are exceeded. |

Three precision safeguards prevent silent accuracy loss:

1. **Automatic linear rescaling across `1e-38 .. 1e38`**:
   Whenever narrow-precision (`fp32` or `fp16_mixed`) linear solves receive
   source magnitudes outside `[1e-12, 1e12]`, Volumential rescales inputs by a
   global factor (`compute_linear_rescale_factor`) before casting and restores
   the output scale in `FP64`. Per-box FP16 storage additionally stores a
   `float32` absmax scale per box (`per_box_rescale`), avoiding subnormal
   underflow and overflow across the full `FP32` normal exponent range.
2. **Automatic `fp64` promotion at high order ($q \ge 14$, `tol <= 1e-5`)**:
   In 3D PDE-conforming solvers, the $L^2(w)$-orthonormal harmonic target basis
   $V_H$ has polynomial degree $3q - 5$ and nodal amplification
   $\|V_H\|_{2\to\infty} \approx 0.15\,q^3$. That amplifies `float32` unit
   roundoff ($u_{32} = 2^{-24}$) to $\sim 2.5 \times 10^{-5}$ at $q = 14$ and
   $\sim 3.8 \times 10^{-5}$ at $q = 16$. Under `precision="auto"`, Volumential
   (`auto_precision_tol_for_quad_order`) automatically promotes to `fp64`
   whenever `q >= 14` in 3D and `tol` lies within $2\times$ of that nodal floor
   (including `tol <= 1e-5`). Avoid forcing `precision="fp32"` at $q \ge 14$ if
   you need $\le 10^{-5}$ accuracy.
3. **CPU `precision="auto"` avoids software-emulated `fp16`**:
   Native-C CPU box-code engines (`ExpM2L`, `TaylorM2L`, `DMK`, `FastNativeVolumeFMM`,
   and `PDE-conforming`) pass `has_fp16=False` under `precision="auto"`,
   selecting `fp32` rather than paying software-emulated FP16 pack/unpack
   overhead on CPUs. Explicit `precision="fp16_mixed"` remains available when
   you specifically want 2-byte storage on VRAM-bound GPUs or targeted tests.
4. **High-order identity near-field tables (`max_q_order=24`)**:
   Dimension-reducing identity tables ({mod}`volumential.tables.identity`)
   default to `IdentityBuildConfig.max_q_order = 24` (covering tested orders up
   to 24 for 2D/3D Laplace and Biharmonic potentials and derivatives; 3D
   Laplace target gradients remain capped at order 14 via
   `IDENTITY_ORDER_LIMITS`, with higher orders routed to Duffy quadrature; see
   {doc}`identity-tables`).

### Threading etiquette (avoiding OpenMP / BLAS oversubscription)

Compiled Loopty-C and OpenMP FMM stages parallelize across boxes using
`OMP_NUM_THREADS`. If NumPy/SciPy's BLAS backend (OpenBLAS, MKL, BLIS, or
Accelerate) also spawns its own thread pool during setup or inside parallel
loops, threads contend and scaling collapses.

Always pin BLAS threads to `1` and give the core budget to OpenMP:

```bash
OMP_NUM_THREADS=8 \
OPENBLAS_NUM_THREADS=1 \
MKL_NUM_THREADS=1 \
BLIS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 \
python your_solver.py
```

For reproducible scaling benchmarks, also bind threads with `OMP_PROC_BIND=close`
and `OMP_PLACES=cores` (see {doc}`../benchmarks/index`).

### Pure-PyPI CPU install vs. optional extras

Volumential's core dependencies (`loopty>=0.22.0`, `lanky>=0.19.0`,
`modepy>=2026.1`, `numpy`, `scipy`) are pure PyPI packages:

```bash
pip install volumential
```

With the core CPU install alone, **~97% of Volumential's modules run out of the
box on CPU** via the compiled Loopty-C backend (`backend="loopty-c"`), including
`FastNativeVolumeFMM`, `ExpM2L`, `TaylorM2L`, `DMK` / `Box-DMK`,
`UnifiedBoxCode`, Wideband Helmholtz, Fast BBQ, Universal Target-Specific,
Octree BIE Multigrid (OMG), Cut-Cell BVP & Local Fit, and 2D/3D RCIP — with
zero OpenCL driver setup.

Optional extras add targeted capabilities (all loaded lazily so missing extras
raise an actionable `ImportError` naming the exact extra to install). The
optional Inducer GPU/OpenCL and symbolic BIE extras (`[gpu]`, `[bie]`,
`[inducer]`) are first-class optional extensions:

| Extra | What it adds | When to install it |
| --- | --- | --- |
| `volumential[gpu]` | Optional Inducer GPU/OpenCL stack (`pyopencl`, `loopy`, `boxtree`, `pymbolic`, `pytools`) | GPU execution (CUDA / ROCm / Intel / PoCL OpenCL) and OpenCL `boxtree` traversals. |
| `volumential[bie]` | Optional Inducer symbolic BIE stack (`pytential`, `meshmode`, `arraycontext`, `sumpy`, `gmsh_interop`) | Symbolic {class}`~volumential.source.VolumePotentialSource` / {func}`~volumential.source.V` coupled volume–boundary integral equations and arbitrary symbolic `sumpy` kernels. |
| `volumential[inducer]` | Convenience bundle (`volumential[gpu,bie]`) | Full optional Inducer GPU + symbolic Pytential/BIE stack in one install. |
| `volumential[fmmlib]` | `pyfmmlib>=2026.1` (OpenMP Fortran build) | {class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler` for Fortran CPU FMM baselines and interoperability. |
| `volumential[benchmark]` | `mpmath` | Extended-precision reference checks and custom corner power-band table generation. |

See {doc}`../getting-started/installation` for Git-pin details on optional
`inducer` extras and OpenCL ICD setup.

---

## Authoring new kernels in Volumential

When adding or optimizing numerical kernels under `volumential/`, follow the
repository's Loopty authoring contract (see `volumential/AGENTS.md` and
{doc}`../design-notes/loopty-kernels`; coding agents should load the
`idiomatic-loopty` skill before writing kernels and escalate compiler friction
via `loopty-contributor`):

1. **Always use `Fin.loop(vec_w)` — never `for i in Fin[vec_w]:`**:
   In Loopty `@kernel` definitions, `for i in Fin[vec_w]:` unrolls the loop body
   statically at trace time, multiplying IR size and rapidly exhausting the ISL
   polyhedral verification quota on non-trivial kernels. Use
   `for i in Fin.loop(vec_w):` (or symbolic `dims(...)`) for bounded runtime
   loops and let `Schedule` express vectorization / tiling cleanly.
2. **Author at natural mathematical kernel boundaries**:
   Keep one `@kernel` per mathematically natural stage (whole-stage tensor
   contraction, CSR canonical-orbit List 1 sweep, batched cone E2E translation,
   fused L2P) rather than splitting inner arithmetic into tiny Python-launched
   micro-kernels. Place unit-stride axes innermost, keep kernels
   precision-generic (`DType(...)`) and dimension-generic (`1D..3D`) where the
   math permits, and use `Schedule.split_complex()` for complex dtypes.
3. **Reuse host buffers with `HostScratchPool` and bound calls**:
   On the Native-C CPU path (`volumential._runtime.native_c_backend`), allocate
   temporaries from `HostScratchPool` (or `SolverCalls.new_pool()`) rather than
   allocating fresh NumPy scratch arrays per call or relying on C99 stack VLAs.
4. **Keep optional GPU / Inducer imports lazy and respect acyclic layering**:
   Never place top-level `import pyopencl`, `import boxtree`, `import pytential`,
   or `import sumpy` in Layer-0 runtime modules or pure-CPU solvers. Guard type
   annotations under `if TYPE_CHECKING:` and resolve optional exports lazily via
   PEP 562 `__getattr__` with an explicit `volumential[<extra>]` hint. Register
   every new `@kernel` module in `test/test_architecture_and_loopty.py` so CI
   verifies strict acyclic layering and **0 `REFUTED`** obligations under
   `IslOracle`.
5. **Zero raw embedded C99 solvers, single-`cc` `StageBundle`, and `@loopty.foreign` FFI**:
   Volumential enforces zero raw `loopy`, zero raw embedded C99 solver modules
   (`test_zero_raw_embedded_c99_solver_modules`), zero ad-hoc C99 compiler
   harnesses, and zero ad-hoc `ctypes.CDLL` glue across the entire package
   (`test/test_architecture_and_loopty.py`). Multi-stage Native-C solver
   families compile in a single `cc` invocation via Loopty's `StageBundle`
   (cached with SHA-256 `manifest.json` verification through
   `volumential._native` / `volumential._runtime.native_c_backend`), and
   external shared libraries such as Flatiron `BoxDMK` (`libboxdmk` in
   {mod}`volumential.dmk.flatiron_bdmk`) bind through typed `@loopty.foreign`
   FFI contracts. Every module under `volumential/` also obeys a permanent
   `<1,500`-LOC monolith ceiling.

## Related pages

- {doc}`engine-selection` — deterministic far-field registry and rule order.
- {doc}`near-field-selection` — List 1 method comparison and memory/runtime tradeoffs.
- {doc}`mixed-precision-solvers` — FGMRES and iterative refinement for second-kind volume integral equations.
- {doc}`../design-notes/loopty-kernels` — 6-layer architecture and checked Loopty `@kernel` / `Schedule` patterns.
- {doc}`../getting-started/installation` — installation recipes and OpenCL device verification.
