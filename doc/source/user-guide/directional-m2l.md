# Directional $2d$-cone exponential M2L (`TaylorM2L` and `ExpM2L`)

Volumential provides two native {mod}`loopty` diagonal exponential M2L
far-field engines that execute on OpenCL CPUs and GPUs directly on top of
Volumential's zero-`boxtree.traversal` native FMM driver
({mod}`volumential.fmm.native_driver`) and $B_d$ orbit-resident PDE-conforming
List 1 near-field acceleration ({mod}`volumential.fmm.pde_conforming`):

- **Flagship `TaylorM2L` ({mod}`volumential.fmm.taylor_m2l`)**: a
  dimension-independent (`1D / 2D / 3D`) symbolic PDE-compressed Cartesian
  Taylor $2d$-cone engine supporting both register-resident
  `m2l_mode="monomial_exp"` (Laplace, Yukawa, and 3D Biharmonic) and universal
  `m2l_mode="svd"` (Helmholtz, Stokeslet, Elasticity, 2D Biharmonic, and
  arbitrary symbolic {mod}`sumpy` or 1D SymPy kernels).
- **Reference `ExpM2L` ({mod}`volumential.fmm.exp_m2l`)**: a 3D real
  spherical-harmonic 6-cone diagonal exponential M2L engine for 3D Laplace and
  Yukawa potentials following Greengard–Rokhlin (1997),
  Cheng–Greengard–Rokhlin (1999), and Greengard–Huang (2002).

Both engines avoid {mod}`sumpy`'s per-order symbolic far-field code generation
and require no external Fortran libraries (`pyfmmlib` / `fmm3d`), while sharing
the same near-field interaction tables and `FP64` / `FP32` / `FP16-mixed`
precision tiers.

## Flagship engine: `TaylorM2L` (`1D / 2D / 3D`)

### PDE-compressed Cartesian Taylor basis

In $d \in \{1, 2, 3\}$ dimensions, {func}`~volumential.fmm.taylor_m2l.basis.build_taylor_basis`
constructs an $L^2([-\tfrac{1}{2}, \tfrac{1}{2}]^d)$-equilibrated Cartesian
Taylor basis ({class}`~volumential.fmm.taylor_m2l.basis.TaylorBasisSpec`) of
total order $p$ that preserves exact hyperoctahedral orthant parity
$\{\pm 1\}^d$.  For constant-coefficient PDEs of order $m \in \{2, 4\}$,
derivatives of order $\ge m$ along the last coordinate axis are eliminated
analytically via the PDE recurrence, reducing the per-box expansion size from
the full polynomial dimension $\binom{p+d}{d}$ to:

| Dimension | Cones ($2d$) | 2nd-order PDE (Laplace, Yukawa, Helmholtz) | 4th-order PDE (Biharmonic, Stokeslet) | Arbitrary symbolic kernel |
| --- | --- | --- | --- | --- |
| `1D` | 2 ($\pm x$) | $2$ | $4$ | $p + 1$ |
| `2D` | 4 ($\pm y, \pm x$) | $2p + 1$ | $4p - 2$ ($p \ge 4$) | $\binom{p + 2}{2}$ |
| `3D` | 6 ($\pm z, \pm y, \pm x$) | $(p + 1)^2$ | $2p^2 + 2$ ($p \ge 4$) | $\binom{p + 3}{3}$ |

Every multipole-to-multipole (`M2M`) and local-to-local (`L2L`) translation
uses a **$2^d$-orthant $B_d$ Walsh–Hadamard butterfly**
({func}`~volumential.fmm.taylor_m2l.basis.build_taylor_octant_m2m`,
{func}`~volumential.fmm.taylor_m2l.basis.walsh_hadamard`) requiring only the
single canonical $(+, \dots, +)$ child-to-parent shift matrix with zero matrix
inversions, and cone-frame changes use exact degree-block Cartesian axis swaps
({func}`~volumential.fmm.taylor_m2l.basis.build_taylor_axis_swaps`) with zero
Wigner $d$-matrices or special functions.

### Two pluggable $2d$-cone M2L compressors

{class}`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine` dispatches
all List-2 well-separated interactions across the $2d$ half-space cones through
two pluggable compressors selected via `m2l_mode="auto" | "monomial_exp" | "svd"`:

1. **`m2l_mode="monomial_exp"` (flagship fast path)**:
   Selected automatically by `m2l_mode="auto"` for 1D Yukawa, 2D Laplace and
   Yukawa, and 3D Laplace, Yukawa, and Biharmonic (via symbolic
   $-\partial_\lambda$ lifting).  Each box's Taylor-to-exponential (`T2E`) and
   exponential-to-Taylor (`E2T`) transforms factor into two register-resident
   Loopty stages with **zero inner-loop trigonometric calls**:

   - **Binary-power Horner radial contraction**: evaluates radial polynomials
     in $\lambda^2$ directly from compact 1D power tables
     (`taylor_t2e_radial_horner_kernel`, `taylor_e2t_radial_horner_kernel` in
     {mod}`volumential.fmm.taylor_m2l.kernels`).
   - **Reinsch-stabilized Goertzel–Clenshaw azimuthal recurrence**: synthesizes
     and adjoint-projects azimuthal rings via contracted 2-slot Reinsch shift
     registers (`taylor_t2e_azimuthal_rec_kernel`,
     `taylor_e2t_azimuthal_rec_kernel`).

   Between `T2E` and `E2T`, the diagonal exponential-to-exponential (`E2E`)
   pass applies separable 1D-factored shift tables with optional
   Cheng–Greengard–Rokhlin (CGR99) parent-level merge-and-shift on $\pm z$ (2D
   merge) and $\pm y$ (1D merge) cones (`use_merge_shift=True`).  In 3D, the
   resulting M2L tables fit comfortably in L2/L3 cache — **162×–185× smaller**
   than `sumpy`'s FFT M2L tables at the same expansion order (reproducible via
   {func}`~volumential.fmm.taylor_m2l.operators.compute_m2l_memory_metrics` or
   `solver.memory_metrics()`):

   | 3D Laplace tier | Target `tol` | Order $p$ | Taylor modes $(p+1)^2$ | Avg. exp. modes / cone | `TaylorM2L` M2L table | `sumpy` FFT baseline | Compression |
   | --- | --- | --- | --- | --- | --- | --- | --- |
   | `fp16_mixed` | `1e-3` | 8 | 81 | 97.7 | **22.4 KiB** | 3.54 MiB | **162×** |
   | `fp32` | `1e-5` | 11 | 144 | 257.7 | **108.2 KiB** | 17.55 MiB | **166×** |
   | `fp32` | `1e-6` | 13 | 196 | 400.0 | **169.1 KiB** | 28.38 MiB | **172×** |
   | `fp64` | `1e-9` | 18 | 361 | 904.7 | **810.6 KiB** | 146.08 MiB | **185×** |

2. **`m2l_mode="svd"` (universal fallback)**:
   Selected automatically by `m2l_mode="auto"` for Helmholtz (real or complex),
   Stokeslet, Elasticity, 2D Biharmonic, 1D Laplace/Helmholtz/Biharmonic, and
   arbitrary symbolic {mod}`sumpy` or 1D SymPy kernels
   ({class}`~volumential.fmm.taylor_m2l.basis.SymbolicKernel1D`).  Precomputes
   and caches parity-blocked cone-pair SVD factors over canonical quadrant
   offsets ({func}`~volumential.fmm.taylor_m2l.operators.build_svd_operators`)
   and executes them through the same Loopty CSR runtime.

### Adaptive 2:1 trees and PDE-conforming List 1 coupling

- **Adaptive List-3 (M2P) and List-4 (P2L)**: On 2:1-balanced adaptive trees in
  1D, 2D, and 3D, `TaylorM2L` on OpenCL builds cached device-CSR plans
  ({class}`~volumential.fmm.taylor_m2l.plans.List34LevelPlan`,
  {class}`~volumential.fmm.taylor_m2l.plans.List4DevicePlan`) with separable
  source upsampling for List 4, so warm solves incur zero host-side pair
  rebuilding.  For 1D problems,
  {func}`~volumential.fmm.taylor_m2l.plans.build_1d_dyadic_plan` builds a
  uniform or 2:1-balanced adaptive dyadic tree plan directly.
- **Symmetry classes**: with `backend="loopty-c"` both engines keep one List 3 and
  List 4 matrix per symmetry class of box positions, not one per position, and
  multiply all pairs of a class together. For 3D Laplace with eight or more nodes
  per axis `ExpM2L` uses plane waves instead. The option `unequal_lists` picks the
  route and `unequal_lists_report()` gives its memory ({ref}`unequal-lists`).
- **PDE-conforming near field**: For 2D and 3D real-valued Laplace, Yukawa,
  Biharmonic, and Stokeslet problems with a near-field table,
  `pde_conforming="auto"` activates
  {class}`~volumential.fmm.taylor_m2l.engine.TaylorM2LPDEConformingEngine`,
  which couples Chebyshev source encoding, oblique muted-bubble elimination,
  $B_d$ orbit-resident List 1 evaluation, and fused $\mathcal{H}_p$ L2P directly
  into the Cartesian Taylor expansions.

## Reference engine: `ExpM2L` (`3D` Laplace and Yukawa)

{mod}`volumential.fmm.exp_m2l` implements the classical 3D real
spherical-harmonic 6-cone diagonal exponential M2L algorithm natively in
{mod}`loopty`:

- Uses normalized real solid harmonics $R_{n,m}$ for Laplace and scaled
  modified spherical Bessel harmonics for Yukawa, precomputed generalized
  Gaussian radial quadrature (`tol` from `1e-2` to `1e-12` for Laplace;
  verified on-the-fly quadrature for Yukawa), and half-circle azimuthal rings.
- Uses an 8×-reduced $B_3$ Walsh–Hadamard octant butterfly for `M2M`/`L2L`,
  block-diagonal Wigner axis rotations for cone changes, factored `M2E`/`E2L`,
  and CGR99 merge-and-shift for `E2E`.
- Couples seamlessly with
  {class}`~volumential.fmm.exp_m2l.ExpM2LPDEConformingEngine` on uniform and
  2:1-balanced adaptive 3D trees and supports `precision="fp64" | "fp32" | "fp16_mixed"`
  (or `"auto"`).

`ExpM2L` serves as an independent 3D spherical-harmonic reference and drop-in
alternative to `TaylorM2L` for 3D Laplace and Yukawa problems.

## Usage examples

### 1. 3D Laplace volume potential with `TaylorM2L`

Configure precision explicitly (`precision="fp16_mixed"`, `"fp32"`, or `"fp64"`)
or leave `precision="auto"` with a custom `PrecisionPolicy` to select the tier
from `tol`:

```python
import numpy as np
import pyopencl as cl

from volumential import PrecisionPolicy, create_fp64_context
from volumential.fmm import (
    TaylorM2LConfig,
    TaylorM2LFarFieldEngine,
    make_taylor_m2l_solver,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

q_order, n_levels = 4, 3
mesh = MeshGen3D(q_order=q_order, nlevels=n_levels, a=-0.5, b=0.5, queue=queue)
pts = mesh.get_q_points()
q_weights = mesh.get_q_weights()
r2 = np.sum(pts * pts, axis=1)
f_src = -(4.0 * 40.0**2 * r2 - 6.0 * 40.0) * np.exp(-40.0 * r2)

_, _, tree, _ = build_geometry_info(ctx, queue, 3, q_order, mesh)
with NearFieldInteractionTableManager(
    "nft_lap3d.sqlite", root_extent=1.0, queue=queue
) as tm:
    nftable, _ = tm.get_table(3, "Laplace", q_order, queue=queue)

# Option A: factory helper with explicit precision tier ("fp64", "fp32", "fp16_mixed")
solver = make_taylor_m2l_solver(
    queue,
    tree,
    quad_order=q_order,
    near_field_table=nftable,
    kernel_type="laplace",
    tol=1e-6,
    precision="fp32",  # or "fp16_mixed" (with tol=1e-3) or "fp64" (with tol=1e-9)
)
pot = solver.solve(f_src * q_weights, f_src)
print("M2L telemetry:", solver.memory_metrics())

# Option B: explicit TaylorM2LConfig + tolerance-driven PrecisionPolicy
cfg = TaylorM2LConfig(
    tol=1e-9,
    m2l_mode="auto",
    precision="auto",
    precision_policy=PrecisionPolicy(fp64_max_tol=1e-6, fp32_max_tol=1e-3),
)
solver_fp64 = TaylorM2LFarFieldEngine(
    queue, tree, quad_order=q_order, near_field_table=nftable, config=cfg
)
pot_fp64 = solver_fp64.solve(f_src * q_weights, f_src)
```

### 2. Dimension-generic 2D Helmholtz (`svd`) and 1D Yukawa (`monomial_exp`)

The same `make_taylor_m2l_solver` entry point handles 2D and 1D trees without
changing solver APIs:

```python
import numpy as np
import pyopencl as cl

from volumential import create_fp64_context
from volumential.fmm import make_taylor_m2l_solver
from volumential.fmm.taylor_m2l import build_1d_dyadic_plan
from volumential.mesh.meshgen import MeshGen2D, build_geometry_info

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

# 2D Helmholtz far field (automatically selects m2l_mode="svd" on 4 cones)
mesh2d = MeshGen2D(q_order=4, nlevels=4, a=-0.5, b=0.5, queue=queue)
_, _, tree2d, _ = build_geometry_info(ctx, queue, 2, 4, mesh2d)
pts2d = mesh2d.get_q_points()
w2d = mesh2d.get_q_weights()
f2d = np.exp(-30.0 * np.sum(pts2d * pts2d, axis=1)).astype(np.complex128)

solver_2d = make_taylor_m2l_solver(
    queue,
    tree2d,
    quad_order=4,
    kernel_type="helmholtz",
    helmholtz_k=4.0,
    tol=1e-7,
)
far_pot_2d = solver_2d.solve(f2d * w2d, f2d, exclude_list1=True)

# 1D Yukawa on a 2:1-balanced adaptive dyadic tree (2 cones, monomial_exp)
plan_1d, x1d, w1d = build_1d_dyadic_plan(
    queue,
    level=4,
    quad_order=4,
    a=-0.5,
    b=0.5,
    refine_predicate=lambda ctr, ext, lv: abs(ctr) < 0.15 and lv < 6,
)
f1d = np.exp(-25.0 * x1d * x1d)
solver_1d = make_taylor_m2l_solver(
    queue,
    plan_1d,
    quad_order=4,
    kernel_type="yukawa",
    kappa=2.0,
    tol=1e-9,
)
far_pot_1d = solver_1d.solve(f1d * w1d, f1d, exclude_list1=True)
```

### 3. 3D spherical-harmonic `ExpM2L` with PDE-conforming List 1

{func}`~volumential.fmm.exp_m2l.make_exp_m2l_solver` automatically attaches
{class}`~volumential.fmm.exp_m2l.ExpM2LPDEConformingEngine` whenever a
compatible near-field table is supplied (`pde_conforming="auto"`). Without a
table there is no List 1 part at all, and `solve` warns unless you ask for the
far field with `exclude_list1=True`:

```python
import pyopencl as cl

from volumential import create_fp64_context
from volumential.fmm import make_exp_m2l_solver

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

# Reusing `tree`, `nftable`, `f_src`, `q_weights`, `q_order` from Example 1:
exp_solver = make_exp_m2l_solver(
    queue,
    tree,
    quad_order=q_order,
    near_field_table=nftable,
    kernel_type="laplace",  # or kernel_type="yukawa", kappa=2.0
    tol=1e-9,
    precision="fp64",       # or "fp32" / "fp16_mixed" / "auto"
    pde_conforming="auto",  # activates ExpM2LPDEConformingEngine
)
pot_exp = exp_solver.solve(f_src * q_weights, f_src)
```

## Comparing Volumential's far-field and volume engines

| Engine | Dimensions | Kernels | M2L / far-field method | 3D M2L table (`tol=1e-9`, FP64) | List 1 near field | Precision tiers | Cold-start cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `TaylorM2L` (`monomial_exp`) | 1D, 2D, 3D | Laplace (2D/3D), Yukawa (1D–3D), Biharmonic (3D) | $2d$-cone diagonal exp., Horner radial + Reinsch Goertzel–Clenshaw azimuthal, CGR99 merge-shift | **~811 KiB** (`185×` vs. `sumpy` FFT) | Precomputed table + {class}`~volumential.fmm.taylor_m2l.engine.TaylorM2LPDEConformingEngine` (2D/3D) | `fp64`, `fp32`, `fp16_mixed` (`fp64`/`fp32` for 3D Biharmonic) | Fast (fixed Loopty kernels; zero `sumpy` codegen) |
| `TaylorM2L` (`svd`) | 1D, 2D, 3D | Helmholtz, Stokeslet, Elasticity, 2D Biharmonic, arbitrary symbolic `sumpy` / 1D SymPy | $2d$-cone cached parity-blocked quadrant SVD | Compact cached SVD blocks | Precomputed table (+ PDE-conforming for real PDEs) | `fp64`, `fp32` | Low (cached per-level SVD + fixed Loopty kernels) |
| `ExpM2L` | 3D | Laplace, Yukawa | 6-cone real spherical-harmonic diagonal exp., Wigner axis rotations, CGR99 merge-shift | Compact GGQ / harmonic tables | Precomputed table + {class}`~volumential.fmm.exp_m2l.ExpM2LPDEConformingEngine` | `fp64`, `fp32`, `fp16_mixed` | Fast (fixed Loopty kernels; zero `sumpy` codegen) |
| `vol_box_dmk` (`box_dmk`) | 2D, 3D | Laplace, Yukawa (scalar); DMK + List 1 adds Helmholtz, Stokes, 3D Maxwell | Multilevel plane-wave colleague sweeps (1D directional + Hermitian half-space) | None (1D proxy/PW tables) | **Table-free** separable SOG + Laplacian tail | `fp64`, `fp32`, `fp16_mixed` | Lowest (milliseconds of 1D setup; no Duffy table) |
| `sumpy` (`FPNDSumpyExpansionWrangler`) | 1D, 2D, 3D | Broadest (`sumpy` kernels, derivatives, dipoles, distinct target arrays) | Volume-Taylor FFT M2L (`VolumeTaylorM2LWithFFT`) | ~146 MiB (at $p=18$) | Precomputed table + `PDEConformingBoxcodeEngine` | `fp64` (and `fp32` List 1) | High at large $p$ (per-order symbolic codegen) |

## Regime-selection guide

- **Pick `TaylorM2L` (`m2l_mode="monomial_exp"`)** when you want a compact,
  device-resident, table-backed volume FMM for 2D/3D Laplace, 1D–3D Yukawa, or
  3D Biharmonic with zero `sumpy` far-field codegen, tiny L2-resident M2L
  tables, native adaptive List 3/List 4, or `fp32` / `fp16_mixed` inner solves
  inside mixed-precision FGMRES ({doc}`mixed-precision-solvers`).  (For 1D
  Laplace, use `m2l_mode="auto"` or `"svd"` instead.)
- **Pick `TaylorM2L` (`m2l_mode="svd"` or `"auto"`)** when you need the same
  zero-`sumpy`-codegen $2d$-cone framework for Helmholtz, Stokeslet,
  Elasticity, 1D Laplace, 2D Biharmonic, or custom symbolic kernels across 1D,
  2D, and 3D.
- **Pick `ExpM2L`** when you want a classic 3D real spherical-harmonic 6-cone
  exponential M2L engine for 3D Laplace or Yukawa — either as a production
  solver or as an independent cross-check against `TaylorM2L`.
- **Pick `box_dmk` (`vol_box_dmk`)** when high quadrature order $q$ in 3D
  (e.g., $q \ge 4$) makes building a $q^3 \times q^3$ Duffy List-1 table
  expensive, when you want native multi-RHS batching (`solve_batch`), or when
  you want `backend="loopty-c"` Native-C AVX-512 CPU execution
  ({doc}`dmk-solver`, {doc}`../getting-started/device-selection`).
- **Pick `sumpy`** when you need target/source derivatives, dipole sources,
  distinct off-mesh target arrays via automatic interpolation, or arbitrary
  {mod}`pytential` expressions through
  {class}`~volumential.source.VolumePotentialSource` ({doc}`choosing-a-wrangler`,
  {doc}`pytential-interop`).

## Related

- {doc}`choosing-a-wrangler` — backend comparison across `sumpy`, `pyfmmlib`,
  Flatiron, DMK, `TaylorM2L`, and `ExpM2L`.
- {doc}`dmk-solver` — Dual-Space Multilevel Kernel-Splitting (DMK) and
  table-free Box-DMK.
- {doc}`mixed-precision-solvers` — using `fp32` and `fp16_mixed` operators as
  inner preconditioners for full-`FP64` FGMRES.
- {doc}`../getting-started/device-selection` — `PYOPENCL_CTX`, Native-C CPU
  (`backend="loopty-c"`), and out-of-core streaming.
