# Far-field engine selection and consolidation

Volumential ships multiple far-field algorithms spanning static elliptic PDEs,
screened potentials, oscillatory wave equations, vector PDE systems, and
arbitrary symbolic kernels.  Rather than requiring users to choose manually
among overlapping backends, {mod}`volumential.fmm.engine_selection` provides a
single deterministic selection rule
({func}`~volumential.fmm.engine_selection.select_far_field_engine`) backed by a
canonical registry ({data}`~volumential.fmm.engine_selection.ENGINE_REGISTRY`).

## Quickstart

```python
from volumential.fmm.engine_selection import (
    ENGINE_REGISTRY,
    format_engine_table,
    select_far_field_engine,
)

# 3D Laplace on CPU at 1e-9 accuracy
choice = select_far_field_engine("laplace", dim=3, tol=1e-9, target="cpu")
print(choice.engine, choice.status, choice.entry_point)
print(choice.rationale)
print(choice.config_hints)

# Table-free 3D Yukawa without building a List 1 Duffy table
tf_choice = select_far_field_engine(
    "yukawa", dim=3, tol=1e-6, kh=2.0, table_free=True
)
print(tf_choice.engine)  # "box_dmk"

# High-frequency 3D Helmholtz (kH = 12)
hf_choice = select_far_field_engine("helmholtz", dim=3, tol=1e-6, kh=12.0)
print(hf_choice.engine, hf_choice.status)  # "wideband_clenshaw", "experimental"

# Restrict to production/legacy engines only
prod_choice = select_far_field_engine(
    "helmholtz", dim=3, tol=1e-6, kh=12.0, allow_experimental=False
)
print(prod_choice.engine, prod_choice.fallback_chain)
```

You can also pass a {mod}`sumpy` kernel instance (such as `LaplaceKernel(3)` or
`AxisTargetDerivative(0, LaplaceKernel(3))`) or a {mod}`volumential.dmk` kernel
instance directly as the `kernel` argument.

## Canonical engine registry

Every far-field engine in Volumential is assigned one explicit lifecycle tier:

- **`production`**: Recommended default engines with full uniform and
  2:1-balanced adaptive tree support on both CPU (`loopty-c` / OpenCL) and GPU
  (OpenCL / CUDA via Loopty).  For 3D Laplace and Yukawa volume potentials,
  **`exp_m2l`** / **`taylor_m2l`** (with Wave-14d PDE recurrences and
  PDE-conforming or $O(q^4)$ factored List 1) and table-free **`box_dmk`** are
  the primary production paths.  On the CPU, the Native-C List 1 of these
  engines shares matrix products between mirrored neighbours
  ({ref}`pde-conforming-list1-fold`).
- **`experimental`**: Specialized high-frequency engines (`wideband_clenshaw`
  and `directional_parabolic`) targeted at super-wavelength ($kH \ge 4$) wave
  regimes.  **Important caveats**:
  - On CPU, `wideband_clenshaw` currently incurs Python per-box loop overhead,
    unoptimized CPU near-field evaluation, and high memory consumption at large
    box counts; similarly, the 4-stage device-resident tree traversal
    (`volumential._runtime.traversal`) is **experimental on CPU** (prefer
    host-side `NativeFMMPlan` / `implicit_morton` on CPU and reserve
    device-resident tree traversal for GPU runs).
  - `directional_parabolic` is a **research prototype and is NOT recommended
    for production high-frequency Helmholtz**: its $(p+1)^2$ shifted-PDE
    envelope basis uses 2.3×–3.2× more modes and 5×–10× more dense M2L FLOPs
    than per-cone SVD or Engquist–Ying proxy-ID, hits a collocation
    conditioning floor above `1e-12`, and carries unoptimized CPU box-loop /
    near-field overhead.  `select_far_field_engine` never selects it as a
    default recommendation.
  - Pass `allow_experimental=False` to exclude all experimental engines
    automatically.
- **`legacy`**: External or symbolic compatibility backends (`pyfmmlib`,
  `sumpy`, `flatiron_fmm`) maintained for interoperability, external baselines,
  distinct-target traversals, and {mod}`pytential` workflows.

| Engine | Status | Module | Dims | Targets | Adaptive | Table-free | Default fallback |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `exp_m2l` | `production` | `volumential.fmm.exp_m2l` | 3D | CPU, GPU | yes | no | `taylor_m2l` |
| `taylor_m2l` | `production` | `volumential.fmm.taylor_m2l` | 1D/2D/3D | CPU, GPU | yes | no | `orthonormal_pde_m2l` |
| `orthonormal_pde_m2l` | `production` | `volumential.fmm.taylor_m2l` (`basis="legendre"`) | 1D/2D/3D | CPU, GPU | yes | no | `taylor_m2l` |
| `box_dmk` | `production` | `volumential.dmk.box_dmk` | 2D/3D | CPU, GPU | yes | yes | `taylor_m2l` |
| `dmk` | `production` | `volumential.dmk.solver` | 2D/3D | CPU, GPU | yes | no | `sumpy` |
| `wideband_clenshaw` | `experimental` | `volumential.fmm.wideband_fmm` | 2D/3D | CPU, GPU | yes | yes | `orthonormal_pde_m2l` |
| `directional_parabolic` | `experimental` | `volumential.fmm.directional_fmm` | 2D/3D | CPU | no | yes | `orthonormal_pde_m2l` |
| `pyfmmlib` | `legacy` | `volumential.fmm.fmmlib` | 2D/3D | CPU | yes | no | `sumpy` |
| `sumpy` | `legacy` | `volumential.fmm.sumpy` | 1D/2D/3D | CPU, GPU | yes | no | — |
| `flatiron_fmm` | `legacy` | `volumential.fmm.flatiron` | 2D/3D | CPU | yes | no | `taylor_m2l` |

## Consolidation decision rules

{func}`~volumential.fmm.engine_selection.select_far_field_engine` applies the
following deterministic rules in order:

1. **Table-free volume potentials (`table_free=True`)**:
   Routes 2D and 3D Laplace and Yukawa problems directly to **`box_dmk`**,
   eliminating $q^d \times q^d$ List 1 Duffy table assembly via separable
   Sum-of-Gaussians sweeps and a heat-semigroup tail correction.
2. **3D Laplace and weakly/moderately screened 3D Yukawa**:
   Routes to **`exp_m2l`** (6-cone real spherical-harmonic / modified
   spherical-Bessel plane-wave M2L with CGR99 merge-and-shift, $B_3$
   Walsh–Hadamard / $O(p^3)$ RSR M2M/L2L, and PDE-conforming List 1), with
   `taylor_m2l`, `orthonormal_pde_m2l`, and `box_dmk` in the fallback chain.
   At high accuracy (`tol <= 1e-10`) or moderate-to-strong screening
   ($\kappa H \ge 4.0$) for Yukawa, routes to **`orthonormal_pde_m2l`**
   ($\kappa_2(Q) = 1$) for unconditional basis conditioning.
3. **1D and 2D Laplace/Yukawa, Biharmonic, Stokes, and static Navier**:
   Routes to **`taylor_m2l`** (`m2l_mode="monomial_exp"` for 1D Yukawa, 2D
   Laplace/Yukawa, and 3D Biharmonic via symbolic $-\partial_\lambda$ lifting;
   universal parity-blocked `m2l_mode="svd"` for 2D Biharmonic, Stokes, and
   static Navier), switching automatically to **`orthonormal_pde_m2l`** when
   `tol <= 1e-10`.
4. **Non-classical constant-coefficient PDEs**:
   Routes `polyharmonic`, `convection_diffusion`, and `anisotropic_elliptic`
   kernels directly to **`orthonormal_pde_m2l`**, which builds a
   reflection-parity-blocked orthonormal Legendre PDE nullspace
   ($\kappa_2(Q) = 1$) and applies $L^2(B^d)$ affine-gauge recurrences when
   exact symmetry applies.
5. **Oscillatory wave equations (Helmholtz, 3D Maxwell, 3D elastodynamics)**:
   Partitioned by dimensionless electrical box size $kH$:
   - **Low frequency ($kH < 1.0$)**: **`taylor_m2l`** for Helmholtz (or
     **`dmk`** for 3D Maxwell; **`orthonormal_pde_m2l`** when `tol <= 1e-10`).
   - **Intermediate frequency ($1.0 \le kH < 4.0$)**:
     **`orthonormal_pde_m2l`** with resonance-free 2-shell collocation and
     unit condition number for Helmholtz/Navier (**`dmk`** for 3D Maxwell).
   - **Wideband & high frequency ($kH \ge 4.0$)**: **`wideband_clenshaw`**
     (zero-table L1-resident Clenshaw $T_L$ M2L, compact `pswf0` spherical
     interpolation, symbolic polarization compression, and a closed-form
     $j_n(kH/2)$ bridge to sub-wavelength Legendre levels).  When
     `allow_experimental=False`, falls back to `pyfmmlib` (CPU, $kH \ge 8$) or
     `orthonormal_pde_m2l` / `dmk` / `sumpy`.
6. **Strongly screened Yukawa ($\kappa H \ge 8.0$)**:
   Routes to **`orthonormal_pde_m2l`** (`production`, $\kappa_2(Q) = 1$) across
   CPU, GPU, uniform, and adaptive trees (`directional_parabolic` remains
   registered as an `experimental` research prototype only).
7. **Arbitrary symbolic kernels (`custom`)**:
   Routes to **`taylor_m2l`** (`m2l_mode="svd"`) or **`orthonormal_pde_m2l`**
   at high accuracy, with **`sumpy`** as the universal symbolic fallback.

## Choosing between `legacy` wranglers and native engines

Use **`sumpy`** (`FPNDSumpyExpansionWrangler`) when you need automatic
distinct-target interpolation inside `drive_volume_fmm` or tight
{mod}`pytential` symbolic expression integration; use **`pyfmmlib`**
(`FPNDFMMLibExpansionWrangler`) only with a verified OpenMP build for legacy
coincident-tree CPU Helmholtz comparisons; use **`flatiron_fmm`** for external
Flatiron `fmm2dpy`/`fmm3dpy` interoperability and baseline verification.  For
all new workloads, start from {func}`~volumential.fmm.engine_selection.select_far_field_engine`.

## Related

- {doc}`near-field-selection` chooses the near-field (List 1) method.
- {doc}`choosing-a-wrangler` — operational notes on `sumpy`, `pyfmmlib`, and
  Flatiron wranglers, plus cold vs. warm solve accounting.
- {doc}`directional-m2l` — mathematical details of `TaylorM2L` and `ExpM2L`.
- {doc}`dmk-solver` — DMK and table-free Box-DMK workflows.
- {doc}`supported-kernels` — kernel support matrix and validation tiers.
