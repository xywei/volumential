# Dual-Space Multilevel Kernel-Splitting (DMK) solver

Volumential includes a boxtree-native **Dual-Space Multilevel Kernel-Splitting
(DMK)** package ({mod}`volumential.dmk`) built around tensor-product proxy
representations and portable transformed {mod}`loopy` kernels that run on both
OpenCL CPUs and GPUs.

Unlike classical spherical/Taylor multipole FMMs, DMK splits a Green's function
into a hierarchy of smooth Gaussian-windowed difference kernels diagonalized in
plane-wave space plus a short-range local residual.  That tensor-product
structure maps directly onto Volumential's 2:1 graded boxtrees and extends
uniformly beyond scalar Laplace to **Yukawa**, **Stokes**, **Helmholtz**, and
3D dyadic **Maxwell**.

## Mathematical overview

Given a free-space Green's function $G(\mathbf{r})$ and a sequence of dyadic
splitting widths $\sigma_0 > \sigma_1 > \dots > \sigma_{L}$ tied to tree levels
$\ell = 0, \dots, L$ (with $\sigma_\ell \propto b_\ell = b_0 2^{-\ell}$), DMK
decomposes

$$
G(\mathbf{r})
= W_{\sigma_0}(\mathbf{r})
+ \sum_{\ell=0}^{L-1} \underbrace{\bigl(W_{\sigma_{\ell+1}}(\mathbf{r}) - W_{\sigma_\ell}(\mathbf{r})\bigr)}_{D_\ell(\mathbf{r})}
+ G_{\mathrm{local}}(\mathbf{r}; \sigma_L).
$$

- **Root smooth kernel** $W_{\sigma_0}$: smoothly windowed at the domain
  diameter $r_{\mathrm{trunc}}$ so its Fourier symbol is entire, finite at
  $\mathbf{k} = \mathbf{0}$, and super-exponentially decaying.
- **Level-$\ell$ difference kernels** $D_\ell$: band-limited and spatially
  compact, applied only between colleague boxes at level $\ell$ (where at least
  one box is non-leaf on 2:1 graded adaptive trees) as diagonal plane-wave
  multiplications with 1D factored shift tables.
- **Leaf local residual** $G_{\mathrm{local}}(\mathbf{r}; \sigma_{\max(\ell_t, \ell_s)})$:
  rapidly decaying ($\le \varepsilon$ outside List 1), evaluated only on
  touching leaf pairs (List 1).

On a **2:1 graded adaptive boxtree**, every non-List-1 pair of leaves $(A, B)$
interacts at the finest level $s$ where their ancestors are colleagues and
receives $W_{\sigma_s}$ (which equals $G$ to precision $\varepsilon$ for
$\operatorname{dist}(A, B) \ge b_s$), while every List 1 pair receives
$W_{\sigma_{\max(\ell_A, \ell_B)}}$ from the smooth pass and completes exact
telescoping in Stage 7.

## Supported DMK kernel families

| Class | Dim | PDE solved | Shape `(n_out, n_in)` | Dtype |
| --- | --- | --- | --- | --- |
| {class}`~volumential.dmk.kernels.LaplaceDMKKernel` | 2, 3 | $-\Delta u = f$ | `(1, 1)` | `float64` |
| {class}`~volumential.dmk.kernels.YukawaDMKKernel` | 2, 3 | $(-\Delta + \lambda^2) u = f$ | `(1, 1)` | `float64` |
| {class}`~volumential.dmk.kernels.StokesDMKKernel` | 2, 3 | $-\Delta \mathbf{u} + \nabla p = \mathbf{f},\;\nabla\cdot\mathbf{u}=0$ | `(d, d)` | `float64` |
| {class}`~volumential.dmk.kernels.HelmholtzDMKKernel` | 2, 3 | $(-\Delta - k^2) u = f$ | `(1, 1)` | `complex128` |
| {class}`~volumential.dmk.kernels.MaxwellDMKKernel` | 3 | $\nabla \times \nabla \times \mathbf{E} - k^2 \mathbf{E} = k^2 \mathbf{J}$ (electric dyadic) | `(3, 3)` | `complex128` |

Every kernel implements:
- `eval_free_space(dx)` — free-space Green's function $G$,
- `eval_local_residual(dx, sigma)` — short-range local residual $G_{\mathrm{local}}$,
- `eval_smooth(dx, sigma)` — smooth part $W_\sigma$ stably down to $\mathbf{r} = \mathbf{0}$,
- `eval_diff_fourier(k_grid, sigma_fine, sigma_coarse)` — difference symbol $\hat{D}_\ell$,
- `eval_root_fourier(k_grid, sigma_root, r_trunc)` — smoothly truncated root symbol.

Multilevel parameters ($\sigma_\ell$, plane-wave grid counts/spacings, and
proxy order) are selected automatically by
{func}`~volumential.dmk.splitting.select_dmk_parameters`.

## Portable transformed Loopy execution

All heavy tensor-product stages of {class}`~volumential.dmk.solver.DMKBoxTreeSolver`
run on the OpenCL device using compiled {mod}`loopy` kernels from
{mod}`volumential.dmk.loopy_kernels` with explicit CPU and GPU loop transforms
(`transform="auto" | "cpu" | "gpu"`):

- **P2Proxy / Proxy2P / Proxy2PW / PW2Proxy / Upward & Downward M2M–L2L**:
  factored 1D axis contractions via {func}`~volumential.dmk.loopy_kernels.tensor_contract_nd`
  and {func}`~volumential.dmk.loopy_kernels.contract_axis`.
- **Plane-wave colleague translation (root + levels $0 \dots L-1$)**:
  {func}`~volumential.dmk.loopy_kernels.pw_colleague_translate` with 1D shift tables and
  channel matrix-vector products for scalar (`1x1`), Stokes (`2x2`/`3x3`), and
  Maxwell (`3x3`) symbols.
- **Volume-integral List 1**: fused canonical-orbit kernel via
  {func}`~volumential.wranglers.list1_gemm.execute_list1_loopy`.

Compiled executors are shared weakly per OpenCL context via
{class}`~volumential.dmk.loopy_kernels.DMKExecutorCache`, so creating multiple solvers in the
same context reuses compiled binaries without retaining dead contexts.

## Quickstart 1: Multi-kernel boxtree DMK

```python
import numpy as np
import pyopencl as cl
from volumential.dmk import (
    DMKBoxTreeSolver,
    StokesDMKKernel,
    select_dmk_parameters,
)
from volumential.meshgen import MeshGen3D, build_geometry_info

ctx = cl.create_some_context(interactive=False)
queue = cl.CommandQueue(ctx)

mesh = MeshGen3D(q_order=3, nlevels=3, a=-0.5, b=0.5, queue=queue)
_, _, tree, trav = build_geometry_info(ctx, queue, 3, 3, mesh, a=-0.5, b=0.5)

kernel = StokesDMKKernel(3)
max_lev = int(np.max(tree.box_levels.get(queue)))
plan = select_dmk_parameters(3, kernel, float(tree.root_extent), max_lev, eps=1e-7)

solver = DMKBoxTreeSolver(queue, tree, kernel, plan, trav=trav, q_order=3)
forces = np.random.default_rng(0).standard_normal((3, tree.nsources))
velocity = solver.evaluate(forces, in_tree_order=True, transform="auto")
```

Switching kernels in this 3D example:
- **3D vector/dyadic (`MaxwellDMKKernel(k=2.5)`)**: keep the 3D mesh, plan
  dimension `3`, and `(3, tree.nsources)` input shape, using `complex128`
  inputs.
- **3D scalar (`LaplaceDMKKernel(3)`, `YukawaDMKKernel(3, lam=2.0)`,
  `HelmholtzDMKKernel(3, k=3.0)`)**: pass a 1D input array of shape
  `(tree.nsources,)` (with `complex128` dtype for Helmholtz).
- **2D kernels (`LaplaceDMKKernel(2)`, `YukawaDMKKernel(2, ...)`,
  `StokesDMKKernel(2)`, `HelmholtzDMKKernel(2, ...)`)**: switch `MeshGen3D` to
  `MeshGen2D`, pass `dim=2` to `build_geometry_info` and
  `select_dmk_parameters`, and use shape `(tree.nsources,)` for scalar kernels
  or `(2, tree.nsources)` for 2D Stokes.

## Quickstart 2: Volume-integral DMK with precomputed List 1 tables

For a volume potential $u(\mathbf{x}) = \int_\Omega G(\mathbf{x}-\mathbf{y}) f(\mathbf{y})\,d\mathbf{y}$
on a Volumential mesh, {class}`~volumential.dmk.volume_list1.VolumeDMKList1Evaluator` and
{func}`~volumential.dmk.volume_list1.make_volume_dmk_solver` bridge Volumential's existing
symmetry-reduced {class}`~volumential.nearfield_potential_table.NearFieldInteractionTable`
tables (single-table Laplace, per-level Duffy tables, or windowed RKE tables)
directly into `DMKBoxTreeSolver`:

```python
import numpy as np
import pyopencl as cl
from volumential.dmk import LaplaceDMKKernel, make_volume_dmk_solver
from volumential.meshgen import MeshGen2D, build_geometry_info
from volumential.table_manager import NearFieldInteractionTableManager

ctx = cl.create_some_context(interactive=False)
queue = cl.CommandQueue(ctx)

q_order, n_levels = 5, 4
mesh = MeshGen2D(q_order, n_levels, a=-0.5, b=0.5, queue=queue)
pts = mesh.get_q_points()
q_weights = mesh.get_q_weights()
r2 = np.sum(pts * pts, axis=1)
f_src = (4.0 * 120.0 - 4.0 * 120.0**2 * r2) * np.exp(-120.0 * r2)

_, _, tree, trav = build_geometry_info(ctx, queue, 2, q_order, mesh, a=-0.5, b=0.5)
with NearFieldInteractionTableManager("nft_lap2d.sqlite", root_extent=2.0, queue=queue) as tm:
    nftable, _ = tm.get_table(2, "Laplace", q_order, queue=queue)

solver = make_volume_dmk_solver(
    queue, tree, trav, LaplaceDMKKernel(2), nftable, eps=1e-9, quad_order=q_order
)
pot = solver.evaluate(f_src, q_weights=q_weights)
```

### How List 1 table fusion works

Because Gauss–Legendre weights $w_s$ and isotropic smooth kernels
$W_\sigma(\|\mathbf{x}_t - \mathbf{y}_s\|)$ share the full hyperoctahedral
symmetry ($D_4$ in 2D, $O_h$ in 3D) of `NearFieldInteractionTable`,
{class}`~volumential.dmk.volume_list1.VolumeDMKList1Evaluator` precomputes fused
canonical-orbit matrices once per active leaf level:

$$
\tilde{M}^{\mathrm{DMK}}_{\ell_s, c_0}[s, t]
= \frac{T^{(G)}_{\ell_s, c_0}[s, t]}{w_s}
  - W_{\sigma_{\max(\ell_t, \ell_s)}}(\mathbf{x}_t - \mathbf{y}_s).
$$

At evaluation time, Stage 7 executes a single device-resident Loopy
canonical-orbit pass accumulating $\tilde{M}^{\mathrm{DMK}} (w f)$ in place.
The discrete smooth point-sum on List 1 cancels to machine precision even at
small $q$, reproducing the exact volume-integral discretization of
{class}`~volumential.wranglers.sumpy_backend.FPNDSumpyExpansionWrangler`
(including 2:1 graded adaptive trees and per-level or windowed RKE tables for
Yukawa and Helmholtz).

## Comparing DMK against `FPNDSumpyExpansionWrangler`

Use `scripts/benchmark_dmk_vs_sumpy.py` to measure cold/warm timing and
accuracy side-by-side on your own CPU or GPU device:

```bash
PYOPENCL_CTX=portable:0 python scripts/benchmark_dmk_vs_sumpy.py \
  --dim 2 --q-order 4 --n-levels 6 --eps 1e-7 --m-order 14 \
  --device-class cpu --transform cpu
```

Practical trade-offs to keep in mind:
- **Cold start / kernel compilation**: DMK's fixed set of tensor-product Loopy
  kernels compiles much faster than high-order symbolic multipole kernels
  (especially in 3D).
- **Kernel breadth**: DMK natively supports vector/dyadic Stokes and 3D Maxwell
  with the same plane-wave engine.
- **Warm 3D throughput**: for repeated high-throughput 3D Laplace solves on a
  fixed tree, `FPNDSumpyExpansionWrangler` can still be faster warm than the
  current full-cube plane-wave colleague loop (which does not yet exploit
  Hermitian half-space symmetry).

See {ref}`examples/dmk_multikernel.py <dmk-multikernel-example>` for a complete
runnable demonstration of all five kernel families and volume-integral DMK.
