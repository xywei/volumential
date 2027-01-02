# Dual-Space Multilevel Kernel-Splitting (DMK) solver

Volumential includes a boxtree-native **Dual-Space Multilevel Kernel-Splitting
(DMK)** package ({mod}`volumential.dmk`) built around tensor-product proxy
representations and statically checked {mod}`loopty` kernels that run on both
Native-C CPUs (`backend="loopty-c"`) and OpenCL CPUs/GPUs (`backend="opencl"`).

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

## Portable Loopty CPU/GPU execution

All heavy tensor-product stages of {class}`~volumential.dmk.solver.DMKBoxTreeSolver`
run via compiled {mod}`loopty` kernels from {mod}`volumential.dmk.ops` with
statically checked Native-C (`backend="loopty-c"`) and OpenCL CPU/GPU
(`backend="opencl"`, `transform="auto" | "cpu" | "gpu"`) schedules:

- **P2Proxy / Proxy2P / Proxy2PW / PW2Proxy / Upward & Downward M2M–L2L**:
  factored 1D axis contractions via `tensor_contract_nd`
  and `contract_axis` (in `volumential._runtime.tensor_ops`).
- **Plane-wave colleague translation (root + levels $0 \dots L-1$)**:
  {func}`~volumential.dmk.ops.pw_directional_colleague_translate`
  (1D factored directional shifts on complete non-leaf lattice levels, with
  Hermitian half-space symmetry for real even-symbol kernels) and
  {func}`~volumential.dmk.ops.pw_colleague_translate` (general count-free CSR
  fallback for mixed/sparse adaptive levels) supporting scalar (`1x1`),
  Stokes (`2x2`/`3x3`), and Maxwell (`3x3`) symbols.
- **Volume-integral List 1**: fused canonical-orbit kernel via
  {func}`~volumential.tables.list1.execute_list1_loopy`, or table-free
  Box-DMK Sum-of-Gaussians sweeps and Laplacian tail correction via
  {func}`~volumential.dmk.ops.box_dmk_directional_sog`,
  {func}`~volumential.dmk.ops.box_dmk_csr_sog`, and
  {func}`~volumential.dmk.ops.box_dmk_apply_laplacian_tail`.

Compiled OpenCL binaries are shared weakly per OpenCL context inside ``loopty``'s
context cache and launched directly via ``Schedule.launch(..., auto_events=True)``,
so creating multiple solvers in the same context reuses compiled binaries without
retaining dead contexts. See {doc}`../design-notes/loopty-kernels` for a guide
to the Loopty type annotations and CPU/GPU schedule builders used across
these kernels.

### Memory scaling and device workspace control

{class}`~volumential.dmk.solver.DMKBoxTreeSolver` minimizes device memory
footprint so large 3D problems fit comfortably on GPU:

- **Non-leaf-only proxy storage**: persistent `proxy_q` / `proxy_u` buffers are
  allocated only for non-leaf boxes (plus root box `0` and any coarse adaptive
  leaf active in a Rule-B difference level), cutting proxy memory by
  $\approx 8\times$ in 3D ($\approx 4\times$ in 2D) on uniform trees.
- **Fused streamed `Leaf2Parent` / `Parent2Leaf`**: leaf charges contract
  directly into parent proxy slots (and parent proxy potentials contract
  directly back to leaf quadrature nodes) in bounded chunks without ever
  materializing leaf proxy expansions.
- **Slab- and chunk-bounded plane-wave passes + pooled temporaries**:
  temporary leaf chunks and Stage 4 plane-wave slabs/chunks are capped by
  `max_workspace_bytes` (default 256 MiB) and allocated from a per-solver
  `pyopencl.tools.MemoryPool`. Inspect persistent proxy usage with
  `solver.proxy_memory_bytes` and release idle pooled blocks with
  `solver.free_workspace()`.

## Quickstart 1: Multi-kernel boxtree DMK

```python
import numpy as np
import pyopencl as cl
from volumential import create_fp64_context
from volumential.dmk import (
    DMKBoxTreeSolver,
    StokesDMKKernel,
    select_dmk_parameters,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

mesh = MeshGen3D(q_order=3, nlevels=3, a=-0.5, b=0.5, queue=queue)
_, _, tree, trav = build_geometry_info(ctx, queue, 3, 3, mesh)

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
symmetry-reduced {class}`~volumential.tables.table.NearFieldInteractionTable`
tables (single-table Laplace, per-level Duffy tables, or windowed RKE tables)
directly into `DMKBoxTreeSolver`:

```python
import numpy as np
import pyopencl as cl
from volumential import create_fp64_context
from volumential.dmk import LaplaceDMKKernel, make_volume_dmk_solver
from volumential.mesh.meshgen import MeshGen2D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

q_order, n_levels = 5, 4
mesh = MeshGen2D(q_order=q_order, nlevels=n_levels, a=-0.5, b=0.5, queue=queue)
pts = mesh.get_q_points()
q_weights = mesh.get_q_weights()
r2 = np.sum(pts * pts, axis=1)
f_src = (4.0 * 120.0 - 4.0 * 120.0**2 * r2) * np.exp(-120.0 * r2)

_, _, tree, trav = build_geometry_info(ctx, queue, 2, q_order, mesh)
with NearFieldInteractionTableManager("nft_lap2d.sqlite", root_extent=1.0, queue=queue) as tm:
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

At evaluation time, Stage 7 executes a single device-resident Loopty
canonical-orbit pass accumulating $\tilde{M}^{\mathrm{DMK}} (w f)$ in place.
The discrete smooth point-sum on List 1 cancels to machine precision even at
small $q$, reproducing the exact volume-integral discretization of
{class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`
(including 2:1 graded adaptive trees and per-level or windowed RKE tables for
Yukawa and Helmholtz).

## Quickstart 3: Table-free Box-DMK (Laplace and Yukawa)

For 2D and 3D Laplace and Yukawa volume potentials — especially at high
polynomial order $q$ in 3D (e.g. $q = 4, 6, 8$), where building a dense
$q^3 \times q^3$ Duffy table is expensive —
{func}`~volumential.dmk.box_dmk.make_box_dmk_solver` and
{class}`~volumential.dmk.box_dmk.BoxDMKLocalEvaluator` eliminate the near-field
table completely:

```python
import numpy as np
import pyopencl as cl
from volumential import create_fp64_context
from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info

ctx = create_fp64_context()
queue = cl.CommandQueue(ctx)

q_order, n_levels = 6, 3
mesh = MeshGen3D(q_order=q_order, nlevels=n_levels, a=-0.5, b=0.5, queue=queue)
pts = mesh.get_q_points()
q_weights = mesh.get_q_weights()
r2 = np.sum(pts * pts, axis=1)
f_src = -(4.0 * 55.0**2 * r2 - 6.0 * 55.0) * np.exp(-55.0 * r2)

_, _, tree, _ = build_geometry_info(ctx, queue, 3, q_order, mesh)
solver = make_box_dmk_solver(
    queue, tree, LaplaceDMKKernel(3), eps=1e-7, q_order=q_order
)
pot = solver.evaluate(f_src, q_weights=q_weights)
```

Box-DMK combines three ingredients on both uniform and 2:1 graded adaptive
boxtrees:

1. **Exact 1D polynomial-to-proxy smooth projection**
   (`DMKBoxTreeSolver(..., volume_projection=True)`): projects each leaf box's
   degree-$(q-1)$ Gauss–Legendre Lagrange interpolant analytically onto the
   Chebyshev proxy basis, so Stages 1–6 integrate $W_\sigma$ over every box
   without needing a $-W_\sigma$ List 1 subtraction.
2. **Separable Sum-of-Gaussians (SOG) local sweeps**: splits
   $G_{\mathrm{local}}(r; \sigma) = (4\pi)^{-d/2}\int_0^{\sigma^2/2} t^{-d/2} e^{-\lambda^2 t - r^2/(4t)}\,dt$
   at $t_{\min}$ into $M$ separable Gaussians whose 1D $q \times q$ box-integral
   matrices precompute in milliseconds and run as $O(M d q^{d+1})$ directional
   (uniform) or CSR separable (2:1 adaptive) Loopty sweeps.
3. **Precomputed heat-semigroup asymptotic tail correction**: evaluates the
   short-time self-box tail $t \in (0, t_{\min}]$ analytically via
   $\sum_{n=0}^{N} \gamma_n(t_{\min}, \lambda) (\Delta^n f)$ on device using
   the exact 1D second-derivative matrix $D_2$.

## Under the hood: DMK and Box-DMK Loopty kernels

All 16 DMK-specific kernels live in {mod}`volumential.dmk.ops` as polymorphic
{mod}`loopty` `@kernel` definitions with statically checked Native-C and OpenCL
CPU/GPU schedules (see {doc}`../design-notes/loopty-kernels` for the type and
schedule vocabulary).

### Separable 3-point plane-wave shift and fused Fourier symbol

On complete non-leaf Cartesian lattice levels, the $3^d$-colleague plane-wave
translation factors into $d$ sequential 1D 3-point sweeps (`self`, `-1`, `+1`)
costing $O(d \, M_{\mathrm{pw}})$ per box instead of $O(3^d \, M_{\mathrm{pw}})$.
Pre-splitting sentinel `-1` boundary indices into `(nbr_minus, has_minus)` and
`(nbr_plus, has_plus)` (via `split_optional_index_kernel`) keeps every gather
statically in bounds (`Fin[n_boxes]`). Intermediate axes apply
`pw_axis_shift_kernel`, while the final axis fuses the 3-point shift with the
scalar or matrix/dyadic Fourier symbol multiplication in
`pw_axis_shift_symbol_kernel`:

```{literalinclude} ../../../volumential/dmk/ops/_kernels_pw.py
:language: python
:pyobject: pw_axis_shift_kernel
:caption: volumential/dmk/ops/_kernels_pw.py — pw_axis_shift_kernel
```

```{literalinclude} ../../../volumential/dmk/ops/_kernels_pw.py
:language: python
:pyobject: pw_axis_shift_symbol_kernel
:caption: volumential/dmk/ops/_kernels_pw.py — pw_axis_shift_symbol_kernel
```

### Count-free Ragged CSR colleague plane-wave translation

On sparse or mixed 2:1-graded adaptive levels where a full Cartesian lattice
does not exist, {func}`~volumential.dmk.ops.pw_colleague_translate` falls back
to count-free `Ragged["pairs"]` CSR colleague translation supporting both
scalar (`1x1`) and dyadic (`n_out x n_in` Stokes/Maxwell) symbols in 2D
(`pw_colleague_translate_2d_kernel`, shown below) and 3D
(`pw_colleague_translate_3d_kernel`):

```{literalinclude} ../../../volumential/dmk/ops/_kernels_pw.py
:language: python
:pyobject: pw_colleague_translate_2d_kernel
:caption: volumential/dmk/ops/_kernels_pw.py — pw_colleague_translate_2d_kernel
```

### Table-free Box-DMK Sum-of-Gaussians (SOG) separable sweep

Box-DMK approximates the local residual as a sum of $M$ separable Gaussians,

$$
G_{\mathrm{local}}(\mathbf{r}; \sigma)
\approx \sum_{m=1}^{M} c_m \prod_{a=1}^{d} \exp\!\bigl(-r_a^2 / (4 t_m)\bigr),
$$

so the $d$-dimensional List 1 volume integral over touching neighbors factors
into $d$ 1D $q \times q$ contractions (`a0`, `am`, `ap`) per Gaussian mode $m$.
On uniform trees, `box_dmk_sog_sweep_first_kernel` broadcasts the source tensor
across $m$ along the first axis, `box_dmk_sog_sweep_mid_kernel` sweeps
intermediate axes (in 3D), and `box_dmk_sog_reduce_kernel` fuses the final-axis
3-neighbor sweep with the weighted reduction over $m$:

```{literalinclude} ../../../volumential/dmk/ops/_kernels_sog.py
:language: python
:pyobject: box_dmk_sog_sweep_first_kernel
:caption: volumential/dmk/ops/_kernels_sog.py — box_dmk_sog_sweep_first_kernel
```

```{literalinclude} ../../../volumential/dmk/ops/_kernels_sog.py
:language: python
:pyobject: box_dmk_sog_reduce_kernel
:caption: volumential/dmk/ops/_kernels_sog.py — box_dmk_sog_reduce_kernel
```

On 2:1-graded adaptive trees, {func}`~volumential.dmk.ops.box_dmk_csr_sog` runs
the same $O(M d q^{d+1})$ separable factorization over adaptive List 1 pairs
using `box_dmk_csr_sog_axis_first_kernel`, `box_dmk_csr_sog_axis_mid_kernel`,
and count-free `Ragged["pairs"]` `box_dmk_csr_sog_reduce_kernel`.

### Fused Taylor-series leaf Laplacian

The short-time self-box heat-semigroup tail $t \in (0, t_{\min}]$ is evaluated
analytically as $u \mathrel{+}= \sum_{n=0}^{N} \gamma_n \Delta^n f$ using the
exact 1D second-derivative matrix `d2` on each leaf's $q^d$ tensor grid. The
first iteration (`box_dmk_laplacian_2d_self_kernel` in 2D, shown below, and
`box_dmk_laplacian_3d_self_kernel` in 3D) fuses the zeroth-order self term
$\gamma_0 f$ with $\gamma_1 \Delta f$; subsequent orders iterate
`box_dmk_laplacian_2d_step_kernel` / `box_dmk_laplacian_3d_step_kernel`
(with `box_dmk_scaled_add_kernel` handling $N = 0$):

```{literalinclude} ../../../volumential/dmk/ops/_kernels_sog.py
:language: python
:pyobject: box_dmk_laplacian_2d_self_kernel
:caption: volumential/dmk/ops/_kernels_sog.py — box_dmk_laplacian_2d_self_kernel
```

## DMK backend comparison and Flatiron integration

Volumential provides four DMK volume-potential backends sharing the same
{class}`~volumential.source.VolumePotentialSource` interface (which accepts
{mod}`sumpy` kernel objects such as `LaplaceKernel`, `YukawaKernel`, and
`HelmholtzKernel`), alongside richer standalone solver APIs:

| `backend=` name | Module / factory | Near-field table | Symbolic `VolumePotentialSource` support | Additional standalone solver features | Execution & external library |
| --- | --- | --- | --- | --- | --- |
| `"dmk"` | {func}`~volumential.dmk.volume_list1.make_volume_dmk_solver` | Required (List 1) | 2D/3D `LaplaceKernel`, `YukawaKernel`, and real-wavenumber `HelmholtzKernel` ($k > 0$) scalar potentials | Stokes and 3D dyadic Maxwell via {class}`~volumential.dmk.solver.DMKBoxTreeSolver` | Built-in OpenCL CPU/GPU (``loopty``) |
| `"box_dmk"` | {func}`~volumential.dmk.box_dmk.make_box_dmk_solver` | None (table-free) | 2D/3D `LaplaceKernel` and `YukawaKernel` scalar potentials | Direct uniform/adaptive tree evaluation | Built-in OpenCL CPU/GPU (``loopty``) |
| `"pydmk"` / `"flatiron_pdmk"` | {func}`~volumential.dmk.pydmk_backend.make_pydmk_volume_solver` | Required (List 1) | 2D/3D `LaplaceKernel` and `YukawaKernel` scalar potentials | Particle mode ({class}`~volumential.dmk.pydmk_backend.PyDMKParticleSolver`): $\sqrt{-\Delta}$, potential + gradient, 3D Stokeslet/Stresslet/Laplace dipole | Optional Flatiron ``dmk`` 1.0.0 (``libdmk``; CPU or 3D GPU, persistent tree reuse, automatic $[0, 1)^d$ rescaling) |
| `"flatiron_bdmk"` / `"bdmk"` | {func}`~volumential.dmk.flatiron_bdmk.make_flatiron_bdmk_solver` | None (table-free) | 2D/3D `LaplaceKernel` and `YukawaKernel` scalar potentials and first-order target gradients (`sym.grad`) | {class}`~volumential.dmk.flatiron_bdmk.FlatironBoxDMKSolver`: $\sqrt{-\Delta}$, Hessians (`ifpgh=3`), multi-RHS, off-grid targets (`ifpghtarg`) | Optional Flatiron ``BoxDMK`` (``libboxdmk`` via typed ``@loopty.foreign`` FFI) |

### Configuring `DMK_LIB` and `BOXDMK_LIB`

Both Flatiron backends are optional and loaded dynamically at runtime:

- **Flatiron ``dmk`` 1.0.0 (``"pydmk"`` / ``"flatiron_pdmk"``)**: install the
  Python bindings from `flatironinstitute/dmk` (putting `bindings/python` on
  `PYTHONPATH` or installing via `pip`) and point `DMK_LIB` to the compiled
  `libdmk` shared library:

  ```bash
  export DMK_LIB=/path/to/dmk/build/lib/libdmk.so
  ```

  {class}`~volumential.dmk.pydmk_backend.PyDMKParticleSolver` and
  {class}`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver` automatically
  rescale free-space bounding boxes into $[0, 1)^d$ (wrapping modulo $1$ in
  periodic mode), reuse a persistent ``pdmk_tree_*`` handle across repeated
  solves (`reuse_tree=True`), and accept `eval_path="cpu" | "gpu"` and
  `gpu_device_id=...` directly as keyword arguments (or via
  `extra_kwargs={"eval_path": "gpu", "gpu_device_id": ...}` when configuring
  {class}`~volumential.source.VolumePotentialSource`).

- **Flatiron ``BoxDMK`` (``"flatiron_bdmk"`` / ``"bdmk"``)**: build the
  `libboxdmk` shared library (including `src/bdmk/bdmk_c_api.f90`) from
  `flatironinstitute/BoxDMK` and set `BOXDMK_LIB` (or `BDMK_LIB`):

  ```bash
  export BOXDMK_LIB=/path/to/BoxDMK/lib/libboxdmk.so
  ```

  {mod}`volumential.dmk.flatiron_bdmk` binds `boxdmk_bdmk` (or Fortran `bdmk_`)
  through a typed `@loopty.foreign` FFI contract
  ({func}`~volumential.dmk.flatiron_bdmk.build_boxdmk_foreign_spec`, zero raw
  `ctypes.CDLL` glue). {func}`~volumential.dmk.flatiron_bdmk.boxtree_to_bdmk_tree`
  converts any uniform or 2:1-graded adaptive Volumential {class}`boxtree.Tree`
  directly into Fortran ``BoxDMK``'s 1-based tree layout with origin-centered
  boxes and exact F-order node permutations; no near-field interaction table is
  needed. Pass `lib_path`, `ipoly`, `backend`, or `backend_scale` directly to
  {func}`~volumential.dmk.flatiron_bdmk.make_flatiron_bdmk_solver` or via
  `extra_kwargs={...}` on {class}`~volumential.source.VolumePotentialSource`.

## Comparing DMK against `FPNDSumpyExpansionWrangler`

Run `examples/laplace3d.py` to compare `backend="sumpy"` and table-free
`backend="box_dmk"` side-by-side on the same 3D mesh, or
`examples/dmk_multikernel.py` to compare `backend="dmk"` and `backend="box_dmk"`
on uniform and 2:1-balanced adaptive 2D trees (see {doc}`../benchmarks/index`
for rules on reporting cold vs. warm timings):

```bash
PYOPENCL_CTX=portable:0 VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/laplace3d.py
```

Practical trade-offs to keep in mind:
- **Cold start / high-order 3D setup**: Box-DMK needs **zero** $q^d \times q^d$
  Duffy table build (milliseconds of 1D precomputation even at 3D $q = 6, 8$),
  and DMK's fixed tensor-product Loopty kernels compile far faster than
  high-order symbolic multipole kernels.
- **Kernel breadth**: DMK + List 1 supports Helmholtz, Yukawa, and Laplace
  volume tables; `DMKBoxTreeSolver` natively supports vector/dyadic Stokes and
  3D Maxwell with the same plane-wave engine.
- **Warm throughput**: on 2D and high-order 3D problems, DMK's Hermitian
  half-space + 1D directional plane-wave sweeps and Box-DMK's $O(q^{d+1})$
  separable local sweeps avoid the $O(q^{2d})$ dense List 1 bottleneck while
  `FPNDSumpyExpansionWrangler` remains competitive for low-order ($q \le 3$)
  repeated 3D Laplace solves with cached tables.

See {ref}`examples/dmk_multikernel.py <dmk-multikernel-example>` for a complete
runnable demonstration of all five kernel families and volume-integral DMK.
