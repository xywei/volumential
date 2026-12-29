# Pytential interoperability

After `import volumential`, you can evaluate Volumential volume potentials
inside standard {mod}`pytential` symbolic expressions alongside boundary
layer potentials, bind them to a
{class}`~pytential.collection.GeometryCollection`, and solve coupled
volume–boundary or volume integral equations directly with
`bound_expr.scipy_op(...)` and `pytential.linalg.gmres`.

## Overview

{class}`~volumential.source.VolumePotentialSource` subclasses
{class}`pytential.source.LayerPotentialSourceBase` and exposes a vertex-free
tensor-product {class}`meshmode.discretization.Discretization`
(`density_discr`) whose Gauss–Legendre nodes coincide with the underlying
{class}`~volumential.mesh.tree.BoxTree` quadrature points up to an exact
$O(N)$ local axis-reversal permutation.

Key entry points and constructors:

- {func}`~volumential.source.create_array_context` — create a
  {class}`~arraycontext.PyOpenCLArrayContext` on a single fp64 OpenCL device
  (honoring `PYOPENCL_CTX` when `queue=None`; an explicit `queue` is validated
  for fp64 support and, when `profiling=True`, `PROFILING_ENABLE`).
- {meth}`~volumential.source.VolumePotentialSource.from_box` — uniform box
  tree over an axis-aligned hypercube.
- {meth}`~volumential.source.VolumePotentialSource.from_meshgen` — wrap an
  existing {class}`~volumential.mesh.meshgen.MeshGen2D` or
  {class}`~volumential.mesh.meshgen.MeshGen3D`.
- {meth}`~volumential.source.VolumePotentialSource.from_boxtree` — wrap an
  existing uniform or 2:1-balanced adaptive
  {class}`~volumential.mesh.tree.BoxTree` (for example one built with
  {func}`~volumential.mesh.tree.adapt_boxtree`).
- {meth}`~volumential.source.VolumePotentialSource.from_discretization` — wrap
  an existing Gauss–Legendre tensor-product
  {class}`~meshmode.discretization.Discretization` of dyadic boxes.
- {meth}`~volumential.source.VolumePotentialSource.copy` — clone a source with
  updated solver options (such as `backend="box_dmk"` or
  `pde_conforming=False`) while sharing the underlying box tree and mesh.
- {meth}`~volumential.source.VolumePotentialSource.interpolate` — interpolate a
  computed box-node potential (or object array of components) onto arbitrary
  interior target coordinates, a {class}`~pytential.target.PointsTarget`, or a
  {class}`~meshmode.discretization.Discretization`.

You can write volume potentials using either standard
`sym.S(knl, f, qbx_forced_limit=None)` / `sym.IntG` or the thin symbolic helper
{func}`~volumential.source.V`:

```python
import volumential
from pytential import bind, sym
from sumpy.kernel import LaplaceKernel

actx = volumential.create_array_context()
vol_src = volumential.VolumePotentialSource.from_box(
    actx, q_order=5, nlevels=4, bbox=((-0.5, 0.5), (-0.5, 0.5))
)
expr = volumential.V(LaplaceKernel(2), sym.var("f"))
u = bind(vol_src, expr)(actx, f=f_dof)
u_probe = vol_src.interpolate(actx, u, probe_coords)
```

Because {class}`~volumential.source.VolumePotentialSource` provides a genuine
{mod}`meshmode` volume {class}`~meshmode.discretization.Discretization`,
standard helpers such as `pytential.norm` and `sym.integral(dim, dim, ...)`
work natively, and target derivatives work via
`sym.grad(dim, volumential.V(...))`.

### Arbitrary `sumpy` kernels and runtime parameters

Beyond Laplace, Helmholtz, and Yukawa,
{class}`~volumential.source.VolumePotentialSource` automatically falls back to
a generic Duffy table path for any {mod}`sumpy` kernel (such as
`BiharmonicKernel`, `StokesletKernel`, `StressletKernel`, `KelvinKernel`, or
axis derivatives), forwarding runtime keyword arguments like `mu=mu` into both
table lookup and FMM evaluation:

```python
from sumpy.kernel import StokesletKernel

g00, g01 = StokesletKernel(2, 0, 0), StokesletKernel(2, 0, 1)
ux_expr = (
    volumential.V(g00, sym.var("fx"), mu=sym.var("mu"))
    + volumential.V(g01, sym.var("fy"), mu=sym.var("mu"))
)
ux = bind(vol_src, ux_expr)(actx, fx=fx_dof, fy=fy_dof, mu=1.5)
```

See `examples/biharmonic_plate_2d.py` and `examples/stokes_volume_2d.py` for
complete runnable examples.

## Coupled Poisson–Dirichlet BVP

{class}`~volumential.source.VolumePotentialPreprocessor` rewrites only
operators sourced from the {class}`~volumential.source.VolumePotentialSource`
geometry, leaving {class}`~pytential.qbx.QBXLayerPotentialSource` operators and
their one-sided `qbx_forced_limit` settings intact in the same
{class}`~pytential.collection.GeometryCollection`.

To solve $-\Delta u = f$ on a smooth domain $\Omega \subset B$ with Dirichlet
boundary data $u|_{\partial\Omega} = g$, write $u = V[f] + D[\mu]$ and solve
the interior boundary integral equation
$D[\mu]|_{\partial\Omega^-} = g - V[f]|_{\partial\Omega}$:

```python
from pytential import GeometryCollection, bind, sym
from pytential.linalg.gmres import gmres
from sumpy.kernel import LaplaceKernel
from volumential import V, VolumePotentialSource

knl = LaplaceKernel(2)
places = GeometryCollection(
    {"vol": vol_src, "bdry": qbx_src, "eval": eval_target},
    auto_where=("bdry", "bdry"),
)

# Particular solution restricted to the boundary
v_on_bdry = bind(
    places, V(knl, sym.var("f"), source="vol", target="bdry")
)(actx, f=f_dof)

# Solve the interior Dirichlet BIE for the harmonic correction
bie_op = bind(
    places,
    sym.D(knl, sym.var("mu"), source="bdry", target="bdry", qbx_forced_limit=-1),
)
scipy_op = bie_op.scipy_op(actx, "mu", dtype=np.float64, domains=["bdry"])
mu = gmres(scipy_op, g_dof - v_on_bdry, tol=1e-10).solution

# Evaluate u = V[f] + D[mu] at interior points in one expression
u_eval = bind(
    places,
    V(knl, sym.var("f"), source="vol", target="eval")
    + sym.D(knl, sym.var("mu"), source="bdry", target="eval", qbx_forced_limit=None),
)(actx, f=f_dof, mu=mu)
```

## Helmholtz Lippmann–Schwinger VIE

Volume integral equations such as
$(I + k^2 V_k[q\,\cdot]) u = u^{\mathrm{inc}}$ bind directly to
`bound_expr.scipy_op` and converge through `gmres` while reusing cached
near-field tables and solver state across iterations:

```python
from pytential import GeometryCollection, bind, sym
from pytential.linalg.gmres import gmres
from sumpy.kernel import HelmholtzKernel
from volumential import V, VolumePotentialSource

vol_src = VolumePotentialSource.from_box(
    actx, q_order=4, nlevels=3, bbox=((-0.5, 0.5), (-0.5, 0.5))
)
places = GeometryCollection({"vol": vol_src}, auto_where=("vol", "vol"))

u_sym, q_sym, k_sym = sym.var("u"), sym.var("q"), sym.var("k")
bound_vie = bind(
    places,
    u_sym + (k_sym**2) * V(HelmholtzKernel(2), q_sym * u_sym, k=k_sym),
)
scipy_op = bound_vie.scipy_op(
    actx, "u", dtype=np.complex128, domains=["vol"], q=q_dof, k=k_val
)
u_sol = gmres(scipy_op, u_inc_dof, tol=1e-8).solution
```

## Backend selection and target routing

Pass `backend=` to {class}`~volumential.source.VolumePotentialSource` (or
{meth}`~volumential.source.VolumePotentialSource.copy`) to choose the volume
evaluator:

| Backend | Engine | Notes |
| --- | --- | --- |
| `"auto"` | {mod}`volumential.fmm.sumpy` (with auto PDE-conforming) | Default; handles general kernels, gradients, and complex densities |
| `"sumpy"` | {class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` | Full {mod}`sumpy` FMM + near-field tables |
| `"fmmlib"` | {class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler` | CPU Fortran FMM for 2D/3D Laplace and Helmholtz |
| `"flatiron"` | {class}`~volumential.fmm.flatiron.FlatironFMMVolumeSolver` | `fmm2dpy` / `fmm3dpy` bridge with fused List 1 correction |
| `"dmk"` | {func}`~volumential.dmk.volume_list1.make_volume_dmk_solver` | Boxtree-native OpenCL DMK with near-field List 1 tables (2D/3D Laplace, Yukawa, and real-wavenumber $k > 0$ Helmholtz) |
| `"box_dmk"` | {func}`~volumential.dmk.box_dmk.make_box_dmk_solver` | Table-free OpenCL Box-DMK for 2D/3D Laplace and Yukawa |
| `"pydmk"` / `"flatiron_pdmk"` | {func}`~volumential.dmk.pydmk_backend.make_pydmk_volume_solver` | Optional Flatiron ``dmk`` 1.0.0 ``pdmk`` + List 1 correction for 2D/3D Laplace and Yukawa (automatic $[0, 1)^d$ rescaling, persistent tree reuse, optional 3D GPU path via `extra_kwargs`) |
| `"flatiron_bdmk"` / `"bdmk"` | {func}`~volumential.dmk.flatiron_bdmk.make_flatiron_bdmk_solver` | Optional Flatiron ``BoxDMK`` (``libboxdmk``) table-free volume solver supporting 2D/3D Laplace and Yukawa potentials and first-order target gradients (`sym.grad`) |

When a single symbolic expression evaluates the same source density and kernel
on multiple targets (for example `vol -> vol` and `vol -> bdry`),
{class}`~volumential.source.VolumePotentialSource` deduplicates
`target_kernels` and executes one volume solve:

- **Self targets** (`target is vol_src.density_discr`): mapped directly via
  {meth}`~volumential.source.VolumePotentialSource.dof_from_boxtree` with zero
  interpolation error.
- **Interior targets** (`in_box`): evaluated via cached `AreaQuery` lookups
  and {func}`~volumential.mesh.interpolation.interpolate_volume_potential`.
- **Exterior targets** (`out_box`): evaluated via smooth far-field quadrature
  on $(y_j, w_j f_j)$, emitting a `UserWarning` if any exterior target lies
  within one leaf box width of the volume bounding box.

## Under the hood: tensor-product volume interpolation

When `vol_src.interpolate(actx, field, targets)` (backed by
{func}`~volumential.mesh.interpolation.interpolate_volume_potential`) evaluates
a box-node potential at arbitrary interior points, a cached `boxtree`
`AreaQuery` finds all candidate leaf boxes covering each target point (usually
one box, or multiple touching boxes when a target sits on a box face, edge, or
corner).

Execution then runs entirely on device via two checked `loopty 0.8` kernels in
{mod}`volumential.mesh.interpolation` (see
{doc}`../design-notes/loopty-kernels`):

1. `volume_interp_pair` maps each `(target, box)` pair to local reference
   coordinates in $[0, 1]^d$ and evaluates tensor-product barycentric Lagrange
   interpolation over the box's $q^d$ Gauss–Legendre nodes using private
   `scratch(...)` arrays for the per-axis denominators and exact-node guards.
2. `volume_interp_reduce` reduces over each target's `Ragged["near"]` candidate
   list, averaging all valid box hits (`multiplicity[tpid]`) and casting to the
   requested output dtype:

```{literalinclude} ../../../volumential/mesh/interpolation/_kernels.py
:language: python
:pyobject: volume_interp_reduce
:caption: volumential/mesh/interpolation/_kernels.py — volume_interp_reduce
```

For transferring fields from a simplicial {mod}`meshmode` discretization onto
box quadrature nodes, {mod}`volumential.mesh.interpolation` locates each
point's enclosing simplex (`simplex_lookup`), computes barycentric coordinates
(`from_meshmode_map`) and Bernstein-basis resampling weights
(`from_meshmode_basis`), and applies the per-slot resampling matrix with
race-free `Distinct[Fin[nsources]]` scatter in `from_meshmode_resampling`:

```{literalinclude} ../../../volumential/mesh/interpolation/_kernels.py
:language: python
:pyobject: from_meshmode_resampling
:caption: volumential/mesh/interpolation/_kernels.py — from_meshmode_resampling
```
