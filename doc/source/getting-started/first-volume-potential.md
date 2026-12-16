# A first volume potential

This page runs the maintained example `examples/laplace2d.py`, shows what it
computes, and walks through the high-level
{class}`~volumential.source.VolumePotentialSource` + {func}`~volumential.source.V`
program in about fifteen lines.

```{figure} ../gallery/laplace2d/laplace2d_overview.svg
:name: laplace2d-result
:alt: Four panels over the square: the source, the computed potential, the Gaussian reference, which looks identical, and the pointwise error on a logarithmic scale, at most about 8e-11.
:width: 100%

The run this page builds, computed by `examples/laplace2d.py` at full
settings: quadrature order 9, 6 mesh levels, multipole order 20, 82944
quadrature nodes, $\alpha = 160$. Top: the source $f$ and the computed
potential $u_h$. Bottom: the reference $u$, on the same color scale as $u_h$,
and $|u_h - u|$ on a logarithmic scale whose floor is machine epsilon times
$\max |u|$. Regenerate with
`python doc/tools/render_gallery.py laplace2d --pyopencl-ctx portable:0 --full`.
```

The example evaluates the Laplace volume potential of a source $f$ over the
square $[-1/2, 1/2]^2$,

$$
v(\boldsymbol{x}) = \int_{[-1/2,\,1/2]^2}
\frac{-1}{2\pi} \log \lVert \boldsymbol{x} - \boldsymbol{y} \rVert \,
f(\boldsymbol{y}) \, \mathrm{d}\boldsymbol{y},
$$

where $f = -\Delta u$ for the Gaussian
$u(\boldsymbol{x}) = e^{-\alpha \lVert \boldsymbol{x} \rVert^2}$. Because
$-\frac{1}{2\pi} \log \lVert \boldsymbol{x} \rVert$ is the fundamental solution
of $-\Delta$, $u$ is what the integral gives over the whole plane. Over the
square, $v$ differs from $u$ only by the source the square leaves out, and
outside the square the Gaussian factor is below $e^{-40}$, so that difference
is at rounding level. $u$ is therefore a reference for $v$ at every quadrature
node, and $|u_h - u|$ measures the error of the computed potential $u_h$. That
is what makes this a useful first run: the answer can be checked, not only
looked at.

## Run it

Set `PYOPENCL_CTX` before running it so the device choice is explicit and
reproducible (otherwise {func}`~volumential.source.create_array_context` picks
the first fp64-capable GPU it finds, falling back to an fp64 CPU):

```bash
export PYOPENCL_CTX=portable:0
uv run python examples/laplace2d.py
```

The first run builds the near-field table and caches it in
`nft_laplace2d_unit.sqlite` in the working directory; later runs load it in
milliseconds. After the solve the example prints the maximum absolute error
$\max |u_h - u|$ and relative $L^2$ error over the quadrature nodes (for the
full-settings figure above, $\max |u_h - u| \approx 8.4 \times 10^{-11}$; a
different device or library version may change the trailing digits).

To write the two figures on this page from your own run, point
`VOLUMENTIAL_GALLERY_OUTPUT_DIR` at a directory. The figures need matplotlib;
the setting does not change the computation, and the example writes the
figures from the data it has already computed:

```bash
VOLUMENTIAL_GALLERY_OUTPUT_DIR=build/gallery/laplace2d \
uv run --with matplotlib python examples/laplace2d.py
```

`VOLUMENTIAL_EXAMPLE_SMOKE=1` switches to quadrature order 3, two mesh levels,
and multipole order 8, with a separate cache file (`nft_laplace2d_unit_smoke.sqlite`).
That is what CI runs. It checks that the stack works end to end, but it does
not resolve the Gaussian: its error is of order one, so treat it as a setup
check and not as an accuracy result.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/laplace2d.py
```

## The program in fifteen lines

The complete self-contained script below evaluates the same 2D Laplace volume
potential using {func}`~volumential.source.create_array_context`,
{meth}`~volumential.source.VolumePotentialSource.from_box`,
{func}`~volumential.source.V`, and `pytential.bind`:

```python
import pytential
from pytential import bind, sym
from sumpy.kernel import LaplaceKernel
from volumential import (
    DuffyBuildConfig, V, VolumePotentialSource, create_array_context,
)

actx = create_array_context()
vol = VolumePotentialSource.from_box(
    actx, q_order=9, nlevels=6, bbox=((-0.5, 0.5), (-0.5, 0.5)),
    fmm_order=20, table_cache_path="nft_laplace2d_unit.sqlite",
    build_config=DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=50, radial_quad_order=100,
    ),
)

x, y = actx.thaw(vol.density_discr.nodes())
r2 = x**2 + y**2
u_exact = actx.np.exp(-160.0 * r2)
f = -(4.0 * 160.0**2 * r2 - 4.0 * 160.0) * u_exact

u = bind(vol, V(LaplaceKernel(2), sym.var("f")))(actx, f=f)
print("max abs error =", float(actx.to_numpy(actx.np.max(actx.np.abs(u - u_exact)))))
print(
    "rel L2 error  =",
    float(actx.to_numpy(
        pytential.norm(vol.density_discr, u - u_exact, p=2)
        / pytential.norm(vol.density_discr, u_exact, p=2)
    )),
)
```

### What each piece does

1. **Device context (`create_array_context`)** — opens a
   {class}`~arraycontext.PyOpenCLArrayContext` on a single fp64 OpenCL device,
   honoring `PYOPENCL_CTX` (see {doc}`device-selection`).
2. **Box mesh, tree, and discretization (`VolumePotentialSource.from_box`)** —
   splits $[-1/2, 1/2]^2$ into $2^{\,n_\mathrm{levels}-1} = 32 \times 32$ leaf
   boxes with a tensor-product Gauss–Legendre rule of order `q_order = 9` in
   each ($81$ nodes per box, $82\,944$ in all), builds the FMM tree and
   traversal, and wraps them as a vertex-free {mod}`meshmode` volume
   {class}`~meshmode.discretization.Discretization` (`vol.density_discr`).
3. **Symbolic operator (`V` + `bind`)** — expresses the volume potential as a
   standard {mod}`pytential` operator. On first call, `vol` builds (or loads
   from `nft_laplace2d_unit.sqlite`) the symmetry-reduced near-field table and
   caches the compiled solver for all subsequent calls.
4. **Off-node interpolation (`vol.interpolate`)** — to evaluate the computed
   potential at arbitrary interior points `targets` (shape `(2, N)`), call
   `vol.interpolate(actx, u, targets)` (see {doc}`../user-guide/pytential-interop`).
5. **Switching solvers (`vol.copy`)** — try another backend on the same mesh
   without rebuilding geometry, e.g. `vol_dmk = vol.copy(backend="box_dmk",
   dmk_eps=1e-10)` for table-free Box-DMK or `vol.copy(backend="fmmlib")` for
   the CPU Fortran far field.

```{figure} ../gallery/laplace2d/laplace2d_tree.svg
:alt: The square from -0.5 to 0.5 divided uniformly into a 32 by 32 grid of leaf boxes, with the outlines of the coarser boxes drawn over it and the quadrature nodes as faint dots.
:width: 80%

The tree of the run at the top: 1365 boxes on 6 levels, coarser levels
drawn with heavier outlines, and the 82944 quadrature nodes as dots. The tree is uniform because the
example's mesh is uniform. Computed by `examples/laplace2d.py` at full
settings in the same run as the first figure, and regenerated by the same
command.
```

## What happens under the hood

```{figure} ../gallery/near-far-anatomy.svg
:alt: Schematic. A five by five block of boxes. The target box and its eight neighbors are table lookups, the target box's own interaction included; the outer ring is handled by the FMM with multipole and local expansions.
:width: 100%

Schematic, not computed output. For one target box, the box itself and its
eight neighbors are served by the near-field interaction table, and the
well-separated boxes by the FMM.
{doc}`../user-guide/near-field-anatomy` explains the picture.
```

Behind {class}`~volumential.source.VolumePotentialSource`, the default volume
FMM splits interactions by distance in the tree:

- **Well-separated boxes (far field)** are summed as quadrature-weighted point
  sources (`f * q_weights`) with ordinary multipole and local expansions.
- **The target box and its touching neighbors (near field, List 1)** — where
  point quadrature fails on the singular and near-singular kernel — are
  evaluated from a precomputed, hyperoctahedrally symmetry-reduced
  {class}`~volumential.tables.table.NearFieldInteractionTable` cached in
  SQLite.

The first run builds the near-field table by Duffy-transformed quadrature and
writes it to `nft_laplace2d_unit.sqlite`; later runs load it in milliseconds. The
table depends on the kernel, the dimension, `q_order`, and the source-box
scale (`root_extent` and `source_box_level`), but **not** on the source
density, tree topology, or target points — so the cache file is reusable
across runs at the same root extent. See
{doc}`../user-guide/table-build-routing` for table build provenance and
{doc}`../user-guide/nearfield_symmetry` for how orbit symmetry shrinks storage
and runtime cost.

Need direct control over `BoxTree`, `NearFieldInteractionTableManager`,
{func}`~volumential.fmm.driver.make_volume_fmm_wrangler`, or
{func}`~volumential.fmm.driver.drive_volume_fmm`? Read
{doc}`../user-guide/volume-fmm-workflow` for the stage-by-stage low-level
pipeline.

## Next

- Computed figures from the maintained examples and the command behind each:
  {doc}`../examples/gallery`.
- Adaptive refinement with {func}`~volumential.mesh.tree.adapt_boxtree`:
  `examples/laplace2d_adaptive.py`, and its card in {doc}`../examples/gallery`.
- Coupled volume–boundary PDEs and symbolic expressions:
  {doc}`../user-guide/pytential-interop`.
- The near/far split without the API: {doc}`../user-guide/near-field-anatomy`.
- All 10 maintained examples and 3 notebooks (including 3D Laplace FMM vs
  Box-DMK, Helmholtz convergence, Biharmonic PDE-conforming acceleration,
  2D Stokes velocity/divergence, DMK multi-kernel, and branched flow):
  {doc}`../examples/index`.
- Choosing the OpenCL device and thread caps: {doc}`device-selection`.
- The low-level pipeline stage by stage:
  {doc}`../user-guide/volume-fmm-workflow`.
