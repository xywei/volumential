# Sources in curved 3D bodies

A box solver needs a density that is smooth on every box. A source that is known
only inside a curved body gives none: the boundary cuts through boxes, and a density
that jumps to zero there costs almost all accuracy.
{class}`~volumential.extensions.source_extension_3d.SourceExtension3D` removes the jump. It takes the
values of the source at the box nodes *inside* the body and returns an ordinary
density on the whole box mesh:

- on boxes inside the body, the given values,
- on boxes that the boundary cuts, a polynomial of degree 9 to 12 that is fitted to
  the values inside,
- on a layer of boxes around the body, the polynomial of the nearest cut box,
- zero elsewhere.

The potential $u$ of this density solves $-\Delta u = f$ in the body. The curved
boundary is never replaced by a plane. Boundary conditions are a separate step: add a
harmonic function, for example a layer potential, that corrects $u$ on the boundary.

## Example

```python
import numpy as np
from volumential.extensions import CurvedBody, SourceExtension3D

def distance(x):  # signed distance to a ball, negative inside
    return np.linalg.norm(x, axis=1) - 0.7

# nodes of 16^3 boxes of order 8 on [-1, 1]^3, box by box
from numpy.polynomial.legendre import leggauss
n, unit = 16, (leggauss(8)[0] + 1) / 2
corner = np.stack(np.mgrid[:n, :n, :n], -1)
local = np.stack(np.meshgrid(unit, unit, unit, indexing="ij"), -1).reshape(-1, 3)
nodes = (-1 + 2 / n * (corner.reshape(-1, 1, 3) + local)).reshape(-1, 3)

extension = SourceExtension3D(nodes, CurvedBody.from_signed_distance(distance))

f = np.full(len(nodes), np.nan)      # never read outside the body
inside = extension.needed
f[inside] = np.cos(nodes[inside] @ [2.0, -1.5, 1.0])

result = extension.extend(f)
assert result.ok
density = result.density             # ready for a volume solver
```

The nodes of a {class}`~volumential.mesh.meshgen.MeshGen3D` of order 8 have the
right layout. The complete program `examples/poisson3d_curved_body.py` goes on
with the volume solve and checks the potential.

A body can also be given by samples, for example from a CAD model:
`CurvedBody.from_samples(boundary_points, boundary_normals, inside=None)`. The gaps
between boundary points may be at most a quarter of a box width. If the sampled boundary
is not accurate enough to tell on which side a node lies, pass the known answer
as `node_inside`.

The set-up depends on the geometry only and is the slow part: about 0.5 to 4 core
seconds for each cut box. It can be shared by several threads (`workers=4`).
Each `extend` afterwards costs a few milliseconds for each cut box.

How fine must the mesh be? As a rule of thumb, let the smallest radius of the
boundary be three box widths or more. A ball passes with a radius of 2.8 box widths
and is flagged with 2.4. A torus passes with a tube of 3.5 box widths and is
flagged with 2.

## Flags

Boxes that are not trusted are marked. The marks come from computed estimates and
are no guarantee. `extension.flags` and `result.flags` hold one
{class}`~volumential.extensions.source_extension_3d.BoxFlag` value for each box, and a
{class}`~volumential.extensions.source_extension_3d.SourceExtensionWarning` is given if any is set.

| Flag | Meaning | What helps |
| --- | --- | --- |
| `NO_FIT` | too few nodes inside the body near this box | finer boxes |
| `NOISY_FIT` | the fit amplifies noise in the values more than tenfold | finer boxes |
| `COARSE_BOUNDARY` | the boundary bends too much for a box of this size | finer boxes |
| `FOLDED_BOUNDARY` | an edge, a corner, a thin part or a narrow gap in the box | finer boxes; an edge stays flagged |
| `UNRESOLVED_SOURCE` | the source varies too fast for the box or its fit | finer boxes |

`extend` raises {class}`~volumential.extensions.source_extension_3d.SourceExtensionError` if a box
has no fit at all. `strict=False` fills such boxes with zeros and warns.

`UNRESOLVED_SOURCE` compares `result.error_estimate` with `tolerance` times
`potential_scale`. The default scale, $\max|f|\,h^2$ with the box width $h$, is
strict. Pass the size of your solution if you know it. The estimate comes from
the given values alone and is no bound.

## Settings of the volume solver

The extended density is smooth in every box, but it need not be small or smooth
*across* boxes in the layer. With
{func}`~volumential.fmm.exp_m2l.make_exp_m2l_solver` two settings matter for
errors below about $10^{-7}$:

- `order=26` with `tol=1e-9`. The order that is chosen from the tolerance alone
  is meant for smoother densities.
- `pde_conforming=False` together with a near-field table. This applies the exact
  table. The default compressed near field is faster and less accurate on such
  densities.

Keep the default `layer_width=1.75`. It guarantees that no neighbour of a cut box
is empty.

## Values on the boundary and at other points

The extended density jumps between boxes. Two neighbouring cut boxes carry
different polynomials, and these jumps shrink quickly with the box width. The jump
at the outer end of the layer is as large as the source and does not shrink. Where
the density jumps, the second derivatives of $u$ jump too. The values of $u$ at the
box nodes are not harmed. But between the nodes the box polynomials of $u$ no
longer converge with the full order. This matters on the boundary, where boundary
values are needed.

{func}`~volumential.fmm.point_potential.potential_at_points` computes $u$ at any
points without interpolating it. The boxes next to a point are integrated
exactly, so jumps do no harm. Points may lie on faces, edges and corners.

```python
from volumential.fmm import potential_at_points

u_boundary = potential_at_points(nodes, result.density, boundary_points)
```

The table compares this with plain interpolation of accurate nodal values. The
source is $\cos(k \cdot x + 0.3)$ with $|k| = 4.39$, the largest $|u|$ in the cut
boxes is 0.07 to 0.09, and the mesh has $n^3$ boxes on $[-1, 1]^3$. The errors are
the largest ones at up to 360 random points in up to 12 cut boxes.

| body | $n$ | interpolation, on faces | interpolation, on the boundary |
| --- | --- | --- | --- |
| ball, radius 0.7 | 8 | 2.9e-11 | 1.6e-11 |
| | 16 | 3.4e-11 | 2.6e-11 |
| | 32 | 5.5e-12 | 1.9e-12 |
| torus, radii 0.55 and 0.25 | 16 | 1.9e-11 | 1.2e-11 |
| | 24 | 1.7e-11 | 1.6e-11 |
| | 32 | 8.5e-12 | 3.4e-12 |

So interpolation loses its order: from the coarsest to the finest mesh the largest
error on the boundary falls with an observed order of about 1.5 (ball) and 1.9 (torus).
It is still small here. A source that the mesh hardly resolves makes it larger:
with $|k| = 8.78$ and $n = 8$ it was 1.4e-9 on the boundary of the ball and 7.1e-9 on
edges, and some boxes were flagged.

The large jump at the outer end of the layer is the main cause. With
`layer_width=2.75` on the ball at $n = 16$, the error on the boundary fell from 2.6e-11
to 2.1e-13. The price is more boxes with a density.

`potential_at_points` differed by at most 8e-16 from a slow reference in extended
precision. This was checked at 4 points for each of these cases and each kind of
point (inside boxes, on faces, edges, corners and the boundary). That is the
accuracy for the *given* density. How well the density continues the source is a separate
question, and the flags above are about that.

One thousand points on the boundary take about 22 seconds with one thread and 12
seconds with four on an old CPU ($16^3$ boxes, half of them with a density). The
time of the point sums grows with the number of boxes that hold a density.

## Limits

- Boxes must be cubes of one size and of order 8. Adaptive meshes are refused.
- The rule accepts a box if waves with a wave number of about $1/h$ are extended
  to a relative error of $10^{-8}$ in the potential. A source with shorter waves is
  flagged, not repaired.
- Edges and corners of the body are flagged, not treated.
- The noise limit is for the fitted polynomial on the piece of the body in a cut
  box. The density stores its values at all 512 nodes of the box, and the solver
  interpolates those. Where the boundary cuts off only a tiny piece, noise in the
  source values can grow by much more than tenfold without a flag. This matters
  for noisy data and hardly for a source that is known to rounding.

## Parametric cut-cell local fit, fast options, and adaptive octrees

For full 3D Laplace, Yukawa, and Helmholtz BVPs (Dirichlet, Neumann, and
Mixed/Robin, with gradients) on parametric surfaces (star-shaped or doubly
periodic Fourier), curved-edge lenses, and 2:1-balanced adaptive octrees, see
{mod}`volumential.fmm.cutcell_local_fit`
({class}`~volumential.fmm.cutcell_local_fit.LocalCutCellExtension`,
{class}`~volumential.fmm.cutcell_local_fit.AdaptiveCutCellExtension`,
{func}`~volumential.fmm.cutcell_local_fit.solve_cutcell_bvp`,
{func}`~volumential.fmm.cutcell_local_fit.solve_cutcell_laplace_bvp`, and
{func}`~volumential.fmm.cutcell_local_fit.solve_adaptive_cutcell_laplace_bvp`):

- **Fast hybrid normal-collar extension (`mode="normal_hybrid"`)**: constructs
  a surface-conforming tangent–normal Chebyshev collar on smooth, well-resolved
  cut cells (~85–95% of cut leaves) in $O(p_t^2 q_n)$ separable tensor
  operations instead of $O(M \cdot 364^2)$ 3D QR, automatically falling back to
  the full 3D oversampled local fit on tiny, thin-gap, or high-curvature cells.
- **Order-adaptive `tol` and Fryklund–Greengard oversampling**: passing `tol=`
  selects the minimum total polynomial degree and Roberts (2018) $R_3$ interior
  cut-cell sample count via
  {func}`~volumential.fmm.cutcell_local_fit.select_order_adaptive_params`
  (following Fryklund & Greengard 2023, *SIAM Journal on Scientific Computing*
  45(6):A3001–A3019): degree 7 / 450 samples for `tol >= 1e-6`, degree 9 / 800
  samples for `1e-9 <= tol < 1e-6`, and degree 11 / 2048 samples for
  `tol < 1e-9`.
- **Pickle-free geometry disk cache**: reuse geometry-only precomputation across
  runs and right-hand sides via
  {meth}`~volumential.fmm.cutcell_local_fit.LocalCutCellExtension.save_geometry`
  and
  {meth}`~volumential.fmm.cutcell_local_fit.LocalCutCellExtension.load_geometry`
  (`.npz` format guarded by a surface fingerprint, with zero `pickle`).

For smooth implicit level-set domains, see
{mod}`volumential.fmm.cutcell_high_order_bvp` and {doc}`choosing-a-solver`.
