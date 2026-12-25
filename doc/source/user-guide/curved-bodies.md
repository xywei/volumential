# Sources in curved 3D bodies

A box solver needs a density that is smooth on every box. A source that is known
only inside a curved body gives none: the wall cuts through boxes, and a density
that jumps to zero there costs almost all accuracy.
{class}`~volumential.extensions.source_extension_3d.SourceExtension3D` removes the jump. It takes the
values of the source at the box nodes *inside* the body and returns an ordinary
density on the whole box mesh:

- on boxes inside the body, the given values,
- on boxes that the wall cuts, a polynomial of degree 9 to 12 that is fitted to
  the values inside,
- on a layer of boxes around the body, the polynomial of the nearest cut box,
- zero elsewhere.

The potential $u$ of this density solves $-\Delta u = f$ in the body. The curved
wall is never replaced by a plane. Boundary conditions are a separate step: add a
harmonic function, for example a layer potential, that corrects $u$ on the wall.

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
`CurvedBody.from_samples(wall_points, wall_normals, inside=None)`. The gaps
between wall points may be at most a quarter of a box width. If the sampled wall
is not accurate enough to tell on which side a node lies, pass the known answer
as `node_inside`.

The set-up depends on the geometry only and is the slow part: about 0.5 to 4 core
seconds for each cut box. It can be shared by several threads (`workers=4`).
Each `extend` afterwards costs a few milliseconds for each cut box.

How fine must the mesh be? As a rule of thumb, let the smallest radius of the
wall be three box widths or more. A ball passes with a radius of 2.8 box widths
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
| `COARSE_WALL` | the wall bends too much for a box of this size | finer boxes |
| `FOLDED_WALL` | an edge, a corner, a thin part or a narrow gap in the box | finer boxes; an edge stays flagged |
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

## Limits

- Boxes must be cubes of one size and of order 8. Adaptive meshes are refused.
- The rule accepts a box if waves with a wave number of about $1/h$ are extended
  to a relative error of $10^{-8}$ in the potential. A source with shorter waves is
  flagged, not repaired.
- The solver gives the potential at the box nodes. On the wall itself the box
  polynomials of $u$ are less accurate than at the nodes, because $\Delta u$ jumps
  between boxes in and near the layer.
- Edges and corners of the body are flagged, not treated.
- The noise limit is for the fitted polynomial on the piece of the body in a cut
  box. The density stores its values at all 512 nodes of the box, and the solver
  interpolates those. Where the wall cuts off only a tiny piece, noise in the
  source values can grow by much more than tenfold without a flag. This matters
  for noisy data and hardly for a source that is known to rounding.
