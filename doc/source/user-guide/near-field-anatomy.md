# Anatomy of a near-field interaction

The central numerical idea in Volumential is easier to understand as a picture
than as a wrangler class name.

```{figure} ../gallery/near-far-anatomy.svg
:alt: Schematic. A five by five block of boxes. The target box and its eight neighbors are table lookups, the target box's own interaction included; the outer ring is handled by the FMM with multipole and local expansions.
:width: 100%

Schematic, not computed output: a uniform neighborhood. Adaptive traversals
add relationships between levels, but the split is the same: difficult local
integrals are tabulated; well-separated interactions stay on the ordinary FMM
path.
```

## Why the neighboring boxes are special

For a volume potential

$$
u(\boldsymbol{x}) =
\int_\Omega G(\boldsymbol{x}, \boldsymbol{y}) f(\boldsymbol{y})\,
\mathrm{d}\boldsymbol{y},
$$

the target can lie inside the source box. The kernel is then genuinely singular.
In neighboring boxes it is finite but near-singular. The tensor-product point
quadrature that is perfectly useful for well-separated particles is the wrong
tool for those interactions.

Volumential therefore changes *how the local interaction is evaluated*, not the
far-field algorithm.

## What is tabulated

For a fixed kernel, dimension, quadrature order and source-box scale, the
near-field table stores the integral of the kernel against the source basis for
each target node and relative interaction case. Building those entries uses
singular-aware quadrature; applying them later is a lookup/reconstruction
operation.

That is why the table can be reused when the **source density changes**. It is
about the local geometry and kernel, not about the values of $f$ in one run.

## What still goes through the FMM

Well-separated boxes use the volume quadrature nodes as weighted particles.
Multipole and local expansions are ordinary `sumpy`/FMM machinery. The two
paths are accumulated into the same target potential.

```{figure} ../gallery/volume-fmm-workflow.svg
:alt: Schematic flow chart. The source density at the box quadrature nodes goes into a tree with its traversal, then splits into a near-field path, a precomputed table lookup, and a far-field path, ordinary FMM expansions; the two paths add up to the potential.
:width: 100%

Schematic, not computed output: the two paths of the computation.
{doc}`volume-fmm-workflow` names the objects and modules behind each box.
```

(graded-tree-list4)=

## On a graded tree

An adaptive tree is kept 2:1 balanced: leaves that touch differ by at most one
level. That keeps List 1 inside the cases the table stores, neighbours of
half, equal and twice the size of the target box, and the far field needs
nothing more ({mod}`volumential.mesh.tree`).

```{figure} ../gallery/graded-tree-lists.svg
:alt: Schematic of a 2:1 balanced adaptive quadtree around a fine target leaf showing List 1 touching neighbors, List 2 well-separated same-level boxes, List 3 finer non-adjacent descendants, and List 4 coarser non-adjacent boxes with 1D separable Lagrange upsampling.
:width: 100%

Schematic, not computed output: interaction lists on a 2:1 balanced adaptive
tree and why List 4 sources use 1D separable upsampling before P2L.
```

It does let one kind of far-field pair come closer than the others. A box can
be split while a neighbour of the same size stays a leaf, and that leaf then
reaches the children of the split box that do not touch it through List 4. It
is twice the size of such a target box and only half its own size away from
it; a List 2 or List 3 source is never closer than its own size. Point
quadrature at its nodes is much worse at half a box size: on 2-D trees graded
over two or three levels, at `q_order` 4 to 8, its error is 7 to 2800 times the
error of the far pairs one to two source sizes away, and the gap grows with
`q_order`.

So the far field integrates these sources from an upsampled rule: the box's
density is interpolated to a Gauss rule with `ceil(1.5 * q_order)` nodes per
axis, and the local expansion is formed from those nodes
({mod}`volumential.fmm.list4`). That brings the error of these
pairs below that of the other far pairs. The wranglers' `list4_upsampling` sets
the factor 1.5, and `1` gives point quadrature at the box's own nodes. The
default is 1.5 in 2-D, where the finer rule added 1.7 to 4% to the near-field
time on a CPU device, and 1 in 3-D, where it added 1.5 to 45%, and 10% or more
on six of the ten trees and orders measured; pass `list4_upsampling=1.5` to
turn it on there.

What it changes in the total error depends on how much of the tree is grading.
The max error against the exact solution, for 2-D Laplace at FMM order 25 and
the two-Gaussian source of the graded-tree test, on a CPU device:

| tree | leaves | `q_order` | point quadrature | upsampled |
|---|---|---|---|---|
| 16 x 16, refined twice around the narrow Gaussian | 535 | 8 | 2.90e-9 | 2.28e-9 |
| 32 x 32, refined three times | 2788 | 4 | 1.02e-6 | 3.80e-7 |
| | | 6 | 1.57e-8 | 8.49e-10 |
| | | 8 | 2.96e-10 | 3.50e-11 |
| 128 x 128, refined three times | 41374 | 4 | 1.15e-7 | 2.60e-9 |
| | | 6 | 1.71e-9 | 1.03e-11 |
| | | 8 | 3.11e-11 | 1.19e-11 |

The first tree is the one of the graded-tree test; there the List 4 pairs were
21% of the max error at `q_order` 8 and did not show at lower orders
([#178](https://github.com/xywei/volumential/issues/178)). The measurements,
the choice of the rule and its cost are in
[#204](https://github.com/xywei/volumential/pull/204).

### List 4 upsampling and reuse on a fixed 3-D tree

Upsampling uses 1D sum-factorized contractions along each axis
({mod}`volumential.fmm.list4`, $O(d q_f q^d)$ work on host BLAS
or on-device `actx.einsum` without host round-trips).

For repeated binary64 Laplace solves with the sumpy backend, pass
`list4_upsampling=1.5, list4_precompute=True` to the wrangler to enable the
precomputed geometry-matrix path ({mod}`volumential.fmm.list4`).
The first call uses sumpy's P2L operator to evaluate unit sources on the finer
rule, then composes those coefficients with the quadrature interpolation
matrix — one matrix per target level, source level, and center displacement.
Later calls on the same traversal apply the cached matrices directly to the
current source strengths.

Each cached geometry requires roughly eight bytes times the number of local
coefficients times the number of coarse nodes, plus the gather and target
indices. Include the first-call setup time when measuring single solves and
record warm times separately for repeated solves. The 3-D default is point
quadrature.

#### 3D dimensionless octant-reflection List 4 P2L

For 3D Laplace `VolumeTaylorLocalExpansionBase` expansions with
`use_rscale=True`, {func}`~volumential.fmm.list4.build_geometry_groups` does
not evaluate a separate P2L matrix for every physical displacement and level.
On a 2:1 balanced 3D stencil, a coarser List 4 source box of width $h$ lies at
normalized center displacement $|\mathbf{c}_t - \mathbf{c}_s| / h \in \{1/4, 3/4, 5/4\}^3$
outside the $2^3$ touching List 1 core, giving $3^3 - 2^3 = 19$ positive-octant
geometries ($19 \times 8 = 152$ physical displacements per graded level, e.g.
304 geometry/level pairs across two graded levels).

Exploiting **octant reflection symmetry** (8 reflections via coarse-node
permutations `perms` and Taylor parity `signs`) and Laplace $1/h$ scale
homogeneity collapses all physical geometry/level pairs across the entire tree
into at most **19 canonical positive-octant unit-box P2L maps** cached once and
scaled by $1/h$ per level. {func}`~volumential.fmm.list4.apply_geometry_groups`
then launches one checked Loopty 0.8 kernel per target level over count-free
`Ragged["pairs"]` CSR rows (see {doc}`../design-notes/loopty-kernels`):

```{literalinclude} ../../../volumential/fmm/list4.py
:language: python
:pyobject: list4_geometry_apply
:caption: volumential/fmm/list4.py — list4_geometry_apply
```

```{literalinclude} ../../../volumential/fmm/list4.py
:language: python
:pyobject: list4_geometry_schedule
:caption: volumential/fmm/list4.py — list4_geometry_schedule
```

On the ten graded trees measured at FMM order 15, the cached finer rule had a
lower warm P2L time than point quadrature on both the CPU and GPU tested.
After batching the matrix construction, recovering the setup cost took an
estimated 16 to 50 solves on the same tree on CPU (1 to 9 solves on GPU).
Rebuilding the traversal starts a new amortization period. See the
[CPU and GPU measurements](https://github.com/xywei/volumential/issues/205)
for timings by tree and quadrature order.

## Where symmetry enters

The tabulated neighborhood contains many interactions that are equivalent under
box symmetries. Volumential stores canonical cases and reconstructs the others
online instead of storing every geometrically equivalent entry.

Continue with:

- {doc}`nearfield_symmetry` for orbit canonicalization, compact storage and
  reconstruction;
- {doc}`table-build-routing` for how a cache miss chooses a builder and how
  provenance is recorded;
- {doc}`volume-fmm-workflow` for the complete pipeline and the modules that own
  each stage.

This page is deliberately conceptual. Those pages remain the source of truth for
the exact interaction-case encoding, adaptive traversal details and cache
payload.
