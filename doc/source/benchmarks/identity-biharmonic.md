# Identity-built biharmonic tables against Duffy

This study compares two builders of the biharmonic near-field tables on the
unit source box: {func}`~volumential.tables.identity.layout.build_identity_table`
({doc}`../design-notes/identity-tables`) and the default target-grouped
batched Duffy build ({doc}`../user-guide/table-build-routing`). The tables
are `Biharmonic` in 3D, $-r/(8\pi)$, and in 2D, $r^2 \log r/(8\pi)$, as
{class}`sumpy.kernel.BiharmonicKernel` defines them. Both builders fill the
same stored entries, one representative per symmetry orbit (the same entries
as the Laplace table of that order), whose counts are listed below. Errors
are the largest absolute difference over a scale at that order: on the
reference entries the largest magnitude among that order's entries, as in
the tests; between two tables the largest entry of the Duffy table.
The tables of the first derivatives are measured in a section of their own,
[below](#target-gradients).

## References

`test/reference_data/identity_biharmonic3d_references.csv` holds 633 entries
and `identity_biharmonic2d_references.csv` 634, at orders 3, 5, 8, 12 and 16.
Their selection follows the Laplace references
({doc}`identity-laplace3d`, {doc}`identity-laplace2d`):

- in 3D, for each of the ten 2:1 orbit classes, the targets nearest the
  source box (for the self case, the central and the outermost one), the
  target with the largest identity growth and a seeded random target; in 2D,
  for each of the 33 List 1 cases, the nearest and a seeded target, and for
  each of the seven classes the target with the largest growth;
- at odd orders, coarser targets that lie in the plane of a source-box face
  (3D) or on the line of an edge (2D);
- at orders 3 and 8, targets on the faces, edges and corners of the box,
  which are not table entries and serve the tests of arbitrary targets.

The entries are computed in 80-bit extended precision by methods that share
nothing with either builder. A target in the box or on its boundary uses the
decomposition of the box into cones (3D) or triangles (2D) with the target
as apex. Along each ray the integrand is a polynomial in the ray parameter
$t$ in 3D, and a polynomial plus a polynomial times $\log t$ in 2D, whose
moments are exact; the face or edge integrals use panels graded toward the
target's foot. An exterior target uses an octree (quadtree) of tensor Gauss
leaves, each at least one of its widths from the target. Every entry is
computed at two resolutions, and the two agree within
$1.2\times10^{-18}$ (3D) and $1.5\times10^{-18}$ (2D) of the scale. The
generators are `test/reference_data/generate_identity_biharmonic3d_references.py`
and `generate_identity_biharmonic2d_references.py`; each file header records
its generator's SHA-256 and the Volumential commit that supplied the table
geometry.

## Accuracy

Identity tables at the default settings and Duffy at its default orders
(angular 20, radial 61), on the reference entries. "Rows" evaluates
{func}`~volumential.tables.identity.layout.identity_cardinal_rows` at every
reference target, including the boundary targets; "table" reads each
reference entry from the built table through its stored image.

| Dim | Order | Identity, rows | Identity, table | Duffy 20/61, table |
|---:|---:|---:|---:|---:|
| 3 | 3 | 1.0e-15 | 1.8e-15 | 3.1e-13 |
| 3 | 5 | 1.5e-15 | 1.6e-15 | 3.5e-10 |
| 3 | 8 | 4.3e-15 | 2.8e-15 | 4.8e-06 |
| 3 | 12 | 2.3e-15 | 2.3e-15 | not measured |
| 3 | 16 | 3.7e-15 | not measured | not measured |
| 2 | 3 | 1.3e-15 | 1.1e-15 | 3.5e-15 |
| 2 | 5 | 3.2e-15 | 3.2e-15 | 2.6e-12 |
| 2 | 8 | 3.9e-15 | 3.9e-15 | 1.4e-09 |
| 2 | 12 | 2.1e-15 | 2.1e-15 | 5.2e-05 |
| 2 | 16 | 8.0e-15 | 8.0e-15 | 2.2e-02 |

The identity tables stay within $8\times10^{-15}$ of the scale at every
order measured. Duffy at its default orders loses accuracy with the order,
in both dimensions from order 5 on; at order 16 in 2D it is off by 2 % of
the scale. The whole 3D table of order 16 was not read against the
references: its rows were (above). The test suite asserts $10^{-12}$ for
identity rows and tables against these references.

### Agreement with Duffy

The difference between the two tables, entry by entry, over the Duffy
table's largest entry, on the stored entries:

| Order | 3D, Duffy 20/61 | 3D, Duffy 40/121 | 2D, Duffy 20/61 | 2D, Duffy 48/151 |
|---:|---:|---:|---:|---:|
| 1 | 6.6e-14 | 3.5e-13 | 1.1e-15 | 2.1e-15 |
| 2 | 6.0e-14 | 3.0e-13 | 1.8e-15 | 2.8e-15 |
| 3 | 2.7e-13 | 6.4e-13 | 2.2e-15 | 2.4e-15 |
| 4 | 9.6e-12 | not measured | 1.2e-13 | 5.1e-15 |
| 5 | not measured | not measured | 1.4e-12 | 5.6e-15 |
| 6 | not measured | not measured | 2.7e-12 | not measured |
| 8 | not measured | not measured | 3.6e-09 | not measured |

At orders 1 to 3 in 3D and 1 to 4 in 2D the comparison was repeated on every
entry of the full tables (139 to 101,331 entries in 3D, 33 to 8,448 in 2D),
each read through the table's own symmetry reconstruction, and gave the same
maxima. In 3D the two Duffy settings differ from each other by about as much as,
or more than, the identity differs from either ($2.7\times10^{-13}$ to
$6.0\times10^{-13}$ at orders 1 to 3), and at order 3 the identity is within
$1.8\times10^{-15}$ of the references where Duffy 20/61 is within
$3.1\times10^{-13}$: the difference is Duffy's error. In 2D, Duffy 48/151
agrees with the identity to $5.6\times10^{-15}$ up to order 5. A table at
level 1 (2D, orders 2 and 3) agrees with Duffy's to $3.4\times10^{-15}$. The
default test suite compares whole tables at orders 1 and 2 in 3D and 1 to 3
in 2D, and at order 2 and level 1 in 2D, with bars of ten to twenty times
these differences; the full-accuracy tier adds 3D order 3.

### The threshold and the small-order cap

The identity route is admitted where its growth indicator is at most
$\tau = \min(\tau_{\max}, \tau_0)$; the design note gives $\tau_0$ and the
two changes these kernels need, the magnitude of the negative 3D centre
potential and the table scale of a kernel that grows with the distance.
Without the cap, $\tau_0$ for the 3D table is 18,940 at order 3, 1,894 at
order 5, 174 at order 8, 66.9 at order 10, 30.4 at order 12 and 8.7 at
order 16 (the 3D Laplace table's are 4,820, 756, 105, 50.0, 27.1 and 10.2).
The default cap $\tau_{\max} = 100$ binds up to order 9 in 3D and at every
order in 2D, where $\tau_0$ is above $7\times10^{4}$ at every order up to 16.
On the reference entries of the table:

| Cap | 3D, order 3 | 3D, order 5 | 3D, order 8 | 2D, order 3 | 2D, order 5 | 2D, order 8 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.0e-15 | 1.8e-15 | 2.8e-15 | 7.4e-16 | 3.2e-15 | 3.9e-15 |
| 30 | 1.0e-15 | 1.8e-15 | 2.8e-15 | 7.4e-16 | 3.2e-15 | 3.9e-15 |
| 100 | 1.8e-15 | 1.6e-15 | 2.8e-15 | 1.1e-15 | 3.2e-15 | 3.9e-15 |
| 300 | 1.8e-15 | 1.6e-15 | 1.7e-15 | 2.0e-15 | 3.2e-15 | 3.9e-15 |
| none | 9.3e-14 | 5.6e-15 | 1.7e-15 | 7.5e-14 | 3.3e-12 | 3.4e-14 |

As for Laplace, admitting the identity without a cap costs digits, and the
default cap keeps them. Uncapped, the 2D table of order 5 lost
$3.3\times10^{-12}$ of the scale: within the error target of $10^{-11}$ the
uncapped threshold is set for, but not within the tests' bar of $10^{-12}$,
which the default cap meets with three orders of magnitude to spare.

## Build time and memory

| Dim | Order | Stored entries | Rows (V / S / T) | Identity, first call (s) | Identity, warm (s) | Identity peak RSS (MiB) | Duffy 20/61, first call (s) | Duffy 20/61, second call (s) | Duffy peak RSS (MiB) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 2,510 | 195 / 58 / 13 | 0.076 | 0.044 | 179 | 1.28 | 1.14 | 345 |
| 3 | 5 | 48,230 | 439 / 810 / 1 | 0.30 | 0.18 | 187 | 9.22 | 8.67 | 356 |
| 3 | 8 | 776,096 | 935 / 4,185 / 0 | 2.07 | 0.86 | 264 | 88.8 | 74.8 | 787 |
| 3 | 12 | 8,732,616 | 2,399 / 14,610 / 271 | 18.0 | 5.13 | 1,014 | not measured | not measured | not measured |
| 3 | 16 | 48,854,656 | 4,961 / 31,734 / 4,265 | 96.0 | 19.7 | 4,734 | not measured | not measured | not measured |
| 2 | 3 | 357 | 56 / 7 / 0 | 0.034 | 0.0076 | 178 | 0.11 | 0.0079 | 292 |
| 2 | 5 | 2,641 | 87 / 88 / 0 | 0.046 | 0.013 | 177 | 0.12 | 0.013 | 293 |
| 2 | 8 | 17,008 | 118 / 330 / 0 | 0.073 | 0.023 | 180 | 0.18 | 0.057 | 296 |
| 2 | 12 | 85,788 | 220 / 788 / 0 | 0.20 | 0.051 | 188 | 1.76 | 0.15 | 649 |
| 2 | 16 | 270,784 | 354 / 1,438 / 0 | 0.48 | 0.099 | 214 | 2.24 | 0.47 | 667 |

S counts the slab or strip rows of every axis. Every order from 1 to 16 is
in the {download}`timing results <identity-biharmonic-timings.csv>`, with the
raw series, and the accuracy comparisons are in the
{download}`accuracy results <identity-biharmonic-accuracy.csv>`. In 3D the
identity build was 26 times faster than Duffy's second call at order 3 and
87 times faster at order 8, warm; Duffy was not run above order 8. In 2D,
warm, the identity build was about as fast as Duffy's second call up to
order 5 and about five times faster at order 16; the difference that
matters there is accuracy, above. The routes split as for the Laplace table
of the same order, at every order the Laplace benchmarks list, except at
orders 10 and 12 in 3D, where the higher threshold (66.9 and 30.4 against
50.0 and 27.1) admits 50 and 6 more rows to the identity. With the default
caps no row was refused at any order from 1 to 16 in either dimension.

Each identity row is a fresh process making five calls (three from order 13
in 3D): the first call, then the median of the others. Each Duffy row is a
fresh process making two calls. The identity's first call includes one-time
costs, among them Volumential's enumeration of the stored entries, which the
table class caches per process; a Duffy build performs the same enumeration.
The identity build needs no OpenCL runtime. In 3D its peak memory is about
that of the 3D Laplace identity build of the same order
({doc}`identity-laplace3d`): measured on one host in one session, a fresh
process per kernel making two builds, the peak resident set was 1,149 MiB
(biharmonic) against 1,150 MiB (Laplace) at order 12 and 5,478 MiB against
5,481 MiB at order 16. Peak resident set varies between processes: these
figures are 13% and 16% above those of the timing processes in the table
above.

## Target gradients

The first derivatives of the two potentials, `Biharmonic-Dx` and
`Biharmonic-Dy` in 2D and those and `Biharmonic-Dz` in 3D, are built by the
same builder ({doc}`../design-notes/identity-tables`). They have references
and timings of their own. A derivative has no more than half the symmetry of
its potential, so its table stores about three times the entries in 3D and
twice in 2D.

### Gradient references

`test/reference_data/identity_biharmonic3d_gradient_references.csv` holds 867
targets and modes and `identity_biharmonic2d_gradient_references.csv` 634, at
orders 3, 5, 8, 12 and 16, each with every component. They include points on
the surface of the box and, in 3D, points next to one of its corners, which
are not table entries. The methods are those of the potential's references,
applied to the derivative kernel: rays from the target for a target in the
closed box, a tree of tensor Gauss leaves for one outside, in 80-bit extended
precision. Two resolutions agree within $2.2\times10^{-18}$ (3D) and
$1.1\times10^{-18}$ (2D) of the scale. The generator is
`test/reference_data/generate_identity_biharmonic_gradient_references.py`.
The test suite also checks the rows at orders up to 5 against an integration by
parts of the potential's rows, with the face integrals by Gauss quadrature in
the test, and at order 3 against finite differences.

### Gradient accuracy

"Table" is the largest error of the `Biharmonic-Dx` table on the reference
entries, over the table's largest entry, for both builders at their default
settings. "Hardest rows" is a wider search on the identity's side: at each
order, 139 to 778 targets in 3D and 33 to 234 in 2D, every mode and every
component, each against the reference method. It takes the rows of each route
with the largest growth and the most nodes, the 60 identity rows nearest the
threshold, the four targets nearest the box in every List 1 case, and seeded
random ones. Its scale is the table scale the builder uses, which is up to
1.2 times the table's largest entry from order 3 on.

| Dim | Order | Identity, hardest rows | Identity, table | Duffy 20/61, table |
|---:|---:|---:|---:|---:|
| 3 | 3 | 2.0e-14 | 1.6e-14 | 2.3e-11 |
| 3 | 5 | 5.5e-14 | 1.3e-14 | 1.7e-08 |
| 3 | 8 | 3.0e-13 | 1.6e-13 | 3.6e-06 |
| 3 | 12 | 6.0e-13 | 4.8e-13 | not measured |
| 3 | 14 | 8.7e-13 | not measured | not measured |
| 3 | 16 | 1.5e-12 | 1.9e-13 | not measured |
| 2 | 3 | 8.5e-15 | 6.1e-15 | 3.4e-13 |
| 2 | 5 | 3.5e-15 | 1.9e-15 | 2.0e-10 |
| 2 | 8 | 5.3e-15 | 1.2e-15 | 1.2e-08 |
| 2 | 12 | 1.1e-14 | 3.7e-15 | 4.8e-05 |
| 2 | 16 | 2.6e-14 | 6.8e-15 | 1.1e-02 |

The largest error of the search in 3D is on an identity (V) row at every
order. Slab rows stay within $1.1\times10^{-13}$. These are
measurements on selected rows, not a bound over whole tables.

**No order limit below 16.** The 3D Laplace gradients stop at order 14, where
differentiating the slab rows loses digits. The first version of these tables
did the same and lost $6.8\times10^{-12}$ of the scale at order 13 and
$1.6\times10^{-11}$ at order 16, above the bar of $5\times10^{-12}$. The
biharmonic's derivative needs no differentiation there: its slices are moments
of $1/r$ times an offset. With that, every order from 1 to 16 is within
$1.5\times10^{-12}$ in 3D and $2.6\times10^{-14}$ in 2D, and 16 is the
largest order the builder's configuration accepts. Every row of every case has
a route. In 3D, 8 rows of all cases exceed the node budget at order 14, 368 at
15 and 392 at 16, and are built within the node ceiling.

Entry by entry over the stored entries, the identity and Duffy tables of
`Biharmonic-Dx` differ by $8.2\times10^{-14}$ at order 1 and
$5.2\times10^{-13}$ at order 2 in 3D, and by $1.1\times10^{-15}$ and
$2.7\times10^{-14}$ in 2D. From order 3 on the difference is Duffy's error in
the table above: $2.6\times10^{-11}$, $2.0\times10^{-8}$ and
$6.5\times10^{-6}$ at orders 3, 5 and 8 in 3D.

### Gradient build time and memory

One `Biharmonic-Dx` table through the table manager, each row a fresh process
that builds the table repeatedly: the first build and the median of the
others.

| Dim | Order | Stored entries | Identity, first (s) | Identity, others (s) | Identity peak RSS (MiB) | Duffy 20/61, first (s) | Duffy 20/61, second (s) | Duffy peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 6,816 | 0.068 | 0.039 | 158 | 1.57 | 1.37 | 491 |
| 3 | 5 | 139,408 | 0.25 | 0.22 | 173 | 16.2 | 14.6 | 829 |
| 3 | 8 | 2,294,272 | 1.14 | 1.00 | 406 | 184 | 179 | 1,203 |
| 3 | 12 | 26,026,272 | 6.45 | 6.32 | 1,930 | not measured | not measured | not measured |
| 3 | 16 | 146,022,400 | 36.3 | 37.5 | 6,522 | not measured | not measured | not measured |
| 2 | 3 | 682 | 0.031 | 0.007 | 156 | 0.093 | 0.005 | 379 |
| 2 | 5 | 5,194 | 0.041 | 0.012 | 154 | 1.15 | 0.015 | 728 |
| 2 | 8 | 33,792 | 0.053 | 0.023 | 158 | 1.38 | 0.050 | 732 |
| 2 | 12 | 171,072 | 0.086 | 0.050 | 174 | 1.57 | 0.20 | 742 |
| 2 | 16 | 540,672 | 0.15 | 0.099 | 219 | 1.78 | 0.50 | 788 |

At order 8 in 3D the build takes 1 second instead of 3 minutes, and a third of
the memory. A source derivative costs one gradient table and a change of sign:
`Biharmonic-SrcDx` at order 8 in 3D took 1.6 s with an empty cache, of which
1.5 s built `Biharmonic-Dx`. In 2D Duffy's second build at orders 3 and 5 is as
fast as the identity's, and the gain is accuracy. A cached 3D table of order 16
is a file of 2.3 GB; writing it added 7 s and reading it back took 3 s.

The runs used the machine class, thread cap and PoCL device of the section
below, on a host shared with other work, so times may vary by tens of per cent.
The {download}`gradient timings <identity-biharmonic-gradient-timings.csv>`
have every order measured and the rows of each route, and the
{download}`gradient accuracy <identity-biharmonic-gradient-accuracy.csv>` every
component of the search.

## Second derivatives

The second target derivatives of the two potentials, `Biharmonic-Dxx`,
`Biharmonic-Dxy` and so on, are bases for the tables of other kernels
({ref}`design note <identity-tables-second-derivatives>`). Each component has a table of its
own.

### Second-derivative references

`test/reference_data/identity_biharmonic3d_second_derivative_references.csv`
holds 867 targets and modes and
`identity_biharmonic2d_second_derivative_references.csv` 634, at orders 3, 5, 8,
12 and 16, each with every component. The targets, the modes and the methods
are those of the gradient references, applied to the second-derivative kernel.
Two resolutions agree within $2.0\times10^{-18}$ (3D) and
$2.6\times10^{-18}$ (2D) of the scale. The generator is
`test/reference_data/generate_identity_biharmonic_second_derivative_references.py`.

Two further checks in the test suite share nothing with the references. The sum
of the diagonal components is the Laplace row, up to the sign and, in 2D, a
multiple of the mode integrals. At orders up to 5 the rows are an integration by
parts of the first derivatives' rows, with the face integrals by Gauss
quadrature in the test.

### Second-derivative accuracy

The columns are those of the gradients' table above, and each number is the
largest over the components: all of them for the hardest rows, and
`Biharmonic-Dxx` and `Biharmonic-Dxy` for the tables. The search takes 138 to 584
targets per order in 3D and 33 to 293 in 2D, every mode. It also takes the
rows whose faces use the face recurrence farthest from the target.

| Dim | Order | Identity, hardest rows | Identity, table | Duffy 20/61, table |
|---:|---:|---:|---:|---:|
| 3 | 3 | 4.8e-15 | 4.0e-15 | 8.4e-09 |
| 3 | 5 | 2.6e-14 | 6.0e-15 | 4.4e-06 |
| 3 | 8 | 4.8e-14 | 1.1e-14 | not measured |
| 3 | 12 | 9.1e-14 | 1.3e-14 | not measured |
| 3 | 14 | 2.1e-13 | not measured | not measured |
| 3 | 16 | 1.7e-13 | not measured | not measured |
| 2 | 3 | 1.2e-14 | 8.3e-15 | 3.6e-10 |
| 2 | 5 | 8.1e-15 | 2.8e-15 | 9.6e-07 |
| 2 | 8 | 8.8e-15 | 6.0e-15 | 2.1e-06 |
| 2 | 12 | 2.1e-14 | 4.3e-15 | 1.4e-04 |
| 2 | 16 | 3.9e-14 | 6.3e-15 | not measured |

The largest error of the 3D search is on an identity (V) row at every order.
Slab and tensor rows stay within $3.3\times10^{-14}$. These are measurements on
selected rows, not a bound over whole tables. No order in the range needs a
limit: every order from 1 to 16 is within $2.1\times10^{-13}$ in 3D and $3.9\times10^{-14}$
in 2D, and every row of every case has a route. No stored row exceeds the node budget at any order.

Against Duffy at its default orders, the stored entries differ by at most
$2.8\times10^{-13}$ and $7.3\times10^{-11}$ of the largest entry at orders 1 and 2 in 3D, and by $1.7\times10^{-14}$
and $2.4\times10^{-11}$ in 2D. At order 2 that is Duffy's error. With angular order 40 and
radial order 121 the differences for `Biharmonic-Dxx` and `Biharmonic-Dxy` at
orders 1 and 2 are $2.0\times10^{-12}$ in 3D and $1.2\times10^{-14}$ in 2D.

### Second-derivative build time and memory

One table by `build_identity_table`, each entry a fresh process that builds the
table repeatedly: the first build, which includes about a second of imports,
and the median of the others. These runs used
an older machine than the sections above, a 2013-class Xeon without FMA or
AVX2, with 4 threads and shared with other work, so the times do not compare
with those of the gradients.

| Dim | Order | Stored entries, `Dxx` | `Dxy` | Identity `Dxx`, first / others (s) | `Dxy` (s) | Peak RSS, `Dxx` / `Dxy` (MiB) | Duffy 20/61 `Dxx`, first / second (s) | Duffy peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 6,816 | 12,950 | 1.57 / 0.457 | 1.68 / 0.549 | 179 / 179 | 8.39 / 5.75 | 745 |
| 3 | 5 | 139,408 | 273,622 | 2.33 / 1.18 | 2.57 / 1.41 | 186 / 190 | 49.3 / 46.8 | 762 |
| 3 | 8 | 2,294,272 | 4,554,752 | 7.06 / 5.45 | 8.71 / 6.96 | 250 / 295 | not measured | not measured |
| 3 | 12 | 26,026,272 | 51,881,472 | 33.3 / 31.7 | 47.8 / 44.1 | 740 / 1,272 | not measured | not measured |
| 3 | 16 | 146,022,400 | 291,504,128 | 131 / 120 | 193 / 180 | 3,136 / 6,056 | not measured | not measured |
| 2 | 3 | 682 | 682 | 1.08 / 0.024 | 1.09 / 0.016 | 171 / 170 | 2.38 / 0.044 | 679 |
| 2 | 5 | 5,194 | 5,194 | 1.13 / 0.052 | 1.1 / 0.033 | 171 / 171 | 2.44 / 0.07 | 679 |
| 2 | 8 | 33,792 | 33,792 | 1.19 / 0.113 | 1.14 / 0.068 | 173 / 172 | 2.72 / 0.21 | 682 |
| 2 | 12 | 171,072 | 171,072 | 1.37 / 0.257 | 1.23 / 0.146 | 178 / 176 | 3.24 / 0.639 | 695 |
| 2 | 16 | 540,672 | 540,672 | 1.59 / 0.48 | 1.41 / 0.302 | 199 / 193 | not measured | not measured |

The faces are most of the work: the semi-analytic rule handles nearly all of
them, and the recurrence fewer than one in fifty. In 3D a mixed
component stores about twice the entries of a diagonal one and needs up to 5.9 GiB
of memory at order 16. The {download}`second-derivative timings
<identity-biharmonic-second-derivative-timings.csv>` and
{download}`accuracy <identity-biharmonic-second-derivative-accuracy.csv>` have
every order and component measured.

(identity-biharmonic-stokeslet-kelvin)=
## Stokeslet and Kelvin displacement tables

These are assembled from the second derivatives, the Laplace table and the
mode integrals ({ref}`requests-auto-builds-by-recipe`). The references are
80-bit integrals of $\delta_{ij} \log r$ or $\delta_{ij}/r$ and of
$d_i d_j / r^d$, computed without the base tables. The error is the largest
over all components with $i \le j$, over viscosities from 0.01 to 40 and Poisson's
ratios from -0.9 to 0.499999, relative to the largest reference value of the
component at that order.

| Dim | Order | Entries | Largest error |
|---:|---:|---:|---:|
| 2 | 3 | 118 | 1.6e-14 |
| 2 | 5 | 120 | 3.3e-15 |
| 2 | 8 | 118 | 3.1e-15 |
| 2 | 12 | 120 | 1.4e-14 |
| 2 | 16 | 119 | 1.4e-14 |
| 3 | 3 | 152 | 1.6e-14 |
| 3 | 5 | 155 | 3.0e-14 |
| 3 | 8 | 156 | 8.0e-14 |

These entries are samples, not a bound over whole tables. In 3D the orders
above 8 were built but not compared with references.

Build time and peak memory of one 3D Stokeslet component, each row a fresh
process with 4 threads, on the CPU class of the previous section and shared
with other work. "Manager" adds the storing of the component and its bases in an
empty cache. Times are the first build, then the second where there was one.

| Order | Component | Stored entries | Recipe (s) | Peak RSS (MiB) | Manager (s) | Peak RSS (MiB) | Duffy 20/61 (s) | Largest difference from Duffy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | xx | 139,408 | 1.96 / 1.69 | 220 | 2.08 / 1.80 | 220 | 47.6 / 45.0 | 1.9e-7 |
| 5 | xy | 273,622 | 1.68 / 1.38 | 189 | 1.78 / 1.49 | 202 | 69.2 / 65.6 | 4.4e-6 |
| 8 | xx | 2,294,272 | 9.13 / 8.50 | 512 | 9.84 / 9.22 | 569 | not measured | not measured |
| 8 | xy | 4,554,752 | 8.54 / 6.82 | 293 | 8.90 / 8.23 | 605 | not measured | not measured |
| 12 | xx | 26,026,272 | 56.3 | 1,072 | 66.4 | 1,818 | not measured | not measured |
| 12 | xy | 51,881,472 | 45.8 | 1,275 | 72.3 | 2,514 | not measured | not measured |
| 16 | xx | 146,022,400 | 252 | 3,956 | not measured | not measured | not measured | not measured |
| 16 | xy | 291,504,128 | 199 | 6,049 | not measured | not measured | not measured | not measured |

The difference from Duffy is relative to the component's largest entry and is
Duffy's error at its default orders. A mixed component needs the memory of its
base. Storing it in the cache takes about twice that, so at order 16 expect
about 12 GiB through the table manager, which was not run.

## Third derivatives

The third target derivatives, `Biharmonic-Dxxx`, `Biharmonic-Dxxy` and so on, are
bases for the tables of the stresses and of the displacements' first derivatives
({ref}`design note <identity-tables-third-derivatives>`).

### Third-derivative references

`test/reference_data/stress3d_references.csv` holds 867 targets and modes and
`stress2d_references.csv` 634, at orders 3, 5, 8, 12 and 16, with the integrals of
$d_k / r^d$ and $d_i d_j d_k / r^{d+2}$ for every index. The third derivatives
and the stresses are combinations of these. The targets, the modes and
the methods are those of the second-derivative references. Two resolutions agree
within $1.4\times10^{-18}$ (3D) and $4.2\times10^{-18}$ (2D) of the scale. The
generator is `test/reference_data/generate_stress_references.py`.

The test suite adds two checks that share nothing with the references: the traces,
which are the Laplace gradient's rows, and an integration by parts of the second
derivatives' rows. Both include targets inside the box.

### Third-derivative accuracy

The columns are those of the second derivatives' table above, over all components for
the hardest rows, and over `Biharmonic-Dxxx`, `Biharmonic-Dxxy` and, in 3D,
`Biharmonic-Dxyz` for the tables. The search takes 24 to 68 targets per order,
every mode. It includes the targets nearest a face from inside.

| Dim | Order | Identity, hardest rows | Identity, table | Duffy 20/61, table |
|---:|---:|---:|---:|---:|
| 3 | 3 | 1.8e-14 | 4.7e-14 | 1.2e-06 |
| 3 | 5 | 1.8e-14 | 1.2e-13 | 7.6e-04 |
| 3 | 8 | 2.1e-13 | 6.5e-13 | not measured |
| 3 | 12 | 6.4e-13 | 1.8e-12 | not measured |
| 3 | 14 | 2.4e-13 | not measured | not measured |
| 3 | 16 | 3.2e-13 | not measured | not measured |
| 2 | 3 | 8.0e-15 | 9.8e-15 | 4.6e-08 |
| 2 | 5 | 1.0e-14 | 4.2e-15 | 2.2e-05 |
| 2 | 8 | 3.7e-15 | 7.3e-15 | 4.5e-03 |
| 2 | 12 | 1.8e-14 | 1.7e-14 | 4.6e-02 |
| 2 | 16 | 2.0e-14 | 4.1e-14 | not measured |

The largest table error is relative to the largest sampled entry, the largest row error to
the table scale, which is larger. In 3D the largest error of the search is on an identity (V)
row at every order, and the slab and tensor rows stay within
$5.5\times10^{-14}$. These are measurements on selected rows, not a bound over whole
tables. Every order from 1 to 16 is within $6.5\times10^{-13}$ in 3D and
$2.8\times10^{-14}$ in 2D, so no order below 16 needs a limit, and every row of
every case has a route.

Against Duffy at its default orders, the stored entries differ by at most
$2.6\times10^{-12}$ and $1.5\times10^{-9}$ of the largest entry at orders 1 and
2 in 3D, and by $6.1\times10^{-13}$ and $8.8\times10^{-10}$ in 2D. With angular
order 40 and radial order 121 these become $6.3\times10^{-13}$ and
$2.4\times10^{-12}$ in 3D, and $6.0\times10^{-15}$ and $1.1\times10^{-13}$
in 2D.

### Third-derivative build time and memory

One table by `build_identity_table`, measured as for the second derivatives, on the
same class of machine. The first build includes half a second of imports here. Order
16 in 3D was built once.

| Dim | Order | Stored entries, `Dxxx` | `Dxxy` | Identity `Dxxx`, first / others (s) | `Dxxy` (s) | Peak RSS, `Dxxx` / `Dxxy` (MiB) | Duffy 20/61 `Dxxx`, first / second (s) | Duffy peak RSS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 6,816 | 12,950 | 1.22 / 0.648 | 1.4 / 0.827 | 167 / 167 | 9.66 / 6.14 | 719 |
| 3 | 5 | 139,408 | 273,622 | 2.44 / 1.86 | 2.71 / 2.12 | 178 / 184 | 53.6 / 50.1 | 734 |
| 3 | 8 | 2,294,272 | 4,554,752 | 8.73 / 7.75 | 10.8 / 9.77 | 272 / 336 | not measured | not measured |
| 3 | 12 | 26,026,272 | 51,881,472 | 45 / 42.6 | 62.5 / 59.9 | 966 / 1,650 | not measured | not measured |
| 3 | 14 | 65,571,310 | 130,825,688 | 93.7 / 90.2 | 134 / 126 | 2,066 / 3,868 | not measured | not measured |
| 3 | 16 | 146,022,400 | 291,504,128 | 192 | 288 | 3,239 / 6,047 | not measured | not measured |
| 2 | 3 | 682 | 682 | 0.568 / 0.021 | 0.556 / 0.02 | 155 / 155 | 3.27 / 0.023 | 660 |
| 2 | 5 | 5,194 | 5,194 | 0.592 / 0.042 | 0.613 / 0.043 | 156 / 156 | 3.5 / 0.069 | 660 |
| 2 | 8 | 33,792 | 33,792 | 0.689 / 0.084 | 0.641 / 0.086 | 157 / 157 | 3.59 / 0.212 | 663 |
| 2 | 12 | 171,072 | 171,072 | 0.754 / 0.185 | 0.74 / 0.177 | 163 / 163 | 4.4 / 0.675 | 676 |
| 2 | 16 | 540,672 | 540,672 | 0.946 / 0.345 | 0.935 / 0.344 | 182 / 182 | not measured | not measured |

`Biharmonic-Dxyz` stores as many entries as `Biharmonic-Dxxy` and takes the same time.
The {download}`third-derivative timings
<identity-biharmonic-third-derivative-timings.csv>` and
{download}`accuracy <identity-biharmonic-third-derivative-accuracy.csv>` have
every order and component measured.

(identity-biharmonic-stresses)=
## Stress and displacement-derivative tables

These are assembled from the third derivatives and the Laplace gradients
({ref}`requests-auto-builds-by-recipe`). The error is the largest over the
components, over viscosities from 0.01 to 40 and Poisson's ratios from -0.9 to
0.499999, relative to the component's largest reference value at that
order. "Table" reads each entry from the built table, and "rows" combines the
bases' rows.

| Dim | Order | Entries | By | Stresslet | Kelvin stress | Stokeslet derivative | Kelvin displacement derivative |
|---:|---:|---:|---|---:|---:|---:|---:|
| 2 | 3 | 118 | table | 1.8e-14 | 1.8e-14 | 4.2e-14 | 2.0e-14 |
| 2 | 5 | 120 | table | 2.8e-14 | 2.8e-14 | 4.4e-14 | 2.9e-14 |
| 2 | 8 | 118 | table | 2.0e-14 | 2.0e-14 | 3.0e-14 | 2.1e-14 |
| 2 | 12 | 120 | table | 5.9e-14 | 5.8e-14 | 9.2e-14 | 6.2e-14 |
| 2 | 16 | 119 | table | 6.9e-14 | 7.2e-14 | 9.1e-14 | 7.1e-14 |
| 3 | 3 | 152 | table | 1.7e-13 | 1.7e-13 | 3.0e-13 | 1.8e-13 |
| 3 | 5 | 155 | table | 3.2e-13 | 3.2e-13 | 8.3e-13 | 3.5e-13 |
| 3 | 8 | 156 | table | 2.3e-12 | 2.3e-12 | 3.7e-12 | 2.5e-12 |
| 3 | 12 | 153 | rows | 1.0e-11 | 1.1e-11 | 1.3e-11 | 8.8e-12 |
| 3 | 16 | 156 | rows | 1.6e-12 | 1.9e-12 | 1.9e-12 | 1.9e-12 |

The 3D Laplace gradient rows have the larger share of these errors; their own is up to
$1.6\times10^{-12}$ of their table scale at order 12
({doc}`identity-laplace3d-gradient`), and a stress's largest entry is smaller than
that scale. The row for order 16 in 3D has only the components that need no Laplace
gradient. Order 14 has no references. These entries are samples, not a bound
over whole tables.

Build time and peak memory of one 3D stresslet component, in the form of the
Stokeslet's table above.

| Order | Component | Stored entries | Recipe (s) | Peak RSS (MiB) | Manager (s) | Peak RSS (MiB) | Duffy 20/61 (s) | Largest difference from Duffy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | xxx | 139,408 | 3.50 / 3.24 | 174 | 3.56 / 3.32 | 183 | 51.77 | 1.9e-05 |
| 5 | xxy | 273,622 | 3.85 / 3.54 | 242 | 4.14 / 3.79 | 250 | not measured | 5.8e-05 |
| 5 | xyz | 273,622 | 2.47 / 2.27 | 179 | 2.66 / 2.36 | 190 | 77.21 | 4.3e-04 |
| 8 | xxx | 2,294,272 | 14.69 / 13.85 | 250 | 16.23 / 15.30 | 418 | not measured | not measured |
| 8 | xxy | 4,554,752 | 19.78 / 18.26 | 542 | 19.83 / 20.15 | 690 | not measured | not measured |
| 8 | xyz | 4,554,752 | 12.09 / 11.41 | 298 | 13.64 / 12.86 | 593 | not measured | not measured |
| 12 | xxx | 26,026,272 | 81.07 / 78.31 | 919 | 92.71 / 86.76 | 1,931 | not measured | not measured |
| 12 | xxy | 51,881,472 | 118.63 / 120.61 | 1,637 | 149.33 / 144.98 | 2,702 | not measured | not measured |
| 12 | xyz | 51,881,472 | 65.66 / 63.11 | 1,246 | 89.31 / 83.12 | 2,503 | not measured | not measured |
| 14 | xxx | 65,571,310 | 158.39 | 2,032 | 199.41 | 3,438 | not measured | not measured |
| 14 | xyz | 130,825,688 | 137.12 | 2,861 | not measured | not measured | not measured | not measured |
| 16 | xyz | 291,504,128 | 290.93 | 6,047 | not measured | not measured | not measured | not measured |

The difference from Duffy is Duffy's error at its default orders, as the reference
entries show. A component's memory is that of its larger base. At order 16 through
the table manager the note on the Stokeslet's memory above applies, and it was not
run. The {download}`accuracy results <identity-biharmonic-stress-accuracy.csv>`
name the worst component of each family.

## Environment

The runs of every section but the last four used one host of the Zen 5 EPYC CPU class (AVX-512, hardware FMA),
with OpenMP, OpenBLAS and PoCL each capped at 4 threads. The Duffy builds ran
on the PoCL 7.0 CPU device (LLVM 19.1.7), selected explicitly with no GPU
visible to the process, and every one recorded `batched` routing. The
compile caches (the PoCL kernel cache and `XDG_CACHE_HOME`) persisted across
the runs and were not cleared, so the Duffy first calls ran with a warm
cache; a first call with a cold cache adds code generation and compilation,
which was not measured. Python was 3.12.14, NumPy 2.4.3 and SciPy 1.17.1,
from `uv sync --frozen` of the lock. The measured library code is this
change's table builder; a later commit of the change took the 2D table
scale at the far corner too, which changes the uncapped 2D threshold and the
certificate's scale but no route and no value, and the 2D identity rows were timed again after it. Each time is the
wall time of one `build_identity_table` call or one `build_table` call,
measured with `time.perf_counter()`.

To reproduce one row through the public API:

```python
import time

from volumential.tables.identity import build_identity_table

for _ in range(5):
    t0 = time.perf_counter()
    table, certificate = build_identity_table(3, "Biharmonic", 8)
    print(time.perf_counter() - t0, dict(certificate.rows_by_route))
```
