(unequal-lists)=
# List 3 and List 4 by symmetry class and by plane waves

On an adaptive tree, a large leaf next to smaller boxes brings in two more
lists. List 3 evaluates the multipole expansion of a small box at the nodes of the
leaf. List 4 turns the density on the leaf into the local expansion of the small
box. {doc}`/user-guide/near-field-anatomy` shows both.

The native engines {mod}`volumential.fmm.exp_m2l` and
{mod}`volumential.fmm.taylor_m2l` do this with precomputed matrices. In a 2:1
balanced 3D tree a leaf sees the small boxes at 152 positions. The *stored* route
keeps a matrix for each of them. The *symmetric* route keeps one for each class of
positions that are mirror images of each other. The *planewave* route has no matrix
per position at all. It exists for the 3D Laplace kernel in
{mod}`volumential.fmm.exp_m2l`, and it is the faster one from about eight nodes per
axis on.

## One matrix per class

Let $R$ be one of the 48 signed permutations of the axes, and let $M(c)$ be the
matrix for a small box at position $c$ from the leaf. The nodes of a leaf are a
tensor Gauss grid, so $R$ permutes them. Suppose that $R$ also maps the expansion
functions to each other up to sign. Then

$$
M(R c) = P \, M(c) \, S,
$$

where $P$ is a permutation and $S$ a permutation with signs. One matrix serves
all positions $R c$.

Which $R$ qualify depends on the expansion. The library does not work this out by
hand. It evaluates the expansion functions at a few points and at their images,
and accepts $R$ if the values match to 1e-13 of the largest function. A symmetry
that fails is not used. That costs memory, not accuracy. The result, measured on
the engines:

| Expansion | Basis | Symmetries | Matrices per list |
| --- | --- | --- | --- |
| `ExpM2L`, Laplace and Yukawa in 3D | spherical harmonics | 16 | 12 |
| `TaylorM2L`, Laplace and Yukawa in 3D | recurrence (default) | 4 | 38 |
| `TaylorM2L`, Laplace in 3D | monomial | 16 | 12 |
| `TaylorM2L`, Helmholtz in 3D | monomial | 16 | 12 |
| `TaylorM2L`, Helmholtz in 3D | recurrence | 4, or 2 at high order | 38 or more |
| `TaylorM2L`, biharmonic in 3D | recurrence | 2 at `tol=1e-4`, 1 from 1e-6 on | up to 152 |
| `TaylorM2L`, Laplace, Yukawa and biharmonic in 2D | recurrence | 8 | 3 |
| `TaylorM2L`, Helmholtz in 2D | monomial | 4 | 5 |
| `TaylorM2L`, Helmholtz in 2D | recurrence | 8 | 3 |

The number depends on the kernel, the basis, the order and the tolerance, so take
the table as a guide. `unequal_lists_report()` gives the matrices that a solver
keeps. For Helmholtz the engine picks the basis: monomial at low wave number and
moderate tolerance, else recurrence. In 3D it took the monomial basis at `tol=1e-4`
and 1e-6 for wave numbers up to 6 on the unit cube, and the recurrence basis at
`tol=1e-9` or from wave number 12 on. The recurrence count was 4 there, except for
2 at wave number 25 with `tol=1e-6` or less, and on one level at wave number 12
with `tol=1e-9`.

The last column counts a full set of positions, for kernels whose matrices are the
same on every level. Other kernels need a set per level. The recurrence basis in
3D singles out one axis. It follows the other symmetries only up to the
tolerance of the expansion, so they are not used.

## One product per class

The pairs of a class all multiply the same matrix. So the method

1. copies the data of each pair, permuted and signed, into a row,
2. multiplies all rows by the matrix of the class,
3. undoes the permutation and adds each row to its target.

Step 2 is a dense matrix product, which runs near the peak speed of a core. The
stored route multiplies one matrix by one vector at a time and waits for memory.

{class}`~volumential.fmm.unequal_lists.UnequalListPlan` holds the matrices and the
sorted pairs as plain arrays. The compiled C and the OpenCL form run the same plan
with the same [Loopty](https://github.com/xywei/loopty) kernels under different
schedules. Complex data are passed as twice as many real rows.

(unequal-lists-planewave)=
## Plane waves

Let the small box of a pair have width 1. In a 2:1 balanced tree the large leaf has
width 2, and the boxes are at least 1 apart on one axis. Along that axis two of
their points differ by 1 to 4, on the other axes by at most 4. The solver already
has a rule for this range, the one of its same-level translations:

$$
\frac{1}{r} \approx \operatorname{Re} \sum_{k} \sum_{j} \frac{w_k}{H_k}
  e^{-\lambda_k d} \, e^{i \lambda_k (u \cos\alpha_{kj} + v \sin\alpha_{kj})},
$$

with $d$ the distance along the axis and $u, v$ the other two. A shift multiplies
each wave by a number. So the leaf sends or receives waves as one box, and a pair
costs 320 complex products at `tol=1e-4`, 848 at 1e-7 and 1728 at 1e-10, for any
order of the leaf.

- The small box turns its multipole expansion into waves, or waves into its local
  expansion, as it does for the same-level lists.
- In List 3 the leaf evaluates the waves at its nodes, first over the angles and
  then along the axis.
- In List 4 the leaf turns its density into waves. The density is the polynomial
  through its node values. Its waves are products of integrals in one variable,
  which are sums of spherical Bessel functions, so they carry no quadrature error.
  The option `list4_upsampling` has no effect on this route.

Even and odd parts halve the sums over nodes and angles. All pairs of a box in one
direction share its waves.

The error is that of the rule. Against sums and integrals of $1/r$, over all 152
positions, orders 3 to 20 and tolerances 1e-4, 1e-7 and 1e-10, it stays below the
tolerance. In single precision rounding limits it to a few 1e-6 or less.

The waves are not kept for the whole tree. The pairs are sorted by direction and
target and taken in batches. A batch needs four work arrays: the waves of its
sources, the waves of its targets, and two arrays that hold the boxes between two
steps. At high order the last two are the largest. Each of the four takes at most
2 MB per thread in compiled C and 64 MB on an OpenCL device. Both lists have their own
four, so together they take at most 16 MB per thread or 512 MB on a device. There is
one exception: a batch always has room for the 36 sources that one target can have.
With one thread and order 16 or more that can take more than 2 MB per array, 2.9 MB at
order 16 and `tol=1e-10`. Only the copies of the expansions and node values of the
boxes in the two lists grow with the tree, as on the symmetric route.

{class}`~volumential.fmm.unequal_waves.WavePlan` holds the batches, and
{class}`~volumential.fmm.unequal_waves.WaveTables` the matrices, which solvers of
the same order, tolerance and precision share.

## The option

```python
from volumential.fmm import make_exp_m2l_solver

solver = make_exp_m2l_solver(
    queue, tree, quad_order=8, tol=1e-7, near_field_table=table,
    backend="loopty-c",
    unequal_lists="auto",  # or "planewave", "symmetric" or "stored"
)
u = solver.solve(w * f, f)
print(solver.unequal_lists_report())
```

- `"auto"`, the default, takes with `backend="loopty-c"` the route that was measured
  faster: plane waves for 3D Laplace in `ExpM2L` with `quad_order` of 8 or more, and
  else the symmetric route. It also counts the multiply-adds on the pairs of the
  tree, and stays with the symmetric route if plane waves need more than 0.18 of
  those of the dense matrices. The report then says so. On OpenCL it takes the stored
  route. The other two are tested on OpenCL for their numbers, but they have not been
  timed on a GPU.
- The limit 0.18 is careful. On small and middle trees `"auto"` stays with the
  symmetric route in some cases where plane waves would take up to 8 percent less
  time for the far field. Near the limit the choice can also depend on the number of
  threads, because that sets the size of the batches and so the count. On a tree with
  2265 pairs, order 9 and `tol=1e-7`, `"auto"` took plane waves with 4 threads and the
  symmetric route with 1. The potential then changes, by less than `tol`. Each route
  alone gives the same numbers for any number of threads. Name a route if the result
  must not depend on the threads.
- `"planewave"`, `"symmetric"` and `"stored"` force a route. `"planewave"` raises a
  `ValueError` for other kernels, for `TaylorM2L`, and in the first solve on a tree
  that is not 2:1 balanced. Any other value raises a `ValueError` too.
- `"stored"` is kept for one release as a reference.

The report ({class}`~volumential.fmm.unequal_lists.UnequalListsReport`) gives the
route, the reason, the number of pairs and matrices, and the memory of matrices,
indices and work arrays. Plans are built in the first solve, so the sizes are zero
before it.

## What the symmetric route costs

The table is for `ExpM2L` at `tol=1e-7` in double precision with 4 threads on a
quiet server CPU with AVX2. The tree has 1114 leaves on several levels, refined
towards a ball, and 5320 pairs in each list. Times are medians in milliseconds.
"Before" is the version before this change. "Stored" is the stored route of this
version, which now applies its matrices one pair at a time.

| Order | List 3 and 4: before | stored | symmetric | Whole solve: before | symmetric | Matrices: stored | symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 53 | 22 | 7 | 180 | 135 | 76 MB | 3 MB |
| 6 | 186 | 111 | 15 | 339 | 170 | 255 MB | 11 MB |
| 8 | 457 | 275 | 30 | 669 | 248 | 604 MB | 25 MB |
| 12 | 1520 | 950 | 89 | | | 2038 MB | 85 MB |

At order 12 the two stored forms, old and new, were up to three times slower in
some runs. The table has the fastest run. The symmetric route took the same time
in every run.

"Whole solve" includes the near field. Work arrays and indices of the symmetric
route add 12 to 21 MB here. With AVX-512 the two lists gain more, up to about 40
times against the version before at one thread. A CPU with AVX only gains less.

The gain is smaller, or absent, in these cases:

- **Small trees.** With 120 leaves, order 4 and `tol=1e-4` the lists take about
  1 ms on either route, and the whole solve does not change. In a few such cases a
  list was slower than on the stored route, by less than 0.1 ms.
- **Many right-hand sides on a small tree.** `solve_batch` of `TaylorM2L` takes the
  columns one at a time on the symmetric route, but together on the stored one. On
  the same small tree at order 4 with the monomial basis and 4 threads, the two
  lists take 13 ms against 10 ms for 8 columns, and the solve 74 against 72 ms. With
  up to 4 columns, at order 8, or on the tree of the table, the symmetric route is
  faster. `"auto"` does not look at the number of columns.
- **The default Taylor basis in 3D.** It has more classes. The lists are 3 times
  faster at order 4 and 8 times at order 8 on the tree of the table, and 1.2 and 2.4
  times on the small tree. Its stored route is not faster than before.
- **Memory in single precision at low order.** The work arrays can outweigh the
  matrices: at order 4 and `tol=1e-4` the process grew by 34 MB on the symmetric
  route against 20 MB on the stored one.

Plans are also faster to build, because fewer matrices are evaluated.

## What the plane waves cost

The same tree and CPU, with one thread and without the near field, in double
precision. Times are medians in milliseconds, "solve" is the whole far field, and a
second solver of each kind in the same process differed by less than 2 percent.

| Order | `tol` | List 3 and 4: symmetric | plane waves | Solve: symmetric | plane waves |
| --- | --- | --- | --- | --- | --- |
| 4 | 1e-7 | 16 | 43 | 266 | 294 |
| 6 | 1e-4 | 19 | 19 | 161 | 160 |
| 6 | 1e-7 | 42 | 47 | 378 | 383 |
| 6 | 1e-10 | 68 | 108 | 744 | 787 |
| 8 | 1e-4 | 42 | 21 | 244 | 223 |
| 8 | 1e-7 | 94 | 51 | 598 | 551 |
| 8 | 1e-10 | 150 | 116 | 1126 | 1095 |
| 12 | 1e-4 | 134 | 36 | 594 | 490 |
| 12 | 1e-7 | 285 | 73 | 1467 | 1258 |
| 12 | 1e-10 | 472 | 146 | 2637 | 2309 |
| 16 | 1e-7 | 759 | 136 | 3303 | 2667 |

So plane waves are slower at order 4 and no faster at order 6. From order 8 on the
two lists take 1.3 to 6 times less time. They are a small part of a solve by then,
so the solve gains 2 to 19 percent of its time. With the near field and
`tol=1e-7` it gains 7 percent at order 8 on this CPU. With AVX-512 that is 5
percent at order 8 and 8 percent at order 12.

- **Order 8 at `tol=1e-10`.** With 4 threads both routes take the same time. `"auto"`
  stays with the symmetric route there.
- **Small trees.** With 120 leaves the two lists take 4 ms against 5 ms at order 8
  and `tol=1e-4`, and the solve gains 2 percent. With 4 threads and AVX-512 it is
  equal within noise.
- **Set-up.** The first solve of a process spends 0.3 to 1.3 s on the matrices and
  plans of the two lists on this CPU, later ones with the same order and tolerance
  0.1 to 0.8 s. The symmetric route takes 0.2 to 0.8 s at order 8, 1 to 4 s at order 12
  and 5 to 20 s at order 16. At order 8 or less plane waves can take longer to set up.
- **Memory.** Plane waves save memory at high order and cost memory at order 8. At
  order 12 and `tol=1e-10` with 4 threads the matrices take 9 MB, not 147 MB as on the
  symmetric route or 3.5 GB as on the stored one. The work arrays take 70 MB, not
  19 MB. The process grew by 218 MB with plane waves, 359 MB with the symmetric and
  6.1 GB with the stored route. At order 8 and `tol=1e-7`, where `"auto"` takes plane
  waves, matrices, indices and work arrays take 64 MB against 40 MB on the symmetric
  route, and the process grew by 113 MB against 44 MB.

## References

- M. H. Langston, L. Greengard and D. Zorin, *A free-space adaptive FMM-based PDE
  solver in three dimensions*, Communications in Applied Mathematics and
  Computational Science 6 (2011), 79–122,
  [doi:10.2140/camcos.2011.6.79](https://doi.org/10.2140/camcos.2011.6.79): the 152
  positions and the symmetry classes. They use all 48 symmetries and get 6 classes.
- D. Malhotra and G. Biros, *Algorithm 967: A distributed-memory fast multipole
  method for volume potentials*, ACM Trans. Math. Softw. 43 (2016), article 17,
  [doi:10.1145/2898349](https://doi.org/10.1145/2898349): one matrix product for all
  pairs of a class.
- L. Greengard and V. Rokhlin, *A new version of the fast multipole method for the
  Laplace equation in three dimensions*, Acta Numerica 6 (1997), 229–269,
  [doi:10.1017/S0962492900002725](https://doi.org/10.1017/S0962492900002725): the
  plane-wave rule and its use for translations.
- L. F. Greengard, S. Jiang, M. Rachh and J. Wang, *A new version of the adaptive
  fast Gauss transform for discrete and continuous sources*, SIAM Rev. 66 (2024),
  287–315, [doi:10.1137/23M1572453](https://doi.org/10.1137/23M1572453): the plane
  waves of a polynomial density on a leaf by products of integrals in one variable.
