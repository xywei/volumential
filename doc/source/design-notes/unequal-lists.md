(unequal-lists)=
# List 3 and List 4 by symmetry class

On an adaptive tree, a large leaf next to smaller boxes brings in two more
lists. List 3 evaluates the multipole expansion of a small box at the nodes of the
leaf. List 4 turns the density on the leaf into the local expansion of the small
box. {doc}`/user-guide/near-field-anatomy` shows both.

The native engines {mod}`volumential.fmm.exp_m2l` and
{mod}`volumential.fmm.taylor_m2l` do this with precomputed matrices. In a 2:1
balanced 3D tree a leaf sees the small boxes at 152 positions. The *stored* route
keeps a matrix for each of them. The *symmetric* route, described here, keeps one
for each class of positions that are mirror images of each other.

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

## The option

```python
from volumential.fmm import make_exp_m2l_solver

solver = make_exp_m2l_solver(
    queue, tree, quad_order=8, tol=1e-7, near_field_table=table,
    backend="loopty-c",
    unequal_lists="auto",  # or "symmetric" or "stored"
)
u = solver.solve(w * f, f)
print(solver.unequal_lists_report())
```

- `"auto"`, the default, takes the symmetric route with `backend="loopty-c"`, where
  it was measured faster, and the stored route on OpenCL. The symmetric route is
  tested on OpenCL for its numbers, but it has not been timed on a GPU.
- `"symmetric"` and `"stored"` force a route. Any other value raises a
  `ValueError`.
- `"stored"` is kept for one release as a reference.

The report ({class}`~volumential.fmm.unequal_lists.UnequalListsReport`) gives the
route, the reason, the number of pairs and matrices, and the memory of matrices,
indices and work arrays. Plans are built in the first solve, so the sizes are zero
before it.

## What it costs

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
