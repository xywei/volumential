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
that fails is not used. That costs memory, not accuracy. The result:

| Expansion | Symmetries | Matrices per list |
| --- | --- | --- |
| spherical harmonics (`ExpM2L`), Laplace and Yukawa | 16 | 12 |
| `TaylorM2L`, `basis="monomial"`, and Helmholtz in 3D | 16 | 12 |
| `TaylorM2L`, default basis, Laplace and Yukawa in 3D | 4 | 38 |
| `TaylorM2L`, biharmonic in 3D | 1 | 152 |
| `TaylorM2L`, Laplace, Yukawa and biharmonic in 2D | 8 | 3 |
| `TaylorM2L`, Helmholtz in 2D | 4 | 5 |

The last column counts a full set of positions, for kernels whose matrices are the
same on every level. Other kernels need a set per level. The default Taylor basis
in 3D singles out one axis. It follows the other symmetries only up to the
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
server CPU with AVX2. The tree has 1114 leaves on several levels, refined towards
a ball, and 5320 pairs in each list. Times are medians in milliseconds. "Before"
is the version before this change. "Stored" is the stored route of this version,
which now applies its matrices one pair at a time and is faster too.

| Order | List 3 and 4: before | stored | symmetric | Whole solve: before | symmetric | Matrices: stored | symmetric |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 55 | 26 | 11 | 458 | 408 | 76 MB | 3 MB |
| 6 | 183 | 118 | 29 | 642 | 495 | 255 MB | 11 MB |
| 8 | 400 | 284 | 61 | 1247 | 878 | 604 MB | 25 MB |
| 12 | 1416 | 957 | 192 | | | 2038 MB | 85 MB |

"Whole solve" includes the near field, which is most of what remains. Work arrays
and indices of the symmetric route add 12 to 21 MB here. With AVX-512 the two lists
gain more, up to about 40 times against the version before at one thread.

On small trees the gain shrinks. With 120 leaves, order 4 and `tol=1e-4` the lists
take about 1 ms on either route, and the whole solve does not change. In four
such cases List 3 alone was slower than on the stored route, by less than 0.1 ms.
The default Taylor basis in 3D gains less, a factor of 2 to 5 on the tree of
the table with AVX2, since it has more classes. Plans are also faster to build,
because fewer matrices are evaluated.

## References

- M. H. Langston, L. Greengard and D. Zorin, *A free-space adaptive FMM-based PDE
  solver in three dimensions*, Commun. Appl. Math. Comput. Sci. 6 (2011), 79–122,
  [doi:10.2140/camcos.2011.6.79](https://doi.org/10.2140/camcos.2011.6.79): the 152
  positions and the symmetry classes. They use all 48 symmetries and get 6 classes.
- D. Malhotra and G. Biros, *Algorithm 967: A distributed-memory fast multipole
  method for volume potentials*, ACM Trans. Math. Softw. 43 (2016), article 17,
  [doi:10.1145/2898349](https://doi.org/10.1145/2898349): one matrix product for all
  pairs of a class.
