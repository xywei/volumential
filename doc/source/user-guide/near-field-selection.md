(near-field-selection)=
# Choosing the near-field method

The near field (List 1) can be computed in several ways. They differ in speed,
in memory and in what they ask of the density. The option `near_field` picks one.
Its default, `"auto"`, is the fastest measured method that is safe for the
density you describe, and the report says which one it took and why.

:::{note} Which near-field table am I using?
From `q >= 4` in 3D (`q >= 3` in 2D), supported problems default to
**PDE-conforming projected tables** (`"folded_pde"` or `"pde"`), which assume a
smooth, resolved density on each box. To request exact unprojected tables, pass
`near_field="plain"` (or `pde_conforming=False` on wranglers and
{class}`~volumential.source.VolumePotentialSource`; on
{class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM`, pass
`density="any"` to avoid PDE-conforming projection). Call
`solver.near_field_report()` or `wrangler.near_field_report()` at any time to
inspect which table method is active, its memory cost, and why it was chosen.
:::

## Which method when

| Method | Take it when | Density | Memory | Where |
| --- | --- | --- | --- | --- |
| `"folded_pde"` | the density is smooth on the boxes | resolved | medium | uniform solver, wranglers |
| `"pde"` | as above, and memory matters more than time | resolved | small | uniform solver, wranglers |
| `"folded_svd"` | nothing is known about the density | any | medium to large | uniform solver |
| `"svd"` | as above with less memory, or as a reference | any | small | uniform solver |
| `"sog"` | memory is very short, or the grid has 8 boxes | any | smallest | uniform solver (for 2:1 adaptive trees, use {class}`~volumential.fmm.fast_volume_pareto.FastSOGVolumeFMM`) |
| `"plain"` | the kernel or the density rules the others out | any | largest | wranglers |

A density is *resolved* when polynomials of the given order on each box represent
it to the accuracy you want, with the density taken as zero outside the domain.
Noise is not resolved. A density that does not go to zero at the edge of the
domain is not resolved there either. If you do not know, pass `density="any"`.
See [below](#near-field-density) for what goes wrong otherwise.

One method serves the whole near field. The PDE-conforming tables are accurate
only for the sum over all neighbours of a box, so methods are never mixed
neighbour by neighbour.

- **PDE-conforming tables** (`"pde"`) store the potential of the neighbours in a
  basis of solutions of the PDE ({doc}`/design-notes/pde-conforming-fmm`).
- **Low-rank tables** (`"svd"`) store each matrix as a product of thin factors,
  cut at rounding level.
- **Folded** methods let neighbours that are mirror images of each other share
  one matrix product ({ref}`pde-conforming-list1-fold`). They give the same
  result as the unfolded ones to rounding level and keep extra copies in memory.
- **Sum of Gaussians** (`"sog"`) writes the kernel as a sum of about 20 to 50
  Gaussians and needs no 3D matrices. Its error follows the solver's `tol` down to
  about 1e-12. For the Yukawa kernel it also builds where `kappa` times the box
  size is large. The other compressed tables fail or need gigabytes there, from
  about 20 on.
- **Plain** uses the full near-field table that you pass to the wrangler.

## The uniform solver

{class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` solves the 3D
Laplace and Yukawa equations on uniform grids with compiled C.

```python
from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM

solver = FastNativeVolumeFMM(level=3, quad_order=8, tol=1e-9)
print(solver.near_field_choice.method)  # "folded_pde"

# Noise, or a density that jumps
solver = FastNativeVolumeFMM(level=3, quad_order=8, tol=1e-9, density="any")
print(solver.near_field_choice.method)  # "folded_svd"

# At most 10 MB for the near field
solver = FastNativeVolumeFMM(
    level=3, quad_order=8, tol=1e-9, density="any", near_field_max_bytes=10**7
)
print(solver.near_field_choice.method)  # "sog"

# One method by name
solver = FastNativeVolumeFMM(level=3, quad_order=8, tol=1e-9, near_field="sog")
u = solver.solve(f)
print(solver.near_field_report())
```

The report gives the method, the reason, the memory of the tables, the memory of
copies and work arrays, the build time, and why each other method was not taken.

Only the table of the chosen method is built. A
{class}`~volumential.fmm.near_field_manager.NearFieldManager` does this, and
solvers in one process share its tables. Use it directly to compare methods:

```python
from volumential.fmm.near_field_manager import NearFieldManager

manager = NearFieldManager(quad_order=8, box_extent=0.25, tol=1e-9)
table = manager.get("sog")  # built here, and nothing else
print(table.build_s, manager.memory_bytes("sog"))
```

The options `factoring_mode` and `list1_fold` still work (`list1_fold` is
validated strictly via {func}`~volumential.fmm.list1_fold.validate_list1_fold`,
accepting `bool` or `"auto"`). Each fixes one half of a
table method: `factoring_mode="exact_orbit"` with `list1_fold=False` is `"svd"`.
A combination that contradicts `near_field` raises an error. `solver.config` keeps
the options as you gave them, so you can build another solver from it with other
options. `solver.factoring_mode` is the kind of table in use.

## The wranglers

{func}`~volumential.fmm.driver.make_volume_fmm_wrangler` takes `near_field` and
`density` too, on uniform and adaptive trees. The methods are `"folded_pde"`,
`"pde"` and `"plain"`.

```python
from volumential.fmm.driver import make_volume_fmm_wrangler
from volumential.fmm.pde_conforming import PDEConformingConfig

wrangler = make_volume_fmm_wrangler(
    queue, traversal, kernel, table, quad_order=6,
    near_field="folded_pde",
    pde_conforming=PDEConformingConfig(backend="loopty-c"),
)
```

`"auto"` does what the wranglers did before this option existed: the argument
`pde_conforming` decides, and its default uses `"pde"` from order 4 in 3D and from
order 3 in 2D, else `"plain"`. With `backend="loopty-c"` in 3D it folds, unless
`list1_stream_threshold_bytes` is below 1024, which forces streamed tables. It may
fall back to the plain tables if the engine refuses the problem, and
`wrangler.near_field_report()` then says so. The engine is set up in the first
pass, so call the report after it.

A method that you name is used, or the call raises
{class}`~volumential.fmm.near_field_selection.NearFieldUnsupportedError`. The
message names the methods that work. Some checks run in the first pass.

fp16 tables exist for `"pde"` only. `"folded_pde"` refuses `precision="fp16"`, and
`"plain"` gives an fp32 result with it.

The `near_field="sog"` option and low-rank `"svd"` tables on
{class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` / wranglers are
for uniform trees only; for Sum-of-Gaussians evaluation on **2:1-balanced
adaptive trees**, use
{class}`~volumential.fmm.fast_volume_pareto.FastSOGVolumeFMM` (or table-free
Box-DMK via {mod}`volumential.dmk.box_dmk`). `"folded_pde"` works on a GPU but
is not timed there, so it is not the default.

## Ask without building anything

{func}`~volumential.fmm.near_field_selection.select_near_field_method` is the rule
behind `"auto"`:

```python
from volumential.fmm.near_field_selection import select_near_field_method

choice = select_near_field_method("laplace", quad_order=6, tol=1e-6)
print(choice.rationale)
for other in choice.alternatives:
    print(other.method, other.supported, other.reason)
```

{data}`~volumential.fmm.near_field_selection.NEAR_FIELD_REGISTRY` lists all methods
with the kernels, dimensions, devices and number types that they support.

## Measured times

Near field of the uniform solver in milliseconds, 3D Laplace, 512 boxes, medians
of 9 runs in turn on a shared AVX-512 machine. The tolerance matters for `"sog"`
only.

One thread:

| Order | `folded_pde` | `pde` | `folded_svd` | `svd` | `sog`, 1e-6 | `sog`, 1e-10 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.3 | 3.2 | 1.9 | 4.8 | 5.2 | 7.4 |
| 6 | 6.5 | 14 | 7.4 | 23 | 20 | 31 |
| 8 | 16 | 45 | 29 | 113 | 64 | 87 |
| 10 | 35 | 103 | 54 | 181 | 149 | 238 |
| 12 | 69 | 175 | 161 | 435 | 286 | 462 |

Four threads, with `OMP_WAIT_POLICY=passive`:

| Order | `folded_pde` | `pde` | `folded_svd` | `svd` | `sog`, 1e-6 | `sog`, 1e-10 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 1.0 | 2.4 | 1.6 | 3.1 | 1.4 | 2.1 |
| 6 | 3.6 | 7.9 | 5.9 | 11 | 5.0 | 8.1 |
| 8 | 11 | 19 | 15 | 52 | 15 | 17 |
| 10 | 18 | 39 | 25 | 67 | 33 | 44 |
| 12 | 34 | 64 | 54 | 161 | 66 | 108 |

- `"folded_pde"` leads at every order in both tables, also on an AVX2 machine and
  for the Yukawa kernel at orders 6 and 8. One run was different: at order 8 with
  four threads and without `OMP_WAIT_POLICY=passive`, the sum of Gaussians took
  14 ms and `"folded_pde"` 17 ms.
- At orders below 4 and on very small grids `"auto"` does not fold. `"folded_pde"` was
  faster there too in some runs, by less than a millisecond.
- With a memory limit that rules the folded methods out, `"auto"` takes `"sog"`
  before `"pde"` from four threads on. That is not always the faster one: at order
  12 and tolerance 1e-10 `"sog"` took 108 ms and `"pde"` 64 ms.
- Among the methods for any density `"folded_svd"` leads with one thread. With four
  threads and a tolerance of 1e-6 the sum of Gaussians is about as fast, on this
  machine up to order 8 and on the AVX2 machine from order 8 to 12. `"auto"`
  takes `"folded_svd"`, which is accurate to rounding level.
- On small grids the sum of Gaussians gains. On 8 boxes it was the fastest method
  at orders 4 and 8 (0.2 and 0.8 ms), and on 64 boxes with four threads at orders 4
  and 6. `"auto"` does not use this, since less than a millisecond is at stake.
- Without `OMP_WAIT_POLICY=passive` the unfolded methods ran up to fifteen times
  slower with four threads, because the threads of OpenMP and of OpenBLAS compete.
  The folded methods and the sum of Gaussians do not have this problem.
- The far field is the same for all methods, so the whole solve gains less. At order
  8, tolerance 1e-6 and one thread it took 47 ms with `"folded_pde"`, 73 ms with
  `"pde"`, 55 ms with `"folded_svd"`, 125 ms with `"svd"` and 91 ms with `"sog"`.
- Run times on this machine vary by about 20 % between repeats.

Memory after a solve with one thread, 512 boxes, tables plus copies and work
arrays:

| Order | `folded_pde` | `pde` | `folded_svd` | `svd` | `sog`, 1e-9 |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.1 + 5.5 MB | 0.1 + 0.5 MB | 0.2 + 6.8 MB | 0.2 + 0.5 MB | 0.01 + 0.5 MB |
| 8 | 4.2 + 26 MB | 4.2 + 3.0 MB | 5.7 + 41 MB | 5.7 + 3.9 MB | 0.03 + 4.2 MB |
| 12 | 19 + 65 MB | 19 + 7.1 MB | 30 + 126 MB | 30 + 12 MB | 0.06 + 14 MB |

These numbers count every array that is held, each once. The work arrays of the
sum of Gaussians are two arrays of the size of the density and live only during an
apply. The builds took from less than 0.1 s to 5 s for the compressed tables, growing
with the order, and less than 0.1 s for the sum of Gaussians.

`near_field_max_bytes` is held against an estimate that is made before the build.
{func}`~volumential.fmm.near_field_selection.estimate_near_field_memory` counts all
arrays that the table and the solver keep for the near field and adds a margin. At orders 2 to 12, on 8 to 4096
boxes, with 1 and 4 threads, the memory in the report was never above it. The
estimate was at most 1.3 times that memory where more than 1 MB was in use.
The limit does not cover arrays that live only during the build or a solve,
except the two of the sum of Gaussians. At order 12 the build of a `"pde"` table
reached 440 MB. It also leaves dense operators in caches of the process, for
later builds: 8 MB at order 8 and 79 MB at order 12 for `"pde"`, 4 and 48 MB for
`"svd"`. The report does not count these. Solvers of different grid sizes that share
a table each add their own folded copies, and the report counts all of them.

(near-field-density)=
## What happens to densities that are not resolved

Difference from `"svd"`, relative to the largest value of the near field, on 512
boxes for the Laplace kernel at tolerance 1e-6:

| Order | Noise, `folded_pde` | Smooth but not zero at the edge, `folded_pde` | Smooth bump, `folded_pde` | Noise, `sog` |
| --- | --- | --- | --- | --- |
| 4 | 6e-2 | 2e-6 | 1e-7 | 6e-9 |
| 6 | 0.7 | 2e-6 | 2e-10 | 1e-8 |
| 8 | 6 | 2e-6 | 3e-13 | 2e-8 |
| 12 | 1e3 | 5e-6 | 2e-14 | 2e-8 |

With noise the PDE-conforming methods are wrong, and more so at high order. With a
density that jumps to zero at the edge of the domain they lose digits near that
edge, and a higher order does not bring them back. Pass `density="any"` in both
cases.

## Related

- {doc}`engine-selection` chooses the far field.
- {ref}`pde-conforming-list1-fold` explains and times the fold.
- {ref}`pde-conforming-accuracy` has the accuracy of the PDE-conforming tables.
