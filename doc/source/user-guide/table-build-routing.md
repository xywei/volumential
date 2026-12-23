# Near-field table build routing

Near-field tables come from these builders:

- **Target-grouped active-orthant batched Duffy**
  ({mod}`volumential.tables.table`) — OpenCL kernel for
  scale-invariant kernels (Laplace, Biharmonic, Stokes/Kelvin stresses, derivatives,
  RBFs). Groups canonical entries by `(case, target)` so radial Duffy
  quadrature nodes and kernel evaluations are reused across all $q^d$ source
  modes and skipped over inactive orthants.
- **Fast separable windowed RKE** ({mod}`volumential.tables.windowed_rke`) —
  Helmholtz and Yukawa potentials, complex wavenumbers included
  ({doc}`windowed-rke-tables`). The automatic builder uses it for these
  tables up to order 8 ({ref}`requests-auto-builds-by-windowed-rke`).
  Registered with `build_method = ExternalAssembly`; the automatic builder's
  records have `provenance_method = "windowed_rke"`.
- **Identity recurrences** ({mod}`volumential.tables.identity`) — 3D Laplace
  with Laplace-Dx, -Dy and -Dz (orders 1 to 14), 2D Laplace with Laplace-Dx
  and Laplace-Dy, and 2D and 3D Biharmonic with Biharmonic-Dx, -Dy and (3D)
  -Dz, from a dimension-reducing identity in the Legendre basis, host code without OpenCL
  ({doc}`identity-tables`). The manager's automatic builder
  (`get_table(..., builder="auto")`, the default) takes the pairs of
  {data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS` to
  it, every pair the module builds, when the request is one it builds
  ({ref}`requests-auto-builds-by-identity`). Any other request, an order-17
  Laplace table or an order-15 3D Laplace gradient table for instance, goes to Duffy
  quadrature. `builder="duffy"` always builds by Duffy quadrature. Registered with `build_method = ExternalAssembly` and
  `provenance_method = "identity"`.
- **Recipes** ({mod}`volumential.tables.recipes`) — tables that are linear
  combinations of the identity-built ones, assembled without quadrature:
  Laplace and biharmonic source derivatives, Biot–Savart components, the
  components of the Stokeslet and of the Kelvin displacement, their first
  derivatives, the stresses, the biharmonic's second and third derivatives, and
  the constant kernel ({ref}`requests-auto-builds-by-recipe`). The automatic builder uses them.
  Registered with `build_method = ExternalAssembly` and
  `provenance_method = "recipe"`.

(requests-auto-builds-by-identity)=
## Requests the automatic builder takes to the identity

For a pair of
{data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`,
`builder="auto"` builds by the identity builder a request for the pair's own
table. An option given as `None` counts as not given.

| request | built by |
|---|---|
| an order up to {func}`~volumential.tables.identity.layout.max_identity_order` (16 by default, 14 for the 3D Laplace gradients) | identity |
| a higher order | Duffy |
| `sumpy_knl` equal to the `kernel_type`'s own kernel | identity |
| any other `sumpy_knl` | Duffy |
| `kernel_extra_kwargs` empty, or with every value `None` | identity |
| `kernel_extra_kwargs` with a value | Duffy |
| `dtype` (of the request or the manager) `float64`, `complex128`, `float32` or `complex64` | identity |
| a `dtype` that float64 neither casts to safely nor is listed above (`float16`) | Duffy |
| `identity_config` | identity |
| `build_config`, `symmetry_source_direction` or any other request option | Duffy |
| manager options `progress_bar`, `queue`, `cl_ctx`, `verbose`, `use_symmetry=True` | identity |
| `use_symmetry=False` or any other table option on the manager | Duffy |

The identity builder computes in double precision and the cache record keeps
it. A `float32` or `complex64` request, with `builder="auto"` or
`builder="identity"`, gets the stored values rounded to its dtype when the
table is built or loaded, so one record serves requests of every dtype. An
entry outside the narrower dtype's range (at an extreme `root_extent`) raises
an error instead of becoming infinite.

The name matters: a generic `kernel_type` such as `repr(knl)` with a
`sumpy_knl` is a slot of its own and is built by Duffy quadrature even where
the kernel is one of the pairs'. Ask for the pair by its name. (Kernels with
a recipe, below, are recognized under any name.)

(requests-auto-builds-by-recipe)=
## Requests the automatic builder assembles by a recipe

A recipe writes a table as a sum of coefficients times other tables. With
$T_a$ the table of the target derivative along axis $a$, of the Laplace kernel
(also for Biot–Savart) or of the biharmonic, $T_{ij}$ the table of the
biharmonic's second derivative along axes $i$ and $j$, $T_{ijk}$ that of its
third derivative, $T$ the Laplace table and $M$ the integrals of the source modes:

| kernel | dimensions | table | orders under auto |
|---|---|---|---|
| Laplace source derivative (`"Laplace-SrcDx"`, `"Laplace-SrcDy"`, `"Laplace-SrcDz"`) | 2, 3 | $-T_a$ | 1 to 16 in 2D, 1 to 14 in 3D |
| Laplace directional source derivative along a constant vector $n$ | 2, 3 | $-\sum_a n_a T_a$ | as above |
| Biharmonic source derivative (`"Biharmonic-SrcDx"`, `"Biharmonic-SrcDy"`, `"Biharmonic-SrcDz"`) | 2, 3 | $-T_a$ | 1 to 16 |
| Biharmonic directional source derivative along a constant vector $n$ | 2, 3 | $-\sum_a n_a T_a$ | 1 to 16 |
| {func}`~volumential.kernels.free_space.biot_savart` | 3 | plus or minus one $T_a$; zero on the diagonal | 1 to 14 |
| Stokeslet component $(i, j)$ of viscosity $\mu$ | 2, 3 | $-(\delta_{ij} T + T_{ij})/\mu$, plus $\delta_{ij} M / (8\pi\mu)$ in 2D | 1 to 16 |
| Kelvin displacement component $(i, j)$ of shear modulus $\mu$ and Poisson's ratio $\nu$ (plane strain in 2D) | 2, 3 | $-(\delta_{ij} T + a T_{ij})/\mu$, plus $a\, \delta_{ij} M / (8\pi\mu)$ in 2D, with $a = 1/(2(1 - \nu))$ | 1 to 16 |
| Target derivative along axis $k$ of either component | 2, 3 | $-(\delta_{ij} T_k + a T_{ijk})/\mu$ with the Laplace $T_k$ ($a = 1$ for the Stokeslet) | 1 to 16 in 2D; in 3D 1 to 14, and to 16 for $i \ne j$ |
| Source derivative along axis $k$ of either component | 2, 3 | minus the row above | as above |
| Stresslet component $(i, j, k)$ | 2, 3 | $-2 T_{ijk} - \delta_{ij} T_k - \delta_{ik} T_j - \delta_{jk} T_i$ with the Laplace $T_k$ | 1 to 16 in 2D; in 3D 1 to 14, and to 16 for three different axes |
| Kelvin stress component $(i, j)$ for the force $k$, Poisson's ratio $\nu$ (plane strain in 2D) | 2, 3 | $-2a T_{ijk} - 2a\nu\, \delta_{ij} T_k - \delta_{ik} T_j - \delta_{jk} T_i$ with the Laplace $T_k$ | as above |
| Second or third derivative of the biharmonic along axes, each in the target or the source | 2, 3 | plus or minus $T_{ij}$ or $T_{ijk}$ | 1 to 16 |
| `"Constant"` | 1, 2, 3 | integrals of the source modes, products of Gauss weights | any |

A single term with coefficient 1 or -1 copies the other table bit for bit.
The vector $n$ is used as given, not normalized.

Only `"Constant"` and the `Laplace-SrcD*` and `Biharmonic-SrcD*` names are
registered. The biharmonic tables are built per source box level
(`source_box_level`), as its potential is. Pass any other kernel as `sumpy_knl`, under a `kernel_type` of your choice:

```python
from sumpy.kernel import DirectionalSourceDerivative, LaplaceKernel

kernel = DirectionalSourceDerivative(LaplaceKernel(3), "n")
table, _ = manager.get_table(
    3, "my-dipole", q_order=6, sumpy_knl=kernel,
    symmetry_source_direction=[0.0, 0.6, 0.8],
)
```

The direction may also come as the kernel argument a Duffy build needs
(`kernel_extra_kwargs={"n": ...}`, or components `n0`, `n1`, ...); if several
are given they must be equal. The record stores the direction, and a request
for another one rebuilds the table. So does a request whose `sumpy_knl` is not
the kernel the record was assembled for.

(stokes-and-kelvin-by-recipe)=
**Stokes flow and elasticity.** The kernels are sumpy's `StokesletComponentKernel` and
`ElasticityComponentKernel` (`StokesletKernel` and `ElasticityKernel` in older
versions), with their constants as kernel arguments, and
{func}`~volumential.kernels.free_space.stokes_velocity` and
{func}`~volumential.kernels.free_space.kelvin_displacement`, with the constants
built in:

```python
from sumpy.kernel import ElasticityComponentKernel

table, _ = manager.get_table(
    3, "my-displacement-xy", q_order=6, source_box_level=2,
    sumpy_knl=ElasticityComponentKernel(3, 0, 1),
    kernel_extra_kwargs={"mu": 1.5, "nu": 0.3},
)
```

The factor $1/\mu$ is part of the table, as it is for a Duffy table. The record
stores the coefficients and the constants, and a request with other values
rebuilds the table. The values are compared exactly. At $\nu = 1/2$ the
displacement is the Stokeslet, bit for bit. Each source box level has a table
of its own, also in 3D. In 2D sumpy's $\log r$ has no length scale, so the
diagonal components change by a constant from level to level, and the tables
include it.

Components $(i, j)$ and $(j, i)$ are the same function.
{class}`~volumential.source.VolumePotentialSource` builds and stores one table
for both, under the name of the component with $i \le j$. When you call the
manager yourself, pass that component
({func}`~volumential.tables.recipes.ordered_tensor_component` gives it) to do
the same. {func}`~volumential.fmm.flatiron.stokes_near_field_tables` builds the
tables that the Flatiron Stokes solver takes.

The first derivatives are sumpy's `AxisTargetDerivative` and
`AxisSourceDerivative` around these kernels, which take the same constants. The
stresses are sumpy's `StressletComponentKernel` and
`ElasticityStressComponentKernel`, and
{func}`~volumential.kernels.free_space.stokes_stress` and
{func}`~volumential.kernels.free_space.kelvin_stress`. None of the stresses
depends on $\mu$. Sumpy's two kernels have it as an argument, which a request may
give or leave out, and one record serves every value. The Kelvin stress in the
table is that of `kelvin_stress`. Sumpy's kernel may differ from it by a sign and,
in some versions, by a factor 3 in place of 2 on the cubic term in 2D. The recipe
reads both off the installed kernel, so the table is that kernel's, as a Duffy
table would be. The stresslet is the same function for every order of its three
axes, the Kelvin stress for either order of $i$ and $j$, and a derivative of the
biharmonic for every order of its axes; `ordered_tensor_component` and
`VolumePotentialSource` treat them as they treat the components above.

A constant that is missing, complex, symbolic or an array, a zero $\mu$ and
$\nu = 1$ go to Duffy quadrature. So do second derivatives of the Stokeslet
and the Kelvin displacement, and derivatives of the stresses.

The automatic builder uses a recipe when the identity builder makes every
base table at the requested order. The dtype, `identity_config` and manager
options are treated as for the identity builder. These go to Duffy
quadrature:

- an order above the limits in the table;
- `builder="duffy"`, a `build_config`, or any other request option;
- a registered name with a `sumpy_knl` that is not its own kernel;
- a kernel that only resembles one above: a subclass, another scaling, or a
  further derivative;
- a viscosity or Poisson's ratio that the kernel needs and the request does not
  give as a real number, or for which the kernel is singular;
- a directional derivative without a direction, with the zero vector, or
  with one that is symmetric only approximately (two components, or a
  component and zero, that differ by more than rounding but less than a
  relative $10^{-5}$ or an absolute $10^{-8}$).

The base tables are fetched from the cache, or built and stored there, so a
first request for `"Laplace-SrcDx"` also leaves a `"Laplace-Dx"` record. A
base slot holding a table you registered yourself is neither used nor
replaced. `force_recompute=True` rebuilds the bases too. The record's
provenance names the recipe and, under `provenance_base0_`,
`provenance_base1_` and so on, each base, its coefficient and its own
provenance. `builder="identity"` still refuses these kernels.
{func}`~volumential.tables.recipes.build_recipe_table` builds such a table
without a cache.

(requests-auto-builds-by-windowed-rke)=
## Requests the automatic builder assembles from windowed channels

`builder="auto"` assembles the table of a Helmholtz or Yukawa potential from
windowed channels ({doc}`windowed-rke-tables`), in 2D and 3D. Give the
parameter as a kernel argument:

```python
import numpy as np
from sumpy.kernel import HelmholtzKernel

screened, _ = manager.get_table(
    3, "Yukawa", q_order=6, source_box_level=2, kernel_extra_kwargs={"lam": 5.0})
wave, _ = manager.get_table(
    3, "my-helmholtz", q_order=6, source_box_level=2,
    sumpy_knl=HelmholtzKernel(3), kernel_extra_kwargs={"k": 5.0},
    dtype=np.complex128)
```

A Helmholtz table is complex, so its request (or the manager) needs a complex
`dtype`.

| request | built by |
|---|---|
| `"Yukawa"`, or any other name with `sumpy_knl` a `YukawaKernel`, and a positive `lam` | windowed channels |
| any name with `sumpy_knl` a `HelmholtzKernel` and a positive `k` | windowed channels |
| the same with a complex `k` whose imaginary part is positive (`HelmholtzKernel(dim, allow_evanescent=True)`) | windowed channels, damped assembly |
| any name with `sumpy_knl` a diagonal {func}`~volumential.kernels.free_space.maxwell_vector_potential` | windowed channels: it is the 3D Helmholtz potential |
| an order above 8 | Duffy, with a `RuntimeWarning` |
| `abs(k)` or `lam` times the source box width above 16 | Duffy, with a `RuntimeWarning` |
| a `k` or `lam` of zero, negative, not finite, or below about 1e-154 over the box width; a complex `lam`; a `k` with a negative imaginary part | Duffy, with a `RuntimeWarning` |
| `dtype` (of the request or the manager) `complex128` or `complex64`, and `float64` or `float32` for Yukawa | windowed channels |
| any other `dtype` | Duffy |
| `builder="duffy"`, a `build_config`, or any other request option | Duffy |
| another registered name with one of these kernels, or a derivative, subclass or other scaling of them | Duffy |

The warning names the limit that was exceeded. The limits are the range in
which these tables were compared with references: there the largest error was
about 1e-11 of the table's largest entry, close to
`abs(k) * box width = 16`, and about 4e-12 below 12. A Duffy
table at its default quadrature orders is much less accurate at order 8, and
at a high wavenumber, so set a `build_config` when you see the warning.

The table for each parameter value is a record of its own, stored under a
`kernel_type` that spells the value, such as `"Yukawa[lam=5.0]"`,
`"Helmholtz[k=5.0]"` or `"Helmholtz[k=(5+1j)]"`. So a sweep over parameters
keeps every table, and all requests for one potential share a record whatever
name they use. Values are compared exactly: 5.0 and the next larger float are
two tables. Do not use such a name for a table of your own. Tables built by Duffy quadrature stay in the slot of the name the
request used, as before, and hold one parameter value at a time.

The channels depend on the dimension and the order only. They are stored
beside the cache in `<cache file>.windowed/` and serve every parameter value
and box level.

## Duffy routings

Behind the batched Duffy kernel sits a slower scalar per-entry builder. Which
Duffy route ran affects both runtime and convergence at identical quadrature
orders, so every Duffy build records one of four routings:

`batched`
: the target-grouped OpenCL Duffy kernel ran.

`scalar`
: the scalar builder was chosen **up front** because the batched path was not
  eligible (e.g. unsupported kernel, or `get_table` was called with neither a
  `queue` nor a `cl_ctx`). Logs `[duffy:builder] mode=scalar` at `INFO` with
  no warning; if a build is unexpectedly slow, check that a queue reached the
  manager.

`scalar-adaptive`
: the scalar builder ran because `DuffyBuildConfig` requested adaptive
  quadrature.

`scalar-fallback`
: the batched build was attempted and **raised**. This routing is never silent.

## Loud fallback and provenance recording

A `scalar-fallback` announces itself with a logged `WARNING`, a
`[duffy:builder] mode=scalar-fallback` line, and a `RuntimeWarning` carrying
the kernel class, dimension, exception type, and reason.

Every built table records:

- `table.build_routing` (`batched`, `scalar`, `scalar-adaptive`, or
  `scalar-fallback`) and, on fallback, `table.build_fallback_reason`;
- `table.builder_revision` (`DUFFY_BUILDER_REVISION`), persisted with the
  SQLite v5.0 payload so cache loads preserve build provenance.

Inspect `table.build_routing` directly when recording table-timing benchmarks
({doc}`../benchmarks/index`).

## Strict mode

```bash
export VOLUMENTIAL_DUFFY_NO_FALLBACK=1
```

turns a batched-build fallback into a `RuntimeError` instead of falling back to
the scalar builder. Any value other than unset, `0`, `false`, `no`, or `off`
enables strict mode.

Strict mode is also enforced on the **load** path: a cached Duffy table is
refused with `UnverifiedBuildRoutingError` when its recorded routing is
`scalar-fallback`, `unknown`, or unrecognized. Rebuild with
`force_recompute=True` or unset the switch to accept cached data.

Externally assembled tables (`build_method = ExternalAssembly`, such as
windowed RKE tables registered via `register_external_table`) are exempt from
Duffy routing strictness; their provenance is verified by build method,
provenance metadata, and payload checksum.

Strictness is an environment variable rather than a `DuffyBuildConfig` field so
toggling operational policy never invalidates cached numerical tables.

## `DuffyBuildConfig` radial rules and complex kernels

`DuffyBuildConfig(regular_quad_order=..., radial_quad_order=..., radial_rule=...)`
controls the tensor angular and radial quadrature rules:

- `"tanh-sinh-fast"` (default): double-precision tanh-sinh rule with $2n + 1$
  steps of $1 / \sqrt{n}$ for $n = \text{radial\_quad\_order}$. Fast and works
  at arbitrary radial orders.
- `"tanh-sinh"`: {mod}`mpmath` tanh-sinh rule at level
  `max(3, radial_quad_order // 5)` (capped at `radial_quad_order < 85`, above
  which `ValueError` is raised; use `"tanh-sinh-fast"` for higher orders).
- `"adaptive"`: adaptive scalar integration (`scalar-adaptive` routing).

Both batched and scalar builders preserve complex kernel values and cast to the
table dtype once at the end. A real table discards imaginary parts only when
they are at most `256 * eps` of the largest real magnitude (as for 2D Yukawa
evaluated through a complex Hankel form); genuinely complex kernels (such as 2D
Helmholtz) built into a real table raise `RuntimeError`.

(cached-records-under-auto)=
## Stored records under the automatic builder

The manager's cache keeps one record per slot,
`(dim, kernel_type, q_order, source_box_level)`, whichever builder made it.
For a request that the automatic builder builds by the identity builder
({ref}`requests-auto-builds-by-identity`) or by a recipe
({ref}`requests-auto-builds-by-recipe`), `get_table` treats the record in the slot as follows.
Helmholtz and Yukawa potentials have slots of their own, described after the list.

- A record that Duffy quadrature built (`build_method = "DuffyRadial"`), as
  an older cache, a request with a `build_config` or a `builder="duffy"`
  request can leave it, is not served by a writable manager. `get_table`
  rebuilds the table once by that builder, replaces the record, logs
  a `WARNING` naming the slot, and serves the new record from then
  on. A read-only manager serves a Duffy record it can load with a
  `RuntimeWarning` naming the slot; open the cache writable once to replace
  it. It cannot load a `float64` Duffy record for a `float32` or `complex64`
  request, and raises `RuntimeError`, as before.
- When a stored record fails to load, or `force_recompute=True` is passed,
  the rebuild takes the request as given. The Duffy `build_config` cached
  with the record is re-applied only to a rebuild by Duffy quadrature (a
  request the automatic builder builds by Duffy, or `builder="duffy"`).
- A table built by Duffy quadrature (with `builder="duffy"`, with a
  `build_config` under the automatic builder, or by
  `compute_and_update_table`) is returned but not stored when the slot holds
  a record another builder made (`build_method = "ExternalAssembly"`), the
  automatic builder builds the slot by another builder for a request without
  options (or with only the kernel options of this one, where the name alone
  does not give the kernel), and such a request loads that record. That record stays the one
  automatic requests are served, so a later Duffy request for the slot builds
  its table again; a record they cannot load (a corrupted payload, say) is
  replaced as before. To reuse Duffy tables beside the automatic ones, keep
  them in a cache file of their own, as the test suite does.

The second and third target derivatives of the biharmonic are stored under
names of their own, `"Biharmonic-Dxx"`, `"Biharmonic-Dxy"`, `"Biharmonic-Dxyz"`
and so on, the axes in increasing order. They are bases for other kernels' tables
({data}`~volumential.tables.identity.layout.INTERNAL_IDENTITY_KERNELS`): the
manager builds one by the identity when asked for it by name, at orders 1 to
16, under the conditions of
{ref}`requests-auto-builds-by-identity`, but does not list the names among its
supported kernels. The tables of the Stokeslet and of the Kelvin displacement,
of their first derivatives and of the stresses are assembled from them, so a request for one of those leaves records under
these names too.

{class}`~volumential.source.VolumePotentialSource` used to store the tables of
the Stokeslet's components $(i, j)$ and $(j, i)$, and of the Kelvin
displacement's, as two records. A request for a component with $i > j$ still
uses the record under its own name when the cache holds no other, and that
source then uses it for both orders. A request for the component with $i < j$
does not look for the other one's record: it builds the table, or fails on a
read-only cache, as before.

{class}`~volumential.source.VolumePotentialSource` asks for the biharmonic's
target derivatives by name, `"Biharmonic-Dx"` and so on, one table per level.
Earlier versions stored them, built by Duffy quadrature, in a slot named by the
kernel's `repr`. A writable cache builds the new tables beside those records,
which are then unused. A read-only cache in which only the older record fits
the request serves that one, with a `RuntimeWarning`.

For a table assembled from windowed channels
({ref}`requests-auto-builds-by-windowed-rke`) the record is in the slot of
its parameter value, and the slot the request names is looked at too:

- If that slot holds a Duffy table for the same parameter value, a writable
  manager assembles the windowed table once, logs a `WARNING`, and serves it
  from then on. The Duffy record is kept, for `builder="duffy"`. A read-only
  manager serves the Duffy record with a `RuntimeWarning` while the
  parameter's own slot is empty.
- If it holds a table for the same value that you registered with
  `register_external_table`, that table is served. `force_recompute=True`
  replaces it, and a Duffy build does not.
- A record that does not say which parameter value it is for is not used.
  Tables of a Maxwell component stored by an earlier version are such
  records.
- A Duffy build never touches the automatic record, and the other way round.

Requests that the automatic builder builds by Duffy quadrature (an order
above the limits, a `sumpy_knl` that
is not the pair's own kernel) are served the record in the slot whatever
built it, as before (except that a record assembled by a recipe is refused to a
`sumpy_knl` it is not for), and a Duffy build still replaces the record of a slot that the automatic
builder builds by Duffy quadrature. `load_saved_table` never rebuilds: under
the automatic builder it loads the record in the slot as it is.

## Related

- {doc}`windowed-rke-tables` — fast separable windowed RKE assembly for
  Helmholtz, Yukawa, and complex damped kernels.
- {doc}`nearfield_symmetry` — orbit reduction and SQLite v5.0 compact cache
  format.
- {doc}`fractional-laplacian` — exterior zero-extension normalizer for
  `potential_kind=2`.
