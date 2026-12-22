# Near-field table build routing

Near-field tables are produced by two primary builders, and a third for
the Laplace and biharmonic tables:

- **Target-grouped active-orthant batched Duffy**
  ({mod}`volumential.tables.table`) — OpenCL kernel for
  scale-invariant kernels (Laplace, Biharmonic, Stokes/Kelvin, derivatives,
  RBFs). Groups canonical entries by `(case, target)` so radial Duffy
  quadrature nodes and kernel evaluations are reused across all $q^d$ source
  modes and skipped over inactive orthants.
- **Fast separable windowed RKE** ({mod}`volumential.tables.windowed_rke`) —
  recommended builder for parameterized Helmholtz, Yukawa, and complex damped
  kernels ({doc}`windowed-rke-tables`). Registered with
  `build_method = ExternalAssembly`.
- **Identity recurrences** ({mod}`volumential.tables.identity`) — 3D Laplace
  with Laplace-Dx, -Dy and -Dz (orders 1 to 14), 2D Laplace with Laplace-Dx
  and Laplace-Dy, and 2D and 3D Biharmonic tables from a dimension-reducing
  identity in the Legendre basis, host code without OpenCL
  ({doc}`identity-tables`). The manager's automatic builder
  (`get_table(..., builder="auto")`, the default) takes the pairs of
  {data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS` to
  it, every pair the module builds, when the request is one it builds
  ({ref}`requests-auto-builds-by-identity`). Any other request, an order-17
  Laplace table or an order-15 3D gradient table for instance, goes to Duffy
  quadrature. `builder="duffy"` always builds by Duffy quadrature. Registered with `build_method = ExternalAssembly` and
  `provenance_method = "identity"`.

(requests-auto-builds-by-identity)=
## Requests the automatic builder takes to the identity

For a pair of
{data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`,
`builder="auto"` builds by the identity builder a request for the pair's own
table. An option given as `None` counts as not given.

| request | built by |
|---|---|
| an order up to {func}`~volumential.tables.identity.layout.max_identity_order` (16 by default, 14 for the 3D gradients) | identity |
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
the kernel is one of the pairs'. Ask for the pair by its name.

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
({ref}`requests-auto-builds-by-identity`), `get_table` treats the record in the slot as follows.

- A record that Duffy quadrature built (`build_method = "DuffyRadial"`), as
  an older cache, a request with a `build_config` or a `builder="duffy"`
  request can leave it, is not served by a writable manager. `get_table`
  rebuilds the table once by the identity builder, replaces the record, logs
  a `WARNING` naming the slot, and serves the identity-built record from then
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
  options, and such a request loads that record. That record stays the one
  automatic requests are served, so a later Duffy request for the slot builds
  its table again; a record they cannot load (a corrupted payload, say) is
  replaced as before. To reuse Duffy tables beside the automatic ones, keep
  them in a cache file of their own, as the test suite does.

Requests that the automatic builder builds by Duffy quadrature (`"Constant"`,
the screened kernels, an order above the identity's limit, a `sumpy_knl` that
is not the pair's own kernel) are served the record in the slot whatever
built it, as before,
and a Duffy build still replaces the record of a slot that the automatic
builder builds by Duffy quadrature. `load_saved_table` never rebuilds: under
the automatic builder it loads the record in the slot as it is.

## Related

- {doc}`windowed-rke-tables` — fast separable windowed RKE assembly for
  Helmholtz, Yukawa, and complex damped kernels.
- {doc}`nearfield_symmetry` — orbit reduction and SQLite v5.0 compact cache
  format.
- {doc}`fractional-laplacian` — exterior zero-extension normalizer for
  `potential_kind=2`.
