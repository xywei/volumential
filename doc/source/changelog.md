# Changelog

Volumential's first release is `2026.1`, and it carries everything merged
before it, so this list is organized by merged pull request, by month, under
the release that carries it. Each entry links to the pull request, which
carries the review discussion and the full diff. See {doc}`development/releases`
for how a release is made.

## 2026.1

### December 2026

Tables and numerics
: Helmholtz and Yukawa tables without a window ({doc}`user-guide/unwindowed-rke-tables`).
  {func}`~volumential.tables.windowed_rke.assemble_unwindowed_parameterized_table`
  sums a few stored tables of $r^{2m-1}$ (3D) or $r^{2m} \log r$ (2D) and integrates
  the exact rest of the kernel. It chooses the number of terms and the Gauss order from
  the requested tolerance, returns an error estimate, and raises where the terms cancel
  too much. The choice is made beforehand by
  {func}`~volumential.tables.windowed_rke.choose_unwindowed_parameters`, from a fitted
  error estimate with a measured safety factor of 2. The estimate is stored with the
  table, and settings of your own that should miss the tolerance give a warning.

: The same tables for $\theta$ up to 32 at `1e-10` ({ref}`unwindowed-per-target`), by a
  separate function that you call yourself.
  {func}`~volumential.tables.windowed_rke.assemble_unwindowed_per_target_table` uses plain
  Gauss quadrature for the farther targets and stored powers, less a polynomial that the
  Gauss rule integrates exactly, for the nearer ones. Settings come from
  {func}`~volumential.tables.windowed_rke.choose_unwindowed_per_target_parameters`, with
  an estimated error that is stored with the table and is not a bound. It covers orders 2
  to 12 in 2D and 2 to 6 in 3D, for Yukawa and Helmholtz, and no derivatives. The stored
  numbers take 0.7 to 1.5 times the bytes of six plain powers at every target at orders 4
  and up, and 1.3 to 3.2 times those of six at the same targets. There is no speed gain.
  The existing assembly and its results are unchanged.

: Identity tables of the powers of the distance.
  {func}`~volumential.tables.identity.layout.build_identity_table` builds $r^p$ up to
  $p = 10$ in 3D and $r^p \log r$ and $r^p$ for even $p \le 10$ in 2D, by the names
  `"Power<p>"` and `"PowerLog<p>"`. Differences from a sample of 80-bit reference
  entries at orders 3, 4 and 8 are at most 2.1e-14 of the largest entry of the table;
  over every entry of the 3D table of $1/r$ at order 4 the largest one is 1.0e-13.

: [#477](https://github.com/xywei/volumential/pull/477): compiled calls that are
  checked once ({ref}`bound-calls`). With compiled C the
  engines {mod}`volumential.fmm.exp_m2l` and {mod}`volumential.fmm.taylor_m2l` and
  {class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` keep their work arrays
  between solves, let Loopty check each kernel call once, and make the checked call
  again in later solves. On trees with 64 to 3000 leaves a later solve is 1.25 to 4.2
  times faster on one thread and 1.4 to 7.3 times on 4 threads with AVX-512, and 1.1 to
  3.3 and 1.3 to 5.1 times with AVX2, small trees most. A
  program that solves once gains nothing: its first solve takes up to a tenth longer, and
  up to a fifth on small uniform grids. Results are the same to the last bit. A solver
  keeps more memory between two solves. Index arrays of its plans become read-only in
  the first solve, and a second thread that calls `solve` or `solve_batch` of the same
  solver waits for the first. OpenCL is unchanged.

: [#473](https://github.com/xywei/volumential/pull/473): plane waves for List 3 and
  List 4 of 3D Laplace
  ({mod}`volumential.fmm.unequal_waves`). `ExpM2L` can now do these two lists of an
  adaptive tree with the plane waves of its same-level translations, at any order and
  in both precisions. The error stays below `tol`. With compiled C and `quad_order` of
  8 or more, `unequal_lists="auto"` takes this route where it needs few enough
  operations. At order 12 the two lists are 2.4 to 3.9 times faster than by symmetry
  class on a tree with 1114 leaves, and the far field takes 10 to 18 percent less time,
  over tolerances 1e-4 to 1e-10, 1 and 4 threads, AVX2 and AVX-512. At order 8 the
  route needs more memory than by symmetry class. At order 6 and below it is not faster
  and the lists stay by symmetry class. The new value
  `"planewave"` forces the route and raises where it does not exist
  ({ref}`unequal-lists-planewave`).

: [#469](https://github.com/xywei/volumential/pull/469): List 3 and List 4 by symmetry
  class ({mod}`volumential.fmm.unequal_lists`). On
  adaptive trees the engines {mod}`volumential.fmm.exp_m2l` and
  {mod}`volumential.fmm.taylor_m2l` kept one dense matrix for each relative position
  of a large leaf and a small box, 152 per list in 3D. With compiled C they now keep
  one per symmetry class, 12 for spherical harmonics, and multiply all pairs of a
  class together. Results agree with the stored matrices to rounding. On a tree
  with 1114 leaves and orders 4 to 12 the two lists are 7 to 17 times faster with
  AVX2 and 4 threads than before, and their matrices take 24 times less memory.
  Small trees gain little. The new option `unequal_lists` takes `"auto"`,
  `"symmetric"` or `"stored"`, and `unequal_lists_report()` gives route and memory.
  OpenCL keeps the stored matrices by default, since the new route is not timed on
  a GPU yet. The stored route stays for one release. In compiled C it is faster than
  before in {mod}`volumential.fmm.exp_m2l` ({ref}`unequal-lists`).

: Register tiles of the folded List 1 in compiled C now follow the CPU. CPUs
  without AVX-512 got the tile made for it. With AVX2 the near field of the
  PDE-conforming engine takes 6 to 12 percent less time at orders 6 and 8.

: Choice of the near-field method ({doc}`user-guide/near-field-selection`).
  {class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` and
  {func}`~volumential.fmm.driver.make_volume_fmm_wrangler` take the options
  `near_field` (`"auto"` or a method by name) and `density` (`"resolved"` or
  `"any"`). A named method is used or refused with an error that names the
  supported ones. `near_field_report()` says which method is in use, why, and
  what it costs. The defaults are unchanged. The sum-of-Gaussians tables
  ({mod}`volumential.fmm.list1_sog_table`) can now serve the uniform solver, and
  {class}`~volumential.fmm.near_field_manager.NearFieldManager` builds only the
  tables that are used. `PDEConformingConfig` has the new field `allow_fallback`.
  `solver.config.factoring_mode` of the uniform solver is now what the caller gave,
  `None` by default. The mode in use is `solver.factoring_mode`.
  {class}`~volumential.fmm.list1_factored_table.List1FactoredTable` no longer keeps
  the dense operators of its build (16.6 MB to 4.2 MB for PDE-conforming tables at
  order 8). Its attributes `r_act`, `p_mut` and `bd_target` are gone.

: Folded List 1 ({mod}`volumential.fmm.list1_fold`): neighbours that are mirror
  images of each other share one matrix product. The PDE-conforming engine
  (uniform and adaptive trees, one or several right-hand sides, compiled C and
  OpenCL), the factored 3D List 1 tables and
  {class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` take the option
  `list1_fold` (`"auto"`, `True`, `False`). `"auto"` is the default. It folds in 3D
  with compiled C, except on very small uniform grids, and leaves OpenCL as it
  was, since the fold is not timed on a GPU yet. The measured near field of the
  compiled-C engine is 1.4 to 20 times faster on trees with 512 to 1772 boxes for
  orders 4 to 12, partly from sharing and partly from new kernels. On adaptive
  trees the fold needs about twice the table memory on top of the tables
  themselves ({ref}`pde-conforming-list1-fold`).

: [#442](https://github.com/xywei/volumential/pull/442): the PDE-conforming
  engine ({mod}`volumential.fmm.pde_conforming`) takes the polynomial particular
  solution of the whole density, not of its active part alone. For smooth
  densities in 3D this removes 1 to 3 digits of loss against the plain tables
  for $q = 6$ to 8, and on adaptive trees up to $q = 12$. On uniform trees from
  $q = 10$ on, a rounding floor of about 1e-9 to 1e-8 remains. Table size and cost do
  not change. Fourth-order kernels in 3D are unchanged. For the others, a density
  made only of muted bubbles is no longer exact on its own box
  ({ref}`pde-conforming-whole-density`).

: [#436](https://github.com/xywei/volumential/pull/436): the factored 3D List 1
  tables ({mod}`volumential.fmm.list1_factored_table`) take the polynomial
  particular solution of the whole density, not of its active part alone. At the
  default degree this removes errors of 1e-6 to 1e-4 on densities that use every
  tensor mode, for Laplace, Yukawa and Helmholtz. Table size does not change. A
  density made only of muted bubbles is no longer exact on its own box.

: [#412](https://github.com/xywei/volumential/pull/412): the 3D Laplace volume
  potential of a nodal density at arbitrary points, also where the density jumps
  between boxes: {func}`~volumential.fmm.point_potential.potential_at_points`. It
  gives accurate values on the boundary of a body
  ({doc}`user-guide/curved-bodies`).

: [#411](https://github.com/xywei/volumential/pull/411): extend a source that is
  known only inside a smooth curved 3D body to a uniform box mesh of order 8, so
  that any volume solver can take it. {class}`~volumential.extensions.source_extension_3d.SourceExtension3D`
  takes a signed distance or boundary samples, reads values inside the body only,
  and flags every box where the extension is not trusted
  ({doc}`user-guide/curved-bodies`).

: [#386](https://github.com/xywei/volumential/pull/386): the builder that derives
  identity tables from a description of the kernel now covers every kernel of
  the identity builder: the potential and gradient of Laplace and the potential
  and first to third derivatives of the biharmonic, in 2D and 3D
  ({mod}`volumential.tables.identity.family`). It is still not used by default,
  and existing tables keep their bits. Its Gauss weights are accurate to
  rounding, which was the largest error of the 3D gradients and third
  derivatives. With a Loopty that has `compile_c` its compiled kernels are kept
  and a later process loads them in about 0.2 seconds
  ({ref}`identity-tables-family`).

: [#381](https://github.com/xywei/volumential/pull/381): a pilot that builds 3D
  identity tables from a description of the kernel, as a combination of terms
  $c\, d^\beta r^p$, with Loopty kernels shared by all of them
  ({mod}`volumential.tables.identity.family`). It covers $1/r$, $r$ and any
  combination of $1/r$ and $d_j d_k / r^3$, builds a table two to four times as
  fast as the existing builder at the same accuracy once the kernels are
  compiled, and is not used by default ({ref}`identity-tables-family`). Loopty
  0.15 is now the oldest version supported.

: [#380](https://github.com/xywei/volumential/pull/380): assemble the tables
  of the stresslet, of the Kelvin (elasticity) stress and of the first derivatives of the
  Stokeslet and the Kelvin displacement, in 2D and 3D, from the biharmonic's
  third derivatives and the Laplace gradients. `builder="auto"` does this for
  sumpy's kernels, given the constants they depend on as real kernel arguments,
  and for {func}`~volumential.kernels.free_space.stokes_stress`,
  {func}`~volumential.kernels.free_space.kelvin_stress` and the derivatives of
  {func}`~volumential.kernels.free_space.stokes_velocity` and
  {func}`~volumential.kernels.free_space.kelvin_displacement`. It covers orders
  1 to 16 in 2D. In 3D it covers 1 to 14, and up to 16 for the components
  that need no Laplace gradient. The second and third derivatives of the
  biharmonic kernel, in the target or the source, get tables too.
  {class}`~volumential.source.VolumePotentialSource` uses these tables, and one
  table for components that are equal. The third derivatives
  (`Biharmonic-Dxxx`, `Biharmonic-Dxxy` and so on) are internal bases like the
  second. The hardest rows found are within 6.5e-13 (3D) and 2.8e-14 (2D) of the
  reference integrals, relative to the builder's table scale. The stress and
  derivative entries checked are within 1.4e-11 of the component's
  largest one at orders 3 to 12 in 3D and 1e-13 at orders 3 to 16 in 2D. At order 5 a 3D stress table takes about
  2 to 4 seconds to build instead of 50 to 80 ({ref}`identity-biharmonic-stresses`).
  **What changes for existing callers:** these tables, requested without a
  `build_config`, change by the error of Duffy quadrature at its default
  orders (up to 4e-4 of the largest entry at order 5 in 3D). A Duffy record of
  such a kernel is replaced once, on its first automatic request, with a
  `WARNING`; a read-only cache serves it with a `RuntimeWarning`. The base
  tables are stored too, so a cache grows by them. An older version cannot load
  the new records of any of these kernels: it rebuilds them, or fails on a
  read-only cache, so give it a cache file of its own. The names of the
  third derivatives now belong to these kernels, as those of the second do. A
  record built by the identity is no longer served to a request that gives
  another kernel as `sumpy_knl` under the same name; it is rebuilt.
  Pass `builder="duffy"` or a `build_config` to keep Duffy quadrature. Existing
  identity tables are bitwise the same as before, and the cache schema stays
  5.0 ({ref}`requests-auto-builds-by-recipe`).

: [#378](https://github.com/xywei/volumential/pull/378): assemble the tables
  of the Stokeslet and of the Kelvin (elasticity) displacement, in 2D and 3D, from
  the biharmonic's second derivatives, the Laplace table and the mode
  integrals. `builder="auto"` does this at orders 1 to 16 for sumpy's kernels,
  given their viscosity and Poisson's ratio as real kernel arguments, and for
  {func}`~volumential.kernels.free_space.stokes_velocity` and
  {func}`~volumential.kernels.free_space.kelvin_displacement`.
  {class}`~volumential.source.VolumePotentialSource` uses these tables, and one
  table for the components $(i, j)$ and $(j, i)$. The new
  {func}`~volumential.fmm.flatiron.stokes_near_field_tables` builds the set the
  Flatiron Stokes solver takes. The entries checked are within 9e-14 of
  reference integrals at orders 3 to 8 in 3D and 2e-14 at orders 3 to 16 in 2D,
  relative to the component's largest one. At order 5 a 3D table takes about
  2 seconds to build instead of 45 to 70 ({ref}`identity-biharmonic-stokeslet-kelvin`).
  **What changes for existing callers:** these tables, requested without a
  `build_config`, change by the error of Duffy quadrature at its default
  orders (up to 4e-6 of the largest entry at order 5 in 3D). A Duffy record of
  such a kernel is replaced once, on its first automatic request, with a
  `WARNING`; a read-only cache serves it with a `RuntimeWarning`. The base
  tables are stored too, so a cache grows by them. An older version sharing the
  cache cannot load the new records of sumpy's own kernels when it gets the constants as
  arguments: it rebuilds them, or fails on a read-only cache. Pass
  `builder="duffy"` or a `build_config` to keep Duffy quadrature. The cache
  schema stays 5.0 ({ref}`requests-auto-builds-by-recipe`).

: [#375](https://github.com/xywei/volumential/pull/375): build the second
  target derivatives of the biharmonic potential by the identity builder, in 2D
  (`Biharmonic-Dxx`, `Biharmonic-Dxy`, `Biharmonic-Dyy`) and 3D (those and
  `Biharmonic-Dxz`, `Biharmonic-Dyz`, `Biharmonic-Dzz`), at orders 1 to 16.
  They are bases for the tables of other kernels, such as the Stokeslet's.
  {func}`~volumential.tables.identity.layout.build_identity_table` and the table
  manager take them by name; the names are not listed among the supported
  kernels, and no volume potential uses them yet. The hardest rows found
  are within 2.1e-13 (3D) and 3.9e-14 (2D) of the reference integrals, relative
  to the builder's table scale ({doc}`benchmarks/identity-biharmonic`).
  **What changes for existing callers:** these names now belong to these
  kernels. A request for one of them without a `sumpy_knl` raised an error
  before. One with this kernel as `sumpy_knl` and no `build_config` is now
  built by the identity instead of Duffy quadrature. Existing tables are
  bitwise the same as before, and the cache schema stays 5.0.

: [#368](https://github.com/xywei/volumential/pull/368): build the first
  derivatives of the biharmonic potential by the identity builder, in 2D
  (`Biharmonic-Dx`, `Biharmonic-Dy`) and 3D (those and `Biharmonic-Dz`), and
  its source derivatives from them. `builder="auto"` does this at orders 1 to
  16. The table manager now knows these names and `Biharmonic-SrcDx`,
  `Biharmonic-SrcDy` and `Biharmonic-SrcDz`. A directional source derivative
  along a constant vector is assembled the same way, from a `sumpy_knl`.
  {class}`~volumential.source.VolumePotentialSource` uses these tables, one
  per source box level. The hardest rows found at
  orders 1 to 16 are within 1.5e-12 (3D) and 3e-14 (2D) of the reference
  integrals, relative to the builder's table scale. At order 8 a 3D table takes about 1 second to build instead of 3 minutes, and 0.4 GB
  instead of 1.2 GB ({doc}`benchmarks/identity-biharmonic`).
  **What changes for existing callers:** these tables, requested without a
  `build_config`, change by the error of Duffy quadrature at its default
  orders (2e-8 of the largest entry at order 5 and 7e-6 at order 8, in 3D). A
  Duffy record of a source derivative is replaced once, on its first automatic
  request, with a `WARNING`; a read-only cache serves it with a
  `RuntimeWarning`. `VolumePotentialSource` stored the target derivatives in a
  slot named by the kernel's `repr`, and now asks for `Biharmonic-Dx` and so
  on: a writable cache builds the new tables beside the old records, and a
  read-only cache in which only the old record fits the request serves it with
  a `RuntimeWarning`.
  The source derivatives also store their base tables, so the cache grows by
  one table for each axis and level used. Pass `builder="duffy"` or a
  `build_config` to keep Duffy quadrature. The cache schema stays 5.0
  ({ref}`requests-auto-builds-by-identity`,
  {ref}`requests-auto-builds-by-recipe`).

: [#364](https://github.com/xywei/volumential/pull/364): let the table
  manager's automatic builder assemble Helmholtz and Yukawa potentials, in 2D
  and 3D, from windowed channels instead of building them by Duffy
  quadrature. This covers `"Yukawa"` with a `lam`, a `HelmholtzKernel` or
  `YukawaKernel` given as `sumpy_knl` under any unregistered name, a complex
  wavenumber with a positive imaginary part, and the diagonal Maxwell vector
  potential. It applies up to order 8, and while the wavenumber or screening
  parameter times the box width is at most 16. Beyond that the manager
  builds by Duffy quadrature with a `RuntimeWarning` that names the limit. In
  3D a table takes about 3 seconds instead of 21 at order 6, and 7 seconds
  instead of 85 to 100 at order 8. Peak memory is about the same at order 6
  and about 120 MB higher at order 8. {class}`~volumential.source.VolumePotentialSource` now takes a
  complex wavenumber with a positive imaginary part, which raised
  `ValueError` before.
  **What changes for existing callers:** these tables, requested without a
  `build_config`, change by the error of Duffy quadrature at its default
  orders (about 1e-8 of the largest entry at order 4 and 3e-6 at order 6, in
  3D with a parameter of 5). Each parameter value has a record of its own, such as
  `"Yukawa[lam=5.0]"`, so a parameter sweep keeps all its tables and the
  cache file grows by one record for each value. The channels are stored
  beside the cache in `<cache file>.windowed/`. The first automatic request
  for a table that the cache holds as a Duffy record assembles it once, with
  a `WARNING`, and leaves the Duffy record for `builder="duffy"`; a
  read-only cache serves the Duffy record with a `RuntimeWarning`. A cached
  table is now served only for exactly the wavenumber or screening parameter
  it was built for, whatever the builder; values that agreed to about 1e-5
  counted as equal before. A record of a Maxwell vector potential component now
  holds its wave number; automatic requests do not use an older one without it,
  and with a read-only cache they raise instead. Above order 8,
  `VolumePotentialSource` warns that its Helmholtz and Yukawa tables are
  outside the measured range. Pass `builder="duffy"` or a `build_config` to
  keep Duffy quadrature. The cache schema stays 5.0
  ({ref}`requests-auto-builds-by-windowed-rke`).

: [#361](https://github.com/xywei/volumential/pull/361): assemble more
  tables from tables the identity builder makes, instead of by Duffy
  quadrature. The new module {mod}`volumential.tables.recipes` writes a
  kernel as a sum of coefficients times base kernels. It covers the Laplace
  source derivatives along an axis (2D and 3D), the Laplace directional
  source derivative along a constant vector (2D and 3D), the Biot-Savart
  components, and `Constant`, whose entries are products of Gauss weights.
  `builder="auto"` uses it at every order where the identity builder makes
  the base tables: 1 to 16 in 2D, 1 to 14 in 3D, any order for `Constant`.
  `Laplace-SrcDx`, `Laplace-SrcDy` and `Laplace-SrcDz` are now names the
  table manager knows. At order 8 a 3D source-derivative table takes about 6
  seconds to build instead of minutes.
  **What changes for existing callers:** these tables, requested without a
  `build_config`, change by the error of Duffy quadrature. A cache holding
  Duffy records of them has each replaced once on its first automatic
  request, with a `WARNING` naming the slot; a read-only cache serves such a
  record with a `RuntimeWarning`. The base tables are stored in the cache as
  well, so it grows by one table for each axis used. A Duffy request for a
  slot that holds a recipe's record builds its table on every call and does
  not replace the record. An older install sharing the cache cannot load the
  double-precision record for a `float32` or `complex64` request, nor a
  directional derivative's record for a request that gives the direction only
  as a kernel argument: it rebuilds the table by Duffy quadrature, or raises
  if the cache is read-only; give the two installs a cache file each. Pass `builder="duffy"` or a `build_config` to keep
  Duffy quadrature. The cache schema stays 5.0
  ({ref}`requests-auto-builds-by-recipe`).

: [#360](https://github.com/xywei/volumential/pull/360): let the table
  manager's automatic builder build the 3D Laplace gradient tables
  (`Laplace-Dx`, `Laplace-Dy`, `Laplace-Dz`) by the identity builder at
  orders 1 to 14, and take to it more requests for a table it already
  builds. {data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`
  is now every pair the identity builds. For these pairs `builder="auto"`
  also accepts a `sumpy_knl` equal to the `kernel_type`'s own kernel, empty
  `kernel_extra_kwargs`, options given as `None`, and the table dtypes
  `float32` and `complex64`: such a table is built and stored in double
  precision and rounded when it is built or loaded, with
  `builder="identity"` as well, which refused those dtypes before. The
  tables are bitwise those of `builder="identity"`; at order 8 a gradient
  table takes seconds instead of minutes to build
  ({doc}`benchmarks/identity-laplace3d-gradient`).
  **What changes for existing callers:** a 3D gradient table requested
  without a `build_config` changes by the error of Duffy quadrature at its
  default orders (1.4e-8 of the largest entry at order 3, 6.3e-4 at order
  8). A cache holding Duffy records of these three tables, or of a
  `float32` or `complex64` table of any automatic pair, has each replaced
  once by an identity build on its first automatic request, with a
  `WARNING` naming the slot; a read-only cache serves a Duffy record it can
  load with a `RuntimeWarning`. In a writable cache, a Duffy request for a
  slot that holds the identity-built record builds its table on every call
  and no longer replaces that record, where the manager's own automatic
  requests load it; a read-only cache still refuses such a request. An
  older install sharing the cache cannot load the double-precision record
  for a `float32` or `complex64` request: it rebuilds the table by Duffy
  quadrature, or raises if the cache is read-only. Pass `builder="duffy"` or a `build_config` to keep
  Duffy quadrature, which also stays the automatic builder of the gradients
  above order 14 and of every other kernel. The cache schema stays 5.0
  ({ref}`requests-auto-builds-by-identity`,
  {ref}`cached-records-under-auto`).
: [#345](https://github.com/xywei/volumential/pull/345): apply List 1 from
  a symmetry-reduced table without any array over the whole table. The
  payload preparation reads each entry's stored position and sign through
  the closed-form fold
  ({class}`~volumential.tables.orbits.ReducedEntryMap`,
  {func}`~volumential.tables.orbits.reduced_entry_map`), a window of whole
  source rows of one case at a time, and forms only the dense
  canonical-orbit blocks it multiplies by; the table cache stores a payload
  above {data}`~volumential.tables.cache.PAYLOAD_CHUNK_BYTES` (256 MiB) in
  chunks checked by length and CRC-32, so a whole 3D gradient table at
  order 14 (a 1.05 GB payload, above SQLite's $10^9$-byte value limit)
  registers, loads and applies List 1 within 8 GiB. The payload arrays,
  the blocks, the PDE-conforming compressed operators and the List 1
  outputs are bitwise those of the release before wherever it runs; List 1
  of a 3D gradient table at order 10 takes 13.8 s and 0.9 GiB (27.9 s and
  4.9 GiB before), and it now runs at orders 11 to 14, where it needed more
  than 8 GiB before ({doc}`benchmarks/identity-attained-order`). **What
  changes for existing callers:** nothing in a table, a route, a default
  or an order limit, and the cache schema stays 5.0; an existing cache
  keeps working, but a record whose payload is above 256 MiB is now
  written in chunks, and an older install sharing the cache cannot read
  it: a release before this one treats it as corrupt, rebuilding it when
  the cache is writable and the payload fits in one SQLite value (below
  $10^9$ bytes: whole 3D gradient tables at orders 12 and 13, the
  potential at 14 to 16) and raising otherwise, at a read-only cache or a
  larger payload
  ({doc}`user-guide/identity-tables`).
: [#344](https://github.com/xywei/volumential/pull/344): list the orbit
  representatives of a table with a signed symmetry group (axis, source
  and directional derivatives, tensor components) in closed form, and fold
  and unfold its entries without any array over the whole table
  ({func}`~volumential.tables.orbits.build_orbit_structure`,
  {func}`~volumential.tables.orbits.enumerate_orbit_representatives`,
  {func}`~volumential.tables.orbits.canonicalize_entries`,
  {func}`~volumential.tables.orbits.unfold_reduced_entries`); the scalar
  enumeration is vectorized, the identity build groups its rows without
  whole-table index arrays, and the fold and unfold also run as Loopty
  kernels on an OpenCL queue
  ({func}`~volumential.tables.orbit_kernels.fold_on_queue`,
  {func}`~volumential.tables.orbit_kernels.unfold_on_queue`). The ids,
  their order and the signs equal the generic canonicalization's, and
  every table is bitwise unchanged. A whole 3D gradient table now builds at
  orders 12 to 14 in about 1.5 GiB (order 12 needed more than 8 GiB
  before), within $1.5\times10^{-12}$ of the table scale against
  extended-precision references
  ({doc}`benchmarks/identity-attained-order`). **What changes for existing
  callers:** nothing in a table, a route, a default or an order limit; a
  whole gradient table at order 14 is too large for one value of the
  SQLite cache, and List 1 still maps every entry of a signed table.
: [#338](https://github.com/xywei/volumential/pull/338): let
  {mod}`volumential.tables.identity` plan a row with more Gauss nodes than
  the node budget when it has no route within it. Every row is planned
  first within the budget ($8q + 32$ nodes per row axis, $32q$ per face),
  and only the rows with no route there are planned again with up to
  `node_ceiling` nodes (2,048 by default); above that the builder raises
  `IdentityRouteError`. Rows within the budget keep their routes and their
  bits; the certificate counts the others in `rows_beyond_budget`. Gauss
  rules above 512 nodes are computed by Newton's method in double-double
  arithmetic. The 3D gradient tables are supported up to order 14 (from
  12), within $2.7\times10^{-12}$ of the table scale against
  extended-precision references; above 14 the derivative route's rounding
  passes the $5\times10^{-12}$ bar. A whole 3D gradient table above order
  11 needs more than 8 GiB of memory, so at orders 12 to 14 rows are what a
  machine of that size computes. No row of any supported pair is left
  without a route up to order 24 in 3D and 32 in 2D, and above order 16 the
  rows measured of the other pairs stay within the $10^{-12}$ bar
  ({doc}`benchmarks/identity-attained-order`). **What changes for existing
  callers:** the builder accepts the 3D gradient tables at orders 13 and
  14, refused before with `NotImplementedError`; with `max_q_order` raised,
  the rows of the 3D biharmonic from order 18 and of the 3D Laplace
  potential from order 20 that `IdentityRouteError` refused at the old caps
  are now built; `row_node_cap` and `face_node_cap` set explicitly remain
  hard limits. The default `max_q_order` (16) and the automatic builder's
  list are unchanged, and every table built before is bitwise unchanged.
: [#337](https://github.com/xywei/volumential/pull/337): stop a table
  built by Duffy quadrature from standing in for the automatic builder's.
  For a request that `builder="auto"` builds by the identity builder, a
  writable cache no longer serves a stored record that Duffy quadrature
  built: `get_table` rebuilds it once by the identity builder, replaces it
  and logs a `WARNING` naming the slot, and a read-only cache serves it with
  a `RuntimeWarning` naming the slot. A rebuild of a stored record, after a
  load that fails or on `force_recompute`, re-applies the Duffy
  `build_config` cached with the record only when the rebuild builds by
  Duffy quadrature. A table built by Duffy quadrature (`builder="duffy"`, a
  `build_config`, or `compute_and_update_table`) is returned but no longer
  stored over a record another builder made, in a slot that the automatic
  builder builds by another builder for a request without options, while
  such a request loads that record.
  **What changes for existing callers:** a cache holding Duffy records for
  the automatic identity pairs (2D and 3D Laplace, 2D Laplace-Dx and
  Laplace-Dy, 2D and 3D Biharmonic) has each replaced by an identity build
  on its first automatic request. A Duffy request for a slot that holds the
  identity-built record builds its table on every call instead of storing
  it; keep explicit Duffy tables in a cache file of their own to reuse them.
  Every explicit request returns the same table as before, the cache schema
  stays 5.0, the automatic pairs are unchanged, and slots that the automatic
  builder builds by Duffy quadrature behave as before
  ({ref}`cached-records-under-auto`).
: [#335](https://github.com/xywei/volumential/pull/335) — extend
  {mod}`volumential.tables.identity` to the 3D Laplace target-gradient
  tables `Laplace-Dx`, `Laplace-Dy` and `Laplace-Dz` at orders 1 to 12, by
  one integration by parts that reuses the potential's edge, face and volume
  moments, on a quarter of the potential's route threshold. Higher orders
  are refused with `NotImplementedError` before any work. Against
  independent extended-precision references every row measured is within
  2.8e-12 of the table scale, where Duffy at its default orders is 6.3e-4
  off at order 8; warm, the build is 35 times faster than Duffy at order 3
  and 110 times at order 8, without OpenCL. Also fixes two NaNs of the
  identity moments with the target on a segment or on a face's edge.
  **What changes for existing callers:** `builder="identity"` now refuses,
  with `ValueError`, a `sumpy_knl` that is not the `kernel_type`'s own
  kernel, and kernel arguments, for every identity table, on the build and
  on the load of a cached table; before, it ignored them and returned the
  table of the `kernel_type`'s own kernel. Nothing else: Duffy quadrature
  stays the default and the reference for these tables (the automatic
  builder keeps them on Duffy; `builder="identity"` asks for the identity),
  the level law is unchanged, and every merged identity table is bitwise
  unchanged ({doc}`benchmarks/identity-laplace3d-gradient`).
: [#312](https://github.com/xywei/volumential/pull/312) — extend
  {mod}`volumential.tables.identity` to the `Biharmonic` tables in 3D
  (`-r/(8 pi)`) and 2D (`r^2 log r/(8 pi)`), as the first rung of a
  polyharmonic channel ladder: the face moments of `r` that the `1/r`
  recurrence already computes, and a closed form for the edge moments of
  `r^2 log r` from those of `log r`. Against independent
  extended-precision references both tables are within 8e-15 of the table
  scale at orders 3 to 16, where Duffy at its default orders is 4.8e-6 off
  in 3D at order 8 and 2e-2 in 2D at order 16; warm, the 3D build is 26
  times faster than Duffy at order 3 and 87 times at order 8, without
  OpenCL. **What changes for existing callers:** nothing. Duffy quadrature
  stays the default and the reference, the biharmonic still takes one table
  per level, and the Laplace tables are bitwise unchanged
  ({doc}`benchmarks/identity-biharmonic`).
: [#310](https://github.com/xywei/volumential/pull/310) — extend
  {mod}`volumential.tables.identity` to the 2D Laplace table and its
  target-gradient tables `Laplace-Dx` and `Laplace-Dy`, from closed-form
  edge moments and the 2D Euler identity, whose rank-one log term matches
  the existing 2D level law. Against independent extended-precision
  references the three tables are within 1.3e-13 of the table scale at
  orders 3 to 16, where Duffy at its default orders is 3.7e-4 off on the
  gradients at order 8; warm, the build is about as fast as Duffy up to
  order 5 and about five times faster at order 16, without OpenCL. **What
  changes for existing callers:** nothing. Duffy quadrature stays the
  default and the reference, and the 2D level law is unchanged
  ({doc}`benchmarks/identity-laplace2d`).
: [#305](https://github.com/xywei/volumential/pull/305) — add a second
  builder for the 3D Laplace near-field table,
  {mod}`volumential.tables.identity`. It computes the stored entries from
  recurrences of a dimension-reducing identity in the tensor Legendre basis,
  with Gauss quadrature for targets far from the source box, and registers
  the table through the existing external-assembly route. Against
  independent extended-precision references it is within 1.1e-13 of the
  table scale at orders 3 to 16; at order 8 it builds in 0.50 s against
  66.3 s for the default Duffy build on the same CPU, and the whole order-16
  table builds in 12.2 s. **What changes for existing callers:** nothing.
  Duffy quadrature stays the default and the reference, and the new builder
  runs only when called ({doc}`user-guide/identity-tables`,
  {doc}`design-notes/identity-tables`,
  {doc}`benchmarks/identity-laplace3d`).
: [#256](https://github.com/xywei/volumential/pull/256) — build the
  windowed channel family with the separable builder by default wherever it
  applies. `assemble_windowed_parameterized_table` and
  `assemble_windowed_damped_table` now default to `channel_builder="auto"`,
  which selects `"separable"` for `q_order <= 6` and `window_theta >= 4` when
  neither `chan_regular_order` nor `chan_radial_order` is given, and
  `"duffy"` otherwise, with no switch to set. The certificate records the
  builder that ran in `channel_builder` and the requested value in the new
  `channel_builder_requested`. On a 3D order-three outgoing Helmholtz table on
  one CPU thread, the complete assembly with an empty channel cache took
  3.0 s instead of 209 s. **What changes for existing callers:** a call that
  passes neither `channel_builder` nor a Duffy order, at order six or below
  and window parameter four or above (the default is 16), now builds the
  separable family. It is stored in new cache files beside the Duffy ones
  and built once per declaration; Duffy cache files stay valid and are used
  whenever the Duffy builder is selected. Table entries move by the Duffy
  channel quadrature error at the default Duffy orders. On that 3D table
  they move by 1.1e-9 of the peak entry, and the separable table agrees with
  a Duffy build at 36/141 to 2.4e-14 of the peak. On 2D outgoing Helmholtz tables
  at parameter times width 8 they move by 2.0e-8 (order three) and 1.1e-6
  (order four) of the peak entry, and the separable table agrees with a
  Duffy build at 160/251 to 3.5e-15 of the peak. A call that passes
  `channel_builder="duffy"` or `"separable"`, or a Duffy order, or uses an
  order above six or a window parameter below four, builds the same table
  as before. `get_windowed_channel_table` is unchanged
  ({ref}`default-channel-builder`, {doc}`design-notes/windowed-channels`).
: [#260](https://github.com/xywei/volumential/pull/260) — weight the
  `"tanh-sinh"` radial node set by its step. With `radial_rule="tanh-sinh"`,
  the batched DuffyRadial builder, and the scalar builder in 1-D and 3-D, took
  their radial nodes from one level of {mod}`mpmath`'s tanh-sinh rule, with
  weights that left out the step. The weights summed to 2048 at the default
  `radial_quad_order` of 61 instead of 1, so the tables were wrong. The node
  set is now the whole rule of level `max(3, radial_quad_order // 5)`, and its
  weights sum to 1 to the accuracy of the rule. **Who is affected:** only
  callers who pass `DuffyBuildConfig(radial_rule="tanh-sinh")` and build with
  a queue, in any dimension, or without one in 1-D or 3-D. The default
  `"tanh-sinh-fast"`, `"adaptive"`, and the 2-D scalar builder, which
  integrates `"tanh-sinh"` with `mpmath.quadts`, are unchanged.
  **What happens to an existing cache:** `DUFFY_BUILDER_REVISION` is now 2. A
  cached table built with `"tanh-sinh"` that records no revision, or one below
  2, is a cache miss unless it is a 2-D scalar build: the first `get_table`
  rebuilds it and logs a `WARNING` naming it. Everything else in the cache
  loads as before. Orders from 85 up, levels above 16 with a million nodes or
  more, now raise a `ValueError` that points to `"tanh-sinh-fast"`; order 141
  would have asked for about two billion. A 2-D build with a queue falls back
  to the scalar builder there instead, with a `RuntimeWarning`. The rebuild of
  a stale table uses its cached build config, so a cached table at such an
  order is not replaced where that error reaches the caller: each `get_table`
  raises it again. Pass an explicit `DuffyBuildConfig` with a supported order,
  or with `"tanh-sinh-fast"`, to replace it
  ({doc}`user-guide/table-build-routing`).
: [#308](https://github.com/xywei/volumential/pull/308) — make the 3D
  PDE-conforming near field as accurate as the plain List 1 tables at the
  nodes. The 3D default target degree for second-order PDEs (Laplace,
  Helmholtz, Yukawa) was `q + 1`, which truncated smooth content of the
  assembled List 1 remainder: on smooth densities with exact potentials the
  node error exceeded the plain tables' by 1.2 to 39 times at order 3, 1.6 to
  14 at order 4, 25 to 230 at order 6 and 83 to 6,300 at order 8, and order 10
  raised `Oblique muted-bubble projector identity check failed`, as did
  Helmholtz and Yukawa at order 8. The default is now `3 * q - 5` (`q >= 3`).
  The projector onto the target space is rank-revealing, so degrees at which
  some modes vanish at every node are usable, and it is built per parity
  sector, so it keeps the grid's reflection symmetry exactly. The muted-bubble
  pivots are chosen by degree-priority Gram–Schmidt, and the split is refused
  if its identity residual exceeds `1e-10` or its active-mode projector's norm
  exceeds `1e3`. The node error is now 0.87 to 1.35 times the plain tables'
  from order 4 to 10 (Laplace) and 0.93 to 1.20 for Helmholtz and Yukawa at
  orders 6 and 8 (one measured exception: Helmholtz at order 10 on its
  coarsest admissible leaves, `|σ| b^2 = 25`, up to 3.8 times); at order 3, where `p = 4` is the largest degree the nodes
  accept, it is 1.0 to 1.9 times. From 512 leaves on, the near field takes
  0.03 to 0.12 of the plain path's time. **What changes for existing
  callers:** 3D PDE-conforming runs at order 3 and above use the larger
  degree, with larger compressed tables (for a real kernel on a uniform tree,
  39 MB at order 8 and 114 MB at order 10) and a set-up of up to about 6 s; an
  explicit `harm_deg` below `3 * q - 5` is still honoured but now emits a
  `UserWarning`; and if the nodal projection's Lebesgue constant exceeds 100
  the wrangler falls back to the plain tables with a logged warning (a guard
  against an unstable projection, which no default reaches; it does not
  detect a degree that is too low). 2D and fourth-order defaults are unchanged
  ({ref}`pde-conforming-accuracy`).
: [#309](https://github.com/xywei/volumential/pull/309) — run the plain
  List 1 tables by default at order 3 in 3D. At `quad_order = 3` the largest
  target degree the 27 nodes accept, `p = 4`, leaves the compressed near
  field's node error 1.0 to 1.9 times the plain tables' for the 3D Laplace
  kernel on the densities and trees measured for #308, so `pde_conforming="auto"` now enables the
  PDE-conforming route from order 3 in 2D and from order 4 in 3D, and the
  default is never less accurate than the plain tables. **What changes for
  existing callers:** a 3D wrangler or `VolumePotentialSource` at order 3
  with the default `pde_conforming` runs the plain tables, for every
  PDE-conforming kernel (second- and fourth-order), with the plain path's
  cost; passing `pde_conforming=True`, a `PDEConformingConfig` or a dict
  still selects the compressed route there. The ratio above holds only for
  the measured case, Laplace at the default degree; fourth-order kernels
  (default degree 2 at this order) and explicit degrees were not measured
  at order 3. 2D, and
  3D from order 4 on, are unchanged ({ref}`pde-conforming-accuracy`).

Performance
: [#258](https://github.com/xywei/volumential/pull/258) — reuse generated
  kernels across calls instead of rebuilding them on every call. Both
  wranglers built a new List 1 evaluator per call, which threw away its
  memoized kernel, its single-table level check and its compiled program. A
  wrangler now keeps its List 1 evaluators, keyed by everything they are built
  from (target kernel, table shapes, `potential_kind`, `list1_extra_kwargs`),
  and each evaluator keeps one executor per OpenCL context. The box-to-point
  interpolation kernel of `interpolate_volume_potential` is built once per
  dimension, order and argument dtypes, with one executor per context. The
  fused Duffy table program no longer fixes the entry count, so it compiles
  once per node count rather than once per entry count. On a 2013 Xeon-class
  CPU, PoCL 7.0 with 4 compute units, against `e4cf98c`: in a 2D Laplace solve
  at `q_order` 4 (1024 nodes, 64 leaves), List 1 on calls 2 to 5 of one
  wrangler went from 0.06 to 0.14 s, with a program build each, to 0.004 s
  with none, and the whole call from 0.28 to 0.37 s to 0.22 to 0.24 s; a
  second `interpolate_volume_potential` call on 2000 targets went from 0.75 s
  to 0.51 s (most of the rest is the area query, built per call); a second
  fused Duffy evaluation with a new entry count went from 0.9 s to 0.1 s.
  **What changes for existing callers:** no values change. Potentials,
  interpolated values and table entries were bitwise identical in those runs,
  and the new tests check the Duffy values bitwise against the program with
  the entry count fixed. A wrangler holds at most 64 evaluators, the least
  recently used going first; keep the wrangler between solves to benefit.

Diagnostics
: [#409](https://github.com/xywei/volumential/pull/409): `ExpM2L` and
  `TaylorM2L` solvers built with `near_field_table=None` now give a
  `RuntimeWarning` when a solve leaves out the near field. Before, the default
  `pde_conforming="auto"` looked as if it covered List 1, and the solve returned
  the far field alone without a message. **What changes for existing callers:**
  no values change. Pass `exclude_list1=True` if the far field alone is wanted;
  such a solve does not warn ({doc}`user-guide/directional-m2l`).

: [#259](https://github.com/xywei/volumential/pull/259) — report the
  far-field stage times of the Sumpy wrangler. With
  `drive_volume_fmm(..., timing_data=...)`, `form_multipoles`,
  `coarsen_multipoles`, `multipole_to_local`, `eval_multipoles`,
  `form_locals`, `refine_locals`, `eval_locals` and the `close_p2p_*` stages
  reported NaN, since they recorded no OpenCL events. Each of them now
  enqueues a marker on the wrangler's queue before and after its work, and
  `SumpyTimingFuture` takes the pair as `markers=(start, end)` and returns the
  span between them in seconds. **What changes for existing callers:** on a
  queue with `PROFILING_ENABLE` these stages report finite seconds. The span
  includes the time the device waits on the host inside a stage, such as code
  generation on a first call. Without profiling they still report NaN.
  Collecting `timing_data` now waits for the far-field stages to finish. The
  List 1 stage and the FMMLib wrangler are unchanged
  ({doc}`user-guide/volume-fmm-workflow`).

Infrastructure
: [#355](https://github.com/xywei/volumential/pull/355) — make
  `Testing (macOS)` in `CI Full` run the suite again. From 2026-12-13 every
  run died with `Fatal Python error: Bus error`, or now and then another
  native fault. The crashed thread was a PoCL CPU worker running sumpy's
  loopy FFT, which sumpy uses because PoCL 7 miscompiles VkFFT. The FFT keeps
  two complex arrays of the transform length per work-item, 32 work-items to
  a group, so at length 1323, in the 3D far field at order 16, one work-group
  needs 1.3 MiB of stack. PoCL starts its workers with default thread
  attributes, and on macOS that means a 512 KiB stack, where Linux gives
  8 MiB. The job now starts the test run's Python with a `pthread_create`
  interposer, `.github/scripts/macos_thread_stack.c`, that gives threads
  started with default attributes 8 MiB. Before the tests, a kernel whose
  work-group needs 1 MiB of worker stack runs without the interposer, as a
  control, and with it, in the Python the tests run in; the job fails if
  the second run does. When the test run fails, a
  last step prints the crashed native thread from the macOS crash report,
  which faulthandler cannot show ({doc}`development/ci`). The job no longer
  measures coverage: nothing read the report, and with it the serial suite
  took 81 of the job's 90 minutes. **What changes for
  existing callers:** nothing in the package. On macOS, a 3D Sumpy FMM at
  high order on PoCL's CPU device crashes the same way outside CI.
  `POCL_DEVICES=basic` avoids it: that device runs kernels on the calling
  thread, with one compute unit.
: [#346](https://github.com/xywei/volumential/pull/346) — make
  `Testing (Linux)` run the whole suite and report it. From 2026-12-18 the
  runner shut down about four fifths of the way through every run, and the
  rest of the suite, the JUnit file and the artifacts were lost. The cause
  was one test, whose monkeypatched `Array.get` failed an `assert` whose
  report calls `get` again, without bound at `-vv`; it now records the sizes
  it reads back and asserts on them afterwards. The suite runs in three
  shards on three runners (`.github/scripts/run_pytest_shard.sh`), each on
  four xdist workers with one PoCL thread each, at `-v`, with
  `--durations=25`, beside a memory guard
  (`.github/scripts/memory_guard.sh`) that turns a runaway test into one
  crashed worker, reported by name. A documentation-only pull
  request skips the type-check, Loopty, test and smoke jobs; runs on `main`
  are no longer cancelled by the next push; every job has a timeout
  ({doc}`development/ci`). Running the whole suite again surfaced two
  failures it had been hiding, both fixed: the PDE-conforming setup checked
  the parity symmetry of a residual matrix against the residual's own scale,
  so the rounding of the product it subtracts failed the check at order 10
  on CPUs whose BLAS uses AVX-512, and a test compared the wall times of a
  parallel and a sequential decompression while other xdist workers held
  every core. Two failures that #349 and #351 brought are fixed too:
  `_ensure_interpolation_target_coverage` again returns without a host copy
  for an empty multiplicity, and a muted-bubble test clears the memoized
  decomposition before it patches the pivots. The DMK raw-loopy gate, which
  failed on a manual `WeakKeyDictionary` until #348, now also runs in the
  Loopty & Architecture Check job. **What changes for existing callers:** the PDE-conforming setup
  no longer raises `RuntimeError` on the residual parity check where only
  rounding breaks the symmetry; nothing else.
: [#257](https://github.com/xywei/volumential/pull/257) — key the kernel
  cache on the code that generates the kernels, and make Volumential's cache
  switches work. `KERNEL_VERSION` now carries a hash of the content of the
  kernel-defining modules instead of the Git revision. A commit that touches
  none of them keeps the cached kernels, and an uncommitted edit to one of
  them no longer reuses stale ones. `KernelCacheWrapper` now reads
  `volumential.CACHING_ENABLED` and `volumential.OPT_ENABLED`, which were
  documented but never read: the cache is used only when both Volumential's
  and sumpy's caching switches are on, kernels are optimized only when both
  optimization switches are on, and the kernels are stored in
  `volumential.code_cache` instead of sumpy's. The expression evaluator and
  the box operators split their loops by the host's core count, and that
  count is now part of their cache key, so a cache shared between hosts no
  longer serves a kernel split for another host. **What changes for existing
  callers:** the first run after the upgrade generates each kernel once into
  the new cache. `VOLUMENTIAL_NO_CACHE`, `VOLUMENTIAL_NO_OPT`,
  `set_caching_enabled`, `set_optimization_enabled` and `CacheMode` now take
  effect; `SUMPY_NO_CACHE` and `SUMPY_NO_OPT` work as before. Computed values
  do not change.

Maintenance
: [#387](https://github.com/xywei/volumential/pull/387): require Loopty below 0.16.
  Loopty has moved modules that Volumential imports, so its next release would
  break a fresh install.

: [#374](https://github.com/xywei/volumential/pull/374): work with a sumpy
  that runs its FFT M2L with real-to-complex transforms, which it does for
  real data when its FFT backend is VkFFT. The M2L of
  {class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` keeps complex
  transforms, and the native driver follows the setting of a raw sumpy
  wrangler. Nothing changes with the pinned sumpy.

: [#262](https://github.com/xywei/volumential/pull/262) — remove duplicated
  host code. `volumential.tables.orbits` imports its eight
  index-arithmetic helpers from {mod}`volumential.tables.orbits` instead of
  keeping a second copy of them. A new test runs the removed copies against
  the library over every entry of small 2D and 3D tables. The two wranglers'
  `eval_direct_single_out_kernel` methods share one List 1 body,
  `volumential.tables.list1.apply_list1_tables`; each keeps its
  signature and its own steps before and after it, and the shared body uses
  the List 1 evaluators the wrangler keeps. `volumential.list1` uses
  the array-layout cache token of `volumential.mesh.meshgen` instead
  of its own copy; the token includes the queue only when one is passed. The
  List 4 upsampling rule and the basis L1 norms of the RKE table assembly
  evaluate Lagrange polynomials through the barycentric helpers of
  {mod}`volumential.mesh.lagrange`
  instead of their own product formula.
  **What changes for existing callers:** every name stays importable from
  where it was. The List 4 upsampling matrix and the RKE basis norms change
  in the last digits only: they agree with the former product formula to
  1e-13 relative for orders 1 to 8. Nothing else changes value.

Deprecations
: [#262](https://github.com/xywei/volumential/pull/262) — deprecate the
  box-specific operator classes of `volumential.box_operators`:
  `DiscreteLegendreTransform`, `BoxSum`, the empty
  `InverseDiscreteLegendreTransform` and their bases `BoxSpecificMap` and
  `BoxSpecificReduction`. Nothing in Volumential uses them, and no test ran
  `DiscreteLegendreTransform` or `BoxSum`. They are removed after 2027.1.
  **What changes for existing callers:** the names stay importable from
  `volumential.box_operators` and `volumential.tools`, and importing them is
  silent. Constructing one, or subclassing one, emits a `DeprecationWarning`.
  `DiscreteLegendreTransform` and `BoxSum` are otherwise unchanged.
  `InverseDiscreteLegendreTransform` was never implemented. Constructing it
  now warns and raises `NotImplementedError`, a subclass of `RuntimeError`.
  A call without arguments raised `RuntimeError` before, so a handler for it
  still catches the error. A call with arguments, such as
  `InverseDiscreteLegendreTransform(2, 3)`, raised `TypeError` at argument
  binding before; a `TypeError` handler no longer catches it.
  `generate_leading_order_filtering` is not deprecated.

### October 2026

Tables and numerics
: [#204](https://github.com/xywei/volumential/pull/204) — form the local
  expansions of List 4 pairs from upsampled sources. On a 2:1 tree such a
  source box is twice the size of the target box and only half its own size
  away from it, where point quadrature at its nodes is much less accurate than
  for the other far pairs. Its density is now interpolated to a Gauss rule with
  `ceil(1.5 * q_order)` nodes per axis, and P2L runs from those nodes; both
  wranglers take `list4_upsampling`, and `1` restores point quadrature. **What
  changes for existing callers:** in 1-D and 2-D the upsampling is on by
  default, so results on graded trees change; uniform trees have no List 4 and
  do not. On the graded-tree test the max error at `q_order` 8 falls by 21%,
  and on trees with more grading by up to a factor of 166, for 1.7 to 4% of
  the near-field time. In 3-D it added 1.5 to 45% and is opt-in
  (`list4_upsampling=1.5`) ({ref}`graded-tree-list4`,
  [#178](https://github.com/xywei/volumential/issues/178)).
: [#203](https://github.com/xywei/volumential/pull/203) — rebuild the 2D
  tables that a cache got from the scalar builder before #200 for a kernel that
  can be complex valued. Such a table holds the real part of the right table:
  real entries in a real table, which a complex manager also reads, or an
  imaginary part of zero in a complex one. It loaded as if nothing were wrong.
  Every DuffyRadial build now records `table.builder_revision` with its
  routing, and the cache stores it with the payload. **What happens to an
  existing cache:** a 2D DuffyRadial table that records no revision, whose
  routing is not `batched`, whose entries are real or complex with every
  imaginary part exactly zero, and whose kernel can be complex valued is a
  cache miss: the first `get_table` rebuilds it, logs a `WARNING` naming it,
  and stores the rebuilt table with the revision. That takes in some tables
  that were right, such as 2D Yukawa tables, whose imaginary part is zero in
  fact; they are rebuilt once. A real manager cannot rebuild a 2D Helmholtz
  table, since the scalar builder now refuses one, so its `get_table` raises a
  `RuntimeError` where it used to serve the real part; a complex manager
  rebuilds it as a complex table. A manager opened read-only cannot rebuild, so
  `get_table` raises a `RuntimeError` for any such table instead of serving it.
  Everything else in the cache — tables of real-valued kernels such as Laplace,
  3D tables, batched builds, tables with a nonzero imaginary part, registered
  external tables — loads as before, and the cache schema version does not
  change ({doc}`user-guide/table-build-routing`,
  [#201](https://github.com/xywei/volumential/issues/201)).

Infrastructure
: [#212](https://github.com/xywei/volumential/pull/212) — pin the Git
  dependencies in `pyproject.toml`, release through Git tags, and set the
  version to `2026.1`, the first release. PyPI rejects any distribution whose
  metadata has a direct reference, and Volumential's `inducer` dependencies
  are only usable from Git
  ([#211](https://github.com/xywei/volumential/issues/211)), so a release is a
  tag `v<version>`, installed with
  `pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"`,
  and a tag now makes a GitHub Release with the sdist and wheel rather than a
  PyPI upload. The dependencies that came from Git are direct references
  pinned to the commits `uv.lock` had, so pip installs them too, and the
  `[tool.uv.sources]` table is gone. The `fmmlib` extra pins `pyfmmlib` the
  same way, to the commit of its `v2026.1` tag, so it builds `pyfmmlib` from
  source and needs a Fortran compiler with OpenMP; without one, leave the
  extra out and install `pyfmmlib` `2026.1` or later from PyPI's wheels or
  conda-forge. `pyopencl` asks for `2026.1.4` or later, which conda-forge does
  not have yet, so it comes from PyPI's wheel, whose ICD loader has to be
  pointed at a conda environment's PoCL with `OCL_ICD_VENDORS`; the
  development recipes now export it. **What changes for an existing
  environment:** the other pins are the commits the lock had; a sync moves
  `pyfmmlib` from the locked commit of upstream `main` to the `v2026.1`
  commit, the same code plus a version bump, and `pyopencl` from `2026.1.2`
  to `2026.1.4`. CI installed the heads of upstream `main`, whatever the lock
  said; it now tests the pins, and a weekly job in `CI Full` tests the heads,
  `pyfmmlib`'s included. `.github/scripts/bump_git_pins.py` moves the pins
  ({doc}`getting-started/installation`, {doc}`development/releases`).

### September 2026

Documentation
: [#152](https://github.com/xywei/volumential/pull/152) — build, link-check
  and preview the site on every pull request against `main` through a
  `Documentation` CI job,
  add the GitHub Pages deployment workflow, and retire the GitLab documentation
  job ({doc}`development/ci`).
: [#149](https://github.com/xywei/volumential/pull/149) — content hygiene: a
  gallery page for the example scripts, the notebooks rendered without
  execution, a sitemap and OpenGraph metadata, docstrings on six modules, API-page
  coverage reported by `sphinx.ext.coverage`, and docstring coverage
  ratcheted by `interrogate`.
: [#148](https://github.com/xywei/volumential/pull/148) — information
  architecture: the Diátaxis layout of this site, redirects for the old page
  URLs, and `README.md` reduced to a landing page (reviewed as
  [#147](https://github.com/xywei/volumential/pull/147), re-landed on `main`
  as #148).
: [#146](https://github.com/xywei/volumential/pull/146) — rebuild the
  documentation toolchain: `pydata-sphinx-theme`, MyST Markdown,
  `sphinx-copybutton`, `sphinx-design`, a recursive `autosummary` API tree, and
  a `nitpicky` build with warnings as errors and a link check.
: [#144](https://github.com/xywei/volumential/pull/144) — acknowledge
  AI-assisted development and automated review
  ({doc}`development/ai-assisted-development`).

Evidence and benchmarks
: [#163](https://github.com/xywei/volumential/pull/163) — move the benchmark
  drivers, the two split-order convergence sweeps and their driver-only tests
  out to the manuscript repository, which pins the Volumential revision it
  measured; `7c75ed1` is the last revision that carries them in this tree. The
  `Examples (Smoke)` CI job no longer runs their smoke modes, and
  {doc}`benchmarks/index` is now contributor guidance on what a measurement
  must record rather than a per-driver reference.
: [#143](https://github.com/xywei/volumential/pull/143) — Paper 1 evidence
  library, drivers, table-builder fixes and modernization.
: [#134](https://github.com/xywei/volumential/pull/134) — per-phase operation
  and time shares of end-to-end solves.
: [#133](https://github.com/xywei/volumential/pull/133) — Helmholtz and
  windowed-assembled rows for the 3D composition benchmark.
: [#132](https://github.com/xywei/volumential/pull/132) — 3D split-parameter
  sweep with a resolved FMM-order rule.

Tables and numerics
: [#200](https://github.com/xywei/volumential/pull/200) — keep complex values
  on the 2D scalar DuffyRadial path. Its radial rule called `float()` on every
  integrand value, so a 2D Helmholtz table built by the scalar builder, with no
  queue or after a failed batched build, held the real part of the right table
  and an imaginary part of zero; a complex table also kept its points in its
  complex dtype. The rule now keeps complex values, as the 3D rule did, and the
  scalar builder casts its entries to the table dtype once, through the check
  the batched builder uses: a real table drops an imaginary part only when it
  is within `256 eps` of the real scale, as it is for 2D Yukawa, whose zero
  imaginary part cost 17,640 `ComplexWarning`s per run of
  `test_table_manager.py`. A cached complex 2D table with a scalar routing is
  worth rebuilding ({doc}`user-guide/table-build-routing`,
  [#180](https://github.com/xywei/volumential/issues/180)).
: [#185](https://github.com/xywei/volumential/pull/185) — the far-field
  direct-sum test from #179 now checks List 1 against the geometry; before, a
  far box filed in List 1 instead of List 3 or 4 dropped out of both the FMM
  and the direct sum, and the test passed.
: [#179](https://github.com/xywei/volumential/pull/179) — pin what #175
  relies on. One test compares the far field with a direct sum on a tree whose
  non-leaf boxes have leaf colleagues; another splits leaves of two levels in
  one `BoxTree.refine_and_coarsen` call, which a `boxtree` older than upstream
  13c9db9 gets wrong without an error; and `test_volume_fmm_laplace` tightens
  from 5e-2 to 1e-3. The user guide now states what the 2:1 balancer allows in
  List 4 and what it costs in accuracy ({ref}`graded-tree-list4`,
  [#178](https://github.com/xywei/volumential/issues/178)).
: [#175](https://github.com/xywei/volumential/pull/175) — keep box-tree
  refinement local. `BoxTree.refine_and_coarsen`, and with it
  `update_mesh`, used to refine every leaf of a level whenever it refined one,
  so a refined mesh was always uniform; now it refines the marked leaves and
  keeps adjacent leaves within one level of each other, so refined meshes are
  adaptive and node counts and errors change for existing callers. A regression
  test checks the volume FMM against the exact solution on a graded tree, and
  `examples/laplace2d_adaptive.py` with its gallery card shows an adaptive
  volume calculation next to the uniform one ({doc}`examples/gallery`). The
  gallery manifest now also records the commit of each recorded package
  installed from Git ({doc}`development/gallery-assets`).
: [#139](https://github.com/xywei/volumential/pull/139) — emit `cos`/`sin`
  instead of `cdouble_exp` in the fused Duffy program, about a tenfold speedup
  on complex kernels ({doc}`user-guide/table-build-routing`).
: [#137](https://github.com/xywei/volumential/pull/137) — make the
  batched-to-scalar Duffy fallback loud and recorded, with a strict mode that
  also refuses cached tables of unverifiable provenance.
: [#131](https://github.com/xywei/volumential/pull/131) — windowed RKE table
  assembly: certified assembly of fixed-parameter tables from a
  parameter-independent windowed channel family
  ({doc}`design-notes/windowed-channels`).

Infrastructure
: [#200](https://github.com/xywei/volumential/pull/200) — run the
  pull-request suite on four `pytest-xdist` workers. `Testing (Linux)` set
  `CISUPPORT_PARALLEL_PYTEST=yes`, a value `ci-support` does not know, so the
  suite had always run in one process; with `xdist` the suite took 215 to
  288 s, where it took 475 and 559 s serially on the two pushes to `main`
  before it.
  The end-of-session cleanup of table caches now runs on the controller only,
  and the completeness tests build their tables under `tmp_path`
  ({doc}`development/testing`,
  [#194](https://github.com/xywei/volumential/issues/194)).
: [#196](https://github.com/xywei/volumential/pull/196) — keep the
  pull-request suite inside its timeout. The pytest step of `Testing (Linux)`
  runs under a 900 s timeout and took up to 772 s of it. The two 3D cases of
  `test_assembled_matches_direct_batched`, 190 to 231 s of that, now run in the
  full-accuracy tier of `CI Full`, which grows to 81 tests; their direct
  reference is built on the device `PYOPENCL_CTX` selects, like the rest of
  the tier ([#186](https://github.com/xywei/volumential/issues/186)).
: [#195](https://github.com/xywei/volumential/pull/195) — give the two 3D
  split-versus-nonsplit full-accuracy tests a margin. What they measured was
  the error of the rule that integrates the smooth split remainder at the
  base quadrature order: 9.7e-7 for the Helmholtz potential, against a 1e-6
  tolerance. They now integrate the remainder at order 6, where the largest
  difference is 2.0e-10, and assert 1e-8. The one-off Yukawa failure of
  [#190](https://github.com/xywei/volumential/issues/190) is still open.
: [#193](https://github.com/xywei/volumential/pull/193) — let `PYOPENCL_CTX`
  pick the device everywhere it had a rule of its own. The eleven manufactured
  checks of `test_duffy_batched_manufactured.py` skipped on anything but a GPU,
  so they ran in no CI job; they now take the `PYOPENCL_CTX` device like the
  other tests that build their own context, and at seconds on a CPU they run in
  the default suite. `test_fmmlib_batched_stages.py` no longer always takes
  PoCL, and `helmholtz2d.py` and `helmholtz3d.py` no longer ignore the
  variable. All three Helmholtz examples stop when it selects several devices
  ({doc}`getting-started/device-selection`).
: [#192](https://github.com/xywei/volumential/pull/192) — run all of the
  full-accuracy tier. `CI Full` named two files, so the five `full_accuracy`
  cases of `test_windowed_rke.py` ran in no CI job; it now selects the marker
  over the whole `test` directory, 79 tests. The OpenCL queue of that module
  now comes from the same `PYOPENCL_CTX` helper as the rest of the tier. The
  tests of that helper now fail, rather than skip, when it finds no device
  where it should: a helper that lost its fp64 CPU fallback used to leave
  them green.
: [#189](https://github.com/xywei/volumential/pull/189) — run the
  full-accuracy tier. Its 32 tests built their context on the first fp64 GPU
  whatever `PYOPENCL_CTX` said, so on the GPU-less runner of `CI Full` all of
  them skipped and the job stayed green. The tests that build their own
  context, and the shared near-field table builds, now run on the device
  `PYOPENCL_CTX` selects, CPU or GPU; without it the fp64 ones take an fp64
  GPU and fall back to an fp64 CPU. The 42 fp64 volume FMM regressions that
  the same helper gated join the tier, because the pull-request suite cannot
  afford them on a CPU. `CI Full` runs all 74 on the PoCL CPU, fails if any
  of them skips, and runs the two 3D split-versus-nonsplit tests at the
  reduced size that `VOLUMENTIAL_FULL_ACCURACY_REDUCED=1` selects
  ({doc}`development/testing`). What the first runs turned up is in
  [#190](https://github.com/xywei/volumential/issues/190).
: [#181](https://github.com/xywei/volumential/pull/181) — lift the macOS
  skips. Six test modules skipped themselves on macOS unless
  `VOLUMENTIAL_RUN_UNSTABLE_DARWIN_TESTS=1` was set. The aborts they avoided
  were the PoCL 3.1 kernel-link failure that
  [#177](https://github.com/xywei/volumential/pull/177) fixed, so the skips and
  the variable are gone, and the macOS job in `CI Full` runs the same tests as
  `Testing (Linux)`. The pytest configuration now lives only in
  `pyproject.toml`, because pytest ignored it there while `pytest.ini` existed
  ({doc}`development/testing`).
: [#157](https://github.com/xywei/volumential/pull/157) — three CI and
  backend-portability fixes ([#151](https://github.com/xywei/volumential/issues/151)):
  `set -euo pipefail` in the `Examples (Smoke)` job, which could only fail on
  its last command and so reported a broken `helmholtz2d.py` green for weeks;
  a branch-free `r**power * log(r + 1e-300)` in the Helmholtz split kernels, so
  that no relational reaches sumpy's CSE and the split works on the symengine
  backend as well as on sympy; and a source build of `pyfmmlib` in
  `Testing (Linux)`, which puts the eight batched-P2M tests of
  `test_fmmlib_batched_stages.py` under CI for the first time
  ({doc}`development/ci`).
: [#150](https://github.com/xywei/volumential/pull/150) — follow upstream
  `sumpy` `main`: its sympy-to-pymbolic mapper became sympy-only and its FFT-app
  helper keyword-only, so the batched Duffy builders now fold symbol-free
  scaling constants to literals and inherit sumpy's cached FFT-plan hook;
  `sumpy` and `loopy` relocked.
: [#141](https://github.com/xywei/volumential/pull/141) — restore CI on `main`
  (Python 3.12 test environments, `loopy` bounds check).
: [#140](https://github.com/xywei/volumential/pull/140) — modernize the
  codebase: six reviewed packages, the `volumential.wranglers` split, and
  `ruff.toml` as the single lint configuration.
: [#135](https://github.com/xywei/volumential/pull/135) — track upstream
  `boxtree` and `pyfmmlib` `main`, so the `fmmlib` extra resolves through
  `uv.lock` rather than to a release that lacks OpenMP and the batched
  wrappers ({doc}`getting-started/installation`).

### Earlier

Before September 2026 the project's history lives in the pull requests and
commits themselves; `git log` is the reference. The pieces of it that still
shape the current design are described in {doc}`design-notes/index` and in the
user guide rather than reconstructed here.
