# ORBIT canonicalization

*Implemented in {mod}`volumential.tables.orbits`, which holds the canonical
host copy of the arithmetic index maps and builds the List 1 reconstruction
metadata from them. The storage format and the portable Loopty runtime
consumer ({mod}`volumential.tables.list1`) are documented in
{doc}`../user-guide/nearfield_symmetry`; this page is about why the scheme has
the shape it has.*

```{figure} ../gallery/orbit-reduction.svg
:alt: Three-stage schematic from raw List 1 cases through vectorized canonical orbit reduction and SQLite v5.0 compact storage to Loopty canonical-orbit CSR runtime evaluation on CPU and GPU.
:width: 100%

Schematic, not computed output: how canonical orbits (33 cases $\to$ 7 orbits
in 2D; 139 cases $\to$ 10 orbits in 3D) flow into portable Loopty CPU and GPU
List 1 evaluators. Entry storage shrinks by up to $8\times$ (2D) / $48\times$
(3D), while runtime evaluator memory falls by $139/10 \approx 14\times$ in 3D
($33/7 \approx 4.7\times$ in 2D) when unpacking one dense $q^d \times q^d$
block per orbit class.
```

## The redundancy

A near-field interaction table is indexed by
`(source_mode, target_mode, interaction_case)`: one entry per source basis
function, per target node, per relative position of a source box to the target
box in List 1. That index set is large — it grows like
$n_{\rm cases} \times q^{2d}$ — and it is massively redundant, because the
kernel and the box geometry share symmetries. Reflecting a case vector across
an axis, or permuting two axes, maps one entry onto another entry of the same
table up to a sign.

{mod}`volumential.tables.orbits` determines which operations are available:
they depend on the dimension and on the symmetry properties of the kernel, so a
scalar Laplace table in 3D admits the full hyperoctahedral group while an
axis-differentiated kernel admits only the subgroup that preserves the
differentiation axis.

## Two ways to canonicalize

**Dense.** Build the full orbit structure once — a map from every full entry id
to its canonical representative, plus a per-entry sign from signed union-find —
and store the representatives. This is straightforward, it is the
construction-time oracle, and it remains the fallback for 1D tables and for a set
of transforms that is not closed under composition.

Its cost is the map itself. It is $O(n_{\rm cases} q^{2d})$ integers that have
to be built at construction time and, in the naive online scheme, *shipped to
the device* so the List 1 kernel can dereference it per interaction.

**Arithmetic.** {mod}`volumential.tables.orbits` derives, per interaction
case and from the case vector alone, an axis permutation, an axis sign pattern
and an axis grouping. Given those, the canonical address of an entry is an
integer computation on the mode digits — the same computation on the host and
inside the generated List 1 OpenCL kernel — so no full-entry map exists at
runtime at all. Per case the kernel carries `case_orbit_ranks`
(`uint16[n_cases]`) and the packed `uint8`/`int8` descriptor arrays
`case_axis_perm`, `case_axis_sign`, `case_axis_group`; per entry it carries
nothing.

`build_arithmetic_case_metadata` builds those descriptors, and
`enumerate_scalar_arithmetic_representatives` lists the full-table entry id of
every compact orbit representative, which is what lets a symmetry-reduced Duffy
build fill a compact `table.data` array directly instead of building a dense
buffer and discarding most of it.

## Signed subgroups in closed form

The scalar descriptors cover the full group. A derivative or tensor kernel
keeps a subgroup $G$ of the hyperoctahedral group, and its table value changes
by a character $\chi(g) = \pm 1$ under each kept element. For those tables
{func}`~volumential.tables.orbits.build_orbit_structure` reduces $G$ to
per-case data, after checking that the transforms the table lists are exactly
the maps their signatures induce, that they are closed under composition and
that $\chi$ is a homomorphism (a table that fails the first check raises;
one that fails closure, or whose characters do not compose, keeps the dense
maps, as before: a direction whose components are near the absolute tolerance
of the table's symmetry test can give such characters). An element
$g = (\sigma, \pi)$ reflects input axis $j$ when $\sigma_j = -1$ and moves
input axis $\pi_i$ to output axis $i$; on a mode digit it acts by
$(g a)_i = \phi(\sigma_{\pi_i}, a_{\pi_i})$ with $\phi(-1, x) = q - 1 - x$,
and on a case vector by $(g c)_i = \sigma_{\pi_i} c_{\pi_i}$. The stored
representative of an entry is the image with the smallest case id and, among
the elements that reach that case, the smallest pair id; its sign is the
character of the first such element in the dense path's visiting order.
Two engines evaluate that rule without any array over the whole table.

**Product groups.** When $G$ is all reflections times the permutations that
fix a set $F$ of axes, and $\chi$ is the product of $\sigma_j$ over a set
$O \subseteq F$ of odd axes (axis derivatives and their chains, source
derivatives, Stokes tensor components, the scalar group with $F = O =
\emptyset$), the rule has a closed form. Write each output axis's digits as
the code $s q + t$ of its source and target digit. Axes whose case component
is zero are folded to the orientation with the smaller code; then codes are
sorted within each group of axes that carry equal canonical case values
(each fixed axis is a group of its own). The sign is $+1$ on an entry that is
its own representative, and otherwise the product over the odd axes of
$-\operatorname{sign}(c_a)$, or, where $c_a = 0$, of $+1$ when the axis's
digits lie strictly below their reflection in lexicographic order and $-1$
otherwise. The representatives of a canonical case are the multisets of
codes per group (alphabet $q^2$, or $\lceil q^2 / 2 \rceil$ for a folded
group), listed directly; a representative's rank in that compact order is
the mixed radix of the lexicographic multiset ranks of its groups, which the
hockey-stick identity telescopes to two binomial coefficients per axis.

**Coset lists.** Any other closed group (a directional derivative along a
direction with more than one nonzero component, or a group that fails the
product check) visits, per case, the few elements that map the case to its
canonical case and keeps the smallest image, the identity first on a
canonical case, exactly as the dense path does.

The representatives, their order and the signs are the dense path's bit for
bit: `test/test_orbit_signed_arithmetic.py` compares them exhaustively at
orders 1 to 6 in 2D and 3D for every kind of group, with both engines. Table
values, routes and order limits are unchanged; what changes is the memory a
build of a derivative table needs (see
{doc}`identity-tables`).

### Fold and unfold as Loopty kernels

{mod}`volumential.tables.orbit_kernels` evaluates the same maps on an OpenCL
queue, a block of cases and a window of their pairs at a time.
`orbit_axis_codes_kernel` computes each output axis's oriented code, its slot
within its group and whether the axis contributes a reflection;
`orbit_fold_product_kernel` places the codes by slot and writes the
representative, the sign and the compact rank; `orbit_fold_coset_kernel`
takes the minimum over the padded visiting list of a packed key (image,
position in the list, odd character), so the first element reaching the
smallest image wins; `orbit_rank_to_position_kernel` maps compact ranks to
stored positions and `orbit_unfold_kernel` gathers
`out[e] = sign(e) * values[pos(e)]`. Every index is a loop variable or an
entry of an index array whose type bounds it, and the Loopty gate in
`test/test_architecture_and_loopty.py` decides all of their obligations on
CPU and GPU schedules. The device unfold takes real values only: numpy
multiplies a complex value by the sign as a complex number, which can give a
zero part the other sign than a real multiplication, so complex tables use
the host copy, which is the reference.

## List 1 from the reduced table

The List 1 evaluator multiplies by one dense $q^d \times q^d$ block per
canonical case and level; every other case reaches its block through a
permutation of source and target modes and a sign (see the kernels below).
So all it needs from a symmetry-reduced table is, for each entry of the
canonical cases, where its value is stored and with which sign. Before, the
payload preparation read both from arrays over all $n_{\rm cases} q^{2d}$
entries (a 4-byte position and a scale per entry, and the generic
canonicalization's maps behind them); now, for every table with an orbit
structure ({class}`~volumential.tables.orbits.ReducedEntryMap`,
{func}`~volumential.tables.orbits.reduced_entry_map`), it reads them through
the closed-form fold, a window of whole source rows of one case at a time
({data}`~volumential.tables.orbits.ORBIT_BLOCK_WINDOW_ENTRIES` entries), so
it holds no array over the whole table.

Within one case and a window of source rows, the product engine's fold
needs no per-entry division: each output axis's oriented code depends only
on the source and target digit of its input axis, so it is read from a
$q \times q$ table per axis, indexed by the digits of the window's rows and
of all targets, decoded once; the codes are then sorted within their groups
and the representative and the sign assembled as above.

**The compact arithmetic layout.** For the scalar group, axis derivatives
and their chains, and directional derivatives, the evaluator stores one value per compact
arithmetic address (the rank computed from the per-case descriptors), and
the stored value of an address is the representative of
its first entry, the smallest case and then the smallest pair. Visiting the
cases in ascending order and each case's rows in ascending windows, a row
first met in a window takes its smallest pair in that window, which is the
same first writer. Every other entry with that address must have the same
representative, and the same sign unless a transform of odd character fixes
the entry (its value is then zero, and the first writer's sign is kept);
both are checked at every entry, as before, now against the closed-form fold
instead of the per-entry arrays.

**The dense composition.** A table whose group has no compact arithmetic
form (the Stokes velocity and stress components) keeps the online symmetry maps over source
modes, $O(q^{2d})$ entries: each source mode is moved by the transform those
maps choose, the entry it lands on is folded in closed form to its stored
position and sign, and the sign is cast to the table's dtype and multiplied
by the transform's sign, the same two multiplications in the same order as
before, so the blocks are bitwise equal, signed zeros of complex values
included.

The blocks themselves stay dense: they are the operator the kernels
multiply by, $8 L O q^{2d}$ bytes for $O$ canonical cases and $L$ levels in
double precision ($O / n_{\rm cases}$ of a full table: 10 of 139 cases for the
3D scalar potential — a $139/10 \approx 14\times$ runtime block reduction vs.
up to $48\times$ entry storage reduction — 16 of 139 for a 3D gradient, and 7
of 33 in 2D), held on the host and on the device.
The CPU layout uploads them window by window into the transposed device
buffer instead of forming a transposed host copy first. Full (unreduced)
tables, tables without an orbit structure, and callers that pass per-entry
arrays keep the generic path, unchanged.

The payload's arrays, its blocks, every single-orbit block (the input of the
PDE-conforming compression) and the List 1 apply outputs are bitwise equal
to those of the release before for every kind of group, value dtype and
evaluation dtype: `test/test_list1_reduced_payload.py` compares them with a
verbatim copy of the previous code. What changes is the memory and time of
preparing them (see {ref}`identity-attained-order-end-to-end`).

## What makes it safe

The arithmetic path is a closed-form claim about a group action, so it is
checked against the oracle rather than trusted. Payload preparation validates
the generated compact layout and its signs at every entry of the table
against the representative and sign of that entry, read from the closed-form
fold for a table with an orbit structure, or from the dense
construction-time metadata (`table_entry_ids`, `table_entry_scales`)
otherwise, before the generated descriptor is used. A disagreement is a
build failure, not a silent fall back to dense.

Derivative kernels are the case where signs matter: the orbit metadata is
sign-aware, and the runtime lookup applies a per-entry sign factor when
reconstructing an entry from its canonical representative. Under the FMM
wrangler path the relevant `symmetry_source_direction` is inferred from the
active directional source vector in `source_extra_kwargs` and applied to the
lookup metadata for that evaluation; see {doc}`../user-guide/derivative_support`.

## What it buys

Two separate wins, often conflated:

- **Storage.** Only canonical entries are built and persisted. Reduced tables
  store representative values in a compact `table.data` array with the
  corresponding full ids in `reduced_entry_ids`, and cache payloads carry
  `reduced_entry_ids` plus `reduced_data` — never a dense
  $n_{\rm cases} \times q^{2d}$ buffer, and never NaN sentinels.
- **Build time.** The expensive singular quadrature runs once per orbit rather
  than once per entry, which is where most of the table build time is saved.

The runtime consumer turns that same orbit structure into a single
device-resident Loopty evaluation path:

- **Canonical-orbit Loopty CSR ({mod}`volumential.tables.list1`)**: unpacks
  each distinct canonical orbit once into a compact $q^d \times q^d$ device
  matrix and executes target-centric CSR accumulation in checked Loopty kernels
  for both CPU (staged private windows) and GPU (count-free ragged CSR).

## Portable Loopty List 1 evaluation kernels

At runtime, {mod}`volumential.tables.list1` unpacks each distinct canonical
orbit once into a compact $q^d \times q^d$ transposed device matrix
`canon_mats_T[mat_id, t_canon, s_canon]` and stores each target box's List 1
neighbors as target-centric CSR tuples
`(pair_sbox, pair_mat_id, pair_case, pair_scale)` sorted by `(mat_id, case)`.
Every interaction pair `(ti, p)` reconstructs the full-case matrix entry on the
fly via the case's source inverse permutation `case_inv_perm` and target forward
permutation `case_fwd_perm`:

$$
u_{t_i}[t] \;\mathrel{+\!=}\;
\text{scale}_{t_i, p}
\sum_{s=0}^{q^d - 1}
T^{\top}_{\mathrm{mat}(t_i, p)}\!\bigl[\pi_{\mathrm{fwd}}(\mathrm{case}, t),\, s\bigr]\,
f_{\mathrm{sbox}(t_i, p)}\!\bigl[\pi_{\mathrm{inv}}(\mathrm{case}, s)\bigr].
$$

Because every target box writes to disjoint global quadrature slots
(`target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]]`),
Loopty discharges race-freedom statically with zero atomics on both CPU and GPU
schedules (see {doc}`loopty-kernels` for the annotation vocabulary).

### CPU staged kernel (`list1_canon_csr_cpu_staged`)

On OpenCL CPUs, `list1_canon_csr_cpu_staged` gathers and scales each pair's
source modes once into a body-local `scratch(...)` window `x_s` that
`list1_canon_csr_cpu_staged_schedule` contracts into private register/L1 memory
(`.contract(kern.x_s, lambda ti, p, s: s, memory="private")`), reusing the
gathered source vector across all $q^d$ target nodes in the target box:

```{literalinclude} ../../../volumential/tables/list1/_kernels.py
:language: python
:pyobject: list1_canon_csr_cpu_staged
:caption: volumential/tables/list1/_kernels.py — list1_canon_csr_cpu_staged
```

### GPU count-free Ragged CSR kernel (`list1_canon_csr_gpu`)

On GPUs, `list1_canon_csr_gpu_schedule` assigns one workgroup per target box
(`on_groups(ti)`) and one work-item per target node (`on_items(t)`), reducing
over each box's variable-length neighbor list via count-free `Ragged["pairs"]`
CSR without allocating per-thread scratch arrays:

```{literalinclude} ../../../volumential/tables/list1/_kernels.py
:language: python
:pyobject: list1_canon_csr_gpu
:caption: volumential/tables/list1/_kernels.py — list1_canon_csr_gpu
```

### 2D Laplace rank-1 $\ln(h)$ displacement factorization

Rescaling a 2D Laplace canonical table from reference extent $b_{\mathrm{tbl}}$
to a physical source box of extent $b_s$ adds a constant logarithmic shift
proportional to $\ln(b_s / b_{\mathrm{tbl}}) \int_{B_s} f(\mathbf{y})\,\mathrm{d}\mathbf{y}$.
Instead of materializing a level-specific table, {mod}`volumential.tables.list1`
factors this shift as a rank-1 pass: `list1_box_disp_mass` computes one scalar
weighted mass per active source box, and `list1_add_disp` accumulates the
neighbor masses across every target box's `Ragged["pairs"]` list:

```{literalinclude} ../../../volumential/tables/list1/_kernels.py
:language: python
:pyobject: list1_box_disp_mass
:caption: volumential/tables/list1/_kernels.py — list1_box_disp_mass
```

```{literalinclude} ../../../volumential/tables/list1/_kernels.py
:language: python
:pyobject: list1_add_disp
:caption: volumential/tables/list1/_kernels.py — list1_add_disp
```

## Where to look

- Loopty kernel architecture and schedule guide:
  {doc}`loopty-kernels`.
- Storage format, reconstruction modes, and CPU/GPU scheduling:
  {doc}`../user-guide/nearfield_symmetry`.
- Case enumeration, symmetry discovery, and arithmetic addressing:
  {mod}`volumential.tables.orbits`.
- What a measurement of the symmetry-reduction counts has to record:
  {doc}`../benchmarks/index`.
