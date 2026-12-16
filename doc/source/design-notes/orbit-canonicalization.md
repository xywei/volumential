# ORBIT canonicalization

*Implemented in {mod}`volumential.tables.orbits`, which holds the canonical
host copy of the arithmetic index maps and builds the List 1 reconstruction
metadata from them. The storage format and the portable Loopty 0.8 runtime
consumer ({mod}`volumential.tables.list1`) are documented in
{doc}`../user-guide/nearfield_symmetry`; this page is about why the scheme has
the shape it has.*

```{figure} ../gallery/orbit-reduction.svg
:alt: Three-stage schematic from raw List 1 cases through vectorized canonical orbit reduction and SQLite v5.0 compact storage to Loopty 0.8 canonical-orbit CSR runtime evaluation on CPU and GPU.
:width: 100%

Schematic, not computed output: how canonical orbits flow into portable Loopty
0.8 CPU and GPU List 1 evaluators.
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
construction-time oracle, and it remains the fallback for any symmetry group
the arithmetic path does not cover.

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

## What makes it safe

The arithmetic path is a closed-form claim about a group action, so it is
checked against the oracle rather than trusted. Payload preparation validates
the generated representative ids and the generated signs against
`table_entry_ids` and `table_entry_scales` — the dense construction-time
metadata — before the generated descriptor is used. A disagreement is a build
failure, not a silent fall back to dense.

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
device-resident Loopty 0.8 evaluation path:

- **Canonical-orbit Loopty CSR ({mod}`volumential.tables.list1`)**: unpacks
  each distinct canonical orbit once into a compact $q^d \times q^d$ device
  matrix and executes target-centric CSR accumulation in checked Loopty kernels
  for both CPU (staged private windows) and GPU (count-free ragged CSR).

## Portable Loopty 0.8 List 1 evaluation kernels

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
source modes once into a `Scratch` window `x_s` that
`list1_canon_csr_cpu_staged_schedule` contracts into private register/L1 memory
(`.contract(kern.x_s, lambda ti, p, s: s, memory="private")`), reusing the
gathered source vector across all $q^d$ target nodes in the target box:

```{literalinclude} ../../../volumential/tables/list1.py
:language: python
:pyobject: list1_canon_csr_cpu_staged
:caption: volumential/tables/list1.py — list1_canon_csr_cpu_staged
```

### GPU count-free Ragged CSR kernel (`list1_canon_csr_gpu`)

On GPUs, `list1_canon_csr_gpu_schedule` assigns one workgroup per target box
(`on_groups(ti)`) and one work-item per target node (`on_items(t)`), reducing
over each box's variable-length neighbor list via count-free `Ragged["pairs"]`
CSR without allocating per-thread scratch arrays:

```{literalinclude} ../../../volumential/tables/list1.py
:language: python
:pyobject: list1_canon_csr_gpu
:caption: volumential/tables/list1.py — list1_canon_csr_gpu
```

### 2D Laplace rank-1 $\ln(h)$ displacement factorization

Rescaling a 2D Laplace canonical table from reference extent $b_{\mathrm{tbl}}$
to a physical source box of extent $b_s$ adds a constant logarithmic shift
proportional to $\ln(b_s / b_{\mathrm{tbl}}) \int_{B_s} f(\mathbf{y})\,\mathrm{d}\mathbf{y}$.
Instead of materializing a level-specific table, {mod}`volumential.tables.list1`
factors this shift as a rank-1 pass: `list1_box_disp_mass` computes one scalar
weighted mass per active source box, and `list1_add_disp` accumulates the
neighbor masses across every target box's `Ragged["pairs"]` list:

```{literalinclude} ../../../volumential/tables/list1.py
:language: python
:pyobject: list1_box_disp_mass
:caption: volumential/tables/list1.py — list1_box_disp_mass
```

```{literalinclude} ../../../volumential/tables/list1.py
:language: python
:pyobject: list1_add_disp
:caption: volumential/tables/list1.py — list1_add_disp
```

## Where to look

- Loopty 0.8 kernel architecture and schedule guide:
  {doc}`loopty-kernels`.
- Storage format, reconstruction modes, and CPU/GPU scheduling:
  {doc}`../user-guide/nearfield_symmetry`.
- Case enumeration, symmetry discovery, and arithmetic addressing:
  {mod}`volumential.tables.orbits`.
- What a measurement of the symmetry-reduction counts has to record:
  {doc}`../benchmarks/index`.
