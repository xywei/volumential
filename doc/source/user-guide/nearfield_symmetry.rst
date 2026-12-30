Near-Field Symmetry Reduction
=============================

Volumential reduces near-field table precomputation, storage, and runtime
bandwidth by canonicalizing table entries under hyperoctahedral symmetry orbits
(:math:`D_4` in 2D, :math:`O_h` in 3D) over
``(source_mode, target_mode, interaction_case)``.

.. figure:: ../gallery/orbit-reduction.svg
   :alt: Three-stage schematic from raw List 1 cases through vectorized canonical orbit reduction and SQLite v5.0 compact storage to Loopty canonical-orbit CSR runtime evaluation on CPU and GPU.
   :width: 100%

   Schematic, not computed output: hyperoctahedral orbit reduction (33 cases
   to 7 orbits in 2D; 139 cases to 10 orbits in 3D) from table construction
   (up to 8x / 48x entry storage reduction) to portable Loopty CPU and GPU
   runtime evaluation (~14x fewer unpacked dense blocks in 3D, 139/10).

At a glance
-----------

- Near-field tables canonicalize entries under the kernel's symmetry subgroup
  and compute and store only canonical representatives (up to 8x entry storage
  reduction in 2D, up to 48x in 3D across the 33 2D / 139 3D 2:1-balanced List 1
  cases). At runtime, unpacking one dense :math:`q^d \times q^d` block per
  canonical case class (7 of 33 in 2D; 10 of 139 in 3D for scalar potentials)
  reduces evaluator block memory by :math:`33/7 \approx 4.7\times` in 2D and
  :math:`139/10 \approx 14\times` in 3D.
- Vectorized NumPy group-action canonicalization in
  :mod:`volumential.tables.orbits` constructs canonical maps in milliseconds
  without Python per-entry loops.
- Derivative kernels use sign-aware orbit metadata so runtime lookup applies
  exact parity factors when reconstructing an entry from its canonical
  representative.
- SQLite cache schema ``5.0`` uses a WAL layout storing compact
  compressed ``.npz`` payloads (``reduced_entry_ids`` and ``reduced_data``
  with no NaN sentinels), splits payloads above 256 MiB into chunks, and
  fails fast on incompatible legacy schemas.
- List 1 reads the stored values of a symmetry-reduced table through the
  closed-form fold, a window of rows at a time, with no array over the
  whole table; only the dense canonical-orbit blocks it multiplies by are
  formed.

The closed-form arithmetic addressing is explained in
:doc:`../design-notes/orbit-canonicalization`; this page covers storage and
runtime consumers.

Orbit canonicalization
----------------------

- Every full table entry ``(source_mode, target_mode, interaction_case)`` maps
  to a canonical representative entry and a signed parity factor.
- Scalar full-symmetry table construction enumerates compact arithmetic ORBIT
  representatives directly without building a dense ``n_cases * n_q_points**2``
  buffer.
- For scalar 3D Laplace at ``q=3``, dense online maps hold ``101,331`` full
  entries (``1.22 MB`` of ``int32`` IDs and ``float64`` scales), whereas the
  compact arithmetic layout stores ``2,510`` representative rows and
  ``1,576`` bytes of per-case descriptors.
- Every other closed symmetry group (axis and mixed derivatives, source
  derivatives, Stokes tensor components, directional derivatives) is reduced
  to per-case data by
  :func:`~volumential.tables.orbits.build_orbit_structure`: representatives
  (:func:`~volumential.tables.orbits.enumerate_orbit_representatives`), the
  fold of any entries to their representatives and signs
  (:func:`~volumential.tables.orbits.canonicalize_entries`) and the unfold
  of a reduced table
  (:func:`~volumential.tables.orbits.unfold_reduced_entries`) then need no
  array over the whole table and agree bit for bit with the dense maps.
  The same fold and unfold run as Loopty kernels on an OpenCL queue
  (:func:`~volumential.tables.orbit_kernels.fold_on_queue`,
  :func:`~volumential.tables.orbit_kernels.unfold_on_queue`).

Runtime consumer: portable Loopty canonical-orbit CSR
-----------------------------------------------------

The evaluator needs, from a symmetry-reduced table, one dense block per
canonical case and level. :func:`~volumential.tables.orbits.reduced_entry_map`
gives a table with an orbit structure a
:class:`~volumential.tables.orbits.ReducedEntryMap`, which reads any full
entry as the position of its stored value and a sign by the closed-form
fold; the payload preparation and the block unpacking read through it, or
through the compact arithmetic layout, a window of
:data:`~volumential.tables.orbits.ORBIT_BLOCK_WINDOW_ENTRIES` entries at a
time, so no array over all :math:`n_{\rm cases} q^{2d}` entries is formed.
The blocks are bitwise those of the per-entry maps they replace (see
:doc:`../design-notes/orbit-canonicalization`).

Both :class:`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`
and :class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`
consume the same compact canonical tables via
:mod:`volumential.tables.list1`:

- **Portable Loopty canonical-orbit CSR** (:mod:`volumential.tables.list1`):
  unpacks each distinct canonical orbit once into a compact
  :math:`q^d \times q^d` device matrix, sorts each target box's List 1
  neighbors by canonical orbit, and evaluates all interactions on device via
  checked ``loopty`` kernels (private ``x_s`` staging windows on CPU;
  count-free ragged CSR on GPU, plus rank-1 2D Laplace logarithmic
  displacement and exterior-normalizer passes when needed).

See :doc:`../design-notes/orbit-canonicalization` for walkthroughs of the live
``list1_canon_csr_cpu_staged``, ``list1_canon_csr_gpu``, ``list1_box_disp_mass``,
and ``list1_add_disp`` kernels, and :doc:`../design-notes/loopty-kernels` for
how Volumential's ``loopty`` annotations and CPU/GPU schedules work.

Derivative kernels
------------------

For derivative kernels, symmetry transforms can introduce sign changes:

- Axis target/source derivatives (``AxisTargetDerivative``,
  ``AxisSourceDerivative``) and mixed axis derivatives track ``axis_sign_power``
  and apply the product of flips on odd-order derivative axes analytically.
- Fixed-direction ``DirectionalSourceDerivative`` kernels preserve collinearity
  (``d`` or ``-d``) when ``symmetry_source_direction`` is provided on the table
  (or inferred from ``source_extra_kwargs`` during FMM evaluation).
- Odd-derivative entries invariant under a sign-changing self-transform vanish
  mathematically; the signed arithmetic path keeps a deterministic zero
  convention without shipping sparse sign-correction tables to the device.

.. code-block:: python

   table = NearFieldInteractionTable(
       ...,
       sumpy_kernel=DirectionalSourceDerivative(LaplaceKernel(2), "dir_vec"),
       symmetry_source_direction=np.array([1.0, 0.0]),
   )

SQLite cache schema 5.0
-----------------------

- :class:`volumential.tables.cache.NearFieldInteractionTableManager` uses
  SQLite schema ``5.0`` in WAL mode with atomic ``BEGIN IMMEDIATE`` writes
  across its tables (metadata, table catalog and compressed ``.npz``
  payload blobs, keyword rows, and the chunks of payloads larger than
  :data:`~volumential.tables.cache.PAYLOAD_CHUNK_BYTES`, whose record holds
  a short manifest instead; see :doc:`identity-tables` for the rule and
  for caches written before chunking).
- Symmetry-reduced tables persist only ``reduced_entry_ids`` and compact
  ``reduced_data`` with no NaN sentinels.
- Opening a database from an older incompatible schema fails fast with an
  explicit migration error rather than silently reading stale layouts.
- Callers needing a full dense array must explicitly call
  ``reconstruct_full_table_from_symmetry`` outside the cache path.
