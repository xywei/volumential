Near-Field Symmetry Reduction
=============================

Volumential reduces near-field table precomputation, storage, and runtime
bandwidth by canonicalizing table entries under hyperoctahedral symmetry orbits
(:math:`D_4` in 2D, :math:`O_h` in 3D) over
``(source_mode, target_mode, interaction_case)``.

.. figure:: ../gallery/orbit-reduction.svg
   :alt: Three-stage schematic from raw List 1 cases through vectorized canonical orbit reduction and SQLite v5.0 compact storage to CPU tiled BLAS GEMM (list1_gemm) and GPU OpenCL CSR (list1) runtime consumers.
   :width: 100%

   Schematic, not computed output: hyperoctahedral orbit reduction from table
   construction to CPU GEMM and GPU CSR runtime evaluation.

At a glance
-----------

- Near-field tables canonicalize entries under the kernel's symmetry subgroup
  and compute and store only canonical representatives (up to 8x reduction in
  2D, up to 48x in 3D).
- Vectorized NumPy group-action canonicalization in
  :mod:`volumential.orbit_arithmetic` constructs canonical maps in milliseconds
  without Python per-entry loops.
- Derivative kernels use sign-aware orbit metadata so runtime lookup applies
  exact parity factors when reconstructing an entry from its canonical
  representative.
- SQLite cache schema ``5.0`` uses a 3-table WAL layout storing compact
  compressed ``.npz`` payloads (``reduced_entry_ids`` and ``reduced_data``
  with no NaN sentinels) and fails fast on incompatible legacy schemas.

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

Runtime consumers: Loopy canonical-orbit vs. scalar CSR
-------------------------------------------------------

Both :class:`~volumential.wranglers.sumpy_backend.FPNDSumpyExpansionWrangler`
and :class:`~volumential.wranglers.fmmlib_backend.FPNDFMMLibExpansionWrangler`
consume the same compact canonical tables via
:mod:`volumential.wranglers.list1_dispatch`:

- **Portable Loopy canonical-orbit CSR** (:mod:`volumential.wranglers.list1_gemm`,
  default on both CPU and GPU when ``list1_backend="auto"``): unpacks each
  distinct canonical orbit once into a compact :math:`q^d \times q^d` device
  matrix, sorts each target box's List 1 neighbors by canonical orbit, and
  evaluates all interactions on device in a single transformed Loopy kernel
  (unit-stride private buffers on CPU; workgroup-shared source buffers and
  register accumulators on GPU, plus an :math:`O(B N_q)` Loopy kernel for 2D
  Laplace rank-1 log scaling).
- **General scalar OpenCL CSR** (:mod:`volumential.list1`, selected via
  ``list1_backend="csr"`` or used automatically for custom scaling code /
  partially populated boxes): passes the compact canonical values and packed
  per-case descriptors (``case_orbit_ranks``, ``case_axis_perm``,
  ``case_axis_sign``, ``case_axis_group``, ``case_value_offsets``) to the
  device. The OpenCL kernel reconstructs canonical indices and derivative signs
  on the fly with zero dense lookup table on device.

On GPUs, ``list1_target_batch_size`` controls optional target-lane batching
(default ``1``; setting ``32`` enables subgroup/warp experiments with identical
numerical output).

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

- :class:`volumential.table_manager.NearFieldInteractionTableManager` uses
  SQLite schema ``5.0`` in WAL mode with atomic ``BEGIN IMMEDIATE`` writes
  across three tables (metadata, table catalog, and compressed ``.npz``
  payload blobs).
- Symmetry-reduced tables persist only ``reduced_entry_ids`` and compact
  ``reduced_data`` with no NaN sentinels.
- Opening a database from an older incompatible schema fails fast with an
  explicit migration error rather than silently reading stale layouts.
- Callers needing a full dense array must explicitly call
  ``reconstruct_full_table_from_symmetry`` outside the cache path.
