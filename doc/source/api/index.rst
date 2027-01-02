API Reference
=============

Every public module of :mod:`volumential` has a generated page below, built
from its docstring and its members.  Start from the package tree below or use
the pipeline-grouped module map to jump straight to the component you need.

.. autosummary::
   :toctree: generated
   :recursive:

   volumential

Module map
----------

1. Package entry point and versioning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential` — top-level re-exports (including
  :mod:`~volumential.dmk`, ``create_fp64_context``,
  :func:`~volumential.source.create_array_context`,
  :class:`~volumential.source.VolumePotentialSource`,
  :func:`~volumential.source.V`, and
  :func:`~volumential.fmm.driver.drive_volume_fmm`).
* :mod:`volumential.version` — semantic version tuple and string.

2. Mesh, adaptive tree, and geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.tree` — Layer-1 dimension-generic 2D/3D tree geometry
  (:mod:`~volumential.tree.geometry`), flat-array adaptive quadtree/octree and
  List-1/2/3/4 builders (:mod:`~volumential.tree.adaptive`), and sparse occupied
  box-tree hierarchies (:mod:`~volumential.tree.occupied`).
* :mod:`volumential.mesh.meshgen` — uniform and graded box-mesh construction and
  tensor-product Gauss-Legendre volume quadrature nodes.
* :mod:`volumential.mesh.tree` — :class:`~volumential.mesh.tree.BoxTree`
  (public leaf geometry properties ``leaf_boxes``, ``leaf_levels``,
  ``leaf_centers``, ``leaf_extents``, plus :meth:`~volumential.mesh.tree.BoxTree.copy`
  and :meth:`~volumential.mesh.tree.BoxTree.refine_leaves`), adaptive tree
  refinement via :func:`~volumential.mesh.tree.adapt_boxtree`, coarsening, and
  2:1 level restriction.
* :mod:`volumential.mesh.lagrange` — 1D barycentric Lagrange weights and
  interpolation helpers.

3. Kernels, densities, and extensions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.kernels.registry` — canonical kernel registry and Uniform
  Capability Surface (:data:`~volumential.kernels.registry.CANONICAL_KERNELS`,
  :class:`~volumential.kernels.registry.KernelSpec`,
  :func:`~volumential.kernels.registry.resolve_kernel`,
  :class:`~volumential.kernels.registry.SolverCapability`,
  :exc:`~volumential.kernels.registry.UnsupportedCapabilityError`, and
  :func:`~volumential.kernels.registry.capability_matrix`) covering the eight
  canonical free-space PDE families across ``dim in {1, 2, 3}``.
* :mod:`volumential.kernels.free_space` — built-in 2D/3D free-space kernels
  (Laplace, Helmholtz, Yukawa, Kelvin, Stokes, Biot-Savart, Maxwell, radial basis,
  Constant, Cahn-Hilliard, and fractional Laplacian exterior weights).
* :mod:`volumential.kernels.symmetry` — kernel introspection, scaling policies,
  and drift checks.
* :mod:`volumential.kernels.gaussian` — smooth Gaussian test densities and exact
  reference potentials.
* :mod:`volumential.kernels.greens` — vectorized analytical 2D/3D scalar and
  vector free-space Green's function and addition-theorem evaluators.
* :mod:`volumential.kernels.special_functions` — Schmidt-normalized Legendre
  and solid harmonics, reduced spherical Bessel/Hankel recurrences, Chebyshev
  transforms, and orthonormal Legendre shift matrices.
* :mod:`volumential.extensions.mixed_laplace` — mixed second-derivative Laplace
  and screened kernels and table assembly helpers.
* :mod:`volumential.extensions.function_extension` — layer-potential extension of
  curved domain densities onto a bounding box mesh.
* :mod:`volumential.extensions.source_extension_3d`: high-order extension of a
  source from a smooth curved 3D body to a uniform box mesh.

4. Near-field tabulation, symmetry, and caching
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.tables.table` — target-grouped active-orthant
  Duffy radial-desingularization table builder, fractional cell-constant table
  builder, and table marshalling.
* :mod:`volumential.tables.duffy` — specialized 2D/ND CPU Duffy quadrature
  for algebraic singular kernels.
* :mod:`volumential.tables.identity` — 3D and 2D Laplace (potential and
  target gradient) and 2D and 3D biharmonic (the same, and the second and third
  target derivatives as bases for other tables) near-field tables from a
  dimension-reducing identity in the Legendre basis (source region, channel,
  and table layout kept apart),
  with slab and tensor Gauss routes for far targets and a build certificate.
* :mod:`volumential.tables.recipes` — near-field tables assembled as linear
  combinations of other tables: Laplace and biharmonic source derivatives,
  Biot-Savart, the Stokeslet, the Kelvin displacement, their first derivatives
  and stresses, and the constant kernel.
* :mod:`volumential.tables.windowed_rke` — fast separable windowed reduced
  kernel expansion (RKE) table assembly with unit-box caching, separable
  singular-channel quadrature, and certificates.  Its
  :func:`~volumential.tables.windowed_rke.assemble_unwindowed_parameterized_table`
  does the same from identity tables of pure powers of the distance, with
  settings from
  :func:`~volumential.tables.windowed_rke.choose_unwindowed_parameters`, and
  :func:`~volumential.tables.windowed_rke.assemble_unwindowed_per_target_table`
  extends it to larger parameters with settings per target.
* :mod:`volumential.tables.orbits` — enumeration of 2:1 balanced List 1
  interaction cases, vectorized arithmetic ORBIT canonicalization, and
  :class:`~volumential.tables.orbits.ReducedEntryMap`, which reads any full
  table entry as a stored position and a sign by the closed-form fold.
* :mod:`volumential.tables.orbit_kernels` — Loopty kernels that fold table
  entries onto their orbit representatives (with signs and compact ranks)
  and unfold reduced tables, a block of cases at a time.
* :mod:`volumential.tables.list1` — portable device-resident Loopty
  canonical-orbit List 1 evaluator (its blocks read from symmetry-reduced
  tables a window of rows at a time), scaling-policy dispatch, and fused
  point-quadrature correction.
* :mod:`volumential.tables.mixed` — distributional 2D mixed source/target
  derivative Laplace and screened table builders and validators.
* :mod:`volumential.tables.cache` — SQLite v5.0 WAL table cache (payloads
  above :data:`~volumential.tables.cache.PAYLOAD_CHUNK_BYTES` stored in
  chunks) and
  :class:`volumential.tables.cache.NearFieldInteractionTableManager`.

5. FMM driver, wranglers, and runtime evaluators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.fmm` — modular volume FMM driver and ``fpnd`` wrangler
  subpackage:

  * :mod:`volumential.fmm.driver` — top-level
    :func:`~volumential.fmm.driver.drive_volume_fmm` driver,
    :func:`~volumential.fmm.driver.make_volume_fmm_wrangler` factory, and
    :class:`~volumential.fmm.driver.ExpansionWranglerInterface` /
    :class:`~volumential.fmm.driver.WranglerProtocol` contracts.
  * :mod:`volumential.fmm.exp_m2l` — native Loopty 6-directional diagonal
    exponential M2L engine (unified onto the :mod:`~volumential.fmm.taylor_m2l`
    M2L core; :class:`~volumential.fmm.exp_m2l.ExpM2LFarFieldEngine`,
    :class:`~volumential.fmm.exp_m2l.ExpM2LPDEConformingEngine`,
    :class:`~volumential.fmm.exp_m2l.ExpM2LConfig`,
    :func:`~volumential.fmm.exp_m2l.make_exp_m2l_solver`) for 3D Laplace and
    Yukawa potentials with Cheng--Greengard--Rokhlin merge-and-shift and
    ``FP64`` / ``FP32`` / ``FP16-mixed`` precision tiers.
  * :mod:`volumential.fmm.unequal_lists`: List 3 and List 4 with one matrix per
    symmetry class (:class:`~volumential.fmm.unequal_lists.UnequalListPlan`, for
    compiled C and OpenCL), the values of the ``unequal_lists`` option, and the
    report on route and memory
    (:class:`~volumential.fmm.unequal_lists.UnequalListsReport`).
  * :mod:`volumential.fmm.unequal_waves`: List 3 and List 4 of 3D Laplace through
    plane waves (:class:`~volumential.fmm.unequal_waves.WavePlan`).
  * :mod:`volumential.fmm.sumpy` — :mod:`sumpy` far-field backend.
  * :mod:`volumential.fmm.fmmlib` — :mod:`pyfmmlib` CPU far-field backend
    with batched P2M and GEMM L2P stages.
  * :mod:`volumential.fmm.flatiron` — Flatiron ``fmm2dpy`` / ``fmm3dpy``
    volume-FMM bridge (:class:`~volumential.fmm.flatiron.FlatironFMMVolumeSolver`)
    using a single fused Loopty canonical-orbit List 1 correction pass, plus a
    standalone ``finufft`` periodic spectral convolution hook.
  * :mod:`volumential.fmm.point_potential`: 3D Laplace volume potential at
    arbitrary points
    (:func:`~volumential.fmm.point_potential.potential_at_points`).
  * :mod:`volumential.fmm.list4` — 1D separable sum-factorized List 4 source
    upsampling and precomputed geometry-group Loopty P2L evaluation.
  * :mod:`volumential.fmm.ooc_far_field` — 3-pass hierarchical Morton-subtree
    full out-of-core FMM engine
    (:class:`~volumential.fmm.ooc_far_field.HierarchicalOOCFMMEngine`,
    :func:`~volumential.fmm.ooc_far_field.plan_hierarchical_ooc_fmm`) and
    ``100B``--``1T`` DOF ``int64`` Morton / CSR index-width stack.
  * :mod:`volumential.fmm.taylor_m2l` — Wave-11 dimension-generic
    (1D/2D/3D) symbolic PDE-compressed Cartesian Taylor :math:`2d`-cone volume
    FMM engine (:math:`2^d`-orthant :math:`B_d` Walsh--Hadamard M2M/L2L,
    degree-block Cartesian axis swaps, flagship register-resident
    ``monomial_exp`` and universal ``svd`` M2L compressors):

    * :mod:`volumential.fmm.taylor_m2l.basis` — universal 1D/2D/3D
      PDE-compressed Cartesian Taylor basis, :math:`O(N^d)` derivative
      recurrences, :math:`B_d` orthant M2M/L2L, and axis swaps.
    * :mod:`volumential.fmm.taylor_m2l.legendre_basis` — orthonormal
      PDE-conforming tensor Legendre basis (including shifted-PDE envelopes),
      Spherical Bessel / 1D-FFT-Bessel plane-wave projection, :math:`L_z`
      azimuthal decoupling, and per-level adaptive order selection.
    * :mod:`volumential.fmm.taylor_m2l.rsr_m2m` — :math:`O(p^3)`
      Rotate--:math:`z`-Shift--Rotate ("point-and-shoot") M2M and L2L in the
      strictly :math:`SO(3)`-covariant :math:`(L^2, L_z)` basis for 3D
      isotropic PDEs.
    * :mod:`volumential.fmm.taylor_m2l.operators` — :math:`2d`-cone
      partitioning, separable ``monomial_exp`` and parity-blocked ``svd``
      operators, and FLOP-to-byte telemetry.
    * :mod:`volumential.fmm.taylor_m2l.kernels` — ``Real``-polymorphic Loopty
      kernels and checked CPU/GPU schedules.
    * :mod:`volumential.fmm.taylor_m2l.plans` — device operator uploads,
      CGR99 merge-shift plans, hierarchy plans, and 1D dyadic tree plans.
    * :mod:`volumential.fmm.taylor_m2l.engine` —
      :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LConfig`,
      :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`,
      :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LPDEConformingEngine`,
      and :func:`~volumential.fmm.taylor_m2l.engine.make_taylor_m2l_solver`.
  * :mod:`volumential.fmm.unified_boxcode` — Wave-13 unified 1D/2D/3D
    box-code engine for point clouds, layer potentials, and volume potentials
    via compact-support / Gaussian windowed-RKE proxy-volume List 1 and
    ``TaylorM2L``:

    * :mod:`volumential.fmm.unified_boxcode.windows` — compact radial
      mollifier (``pswf0``, Kaiser--Bessel) and Gaussian windowed-RKE kernel
      splitting, Horner short-range envelopes, and calibrated parameter
      selection.
    * :mod:`volumential.fmm.unified_boxcode.kernels` — ``Real``-polymorphic
      Loopty kernels and checked OpenCL and Native-C schedules.
    * :mod:`volumential.fmm.unified_boxcode.proxy_list1` — :math:`B_d`
      canonical parity-blocked and Orbit-SVD smooth List 1, sub-bucketed
      short-range micro-core P2P, direct :math:`3^d`-box P2P, and calibrated
      ``auto`` crossover selection.
    * :mod:`volumential.fmm.unified_boxcode.solver` —
      :class:`~volumential.fmm.unified_boxcode.solver.UnifiedBoxCodeConfig`,
      :class:`~volumential.fmm.unified_boxcode.solver.UnifiedBoxCodeResult`,
      :class:`~volumential.fmm.unified_boxcode.solver.UnifiedBoxCodeSolver`,
      and :func:`~volumential.fmm.unified_boxcode.solver.make_unified_boxcode_solver`.
    * :mod:`volumential.fmm.unified_boxcode.local_ball_layer` — 2D curve and
      3D surface local-ball singular quadrature (graded GL / Duffy / sinh-Duffy)
      coupled to unified ``cheb_direct`` and ``proxy_windowed`` List 1,
      sparse surface ``TaylorM2L`` far-field FMM, 3D Stokeslet, and an honest
      QBX-equivalent reference cost benchmark.
  * :mod:`volumential.fmm.list1_fold`: folded List 1 products, where mirrored
    neighbour boxes share one matrix product
    (:class:`~volumential.fmm.list1_fold.List1FoldPlan`, for compiled C and
    OpenCL), strict ``list1_fold`` validation
    (:func:`~volumential.fmm.list1_fold.validate_list1_fold`), and in-place
    parameter-reuse helpers
    (:meth:`~volumential.fmm.list1_fold.List1FoldPlan.combine_packed_tables`,
    ``GradedDenseFold.combine_packed_tables``, and
    ``modal_fold_list1_blocks_3d``).
  * :mod:`volumential.fmm.list1_factored_table`: factored :math:`O(q^4)` 3D
    List 1 tables
    (:class:`~volumential.fmm.list1_factored_table.List1FactoredTable`,
    :meth:`~volumential.fmm.list1_factored_table.List1FactoredTable.dense_block_to_modal`)
    combining muted-mode removal, PDE-conforming bases, and :math:`B_3` orbit
    sharing.
  * :mod:`volumential.fmm.fast_surface_bie`: Loopty-compiled 3D surface BIE
    operators and two-level spectral preconditioner
    (:class:`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator`,
    including
    :meth:`~volumential.fmm.fast_surface_bie.CompiledSurfaceBIEOperator.check_constant_dl_identity`
    for Laplace double-layer row-resolution checks).
  * :mod:`volumential.fmm.near_field_selection`: the near-field methods and what
    each supports (:data:`~volumential.fmm.near_field_selection.NEAR_FIELD_REGISTRY`),
    and the rule behind ``near_field="auto"``
    (:func:`~volumential.fmm.near_field_selection.select_near_field_method`).
  * :mod:`volumential.fmm.near_field_manager`: near-field tables built on first
    use, with their memory and build time
    (:class:`~volumential.fmm.near_field_manager.NearFieldManager`,
    :class:`~volumential.fmm.near_field_manager.NearFieldReport`).
  * :mod:`volumential.fmm.pde_conforming` — PDE-conforming target basis,
    parity-blocked modal P2M/L2P, and optional oblique muted-bubble /
    :math:`\ell_2` source compression for Sumpy and FMMLib wranglers:

    * :mod:`volumential.fmm.pde_conforming.config` —
      :class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`
      and kernel classification helpers.
    * :mod:`volumential.fmm.pde_conforming.basis` — Chebyshev modal bases,
      exact particular solvers, muted-bubble stripping, and octant folding.
    * :mod:`volumential.fmm.pde_conforming.kernels` — polymorphic Loopty
      CPU/GPU kernels and checked OpenCL / single-``cc`` ``StageBundle``
      schedules.
    * :mod:`volumential.fmm.pde_conforming.engine` — unified
      :class:`~volumential.fmm.pde_conforming.engine.BasePDEConformingEngine`,
      :class:`~volumential.fmm.pde_conforming.engine.PDEConformingBoxcodeEngine`,
      and :class:`~volumential.fmm.pde_conforming.engine.FMMLibPDEConformingEngine`.
  * :mod:`volumential.fmm.wideband_helmholtz_2d` — compiled Loopty
    ``StageBundle`` 2D wideband Helmholtz FMM
    (:class:`~volumential.fmm.wideband_helmholtz_2d.WidebandHelmholtz2DConfig`,
    :class:`~volumential.fmm.wideband_helmholtz_2d.WidebandHelmholtz2DFMM`,
    :class:`~volumential.fmm.wideband_helmholtz_2d.WidebandHelmholtz2DResult`,
    :func:`~volumential.fmm.wideband_helmholtz_2d.wideband_helmholtz_2d_fmm`,
    and :func:`~volumential.fmm.wideband_helmholtz_2d.direct_helmholtz_2d`)
    combining Graf Bessel/Hankel low-frequency expansions with Rokhlin
    diagonalized far-field signatures and Stockham FFT M2M/L2L.
  * :mod:`volumential.fmm.wideband_helmholtz_3d` — compiled Loopty
    ``StageBundle`` 3D wideband Helmholtz FMM
    (:class:`~volumential.fmm.wideband_helmholtz_3d.WidebandHelmholtz3DConfig`,
    :class:`~volumential.fmm.wideband_helmholtz_3d.WidebandHelmholtz3DFMM`,
    :class:`~volumential.fmm.wideband_helmholtz_3d.WidebandHelmholtz3DResult`,
    :func:`~volumential.fmm.wideband_helmholtz_3d.wideband_helmholtz_3d_fmm`,
    and :func:`~volumential.fmm.wideband_helmholtz_3d.direct_helmholtz_3d`)
    combining scaled spherical harmonics and streaming 6-cone Sommerfeld
    plane-wave M2L with Rokhlin spherical signatures and L1-resident Clenshaw
    :math:`T_L` M2L.

* :mod:`volumential.mesh.interpolation` — parallel Loopty interpolation
  between box-mesh quadrature nodes, arbitrary target points, and
  :mod:`meshmode` discretizations.

6. Dual-Space Multilevel Kernel-Splitting (DMK)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.dmk` — public DMK solver, kernel families, parameter
  selection, and volume-integral List 1 bridge:

  * :mod:`volumential.dmk.splitting` — multilevel splitting scales, plane-wave
    quadrature grids, and :func:`~volumential.dmk.splitting.select_dmk_parameters`.
  * :mod:`volumential.dmk.kernels` — exact kernel-splitting definitions for
    2D/3D Laplace, Yukawa, Stokes, Helmholtz, and 3D dyadic Maxwell.
  * :mod:`volumential.dmk.ops` — device-resident ``loopty`` CPU/GPU
    primitives (plane-wave colleague translation, directional sweeps, Box-DMK
    SOG and Laplacian tail) with checked Native-C and OpenCL schedules.
  * :mod:`volumential.dmk.solver` — :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
    operating directly on uniform and 2:1 graded adaptive :mod:`boxtree` trees.
  * :mod:`volumential.dmk.volume_list1` —
    :class:`~volumential.dmk.volume_list1.VolumeDMKList1Evaluator` and
    :func:`~volumential.dmk.volume_list1.make_volume_dmk_solver` bridging
    precomputed List 1 near-field tables into DMK volume potentials.
  * :mod:`volumential.dmk.pydmk_backend` — optional Flatiron ``dmk``
    (``pdmk`` / ``pdmk_tree_*``) particle and volume DMK backend with unit-box
    rescaling, persistent tree reuse, optional GPU path, and benchmark
    reference
    (:class:`~volumential.dmk.pydmk_backend.PyDMKParticleSolver`,
    :class:`~volumential.dmk.pydmk_backend.PersistentPDMKTree`,
    :class:`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`,
    :func:`~volumential.dmk.pydmk_backend.compare_with_pydmk`).
  * :mod:`volumential.dmk.flatiron_bdmk` — optional typed ``@loopty.foreign``
    FFI bridge to Flatiron ``BoxDMK`` (``libboxdmk``) for table-free 2D/3D
    volume potentials, gradients, Hessians, and off-grid targets
    (:class:`~volumential.dmk.flatiron_bdmk.FlatironBoxDMKSolver`,
    :func:`~volumential.dmk.flatiron_bdmk.make_flatiron_bdmk_solver`,
    :func:`~volumential.dmk.flatiron_bdmk.boxtree_to_bdmk_tree`,
    :func:`~volumential.dmk.flatiron_bdmk.load_boxdmk_library`).
  * :mod:`volumential.dmk.box_dmk` — table-free Box-DMK
    (:class:`~volumential.dmk.box_dmk.BoxDMKLocalEvaluator`,
    :func:`~volumential.dmk.box_dmk.make_box_dmk_solver`) combining exact 1D
    polynomial-to-proxy smooth projection, Sum-of-Gaussians 1D box-integral
    sweeps, and precomputed heat-semigroup asymptotic tail corrections for
    2D/3D Laplace and Yukawa.

7. Mixed-precision Krylov and integral-equation solvers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.solvers` — mixed-precision Flexible GMRES (FGMRES) and
  iterative refinement for second-kind volume integral equations:

  * :mod:`volumential.solvers.mixed_precision` —
    :func:`~volumential.solvers.mixed_precision.fgmres` (host and
    GPU-resident :class:`pyopencl.array.Array` Krylov bases with DGKS
    reorthogonalization),
    :func:`~volumential.solvers.mixed_precision.mixed_precision_fgmres`,
    :func:`~volumential.solvers.mixed_precision.mixed_precision_iterative_refinement`,
    :func:`~volumential.solvers.mixed_precision.solve_volume_ie_mixed_precision`,
    and :class:`~volumential.solvers.mixed_precision.MixedPrecisionSolveResult`.

8. Pytential interoperability
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.source` — first-class :mod:`pytential` volume-potential
  source (:class:`~volumential.source.VolumePotentialSource`, including
  :meth:`~volumential.source.VolumePotentialSource.from_box`,
  :meth:`~volumential.source.VolumePotentialSource.from_boxtree`,
  :meth:`~volumential.source.VolumePotentialSource.copy`, and
  :meth:`~volumential.source.VolumePotentialSource.interpolate`), array-context
  helper (:func:`~volumential.source.create_array_context`), optemplate
  preprocessor (:class:`~volumential.source.VolumePotentialPreprocessor`), and
  symbolic helper (:func:`~volumential.source.V`).

9. Layer-0 runtime utilities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``volumential._runtime`` — private Layer-0 runtime helpers including the
  declarative ``PrecisionBudget`` / ``BoxCodePrecisionModel`` precision policy
  (``volumential._runtime.precision``), OpenCL device/context/timing helpers
  (``volumential._runtime.device``), Loopty ``StageBundle`` and ``SolverCalls``
  native-C backend (``volumential._runtime.native_c_backend``), and Loopty
  tensor/particle primitives (``volumential._runtime.tensor_ops``).

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
