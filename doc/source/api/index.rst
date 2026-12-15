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

* :mod:`volumential` — top-level re-exports and process-wide caching/optimization
  switches.
* :mod:`volumential.version` — semantic version tuple and kernel-cache revision
  tag.

2. Mesh, adaptive tree, and geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.meshgen` — uniform and graded box-mesh construction and
  tensor-product Gauss-Legendre volume quadrature nodes.
* :mod:`volumential.tree_interactive_build` — adaptive tree refinement,
  coarsening, and 2:1 level restriction.
* :mod:`volumential.geometry` — bounding boxes, quadrature-node geometry
  objects, and :mod:`boxtree` traversals passed to wranglers.
* :mod:`volumential.lagrange` — 1D barycentric Lagrange weights and
  interpolation helpers.

3. Kernels, densities, and extensions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.free_space_kernels` — built-in 2D/3D free-space kernels
  (Laplace, Helmholtz, Yukawa, and derivatives) with symmetry metadata.
* :mod:`volumential.mixed_laplace` — mixed second-derivative Laplace kernels
  and table-scaling helpers.
* :mod:`volumential.fractional` — fractional Laplacian kernels, near-field
  helpers, and exterior correction terms.
* :mod:`volumential.function_extension` — layer-potential extension of curved
  domain densities onto a bounding box mesh.
* :mod:`volumential.gaussian` — smooth Gaussian test densities and exact
  reference potentials.
* :mod:`volumential.symbolic` — symbolic expressions and kernel/density
  evaluators.

4. Near-field tabulation, symmetry, and caching
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.nearfield_potential_table` — target-grouped active-orthant
  Duffy radial-desingularization table builder in 2D and 3D.
* :mod:`volumential.singular_integral_2d` — specialized 2D CPU Duffy quadrature
  for algebraic singular kernels.
* :mod:`volumential.rke_table_assembly` — fast separable windowed reduced
  kernel expansion (RKE) table assembly with unit-box caching and certificates.
* :mod:`volumential.windowed_entry` — windowed singular-channel quadrature and
  Chebyshev/Olver radial evaluators used by RKE table assembly.
* :mod:`volumential.list1_symmetry` — hyperoctahedral symmetry group discovery
  and signed kernel parity detection.
* :mod:`volumential.orbit_arithmetic` — vectorized group-action orbit
  canonicalization and compact symmetry-code arithmetic.
* :mod:`volumential.list1_gallery` — enumeration of 2:1 balanced List 1
  interaction cases.
* :mod:`volumential.table_manager` — SQLite v5.0 WAL table cache and
  :class:`volumential.table_manager.NearFieldInteractionTableManager`.

5. FMM driver, wranglers, and runtime evaluators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.volume_fmm` — top-level :func:`~volumential.volume_fmm.drive_volume_fmm`
  driver orchestrating near-field and far-field stages.
* :mod:`volumential.expansion_wrangler_interface` — abstract wrangler interface
  driven by the volume FMM.
* :mod:`volumential.wranglers` — modular ``fpnd`` wrangler implementation
  (re-exported unchanged by :mod:`volumential.expansion_wrangler_fpnd`):

  * :mod:`volumential.wranglers.sumpy_backend` — :mod:`sumpy` far-field
    backend.
  * :mod:`volumential.wranglers.pde_conforming` — PDE-conforming target basis,
    parity-blocked modal P2M/L2P, and optional oblique muted-bubble /
    :math:`\ell_2` source compression for 2D/3D Laplace, Helmholtz, Yukawa,
    Biharmonic, Stokeslet, Stresslet, Elasticity (Navier--Cauchy), and
    Brinkmanlet Sumpy wranglers (including axis target/source derivatives and
    multi-source-kernel P2M).
  * :mod:`volumential.wranglers.fmmlib_backend`,
    :mod:`volumential.wranglers.fmmlib_batched`, and
    :mod:`volumential.wranglers.fmmlib_pde_conforming` — :mod:`pyfmmlib` CPU
    far-field backend with batched stage execution and PDE-conforming leaf
    acceleration.
  * :mod:`volumential.wranglers.flatiron_fmm` — Flatiron ``fmm2dpy`` /
    ``fmm3dpy`` volume-FMM bridge (:class:`~volumential.wranglers.flatiron_fmm.FlatironFMMVolumeSolver`)
    using a single fused Loopy canonical-orbit List 1 correction pass, plus a
    standalone ``finufft`` periodic spectral convolution hook.
  * :mod:`volumential.wranglers.list1_gemm` — portable device-resident Loopy
    canonical-orbit List 1 evaluator with CPU and GPU transforms (default when
    ``list1_backend="auto"``).
  * :mod:`volumential.wranglers.list1_dispatch` and
    :mod:`volumential.wranglers.list1_evaluators` — List 1 backend selection
    and OpenCL CSR dispatch.
  * :mod:`volumential.wranglers.list4_geometry` and
    :mod:`volumential.wranglers.list4_upsampling` — 1D separable sum-factorized
    List 4 source upsampling on host and device.
  * :mod:`volumential.wranglers.arithmetic_orbits`,
    :mod:`volumential.wranglers.kernel_symmetry`,
    :mod:`volumential.wranglers.nearfield_cache`, and
    :mod:`volumential.wranglers.table_data` — runtime table loading, symmetry
    metadata, and per-queue caching.
  * :mod:`volumential.wranglers.barycentric`,
    :mod:`volumential.wranglers.box_layout`,
    :mod:`volumential.wranglers.device_arrays`, and
    :mod:`volumential.wranglers.timing` — barycentric helpers, box-node layout,
    OpenCL buffer helpers, and stage timing.

* :mod:`volumential.list1` — OpenCL CSR List 1 interaction kernels.
* :mod:`volumential.interpolation` — parallel :math:`O(N \log N)` interpolation
  between box-mesh quadrature nodes and :mod:`meshmode` discretizations.

6. Dual-Space Multilevel Kernel-Splitting (DMK)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.dmk` — public DMK solver, kernel families, parameter
  selection, and volume-integral List 1 bridge:

  * :mod:`volumential.dmk.splitting` — multilevel splitting scales, plane-wave
    quadrature grids, and :func:`~volumential.dmk.splitting.select_dmk_parameters`.
  * :mod:`volumential.dmk.kernels` — exact kernel-splitting definitions for
    2D/3D Laplace, Yukawa, Stokes, Helmholtz, and 3D dyadic Maxwell.
  * :mod:`volumential.dmk.loopy_kernels` — device-resident transformed
    :mod:`loopy` primitives (tensor contractions, plane-wave colleague
    translation, box/leaf gather-scatter) with CPU and GPU transforms.
  * :mod:`volumential.dmk.solver` — :class:`~volumential.dmk.solver.DMKBoxTreeSolver`
    operating directly on uniform and 2:1 graded adaptive :mod:`boxtree` trees.
  * :mod:`volumential.dmk.volume_list1` —
    :class:`~volumential.dmk.volume_list1.VolumeDMKList1Evaluator` and
    :func:`~volumential.dmk.volume_list1.make_volume_dmk_solver` bridging
    precomputed List 1 near-field tables into DMK volume potentials.
  * :mod:`volumential.dmk.pydmk_backend` — optional Flatiron ``pydmk``
    particle/volume DMK backend and benchmark reference
    (:class:`~volumential.dmk.pydmk_backend.PyDMKParticleSolver`,
    :class:`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`,
    :func:`~volumential.dmk.pydmk_backend.compare_with_pydmk`).
  * :mod:`volumential.dmk.box_dmk` — table-free Box-DMK
    (:class:`~volumential.dmk.box_dmk.BoxDMKLocalEvaluator`,
    :func:`~volumential.dmk.box_dmk.make_box_dmk_solver`) combining exact 1D
    polynomial-to-proxy smooth projection, Sum-of-Gaussians 1D box-integral
    sweeps, and precomputed heat-semigroup asymptotic tail corrections for
    2D/3D Laplace and Yukawa.

7. Support utilities
^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.tools` — host utilities and re-exports.
* :mod:`volumential.kernel_cache` — :mod:`loopy` kernel disk/memory cache.
* :mod:`volumential.expression_eval` — scalar-field expression evaluator.

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
