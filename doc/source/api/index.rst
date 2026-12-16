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

* :mod:`volumential.mesh.meshgen` — uniform and graded box-mesh construction and
  tensor-product Gauss-Legendre volume quadrature nodes.
* :mod:`volumential.mesh.tree` — adaptive tree refinement,
  coarsening, and 2:1 level restriction.
* :mod:`volumential.mesh.lagrange` — 1D barycentric Lagrange weights and
  interpolation helpers.

3. Kernels, densities, and extensions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.kernels.free_space` — built-in 2D/3D free-space kernels
  (Laplace, Helmholtz, Yukawa, Kelvin, Stokes, Biot-Savart, Maxwell, radial basis,
  Constant, Cahn-Hilliard, and fractional Laplacian exterior weights).
* :mod:`volumential.kernels.symmetry` — kernel introspection, scaling policies,
  and drift checks.
* :mod:`volumential.kernels.gaussian` — smooth Gaussian test densities and exact
  reference potentials.
* :mod:`volumential.extensions.mixed_laplace` — mixed second-derivative Laplace
  and screened kernels and table assembly helpers.
* :mod:`volumential.extensions.function_extension` — layer-potential extension of
  curved domain densities onto a bounding box mesh.

4. Near-field tabulation, symmetry, and caching
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.tables.table` — target-grouped active-orthant
  Duffy radial-desingularization table builder, fractional cell-constant table
  builder, table marshalling, and per-queue device payload caching.
* :mod:`volumential.tables.duffy` — specialized 2D/ND CPU Duffy quadrature
  for algebraic singular kernels.
* :mod:`volumential.tables.windowed_rke` — fast separable windowed reduced
  kernel expansion (RKE) table assembly with unit-box caching, separable
  singular-channel quadrature, and certificates.
* :mod:`volumential.tables.orbits` — enumeration of 2:1 balanced List 1
  interaction cases and vectorized arithmetic ORBIT canonicalization.
* :mod:`volumential.tables.list1` — portable device-resident Loopty
  canonical-orbit List 1 evaluator, scaling-policy dispatch, and fused
  point-quadrature correction.
* :mod:`volumential.tables.cache` — SQLite v5.0 WAL table cache and
  :class:`volumential.tables.cache.NearFieldInteractionTableManager`.

5. FMM driver, wranglers, and runtime evaluators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* :mod:`volumential.volume_fmm` — top-level :func:`~volumential.volume_fmm.drive_volume_fmm`
  driver orchestrating near-field and far-field stages.
* :mod:`volumential.expansion_wrangler_interface` — abstract wrangler interface
  driven by the volume FMM.
* :mod:`volumential.wranglers` — modular ``fpnd`` wrangler implementation:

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
  * :mod:`volumential.wranglers.list4_geometry` and
    :mod:`volumential.wranglers.list4_upsampling` — 1D separable sum-factorized
    List 4 source upsampling on host and device.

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

7. Layer-0 runtime utilities
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``volumential._runtime`` — private Layer-0 OpenCL device/context/timing
  helpers (``volumential._runtime.device``) and Loopty tensor/particle
  primitives (``volumential._runtime.tensor_ops``).

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
