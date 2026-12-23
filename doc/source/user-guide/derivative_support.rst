Derivative Support
==================

Volumential uses derivative wrappers from :mod:`sumpy.kernel` in two places:
near-field table construction and end-to-end FMM evaluation. This page records
the supported combinations and the expected failure policy so derivative support
does not have to be inferred from individual tests.

Wrapper Types
-------------

.. list-table:: Derivative wrapper roles
   :header-rows: 1

   * - Wrapper
     - Role
     - Runtime data
     - Notes
   * - ``AxisTargetDerivative``
     - Cartesian derivative with respect to the target coordinate.
     - Axis index.
     - Used by table-manager named kernels such as ``Laplace-Dx`` and by FMM
       target-kernel wrappers.
   * - ``AxisSourceDerivative``
     - Cartesian derivative with respect to the source coordinate.
     - Axis index.
     - Supported by near-field tables (for Laplace and the biharmonic assembled from the target
       derivative's table, see :ref:`requests-auto-builds-by-recipe`; Duffy
       otherwise) and wranglers whose backend accepts source-derivative
       kernels.
   * - ``DirectionalSourceDerivative``
     - Source derivative projected onto a user-provided direction vector.
     - Direction argument name and runtime vector.
     - Symmetry-reduced near-field tables require a fixed
       ``symmetry_source_direction`` when canonicalizing entries.

Current Support Matrix
----------------------

.. list-table:: Derivative support by path
   :header-rows: 1

   * - Path
     - Kernels
     - Target derivative
     - Source derivative
     - Mixed source/target derivative
     - Validation status
   * - Near-field table generation
     - Laplace 2D/3D
     - Supported for axis derivatives.
     - Supported for axis derivatives and fixed directional source derivatives.
     - Mixed source/target Laplace derivatives require a regularized external
       table for their hypersingular self entries. Ordinary Duffy quadrature
       rejects these entries.
     - Regression tests cover orbit reconstruction, sign metadata, mixed
       full/reduced-table guards, and derivative payload reconstruction.
   * - Near-field table generation
     - Biharmonic 2D/3D
     - Supported for axis derivatives, one table per source box level. Second
       and third axis derivatives have tables of their own (``Biharmonic-Dxy``,
       ``Biharmonic-Dxxy`` and so on), which volume potentials use and other
       kernels' tables are assembled from.
     - Supported for axis derivatives and fixed directional source derivatives,
       one table per source box level.
     - Two or three axis derivatives, each in the target or the source, have
       tables; no end-to-end test covers a mixed one.
     - Regression and full-accuracy tests compare the target derivatives with
       high-precision references and with Duffy tables, and the source
       derivatives with those.
   * - Near-field table generation
     - Helmholtz/Yukawa (windowed RKE & Duffy)
     - Supported via Duffy tables and regularized mixed 2D screened tables
       (:mod:`volumential.extensions.mixed_laplace`).
     - Supported for axis and fixed directional source derivatives via Duffy
       tables; directional source paths require ``symmetry_source_direction``.
     - Supported in 2D via :func:`volumential.tables.mixed.build_mixed_screened_table`.
     - Regression and full-accuracy tests cover derivative orbit signs and
       mixed screened tables.
   * - Volume FMM wrangler
     - Laplace/Helmholtz/Yukawa free-space paths
     - Supported through target kernel wrappers where the backend accepts the
       derivative request.
     - Supported for axis and directional source derivative wrappers in
       :mod:`sumpy` and dipole wrappers in :mod:`pyfmmlib`.
     - In 2D the regularized mixed tables below cover overlapping Laplace,
       outgoing Helmholtz and Yukawa volume data. FMMLIB accepts Laplace
       and Helmholtz, and Sumpy accepts all three.
     - Regression and full-accuracy tests cover scalar, target-derivative,
       source-derivative, and mixed-derivative paths.
   * - Table-manager named-kernel API
     - Laplace, biharmonic and selected Yukawa aliases
     - Supported for documented named derivative aliases.
     - ``Laplace-SrcDx``, ``Laplace-SrcDy`` and ``Laplace-SrcDz``, and the same
       for ``Biharmonic``; pass other source-derivative wrappers as ``sumpy_knl``.
     - Prefer explicit :mod:`sumpy.kernel` wrappers for mixed derivatives.
     - Table-manager tests cover parameter validation, cache-key behavior, and
       unsupported alias errors.

Failure Policy
--------------

Unsupported derivative combinations should fail before expensive table/FMM work
starts. In particular:

- missing Helmholtz/Yukawa parameters must raise ``TypeError`` or ``KeyError``
  with the missing parameter name;
- incompatible reduced and full table combinations must raise ``RuntimeError``
  explicitly;
- nested mixed source/target derivative wrappers should be treated as
  unsupported unless the specific table/FMM path has an explicit regression
  test and scaling rule;
- directional source derivatives must provide the named runtime direction vector
  for FMM evaluation and a compatible ``symmetry_source_direction`` for
  symmetry-reduced table construction;
- public named-kernel aliases should not imply FMM support when the backend path
  does not accept the corresponding derivative wrapper.

Validation Commands
-------------------

Fast pull-request CI runs the derivative regression tests that are small enough
for routine execution. Higher-cost checks are marker-gated:

.. code-block:: bash

   pytest -m full_accuracy --full-accuracy test/test_duffy_full_accuracy.py test/test_volume_fmm.py

The scheduled/manual ``CI Full`` workflow runs these tests on the PoCL CPU of a
GitHub-hosted runner. Locally they run on the fp64 device ``PYOPENCL_CTX``
selects, CPU or GPU (see :doc:`../development/testing`); see
:doc:`supported-kernels` for the broader validation partitioning.

Named Cartesian targets
-----------------------

The table manager accepts the Cartesian target-gradient suffixes
``-Dx``, ``-Dy`` and ``-Dz`` for Laplace and Yukawa kernels. The
component axis must exist in the requested dimension. The fixed-coefficient
Cahn–Hilliard kernel and its Laplacian are two-dimensional and provide
``-Dx`` and ``-Dy``. These aliases select the near-field operator. Consult
the backend rows above when pairing the table with a far-field wrangler.

For fixed Cahn–Hilliard coefficients, the 2D Laplacian and its gradient
are also available with the locked Sumpy release. Tests compare the
pointwise expressions against modified Bessel functions and an off-box
OpenCL table entry against independent tensor quadrature. Existing local
2D screened derivative tables without the corrected derivative version
are recomputed on the next table-manager lookup.

Source-direction quadrature at List 4 transitions
-------------------------------------------------

A wrangler with per-source arguments, including a directional derivative,
uses the original source quadrature for List 4. On a graded tree the large
source leaf can be just half its own width from the target leaf. For example,
the following errors were measured for the two-dimensional Laplace kernel
differentiated in the constant source direction (1, 0).

The mesh and two-Gaussian density are those of
`the graded-tree test <https://github.com/xywei/volumential/blob/81cb870/test/test_volume_fmm.py>`_.
It has 535 leaves at levels 4 through 6. For each pair of leaves, divide
their maximum-coordinate gap by the source width. The first band contains
486 far pairs with a positive normalized gap below 1 (List 4); the second
contains 9,599 pairs with a gap from 1 inclusive to 2 exclusive. For each
target node, sum the signed quadrature errors from all pairs in its band,
then take the maximum absolute error over all target nodes.

.. list-table:: Maximum absolute source-quadrature error
   :header-rows: 1

   * - Nodes per axis
     - List 4, current rule
     - Other band, current rule
     - List 4, finer rule
   * - 4
     - 9.23e-4
     - 2.05e-5
     - 1.49e-5
   * - 6
     - 2.34e-5
     - 6.72e-8
     - 6.53e-8
   * - 8
     - 5.58e-7
     - 1.93e-10
     - 2.80e-10

The integrand is the tensor interpolant of the nodal density times
:math:`(x_1-y_1)/(2\\pi |x-y|^2)`, where :math:`y` is the source.
The reference integrates it on four subintervals per axis using
:math:`q+8` Gauss nodes on each subinterval. The finer-rule column samples
the same interpolant at :math:`\\lceil 1.5q\\rceil` nodes per axis on the
whole source box. At order 8, point quadrature on List 4 makes about
2,900 times the error of the other band. These figures isolate source
quadrature from FMM truncation and apply to a constant direction; a varying
direction also needs a rule for reconstructing its nodal components.

FMMLIB derivative outputs
-------------------------

With a Laplace or Helmholtz kernel, the FMMLIB wrangler returns the requested
scalar or target-gradient components in the order of the output kernels.
A single derivative returns one array. A directional source derivative
with a target gradient evaluates the dipole field gradient. A regression
checks 2D and 3D Laplace and Helmholtz far-field solves against independent
charge, dipole and dipole-gradient sums on separated source and target regions.
The Helmholtz cases use distinct source/target coordinates. The tests include
a noncanonical three-component output ordering. For
overlapping source and target support, the singular mixed-derivative
self interaction additionally requires an appropriate list-1 prescription.

.. list-table:: Backend and kernel boundaries
   :header-rows: 1

   * - Backend
     - Kernels
     - Source and target derivative contract
   * - FMMLIB
     - 2D/3D Laplace and Helmholtz
     - An outer axis target derivative selects a gradient component; an inner
       directional source derivative supplies the dipole. Use a unit
       direction for an axis source derivative.
   * - Sumpy
     - Laplace, Helmholtz, and Yukawa
     - Supports axis target, axis source, and directional source derivatives,
       plus 2D regularized mixed tables from :mod:`volumential.extensions.mixed_laplace`.
   * - Duffy tables
     - Laplace, Helmholtz and Yukawa
     - First source or target derivatives are locally integrable. A mixed
       derivative has a hypersingular self entry. Supply its finite-part
       convention through a registered external table.
   * - Duffy tables
     - Fixed-coefficient 2D Cahn–Hilliard
     - The named kernel, its Laplacian and their axis target gradients are
       available. FMMLIB has no Cahn–Hilliard far-field implementation.

Regularized mixed 2D Laplace volume table
-----------------------------------------

With :math:`G(d)=-\log|d|/(2\pi)`, source differentiation carries the
opposite sign to target differentiation. The distribution
:math:`\partial_{x_i}\partial_{y_j}G` has contact term
:math:`+\delta_{ij}\delta(x-y)/2`. For a source cardinal polynomial
:math:`L` on a square :math:`B`, integrate the source derivative by parts:

.. math::

   \int_B L\,\partial_{y_j}\partial_{x_i}G
   = \int_{\partial B} n_j L\,\partial_{x_i}G\,ds
      - \int_B (\partial_j L)\,\partial_{x_i}G\,dy.

Here :math:`n` is the outward unit normal. The right side includes the contact
term with the stated sign. No additional point mass is added. The first
term integrates the four edges to tolerance. The second uses a built
first target-derivative Duffy table and the exact nodal differentiation
matrix of the cardinal basis. In particular, at the center of a constant
square the diagonal components are each 1/2 and the mixed cross component
is zero. The sum of the two diagonal components is the identity on the
self cell and zero on all disjoint cells.

.. code-block:: python

   from sumpy.kernel import AxisTargetDerivative, LaplaceKernel
   from volumential.extensions.mixed_laplace import mixed_laplace_table

   dx = AxisTargetDerivative(0, LaplaceKernel(2))
   first, _ = manager.get_table(2, repr(dx), 3, sumpy_knl=dx, queue=queue)
   xy = mixed_laplace_table(first, source_axis=1)
   manager.register_external_table(2, repr(xy.integral_knl), 3, xy,
                                   sumpy_knl=xy.integral_knl)

Pass ``source_direction=(vx, vy)`` instead of ``source_axis`` for a fixed
direction. Use the same direction for every source in the FMM and record it
as ``symmetry_source_direction`` when registering/loading that table. The
2D mixed Laplace volume entries scale as the zeroth power of box width, so one
table per output component is reused across tree levels with unit scaling and
zero displacement (covered by ``test/test_mixed_laplace.py``).

Screened mixed tables
---------------------

For the 2D outgoing Helmholtz kernel and the decaying Yukawa kernel, build
one mixed table for each Cartesian target axis, physical source box width
and positive real wavenumber or screening parameter. A fixed source
direction may have any finite magnitude. The boundary integral uses the
physical first derivative of the corresponding Hankel or modified Bessel
function. Each screened table already contains its box-size dependence.
Pass unit scaling and zero displacement when applying it.

.. code-block:: python

   from sumpy.kernel import YukawaKernel
   from volumential.extensions.mixed_laplace import build_mixed_screened_table

   xy = build_mixed_screened_table(queue, YukawaKernel(2), 0, q=3,
                                   extent=0.125, parameter=1.3, source_axis=1)

With ``split=True`` the builder integrates the screened-minus-Laplace first
derivative in the volume and on the boundary, and adds the regularized
mixed Laplace table. The remainder contributes no point mass. For the
Sumpy wrangler, pass mixed Laplace tables keyed by the corresponding
screened outputs with Laplace-backed mixed base tables. The wrangler assembles the
order-one remainder at each active physical source level during setup and
reuses it across applications. The runtime direction must match the table
direction. Higher split orders and online pointwise subtraction of the
mixed Hessian are unsupported. FMMLIB accepts preassembled Helmholtz tables.
Yukawa requires Sumpy.

In ``test/test_mixed_screened.py``, the compact manufactured volume field
validates the ``fmmlib`` backend for Helmholtz with ``split=False``, and
validates both ``split=False`` and ``split=True`` with the ``sumpy`` backend
(for both Helmholtz and Yukawa). In the unsplit (``split=False``) case, both
backends use exactly the same preassembled screened near-field tables (for
``split=True``, Sumpy uses Laplace tables and assembles the screened correction
online). The Sumpy setup declares a
single source dipole shared by the two target gradient outputs. On the
36-target smoke mesh, both backends recovered the manufactured field with
relative L2 error 0.145.

The exact screened trace supplies a second independent check.
With ``I`` the same-cell nodal identity and ``V`` the scalar volume table,
the trace of the two mixed diagonal tables must be ``I + k² V`` for outgoing
Helmholtz and ``I - λ² V`` for Yukawa. A Laplace-split implementation adds
the contact exactly once; the mixed Hessian of the screened remainder has a
locally integrable logarithmic singularity. Tests integrate the scalar Green function independently for every box interaction
and compare the assembled operator on a compact smooth function u with its
negative mixed Hessian, using density given by its Helmholtz or Yukawa operator.

For the manufactured u(x,y) = p(x)p(y), with p(x) = (1−4x²)⁴ on the
unit square and zero extension, the FMMLIB solve at expansion order 14
gave the following errors against the analytic negative mixed Hessian.
Each cell used three Gauss nodes per axis.

.. list-table:: Overlapping-support manufactured volume field
   :header-rows: 1

   * - Targets
     - Relative L2
     - Maximum absolute
   * - 36
     - 1.450e-1
     - 3.013
   * - 144
     - 1.632e-2
     - 0.3383
   * - 576
     - 1.438e-3
     - 0.03163
