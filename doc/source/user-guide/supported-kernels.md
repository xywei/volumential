# Supported kernels and validation matrix

This page consolidates the supported free-space kernels, near-field table
builders, far-field wranglers, and CI validation tiers so capability boundaries
are visible in one place. For programmatic inspection of Volumential's Uniform
Capability Surface across `dim in {1, 2, 3}`, query
{mod}`volumential.kernels.registry`
({data}`~volumential.kernels.registry.CANONICAL_KERNELS`,
{func}`~volumential.kernels.registry.resolve_kernel`,
{func}`~volumential.kernels.registry.capability_matrix`, and
{exc}`~volumential.kernels.registry.UnsupportedCapabilityError`).

## Kernel capability matrix

| Kernel family | Dimensions | Outputs | Near-field table builder | Volume-FMM wrangler(s) | Separate DMK solver ({mod}`volumential.dmk`) | Automated tests |
| --- | --- | --- | --- | --- | --- | --- |
| **Laplace** | 2D, 3D (1D Duffy) | Potential, target/source grad, regularized mixed 2D | Target-grouped Duffy (`SQLite v5.0`); {mod}`volumential.extensions.mixed_laplace`; 2D and 3D potential and target gradient also by identity recurrences ({mod}`volumential.tables.identity`; the 3D gradient up to order 14), and source derivatives by recipe from the target gradient ({mod}`volumential.tables.recipes`), which the table manager uses by default | `sumpy`, `pyfmmlib`, `flatiron` | 2D/3D potential (`dmk`, `box_dmk`, `flatiron_pdmk`); potential + grad (`flatiron_bdmk`) | `test_volume_fmm.py`, `test_fmm_invariants.py`, `test_component_validation_matrix.py`, `test_mixed_laplace.py`, `test_identity_tables.py`, `test_identity_tables_2d.py`, `test_identity_tables_gradient3d.py`, `test_table_recipes.py`, `test_dmk_*.py`, `test_box_dmk.py`, `test_pydmk_backend.py`, `test_flatiron_bdmk.py` |
| **Helmholtz** (real & complex $k$) | 2D, 3D | Potential, target/source grad, regularized mixed 2D | Potential up to order 8 from windowed channels ({mod}`volumential.tables.windowed_rke`), which the table manager uses by default ({ref}`requests-auto-builds-by-windowed-rke`); Duffy | `sumpy`, `pyfmmlib`, `flatiron` | 2D/3D potential only, positive real $k > 0$ (particle + List 1 volume `dmk`) | `test_volume_fmm.py`, `test_fmm_invariants.py`, `test_windowed_rke.py`, `test_windowed_table_routing.py`, `test_mixed_screened.py`, `test_dmk_*.py` |
| **Yukawa** (Modified Helmholtz, $\lambda > 0$) | 2D, 3D | Potential, target/source grad, regularized mixed 2D | As for Helmholtz | `sumpy` | 2D/3D potential (`dmk`, `box_dmk`, `flatiron_pdmk`); potential + grad (`flatiron_bdmk`) | `test_volume_fmm.py`, `test_windowed_rke.py`, `test_windowed_table_routing.py`, `test_mixed_screened.py`, `test_component_validation_matrix.py`, `test_dmk_*.py`, `test_box_dmk.py`, `test_pydmk_backend.py`, `test_flatiron_bdmk.py` |
| **Biharmonic** | 2D, 3D | Scalar potential, first to third derivatives | Duffy; 2D and 3D potential and target derivatives by identity recurrences ({mod}`volumential.tables.identity`), source derivatives from those ({ref}`requests-auto-builds-by-recipe`), one table per source box level | `sumpy`, `flatiron` (2D) | — | `test_free_space_components.py`, `test_component_validation_matrix.py`, `test_pde_conforming_extra_pdes.py`, `test_api_ergonomics.py`, `test_identity_tables_biharmonic.py`, `test_identity_tables_biharmonic_gradients.py`, `test_identity_tables_biharmonic_second_derivatives.py`, `test_identity_tables_biharmonic_third_derivatives.py`, `test_table_recipes.py`, `test_stress_tables.py` |
| **Stokes & Kelvin** | 2D, 3D | Velocity/displacement and their first derivatives, pressure, stress components | By recipe from the biharmonic's second and third derivatives and the Laplace tables ({mod}`volumential.tables.recipes`, {ref}`requests-auto-builds-by-recipe`), which the table manager uses by default: velocity and displacement up to order 24, derivatives and stresses up to order 24 in 2D and 14 in 3D (24 for the components without a Laplace term) | `sumpy`, low-level `FlatironFMMVolumeSolver` (2D/3D Stokes via string selector) | 2D/3D Stokeslet velocity (particle) | `test_stokeslet_kelvin_tables.py`, `test_stress_tables.py`, `test_flatiron_fmm.py`, `test_free_space_components.py`, `test_component_validation_matrix.py`, `test_pde_conforming_extra_pdes.py`, `test_dmk_*.py`, `test_api_ergonomics.py` |
| **Biot–Savart & Maxwell** | 3D | Signed vector components, complex potential & curl | Biot–Savart by recipe from the 3D Laplace gradient up to order 14 ({mod}`volumential.tables.recipes`); the diagonal Maxwell vector potential as Helmholtz; Duffy | `sumpy` | 3D electric dyadic, positive real $k > 0$ (particle) | `test_free_space_components.py`, `test_component_validation_matrix.py`, `test_table_recipes.py`, `test_dmk_*.py` |
| **Cahn–Hilliard** | 2D | Potential, Laplacian, target gradients | Duffy / adaptive | `sumpy` | — | `test_component_validation_matrix.py`, `test_named_target_derivatives.py` |
| **RBFs & Gaussian mixtures** | 2D, 3D | Gaussian, MQ, IMQ, TPS, signed mixtures | Duffy | `sumpy` | — | `test_free_space_components.py`, `test_component_validation_matrix.py` |
| **Fractional Laplacian & Riesz** $(-\Delta)^{\pm s}$ | 1D, 2D, 3D | Cell-constant collocation + exterior normalizer ($+s$); high-order Riesz potential ($-s$) | {mod}`volumential.tables.table`, Duffy ($-s$) | `sumpy` | — | `test_fractional_laplacian.py`, `test_fractional_cell_constant.py`, `test_fractional_exterior.py`, `test_component_validation_matrix.py` |

Note on the Flatiron FMM backend: the low-level
{class}`~volumential.fmm.flatiron.FlatironFMMVolumeSolver` supports 2D and 3D
Stokes via its string kernel selector, whereas the high-level symbolic
{class}`~volumential.source.VolumePotentialSource` with `backend="flatiron"`
accepts Laplace and Helmholtz `sumpy` kernels (for Stokes or Yukawa potentials
through `VolumePotentialSource`, use `backend="sumpy"` or `"auto"`, or a DMK
backend for Yukawa).

See {doc}`derivative_support` for source/target/mixed derivative wrapper rules,
{doc}`windowed-rke-tables` for parameterized Helmholtz/Yukawa assembly,
{doc}`dmk-solver` for the Dual-Space Multilevel Kernel-Splitting (DMK) solver,
and {doc}`free-space-components` for Cartesian component definitions.

## Test tiers and CI partitioning

| Tier | Command | Where it runs | What it enforces |
| --- | --- | --- | --- |
| **Default PR suite** | `pytest` | Pull-request CI and `main` pushes | Schema & cache contracts, symmetry & orbit invariants, $O(h^q)$ convergence, graded-tree reciprocity/linearity, Sumpy==FMMLib equivalence, List 1 canonical-orbit CPU/GPU parity, PDE-conforming acceleration (3D node accuracy against plain tables at $q = 3$, 4 and 6; plain tables by default at $q = 3$ in 3D), DMK & Box-DMK accuracy, `VolumePotentialSource` interop, 31-case component validation matrix (`test_component_validation_matrix.py`, 0 skips allowed), and smoke examples. |
| **Full-accuracy suite** | `pytest -m full_accuracy --full-accuracy` | Scheduled/manual `CI Full` on PoCL CPU; locally on any fp64 device | High-order 2D/3D Duffy accuracy, identity-built 3D Laplace and 2D/3D biharmonic tables at orders 8 to 16, 3D Laplace gradient tables at orders 5 to 14 and biharmonic first and second derivatives at orders 8 to 16 (whole tables to order 16 in 2D and 12 in 3D, rows only at order 16 in 3D) against stored high-precision references, Stokeslet and Kelvin displacement tables at orders 12 and 16 in 2D and 8 in 3D against stored high-precision references, Helmholtz and Yukawa tables at order 8 against stored high-precision references, 3D Laplace/Helmholtz/Yukawa manufactured convergence, 3D PDE-conforming node accuracy against plain tables (Laplace at $q = 8$ and 10, Helmholtz at $q = 8$), and PDE residual checks (fails if any marked test is skipped). |
| **Long-run suite** | `pytest --longrun` | Developer / dedicated compute runs | Large quadrature and high-order table generation tests beyond PR budgets. |
| **Measured evidence** | External benchmark drivers pinned to a commit | Dedicated hosts (never PR CI) | Timing, memory, and parameter sweeps following {doc}`../benchmarks/index`. |

The Linux CI jobs publish per-suite pass/fail/skip counts plus raw JUnit XML
and `validation-cases.csv` artifacts. Every pull request requires every case in
`test/test_component_validation_matrix.py` to pass without skips.

When adding a new kernel or derivative mode, update this matrix in the same
pull request that adds tests.
