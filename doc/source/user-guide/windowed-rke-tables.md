(helmholtz-split)=
(windowed-rke-tables)=

# Windowed RKE tables for Helmholtz, Yukawa, and damped kernels

Parameterized near-field tables for 2D and 3D outgoing Helmholtz, Yukawa
(modified Helmholtz), and complex damped kernels are assembled by the table
manager when you ask it for them, or directly through
{func}`volumential.tables.windowed_rke.assemble_windowed_parameterized_table`
and {func}`volumential.tables.windowed_rke.assemble_windowed_damped_table`.

Unlike a direct Duffy quadrature build — which evaluates special functions
(Hankel / modified Bessel) at every singular quadrature node for every new
wavenumber — windowed RKE splits the kernel into:

1. a small, **parameter-independent** family of Gaussian-windowed singular
   channels $\psi_0, \dots, \psi_{p_\star - 1}$ computed once on the unit
   reference box $[0, 1]^d$ by batched 1D separable quadrature
   ({mod}`volumential.tables.windowed_rke`) and cached under `<cache_stem>.windowed/`;
2. a smooth, bounded remainder $R(r)$ integrated on the fly by tensor-product
   Gauss–Legendre quadrature (using a 1D Chebyshev radial evaluator in 3D, and
   selecting per-target Gauss orders via an optimized Bernstein-ellipse
   distance rule outside the Gaussian window $r^2 > 160\,t_w$ so wide windows
   keep full accuracy on far targets); and
3. a single certified linear recombination scaled to the physical box width
   $b = \text{root\_extent} \cdot 2^{-\text{source\_box\_level}}$.

Because the resulting `NearFieldInteractionTable` uses the exact same compact
orbit layout as a Duffy table, it works identically with both
`FPNDSumpyExpansionWrangler` and `FPNDFMMLibExpansionWrangler`.

## Quick usage

The table manager's automatic builder uses this assembly for Helmholtz and
Yukawa potentials up to order 8 and stores the result
({ref}`requests-auto-builds-by-windowed-rke`):

```python
table, _ = manager.get_table(
    3, "Yukawa", q_order=6, source_box_level=2, kernel_extra_kwargs={"lam": 5.0})
```

{class}`~volumential.source.VolumePotentialSource` assembles these tables
itself for Helmholtz and Yukawa kernels. It takes a complex wavenumber with a
positive imaginary part (`HelmholtzKernel(dim, allow_evanescent=True)`), and
raises `RKEWindowCoverageError` where the wavenumber or screening parameter
times the largest box width exceeds 16: refine the mesh there. Above order 8
it assembles the table with a `RuntimeWarning`, because there are no
reference values to compare it with.

To choose the split yourself, call the assembly functions:

```python
from volumential.tables.windowed_rke import (
    assemble_windowed_parameterized_table,
    assemble_windowed_damped_table,
)

# Real-parameter Helmholtz or Yukawa (2D or 3D, any q_order >= 1)
table, cert = assemble_windowed_parameterized_table(
    "helmholtz_cache.sqlite",
    dim=3,
    kernel_type="Helmholtz",   # or "Yukawa"
    q_order=4,
    parameter=6.0,             # wavenumber k (Helmholtz) or screening lambda (Yukawa)
    source_box_level=2,
    root_extent=1.0,
    window_theta=16.0,         # coverage limit |parameter| * box_extent <= window_theta
    p_star=6,
)
assert cert["channel_builder"] == "separable"
assert cert["truncation_tail_bound"] == 0.0

# Complex squared frequency zeta = lambda^2 (Yukawa) or -k^2 (Helmholtz)
damped_table, damped_cert = assemble_windowed_damped_table(
    "helmholtz_cache.sqlite",
    dim=2,
    q_order=4,
    zeta=(-9.0 + 4.0j),
    source_box_level=1,
    root_extent=1.0,
)
```

To keep a table assembled this way in the SQLite cache for later reload through
{class}`volumential.tables.cache.NearFieldInteractionTableManager`, register
it with `manager.register_external_table(...)`.

## Coverage, certificates, and refusals

Each call returns `(table, certificate)` where `certificate` records `theta`,
`window_theta`, `p_star`, `smooth_quad_order`, `condition_number`,
`per_channel_peak`, `remainder_peak`, `channel_builder` (`"separable"`), and
`channel_quadrature_orders` (`{"heat": heat_order}`).

Certified refusals raise exceptions rather than returning silent bad tables:

- {class}`~volumential.tables.windowed_rke.RKEWindowCoverageError` — raised when
  $|\zeta|^{1/2} b > \Theta$ (`window_theta`). Increase `window_theta` (or
  refine the tree level so $b$ is smaller).
- {class}`~volumential.tables.windowed_rke.RKEWindowConditioningError` — raised
  when the recombination condition number exceeds `max_condition`.

## Unit-box caching across tree levels

Channel families are always computed and stored on the unit reference box
$[0, 1]^d$ in `<cache_stem>.windowed/` (format v2). Every tree level
`source_box_level` and every `root_extent` reuses the exact same cached channel
family via exact $b^2$ scaling, avoiding per-level channel recomputation.

## Related

- {doc}`unwindowed-rke-tables` — the same assembly from pure powers of the
  distance, without a window, for moderate $|\text{parameter}|\, b$.
- {doc}`../design-notes/windowed-channels` — mathematical derivation of the
  windowed channels, Chebyshev radial evaluation, and accuracy checks.
- {doc}`../benchmarks/complete-2d-windowed` and
  {doc}`../benchmarks/complete-3d-windowed` — matched-accuracy timing and
  memory comparisons against direct Duffy builds.
- {doc}`table-build-routing` — how `ExternalAssembly` tables interact with
  cache verification and strict routing mode.
