# Windowed singular channels and certified assembly

*Implemented in {mod}`volumential.tables.windowed_rke`, and covered by the
library tests of `test/test_windowed_rke.py`.*

## The problem

A fixed-parameter near-field table for Helmholtz or Yukawa depends on the wave
number. Sweeping a parameter — a wave-number ladder, a continuation in a
time-step-derived screening length — therefore costs one full Duffy table build
per parameter value, and each build is the expensive part of the whole
pipeline. Worse, those builds need special-function quadrature (Bessel and
Hankel evaluations at every Duffy node), which is exactly the part the batched
device kernel is worst at.

## Channel assembly

The reduced-kernel-expansion (RKE) idea is to assemble a fixed-parameter
near-field table as a linear combination of *parameter-independent* channel
tables plus a smooth remainder. Earlier prototypes expanded Helmholtz and
Yukawa in polynomial small-argument series ($r^{2n}\log r$, $r^{2n}$ in 2D;
$r^{n-1}$ in 3D), which grow polynomially and lose conditioning as
$\theta = |\text{parameter}| \cdot b$ increases.

{mod}`volumential.tables.windowed_rke` therefore uses **Gaussian-windowed
singular channels** directly: each channel captures the kernel's singular germ
near $r = 0$, decays rapidly beyond $r \sim b / \Theta$, and is computed once
on the unit reference box $[0, 1]^d$ by batched 1D separable quadrature
({mod}`volumential.tables.windowed_rke`) for any `q_order >= 1` and
`window_theta > 0`.

The assembler returns `(table, certificate)`, where the **certificate** records
the channel peaks, remainder peak, recombination condition number, and
quadrature orders. An assembly that cannot meet the coverage or conditioning
bounds does not return a refused certificate — it *raises*
`RKEWindowCoverageError` or `RKEWindowConditioningError`. A caller branches on
the exception, not on a status field.

The `ok` / `refused` / `failed` taxonomy that appears in measurement CSVs is a
*caller-level* classification layered on top of that: the caller invokes the
assembler, records `refused` when it raises one of the certified refusals
above, and `failed` when it raises anything else. A refusal is a measurement,
not an error, which is exactly why the row is kept rather than dropped.

## The windowed channels

The windowed assembler (`assemble_windowed_parameterized_table`) replaces the
growing channels by Gaussian-windowed ones:

- 2D: $\chi_m(r) = \tfrac12 (r^2/4)^m\, \Gamma(-m, x)$
- 3D: $\chi_m(r) = \tfrac{1}{2\sqrt{\pi}} (r^2/4)^{m-1/2}\,
  \Gamma(\tfrac12 - m, x)$

with $x = r^2/(4 t_w)$ and window scale $t_w = (b/\Theta)^2$ for source-box
extent $b$ and the single design declaration $\Theta$ (`window_theta`). Each
channel carries the kernel's full singular germ but dies off beyond
$r \sim b/\Theta$.

Two properties make this work:

1. **No overflow in the pairing.** Tables store the *normalized* channels
   $\psi_m = \chi_m / t_w^m$ and pair them with coefficients
   $(-\zeta t_w)^m / m!$. The coefficient magnitude is bounded by
   $|\zeta t_w|^m/m! = (\theta/\Theta)^{2m}/m!$ for every covered
   squared-frequency parameter $\zeta$ ($\zeta = \lambda^2$ for Yukawa,
   $\zeta = -k^2$ for Helmholtz, complex $\zeta$ for damped waves), so neither
   factor carries the opposing $t_w^m$ scaling that would overflow or underflow
   before their product did.
2. **No truncation error at all.** The online part is the smooth remainder
   $R = G - \sum_{m < p_\star} \bigl((-\zeta t_w)^m/m!\bigr)\psi_m$, evaluated
   pointwise from the kernel and the closed channel forms and integrated
   against the source modes by a tensor-product Gauss-Legendre rule. Because
   $R$ is defined as the *exact* difference, the certificate's
   `truncation_tail_bound` is structurally `0.0`, and the only error terms left
   are the two the scheme already owns: singular channel quadrature and smooth
   remainder quadrature.

It is also a smaller family. The windowed assembler builds exactly one channel
table per retained order, $\psi_0 \ldots \psi_{p_\star - 1}$, so `p_star`
tables in either dimension; the classical family needs $1 + n$ tables in 3D and
$2 + 2n$ in 2D for $n$ retained terms, because each 2D term contributes both an
$r^{2n}$ and an $r^{2n}\log r$ channel. The remainder is evaluated online
rather than tabulated, so it adds none.

The channel family depends on `(dim, q_order, window_theta, p_star, heat_order)`
only — never on the swept parameter or tree level — and is always computed and
cached on the unit reference box $[0, 1]^d$ under `<cache_stem>.windowed/`.
Physical entries at any `source_box_level` and `root_extent` scale exactly by
$b^2$. In 3D, the smooth remainder radial profile is evaluated through a 1D
Chebyshev Clenshaw surrogate combined with bidirectional upward/downward
exponential-integral recurrences, reducing 3D `q=4` assembly from hundreds of
seconds to a few seconds. Outside the Gaussian window ($r^2 > 160\,t_w$, where
every channel decays below $e^{-40}$), the remainder collapses to $G(r)$ and
per-target Gauss quadrature orders are selected by an optimized
Bernstein-ellipse distance rule, preserving wide-window accuracy without
over-sampling far targets while retaining the full `smooth_quad_order` inside
the window. The lower half plane is used for the branch of the
square root, so the assembler's selected root is the outgoing branch at every
sampled phase of a damped complex frequency, continuous with the $-ik$ endpoint.

## How an assembled table reaches the evaluator

An assembled table is not a DuffyRadial build, and it does not pretend to be
one. It is registered through the ordinary table manager
(`register_external_table`) with `build_method = ExternalAssembly`, reloaded
through the ordinary cache path, and applied by the identical evaluator that
serves a directly built table. That is deliberate: the comparison the
benchmarks make is between two *provisioning strategies* for the same
evaluator, not between two evaluators.

Because an external assembly never ran the Duffy builder, it is exempt from the
build-routing strictness of {doc}`../user-guide/table-build-routing`; its
provenance is carried instead by the build method, the provenance kind and the
payload checksum the load path verifies.

## Where to look

- Mechanism, separable channels, and certificates:
  {mod}`volumential.tables.windowed_rke`.
- Practical assembly workflow: {doc}`../user-guide/windowed-rke-tables`.
- The assembly without a window, whose remainder is an exact difference as well:
  {doc}`../user-guide/unwindowed-rke-tables`.
- What a measurement of the assembly costs has to record before it is worth
  quoting — certificate status, condition numbers and per-parameter
  assembly, registration and load seconds all sit on top of it:
  {doc}`../benchmarks/index`.

## Inspecting individual entries

`volumential.tables.windowed_rke.separable_windowed_channel_entries` computes all
source cardinal modes and all requested normalized channels for one target.
Use it to cross-check Duffy entries in two or three dimensions. For instance:

```python
from volumential.tables.windowed_rke import separable_windowed_channel_entries

values, nodes = separable_windowed_channel_entries(
    (0.5, 0.5), dim=2, q_order=3, source_box_extent=1.0,
    window_theta=16, p_star=6,
)
```

`values[m, i, j]` integrates the cardinal mode indexed by `(i, j)` against
`chi_m / t_w**m`, including the volume measure. The same integral over an
axis-aligned part of the source box accepts `source_bounds` in physical
coordinates. The interpolation nodes still span the original box, so disjoint
subbox integrals can be summed directly. The public routine is an entry-level
experiment for narrow windows and orders through six.

The substitution `u = t_w s²` reduces each channel to an integral over
`0 <= s <= 1`. Its spatial Gaussian separates by coordinate. Each coordinate
integral uses the error function and an integration-by-parts recurrence for
polynomial moments. The Gauss rule in `s` splits at scales obtained from the
target's distances to each integration face. The returned node count and
`quadrature_order` support checking convergence at a particular target.

For a small cost comparison, compute the six normalized channels and every
order-three source mode for one target in a box of side two, with window
parameter 16. Time three calls to each evaluator after constructing the
Duffy context, discarding the first and averaging the other two. The Duffy
rule uses regular order 24 and radial order 61. Times below are single-thread
CPU wall seconds for this particular Python implementation.

| Dimension | Distance to nearest face | Heat nodes | Separable seconds | Duffy seconds | Max change on doubling heat order |
|---|---:|---:|---:|---:|---:|
| 2 | 1 | 16 | .00170 | .0384 | 7.7e-17 |
| 2 | .2254 | 48 | .00170 | .0399 | 1.5e-15 |
| 3 | 1 | 16 | .00214 | 12.56 | 1.5e-16 |
| 3 | .2254 | 48 | .00216 | 11.83 | 4.5e-15 |

The two targets are the center and the Gauss node nearest a corner. These
timings include mode and channel evaluation. They exclude table generation,
certification, cache I/O and List-1 application. At the near-corner 2D node
the lower-order Duffy result differed by up to 1.95e-7, so that timing run
alone cannot establish high-accuracy agreement at the corner.

### Covering a complete 2:1 interaction list

A touching target box can be twice the source width. Its farthest face is
two source widths from the source boundary, so the per-coordinate target
range is $[-2h,3h]$ for a source interval $[0,h]$. Restricting targets to
$[-h,2h]$ would omit 20 of the 112 symmetry-reduced target groups in 2D at
order four and 43 of the 266 groups in 3D at order three.

For a unit source box, window parameter 16 and six normalized channels,
group the library's canonical entry IDs by case and target, evaluate once
per group and retain the requested source modes. The table below reports
wall seconds on a single CPU thread with no device kernel. Each row starts
from a fresh process after imports. Preparation includes canonicalization
and grouping. Peak RSS is the process high-water mark including imports.
The retained arrays use binary64.

| Dimension and order | Canonical entries per channel | Array bytes | Prepare (s) | Evaluate (s) | Peak RSS (MiB) | Maximum change on doubling heat order |
|---|---:|---:|---:|---:|---:|---:|
| 2D, 4 | 1084 | 52032 | .131 | .236 | 130 | 1.4e-16 |
| 3D, 3 | 2510 | 120480 | .191 | .566 | 130 | 1.2e-15 |

These timings cover the normalized windowed prefix only. The existing
production path also builds the smooth remainder, recombines channels,
certifies the result and registers the table.

For every 2D canonical entry in all six channels, the independent Duffy
build at regular/radial orders 80/181 took 12.6 seconds and differed by up
to 2.2e-10. At 160/251 it took 27.8 seconds and differed by at most
4.6e-16. The 3D complete-family error column measures internal convergence.
The separate regression tests compare representative 3D entries with Duffy
and smooth coarser-box integrals with tensor Gauss quadrature.

### Assembling a complete table

Both complete windowed assemblers (`assemble_windowed_parameterized_table` and
`assemble_windowed_damped_table`) use the fast separable channel builder across
all `q_order >= 1` and `window_theta > 0` and return `(table, certificate)`:

```python
from volumential.tables.windowed_rke import assemble_windowed_parameterized_table

table, certificate = assemble_windowed_parameterized_table(
    "nearfield.sqlite", 2, "Helmholtz", 4, 8.0,
    root_extent=1.0, window_theta=16, p_star=6,
)
assert certificate["channel_builder"] == "separable"
assert certificate["channel_quadrature_orders"] == {"heat": 16}
assert certificate["truncation_tail_bound"] == 0.0
```

The separable family evaluates `heat_order` nodes per graded panel (default 16),
calculates all `p_star` channels jointly on the unit box $[0, 1]^d$, and caches
them in `<cache_stem>.windowed/` (format v2). Real-parameter and damped
assemblies reuse the same unit-box family across all tree levels and covered
parameters; pass `force_channel_recompute=True` to rebuild the cached family.

The measured configurations and accuracy limits are in
{doc}`../benchmarks/complete-2d-windowed` for order-four 2D tables and
{doc}`../benchmarks/complete-3d-windowed` for order-three 3D tables.
