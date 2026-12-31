# Helmholtz and Yukawa tables without a window

{func}`~volumential.tables.windowed_rke.assemble_unwindowed_parameterized_table`
assembles the near-field table of a 2D or 3D Helmholtz or Yukawa kernel from a few
stored tables of pure powers of the distance. It is the sibling of the assembly in
{doc}`windowed-rke-tables`, with the same table layout, box scaling and way into the
table manager.

## When to use it

What matters is $\theta = |\text{parameter}| \cdot b$, with $b$ the box width.

| | without a window | windowed |
|---|---|---|
| $\theta \le 4$ | up to 6 stored terms and a low Gauss order | works too, with a higher order |
| $4 < \theta \le 8$ | to `1e-10`, with an order of up to 80 | order 28, faster in 3D |
| $8 < \theta \le 16$ | to `1e-8` | use this one below `1e-8` |

At a tolerance of `1e-10`, orders 3 and 4 and on one thread, an assembly took 0.02 to
0.15 s in 3D at $\theta \le 4$ (the windowed one at its default order: 0.6 to 1.5 s),
and 3 to 9 s at $\theta = 8$ (0.7 to 1.6 s).

The table manager's automatic builder uses the windowed assembly, and takes real and
complex wavenumbers. Call the function below yourself to use this one.

## Usage

```python
from volumential.tables.windowed_rke import assemble_unwindowed_parameterized_table

table, cert = assemble_unwindowed_parameterized_table(
    "tables.sqlite",
    dim=3,
    kernel_type="Yukawa",      # or "Helmholtz"
    q_order=4,
    parameter=8.0,             # screening lambda (Yukawa) or wavenumber k (Helmholtz)
    source_box_level=2,
    root_extent=1.0,           # theta = 8 / 4 = 2
    tolerance=1e-10,           # relative to the largest entry of the table
)
print(cert["p_star"], cert["smooth_quad_order"], cert["error_estimate"])
```

To keep the table in the SQLite cache, pass it to
{meth}`~volumential.tables.cache.NearFieldInteractionTableManager.register_external_table`,
as for a windowed one.

## Choosing the settings

An assembly has two settings, the number of stored terms `p_star` and the Gauss order
`smooth_quad_order` of the remainder. Give neither and they come from
{func}`~volumential.tables.windowed_rke.choose_unwindowed_parameters`, which you can
also ask without assembling anything:

```python
from volumential.tables.windowed_rke import choose_unwindowed_parameters

choice = choose_unwindowed_parameters(
    dim=3, kernel_type="Yukawa", q_order=4, theta=2.0, tolerance=1e-8)
print(choice.p_star, choice.smooth_quad_order, choice.a_priori_estimate)
```

It returns the lowest Gauss order, and for that order the fewest terms, whose estimated
error times a safety factor of 2
(`UNWINDOWED_SAFETY_FACTOR`) is at most the
tolerance. With $S$ the largest entry of the table, $c_m$ the coefficients of the split
below, $M_m$ the largest entry of the stored table $m$ and
$\kappa = \sum_{m < p_\star} |c_m| M_m / S$, the estimate
({func}`~volumential.tables.windowed_rke.unwindowed_a_priori_estimate`) is

$$
2 \cdot 10^{-13} + 5 \cdot 10^{-16} \min(\max(q, 4), 6)\, (1 + \kappa)
+ \frac{|c_{p_\star}|}{S}\, e^{g_{p_\star}}
(n - s_0 - s_1 q - s_2 p_\star)^{-2 p_\star - 2} .
$$

The parts are the error of the stored tables, the rounding in a sum that cancels, and
the Gauss error of the first power left in the remainder. $S$ and $M_m$ have closed
forms, and $g$ and $s$ are fitted per dimension.

**This is an estimate, not a proved bound**, and neither is the estimate times 2. The
factor is a measured one. Against windowed tables at order 48, at every order of the
range below and $\theta \le 10$, errors were at most 1.85 times the estimate in 74,449
settings with an estimate up to `5e-5`, 1 to 6 terms and Gauss orders up to 112 in 2D and
56 in 3D. The factor and the rounding part were set with a part of these in view. At
4,313 settings that the rule returns, each at the tightest tolerance for it, errors were
at most 1.56 times the estimate, and in 1,704 assembled tables at values of $\theta$ and
tolerances drawn at random at most 1.61 times.

The rule answers for orders 2 to 8 in 2D and 2 to 6 in 3D, $\theta \le 10$, and
tolerances from `1e-12`, within the limits on $\theta$ stated below. At `1e-10` these
become slightly lower for 2D Yukawa tables of orders 2 and 4 to 7 (7.7 to 8) and 3D ones
of order 6 (7.9). Anything else raises an error that names the limit: a
{exc}`ValueError` for a value that is no finite positive number,
{exc}`NotImplementedError` for another kernel, and
{class}`~volumential.tables.windowed_rke.RKEParameterRangeError` outside the range.

The assembly does not take the choice on trust. It compares the entries of the targets
in and next to the source box with those of a higher order. If they disagree, or the
rule has no answer, it searches for the order: it starts from 5, 4 or 3 terms, by
$\theta$, and raises the order until those entries settle. `setting_source` in the
certificate says which way it went (`"rule"`, `"search"` or `"caller"`).

If you give `p_star` or `smooth_quad_order` and the estimate is above the tolerance, or
the order is too low for an estimate, a {exc}`UserWarning` says so before anything is
assembled and names settings that should do. The estimate leans to the high side, so the
checks below may still accept the table.

## The split

With $\zeta = \theta^2$ for Yukawa and $\zeta = -\theta^2$ for Helmholtz, on the unit
box,

$$
G = \frac{1}{4\pi} \sum_{m < p_\star} \frac{\zeta^m}{(2m)!}\, r^{2m-1} + R
\quad\text{(3D)}, \qquad
G = -\frac{1}{2\pi} \sum_{m < p_\star} \frac{\zeta^m}{4^m (m!)^2}\, r^{2m} \log r + R
\quad\text{(2D)}.
$$

- The coefficients carry all of the parameter. The tables of the powers do not
  depend on it, so they are built once ({doc}`identity-tables`) and cached under
  `<cache_path>.powers/`, one file per term.
- $R$ is the exact difference, so the sum has no truncation error at any $p_\star$.
  It is smoother the more terms are taken out, and a tensor Gauss rule integrates it.
  Its polynomial part, the even powers of $r$, needs no stored table.
- Close to the target $R$ is summed as a series, and in 3D the rest uses `expm1`, so
  that nothing large is subtracted there.
- A table on a box of width $b$ is $b^2$ times the one of the unit box at the same
  $\theta$. In 2D, a term alone gains $\log b$ times the table of $r^{2m}$ when the
  box changes; {func}`~volumential.tables.windowed_rke.get_power_term_table` gives the
  scaled terms. In the split above that part belongs to $R$.

## Certificate and refusals

The terms grow with $\theta$ and with the distance and cancel in the sum. That, not the
expansion, limits the accuracy: the rounding error is about `1e-15` times the
certificate's `condition_number`, the sum of the peaks of all parts over the largest
entry of the table. More terms make the remainder smoother and the cancellation worse.

The certificate has the peaks (`per_channel_peak`, `remainder_peak`), the
`cancellation_factor` of the terms, and the `quadrature_estimate` and
`rounding_estimate` whose sum is `error_estimate`. These come from the assembled
entries. The estimate made beforehand is `a_priori_estimate`, with its factor in
`a_priori_safety_factor`; both are `None` outside the range of the rule.

With a `p_star` of your own other than the one the search uses for this $\theta$ both
parts of `error_estimate` are doubled and the entries must settle twice in a row; with a
given `smooth_quad_order` the `quadrature_estimate` is twice the largest change of an
entry at a higher order, whose cost adds to that of the assembly. A choice of your own
can therefore be refused at a tolerance that the automatic one reaches.

The assembly returns a table only if `error_estimate` is at most `tolerance`. This is
an estimate, not a bound. In 1107 tables compared with references, in 2D at orders 1 to
12 and in 3D at orders 1 to 5, all with settings from the search or the caller, the
errors were up to 1.8 times the estimate and at most 0.6 times the tolerance. In the
1,702 tables made with settings from the rule, at orders 2 to 8 in 2D and 2 to 6 in 3D,
they were up to 2.5 times `error_estimate` and at most 0.68 times the tolerance.

To keep the figures with a table in the SQLite cache, pass
{func}`~volumential.tables.windowed_rke.unwindowed_table_provenance` of the certificate
as `provenance` when you register it. A table loaded later has them as attributes, for
example `table.provenance_a_priori_estimate`:

```python
from volumential.tables.windowed_rke import unwindowed_table_provenance

kernel = YukawaKernel(3)  # from sumpy.kernel
manager.register_external_table(
    3, repr(kernel), 4, table, source_box_level=2, sumpy_knl=kernel, lam=8.0,
    provenance=unwindowed_table_provenance(cert))
```

It raises otherwise:

- {class}`~volumential.tables.windowed_rke.RKEParameterRangeError` where $\theta$ is
  above the limit for the tolerance
  ({func}`~volumential.tables.windowed_rke.unwindowed_theta_limit`):

  | `tolerance` | largest $\theta$, 2D and 3D |
  |---:|---:|
  | `1e-12` | 2 |
  | `1e-10` | 8 |
  | `1e-8` | 16 |

- {class}`~volumential.tables.windowed_rke.RKEWindowConditioningError` where the
  terms cancel too much, most often with a large `p_star`;
- {class}`~volumential.tables.windowed_rke.RKEQuadratureError` where the remainder
  does not settle, or an error above the tolerance is expected at the requested
  `smooth_quad_order`.

The limits were measured at orders 3 and 4, in 2D also 8, and checked at some others. In
2D the Yukawa table of order 2 is refused at $\theta = 8$ and `1e-10`, because its
condition number is larger.

A refusal means a smaller box, a looser tolerance or the windowed assembly.

## Related

- {doc}`identity-tables` — the builder of the stored terms.
- {doc}`windowed-rke-tables` — the assembly with a window, for larger $\theta$ and
  complex wavenumbers.
