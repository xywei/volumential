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
| $\theta \le 4$ | 4 or 5 stored terms and a low Gauss order | works too, with a higher order |
| $4 < \theta \le 8$ | to `1e-10`, with an order of about 50 to 60 | order 28, faster in 3D |
| $8 < \theta \le 16$ | to `1e-8` | use this one below `1e-8` |

At a tolerance of `1e-10`, orders 3 and 4 and on one thread, an assembly took 0.06 to
0.8 s in 3D at $\theta \le 4$ (the windowed one at its default order: 0.7 to 2.4 s),
and 6 to 16 s at $\theta = 8$ (0.7 to 2.1 s).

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
`rounding_estimate` whose sum is `error_estimate`. The Gauss order is chosen by
raising it until the entries of the targets in and next to the source box settle.

The estimates were set for the automatic choices. With a `p_star` other than the
automatic one both are doubled and the entries must settle twice in a row; with a
given `smooth_quad_order` the `quadrature_estimate` is twice the largest change of an
entry at a higher order, whose cost adds to that of the assembly. A choice of your own
can therefore be refused at a tolerance that the automatic one reaches.

The assembly returns a table only if `error_estimate` is at most `tolerance`. This is
an estimate, not a bound. In 936 tables compared with references, in 2D at orders 1 to
12 and in 3D at orders 1 to 5 and about a third of them with a given `p_star` or order,
the errors were up to 1.8 times the estimate and at most 0.6 times the tolerance.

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
