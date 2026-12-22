# SPDX-License-Identifier: MIT
"""Generate ``windowed_references.csv``: entries of Helmholtz and Yukawa tables.

An entry is ``int_B l_mode(y) G(x - y) dy`` over the unit box ``B`` with ``G``
the Yukawa potential (``lam``) or the outgoing Helmholtz potential (``k``,
real or with a positive imaginary part).  With ``z = lam^2`` or ``z = -k^2``,

    G(d) = int_C exp(-z t) (4 pi t)^(-dim/2) exp(-|d|^2 / (4 t)) dt,

so an entry is a line integral over ``C`` of a product of one-dimensional
integrals of polynomials against a Gaussian, which a moment recurrence with
``erf`` gives in closed form.  ``C`` runs from 0 along the positive axis, turns
into a direction in which ``exp(-z t)`` decays, and goes to infinity; for a
real screening parameter it stays on the axis.  No kernel is evaluated and no
window or remainder is used, so the values share no step with
``volumential.tables.windowed_rke``.

Everything is computed with mpmath at 50 digits, twice, with different panels
and Gauss orders; ``error_estimate`` is the difference.  Separated entries are
also compared with a tensor Gauss rule over the kernel.

Usage: ``python generate_windowed_references.py [n_processes]``, with
volumential importable (it supplies the table geometry).
"""

import csv
import datetime
import hashlib
import itertools
import multiprocessing
import pathlib
import platform
import sys

import mpmath as mp
import numpy as np


mp.mp.dps = 50

ORDERS = (3, 8)
#: ``(family, real part, imaginary part)``; the largest modulus is 16.
PARAMETERS = (
    ("Yukawa", "1", "0"),
    ("Yukawa", "8", "0"),
    ("Yukawa", "16", "0"),
    ("Helmholtz", "1", "0"),
    ("Helmholtz", "8", "0"),
    ("Helmholtz", "16", "0"),
    ("Helmholtz", "1", "7"),
    ("Helmholtz", "14", "7.5"),
)
#: One target of each of these cases: the source box, touching boxes of the
#: same size, smaller and larger ones, and a separated one.
CASES = {
    2: ((0, 0), (0, 0), (4, 0), (4, 4), (3, 1), (-3, 3), (6, 2), (-6, -6)),
    3: (
        (0, 0, 0),
        (0, 0, 0),
        (4, 0, 0),
        (4, 4, 4),
        (3, 1, -1),
        (-3, 3, 3),
        (6, 2, -2),
        (-6, -6, 6),
    ),
}
RESOLUTIONS = ((24, mp.mpf(4)), (30, mp.mpf(3)))  # Gauss points, phase per panel
SEED = 20261222


def gauss_rule(n):
    """Gauss-Legendre nodes and weights on [-1, 1] at the working precision."""
    nodes, weights = [], []
    for guess in np.polynomial.legendre.leggauss(n)[0]:
        x = mp.mpf(float(guess))
        for _ in range(8):
            p0, p1 = mp.mpf(1), x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            slope = n * (x * p1 - p0) / (x * x - 1)
            x -= p1 / slope
        nodes.append(x)
        weights.append(2 / ((1 - x * x) * slope**2))
    return nodes, weights


def shifted_cardinals(q, x):
    """Coefficients ``c[i][j]`` of ``l_i(x + s) = sum_j c[i][j] s^j``.

    The nodes are the *q* Gauss nodes of [0, 1].
    """
    nodes = [(1 + z) / 2 for z in gauss_rule(q)[0]]
    out = []
    for i, xi in enumerate(nodes):
        coeffs = [mp.mpf(1)]
        for m, xm in enumerate(nodes):
            if m != i:
                # times (s + x - xm) / (xi - xm)
                up = [mp.mpf(0), *coeffs]
                same = [(x - xm) * c for c in coeffs] + [mp.mpf(0)]
                coeffs = [(a + b) / (xi - xm) for a, b in zip(up, same, strict=True)]
        out.append(coeffs)
    return out


def gaussian_moments(q, x, t):
    """``int_0^1 s^j exp(-s^2 / (4 t)) / sqrt(4 pi t) dy``, ``s = y - x``."""
    v = mp.sqrt(t)
    a, b = -x, 1 - x
    ea, eb = mp.exp(-a * a / (4 * t)), mp.exp(-b * b / (4 * t))
    out = [(mp.erf(b / (2 * v)) - mp.erf(a / (2 * v))) / 2]
    root = mp.sqrt(4 * mp.pi * t)
    for j in range(1, q):
        value = 2 * t * (a ** (j - 1) * ea - b ** (j - 1) * eb) / root
        if j > 1:
            value += 2 * (j - 1) * t * out[j - 2]
        out.append(value)
    return out


def contour(z, reach, phase_step):
    """Panels of the contour, for ``-z = k^2`` with ``0 <= arg k^2 <= pi``.

    *reach* is the largest ``|x - y|^2 / 4``.  Off the positive axis a panel
    is short enough that neither ``z t`` nor ``reach / t`` changes by more than
    about *phase_step*.
    """
    modulus = abs(z)
    alpha = mp.arg(-z)
    last = 3 * (mp.pi - alpha) / 4  # the direction to infinity
    first = min(last, mp.pi / 2)
    radius = min(8 / modulus, mp.mpf(1) / 4)
    panels = []

    # the positive axis, panels halving in sqrt(t) towards 0
    s = mp.sqrt(radius)
    cuts = [s / 2**i for i in range(9)]
    if phase_step < 4:
        cuts = sorted({*cuts, *[3 * c / 4 for c in cuts]}, reverse=True)
    cuts.append(mp.mpf(0))
    panels += [("sqrt", lo, hi) for hi, lo in itertools.pairwise(cuts)]

    # the arc into the first direction
    if first > 0:
        n = (
            int(mp.ceil(first * (modulus * radius + reach / radius) / phase_step))
            + 2
        )
        panels += [
            ("arc", radius, first * i / n, first * (i + 1) / n) for i in range(n)
        ]

    # outwards to |t| = 1, then in the last direction until exp(-z t) is 1e-45
    direction = mp.expj(first)
    here = radius
    while here < 1:
        step = min(phase_step / (modulus + reach / here**2), here, 1 - here)
        panels.append(("line", direction * here, direction * (here + step)))
        here += step
    start = direction * here
    direction = mp.expj(last)
    rate = mp.re(z * direction)
    length, here = mp.mpf(104) / rate, mp.mpf(0)
    while here < length:
        step = min(phase_step / (modulus + reach / (1 + here**2)), 1 + here)
        panels.append(
            ("line", start + direction * here, start + direction * (here + step))
        )
        here += step
    return panels


def contour_nodes(z, reach, resolution):
    """Nodes and weights of the contour integral, ``exp(-z t)`` included."""
    n, phase_step = resolution
    xs, ws = gauss_rule(n)
    out = []
    for panel in contour(z, reach, phase_step):
        for x, w in zip(xs, ws, strict=True):
            if panel[0] == "sqrt":
                _, lo, hi = panel
                s = (lo + hi) / 2 + (hi - lo) / 2 * x
                t, dt = s * s, w * (hi - lo) / 2 * 2 * s
            elif panel[0] == "arc":
                _, r, lo, hi = panel
                t = r * mp.expj((lo + hi) / 2 + (hi - lo) / 2 * x)
                dt = w * (hi - lo) / 2 * mp.j * t
            else:
                _, lo, hi = panel
                t = (lo + hi) / 2 + (hi - lo) / 2 * x
                dt = w * (hi - lo) / 2
            out.append((t, dt * mp.exp(-z * t)))
    return out


def entries(job):
    """The values of several modes at one target for one parameter, and their errors.

    Also the largest difference from :func:`tensor_gauss` at a separated target.
    """
    dim, q, target, modes, parameter = job
    family, re, im = parameter
    p = mp.mpc(re, im)
    z = p * p if family == "Yukawa" else -p * p
    if mp.im(z) == 0:
        z = mp.re(z)
    x = [mp.mpf(c) for c in target]
    cardinals = [shifted_cardinals(q, c) for c in x]
    reach = sum(max(abs(c), abs(1 - c)) ** 2 for c in x) / 4
    values = []
    for resolution in RESOLUTIONS:
        sums = [mp.mpc(0)] * len(modes)
        for t, w in contour_nodes(z, reach, resolution):
            factors = []
            for axis in range(dim):
                moments = gaussian_moments(q, x[axis], t)
                factors.append([mp.fdot(c, moments) for c in cardinals[axis]])
            for n, mode in enumerate(modes):
                term = w
                for axis in range(dim):
                    term *= factors[axis][mode[axis]]
                sums[n] += term
        values.append(sums)
    out = [(complex(b), float(abs(b - a))) for a, b in zip(*values, strict=True)]
    if not is_separated(target):
        return out, 0.0
    direct = tensor_gauss(job)
    return out, float(
        max(abs(a - b) for a, b in zip(direct, values[1], strict=True))
    )


def tensor_gauss(job, n=30):
    """The values of the modes of *job* by a tensor Gauss rule over the kernel.

    For a separated target only; at 30 digits.
    """
    dim, q, target, modes, (family, re, im) = job
    with mp.workdps(30):
        p = mp.mpc(re, im)
        rate = p if family == "Yukawa" else -mp.j * p
        y, w = ([v / 2 for v in vs] for vs in gauss_rule(n))
        y = [v + mp.mpf(1) / 2 for v in y]
        cardinals = [
            [wn * mp.polyval(c[::-1], yn) for yn, wn in zip(y, w, strict=True)]
            for c in shifted_cardinals(q, mp.mpf(0))
        ]
        x = [mp.mpf(c) for c in target]
        sums = [mp.mpc(0)] * len(modes)
        for index in itertools.product(range(n), repeat=dim):
            r = mp.sqrt(mp.fsum((x[a] - y[i]) ** 2 for a, i in enumerate(index)))
            kernel = (
                mp.besselk(0, rate * r) / (2 * mp.pi)
                if dim == 2
                else mp.exp(-rate * r) / (4 * mp.pi * r)
            )
            for m, mode in enumerate(modes):
                sums[m] += kernel * mp.fprod(
                    cardinals[mode[a]][i] for a, i in enumerate(index)
                )
        return sums


def is_separated(target):
    """Whether *target* is at least 0.7 away from the source box."""
    return max(abs(c - 0.5) for c in target) - 0.5 > 0.7


def main():
    """Write the CSV beside this script."""
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    rng = np.random.default_rng(SEED)
    jobs, labels = [], []
    for dim in (2, 3):
        for q in ORDERS:
            table = NearFieldInteractionTable(
                quad_order=q,
                dim=dim,
                sumpy_kernel=LaplaceKernel(dim),
                derive_kernel_func=False,
                source_box_extent=1.0,
                progress_bar=False,
            )
            axes = np.asarray(table._get_all_mode_axes())
            n_q = table.n_q_points
            for vec in CASES[dim]:
                case = table.case_indices[table.case_encode(list(vec))]
                target_index = int(rng.integers(n_q))
                target = [
                    float(c) for c in table.find_target_point(target_index, case)
                ]
                modes = sorted(
                    {int(m) for m in rng.integers(n_q, size=3)} | {target_index}
                )
                for parameter in PARAMETERS:
                    jobs.append(
                        (
                            dim,
                            q,
                            target,
                            [tuple(int(a) for a in axes[m]) for m in modes],
                            parameter,
                        )
                    )
                    labels.append((case, vec, target_index, modes))
    n_processes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with multiprocessing.Pool(n_processes) as pool:
        results = pool.map(entries, jobs, chunksize=1)

    rows, worst, worst_gauss = [], 0.0, 0.0
    for job, (case, vec, target_index, modes), (values, gauss_error) in zip(
        jobs, labels, results, strict=True
    ):
        dim, q, _, _, parameter = job
        n_q = q**dim
        scale = max(abs(v) for v, _ in values)
        worst_gauss = max(worst_gauss, gauss_error / scale)
        for m, (value, error) in zip(modes, values, strict=True):
            worst = max(worst, error / scale)
            rows.append(
                [
                    dim,
                    q,
                    parameter[0],
                    parameter[1],
                    parameter[2],
                    case,
                    " ".join(map(str, vec)),
                    target_index,
                    m,
                    case * n_q**2 + m * n_q + target_index,
                    repr(value.real),
                    repr(value.imag),
                    f"{error:.1e}",
                ]
            )
    print(
        f"worst difference {worst:.2e}, against tensor Gauss {worst_gauss:.2e} "
        "of the target's largest entry"
    )
    if worst > 1e-17 or worst_gauss > 1e-17:
        raise SystemExit("references not accepted")

    here = pathlib.Path(__file__)
    sha = hashlib.sha256(here.read_bytes()).hexdigest()
    with here.with_name("windowed_references.csv").open("w", newline="") as out:
        out.write(
            "# Entries of 2D and 3D Yukawa and Helmholtz near-field tables,\n"
            "# unit source box: int_B l_mode(y) G(x - y) dy, in binary64.\n"
            "# param_re, param_im: lam or k. Contour integral of products of 1D\n"
            "# Gaussian moments, mpmath, 50 digits; see the generator.\n"
            "# error_estimate: difference of two resolutions; worst\n"
            f"# {worst:.2e} of the target's largest entry; separated entries\n"
            f"# agree with tensor Gauss quadrature to {worst_gauss:.1e} of it.\n"
            f"# generator sha256 {sha}\n"
            f"# numpy {np.__version__}, mpmath {mp.__version__}, "
            f"python {platform.python_version()}\n"
            f"# generated {datetime.date.today()}, seed {SEED}\n"
        )
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "dim",
                "q_order",
                "family",
                "param_re",
                "param_im",
                "case_index",
                "case_vec",
                "target_index",
                "mode_index",
                "entry_id",
                "value_re",
                "value_im",
                "error_estimate",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
