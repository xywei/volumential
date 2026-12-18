# SPDX-License-Identifier: MIT
"""Generate high-precision reference entries of 2D biharmonic near-field tables.

Writes ``identity_biharmonic2d_references.csv`` next to this file: selected
entries ``(1/(8 pi)) int_B l_mode(y) |x - y|^2 log |x - y| dy`` of
:class:`~volumential.tables.table.NearFieldInteractionTable` for the unit
source box ``B = [0, 1]^2`` at several orders (the kernel of
``BiharmonicKernel(2)``, ``r^2 log r / (8 pi)``).  Volumential is used only for
the table geometry (nodes, case vectors, target points); the integrals are
computed here by methods that share nothing with the identity builder:

* targets inside ``B`` or on its boundary: the decomposition of ``B`` into
  four triangles with the target as apex, ``y = x + t (s - x)`` for ``s`` on an
  edge at distance ``h`` from the target, ``dy = t h ds dt``.  The kernel
  becomes ``t^2 |s - x|^2 (log t + log |s - x|)``; the ``t`` integral of the
  polynomial times ``log t`` is exact through the shifted Legendre moments
  ``int_0^1 P_n(2 t - 1) log t dt`` (``-1`` for ``n = 0``, ``(-1)^(n+1) /
  (n (n + 1))`` otherwise), the rest is a polynomial in ``t``, integrated
  exactly by Gauss.  The edge integral uses composite Gauss on panels graded
  geometrically toward the foot of the target on the edge;
* targets outside ``B``: composite tensor Gauss on the leaves of a quadtree of
  ``B`` refined until every leaf is at least ``c`` of its widths from the
  target.

Arithmetic is NumPy's 80-bit extended precision (64-bit significand), with
Gauss nodes refined by Newton's method in that precision and Lagrange
cardinals evaluated by their product formula at Volumential's double nodes.
Each entry is computed at two resolutions; the generator refuses to write
unless they agree within ``--acceptance`` of the order's scale (the largest
reference magnitude at that order), and stores the difference as the entry's
error estimate.

Besides table entries (``case_index >= 0``) the file holds, at two orders,
targets on the edges and corners of ``B`` (``case_index = -1``,
``orbit_class = surface``), which are not table entries.

Not collected by pytest.  Run::

    python test/reference_data/generate_identity_biharmonic2d_references.py
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import pathlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise

import numpy as np


LD = np.longdouble
ORDERS = (3, 5, 8, 12, 16)
SURFACE_ORDERS = (3, 8)
SEED = 20261219
CLASSES = (
    "self",
    "same-edge", "same-corner",
    "finer-1", "finer-2",
    "coarser-1", "coarser-2",
)
SURFACE_TARGETS = (
    (0.0, 0.0), (1.0, 1.0), (1.0, 0.0),
    (0.3, 0.0), (1.0, 0.7), (0.5, 1.0), (0.0, 0.85),
)
EIGHT_PI = 8 * LD("3.14159265358979323846264338327950288")


# {{{ extended-precision quadrature and cardinals


def gauss_ld(m: int) -> tuple[np.ndarray, np.ndarray]:
    """``m``-point Gauss-Legendre rule on ``[-1, 1]`` in extended precision."""
    x = np.polynomial.legendre.leggauss(m)[0].astype(LD)
    for _ in range(4):
        p0, p1 = np.ones_like(x), x.copy()
        for k in range(2, m + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = m * (x * p1 - p0) / (x * x - 1)
        x = x - p1 / dp
    p0, p1 = np.ones_like(x), x.copy()
    for k in range(2, m + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    dp = m * (x * p1 - p0) / (x * x - 1)
    w = 2 / ((1 - x * x) * dp * dp)
    return x, w


class Cardinals:
    """Lagrange cardinals of the (double) table nodes, in extended precision."""

    def __init__(self, nodes: np.ndarray):
        self.x = np.asarray(nodes, dtype=np.float64).astype(LD)
        q = self.x.size
        self.denominator = np.array(
            [np.prod([self.x[j] - self.x[i] for i in range(q) if i != j])
             for j in range(q)], dtype=LD)

    def __call__(self, j: int, y: np.ndarray) -> np.ndarray:
        """``l_j(y)`` by the product formula."""
        out = np.ones_like(y, dtype=LD)
        for i in range(self.x.size):
            if i != j:
                out = out * (y - self.x[i])
        return out / self.denominator[j]


def graded_panels(length: float, start: float) -> list[tuple]:
    """Panels ``[0, s], [s, 2s], [2s, 4s], ...`` covering ``[0, length]``."""
    if length <= 0:
        return []
    pts = [LD(0)]
    nxt = LD(start)
    while nxt < LD(length):
        pts.append(nxt)
        nxt = 2 * nxt
    pts.append(LD(length))
    return list(pairwise(pts))


def composite_rule(panels: list[tuple], p: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss nodes and weights on the given panels."""
    if not panels:
        return np.zeros(0, dtype=LD), np.zeros(0, dtype=LD)
    xg, wg = gauss_ld(p)
    nodes, weights = [], []
    for a, b in panels:
        half = (b - a) / 2
        nodes.append(a + half * (xg + 1))
        weights.append(half * wg)
    return np.concatenate(nodes), np.concatenate(weights)


def log_weighted_rule(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gauss nodes ``t`` on ``[0, 1]``, weights ``w`` and log weights ``v``.

    ``sum_j v_j f(t_j) = int_0^1 f(t) log t dt`` exactly for polynomials of
    degree below ``n``: ``v_j = w_j sum_m (2m + 1) P~_m(t_j) mu_m`` with the
    shifted Legendre log moments ``mu_m``, exact because the Gauss rule
    integrates ``f P~_m`` exactly.
    """
    xg, wg = gauss_ld(n)
    t = (xg + 1) / 2
    w = wg / 2
    mu = np.empty(n, dtype=LD)
    mu[0] = -1
    for m in range(1, n):
        mu[m] = LD((-1) ** (m + 1)) / (m * (m + 1))
    p_prev, p_cur = np.ones_like(t), xg.copy()  # P~_m(t) = P_m(2 t - 1)
    v = w * mu[0]
    if n > 1:
        v = v + w * 3 * p_cur * mu[1]
    for m in range(1, n - 1):
        p_prev, p_cur = p_cur, ((2 * m + 1) * xg * p_cur - m * p_prev) / (m + 1)
        v = v + w * (2 * m + 3) * p_cur * mu[m + 1]
    return t, w, v


# }}}


# {{{ the two integration methods


def interior_entries(x, modes, card, q, p, start_factor):
    """Triangle decomposition from a target *x* in ``B`` or on its boundary."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    # t^3 times a polynomial of degree 2 (q - 1): exact with and without log t
    nt = 2 * q + 3
    t, wt, vt = log_weighted_rule(nt)
    out = np.zeros(len(modes), dtype=LD)
    for k in range(2):
        a = 1 - k
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            if h == 0:
                continue
            foot = x[a]
            lo = graded_panels(float(foot), float(h) * start_factor)
            hi = graded_panels(float(1 - foot), float(h) * start_factor)
            n_lo, w_lo = composite_rule(lo, p)
            n_hi, w_hi = composite_rule(hi, p)
            s_a = np.concatenate([foot - n_lo, foot + n_hi])  # edge coordinate
            ws = np.concatenate([w_lo, w_hi])
            off_k = side - x[k]
            off_a = s_a - x[a]
            dist2 = off_k * off_k + off_a * off_a
            log_dist = np.log(dist2) / 2
            yk = x[k] + t * off_k  # (nt,)
            ya = x[a] + t[None, :] * off_a[:, None]  # (Ns, nt)
            t3 = t**3
            for im, (m0, m1) in enumerate(modes):
                mk, ma = (m0, m1)[k], (m0, m1)[a]
                lk = card(mk, yk)  # (nt,)
                la = card(ma, ya)  # (Ns, nt)
                poly = la * lk[None, :]
                # t^3 |s - x|^2 l (log t + log |s - x|), times h ds
                val = (poly * (t3 * vt)[None, :]).sum(axis=1) + log_dist * (
                    poly * (t3 * wt)[None, :]).sum(axis=1)
                out[im] += h * np.sum(ws * dist2 * val)
    return out / EIGHT_PI


def exterior_entries(x, modes, card, p, c):
    """Composite tensor Gauss on a quadtree refined toward *x*."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    leaves = []
    stack = [(np.zeros(2, dtype=LD), np.ones(2, dtype=LD))]
    while stack:
        lo, hi = stack.pop()
        w = np.max(hi - lo)
        d = np.sqrt(np.sum(np.maximum(0, np.maximum(lo - x, x - hi)) ** 2))
        if d >= c * w:
            leaves.append((lo, hi))
            continue
        mid = (lo + hi) / 2
        for corner in np.ndindex(2, 2):
            sel = np.array(corner, dtype=bool)
            stack.append((np.where(sel, mid, lo), np.where(sel, hi, mid)))
    xg, wg = gauss_ld(p)
    lo = np.array([leaf[0] for leaf in leaves], dtype=LD)
    hi = np.array([leaf[1] for leaf in leaves], dtype=LD)
    half = (hi - lo) / 2
    nodes = lo[:, :, None] + half[:, :, None] * (xg + 1)[None, None, :]
    weights = half[:, :, None] * wg[None, None, :]
    d0 = x[0] - nodes[:, 0, :]  # (L, p): x - y
    d1 = x[1] - nodes[:, 1, :]
    r2 = d0[:, :, None] ** 2 + d1[:, None, :] ** 2
    kern = r2 * np.log(r2) / 2
    out = np.zeros(len(modes), dtype=LD)
    for im, (m0, m1) in enumerate(modes):
        l0 = card(m0, nodes[:, 0, :]) * weights[:, 0, :]
        l1 = card(m1, nodes[:, 1, :]) * weights[:, 1, :]
        vals = np.einsum("lij,li,lj->l", kern, l0, l1)
        out[im] = np.sum(vals[np.argsort(np.abs(vals))])
    return out / EIGHT_PI, len(leaves)


# }}}


# {{{ selection


def orbit_class(case_vec) -> str:
    """The orbit class of a 2D List 1 case vector (units of a quarter box)."""
    cv = np.abs(np.asarray(case_vec, dtype=int))
    m = int(cv.max())
    if m == 0:
        return "self"
    if m == 4:
        return ("same-edge", "same-corner")[int(np.sum(cv == 4)) - 1]
    if m == 3:
        return f"finer-{int(np.sum(cv == 3))}"
    if m == 6:
        return f"coarser-{int(np.sum(cv == 6))}"
    raise ValueError(f"unexpected case vector {case_vec}")


def _growth(pts: np.ndarray, q: int) -> np.ndarray:
    """``prod_k max(1, |P_{q-1}(|2 x_k - 1|)|)`` per target."""
    xi = 2 * pts - 1
    coeffs = [0] * (q - 1) + [1]
    return np.prod([np.abs(np.polynomial.legendre.legval(np.abs(xi[:, k]), coeffs))
                    .clip(1) for k in range(2)], axis=0)


def select(q: int, rng: np.random.Generator):
    """``(nodes, picks)``; a pick is (case, target, point, modes, class, cv)."""
    from sumpy.kernel import BiharmonicKernel

    from volumential.tables.table import NearFieldInteractionTable

    table = NearFieldInteractionTable(
        quad_order=q, dim=2, sumpy_kernel=BiharmonicKernel(2),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)
    targets = table._get_case_target_points()  # (2, n_cases, q^2)
    nodes = np.asarray(table.q_points[:q, 1], dtype=np.float64)
    case_vecs = [[int(c) for c in v] for v in table.interaction_case_vecs]
    classes = [orbit_class(v) for v in case_vecs]
    assert set(classes) == set(CLASSES), sorted(set(classes))
    picks = []

    def modes_for(pt, count):
        near = np.argmin(np.abs(nodes[:, None] - pt[None, :]), axis=0)
        far = np.argmax(np.abs(nodes[:, None] - pt[None, :]), axis=0)
        rnd = rng.integers(0, q, size=2)
        out = [tuple(int(v) for v in near), tuple(int(v) for v in rnd),
               tuple(int(v) for v in far)]
        return list(dict.fromkeys(out[:count]))

    # every case: the target nearest the source box (the outermost one for
    # the self case) and a seeded one
    for case, cv in enumerate(case_vecs):
        pts = targets[:, case, :].T
        if classes[case] == "self":
            first = int(np.argmax(np.sum((pts - 0.5) ** 2, axis=1)))
        else:
            gap = np.maximum(0, np.maximum(-pts, pts - 1))
            first = int(np.argmin(np.sum(gap**2, axis=1)))
        chosen = [(first, 2)]
        others = [i for i in range(q * q) if i != first]
        if others:
            chosen.append((int(rng.choice(others)), 1))
        for tgt, count in chosen:
            picks.append((case, tgt, pts[tgt], modes_for(pts[tgt], count),
                          classes[case], cv))
    # every class: the target of largest identity growth
    for name in CLASSES:
        case = classes.index(name)
        pts = targets[:, case, :].T
        tgt = int(np.argmax(_growth(pts, q)))
        picks.append((case, tgt, pts[tgt], modes_for(pts[tgt], 3), name,
                      case_vecs[case]))
    if q % 2 == 1:
        # coarser targets lying on the line of a source-box edge
        for name in ("coarser-1", "coarser-2"):
            for case, cls in enumerate(classes):
                if cls != name:
                    continue
                pts = targets[:, case, :].T
                in_line = np.flatnonzero(np.any((pts == 0.0) | (pts == 1.0), axis=1))
                if in_line.size:
                    tgt = int(in_line[0])
                    picks.append((case, tgt, pts[tgt], [(0, 0), (q - 1, q // 2)],
                                  name + "-line", case_vecs[case]))
                    break
    if q in SURFACE_ORDERS:
        for i, pt in enumerate(SURFACE_TARGETS):
            point = np.array(pt, dtype=np.float64)
            picks.append((-1, i, point, modes_for(point, 3), "surface", [0, 0]))
    return nodes, picks


# }}}


def compute_target(args):
    """All requested modes of one target, at both resolutions."""
    nodes, x, modes, inside, q, (p1, c1), (p2, c2) = args
    card = Cardinals(nodes)
    if inside:
        v1 = interior_entries(x, modes, card, q, p1, c1)
        v2 = interior_entries(x, modes, card, q, p2, c2)
    else:
        v1, _ = exterior_entries(x, modes, card, p1, c1)
        v2, _ = exterior_entries(x, modes, card, p2, c2)
    return v2, np.abs(v2 - v1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--orders", default=",".join(map(str, ORDERS)))
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--acceptance", type=float, default=1e-16)
    parser.add_argument("--volumential-commit", default=None,
                        help="commit to record when run outside a git checkout")
    parser.add_argument("--output", default=str(
        pathlib.Path(__file__).with_name("identity_biharmonic2d_references.csv")))
    args = parser.parse_args()
    if np.finfo(LD).eps > 1.1e-19:
        print("this generator needs 80-bit extended precision (np.longdouble)")
        return 2
    rng = np.random.default_rng(SEED)
    orders = [int(v) for v in args.orders.split(",")]
    jobs, meta = [], []
    for q in orders:
        nodes, picks = select(q, rng)
        for case, tgt, x, modes, name, cv in picks:
            inside = bool(np.all((x >= 0) & (x <= 1)))
            p = max(20, q + 14)
            interior = ((p, 1.0), (p + 8, 0.5))
            exterior = ((p, 1.0), (p + 8, 1.5))
            jobs.append((nodes, x, modes, inside, q,
                         *(interior if inside else exterior)))
            meta.append((q, case, tgt, x, modes, name, cv))
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        results = list(pool.map(compute_target, jobs))
    scale: dict[int, float] = {}
    for (q, *_), (vals, _) in zip(meta, results, strict=True):
        scale[q] = max(scale.get(q, 0.0), float(np.max(np.abs(vals))))
    worst = 0.0
    rows = []
    for (q, case, tgt, x, modes, name, cv), (vals, err) in zip(
            meta, results, strict=True):
        nq = q * q
        for (m0, m1), v, e in zip(modes, vals, err, strict=True):
            mode = m0 * q + m1
            entry = case * nq * nq + mode * nq + tgt if case >= 0 else -1
            worst = max(worst, float(e) / scale[q])
            rows.append([q, case, *cv, tgt, repr(float(x[0])), repr(float(x[1])),
                         mode, entry, name, repr(float(v)), f"{float(e):.1e}",
                         repr(scale[q])])
    if worst > args.acceptance:
        print(f"refusing to write: resolution difference {worst:.3e} of the "
              f"scale exceeds the acceptance {args.acceptance:.1e}")
        return 1
    here = pathlib.Path(__file__).resolve()
    digest = hashlib.sha256(here.read_bytes()).hexdigest()
    commit = args.volumential_commit
    try:
        commit = commit or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here.parent,
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    header = [
        "# Reference entries of 2D biharmonic near-field tables, unit source box.",
        "# value: (1/(8 pi)) int_B l_mode(y) |x - y|^2 log|x - y| dy, B = [0, 1]^2,",
        "# in binary64.  Targets in B or on its boundary: triangle decomposition",
        "# from the target, exact log t moments, graded edge panels; exterior:",
        "# quadtree of tensor Gauss leaves; 80-bit extended precision throughout.",
        "# Resolutions, p = max(20, q + 14) Gauss nodes per panel axis: interior",
        "# (p, grading from h) and (p + 8, from h/2), h the edge distance;",
        "# exterior (p, leaf distance >= 1 width) and (p + 8, >= 1.5 widths).",
        "# error_estimate: difference of the two; table_scale: largest |value| at",
        "# that order (all rows of the order).  case_index -1: targets on the",
        "# edges and corners of B, not table entries (entry_id -1).",
        f"# acceptance {args.acceptance:.0e} of table_scale; worst {worst:.2e}.",
        f"# generator sha256 {digest}",
        f"# volumential commit (table geometry) {commit}",
        f"# numpy {np.__version__}, python {sys.version.split()[0]}, "
        f"volumential {importlib.metadata.version('volumential')}",
        f"# generated {datetime.date.today().isoformat()}, seed {SEED}",
    ]
    columns = ("q_order,case_index,case_vec_x,case_vec_y,target_index,target_x,"
               "target_y,mode_index,entry_id,orbit_class,value,error_estimate,"
               "table_scale")
    with open(args.output, "w") as fh:
        fh.write("\n".join(header) + "\n" + columns + "\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} entries; worst resolution difference {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
