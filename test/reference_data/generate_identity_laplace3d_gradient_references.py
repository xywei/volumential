# SPDX-License-Identifier: MIT
"""Generate high-precision reference entries of 3D Laplace gradient tables.

Writes ``identity_laplace3d_gradient_references.csv`` next to this file:
selected entries ``d/dx_k int_B l_mode(y) / (4 pi |x - y|) dy``, ``k = 0, 1,
2``, of the ``Laplace-Dx``, ``Laplace-Dy`` and ``Laplace-Dz`` tables of
:class:`~volumential.tables.table.NearFieldInteractionTable` for the unit
source box ``B = [0, 1]^3`` at several orders.  Volumential is used only for
the table geometry (nodes, case vectors, target points); the integrals are
computed here by methods that share nothing with the identity builder:

* targets in the closed box ``B`` (the self case, and points of its faces,
  edges and corners): the cone decomposition with the target as apex.  With
  ``y = x + t (f - x)`` for ``f`` on a face at height ``h`` from ``x``, ``dy
  = t^2 h dt dA``, so ``d_k G(x - y) dy = (f - x)_k h / (4 pi |f - x|^3) dt
  dA``: the kernel factor does not depend on ``t`` and the cardinal product
  is a polynomial in ``t``, for which Gauss is exact.  The face integral uses
  composite Gauss on panels graded geometrically toward the foot of the
  target on the face; a face whose plane holds the target contributes
  nothing;
* targets outside ``B``: composite tensor Gauss on the leaves of an octree of
  ``B`` refined until every leaf is at least ``c`` of its widths from the
  target.

Arithmetic is NumPy's 80-bit extended precision (64-bit significand), with
Gauss nodes refined by Newton's method in that precision and Lagrange
cardinals evaluated by their product formula at Volumential's double nodes.
Each target's rows are computed at two resolutions; the generator refuses to
write unless they agree within ``--acceptance`` of the order's scale of each
component (the largest reference magnitude of that component at that order),
and stores the largest difference as the entry's error estimate.

With ``--set extended`` it writes
``identity_laplace3d_gradient_references_extended.csv`` instead: the same
selection at the orders :data:`EXTENDED_ORDERS` (a seeded stream of its
own), and every mode of the rows at :data:`NEAR_CORNER_POINTS`, just outside
a corner of the box, at order :data:`NEAR_CORNER_ORDER`.  The rows next to a
corner are those whose Gauss quadrature needs the most nodes.

Not collected by pytest.  Run::

    python test/reference_data/generate_identity_laplace3d_gradient_references.py
    python test/reference_data/generate_identity_laplace3d_gradient_references.py \
        --set extended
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
ORDERS = (3, 5, 8, 12)
SEED = 20261219
CLASSES = (
    "self",
    "same-face", "same-edge", "same-corner",
    "finer-1", "finer-2", "finer-3",
    "coarser-1", "coarser-2", "coarser-3",
)
COMPONENTS = ("dx", "dy", "dz")

#: Points of the unit box's surface (and next to it) whose rows are stored
#: at the surface orders, with ``case_index = -1``.
SURFACE_ORDERS = (3, 8)
SURFACE_POINTS = (
    (1.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.3, 0.6, 1.0),  # face points
    (1.0, 1.0, 0.5), (0.0, 0.25, 0.0),  # edge points
    (1.0, 1.0, 1.0), (0.0, 1.0, 0.0),  # corners
)

#: Orders of the extended file, above the base file's: the orders the
#: identity builder supports above 12.
EXTENDED_ORDERS = (13, 14)

#: Points just outside the corner ``(0, 0, 0)`` of the unit box whose rows
#: are stored with every mode at :data:`NEAR_CORNER_ORDER`, with
#: ``case_index = -2``, in the extended file.
NEAR_CORNER_ORDER = 3
NEAR_CORNER_POINTS = (
    (-1e-3, -1e-3, -1e-3),
    (-1e-4, -1e-4, -1e-4),
)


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

    def all(self, y: np.ndarray) -> np.ndarray:
        """``l_j(y)`` for every ``j`` by the product formula: ``(q, *y.shape)``."""
        y = np.asarray(y, dtype=LD)
        q = self.x.size
        out = np.empty((q, *y.shape), dtype=LD)
        for j in range(q):
            acc = np.ones_like(y)
            for i in range(q):
                if i != j:
                    acc = acc * (y - self.x[i])
            out[j] = acc / self.denominator[j]
        return out


def graded_panels(length: float, start: float) -> list[tuple]:
    """Panels ``[0, s], [s, 2s], [2s, 4s], ...`` covering ``[0, length]``."""
    pts = [LD(0)]
    nxt = LD(start)
    while nxt < LD(length):
        pts.append(nxt)
        nxt = 2 * nxt
    pts.append(LD(length))
    return list(pairwise(pts))


def composite_rule(panels: list[tuple], p: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss nodes and weights on the given panels."""
    xg, wg = gauss_ld(p)
    nodes, weights = [], []
    for a, b in panels:
        half = (b - a) / 2
        nodes.append(a + half * (xg + 1))
        weights.append(half * wg)
    return np.concatenate(nodes), np.concatenate(weights)


# }}}


# {{{ the two integration methods


FOUR_PI = 4 * LD("3.14159265358979323846264338327950288")


def closed_box_rows(x, card, q, p, start_factor):
    """Rows ``(3, q, q, q)`` (``d/dx_k`` for ``k = 0, 1, 2``), cone decomposition.

    For a target *x* in the closed unit box, extended precision.
    """
    x = np.asarray(x, dtype=np.float64).astype(LD)
    nt = (3 * q) // 2 + 1
    tg, tw = gauss_ld(nt)
    t = (tg + 1) / 2
    wt = tw / 2
    out = np.zeros((3, q, q, q), dtype=LD)
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            if h == 0:
                continue
            rules = []
            for ax in (a, b):
                foot = x[ax]
                lo = graded_panels(float(foot), float(h) * start_factor)
                hi = graded_panels(float(1 - foot), float(h) * start_factor)
                n_lo, w_lo = composite_rule(lo, p)
                n_hi, w_hi = composite_rule(hi, p)
                rules.append((np.concatenate([foot - n_lo, foot + n_hi]),
                              np.concatenate([w_lo, w_hi])))
            (fa, wa), (fb, wb) = rules
            da = fa[:, None] - x[a]
            db = fb[None, :] - x[b]
            dist2 = h * h + da * da + db * db
            base = h / (FOUR_PI * dist2 * np.sqrt(dist2)) * wa[:, None] * wb[None, :]
            offsets = {k: side - x[k], a: da, b: db}
            kernels = [offsets[m] * base for m in range(3)]  # (Na, Nb) each
            yk = x[k] + t * (side - x[k])
            lk = card.all(yk)  # (q, nt)
            for it in range(nt):
                la = card.all(x[a] + t[it] * (fa - x[a]))  # (q, Na)
                lb = card.all(x[b] + t[it] * (fb - x[b]))  # (q, Nb)
                for m in range(3):
                    face = la @ kernels[m] @ lb.T  # (q_a, q_b)
                    block = wt[it] * lk[:, it][:, None, None] * face[None, :, :]
                    # block is indexed (k, a, b); place it in (0, 1, 2)
                    out[m] += np.moveaxis(block, (0, 1, 2), (k, a, b))
    return out


def exterior_rows(x, card, p, c):
    """Rows ``(3, q, q, q)``, composite tensor Gauss on an octree toward *x*."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    leaves = []
    stack = [(np.zeros(3, dtype=LD), np.ones(3, dtype=LD))]
    while stack:
        lo, hi = stack.pop()
        w = np.max(hi - lo)
        d = np.sqrt(np.sum(np.maximum(0, np.maximum(lo - x, x - hi)) ** 2))
        if d >= c * w:
            leaves.append((lo, hi))
            continue
        mid = (lo + hi) / 2
        for corner in np.ndindex(2, 2, 2):
            sel = np.array(corner, dtype=bool)
            stack.append((np.where(sel, mid, lo), np.where(sel, hi, mid)))
    xg, wg = gauss_ld(p)
    q = card.x.size
    out = np.zeros((3, q, q, q), dtype=LD)
    chunk = max(1, 1_000_000 // p**3)
    for start in range(0, len(leaves), chunk):
        part = leaves[start:start + chunk]
        lo = np.array([leaf[0] for leaf in part], dtype=LD)
        hi = np.array([leaf[1] for leaf in part], dtype=LD)
        half = (hi - lo) / 2
        nodes = lo[:, :, None] + half[:, :, None] * (xg + 1)[None, None, :]
        weights = half[:, :, None] * wg[None, None, :]
        d0 = nodes[:, 0, :] - x[0]
        d1 = nodes[:, 1, :] - x[1]
        d2 = nodes[:, 2, :] - x[2]
        r2 = (d0[:, :, None, None] ** 2 + d1[:, None, :, None] ** 2
              + d2[:, None, None, :] ** 2)
        base = 1 / (FOUR_PI * r2 * np.sqrt(r2))
        cw = [np.moveaxis(card.all(nodes[:, ax, :]), 0, 1) * weights[:, ax, None, :]
              for ax in range(3)]  # (L, q, p) each
        offsets = (d0[:, :, None, None], d1[:, None, :, None], d2[:, None, None, :])
        for m in range(3):
            kern = offsets[m] * base
            acc = np.einsum("lijk,lck->lijc", kern, cw[2])
            acc = np.einsum("lijc,lbj->libc", acc, cw[1])
            acc = np.einsum("libc,lai->abc", acc, cw[0])
            out[m] += acc
    return out, len(leaves)


# }}}


# {{{ selection


def orbit_class(case_vec) -> str:
    """The orbit class of a List 1 case vector (units of a quarter box)."""
    cv = np.abs(np.asarray(case_vec, dtype=int))
    m = int(cv.max())
    if m == 0:
        return "self"
    if m == 4:
        return ("same-face", "same-edge", "same-corner")[int(np.sum(cv == 4)) - 1]
    if m == 3:
        return f"finer-{int(np.sum(cv == 3))}"
    if m == 6:
        return f"coarser-{int(np.sum(cv == 6))}"
    raise ValueError(f"unexpected case vector {case_vec}")


def table_geometry(q: int):
    """Nodes, target points ``(3, n_cases, q^3)`` and case vectors at order *q*."""
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    table = NearFieldInteractionTable(
        quad_order=q, dim=3, sumpy_kernel=LaplaceKernel(3),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)
    targets = table._get_case_target_points()
    nodes = np.asarray(table.q_points[:q, 2], dtype=np.float64)
    case_vecs = [[int(v) for v in vec] for vec in table.interaction_case_vecs]
    return nodes, targets, case_vecs


def _modes(nodes, point, rng, q, count):
    near = np.argmin(np.abs(nodes[:, None] - point[None, :]), axis=0)
    far = np.argmax(np.abs(nodes[:, None] - point[None, :]), axis=0)
    rnd = rng.integers(0, q, size=3)
    modes = [tuple(int(v) for v in near), tuple(int(v) for v in rnd),
             tuple(int(v) for v in far)][:count]
    return list(dict.fromkeys(modes))


def select(q: int, rng: np.random.Generator):
    """``(case, target, point, modes, class, case_vec)`` tuples for order *q*.

    Per orbit class, two cases (the first and a seeded other one, so that
    the gradient's axes and signs vary): in the first, the two targets
    nearest the source box, the one of largest identity growth and a seeded
    one, three modes each; in the second, the nearest and a seeded target,
    two modes each.  At odd orders, a coarser target in the plane of a
    source-box face; at the surface orders, points of the box's surface.
    """
    nodes, targets, case_vecs = table_geometry(q)
    classes = [orbit_class(v) for v in case_vecs]
    assert set(classes) == set(CLASSES), sorted(set(classes))
    picks = []
    for name in CLASSES:
        members = [c for c, cls in enumerate(classes) if cls == name]
        second = int(rng.choice(members[1:])) if len(members) > 1 else None
        for case, count, full in ((members[0], 3, True), (second, 2, False)):
            if case is None:
                continue
            pts = targets[:, case, :].T
            outside = np.maximum(0, np.maximum(-pts, pts - 1))
            dist = np.sqrt(np.sum(outside**2, axis=1))
            xi = 2 * pts - 1
            growth = np.prod([np.abs(np.polynomial.legendre.legval(
                np.abs(xi[:, k]), [0] * (q - 1) + [1])).clip(1) for k in range(3)],
                axis=0)
            if name == "self":
                order = np.argsort(np.sum((pts - 0.5) ** 2, axis=1))
                chosen = [int(order[-1]), int(order[0])]
            else:
                chosen = [int(i) for i in np.argsort(dist, kind="stable")[:2]]
            if full:
                chosen.append(int(np.argmax(growth)))
            else:
                chosen = chosen[:1]
            others = [i for i in range(q**3) if i not in chosen]
            if others:
                chosen.append(int(rng.choice(others)))
            for tgt in dict.fromkeys(chosen):
                picks.append((case, tgt, pts[tgt], _modes(nodes, pts[tgt], rng, q,
                                                          count),
                              name, case_vecs[case]))
    if q % 2 == 1:
        for case, name in enumerate(classes):
            if not name.startswith("coarser"):
                continue
            pts = targets[:, case, :].T
            on_plane = np.flatnonzero(np.any((pts == 0.0) | (pts == 1.0), axis=1))
            if on_plane.size:
                tgt = int(on_plane[0])
                picks.append((case, tgt, pts[tgt], [(0, 0, 0), (q - 1, q // 2, 0)],
                              name + "-plane", case_vecs[case]))
                break
    if q in SURFACE_ORDERS:
        for point in SURFACE_POINTS:
            pt = np.array(point)
            picks.append((-1, -1, pt, _modes(nodes, pt, rng, q, 3), "surface",
                          [0, 0, 0]))
    return nodes, picks


# }}}


def compute_target(args):
    """The gradient rows of one target, at both resolutions."""
    q, nodes, x, (p1, c1), (p2, c2) = args
    card = Cardinals(nodes)
    if bool(np.all((x >= 0) & (x <= 1))):
        v1 = closed_box_rows(x, card, q, p1, c1)
        v2 = closed_box_rows(x, card, q, p2, c2)
        n_leaves = 0
    else:
        v1, n_leaves = exterior_rows(x, card, p1, c1)
        v2, _ = exterior_rows(x, card, p2, c2)
    return v2, np.abs(v2 - v1), n_leaves


def resolutions(q: int, x: np.ndarray):
    """The two (nodes per panel axis, grading or leaf distance) settings."""
    p = max(20, q + 14)
    if bool(np.all((x >= 0) & (x <= 1))):
        return (p, 1.0), (p + 8, 0.5)
    return (p, 1.0), (p + 8, 1.5)


def near_corner_picks(q: int):
    """Every mode of the rows at :data:`NEAR_CORNER_POINTS`, at order *q*."""
    nodes, _, _ = table_geometry(q)
    modes = [tuple(int(v) for v in md) for md in np.ndindex(q, q, q)]
    picks = [(-2, -1, np.array(point), modes, "near-corner", [0, 0, 0])
             for point in NEAR_CORNER_POINTS]
    return nodes, picks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", choices=("base", "extended"), default="base")
    parser.add_argument("--orders", default=None)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--acceptance", type=float, default=1e-16)
    parser.add_argument("--volumential-commit", default=None,
                        help="commit to record when run outside a git checkout")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if np.finfo(LD).eps > 1.1e-19:
        print("this generator needs 80-bit extended precision (np.longdouble)")
        return 2
    extended = args.set == "extended"
    default_orders = EXTENDED_ORDERS if extended else ORDERS
    if args.orders is None:
        args.orders = ",".join(map(str, default_orders))
    if args.output is None:
        name = ("identity_laplace3d_gradient_references_extended.csv" if extended
                else "identity_laplace3d_gradient_references.csv")
        args.output = str(pathlib.Path(__file__).with_name(name))
    rng = np.random.default_rng(SEED)
    orders = [int(v) for v in args.orders.split(",")]
    jobs, meta = [], []
    blocks = [(q, *select(q, rng)) for q in orders]
    if extended:
        blocks.insert(0, (NEAR_CORNER_ORDER, *near_corner_picks(NEAR_CORNER_ORDER)))
    for q, nodes, picks in blocks:
        for case, tgt, x, modes, name, cv in picks:
            jobs.append((q, nodes, x, *resolutions(q, x)))
            meta.append((q, case, tgt, x, modes, name, cv))
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        results = list(pool.map(compute_target, jobs))
    scale: dict[tuple[int, int], float] = {}
    for (q, _case, _tgt, _x, modes, *_), (vals, _, _) in zip(meta, results,
                                                            strict=True):
        for m in range(3):
            got = max(abs(float(vals[m][md])) for md in modes)
            scale[q, m] = max(scale.get((q, m), 0.0), got)
    worst = 0.0
    rows = []
    for (q, case, tgt, x, modes, name, cv), (vals, err, _) in zip(
            meta, results, strict=True):
        nq = q**3
        for md in modes:
            mode = (md[0] * q + md[1]) * q + md[2]
            rel = max(float(err[m][md]) / scale[q, m] for m in range(3))
            worst = max(worst, rel)
            entry = case * nq * nq + mode * nq + tgt if case >= 0 else -1
            rows.append([q, case, *cv, tgt, *(repr(float(v)) for v in x), mode,
                         entry, name, *(repr(float(vals[m][md])) for m in range(3)),
                         f"{max(float(err[m][md]) for m in range(3)):.3e}"])
    if worst > args.acceptance:
        print(f"refusing to write: resolution difference {worst:.3e} of the "
              f"component scale exceeds the acceptance {args.acceptance:.1e}")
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
        "# Reference entries of 3D Laplace gradient near-field tables, unit box.",
        "# dx, dy, dz: d/dx_k int_B l_mode(y) / (4 pi |x - y|) dy, B = [0, 1]^3,",
        "# in binary64 (the Laplace-Dx, -Dy, -Dz tables). Targets in the closed",
        "# box: cone decomposition, graded face panels; outside: octree of tensor",
        "# Gauss leaves; 80-bit extended precision throughout. Resolutions,",
        "# p = max(20, q + 14) Gauss nodes per panel axis: closed box (p, grading",
        "# from h) and (p + 8, from h/2), h the face height; outside (p, leaf",
        "# distance >= 1 width) and (p + 8, >= 1.5 widths); error_estimate: the",
        "# largest difference of the two over the components; acceptance "
        f"{args.acceptance:.0e}",
        "# of each component's scale (its largest |value| at that order); "
        f"worst {worst:.2e}.",
        "# case_index -1: a point of the box's surface (no table entry).",
        *(["# case_index -2: a point next to the corner (0, 0, 0) of the box, "
           "every mode",
           f"# (no table entry). Set {args.set}, orders "
           f"{', '.join(map(str, sorted({q for q, *_ in meta})))}."]
          if extended else []),
        f"# generator sha256 {digest}",
        f"# volumential commit (table geometry) {commit}",
        f"# numpy {np.__version__}, python {sys.version.split()[0]}, "
        f"volumential {importlib.metadata.version('volumential')}",
        f"# generated {datetime.date.today().isoformat()}, seed {SEED}",
    ]
    columns = ("q_order,case_index,case_vec_x,case_vec_y,case_vec_z,target_index,"
               "target_x,target_y,target_z,mode_index,entry_id,orbit_class,dx,dy,dz,"
               "error_estimate")
    with open(args.output, "w") as fh:
        fh.write("\n".join(header) + "\n" + columns + "\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} entries; worst resolution difference {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
