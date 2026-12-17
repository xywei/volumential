# SPDX-License-Identifier: MIT
"""Generate high-precision reference entries of 3D Laplace near-field tables.

Writes ``identity_laplace3d_references.csv`` next to this file: selected
entries ``int_B l_mode(y) / (4 pi |x - y|) dy`` of
:class:`~volumential.tables.table.NearFieldInteractionTable` for the unit
source box ``B = [0, 1]^3`` at several orders.  Volumential is used only for
the table geometry (nodes, case vectors, target points); the integrals are
computed here by methods that share nothing with the identity builder:

* targets inside ``B`` (the self case): the cone decomposition with the
  target as apex, ``int_B F = sum_faces h_f int_face int_0^1 t^2 F(x + t (f -
  x)) dt dA / |...|``; the ``t`` integral is a polynomial times ``t`` and Gauss
  is exact for it, the face integral uses composite Gauss on panels graded
  geometrically toward the foot of the target on the face;
* targets outside ``B``: composite tensor Gauss on the leaves of an octree of
  ``B`` refined until every leaf is at least ``c`` of its widths from the
  target.

Arithmetic is NumPy's 80-bit extended precision (64-bit significand), with
Gauss nodes refined by Newton's method in that precision and Lagrange
cardinals evaluated by their product formula at Volumential's double nodes.
Each entry is computed at two resolutions; the generator refuses to write
unless they agree within ``--acceptance`` of the order's table scale (the
largest reference magnitude at that order), and stores the difference as the
entry's error estimate.

Not collected by pytest.  Run::

    python test/reference_data/generate_identity_laplace3d_references.py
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
SEED = 20261216
CLASSES = (
    "self",
    "same-face", "same-edge", "same-corner",
    "finer-1", "finer-2", "finer-3",
    "coarser-1", "coarser-2", "coarser-3",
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

    def __call__(self, j: int, y: np.ndarray) -> np.ndarray:
        """``l_j(y)`` by the product formula."""
        out = np.ones_like(y, dtype=LD)
        for i in range(self.x.size):
            if i != j:
                out = out * (y - self.x[i])
        return out / self.denominator[j]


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


def interior_entries(x, modes, card, q, p, start_factor):
    """Cone decomposition from an interior target *x* (extended precision)."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    nt = (3 * q) // 2 + 1
    tg, tw = gauss_ld(nt)
    t = (tg + 1) / 2
    wt = tw / 2
    out = np.zeros(len(modes), dtype=LD)
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            # composite rules in the two in-face axes, split at the foot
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
            dist = np.sqrt(h * h + (fa[:, None] - x[a]) ** 2
                           + (fb[None, :] - x[b]) ** 2)
            kern = h / (FOUR_PI * dist) * wa[:, None] * wb[None, :]
            yk = x[k] + t * (side - x[k])  # normal coordinate, depends on t only
            ya = x[a] + t[None, :] * (fa[:, None] - x[a])  # (Na, nt)
            yb = x[b] + t[None, :] * (fb[:, None] - x[b])
            for im, (m0, m1, m2) in enumerate(modes):
                mk, ma, mb = (m0, m1, m2)[k], (m0, m1, m2)[a], (m0, m1, m2)[b]
                lk = card(mk, yk) * t * wt  # (nt,)
                la = card(ma, ya)  # (Na, nt)
                lb = card(mb, yb)
                inner = np.einsum("ab,bt->at", kern, lb)  # (Na, nt)
                per_t = np.einsum("at,at->t", la, inner)
                out[im] += np.sum(per_t * lk)
    return out


def exterior_entries(x, modes, card, p, c):
    """Composite tensor Gauss on an octree refined toward *x*."""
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
    out = np.zeros(len(modes), dtype=LD)
    per_leaf = []
    chunk = max(1, 2_000_000 // p**3)
    for start in range(0, len(leaves), chunk):
        part = leaves[start:start + chunk]
        lo = np.array([leaf[0] for leaf in part], dtype=LD)
        hi = np.array([leaf[1] for leaf in part], dtype=LD)
        half = (hi - lo) / 2
        nodes = lo[:, :, None] + half[:, :, None] * (xg + 1)[None, None, :]
        weights = half[:, :, None] * wg[None, None, :]
        d0 = (nodes[:, 0, :] - x[0]) ** 2
        d1 = (nodes[:, 1, :] - x[1]) ** 2
        d2 = (nodes[:, 2, :] - x[2]) ** 2
        kern = 1 / (FOUR_PI * np.sqrt(d0[:, :, None, None] + d1[:, None, :, None]
                                      + d2[:, None, None, :]))
        sums = np.empty((len(modes), len(part)), dtype=LD)
        for im, (m0, m1, m2) in enumerate(modes):
            l0 = card(m0, nodes[:, 0, :]) * weights[:, 0, :]
            l1 = card(m1, nodes[:, 1, :]) * weights[:, 1, :]
            l2 = card(m2, nodes[:, 2, :]) * weights[:, 2, :]
            acc = np.einsum("lijk,lk->lij", kern, l2)
            acc = np.einsum("lij,lj->li", acc, l1)
            sums[im] = np.einsum("li,li->l", acc, l0)
        per_leaf.append(sums)
    leaf_sums = np.concatenate(per_leaf, axis=1)
    for im in range(len(modes)):
        vals = leaf_sums[im]
        out[im] = np.sum(vals[np.argsort(np.abs(vals))])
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


def select(q: int, rng: np.random.Generator):
    """(case, target, modes, class) tuples for order *q*."""
    from sumpy.kernel import LaplaceKernel

    from volumential.tables.table import NearFieldInteractionTable

    table = NearFieldInteractionTable(
        quad_order=q, dim=3, sumpy_kernel=LaplaceKernel(3),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)
    targets = table._get_case_target_points()  # (3, n_cases, q^3)
    nodes = np.asarray(table.q_points[:q, 2], dtype=np.float64)
    case_vecs = [list(v) for v in table.interaction_case_vecs]
    classes = [orbit_class(v) for v in case_vecs]
    assert set(classes) == set(CLASSES), sorted(set(classes))
    picks = []
    for name in CLASSES:
        case = classes.index(name)
        pts = targets[:, case, :].T
        outside = np.maximum(0, np.maximum(-pts, pts - 1))
        dist = np.sqrt(np.sum(outside**2, axis=1))
        xi = 2 * pts - 1
        growth = np.prod([np.abs(np.polynomial.legendre.legval(
            np.abs(xi[:, k]), [0] * (q - 1) + [1])).clip(1) for k in range(3)],
            axis=0)
        chosen = []
        if name == "self":
            order = np.argsort(np.sum((pts - 0.5) ** 2, axis=1))
            chosen += [int(order[0]), int(order[-1])]
        else:
            order = np.argsort(dist, kind="stable")
            # the two nearest targets, or the only one at order 1
            chosen += [int(i) for i in order[:2]]
            chosen.append(int(np.argmax(growth)))
        others = [i for i in range(q**3) if i not in chosen]
        if others:
            chosen.append(int(rng.choice(others)))
        for tgt in dict.fromkeys(chosen):
            near = np.argmin(np.abs(nodes[:, None] - pts[tgt][None, :]), axis=0)
            far = np.argmax(np.abs(nodes[:, None] - pts[tgt][None, :]), axis=0)
            rnd = rng.integers(0, q, size=3)
            modes = [tuple(int(v) for v in near), tuple(int(v) for v in far),
                     tuple(int(v) for v in rnd)]
            picks.append((case, tgt, list(dict.fromkeys(modes)), name,
                          case_vecs[case]))
    if q % 2 == 1:
        # coarser targets lying in the plane of a source-box face
        for case, name in enumerate(classes):
            if not name.startswith("coarser"):
                continue
            pts = targets[:, case, :].T
            on_plane = np.flatnonzero(np.any((pts == 0.0) | (pts == 1.0), axis=1))
            if on_plane.size:
                tgt = int(on_plane[0])
                picks.append((case, tgt, [(0, 0, 0), (q - 1, q // 2, 0)],
                              name + "-plane", case_vecs[case]))
                break
    return nodes, targets, picks


# }}}


def compute_target(args):
    """All requested modes of one target, at both resolutions."""
    q, nodes, x, modes, inside, (p1, c1), (p2, c2) = args
    card = Cardinals(nodes)
    mode_axes = list(modes)
    if inside:
        v1 = interior_entries(x, mode_axes, card, q, p1, c1)
        v2 = interior_entries(x, mode_axes, card, q, p2, c2)
        n_leaves = 0
    else:
        v1, n_leaves = exterior_entries(x, mode_axes, card, p1, c1)
        v2, _ = exterior_entries(x, mode_axes, card, p2, c2)
    return v2, np.abs(v2 - v1), n_leaves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--orders", default=",".join(map(str, ORDERS)))
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--acceptance", type=float, default=1e-16)
    parser.add_argument("--volumential-commit", default=None,
                        help="commit to record when run outside a git checkout")
    parser.add_argument("--output", default=str(
        pathlib.Path(__file__).with_name("identity_laplace3d_references.csv")))
    args = parser.parse_args()
    if np.finfo(LD).eps > 1.1e-19:
        print("this generator needs 80-bit extended precision (np.longdouble)")
        return 2
    rng = np.random.default_rng(SEED)
    orders = [int(v) for v in args.orders.split(",")]
    rows, jobs, meta = [], [], []
    for q in orders:
        nodes, targets, picks = select(q, rng)
        for case, tgt, modes, name, cv in picks:
            x = targets[:, case, tgt]
            inside = bool(np.all((x > 0) & (x < 1)))
            p = max(20, q + 14)
            interior = ((p, 1.0), (p + 8, 0.5))
            exterior = ((p, 1.0), (p + 8, 1.5))
            jobs.append((q, nodes, x, modes, inside,
                         *(interior if inside else exterior)))
            meta.append((q, case, tgt, modes, name, cv, x))
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        results = list(pool.map(compute_target, jobs))
    scale = {}
    for (q, *_), (vals, _, _) in zip(meta, results, strict=True):
        scale[q] = max(scale.get(q, 0.0), float(np.max(np.abs(vals))))
    worst = 0.0
    for (q, case, tgt, modes, name, cv, _x), (vals, err, _) in zip(
            meta, results, strict=True):
        nq = q**3
        for (m0, m1, m2), v, e in zip(modes, vals, err, strict=True):
            mode = (m0 * q + m1) * q + m2
            rel = float(e) / scale[q]
            worst = max(worst, rel)
            rows.append([q, case, *cv, tgt, mode, case * nq * nq + mode * nq + tgt,
                         name, repr(float(v)), f"{float(e):.3e}", repr(scale[q])])
    if worst > args.acceptance:
        print(f"refusing to write: resolution difference {worst:.3e} of the "
              f"table scale exceeds the acceptance {args.acceptance:.1e}")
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
        "# Reference entries of 3D Laplace near-field tables, unit source box.",
        "# value: int_B l_mode(y) / (4 pi |x - y|) dy, B = [0, 1]^3, in binary64.",
        "# interior targets: cone decomposition, graded face panels; exterior:",
        "# octree of tensor Gauss leaves; 80-bit extended precision throughout.",
        "# resolutions, p = max(20, q + 14) Gauss nodes per panel axis: interior",
        "# (p, grading from h) and (p + 8, from h/2), h the face height; exterior",
        "# (p, leaf distance >= 1 width) and (p + 8, >= 1.5 widths);",
        "# error_estimate: difference of the two; table_scale: largest |value| at",
        f"# that order; acceptance {args.acceptance:.0e} of table_scale; "
        f"worst {worst:.2e}.",
        f"# generator sha256 {digest}",
        f"# volumential commit (table geometry) {commit}",
        f"# numpy {np.__version__}, python {sys.version.split()[0]}, "
        f"volumential {importlib.metadata.version('volumential')}",
        f"# generated {datetime.date.today().isoformat()}, seed {SEED}",
    ]
    columns = ("q_order,case_index,case_vec_x,case_vec_y,case_vec_z,target_index,"
               "mode_index,entry_id,orbit_class,value,error_estimate,table_scale")
    with open(args.output, "w") as fh:
        fh.write("\n".join(header) + "\n" + columns + "\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} entries; worst resolution difference {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
