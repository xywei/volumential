# SPDX-License-Identifier: MIT
"""Generate high-precision reference entries of 3D biharmonic near-field tables.

Writes ``identity_biharmonic3d_references.csv`` next to this file: selected
entries ``-(1/(8 pi)) int_B l_mode(y) |x - y| dy`` of
:class:`~volumential.tables.table.NearFieldInteractionTable` for the unit
source box ``B = [0, 1]^3`` at several orders (the kernel of
``BiharmonicKernel(3)``, ``-r / (8 pi)``).  Volumential is used only for the
table geometry (nodes, case vectors, target points); the integrals are
computed here by methods that share nothing with the identity builder:

* targets inside ``B`` or on its boundary: the cone decomposition with the
  target as apex, ``int_B F = sum_faces h_f int_face int_0^1 t^2 F(x + t (f -
  x)) dt dA``, ``h_f`` the target's distance from the face's plane (a face
  whose plane holds the target contributes nothing).  With ``F = |y - x|
  l(y)`` the ``t`` integrand is ``t^3 |f - x|`` times a polynomial, which
  Gauss integrates exactly; the face integral uses composite Gauss on panels
  graded geometrically toward the foot of the target on the face;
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

Besides table entries (``case_index >= 0``) the file holds, at two orders,
targets on the faces, edges and corners of ``B`` (``case_index = -1``,
``orbit_class = surface``), which are not table entries.

Not collected by pytest.  Run::

    python test/reference_data/generate_identity_biharmonic3d_references.py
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
SEED = 20261218
CLASSES = (
    "self",
    "same-face", "same-edge", "same-corner",
    "finer-1", "finer-2", "finer-3",
    "coarser-1", "coarser-2", "coarser-3",
)
SURFACE_TARGETS = (
    (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, 0.0, 1.0),
    (1.0, 1.0, 0.3), (0.0, 0.7, 0.0), (0.5, 1.0, 1.0),
    (0.3, 0.6, 0.0), (1.0, 0.25, 0.8),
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


# }}}


# {{{ the two integration methods


def interior_entries(x, modes, card, q, p, start_factor):
    """Cone decomposition from a target *x* in ``B`` or on its boundary."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    # t^3 times a polynomial of degree 3 (q - 1): Gauss with nt nodes is exact
    nt = (3 * q) // 2 + 2
    tg, tw = gauss_ld(nt)
    t = (tg + 1) / 2
    wt = tw / 2
    out = np.zeros(len(modes), dtype=LD)
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            if h == 0:
                continue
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
            kern = -h * dist / EIGHT_PI * wa[:, None] * wb[None, :]
            yk = x[k] + t * (side - x[k])  # normal coordinate, depends on t only
            ya = x[a] + t[None, :] * (fa[:, None] - x[a])  # (Na, nt)
            yb = x[b] + t[None, :] * (fb[:, None] - x[b])
            for im, (m0, m1, m2) in enumerate(modes):
                mk, ma, mb = (m0, m1, m2)[k], (m0, m1, m2)[a], (m0, m1, m2)[b]
                lk = card(mk, yk) * t**3 * wt  # (nt,)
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
        kern = -np.sqrt(d0[:, :, None, None] + d1[:, None, :, None]
                        + d2[:, None, None, :]) / EIGHT_PI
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
    """``(nodes, picks)``; a pick is (case, target, point, modes, class, cv)."""
    from sumpy.kernel import BiharmonicKernel

    from volumential.tables.table import NearFieldInteractionTable

    table = NearFieldInteractionTable(
        quad_order=q, dim=3, sumpy_kernel=BiharmonicKernel(3),
        derive_kernel_func=False, source_box_extent=1.0, progress_bar=False)
    targets = table._get_case_target_points()  # (3, n_cases, q^3)
    nodes = np.asarray(table.q_points[:q, 2], dtype=np.float64)
    case_vecs = [[int(c) for c in v] for v in table.interaction_case_vecs]
    classes = [orbit_class(v) for v in case_vecs]
    assert set(classes) == set(CLASSES), sorted(set(classes))
    picks = []

    def modes_for(pt):
        near = np.argmin(np.abs(nodes[:, None] - pt[None, :]), axis=0)
        far = np.argmax(np.abs(nodes[:, None] - pt[None, :]), axis=0)
        rnd = rng.integers(0, q, size=3)
        modes = [tuple(int(v) for v in near), tuple(int(v) for v in far),
                 tuple(int(v) for v in rnd)]
        return list(dict.fromkeys(modes))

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
            picks.append((case, tgt, pts[tgt], modes_for(pts[tgt]), name,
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
                picks.append((case, tgt, pts[tgt], [(0, 0, 0), (q - 1, q // 2, 0)],
                              name + "-plane", case_vecs[case]))
                break
    if q in SURFACE_ORDERS:
        for i, pt in enumerate(SURFACE_TARGETS):
            point = np.array(pt, dtype=np.float64)
            picks.append((-1, i, point, modes_for(point), "surface", [0, 0, 0]))
    return nodes, picks


# }}}


def compute_target(args):
    """All requested modes of one target, at both resolutions."""
    q, nodes, x, modes, inside, (p1, c1), (p2, c2) = args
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
        pathlib.Path(__file__).with_name("identity_biharmonic3d_references.csv")))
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
            jobs.append((q, nodes, x, modes, inside,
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
        nq = q**3
        for (m0, m1, m2), v, e in zip(modes, vals, err, strict=True):
            mode = (m0 * q + m1) * q + m2
            entry = case * nq * nq + mode * nq + tgt if case >= 0 else -1
            rel = float(e) / scale[q]
            worst = max(worst, rel)
            rows.append([q, case, *cv, tgt, *(repr(float(c)) for c in x), mode,
                         entry, name, repr(float(v)), f"{float(e):.1e}",
                         repr(scale[q])])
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
        "# Reference entries of 3D biharmonic near-field tables, unit source box.",
        "# value: -(1/(8 pi)) int_B l_mode(y) |x - y| dy, B = [0, 1]^3, binary64.",
        "# Targets in B or on its boundary: cone decomposition from the target,",
        "# graded face panels; exterior: octree of tensor Gauss leaves; 80-bit",
        "# extended precision throughout.  Resolutions, p = max(20, q + 14) Gauss",
        "# nodes per panel axis: interior (p, grading from h) and (p + 8, from",
        "# h/2), h the face height; exterior (p, leaf distance >= 1 width) and",
        "# (p + 8, >= 1.5 widths).  error_estimate: difference of the two;",
        "# table_scale: largest |value| at that order (all rows of the order).",
        "# case_index -1: targets on the faces, edges and corners of B, not table",
        "# entries (entry_id -1).",
        f"# acceptance {args.acceptance:.0e} of table_scale; worst {worst:.2e}.",
        f"# generator sha256 {digest}",
        f"# volumential commit (table geometry) {commit}",
        f"# numpy {np.__version__}, python {sys.version.split()[0]}, "
        f"volumential {importlib.metadata.version('volumential')}",
        f"# generated {datetime.date.today().isoformat()}, seed {SEED}",
    ]
    columns = ("q_order,case_index,case_vec_x,case_vec_y,case_vec_z,target_index,"
               "target_x,target_y,target_z,mode_index,entry_id,orbit_class,value,"
               "error_estimate,table_scale")
    with open(args.output, "w") as fh:
        fh.write("\n".join(header) + "\n" + columns + "\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} entries; worst resolution difference {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
