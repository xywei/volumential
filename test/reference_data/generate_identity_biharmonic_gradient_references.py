# SPDX-License-Identifier: MIT
"""Generate high-precision reference entries of biharmonic gradient tables.

Writes ``identity_biharmonic2d_gradient_references.csv`` (``--dim 2``) or
``identity_biharmonic3d_gradient_references.csv`` (``--dim 3``) next to this
file: selected entries ``d/dx_k int_B l_mode(y) G(x - y) dy`` of the
``Biharmonic-Dx``, ``Biharmonic-Dy`` (and, in 3D, ``Biharmonic-Dz``) tables
for the unit source box ``B``, with ``G = r^2 log r / (8 pi)`` in 2D and ``G =
-r / (8 pi)`` in 3D.  Volumential is used only for the table geometry; the
integrals are computed here by methods that share nothing with the identity
builder:

* targets in the closed box ``B``: the cone decomposition with the target as
  apex, ``y = x + t (s - x)`` for ``s`` on an edge (2D) or face (3D) at
  distance ``h`` from ``x``, ``dy = t^(d-1) h dt dA``.  The kernel times that
  weight is ``-t^2 h (s - x)_k (2 log t + 2 log |s - x| + 1) / (8 pi)`` in 2D
  and ``t^2 h (s - x)_k / (8 pi |s - x|)`` in 3D, so the ``t`` integral of a
  cardinal product is exact: by Gauss, and by the shifted Legendre moments of
  ``log t`` for the logarithmic part.  The edge or face integral uses
  composite Gauss on panels graded geometrically toward the foot of the
  target;
* targets outside ``B``: composite tensor Gauss on the leaves of a quadtree
  or octree of ``B`` refined until every leaf is at least ``c`` of its widths
  from the target.

The extended-precision rules, the cardinals and the selection of the entries
are those of the generators of the 3D Laplace gradient and the 2D biharmonic
references, imported from the files next to this one; their digests are
recorded too.  In 3D the file also holds every mode of the rows at two points
just outside a corner of the box (``case_index = -2``), whose Gauss
quadrature needs the most nodes.

Arithmetic is NumPy's 80-bit extended precision.  Each target's rows are
computed at two resolutions; the generator refuses to write unless they agree
within ``--acceptance`` of the order's scale of each component (the largest
reference magnitude of that component at that order), and stores the largest
difference as the entry's error estimate.

Not collected by pytest.  Run::

    python test/reference_data/generate_identity_biharmonic_gradient_references.py \
        --dim 2
    python test/reference_data/generate_identity_biharmonic_gradient_references.py \
        --dim 3
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.metadata
import itertools
import pathlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import generate_identity_biharmonic2d_references as planar
import generate_identity_laplace3d_gradient_references as spatial


LD = np.longdouble
ORDERS = (3, 5, 8, 12, 16)
SEED = 20261222
EIGHT_PI = planar.EIGHT_PI


# {{{ the two integration methods


def closed_box_rows(x, card, q, p, start_factor):
    """Rows ``(d, q, ..., q)``, one block per component, cone decomposition.

    For a target *x* in the closed unit box of dimension ``d = x.size``.
    """
    x = np.asarray(x, dtype=np.float64).astype(LD)
    d = x.size
    # t^2 times a polynomial of degree d (q - 1); the log rule is exact below
    # degree nt
    nt = d * q + 3
    t, wt, vt = planar.log_weighted_rule(nt)
    out = np.zeros((d,) + (q,) * d, dtype=LD)
    for k in range(d):
        across = [j for j in range(d) if j != k]
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            if h == 0:
                continue
            offs, weights = [], []
            for ax in across:
                lo = spatial.graded_panels(float(x[ax]), float(h) * start_factor)
                hi = spatial.graded_panels(float(1 - x[ax]), float(h) * start_factor)
                n_lo, w_lo = planar.composite_rule(lo, p)
                n_hi, w_hi = planar.composite_rule(hi, p)
                offs.append(np.concatenate([-n_lo, n_hi]))
                weights.append(np.concatenate([w_lo, w_hi]))
            lk = card.all(x[k] + t * (side - x[k]))  # (q, nt)
            if d == 2:
                (da,), (wa,) = offs, weights
                log_dist = np.log(h * h + da * da) / 2
                comp = {k: np.full_like(da, side - x[k]), across[0]: da}
                la = card.all(x[across[0]] + t[None, :] * da[:, None])  # (q, Na, nt)
                t2 = t * t
                # int over t of t^2 l l (2 log t + 2 log|s - x| + 1)
                plain = np.einsum("aij,bj->bai", la, lk * (t2 * wt))
                logs = np.einsum("aij,bj->bai", la, lk * (t2 * vt))
                val = 2 * logs + (2 * log_dist + 1) * plain  # (q_k, q_a, Na)
                for m in range(2):
                    block = -h / EIGHT_PI * (val @ (wa * comp[m]))
                    out[m] += block if k == 0 else block.T
                continue
            da, db = offs[0][:, None], offs[1][None, :]
            dist = np.sqrt(h * h + da * da + db * db)
            base = h / (EIGHT_PI * dist) * weights[0][:, None] * weights[1][None, :]
            comp = {k: side - x[k], across[0]: da, across[1]: db}
            kernels = [comp[m] * base for m in range(3)]
            for it in range(nt):
                la = card.all(x[across[0]] + t[it] * offs[0])
                lb = card.all(x[across[1]] + t[it] * offs[1])
                front = wt[it] * t[it] ** 2 * lk[:, it]
                for m in range(3):
                    face = la @ kernels[m] @ lb.T
                    block = front[:, None, None] * face[None, :, :]
                    out[m] += np.moveaxis(block, (0, 1, 2), (k, *across))
    return out


def exterior_rows(x, card, p, c):
    """Rows ``(d, q, ..., q)``, composite tensor Gauss on a tree toward *x*."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    d = x.size
    leaves = []
    stack = [(np.zeros(d, dtype=LD), np.ones(d, dtype=LD))]
    while stack:
        lo, hi = stack.pop()
        w = np.max(hi - lo)
        gap = np.sqrt(np.sum(np.maximum(0, np.maximum(lo - x, x - hi)) ** 2))
        if gap >= c * w:
            leaves.append((lo, hi))
            continue
        mid = (lo + hi) / 2
        for corner in np.ndindex(*(2,) * d):
            sel = np.array(corner, dtype=bool)
            stack.append((np.where(sel, mid, lo), np.where(sel, hi, mid)))
    xg, wg = spatial.gauss_ld(p)
    q = card.x.size
    out = np.zeros((d,) + (q,) * d, dtype=LD)
    chunk = max(1, 1_000_000 // p**d)
    for start in range(0, len(leaves), chunk):
        part = leaves[start:start + chunk]
        lo = np.array([leaf[0] for leaf in part], dtype=LD)
        half = (np.array([leaf[1] for leaf in part], dtype=LD) - lo) / 2
        nodes = lo[:, :, None] + half[:, :, None] * (xg + 1)
        weights = half[:, :, None] * wg
        # y - x along axis ax, broadcast over the leaf's tensor grid
        offs = [(nodes[:, ax, :] - x[ax]).reshape(
            (len(part), *(p if j == ax else 1 for j in range(d))))
            for ax in range(d)]
        r2 = sum(o * o for o in offs)
        base = (-(np.log(r2) + 1) if d == 2 else 1 / np.sqrt(r2)) / EIGHT_PI
        cw = [np.moveaxis(card.all(nodes[:, ax, :]), 0, 1) * weights[:, ax, None, :]
              for ax in range(d)]  # (L, q, p) each
        for m in range(d):
            acc = offs[m] * base
            if d == 2:
                out[m] += np.einsum("lic,lai->ac",
                                    np.einsum("lij,lcj->lic", acc, cw[1]), cw[0])
                continue
            acc = np.einsum("lijk,lck->lijc", acc, cw[2])
            acc = np.einsum("lijc,lbj->libc", acc, cw[1])
            out[m] += np.einsum("libc,lai->abc", acc, cw[0])
    return out


# }}}


def compute_target(args):
    """The gradient rows of one target and their resolution differences."""
    q, nodes, x, (p1, c1), (p2, c2) = args
    card = spatial.Cardinals(nodes)
    if bool(np.all((x >= 0) & (x <= 1))):
        v1 = closed_box_rows(x, card, q, p1, c1)
        v2 = closed_box_rows(x, card, q, p2, c2)
    else:
        v1 = exterior_rows(x, card, p1, c1)
        v2 = exterior_rows(x, card, p2, c2)
    return v2, np.abs(v2 - v1)


def selection(dim: int, orders) -> list:
    """``(q, nodes, picks)`` per order, from the two older generators."""
    rng = np.random.default_rng(SEED)
    module = planar if dim == 2 else spatial
    blocks = [(q, *module.select(q, rng)) for q in orders]
    near = spatial.NEAR_CORNER_ORDER
    if dim == 3 and near in orders:
        blocks.append((near, *spatial.near_corner_picks(near)))
    return blocks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dim", type=int, choices=(2, 3), required=True)
    parser.add_argument("--orders", default=",".join(map(str, ORDERS)))
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--acceptance", type=float, default=1e-16)
    parser.add_argument("--volumential-commit", default=None,
                        help="commit to record when run outside a git checkout")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if np.finfo(LD).eps > 1.1e-19:
        print("this generator needs 80-bit extended precision (np.longdouble)")
        return 2
    dim = args.dim
    if args.output is None:
        args.output = str(pathlib.Path(__file__).with_name(
            f"identity_biharmonic{dim}d_gradient_references.csv"))
    orders = [int(v) for v in args.orders.split(",")]
    jobs, meta = [], []
    for q, nodes, picks in selection(dim, orders):
        for pick in picks:
            jobs.append((q, nodes, pick[2], *spatial.resolutions(q, pick[2])))
            meta.append((q, *pick))
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        results = list(pool.map(compute_target, jobs))
    scale = dict.fromkeys(itertools.product(orders, range(dim)), 0.0)
    for (q, _case, _tgt, _x, modes, *_), (vals, _) in zip(
            meta, results, strict=True):
        for m in range(dim):
            scale[q, m] = max(scale[q, m],
                              *(abs(float(vals[m][md])) for md in modes))
    worst = 0.0
    rows = []
    for (q, case, tgt, x, modes, name, cv), (vals, err) in zip(
            meta, results, strict=True):
        nq = q**dim
        for md in modes:
            mode = int(np.ravel_multi_index(md, (q,) * dim))
            worst = max(worst, *(float(err[m][md]) / scale[q, m]
                                 for m in range(dim)))
            entry = case * nq * nq + mode * nq + tgt if case >= 0 else -1
            rows.append([q, case, *cv, tgt, *(repr(float(v)) for v in x), mode,
                         entry, name,
                         *(repr(float(vals[m][md])) for m in range(dim)),
                         f"{max(float(err[m][md]) for m in range(dim)):.3e}"])
    if worst > args.acceptance:
        print(f"refusing to write: resolution difference {worst:.3e} of the "
              f"component scale exceeds the acceptance {args.acceptance:.1e}")
        return 1
    here = pathlib.Path(__file__).resolve()
    sources = (here, pathlib.Path(planar.__file__), pathlib.Path(spatial.__file__))
    digests = [f"# sha256 {hashlib.sha256(p.read_bytes()).hexdigest()} {p.name}"
               for p in sources]
    commit = args.volumential_commit
    try:
        commit = commit or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here.parent,
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    kernel = "|x - y|^2 log|x - y| / (8 pi)" if dim == 2 else "-|x - y| / (8 pi)"
    axes = "xyz"[:dim]
    components = ", ".join(f"d{a}" for a in axes)
    header = [
        f"# Reference entries of {dim}D biharmonic gradient near-field tables, "
        "unit box.",
        f"# {components}: d/dx_k int_B l_mode(y) G(x - y) dy, B = [0, 1]^{dim},",
        f"# G = {kernel}, in binary64. Targets in the closed",
        "# box: cone decomposition from the target, exact t integral, graded",
        "# panels; outside: tree of tensor Gauss leaves; 80-bit extended precision",
        "# throughout. Resolutions, p = max(20, q + 14) Gauss nodes per panel",
        "# axis: closed box (p, grading from h) and (p + 8, from h/2), h the",
        "# distance of the edge or face; outside (p, leaf distance >= 1 width)",
        "# and (p + 8, >= 1.5 widths). error_estimate: the largest difference of",
        f"# the two over the components; acceptance {args.acceptance:.0e} of each "
        "component's",
        "# scale (its largest |value| at that order); "
        f"worst {worst:.2e}.",
        "# case_index -1: a point of the box's surface (no table entry).",
        *(["# case_index -2: a point next to the corner (0, 0, 0), every mode "
           "(no entry)."] if dim == 3 else []),
        *digests,
        f"# volumential commit (table geometry) {commit}",
        f"# numpy {np.__version__}, python {sys.version.split()[0]}, "
        f"volumential {importlib.metadata.version('volumential')}",
        f"# generated {datetime.date.today().isoformat()}, seed {SEED}",
    ]
    columns = ["q_order", "case_index", *(f"case_vec_{a}" for a in axes),
               "target_index", *(f"target_{a}" for a in axes), "mode_index",
               "entry_id", "orbit_class", *(f"d{a}" for a in axes),
               "error_estimate"]
    with open(args.output, "w") as fh:
        fh.write("\n".join(header) + "\n" + ",".join(columns) + "\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} entries; worst resolution difference {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
