# SPDX-License-Identifier: MIT
"""Generate high-precision reference integrals for the stress tables.

Writes ``stress2d_references.csv`` (``--dim 2``) or ``stress3d_references.csv``
(``--dim 3``) next to this file.  With ``d = x - y`` and ``r = |d|``, every
component of the stresses of Stokes flow and elasticity, of the first
derivatives of the Stokeslet and of the Kelvin displacement, and of the
biharmonic's third derivatives is a combination of ``d_k / r^dim`` and ``d_i
d_j d_k / r^(dim + 2)``.  The file has the integrals of these functions times a
source mode, ``int_B l_mode(y) ... dy`` over the unit box ``B``, for selected
table entries, so one file serves all of these kernels at every viscosity and
Poisson's ratio.  Volumential is used only for the table geometry; the
integrals are computed here by methods that share nothing with the identity
builder or the recipes:

* targets in the closed box ``B``: the cone decomposition with the target as
  apex, ``y = x + t (s - x)`` for ``s`` on an edge (2D) or face (3D) at
  distance ``h`` from ``x``, ``dy = t^(d-1) h dt dA``.  The functions are
  homogeneous of degree ``1 - d``, so the factor ``t^(d-1)`` cancels: with ``e
  = x - s`` the integrand is the function's value at ``e`` times the cardinal
  product, a polynomial in ``t``, and the ``t`` integral is exact.  The
  integrals converge absolutely; no principal value is taken.  The edge or
  face integral uses composite Gauss on panels graded geometrically toward the
  foot of the target;
* targets outside ``B``: composite tensor Gauss on the leaves of a quadtree
  or octree of ``B`` refined until every leaf is at least ``c`` of its widths
  from the target.

The extended-precision rules, the cardinals and the selection of the entries
are those of the generators of the gradient references, imported from the
files next to this one; their digests are recorded too.

Arithmetic is NumPy's 80-bit extended precision.  Each target's rows are
computed at two resolutions; the generator refuses to write unless they agree
within ``--acceptance`` of the order's scale of each function (its largest
reference magnitude at that order), and stores the largest
difference as the entry's error estimate.

Not collected by pytest.  Run with ``--dim 2`` and with ``--dim 3``::

    python test/reference_data/generate_stress_references.py --dim 2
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
import generate_identity_biharmonic_gradient_references as gradient
import generate_identity_laplace3d_gradient_references as spatial


LD = np.longdouble
ORDERS = gradient.ORDERS


def components(dim: int) -> list[tuple[int, ...]]:
    """The columns: ``(k,)`` for ``d_k / r^dim``, ``(i, j, k)`` for the others."""
    return [*((k,) for k in range(dim)),
            *itertools.combinations_with_replacement(range(dim), 3)]


def function(axes, d, r2):
    """The function named by *axes* at the offsets *d*, *r2* their square."""
    out = np.ones_like(r2)
    for axis in axes:
        out = out * d[axis]
    if len(axes) == 3:
        out = out / r2
    return out / (r2 if len(d) == 2 else r2 * np.sqrt(r2))


# {{{ the two integration methods


def closed_box_rows(x, card, q, p, start_factor):
    """Rows ``(n_components, q, ..., q)`` for *x* in the closed box, by cones."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    d = x.size
    columns = components(d)
    # a polynomial of degree d (q - 1) in t
    t, wt, _ = planar.log_weighted_rule(d * q + 3)
    out = np.zeros((len(columns),) + (q,) * d, dtype=LD)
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
                e = {k: np.full_like(da, x[k] - side), across[0]: -da}
                la = card.all(x[across[0]] + t[None, :] * da[:, None])  # (q, Na, nt)
                plain = np.einsum("aij,bj->bai", la, lk * wt)
                for m, axes in enumerate(columns):
                    block = h * (plain @ (function(axes, e, h * h + da * da) * wa))
                    out[m] += block if k == 0 else block.T
                continue
            da, db = offs[0][:, None], offs[1][None, :]
            e2 = h * h + da * da + db * db
            base = h * weights[0][:, None] * weights[1][None, :]
            e = {k: np.full_like(e2, x[k] - side), across[0]: -da, across[1]: -db}
            kernels = [function(axes, e, e2) * base for axes in columns]
            for it in range(t.size):
                la = card.all(x[across[0]] + t[it] * offs[0])
                lb = card.all(x[across[1]] + t[it] * offs[1])
                front = wt[it] * lk[:, it]
                for m, kernel in enumerate(kernels):
                    face = la @ kernel @ lb.T
                    block = front[:, None, None] * face[None, :, :]
                    out[m] += np.moveaxis(block, (0, 1, 2), (k, *across))
    return out


def exterior_rows(x, card, p, c):
    """Rows ``(n_components, q, ..., q)``, tensor Gauss on a tree toward *x*."""
    x = np.asarray(x, dtype=np.float64).astype(LD)
    d = x.size
    columns = components(d)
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
    out = np.zeros((len(columns),) + (q,) * d, dtype=LD)
    chunk = max(1, 1_000_000 // p**d)
    for start in range(0, len(leaves), chunk):
        part = leaves[start:start + chunk]
        lo = np.array([leaf[0] for leaf in part], dtype=LD)
        half = (np.array([leaf[1] for leaf in part], dtype=LD) - lo) / 2
        nodes = lo[:, :, None] + half[:, :, None] * (xg + 1)
        weights = half[:, :, None] * wg
        # x - y along axis ax, broadcast over the leaf's tensor grid
        offs = [(x[ax] - nodes[:, ax, :]).reshape(
            (len(part), *(p if j == ax else 1 for j in range(d))))
            for ax in range(d)]
        r2 = sum(o * o for o in offs)
        cw = [np.moveaxis(card.all(nodes[:, ax, :]), 0, 1) * weights[:, ax, None, :]
              for ax in range(d)]  # (L, q, p) each
        for m, axes in enumerate(columns):
            acc = function(axes, offs, r2)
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
    """The rows of one target and their resolution differences."""
    q, nodes, x, (p1, c1), (p2, c2) = args
    card = spatial.Cardinals(nodes)
    if bool(np.all((x >= 0) & (x <= 1))):
        v1 = closed_box_rows(x, card, q, p1, c1)
        v2 = closed_box_rows(x, card, q, p2, c2)
    else:
        v1 = exterior_rows(x, card, p1, c1)
        v2 = exterior_rows(x, card, p2, c2)
    return v2, np.abs(v2 - v1)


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
    columns = components(dim)
    if args.output is None:
        args.output = str(pathlib.Path(__file__).with_name(
            f"stress{dim}d_references.csv"))
    orders = [int(v) for v in args.orders.split(",")]
    jobs, meta = [], []
    for q, nodes, picks in gradient.selection(dim, orders):
        for pick in picks:
            jobs.append((q, nodes, pick[2], *spatial.resolutions(q, pick[2])))
            meta.append((q, *pick))
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        results = list(pool.map(compute_target, jobs))
    n_comp = len(columns)
    scale = dict.fromkeys(itertools.product(orders, range(n_comp)), 0.0)
    for (q, _case, _tgt, _x, modes, *_), (vals, _) in zip(
            meta, results, strict=True):
        for m in range(n_comp):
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
                                 for m in range(n_comp)))
            entry = case * nq * nq + mode * nq + tgt if case >= 0 else -1
            rows.append([q, case, *cv, tgt, *(repr(float(v)) for v in x), mode,
                         entry, name,
                         *(repr(float(vals[m][md])) for m in range(n_comp)),
                         f"{max(float(err[m][md]) for m in range(n_comp)):.3e}"])
    if worst > args.acceptance:
        print(f"refusing to write: resolution difference {worst:.3e} of the "
              f"function's scale exceeds the acceptance {args.acceptance:.1e}")
        return 1
    here = pathlib.Path(__file__).resolve()
    sources = (here, *(pathlib.Path(module.__file__)
                       for module in (gradient, planar, spatial)))
    digests = [f"# sha256 {hashlib.sha256(p.read_bytes()).hexdigest()} {p.name}"
               for p in sources]
    commit = args.volumential_commit
    try:
        commit = commit or subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here.parent,
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    axes = "xyz"[:dim]
    names = ["".join(axes[a] for a in column) for column in columns]
    header = [
        f"# Reference integrals for {dim}D stress near-field tables, unit box,",
        f"# int_B l_mode(y) f(x - y) dy, B = [0, 1]^{dim}, in binary64:",
        f"# {', '.join(names[:dim])}: f = d_k / |d|^{dim};",
        f"# {', '.join(names[dim:])}:",
        f"# f = d_i d_j d_k / |d|^{dim + 2},",
        "# with d = x - y, no scaling constants. Targets in the closed",
        "# box: cone decomposition from the target, exact t integral, graded",
        "# panels; outside: tree of tensor Gauss leaves; 80-bit extended precision",
        "# throughout. Resolutions, p = max(20, q + 14) Gauss nodes per panel",
        "# axis: closed box (p, grading from h) and (p + 8, from h/2), h the",
        "# distance of the edge or face; outside (p, leaf distance >= 1 width)",
        "# and (p + 8, >= 1.5 widths). error_estimate: the largest difference of",
        f"# the two over the functions; acceptance {args.acceptance:.0e} of each "
        "function's",
        "# scale (its largest |value| at that order); "
        f"worst {worst:.2e}.",
        "# case_index -1: a point of the box's surface (no table entry).",
        *(["# case_index -2: a point next to the corner (0, 0, 0), every mode "
           "(no entry)."] if dim == 3 else []),
        *digests,
        f"# volumential commit (table geometry) {commit}",
        f"# numpy {np.__version__}, python {sys.version.split()[0]}, "
        f"volumential {importlib.metadata.version('volumential')}",
        f"# generated {datetime.date.today().isoformat()}, seed {gradient.SEED}",
    ]
    fields = ["q_order", "case_index", *(f"case_vec_{a}" for a in axes),
              "target_index", *(f"target_{a}" for a in axes), "mode_index",
              "entry_id", "orbit_class", *names, "error_estimate"]
    with open(args.output, "w") as fh:
        fh.write("\n".join(header) + "\n" + ",".join(fields) + "\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"wrote {len(rows)} entries; worst resolution difference {worst:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
