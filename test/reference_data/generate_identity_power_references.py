# SPDX-License-Identifier: MIT
"""Generate high-precision reference entries of the pure-power near-field tables.

Writes ``identity_power3d_references.csv`` and ``identity_power2d_references.csv``
next to this file: selected entries ``int_B l_mode(y) k(|x - y|) dy`` of
:class:`~volumential.tables.table.NearFieldInteractionTable` for the unit source
box, for ``k = r^p``, ``p = -1, 1, ..., 9``, in 3D and ``k = r^p log r``, ``p = 0,
2, ..., 10``, in 2D.  One row holds one entry for every power.

The targets, modes, extended-precision Gauss rules and cardinal functions are
those of ``generate_identity_biharmonic3d_references.py`` and its 2D
counterpart, and so are the two methods, for a general power.  Neither reduces
the integral by homogeneity, and neither uses the identity builder:

* targets in the box or on its boundary: cones (triangles in 2D) from the target
  to the faces, ``y = x + t (f - x)``.  The kernel is ``t^p |f - x|^p`` (times
  ``log t + log |f - x|`` in 2D), so the ``t`` integral is one of a polynomial,
  with or without ``log t``, and exact; the face integral uses Gauss panels
  graded toward the target's foot;
* targets outside: tensor Gauss on the leaves of an octree (quadtree) refined
  toward the target.

Each entry is computed at two resolutions.  The generator refuses to write
unless they agree within ``--acceptance`` of the largest reference value of the
order and power.

Not collected by pytest.  Run::

    python test/reference_data/generate_identity_power_references.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np


HERE = pathlib.Path(__file__).resolve().parent
LD = np.longdouble
ORDERS = (3, 4, 8)
POWERS = {3: (-1, 1, 3, 5, 7, 9), 2: (0, 2, 4, 6, 8, 10)}


def _rules(dim: int) -> Any:
    """The generator of the biharmonic references, for its rules and targets."""
    path = HERE / f"generate_identity_biharmonic{dim}d_references.py"
    spec = importlib.util.spec_from_file_location(f"_biharmonic_{dim}d", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# {{{ targets in the box


def _axis_rule(gen, foot, start, p):
    """Nodes and weights on ``[0, 1]``, graded toward *foot*."""
    n_lo, w_lo = gen.composite_rule(gen.graded_panels(float(foot), start), p)
    n_hi, w_hi = gen.composite_rule(gen.graded_panels(float(1 - foot), start), p)
    return np.concatenate([foot - n_lo, foot + n_hi]), np.concatenate([w_lo, w_hi])


def interior_entries_3d(gen, x, modes, card, q, p, start_factor):
    """Cones from the target: shape ``(modes, powers)``."""
    powers = POWERS[3]
    # t^(2 + power) times a polynomial of degree 3 (q - 1)
    tg, tw = gen.gauss_ld((3 * q + max(powers)) // 2 + 2)
    t, wt = (tg + 1) / 2, tw / 2
    out = np.zeros((len(modes), len(powers)), dtype=LD)
    for k in range(3):
        a, b = [j for j in range(3) if j != k]
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            if h == 0:
                continue
            fa, wa = _axis_rule(gen, x[a], float(h) * start_factor, p)
            fb, wb = _axis_rule(gen, x[b], float(h) * start_factor, p)
            d2 = h * h + (fa[:, None] - x[a]) ** 2 + (fb[None, :] - x[b]) ** 2
            kern = h * wa[:, None] * wb[None, :] / np.sqrt(d2)  # power -1
            yk = x[k] + t * (side - x[k])
            ya = x[a] + t[None, :] * (fa[:, None] - x[a])
            yb = x[b] + t[None, :] * (fb[:, None] - x[b])
            basis = [(card(m[k], yk), card(m[a], ya), card(m[b], yb))
                     for m in modes]
            for ip, power in enumerate(powers):
                for im, (lk, la, lb) in enumerate(basis):
                    per_t = np.einsum("at,at->t", la, np.einsum(
                        "ab,bt->at", kern, lb))
                    out[im, ip] += np.sum(per_t * lk * t ** (2 + power) * wt)
                kern = kern * d2
    return out


def interior_entries_2d(gen, x, modes, card, q, p, start_factor):
    """Triangles from the target: shape ``(modes, powers)``."""
    powers = POWERS[2]
    # t^(1 + power) times a polynomial of degree 2 (q - 1), with log t
    t, wt, vt = gen.log_weighted_rule(2 * q + max(powers) + 1)
    out = np.zeros((len(modes), len(powers)), dtype=LD)
    for k in range(2):
        a = 1 - k
        for side in (LD(0), LD(1)):
            h = abs(side - x[k])
            if h == 0:
                continue
            s_a, ws = _axis_rule(gen, x[a], float(h) * start_factor, p)
            off_k, off_a = side - x[k], s_a - x[a]
            d2 = off_k * off_k + off_a * off_a
            yk = x[k] + t * off_k
            ya = x[a] + t[None, :] * off_a[:, None]
            for im, m in enumerate(modes):
                poly = card(m[a], ya) * card(m[k], yk)[None, :]
                for ip, power in enumerate(powers):
                    tp = t ** (1 + power)
                    val = poly @ (tp * vt) + np.log(d2) / 2 * (poly @ (tp * wt))
                    out[im, ip] += h * np.sum(ws * d2 ** (power // 2) * val)
    return out


# }}}


# {{{ targets outside the box


def exterior_entries(gen, dim, x, modes, card, p, c):
    """Tensor Gauss on leaves refined toward the target."""
    powers = POWERS[dim]
    leaves, stack = [], [(np.zeros(dim, dtype=LD), LD(1))]
    while stack:
        lo, width = stack.pop()
        gap = np.maximum(0, np.maximum(lo - x, x - lo - width))
        if np.sqrt(np.sum(gap**2)) >= c * width:
            leaves.append((lo, width))
            continue
        for corner in np.ndindex(*(2,) * dim):
            stack.append((lo + np.array(corner) * width / 2, width / 2))
    xg, wg = gen.gauss_ld(p)
    parts = []
    for lo, width in leaves:
        axes = [lo[k] + width / 2 * (xg + 1) for k in range(dim)]
        r2 = np.zeros((), dtype=LD)
        for k in range(dim):
            r2 = np.add.outer(r2, (axes[k] - x[k]) ** 2)
        kern = 1 / np.sqrt(r2) if dim == 3 else np.log(r2) / 2
        basis = [[card(m[k], axes[k]) * wg * width / 2 for k in range(dim)]
                 for m in modes]
        part = np.empty((len(modes), len(powers)), dtype=LD)
        for ip in range(len(powers)):
            for im, factors in enumerate(basis):
                acc = kern
                for factor in reversed(factors):
                    acc = acc @ factor
                part[im, ip] = acc
            kern = kern * r2
        parts.append(part)
    # summed by increasing size
    stacked = np.stack(parts)
    return np.sum(np.take_along_axis(
        stacked, np.argsort(np.abs(stacked), axis=0), axis=0), axis=0)


# }}}


def compute_target(args):
    """All modes and powers of one target, and the difference of two resolutions."""
    dim, q, nodes, x, modes = args
    gen = _rules(dim)
    card = gen.Cardinals(nodes)
    point = np.asarray(x, dtype=np.float64).astype(LD)
    p = max(20, q + 14)
    if np.all((point >= 0) & (point <= 1)):
        interior = interior_entries_3d if dim == 3 else interior_entries_2d
        values = [interior(gen, point, modes, card, q, p + extra, start)
                  for extra, start in ((0, 1.0), (8, 0.5))]
    else:
        values = [exterior_entries(gen, dim, point, modes, card, p + extra, c)
                  for extra, c in ((0, 1.0), (8, 1.5))]
    return values[1], np.abs(values[1] - values[0])


def generate(dim: int, processes: int, acceptance: float) -> None:
    """Write the file of one dimension."""
    gen = _rules(dim)
    rng = np.random.default_rng(gen.SEED)
    jobs, meta = [], []
    for q in ORDERS:
        nodes, picks = gen.select(q, rng)
        for case, tgt, x, modes, name, _vec in picks:
            jobs.append((dim, q, nodes, x, modes))
            meta.append((q, case, tgt, x, modes, name))
    with ProcessPoolExecutor(max_workers=processes) as pool:
        results = list(pool.map(compute_target, jobs))
    worst = 0.0
    for q in ORDERS:
        mine = [r for r, m in zip(results, meta, strict=True) if m[0] == q]
        scale = np.max(np.abs(np.concatenate([v for v, _ in mine])), axis=0)
        error = np.max(np.concatenate([e for _, e in mine]), axis=0) / scale
        print(f"{dim}D q = {q}: resolution differences "
              + " ".join(f"{float(e):.1e}" for e in error))
        worst = max(worst, float(np.max(error)))
    if worst > acceptance:
        raise SystemExit(f"refusing to write: resolution difference {worst:.3e} "
                         f"exceeds the acceptance {acceptance:.1e}")
    names = [f"Power{p}" if dim == 3 else f"PowerLog{p}" for p in POWERS[dim]]
    digest = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    path = HERE / f"identity_power{dim}d_references.csv"
    count = 0
    with open(path, "w") as fh:
        fh.write(
            f"# Entries of the {dim}D near-field tables of r^p"
            f"{' log r' if dim == 2 else ''}, unit source box, binary64.\n"
            "# One column per kernel; case_index -1: a target on the boundary of\n"
            "# the box that is not a table entry.  80-bit arithmetic.\n"
            "# Largest difference of two resolutions over the largest value of the\n"
            f"# order and power: {worst:.1e}.\n"
            f"# generator sha256 {digest}\n"
            + ",".join(["q_order", "case_index", "target_index",
                        *(f"target_{c}" for c in "xyz"[:dim]), "mode_index",
                        "orbit_class", *names]) + "\n")
        for (q, case, tgt, x, modes, name), (values, _) in zip(
                meta, results, strict=True):
            for mode, row in zip(modes, values, strict=True):
                index = int(np.ravel_multi_index(mode, (q,) * dim))
                fh.write(",".join(
                    [str(q), str(case), str(tgt), *(repr(float(c)) for c in x),
                     str(index), name, *(repr(float(v)) for v in row)]) + "\n")
                count += 1
    print(f"wrote {count} rows")


def main() -> int:
    """Write both files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--acceptance", type=float, default=1e-16)
    parser.add_argument("--dims", type=int, nargs="+", default=[2, 3])
    args = parser.parse_args()
    if np.finfo(LD).eps > 1.1e-19:
        print("this generator needs 80-bit extended precision (np.longdouble)")
        return 2
    for dim in args.dims:
        generate(dim, args.processes, args.acceptance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
