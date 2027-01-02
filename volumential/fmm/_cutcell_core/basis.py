# SPDX-License-Identifier: MIT
"""Shared 3D Legendre/monomial bases, quadrature caches, and LSQ primitives."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leg2poly, leggauss, legvander
from scipy import linalg as sla
from scipy.linalg import blas as sblas
from scipy.ndimage import label as _ndimage_label

from volumential.mesh import _uniform_boxes as _ub


def _ro(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


_UNIT_ROUNDING, _DEFAULT_SIDEWAYS_MISS_LIMIT = 2.0**-53, 1.0e-13
_FIT_TOLERANCE, _MAX_NOISE_GAIN, _MIN_FIT_NODES = 1.0e-8, 10.0, 240
_MIN_SINGULAR_RATIO, _LENDER_SEARCH_LIMIT = 1.0e-10, 3.0e-2
_OVERSAMPLED_M_CALL, _OVERSAMPLED_TEST_KH = 2048, 1.5
_OVERSAMPLED_SLACK, _OVERSAMPLED_MIN_PIECE_POINTS = 3.0, 1024
_DEFAULT_PANEL_KAPPA, _DEFAULT_PANEL_EPS, _DEFAULT_PANEL_C = 4.8418e-4, 1e-10, 0.03
_FULL_LEAF_NOISE_UNIT = (
    math.sqrt((3 / (4 * math.pi)) ** (1 / 3) / (4 * math.pi))
    * (float(_ub.W.max()) / 2) ** 1.5
)
_g16 = leggauss(16)[0]
_DIRECT_EXTRA_1D = _ro(np.concatenate(
    [[-1.0], (0.5 * (_g16[1:] + _g16[:-1]))[[1, 4, 6, 8, 10, 13]], [1.0]]
))
_LEG_VANDER_8_INV = _ro(np.linalg.inv(legvander(_ub.X, _ub.Q - 1)))
_FACE_END_LAGRANGE_8 = _ro(legvander([-1.0, 1.0], _ub.Q - 1) @ _LEG_VANDER_8_INV)
_s4 = np.array([0, 2, 5, 7], np.int64)
_SUB_NODES_64_IDX = _ro(
    (_s4[:, None, None] * 64 + _s4[None, :, None] * 8 + _s4[None, None, :]).ravel()
)
_NEIGHBOR_OFFSETS_26 = _ro(np.array([
    (x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)
    if x or y or z
], np.int64))
_CUBE_FACE_FRAMES = _ro(np.array([np.stack(f, 1) for f in (
    ([0, 1, 0], [0, 0, 1], [1, 0, 0]), ([0, 0, 1], [0, 1, 0], [-1, 0, 0]),
    ([0, 0, 1], [1, 0, 0], [0, 1, 0]), ([1, 0, 0], [0, 0, 1], [0, -1, 0]),
    ([1, 0, 0], [0, 1, 0], [0, 0, 1]), ([0, 1, 0], [1, 0, 0], [0, 0, -1]),
)], np.float64))
_u5 = np.linspace(0.0, 1.0, 5, dtype=np.float64)
_UNIT_5_UF, _UNIT_5_VF = (
    _ro(g.ravel()) for g in np.meshgrid(_u5, _u5, indexing="ij")
)
_DEG_N_L = _ro(np.array([(d + 1) * (d + 2) // 2 for d in range(13)], np.int64))
_DEG_NB = _ro(np.cumsum(_DEG_N_L))
_DEG_OFFS = _ro(np.concatenate([[0], _DEG_NB[:-1]]))

try:
    import threadpoolctl as _tpc  # type: ignore[import-not-found]
except Exception:
    _tpc = None


@contextlib.contextmanager
def _single_thread_blas() -> Iterator[None]:
    if _tpc is not None:
        with _tpc.threadpool_limits(limits=1, user_api="blas"):
            yield
        return
    yield


def _f64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i64(arr: Any) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.int64)


def _grid_3d(a: np.ndarray) -> np.ndarray:
    return np.stack([g.ravel() for g in np.meshgrid(a, a, a, indexing="ij")], 1)


def _box_dist(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.maximum(np.maximum(lo - pts, 0.0), pts - hi), axis=-1)


def _apply_mode3(mat: np.ndarray, ten: np.ndarray) -> np.ndarray:
    return np.einsum("ia,jb,kc,abc->ijk", mat, mat, mat, ten, optimize=True)


def _map_parallel(fn, items: Any, workers: int, min_items: int = 5):
    if int(workers) > 1 and len(items) >= min_items:
        with _single_thread_blas(), ThreadPoolExecutor(int(workers)) as pool:
            return list(pool.map(fn, items))
    return [fn(x) for x in items]


def _compile_stage_bundle(
    state: dict[str, Any], lock: Any, loopty_mod: Any, native_ok: bool,
    schedules_fn: Callable[[], dict[str, Any]], bundle_name: str,
    *, require_scratch: bool = False,
) -> dict[str, Any] | None:
    if not state["attempted"]:
        with lock:
            if not state["attempted"]:
                sb = getattr(loopty_mod, "StageBundle", None)
                has_sc = getattr(loopty_mod, "local_scratch", None) is not None
                if native_ok and sb is not None and (not require_scratch or has_sc):
                    scheds = schedules_fn()
                    comp = sb(scheds, name=bundle_name, openmp=True).compile()
                    state["stages"] = {k: comp[k] for k in scheds}
                state["attempted"] = True
    return state["stages"]


def _select_connected_component_3d(
    used: np.ndarray, act_rows: np.ndarray, own_row: int,
    x_axes: Sequence[np.ndarray], centroid: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    lbl = _ndimage_label(used, np.ones((3, 3, 3), np.int8))
    assert isinstance(lbl, tuple)
    parts, n_p = np.asarray(lbl[0], np.int64), int(lbl[1])
    if n_p <= 1:
        return parts, 1, n_p
    own = np.bincount(parts[used & (act_rows == own_row)], minlength=n_p + 1)[1:]
    if own.any():
        return parts, 1 + int(np.argmax(own)), n_p
    ii, jj, kk = np.nonzero(used)
    xyz = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], 1)
    best = int(np.argmin(np.sum((xyz - centroid[None]) ** 2, 1)))
    return parts, int(parts[ii[best], jj[best], kk[best]]), n_p


def _classify_box_batch(lo_b, h_b, has_wall_b, eval_fn, lat_9):
    nb = len(lo_b)
    hv = np.asarray(h_b, float)[:, None, None] if np.ndim(h_b) > 0 else float(h_b)
    dn = eval_fn((lo_b[:, None] + hv * _ub.BOX_NODES[None]).reshape(-1, 3))
    dn = dn.reshape(nb, _ub.NODES_PER_BOX)
    dl = eval_fn((lo_b[:, None] + hv * lat_9[None]).reshape(-1, 3)).reshape(nb, -1)
    mn, mx = np.minimum(dn.min(1), dl.min(1)), np.maximum(dn.max(1), dl.max(1))
    cls = np.where(has_wall_b | ((mn < 0) & (mx > 0)), 1, np.where(mx > 0, 2, 0))
    return dn >= 0.0, cls.astype(np.int8), float(np.max(dn))


@lru_cache(maxsize=64)
def _cached_leggauss(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = leggauss(int(n))
    return _ro(x), _ro(w)


def _gl_cube_3d(n: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = _cached_leggauss(n)
    return _grid_3d(t), np.einsum("i,j,k->ijk", w, w, w).ravel()


def _composite_gl(edges, n_per: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = _cached_leggauss(n_per)
    e = np.asarray(edges, float)
    hw = 0.5 * (e[1:] - e[:-1])[:, None]
    return (e[:-1, None] + hw * (t[None] + 1.0)).ravel(), (hw * w[None]).ravel()


def _orthonormal_frame_from_normal(normal: np.ndarray) -> np.ndarray:
    e0 = np.asarray(normal, float)
    e0 = e0 / max(float(np.linalg.norm(e0)), 1e-30)
    e1 = np.cross(e0, [0.0, 0.0, 1.0] if abs(e0[2]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= float(np.linalg.norm(e1))
    return np.column_stack([e0, e1, np.cross(e0, e1)])


def _rotation_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    n = np.asarray(axis, float)
    if (norm := float(np.linalg.norm(n))) == 0.0:
        return np.eye(3)
    n /= norm
    k = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    s, c2 = math.sin(angle), 2.0 * math.sin(0.5 * angle) ** 2
    return np.eye(3) + s * k + c2 * (k @ k)


@lru_cache(maxsize=32)
def _total_degree_exponents(degree: int) -> np.ndarray:
    return _ro(np.asarray([
        (i, j, tot - i - j) for tot in range(degree + 1)
        for i in range(tot, -1, -1) for j in range(tot - i, -1, -1)
    ], np.int64))


@lru_cache(maxsize=32)
def _basis_exponents(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ijk = _total_degree_exponents(int(degree))
    return ijk, _ro(np.sqrt(np.prod(2.0 * ijk + 1.0, 1))), _ro(ijk.sum(1))


def _eval_orthonormal_legendre_3d(xi: np.ndarray, degree: int) -> np.ndarray:
    ijk, norms, _ = _basis_exponents(int(degree))
    vx, vy, vz = (legvander(xi[:, a], degree) for a in range(3))
    out = vx[:, ijk[:, 0]] * vy[:, ijk[:, 1]] * vz[:, ijk[:, 2]]
    out *= (norms * (8.0**-0.5))[None]
    return out


@lru_cache(maxsize=32)
def _legendre_to_monomial_1d(degree: int) -> np.ndarray:
    mat = np.zeros((degree + 1, degree + 1), float)
    for n in range(degree + 1):
        cl = np.zeros(n + 1)
        cl[n] = math.sqrt((2 * n + 1) / 2.0)
        mat[: n + 1, n] = leg2poly(cl)
    return _ro(mat)


@lru_cache(maxsize=32)
def _cheb_grid_3d(degree: int) -> tuple[np.ndarray, np.ndarray]:
    if degree == 0:
        return _ro(np.zeros((1, 3))), _ro(np.ones((1, 1)))
    nd = np.cos(np.pi * np.arange(degree + 1, dtype=float) / degree)
    iv = np.linalg.inv(np.vander(nd, N=degree + 1, increasing=True))
    return _ro(_grid_3d(nd)), _ro(iv)


def _cheb_vals_to_monomial_3d(vals, inv_v, degree: int) -> np.ndarray:
    c = _apply_mode3(inv_v, vals.reshape((degree + 1,) * 3))
    return np.where(np.indices((degree + 1,) * 3).sum(0) <= degree, c, 0.0)


def _eval_monomial_3d(coeffs: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p, sh = np.atleast_2d(np.asarray(pts, float)), coeffs.shape
    pv = [np.vander(p[:, a], N=d, increasing=True) for a, d in enumerate(sh)]
    return np.einsum("ni,nj,nk,ijk->n", *pv, coeffs, optimize=True)


def _eval_monomial_3d_val_and_grad(coeffs: np.ndarray, pts: np.ndarray):
    p, sh = np.atleast_2d(np.asarray(pts, float)), coeffs.shape
    pv = [np.vander(p[:, a], N=d, increasing=True) for a, d in enumerate(sh)]
    dpv = [
        np.pad(m[:, :-1] * np.arange(1, d, dtype=float), ((0, 0), (1, 0)))
        if d > 1 else np.zeros_like(m)
        for m, d in zip(pv, sh, strict=True)
    ]
    tx = np.einsum("ni,ijk->njk", pv[0], coeffs)
    txz = np.einsum("njk,nk->nj", tx, pv[2])
    g = np.stack([
        np.einsum("ni,nj,nk,ijk->n", dpv[0], pv[1], pv[2], coeffs, optimize=True),
        np.sum(txz * dpv[1], 1),
        np.einsum("njk,nj,nk->n", tx, pv[1], dpv[2], optimize=True),
    ], 1)
    return np.sum(txz * pv[1], 1), g


def _laplacian_monomial(coeffs: np.ndarray) -> np.ndarray:
    out = np.zeros_like(coeffs)
    for ax, d in enumerate(coeffs.shape):
        if d >= 3:
            w = np.arange(2, d, dtype=float) * np.arange(1, d - 1, dtype=float)
            lo = tuple(slice(None, -2) if i == ax else slice(None) for i in range(3))
            hi = tuple(slice(2, None) if i == ax else slice(None) for i in range(3))
            sh = [d - 2 if i == ax else 1 for i in range(3)]
            out[lo] += coeffs[hi] * w.reshape(sh)
    return out


def _mul_r2_same_shape(coeffs: np.ndarray) -> np.ndarray:
    out = np.zeros(tuple(d + 2 for d in coeffs.shape), dtype=coeffs.dtype)
    out[2:, :-2, :-2] += coeffs
    out[:-2, 2:, :-2] += coeffs
    out[:-2, :-2, 2:] += coeffs
    return out


def _recenter_and_rotate_monomial(
    coeffs, old_center, old_halfwidth: float, new_center, new_halfwidth: float,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    deg = coeffs.shape[0] - 1
    cs, iv = _cheb_grid_3d(deg)
    rot = np.eye(3) if rotation is None else rotation
    phys = new_center[None] + float(new_halfwidth) * (cs @ rot.T)
    vals = _eval_monomial_3d(coeffs, (phys - old_center[None]) / old_halfwidth)
    return _cheb_vals_to_monomial_3d(vals, iv, deg)


_fi = np.arange(48, dtype=float) + 0.5
_fz, _fa = _fi / 48.0, math.pi * (1.0 + math.sqrt(5.0)) * _fi
_fr = np.sqrt(np.maximum(1.0 - _fz * _fz, 0.0))
_TEST_DIRECTIONS = _ro(np.stack([_fr * np.cos(_fa), _fr * np.sin(_fa), _fz], 1))
_gp = 0.5 * (1.0 + math.sqrt(5.0))
_r12 = np.array([
    [0, 1, _gp], [0, -1, _gp], [1, _gp, 0], [-1, _gp, 0], [_gp, 0, 1],
    [-_gp, 0, 1], [1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1],
    [0, _gp, 1 / _gp], [1 / _gp, 0, _gp],
], float)
_TEST_DIRECTIONS_12 = _ro(_r12 / np.linalg.norm(_r12, axis=1, keepdims=True))


def select_order_adaptive_params(tol: float) -> tuple[int, int, bool]:
    """Map tolerance *tol* to ``(max_degree, cut_cell_samples, allow_corr)``."""
    if not math.isfinite(t := float(tol)) or t <= 0.0:
        raise ValueError(f"tol must be a positive finite float, got {tol!r}")
    return (7, 450, False) if t >= 1e-6 else (
        (9, 800, True) if t >= 1e-9 else (11, _OVERSAMPLED_M_CALL, True)
    )


def roberts_r3_sequence(n_samples: int) -> np.ndarray:
    """Return *n_samples* Roberts (2018) :math:`R_3` quasi-random points."""
    if (m := int(n_samples)) <= 0:
        raise ValueError("n_samples must be positive")
    a = 1.2207440846057596 ** (-np.arange(1.0, 4.0))
    return np.mod(0.5 + np.arange(1.0, m + 1.0)[:, None] * a, 1.0)


def candidate_box_schedule(
    *, oversampled: bool = False, max_degree: int | None = None
) -> tuple[tuple[tuple[float, float, float], int], ...]:
    """Return the ordered candidate-box schedule ``((a, b, c), degree)``."""
    if max_degree is not None:
        if not 3 <= (dc := int(max_degree)) <= 12:
            raise ValueError(f"max_degree must be in [3, 12], got {max_degree!r}")
        dl = max(3, dc - 1)
        return tuple(dict.fromkeys(((s, s, s), d) for s, d in (
            (1.25, dc), (1.25, dl), (1.375, dc), (1.5, dc), (1.5, dl), (1.75, dc),
            (2.0, dc), (2.5, dc),
        ))) if oversampled else tuple(
            (s, min(d, dc)) for s, d in candidate_box_schedule()
        )
    d9 = sorted([
        (1.5, 1.5, 1.5), *((s, 1.5, 1.5) for s in (1.625, 1.75, 2.0, 2.5)),
        *((s, s, 1.5) for s in (1.75, 2.0)),
        *((s, s, s) for s in (1.75, 2.0, 2.5, 3.0)),
    ], key=lambda s: round(math.prod(s), 12))
    hi = sorted([
        ((2.5, 1.5, 1.5), 11), ((3.0, 1.5, 1.5), 11), ((3.0, 2.0, 2.0), 11),
        ((3.0, 2.5, 2.5), 11), ((2.5, 2.5, 2.5), 11), ((3.0, 3.0, 3.0), 11),
        ((3.5, 2.5, 2.5), 12),
    ], key=lambda it: round(math.prod(it[0]) * math.comb(it[1] + 3, 3), 12))
    base = tuple([(s, 9) for s in d9] + hi)
    return base if not oversampled else tuple(((s, s, s), d) for s, d in (
        (1.25, 11), (1.25, 10), (1.375, 11), (1.5, 11), (1.5, 10), (1.75, 11),
        (2.0, 11), (1.5, 9),
    )) + base


_CANDIDATE_SCHEDULE = candidate_box_schedule()
_OVERSAMPLED_CANDIDATE_SCHEDULE = candidate_box_schedule(oversampled=True)


def eval_legendre_product_basis(
    points: np.ndarray, box_lower: np.ndarray, box_upper: np.ndarray, degree: int,
) -> np.ndarray:
    """Evaluate total-degree ``<= degree`` normalized 3D Legendre products."""
    pts = np.atleast_2d(np.asarray(points, float))
    lo, hi = np.asarray(box_lower, float), np.asarray(box_upper, float)
    if ((span := hi - lo) <= 0.0).any():
        raise ValueError("box_upper must exceed box_lower on all axes")
    return _eval_orthonormal_legendre_3d(
        (2.0 * pts - (lo + hi)[None]) / span[None], degree
    ) * math.sqrt(8.0)


def _leaf_box_legvander(llo, h: float, blo, bhi, deg: int) -> list[np.ndarray]:
    u = _ub.UNIT_NODES
    return [
        legvander(
            (2 * (llo[a] + h * u) - blo[a] - bhi[a]) / (bhi[a] - blo[a]), deg
        )
        for a in range(3)
    ]


def _eval_interpolated_basis_on_leaf(
    points, leaf_lower, leaf_h: float, box_lower, box_upper, degree: int
) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros((0, int(_DEG_NB[degree])), float)
    ijk, norms, _ = _basis_exponents(int(degree))
    l3 = _leaf_lagrange_1d(leaf_lower, leaf_h, pts)
    ax = _leaf_box_legvander(leaf_lower, leaf_h, box_lower, box_upper, degree)
    p3 = [l3[a] @ ax[a] for a in range(3)]
    return p3[0][:, ijk[:, 0]] * p3[1][:, ijk[:, 1]] * p3[2][:, ijk[:, 2]] * norms


def _eval_poly_on_leaf_nodes(
    coeffs, degree: int, box_lower, box_upper, leaf_lower, leaf_h: float
) -> np.ndarray:
    ijk, norms, _ = _basis_exponents(degree)
    n1, q = degree + 1, _ub.Q
    ten = np.zeros((n1, n1, n1), float)
    ten[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = np.asarray(coeffs[: len(ijk)]) * norms
    v0, v1, v2 = _leaf_box_legvander(
        leaf_lower, leaf_h, box_lower, box_upper, degree
    )
    t1 = ((v0 @ ten.reshape(n1, n1 * n1)).reshape(q * n1, n1) @ v2.T).reshape(
        q, n1, q
    )
    return np.matmul(v1[None, :, :], t1).ravel()


def _lagrange_matrix_1d(src_nodes, dst_nodes) -> np.ndarray:
    s, t = np.asarray(src_nodes, float), np.asarray(dst_nodes, float)
    w = np.array([1.0 / np.prod(s[i] - np.delete(s, i)) for i in range(len(s))])
    diff = t[:, None] - s[None]
    ex = np.abs(diff) < 1e-15
    mat = w[None] / np.where(ex, 1.0, diff)
    mat /= mat.sum(axis=1, keepdims=True)
    if (hit := ex.any(axis=1)).any():
        mat[hit] = ex[hit].astype(float)
    return mat


def _rho_bernstein(q: np.ndarray | float) -> np.ndarray:
    qa = np.asarray(q, float)
    return qa + np.sqrt(1.0 + qa * qa)


def _leaf_lagrange_1d(leaf_lower, leaf_h: float, pts):
    t = 2.0 * (pts - np.asarray(leaf_lower, float)[None]) / float(leaf_h) - 1.0
    return tuple(legvander(t[:, a], _ub.Q - 1) @ _LEG_VANDER_8_INV for a in range(3))


def _leaf_interpolation_matrix(leaf_lower, leaf_h: float, points) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros((0, _ub.NODES_PER_BOX), float)
    lx, ly, lz = _leaf_lagrange_1d(leaf_lower, leaf_h, pts)
    return (
        lx[:, :, None, None] * ly[:, None, :, None] * lz[:, None, None, :]
    ).reshape(len(pts), -1)


def _interp_leaf_nodes_to_points(node_values, leaf_lower, leaf_h: float, points):
    pts = np.atleast_2d(np.asarray(points, float))
    if len(pts) == 0:
        return np.zeros(0, float)
    lx, ly, lz = _leaf_lagrange_1d(leaf_lower, leaf_h, pts)
    q = _ub.Q
    t1 = (lx @ np.asarray(node_values, float).reshape(q, q * q)).reshape(-1, q, q)
    return np.sum(np.sum(t1 * ly[:, :, None], axis=1) * lz, axis=1)


def _estimate_inner_leaf_eta(f_inner: np.ndarray, h: float) -> float:
    if len(f_inner) == 0:
        return 0.0
    q = _ub.Q
    pr = legvander(_ub.X, q - 1).T * _ub.W[None] * (np.arange(q)[:, None] + 0.5)
    c3 = np.einsum(
        "ai,bj,ck,lijk->labc", pr, pr, pr, f_inner.reshape(-1, q, q, q),
        optimize=True,
    )
    ig, jg, kg = np.ix_(np.arange(q), np.arange(q), np.arange(q))
    tail = (ig + jg + kg) >= 7
    nf = np.sqrt(8.0 / ((2 * ig + 1) * (2 * jg + 1) * (2 * kg + 1)))
    tl2 = np.sqrt(np.sum((c3[:, tail] * nf[tail][None]) ** 2, 1)) * (0.5 * h) ** 1.5
    wb = math.sqrt(((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0) * h) / (4.0 * math.pi))
    return float(np.max(wb * tl2))


@lru_cache(maxsize=64)
def _double_zero_potential_scale(kl: float) -> float:
    x = np.linspace(-1.0, 1.0, 801)
    w = np.cos(kl * x[:, None] + np.arange(16, dtype=float) * (math.pi / 16.0))
    return float(np.min(np.max(np.abs(((1.0 - x * x) ** 2)[:, None] * w), 0)))


def _eval_test_family(
    piece: Any, points: np.ndarray, wavenumber: float, body_scale: float,
    directions: np.ndarray = _TEST_DIRECTIONS, *, center: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pts, k = np.asarray(points, float), float(wavenumber)
    cen = piece.leaf_lower + 0.5 * piece.leaf_h if center is None else center
    tc = k * ((pts - cen[None]) @ directions.T)
    ep = np.exp(np.clip(tc, -40.0, 40.0))
    fam1 = (k * k) * np.concatenate([np.cos(tc), np.sin(tc), ep, 1.0 / ep], 1)
    v, n = pts - piece.foot[None], piece.normal
    nv, sv = v @ n, v @ piece.shape
    ls = max(float(body_scale), 0.5 * getattr(piece, "leaf_h", 0.0))
    il = 1.0 / ls
    phi = -2 * il * nv - np.sum(v * sv, 1) * il - (nv * il) ** 2
    gphi = -2 * il * (n[None] + sv) - (2 * il * il) * nv[:, None] * n
    lphi = -2 * il * float(np.trace(piece.shape)) - 2 * il * il
    at = (2 * np.sum(gphi * gphi, 1) + 2 * phi * lphi - (k * phi) ** 2)[:, None]
    bt = (4 * k * phi)[:, None] * (gphi @ directions.T)
    tf = k * (v @ directions.T)
    cf, sf = np.cos(tf), np.sin(tf)
    us = _double_zero_potential_scale(round(k * ls, 10))
    return fam1, np.concatenate([sf * bt - cf * at, -(sf * at + cf * bt)], 1) / us


def _candidate_box_bounds_core(
    normal, reaches, extent, leaf_lower, leaf_h: float, sides_in_h
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.abs(normal), kind="stable")
    lens, lo, hi = np.empty(3), np.empty(3), np.empty(3)
    lens[order] = np.asarray(sides_in_h, float) * float(leaf_h)
    for a in range(3):
        rl, rh = bool(reaches[a, 0]), bool(reaches[a, 1])
        if rl == rh:
            mid = leaf_lower[a] + 0.5 * leaf_h if rl else 0.5 * extent[a].sum()
            lo[a], hi[a] = mid - 0.5 * lens[a], mid + 0.5 * lens[a]
        else:
            lo[a], hi[a] = (
                (extent[a, 1] - lens[a], extent[a, 1]) if rl
                else (extent[a, 0], extent[a, 0] + lens[a])
            )
    return lo, hi


def _family_error_from_sq(sq1, sq2, n_dirs: int):
    return (
        np.concatenate([sq1[:n_dirs] + sq1[n_dirs : 2 * n_dirs], sq1[2 * n_dirs :]]),
        sq2[:n_dirs] + sq2[n_dirs:],
    )


_DTPSV: Callable[..., np.ndarray] = sblas.get_blas_funcs(("tpsv",), dtype=float)[0]
_DTRCON: Callable[..., tuple[float, int]] = sla.lapack.get_lapack_funcs(
    ("trcon",), dtype=float
)[0]


def _dsyrk_gram(a_mat: np.ndarray, *, trans: int = 1) -> np.ndarray:
    return a_mat.T @ a_mat if trans == 1 else a_mat @ a_mat.T


def _sym_largest_eig(gram: np.ndarray, *, max_steps: int = 28) -> float:
    _ = max_steps
    if (n := int(gram.shape[0])) == 0:
        return 0.0
    ev = sla.eigh(
        gram, eigvals_only=True, subset_by_index=[n - 1, n - 1], check_finite=False
    )[0]
    return max(float(ev), 0.0)


@lru_cache(maxsize=16)
def _tril_indices_cached(nb: int) -> tuple[np.ndarray, np.ndarray]:
    return np.tril_indices(int(nb))


def _pack_upper_tri(r_mat: np.ndarray) -> np.ndarray:
    return _f64(r_mat.T[_tril_indices_cached(int(r_mat.shape[0]))])


def _unpack_upper_tri(packed: np.ndarray, nb: int) -> np.ndarray:
    out = np.zeros((nb, nb), float)
    out.T[_tril_indices_cached(nb)] = packed
    return out


def _qr_svd_factor(a_mat: np.ndarray, reg_tol: float):
    n_pts, n_cols = a_mat.shape
    if n_pts >= n_cols:
        qm, rm = np.linalg.qr(a_mat, mode="reduced")
        ur, sv, vt = np.linalg.svd(rm, full_matrices=False)
        ul = qm @ ur
        smin = float(sv[-1]) if len(sv) == n_cols else 0.0
        cond = float(sv[0] / smin) if (len(sv) and smin > 0.0) else float("inf")
    else:
        ul, sv, vt = np.linalg.svd(a_mat, full_matrices=False)
        cond = float("inf")
    smax = float(sv[0]) if len(sv) else 0.0
    inv_s = np.where(sv > reg_tol * smax, 1.0 / np.maximum(sv, 1e-300), 0.0)
    return ul, sv, vt, inv_s, cond


def _solve_qr_svd_lsq(
    a_mat: np.ndarray, rhs: np.ndarray, reg_tol: float
) -> tuple[np.ndarray, float]:
    ul, _, vt, inv_s, cond = _qr_svd_factor(a_mat, reg_tol)
    return vt.T @ (inv_s * (ul.T @ rhs)), cond


def _factor_design(design: np.ndarray, *, allow_no_q: bool = True):
    try:
        r1 = sla.cholesky(_dsyrk_gram(design), lower=False, check_finite=False)
        dr1 = np.abs(np.diag(r1))
        drat = float(dr1.min()) / max(float(dr1.max()), 1e-300)
        if allow_no_q and drat > 1e-4:
            rc, info = _DTRCON(r1, norm="1", uplo="U", diag="N")
            if info == 0 and float(rc) > 1e-4:
                return None, r1, float(rc)
        if drat > 3e-6:
            kw = {"lower": True, "check_finite": False, "overwrite_b": True}
            q1t = sla.solve_triangular(r1.T, _f64(design.T), **kw)
            r2 = sla.cholesky(_dsyrk_gram(q1t.T), lower=False, check_finite=False)
            if float(np.max(np.abs(np.triu(r2) - np.eye(len(r2))))) < 1e-3:
                return sla.solve_triangular(r2.T, q1t, **kw).T, r2 @ r1, drat
    except np.linalg.LinAlgError:
        pass
    qm, rm = np.linalg.qr(design, mode="reduced")
    rc, info = _DTRCON(rm, norm="1", uplo="U", diag="N")
    if info == 0 and float(rc) > 20.0 * _MIN_SINGULAR_RATIO:
        return qm, rm, float(rc)
    sv = sla.svdvals(rm, check_finite=False)
    rat = float(sv[-1] / max(float(sv[0]), 1e-300))
    return None if rat < _MIN_SINGULAR_RATIO else (qm, rm, rat)


def _factor_design_fast(design: np.ndarray):
    return _factor_design(design, allow_no_q=True)


def _qr_factor_design(design: np.ndarray):
    res = _factor_design(design, allow_no_q=False)
    return None if (res is None or res[0] is None) else (res[0], res[1], res[2])


def _solve_corrected_node_offsets(
    a_mat, weights, at_nodes_high, at_piece_high, *,
    cho_factor_pair=None, lam: float = 1.0e-4,
):
    wn = weights / max(float(np.sum(weights)), 1e-300)
    lreg, cf = (float(lam) ** 2) / float(_ub.NODES_PER_BOX), cho_factor_pair
    if cf is None:
        nm = _dsyrk_gram(a_mat * np.sqrt(wn)[:, None])
        nm[np.arange(_ub.NODES_PER_BOX), np.arange(_ub.NODES_PER_BOX)] += lreg
        cf = sla.cho_factor(nm, check_finite=False)
    miss = at_piece_high - a_mat @ at_nodes_high
    mv = sla.cho_solve(cf, a_mat.T @ (wn[:, None] * miss), check_finite=False)
    r1 = a_mat.T @ (wn[:, None] * (miss - a_mat @ mv)) - lreg * mv
    return mv + sla.cho_solve(cf, r1, check_finite=False), cf


def _gram_cholesky_or_qr(blk: np.ndarray, gram_blk: np.ndarray | None = None):
    if blk.shape[0] <= blk.shape[1]:
        return _f64(blk)
    try:
        g = (blk.T @ blk) if gram_blk is None else gram_blk
        return _f64(sla.cholesky(g, lower=False, check_finite=False))
    except np.linalg.LinAlgError:
        return _f64(np.linalg.qr(blk, mode="r"))
