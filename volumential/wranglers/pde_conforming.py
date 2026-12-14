# SPDX-License-Identifier: MIT
"""PDE-conforming and modal-compressed boxcode acceleration for Sumpy wranglers.

Accelerates the leaf stages (P2M, List 1, and L2P) of
:class:`~volumential.wranglers.sumpy_backend.FPNDSumpyExpansionWrangler` for
2D and 3D scalar Laplace volume potentials using Sumpy's
``LinearPDEConformingVolumeTaylor`` expansions:

1. **Separable Chebyshev source encoding** (:math:`O(q^{d+1})`) from the
   :math:`q^d` Gauss--Legendre box grid into ``max`` (default, source-exact),
   ``euclidean`` (:math:`\\ell_2`-ball), or ``total`` modal spaces, computed
   once in P2M and reused in List 1.
2. **Oblique muted-bubble elimination** (optional, default on): strips
   double-vanishing interior bubbles :math:`-\\Delta(\\Phi^2 w)` via
   highest-degree pivots per :math:`2^d` parity sector so smooth low-order
   densities have zero bubble amplitude while exact bubble potentials
   :math:`\\Phi^2 w` are preserved locally inside :math:`u_p`.
3. **Parity-blocked scale-invariant P2M**: replaces per-point symbolic P2E
   with an :math:`O(q^{d+1})` 1D transform plus a :math:`2^d`-way block-diagonal
   unit-box matrix scaled analytically by :math:`b^d (b / r_{\\text{scale}})^k`.
4. **Conforming-target List 1 + online local particular solution** :math:`u_p`:
   subtracts an exact :math:`O_h`-symmetric local particular solution on self
   boxes and projects all active List 1 cases onto Sumpy's exact
   ``LinearPDEConformingVolumeTaylor`` harmonic basis :math:`\\mathcal{H}_p`
   (eliminating runtime symmetry permutations and cutting List 1 flops/RAM).
5. **Zero-flop L2P fusion + octant-folded parity decode**: adds
   ``rscale``-scaled Sumpy local expansions directly into the List 1
   :math:`\\mathcal{H}_p` accumulator, then performs a single :math:`2^d`-way
   octant-folded parity decode and butterfly scatter back to the :math:`q^d`
   leaf nodes.

All heavy kernels are portable Loopy translation units with dedicated CPU and
GPU loop transforms.
"""

from __future__ import annotations

import logging
import math
import weakref
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import loopy as lp
import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from pytools.obj_array import new_1d as obj_array_1d

from volumential.dmk.loopy_kernels import (
    gather_leaf_particles,
    resolve_transform_kind,
    tensor_contract_nd,
)
from volumential.wranglers.box_layout import _compute_box_local_ids
from volumential.wranglers.kernel_symmetry import _extract_symmetry_source_direction
from volumential.wranglers.list1_dispatch import (
    _get_list1_evaluator,
    _list1_eval_dtype,
)
from volumential.wranglers.list1_gemm import (
    _scaling_power_and_log_flag,
    build_list1_loopy_plan,
)
from volumential.wranglers.table_data import _table_data_fingerprint

logger = logging.getLogger(__name__)

_EXEC_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def _get_exec(owner: Any, ctx: cl.Context, key: tuple[Any, ...], build_fn):
    """Weakly share compiled Loopy executors per OpenCL context."""
    local_cache = getattr(owner, "_pde_executors", None)
    if local_cache is None:
        local_cache = {}
        owner._pde_executors = local_cache
    ex = local_cache.get((ctx, key))
    if ex is not None:
        return ex
    ctx_cache = _EXEC_CACHE.setdefault(ctx, {})
    ref = ctx_cache.get(key)
    if ref is not None:
        shared = ref()
        if shared is not None:
            local_cache[(ctx, key)] = shared
            return shared
    ex = build_fn().executor(ctx)
    ctx_cache[key] = weakref.ref(ex)
    local_cache[(ctx, key)] = ex
    return ex


# ---------------------------------------------------------------------------
# 1. Public configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PDEConformingConfig:
    """Configuration for PDE-conforming modal acceleration on Sumpy wranglers.

    :arg enabled: Master toggle (default ``True`` when constructing a config).
    :arg source_truncation: Modal source space inside the :math:`q^d` Chebyshev
        grid: ``"max"`` (default, 100% source-exact), ``"euclidean"``
        (:math:`\\ell_2`-ball, opt-in for extra List 1 speedup and smaller
        tables on smooth isotropic fields), or ``"total"``.
    :arg strip_muted: If ``True`` (default), eliminate exact double-vanishing
        bubbles :math:`-\\Delta(\\Phi^2 w)` via oblique high-degree pivots per
        :math:`2^d` parity sector.
    :arg harm_deg: Degree :math:`p` of Sumpy's ``LinearPDEConformingVolumeTaylor``
        target harmonic space :math:`\\mathcal{H}_p`. Defaults to ``q + 1`` for
        ``q >= 4`` and ``q`` for ``q <= 3`` (matching the exact unaliased rank
        bound on :math:`q^d` Gauss--Legendre grids).
    :arg truncate_l2p: If ``True`` (default), fuse only the first
        :math:`\\dim(\\mathcal{H}_p)` local-expansion coefficients into the
        List 1 accumulator. If ``False``, also evaluate any higher-degree
        ``p_fmm > harm_deg`` local-expansion tail on device for machine-exact
        L2P parity.
    :arg reuse_encoded_src: If ``True`` (default), reuse the Chebyshev modes
        computed in ``form_multipoles`` during ``eval_direct`` within a single
        FMM pass.
    :arg transform: Loopy transform target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    """

    enabled: bool = True
    source_truncation: str = "max"
    strip_muted: bool = True
    harm_deg: int | None = None
    truncate_l2p: bool = True
    reuse_encoded_src: bool = True
    transform: str = "auto"

    def __post_init__(self) -> None:
        if self.source_truncation not in ("max", "euclidean", "total"):
            raise ValueError(
                f"unknown source_truncation={self.source_truncation!r}; "
                "expected 'max', 'euclidean', or 'total'"
            )
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={self.transform!r}; "
                "expected 'auto', 'cpu', or 'gpu'"
            )
        if self.harm_deg is not None:
            if isinstance(self.harm_deg, bool) or not isinstance(
                self.harm_deg, (int, np.integer)
            ):
                raise TypeError(
                    f"harm_deg must be an int or None, got {type(self.harm_deg).__name__}"
                )
            if int(self.harm_deg) < 0:
                raise ValueError(f"harm_deg must be non-negative, got {self.harm_deg!r}")


def normalize_pde_conforming_config(
    value: bool | PDEConformingConfig | dict[str, Any] | None,
) -> PDEConformingConfig | None:
    """Coerce ``bool | PDEConformingConfig | dict | None`` to a config or ``None``."""
    if value is None or value is False:
        return None
    if value is True:
        return PDEConformingConfig()
    if isinstance(value, PDEConformingConfig):
        return value if value.enabled else None
    if isinstance(value, dict):
        cfg = PDEConformingConfig(**value)
        return cfg if cfg.enabled else None
    raise TypeError(
        "pde_conforming must be a bool, PDEConformingConfig, dict, or None; "
        f"got {type(value).__name__}"
    )


# ---------------------------------------------------------------------------
# 2. Modal basis, exact particular solver, muted bubbles, and octant folding
# ---------------------------------------------------------------------------


def select_chebyshev_mode_indices(
    dim: int, q_order: int, truncation: str = "max"
) -> list[tuple[int, ...]]:
    """Return sorted 2D/3D Chebyshev multi-indices for *truncation*."""
    r2 = (q_order - 1) ** 2
    modes: list[tuple[int, ...]] = []
    if dim == 2:
        for i in range(q_order):
            for j in range(q_order):
                if truncation == "max":
                    keep = True
                elif truncation == "euclidean":
                    keep = (i * i + j * j) <= r2
                elif truncation == "total":
                    keep = (i + j) <= (q_order - 1)
                else:
                    raise ValueError(f"unknown truncation={truncation!r}")
                if keep:
                    modes.append((i, j))
    elif dim == 3:
        for i in range(q_order):
            for j in range(q_order):
                for k in range(q_order):
                    if truncation == "max":
                        keep = True
                    elif truncation == "euclidean":
                        keep = (i * i + j * j + k * k) <= r2
                    elif truncation == "total":
                        keep = (i + j + k) <= (q_order - 1)
                    else:
                        raise ValueError(f"unknown truncation={truncation!r}")
                    if keep:
                        modes.append((i, j, k))
    else:
        raise NotImplementedError(f"dim={dim} not supported")
    return modes


def _mode_parity(mi: tuple[int, ...]) -> int:
    p = 0
    for ax, v in enumerate(mi):
        if int(v) & 1:
            p |= 1 << ax
    return p


def _build_1d_gl_to_cheb(
    q: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(xi_unit, w_unit_1d, V_cheb_at_gl, C_gl_to_cheb)`` on ``[-1/2, 1/2]``."""
    t_gl, w_std = leggauss(q)
    xi = 0.5 * t_gl
    w1 = 0.5 * w_std
    v_cheb = chebvander(t_gl, q - 1)
    c_mat = np.linalg.inv(v_cheb)
    return xi, w1, np.ascontiguousarray(v_cheb), np.ascontiguousarray(c_mat)


def _build_exact_oh_symmetric_particular_solver_cheb(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
) -> np.ndarray:
    """Build exact :math:`O_h`-symmetric Laplace particular-solution matrix
    ``S_up (n_q, n_src)`` evaluating :math:`u_p` at *pts_unit* in
    :math:`[-1/2, 1/2]^d` such that :math:`(-\\Delta_{\\text{unit}}) u_p = f_m`
    for every Chebyshev source mode :math:`T_m(2x)` in *modes_src*.
    """
    max_tot = max(sum(m) for m in modes_src)
    exps_f: list[tuple[int, ...]] = []
    exps_u: list[tuple[int, ...]] = []
    for deg in range(max_tot + 3):
        if dim == 2:
            layer = [(a, deg - a) for a in range(deg + 1)]
        else:
            layer = [
                (a, b, deg - a - b)
                for a in range(deg + 1)
                for b in range(deg - a + 1)
            ]
        if deg <= max_tot:
            exps_f.extend(layer)
        exps_u.extend(layer)

    idx_f = {e: i for i, e in enumerate(exps_f)}
    nf, nu = len(exps_f), len(exps_u)

    # Exact (-Delta) on scaled monomials (2x)^alpha -> d^2/dx^2[(2x)^a] = 4*a*(a-1)*(2x)^(a-2)
    L = np.zeros((nf, nu), dtype=np.float64)
    for j, alpha in enumerate(exps_u):
        for ax in range(dim):
            a = alpha[ax]
            if a >= 2:
                beta = list(alpha)
                beta[ax] = a - 2
                i = idx_f.get(tuple(beta))
                if i is not None:
                    L[i, j] += -4.0 * a * (a - 1)

    # O_h-symmetric minimum-norm right-inverse block-diagonal by homogeneous degree
    S_mon = np.zeros((nu, nf), dtype=np.float64)
    for deg in range(max_tot + 1):
        rows = [i for i, e in enumerate(exps_f) if sum(e) == deg]
        cols = [j for j, e in enumerate(exps_u) if sum(e) == deg + 2]
        S_mon[np.ix_(cols, rows)] = np.linalg.pinv(L[np.ix_(rows, cols)], rcond=1e-14)

    max_1d = max(max(m) for m in modes_src)
    cheb_to_mon_1d = np.zeros((max_1d + 1, max_1d + 1), dtype=np.float64)
    for k in range(max_1d + 1):
        c_k = np.zeros(k + 1)
        c_k[k] = 1.0
        poly = np.polynomial.chebyshev.cheb2poly(c_k)
        cheb_to_mon_1d[: len(poly), k] = poly

    C_src_to_mon = np.zeros((nf, len(modes_src)), dtype=np.float64)
    for col, m in enumerate(modes_src):
        if dim == 2:
            p0, p1 = cheb_to_mon_1d[:, m[0]], cheb_to_mon_1d[:, m[1]]
            for a0 in np.flatnonzero(p0):
                for a1 in np.flatnonzero(p1):
                    C_src_to_mon[idx_f[(int(a0), int(a1))], col] = p0[a0] * p1[a1]
        else:
            p0 = cheb_to_mon_1d[:, m[0]]
            p1 = cheb_to_mon_1d[:, m[1]]
            p2 = cheb_to_mon_1d[:, m[2]]
            for a0 in np.flatnonzero(p0):
                for a1 in np.flatnonzero(p1):
                    for a2 in np.flatnonzero(p2):
                        C_src_to_mon[idx_f[(int(a0), int(a1), int(a2))], col] = (
                            p0[a0] * p1[a1] * p2[a2]
                        )

    t = 2.0 * pts_unit
    max_u_1d = max_tot + 2
    pows = [np.vstack([t[ax] ** k for k in range(max_u_1d + 1)]) for ax in range(dim)]
    V_u = np.ones((pts_unit.shape[1], nu), dtype=np.float64)
    for j, e in enumerate(exps_u):
        for ax in range(dim):
            if e[ax] > 0:
                V_u[:, j] *= pows[ax][e[ax]]

    return np.ascontiguousarray(V_u @ (S_mon @ C_src_to_mon), dtype=np.float64)


def _strip_muted_bubbles_basis(
    dim: int,
    modes_src: list[tuple[int, ...]],
    pts_unit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact parity-preserving oblique active/muted decomposition stripping
    double-vanishing bubbles ``-Delta(Phi^2 * w)`` that lie inside *modes_src*.

    Selecting the highest-degree pivot rows per :math:`2^d` parity sector
    guarantees that every smooth low-order polynomial has identically zero
    bubble amplitude while keeping pure Chebyshev active modes.

    Returns ``(P_act, R_act, P_mut, U_mut)`` satisfying
    ``R_act @ P_act + M_mut @ P_mut == I``.
    """
    n_src = len(modes_src)
    n_q = pts_unit.shape[1]
    mode_to_col = {m: i for i, m in enumerate(modes_src)}
    max_d = max(max(m) for m in modes_src)
    if max_d < 4:
        eye = np.eye(n_src, dtype=np.float64)
        return (
            eye,
            eye,
            np.zeros((0, n_src), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )

    d1 = np.zeros((max_d + 1, max_d + 1), dtype=np.float64)
    for n in range(1, max_d + 1):
        for k in range(n - 1, -1, -2):
            d1[k, n] = 2.0 * n * (0.5 if k == 0 else 1.0)
    d2 = 4.0 * (d1 @ d1)

    def mul_bubble_1d(k_w: int) -> np.ndarray:
        poly_w = np.zeros(k_w + 1)
        poly_w[k_w] = 1.0
        pw = np.polynomial.chebyshev.cheb2poly(poly_w)
        pb = np.polynomial.polynomial.polymul(pw, np.array([1.0, 0.0, -2.0, 0.0, 1.0]))
        c = np.polynomial.chebyshev.poly2cheb(pb)
        out = np.zeros(max_d + 1)
        out[: len(c)] = c
        return out

    max_w = max_d - 4
    t = 2.0 * pts_unit
    phi2_axes = [(1.0 - t[a] * t[a]) ** 2 for a in range(dim)]
    T_w_axes = [chebvander(t[a], max_w) for a in range(dim)]

    w_candidates: list[tuple[int, ...]] = []
    if dim == 2:
        for a0 in range(max_w + 1):
            for a1 in range(max_w + 1):
                w_candidates.append((a0, a1))
    else:
        for a0 in range(max_w + 1):
            for a1 in range(max_w + 1):
                for a2 in range(max_w + 1):
                    w_candidates.append((a0, a1, a2))

    n_par = 1 << dim
    mut_by_par: list[list[tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n_par)]
    for w_deg in w_candidates:
        b1 = [mul_bubble_1d(k) for k in w_deg]
        db1 = [d2 @ v for v in b1]
        vec = np.zeros(n_src, dtype=np.float64)
        valid = True
        for diff_ax in range(dim):
            vecs_ax = [db1[a] if a == diff_ax else b1[a] for a in range(dim)]
            nz = [np.flatnonzero(np.abs(v) > 1e-14) for v in vecs_ax]
            if dim == 2:
                for i0 in nz[0]:
                    for i1 in nz[1]:
                        c_id = mode_to_col.get((int(i0), int(i1)))
                        if c_id is None:
                            valid = False
                            break
                        vec[c_id] -= vecs_ax[0][i0] * vecs_ax[1][i1]
                    if not valid:
                        break
            else:
                for i0 in nz[0]:
                    for i1 in nz[1]:
                        for i2 in nz[2]:
                            c_id = mode_to_col.get((int(i0), int(i1), int(i2)))
                            if c_id is None:
                                valid = False
                                break
                            vec[c_id] -= vecs_ax[0][i0] * vecs_ax[1][i1] * vecs_ax[2][i2]
                        if not valid:
                            break
                    if not valid:
                        break
            if not valid:
                break
        if valid and np.linalg.norm(vec) > 1e-12:
            u_bub = np.ones(n_q, dtype=np.float64)
            for a in range(dim):
                u_bub *= phi2_axes[a] * T_w_axes[a][:, w_deg[a]]
            mut_by_par[_mode_parity(w_deg)].append((vec, u_bub))

    if not any(mut_by_par):
        eye = np.eye(n_src, dtype=np.float64)
        return (
            eye,
            eye,
            np.zeros((0, n_src), dtype=np.float64),
            np.zeros((n_q, 0), dtype=np.float64),
        )

    mode_par = [_mode_parity(m) for m in modes_src]
    piv_global: list[int] = []
    act_global: list[int] = []
    M_mut_all: list[np.ndarray] = []
    U_mut_all: list[np.ndarray] = []

    for p in range(n_par):
        p_idx = [i for i, mp in enumerate(mode_par) if mp == p]
        p_mut = mut_by_par[p]
        if not p_mut:
            act_global.extend(p_idx)
            continue
        M_sub = np.column_stack([v[p_idx] for v, _ in p_mut])
        k_p = M_sub.shape[1]
        sec_order = sorted(
            range(len(p_idx)),
            key=lambda r: (
                -sum(c * c for c in modes_src[p_idx[r]]),
                -sum(modes_src[p_idx[r]]),
                -max(modes_src[p_idx[r]]),
            ),
        )
        col_sc = np.maximum(np.linalg.norm(M_sub, axis=0), 1e-30)
        M_norm = M_sub / col_sc[None, :]
        piv_local: list[int] = []
        row_basis: list[np.ndarray] = []
        for r in sec_order:
            row = M_norm[r].copy()
            for qv in row_basis:
                row -= float(np.dot(row, qv)) * qv
            nrm = float(np.linalg.norm(row))
            if nrm > 1e-6:
                row_basis.append(row / nrm)
                piv_local.append(r)
                if len(piv_local) == k_p:
                    break
        if len(piv_local) != k_p:
            raise RuntimeError(
                f"Failed to locate {k_p} linearly independent muted-bubble pivots"
            )
        piv_set = set(piv_local)
        for r in piv_local:
            piv_global.append(p_idx[r])
        for r in range(len(p_idx)):
            if r not in piv_set:
                act_global.append(p_idx[r])
        for v, u in p_mut:
            M_mut_all.append(v)
            U_mut_all.append(u)

    act_global.sort()
    n_act = len(act_global)
    n_mut = len(piv_global)
    M_mut = np.column_stack(M_mut_all)
    U_mut = np.column_stack(U_mut_all)

    B = np.linalg.inv(M_mut[piv_global, :])
    P_mut = np.zeros((n_mut, n_src), dtype=np.float64)
    P_mut[:, piv_global] = B

    R_act = np.zeros((n_src, n_act), dtype=np.float64)
    R_act[act_global, np.arange(n_act)] = 1.0

    P_act = np.zeros((n_act, n_src), dtype=np.float64)
    P_act[np.arange(n_act), act_global] = 1.0
    P_act[:, piv_global] = -(M_mut[act_global, :] @ B)

    if np.max(np.abs(R_act @ P_act + M_mut @ P_mut - np.eye(n_src))) >= 1e-10:
        raise RuntimeError("Oblique muted-bubble projector identity check failed")
    return (
        np.ascontiguousarray(P_act),
        np.ascontiguousarray(R_act),
        np.ascontiguousarray(P_mut),
        np.ascontiguousarray(U_mut),
    )


@dataclass(frozen=True)
class _OctantButterflyMeta:
    """Lookup tables mapping positive-octant parity values to all ``q^d`` GL nodes."""

    n_par: int
    n_oct: int
    n_q: int
    oct_flat_idx: np.ndarray
    node_oct_idx_dev: cla.Array
    node_par_signs_dev: cla.Array


def _build_octant_butterfly_meta(
    queue: cl.CommandQueue, dim: int, q: int, dtype: np.dtype
) -> _OctantButterflyMeta:
    """Build exact even/odd octant folding metadata for both even and odd *q*."""
    q_h = (q + 1) // 2
    offset = q - q_h
    n_par = 1 << dim
    n_oct = q_h**dim
    n_q = q**dim

    # C-order flat indices of positive-octant nodes (i_a in [offset, q - 1])
    oct_ranges = [np.arange(offset, q, dtype=np.int64)] * dim
    oct_grids = np.meshgrid(*oct_ranges, indexing="ij")
    strides = [q ** (dim - 1 - a) for a in range(dim)]
    oct_flat = np.zeros(n_oct, dtype=np.int64)
    for a in range(dim):
        oct_flat += oct_grids[a].ravel() * strides[a]

    # Map every node t in [0, q^d) to (oct_idx[t], par_signs[t, p])
    oct_strides = [q_h ** (dim - 1 - a) for a in range(dim)]
    full_grids = np.meshgrid(*([np.arange(q, dtype=np.int64)] * dim), indexing="ij")
    node_oct = np.zeros(n_q, dtype=np.int32)
    node_smask = np.zeros(n_q, dtype=np.int32)
    for a in range(dim):
        ia = full_grids[a].ravel()
        mirrored = np.maximum(ia, q - 1 - ia) - offset
        node_oct += (mirrored * oct_strides[a]).astype(np.int32)
        node_smask |= np.where(ia < offset, 1 << a, 0).astype(np.int32)

    par_signs = np.empty((n_q, n_par), dtype=dtype)
    for p in range(n_par):
        bits = node_smask & p
        # Parity of set bits in bits (dim <= 3 -> at most 3 bits)
        pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
        par_signs[:, p] = np.where((pop & 1) == 0, 1.0, -1.0).astype(dtype)

    return _OctantButterflyMeta(
        n_par=n_par,
        n_oct=n_oct,
        n_q=n_q,
        oct_flat_idx=oct_flat,
        node_oct_idx_dev=cla.to_device(queue, np.ascontiguousarray(node_oct, dtype=np.int32)),
        node_par_signs_dev=cla.to_device(queue, np.ascontiguousarray(par_signs, dtype=dtype)),
    )


def _fold_modal_to_octant_matrix(
    mat_full: np.ndarray,
    col_parities: list[int],
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Pack a modal-to-nodal matrix ``(n_q, n_in)`` with column parities into a
    ``2^d``-way parity-separated positive-octant matrix ``(n_par * n_oct, n_in)``.

    This cuts nonzeros and evaluation flops by ``2^d`` (4x in 2D, 8x in 3D)
    exactly for both even and odd quadrature orders.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q or len(col_parities) != n_in:
        raise ValueError("Matrix shape does not match octant metadata or column parities")

    M_oct = np.zeros((n_par * n_oct, n_in), dtype=np.float64)
    oct_rows = mat_full[oct_meta.oct_flat_idx, :]  # (n_oct, n_in)
    for p in range(n_par):
        cols_p = [j for j, cp in enumerate(col_parities) if cp == p]
        if cols_p:
            M_oct[p * n_oct : (p + 1) * n_oct, cols_p] = oct_rows[:, cols_p]

    # Fast exactness check on host
    node_oct = oct_meta.node_oct_idx_dev.get()
    par_signs = oct_meta.node_par_signs_dev.get().astype(np.float64)
    recon = np.zeros_like(mat_full, dtype=np.float64)
    for p in range(n_par):
        recon += par_signs[:, p : p + 1] * M_oct[p * n_oct + node_oct, :]
    scale = max(float(np.max(np.abs(mat_full))), 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale
    if err > verify_tol:
        raise RuntimeError(
            f"Modal-to-nodal matrix violated expected 2^d parity symmetry (rel err={err:.2e})"
        )
    return M_oct


# ---------------------------------------------------------------------------
# 3. Portable CPU/GPU transformed Loopy kernels
# ---------------------------------------------------------------------------


def _make_extract_modes_kernel(
    val_dtype: np.dtype, transform_kind: str, wg_size: int
) -> lp.TranslationUnit:
    """Gather selected modal indices from full ``q^d`` Chebyshev tensor."""
    knl = lp.make_kernel(
        "{[b, m]: 0 <= b < n_boxes and 0 <= m < n_modes}",
        """
        for b, m
            out[b, m] = x[b, mode_idx[m]]
        end
        """,
        [
            lp.GlobalArg("x", val_dtype, shape=("n_boxes", "n_q"), offset=lp.auto),
            lp.GlobalArg("mode_idx", np.int32, shape=("n_modes",), offset=lp.auto),
            lp.GlobalArg("out", val_dtype, shape=("n_boxes", "n_modes"), offset=lp.auto),
            lp.ValueArg("n_boxes, n_q, n_modes", np.int32),
        ],
        name=f"pde_extract_modes_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_modes >= 1",
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "m", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_batched_matvec_kernel(
    *,
    val_dtype: np.dtype,
    has_box_scale: bool,
    has_out_scale: bool,
    has_box_indices: bool,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Dense batched matvec ``out[dst[b], r] (+)= box_scale[b] * out_scale[r] * sum_c mat[r, c] * x[src[b], c]``."""
    x_dim = "n_x_boxes" if has_box_indices else "n_boxes"
    o_dim = "n_out_boxes" if has_box_indices else "n_boxes"
    val_args = (
        "n_boxes, n_x_boxes, n_out_boxes, n_in, n_out"
        if has_box_indices
        else "n_boxes, n_in, n_out"
    )
    args: list[Any] = [
        lp.GlobalArg("x", val_dtype, shape=(x_dim, "n_in"), offset=lp.auto),
        lp.GlobalArg("mat", val_dtype, shape=("n_out", "n_in"), offset=lp.auto),
        lp.GlobalArg("out", val_dtype, shape=(o_dim, "n_out"), offset=lp.auto),
        lp.ValueArg(val_args, np.int32),
    ]
    x_b = "src_idx[b]" if has_box_indices else "b"
    o_b = "dst_idx[b]" if has_box_indices else "b"
    if has_box_indices:
        args.extend([
            lp.GlobalArg("src_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("dst_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
        ])
    scale_parts: list[str] = []
    if has_box_scale:
        args.append(lp.GlobalArg("box_scale", val_dtype, shape=("n_boxes",), offset=lp.auto))
        scale_parts.append("box_scale[b]")
    if has_out_scale:
        args.append(lp.GlobalArg("out_scale", val_dtype, shape=("n_out",), offset=lp.auto))
        scale_parts.append("out_scale[r]")
    scale_expr = (" * ".join(scale_parts) + " * ") if scale_parts else ""
    rhs = f"{scale_expr}sum(c, mat[r, c] * x[{x_b}, c])"
    if accumulate:
        rhs = f"out[{o_b}, r] + {rhs}"
    knl = lp.make_kernel(
        "{[b, r, c]: 0 <= b < n_boxes and 0 <= r < n_out and 0 <= c < n_in}",
        f"""
        for b, r
            out[{o_b}, r] = {rhs}
        end
        """,
        args,
        name=(
            f"pde_batched_mv_{int(has_box_scale)}{int(has_out_scale)}"
            f"{int(has_box_indices)}{int(accumulate)}_{transform_kind}"
        ),
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_in >= 1 and n_out >= 1",
        silenced_warnings=["write_race(insn)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "r", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_parity_batched_matvec_kernel(
    *,
    val_dtype: np.dtype,
    has_box_scale: bool,
    has_out_scale: bool,
    has_box_indices: bool,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """2^d-way parity-blocked CSR batched matvec (4x sparse in 2D, 8x sparse in 3D)."""
    x_dim = "n_x_boxes" if has_box_indices else "n_boxes"
    o_dim = "n_out_boxes" if has_box_indices else "n_boxes"
    val_args = (
        "n_boxes, n_x_boxes, n_out_boxes, n_in, n_out, n_nnz"
        if has_box_indices
        else "n_boxes, n_in, n_out, n_nnz"
    )
    args: list[Any] = [
        lp.GlobalArg("x", val_dtype, shape=(x_dim, "n_in"), offset=lp.auto),
        lp.GlobalArg("mat_vals", val_dtype, shape=("n_nnz",), offset=lp.auto),
        lp.GlobalArg("row_starts", np.int32, shape=("n_out + 1",), offset=lp.auto),
        lp.GlobalArg("col_idx", np.int32, shape=("n_nnz",), offset=lp.auto),
        lp.GlobalArg("out", val_dtype, shape=(o_dim, "n_out"), offset=lp.auto),
        lp.ValueArg(val_args, np.int32),
    ]
    x_b = "src_idx[b]" if has_box_indices else "b"
    o_b = "dst_idx[b]" if has_box_indices else "b"
    if has_box_indices:
        args.extend([
            lp.GlobalArg("src_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
            lp.GlobalArg("dst_idx", np.int32, shape=("n_boxes",), offset=lp.auto),
        ])
    scale_parts: list[str] = []
    if has_box_scale:
        args.append(lp.GlobalArg("box_scale", val_dtype, shape=("n_boxes",), offset=lp.auto))
        scale_parts.append("box_scale[b]")
    if has_out_scale:
        args.append(lp.GlobalArg("out_scale", val_dtype, shape=("n_out",), offset=lp.auto))
        scale_parts.append("out_scale[r]")
    scale_expr = (" * ".join(scale_parts) + " * ") if scale_parts else ""
    rhs = f"{scale_expr}acc"
    if accumulate:
        rhs = f"out[{o_b}, r] + {rhs}"
    knl = lp.make_kernel(
        [
            "{[b, r]: 0 <= b < n_boxes and 0 <= r < n_out}",
            "{[k]: k_start <= k < k_end}",
        ],
        f"""
        for b, r
            <> xb = {x_b}
            <> ob = {o_b}
            <> k_start = row_starts[r]
            <> k_end = row_starts[r + 1]
            <> acc = sum(k, mat_vals[k] * x[xb, col_idx[k]])
            out[ob, r] = {rhs}
        end
        """,
        args,
        name=(
            f"pde_parity_mv_{int(has_box_scale)}{int(has_out_scale)}"
            f"{int(has_box_indices)}{int(accumulate)}_{transform_kind}"
        ),
        lang_version=(2018, 2),
        assumptions="n_boxes >= 1 and n_out >= 1",
        silenced_warnings=[
            "write_race(insn)",
            "write_race(insn_1)",
            "write_race(insn_2)",
            "write_race(insn_3)",
            "write_race(insn_4)",
        ],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "r", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_octant_butterfly_scatter_kernel(
    *,
    n_par: int,
    n_oct: int,
    n_q: int,
    val_dtype: np.dtype,
    accumulate: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Reconstruct all ``q^d`` GL nodes from positive-octant parity sectors and
    scatter directly into tree-order ``pot`` (zero intermediate ``u_box`` buffer).
    """
    rhs = (
        "pot[tgt_gidx[ti, t]] + val"
        if accumulate
        else "val"
    )
    knl = lp.make_kernel(
        [
            f"{{[ti, t]: 0 <= ti < n_tboxes and 0 <= t < {n_q}}}",
            f"{{[p]: 0 <= p < {n_par}}}",
        ],
        f"""
        for ti, t
            <> oi = node_oct_idx[t]
            <> val = sum(p, node_par_signs[t, p] * y_oct[ti, p * {n_oct} + oi])
            pot[tgt_gidx[ti, t]] = {rhs}
        end
        """,
        [
            lp.GlobalArg("y_oct", val_dtype, shape=("n_tboxes", n_par * n_oct), offset=lp.auto),
            lp.GlobalArg("node_oct_idx", np.int32, shape=(n_q,), offset=lp.auto),
            lp.GlobalArg("node_par_signs", val_dtype, shape=(n_q, n_par), offset=lp.auto),
            lp.GlobalArg("tgt_gidx", np.int64, shape=("n_tboxes", n_q), offset=lp.auto),
            lp.GlobalArg("pot", val_dtype, shape=("n_pts",), offset=lp.auto),
            lp.ValueArg("n_tboxes, n_pts", np.int32),
        ],
        name=f"pde_octant_butterfly_scatter_{int(accumulate)}_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_tboxes >= 1",
        silenced_warnings=["write_race(insn)", "write_race(insn_1)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "t", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"ti": "g.1"})
    return lp.tag_inames(knl, {"ti": "g.0"})


def _make_compressed_list1_csr_kernel(
    *,
    n_src: int,
    n_tgt: int,
    val_dtype: np.dtype,
    has_disp: bool,
    transform_kind: str,
    wg_size: int,
) -> lp.TranslationUnit:
    """Zero-permutation compressed List 1 CSR kernel accumulating directly into
    Sumpy's ``LinearPDEConformingVolumeTaylor`` harmonic basis ``u_H (n_tboxes, n_tgt)``.

    Both GPU (coalesced across work-items ``h_i`` with ``__local`` source staging)
    and CPU (unit-stride inner SIMD FMA over ``h``) read the same ``(n_cases, n_src, n_tgt)``
    tensor ``T_cases_T``.
    """
    common_args: list[Any] = [
        lp.GlobalArg("src_l2", val_dtype, shape=("n_active_boxes", n_src), offset=lp.auto),
        lp.GlobalArg("T_cases_T", val_dtype, shape=("n_cases", n_src, n_tgt), offset=lp.auto),
        lp.GlobalArg("csr_starts", np.int32, shape=("n_tboxes + 1",), offset=lp.auto),
        lp.GlobalArg("pair_sbox", np.int32, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg("pair_case_idx", np.int32, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg("pair_scale", val_dtype, shape=("n_pairs_buf",), offset=lp.auto),
        lp.GlobalArg("u_H", val_dtype, shape=("n_tboxes", n_tgt), offset=lp.auto),
        lp.ValueArg("n_active_boxes, n_tboxes, n_pairs_buf, n_cases", np.int32),
    ]
    if has_disp:
        common_args.append(
            lp.GlobalArg("box_disp_mass", val_dtype, shape=("n_active_boxes",), offset=lp.auto)
        )

    if transform_kind == "gpu":
        eff_wg = min(max(wg_size, 32), max(n_tgt, 32))
        n_load_iters = (n_src + eff_wg - 1) // eff_wg
        n_h_iters = (n_tgt + eff_wg - 1) // eff_wg
        disp_init = "disp_acc = 0 {id=init_disp}" if has_disp else ""
        disp_upd = (
            "disp_acc = disp_acc + box_disp_mass[sbox] {id=upd_disp, dep=init_disp}"
            if has_disp
            else ""
        )
        store_val = (
            "(acc_h[hi2] + disp_acc) if (h_idx == 0) else acc_h[hi2]"
            if has_disp
            else "acc_h[hi2]"
        )
        store_dep = "init_acc:fma:init_disp:upd_disp" if has_disp else "init_acc:fma"
        t_vars: dict[str, Any] = {
            "x_s": lp.TemporaryVariable(
                "x_s", dtype=val_dtype, shape=(n_src,), address_space=lp.AddressSpace.LOCAL
            ),
            "acc_h": lp.TemporaryVariable(
                "acc_h", dtype=val_dtype, shape=(n_h_iters,), address_space=lp.AddressSpace.PRIVATE
            ),
        }
        if has_disp:
            t_vars["disp_acc"] = lp.TemporaryVariable(
                "disp_acc", dtype=val_dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
            )

        knl = lp.make_kernel(
            [
                f"{{[ti, lid]: 0 <= ti < n_tboxes and 0 <= lid < {eff_wg}}}",
                "{[p]: p_start <= p < p_end}",
                f"{{[li]: 0 <= li < {n_load_iters}}}",
                f"{{[hi0, hi, hi2]: 0 <= hi0, hi, hi2 < {n_h_iters}}}",
                f"{{[m]: 0 <= m < {n_src}}}",
            ],
            f"""
            for ti, lid
                <> p_start = csr_starts[ti]
                <> p_end = csr_starts[ti + 1]
                for hi0
                    acc_h[hi0] = 0 {{id=init_acc}}
                end
                {disp_init}
                for p
                    <> sbox = pair_sbox[p]
                    <> cid = pair_case_idx[p]
                    <> sc = pair_scale[p]
                    for li
                        <> m_ld = lid + li * {eff_wg}
                        if m_ld < {n_src}
                            x_s[m_ld] = sc * src_l2[sbox, m_ld] {{id=load_x}}
                        end
                    end
                    for hi
                        <> h_i = lid + hi * {eff_wg}
                        if h_i < {n_tgt}
                            acc_h[hi] = acc_h[hi] + sum(m, x_s[m] * T_cases_T[cid, m, h_i]) {{id=fma, dep=init_acc:load_x}}
                        end
                    end
                    {disp_upd}
                end
                for hi2
                    <> h_idx = lid + hi2 * {eff_wg}
                    if h_idx < {n_tgt}
                        u_H[ti, h_idx] = {store_val} {{id=store, dep={store_dep}}}
                    end
                end
            end
            """,
            common_args,
            temporary_variables=t_vars,
            name="pde_comp_list1_csr_gpu",
            lang_version=(2018, 2),
            assumptions="n_tboxes >= 1",
            silenced_warnings=["write_race(load_x)", "write_race(store)"],
        )
        return lp.tag_inames(knl, {"ti": "g.0", "lid": "l.0"})

    # CPU transform: one work-item per target box, unit-stride SIMD FMA over h1
    disp_init = "disp_acc = 0 {id=init_disp}" if has_disp else ""
    disp_upd = (
        "disp_acc = disp_acc + box_disp_mass[sbox] {id=upd_disp, dep=init_disp}"
        if has_disp
        else ""
    )
    store_val = (
        "(acc[h2] + disp_acc) if (h2 == 0) else acc[h2]" if has_disp else "acc[h2]"
    )
    store_dep = "init_acc:fma:init_disp:upd_disp" if has_disp else "init_acc:fma"
    t_vars_cpu: dict[str, Any] = {
        "acc": lp.TemporaryVariable(
            "acc", dtype=val_dtype, shape=(n_tgt,), address_space=lp.AddressSpace.PRIVATE
        ),
    }
    if has_disp:
        t_vars_cpu["disp_acc"] = lp.TemporaryVariable(
            "disp_acc", dtype=val_dtype, shape=(), address_space=lp.AddressSpace.PRIVATE
        )

    knl = lp.make_kernel(
        [
            "{[ti]: 0 <= ti < n_tboxes}",
            "{[p]: p_start <= p < p_end}",
            f"{{[m]: 0 <= m < {n_src}}}",
            f"{{[h0, h1, h2]: 0 <= h0, h1, h2 < {n_tgt}}}",
        ],
        f"""
        for ti
            <> p_start = csr_starts[ti]
            <> p_end = csr_starts[ti + 1]
            for h0
                acc[h0] = 0 {{id=init_acc}}
            end
            {disp_init}
            for p
                <> sbox = pair_sbox[p]
                <> cid = pair_case_idx[p]
                <> sc = pair_scale[p]
                for m
                    <> xv = sc * src_l2[sbox, m]
                    for h1
                        acc[h1] = acc[h1] + xv * T_cases_T[cid, m, h1] {{id=fma, dep=init_acc}}
                    end
                end
                {disp_upd}
            end
            for h2
                u_H[ti, h2] = {store_val} {{id=store, dep={store_dep}}}
            end
        end
        """,
        common_args,
        temporary_variables=t_vars_cpu,
        name="pde_comp_list1_csr_cpu",
        lang_version=(2018, 2),
        assumptions="n_tboxes >= 1",
    )
    return lp.tag_inames(knl, {"ti": "g.0"})


def _make_zero_flop_l2p_add_kernel(
    val_dtype: np.dtype, transform_kind: str, wg_size: int
) -> lp.TranslationUnit:
    """Add ``rscale``-scaled Sumpy ``LinearPDEConforming`` local expansion into ``u_H``."""
    knl = lp.make_kernel(
        "{[b, h]: 0 <= b < n_lev_boxes and 0 <= h < n_copy}",
        """
        for b, h
            <> ti = tgt_pos[b]
            <> li = loc_idx[b]
            u_H[ti, h] = u_H[ti, h] + h_scale[h] * local_exps[li, h]
        end
        """,
        [
            lp.GlobalArg("local_exps", val_dtype, shape=("n_loc_boxes", "n_loc_coeffs"), offset=lp.auto),
            lp.GlobalArg("tgt_pos", np.int32, shape=("n_lev_boxes",), offset=lp.auto),
            lp.GlobalArg("loc_idx", np.int32, shape=("n_lev_boxes",), offset=lp.auto),
            lp.GlobalArg("h_scale", val_dtype, shape=("n_copy",), offset=lp.auto),
            lp.GlobalArg("u_H", val_dtype, shape=("n_tboxes", "n_tgt_h"), offset=lp.auto),
            lp.ValueArg("n_lev_boxes, n_loc_boxes, n_loc_coeffs, n_tboxes, n_tgt_h, n_copy", np.int32),
        ],
        name=f"pde_zero_flop_l2p_add_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_lev_boxes >= 1 and n_copy >= 1",
        silenced_warnings=["write_race(insn)", "write_race(insn_1)"],
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "h", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


def _make_gather_scale_tail_kernel(
    val_dtype: np.dtype, transform_kind: str, wg_size: int
) -> lp.TranslationUnit:
    """Gather and scale high-degree L2P tail coefficients on device (zero host copy)."""
    knl = lp.make_kernel(
        "{[b, k]: 0 <= b < n_lev_boxes and 0 <= k < n_tail}",
        """
        for b, k
            <> li = loc_idx[b]
            tail_out[b, k] = tail_scale[k] * local_exps[li, tail_offset + k]
        end
        """,
        [
            lp.GlobalArg("local_exps", val_dtype, shape=("n_loc_boxes", "n_loc_coeffs"), offset=lp.auto),
            lp.GlobalArg("loc_idx", np.int32, shape=("n_lev_boxes",), offset=lp.auto),
            lp.GlobalArg("tail_scale", val_dtype, shape=("n_tail",), offset=lp.auto),
            lp.GlobalArg("tail_out", val_dtype, shape=("n_lev_boxes", "n_tail"), offset=lp.auto),
            lp.ValueArg("n_lev_boxes, n_loc_boxes, n_loc_coeffs, tail_offset, n_tail", np.int32),
        ],
        name=f"pde_gather_scale_tail_{transform_kind}",
        lang_version=(2018, 2),
        assumptions="n_lev_boxes >= 1 and n_tail >= 1",
    )
    if transform_kind == "gpu":
        knl = lp.split_iname(knl, "k", wg_size, outer_tag="g.0", inner_tag="l.0")
        return lp.tag_inames(knl, {"b": "g.1"})
    return lp.tag_inames(knl, {"b": "g.0"})


# ---------------------------------------------------------------------------
# 4. Parity-blocked CSR matrix packing helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParitySparseMatrixDev:
    """Compact CSR representation of a structurally sparse parity-blocked matrix."""

    n_out: int
    n_in: int
    n_nnz: int
    mat_vals_dev: cla.Array
    row_starts_dev: cla.Array
    col_idx_dev: cla.Array


def _pack_parity_matrix(
    queue: cl.CommandQueue, mat: np.ndarray, *, tol: float = 1e-13
) -> _ParitySparseMatrixDev:
    """Pack a parity-blocked matrix into device CSR, skipping exact zero blocks.

    Uses per-column relative thresholding so high-degree Taylor columns whose
    entries scale as :math:`1/k!` are never erroneously dropped.
    """
    n_out, n_in = mat.shape
    if mat.size:
        col_thresh = tol * np.max(np.abs(mat), axis=0)
    else:
        col_thresh = np.zeros(n_in, dtype=np.float64)
    vals: list[float] = []
    cols: list[int] = []
    starts = np.empty(n_out + 1, dtype=np.int32)
    starts[0] = 0
    for r in range(n_out):
        if tol == 0.0:
            nz = np.flatnonzero(mat[r] != 0.0)
        else:
            nz = np.flatnonzero(np.abs(mat[r]) > col_thresh)
        for c in nz.tolist():
            vals.append(float(mat[r, c]))
            cols.append(int(c))
        starts[r + 1] = len(vals)
    if not vals:
        vals = [0.0]
        cols = [0]
    return _ParitySparseMatrixDev(
        n_out=n_out,
        n_in=n_in,
        n_nnz=len(vals),
        mat_vals_dev=cla.to_device(queue, np.asarray(vals, dtype=mat.dtype)),
        row_starts_dev=cla.to_device(queue, starts),
        col_idx_dev=cla.to_device(queue, np.asarray(cols, dtype=np.int32)),
    )


# ---------------------------------------------------------------------------
# 5. PDEConformingBoxcodeEngine
# ---------------------------------------------------------------------------


class PDEConformingBoxcodeEngine:
    """Self-contained leaf-stage accelerator attached to an ``FPNDSumpyExpansionWrangler``.

    Holds the compressed List 1 tensor ``T_cases_T``, parity-blocked P2M matrices,
    octant-folded ``S_up`` and ``V_H`` operators, and device-resident traversal
    index caches.  Can be dropped onto any compatible scalar Laplace wrangler;
    incompatibility is detected cleanly via :meth:`check_compatibility`.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        self.wrangler = wrangler
        self.config = config
        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(wrangler.queue))
        self._setup_done = False
        self._pending_h_accum: cla.Array | None = None
        self._cached_src_raw: cla.Array | None = None
        self._cached_src_act: cla.Array | None = None
        self._p2m_level_starts_host: np.ndarray | None = None
        self._p2m_src_boxes_host: np.ndarray | None = None
        self._l2p_level_starts_host: np.ndarray | None = None
        self._l2p_tgt_boxes_host: np.ndarray | None = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for *wrangler*."""
        import sumpy.expansion.local as sel
        import sumpy.expansion.multipole as sem
        from sumpy.kernel import LaplaceKernel

        tree = wrangler.tree
        dim = int(tree.dimensions)
        if dim not in (2, 3):
            return False, f"dim={dim} not in (2, 3)"
        q = int(wrangler.quad_order)
        if q < 2:
            return False, f"quad_order={q} < 2"
        dtype = np.dtype(wrangler.dtype)
        if dtype.kind != "f":
            return False, f"non-real dtype={dtype}"
        if int(getattr(wrangler, "potential_kind", 1)) != 1:
            return False, f"potential_kind={wrangler.potential_kind} != 1"
        if getattr(wrangler, "screened_mixed_split", False):
            return False, "screened_mixed_split is active"
        if wrangler.source_extra_kwargs or wrangler.kernel_extra_kwargs:
            return False, "extra source/kernel kwargs present"
        if not getattr(tree, "sources_are_targets", False):
            return False, "tree.sources_are_targets is False"

        target_kernels = wrangler.tree_indep.target_kernels
        if len(target_kernels) != 1 or type(target_kernels[0]) is not LaplaceKernel:
            return False, "requires single scalar LaplaceKernel target"

        source_kernels = getattr(wrangler.tree_indep, "expansion_source_kernels", None)
        if (
            source_kernels is not None
            and (len(source_kernels) != 1 or type(source_kernels[0]) is not LaplaceKernel)
        ):
            return False, "requires single undifferentiated LaplaceKernel source"

        # Verify LinearPDEConformingVolumeTaylor expansions across all level orders
        for ord_val in sorted({int(o) for o in wrangler.level_orders}):
            mp_exp = wrangler.tree_indep.multipole_expansion(ord_val)
            loc_exp = wrangler.tree_indep.local_expansion(ord_val)
            if not isinstance(mp_exp, sem.LinearPDEConformingVolumeTaylorMultipoleExpansion):
                return False, f"multipole expansion {type(mp_exp).__name__} is not LinearPDEConforming"
            if not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion):
                return False, f"local expansion {type(loc_exp).__name__} is not LinearPDEConforming"

        # Verify all non-empty leaf boxes have full q^d nodes
        n_q = q**dim
        counts = tree.box_target_counts_nonchild.get(wrangler.queue)
        if np.any((counts != 0) & (counts != n_q)):
            return False, "partially populated boxes detected"

        # Verify List 1 scaling policy is supported by canonical/per-level Loopy plans
        out_knl = target_kernels[0]
        tables = wrangler.near_field_table[repr(out_knl)]
        tbl0 = tables[0]
        eval_dtype = _list1_eval_dtype(wrangler.dtype, out_knl)
        symmetry_source_direction = _extract_symmetry_source_direction(
            out_knl, wrangler.source_extra_kwargs, wrangler.queue
        )
        for tbl in tables:
            tbl.symmetry_source_direction = symmetry_source_direction
        cache_key = (
            repr(out_knl),
            tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
            tuple(int(np.asarray(tbl.data).size) for tbl in tables),
            tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
            np.dtype(eval_dtype).str,
            None
            if symmetry_source_direction is None
            else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
        )
        payload = wrangler._get_cached_nearfield_payload(
            cache_key, wrangler.queue, tbl0, tables, eval_dtype
        )
        near_field = _get_list1_evaluator(
            wrangler, out_knl, payload["table_data_shapes"], wrangler.list1_extra_kwargs
        )
        if _scaling_power_and_log_flag(near_field) is None:
            return False, "unsupported custom List 1 scaling policy"

        return True, "ok"

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return

        from sumpy.e2p import E2PFromSingleBox
        from sumpy.p2e import P2EFromSingleBox
        import sumpy.expansion.local as sel

        w = self.wrangler
        cfg = self.config
        queue = w.queue
        actx = w._actx
        tree = w.tree
        trav = w.traversal
        dim = int(tree.dimensions)
        q = int(w.quad_order)
        n_q = q**dim
        dtype = np.dtype(w.dtype)

        out_knl = w.tree_indep.target_kernels[0]
        kname = repr(out_knl)
        tables = w.near_field_table[kname]
        tbl0 = tables[0]
        table_ext = float(tbl0.source_box_extent)
        table_start_lev = int(round(math.log2(float(tree.root_extent) / table_ext)))

        # Reuse volumential's standard near-field payload & canonical Loopy CSR plan
        symmetry_source_direction = _extract_symmetry_source_direction(
            out_knl, w.source_extra_kwargs, queue
        )
        for tbl in tables:
            tbl.symmetry_source_direction = symmetry_source_direction
        eval_dtype = _list1_eval_dtype(w.dtype, out_knl)
        cache_key = (
            repr(out_knl),
            tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
            tuple(int(np.asarray(tbl.data).size) for tbl in tables),
            tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
            np.dtype(eval_dtype).str,
            None
            if symmetry_source_direction is None
            else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
        )
        payload = w._get_cached_nearfield_payload(
            cache_key, queue, tbl0, tables, eval_dtype
        )
        near_field = _get_list1_evaluator(
            w, out_knl, payload["table_data_shapes"], w.list1_extra_kwargs
        )
        scaling_info = _scaling_power_and_log_flag(near_field)
        if scaling_info is None:
            raise RuntimeError(
                "PDEConformingBoxcodeEngine requires canonical or per-level scaling policy"
            )
        scaling_power, has_log_disp = scaling_info
        policy = near_field.get_kernel_scaling_policy("sbox")
        near_field._check_single_table_source_levels(
            queue, trav.neighbor_source_boxes_lists, tree.box_levels, table_start_lev
        )
        orbit_data = payload["get_grouped_orbit_matrices"]()
        particle_local_ids = _compute_box_local_ids(queue, tree, tbl0.n_q_points)

        aligned_nboxes = int(tree.box_centers.shape[1])
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(tree.box_target_counts_nonchild)] = (
            tree.box_target_counts_nonchild.get(queue)
        )

        plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=orbit_data,
            box_centers=tree.box_centers.get(queue),
            box_levels=tree.box_levels.get(queue),
            box_target_starts=tree.box_target_starts.get(queue),
            box_target_counts=counts_host,
            particle_local_ids=particle_local_ids.get(queue),
            target_boxes=trav.target_boxes.get(queue),
            neighbor_source_boxes_starts=trav.neighbor_source_boxes_starts.get(queue),
            neighbor_source_boxes_lists=trav.neighbor_source_boxes_lists.get(queue),
            root_extent=float(tree.root_extent),
            table_root_extent=float(table_ext),
            table_starting_level=int(table_start_lev),
            case_encoding_bias=float(near_field.extra_kwargs["case_encoding_bias"]),
            scaling_power=scaling_power,
            has_log_disp=has_log_disp,
            per_level_tables=(policy.mode == "per_level_tables"),
            potential_kind=int(w.potential_kind),
        )
        if plan is None:
            raise RuntimeError("PDEConformingBoxcodeEngine requires fully populated q^d boxes")

        # Match tbl0.q_points (in [0, table_ext]^d) to C-order unit GL grid in [-1/2, 1/2]^d
        xi_1d, w_1d, _, C_gl_to_cheb_1d = _build_1d_gl_to_cheb(q)
        pts_tbl_unit = np.asarray(tbl0.q_points, dtype=np.float64).T / table_ext - 0.5
        strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
        tbl_to_c = np.zeros(n_q, dtype=np.int64)
        for ax in range(dim):
            idx_ax = np.argmin(np.abs(pts_tbl_unit[ax, :, None] - xi_1d[None, :]), axis=1)
            tbl_to_c += idx_ax * strides[ax]
        if len(np.unique(tbl_to_c)) != n_q:
            raise RuntimeError("tbl0.q_points did not form a bijection with tensor-product GL grid")
        c_to_tbl = np.empty(n_q, dtype=np.int64)
        c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

        box_gidx_tbl = plan.box_gather_idx_dev.get(queue=queue)
        tgt_gidx_tbl = plan.target_gather_idx_dev.get(queue=queue)
        box_gidx_c = np.ascontiguousarray(box_gidx_tbl[:, c_to_tbl], dtype=np.int64)
        tgt_gidx_c = np.ascontiguousarray(tgt_gidx_tbl[:, c_to_tbl], dtype=np.int64)

        grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
        pts_c_unit = np.stack([g.ravel() for g in grids], axis=0)
        w_c_unit = w_1d
        for _ in range(dim - 1):
            w_c_unit = np.multiply.outer(w_c_unit, w_1d)
        w_c_unit = w_c_unit.ravel()

        # Octant even/odd butterfly metadata for 2^d-way modal-to-nodal decode
        oct_meta = _build_octant_butterfly_meta(queue, dim, q, dtype)

        # Source modal basis + optional oblique muted-bubble elimination
        modes_src = select_chebyshev_mode_indices(dim, q, cfg.source_truncation)
        mode_flat_idx = np.array(
            [sum(m[a] * int(strides[a]) for a in range(dim)) for m in modes_src],
            dtype=np.int32,
        )
        n_src_raw = len(modes_src)
        if cfg.strip_muted:
            P_act, R_act, P_mut, U_mut = _strip_muted_bubbles_basis(dim, modes_src, pts_c_unit)
        else:
            eye_s = np.eye(n_src_raw, dtype=np.float64)
            P_act, R_act = eye_s, eye_s
            P_mut = np.zeros((0, n_src_raw), dtype=np.float64)
            U_mut = np.zeros((n_q, 0), dtype=np.float64)
        n_src = R_act.shape[1]

        V_axes = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
        V_src_raw = np.column_stack(
            [np.prod([V_axes[a][:, m[a]] for a in range(dim)], axis=0) for m in modes_src]
        )
        V_src = np.ascontiguousarray(V_src_raw @ R_act, dtype=np.float64)

        # Local particular solution S_up_raw (exact O_h-symmetric on active + Phi^2 w on muted)
        S_up_oh = _build_exact_oh_symmetric_particular_solver_cheb(dim, modes_src, pts_c_unit)
        S_up_act = np.ascontiguousarray(S_up_oh @ R_act, dtype=np.float64)
        if P_mut.shape[0] > 0:
            S_up_raw = np.ascontiguousarray(S_up_act @ P_act + U_mut @ P_mut, dtype=np.float64)
        else:
            S_up_raw = S_up_act

        src_raw_par = [_mode_parity(m) for m in modes_src]
        S_up_oct = _fold_modal_to_octant_matrix(S_up_raw, src_raw_par, oct_meta)

        # Probe Sumpy's exact LinearPDEConformingVolumeTaylor H_{deg_H} basis.
        # Unaliased GL rank bound: H_{q+1} for q >= 4, H_3 for q == 3, H_1 for q == 2.
        default_hd = q + 1 if q >= 4 else (3 if q == 3 else 1)
        deg_H = default_hd if cfg.harm_deg is None else int(cfg.harm_deg)
        loc_H = sel.LinearPDEConformingVolumeTaylorLocalExpansion(out_knl, deg_H)
        n_tgt_H = len(loc_H)
        if n_tgt_H > n_q:
            raise ValueError(
                f"Harmonic basis H_{deg_H} has {n_tgt_H} modes, exceeding {q}^{dim}={n_q} "
                "Gauss-Legendre nodes; reduce harm_deg."
            )
        h_ids = list(loc_H.get_coefficient_identifiers())
        h_par = [_mode_parity(mi) for mi in h_ids]
        l2p_H_knl = E2PFromSingleBox(loc_H, [out_knl])
        eye_H = np.eye(n_tgt_H, dtype=np.float64)
        tgt_tile = np.tile(pts_c_unit, (1, n_tgt_H))
        h_starts = np.arange(n_tgt_H + 1, dtype=np.int32) * n_q
        pot_H_dev = l2p_H_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_tgt_H), dtype=np.float64)),
            targets=obj_array_1d(
                [actx.from_numpy(np.ascontiguousarray(tgt_tile[a])) for a in range(dim)]
            ),
            target_boxes=actx.from_numpy(np.arange(n_tgt_H, dtype=np.int32)),
            box_target_starts=actx.from_numpy(h_starts),
            box_target_counts_nonchild=actx.from_numpy(np.full(n_tgt_H, n_q, dtype=np.int32)),
            src_expansions=actx.from_numpy(eye_H),
            rscale=1.0,
            src_base_ibox=0,
        )
        if isinstance(pot_H_dev, (list, tuple)) or (
            isinstance(pot_H_dev, np.ndarray) and pot_H_dev.dtype == object
        ):
            pot_H_dev = pot_H_dev[0]
        V_H = np.ascontiguousarray(
            actx.to_numpy(pot_H_dev).reshape(n_tgt_H, n_q).T, dtype=np.float64
        )
        V_H_oct = _fold_modal_to_octant_matrix(V_H, h_par, oct_meta)

        # Column-equilibrated weighted least-squares projector P_H onto span(V_H)
        sw = np.sqrt(w_c_unit)
        V_H_w = V_H * sw[:, None]
        col_norms = np.linalg.norm(V_H_w, axis=0)
        U_h, s_h, Vt_h = np.linalg.svd(V_H_w / col_norms[None, :], full_matrices=False)
        if float(s_h[-1]) <= 1e-12 * float(s_h[0]):
            raise ValueError(
                f"Harmonic basis H_{deg_H} is rank-deficient on {q}^{dim} GL grid "
                f"(cond={s_h[0] / max(s_h[-1], 1e-300):.2e}); reduce harm_deg."
            )
        P_H = ((Vt_h.T / s_h[None, :]) / col_norms[:, None]) @ (U_h.T * sw[None, :])
        err_eq = np.max(
            np.abs((col_norms[:, None] * (P_H @ V_H - np.eye(n_tgt_H))) / col_norms[None, :])
        )
        if err_eq >= 1e-11:
            raise RuntimeError(f"P_H equilibrated residual too large: {err_eq:.2e}")

        # Compress only the active List 1 cases in this traversal
        pair_case_host = plan.pair_case_dev.get(queue=queue)
        pair_mat_host = plan.pair_mat_id_dev.get(queue=queue)
        pair_scale_host = plan.pair_scale_dev.get(queue=queue)
        n_orbits = int(orbit_data.canonical_matrices.shape[1])

        if plan.n_pairs > 0:
            pair_tlev = pair_mat_host // n_orbits
            unique_keys = sorted(
                {(int(tl), int(c)) for tl, c in zip(pair_tlev, pair_case_host, strict=True)}
            )
        else:
            unique_keys = [(0, 0)]
        key_to_cid = {k: i for i, k in enumerate(unique_keys)}
        n_comp_cases = len(unique_keys)
        T_cases = np.empty((n_comp_cases, n_tgt_H, n_src), dtype=dtype)

        self_cids = {
            cid
            for cid, cv in enumerate(tbl0.interaction_case_vecs)
            if all(int(v) == 0 for v in cv)
        }
        for idx_k, (tlev, cid) in enumerate(unique_keys):
            oid = int(orbit_data.case_to_orbit[cid])
            fwd = orbit_data.case_fwd_perm[cid]
            Mc = orbit_data.canonical_matrices[tlev, oid]
            M_tbl = Mc[np.ix_(fwd, fwd)].T
            M_c = M_tbl[np.ix_(c_to_tbl, c_to_tbl)]
            M_on_src = M_c @ V_src
            if cid in self_cids:
                tbl_lev_ext = float(tables[tlev].source_box_extent)
                M_on_src = M_on_src - (tbl_lev_ext * tbl_lev_ext) * S_up_act
            T_cases[idx_k] = (P_H @ M_on_src).astype(dtype, copy=False)

        if plan.n_pairs > 0:
            pair_comp_cid = np.array(
                [
                    key_to_cid[(int(tl), int(c))]
                    for tl, c in zip(pair_tlev, pair_case_host, strict=True)
                ],
                dtype=np.int32,
            )
        else:
            pair_comp_cid = np.zeros(1, dtype=np.int32)

        # Probe Sumpy P2M & L2P tail once per distinct FMM order at unit scale
        self._p2m_by_order: dict[int, tuple[_ParitySparseMatrixDev, np.ndarray, bool]] = {}
        self._l2p_tail_by_order: dict[
            int, tuple[int, _ParitySparseMatrixDev | None, np.ndarray, bool]
        ] = {}
        for ord_val in sorted({int(o) for o in w.level_orders}):
            mp_exp = w.tree_indep.multipole_expansion(ord_val)
            mp_use_rscale = bool(getattr(mp_exp, "use_rscale", True))
            mp_degs = np.array(
                [sum(mi) for mi in mp_exp.get_coefficient_identifiers()], dtype=np.int32
            )
            p2m_knl = P2EFromSingleBox(mp_exp, [out_knl])
            pts_tile = np.tile(pts_c_unit, (1, n_src))
            starts_p = np.arange(n_src + 1, dtype=np.int32) * n_q
            str_p = (w_c_unit[:, None] * V_src).T.ravel()
            mp_dev = p2m_knl(
                actx,
                centers=actx.from_numpy(np.zeros((dim, n_src), dtype=np.float64)),
                sources=actx.from_numpy(pts_tile),
                source_boxes=actx.from_numpy(np.arange(n_src, dtype=np.int32)),
                box_source_starts=actx.from_numpy(starts_p),
                box_source_counts_nonchild=actx.from_numpy(np.full(n_src, n_q, dtype=np.int32)),
                strengths=[actx.from_numpy(np.ascontiguousarray(str_p))],
                rscale=1.0,
                nboxes=n_src,
                tgt_base_ibox=0,
            )
            if isinstance(mp_dev, (list, tuple)) or (
                isinstance(mp_dev, np.ndarray) and mp_dev.dtype == object
            ):
                mp_dev = mp_dev[0]
            M_p2m_ref = np.ascontiguousarray(actx.to_numpy(mp_dev).T, dtype=dtype)
            self._p2m_by_order[ord_val] = (
                _pack_parity_matrix(queue, M_p2m_ref),
                mp_degs,
                mp_use_rscale,
            )

            loc_exp = w.tree_indep.local_expansion(ord_val)
            loc_use_rscale = bool(getattr(loc_exp, "use_rscale", True))
            loc_ids = list(loc_exp.get_coefficient_identifiers())
            n_loc = len(loc_ids)
            loc_degs = np.array([sum(mi) for mi in loc_ids], dtype=np.int32)
            n_copy = min(n_loc, n_tgt_H)
            if loc_ids[:n_copy] != h_ids[:n_copy]:
                raise RuntimeError(
                    "Sumpy local expansion prefix does not match LinearPDEConforming basis"
                )
            tail_oct_dev = None
            if (not cfg.truncate_l2p) and n_loc > n_tgt_H:
                n_tail = n_loc - n_tgt_H
                l2p_full_knl = E2PFromSingleBox(loc_exp, [out_knl])
                eye_tail = np.zeros((n_tail, n_loc), dtype=np.float64)
                for k in range(n_tail):
                    eye_tail[k, n_tgt_H + k] = 1.0
                t_tile = np.tile(pts_c_unit, (1, n_tail))
                ts_tail = np.arange(n_tail + 1, dtype=np.int32) * n_q
                pt_dev = l2p_full_knl(
                    actx,
                    centers=actx.from_numpy(np.zeros((dim, n_tail), dtype=np.float64)),
                    targets=obj_array_1d(
                        [actx.from_numpy(np.ascontiguousarray(t_tile[a])) for a in range(dim)]
                    ),
                    target_boxes=actx.from_numpy(np.arange(n_tail, dtype=np.int32)),
                    box_target_starts=actx.from_numpy(ts_tail),
                    box_target_counts_nonchild=actx.from_numpy(
                        np.full(n_tail, n_q, dtype=np.int32)
                    ),
                    src_expansions=actx.from_numpy(eye_tail),
                    rscale=1.0,
                    src_base_ibox=0,
                )
                if isinstance(pt_dev, (list, tuple)) or (
                    isinstance(pt_dev, np.ndarray) and pt_dev.dtype == object
                ):
                    pt_dev = pt_dev[0]
                M_tail = np.ascontiguousarray(
                    actx.to_numpy(pt_dev).reshape(n_tail, n_q).T, dtype=np.float64
                )
                tail_par = [_mode_parity(mi) for mi in loc_ids[n_tgt_H:]]
                M_tail_oct = _fold_modal_to_octant_matrix(M_tail, tail_par, oct_meta)
                tail_oct_dev = _pack_parity_matrix(queue, M_tail_oct.astype(dtype), tol=0.0)
            self._l2p_tail_by_order[ord_val] = (
                n_copy,
                tail_oct_dev,
                loc_degs,
                loc_use_rscale,
            )

        # Map tree box ids -> compact active_idx / target_pos
        box_levels = tree.box_levels.get(queue=queue).astype(np.int32)
        counts_nc = tree.box_target_counts_nonchild.get(queue=queue)
        n_boxes_total = int(box_levels.size)
        box_starts_src = tree.box_source_starts.get(queue=queue)
        box_starts_tgt = tree.box_target_starts.get(queue=queue)
        box_to_active = np.full(n_boxes_total, -1, dtype=np.int32)
        box_to_tgt_pos = np.full(n_boxes_total, -1, dtype=np.int32)
        min_pid_to_active = {
            int(np.min(box_gidx_c[i])): i for i in range(plan.n_active_boxes)
        }
        min_pid_to_tgt_pos = {
            int(np.min(tgt_gidx_c[i])): i for i in range(plan.n_tboxes)
        }
        for bid in range(n_boxes_total):
            if int(counts_nc[bid]) == n_q:
                ai = min_pid_to_active.get(int(box_starts_src[bid]), -1)
                if ai >= 0:
                    box_to_active[bid] = ai
                tp = min_pid_to_tgt_pos.get(int(box_starts_tgt[bid]), -1)
                if tp >= 0:
                    box_to_tgt_pos[bid] = tp

        tbox_levels = np.empty(plan.n_tboxes, dtype=np.int32)
        tbox_active_idx = np.empty(plan.n_tboxes, dtype=np.int32)
        for bid in range(n_boxes_total):
            tp = int(box_to_tgt_pos[bid])
            if tp >= 0:
                tbox_levels[tp] = int(box_levels[bid])
                tbox_active_idx[tp] = int(box_to_active[bid])
        tbox_ext = float(tree.root_extent) * (0.5 ** tbox_levels.astype(np.float64))

        self.dim = dim
        self.q = q
        self.n_q = n_q
        self.n_src = n_src
        self.n_src_raw = n_src_raw
        self.n_tgt_H = n_tgt_H
        self.harm_deg = deg_H
        self.n_comp_cases = n_comp_cases
        self.dtype = dtype
        self.plan = plan
        self._oct_meta = oct_meta
        self._box_to_active = box_to_active
        self._box_to_tgt_pos = box_to_tgt_pos
        self._tbox_active_dev = cla.to_device(queue, tbox_active_idx)
        self._tbox_range_dev = cla.to_device(
            queue, np.arange(plan.n_tboxes, dtype=np.int32)
        )
        self._tbox_b2_dev = cla.to_device(queue, (tbox_ext * tbox_ext).astype(dtype))
        self._box_gidx_c_dev = cla.to_device(queue, box_gidx_c)
        self._tgt_gidx_c_dev = cla.to_device(queue, tgt_gidx_c)
        self._c1d_dev = tuple([cla.to_device(queue, C_gl_to_cheb_1d.astype(dtype))] * dim)
        self._mode_flat_idx_dev = cla.to_device(queue, mode_flat_idx)
        self._p_act_parity = (
            _pack_parity_matrix(queue, np.ascontiguousarray(P_act, dtype=dtype))
            if cfg.strip_muted and n_src < n_src_raw
            else None
        )
        self._S_up_oct_parity = _pack_parity_matrix(queue, S_up_oct.astype(dtype), tol=0.0)
        self._V_H_oct_parity = _pack_parity_matrix(queue, V_H_oct.astype(dtype), tol=0.0)
        self._T_cases_T_dev = cla.to_device(
            queue, np.ascontiguousarray(np.transpose(T_cases, (0, 2, 1)))
        )
        self._pair_cid_dev = cla.to_device(queue, pair_comp_cid)
        self._pair_scale_dev = cla.to_device(queue, pair_scale_host.astype(dtype))
        self.table_bytes = int(self._T_cases_T_dev.nbytes)

        # Tree-order inverse canonical GL weights for recovering bare f from src_weights
        inv_w_tree = np.zeros(int(tree.nsources), dtype=dtype)
        for bid in range(n_boxes_total):
            ai = int(box_to_active[bid])
            if ai >= 0:
                b_l = float(tree.root_extent) * (0.5 ** int(box_levels[bid]))
                inv_w_tree[box_gidx_c[ai]] = (1.0 / ((b_l**dim) * w_c_unit)).astype(dtype)
        self._inv_w_tree_dev = cla.to_device(queue, inv_w_tree)

        # 2D Laplace rank-1 log displacement normalized by V_H[0, 0] == global_scaling_const
        if plan.disp_source_factor_dev is not None:
            v0 = float(V_H[0, 0])
            if not np.allclose(V_H[:, 0], v0, rtol=1e-12, atol=1e-13):
                raise RuntimeError(
                    "Expected mode 0 of Sumpy LinearPDEConforming basis to be constant"
                )
            int_V_src = ((table_ext**dim) / v0) * (w_c_unit @ V_src)
            self._disp_w_src_dev: cla.Array | None = cla.to_device(
                queue, np.ascontiguousarray(int_V_src, dtype=dtype)
            )
            self._disp_source_factor_dev: cla.Array | None = cla.to_device(
                queue, plan.disp_source_factor_dev.get(queue=queue).astype(dtype)
            )
        else:
            self._disp_w_src_dev = None
            self._disp_source_factor_dev = None

        self._p2m_level_cache: dict[int, tuple[cla.Array, cla.Array, cla.Array]] = {}
        self._l2p_level_cache: dict[
            int, tuple[cla.Array, cla.Array, cla.Array, cla.Array | None]
        ] = {}
        self._setup_done = True

    def _encode_src_modes(
        self, values_tree_dev: cla.Array, *, is_weighted: bool
    ) -> tuple[cla.Array, cla.Array, cl.Event]:
        """Separable O(q^{d+1}) 1D Chebyshev transform -> ``(src_raw, src_act, evt)``."""
        queue = self.wrangler.queue
        tf = self.config.transform
        kind, wg = resolve_transform_kind(queue, tf)
        alloc = self._mem_pool
        n_act = self.plan.n_active_boxes
        q_shape = (self.q,) * self.dim

        f_flat, evt = gather_leaf_particles(
            queue,
            values_tree_dev.reshape(1, int(values_tree_dev.size)),
            self._box_gidx_c_dev,
            weights_dev=(self._inv_w_tree_dev if is_weighted else None),
            transform=tf,
            cache_owner=self,
            allocator=alloc,
        )
        f_nd = f_flat.reshape(n_act, *q_shape)
        cheb_nd, evt = tensor_contract_nd(
            queue,
            f_nd,
            self._c1d_dev,
            transform=tf,
            cache_owner=self,
            wait_for=[evt],
            allocator=alloc,
        )
        del f_flat, f_nd

        src_raw = cla.empty(queue, (n_act, self.n_src_raw), dtype=self.dtype, allocator=alloc)
        ex_ext = _get_exec(
            self,
            queue.context,
            ("extract_modes", self.dtype.str, kind, wg),
            lambda: _make_extract_modes_kernel(self.dtype, kind, wg),
        )
        evt, _ = ex_ext(
            queue,
            x=cheb_nd.reshape(n_act, self.n_q),
            mode_idx=self._mode_flat_idx_dev,
            out=src_raw,
            n_boxes=n_act,
            n_q=self.n_q,
            n_modes=self.n_src_raw,
            wait_for=[evt],
        )
        del cheb_nd
        if self._p_act_parity is None:
            return src_raw, src_raw, evt

        src_act = cla.empty(queue, (n_act, self.n_src), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            src_raw,
            self._p_act_parity,
            src_act,
            n_boxes=n_act,
            accumulate=False,
            wait_for=[evt],
        )
        return src_raw, src_act, evt

    def _run_parity_matvec(
        self,
        x_dev: cla.Array,
        pmat: _ParitySparseMatrixDev,
        out_dev: cla.Array,
        *,
        n_boxes: int,
        src_idx_dev: cla.Array | None = None,
        dst_idx_dev: cla.Array | None = None,
        box_scale_dev: cla.Array | None = None,
        out_scale_dev: cla.Array | None = None,
        accumulate: bool = False,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        queue = self.wrangler.queue
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        has_idx = src_idx_dev is not None
        has_bs = box_scale_dev is not None
        has_os = out_scale_dev is not None
        ex = _get_exec(
            self,
            queue.context,
            ("parity_mv", self.dtype.str, has_bs, has_os, has_idx, accumulate, kind, wg),
            lambda: _make_parity_batched_matvec_kernel(
                val_dtype=self.dtype,
                has_box_scale=has_bs,
                has_out_scale=has_os,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        kwargs: dict[str, Any] = dict(
            x=x_dev,
            mat_vals=pmat.mat_vals_dev,
            row_starts=pmat.row_starts_dev,
            col_idx=pmat.col_idx_dev,
            out=out_dev,
            n_boxes=n_boxes,
            n_in=pmat.n_in,
            n_out=pmat.n_out,
            n_nnz=pmat.n_nnz,
            wait_for=wait_for or [],
        )
        if has_idx:
            kwargs["n_x_boxes"] = int(x_dev.shape[0])
            kwargs["n_out_boxes"] = int(out_dev.shape[0])
            kwargs["src_idx"] = src_idx_dev
            kwargs["dst_idx"] = dst_idx_dev
        if has_bs:
            kwargs["box_scale"] = box_scale_dev
        if has_os:
            kwargs["out_scale"] = out_scale_dev
        evt, _ = ex(queue, **kwargs)
        return evt

    def _run_octant_butterfly_scatter(
        self,
        y_oct_dev: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        queue = self.wrangler.queue
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        om = self._oct_meta
        ex = _get_exec(
            self,
            queue.context,
            ("oct_bfly", om.n_par, om.n_oct, om.n_q, self.dtype.str, accumulate, kind, wg),
            lambda: _make_octant_butterfly_scatter_kernel(
                n_par=om.n_par,
                n_oct=om.n_oct,
                n_q=om.n_q,
                val_dtype=self.dtype,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        evt, _ = ex(
            queue,
            y_oct=y_oct_dev,
            node_oct_idx=om.node_oct_idx_dev,
            node_par_signs=om.node_par_signs_dev,
            tgt_gidx=self._tgt_gidx_c_dev,
            pot=pot_dev,
            n_tboxes=self.plan.n_tboxes,
            n_pts=int(pot_dev.size),
            wait_for=wait_for or [],
        )
        return evt

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        self._pending_h_accum = None
        self._cached_src_raw = None
        self._cached_src_act = None

    # --- Stage 1: Parity-blocked compressed P2M ---

    def form_multipoles(
        self,
        level_start_source_box_nrs,
        source_boxes,
        src_weights,
    ):
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        actx = w._actx
        mpoles = w.multipole_expansion_zeros(actx)

        src_w0 = src_weights[0].with_queue(queue)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(src_w0, is_weighted=True)
        # Only cache encoded source modes during a driver-owned single-field FMM pass so
        # standalone eval_direct() calls can never consume a stale field from form_multipoles().
        if self.config.reuse_encoded_src and getattr(w, "_pde_driver_pass_active", False):
            src_raw_dev.add_event(evt)
            src_act_dev.add_event(evt)
            self._cached_src_raw = src_raw_dev
            self._cached_src_act = src_act_dev
        else:
            self._cached_src_raw = None
            self._cached_src_act = None

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts = self._p2m_level_starts_host
        src_boxes_host = self._p2m_src_boxes_host
        assert src_boxes_host is not None

        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            ord_val = int(w.level_orders[lev])
            pmat, mp_degs, mp_use_rscale = self._p2m_by_order[ord_val]
            src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
            if lev not in self._p2m_level_cache:
                lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                b_l = float(w.tree.root_extent) * (0.5**lev)
                rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                out_sc = ((b_l**self.dim) * ((b_l / rs_l) ** mp_degs)).astype(self.dtype)
                self._p2m_level_cache[lev] = (
                    cla.to_device(queue, act_ids),
                    cla.to_device(queue, dst_ids),
                    cla.to_device(queue, out_sc),
                )
            act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[lev]
            evt = self._run_parity_matvec(
                src_act_dev,
                pmat,
                mp_view,
                n_boxes=stop - start,
                src_idx_dev=act_ids_dev,
                dst_idx_dev=dst_ids_dev,
                out_scale_dev=out_sc_dev,
                accumulate=False,
                wait_for=[evt],
            )
            mp_view.add_event(evt)

        return mpoles, w._stage_timing(timing_start)

    # --- Stage 2: Compressed List 1 into H_{deg_H} + Online Octant-Folded u_p ---

    def eval_direct(
        self,
        mode_coefs,
        *,
        defer_decode: bool = False,
    ):
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        alloc = self._mem_pool
        plan = self.plan
        om = self._oct_meta
        kind, wg = resolve_transform_kind(queue, self.config.transform)

        if (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
        ):
            src_raw_dev = self._cached_src_raw
            src_act_dev = self._cached_src_act
            self._cached_src_raw = None
            self._cached_src_act = None
            evt = cl.enqueue_marker(
                queue,
                wait_for=list(getattr(src_raw_dev, "events", ()))
                + list(getattr(src_act_dev, "events", ())),
            )
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            f_dev = mode_coefs.with_queue(queue)
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(f_dev, is_weighted=False)

        # 1. Online local particular solution u_p via 2^d-way octant-folded matvec + butterfly scatter
        y_oct_up = cla.empty(
            queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
        )
        evt = self._run_parity_matvec(
            src_raw_dev,
            self._S_up_oct_parity,
            y_oct_up,
            n_boxes=plan.n_tboxes,
            src_idx_dev=self._tbox_active_dev,
            dst_idx_dev=self._tbox_range_dev,
            box_scale_dev=self._tbox_b2_dev,
            accumulate=False,
            wait_for=[evt],
        )
        if src_raw_dev is not src_act_dev:
            del src_raw_dev

        pot = w.output_zeros()
        evt = self._run_octant_butterfly_scatter(
            y_oct_up, pot[0], accumulate=False, wait_for=[evt]
        )
        del y_oct_up

        # 2. Compressed List 1 CSR directly into u_H (n_tboxes, n_tgt_H)
        has_disp = self._disp_w_src_dev is not None
        box_disp_mass = None
        if has_disp:
            assert self._disp_source_factor_dev is not None
            assert self._disp_w_src_dev is not None
            ex_dm = _get_exec(
                self,
                queue.context,
                ("matvec", self.dtype.str, True, False, False, False, kind, wg),
                lambda: _make_batched_matvec_kernel(
                    val_dtype=self.dtype,
                    has_box_scale=True,
                    has_out_scale=False,
                    has_box_indices=False,
                    accumulate=False,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            box_disp_mass = cla.empty(
                queue, (plan.n_active_boxes, 1), dtype=self.dtype, allocator=alloc
            )
            evt, _ = ex_dm(
                queue,
                x=src_act_dev,
                mat=self._disp_w_src_dev.reshape(1, self.n_src),
                out=box_disp_mass,
                box_scale=self._disp_source_factor_dev,
                n_boxes=plan.n_active_boxes,
                n_in=self.n_src,
                n_out=1,
                wait_for=[evt],
            )
            box_disp_mass = box_disp_mass.reshape(plan.n_active_boxes)

        u_H = cla.empty(
            queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
        )
        ex_l1 = _get_exec(
            self,
            queue.context,
            ("comp_list1", self.n_src, self.n_tgt_H, self.dtype.str, has_disp, kind, wg),
            lambda: _make_compressed_list1_csr_kernel(
                n_src=self.n_src,
                n_tgt=self.n_tgt_H,
                val_dtype=self.dtype,
                has_disp=has_disp,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        l1_kwargs: dict[str, Any] = dict(
            src_l2=src_act_dev,
            T_cases_T=self._T_cases_T_dev,
            csr_starts=plan.csr_starts_dev,
            pair_sbox=plan.pair_sbox_dev,
            pair_case_idx=self._pair_cid_dev,
            pair_scale=self._pair_scale_dev,
            u_H=u_H,
            n_active_boxes=plan.n_active_boxes,
            n_tboxes=plan.n_tboxes,
            n_pairs_buf=max(plan.n_pairs, 1),
            n_cases=self.n_comp_cases,
            wait_for=[evt],
        )
        if has_disp:
            l1_kwargs["box_disp_mass"] = box_disp_mass
        evt, _ = ex_l1(queue, **l1_kwargs)
        del src_act_dev
        if box_disp_mass is not None:
            del box_disp_mass

        if defer_decode:
            u_H.add_event(evt)
            self._pending_h_accum = u_H
        else:
            self._pending_h_accum = None
            y_oct_h = cla.empty(
                queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_parity,
                y_oct_h,
                n_boxes=plan.n_tboxes,
                accumulate=False,
                wait_for=[evt],
            )
            del u_H
            evt = self._run_octant_butterfly_scatter(
                y_oct_h, pot[0], accumulate=True, wait_for=[evt]
            )
            del y_oct_h

        pot[0].add_event(evt)
        return pot, w._stage_timing(timing_start)

    # --- Stage 3: Zero-Flop L2P + Single Octant-Folded Target Decode ---

    def eval_locals(
        self,
        level_start_target_box_nrs,
        target_boxes,
        local_exps,
    ):
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue
        actx = w._actx
        alloc = self._mem_pool
        plan = self.plan
        om = self._oct_meta
        kind, wg = resolve_transform_kind(queue, self.config.transform)

        if self._pending_h_accum is not None:
            u_H = self._pending_h_accum
            self._pending_h_accum = None
            evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))
        else:
            u_H = cla.zeros(
                queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
            )
            evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts = self._l2p_level_starts_host
        tboxes_host = self._l2p_tgt_boxes_host
        assert tboxes_host is not None

        ex_add = _get_exec(
            self,
            queue.context,
            ("zero_flop_l2p", self.dtype.str, kind, wg),
            lambda: _make_zero_flop_l2p_add_kernel(self.dtype, kind, wg),
        )

        # 1. Zero-flop L2P: add rscale-scaled local_exps directly into u_H
        tail_work: list[
            tuple[int, cla.Array, cla.Array, cla.Array, _ParitySparseMatrixDev, cla.Array]
        ] = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            ord_val = int(w.level_orders[lev])
            n_copy, tail_oct_pmat, loc_degs, loc_use_rscale = self._l2p_tail_by_order[ord_val]
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_level_cache:
                lev_tboxes = tboxes_host[start:stop].astype(np.int32)
                tgt_pos = self._box_to_tgt_pos[lev_tboxes].astype(np.int32)
                valid = tgt_pos >= 0
                lev_tboxes = lev_tboxes[valid]
                tgt_pos = tgt_pos[valid]
                loc_ids = (lev_tboxes - int(tgt_lev_start_ibox)).astype(np.int32)
                b_l = float(w.tree.root_extent) * (0.5**lev)
                rs_l = float(w.level_to_rscale(lev)) if loc_use_rscale else 1.0
                h_sc = ((b_l / rs_l) ** loc_degs[:n_copy]).astype(self.dtype)
                tail_sc_dev = (
                    cla.to_device(
                        queue,
                        ((b_l / rs_l) ** loc_degs[self.n_tgt_H :]).astype(self.dtype),
                    )
                    if tail_oct_pmat is not None
                    else None
                )
                self._l2p_level_cache[lev] = (
                    cla.to_device(queue, tgt_pos),
                    cla.to_device(queue, loc_ids),
                    cla.to_device(queue, h_sc),
                    tail_sc_dev,
                )
            tgt_pos_dev, loc_ids_dev, h_sc_dev, tail_sc_dev = self._l2p_level_cache[lev]
            n_lev_valid = int(tgt_pos_dev.size)
            if n_lev_valid == 0:
                continue
            evt, _ = ex_add(
                queue,
                local_exps=loc_view,
                tgt_pos=tgt_pos_dev,
                loc_idx=loc_ids_dev,
                h_scale=h_sc_dev,
                u_H=u_H,
                n_lev_boxes=n_lev_valid,
                n_loc_boxes=int(loc_view.shape[0]),
                n_loc_coeffs=int(loc_view.shape[1]),
                n_tboxes=plan.n_tboxes,
                n_tgt_h=self.n_tgt_H,
                n_copy=n_copy,
                wait_for=[evt, *getattr(loc_view, "events", ())],
            )
            if tail_oct_pmat is not None and tail_sc_dev is not None:
                tail_work.append(
                    (
                        n_lev_valid,
                        loc_view,
                        loc_ids_dev,
                        tgt_pos_dev,
                        tail_oct_pmat,
                        tail_sc_dev,
                    )
                )

        # 2. Single 2^d-way octant-folded decode: u_H (+ optional tail) -> y_oct_h
        y_oct_h = cla.empty(
            queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
        )
        evt = self._run_parity_matvec(
            u_H,
            self._V_H_oct_parity,
            y_oct_h,
            n_boxes=plan.n_tboxes,
            accumulate=False,
            wait_for=[evt],
        )
        del u_H

        if tail_work:
            ex_tail = _get_exec(
                self,
                queue.context,
                ("gather_scale_tail", self.dtype.str, kind, wg),
                lambda: _make_gather_scale_tail_kernel(self.dtype, kind, wg),
            )
            for (
                n_lv,
                loc_view,
                loc_ids_dev,
                tgt_pos_dev,
                tail_oct_pmat,
                tail_sc_dev,
            ) in tail_work:
                n_tail = tail_oct_pmat.n_in
                tail_in = cla.empty(queue, (n_lv, n_tail), dtype=self.dtype, allocator=alloc)
                evt, _ = ex_tail(
                    queue,
                    local_exps=loc_view,
                    loc_idx=loc_ids_dev,
                    tail_scale=tail_sc_dev,
                    tail_out=tail_in,
                    n_lev_boxes=n_lv,
                    n_loc_boxes=int(loc_view.shape[0]),
                    n_loc_coeffs=int(loc_view.shape[1]),
                    tail_offset=self.n_tgt_H,
                    n_tail=n_tail,
                    wait_for=[evt, *getattr(loc_view, "events", ())],
                )
                evt = self._run_parity_matvec(
                    tail_in,
                    tail_oct_pmat,
                    y_oct_h,
                    n_boxes=n_lv,
                    src_idx_dev=self._tbox_range_dev[:n_lv],
                    dst_idx_dev=tgt_pos_dev,
                    accumulate=True,
                    wait_for=[evt],
                )
                del tail_in

        # 3. Fused octant butterfly + scatter directly into tree-order pot
        pot = w.output_zeros()
        evt = self._run_octant_butterfly_scatter(
            y_oct_h, pot[0], accumulate=False, wait_for=[evt]
        )
        del y_oct_h
        pot[0].add_event(evt)
        return pot, w._stage_timing(timing_start)


__all__ = [
    "PDEConformingBoxcodeEngine",
    "PDEConformingConfig",
    "normalize_pde_conforming_config",
    "select_chebyshev_mode_indices",
]

# vim: filetype=pyopencl:foldmethod=marker
