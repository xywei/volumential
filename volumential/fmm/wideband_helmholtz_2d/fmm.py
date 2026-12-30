# SPDX-License-Identifier: MIT
"""Top-level 2D wideband Helmholtz FMM evaluator and direct reference."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
from scipy.special import hankel1

from volumential.fmm.wideband_helmholtz_2d._eval_bound import (
    _run_bound_far_field_2d,
)
from volumential.fmm.wideband_helmholtz_2d._eval_streaming import (
    _run_streaming_far_field_2d,
)
from volumential.fmm.wideband_helmholtz_2d._workspace import (
    _WidebandHelmholtz2DWorkspaceBase,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    Helmholtz2DNormalization,
    PointsLayout2D,
    WidebandHelmholtz2DConfig,
    WidebandHelmholtz2DResult,
    _auto_ncrit,
    _load_c_lib,
    _normalize_dipoles_2d,
    _normalize_points_2d,
)


class WidebandHelmholtz2DFMM(_WidebandHelmholtz2DWorkspaceBase):
    """Compiled C99+OpenMP wideband 2D Helmholtz FMM evaluator.

    Constructs the adaptive 2D quadtree, exact interaction lists (Lists 1--4),
    and per-level low-frequency Graf and high-frequency Rokhlin diagonal
    translation operators once at initialization so repeated calls to
    :meth:`evaluate` with different charge or dipole vectors reuse the entire
    precomputation.

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    targets:
        Optional 2D target coordinates of shape ``(2, n_tgt)`` or
        ``(n_tgt, 2)``. When ``None``, potentials are evaluated at
        ``sources`` with self-interactions excluded.
    config:
        Solver configuration (:class:`WidebandHelmholtz2DConfig`).
    """

    def __init__(
        self,
        sources: np.ndarray,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz2DConfig | None = None,
    ) -> None:
        self._config = config if config is not None else WidebandHelmholtz2DConfig()
        self._eval_lock = threading.Lock()
        self._k = complex(self._config.k)
        self._alpha = (
            (0.25j) if self._config.normalization == "green" else (1.0 + 0.0j)
        )
        self._num_threads = (
            int(self._config.num_threads)
            if self._config.num_threads is not None
            else 0
        )

        sx, sy = _normalize_points_2d(sources, self._config.points_layout, "sources")
        self._n_src = int(sx.shape[0])
        if targets is None:
            self._same_src_tgt = True
            tx, ty = sx, sy
            self._n_tgt = self._n_src
        else:
            self._same_src_tgt = False
            tx, ty = _normalize_points_2d(
                targets, self._config.points_layout, "targets"
            )
            self._n_tgt = int(tx.shape[0])

        self._lib = _load_c_lib() if self._config.use_native_c else None
        self._backend = "c99_openmp" if self._lib is not None else "numpy"

        # Bounding square
        if self._n_src == 0 and self._n_tgt == 0:
            root_cx, root_cy, root_side = 0.0, 0.0, 1.0
        else:
            all_x = sx if self._same_src_tgt else np.concatenate([sx, tx])
            all_y = sy if self._same_src_tgt else np.concatenate([sy, ty])
            xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            span = max(xmax - xmin, ymax - ymin)
            if span == 0.0:
                span = 1.0
            root_side = span * (1.0 + 1e-12)
            root_cx = 0.5 * (xmin + xmax)
            root_cy = 0.5 * (ymin + ymax)

        self._root_side = root_side
        kd = abs(self._k) * root_side
        self._ncrit = (
            int(self._config.ncrit)
            if self._config.ncrit is not None
            else _auto_ncrit(max(self._n_src, self._n_tgt), self._config.tol, kd)
        )

        # Stage 1: Build adaptive quadtree + Lists 1..4
        t0 = time.perf_counter()
        self._build_tree(sx, sy, tx, ty, root_cx, root_cy, root_side)
        self._tree_s = time.perf_counter() - t0

        # Stage 2: Build per-level low-freq Graf & high-freq Rokhlin operators
        t1 = time.perf_counter()
        self._build_level_operators()
        self._setup_s = time.perf_counter() - t1
        self._bound_ws: dict[str, Any] | None = None
        self._bound_ws_built: bool = False

    @property
    def config(self) -> WidebandHelmholtz2DConfig:
        """Return the active :class:`WidebandHelmholtz2DConfig`."""
        return self._config

    @property
    def backend(self) -> str:
        """Return the active execution backend (``'c99_openmp'`` or ``'numpy'``)."""
        return self._backend

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz2DResult:
        """Evaluate the 2D Helmholtz potential (and optionally gradient).

        Parameters
        ----------
        charges:
            Optional complex charge strengths of shape ``(n_src,)``.
        dipstr:
            Optional complex dipole strengths of shape ``(n_src,)`` (paired
            with ``dipvec``).
        dipvec:
            Optional real 2D dipole unit/orientation vectors of shape
            ``(2, n_src)`` or ``(n_src, 2)``.
        dipoles:
            Optional complex 2D dipole vectors ``dipstr * dipvec`` of shape
            ``(2, n_src)`` or ``(n_src, 2)``. Mutually exclusive with
            ``(dipstr, dipvec)``.
        pg:
            Output flag: ``1`` for potential only, ``2`` for potential and
            gradient :math:`(\\partial_x u, \\partial_y u)`.

        Returns
        -------
        WidebandHelmholtz2DResult
            Evaluated potentials, optional gradients, timings, and tree/FMM
            diagnostics.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")

        has_chg = charges is not None
        dip_norm = _normalize_dipoles_2d(
            self._n_src, dipstr, dipvec, dipoles, self._config.points_layout
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        if has_chg:
            chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
            if chg_arr.shape[0] != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.shape[0]} != n_src={self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr_ord = np.ascontiguousarray(chg_ord.real, dtype=np.float64)
            ci_ord = np.ascontiguousarray(chg_ord.imag, dtype=np.float64)
        else:
            chg_ord = None
            cr_ord = np.empty(1, dtype=np.float64)
            ci_ord = np.empty(1, dtype=np.float64)

        if has_dip and dip_norm is not None:
            pxr_in, pxi_in, pyr_in, pyi_in = dip_norm
            pxr_ord = np.ascontiguousarray(pxr_in[self._src_perm], dtype=np.float64)
            pxi_ord = np.ascontiguousarray(pxi_in[self._src_perm], dtype=np.float64)
            pyr_ord = np.ascontiguousarray(pyr_in[self._src_perm], dtype=np.float64)
            pyi_ord = np.ascontiguousarray(pyi_in[self._src_perm], dtype=np.float64)
            px_ord = pxr_ord + 1j * pxi_ord
            py_ord = pyr_ord + 1j * pyi_ord
        else:
            pxr_ord = pxi_ord = pyr_ord = pyi_ord = np.empty(1, dtype=np.float64)
            px_ord = py_ord = None

        if self._n_tgt == 0 or self._n_src == 0:
            pot_empty = np.zeros(self._n_tgt, dtype=np.complex128)
            grad_empty = (
                np.zeros((2, self._n_tgt), dtype=np.complex128) if pg == 2 else None
            )
            return WidebandHelmholtz2DResult(
                potential=pot_empty,
                grad=grad_empty,
                timings={
                    "tree_s": self._tree_s,
                    "setup_s": self._setup_s,
                    "near_s": 0.0,
                    "far_s": 0.0,
                    "total_s": self._tree_s + self._setup_s,
                },
                stats={"n_boxes": self._n_boxes, "backend": self._backend},
            )

        with self._eval_lock:
            return self._evaluate_locked(
                has_chg,
                chg_ord,
                cr_ord,
                ci_ord,
                has_dip,
                px_ord,
                py_ord,
                pxr_ord,
                pxi_ord,
                pyr_ord,
                pyi_ord,
                pg,
            )

    def _evaluate_locked(
        self,
        has_chg: bool,
        chg_ord: np.ndarray | None,
        cr_ord: np.ndarray,
        ci_ord: np.ndarray,
        has_dip: bool,
        px_ord: np.ndarray | None,
        py_ord: np.ndarray | None,
        pxr_ord: np.ndarray,
        pxi_ord: np.ndarray,
        pyr_ord: np.ndarray,
        pyi_ord: np.ndarray,
        pg: int,
    ) -> WidebandHelmholtz2DResult:
        """Execute near-field and streaming wideband far-field passes under lock."""
        t_eval_start = time.perf_counter()
        n_tgt = self._n_tgt
        kr, ki = self._k.real, self._k.imag
        nt = self._num_threads
        lib = self._lib

        pot_r = np.zeros(n_tgt, dtype=np.float64)
        pot_i = np.zeros(n_tgt, dtype=np.float64)
        gx_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )

        par_flag = nt != 1
        if lib is not None and nt > 0:
            from loopty.runtime import set_num_threads

            set_num_threads(nt)

        # ---- 1. Near-Field List-1 P2P ----
        t0 = time.perf_counter()
        if lib is not None:
            if self._tgt_leaf_ids.size > 0 and self._l1_src_boxes.size > 0:
                lib.eval_p2p_list1_2d_c(
                    self._tgt_leaf_ids.size,
                    self._tgt_leaf_ids,
                    self._l1_ptr,
                    self._l1_src_boxes,
                    self._src_start,
                    self._src_end,
                    self._tgt_start,
                    self._tgt_end,
                    self._sx_ord,
                    self._sy_ord,
                    self._tx_ord,
                    self._ty_ord,
                    1 if has_chg else 0,
                    cr_ord,
                    ci_ord,
                    1 if has_dip else 0,
                    pxr_ord,
                    pxi_ord,
                    pyr_ord,
                    pyi_ord,
                    kr,
                    ki,
                    1 if self._same_src_tgt else 0,
                    pg,
                    nt,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                )
        else:
            pot_c = np.zeros(n_tgt, dtype=np.complex128)
            gx_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
            gy_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
            self._p2p_list1_numpy(
                has_chg, chg_ord, has_dip, px_ord, py_ord, pg, pot_c, gx_c, gy_c
            )
            pot_r[:] = pot_c.real
            pot_i[:] = pot_c.imag
            if pg == 2 and gx_c is not None and gy_c is not None:
                gx_r[:] = gx_c.real
                gx_i[:] = gx_c.imag
                gy_r[:] = gy_c.real
                gy_i[:] = gy_c.imag
        near_s = time.perf_counter() - t0

        # ---- 2. Streaming Wideband Far-Field Pass ----
        p2m_s = 0.0
        upward_s = 0.0
        m2l_s = 0.0
        downward_s = 0.0
        l2p_s = 0.0
        list3_s = 0.0
        list4_s = 0.0
        peak_far_bytes = 0

        t_far0 = time.perf_counter()

        ws = self._get_or_build_bound_workspace() if lib is not None else None
        if lib is not None and ws is not None and self._max_level >= 2:
            (
                p2m_s,
                upward_s,
                m2l_s,
                downward_s,
                l2p_s,
                list3_s,
                list4_s,
                peak_far_bytes,
            ) = _run_bound_far_field_2d(
                self,
                lib,
                ws,
                has_chg=has_chg,
                cr_ord=cr_ord,
                ci_ord=ci_ord,
                has_dip=has_dip,
                pxr_ord=pxr_ord,
                pxi_ord=pxi_ord,
                pyr_ord=pyr_ord,
                pyi_ord=pyi_ord,
                kr=kr,
                ki=ki,
                nt=nt,
                pg=pg,
                pot_r=pot_r,
                pot_i=pot_i,
                gx_r=gx_r,
                gx_i=gx_i,
                gy_r=gy_r,
                gy_i=gy_i,
            )
        elif self._max_level >= 2:
            (
                p2m_s,
                upward_s,
                m2l_s,
                downward_s,
                l2p_s,
                list3_s,
                list4_s,
                peak_far_bytes,
            ) = _run_streaming_far_field_2d(
                self,
                lib,
                has_chg=has_chg,
                chg_ord=chg_ord,
                cr_ord=cr_ord,
                ci_ord=ci_ord,
                has_dip=has_dip,
                px_ord=px_ord,
                py_ord=py_ord,
                pxr_ord=pxr_ord,
                pxi_ord=pxi_ord,
                pyr_ord=pyr_ord,
                pyi_ord=pyi_ord,
                kr=kr,
                ki=ki,
                nt=nt,
                par_flag=par_flag,
                pg=pg,
                pot_r=pot_r,
                pot_i=pot_i,
                gx_r=gx_r,
                gx_i=gx_i,
                gy_r=gy_r,
                gy_i=gy_i,
            )

        far_s = time.perf_counter() - t_far0

        # ---- 3. Apply Normalization & Scatter Back to Original Target Order ----
        pot_ord = (pot_r + 1j * pot_i) * self._alpha
        pot_out = np.empty(n_tgt, dtype=np.complex128)
        pot_out[self._tgt_perm] = pot_ord

        grad_out: np.ndarray | None = None
        if pg == 2:
            grad_out = np.empty((2, n_tgt), dtype=np.complex128)
            grad_out[0, self._tgt_perm] = (gx_r + 1j * gx_i) * self._alpha
            grad_out[1, self._tgt_perm] = (gy_r + 1j * gy_i) * self._alpha

        eval_s = time.perf_counter() - t_eval_start
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        crossover_lvl = max(high_lvls) if high_lvls else None

        return WidebandHelmholtz2DResult(
            potential=pot_out,
            grad=grad_out,
            timings={
                "tree_s": self._tree_s,
                "setup_s": self._setup_s,
                "near_s": near_s,
                "far_s": far_s,
                "p2m_s": p2m_s,
                "upward_s": upward_s,
                "m2l_s": m2l_s,
                "downward_s": downward_s,
                "l2p_s": l2p_s,
                "list3_s": list3_s,
                "list4_s": list4_s,
                "eval_s": eval_s,
                "total_s": self._tree_s + self._setup_s + eval_s,
            },
            stats={
                "n_src": self._n_src,
                "n_tgt": self._n_tgt,
                "n_boxes": self._n_boxes,
                "n_leaves": self._n_leaves,
                "max_level": self._max_level,
                "ncrit": self._ncrit,
                "n_low_levels": len(low_lvls),
                "n_high_levels": len(high_lvls),
                "crossover_level": crossover_lvl,
                "backend": self._backend,
                "num_threads": self._num_threads,
                "level_orders": {ell: op.p for ell, op in self._level_ops.items()},
                "level_sig_sizes": {
                    ell: op.P_sig
                    for ell, op in self._level_ops.items()
                    if op.is_high
                },
                "peak_far_bytes": peak_far_bytes,
            },
        )


# ---------------------------------------------------------------------------
# 7. Convenience Top-Level FMM & Compiled C99+OpenMP Direct Reference
# ---------------------------------------------------------------------------


def wideband_helmholtz_2d_fmm(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    tol: float = 1e-6,
    pg: int = 1,
    ncrit: int | None = None,
    max_level: int = 24,
    normalization: Helmholtz2DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
) -> WidebandHelmholtz2DResult:
    """One-shot 2D wideband Helmholtz FMM evaluation.

    Constructs a :class:`WidebandHelmholtz2DFMM` instance and immediately
    evaluates the requested charge/dipole potential (and optional gradient).

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 2D target coordinates of shape ``(2, n_tgt)`` or
        ``(n_tgt, 2)``. When ``None``, evaluates at ``sources`` excluding
        self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 2D dipole orientation vectors.
    dipoles:
        Optional complex 2D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance.
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    ncrit:
        Optional maximum leaf point capacity.
    max_level:
        Maximum quadtree depth.
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(k r)`) or ``"hankel"``
        (:math:`H_0^{(1)}(k r)`).
    crossover_kh:
        Optional manual low-to-high frequency crossover threshold.
    use_native_c:
        Use the compiled C99+OpenMP backend when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"2xN"``, ``"Nx2"``).

    Returns
    -------
    WidebandHelmholtz2DResult
        Evaluated potentials, optional gradients, timings, and diagnostics.
    """
    cfg = WidebandHelmholtz2DConfig(
        k=k,
        tol=tol,
        ncrit=ncrit,
        max_level=max_level,
        normalization=normalization,
        crossover_kh=crossover_kh,
        use_native_c=use_native_c,
        num_threads=num_threads,
        points_layout=points_layout,
    )
    solver = WidebandHelmholtz2DFMM(sources, targets=targets, config=cfg)
    return solver.evaluate(
        charges=charges,
        dipstr=dipstr,
        dipvec=dipvec,
        dipoles=dipoles,
        pg=pg,
    )


def direct_helmholtz_2d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz2DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
    target_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 2D Helmholtz direct sum via compiled C99+OpenMP or NumPy.

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 2D target coordinates. When ``None``, evaluates at
        ``sources`` with self-interactions excluded.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 2D dipole orientation vectors.
    dipoles:
        Optional complex 2D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(k r)`) or ``"hankel"``.
    use_native_c:
        Use the compiled C99+OpenMP direct summation kernel when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"2xN"``, ``"Nx2"``).
    target_indices:
        Optional 1D integer array of target indices to evaluate (useful for
        fast accuracy verification on large point clouds).

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        ``(potential, grad)`` evaluated at all targets (or the subset
        selected by ``target_indices``).
    """
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kc = complex(k)
    if abs(kc) == 0.0:
        raise ValueError("k must be nonzero")
    alpha = (0.25j) if normalization == "green" else (1.0 + 0.0j)

    sx, sy = _normalize_points_2d(sources, points_layout, "sources")
    n_src = int(sx.shape[0])
    if targets is None:
        same_src_tgt = True
        tx_full, ty_full = sx, sy
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        tx_full, ty_full = _normalize_points_2d(targets, points_layout, "targets")
        n_tgt_full = int(tx_full.shape[0])

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        tx = np.ascontiguousarray(tx_full[tidx], dtype=np.float64)
        ty = np.ascontiguousarray(ty_full[tidx], dtype=np.float64)
        self_skip = tidx if same_src_tgt else None
    else:
        tx, ty = tx_full, ty_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(tx.shape[0])

    has_chg = charges is not None
    dip_norm = _normalize_dipoles_2d(n_src, dipstr, dipvec, dipoles, points_layout)
    has_dip = dip_norm is not None
    if not has_chg and not has_dip:
        raise ValueError("At least one of 'charges' or dipoles must be provided.")

    if has_chg:
        chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
        cr = np.ascontiguousarray(chg_arr.real, dtype=np.float64)
        ci = np.ascontiguousarray(chg_arr.imag, dtype=np.float64)
    else:
        chg_arr = None
        cr = ci = np.empty(1, dtype=np.float64)

    if has_dip and dip_norm is not None:
        pxr, pxi, pyr, pyi = dip_norm
    else:
        pxr = pxi = pyr = pyi = np.empty(1, dtype=np.float64)

    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=np.complex128),
            np.zeros((2, n_eval), dtype=np.complex128) if pg == 2 else None,
        )

    lib = _load_c_lib() if use_native_c else None
    if lib is not None:
        pot_r = np.zeros(n_eval, dtype=np.float64)
        pot_i = np.zeros(n_eval, dtype=np.float64)
        gx_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        has_skip = 1 if self_skip is not None else 0
        skip_arr = (
            np.ascontiguousarray(self_skip, dtype=np.int32)
            if self_skip is not None
            else np.empty(1, dtype=np.int32)
        )
        nt = int(num_threads) if num_threads is not None else 0
        lib.eval_direct_2d_c(
            n_src,
            sx,
            sy,
            n_eval,
            tx,
            ty,
            has_skip,
            skip_arr,
            1 if has_chg else 0,
            cr,
            ci,
            1 if has_dip else 0,
            pxr,
            pxi,
            pyr,
            pyi,
            kc.real,
            kc.imag,
            pg,
            nt,
            pot_r,
            pot_i,
            gx_r,
            gx_i,
            gy_r,
            gy_i,
        )
        pot = (pot_r + 1j * pot_i) * alpha
        if pg == 2:
            grad = np.empty((2, n_eval), dtype=np.complex128)
            grad[0] = (gx_r + 1j * gx_i) * alpha
            grad[1] = (gy_r + 1j * gy_i) * alpha
            return pot, grad
        return pot, None

    # Pure-NumPy chunked direct reference
    pot = np.zeros(n_eval, dtype=np.complex128)
    grad = np.zeros((2, n_eval), dtype=np.complex128) if pg == 2 else None
    px_c = (pxr + 1j * pxi) if has_dip else None
    py_c = (pyr + 1j * pyi) if has_dip else None
    chunk = max(1, min(n_eval, 256))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        dx = tx[s0:s1, None] - sx[None, :]
        dy = ty[s0:s1, None] - sy[None, :]
        r = np.hypot(dx, dy)
        mask = r > 0.0
        if self_skip is not None:
            rows = np.arange(s1 - s0)
            cols = self_skip[s0:s1]
            valid_skip = (cols >= 0) & (cols < n_src)
            mask[rows[valid_skip], cols[valid_skip]] = False
        safe_r = np.where(mask, r, 1.0)
        z = kc * safe_r
        h0 = np.where(mask, hankel1(0, z), 0.0)
        h1 = np.where(mask, hankel1(1, z), 0.0) if (has_dip or pg == 2) else None
        inv_r = np.where(mask, 1.0 / safe_r, 0.0)
        rx = dx * inv_r
        ry = dy * inv_r
        if has_chg and chg_arr is not None:
            pot[s0:s1] += np.sum(h0 * chg_arr[None, :], axis=1)
            if pg == 2 and grad is not None and h1 is not None:
                f = (-kc * h1) * chg_arr[None, :]
                grad[0, s0:s1] += np.sum(f * rx, axis=1)
                grad[1, s0:s1] += np.sum(f * ry, axis=1)
        if has_dip and px_c is not None and py_c is not None and h1 is not None:
            rdp = rx * px_c[None, :] + ry * py_c[None, :]
            kh1 = kc * h1
            pot[s0:s1] += np.sum(kh1 * rdp, axis=1)
            if pg == 2 and grad is not None:
                a = kh1 * inv_r
                b = (kc * kc * h0 - 2.0 * a) * rdp
                grad[0, s0:s1] += np.sum(a * px_c[None, :] + b * rx, axis=1)
                grad[1, s0:s1] += np.sum(a * py_c[None, :] + b * ry, axis=1)
    pot *= alpha
    if grad is not None:
        grad *= alpha
    return pot, grad
