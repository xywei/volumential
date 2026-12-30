# SPDX-License-Identifier: MIT
"""Top-level 3D wideband Helmholtz FMM evaluator and direct reference."""

from __future__ import annotations

import time

import numpy as np

from volumential.fmm.wideband_helmholtz_3d._eval_passes import _run_far_field_3d
from volumential.fmm.wideband_helmholtz_3d._numpy_ops import (
    _WidebandHelmholtz3DNumPyBase,
)
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _DUMMY_I32,
    _INV_4PI,
    Helmholtz3DNormalization,
    PointsLayout3D,
    WidebandHelmholtz3DConfig,
    WidebandHelmholtz3DResult,
    _load_c_lib,
    _normalize_dipoles_3d,
    _normalize_points_3d,
    native_c_wideband_3d_kernel,
)


class WidebandHelmholtz3DFMM(_WidebandHelmholtz3DNumPyBase):
    """Reusable compiled C99+OpenMP 3D wideband Helmholtz FMM evaluator.

    Builds the adaptive 3D octree, exact List-1/2/3/4 interaction graphs, and
    frequency-adaptive level operators once in ``__init__``. Subsequent calls
    to :meth:`evaluate` are thread-safe and stream multipole/local buffers
    level-by-level to keep peak memory strictly bounded.

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    config:
        Optional :class:`WidebandHelmholtz3DConfig`.
    """


    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz3DResult:
        """Evaluate the 3D Helmholtz potential (and optional gradient).

        Parameters
        ----------
        charges:
            Optional complex charge strengths of shape ``(n_src,)``.
        dipstr:
            Optional complex dipole strengths of shape ``(n_src,)``.
        dipvec:
            Optional real 3D dipole orientation vectors.
        dipoles:
            Optional complex 3D dipole vectors ``dipstr * dipvec``.
        pg:
            Output flag: ``1`` for potential only, ``2`` for potential and
            3D gradient ``(3, n_tgt)``.

        Returns
        -------
        WidebandHelmholtz3DResult
            Evaluated potentials, optional gradients, stage timings, and
            memory/tree diagnostics.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")

        has_chg = charges is not None
        dip_norm = _normalize_dipoles_3d(
            self._n_src, dipstr, dipvec, dipoles, self._cfg.points_layout
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        t_eval0 = time.perf_counter()
        n_tgt = self._n_tgt
        if n_tgt == 0 or self._n_src == 0:
            return WidebandHelmholtz3DResult(
                potential=np.zeros(n_tgt, dtype=np.complex128),
                grad=np.zeros((3, n_tgt), dtype=np.complex128) if pg == 2 else None,
                timings={
                    "tree_s": self._tree_s,
                    "setup_s": self._setup_s,
                    "near_s": 0.0,
                    "far_s": 0.0,
                    "p2m_s": 0.0,
                    "upward_s": 0.0,
                    "m2l_s": 0.0,
                    "downward_s": 0.0,
                    "l2p_s": 0.0,
                    "list3_s": 0.0,
                    "list4_s": 0.0,
                    "eval_s": time.perf_counter() - t_eval0,
                    "total_s": self._tree_s + self._setup_s,
                },
                stats={
                    "n_src": self._n_src,
                    "n_tgt": n_tgt,
                    "n_boxes": self._n_boxes,
                    "n_leaves": self._n_leaves,
                    "max_level": self._max_level,
                    "ncrit": self._ncrit,
                    "n_low_levels": 0,
                    "n_high_levels": 0,
                    "crossover_level": None,
                    "backend": self._backend,
                    "num_threads": self._num_threads,
                    "level_orders": {},
                    "level_sig_sizes": {},
                    "peak_far_bytes": 0,
                },
            )

        if has_chg:
            chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
            if chg_arr.size != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.size} != n_src {self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr = np.ascontiguousarray(chg_ord.real, dtype=np.float64)
            ci = np.ascontiguousarray(chg_ord.imag, dtype=np.float64)
        else:
            cr = ci = np.empty(1, dtype=np.float64)

        if has_dip and dip_norm is not None:
            pxr0, pxi0, pyr0, pyi0, pzr0, pzi0 = dip_norm
            pxr = np.ascontiguousarray(pxr0[self._src_perm], dtype=np.float64)
            pxi = np.ascontiguousarray(pxi0[self._src_perm], dtype=np.float64)
            pyr = np.ascontiguousarray(pyr0[self._src_perm], dtype=np.float64)
            pyi = np.ascontiguousarray(pyi0[self._src_perm], dtype=np.float64)
            pzr = np.ascontiguousarray(pzr0[self._src_perm], dtype=np.float64)
            pzi = np.ascontiguousarray(pzi0[self._src_perm], dtype=np.float64)
        else:
            pxr = pxi = pyr = pyi = pzr = pzi = np.empty(1, dtype=np.float64)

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
        gz_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )

        lib = self._lib
        nt = self._num_threads
        if lib is not None and nt > 0:
            import loopty.runtime

            loopty.runtime.set_num_threads(nt)
        use_par = nt != 1
        kr, ki = self._k.real, self._k.imag
        is_real_k = ki == 0.0

        # ---- 1. Near-Field List 1 P2P ----
        t_near0 = time.perf_counter()
        if self._l1_src_boxes.size > 0:
            if lib is not None:
                # Verified AOT List-1 P2P uses branchless AVX2 polynomial
                # sincos for maximum CPU throughput on near-field clusters.
                lib.eval_p2p_list1_3d_c(
                    self._l1_tgt_leaves.size,
                    self._l1_tgt_leaves,
                    self._l1_ptr,
                    self._l1_src_boxes,
                    self._src_start,
                    self._src_end,
                    self._tgt_start,
                    self._tgt_end,
                    self._sx_ord,
                    self._sy_ord,
                    self._sz_ord,
                    self._tx_ord,
                    self._ty_ord,
                    self._tz_ord,
                    1 if has_chg else 0,
                    cr,
                    ci,
                    1 if has_dip else 0,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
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
                    gz_r,
                    gz_i,
                )
            else:
                pot_c = np.zeros(n_tgt, dtype=np.complex128)
                gx_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                gy_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                gz_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                self._p2p_list1_numpy(
                    has_chg,
                    cr,
                    ci,
                    has_dip,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    pg,
                    pot_c,
                    gx_c,
                    gy_c,
                    gz_c,
                )
                pot_r += pot_c.real
                pot_i += pot_c.imag
                if (
                    pg == 2
                    and gx_c is not None
                    and gy_c is not None
                    and gz_c is not None
                ):
                    gx_r += gx_c.real
                    gx_i += gx_c.imag
                    gy_r += gy_c.real
                    gy_i += gy_c.imag
                    gz_r += gz_c.real
                    gz_i += gz_c.imag
        near_s = time.perf_counter() - t_near0

        # ---- 2. Streaming Level-by-Level Far-Field ----
        p2m_s = upward_s = m2l_s = downward_s = l2p_s = list3_s = list4_s = 0.0
        peak_far_bytes = 0

        t_far0 = time.perf_counter()
        if self._max_level >= 2:
            (
                p2m_s,
                upward_s,
                m2l_s,
                downward_s,
                l2p_s,
                list3_s,
                list4_s,
                peak_far_bytes,
            ) = _run_far_field_3d(
                self,
                lib,
                n_tgt=n_tgt,
                has_chg=has_chg,
                cr=cr,
                ci=ci,
                has_dip=has_dip,
                pxr=pxr,
                pxi=pxi,
                pyr=pyr,
                pyi=pyi,
                pzr=pzr,
                pzi=pzi,
                kr=kr,
                ki=ki,
                is_real_k=is_real_k,
                nt=nt,
                use_par=use_par,
                pg=pg,
                pot_r=pot_r,
                pot_i=pot_i,
                gx_r=gx_r,
                gx_i=gx_i,
                gy_r=gy_r,
                gy_i=gy_i,
                gz_r=gz_r,
                gz_i=gz_i,
            )

        far_s = time.perf_counter() - t_far0

        # ---- 3. Normalization & Scatter Back to Original Target Order ----
        pot_out = np.empty(n_tgt, dtype=np.complex128)
        pot_out[self._tgt_perm] = (pot_r + 1j * pot_i) * self._alpha

        grad_out: np.ndarray | None = None
        if pg == 2:
            grad_out = np.empty((3, n_tgt), dtype=np.complex128)
            grad_out[0, self._tgt_perm] = (gx_r + 1j * gx_i) * self._alpha
            grad_out[1, self._tgt_perm] = (gy_r + 1j * gy_i) * self._alpha
            grad_out[2, self._tgt_perm] = (gz_r + 1j * gz_i) * self._alpha

        eval_s = time.perf_counter() - t_eval0
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        crossover_lvl = max(high_lvls) if high_lvls else None

        return WidebandHelmholtz3DResult(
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
                "level_orders": {
                    ell: (
                        op.grid.L if (op.is_high and op.grid is not None) else op.p
                    )
                    for ell, op in self._level_ops.items()
                },
                "level_sig_sizes": {
                    ell: op.grid.n_dir
                    for ell, op in self._level_ops.items()
                    if op.is_high and op.grid is not None
                },
                "peak_far_bytes": peak_far_bytes,
            },
        )


# ---------------------------------------------------------------------------
# 7. Convenience Top-Level FMM & Compiled C99+OpenMP Direct Reference
# ---------------------------------------------------------------------------


def wideband_helmholtz_3d_fmm(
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
    max_level: int = 20,
    normalization: Helmholtz3DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
) -> WidebandHelmholtz3DResult:
    """One-shot 3D wideband Helmholtz FMM evaluation.

    Constructs a :class:`WidebandHelmholtz3DFMM` instance and immediately
    evaluates the requested charge/dipole potential (and optional gradient).

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 3D dipole orientation vectors.
    dipoles:
        Optional complex 3D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance.
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    ncrit:
        Optional maximum leaf point capacity.
    max_level:
        Maximum octree depth.
    normalization:
        ``"green"`` (:math:`e^{ikr}/(4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr}/r`).
    crossover_kh:
        Optional manual low-to-high frequency crossover threshold.
    use_native_c:
        Use the compiled C99+OpenMP backend when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).

    Returns
    -------
    WidebandHelmholtz3DResult
        Evaluated potentials, optional gradients, timings, and diagnostics.
    """
    cfg = WidebandHelmholtz3DConfig(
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
    solver = WidebandHelmholtz3DFMM(sources, targets=targets, config=cfg)
    return solver.evaluate(
        charges=charges,
        dipstr=dipstr,
        dipvec=dipvec,
        dipoles=dipoles,
        pg=pg,
    )


def direct_helmholtz_3d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz3DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
    target_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 3D Helmholtz direct sum via compiled C99+OpenMP or NumPy.

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 3D dipole orientation vectors.
    dipoles:
        Optional complex 3D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    normalization:
        ``"green"`` (:math:`e^{ikr}/(4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr}/r`).
    use_native_c:
        Use the compiled C99+OpenMP direct summation kernel when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).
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
    if kc.imag < 0.0:
        raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
    if normalization not in ("green", "raw"):
        raise ValueError(f"Unsupported normalization {normalization!r}")
    alpha = _INV_4PI if normalization == "green" else 1.0

    sx, sy, sz = _normalize_points_3d(sources, points_layout, "sources")
    n_src = int(sx.size)
    if targets is None:
        same_src_tgt = True
        tx_full, ty_full, tz_full = sx, sy, sz
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        tx_full, ty_full, tz_full = _normalize_points_3d(
            targets, points_layout, "targets"
        )
        n_tgt_full = int(tx_full.size)

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        tx = np.ascontiguousarray(tx_full[tidx], dtype=np.float64)
        ty = np.ascontiguousarray(ty_full[tidx], dtype=np.float64)
        tz = np.ascontiguousarray(tz_full[tidx], dtype=np.float64)
        self_skip = tidx if same_src_tgt else None
    else:
        tx, ty, tz = tx_full, ty_full, tz_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(tx.size)

    has_chg = charges is not None
    dip_norm = _normalize_dipoles_3d(n_src, dipstr, dipvec, dipoles, points_layout)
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
        pxr, pxi, pyr, pyi, pzr, pzi = dip_norm
    else:
        pxr = pxi = pyr = pyi = pzr = pzi = np.empty(1, dtype=np.float64)

    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=np.complex128),
            np.zeros((3, n_eval), dtype=np.complex128) if pg == 2 else None,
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
        gz_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        nt = int(num_threads) if num_threads is not None else 0
        if nt > 0:
            import loopty.runtime

            loopty.runtime.set_num_threads(nt)
        if has_chg and not has_dip:
            if pg == 1:
                dir_knl = native_c_wideband_3d_kernel(
                    "direct_helmholtz",
                    dtype_str="<f8",
                    parallel=(nt != 1),
                    is_real_k=(kc.imag == 0.0),
                )
                dir_knl(
                    sx,
                    sy,
                    sz,
                    tx,
                    ty,
                    tz,
                    cr,
                    ci,
                    kc.real,
                    kc.imag,
                    pot_r,
                    pot_i,
                )
            else:
                dir_g_knl = native_c_wideband_3d_kernel(
                    "direct_helmholtz_grad",
                    dtype_str="<f8",
                    parallel=(nt != 1),
                    is_real_k=(kc.imag == 0.0),
                )
                dir_g_knl(
                    sx,
                    sy,
                    sz,
                    tx,
                    ty,
                    tz,
                    cr,
                    ci,
                    kc.real,
                    kc.imag,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                    gz_r,
                    gz_i,
                )
        else:
            has_skip = 1 if self_skip is not None else 0
            skip_arr = self_skip if self_skip is not None else _DUMMY_I32
            lib.eval_direct_3d_c(
                n_src,
                sx,
                sy,
                sz,
                n_eval,
                tx,
                ty,
                tz,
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
                pzr,
                pzi,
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
                gz_r,
                gz_i,
            )
        pot = (pot_r + 1j * pot_i) * alpha
        if pg == 2:
            grad = np.empty((3, n_eval), dtype=np.complex128)
            grad[0] = (gx_r + 1j * gx_i) * alpha
            grad[1] = (gy_r + 1j * gy_i) * alpha
            grad[2] = (gz_r + 1j * gz_i) * alpha
            return pot, grad
        return pot, None

    # Pure-NumPy chunked direct reference
    pot = np.zeros(n_eval, dtype=np.complex128)
    grad = np.zeros((3, n_eval), dtype=np.complex128) if pg == 2 else None
    px_c = (pxr + 1j * pxi) if has_dip else None
    py_c = (pyr + 1j * pyi) if has_dip else None
    pz_c = (pzr + 1j * pzi) if has_dip else None
    chunk = max(1, min(n_eval, 256))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        dx = tx[s0:s1, None] - sx[None, :]
        dy = ty[s0:s1, None] - sy[None, :]
        dz = tz[s0:s1, None] - sz[None, :]
        r2 = dx * dx + dy * dy + dz * dz
        mask = r2 > 0.0
        if self_skip is not None:
            rows = np.arange(s1 - s0)
            cols = self_skip[s0:s1]
            valid_skip = (cols >= 0) & (cols < n_src)
            mask[rows[valid_skip], cols[valid_skip]] = False
        safe_r2 = np.where(mask, r2, 1.0)
        r = np.sqrt(safe_r2)
        inv_r = np.where(mask, 1.0 / r, 0.0)
        inv_r2 = np.where(mask, 1.0 / safe_r2, 0.0)
        ekr = np.where(mask, np.exp(1j * kc * r) * inv_r, 0.0)

        if has_chg and chg_arr is not None:
            pot[s0:s1] += ekr @ chg_arr
            if pg == 2 and grad is not None:
                fq = ekr * (1j * kc * r - 1.0) * inv_r2 * chg_arr[None, :]
                grad[0, s0:s1] += np.sum(fq * dx, axis=1)
                grad[1, s0:s1] += np.sum(fq * dy, axis=1)
                grad[2, s0:s1] += np.sum(fq * dz, axis=1)
        if has_dip and px_c is not None and py_c is not None and pz_c is not None:
            rdp = dx * px_c[None, :] + dy * py_c[None, :] + dz * pz_c[None, :]
            f = ekr * (1.0 - 1j * kc * r) * inv_r2
            pot[s0:s1] += np.sum(f * rdp, axis=1)
            if pg == 2 and grad is not None:
                fp = (
                    ekr
                    * ((kc * kc) * safe_r2 - 3.0 * (1.0 - 1j * kc * r))
                    * (inv_r2 * inv_r2)
                    * rdp
                )
                grad[0, s0:s1] += np.sum(f * px_c[None, :] + fp * dx, axis=1)
                grad[1, s0:s1] += np.sum(f * py_c[None, :] + fp * dy, axis=1)
                grad[2, s0:s1] += np.sum(f * pz_c[None, :] + fp * dz, axis=1)
    pot *= alpha
    if grad is not None:
        grad *= alpha
    return pot, grad
