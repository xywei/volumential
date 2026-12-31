# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler & facade for universal TS."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle
from loopty.runtime import set_num_threads

from volumential.fmm._universal_ts_kernels._sb_nonpoly import (
    sb_auto_zonal_scalar_3d_knl,
    sb_biharmonic_3d_knl,
    sb_elasticity_3d_knl,
    sb_fractional_laplacian_3d_knl,
    sb_helmholtz_3d_knl,
    sb_laplace_3d_knl,
    sb_yukawa_3d_knl,
)
from volumential.fmm._universal_ts_kernels._ts_nonpoly import (
    ts_auto_zonal_scalar_3d_knl,
    ts_auto_zonal_vector_3d_knl,
    ts_helmholtz_3d_knl,
    ts_yukawa_3d_knl,
)


_DUMMY_F64_1D = np.zeros(1, dtype=np.float64)
_DUMMY_F64_2D = np.zeros((1, 3), dtype=np.float64)
_DUMMY_I32_1D = np.zeros(2, dtype=np.int32)
for _a in (_DUMMY_F64_1D, _DUMMY_F64_2D, _DUMMY_I32_1D):
    _a.setflags(write=False)

_BUNDLE_EXTRA_CFLAGS = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)
_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_STAGE_KNLS: dict[str, Any] = {
    "ts_yukawa_3d": ts_yukawa_3d_knl,
    "ts_helmholtz_3d": ts_helmholtz_3d_knl,
    "ts_auto_zonal_scalar_3d": ts_auto_zonal_scalar_3d_knl,
    "ts_auto_zonal_vector_3d": ts_auto_zonal_vector_3d_knl,
    "sb_laplace_3d": sb_laplace_3d_knl,
    "sb_yukawa_3d": sb_yukawa_3d_knl,
    "sb_helmholtz_3d": sb_helmholtz_3d_knl,
    "sb_biharmonic_3d": sb_biharmonic_3d_knl,
    "sb_elasticity_3d": sb_elasticity_3d_knl,
    "sb_fractional_laplacian_3d": sb_fractional_laplacian_3d_knl,
    "sb_auto_zonal_scalar_3d": sb_auto_zonal_scalar_3d_knl,
}


def _f1(arr: np.ndarray) -> np.ndarray:
    """Return contiguous 1D ``float64`` view."""
    return np.ascontiguousarray(arr, dtype=np.float64).ravel()


def _f3(arr: np.ndarray) -> np.ndarray:
    """Return contiguous ``(N, 3)`` ``float64`` view."""
    return np.ascontiguousarray(arr, dtype=np.float64).reshape(-1, 3)


def _i1(arr: np.ndarray) -> np.ndarray:
    """Return contiguous 1D ``int32`` view."""
    return np.ascontiguousarray(arr, dtype=np.int32).ravel()


def _opt_f1(arr: np.ndarray | None) -> tuple[int, np.ndarray]:
    """Return ``(present_flag, contiguous_1d_float64)`` for optional array."""
    return (0, _DUMMY_F64_1D) if arr is None else (1, _f1(arr))


def _opt_f3(arr: np.ndarray | None) -> tuple[int, np.ndarray]:
    """Return ``(present_flag, contiguous_N_by_3_float64)`` for optional array."""
    return (0, _DUMMY_F64_2D) if arr is None else (1, _f3(arr))


def _opt_i1(arr: np.ndarray | None) -> tuple[int, np.ndarray]:
    """Return ``(present_flag, contiguous_1d_int32)`` for optional array."""
    return (0, _DUMMY_I32_1D) if arr is None else (1, _i1(arr))


def _build_uts_stage_bundle() -> Any:
    """Compile all 12 checked Loopty non-polyhedral UTS kernels in 1 ``cc`` call."""
    waive = "balls b write disjoint [tgt_offsets[b], tgt_offsets[b+1]) slices"
    stages = {
        n: Schedule(k).parallelize_disjoint("b", waive_reason=waive)
        for n, k in _STAGE_KNLS.items()
    }
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            return StageBundle(
                stages,
                name="volumential_uts_v021",
                openmp=omp,
                opt_level=3,
                native=native,
                extra_flags=_BUNDLE_EXTRA_CFLAGS,
                cache=True,
                compose_inner_contracts=True,
            ).compile()
        except Exception:
            continue
    return None


def _pack_scalar_tail(
    centers: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray | None,
    normals: np.ndarray | None,
    dipoles: np.ndarray | None,
    src_offsets: np.ndarray | None,
    targets: np.ndarray,
    tgt_offsets: np.ndarray,
    out: np.ndarray,
) -> tuple[int, int, int, tuple[Any, ...]]:
    """Pack shared scalar source/target/dipole arguments."""
    hc, q_arr = _opt_f1(charges)
    hn, n_arr = _opt_f3(normals)
    hd_a, d_arr = _opt_f1(dipoles)
    uso, soff = _opt_i1(src_offsets)
    return (
        hc,
        (1 if (hn and hd_a) else 0),
        uso,
        (
            _f3(centers),
            _f3(sources),
            q_arr,
            n_arr,
            d_arr,
            soff,
            _f3(targets),
            _i1(tgt_offsets),
            out,
        ),
    )


def _pack_vec_tail(
    centers: np.ndarray,
    sources: np.ndarray,
    forces: np.ndarray,
    src_offsets: np.ndarray | None,
    targets: np.ndarray,
    tgt_offsets: np.ndarray,
    out: np.ndarray,
) -> tuple[int, tuple[Any, ...]]:
    """Pack shared vector source/target/force arguments."""
    uso, soff = _opt_i1(src_offsets)
    return uso, (
        _f3(centers),
        _f3(sources),
        _f3(forces),
        soff,
        _f3(targets),
        _i1(tgt_offsets),
        out,
    )


def _pack_helmholtz_args(
    order: int,
    wavenumber: float,
    centers: np.ndarray,
    sources: np.ndarray,
    charges_re: np.ndarray | None,
    charges_im: np.ndarray | None,
    normals: np.ndarray | None,
    dipoles_re: np.ndarray | None,
    dipoles_im: np.ndarray | None,
    src_offsets: np.ndarray | None,
    n_src_shared: int,
    targets: np.ndarray,
    tgt_offsets: np.ndarray,
    out_re: np.ndarray,
    out_im: np.ndarray,
) -> tuple[Any, ...]:
    """Pack shared complex Helmholtz arguments for TS and SB stages."""
    hqr, qr = _opt_f1(charges_re)
    hqi, qi = _opt_f1(charges_im)
    hn, n_arr = _opt_f3(normals)
    hdr, dr = _opt_f1(dipoles_re)
    hdi, di = _opt_f1(dipoles_im)
    hd = 1 if (hn and hdr) else 0
    uso, soff = _opt_i1(src_offsets)
    return (
        int(order),
        float(wavenumber),
        hqr,
        1 if (hqr and hqi) else 0,
        hd,
        1 if (hd and hdi) else 0,
        uso,
        int(n_src_shared),
        _f3(centers),
        _f3(sources),
        qr,
        qi,
        n_arr,
        dr,
        di,
        soff,
        _f3(targets),
        _i1(tgt_offsets),
        out_re,
        out_im,
    )


class _UniversalTSStageFacade:
    """Compact facade routing universal-TS evaluators to one compiled StageBundle."""

    def __init__(self, compiled_bundle: Any) -> None:
        self._bundle = compiled_bundle
        self.external_function_names: tuple[str, ...] = ()
        self._dispatch = {name: getattr(self, name) for name in _STAGE_KNLS}

    def __getitem__(self, name: str) -> Any:
        """Return callable stage wrapper by stage name."""
        return self._dispatch[name]

    def _call(self, stage: str, n_threads: int, n_balls: int, *args: Any) -> None:
        """Invoke one compiled bundle stage with scoped OpenMP threads."""
        nt = max(1, int(n_threads))
        with set_num_threads(nt if (nt > 1 and int(n_balls) >= 2) else 1):
            self._bundle[stage](*args)

    def _call_scalar(
        self,
        stage: str,
        n_balls: int,
        prefix: tuple[Any, ...],
        rest: tuple[Any, ...],
        *,
        extra_post_n: tuple[Any, ...] = (),
        extra_arrs: tuple[Any, ...] = (),
    ) -> None:
        """Unpack standard scalar tail, pack flags, and invoke ``stage``."""
        c, s, q, n, d, so, n_src, t, to, nt, out = rest
        hc, hd, uso, tail = _pack_scalar_tail(c, s, q, n, d, so, t, to, out)
        self._call(
            stage,
            nt,
            n_balls,
            *prefix,
            hc,
            hd,
            uso,
            int(n_src),
            *extra_post_n,
            *extra_arrs,
            *tail,
        )

    def _call_vec(
        self,
        stage: str,
        n_balls: int,
        prefix: tuple[Any, ...],
        rest: tuple[Any, ...],
        *,
        extra_arrs: tuple[Any, ...] = (),
    ) -> None:
        """Unpack standard vector tail and invoke ``stage``."""
        c, s, f, so, n_src, t, to, nt, out = rest
        uso, tail = _pack_vec_tail(c, s, f, so, t, to, out)
        self._call(stage, nt, n_balls, *prefix, uso, int(n_src), *extra_arrs, *tail)

    def _call_yukawa(
        self, stage: str, n_balls: int, order: int, kappa: float, *rest: Any
    ) -> None:
        """Shared Yukawa / advection-diffusion dispatcher for TS and SB."""
        drift = rest[-3]
        dr = None if drift is None else np.asarray(drift, dtype=np.float64).ravel()
        post = (
            (0, 0.0, 0.0, 0.0)
            if dr is None
            else (1, float(dr[0]), float(dr[1]), float(dr[2]))
        )
        self._call_scalar(
            stage,
            n_balls,
            (int(order), float(kappa)),
            (*rest[:-3], rest[-2], rest[-1]),
            extra_post_n=post,
        )

    def ts_yukawa_3d(self, *args: Any) -> None:
        """Dispatch target-specific O(p) Yukawa / advection-diffusion kernel."""
        self._call_yukawa("ts_yukawa_3d", *args)

    def sb_yukawa_3d(self, *args: Any) -> None:
        """Dispatch shared-ball O(p^2) Yukawa / advection-diffusion kernel."""
        self._call_yukawa("sb_yukawa_3d", *args)

    def ts_helmholtz_3d(self, n_balls: int, *args: Any) -> None:
        """Dispatch target-specific O(p) complex Helmholtz kernel."""
        self._call(
            "ts_helmholtz_3d",
            args[-3],
            n_balls,
            *_pack_helmholtz_args(*args[:-3], args[-2], args[-1]),
        )

    def sb_helmholtz_3d(self, n_balls: int, *args: Any) -> None:
        """Dispatch shared-ball O(p^2) complex Helmholtz kernel."""
        self._call(
            "sb_helmholtz_3d",
            args[-3],
            n_balls,
            *_pack_helmholtz_args(*args[:-3], args[-2], args[-1]),
        )

    def ts_auto_zonal_scalar_3d(
        self,
        n_balls: int,
        order: int,
        n_panels: int,
        n_r: int,
        n_rr: int,
        r_max: float,
        panel_edges: np.ndarray,
        coeffs: np.ndarray,
        dcoeffs_dr: np.ndarray | None,
        *rest: Any,
    ) -> None:
        """Dispatch automatic zonal scalar O(p) kernel."""
        self._call_scalar(
            "ts_auto_zonal_scalar_3d",
            n_balls,
            (int(order), int(n_panels), int(n_r), int(n_rr), float(r_max)),
            rest,
            extra_arrs=(_f1(panel_edges), _f1(coeffs), _opt_f1(dcoeffs_dr)[1]),
        )

    def ts_auto_zonal_vector_3d(
        self,
        n_balls: int,
        order: int,
        n_panels: int,
        n_r: int,
        n_rr: int,
        r_max: float,
        panel_edges: np.ndarray,
        coeffs: np.ndarray,
        *rest: Any,
    ) -> None:
        """Dispatch automatic 5-invariant zonal vector O(p) kernel."""
        self._call_vec(
            "ts_auto_zonal_vector_3d",
            n_balls,
            (int(order), int(n_panels), int(n_r), int(n_rr), float(r_max)),
            rest,
            extra_arrs=(_f1(panel_edges), _f1(coeffs)),
        )

    def sb_laplace_3d(self, n_balls: int, order: int, *rest: Any) -> None:
        """Dispatch shared-ball O(p^2) Laplace / anisotropic diffusion kernel."""
        aniso_mat, pref = rest[-4], rest[-3]
        if aniso_mat is not None:
            post: tuple[Any, ...] = (
                1,
                *(
                    float(v)
                    for v in np.asarray(aniso_mat, dtype=np.float64).reshape(9)
                ),
                float(pref),
            )
        else:
            post = (0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, float(pref))
        self._call_scalar(
            "sb_laplace_3d",
            n_balls,
            (int(order),),
            (*rest[:-4], rest[-2], rest[-1]),
            extra_post_n=post,
        )

    def sb_biharmonic_3d(self, n_balls: int, order: int, *rest: Any) -> None:
        """Dispatch shared-ball O(p^2) biharmonic kernel."""
        self._call_scalar("sb_biharmonic_3d", n_balls, (int(order),), rest)

    def sb_elasticity_3d(
        self, n_balls: int, order: int, c1: float, c2: float, *rest: Any
    ) -> None:
        """Dispatch shared-ball O(p^2) Stokeslet / Kelvinlet kernel."""
        self._call_vec(
            "sb_elasticity_3d", n_balls, (int(order), float(c1), float(c2)), rest
        )

    def sb_fractional_laplacian_3d(
        self,
        n_balls: int,
        order: int,
        lam: float,
        c_s: float,
        gamma_mat: np.ndarray,
        *rest: Any,
    ) -> None:
        """Dispatch shared-ball O(p^2) fractional Laplacian kernel."""
        self._call_scalar(
            "sb_fractional_laplacian_3d",
            n_balls,
            (int(order), float(lam), float(c_s)),
            rest,
            extra_arrs=(_f1(gamma_mat),),
        )

    def sb_auto_zonal_scalar_3d(
        self,
        n_balls: int,
        order: int,
        n_panels: int,
        n_r: int,
        n_rr: int,
        max_rank: int,
        r_max: float,
        panel_edges: np.ndarray,
        svd_ranks: np.ndarray,
        svd_u: np.ndarray,
        svd_v: np.ndarray,
        svd_dv: np.ndarray | None,
        *rest: Any,
    ) -> None:
        """Dispatch shared-ball O(p^2) automatic zonal scalar kernel."""
        self._call_scalar(
            "sb_auto_zonal_scalar_3d",
            n_balls,
            (
                int(order),
                int(n_panels),
                int(n_r),
                int(n_rr),
                int(max_rank),
                float(r_max),
            ),
            rest,
            extra_arrs=(
                _f1(panel_edges),
                _i1(svd_ranks),
                _f1(svd_u),
                _f1(svd_v),
                _opt_f1(svd_dv)[1],
            ),
        )


def _uts_ext_func_specs() -> tuple[Any, ...]:
    """Return empty external-C spec tuple (100% Loopty StageBundle, 0 raw C99)."""
    return ()


def load_universal_ts_aot_helpers() -> _UniversalTSStageFacade | None:
    """Compile (or load from disk cache) the Loopty StageBundle UTS facade."""
    if _BUNDLE_STATE["initialized"]:
        return _BUNDLE_STATE["handle"]
    with _BUNDLE_LOCK:
        if _BUNDLE_STATE["initialized"]:
            return _BUNDLE_STATE["handle"]
        compiled = _build_uts_stage_bundle()
        _BUNDLE_STATE["handle"] = (
            None if compiled is None else _UniversalTSStageFacade(compiled)
        )
        _BUNDLE_STATE["initialized"] = True
        return _BUNDLE_STATE["handle"]


def universal_ts_aot_helpers_available() -> bool:
    """Return ``True`` when the Loopty StageBundle UTS backend is available."""
    return load_universal_ts_aot_helpers() is not None
