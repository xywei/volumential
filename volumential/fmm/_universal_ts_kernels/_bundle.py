# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler & facade for universal TS."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from loopty import Schedule

from volumential.fmm._bie_common.dispatch import (
    DUMMY_F64,
    DUMMY_I32,
    as_f64,
    as_i32,
    compile_stage_bundle,
    thread_scope,
)
from volumential.fmm._universal_ts_kernels._sb_nonpoly import (
    sb_elasticity_3d_knl,
    sb_helmholtz_3d_knl,
    sb_scalar_3d_knl,
)
from volumential.fmm._universal_ts_kernels._ts_nonpoly import (
    ts_auto_zonal_3d_knl,
    ts_bessel_3d_knl,
)


_DUMMY_F64_2D = np.zeros((1, 3), dtype=np.float64)
_DUMMY_F64_9 = np.zeros(9, dtype=np.float64)
_DUMMY_I32_2 = np.zeros(2, dtype=np.int32)
for _a in (_DUMMY_F64_2D, _DUMMY_F64_9, _DUMMY_I32_2):
    _a.setflags(write=False)

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_STAGE_KNLS: dict[str, Any] = {
    "ts_yukawa_3d": ts_bessel_3d_knl.specialize(is_helmholtz=False),
    "ts_helmholtz_3d": ts_bessel_3d_knl.specialize(is_helmholtz=True),
    "ts_auto_zonal_scalar_3d": ts_auto_zonal_3d_knl.specialize(is_vector=False),
    "ts_auto_zonal_vector_3d": ts_auto_zonal_3d_knl.specialize(is_vector=True),
    "sb_helmholtz_3d": sb_helmholtz_3d_knl,
    "sb_elasticity_3d": sb_elasticity_3d_knl,
    **{
        n: sb_scalar_3d_knl.specialize(kind=k) for k, n in enumerate((
            "sb_laplace_3d", "sb_biharmonic_3d", "sb_yukawa_3d",
            "sb_fractional_laplacian_3d", "sb_auto_zonal_scalar_3d",
        ))
    },
}


def _f1(a: np.ndarray) -> np.ndarray:
    return as_f64(a).ravel()


def _f3(a: np.ndarray) -> np.ndarray:
    return as_f64(a).reshape(-1, 3)


def _i1(a: np.ndarray) -> np.ndarray:
    return as_i32(a).ravel()


def _opt(a: np.ndarray | None, fn: Any, dummy: np.ndarray) -> tuple[int, np.ndarray]:
    return (0, dummy) if a is None else (1, fn(a))


class _UniversalTSStageFacade:
    """Compact facade routing universal-TS evaluators to one StageBundle."""

    def __init__(self, compiled_bundle: Any) -> None:
        self._bundle = compiled_bundle
        self.external_function_names: tuple[str, ...] = ()

    def _run(self, stage: str, nt: int, nb: int, *args: Any) -> None:
        eff = max(1, int(nt)) if (int(nt) > 1 and int(nb) >= 2) else 1
        with thread_scope(eff):
            self._bundle[stage](*args)

    def _pack_tail(
        self, c: np.ndarray, s: np.ndarray, q: np.ndarray | None,
        n: np.ndarray | None, d: np.ndarray | None, so: np.ndarray | None,
        n_src: int, t: np.ndarray, to: np.ndarray,
    ) -> tuple[Any, ...]:
        hc, qa = _opt(q, _f1, DUMMY_F64)
        hn, na = _opt(n, _f3, _DUMMY_F64_2D)
        hd, da = _opt(d, _f1, DUMMY_F64)
        uso, soa = _opt(so, _i1, _DUMMY_I32_2)
        return (
            hc, 1 if (hn and hd) else 0, uso, int(n_src),
            _f3(c), _f3(s), qa, na, da, soa, _f3(t), _i1(to),
        )

    def sb_scalar(
        self, stage: str, nb: int, order: int, com: tuple[Any, ...],
        nt: int, out: np.ndarray, *, aux_flag: int = 0, p0: float = 0.0,
        p1: float = 0.0, n_panels: int = 0, n_r: int = 1, n_rr: int = 1,
        max_rank: int = 1, aux_vec: np.ndarray = _DUMMY_F64_9,
        gamma_mat: np.ndarray = DUMMY_F64, panel_edges: np.ndarray = DUMMY_F64,
        svd_ranks: np.ndarray = DUMMY_I32, svd_u: np.ndarray = DUMMY_F64,
        svd_v: np.ndarray = DUMMY_F64, svd_dv: np.ndarray | None = None,
    ) -> None:
        hc, hd, uso, ns, c, s, qa, na, da, soa, t, to = self._pack_tail(*com)
        self._run(
            stage, nt, nb, int(order), hc, hd, uso, ns, int(aux_flag), float(p0),
            float(p1), int(n_panels), int(n_r), int(n_rr), int(max_rank),
            _f1(aux_vec), _f1(gamma_mat), _f1(panel_edges), _i1(svd_ranks),
            _f1(svd_u), _f1(svd_v), _opt(svd_dv, _f1, DUMMY_F64)[1],
            c, s, qa, na, da, soa, t, to, out,
        )

    def bessel(
        self, stage: str, nb: int, order: int, param: float,
        c: np.ndarray, s: np.ndarray, qr: np.ndarray | None, qi: np.ndarray | None,
        n: np.ndarray | None, dr: np.ndarray | None, di: np.ndarray | None,
        so: np.ndarray | None, n_src: int, t: np.ndarray, to: np.ndarray,
        nt: int, ore: np.ndarray, oim: np.ndarray | None = None,
        drift: np.ndarray | None = None,
    ) -> None:
        hqr, qra = _opt(qr, _f1, DUMMY_F64)
        hqi, qia = _opt(qi, _f1, DUMMY_F64)
        hn, na = _opt(n, _f3, _DUMMY_F64_2D)
        hdr, dra = _opt(dr, _f1, DUMMY_F64)
        hdi, dia = _opt(di, _f1, DUMMY_F64)
        hd, (uso, soa) = (1 if (hn and hdr) else 0), _opt(so, _i1, _DUMMY_I32_2)
        extra: tuple[Any, ...] = ()
        if stage.startswith("ts_"):
            dv = None if drift is None else _f1(drift)
            extra = (
                (0, 0.0, 0.0, 0.0) if dv is None
                else (1, float(dv[0]), float(dv[1]), float(dv[2]))
            )
        self._run(
            stage, nt, nb, int(order), float(param), hqr, 1 if (hqr and hqi) else 0,
            hd, 1 if (hd and hdi) else 0, uso, int(n_src), *extra,
            _f3(c), _f3(s), qra, qia, na, dra, dia, soa, _f3(t), _i1(to),
            ore, np.zeros(1, dtype=np.float64) if oim is None else oim,
        )

    def auto_zonal(
        self, is_vector: bool, nb: int, order: int, n_panels: int, n_r: int,
        n_rr: int, r_max: float, panel_edges: np.ndarray, coeffs: np.ndarray,
        dcoeffs_dr: np.ndarray | None, com: tuple[Any, ...], nt: int,
        out: np.ndarray,
    ) -> None:
        hc, hd, uso, ns, c, s, qa, na, da, soa, t, to = self._pack_tail(*com)
        stage = "ts_auto_zonal_vector_3d" if is_vector else "ts_auto_zonal_scalar_3d"
        self._run(
            stage, nt, nb, int(order), int(n_panels), int(n_r), int(n_rr),
            float(r_max), hc, hd, uso, ns, _f1(panel_edges), _f1(coeffs),
            _opt(dcoeffs_dr, _f1, DUMMY_F64)[1], c, s, qa, na, da, soa, t, to,
            np.zeros(1, dtype=np.float64) if is_vector else out,
            out if is_vector else np.zeros((1, 3), dtype=np.float64),
        )

    def sb_elasticity(
        self, nb: int, order: int, c1: float, c2: float, c: np.ndarray,
        s: np.ndarray, f: np.ndarray, so: np.ndarray | None, n_src: int,
        t: np.ndarray, to: np.ndarray, nt: int, out: np.ndarray,
    ) -> None:
        uso, soa = _opt(so, _i1, _DUMMY_I32_2)
        self._run(
            "sb_elasticity_3d", nt, nb, int(order), float(c1), float(c2),
            uso, int(n_src), _f3(c), _f3(s), _f3(f), soa, _f3(t), _i1(to), out,
        )


def _uts_ext_func_specs() -> tuple[Any, ...]:
    return ()


def load_universal_ts_aot_helpers() -> _UniversalTSStageFacade | None:
    """Compile (or load from disk cache) the Loopty StageBundle UTS facade."""
    if _BUNDLE_STATE["initialized"]:
        return _BUNDLE_STATE["handle"]
    with _BUNDLE_LOCK:
        if not _BUNDLE_STATE["initialized"]:
            waive = "balls b write disjoint [tgt_offsets[b], tgt_offsets[b+1])"
            stages = {
                n: Schedule(k).parallelize_disjoint("b", waive_reason=waive)
                for n, k in _STAGE_KNLS.items()
            }
            compiled, _ = compile_stage_bundle(
                stages, name="volumential_uts_v022d", compose_inner_contracts=True
            )
            _BUNDLE_STATE["handle"] = (
                None if compiled is None else _UniversalTSStageFacade(compiled)
            )
            _BUNDLE_STATE["initialized"] = True
        return _BUNDLE_STATE["handle"]


def universal_ts_aot_helpers_available() -> bool:
    """Return ``True`` when the Loopty StageBundle UTS backend is available."""
    return load_universal_ts_aot_helpers() is not None
