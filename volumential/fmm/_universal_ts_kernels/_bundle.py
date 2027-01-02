# SPDX-License-Identifier: MIT
"""Polymorphic ``StageBundle.for_params`` facade for universal TS kernels."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle, StageSpec

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bie_common.dispatch import (
    DEFAULT_EXTRA_CFLAGS,
    as_f64,
    as_i32,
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


_WAIVE = "balls b write disjoint [tgt_offsets[b], tgt_offsets[b+1])"
_SB_KINDS: dict[str, int] = {
    "sb_laplace_3d": 0,
    "sb_biharmonic_3d": 1,
    "sb_yukawa_3d": 2,
    "sb_fractional_laplacian_3d": 3,
    "sb_auto_zonal_scalar_3d": 4,
}


def _par_b(knl: Any) -> Schedule:
    return Schedule(knl).parallelize_disjoint("b", waive_reason=_WAIVE)


def _mk_bundle(name: str, knl: Any) -> StageBundle:
    return StageBundle.from_specs(
        {"op": StageSpec(knl, schedules={"c": _par_b})},
        name=name,
        compose_inner_contracts=True,
        max_cache_entries=32,
    )


_TS_BESSEL_BUNDLE = _mk_bundle("volumential_uts_ts_bessel_v023", ts_bessel_3d_knl)
_TS_AUTO_ZONAL_BUNDLE = _mk_bundle(
    "volumential_uts_ts_zonal_v023", ts_auto_zonal_3d_knl
)
_SB_SCALAR_BUNDLE = _mk_bundle("volumential_uts_sb_scalar_v023", sb_scalar_3d_knl)
_SB_HELM_BUNDLE = _mk_bundle("volumential_uts_sb_helm_v023", sb_helmholtz_3d_knl)
_SB_ELAST_BUNDLE = _mk_bundle("volumential_uts_sb_elast_v023", sb_elasticity_3d_knl)
_UTS_BUNDLES: dict[str, StageBundle] = {
    b.name: b for b in (
        _TS_BESSEL_BUNDLE, _TS_AUTO_ZONAL_BUNDLE,
        _SB_SCALAR_BUNDLE, _SB_HELM_BUNDLE, _SB_ELAST_BUNDLE,
    )
}


def _f1(a: np.ndarray) -> np.ndarray:
    return as_f64(a).ravel()


def _f3(a: np.ndarray) -> np.ndarray:
    return as_f64(a).reshape(-1, 3)


def _i1(a: np.ndarray) -> np.ndarray:
    return as_i32(a).ravel()


@lru_cache(maxsize=128)
def _compile_stage_cached(
    bundle_name: str, items: tuple[tuple[str, Any], ...],
) -> Any:
    bundle = _UTS_BUNDLES[bundle_name]
    params = dict(items)
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            return bundle.for_params(
                target="c",
                compile_options={
                    "openmp": omp, "opt_level": 3, "native": nat,
                    "extra_flags": DEFAULT_EXTRA_CFLAGS, "cache": True,
                },
                **params,
            )["op"]
        except Exception:
            continue
    raise RuntimeError(f"Failed to compile Loopty StageBundle {bundle.name!r}")


def _compile_stage(bundle: StageBundle, **params: Any) -> Any:
    return _compile_stage_cached(bundle.name, tuple(sorted(params.items())))


def _opt_kw(
    mapping: dict[str, tuple[np.ndarray | None, Any]],
) -> tuple[dict[str, bool | None], dict[str, np.ndarray]]:
    """Split optional arrays into ``for_params`` presence flags and call kwargs."""
    flags: dict[str, bool | None] = {}
    kw: dict[str, np.ndarray] = {}
    for key, (arr, conv) in mapping.items():
        if arr is None:
            flags[key] = None
        else:
            flags[key] = True
            kw[key] = conv(arr)
    return flags, kw


class _UniversalTSStageFacade:
    """Facade routing universal-TS evaluators via ``StageBundle.for_params``."""

    def __init__(self) -> None:
        self.external_function_names: tuple[str, ...] = ()

    def _run(
        self, bundle: StageBundle, nt: int, nb: int,
        params: dict[str, Any], kw: dict[str, Any],
    ) -> None:
        fn = _compile_stage(bundle, **params)
        eff = max(1, int(nt)) if (int(nt) > 1 and int(nb) >= 2) else 1
        with thread_scope(eff):
            fn(**kw)

    def sb_scalar(
        self, stage: str, nb: int, order: int, com: tuple[Any, ...],
        nt: int, out: np.ndarray, *, aux_flag: int = 0, p0: float = 0.0,
        p1: float = 0.0, n_panels: int = 0, n_r: int = 1, n_rr: int = 1,
        max_rank: int = 1, aux_vec: np.ndarray | None = None,
        gamma_mat: np.ndarray | None = None,
        panel_edges: np.ndarray | None = None,
        svd_ranks: np.ndarray | None = None, svd_u: np.ndarray | None = None,
        svd_v: np.ndarray | None = None, svd_dv: np.ndarray | None = None,
    ) -> None:
        c, s, q, n, d, so, n_src, t, to = com
        has_dip = n is not None and d is not None
        opt_f, opt_kw = _opt_kw({
            "aux_vec": (aux_vec if aux_flag != 0 else None, _f1),
            "gamma_mat": (gamma_mat, _f1),
            "panel_edges": (panel_edges, _f1),
            "svd_ranks": (svd_ranks, _i1),
            "svd_u": (svd_u, _f1),
            "svd_v": (svd_v, _f1),
            "svd_dv": (svd_dv if has_dip else None, _f1),
            "charges": (q, _f1),
            "normals": (n if has_dip else None, _f3),
            "dipoles": (d if has_dip else None, _f1),
            "src_offsets": (so, _i1),
        })
        self._run(
            _SB_SCALAR_BUNDLE, nt, nb,
            {"kind": _SB_KINDS[stage], **opt_f},
            {
                "order": int(order), "n_src_shared": int(n_src),
                "p0": float(p0), "p1": float(p1), "n_panels": int(n_panels),
                "n_r": int(n_r), "n_rr": int(n_rr), "max_rank": int(max_rank),
                "centers": _f3(c), "sources": _f3(s), "targets": _f3(t),
                "tgt_offsets": _i1(to), "out": out, **opt_kw,
            },
        )

    def bessel(
        self, stage: str, nb: int, order: int, param: float,
        c: np.ndarray, s: np.ndarray, qr: np.ndarray | None, qi: np.ndarray | None,
        n: np.ndarray | None, dr: np.ndarray | None, di: np.ndarray | None,
        so: np.ndarray | None, n_src: int, t: np.ndarray, to: np.ndarray,
        nt: int, ore: np.ndarray, oim: np.ndarray | None = None,
        drift: np.ndarray | None = None,
    ) -> None:
        has_dip = n is not None and dr is not None
        opt_map: dict[str, tuple[np.ndarray | None, Any]] = {
            "charges_re": (qr, _f1),
            "charges_im": (qi if qr is not None else None, _f1),
            "normals": (n if has_dip else None, _f3),
            "dipoles_re": (dr if has_dip else None, _f1),
            "dipoles_im": (di if has_dip else None, _f1),
            "src_offsets": (so, _i1),
        }
        if stage.startswith("ts_"):
            is_h = stage == "ts_helmholtz_3d"
            opt_map["out_im"] = (oim if is_h else None, lambda a: a)
            opt_f, opt_kw = _opt_kw(opt_map)
            dv = None if drift is None else _f1(drift)
            self._run(
                _TS_BESSEL_BUNDLE, nt, nb,
                {"is_helmholtz": is_h, **opt_f},
                {
                    "order": int(order), "param": float(param),
                    "n_src_shared": int(n_src),
                    "has_drift": 0 if dv is None else 1,
                    "bx": 0.0 if dv is None else float(dv[0]),
                    "by": 0.0 if dv is None else float(dv[1]),
                    "bz": 0.0 if dv is None else float(dv[2]),
                    "centers": _f3(c), "sources": _f3(s), "targets": _f3(t),
                    "tgt_offsets": _i1(to), "out_re": ore, **opt_kw,
                },
            )
            return
        opt_f, opt_kw = _opt_kw(opt_map)
        self._run(
            _SB_HELM_BUNDLE, nt, nb, opt_f,
            {
                "order": int(order), "wavenumber": float(param),
                "n_src_shared": int(n_src), "centers": _f3(c), "sources": _f3(s),
                "targets": _f3(t), "tgt_offsets": _i1(to),
                "out_re": ore, "out_im": oim, **opt_kw,
            },
        )

    def auto_zonal(
        self, is_vector: bool, nb: int, order: int, n_panels: int, n_r: int,
        n_rr: int, r_max: float, panel_edges: np.ndarray, coeffs: np.ndarray,
        dcoeffs_dr: np.ndarray | None, com: tuple[Any, ...], nt: int,
        out: np.ndarray,
    ) -> None:
        c, s, q, n, d, so, n_src, t, to = com
        has_dip = (not is_vector) and n is not None and d is not None
        opt_f, opt_kw = _opt_kw({
            "dcoeffs_dr": (dcoeffs_dr if has_dip else None, _f1),
            "charges": (None if is_vector else q, _f1),
            "normals": (n if (is_vector or has_dip) else None, _f3),
            "dipoles": (d if has_dip else None, _f1),
            "src_offsets": (so, _i1),
            "out_s": (None if is_vector else out, lambda a: a),
            "out_v": (out if is_vector else None, lambda a: a),
        })
        self._run(
            _TS_AUTO_ZONAL_BUNDLE, nt, nb,
            {"is_vector": bool(is_vector), **opt_f},
            {
                "order": int(order), "n_panels": int(n_panels), "n_r": int(n_r),
                "n_rr": int(n_rr), "r_max": float(r_max),
                "n_src_shared": int(n_src), "panel_edges": _f1(panel_edges),
                "coeffs": _f1(coeffs), "centers": _f3(c), "sources": _f3(s),
                "targets": _f3(t), "tgt_offsets": _i1(to), **opt_kw,
            },
        )

    def sb_elasticity(
        self, nb: int, order: int, c1: float, c2: float, c: np.ndarray,
        s: np.ndarray, f: np.ndarray, so: np.ndarray | None, n_src: int,
        t: np.ndarray, to: np.ndarray, nt: int, out: np.ndarray,
    ) -> None:
        opt_f, opt_kw = _opt_kw({"src_offsets": (so, _i1)})
        self._run(
            _SB_ELAST_BUNDLE, nt, nb, opt_f,
            {
                "order": int(order), "c1": float(c1), "c2": float(c2),
                "n_src_shared": int(n_src), "centers": _f3(c), "sources": _f3(s),
                "forces": _f3(f), "targets": _f3(t), "tgt_offsets": _i1(to),
                "out": out, **opt_kw,
            },
        )


_FACADE = _UniversalTSStageFacade()


def _uts_ext_func_specs() -> tuple[Any, ...]:
    return ()


def load_universal_ts_aot_helpers() -> _UniversalTSStageFacade | None:
    """Return the Loopty ``StageBundle.for_params`` universal-TS facade."""
    return _FACADE if native_c_available() else None


def universal_ts_aot_helpers_available() -> bool:
    """Return ``True`` when the Loopty StageBundle UTS backend is available."""
    return load_universal_ts_aot_helpers() is not None
