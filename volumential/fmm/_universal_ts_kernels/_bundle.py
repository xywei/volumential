# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler & facade for universal TS.

Compiles all 12 non-polyhedral target-specific and shared-ball Loopty kernels
into one disk-cached shared library (zero raw C99, zero
``AOTExternalCModule``, OpenMP thread control via
:func:`loopty.runtime.set_num_threads`) and exposes a drop-in callable facade
matching the legacy ``load_universal_ts_aot_helpers()`` interface.
"""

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
    ts_modified_biharmonic_3d_knl,
    ts_yukawa_3d_knl,
)


_DUMMY_F64_1D: np.ndarray = np.zeros(1, dtype=np.float64)
_DUMMY_F64_2D: np.ndarray = np.zeros((1, 3), dtype=np.float64)
_DUMMY_I32_1D: np.ndarray = np.zeros(2, dtype=np.int32)
_DUMMY_F64_1D.setflags(write=False)
_DUMMY_F64_2D.setflags(write=False)
_DUMMY_I32_1D.setflags(write=False)

_BUNDLE_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_STATE: dict[str, Any] = {"initialized": False, "handle": None}


def _as_f64_1d(arr: np.ndarray | None) -> tuple[int, np.ndarray]:
    """Return ``(present_flag, contiguous_1d_float64)`` for optional array."""
    if arr is None:
        return 0, _DUMMY_F64_1D
    return 1, np.ascontiguousarray(arr, dtype=np.float64).ravel()


def _as_f64_n3(arr: np.ndarray | None) -> tuple[int, np.ndarray]:
    """Return ``(present_flag, contiguous_N_by_3_float64)`` for optional array."""
    if arr is None:
        return 0, _DUMMY_F64_2D
    return 1, np.ascontiguousarray(arr, dtype=np.float64).reshape(-1, 3)


def _as_i32_1d(arr: np.ndarray | None) -> tuple[int, np.ndarray]:
    """Return ``(present_flag, contiguous_1d_int32)`` for optional array."""
    if arr is None:
        return 0, _DUMMY_I32_1D
    return 1, np.ascontiguousarray(arr, dtype=np.int32).ravel()


def _eff_threads(n_threads: int, n_balls: int) -> int:
    """Resolve effective OpenMP thread count matching legacy ``if`` clause."""
    nt = max(1, int(n_threads))
    return nt if (nt > 1 and int(n_balls) >= 2) else 1


def _build_uts_stage_bundle() -> Any:
    """Compile all 12 checked Loopty non-polyhedral UTS kernels in 1 ``cc`` call."""
    waive = "balls b write disjoint [tgt_offsets[b], tgt_offsets[b+1]) slices"
    stages = {
        "ts_yukawa_3d": Schedule(ts_yukawa_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "ts_helmholtz_3d": Schedule(ts_helmholtz_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "ts_modified_biharmonic_3d": Schedule(
            ts_modified_biharmonic_3d_knl
        ).parallelize_disjoint("b", waive_reason=waive),
        "ts_auto_zonal_scalar_3d": Schedule(
            ts_auto_zonal_scalar_3d_knl
        ).parallelize_disjoint("b", waive_reason=waive),
        "ts_auto_zonal_vector_3d": Schedule(
            ts_auto_zonal_vector_3d_knl
        ).parallelize_disjoint("b", waive_reason=waive),
        "sb_laplace_3d": Schedule(sb_laplace_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "sb_yukawa_3d": Schedule(sb_yukawa_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "sb_helmholtz_3d": Schedule(sb_helmholtz_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "sb_biharmonic_3d": Schedule(sb_biharmonic_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "sb_elasticity_3d": Schedule(sb_elasticity_3d_knl).parallelize_disjoint(
            "b", waive_reason=waive
        ),
        "sb_fractional_laplacian_3d": Schedule(
            sb_fractional_laplacian_3d_knl
        ).parallelize_disjoint("b", waive_reason=waive),
        "sb_auto_zonal_scalar_3d": Schedule(
            sb_auto_zonal_scalar_3d_knl
        ).parallelize_disjoint("b", waive_reason=waive),
    }
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            bundle = StageBundle(
                stages,
                name="volumential_uts_v020",
                openmp=omp,
                opt_level=3,
                native=native,
                extra_flags=_BUNDLE_EXTRA_CFLAGS,
                cache=True,
            )
            return bundle.compile()
        except Exception:
            continue
    return None


class _UniversalTSStageFacade:
    """Drop-in facade routing universal-TS evaluators to a compiled StageBundle."""

    def __init__(self, compiled_bundle: Any) -> None:
        """Store compiled Loopty :class:`CompiledStageBundle`."""
        self._bundle = compiled_bundle
        self.external_function_names: tuple[str, ...] = ()
        self._dispatch: dict[str, Any] = {
            "ts_yukawa_3d": self.ts_yukawa_3d,
            "ts_helmholtz_3d": self.ts_helmholtz_3d,
            "ts_modified_biharmonic_3d": self.ts_modified_biharmonic_3d,
            "ts_auto_zonal_scalar_3d": self.ts_auto_zonal_scalar_3d,
            "ts_auto_zonal_vector_3d": self.ts_auto_zonal_vector_3d,
            "sb_laplace_3d": self.sb_laplace_3d,
            "sb_yukawa_3d": self.sb_yukawa_3d,
            "sb_helmholtz_3d": self.sb_helmholtz_3d,
            "sb_biharmonic_3d": self.sb_biharmonic_3d,
            "sb_elasticity_3d": self.sb_elasticity_3d,
            "sb_fractional_laplacian_3d": self.sb_fractional_laplacian_3d,
            "sb_auto_zonal_scalar_3d": self.sb_auto_zonal_scalar_3d,
        }

    def __getitem__(self, name: str) -> Any:
        """Return callable stage wrapper by legacy function name."""
        return self._dispatch[name]

    def ts_yukawa_3d(
        self,
        n_balls: int,
        order: int,
        kappa: float,
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        drift: np.ndarray | None,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch target-specific O(p) Yukawa / advection-diffusion kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dip = 1 if (has_nrm and has_d) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        if drift is not None:
            dr = np.asarray(drift, dtype=np.float64).ravel()
            has_drift, bx, by, bz = 1, float(dr[0]), float(dr[1]), float(dr[2])
        else:
            has_drift, bx, by, bz = 0, 0.0, 0.0, 0.0
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["ts_yukawa_3d"](
                int(order),
                float(kappa),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                has_drift,
                bx,
                by,
                bz,
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
            )

    def ts_helmholtz_3d(
        self,
        n_balls: int,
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
        n_threads: int,
        out_re: np.ndarray,
        out_im: np.ndarray,
    ) -> None:
        """Dispatch target-specific O(p) 3D complex Helmholtz kernel."""
        has_chg, qr = _as_f64_1d(charges_re)
        has_chg_im, qi = _as_f64_1d(charges_im)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_dr, dr = _as_f64_1d(dipoles_re)
        has_dip_im, di = _as_f64_1d(dipoles_im)
        has_dip = 1 if (has_nrm and has_dr) else 0
        if has_chg and not has_chg_im:
            qi = qr
        if has_dip and not has_dip_im:
            di = dr
        use_soff, soff = _as_i32_1d(src_offsets)
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["ts_helmholtz_3d"](
                int(order),
                float(wavenumber),
                has_chg,
                has_chg_im,
                has_dip,
                has_dip_im,
                use_soff,
                int(n_src_shared),
                centers,
                sources,
                qr,
                qi,
                n_arr,
                dr,
                di,
                soff,
                targets,
                tgt_offsets,
                out_re,
                out_im,
            )

    def ts_modified_biharmonic_3d(
        self,
        n_balls: int,
        order: int,
        kappa: float,
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch target-specific O(p) 3D modified biharmonic kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dip = 1 if (has_nrm and has_d) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["ts_modified_biharmonic_3d"](
                int(order),
                float(kappa),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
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
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch target-specific O(p) piecewise-Chebyshev scalar zonal kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dc, dc_arr = _as_f64_1d(dcoeffs_dr)
        has_dip = 1 if (has_nrm and has_d and has_dc) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        pe = np.ascontiguousarray(panel_edges, dtype=np.float64).ravel()
        cf = np.ascontiguousarray(coeffs, dtype=np.float64).ravel()
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["ts_auto_zonal_scalar_3d"](
                int(order),
                int(n_panels),
                int(n_r),
                int(n_rr),
                float(r_max),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                pe,
                cf,
                dc_arr,
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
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
        centers: np.ndarray,
        sources: np.ndarray,
        forces: np.ndarray,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch target-specific O(p) 3x3 5-invariant vector zonal kernel."""
        use_soff, soff = _as_i32_1d(src_offsets)
        pe = np.ascontiguousarray(panel_edges, dtype=np.float64).ravel()
        cf = np.ascontiguousarray(coeffs, dtype=np.float64).ravel()
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["ts_auto_zonal_vector_3d"](
                int(order),
                int(n_panels),
                int(n_r),
                int(n_rr),
                float(r_max),
                use_soff,
                int(n_src_shared),
                pe,
                cf,
                centers,
                sources,
                forces,
                soff,
                targets,
                tgt_offsets,
                out,
            )

    def sb_laplace_3d(
        self,
        n_balls: int,
        order: int,
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        aniso_mat: np.ndarray | None,
        prefactor: float,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^2) Laplace / anisotropic diffusion kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dip = 1 if (has_nrm and has_d) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        if aniso_mat is not None:
            am = np.asarray(aniso_mat, dtype=np.float64).ravel()
            use_aniso = 1
            m_vals = tuple(float(am[i]) for i in range(9))
        else:
            use_aniso = 0
            m_vals = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_laplace_3d"](
                int(order),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                use_aniso,
                *m_vals,
                float(prefactor),
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
            )

    def sb_yukawa_3d(
        self,
        n_balls: int,
        order: int,
        kappa: float,
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        drift: np.ndarray | None,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^2) Yukawa / advection-diffusion kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dip = 1 if (has_nrm and has_d) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        if drift is not None:
            dr = np.asarray(drift, dtype=np.float64).ravel()
            has_drift, bx, by, bz = 1, float(dr[0]), float(dr[1]), float(dr[2])
        else:
            has_drift, bx, by, bz = 0, 0.0, 0.0, 0.0
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_yukawa_3d"](
                int(order),
                float(kappa),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                has_drift,
                bx,
                by,
                bz,
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
            )

    def sb_helmholtz_3d(
        self,
        n_balls: int,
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
        n_threads: int,
        out_re: np.ndarray,
        out_im: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^2) 3D complex Helmholtz kernel."""
        has_chg, qr = _as_f64_1d(charges_re)
        has_chg_im, qi = _as_f64_1d(charges_im)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_dr, dr = _as_f64_1d(dipoles_re)
        has_dip_im, di = _as_f64_1d(dipoles_im)
        has_dip = 1 if (has_nrm and has_dr) else 0
        if has_chg and not has_chg_im:
            qi = qr
        if has_dip and not has_dip_im:
            di = dr
        use_soff, soff = _as_i32_1d(src_offsets)
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_helmholtz_3d"](
                int(order),
                float(wavenumber),
                has_chg,
                has_chg_im,
                has_dip,
                has_dip_im,
                use_soff,
                int(n_src_shared),
                centers,
                sources,
                qr,
                qi,
                n_arr,
                dr,
                di,
                soff,
                targets,
                tgt_offsets,
                out_re,
                out_im,
            )

    def sb_biharmonic_3d(
        self,
        n_balls: int,
        order: int,
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^2) 3D biharmonic Almansi kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dip = 1 if (has_nrm and has_d) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_biharmonic_3d"](
                int(order),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
            )

    def sb_elasticity_3d(
        self,
        n_balls: int,
        order: int,
        c1: float,
        c2: float,
        centers: np.ndarray,
        sources: np.ndarray,
        forces: np.ndarray,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^2) 3D Stokeslet / Kelvinlet kernel."""
        use_soff, soff = _as_i32_1d(src_offsets)
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_elasticity_3d"](
                int(order),
                float(c1),
                float(c2),
                use_soff,
                int(n_src_shared),
                centers,
                sources,
                forces,
                soff,
                targets,
                tgt_offsets,
                out,
            )

    def sb_fractional_laplacian_3d(
        self,
        n_balls: int,
        order: int,
        lam: float,
        c_s: float,
        gamma_mat: np.ndarray,
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^3) fractional Laplacian kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dip = 1 if (has_nrm and has_d) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        gamma_arr = np.ascontiguousarray(gamma_mat, dtype=np.float64).ravel()
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_fractional_laplacian_3d"](
                int(order),
                float(lam),
                float(c_s),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                gamma_arr,
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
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
        centers: np.ndarray,
        sources: np.ndarray,
        charges: np.ndarray | None,
        normals: np.ndarray | None,
        dipoles: np.ndarray | None,
        src_offsets: np.ndarray | None,
        n_src_shared: int,
        targets: np.ndarray,
        tgt_offsets: np.ndarray,
        n_threads: int,
        out: np.ndarray,
    ) -> None:
        """Dispatch shared-ball O(p^2 * rank) separable SVD scalar zonal kernel."""
        has_chg, q_arr = _as_f64_1d(charges)
        has_nrm, n_arr = _as_f64_n3(normals)
        has_d, d_arr = _as_f64_1d(dipoles)
        has_dv, dv_arr = _as_f64_1d(svd_dv)
        has_dip = 1 if (has_nrm and has_d and has_dv) else 0
        use_soff, soff = _as_i32_1d(src_offsets)
        pe = np.ascontiguousarray(panel_edges, dtype=np.float64).ravel()
        rk = np.ascontiguousarray(svd_ranks, dtype=np.int32).ravel()
        su = np.ascontiguousarray(svd_u, dtype=np.float64).ravel()
        sv = np.ascontiguousarray(svd_v, dtype=np.float64).ravel()
        with set_num_threads(_eff_threads(n_threads, n_balls)):
            self._bundle["sb_auto_zonal_scalar_3d"](
                int(order),
                int(n_panels),
                int(n_r),
                int(n_rr),
                int(max_rank),
                float(r_max),
                has_chg,
                has_dip,
                use_soff,
                int(n_src_shared),
                pe,
                rk,
                su,
                sv,
                dv_arr,
                centers,
                sources,
                q_arr,
                n_arr,
                d_arr,
                soff,
                targets,
                tgt_offsets,
                out,
            )


def _uts_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return external C99 function specs (empty: 0 raw C99 functions remain)."""
    return ()


def load_universal_ts_aot_helpers() -> _UniversalTSStageFacade | None:
    """Compile (once, disk-cached) and load the universal-TS Loopty StageBundle."""
    if _BUNDLE_STATE["initialized"]:
        return _BUNDLE_STATE["handle"]
    with _BUNDLE_LOCK:
        if _BUNDLE_STATE["initialized"]:
            return _BUNDLE_STATE["handle"]
        compiled = _build_uts_stage_bundle()
        _BUNDLE_STATE["handle"] = (
            _UniversalTSStageFacade(compiled) if compiled is not None else None
        )
        _BUNDLE_STATE["initialized"] = True
        return _BUNDLE_STATE["handle"]


def universal_ts_aot_helpers_available() -> bool:
    """Return ``True`` when the compiled universal-TS StageBundle loads."""
    return load_universal_ts_aot_helpers() is not None
