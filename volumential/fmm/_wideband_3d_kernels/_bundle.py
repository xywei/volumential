# SPDX-License-Identifier: MIT
"""Compiled StageBundle + minimal AOTExternalCModule facade for 3D wideband FMM.

Compiles all 15 migrated Loopty ``@kernel(non_polyhedral=True)`` stages in a
single disk-cached :class:`~loopty.StageBundle` (one ``cc`` invocation on cold
cache, zero on warm hit), loads the minimal 9-function irreducible external C
:class:`~loopty.aot.AOTLibrary` (octree, 4-list builders, and Stockham 2/3/4/5
FFT), and presents a unified facade preserving exact caller conventions.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from loopty import StageBundle

from ._external_c import (
    _EXT_EXTRA_CFLAGS_3D,
    _WIDEBAND_3D_EXT_C_SOURCE,
    _wideband_3d_ext_func_specs,
)
from ._lir_high import build_high_schedules
from ._lir_low_sh import build_low_sh_schedules
from ._lir_low_trans import build_low_trans_schedules
from ._lir_p2p import build_p2p_schedules
from volumential._native.builder import (
    build_external_c_aot_library,
    default_aot_output_dir,
)
from volumential._runtime.native_compile import load_verified_aot_library


_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

_EXT_LIB_LOCK_3D = threading.Lock()
_EXT_LIB_STATE_3D: dict[str, Any] = {"initialized": False, "handle": None}


def _distinct_grad_buffers(
    pg: int,
    gx_r: np.ndarray,
    gx_i: np.ndarray,
    gy_r: np.ndarray,
    gy_i: np.ndarray,
    gz_r: np.ndarray,
    gz_i: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Return six non-aliasing gradient buffers when ``pg != 2``."""
    if pg == 2:
        return gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
    return (
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
    )


def _compile_wideband_3d_stage_bundle() -> Any:
    """Compile all 15 migrated 3D wideband LIR stages in one cached StageBundle."""
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            stages: dict[str, Any] = {}
            stages.update(build_p2p_schedules(openmp=omp))
            stages.update(build_low_sh_schedules(openmp=omp))
            stages.update(build_low_trans_schedules(openmp=omp))
            stages.update(build_high_schedules(openmp=omp))
            bundle = StageBundle(
                stages,
                name="volumential_wh3d_lir",
                openmp=omp,
                opt_level=3,
                native=native,
                extra_flags=_EXT_EXTRA_CFLAGS_3D,
                cache=True,
            )
            return bundle.compile()
        except Exception:
            continue
    return None


def _load_minimal_external_c_lib() -> Any | None:
    """Compile (once, SHA-256 cached) and load the minimal 9-fn C AOTLibrary."""
    key_bytes = (
        _WIDEBAND_3D_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS_3D)
    ).encode("utf-8")
    digest = hashlib.sha256(key_bytes).hexdigest()[:16]
    lib_name = f"volumential_wh3d_ext_{digest}"
    out_dir = default_aot_output_dir(f"wh3d_ext_{digest}", target="native")
    so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
    manifest_path = out_dir / "manifest.json"
    if so_path.is_file() and manifest_path.is_file():
        try:
            return load_verified_aot_library(
                so_path, manifest_path=manifest_path, verify_sha256=True
            )
        except Exception:
            pass
    for omp, march in ((True, True), (False, True), (False, False)):
        try:
            art = build_external_c_aot_library(
                lib_name,
                _WIDEBAND_3D_EXT_C_SOURCE,
                _wideband_3d_ext_func_specs(),
                output_dir=out_dir,
                target="native",
                extra_cflags=_EXT_EXTRA_CFLAGS_3D,
                link_libs=("m",),
                openmp=omp,
                opt_level=3,
                march_native=march,
                description=(
                    "3D wideband Helmholtz FMM irreducible C helpers "
                    "(adaptive octree, 4-list hash builder, Stockham 2/3/4/5 FFT)"
                ),
            )
            return load_verified_aot_library(
                Path(art.shared_lib_path),
                manifest_path=Path(art.manifest_path),
                verify_sha256=True,
            )
        except Exception:
            continue
    return None


class _Wideband3DAOTFacade:
    """Facade combining minimal external C AOT helpers with Loopty StageBundle.

    Exposes ``.manifest`` from the minimal external C :class:`AOTLibrary`,
    delegates the 9 irreducible C helpers directly to that library, and routes
    all 15 migrated numerical stages to the single-``cc`` Loopty
    :class:`~loopty.StageBundle`.
    """

    def __init__(self, ext_lib: Any, stage_bundle: Any) -> None:
        """Bind verified external C library and compiled Loopty StageBundle."""
        self._ext = ext_lib
        self._bundle = stage_bundle

    @property
    def manifest(self) -> Any:
        """Return the SHA-256 verified AOT manifest of the external C module."""
        return self._ext.manifest

    def __getattr__(self, name: str) -> Any:
        """Delegate retained irreducible C functions to the external AOTLibrary."""
        return getattr(self._ext, name)

    # -----------------------------------------------------------------------
    # 1. Near-Field List-1 P2P & Direct Reference
    # -----------------------------------------------------------------------

    def eval_p2p_list1_3d_c(
        self,
        n_tgt_leaves: int,
        tgt_leaf_ids: np.ndarray,
        l1_ptr: np.ndarray,
        l1_src_boxes: np.ndarray,
        src_start: np.ndarray,
        src_end: np.ndarray,
        tgt_start: np.ndarray,
        tgt_end: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        kr: float,
        ki: float,
        same_src_tgt: int,
        pg: int,
        num_threads: int,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        gx_r: np.ndarray,
        gx_i: np.ndarray,
        gy_r: np.ndarray,
        gy_i: np.ndarray,
        gz_r: np.ndarray,
        gz_i: np.ndarray,
    ) -> None:
        """Evaluate List-1 near-field 3D Helmholtz P2P via Loopty StageBundle."""
        del num_threads
        n_tl = int(n_tgt_leaves)
        if n_tl <= 0 or l1_src_boxes.size == 0:
            return
        gxr, gxi, gyr, gyi, gzr, gzi = _distinct_grad_buffers(
            int(pg), gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        self._bundle["eval_p2p_list1_3d_lir"](
            tgt_leaf_ids[:n_tl],
            l1_ptr[: n_tl + 1],
            l1_src_boxes,
            src_start,
            src_end,
            tgt_start,
            tgt_end,
            sx,
            sy,
            sz,
            tx,
            ty,
            tz,
            int(has_chg),
            cr,
            ci,
            int(has_dip),
            pxr,
            pxi,
            pyr,
            pyi,
            pzr,
            pzi,
            float(kr),
            float(ki),
            int(same_src_tgt),
            int(pg),
            pot_r,
            pot_i,
            gxr,
            gxi,
            gyr,
            gyi,
            gzr,
            gzi,
        )

    def eval_direct_3d_c(
        self,
        n_src: int,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        n_tgt: int,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        has_self_skip: int,
        self_skip: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        kr: float,
        ki: float,
        pg: int,
        num_threads: int,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        gx_r: np.ndarray,
        gx_i: np.ndarray,
        gy_r: np.ndarray,
        gy_i: np.ndarray,
        gz_r: np.ndarray,
        gz_i: np.ndarray,
    ) -> None:
        """Evaluate direct 3D Helmholtz reference via Loopty StageBundle."""
        del num_threads
        ns = int(n_src)
        nt = int(n_tgt)
        if nt <= 0:
            return
        gxr, gxi, gyr, gyi, gzr, gzi = _distinct_grad_buffers(
            int(pg), gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        self._bundle["eval_direct_3d_lir"](
            sx[:ns],
            sy[:ns],
            sz[:ns],
            tx[:nt],
            ty[:nt],
            tz[:nt],
            int(has_self_skip),
            self_skip,
            int(has_chg),
            cr,
            ci,
            int(has_dip),
            pxr,
            pxi,
            pyr,
            pyi,
            pzr,
            pzi,
            float(kr),
            float(ki),
            int(pg),
            pot_r[:nt],
            pot_i[:nt],
            gxr[:nt] if int(pg) == 2 else gxr,
            gxi[:nt] if int(pg) == 2 else gxi,
            gyr[:nt] if int(pg) == 2 else gyr,
            gyi[:nt] if int(pg) == 2 else gyi,
            gzr[:nt] if int(pg) == 2 else gzr,
            gzi[:nt] if int(pg) == 2 else gzi,
        )

    # -----------------------------------------------------------------------
    # 2. Low-Frequency Scaled Spherical Harmonics (P2M, L2P, List-3, List-4)
    # -----------------------------------------------------------------------

    def eval_p2m_low_3d_c(
        self,
        n_leaves: int,
        leaf_box_ids: np.ndarray,
        leaf_loc_ids: np.ndarray,
        src_start: np.ndarray,
        src_end: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        cz: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        kr: float,
        ki: float,
        p: int,
        rscale: float,
        num_threads: int,
        m_r: np.ndarray,
        m_i: np.ndarray,
    ) -> int:
        """Evaluate low-frequency leaf P2M via Loopty StageBundle."""
        del num_threads
        nl = int(n_leaves)
        if nl <= 0:
            return 0
        p_i = int(p)
        p1 = p_i + 1 if int(has_dip) != 0 else p_i
        nmodes = (p_i + 1) * (p_i + 1)
        nmodes1 = (p1 + 1) * (p1 + 1)
        self._bundle["eval_p2m_low_3d_lir"](
            leaf_box_ids[:nl],
            leaf_loc_ids[:nl],
            src_start,
            src_end,
            cx,
            cy,
            cz,
            sx,
            sy,
            sz,
            int(has_chg),
            cr,
            ci,
            int(has_dip),
            pxr,
            pxi,
            pyr,
            pyi,
            pzr,
            pzi,
            float(kr),
            float(ki),
            p_i,
            p1,
            p1 + 1,
            nmodes1,
            float(rscale),
            m_r.reshape(-1, nmodes),
            m_i.reshape(-1, nmodes),
        )
        return 0

    def eval_l2p_low_3d_c(
        self,
        n_leaves: int,
        leaf_box_ids: np.ndarray,
        leaf_loc_ids: np.ndarray,
        tgt_start: np.ndarray,
        tgt_end: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        cz: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        kr: float,
        ki: float,
        p: int,
        rscale: float,
        pg: int,
        num_threads: int,
        l_r: np.ndarray,
        l_i: np.ndarray,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        gx_r: np.ndarray,
        gx_i: np.ndarray,
        gy_r: np.ndarray,
        gy_i: np.ndarray,
        gz_r: np.ndarray,
        gz_i: np.ndarray,
    ) -> int:
        """Evaluate low-frequency leaf L2P via Loopty StageBundle."""
        del num_threads
        nl = int(n_leaves)
        if nl <= 0:
            return 0
        p_i = int(p)
        p1 = p_i + 1 if int(pg) == 2 else p_i
        nmodes = (p_i + 1) * (p_i + 1)
        nmodes1 = (p1 + 1) * (p1 + 1)
        gxr, gxi, gyr, gyi, gzr, gzi = _distinct_grad_buffers(
            int(pg), gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        self._bundle["eval_l2p_low_3d_lir"](
            leaf_box_ids[:nl],
            leaf_loc_ids[:nl],
            tgt_start,
            tgt_end,
            cx,
            cy,
            cz,
            tx,
            ty,
            tz,
            float(kr),
            float(ki),
            p_i,
            p1,
            p1 + 1,
            nmodes1,
            float(rscale),
            int(pg),
            l_r.reshape(-1, nmodes),
            l_i.reshape(-1, nmodes),
            pot_r,
            pot_i,
            gxr,
            gxi,
            gyr,
            gyi,
            gzr,
            gzi,
        )
        return 0

    def eval_list3_low_3d_c(
        self,
        n_tgt_leaves: int,
        tgt_leaf_ids: np.ndarray,
        l3_ptr: np.ndarray,
        l3_src_box_ids: np.ndarray,
        l3_src_loc_ids: np.ndarray,
        tgt_start: np.ndarray,
        tgt_end: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        cz: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        kr: float,
        ki: float,
        p: int,
        rscale: float,
        pg: int,
        num_threads: int,
        m_r: np.ndarray,
        m_i: np.ndarray,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        gx_r: np.ndarray,
        gx_i: np.ndarray,
        gy_r: np.ndarray,
        gy_i: np.ndarray,
        gz_r: np.ndarray,
        gz_i: np.ndarray,
    ) -> int:
        """Evaluate low-frequency List-3 M2P via Loopty StageBundle."""
        del num_threads
        ntl = int(n_tgt_leaves)
        if ntl <= 0 or l3_src_box_ids.size == 0:
            return 0
        p_i = int(p)
        p1 = p_i + 1 if int(pg) == 2 else p_i
        nmodes = (p_i + 1) * (p_i + 1)
        nmodes1 = (p1 + 1) * (p1 + 1)
        gxr, gxi, gyr, gyi, gzr, gzi = _distinct_grad_buffers(
            int(pg), gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        self._bundle["eval_list3_low_3d_lir"](
            tgt_leaf_ids[:ntl],
            l3_ptr[: ntl + 1],
            l3_src_box_ids,
            l3_src_loc_ids,
            tgt_start,
            tgt_end,
            cx,
            cy,
            cz,
            tx,
            ty,
            tz,
            float(kr),
            float(ki),
            p_i,
            p1,
            p1 + 1,
            nmodes1,
            float(rscale),
            int(pg),
            m_r.reshape(-1, nmodes),
            m_i.reshape(-1, nmodes),
            pot_r,
            pot_i,
            gxr,
            gxi,
            gyr,
            gyi,
            gzr,
            gzi,
        )
        return 0

    def eval_list4_low_3d_c(
        self,
        n_tgt_boxes: int,
        tgt_box_ids: np.ndarray,
        tgt_loc_ids: np.ndarray,
        l4_ptr: np.ndarray,
        l4_src_box_ids: np.ndarray,
        src_start: np.ndarray,
        src_end: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        cz: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        kr: float,
        ki: float,
        p: int,
        rscale: float,
        num_threads: int,
        l_r: np.ndarray,
        l_i: np.ndarray,
    ) -> int:
        """Evaluate low-frequency List-4 P2L via Loopty StageBundle."""
        del num_threads
        ntb = int(n_tgt_boxes)
        if ntb <= 0 or l4_src_box_ids.size == 0:
            return 0
        p_i = int(p)
        p1 = p_i + 1 if int(has_dip) != 0 else p_i
        nmodes = (p_i + 1) * (p_i + 1)
        nmodes1 = (p1 + 1) * (p1 + 1)
        self._bundle["eval_list4_low_3d_lir"](
            tgt_box_ids[:ntb],
            tgt_loc_ids[:ntb],
            l4_ptr[: ntb + 1],
            l4_src_box_ids,
            src_start,
            src_end,
            cx,
            cy,
            cz,
            sx,
            sy,
            sz,
            int(has_chg),
            cr,
            ci,
            int(has_dip),
            pxr,
            pxi,
            pyr,
            pyi,
            pzr,
            pzi,
            float(kr),
            float(ki),
            p_i,
            p1,
            p1 + 1,
            nmodes1,
            float(rscale),
            l_r.reshape(-1, nmodes),
            l_i.reshape(-1, nmodes),
        )
        return 0

    # -----------------------------------------------------------------------
    # 3. Low-Frequency Coaxial M2M, L2L & 6-Cone Plane-Wave M2L
    # -----------------------------------------------------------------------

    def eval_m2m_low_3d_c(
        self,
        n_parents: int,
        parent_children_loc: np.ndarray,
        p_p: int,
        p_c: int,
        phi_stride: int,
        d_pos_flat: np.ndarray,
        d_neg_flat: np.ndarray,
        d_off: np.ndarray,
        c_phi_tab: np.ndarray,
        s_phi_tab: np.ndarray,
        coax_r: np.ndarray,
        coax_i: np.ndarray,
        mc_r: np.ndarray,
        mc_i: np.ndarray,
        mp_r: np.ndarray,
        mp_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate low-frequency coaxial M2M via Loopty StageBundle."""
        del num_threads
        np_cnt = int(n_parents)
        if np_cnt <= 0:
            return 0
        p_pi = int(p_p)
        p_ci = int(p_c)
        p_min = min(p_pi, p_ci)
        ps = int(phi_stride)
        nmodes_p = (p_pi + 1) * (p_pi + 1)
        nmodes_c = (p_ci + 1) * (p_ci + 1)
        self._bundle["eval_m2m_low_3d_lir"](
            parent_children_loc.reshape(np_cnt, 8),
            p_pi,
            p_ci,
            p_min,
            d_pos_flat,
            d_neg_flat,
            d_off,
            c_phi_tab.reshape(4, ps),
            s_phi_tab.reshape(4, ps),
            coax_r.reshape(p_min + 1, p_pi + 1, p_ci + 1),
            coax_i.reshape(p_min + 1, p_pi + 1, p_ci + 1),
            mc_r.reshape(-1, nmodes_c),
            mc_i.reshape(-1, nmodes_c),
            mp_r.reshape(np_cnt, nmodes_p),
            mp_i.reshape(np_cnt, nmodes_p),
        )
        return 0

    def eval_l2l_low_3d_c(
        self,
        n_children: int,
        child_parent_loc: np.ndarray,
        child_oct: np.ndarray,
        p_p: int,
        p_c: int,
        phi_stride: int,
        d_pos_flat: np.ndarray,
        d_neg_flat: np.ndarray,
        d_off: np.ndarray,
        c_phi_tab: np.ndarray,
        s_phi_tab: np.ndarray,
        coax_r: np.ndarray,
        coax_i: np.ndarray,
        lp_r: np.ndarray,
        lp_i: np.ndarray,
        lc_r: np.ndarray,
        lc_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate low-frequency coaxial L2L via Loopty StageBundle."""
        del num_threads
        nc_cnt = int(n_children)
        if nc_cnt <= 0:
            return 0
        p_pi = int(p_p)
        p_ci = int(p_c)
        p_min = min(p_pi, p_ci)
        ps = int(phi_stride)
        nmodes_p = (p_pi + 1) * (p_pi + 1)
        nmodes_c = (p_ci + 1) * (p_ci + 1)
        self._bundle["eval_l2l_low_3d_lir"](
            child_parent_loc[:nc_cnt],
            child_oct[:nc_cnt],
            p_pi,
            p_ci,
            p_min,
            d_pos_flat,
            d_neg_flat,
            d_off,
            c_phi_tab.reshape(4, ps),
            s_phi_tab.reshape(4, ps),
            coax_r.reshape(p_min + 1, p_ci + 1, p_pi + 1),
            coax_i.reshape(p_min + 1, p_ci + 1, p_pi + 1),
            lp_r.reshape(-1, nmodes_p),
            lp_i.reshape(-1, nmodes_p),
            lc_r.reshape(nc_cnt, nmodes_c),
            lc_i.reshape(nc_cnt, nmodes_c),
        )
        return 0

    def eval_m2l_pw_axis_3d_c(
        self,
        n_boxes: int,
        p: int,
        use_rot: int,
        rot_r: np.ndarray,
        rot_i: np.ndarray,
        rot_off: np.ndarray,
        n_rad: int,
        n_dir: int,
        ring_off: np.ndarray,
        ring_m: np.ndarray,
        cos_phi: np.ndarray,
        sin_phi: np.ndarray,
        qm2e_r: np.ndarray,
        qm2e_i: np.ndarray,
        qe2l_r: np.ndarray,
        qe2l_i: np.ndarray,
        t_uv_r: np.ndarray,
        t_uv_i: np.ndarray,
        t_w_r: np.ndarray,
        t_w_i: np.ndarray,
        pos_ptr: np.ndarray,
        pos_src: np.ndarray,
        pos_uv: np.ndarray,
        pos_dw: np.ndarray,
        neg_ptr: np.ndarray,
        neg_src: np.ndarray,
        neg_uv: np.ndarray,
        neg_dw: np.ndarray,
        m_r: np.ndarray,
        m_i: np.ndarray,
        l_r: np.ndarray,
        l_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate one +/-axis pair of 6-cone plane-wave M2L via StageBundle."""
        del num_threads
        nb = int(n_boxes)
        nr = int(n_rad)
        nd = int(n_dir)
        if nb <= 0 or nd <= 0 or nr <= 0:
            return 0
        p_i = int(p)
        nmodes = (p_i + 1) * (p_i + 1)
        rm = ring_m[:nr]
        max_m = max(int(rm.max()), 1)
        dft_klim = np.minimum(rm // 2, p_i).astype(np.int32)
        dft_off = np.zeros(nr + 1, dtype=np.int32)
        np.cumsum((dft_klim + 1) * rm, out=dft_off[1:])
        dft_size = max(int(dft_off[-1]), 1)
        dft_c = np.empty(dft_size, dtype=np.float64)
        dft_s = np.empty(dft_size, dtype=np.float64)

        self._bundle["eval_m2l_pw_dft_prep_3d_lir"](
            ring_off[: nr + 1],
            rm,
            dft_off,
            dft_klim,
            cos_phi[:nd],
            sin_phi[:nd],
            dft_c,
            dft_s,
        )

        wp_r = np.empty((nb, nd), dtype=np.float64)
        wp_i = np.empty((nb, nd), dtype=np.float64)
        wn_r = np.empty((nb, nd), dtype=np.float64)
        wn_i = np.empty((nb, nd), dtype=np.float64)

        self._bundle["eval_m2l_pw_m2e_3d_lir"](
            p_i,
            int(use_rot),
            max_m,
            2 * p_i + 1,
            rot_r,
            rot_i,
            rot_off,
            ring_off[: nr + 1],
            rm,
            dft_off,
            dft_klim,
            dft_c,
            dft_s,
            qm2e_r.reshape(p_i + 1, nr, p_i + 1),
            qm2e_i.reshape(p_i + 1, nr, p_i + 1),
            m_r.reshape(nb, nmodes),
            m_i.reshape(nb, nmodes),
            wp_r,
            wp_i,
            wn_r,
            wn_i,
        )

        self._bundle["eval_m2l_pw_e2el_3d_lir"](
            p_i,
            int(use_rot),
            max_m,
            rot_r,
            rot_i,
            rot_off,
            ring_off[: nr + 1],
            rm,
            dft_off,
            dft_klim,
            dft_c,
            dft_s,
            qe2l_r.reshape(p_i + 1, nr, p_i + 1),
            qe2l_i.reshape(p_i + 1, nr, p_i + 1),
            t_uv_r.reshape(49, nd),
            t_uv_i.reshape(49, nd),
            t_w_r.reshape(2, nd),
            t_w_i.reshape(2, nd),
            pos_ptr[: nb + 1],
            pos_src,
            pos_uv,
            pos_dw,
            neg_ptr[: nb + 1],
            neg_src,
            neg_uv,
            neg_dw,
            wp_r,
            wp_i,
            wn_r,
            wn_i,
            l_r.reshape(nb, nmodes),
            l_i.reshape(nb, nmodes),
        )
        return 0

    # -----------------------------------------------------------------------
    # 4. High-Frequency M2M, L2L, Crossover Bridges & List-3/List-4
    # -----------------------------------------------------------------------

    def eval_m2m_high_3d_c(
        self,
        n_parents: int,
        parent_children_loc: np.ndarray,
        l_c: int,
        n_th_c: int,
        n_ph_c: int,
        n_th_p: int,
        n_ph_p: int,
        i_even: np.ndarray,
        i_odd: np.ndarray,
        sh_r: np.ndarray,
        sh_i: np.ndarray,
        fc_r: np.ndarray,
        fc_i: np.ndarray,
        fp_r: np.ndarray,
        fp_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate high-frequency 3D M2M via Loopty StageBundle + FFT FFI."""
        del num_threads
        np_cnt = int(n_parents)
        if np_cnt <= 0:
            return 0
        lc = int(l_c)
        ntc, npc = int(n_th_c), int(n_ph_c)
        ntp, npp = int(n_th_p), int(n_ph_p)
        hc, hp = ntc // 2, ntp // 2
        self._bundle["eval_m2m_high_3d_lir"](
            parent_children_loc.reshape(np_cnt, 8),
            lc,
            i_even.reshape(lc + 1, hp, hc),
            i_odd.reshape(lc + 1, hp, hc),
            sh_r.reshape(8, ntp, npp),
            sh_i.reshape(8, ntp, npp),
            fc_r.reshape(-1, ntc, npc),
            fc_i.reshape(-1, ntc, npc),
            fp_r.reshape(np_cnt, ntp, npp),
            fp_i.reshape(np_cnt, ntp, npp),
        )
        return 0

    def eval_l2l_high_3d_c(
        self,
        n_children: int,
        child_parent_loc: np.ndarray,
        child_oct: np.ndarray,
        l_c: int,
        n_th_c: int,
        n_ph_c: int,
        n_th_p: int,
        n_ph_p: int,
        an_even: np.ndarray,
        an_odd: np.ndarray,
        sh_r: np.ndarray,
        sh_i: np.ndarray,
        gp_r: np.ndarray,
        gp_i: np.ndarray,
        gc_r: np.ndarray,
        gc_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate high-frequency 3D L2L via Loopty StageBundle + FFT FFI."""
        del num_threads
        nc_cnt = int(n_children)
        if nc_cnt <= 0:
            return 0
        lc = int(l_c)
        ntc, npc = int(n_th_c), int(n_ph_c)
        ntp, npp = int(n_th_p), int(n_ph_p)
        hc, hp = ntc // 2, ntp // 2
        self._bundle["eval_l2l_high_3d_lir"](
            child_parent_loc[:nc_cnt],
            child_oct[:nc_cnt],
            lc,
            an_even.reshape(lc + 1, hc, hp),
            an_odd.reshape(lc + 1, hc, hp),
            sh_r.reshape(8, ntp, npp),
            sh_i.reshape(8, ntp, npp),
            gp_r.reshape(-1, ntp, npp),
            gp_i.reshape(-1, ntp, npp),
            gc_r.reshape(nc_cnt, ntc, npc),
            gc_i.reshape(nc_cnt, ntc, npc),
        )
        return 0

    def eval_low_to_high_m2m_3d_c(
        self,
        n_parents: int,
        parent_children_loc: np.ndarray,
        p_c: int,
        n_th_p: int,
        n_ph_p: int,
        b_r: np.ndarray,
        b_i: np.ndarray,
        sh_r: np.ndarray,
        sh_i: np.ndarray,
        mc_r: np.ndarray,
        mc_i: np.ndarray,
        fp_r: np.ndarray,
        fp_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate upward low->high crossover bridge via Loopty StageBundle."""
        del num_threads
        np_cnt = int(n_parents)
        if np_cnt <= 0:
            return 0
        pc = int(p_c)
        ntp, npp = int(n_th_p), int(n_ph_p)
        hp = ntp // 2
        nmodes_c = (pc + 1) * (pc + 1)
        self._bundle["eval_low_to_high_m2m_3d_lir"](
            parent_children_loc.reshape(np_cnt, 8),
            pc,
            b_r.reshape(pc + 1, hp, pc + 1),
            b_i.reshape(pc + 1, hp, pc + 1),
            sh_r.reshape(8, ntp, npp),
            sh_i.reshape(8, ntp, npp),
            mc_r.reshape(-1, nmodes_c),
            mc_i.reshape(-1, nmodes_c),
            fp_r.reshape(np_cnt, ntp, npp),
            fp_i.reshape(np_cnt, ntp, npp),
        )
        return 0

    def eval_high_to_low_l2l_3d_c(
        self,
        n_children: int,
        child_parent_loc: np.ndarray,
        child_oct: np.ndarray,
        p_c: int,
        n_th_p: int,
        n_ph_p: int,
        a_r: np.ndarray,
        a_i: np.ndarray,
        sh_r: np.ndarray,
        sh_i: np.ndarray,
        gp_r: np.ndarray,
        gp_i: np.ndarray,
        lc_r: np.ndarray,
        lc_i: np.ndarray,
        num_threads: int,
    ) -> int:
        """Evaluate downward high->low crossover bridge via Loopty StageBundle."""
        del num_threads
        nc_cnt = int(n_children)
        if nc_cnt <= 0:
            return 0
        pc = int(p_c)
        ntp, npp = int(n_th_p), int(n_ph_p)
        hp = ntp // 2
        nmodes_c = (pc + 1) * (pc + 1)
        self._bundle["eval_high_to_low_l2l_3d_lir"](
            child_parent_loc[:nc_cnt],
            child_oct[:nc_cnt],
            pc,
            a_r.reshape(pc + 1, pc + 1, hp),
            a_i.reshape(pc + 1, pc + 1, hp),
            sh_r.reshape(8, ntp, npp),
            sh_i.reshape(8, ntp, npp),
            gp_r.reshape(-1, ntp, npp),
            gp_i.reshape(-1, ntp, npp),
            lc_r.reshape(nc_cnt, nmodes_c),
            lc_i.reshape(nc_cnt, nmodes_c),
        )
        return 0

    def eval_list3_high_3d_c(
        self,
        n_tgt_leaves: int,
        tgt_leaf_ids: np.ndarray,
        l3_ptr: np.ndarray,
        l3_src_box_ids: np.ndarray,
        l3_src_loc_ids: np.ndarray,
        src_start: np.ndarray,
        src_end: np.ndarray,
        tgt_start: np.ndarray,
        tgt_end: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        cz: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        has_chg: int,
        cr_s: np.ndarray,
        ci_s: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        kr: float,
        ki: float,
        l_eff: int,
        n_dir: int,
        dir_x: np.ndarray,
        dir_y: np.ndarray,
        dir_z: np.ndarray,
        weights: np.ndarray,
        pg: int,
        num_threads: int,
        f_r: np.ndarray,
        f_i: np.ndarray,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        gx_r: np.ndarray,
        gx_i: np.ndarray,
        gy_r: np.ndarray,
        gy_i: np.ndarray,
        gz_r: np.ndarray,
        gz_i: np.ndarray,
    ) -> int:
        """Evaluate high-frequency List-3 M2P via Loopty StageBundle."""
        del num_threads
        ntl = int(n_tgt_leaves)
        nd = int(n_dir)
        if ntl <= 0 or l3_src_box_ids.size == 0 or nd <= 0:
            return 0
        le = int(l_eff)
        gxr, gxi, gyr, gyi, gzr, gzi = _distinct_grad_buffers(
            int(pg), gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        self._bundle["eval_list3_high_3d_lir"](
            tgt_leaf_ids[:ntl],
            l3_ptr[: ntl + 1],
            l3_src_box_ids,
            l3_src_loc_ids,
            src_start,
            src_end,
            tgt_start,
            tgt_end,
            cx,
            cy,
            cz,
            sx,
            sy,
            sz,
            tx,
            ty,
            tz,
            int(has_chg),
            cr_s,
            ci_s,
            int(has_dip),
            pxr,
            pxi,
            pyr,
            pyi,
            pzr,
            pzi,
            float(kr),
            float(ki),
            le,
            le + 1,
            dir_x[:nd],
            dir_y[:nd],
            dir_z[:nd],
            weights[:nd],
            int(pg),
            f_r.reshape(-1, nd),
            f_i.reshape(-1, nd),
            pot_r,
            pot_i,
            gxr,
            gxi,
            gyr,
            gyi,
            gzr,
            gzi,
        )
        return 0

    def eval_list4_high_3d_c(
        self,
        n_tgt_boxes: int,
        tgt_box_ids: np.ndarray,
        tgt_loc_ids: np.ndarray,
        l4_ptr: np.ndarray,
        l4_src_box_ids: np.ndarray,
        src_start: np.ndarray,
        src_end: np.ndarray,
        tgt_start: np.ndarray,
        tgt_end: np.ndarray,
        cx: np.ndarray,
        cy: np.ndarray,
        cz: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        has_chg: int,
        cr_s: np.ndarray,
        ci_s: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        kr: float,
        ki: float,
        l_eff: int,
        n_dir: int,
        dir_x: np.ndarray,
        dir_y: np.ndarray,
        dir_z: np.ndarray,
        pg: int,
        num_threads: int,
        g_r: np.ndarray,
        g_i: np.ndarray,
        pot_r: np.ndarray,
        pot_i: np.ndarray,
        gx_r: np.ndarray,
        gx_i: np.ndarray,
        gy_r: np.ndarray,
        gy_i: np.ndarray,
        gz_r: np.ndarray,
        gz_i: np.ndarray,
    ) -> int:
        """Evaluate high-frequency List-4 P2L via Loopty StageBundle."""
        del num_threads
        ntb = int(n_tgt_boxes)
        nd = int(n_dir)
        if ntb <= 0 or l4_src_box_ids.size == 0 or nd <= 0:
            return 0
        le = int(l_eff)
        gxr, gxi, gyr, gyi, gzr, gzi = _distinct_grad_buffers(
            int(pg), gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        self._bundle["eval_list4_high_3d_lir"](
            tgt_box_ids[:ntb],
            tgt_loc_ids[:ntb],
            l4_ptr[: ntb + 1],
            l4_src_box_ids,
            src_start,
            src_end,
            tgt_start,
            tgt_end,
            cx,
            cy,
            cz,
            sx,
            sy,
            sz,
            tx,
            ty,
            tz,
            int(has_chg),
            cr_s,
            ci_s,
            int(has_dip),
            pxr,
            pxi,
            pyr,
            pyi,
            pzr,
            pzi,
            float(kr),
            float(ki),
            le,
            le + 1,
            dir_x[:nd],
            dir_y[:nd],
            dir_z[:nd],
            int(pg),
            g_r.reshape(-1, nd),
            g_i.reshape(-1, nd),
            pot_r,
            pot_i,
            gxr,
            gxi,
            gyr,
            gyi,
            gzr,
            gzi,
        )
        return 0


def load_wideband_3d_aot_helpers() -> Any | None:
    """Compile (once, disk-cached) and load the 3D wideband helper facade."""
    if _EXT_LIB_STATE_3D["initialized"]:
        return _EXT_LIB_STATE_3D["handle"]
    with _EXT_LIB_LOCK_3D:
        if _EXT_LIB_STATE_3D["initialized"]:
            return _EXT_LIB_STATE_3D["handle"]
        ext_lib = _load_minimal_external_c_lib()
        stage_bundle = (
            _compile_wideband_3d_stage_bundle() if ext_lib is not None else None
        )
        handle = (
            _Wideband3DAOTFacade(ext_lib, stage_bundle)
            if (ext_lib is not None and stage_bundle is not None)
            else None
        )
        _EXT_LIB_STATE_3D["handle"] = handle
        _EXT_LIB_STATE_3D["initialized"] = True
        return _EXT_LIB_STATE_3D["handle"]


def wideband_3d_aot_helpers_available() -> bool:
    """Return ``True`` when the verified 3D helper library and bundle load."""
    return load_wideband_3d_aot_helpers() is not None
