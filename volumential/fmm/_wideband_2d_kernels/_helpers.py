# SPDX-License-Identifier: MIT
"""Compiled StageBundle + verified AOT external-C facade for 2D wideband FMM.

Compiles all 8 migrated Loopty ``@kernel(non_polyhedral=True)`` evaluation,
special-function, and Rokhlin-table kernels in **one** disk-cached
:class:`~loopty.StageBundle` (single ``cc`` invocation), pairs it with the
minimal 9-function :class:`~loopty.backends.aot.AOTExternalCModule` library
(quadtree/4-lists + mixed-radix Stockham FFT), and exposes a unified facade
preserving the exact positional calling conventions used by
:mod:`volumential.fmm.wideband_helmholtz_2d`.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle
from loopty.runtime import set_num_threads

from ._eval_kernels import (
    build_rokhlin_tables_7_hat_2d_kernel,
    eval_direct_2d_kernel,
    eval_l2p_level_2d_kernel,
    eval_list3_m2p_grouped_2d_kernel,
    eval_list4_p2l_grouped_2d_kernel,
    eval_p2m_level_2d_kernel,
    eval_p2p_list1_2d_kernel,
)
from ._external_c import (
    _WIDEBAND_2D_EXT_C_SOURCE,
    _wideband_2d_ext_func_specs,
)
from ._special_math import (
    ROKHLIN_BASE_DX,
    ROKHLIN_BASE_DY,
    WATSON_U2,
    WATSON_WE,
    hankel01_batch_2d_kernel,
)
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

_EXT_LIB_LOCK = threading.Lock()
_EXT_LIB_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_EXT_EXTRA_CFLAGS_2D: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)


def _apply_num_threads(num_threads: int) -> None:
    """Configure Loopty's OpenMP runtime thread count when ``num_threads > 0``."""
    nt = int(num_threads)
    if nt > 0:
        set_num_threads(nt)


def _distinct_grad_buffers(
    pg: int,
    gx_r: np.ndarray,
    gx_i: np.ndarray,
    gy_r: np.ndarray,
    gy_i: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return caller gradient buffers when ``pg == 2`` or distinct dummies."""
    if int(pg) == 2:
        return gx_r, gx_i, gy_r, gy_i
    return (
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
        np.empty(1, dtype=np.float64),
    )


def _build_stage_bundle_schedules() -> dict[str, Schedule]:
    """Build checked :class:`~loopty.Schedule` entries for all 8 migrated kernels."""
    return {
        "hankel01_batch": (
            Schedule(hankel01_batch_2d_kernel).parallelize_disjoint("i")
        ),
        "eval_p2p_list1": (
            Schedule(eval_p2p_list1_2d_kernel)
            .parallelize_disjoint(
                "li",
                waive_reason=(
                    "List-1 leaves own disjoint [tgt_start, tgt_end) slices"
                ),
            )
            .schedule_dynamic("li", policy="dynamic", chunk=4)
        ),
        "eval_direct": Schedule(eval_direct_2d_kernel).parallelize_disjoint("i"),
        "eval_p2m_level": (
            Schedule(eval_p2m_level_2d_kernel)
            .parallelize_disjoint(
                "li",
                waive_reason="leaf_local_idx maps each leaf to a distinct level box",
            )
            .schedule_dynamic("li", policy="dynamic", chunk=4)
        ),
        "eval_l2p_level": (
            Schedule(eval_l2p_level_2d_kernel)
            .parallelize_disjoint(
                "li",
                waive_reason="Leaf boxes own disjoint [tgt_start, tgt_end) slices",
            )
            .schedule_dynamic("li", policy="dynamic", chunk=4)
        ),
        "eval_list3_m2p": (
            Schedule(eval_list3_m2p_grouped_2d_kernel)
            .parallelize_disjoint(
                "gi",
                waive_reason="List-3 target groups own disjoint target leaf slices",
            )
            .schedule_dynamic("gi", policy="dynamic", chunk=4)
        ),
        "eval_list4_p2l": (
            Schedule(eval_list4_p2l_grouped_2d_kernel)
            .parallelize_disjoint(
                "gi",
                waive_reason="List-4 groups target distinct grp_tgt_loc level boxes",
            )
            .schedule_dynamic("gi", policy="dynamic", chunk=4)
        ),
        "build_rokhlin_hat7": (
            Schedule(build_rokhlin_tables_7_hat_2d_kernel)
            .parallelize_disjoint("o")
            .schedule_dynamic("o", policy="dynamic", chunk=1)
        ),
    }


def _compile_wideband_2d_stage_bundle() -> Any | None:
    """Compile all 8 migrated Loopty kernels in one disk-cached ``StageBundle``."""
    stages = _build_stage_bundle_schedules()
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            bundle = StageBundle(
                stages,
                name="volumential_wh2d_stage_bundle",
                openmp=omp,
                opt_level=3,
                native=native,
                extra_flags=_EXT_EXTRA_CFLAGS_2D,
                cache=True,
            )
            return bundle.compile()
        except Exception:
            continue
    return None


def _load_external_c_library() -> Any | None:
    """Compile (SHA-256 cached) and load the 9-function external C library."""
    key_bytes = (
        _WIDEBAND_2D_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS_2D)
    ).encode("utf-8")
    digest = hashlib.sha256(key_bytes).hexdigest()[:16]
    lib_name = f"volumential_wh2d_ext_{digest}"
    out_dir = default_aot_output_dir(f"wh2d_ext_{digest}", target="native")
    so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
    manifest_path = out_dir / "manifest.json"
    handle: Any | None = None
    if so_path.is_file() and manifest_path.is_file():
        try:
            handle = load_verified_aot_library(
                so_path, manifest_path=manifest_path, verify_sha256=True
            )
        except Exception:
            handle = None
    if handle is None:
        for omp, march in ((True, True), (False, True), (False, False)):
            try:
                art = build_external_c_aot_library(
                    lib_name,
                    _WIDEBAND_2D_EXT_C_SOURCE,
                    _wideband_2d_ext_func_specs(),
                    output_dir=out_dir,
                    target="native",
                    extra_cflags=_EXT_EXTRA_CFLAGS_2D,
                    link_libs=("m",),
                    openmp=omp,
                    opt_level=3,
                    march_native=march,
                    description=(
                        "2D wideband Helmholtz FMM irreducible algorithmic helpers "
                        "(quadtree/4-lists, mixed-radix 2/3/4/5 Stockham FFT)"
                    ),
                )
                handle = load_verified_aot_library(
                    Path(art.shared_lib_path),
                    manifest_path=Path(art.manifest_path),
                    verify_sha256=True,
                )
                break
            except Exception:
                continue
    return handle


class Wideband2DAOTHelpers:
    """Facade combining the 8-kernel Loopty ``StageBundle`` and external C lib."""

    def __init__(self, ext_lib: Any, stage_bundle: Any) -> None:
        """Bind verified external-C ``AOTLibrary`` and compiled ``StageBundle``."""
        self._ext_lib = ext_lib
        self._bundle = stage_bundle

    @property
    def manifest(self) -> Any:
        """Return the SHA-256 verified :class:`~loopty.aot.AOTBuildManifest`."""
        return self._ext_lib.manifest

    @property
    def stage_bundle(self) -> Any:
        """Return the compiled Loopty :class:`~loopty.CompiledStageBundle`."""
        return self._bundle

    def __getattr__(self, name: str) -> Any:
        """Delegate the 9 irreducible external C symbols to ``AOTLibrary``."""
        return getattr(self._ext_lib, name)

    def test_hankel01_batch_c(
        self,
        n: int,
        zr: np.ndarray,
        zi: np.ndarray,
        h0r: np.ndarray,
        h0i: np.ndarray,
        h1r: np.ndarray,
        h1i: np.ndarray,
    ) -> None:
        """Evaluate ``H_0^(1)(z)`` and ``H_1^(1)(z)`` via checked Loopty kernel."""
        n_int = int(n)
        if n_int <= 0:
            return
        self._bundle["hankel01_batch"](
            zr=zr[:n_int],
            zi=zi[:n_int],
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            h0r=h0r[:n_int],
            h0i=h0i[:n_int],
            h1r=h1r[:n_int],
            h1i=h1i[:n_int],
        )

    def eval_p2p_list1_2d_c(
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
        tx: np.ndarray,
        ty: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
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
    ) -> None:
        """Run near-field List-1 P2P accumulation via the checked Loopty kernel."""
        if int(n_tgt_leaves) <= 0 or l1_src_boxes.size == 0:
            return
        _apply_num_threads(num_threads)
        gxr, gxi, gyr, gyi = _distinct_grad_buffers(pg, gx_r, gx_i, gy_r, gy_i)
        self._bundle["eval_p2p_list1"](
            tgt_leaf_ids=tgt_leaf_ids,
            l1_ptr=l1_ptr,
            l1_src_boxes=l1_src_boxes,
            src_start=src_start,
            src_end=src_end,
            tgt_start=tgt_start,
            tgt_end=tgt_end,
            sx=sx,
            sy=sy,
            tx=tx,
            ty=ty,
            has_chg=int(has_chg),
            cr=cr,
            ci=ci,
            has_dip=int(has_dip),
            pxr=pxr,
            pxi=pxi,
            pyr=pyr,
            pyi=pyi,
            kr=float(kr),
            ki=float(ki),
            same_src_tgt=int(same_src_tgt),
            pg=int(pg),
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            pot_r=pot_r,
            pot_i=pot_i,
            gx_r=gxr,
            gx_i=gxi,
            gy_r=gyr,
            gy_i=gyi,
        )

    def eval_direct_2d_c(
        self,
        n_src: int,
        sx: np.ndarray,
        sy: np.ndarray,
        n_eval: int,
        tx: np.ndarray,
        ty: np.ndarray,
        has_self_skip: int,
        self_skip_idx: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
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
    ) -> None:
        """Run direct 2D Helmholtz summation via the checked Loopty kernel."""
        if int(n_src) <= 0 or int(n_eval) <= 0:
            return
        _apply_num_threads(num_threads)
        gxr, gxi, gyr, gyi = _distinct_grad_buffers(pg, gx_r, gx_i, gy_r, gy_i)
        self._bundle["eval_direct"](
            sx=sx,
            sy=sy,
            tx=tx,
            ty=ty,
            has_self_skip=int(has_self_skip),
            self_skip_idx=self_skip_idx,
            has_chg=int(has_chg),
            cr=cr,
            ci=ci,
            has_dip=int(has_dip),
            pxr=pxr,
            pxi=pxi,
            pyr=pyr,
            pyi=pyi,
            kr=float(kr),
            ki=float(ki),
            pg=int(pg),
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            pot_r=pot_r,
            pot_i=pot_i,
            gx_r=gxr,
            gx_i=gxi,
            gy_r=gyr,
            gy_i=gyi,
        )

    def eval_p2m_level_2d_c(
        self,
        n_leaves: int,
        leaf_local_idx: np.ndarray,
        src_start: np.ndarray,
        src_end: np.ndarray,
        box_cx: np.ndarray,
        box_cy: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        kr: float,
        ki: float,
        rscale: float,
        p: int,
        num_threads: int,
        m_r: np.ndarray,
        m_i: np.ndarray,
    ) -> int:
        """Run level P2M via the checked Loopty kernel and return status ``0``."""
        if int(n_leaves) <= 0:
            return 0
        _apply_num_threads(num_threads)
        nterms = 2 * int(p) + 1
        m_r_2d = m_r if m_r.ndim == 2 else m_r.reshape(-1, nterms)
        m_i_2d = m_i if m_i.ndim == 2 else m_i.reshape(-1, nterms)
        self._bundle["eval_p2m_level"](
            leaf_local_idx=leaf_local_idx,
            src_start=src_start,
            src_end=src_end,
            box_cx=box_cx,
            box_cy=box_cy,
            sx=sx,
            sy=sy,
            has_chg=int(has_chg),
            cr=cr,
            ci=ci,
            has_dip=int(has_dip),
            pxr=pxr,
            pxi=pxi,
            pyr=pyr,
            pyi=pyi,
            kr=float(kr),
            ki=float(ki),
            rscale=float(rscale),
            p=int(p),
            m_r=m_r_2d,
            m_i=m_i_2d,
        )
        return 0

    def eval_l2p_level_2d_c(
        self,
        n_leaves: int,
        leaf_local_idx: np.ndarray,
        tgt_start: np.ndarray,
        tgt_end: np.ndarray,
        box_cx: np.ndarray,
        box_cy: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        kr: float,
        ki: float,
        rscale: float,
        p: int,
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
    ) -> int:
        """Run level L2P via the checked Loopty kernel and return status ``0``."""
        if int(n_leaves) <= 0:
            return 0
        _apply_num_threads(num_threads)
        nterms = 2 * int(p) + 1
        l_r_2d = l_r if l_r.ndim == 2 else l_r.reshape(-1, nterms)
        l_i_2d = l_i if l_i.ndim == 2 else l_i.reshape(-1, nterms)
        gxr, gxi, gyr, gyi = _distinct_grad_buffers(pg, gx_r, gx_i, gy_r, gy_i)
        self._bundle["eval_l2p_level"](
            leaf_local_idx=leaf_local_idx,
            tgt_start=tgt_start,
            tgt_end=tgt_end,
            box_cx=box_cx,
            box_cy=box_cy,
            tx=tx,
            ty=ty,
            kr=float(kr),
            ki=float(ki),
            rscale=float(rscale),
            p=int(p),
            pg=int(pg),
            l_r=l_r_2d,
            l_i=l_i_2d,
            pot_r=pot_r,
            pot_i=pot_i,
            gx_r=gxr,
            gx_i=gxi,
            gy_r=gyr,
            gy_i=gyi,
        )
        return 0

    def eval_list3_m2p_grouped_2d_c(
        self,
        n_groups: int,
        grp_tgt_start: np.ndarray,
        grp_tgt_end: np.ndarray,
        grp_ptr: np.ndarray,
        pair_src_loc: np.ndarray,
        src_cx: np.ndarray,
        src_cy: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        kr: float,
        ki: float,
        rscale: float,
        p: int,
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
    ) -> int:
        """Run grouped List-3 M2P via the checked Loopty kernel and return ``0``."""
        if int(n_groups) <= 0 or pair_src_loc.size == 0:
            return 0
        _apply_num_threads(num_threads)
        nterms = 2 * int(p) + 1
        m_r_2d = m_r if m_r.ndim == 2 else m_r.reshape(-1, nterms)
        m_i_2d = m_i if m_i.ndim == 2 else m_i.reshape(-1, nterms)
        gxr, gxi, gyr, gyi = _distinct_grad_buffers(pg, gx_r, gx_i, gy_r, gy_i)
        self._bundle["eval_list3_m2p"](
            grp_tgt_start=grp_tgt_start,
            grp_tgt_end=grp_tgt_end,
            grp_ptr=grp_ptr,
            pair_src_loc=pair_src_loc,
            src_cx=src_cx,
            src_cy=src_cy,
            tx=tx,
            ty=ty,
            kr=float(kr),
            ki=float(ki),
            rscale=float(rscale),
            p=int(p),
            pg=int(pg),
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            m_r=m_r_2d,
            m_i=m_i_2d,
            pot_r=pot_r,
            pot_i=pot_i,
            gx_r=gxr,
            gx_i=gxi,
            gy_r=gyr,
            gy_i=gyi,
        )
        return 0

    def eval_list4_p2l_grouped_2d_c(
        self,
        n_groups: int,
        grp_tgt_loc: np.ndarray,
        grp_ptr: np.ndarray,
        pair_src_start: np.ndarray,
        pair_src_end: np.ndarray,
        tgt_cx: np.ndarray,
        tgt_cy: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        has_chg: int,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: int,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        kr: float,
        ki: float,
        rscale: float,
        p: int,
        num_threads: int,
        l_r: np.ndarray,
        l_i: np.ndarray,
    ) -> int:
        """Run grouped List-4 P2L via the checked Loopty kernel and return ``0``."""
        if int(n_groups) <= 0 or pair_src_start.size == 0:
            return 0
        _apply_num_threads(num_threads)
        nterms = 2 * int(p) + 1
        l_r_2d = l_r if l_r.ndim == 2 else l_r.reshape(-1, nterms)
        l_i_2d = l_i if l_i.ndim == 2 else l_i.reshape(-1, nterms)
        self._bundle["eval_list4_p2l"](
            grp_tgt_loc=grp_tgt_loc,
            grp_ptr=grp_ptr,
            pair_src_start=pair_src_start,
            pair_src_end=pair_src_end,
            tgt_cx=tgt_cx,
            tgt_cy=tgt_cy,
            sx=sx,
            sy=sy,
            has_chg=int(has_chg),
            cr=cr,
            ci=ci,
            has_dip=int(has_dip),
            pxr=pxr,
            pxi=pxi,
            pyr=pyr,
            pyi=pyi,
            kr=float(kr),
            ki=float(ki),
            rscale=float(rscale),
            p=int(p),
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            l_r=l_r_2d,
            l_i=l_i_2d,
        )
        return 0

    def build_rokhlin_tables_7_c(
        self,
        l_ord: int,
        p_sig: int,
        h: float,
        kr: float,
        ki: float,
        active_orbit: np.ndarray,
        num_threads: int,
        t7_r: np.ndarray,
        t7_i: np.ndarray,
    ) -> int:
        """Build the 7 canonical ``D4`` Rokhlin tables via Loopty + Stockham FFT."""
        p_int = int(p_sig)
        if p_int <= 0:
            return 0
        act = np.ascontiguousarray(active_orbit, dtype=np.int32)
        active_idx = np.flatnonzero(act)
        if active_idx.size == 0:
            return 0
        _apply_num_threads(num_threads)
        that_r = np.empty((7, p_int), dtype=np.float64)
        that_i = np.empty((7, p_int), dtype=np.float64)
        self._bundle["build_rokhlin_hat7"](
            l_ord=int(l_ord),
            h=float(h),
            kr=float(kr),
            ki=float(ki),
            active_orbit=act,
            base_dx=ROKHLIN_BASE_DX,
            base_dy=ROKHLIN_BASE_DY,
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            that_r=that_r,
            that_i=that_i,
        )
        t7_r_2d = t7_r if t7_r.ndim == 2 else t7_r.reshape(7, p_int)
        t7_i_2d = t7_i if t7_i.ndim == 2 else t7_i.reshape(7, p_int)
        if active_idx.size == 7:
            return int(
                self._ext_lib.fft_235_batch_2d_c(
                    7, p_int, that_r, that_i, t7_r_2d, t7_i_2d, 1, int(num_threads)
                )
            )
        in_r = np.ascontiguousarray(that_r[active_idx], dtype=np.float64)
        in_i = np.ascontiguousarray(that_i[active_idx], dtype=np.float64)
        out_r = np.empty_like(in_r)
        out_i = np.empty_like(in_i)
        rc = int(
            self._ext_lib.fft_235_batch_2d_c(
                int(active_idx.size),
                p_int,
                in_r,
                in_i,
                out_r,
                out_i,
                1,
                int(num_threads),
            )
        )
        if rc != 0:
            return rc
        t7_r_2d[active_idx] = out_r
        t7_i_2d[active_idx] = out_i
        return 0


def load_wideband_2d_aot_helpers() -> Wideband2DAOTHelpers | None:
    """Compile (once, disk-cached) and load the 2D Loopty + AOT helper facade."""
    if _EXT_LIB_STATE["initialized"]:
        return _EXT_LIB_STATE["handle"]
    with _EXT_LIB_LOCK:
        if _EXT_LIB_STATE["initialized"]:
            return _EXT_LIB_STATE["handle"]
        ext_lib = _load_external_c_library()
        stage_bundle = (
            _compile_wideband_2d_stage_bundle() if ext_lib is not None else None
        )
        handle: Wideband2DAOTHelpers | None = (
            Wideband2DAOTHelpers(ext_lib, stage_bundle)
            if (ext_lib is not None and stage_bundle is not None)
            else None
        )
        _EXT_LIB_STATE["handle"] = handle
        _EXT_LIB_STATE["initialized"] = True
        return _EXT_LIB_STATE["handle"]


def wideband_2d_aot_helpers_available() -> bool:
    """Return ``True`` when the SHA-256 verified 2D AOT helper facade loads."""
    return load_wideband_2d_aot_helpers() is not None
