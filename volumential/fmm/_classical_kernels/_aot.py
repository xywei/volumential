# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Special-function external C99 AOT module assembly and cached loader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from volumential.fmm._classical_kernels._builders import (
    build_classical_aot_kernels,
    classical_schedule,
)
from volumential.fmm._classical_kernels._ext_c_2d import _EXT_C_2D
from volumential.fmm._classical_kernels._ext_c_3d_helm import _EXT_C_3D_HELM
from volumential.fmm._classical_kernels._ext_c_3d_real import _EXT_C_3D_REAL
from volumential.fmm._classical_kernels._ext_c_special_fn import _EXT_C_SPECIAL_FN


_CLASSICAL_EXT_C_HEADER: str = r"""
/* Special-function & complex-Miller-recurrence helpers bundled via
 * loopty.backends.aot.AOTExternalCModule ("external-c-unverified").
 * Freestanding ISO C99 + optional OpenMP; compatible with both native and wasm.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
"""

_CLASSICAL_EXT_C_BODY: str = (
    _EXT_C_SPECIAL_FN + _EXT_C_2D + _EXT_C_3D_REAL + _EXT_C_3D_HELM
)


def _load_classical_ext_c_source() -> str:
    """Return full freestanding C99 source for the special-function AOT module."""
    return _CLASSICAL_EXT_C_HEADER + _CLASSICAL_EXT_C_BODY


def build_classical_external_modules(target: str = "c") -> tuple[Any, ...]:
    """Return ``AOTExternalCModule`` tuple for special-function helpers."""
    if target == "wasm":
        return ()
    from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule

    funcs = tuple(AOTExternalCFunc(**spec) for spec in _CLASSICAL_EXT_FUNC_SPECS)
    mod = AOTExternalCModule(
        name="classical_special_fn_ext",
        c_source=_load_classical_ext_c_source(),
        functions=funcs,
        includes=("<math.h>", "<stdint.h>", "<stdlib.h>", "<string.h>"),
        extra_cflags=("-ffast-math",),
        link_libs=("m",),
        description=(
            "Special-function Bessel/Hankel/complex-Miller-recurrence & "
            "adaptive 3D spherical-harmonic CSR far-field helpers for "
            "classical_kernels_native."
        ),
    )
    return (mod,)


def classical_aot_source_digest() -> str:
    """Return a deterministic SHA-256 tag for the classical AOT library cache."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for path in sorted(pkg_dir.glob("*.py")):
        h.update(path.name.encode("utf-8"))
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def load_classical_aot_library(
    cache_dir: Path,
    *,
    auto_build: bool = True,
    verify_sha256: bool = True,
) -> Any:
    """Load (building on demand via ``loopty.aot``) the classical AOT ``.so``."""
    from loopty.backends.aot import build_library

    from volumential._native.builder import atomic_build_and_load_aot_library

    digest = classical_aot_source_digest()
    out_dir = Path(cache_dir) / f"aot_v2_{digest}"
    lib_name = "volumential_classical"

    def _build_into(stage_dir: Path) -> Any:
        ext_mods = build_classical_external_modules("c")
        f64_specs = build_classical_aot_kernels("c", dtypes=(("f64", "<f8"),))
        try:
            return build_library(
                f64_specs,
                stage_dir,
                name=lib_name,
                target="c",
                openmp=True,
                opt_level=3,
                march_native=True,
                verify_readback=True,
                build_shared=True,
                build_static=False,
                external_modules=ext_mods,
                extra_flags=("-ffast-math",),
            )
        finally:
            classical_schedule.cache_clear()

    return atomic_build_and_load_aot_library(
        out_dir,
        lib_name,
        _build_into,
        auto_build=auto_build,
        verify_sha256=verify_sha256,
    )


_CLASSICAL_EXT_FUNC_SPECS: tuple[dict[str, Any], ...] = (
    {'name': 'classical_ext_list1_2d_yukawa', 'arg_names': ('kernel_id', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'n_leaves', 'n_src', 'n_tgt', 'leaf_boxes', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l1_offs', 'l1_boxes', 'sx', 'sy', 'tx', 'ty', 'q', 'dip', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_direct_2d_yukawa', 'arg_names': ('kernel_id', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'n_src', 'n_tgt', 'sx', 'sy', 'tx', 'ty', 'q', 'dip', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'int32', 'int32', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_list1_2d_helm', 'arg_names': ('nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'sc_r', 'sc_i', 'n_leaves', 'n_src', 'n_tgt', 'leaf_boxes', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l1_offs', 'l1_boxes', 'sx', 'sy', 'tx', 'ty', 'qr', 'qi', 'dr', 'di', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_direct_2d_helm', 'arg_names': ('nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'sc_r', 'sc_i', 'n_src', 'n_tgt', 'sx', 'sy', 'tx', 'ty', 'qr', 'qi', 'dr', 'di', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_bessel2d_far_eval', 'arg_names': ('is_helm', 'p', 'nd', 'has_chg', 'has_dip', 'pg', 'kr_val', 'ki_val', 'scale_re', 'scale_im', 'root_extent', 'n_boxes', 'n_leaves', 'max_depth', 'n_src', 'n_tgt', 'list3_p2p_thresh', 'list4_p2p_thresh', 'level', 'children', 'is_leaf', 'coords_int', 'centers', 'level_box_starts', 'leaf_boxes', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l2_offs', 'l2_boxes', 'l3_offs', 'l3_boxes', 'l4_offs', 'l4_boxes', 'sx', 'sy', 'tx', 'ty', 'qr', 'qi', 'dip_r', 'dip_i', 'pot_r', 'pot_i', 'grad_r', 'grad_i', 'hess_r', 'hess_i', 'timings_out'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': 'int32'},
    {'name': 'classical_ext_fmm3d_p2m_real', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'kappa', 'root_extent', 'n_leaves', 'n_src', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'sx', 'sy', 'sz', 'q', 'dip', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'mp'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_list3_m2p_real', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'root_extent', 'n_leaves', 'n_src', 'n_tgt', 'list3_p2p_thresh', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l3_offs', 'l3_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'q', 'dip', 'mp', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_list4_p2l_real', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kappa', 'scale', 'root_extent', 'n_boxes', 'n_src', 'n_tgt', 'list4_p2p_thresh', 'level', 'is_leaf', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l4_offs', 'l4_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'q', 'dip', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'loc', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_l2p_real', 'arg_names': ('p', 'nd', 'pg', 'kappa', 'scale', 'root_extent', 'n_leaves', 'n_tgt', 'leaf_boxes', 'level', 'centers', 'tgt_start', 'tgt_end', 'tx', 'ty', 'tz', 'loc', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pot', 'grad', 'hess'), 'arg_dtypes': ('int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_p2m', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'kr', 'ki', 'root_extent', 'n_leaves', 'n_src', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'sx', 'sy', 'sz', 'qr', 'qi', 'dr', 'di', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'mp_re', 'mp_im'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_m2l_axis_pair', 'arg_names': ('ax', 'p', 'nd', 'inv_h', 'n_ch', 'n_ch_even', 'n_ch_odd', 'n_lam', 'k_rad_even', 'k_rad_odd', 'n_exp', 'n_act_s', 'n_act_t', 'act_s', 'act_t', 'pos_starts', 'pos_src_idx', 'pos_cid', 'neg_starts', 'neg_src_idx', 'neg_cid', 'w_fwd', 'w_bwd', 'deg_meta', 'rad_even_re', 'rad_even_im', 'rad_even_col', 'rad_odd_re', 'rad_odd_im', 'rad_odd_col', 'rad_e2l_re', 'rad_e2l_im', 'sh_to_ch', 'sh_z_par', 'ring_starts', 'az_even', 'az_odd', 'az_w_re', 'az_w_im', 'sp_pos_re', 'sp_pos_im', 'sp_neg_re', 'sp_neg_im', 'sn_pos_re', 'sn_pos_im', 'sn_neg_re', 'sn_neg_im', 'mp_re', 'mp_im', 'loc_re', 'loc_im'), 'arg_dtypes': ('int32', 'int32', 'int32', 'float64', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const int32*', 'const float64*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'float64*', 'float64*'), 'restype': 'int32'},
    {'name': 'classical_ext_fmm3d_helm_list3_m2p', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'scale', 'root_extent', 'n_leaves', 'n_src', 'n_tgt', 'list3_p2p_thresh', 'leaf_boxes', 'level', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l3_offs', 'l3_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'qr', 'qi', 'dr', 'di', 'mp_re', 'mp_im', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_list4_p2l', 'arg_names': ('p', 'nd', 'has_chg', 'has_dip', 'pg', 'kr', 'ki', 'scale', 'root_extent', 'n_boxes', 'n_src', 'n_tgt', 'list4_p2p_thresh', 'level', 'is_leaf', 'centers', 'src_start', 'src_end', 'tgt_start', 'tgt_end', 'l4_offs', 'l4_boxes', 'sx', 'sy', 'sz', 'tx', 'ty', 'tz', 'qr', 'qi', 'dr', 'di', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'loc_re', 'loc_im', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
    {'name': 'classical_ext_fmm3d_helm_l2p', 'arg_names': ('p', 'nd', 'pg', 'kr', 'ki', 'scale', 'root_extent', 'n_leaves', 'n_tgt', 'leaf_boxes', 'level', 'centers', 'tgt_start', 'tgt_end', 'tx', 'ty', 'tz', 'loc_re', 'loc_im', 'a_nm', 'b_nm', 'sec_c', 'sub_c', 'dx_o', 'dx_c', 'dx_v', 'dy_o', 'dy_c', 'dy_v', 'dz_o', 'dz_c', 'dz_v', 'pr', 'pi', 'gr', 'gi', 'hr', 'hi'), 'arg_dtypes': ('int32', 'int32', 'int32', 'float64', 'float64', 'float64', 'float64', 'int32', 'int32', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'const int32*', 'const int32*', 'const float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*', 'float64*'), 'restype': None},
)
