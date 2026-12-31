# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler for batched ``TaylorM2L``."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle
from loopty.backends.c_cache import clear_c_cache_memory

from volumential._runtime.native_c_backend import (
    _with_volumential_cache_dir,
    find_c_compiler,
)
from volumential.fmm._exp_m2l_native_c._bundle import _BundledCKernel, _with_c_opts
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l._batch_native_c import (
    _kernels_far as _kf,
    _kernels_pde as _kp,
)
from volumential.fmm.taylor_m2l._native_c import _kernels as _nk


_TILED_K_VALUES = (4, 8, 16)


def _is_tiled_k(n_rhs: int) -> bool:
    """Return ``True`` when *n_rhs* selects a compile-time AVX-512 ``tile_k``."""
    return int(n_rhs) in _TILED_K_VALUES


def _tile_k_for(n_rhs: int) -> int | None:
    """Return compile-time tile width if *n_rhs* is tiled, else ``None``."""
    return int(n_rhs) if _is_tiled_k(n_rhs) else None


def _list1_tile_ph(dt: np.dtype[Any], tile_k: int) -> tuple[int, int]:
    """Select ``(tile_p, tile_h)`` fitting ``tile_p * tile_h * n_vec`` in ZMMs."""
    f64 = np.dtype(dt) == np.dtype(np.float64)
    if f64 and tile_k == 16:
        return (2, 4)
    return (4, 4) if (f64 and tile_k == 8) or (not f64 and tile_k == 16) else (4, 8)


def _dt_tag(dt: np.dtype[Any]) -> str:
    """Return short dtype tag for bundle names."""
    return "f32" if np.dtype(dt) == np.dtype(np.float32) else "f64"


def _dt_tk(dt_str: str, tile_k: int | None) -> tuple[np.dtype[Any], int | None, str]:
    """Normalize ``(dt, tile_k, name_suffix)`` for bundle cache keys."""
    dt = np.dtype(dt_str)
    tk = int(tile_k) if tile_k is not None else None
    return dt, tk, f"{_dt_tag(dt)}_{f'k{tk}' if tk is not None else 'kd'}"


def _spec_dtypes(
    kern: Any, val_dt: np.dtype[Any] | None, out_dt: np.dtype[Any] | None = None,
    **kw: Any,
) -> Any:
    """Specialize *kern* dtype parameters across canonical/CPU/batch conventions."""
    if val_dt is not None:
        odt = val_dt if out_dt is None else out_dt
        dp = getattr(kern, "unbound_type_params", ())
        dnames = {getattr(p, "name", str(p)) for p in dp}
        for nm in ("T_val", "T_mat", "T_val_c", "T_mat_c", "T_val_b", "T_mat_b"):
            if nm in dnames and nm not in kw:
                kw[nm] = val_dt
        for nm in ("T_out", "T_out_c", "T_out_b"):
            if nm in dnames and nm not in kw:
                kw[nm] = odt
    return kern.specialize(**kw) if kw else kern


_DIRECT: dict[str, tuple[Any, str, str | None]] = {
    "transpose": (_kf.taylor_batch_transpose_cpu_kernel, "i", "j"),
    "pack_lead_perm": (_kf.taylor_batch_pack_leading_perm_cpu_kernel, "i", "k"),
    "pack_trail_perm": (_kf.taylor_batch_pack_trailing_perm_cpu_kernel, "i", "k"),
    "unpack_lead_perm": (_kf.taylor_batch_unpack_leading_perm_cpu_kernel, "i", None),
    "gather_k_major": (_kf.taylor_batch_gather_to_k_major_cpu_kernel, "b", "q"),
    "extract_plain": (
        _kf.taylor_batch_extract_modes_to_k_minor_cpu_kernel, "b", "k"
    ),
    "extract_scaled": (
        _kf.taylor_batch_extract_modes_scaled_to_k_minor_cpu_kernel, "b", "k"
    ),
}

# Batched: (kernel, shared_str[, par_axis[, batch_axis[, peel_mode]]])
_BATCH: dict[str, tuple[Any, ...]] = {
    "gather_leaf": (_tk.taylor_gather_box_weights_kernel, "box_gidx"),
    "scatter_pot": (_tk.taylor_scatter_box_pot_kernel, "box_gidx"),
    "p2m": (_nk.taylor_p2m_contig_cpu_kernel, "box_gidx p2m_mat_t dst_idx"),
    "wh_fwd": (
        _tk.taylor_octant_wh_forward_kernel, "child_ids child_valid wh_signs",
        "p", "rhs",
    ),
    "m2m": (_tk.taylor_m2m_apply_wh_kernel, "t_m2m par_xor dst_parent", "p"),
    "l2l": (
        _tk.taylor_l2l_apply_wh_kernel, "src_parent t_l2l_val t_l2l_row", "p", "rhs"
    ),
    "wh_bwd": (
        _tk.taylor_octant_wh_backward_kernel,
        "wh_signs child_parent_idx child_oct child_dst", "i", "rhs",
    ),
    "l2p": (_nk.taylor_l2p_contig_cpu_kernel, "src_idx l2p_mat_t box_gidx"),
    "sparse": (_nk.taylor_sparse_apply_cpu_kernel, "w_val w_col", "b", "rhs"),
    "t2e_rad": (_kf._taylor_t2e_radial_cone_single, "lam2 t2e_lm t2e_lm_srho"),
    "t2e_az": (
        _kf._taylor_t2e_azimuthal_single,
        "ring_mode_idx even_ch_idx odd_ch_idx az_ev_t az_od_t",
    ),
    "e2e_precomp": (
        _nk.taylor_e2e_precomp_csr_cpu_kernel,
        "phi_re phi_im pair_sbox pair_cid", "t", "k", "mu",
    ),
    "e2e_fp16": (
        _nk.taylor_e2e_precomp_fp16_csr_cpu_kernel,
        "phi_re phi_im pair_sbox pair_cid", "t", "k", "mu",
    ),
    "monopole": (
        _tk.taylor_biharmonic_monopole_csr_kernel, "pair_sbox zero_mode", "t"
    ),
    "e2e_merge": (
        _nk.taylor_e2e_merge_cpu_kernel, "slab_children slab_valid sh_re sh_im", "sl"
    ),
    "e2e_split_z": (
        _tk.taylor_e2e_split_z_kernel,
        "tgt_slab0 tgt_slab1 tgt_has1 tgt_use_decay0 tgt_xy_id "
        "decay_one xy_re xy_im", "t",
    ),
    "e2e_split_y": (
        _tk.taylor_e2e_split_y_kernel, "tgt_slab tgt_x_id x_re x_im", "t"
    ),
    "e2t_az": (
        _kf._taylor_e2t_azimuthal_single,
        "ring_mode_idx even_m_idx odd_m_idx "
        "az_c_ev_t az_s_ev_t az_c_od_t az_s_od_t",
    ),
    "e2t_rad": (_kf._taylor_e2t_radial_cone_single, "e2t_w0 e2t_w1"),
    "dense": (_tk.taylor_dense_matvec_kernel, "mat_t"),
    "svd_m2l": (
        _nk.taylor_svd_m2l_csr_cpu_kernel,
        "c_quad_t u_sgn_lut v_sgn_lut cid_qid cid_fxy pair_sbox pair_cid", "t",
    ),
    "list34": (
        _tk.taylor_list34_csr_cpu_kernel,
        "case_mats_t pair_sbox pair_case pair_scale dst_idx", "t",
    ),
    "parity": (_kp._taylor_parity_matvec_single, "mat_vals col_idx src_idx dst_idx"),
    "parity_bscale": (
        _kp._taylor_parity_matvec_bscale_single,
        "mat_vals col_idx src_idx dst_idx box_scale",
    ),
    "butterfly": (
        _kp._taylor_octant_butterfly_single, "node_oct_idx node_par_signs tgt_gidx"
    ),
    "box_disp_mass": (_kp._taylor_box_disp_mass_single, "disp_w_src box_scale"),
    "add_disp": (_kp._taylor_add_disp_single, "pair_sbox", "ti"),
    "orbit_pack": (
        _kp._taylor_orbit_pack_single, "src_perm src_sgn sbox_idx scale", "p"
    ),
    "orbit_apply": (
        _kp._taylor_orbit_apply_single, "t_orb tgt_sgn tbox_idx", "p", "k", "l1h"
    ),
    "svd_proj": (_kp._taylor_svd_proj_single, "u_mat", "p", "k", "l1r"),
    "stream_step": (
        _kp._taylor_stream_step_single, "t_case sbox_idx tbox_idx scale",
        "p", "k", "l1h",
    ),
    "compressed_l1": (
        _kp._taylor_compressed_list1_csr_single,
        "t_cases pair_sbox pair_cid pair_scale", "ti", "k", "cl1",
    ),
}


def _sched(
    name: str, dt: np.dtype[Any] | None, tk: int | None = None, *,
    out_dt: np.dtype[Any] | None = None, acc: bool | None = None,
    tmu: int | None = None,
) -> Schedule:
    """Build one schedule from ``_DIRECT`` or ``_BATCH``."""
    if name in _DIRECT:
        kern, par, simd = _DIRECT[name]
        k = _spec_dtypes(kern, dt)
        s = Schedule(k, target="c").parallel(getattr(k, par))
        return _with_c_opts(s.simd(getattr(k, simd)) if simd else s)
    spec = _BATCH[name]
    kern, sh_s = spec[0], spec[1]
    par = spec[2] if len(spec) > 2 else "b"
    bax = spec[3] if len(spec) > 3 else "k"
    pm = spec[4] if len(spec) > 4 else None
    akw = {} if acc is None else {"accumulate": acc}
    k = _spec_dtypes(kern, dt, out_dt, **akw)
    bsize = int(tk) if tk is not None else _kf._nb_rhs
    kb = k.batch(bax, bsize, layout="trailing", shared_arrays=set(sh_s.split()))
    s = Schedule(kb, target="c").parallel(getattr(kb, par))
    peel: tuple[str, int] | None = None
    if pm == "mu" and tmu is not None and tk is not None:
        peel = ("mu", int(tmu))
    elif pm in ("l1h", "l1r") and tk is not None:
        assert dt is not None
        peel = ("h" if pm == "l1h" else "r", _list1_tile_ph(dt, int(tk))[1])
    elif pm == "cl1" and tk is not None:
        peel = ("h", 8)
    if peel is not None:
        lp = getattr(kb, peel[0])
        s = s.split(lp, peel[1], tail="peel")
        if pm == "mu":
            s = s.interchange(lp.outer, kb.j)
        s = s.unroll(lp.inner)
    return _with_c_opts(s.simd(getattr(kb, bax)))


def _build_b_p2m_tiled_sched(dt: np.dtype[Any], tile_k: int) -> Schedule:
    """Build compile-time ``tile_k`` batched P2M schedule."""
    return _sched("p2m", dt, int(tile_k))


def _build_b_l2p_tiled_sched(
    dt: np.dtype[Any], tile_k: int, accumulate: bool = True
) -> Schedule:
    """Build compile-time ``tile_k`` batched L2P schedule."""
    return _sched("l2p", dt, int(tile_k), acc=accumulate)


def _build_b_e2e_precomp_tiled_sched(
    dt: np.dtype[Any], tile_mu: int, tile_k: int
) -> Schedule:
    """Build peeled register-tiled ``(tile_mu, tile_k)`` precomputed E2E schedule."""
    return _sched("e2e_precomp", dt, int(tile_k), tmu=int(tile_mu))


def all_taylor_batch_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return every batched Native-C ``Schedule`` for formal ISL gates."""
    dt = np.dtype(dtype)
    tk = 16 if dt == np.dtype(np.float32) else 8
    plain_d = (
        "gather_leaf", "scatter_pot", "p2m", "wh_fwd", "l2l", "wh_bwd",
        "t2e_rad", "t2e_az", "monopole", "box_disp_mass", "add_disp",
    )
    plain_t = (
        "p2m", "t2e_rad", "t2e_az", "e2e_merge", "e2e_split_z", "e2e_split_y",
        "e2t_az", "e2t_rad", "svd_m2l", "orbit_pack", "orbit_apply",
        "svd_proj", "compressed_l1",
    )
    return (
        *(_sched(n, dt) for n in _DIRECT),
        *(_sched(n, dt) for n in plain_d),
        *(_sched(n, dt, tk) for n in plain_t),
        _sched("m2m", dt, acc=True), _sched("m2m", dt, tk, acc=True),
        _sched("l2p", dt, acc=True), _sched("l2p", dt, tk, acc=True),
        _sched("sparse", dt, acc=False), _sched("sparse", dt, tk, acc=True),
        _sched("e2e_precomp", dt), _sched("e2e_precomp", dt, tk, tmu=8),
        _sched("e2e_fp16", None), _sched("e2e_fp16", None, tk, tmu=8),
        _sched("dense", dt, tk, acc=False),
        _sched("list34", dt, acc=False), _sched("list34", dt, acc=True),
        _sched("parity", dt, tk, out_dt=dt, acc=False),
        _sched("parity", dt, tk, out_dt=dt, acc=True),
        _sched("parity_bscale", dt, tk, out_dt=dt, acc=False),
        _sched("butterfly", dt, tk, out_dt=dt, acc=False),
        _sched("butterfly", dt, tk, out_dt=dt, acc=True),
        _sched("stream_step", dt, tk, acc=False),
        _sched("stream_step", dt, tk, acc=True),
    )


_BATCH_BUNDLE_LOCK = threading.Lock()
_BATCH_BUNDLE_CACHE: dict[tuple[Any, ...], dict[str, _BundledCKernel]] = {}


def _compile_batch_bundle(
    key: tuple[Any, ...], name: str, build: Callable[[], Mapping[str, Schedule]]
) -> dict[str, _BundledCKernel]:
    """Compile *build* into one cached ``.so`` via ``StageBundle``."""
    if (hit := _BATCH_BUNDLE_CACHE.get(key)) is not None:
        return hit
    with _BATCH_BUNDLE_LOCK:
        if (hit := _BATCH_BUNDLE_CACHE.get(key)) is not None:
            return hit
    stages = build()
    with _with_volumential_cache_dir():
        c = StageBundle(stages, name=name, explicit_cc=find_c_compiler()).compile()
    wrap = {
        nm: _BundledCKernel(
            c[nm].auto_checking_once()
            if callable(getattr(c[nm], "auto_checking_once", None)) else c[nm],
            c,
        )
        for nm in stages
    }
    with _BATCH_BUNDLE_LOCK:
        _BATCH_BUNDLE_CACHE[key] = wrap
    return wrap


def _b_pack_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile all pack/unpack/gather/extract/scatter stages in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    names = (*_DIRECT, "gather_leaf", "scatter_pot")
    return _compile_batch_bundle(
        ("pack", dt.str), f"taylor_batch_pack_{_dt_tag(dt)}",
        lambda: {n: _sched(n, dt) for n in names},
    )


_FAR_PLAIN = (
    "p2m", "wh_fwd", "l2l", "wh_bwd", "t2e_rad", "t2e_az", "monopole",
    "e2e_merge", "e2e_split_z", "e2e_split_y", "e2t_az", "e2t_rad",
)
_PDE_SAME = (
    "box_disp_mass", "add_disp", "orbit_pack", "orbit_apply",
    "svd_proj", "compressed_l1",
)


def _b_far_bundle(dt_str: str, tile_k: int | None) -> dict[str, _BundledCKernel]:
    """Compile hierarchy + monomial-exp far-field stages in 1 ``cc`` call."""
    dt, tk, tag = _dt_tk(dt_str, tile_k)
    return _compile_batch_bundle(
        ("far", dt.str, tk), f"taylor_batch_far_{tag}",
        lambda: {
            **{n: _sched(n, dt, tk) for n in _FAR_PLAIN},
            "e2e_precomp": _sched("e2e_precomp", dt, tk, tmu=8 if tk else None),
            **{
                f"{n}_{s}": _sched(n, dt, tk, acc=a)
                for n in ("m2m", "l2p", "sparse")
                for s, a in (("ow", False), ("acc", True))
            },
        },
    )


def _b_far_svd_bundle(dt_str: str, tile_k: int | None) -> dict[str, _BundledCKernel]:
    """Compile batched SVD-M2L far-field stages in 1 ``cc`` call."""
    dt, tk, tag = _dt_tk(dt_str, tile_k)
    return _compile_batch_bundle(
        ("far_svd", dt.str, tk), f"taylor_batch_far_svd_{tag}",
        lambda: {
            "dense_ow": _sched("dense", dt, tk, acc=False),
            "dense_acc": _sched("dense", dt, tk, acc=True),
            "svd_m2l": _sched("svd_m2l", dt, tk),
        },
    )


def _b_far_list34_bundle(
    dt_str: str, tile_k: int | None
) -> dict[str, _BundledCKernel]:
    """Compile adaptive List-3 / List-4 batched stages in 1 ``cc`` call."""
    dt, tk, tag = _dt_tk(dt_str, tile_k)
    return _compile_batch_bundle(
        ("far_list34", dt.str, tk), f"taylor_batch_far_l34_{tag}",
        lambda: {
            "list34_ow": _sched("list34", dt, tk, acc=False),
            "list34_acc": _sched("list34", dt, tk, acc=True),
        },
    )


def _b_pde_bundle(
    val_dt_str: str, out_dt_str: str, tile_k: int | None
) -> dict[str, _BundledCKernel]:
    """Compile all batched PDE-conforming List-1 stages in 1 ``cc`` call."""
    vdt, tk, _ = _dt_tk(val_dt_str, tile_k)
    odt = np.dtype(out_dt_str)

    def _build() -> dict[str, Schedule]:
        st = {
            "parity_ow": _sched("parity", vdt, tk, out_dt=odt, acc=False),
            "parity_acc": _sched("parity", vdt, tk, out_dt=odt, acc=True),
            "parity_bscale": _sched("parity_bscale", vdt, tk, out_dt=odt, acc=False),
            "butterfly_ow": _sched("butterfly", vdt, tk, out_dt=odt, acc=False),
            "butterfly_acc": _sched("butterfly", vdt, tk, out_dt=odt, acc=True),
        }
        if vdt == odt:
            st.update({n: _sched(n, vdt, tk) for n in _PDE_SAME})
            st["stream_ow"] = _sched("stream_step", vdt, tk, acc=False)
            st["stream_acc"] = _sched("stream_step", vdt, tk, acc=True)
        return st

    ksuf = f"k{tk}" if tk is not None else "kd"
    nm = f"taylor_batch_pde_{_dt_tag(vdt)}_{_dt_tag(odt)}_{ksuf}"
    return _compile_batch_bundle(("pde", vdt.str, odt.str, tk), nm, _build)


def _b_e2e_fp16_knl(tile_k: int | None = None) -> _BundledCKernel:
    """Return compiled batched FP16-storage precomputed E2E stage."""
    tk = int(tile_k) if tile_k is not None else None
    ksuf = f"k{tk}" if tk is not None else "kd"
    return _compile_batch_bundle(
        ("e2e_fp16", tk), f"taylor_batch_e2e_fp16_{ksuf}",
        lambda: {"e2e_fp16": _sched("e2e_fp16", None, tk, tmu=8 if tk else None)},
    )["e2e_fp16"]


def clear_taylor_batch_native_c_cache() -> None:
    """Clear all cached compiled batched ``TaylorM2L`` StageBundles."""
    with _BATCH_BUNDLE_LOCK:
        _BATCH_BUNDLE_CACHE.clear()
    clear_c_cache_memory()
