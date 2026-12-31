# SPDX-License-Identifier: MIT
"""Lifting operator dispatch, shared-T2E/E2E vector engine, and solver factories."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import collect_events, to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    zero_array_native_c,
)
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l._lifting import _kernels as _lk, _specs as _ls


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla

    type _CLArr = cla.Array
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = cla = None

_SYM = ("s00_re", "s00_im", "s01_re", "s01_im", "s11_re", "s11_im")
_POW_K = ("dec_pow", "u_re_pow", "u_im_pow", "v_re_pow", "v_im_pow")
_CID_K = ("cid_du_abs", "cid_du_sgn", "cid_dv_abs", "cid_dv_sgn")
_SLAB_K = ("slab_du_abs", "slab_du_sgn", "slab_dv_abs", "slab_dv_sgn", "slab_dd3")
_Z_K = (
    "tgt_slab0", "tgt_slab1", "tgt_has1", "tgt_use_decay0",
    "tgt_xy_id", "decay_one",
)
_T2E_K = (
    "ring_of_mode", "cos_phi", "sin_phi", "c2_mode",
    "s2_mode", "sgn2_mode", "coef2_mode",
)
_E2T_K = ("reinsch_coeff", "reinsch_sgn", "cos_out_scale", "sin_out_scale")


class MonomialLiftingDeviceOps(SimpleNamespace):
    """Device- and host-resident per-cone symbolic lifting tables for one level."""

    @property
    def table_bytes_f64(self) -> int:
        """Total FP64 bytes of all cone lifting symbol arrays."""
        return int(sum(cs.nbytes for cs in self.cone_symbols))


def upload_monomial_lifting_ops(
    queue: cl.CommandQueue, spec: _ls.PlaneWaveLiftingSpec, rule: Any,
    box_extent: float, work_dtype: np.dtype[Any],
) -> MonomialLiftingDeviceOps:
    """Evaluate and upload per-cone lifting symbols for *spec* on *queue*."""
    dt, n_c = np.dtype(work_dtype), 2 * spec.dim
    syms = tuple(spec.eval_cone_symbol(rule, c, box_extent) for c in range(n_c))
    hs = {
        f: tuple(
            None if (v := getattr(cs, f)) is None
            or (i >= 2 and any(getattr(cs, g) is None for g in _SYM[2:]))
            else np.ascontiguousarray(v, dt) for cs in syms
        ) for i, f in enumerate(_SYM)
    }
    return MonomialLiftingDeviceOps(
        spec=spec, work_dtype=dt, global_scale=spec.global_scale(box_extent),
        cone_symbols=syms,
        monopole_const_by_cone=tuple(cs.monopole_const for cs in syms),
        **{f"{f}_dev": tuple(
            None if a is None else cla.to_device(queue, a) for a in hs[f]
        ) for f in _SYM},
        **{f"{f}_host": hs[f] for f in _SYM},
    )


def _lift_kwargs(
    ops: MonomialLiftingDeviceOps, cid: int, suf: str, v0r: Any, v0i: Any,
    o0r: Any, o0i: Any, v1r: Any, v1i: Any, o1r: Any, o1i: Any,
) -> tuple[bool, dict[str, Any]]:
    syms = {f: getattr(ops, f"{f}_{suf}")[cid] for f in _SYM}
    if ops.spec.n_channels == 1:
        return True, {
            "v_re": v0r, "v_im": v0i, "sym_re": syms["s00_re"],
            "sym_im": syms["s00_im"], "out_re": o0r, "out_im": o0i,
        }
    assert all(x is not None for x in (v1r, v1i, o1r, o1i, *syms.values()))
    return False, {
        "v0_re": v0r, "v0_im": v0i, "v1_re": v1r, "v1_im": v1i, **syms,
        "o0_re": o0r, "o0_im": o0i, "o1_re": o1r, "o1_im": o1i,
    }


def apply_cone_lifting_opencl(
    queue: cl.CommandQueue, lifting_ops: MonomialLiftingDeviceOps, cone_id: int,
    transform: str, dt: np.dtype[Any], v0_re: _CLArr, v0_im: _CLArr,
    out0_re: _CLArr, out0_im: _CLArr, *, v1_re: _CLArr | None = None,
    v1_im: _CLArr | None = None, out1_re: _CLArr | None = None,
    out1_im: _CLArr | None = None, wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply per-cone symbolic lifting on OpenCL between E2E and E2T."""
    is_1, kw = _lift_kwargs(
        lifting_ops, cone_id, "dev", v0_re, v0_im, out0_re, out0_im,
        v1_re, v1_im, out1_re, out1_im,
    )
    sc = _lk.taylor_exp_lift_1ch_schedule if is_1 else (
        _lk.taylor_exp_lift_2ch_schedule
    )
    return _tk.launch_2d(
        sc, queue, transform, int(v0_re.shape[1]), int(v0_re.shape[0]),
        (("T_val", dt), ("T_mat", dt), ("T_out", dt)), kw, wait_for=wait_for,
    )


def apply_cone_lifting_native_c(
    lifting_ops: MonomialLiftingDeviceOps, cone_id: int, dt_str: str,
    v0_re: np.ndarray, v0_im: np.ndarray, out0_re: np.ndarray,
    out0_im: np.ndarray, *, v1_re: np.ndarray | None = None,
    v1_im: np.ndarray | None = None, out1_re: np.ndarray | None = None,
    out1_im: np.ndarray | None = None,
) -> None:
    """Apply per-cone symbolic lifting on Native-C AVX-512 between E2E and E2T."""
    is_1, kw = _lift_kwargs(
        lifting_ops, cone_id, "host", v0_re, v0_im, out0_re, out0_im,
        v1_re, v1_im, out1_re, out1_im,
    )
    (_lk._lift_1ch_c_knl if is_1 else _lk._lift_2ch_c_knl)(dt_str)(**kw)


def _iter_mono(ops: Any, plan_lv: Any, m_ops: Any) -> list[tuple[Any, float]]:
    b_sq = float(m_ops.ops.monopole_b_norm) ** 2
    return [
        (c.pair_sbox_rows, float(ops.global_scale * mc * b_sq))
        for cid, mc in enumerate(ops.monopole_const_by_cone)
        if abs(mc) > 0.0 and (c := plan_lv.direct_cones[cid]).n_pairs > 0
        and c.pair_sbox_rows is not None
    ]


def apply_cone_monopole_opencl(
    queue: cl.CommandQueue, lifting_ops: MonomialLiftingDeviceOps, plan_lv: Any,
    mdev: Any, mp_lev: _CLArr, loc_lev: _CLArr, *, transform: str,
    dt: np.dtype[Any], wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply per-cone analytic monopole constants (2D Stokeslet/Elasticity)."""
    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    for sbox_r, sc in _iter_mono(lifting_ops, plan_lv, mdev):
        evt = _tk.launch_1d(
            _tk.taylor_biharmonic_monopole_csr_schedule, queue, transform, spec_3,
            {"mpole": mp_lev, "pair_sbox": sbox_r, "zero_mode": mdev.zero_mode_dev,
             "const_scale": dt.type(sc), "loc": loc_lev}, wait_for=[evt],
        )
    return evt


def apply_cone_monopole_native_c(
    lifting_ops: MonomialLiftingDeviceOps, plan_lv: Any, mh: Any,
    mp_lev: np.ndarray, loc_lev: np.ndarray, *, dt_str: str,
    monopole_knl: NativeCKernel,
) -> None:
    """Apply per-cone analytic monopole constants on Native-C."""
    _ = dt_str
    for sbox_r, sc in _iter_mono(lifting_ops, plan_lv, mh):
        monopole_knl(mpole=mp_lev, pair_sbox=sbox_r, zero_mode=mh.zero_mode,
                     const_scale=sc, loc=loc_lev)


def _build_vector_lifting_tables(
    queue: cl.CommandQueue, specs_grid: tuple[tuple[Any, ...], ...],
    rule: Any, box_extent: float, work_dtype: np.dtype[Any],
) -> Any:
    no, ns, s0 = len(specs_grid), len(specs_grid[0]), specs_grid[0][0]
    dt, ref_sc = np.dtype(work_dtype), s0.global_scale(box_extent)
    ref_sc = 1.0 if abs(ref_sc) < 1e-300 else ref_sc
    active = _SYM if s0.n_channels == 2 else _SYM[:2]
    hs: dict[str, list[Any]] = {f: [] for f in _SYM}
    ds: dict[str, list[Any]] = {f: [] for f in _SYM}
    mono_l, tot = [], 0
    for cid in range(2 * s0.dim):
        ne = int(rule.mode_counts_by_axis[cid // 2])
        bufs, m_mat = {f: np.zeros((no, ns, ne)) for f in active}, np.zeros((no, ns))
        for i in range(no):
            for j in range(ns):
                sp = specs_grid[i][j]
                rel = sp.global_scale(box_extent) / ref_sc
                cs = sp.eval_cone_symbol(rule, cid, box_extent)
                m_mat[i, j] = rel * cs.monopole_const
                for f in active:
                    bufs[f][i, j] = rel * getattr(cs, f)
        mono_l.append(m_mat)
        for f in _SYM:
            arr = None if f not in bufs else np.ascontiguousarray(bufs[f], dt)
            tot += 0 if f not in bufs else bufs[f].nbytes
            hs[f].append(arr)
            ds[f].append(None if arr is None else tuple(
                tuple(cla.to_device(queue, np.ascontiguousarray(arr[i, j]))
                      for j in range(ns)) for i in range(no)
            ))
    return SimpleNamespace(
        global_scale=ref_sc, monopole_const_by_cone=tuple(mono_l),
        table_bytes_f64=int(tot),
        **{f"{f}_dev_grid": tuple(ds[f]) for f in _SYM},
        **{f"{f}_host": tuple(hs[f]) for f in _SYM},
    )


def _run_vec_ms(
    ms: Any, is_z: bool, ne: int, suf: str, ax_pows: tuple[Any, ...],
    w0r: Any, w0i: Any, v0r: Any, v0i: Any, bk: dict[str, Any],
) -> None:
    def _g(k: str) -> Any:
        return getattr(ms, k + suf)

    al = bk["alloc"]
    ur, ui = al("ms_ur", (ms.n_src_slabs, ne)), al("ms_ui", (ms.n_src_slabs, ne))
    qr, qi = al("ms_qr", (ms.n_tgt_slabs, ne)), al("ms_qi", (ms.n_tgt_slabs, ne))
    bk["call"]("merge", ne, {
        "w_re": w0r, "w_im": w0i, "slab_children": _g("src_children"),
        "slab_valid": _g("src_valid"), "sh_re": _g("merge_re"),
        "sh_im": _g("merge_im"), "u_re": ur, "u_im": ui,
    }, n_rows=ms.n_src_slabs)
    bk["sep_e2e"](
        ur, ui, *ax_pows, *(_g(k) for k in _SLAB_K),
        ms.slab_sbox_rows, ms.slab_cid_rows, qr, qi,
    )
    sp = (
        {**{k: _g(k) for k in _Z_K}, "xy_re": _g("split_xy_re"),
         "xy_im": _g("split_xy_im")} if is_z else
        {"tgt_slab": _g("tgt_slab"), "tgt_x_id": _g("tgt_x_id"),
         "x_re": _g("split_x_re"), "x_im": _g("split_x_im")}
    )
    bk["call"]("split_z" if is_z else "split_y", ne,
               {"q_re": qr, "q_im": qi, **sp, "v_re": v0r, "v_im": v0i})


def _run_vec_m2l_driver(
    self: VectorLiftedTaylorM2LEngine, plan_lv: Any, m_ops: Any, suf: str,
    vtbl: Any, mp_list: Sequence[Any], loc_list: Sequence[Any], *,
    one: Any, g_scale: Any, bk: dict[str, Any],
) -> None:
    def _g(k: str) -> Any:
        return getattr(m_ops, k + suf)

    ops, n_b, n_modes = m_ops.ops, plan_lv.n_src_lev, self.n_modes
    n_g, n_m, n_rad, n_lam = ops.n_gamma, ops.n_m, ops.n_rad_slots, ops.rule.n_lam
    n_ch, n_ch_p = self.n_channels, 2 * n_m
    is_bih, n_f = n_ch == 2, n_g * n_rad * n_ch_p
    al, call = bk["alloc"], bk["call"]

    def al_n(t: str, n: int, sh: tuple[int, ...]) -> list[Any]:
        return [al(f"{t}_{i}", sh) for i in range(n)]

    rot_t, loc_r = al("rot_tmp", (n_b, n_modes)), al("loc_rot", (n_b, n_modes))
    f_buf, f_loc = al("f_buf", (n_b, n_f)), al("f_loc", (n_b, n_f))
    f_4d = f_buf.reshape((n_b, n_g, n_rad, n_ch_p))
    fl_5d = f_loc.reshape((n_b, n_g, n_rad, 2, n_m))
    cp = [al_n(f"cp{c}", self.n_src, (n_b, n_lam, n_ch_p)) for c in range(n_ch)]
    cn = [al_n(f"cn{c}", self.n_src, (n_b, n_lam, n_ch_p)) for c in range(n_ch)]
    lp, sr = _g("lam_pows"), _g("s_rho")

    for ax in range(self.dim):
        c_pos, c_neg = 2 * ax, 2 * ax + 1
        hp, hn = (plan_lv.direct_cones[c].n_pairs > 0 for c in (c_pos, c_neg))
        if not hp and not hn:
            continue
        for j in range(self.n_src):
            mp_f = mp_list[j] if ax == 0 else rot_t
            if ax != 0:
                sw = "swap_z2y" if ax == 1 else "swap_z2x"
                bk["sparse"](False, n_modes, mp_list[j], _g(f"{sw}_val"),
                             _g(f"{sw}_col"), one, rot_t)
            bk["sparse"](False, n_f, mp_f, _g("c2f_val"), _g("c2f_col"), one, f_buf)
            r_io = ({"c_pos0": cp[0][j], "c_neg0": cn[0][j], "c_pos1": cp[1][j],
                     "c_neg1": cn[1][j]} if is_bih
                    else {"c_pos": cp[0][j], "c_neg": cn[0][j]})
            call("t2e_rad", n_ch_p, {"f_buf": f_4d, "lam_pows": lp, "s_rho": sr,
                                     "ch_bits_lsb": _g("ch_bits_lsb"), **r_io})
        ne = ops.rule.mode_counts_by_axis[ax]
        ax_pows = tuple(_g(k)[ax] for k in _POW_K)
        w = [(al(f"w{c}r", (n_b, ne)), al(f"w{c}i", (n_b, ne))) for c in range(n_ch)]
        v = [bk["alloc_v"](f"v{c}", self.n_src, n_b, ne) for c in range(n_ch)]
        o = [bk["alloc_v"](f"o{c}", self.n_out, n_b, ne) for c in range(n_ch)]
        dp = [al_n(f"dp{c}", self.n_out, (n_b, 2, n_lam, n_m)) for c in range(n_ch)]
        dn = [al_n(f"dn{c}", self.n_out, (n_b, 2, n_lam, n_m)) for c in range(n_ch)]
        for cid, cl_s, dl_s, act in ((c_pos, cp, dp, hp), (c_neg, cn, dn, hn)):
            if not act:
                bk["zero_lists"]([a for dl in dl_s for a in dl])
                continue
            csr = plan_lv.direct_cones[cid]
            ps_r, pc_r = csr.pair_sbox_rows, csr.pair_cid_rows
            for j in range(self.n_src):
                for c in range(n_ch):
                    bk["t2e_az"](ax, ne, cl_s[c][j], w[c][0], w[c][1])
                if is_bih:
                    assert ps_r is not None and pc_r is not None
                    call("e2e_bih", ne, {
                        "w0_re": w[0][0], "w0_im": w[0][1], "w1_re": w[1][0],
                        "w1_im": w[1][1], "f_dd_pow": _g("f_dd_pow")[ax],
                        **dict(zip(_POW_K, ax_pows, strict=True)),
                        **{k: _g(k)[cid] for k in _CID_K},
                        "cid_dd_idx": _g("cid_dd3")[cid], "pair_sbox": ps_r,
                        "pair_cid": pc_r, "v0_re": v[0][0][j], "v0_im": v[0][1][j],
                        "v1_re": v[1][0][j], "v1_im": v[1][1][j],
                    })
                else:
                    ms_z = plan_lv.merge_z[cid] if cid < 2 else None
                    ms_y = plan_lv.merge_y[cid - 2] if 2 <= cid < 4 else None
                    if ms_z is not None or ms_y is not None:
                        _run_vec_ms(ms_z or ms_y, ms_z is not None, ne, suf, ax_pows,
                                    w[0][0], w[0][1], v[0][0][j], v[0][1][j], bk)
                    else:
                        assert ps_r is not None and pc_r is not None
                        bk["sep_e2e"](
                            w[0][0], w[0][1], *ax_pows,
                            *(_g(k)[cid] for k in (*_CID_K, "cid_dd3")),
                            ps_r, pc_r, v[0][0][j], v[0][1][j],
                        )
            bk["lift_vec"](cid, ne, v, o)
            for i in range(self.n_out):
                for c in range(n_ch):
                    bk["e2t_az"](ax, o[c][0][i], o[c][1][i], dl_s[c][i])
        del w, v, o
        for i in range(self.n_out):
            e_io = ({"d_pos0": dp[0][i], "d_neg0": dn[0][i], "d_pos1": dp[1][i],
                     "d_neg1": dn[1][i]} if is_bih
                    else {"d_pos": dp[0][i], "d_neg": dn[0][i]})
            call("e2t_rad", n_m, {
                "lam_pows": lp, "s_rho": sr, "m_bits_lsb": _g("m_bits_lsb"),
                "r_valid_m": _g("r_valid_m"), "f_loc": fl_5d, **e_io,
            })
            bk["sparse"](ax == 0, n_modes, f_loc, _g("f2c_val"), _g("f2c_col"),
                         g_scale, loc_list[i] if ax == 0 else loc_r)
            if ax != 0:
                sw = "swap_y2z_t" if ax == 1 else "swap_x2z_t"
                bk["sparse"](True, n_modes, loc_r, _g(f"{sw}_val"),
                             _g(f"{sw}_col"), one, loc_list[i])
        del dp, dn
    b_sq = float(ops.monopole_b_norm) ** 2
    for cid, m_mat in enumerate(vtbl.monopole_const_by_cone):
        csr = plan_lv.direct_cones[cid]
        if csr.n_pairs == 0 or csr.pair_sbox_rows is None:
            continue
        for i in range(self.n_out):
            for j in range(self.n_src):
                if abs(mc := float(m_mat[i, j])) > 0.0:
                    bk["monopole"](mp_list[j], csr.pair_sbox_rows, _g("zero_mode"),
                                   vtbl.global_scale * mc * b_sq, loc_list[i])


def _run_level_vec_m2l_native_c(
    self: VectorLiftedTaylorM2LEngine, level: int,
    mp_list: Sequence[np.ndarray], loc_list: Sequence[np.ndarray],
) -> None:
    from volumential.fmm.taylor_m2l import _native_c as _nc

    plan_lv = _nc._mirror_level_m2l_plan(
        self.queue, self._anchor._get_m2l_level_plan(level)
    )
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    mh = plan_lv.monomial_ops
    assert mh is not None
    vtbl, dt = self._get_vec_tables(level), np.dtype(mh.work_dtype)
    ds, is_bih, sp = dt.str, self.n_channels == 2, self._nc_scratch
    sp_k = (_nc._sparse_apply_knl(ds, False), _nc._sparse_apply_knl(ds, True))
    knls: dict[str, Any] = {
        "t2e_rad": _nc._t2e_radial_knl(ds, is_bih),
        "e2t_rad": _nc._e2t_radial_knl(ds, is_bih),
        "e2e_bih": _nc._e2e_bih_sep_knl(ds) if is_bih else None,
        "merge": _nc._e2e_merge_knl(ds) if not is_bih else None,
        "split_z": _nc._e2e_split_z_knl(ds) if not is_bih else None,
        "split_y": _nc._e2e_split_y_knl(ds) if not is_bih else None,
    }
    bk: dict[str, Any] = {
        "alloc": lambda t, sh: sp.get(f"vec_{t}", sh, dt),
        "alloc_v": lambda t, nc, nb, ne: (
            sp.get(f"vec_{t}_re", (nc, nb, ne), dt),
            sp.get(f"vec_{t}_im", (nc, nb, ne), dt),
        ),
        "call": lambda k, _nc_, args, n_rows=None: knls[k](**args),
        "sparse": lambda acc, _nc_, inp, wv, wc, sc, out: sp_k[int(acc)](
            inp=inp, w_val=wv, w_col=wc, scale=sc, out=out
        ),
        "zero_lists": lambda arrs: [zero_array_native_c(a) for a in arrs],
        "lift_vec": lambda cid, _ne, v, o: (
            _lk._lift_2ch_vec_c_knl(ds)(
                v0_re=v[0][0], v0_im=v[0][1], v1_re=v[1][0], v1_im=v[1][1],
                o0_re=o[0][0], o0_im=o[0][1], o1_re=o[1][0], o1_im=o[1][1],
                **{f: getattr(vtbl, f"{f}_host")[cid] for f in _SYM},
            ) if is_bih else _lk._lift_1ch_vec_c_knl(ds)(
                v_re=v[0][0], v_im=v[0][1], sym_re=vtbl.s00_re_host[cid],
                sym_im=vtbl.s00_im_host[cid], out_re=o[0][0], out_im=o[0][1],
            )
        ),
        "t2e_az": lambda ax, _ne, c_f, wr, wi: _nc._t2e_azimuthal_knl(ds)(
            c_flat=c_f, ring_of_mode=mh.ring_of_mode[ax],
            az_re_t=mh.az_t2e_re_t[ax], az_im_t=mh.az_t2e_im_t[ax],
            w_re=wr, w_im=wi,
        ),
        "sep_e2e": lambda *a: _nc._run_sep_e2e_csr_native_c(
            *a, use_fp16_storage=False
        ),
        "e2t_az": lambda ax, vr, vi, d_o: _nc._e2t_azimuthal_knl(ds)(
            v_re=vr, v_im=vi, ring_mode_idx=mh.ring_mode_rows[ax],
            az_cos_re=mh.az_e2t_cos_re[ax], az_cos_im=mh.az_e2t_cos_im[ax],
            az_sin_re=mh.az_e2t_sin_re[ax], az_sin_im=mh.az_e2t_sin_im[ax],
            d_out=d_o,
        ),
        "monopole": lambda mp, ps, zm, sc, loc: _nc._bih_monopole_knl(ds)(
            mpole=mp, pair_sbox=ps, zero_mode=zm, const_scale=float(sc), loc=loc
        ),
    }
    _run_vec_m2l_driver(self, plan_lv, mh, "", vtbl, mp_list, loc_list,
                        one=1.0, g_scale=float(vtbl.global_scale), bk=bk)


def _run_level_vec_m2l_opencl(
    self: VectorLiftedTaylorM2LEngine, level: int,
    mp_list: Sequence[cla.Array], loc_list: Sequence[cla.Array],
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    from volumential.fmm.taylor_m2l import engine as _eng

    plan_lv = self._anchor._get_m2l_level_plan(level)
    if not plan_lv.has_work:
        return cl.enqueue_marker(self.queue, wait_for=list(wait_for) or None)
    mdev = plan_lv.monomial_ops
    assert mdev is not None
    ops, vtbl = mdev.ops, self._get_vec_tables(level)
    q, alloc = self.queue, self._anchor._mem_pool
    tf, dt = self.config.transform, self.work_dtype
    n_b, n_m, n_lam = plan_lv.n_src_lev, ops.n_m, ops.rule.n_lam
    n_jm, is_bih = n_lam * n_m, self.n_channels == 2
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    ev = [cl.enqueue_marker(q, wait_for=list(wait_for) or None)]
    scheds = {
        "t2e_rad": _tk.taylor_t2e_biharmonic_radial_horner_schedule if is_bih
        else _tk.taylor_t2e_radial_horner_schedule,
        "e2t_rad": _tk.taylor_e2t_biharmonic_radial_horner_schedule if is_bih
        else _tk.taylor_e2t_radial_horner_schedule,
        "e2e_bih": _tk.taylor_e2e_biharmonic_sep_csr_schedule,
        "merge": _tk.taylor_e2e_merge_schedule,
        "split_z": _tk.taylor_e2e_split_z_schedule,
        "split_y": _tk.taylor_e2e_split_y_schedule,
    }
    l_sc = ((_lk.taylor_exp_lift_2ch_schedule, _lk._lift_2ch_acc_sched) if is_bih
            else (_lk.taylor_exp_lift_1ch_schedule, _lk._lift_1ch_acc_sched))

    def _run(sc: Any, nc: int, args: dict[str, Any], nr: int | None = None) -> None:
        ev[0] = _tk.launch_2d(
            sc, q, tf, nc, n_b if nr is None else nr, spec_3, args, wait_for=[ev[0]]
        )

    def _emp(_t: str, sh: tuple[int, ...]) -> Any:
        return cla.empty(q, sh, dtype=dt, allocator=alloc)

    def _zero(arrs: list[Any]) -> None:
        for a in arrs:
            a.fill(0, queue=q)
        ev[0] = cl.enqueue_marker(q, wait_for=collect_events([ev[0]], *arrs))

    def _lift(cid: int, ne: int, v: Any, o: Any) -> None:
        for i in range(self.n_out):
            for j in range(self.n_src):
                kw = (
                    {"v0_re": v[0][0][j], "v0_im": v[0][1][j], "v1_re": v[1][0][j],
                     "v1_im": v[1][1][j], "o0_re": o[0][0][i], "o0_im": o[0][1][i],
                     "o1_re": o[1][0][i], "o1_im": o[1][1][i],
                     **{f: getattr(vtbl, f"{f}_dev_grid")[cid][i][j] for f in _SYM}}
                    if is_bih else
                    {"v_re": v[0][0][j], "v_im": v[0][1][j],
                     "sym_re": vtbl.s00_re_dev_grid[cid][i][j],
                     "sym_im": vtbl.s00_im_dev_grid[cid][i][j],
                     "out_re": o[0][0][i], "out_im": o[0][1][i]}
                )
                _run(l_sc[int(j > 0)], ne, kw)

    bk: dict[str, Any] = {
        "alloc": _emp,
        "alloc_v": lambda t, nc, nb, ne: (
            [_emp(t, (nb, ne)) for _ in range(nc)],
            [_emp(t, (nb, ne)) for _ in range(nc)],
        ),
        "call": lambda k, nc, args, n_rows=None: _run(scheds[k], nc, args, n_rows),
        "sparse": lambda acc, nc, inp, wv, wc, sc, out: _run(
            _eng._sparse_acc_sched if acc else _eng._sparse_ow_sched, nc,
            {"inp": inp, "w_val": wv, "w_col": wc, "scale": sc, "out": out},
        ),
        "zero_lists": _zero, "lift_vec": _lift,
        "sep_e2e": lambda *a: ev.__setitem__(0, _eng._run_sep_e2e_csr(
            q, *a, use_fp16_storage=False, transform=tf, allocator=alloc,
            wait_for=[ev[0]],
        )),
        "t2e_az": lambda ax, ne, c_f, wr, wi: _run(
            _tk.taylor_t2e_azimuthal_rec_schedule, ne, {
                "c_ring": c_f.reshape((n_b, n_lam, 2, n_m)),
                **{k: getattr(mdev, f"{k}_dev")[ax] for k in _T2E_K},
                "even_m_rev": mdev.even_m_rev_dev, "odd_m_rev": mdev.odd_m_rev_dev,
                "zero_m": mdev.zero_m_dev, "w_re": wr, "w_im": wi,
            },
        ),
        "e2t_az": lambda ax, vr, vi, d_o: _run(
            _tk.taylor_e2t_azimuthal_rec_schedule, n_jm, {
                "v_re": vr, "v_im": vi, "jm_ring": mdev.jm_ring_dev,
                "jm_is_odd": mdev.jm_is_odd_dev,
                "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                "ring_valid": mdev.ring_valid_dev[ax],
                **{k: getattr(mdev, f"e2t_{k}_dev")[ax] for k in _E2T_K},
                "d_out": d_o.reshape((n_b, 2, n_jm)),
            },
        ),
        "monopole": lambda mp, ps, zm, sc, loc: ev.__setitem__(0, _tk.launch_1d(
            _tk.taylor_biharmonic_monopole_csr_schedule, q, tf, spec_3,
            {"mpole": mp, "pair_sbox": ps, "zero_mode": zm,
             "const_scale": dt.type(sc), "loc": loc}, wait_for=[ev[0]],
        )),
    }
    _run_vec_m2l_driver(self, plan_lv, mdev, "_dev", vtbl, mp_list, loc_list,
                        one=dt.type(1.0), g_scale=dt.type(vtbl.global_scale), bk=bk)
    for arr in loc_list:
        arr.add_event(ev[0])
    return ev[0]


class VectorLiftedTaylorM2LEngine:
    """Multi-component vector/tensor ``TaylorM2L`` far-field solver sharing ONE
    scalar ``T2E``/``E2E`` basis and table across all output/source components.
    """

    def __init__(
        self, queue: cl.CommandQueue, tree_or_plan: Any, *, quad_order: int,
        kernels_grid: Sequence[Sequence[Any]],
        specs_grid: Sequence[Sequence[_ls.PlaneWaveLiftingSpec]],
        config: Any | None = None, dtype: Any = np.float64,
        kernel_extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel
        from volumential.fmm.taylor_m2l.engine import (
            TaylorM2LConfig,
            TaylorM2LFarFieldEngine,
        )

        sg = tuple(tuple(r) for r in specs_grid)
        kg = tuple(tuple(r) for r in kernels_grid)
        self.n_out, self.n_src = len(sg), len(sg[0]) if sg else 0
        self.specs_grid, self.kernels_grid = sg, kg
        if (self.n_out < 1 or self.n_src < 1 or len(kg) != self.n_out
                or any(len(r) != self.n_src for r in (*sg, *kg))):
            raise ValueError("specs_grid and kernels_grid shape mismatch")
        s0 = sg[0][0]
        self.dim, self.n_channels = s0.dim, s0.n_channels
        a_pk = parse_taylor_kernel(kg[0][0], kernel_extra_kwargs=kernel_extra_kwargs)
        sig0 = a_pk.sigma_at_extent(1.0)
        s0_key = (s0.dim, s0.n_channels, s0.base_kind, s0.pde_order)
        for i in range(self.n_out):
            for j in range(self.n_src):
                sp, pk = sg[i][j], parse_taylor_kernel(
                    kg[i][j], kernel_extra_kwargs=kernel_extra_kwargs
                )
                if (
                    (sp.dim, sp.n_channels, sp.base_kind, sp.pde_order) != s0_key
                    or abs(sp.kappa - s0.kappa) > 1e-14
                    or (pk.dim, pk.pde_order) != (a_pk.dim, a_pk.pde_order)
                    or abs(pk.sigma_at_extent(1.0) - sig0) > 1e-14
                ):
                    raise ValueError(f"entry [{i}][{j}] incompatible with anchor")
        cfg = TaylorM2LConfig(m2l_mode="monomial_exp") if config is None else config
        a: Any = TaylorM2LFarFieldEngine(
            queue, tree_or_plan, quad_order=quad_order, config=cfg, dtype=dtype,
            kernel=kg[0][0], kernel_extra_kwargs=kernel_extra_kwargs,
        )
        self._anchor, self.queue, self.config = a, a.queue, a.config
        self.backend, self._use_native_c = a.backend, a._use_native_c
        self.dtype, self.work_dtype, self.order = a.dtype, a.work_dtype, a.order
        self.n_modes, self.nlevels = a.n_modes, a.nlevels
        self._comp_engines: dict[tuple[int, int], Any] = {(0, 0): a}
        self._vec_tables_by_lev: dict[int, Any] = {}
        self._nc_scratch = HostScratchPool()
        self._ref_vec_tables = self._get_vec_tables(min(2, max(0, self.nlevels - 1)))

    def _get_comp_engine(self, i: int, j: int) -> Any:
        if (eng := self._comp_engines.get((i, j))) is None:
            from volumential.fmm.taylor_m2l.engine import TaylorM2LFarFieldEngine

            a = self._anchor
            eng = self._comp_engines[(i, j)] = TaylorM2LFarFieldEngine(
                self.queue, a.native_plan, quad_order=a.quad_order,
                config=self.config, dtype=self.dtype,
                kernel=self.kernels_grid[i][j],
                kernel_extra_kwargs=a.kernel_extra_kwargs,
            )
        return eng

    def _get_vec_tables(self, level: int) -> Any:
        if (hit := self._vec_tables_by_lev.get(level)) is not None:
            return hit
        plan_lv = self._anchor._get_m2l_level_plan(level)
        assert plan_lv.monomial_ops is not None
        tbl = self._vec_tables_by_lev[level] = _build_vector_lifting_tables(
            self.queue, self.specs_grid, plan_lv.monomial_ops.ops.rule,
            self._anchor._root_extent * (0.5**level), self.work_dtype,
        )
        return tbl

    def memory_metrics(self) -> dict[str, Any]:
        """Return shared scalar + vector lifting table telemetry."""
        base = dict(self._anchor.memory_metrics())
        sc, rmo = float(self.work_dtype.itemsize) / 8.0, self._anchor._ref_mono_ops
        a_sym = rmo.lifting_ops.table_bytes_f64 if rmo and rmo.lifting_ops else 0
        v_sym = self._ref_vec_tables.table_bytes_f64
        base.update(
            table_bytes_total=int(base.get("table_bytes_total", 0))
            + round((v_sym - a_sym) * sc),
            vector_lifting_symbol_bytes=round(v_sym * sc),
            n_out_components=self.n_out, n_src_components=self.n_src,
            shared_e2e_passes=self.n_src, naive_e2e_passes=self.n_out * self.n_src,
        )
        return base

    def solve_far_field(
        self, source_weights: Sequence[Any], *,
        timing_out: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the full far-field vector/tensor potential (List 2 + 3 + 4)."""
        cla_t: Any = cla.Array if cla is not None else ()
        if len(source_weights) != self.n_src:
            raise ValueError(f"expected {self.n_src} sources")
        w, tr, t0 = self._anchor, self._anchor.traversal, time.perf_counter()
        ls_tp = tr.level_start_target_or_target_parent_box_nrs
        tp_b = tr.target_or_target_parent_boxes
        t_up, sw_tree, mpoles = time.perf_counter(), [], []
        for raw in source_weights:
            if self._use_native_c:
                sw: Any = np.ascontiguousarray(
                    to_host(self.queue, raw) if isinstance(raw, cla_t) else raw,
                    self.dtype,
                )
            else:
                sw = raw if isinstance(raw, cla_t) else cla.to_device(
                    self.queue, np.ascontiguousarray(raw, self.dtype)
                )
            sw_ord = w.reorder_sources(sw)
            sw_tree.append(sw_ord)
            mp_j = w.form_multipoles(
                tr.level_start_source_box_nrs, tr.source_boxes, (sw_ord,)
            )[0]
            mpoles.append(w.coarsen_multipoles(
                tr.level_start_source_parent_box_nrs, tr.source_parent_boxes, mp_j
            )[0])
        if not self._use_native_c:
            self.queue.finish()
        t_up_s, t_m2l = time.perf_counter() - t_up, time.perf_counter()
        locs = [w.local_expansion_zeros() for _ in range(self.n_out)]
        ls = tr._structural_host["level_start_target_or_target_parent_box_nrs"]
        levs = [lv for lv in range(2, self.nlevels) if int(ls[lv + 1]) > int(ls[lv])]
        if self._use_native_c:
            for lv in levs:
                _run_level_vec_m2l_native_c(self, lv, [m[lv] for m in mpoles],
                                            [lo[lv] for lo in locs])
        else:
            evt = cl.enqueue_marker(self.queue)
            for lv in levs:
                evt = _run_level_vec_m2l_opencl(self, lv, [m[lv] for m in mpoles],
                                                [lo[lv] for lo in locs], [evt])
            evt.wait()
            w._mem_pool.free_held()
        t_m2l_s, tplan = time.perf_counter() - t_m2l, w.native_plan.traversal_plan
        has_l3 = int(tplan.query_list3_pairs(queue=None)[0].size) > 0
        if int(tplan.query_list4_pairs(queue=None)[0].size) > 0:
            for i in range(self.n_out):
                for j in range(self.n_src):
                    locs[i] += self._get_comp_engine(i, j).form_locals(
                        ls_tp, tp_b, tr.from_sep_bigger_starts,
                        tr.from_sep_bigger_lists, (sw_tree[j],),
                    )[0]
        t_dn, results = time.perf_counter(), []
        for i in range(self.n_out):
            loc_i = w.refine_locals(ls_tp, tp_b, locs[i])[0]
            pot = w.eval_locals(tr.level_start_target_box_nrs, tr.target_boxes,
                                loc_i)[0][0]
            if has_l3:
                for j in range(self.n_src):
                    pot = pot + self._get_comp_engine(i, j).eval_multipoles(
                        tr.target_boxes_sep_smaller_by_source_level,
                        tr.from_sep_smaller_by_level, mpoles[j],
                    )[0][0]
            pu = w.reorder_potentials(pot)
            results.append(np.ascontiguousarray(
                to_host(self.queue, pu) if isinstance(pu, cla_t) else pu
            ))
        if not self._use_native_c:
            self.queue.finish()
        if timing_out is not None:
            timing_out.update(upward_s=t_up_s, m2l_s=t_m2l_s,
                              downward_s=time.perf_counter() - t_dn,
                              total_s=time.perf_counter() - t0)
        return tuple(results)


def _tensor_solver(
    queue: cl.CommandQueue, tree_or_plan: Any, quad_order: int, dim: int,
    k_attr: str, k_fb: str, spec_fn: Any, kw: dict[str, Any],
    config: Any | None, dtype: Any,
) -> VectorLiftedTaylorM2LEngine:
    import sumpy.kernel as sk

    d, cls = int(dim), getattr(sk, k_attr, getattr(sk, k_fb))
    kg = tuple(tuple(cls(d, i, j) for j in range(d)) for i in range(d))
    sg = tuple(tuple(spec_fn(d, i, j) for j in range(d)) for i in range(d))
    return VectorLiftedTaylorM2LEngine(
        queue, tree_or_plan, quad_order=quad_order, config=config, dtype=dtype,
        kernels_grid=kg, specs_grid=sg, kernel_extra_kwargs=kw,
    )


def make_stokeslet_vector_solver(
    queue: cl.CommandQueue, tree_or_plan: Any, *, quad_order: int, dim: int,
    mu: float = 1.0, config: Any | None = None, dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D vector Stokeslet solver."""
    return _tensor_solver(
        queue, tree_or_plan, quad_order, dim, "StokesletComponentKernel",
        "StokesletKernel",
        lambda d, i, j: _ls.lifting_spec_stokeslet(d, i, j, mu=mu),
        {"mu": float(mu)}, config, dtype,
    )


def make_kelvin_vector_solver(
    queue: cl.CommandQueue, tree_or_plan: Any, *, quad_order: int, dim: int,
    mu: float = 1.0, nu: float = 0.25, config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Kelvin elasticity solver."""
    return _tensor_solver(
        queue, tree_or_plan, quad_order, dim, "ElasticityComponentKernel",
        "ElasticityKernel",
        lambda d, i, j: _ls.lifting_spec_kelvin_elasticity(d, i, j, mu=mu, nu=nu),
        {"mu": float(mu), "nu": float(nu)}, config, dtype,
    )


def _laplace_deriv_solver(
    queue: cl.CommandQueue, tree_or_plan: Any, quad_order: int, dim: int,
    hessian: bool, config: Any | None, dtype: Any,
) -> VectorLiftedTaylorM2LEngine:
    import sumpy.kernel as sk

    d, base = int(dim), sk.LaplaceKernel(int(dim))
    if hessian:
        h = _ls.diff_op_hessian(d)
        pairs = [
            (sk.AxisTargetDerivative(i, sk.AxisTargetDerivative(j, base)), h[i][j])
            for i in range(d) for j in range(i, d)
        ]
    else:
        g = _ls.diff_op_gradient(d)
        pairs = [(sk.AxisTargetDerivative(i, base), g[i]) for i in range(d)]
    return VectorLiftedTaylorM2LEngine(
        queue, tree_or_plan, quad_order=quad_order, config=config, dtype=dtype,
        kernels_grid=[(k,) for k, _ in pairs],
        specs_grid=[(_ls.lifting_spec_from_diff_op(op),) for _, op in pairs],
    )


def make_laplace_gradient_solver(
    queue: cl.CommandQueue, tree_or_plan: Any, *, quad_order: int, dim: int,
    config: Any | None = None, dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Laplace gradient solver."""
    return _laplace_deriv_solver(queue, tree_or_plan, quad_order, dim, False,
                                 config, dtype)


def make_laplace_hessian_solver(
    queue: cl.CommandQueue, tree_or_plan: Any, *, quad_order: int, dim: int,
    config: Any | None = None, dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Laplace Hessian solver."""
    return _laplace_deriv_solver(queue, tree_or_plan, quad_order, dim, True,
                                 config, dtype)


def clear_lifting_compiled_cache() -> None:
    """Release all cached lifting schedules and Native-C binaries."""
    _lk.clear_lifting_native_c_cache()
    for fn in (_lk.taylor_exp_lift_1ch_schedule, _lk.taylor_exp_lift_2ch_schedule,
               _lk._lift_1ch_acc_sched, _lk._lift_2ch_acc_sched,
               _lk.taylor_exp_lift_1ch_vec_schedule,
               _lk.taylor_exp_lift_2ch_vec_schedule):
        with contextlib.suppress(Exception):
            fn.cache_clear()
