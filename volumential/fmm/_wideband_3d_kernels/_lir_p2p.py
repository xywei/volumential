# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Checked dtype-polymorphic Loopty LIR P2P and direct 3D Helmholtz kernels."""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import cos, exp, sin, sqrt


(
    _n_leaves_p2p, _n_l1_ptr, _n_l1_src, _n_box_p2p, _n_src_p2p,
    _n_tgt_p2p, _n_cr_p2p, _n_dip_p2p, _n_grad_p2p, _n_skip_p2p,
) = dims(
    "n_leaves_p2p n_l1_ptr n_l1_src n_box_p2p n_src_p2p "
    "n_tgt_p2p n_cr_p2p n_dip_p2p n_grad_p2p n_skip_p2p"
)

_T_p2p = DType("T_p2p", default=Real, kind="floating")
_I = np.int32
_A, _F = Arr, Fin
_Ai_lv, _Ai_pt = _A[_F[_n_leaves_p2p], _I], _A[_F[_n_l1_ptr], _I]
_Ai_l1 = _A[_F[_n_l1_src], _I]
_Ai_bx, _Ai_sk = _A[_F[_n_box_p2p], _I], _A[_F[_n_skip_p2p], _I]
_As, _At = _A[_F[_n_src_p2p], _T_p2p], _A[_F[_n_tgt_p2p], _T_p2p]
_Ac, _Ad = _A[_F[_n_cr_p2p], _T_p2p], _A[_F[_n_dip_p2p], _T_p2p]
_Ag = _A[_F[_n_grad_p2p], _T_p2p]


@kernel(non_polyhedral=True)
def p2p_pair_add_3d_sub(
    dx: Real, dy: Real, dz: Real, r2: Real, kr: Real, ki: Real,
    has_chg: _I, qr: Real, qi: Real, has_dip: _I,
    dpxr: Real, dpxi: Real, dpyr: Real, dpyi: Real, dpzr: Real, dpzi: Real,
    pg: _I, acc8: _A[_F[8], Real],
) -> None:
    """Accumulate one 3D Helmholtz charge/dipole pair interaction into ``acc8``."""
    r = sqrt(r2)
    inv_r, inv_r2, ang = 1.0 / r, 1.0 / r2, kr * r
    sr_, cr_ = sin(ang), cos(ang)
    damp = exp(-ki * r) * inv_r if ki != 0.0 else inv_r
    er, ei = damp * cr_, damp * sr_

    if has_chg != 0:
        acc8[0] += er * qr - ei * qi
        acc8[1] += er * qi + ei * qr
        if pg == 2:
            ar, ai = (-ki * r - 1.0) * inv_r2, (kr * r) * inv_r2
            fr, fi = er * ar - ei * ai, er * ai + ei * ar
            fqr, fqi = fr * qr - fi * qi, fr * qi + fi * qr
            acc8[2] += fqr * dx
            acc8[3] += fqi * dx
            acc8[4] += fqr * dy
            acc8[5] += fqi * dy
            acc8[6] += fqr * dz
            acc8[7] += fqi * dz

    if has_dip != 0:
        br, bi = (1.0 + ki * r) * inv_r2, (-kr * r) * inv_r2
        fr, fi = er * br - ei * bi, er * bi + ei * br
        rdp_r = dx * dpxr + dy * dpyr + dz * dpzr
        rdp_i = dx * dpxi + dy * dpyi + dz * dpzi
        acc8[0] += fr * rdp_r - fi * rdp_i
        acc8[1] += fr * rdp_i + fi * rdp_r
        if pg == 2:
            inv_r4 = inv_r2 * inv_r2
            kr2_r = (kr * kr - ki * ki) * r2 - 3.0 * (1.0 + ki * r)
            kr2_i = (2.0 * kr * ki) * r2 + 3.0 * (kr * r)
            dr_ = (er * kr2_r - ei * kr2_i) * inv_r4
            di_ = (er * kr2_i + ei * kr2_r) * inv_r4
            crd, cid = dr_ * rdp_r - di_ * rdp_i, dr_ * rdp_i + di_ * rdp_r
            acc8[2] += (fr * dpxr - fi * dpxi) + crd * dx
            acc8[3] += (fr * dpxi + fi * dpxr) + cid * dx
            acc8[4] += (fr * dpyr - fi * dpyi) + crd * dy
            acc8[5] += (fr * dpyi + fi * dpyr) + cid * dy
            acc8[6] += (fr * dpzr - fi * dpzi) + crd * dz
            acc8[7] += (fr * dpzi + fi * dpzr) + cid * dz


@kernel(non_polyhedral=True)
def eval_p2p_list1_3d_lir(
    tgt_leaf_ids: _Ai_lv, l1_ptr: _Ai_pt, l1_src_boxes: _Ai_l1,
    src_start: _Ai_bx, src_end: _Ai_bx, tgt_start: _Ai_bx, tgt_end: _Ai_bx,
    sx: _As, sy: _As, sz: _As, tx: _At, ty: _At, tz: _At,
    has_chg: _I, cr: _Ac, ci: _Ac, has_dip: _I,
    pxr: _Ad, pxi: _Ad, pyr: _Ad, pyi: _Ad, pzr: _Ad, pzi: _Ad,
    kr: Real, ki: Real, same_src_tgt: _I, pg: _I,
    pot_r: _At, pot_i: _At,
    gx_r: _Ag, gx_i: _Ag, gy_r: _Ag, gy_i: _Ag, gz_r: _Ag, gz_i: _Ag,
):
    """Evaluate 3D Helmholtz List-1 near-field P2P (charges, dipoles, grad)."""
    for li in Fin[_n_leaves_p2p]:
        tb = tgt_leaf_ids[li]
        ts, te, p0, p1 = tgt_start[tb], tgt_end[tb], l1_ptr[li], l1_ptr[li + 1]
        if ts >= te or p0 >= p1:
            continue
        acc8 = local_scratch((8,), Real, init=None)
        for i in range(ts, te):
            x, y, z = float(tx[i]), float(ty[i]), float(tz[i])
            for c_i in range(8):
                acc8[c_i] = 0.0
            for k in range(p0, p1):
                sb = l1_src_boxes[k]
                for j in range(src_start[sb], src_end[sb]):
                    if same_src_tgt != 0 and sb == tb and j == i:
                        continue
                    dx, dy, dz = x - float(sx[j]), y - float(sy[j]), z - float(sz[j])
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 == 0.0:
                        continue
                    p2p_pair_add_3d_sub(
                        dx, dy, dz, r2, kr, ki, has_chg,
                        float(cr[j]) if has_chg != 0 else 0.0,
                        float(ci[j]) if has_chg != 0 else 0.0,
                        has_dip,
                        float(pxr[j]) if has_dip != 0 else 0.0,
                        float(pxi[j]) if has_dip != 0 else 0.0,
                        float(pyr[j]) if has_dip != 0 else 0.0,
                        float(pyi[j]) if has_dip != 0 else 0.0,
                        float(pzr[j]) if has_dip != 0 else 0.0,
                        float(pzi[j]) if has_dip != 0 else 0.0,
                        pg, acc8,
                    )
            pot_r[i] = float(pot_r[i]) + acc8[0]
            pot_i[i] = float(pot_i[i]) + acc8[1]
            if pg == 2:
                gx_r[i] = float(gx_r[i]) + acc8[2]
                gx_i[i] = float(gx_i[i]) + acc8[3]
                gy_r[i] = float(gy_r[i]) + acc8[4]
                gy_i[i] = float(gy_i[i]) + acc8[5]
                gz_r[i] = float(gz_r[i]) + acc8[6]
                gz_i[i] = float(gz_i[i]) + acc8[7]


@kernel(non_polyhedral=True)
def eval_direct_3d_lir(
    sx: _As, sy: _As, sz: _As, tx: _At, ty: _At, tz: _At,
    has_self_skip: _I, self_skip: _Ai_sk,
    has_chg: _I, cr: _Ac, ci: _Ac, has_dip: _I,
    pxr: _Ad, pxi: _Ad, pyr: _Ad, pyi: _Ad, pzr: _Ad, pzi: _Ad,
    kr: Real, ki: Real, pg: _I, pot_r: _At, pot_i: _At,
    gx_r: _Ag, gx_i: _Ag, gy_r: _Ag, gy_i: _Ag, gz_r: _Ag, gz_i: _Ag,
):
    """Evaluate direct O(N*M) 3D Helmholtz reference (charges, dipoles, grad)."""
    for i in Fin[_n_tgt_p2p]:
        x, y, z = float(tx[i]), float(ty[i]), float(tz[i])
        skip = self_skip[i] if has_self_skip != 0 else -1
        acc8 = local_scratch((8,), Real, init=None)
        for c_i in range(8):
            acc8[c_i] = 0.0
        for j in Fin[_n_src_p2p]:
            if j == skip:
                continue
            dx, dy, dz = x - float(sx[j]), y - float(sy[j]), z - float(sz[j])
            r2 = dx * dx + dy * dy + dz * dz
            if r2 == 0.0:
                continue
            p2p_pair_add_3d_sub(
                dx, dy, dz, r2, kr, ki, has_chg,
                float(cr[j]) if has_chg != 0 else 0.0,
                float(ci[j]) if has_chg != 0 else 0.0,
                has_dip,
                float(pxr[j]) if has_dip != 0 else 0.0,
                float(pxi[j]) if has_dip != 0 else 0.0,
                float(pyr[j]) if has_dip != 0 else 0.0,
                float(pyi[j]) if has_dip != 0 else 0.0,
                float(pzr[j]) if has_dip != 0 else 0.0,
                float(pzi[j]) if has_dip != 0 else 0.0,
                pg, acc8,
            )
        pot_r[i] = acc8[0]
        pot_i[i] = acc8[1]
        if pg == 2:
            gx_r[i] = acc8[2]
            gx_i[i] = acc8[3]
            gy_r[i] = acc8[4]
            gy_i[i] = acc8[5]
            gz_r[i] = acc8[6]
            gz_i[i] = acc8[7]


_F64_P2P = np.dtype(np.float64)


def build_p2p_schedules(
    real_dtype: np.dtype = _F64_P2P, *, openmp: bool = True
) -> dict[str, Schedule]:
    """Build checked Loopty schedules for List-1 P2P and direct evaluation."""
    dt = np.dtype(real_dtype)
    s_l1 = Schedule(eval_p2p_list1_3d_lir.specialize(T_p2p=dt), target="c")
    s_dir = Schedule(eval_direct_3d_lir.specialize(T_p2p=dt), target="c")
    if openmp:
        s_l1 = s_l1.parallelize_disjoint(
            "li",
            waive_reason=(
                "Distinct target leaves own pairwise-disjoint target ranges."
            ),
        ).schedule_dynamic("li", policy="dynamic", chunk=4)
        s_dir = s_dir.parallelize_disjoint("i")
    return {"eval_p2p_list1_3d_lir": s_l1, "eval_direct_3d_lir": s_dir}
