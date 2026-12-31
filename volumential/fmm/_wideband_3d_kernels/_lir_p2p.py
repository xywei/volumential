# SPDX-License-Identifier: MIT
"""Checked dtype-polymorphic Loopty LIR P2P and direct 3D Helmholtz kernels.

Factors the 3D Helmholtz charge/dipole potential+gradient pair formula into ONE
reusable sub-``@kernel`` (:func:`p2p_pair_add_3d_sub`) shared across List-1 P2P,
direct summation, and high-frequency List-3/List-4 near-field fallback, with
native ``float64`` (``complex128``) and ``float32`` (``complex64``) array
specialization.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, local_scratch
from loopty.math import cos, exp, sin, sqrt


(
    _n_leaves_p2p,
    _n_l1_ptr,
    _n_l1_src,
    _n_box_p2p,
    _n_src_p2p,
    _n_tgt_p2p,
    _n_cr_p2p,
    _n_dip_p2p,
    _n_grad_p2p,
    _n_skip_p2p,
) = dims(
    "n_leaves_p2p n_l1_ptr n_l1_src n_box_p2p n_src_p2p n_tgt_p2p "
    "n_cr_p2p n_dip_p2p n_grad_p2p n_skip_p2p"
)

_T_p2p = DType("T_p2p", default=Real, kind="floating")


@kernel(non_polyhedral=True)
def p2p_pair_add_3d_sub(
    dx: Real,  # pyright: ignore
    dy: Real,  # pyright: ignore
    dz: Real,  # pyright: ignore
    r2: Real,  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    qr: Real,  # pyright: ignore
    qi: Real,  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    dpxr: Real,  # pyright: ignore
    dpxi: Real,  # pyright: ignore
    dpyr: Real,  # pyright: ignore
    dpyi: Real,  # pyright: ignore
    dpzr: Real,  # pyright: ignore
    dpzi: Real,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    acc8: Arr[Fin[8], Real],  # pyright: ignore
) -> None:
    """Accumulate one 3D Helmholtz charge/dipole pair interaction into ``acc8``."""
    r = sqrt(r2)
    inv_r = 1.0 / r
    inv_r2 = 1.0 / r2
    ang = kr * r
    sr_ = sin(ang)
    cr_ = cos(ang)
    damp = exp(-ki * r) * inv_r if ki != 0.0 else inv_r
    er = damp * cr_
    ei = damp * sr_

    if has_chg != 0:
        acc8[0] += er * qr - ei * qi
        acc8[1] += er * qi + ei * qr
        if pg == 2:
            ar = (-ki * r - 1.0) * inv_r2
            ai = (kr * r) * inv_r2
            fr = er * ar - ei * ai
            fi = er * ai + ei * ar
            fqr = fr * qr - fi * qi
            fqi = fr * qi + fi * qr
            acc8[2] += fqr * dx
            acc8[3] += fqi * dx
            acc8[4] += fqr * dy
            acc8[5] += fqi * dy
            acc8[6] += fqr * dz
            acc8[7] += fqi * dz

    if has_dip != 0:
        br = (1.0 + ki * r) * inv_r2
        bi = (-kr * r) * inv_r2
        fr = er * br - ei * bi
        fi = er * bi + ei * br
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
            crd = dr_ * rdp_r - di_ * rdp_i
            cid = dr_ * rdp_i + di_ * rdp_r
            acc8[2] += (fr * dpxr - fi * dpxi) + crd * dx
            acc8[3] += (fr * dpxi + fi * dpxr) + cid * dx
            acc8[4] += (fr * dpyr - fi * dpyi) + crd * dy
            acc8[5] += (fr * dpyi + fi * dpyr) + cid * dy
            acc8[6] += (fr * dpzr - fi * dpzi) + crd * dz
            acc8[7] += (fr * dpzi + fi * dpzr) + cid * dz


@kernel(non_polyhedral=True)
def eval_p2p_list1_3d_lir(
    tgt_leaf_ids: Arr[Fin[_n_leaves_p2p], np.int32],  # pyright: ignore
    l1_ptr: Arr[Fin[_n_l1_ptr], np.int32],  # pyright: ignore
    l1_src_boxes: Arr[Fin[_n_l1_src], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    sx: Arr[Fin[_n_src_p2p], _T_p2p],  # pyright: ignore
    sy: Arr[Fin[_n_src_p2p], _T_p2p],  # pyright: ignore
    sz: Arr[Fin[_n_src_p2p], _T_p2p],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_p2p], _T_p2p],  # pyright: ignore
    ci: Arr[Fin[_n_cr_p2p], _T_p2p],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    same_src_tgt: np.int32,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
):
    """Evaluate 3D Helmholtz List-1 near-field P2P (charges, dipoles, grad)."""
    for li in Fin[_n_leaves_p2p]:
        tb = tgt_leaf_ids[li]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        p0 = l1_ptr[li]
        p1 = l1_ptr[li + 1]
        if ts >= te or p0 >= p1:
            continue
        acc8 = local_scratch((8,), Real, init=None)
        for i in range(ts, te):
            x = float(tx[i])
            y = float(ty[i])
            z = float(tz[i])
            for c_i in range(8):
                acc8[c_i] = 0.0
            for k in range(p0, p1):
                sb = l1_src_boxes[k]
                ss = src_start[sb]
                se = src_end[sb]
                for j in range(ss, se):
                    if same_src_tgt != 0 and sb == tb and j == i:
                        continue
                    dx = x - float(sx[j])
                    dy = y - float(sy[j])
                    dz = z - float(sz[j])
                    r2 = dx * dx + dy * dy + dz * dz
                    if r2 == 0.0:
                        continue
                    qr = float(cr[j]) if has_chg != 0 else 0.0
                    qi = float(ci[j]) if has_chg != 0 else 0.0
                    dpxr = float(pxr[j]) if has_dip != 0 else 0.0
                    dpxi = float(pxi[j]) if has_dip != 0 else 0.0
                    dpyr = float(pyr[j]) if has_dip != 0 else 0.0
                    dpyi = float(pyi[j]) if has_dip != 0 else 0.0
                    dpzr = float(pzr[j]) if has_dip != 0 else 0.0
                    dpzi = float(pzi[j]) if has_dip != 0 else 0.0
                    p2p_pair_add_3d_sub(
                        dx,
                        dy,
                        dz,
                        r2,
                        kr,
                        ki,
                        has_chg,
                        qr,
                        qi,
                        has_dip,
                        dpxr,
                        dpxi,
                        dpyr,
                        dpyi,
                        dpzr,
                        dpzi,
                        pg,
                        acc8,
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
    sx: Arr[Fin[_n_src_p2p], _T_p2p],  # pyright: ignore
    sy: Arr[Fin[_n_src_p2p], _T_p2p],  # pyright: ignore
    sz: Arr[Fin[_n_src_p2p], _T_p2p],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    has_self_skip: np.int32,  # pyright: ignore
    self_skip: Arr[Fin[_n_skip_p2p], np.int32],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_p2p], _T_p2p],  # pyright: ignore
    ci: Arr[Fin[_n_cr_p2p], _T_p2p],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_p2p], _T_p2p],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_p2p], _T_p2p],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_p2p], _T_p2p],  # pyright: ignore
):
    """Evaluate direct O(N*M) 3D Helmholtz reference (charges, dipoles, grad)."""
    for i in Fin[_n_tgt_p2p]:
        x = float(tx[i])
        y = float(ty[i])
        z = float(tz[i])
        skip = self_skip[i] if has_self_skip != 0 else -1
        acc8 = local_scratch((8,), Real, init=None)
        for c_i in range(8):
            acc8[c_i] = 0.0
        for j in Fin[_n_src_p2p]:
            if j == skip:
                continue
            dx = x - float(sx[j])
            dy = y - float(sy[j])
            dz = z - float(sz[j])
            r2 = dx * dx + dy * dy + dz * dz
            if r2 == 0.0:
                continue
            qr = float(cr[j]) if has_chg != 0 else 0.0
            qi = float(ci[j]) if has_chg != 0 else 0.0
            dpxr = float(pxr[j]) if has_dip != 0 else 0.0
            dpxi = float(pxi[j]) if has_dip != 0 else 0.0
            dpyr = float(pyr[j]) if has_dip != 0 else 0.0
            dpyi = float(pyi[j]) if has_dip != 0 else 0.0
            dpzr = float(pzr[j]) if has_dip != 0 else 0.0
            dpzi = float(pzi[j]) if has_dip != 0 else 0.0
            p2p_pair_add_3d_sub(
                dx,
                dy,
                dz,
                r2,
                kr,
                ki,
                has_chg,
                qr,
                qi,
                has_dip,
                dpxr,
                dpxi,
                dpyr,
                dpyi,
                dpzr,
                dpzi,
                pg,
                acc8,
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
    real_dtype: np.dtype = _F64_P2P,
    *,
    openmp: bool = True,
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
    return {
        "eval_p2p_list1_3d_lir": s_l1,
        "eval_direct_3d_lir": s_dir,
    }
