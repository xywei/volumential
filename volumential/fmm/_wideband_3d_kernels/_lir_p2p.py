# SPDX-License-Identifier: MIT
"""Checked Loopty LIR P2P (List-1) and direct 3D Helmholtz kernels.

Migrates ``eval_p2p_list1_3d_c`` and ``eval_direct_3d_c`` (supporting charges,
dipoles, complex damped wavenumbers, self-skip, and potential + gradient
evaluation) onto checked ``@kernel(non_polyhedral=True)`` Loopty LIR stages.
"""

from __future__ import annotations

import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel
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


@kernel(non_polyhedral=True)
def eval_p2p_list1_3d_lir(
    tgt_leaf_ids: Arr[Fin[_n_leaves_p2p], np.int32],  # pyright: ignore
    l1_ptr: Arr[Fin[_n_l1_ptr], np.int32],  # pyright: ignore
    l1_src_boxes: Arr[Fin[_n_l1_src], np.int32],  # pyright: ignore
    src_start: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    src_end: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    tgt_start: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    tgt_end: Arr[Fin[_n_box_p2p], np.int32],  # pyright: ignore
    sx: Arr[Fin[_n_src_p2p], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src_p2p], Real],  # pyright: ignore
    sz: Arr[Fin[_n_src_p2p], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_p2p], Real],  # pyright: ignore
    ci: Arr[Fin[_n_cr_p2p], Real],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    same_src_tgt: np.int32,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
):
    """Evaluate 3D Helmholtz List-1 near-field P2P (charges, dipoles, grad)."""
    fast_chg_p1 = 0
    if has_chg != 0 and has_dip == 0 and pg == 1 and ki == 0.0:
        fast_chg_p1 = 1

    for li in Fin[_n_leaves_p2p]:
        tb = tgt_leaf_ids[li]
        ts = tgt_start[tb]
        te = tgt_end[tb]
        p0 = l1_ptr[li]
        p1 = l1_ptr[li + 1]
        if ts >= te or p0 >= p1:
            continue

        if fast_chg_p1 != 0:
            for i in range(ts, te):
                x = tx[i]
                y = ty[i]
                z = tz[i]
                acc_r = 0.0
                acc_i = 0.0
                for k in range(p0, p1):
                    sb = l1_src_boxes[k]
                    ss = src_start[sb]
                    se = src_end[sb]
                    for j in range(ss, se):
                        if same_src_tgt != 0 and sb == tb and j == i:
                            continue
                        dx = x - sx[j]
                        dy = y - sy[j]
                        dz = z - sz[j]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 == 0.0:
                            continue
                        r = sqrt(r2)
                        inv_r = 1.0 / r
                        ang = kr * r
                        er = cos(ang) * inv_r
                        ei = sin(ang) * inv_r
                        acc_r += er * cr[j] - ei * ci[j]
                        acc_i += er * ci[j] + ei * cr[j]
                pot_r[i] += acc_r
                pot_i[i] += acc_i
        else:
            for i in range(ts, te):
                x = tx[i]
                y = ty[i]
                z = tz[i]
                pr = 0.0
                pi = 0.0
                gxr = 0.0
                gxi = 0.0
                gyr = 0.0
                gyi = 0.0
                gzr = 0.0
                gzi = 0.0
                for k in range(p0, p1):
                    sb = l1_src_boxes[k]
                    ss = src_start[sb]
                    se = src_end[sb]
                    for j in range(ss, se):
                        if same_src_tgt != 0 and sb == tb and j == i:
                            continue
                        dx = x - sx[j]
                        dy = y - sy[j]
                        dz = z - sz[j]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 == 0.0:
                            continue
                        r = sqrt(r2)
                        inv_r = 1.0 / r
                        inv_r2 = 1.0 / r2
                        ang = kr * r
                        sr_ = sin(ang)
                        cr_ = cos(ang)
                        damp = inv_r
                        if ki != 0.0:
                            damp = exp(-ki * r) * inv_r
                        er = damp * cr_
                        ei = damp * sr_

                        if has_chg != 0:
                            qr = cr[j]
                            qi = ci[j]
                            pr += er * qr - ei * qi
                            pi += er * qi + ei * qr
                            if pg == 2:
                                ar = (-ki * r - 1.0) * inv_r2
                                ai = (kr * r) * inv_r2
                                fr = er * ar - ei * ai
                                fi = er * ai + ei * ar
                                fqr = fr * qr - fi * qi
                                fqi = fr * qi + fi * qr
                                gxr += fqr * dx
                                gxi += fqi * dx
                                gyr += fqr * dy
                                gyi += fqi * dy
                                gzr += fqr * dz
                                gzi += fqi * dz

                        if has_dip != 0:
                            br = (1.0 + ki * r) * inv_r2
                            bi = (-kr * r) * inv_r2
                            fr = er * br - ei * bi
                            fi = er * bi + ei * br
                            dpxr = pxr[j]
                            dpxi = pxi[j]
                            dpyr = pyr[j]
                            dpyi = pyi[j]
                            dpzr = pzr[j]
                            dpzi = pzi[j]
                            rdp_r = dx * dpxr + dy * dpyr + dz * dpzr
                            rdp_i = dx * dpxi + dy * dpyi + dz * dpzi
                            pr += fr * rdp_r - fi * rdp_i
                            pi += fr * rdp_i + fi * rdp_r
                            if pg == 2:
                                inv_r4 = inv_r2 * inv_r2
                                kr2_r = (kr * kr - ki * ki) * r2 - 3.0 * (
                                    1.0 + ki * r
                                )
                                kr2_i = (2.0 * kr * ki) * r2 + 3.0 * (kr * r)
                                dr_ = (er * kr2_r - ei * kr2_i) * inv_r4
                                di_ = (er * kr2_i + ei * kr2_r) * inv_r4
                                crd = dr_ * rdp_r - di_ * rdp_i
                                cid = dr_ * rdp_i + di_ * rdp_r
                                gxr += (fr * dpxr - fi * dpxi) + crd * dx
                                gxi += (fr * dpxi + fi * dpxr) + cid * dx
                                gyr += (fr * dpyr - fi * dpyi) + crd * dy
                                gyi += (fr * dpyi + fi * dpyr) + cid * dy
                                gzr += (fr * dpzr - fi * dpzi) + crd * dz
                                gzi += (fr * dpzi + fi * dpzr) + cid * dz

                pot_r[i] += pr
                pot_i[i] += pi
                if pg == 2:
                    gx_r[i] += gxr
                    gx_i[i] += gxi
                    gy_r[i] += gyr
                    gy_i[i] += gyi
                    gz_r[i] += gzr
                    gz_i[i] += gzi


@kernel(non_polyhedral=True)
def eval_direct_3d_lir(
    sx: Arr[Fin[_n_src_p2p], Real],  # pyright: ignore
    sy: Arr[Fin[_n_src_p2p], Real],  # pyright: ignore
    sz: Arr[Fin[_n_src_p2p], Real],  # pyright: ignore
    tx: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    ty: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    tz: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    has_self_skip: np.int32,  # pyright: ignore
    self_skip: Arr[Fin[_n_skip_p2p], np.int32],  # pyright: ignore
    has_chg: np.int32,  # pyright: ignore
    cr: Arr[Fin[_n_cr_p2p], Real],  # pyright: ignore
    ci: Arr[Fin[_n_cr_p2p], Real],  # pyright: ignore
    has_dip: np.int32,  # pyright: ignore
    pxr: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pxi: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pyr: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pyi: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pzr: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    pzi: Arr[Fin[_n_dip_p2p], Real],  # pyright: ignore
    kr: Real,  # pyright: ignore
    ki: Real,  # pyright: ignore
    pg: np.int32,  # pyright: ignore
    pot_r: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    pot_i: Arr[Fin[_n_tgt_p2p], Real],  # pyright: ignore
    gx_r: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gx_i: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gy_r: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gy_i: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gz_r: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
    gz_i: Arr[Fin[_n_grad_p2p], Real],  # pyright: ignore
):
    """Evaluate direct O(N*M) 3D Helmholtz reference (charges, dipoles, grad)."""
    fast_chg_p1 = 0
    if has_chg != 0 and has_dip == 0 and pg == 1 and ki == 0.0:
        fast_chg_p1 = 1

    for i in Fin[_n_tgt_p2p]:
        x = tx[i]
        y = ty[i]
        z = tz[i]
        skip = -1
        if has_self_skip != 0:
            skip = self_skip[i]

        if fast_chg_p1 != 0:
            acc_r = 0.0
            acc_i = 0.0
            for j in Fin[_n_src_p2p]:
                if j == skip:
                    continue
                dx = x - sx[j]
                dy = y - sy[j]
                dz = z - sz[j]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 == 0.0:
                    continue
                r = sqrt(r2)
                inv_r = 1.0 / r
                ang = kr * r
                er = cos(ang) * inv_r
                ei = sin(ang) * inv_r
                acc_r += er * cr[j] - ei * ci[j]
                acc_i += er * ci[j] + ei * cr[j]
            pot_r[i] = acc_r
            pot_i[i] = acc_i
        else:
            pr = 0.0
            pi = 0.0
            gxr = 0.0
            gxi = 0.0
            gyr = 0.0
            gyi = 0.0
            gzr = 0.0
            gzi = 0.0
            for j in Fin[_n_src_p2p]:
                if j == skip:
                    continue
                dx = x - sx[j]
                dy = y - sy[j]
                dz = z - sz[j]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 == 0.0:
                    continue
                r = sqrt(r2)
                inv_r = 1.0 / r
                inv_r2 = 1.0 / r2
                ang = kr * r
                sr_ = sin(ang)
                cr_ = cos(ang)
                damp = inv_r
                if ki != 0.0:
                    damp = exp(-ki * r) * inv_r
                er = damp * cr_
                ei = damp * sr_

                if has_chg != 0:
                    qr = cr[j]
                    qi = ci[j]
                    pr += er * qr - ei * qi
                    pi += er * qi + ei * qr
                    if pg == 2:
                        ar = (-ki * r - 1.0) * inv_r2
                        ai = (kr * r) * inv_r2
                        fr = er * ar - ei * ai
                        fi = er * ai + ei * ar
                        fqr = fr * qr - fi * qi
                        fqi = fr * qi + fi * qr
                        gxr += fqr * dx
                        gxi += fqi * dx
                        gyr += fqr * dy
                        gyi += fqi * dy
                        gzr += fqr * dz
                        gzi += fqi * dz

                if has_dip != 0:
                    br = (1.0 + ki * r) * inv_r2
                    bi = (-kr * r) * inv_r2
                    fr = er * br - ei * bi
                    fi = er * bi + ei * br
                    dpxr = pxr[j]
                    dpxi = pxi[j]
                    dpyr = pyr[j]
                    dpyi = pyi[j]
                    dpzr = pzr[j]
                    dpzi = pzi[j]
                    rdp_r = dx * dpxr + dy * dpyr + dz * dpzr
                    rdp_i = dx * dpxi + dy * dpyi + dz * dpzi
                    pr += fr * rdp_r - fi * rdp_i
                    pi += fr * rdp_i + fi * rdp_r
                    if pg == 2:
                        inv_r4 = inv_r2 * inv_r2
                        kr2_r = (kr * kr - ki * ki) * r2 - 3.0 * (1.0 + ki * r)
                        kr2_i = (2.0 * kr * ki) * r2 + 3.0 * (kr * r)
                        dr_ = (er * kr2_r - ei * kr2_i) * inv_r4
                        di_ = (er * kr2_i + ei * kr2_r) * inv_r4
                        crd = dr_ * rdp_r - di_ * rdp_i
                        cid = dr_ * rdp_i + di_ * rdp_r
                        gxr += (fr * dpxr - fi * dpxi) + crd * dx
                        gxi += (fr * dpxi + fi * dpxr) + cid * dx
                        gyr += (fr * dpyr - fi * dpyi) + crd * dy
                        gyi += (fr * dpyi + fi * dpyr) + cid * dy
                        gzr += (fr * dpzr - fi * dpzi) + crd * dz
                        gzi += (fr * dpzi + fi * dpzr) + cid * dz

            pot_r[i] = pr
            pot_i[i] = pi
            if pg == 2:
                gx_r[i] = gxr
                gx_i[i] = gxi
                gy_r[i] = gyr
                gy_i[i] = gyi
                gz_r[i] = gzr
                gz_i[i] = gzi


def build_p2p_schedules(*, openmp: bool = True) -> dict[str, Schedule]:
    """Build checked Loopty schedules for List-1 P2P and direct evaluation."""
    s_l1 = Schedule(eval_p2p_list1_3d_lir, target="c")
    s_dir = Schedule(eval_direct_3d_lir, target="c")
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
