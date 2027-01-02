# SPDX-License-Identifier: MIT
"""Symmetry block-diagonalization, LU residuals, and spectral tails for BIE."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import get_blas_funcs


if TYPE_CHECKING:
    from collections.abc import Callable


def _lu_apply_residual(
    lu_piv: tuple[np.ndarray, np.ndarray], sol: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    lu, piv = lu_piv
    if len(sol) == 0:
        return np.empty(0, dtype=lu.dtype)
    trmv = get_blas_funcs(("trmv",), dtype=lu.dtype)[0]
    z = trmv(
        lu, trmv(lu, np.asarray(sol, lu.dtype), lower=0, trans=0, diag=0),
        lower=1, trans=0, diag=1,
    )
    for i in range(len(piv) - 1, -1, -1):
        if (p := int(piv[i])) != i:
            z[i], z[p] = z[p], z[i]
    return z - np.asarray(rhs, dtype=lu.dtype)

def _lu_solve_res(lu_piv, rhs: np.ndarray) -> tuple[np.ndarray, float]:
    s = lu_solve(lu_piv, rhs)
    return s, float(np.max(np.abs(_lu_apply_residual(lu_piv, s, rhs))))

def _torus_spectral_tail_ratio(arr_2d: np.ndarray, *, frac: float = 0.04) -> float:
    n1, n2 = arr_2d.shape
    if n1 < 4 or n2 < 4 or (den := float(np.max(np.abs(arr_2d)))) <= 1e-30:
        return 0.0
    k1 = np.abs(np.fft.fftfreq(n1, d=1.0 / n1))
    k2 = np.abs(np.fft.fftfreq(n2, d=1.0 / n2))
    c1 = max(1, n1 // 2 - int(frac * (n1 // 2)))
    c2 = max(1, n2 // 2 - int(frac * (n2 // 2)))
    tail = np.fft.ifft2(
        np.where((k1[:, None] >= c1) | (k2[None, :] >= c2), np.fft.fft2(arr_2d), 0.0)
    )
    return float(np.max(np.abs(tail)) / den)

def _split_mirror(arr: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n, h, s0 = arr.shape[axis], arr.shape[axis] // 2, (slice(None),) * axis
    eh, el = arr[(*s0, slice(1, h))], arr[(*s0, slice(n - 1, h, -1))]
    ev = np.concatenate(
        [arr[(*s0, slice(0, 1))], 0.5 * (eh + el), arr[(*s0, slice(h, h + 1))]],
        axis=axis,
    )
    return ev, 0.5 * (eh - el)

def _merge_mirror(even: np.ndarray, odd: np.ndarray, axis: int) -> np.ndarray:
    h, s0 = even.shape[axis] - 1, (slice(None),) * axis
    mid = even[(*s0, slice(1, h))]
    rev = (mid - odd)[(*s0, slice(None, None, -1))]
    return np.concatenate(
        [even[(*s0, slice(0, 1))], mid + odd, even[(*s0, slice(h, h + 1))], rev],
        axis=axis,
    )

def _estimate_toroidal_bie_peak_gb(
    n_phi: int, n_theta: int, n_sym: int, *,
    is_real_kern: bool, use_th_mirror: bool, use_phi_mirror: bool,
) -> float:
    npu, nk = n_phi // n_sym, (n_sym // 2 + 1) if is_real_kern else n_sym
    nps = (n_phi // 2 + 1) if use_phi_mirror else npu
    nts = (n_theta // 2 + 1) if use_th_mirror else n_theta
    ib, hp, ht = (8 if is_real_kern else 16), n_phi // 2, n_theta // 2
    ab = nps * nts * n_phi * n_theta * ib
    if use_phi_mirror:
        lb = sum(
            (a * b) ** 2 for a in (hp + 1, hp - 1) for b in (ht + 1, ht - 1)
        ) * ib
    else:
        bsq = (
            (npu * (ht + 1)) ** 2 + (npu * (ht - 1)) ** 2
            if use_th_mirror else (npu * n_theta) ** 2
        )
        lb = sum(
            bsq * (
                8 if (
                    is_real_kern
                    and (ks == 0 or (n_sym % 2 == 0 and ks == n_sym // 2))
                ) else 16
            ) for ks in range(nk)
        )
    return float(ab + lb) / 1e9

def _build_toroidal_symmetry_solver(
    a_rel_4d: np.ndarray, n_phi: int, n_theta: int, n_sym: int, *,
    is_real_kern: bool, use_th_mirror: bool, use_phi_mirror: bool,
) -> Callable[[np.ndarray], tuple[np.ndarray, float]]:
    dt, n_dof, npu = a_rel_4d.dtype, n_phi * n_theta, n_phi // n_sym
    nu, nk = npu * n_theta, (n_sym // 2 + 1) if is_real_kern else n_sym
    ht = n_theta // 2
    nte, nto = ht + 1, ht - 1
    def _fill_th(rjt: np.ndarray, mev: np.ndarray, mod: np.ndarray, ri: int) -> None:
        mev[ri, :, :, 0], mev[ri, :, :, ht] = rjt[:, :, 0], rjt[:, :, ht]
        mev[ri, :, :, 1:ht] = rjt[:, :, 1:ht] + rjt[:, :, n_theta - 1 : ht : -1]
        mod[ri] = rjt[1:ht, :, 1:ht] - rjt[1:ht, :, n_theta - 1 : ht : -1]
    if use_phi_mirror:
        hp = n_phi // 2
        npe, npo = hp + 1, hp - 1
        mte = (np.arange(n_theta)[None] - np.arange(nte)[:, None]) % n_theta
        ite = np.arange(nte)[:, None, None]
        mee = np.empty((npe, nte, npe, nte), dt)
        meo = np.empty((npe, nto, npe, nto), dt)
        moe = np.empty((npo, nte, npo, nte), dt)
        moo = np.empty((npo, nto, npo, nto), dt)
        for ip in range(npe):
            rjp = a_rel_4d[ip][:, (np.arange(n_phi) - ip) % n_phi, :]
            rpe = np.empty((nte, npe, n_theta), dt)
            rpe[:, 0, :], rpe[:, hp, :] = rjp[:, 0, :], rjp[:, hp, :]
            rpe[:, 1:hp, :] = rjp[:, 1:hp, :] + rjp[:, n_phi - 1 : hp : -1, :]
            _fill_th(
                rpe[ite, np.arange(npe)[None, :, None], mte[:, None]], mee, meo, ip
            )
            if 1 <= ip < hp:
                rpo = rjp[:, 1:hp, :] - rjp[:, n_phi - 1 : hp : -1, :]
                _fill_th(
                    rpo[ite, np.arange(npo)[None, :, None], mte[:, None]],
                    moe, moo, ip - 1,
                )
        lus = tuple(
            lu_factor(m.reshape(r * c, r * c), overwrite_a=True)
            for m, r, c in (
                (mee, npe, nte), (meo, npe, nto), (moe, npo, nte), (moo, npo, nto)
            )
        )
        del mee, meo, moe, moo
        def _solve_pm(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
            gpe, gpo = _split_mirror(g_vec.reshape(n_phi, n_theta), 0)
            blks = (*_split_mirror(gpe, 1), *_split_mirror(gpo, 1))
            sols, rmax = [], 0.0
            for lub, gb in zip(lus, blks, strict=True):
                sb, rk = _lu_solve_res(lub, gb.ravel())
                rmax = max(rmax, rk)
                sols.append(sb.reshape(gb.shape))
            sig = _merge_mirror(
                _merge_mirror(sols[0], sols[1], 1),
                _merge_mirror(sols[2], sols[3], 1), 0,
            )
            return sig.reshape(n_dof), float(
                rmax / max(float(np.max(np.abs(g_vec))), 1e-30)
            )
        return _solve_pm
    cu_v, nts = np.arange(npu), nte if use_th_mirror else n_theta
    cu_i, a5 = cu_v[None, :, None], a_rel_4d.reshape(npu, nts, n_sym, npu, n_theta)
    mte = (np.arange(n_theta)[None] - np.arange(nts)[:, None]) % n_theta
    iti = np.arange(nts)[:, None, None]
    lu_a, lu_b, rflags = [], [], []
    for ks in range(nk):
        mr = is_real_kern and (ks == 0 or (n_sym % 2 == 0 and ks == n_sym // 2))
        bdt = np.float64 if mr else np.complex128
        if ks == 0:
            pk, omk = np.ones(n_sym), 1.0
        elif n_sym % 2 == 0 and ks == n_sym // 2:
            pk, omk = np.where(np.arange(n_sym) % 2 == 0, 1.0, -1.0), -1.0
        else:
            ang = 2.0 * math.pi * ks / n_sym
            pk = np.exp(1j * ang * np.arange(n_sym))
            omk = complex(math.cos(ang), math.sin(ang))
        rflags.append(mr)
        mev = np.empty((npu, nte, npu, nte), bdt) if use_th_mirror else None
        mod = np.empty((npu, nto, npu, nto), bdt) if use_th_mirror else None
        mb = None if use_th_mirror else np.empty((npu, n_theta, npu, n_theta), bdt)
        for ru in range(npu):
            cru = np.tensordot(a5[ru], pk, ([1], [0]))
            rcu = cru[:, (cu_v - ru) % npu, :] * np.where(cu_v >= ru, 1.0, omk)[
                None, :, None
            ]
            blk = rcu[iti, cu_i, mte[:, None, :]]
            if use_th_mirror and mev is not None and mod is not None:
                _fill_th(blk, mev, mod, ru)
            elif mb is not None:
                mb[ru] = blk
        if use_th_mirror and mev is not None and mod is not None:
            lu_a.append(lu_factor(mev.reshape(npu * nte, -1), overwrite_a=True))
            lu_b.append(lu_factor(mod.reshape(npu * nto, -1), overwrite_a=True))
        elif mb is not None:
            lu_a.append(lu_factor(mb.reshape(nu, nu), overwrite_a=True))
    def _solve_fft(g_vec: np.ndarray) -> tuple[np.ndarray, float]:
        gb = g_vec.reshape((n_sym, npu, n_theta) if use_th_mirror else (n_sym, nu))
        gh = np.fft.rfft(gb, axis=0) if is_real_kern else np.fft.fft(gb, axis=0)
        sh, rmax = np.empty_like(gh), 0.0
        for ks in range(nk):
            gk = np.real(gh[ks]) if rflags[ks] else gh[ks]
            if use_th_mirror:
                gev, god = _split_mirror(gk, 1)
                sev, r1 = _lu_solve_res(lu_a[ks], gev.ravel())
                sod, r2 = _lu_solve_res(lu_b[ks], god.ravel())
                rk, sh[ks] = max(r1, r2), _merge_mirror(
                    sev.reshape(gev.shape), sod.reshape(god.shape), 1
                )
            else:
                sh[ks], rk = _lu_solve_res(lu_a[ks], gk)
            rmax = max(rmax, rk / n_sym)
        sout = (
            np.fft.irfft(sh, n=n_sym, axis=0) if is_real_kern
            else np.fft.ifft(sh, axis=0)
        ).reshape(n_dof)
        return sout, float(rmax / max(float(np.max(np.abs(g_vec))), 1e-30))
    return _solve_fft
