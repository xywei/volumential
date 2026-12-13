# SPDX-License-Identifier: MIT
"""Zero-codegen radial derivative recurrence for Sumpy M2L translation precomputation.

For ``VolumeTaylor`` and ``LinearPDEConformingVolumeTaylor`` expansions of the
standard 2D/3D radially symmetric PDE kernels (Laplace, Helmholtz, Yukawa),
Sumpy's default ``multipole_to_local_precompute`` generates and compiles a large
symbolic Loopy kernel for each expansion order to evaluate scaled partial
derivatives :math:`r_{\\mathrm{scale}}^{|\\alpha|} \\partial^{\\alpha} G(\\mathbf{d})`
at every M2L translation-class displacement :math:`\\mathbf{d}`.

Because the kernel :math:`f(r)` satisfies the radial PDE
:math:`f''(r) + \\frac{D-1}{r} f'(r) - \\zeta f(r) = 0`, the scaled radial
sequence :math:`\\tilde{g}_n = r_{\\mathrm{scale}}^{2n} (\\frac{1}{r}\\frac{d}{dr})^n f(r)`
obeys a 2-term scalar recurrence, and the scaled multi-index derivatives
:math:`F_n(\\alpha) = r_{\\mathrm{scale}}^{|\\alpha| + 2n} \\partial^{\\alpha} g_n(\\mathbf{d})`
satisfy the exact separable 2-term recurrence

.. math::

    F_n(\\alpha + \\mathbf{e}_j)
    = \\tilde{d}_j F_{n+1}(\\alpha) + \\alpha_j F_{n+1}(\\alpha - \\mathbf{e}_j),
    \\qquad \\tilde{\\mathbf{d}} = \\mathbf{d} / r_{\\mathrm{scale}}.

Evaluating these recurrences directly in vectorized NumPy over the small set of
translation classes per level eliminates all symbolic M2L precompute codegen on
both CPU and GPU devices, then runs the FFT via ``scipy.fft`` (on CPU) or
``wrangler.run_opencl_fft`` (on GPU). Set
``VOLUMENTIAL_SUMPY_FAST_M2L_PRECOMPUTE=0`` to disable this path and fall back
to ``SumpyExpansionWrangler.multipole_to_local_precompute``.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Any

import numpy as np

from volumential.wranglers.sumpy_gemm_farfield import (
    _cpu_fast_enabled,
    _cpu_fft_workers,
    _is_stock_volume_taylor_local,
    _is_stock_volume_taylor_mpole,
)


def _fast_m2l_precompute_enabled() -> bool:
    """Return True iff the zero-codegen M2L precompute path is enabled."""
    raw = os.environ.get("VOLUMENTIAL_SUMPY_FAST_M2L_PRECOMPUTE")
    if raw is not None:
        return raw.strip().lower() not in ("0", "false", "no", "off")
    # Honor VOLUMENTIAL_SUMPY_CPU_FAST=0 when users/tests request stock Sumpy reference.
    raw_cpu = os.environ.get("VOLUMENTIAL_SUMPY_CPU_FAST")
    if raw_cpu is not None and raw_cpu.strip().lower() in ("0", "false", "no", "off"):
        return False
    return True


def _radial_derivative_sequence(
    knl,
    r: np.ndarray,
    rscale: float,
    max_order: int,
    kernel_extra_kwargs: dict[str, Any],
) -> np.ndarray | None:
    """Evaluate scaled radial sequence ``g_tilde[n] = rscale**(2n) * (1/r d/dr)^n f(r)``.

    Returns an array of shape ``(max_order + 1, n_cls)`` matching the base
    expression of *knl* (excluding ``get_global_scaling_const()``), or ``None``
    if *knl* is not a supported stock Laplace, Helmholtz, or Yukawa kernel.
    """
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel, YukawaKernel

    dim = knl.dim
    if dim not in (2, 3):
        return None

    r = np.asarray(r, dtype=np.float64)
    if r.size == 0 or not np.all(r > 0.0):
        return None

    r_tilde = r / rscale
    inv_r2 = 1.0 / (r_tilde * r_tilde)
    n_cls = r.shape[0]
    knl_type = type(knl)

    if knl_type is LaplaceKernel:
        g = np.empty((max_order + 1, n_cls), dtype=np.float64)
        if dim == 2:
            g[0] = np.log(r)
            if max_order >= 1:
                g[1] = inv_r2
                for n in range(1, max_order):
                    g[n + 1] = -(2.0 * n) * inv_r2 * g[n]
        else:
            g[0] = 1.0 / r
            for n in range(max_order):
                g[n + 1] = -(2.0 * n + 1.0) * inv_r2 * g[n]
        return g

    if knl_type is HelmholtzKernel:
        k_name = getattr(knl, "helmholtz_k_name", "k")
        if k_name not in kernel_extra_kwargs:
            return None
        k_val = complex(kernel_extra_kwargs[k_name])
        if not np.isfinite(k_val) or k_val == 0:
            return None
        kr_s = k_val * rscale
        kr = k_val * r
        g = np.empty((max_order + 1, n_cls), dtype=np.complex128)
        if dim == 2:
            import scipy.special as sp

            g[0] = sp.hankel1(0, kr)
            if max_order >= 1:
                g[1] = -(kr_s / r_tilde) * sp.hankel1(1, kr)
                zeta_s = -(kr_s * kr_s)
                for n in range(max_order - 1):
                    g[n + 2] = -((2.0 * n + 2.0) * g[n + 1] - zeta_s * g[n]) * inv_r2
        else:
            alpha = 1j * k_val
            alpha_s = alpha * rscale
            g[0] = np.exp(alpha * r) / r
            if max_order >= 1:
                g[1] = (alpha_s * r_tilde - 1.0) * inv_r2 * g[0]
                zeta_s = alpha_s * alpha_s
                for n in range(max_order - 1):
                    g[n + 2] = -((2.0 * n + 3.0) * g[n + 1] - zeta_s * g[n]) * inv_r2
        return g

    if knl_type is YukawaKernel:
        lam_name = getattr(knl, "yukawa_lambda_name", "lam")
        if lam_name not in kernel_extra_kwargs:
            return None
        lam_raw = kernel_extra_kwargs[lam_name]
        lam_c = complex(lam_raw)
        if not np.isfinite(lam_c) or lam_c == 0:
            return None
        is_real_lam = abs(lam_c.imag) == 0.0
        lam_s = lam_c * rscale
        if dim == 2:
            import scipy.special as sp

            # Sumpy YukawaKernel(2) expression is Hankel1(0, I * lam * r) = (-2j/pi) * K_0(lam * r).
            g = np.empty((max_order + 1, n_cls), dtype=np.complex128)
            if is_real_lam and lam_c.real > 0.0:
                lam_f = float(lam_c.real)
                scale_c = -2j / math.pi
                g[0] = scale_c * sp.kn(0, lam_f * r)
                if max_order >= 1:
                    g[1] = (-scale_c) * (lam_f * rscale / r_tilde) * sp.kn(1, lam_f * r)
            else:
                z = 1j * lam_c * r
                g[0] = sp.hankel1(0, z)
                if max_order >= 1:
                    g[1] = -(1j * lam_s / r_tilde) * sp.hankel1(1, z)
            if max_order >= 2:
                zeta_s = lam_s * lam_s
                for n in range(max_order - 1):
                    g[n + 2] = -((2.0 * n + 2.0) * g[n + 1] - zeta_s * g[n]) * inv_r2
            return g

        # 3D Yukawa: exp(-lam * r) / r
        if is_real_lam:
            lam_f = float(lam_c.real)
            alpha_f = -lam_f
            alpha_sf = alpha_f * rscale
            g = np.empty((max_order + 1, n_cls), dtype=np.float64)
            g[0] = np.exp(alpha_f * r) / r
            if max_order >= 1:
                g[1] = (alpha_sf * r_tilde - 1.0) * inv_r2 * g[0]
                zeta_sf = alpha_sf * alpha_sf
                for n in range(max_order - 1):
                    g[n + 2] = -((2.0 * n + 3.0) * g[n + 1] - zeta_sf * g[n]) * inv_r2
            return g

        alpha_c = -lam_c
        alpha_sc = alpha_c * rscale
        g = np.empty((max_order + 1, n_cls), dtype=np.complex128)
        g[0] = np.exp(alpha_c * r) / r
        if max_order >= 1:
            g[1] = (alpha_sc * r_tilde - 1.0) * inv_r2 * g[0]
            zeta_sc = alpha_sc * alpha_sc
            for n in range(max_order - 1):
                g[n + 2] = -((2.0 * n + 3.0) * g[n + 1] - zeta_sc * g[n]) * inv_r2
        return g

    return None


def _eval_needed_derivatives(
    g: np.ndarray,
    d_tilde: np.ndarray,
    needed_terms: list[tuple[int, ...]],
) -> np.ndarray:
    """Evaluate ``rscale**|alpha| * d^alpha f(d)`` for every ``alpha`` in *needed_terms*.

    Uses the exact 2-term separable recurrence along axes ordered from shortest
    maximum degree to longest maximum degree, trimming the radial index depth
    at every prefix to the exact maximum remaining derivative order.
    """
    dim = d_tilde.shape[0]
    n_cls = d_tilde.shape[1]
    n_terms = len(needed_terms)
    out = np.empty((n_cls, n_terms), dtype=g.dtype)
    if n_terms == 0:
        return out

    # Process shortest axes first so intermediate prefix tables stay minimal.
    ax_order = sorted(range(dim), key=lambda a: max(mi[a] for mi in needed_terms))
    reordered = [tuple(mi[a] for a in ax_order) for mi in needed_terms]

    # Precompute, for each stage prefix, the max next index and max remaining sum.
    stage_next_max: list[dict[tuple[int, ...], int]] = [defaultdict(int) for _ in range(dim - 1)]
    stage_rem_max: list[dict[tuple[int, ...], int]] = [defaultdict(int) for _ in range(dim - 1)]
    last_groups: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)

    for col, rmi in enumerate(reordered):
        for s in range(dim - 1):
            pref = rmi[:s]
            next_k = rmi[s]
            if next_k > stage_next_max[s][pref]:
                stage_next_max[s][pref] = next_k
            pref_ext = rmi[: s + 1]
            rem = sum(rmi[s + 1 :])
            if rem > stage_rem_max[s][pref_ext]:
                stage_rem_max[s][pref_ext] = rem
        last_groups[rmi[:-1]].append((rmi[-1], col))

    # Build prefix slices along axes ax_order[0 .. dim-2].
    cur: dict[tuple[int, ...], np.ndarray] = {(): g}
    for s in range(dim - 1):
        da = d_tilde[ax_order[s]]
        nxt_cur: dict[tuple[int, ...], np.ndarray] = {}
        rem_map = stage_rem_max[s]
        for pref, arr in cur.items():
            k_max = stage_next_max[s].get(pref, -1)
            if k_max < 0:
                continue
            # Need radial orders up to max_{j >= k} (rem(pref + (j,)) + (j - k))
            need_len = [0] * (k_max + 1)
            for k in range(k_max, -1, -1):
                req = rem_map.get(pref + (k,), -1) + 1
                if k < k_max:
                    req = max(req, need_len[k + 1] + 1)
                need_len[k] = req

            prev = arr[: need_len[0]]
            if (pref + (0,)) in rem_map:
                nxt_cur[pref + (0,)] = prev[: rem_map[pref + (0,)] + 1]
            prev2: np.ndarray | None = None
            for k in range(1, k_max + 1):
                L = need_len[k]
                if k == 1:
                    step = da * prev[1 : L + 1]
                else:
                    assert prev2 is not None
                    step = da * prev[1 : L + 1] + (k - 1) * prev2[1 : L + 1]
                if (pref + (k,)) in rem_map:
                    nxt_cur[pref + (k,)] = step[: rem_map[pref + (k,)] + 1]
                prev2, prev = prev, step
        cur = nxt_cur

    # Sweep the longest axis with rolling buffers, emitting only F_0(alpha).
    da_last = d_tilde[ax_order[-1]]
    for pref, entries in last_groups.items():
        k_to_col = dict(entries)
        k_max = max(k_to_col)
        prev = cur[pref][: k_max + 1]
        col0 = k_to_col.get(0)
        if col0 is not None:
            out[:, col0] = prev[0]
        prev2 = None
        for k in range(1, k_max + 1):
            L = k_max - k + 1
            if k == 1:
                step = da_last * prev[1 : L + 1]
            else:
                assert prev2 is not None
                step = da_last * prev[1 : L + 1] + (k - 1) * prev2[1 : L + 1]
            col_k = k_to_col.get(k)
            if col_k is not None:
                out[:, col_k] = step[0]
            prev2, prev = prev, step

    return out


def multipole_to_local_precompute_fast(wrangler):
    """Precompute M2L translation-class data without symbolic codegen, or return ``None``.

    Supports ``VolumeTaylorM2LWithFFT`` and ``VolumeTaylorM2LWithPreprocessedMultipoles``
    for stock 2D/3D ``LaplaceKernel``, ``HelmholtzKernel``, and ``YukawaKernel``
    expansions on both CPU and GPU OpenCL devices.
    """
    if not _fast_m2l_precompute_enabled():
        return None
    if not getattr(wrangler, "supports_translation_classes", False):
        return None

    from sumpy.expansion.m2l import (
        VolumeTaylorM2LWithFFT,
        VolumeTaylorM2LWithPreprocessedMultipoles,
    )

    m2l_tr = wrangler.tree_indep.m2l_translation
    if type(m2l_tr) not in (VolumeTaylorM2LWithFFT, VolumeTaylorM2LWithPreprocessedMultipoles):
        return None

    actx = wrangler.tree_indep._setup_actx
    queue = wrangler.queue
    data_zeros = wrangler.m2l_translation_classes_dependent_data_zeros(actx)
    data = wrangler.translation_classes_data
    tr_vecs_h = np.asarray(
        data.from_sep_siblings_translation_class_to_distance_vector.get(queue),
        dtype=np.float64,
    )
    extra_kwargs = dict(wrangler.kernel_extra_kwargs or {})
    use_fft = bool(m2l_tr.use_fft)
    use_cpu_scipy_fft = (
        use_fft
        and _cpu_fast_enabled(wrangler)
        and os.environ.get("SUMPY_FFT_BACKEND", "").strip().lower() != "pyvkfft"
    )
    if use_cpu_scipy_fft:
        import scipy.fft

        workers = _cpu_fft_workers()
    else:
        workers = 1

    # Validate every non-empty level up front before allocating/computing outputs.
    level_specs = []
    for lev in range(wrangler.tree.nlevels):
        tr_start, data_view = wrangler.m2l_translation_classes_dependent_data_view(data_zeros, lev)
        n_tr_cls = int(data_view.shape[0])
        if n_tr_cls == 0:
            level_specs.append((lev, tr_start, data_view, None))
            continue

        order = wrangler.level_orders[lev]
        src_expn = wrangler.tree_indep.multipole_expansion(order)
        tgt_expn = wrangler.tree_indep.local_expansion(order)
        if not (
            _is_stock_volume_taylor_mpole(src_expn)
            and _is_stock_volume_taylor_local(tgt_expn)
        ):
            return None
        if src_expn.kernel != tgt_expn.kernel:
            return None

        src_rscale = float(wrangler.level_to_rscale(lev))
        rscale_eff = src_rscale if getattr(tgt_expn, "use_rscale", True) else 1.0

        circ_mis, needed_terms, _ = m2l_tr._translation_classes_dependent_data_mis(
            tgt_expn, src_expn
        )
        n_circ = len(circ_mis)
        if int(data_view.shape[1]) != n_circ:
            return None

        dvec = tr_vecs_h[:, tr_start : tr_start + n_tr_cls]
        r = np.linalg.norm(dvec, axis=0)
        max_order = max((sum(mi) for mi in needed_terms), default=0)
        g = _radial_derivative_sequence(src_expn.kernel, r, rscale_eff, max_order, extra_kwargs)
        if g is None:
            return None

        level_specs.append(
            (lev, tr_start, data_view, (g, dvec / rscale_eff, circ_mis, list(needed_terms)))
        )

    out_dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
    is_out_complex = np.issubdtype(out_dtype, np.complexfloating)
    result = []
    for _lev, _tr_start, data_view, payload in level_specs:
        if payload is None:
            result.append(actx.freeze(actx.np.zeros_like(data_view)))
            continue

        g, d_tilde, circ_mis, needed_terms = payload
        n_tr_cls, n_circ = int(data_view.shape[0]), len(circ_mis)
        needed_vals = _eval_needed_derivatives(g, d_tilde, needed_terms)
        if not is_out_complex and np.iscomplexobj(needed_vals):
            if np.max(np.abs(needed_vals.imag)) > 1e-13 * max(
                1.0, float(np.max(np.abs(needed_vals.real)))
            ):
                return None
            needed_vals = needed_vals.real

        circ_ident_to_idx = {mi: i for i, mi in enumerate(circ_mis)}
        needed_cols = np.array([circ_ident_to_idx[mi] for mi in needed_terms], dtype=np.intp)
        out_cols = (n_circ - 1) - needed_cols if use_fft else needed_cols

        data_h = np.zeros((n_tr_cls, n_circ), dtype=out_dtype)
        data_h[:, out_cols] = needed_vals

        if use_cpu_scipy_fft:
            fft_h = np.ascontiguousarray(
                scipy.fft.fft(data_h, axis=-1, workers=workers), dtype=out_dtype
            )
            arr_dev = actx.from_numpy(fft_h)
        elif use_fft:
            arr_dev = actx.from_numpy(data_h)
            arr_dev = wrangler.run_opencl_fft(actx, arr_dev, inverse=False, wait_for=None)
        else:
            arr_dev = actx.from_numpy(data_h)

        result.append(actx.freeze(arr_dev))

    return result
