# SPDX-License-Identifier: MIT
"""Duffy radial table-building implementations (scalar and batched Loopty)."""

from __future__ import annotations

import numbers
import sys
import time
import warnings
from collections.abc import Mapping
from itertools import permutations, product
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    pass

import volumential.tables.duffy as squad
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.tables.orbits import canonicalize_entries
from volumential.tables.table._duffy_kernels import (
    _compile_duffy_quad_accum_native_c,
    _get_duffy_kernel_evaluator,
    duffy_quad_accum_schedule,
)
from volumential.tables.table._helpers import (
    _DUFFY_CHUNK_MAX_EVALS,
    _DUFFY_PROGRESS_STAGES,
    DUFFY_NO_FALLBACK_ENV_VAR,
    DUFFY_ROW_SUM_WARN_TOL,
    DuffyBuildConfig,
    _duffy_fallback_is_disabled,
    _is_sumpy_kernel_like,
    _kernel_uses_target_minus_source_displacement,
    _require_integrable_duffy_kernel,
    _resolve_table_attr,
    logger,
    sumpy_kernel_to_lambda,
)


def compute_table_entry_duffy_radial_impl(
    self,
    entry_id,
    radial_rule="tanh-sinh-fast",
    deg_theta=20,
    radial_quad_order=61,
    mp_dps=50,
):
    """Compute one near-field table entry via scalar Duffy-radial quadrature."""
    if self.kernel_func is None:
        if self.integral_knl is None:
            raise ValueError(
                "scalar DuffyRadial quadrature requires kernel_func or sumpy_kernel"
            )
        try:
            self.kernel_func = _resolve_table_attr(
                "sumpy_kernel_to_lambda", sumpy_kernel_to_lambda
            )(self.integral_knl)
        except Exception as exc:
            raise RuntimeError(
                "failed to derive kernel_func from sumpy_kernel for scalar "
                "DuffyRadial quadrature"
            ) from exc

    kfunc = self.kernel_func
    info = self.decode_index(entry_id)
    mode = self.get_mode(info["source_mode_index"])
    tgt = self.find_target_point(info["target_point_index"], info["case_index"])
    t_minus_s = _kernel_uses_target_minus_source_displacement(self.integral_knl)

    def integrand(*coords):
        shifted = [
            (tgt[i] - coords[i]) if t_minus_s else (coords[i] - tgt[i])
            for i in range(self.dim)
        ]
        return mode(*coords) * kfunc(*shifted)

    if self.dim == 2:
        integral, _ = squad.box_quad_duffy_radial(
            func=integrand,
            a=0,
            b=self.source_box_extent,
            c=0,
            d=self.source_box_extent,
            singular_point=tgt,
            args=(),
            radial_rule=radial_rule,
            deg_theta=deg_theta,
            radial_quad_order=radial_quad_order,
            mp_dps=mp_dps,
        )
    else:
        integral, _ = squad.box_quad_duffy_radial_nd(
            func=integrand,
            bounds=[(0.0, self.source_box_extent)] * self.dim,
            singular_point=tgt,
            args=(),
            radial_rule=radial_rule,
            deg_regular=deg_theta,
            radial_quad_order=radial_quad_order,
            mp_dps=mp_dps,
        )
    return (entry_id, integral)


def _extract_integral_kernel_runtime_kwargs_impl(self, kwargs):
    get_args = (
        getattr(self.integral_knl, "get_args", None)
        if self.integral_knl is not None
        else None
    )
    if get_args is None:
        return {}
    kernel_kwargs, required = {}, []
    for karg in get_args():
        name = getattr(getattr(karg, "loopy_arg", None), "name", None)
        if not name:
            continue
        required.append(name)
        if name in kwargs:
            val = kwargs[name]
            if not isinstance(val, numbers.Number) or not np.isfinite(val):
                raise TypeError(
                    f"Invalid kernel parameter value for DuffyRadial table build: "
                    f"{name}={val!r} (expected finite numeric scalar)"
                )
            kernel_kwargs[name] = val

    def _real_scalar(name, val):
        if isinstance(val, np.ndarray):
            flat = val.ravel()
            if flat.size != 1:
                raise TypeError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {name} has {flat.size} entries (expected scalar)"
                )
            val = flat[0]
        if not isinstance(val, numbers.Number):
            raise TypeError(
                f"Invalid directional source parameter value for DuffyRadial "
                f"table build: {name}={val!r} (expected numeric scalar)"
            )
        vc = np.complex128(val)
        if not np.isfinite(vc) or not np.isclose(np.imag(vc), 0.0):
            raise TypeError(
                f"Invalid directional source parameter value for DuffyRadial "
                f"table build: {name}={val!r} (expected finite real scalar)"
            )
        return float(np.real(vc))

    for dname in self._directional_source_names():
        cnames = [f"{dname}{ax}" for ax in range(self.dim)]
        has_vec, has_comps = dname in kwargs, [n in kwargs for n in cnames]
        if has_vec and any(has_comps):
            raise TypeError(
                "Directional source parameters for DuffyRadial table build are "
                f"ambiguous for {dname!r}; provide either {dname!r} or "
                "component-wise entries, not both"
            )
        if has_vec:
            raw = np.asarray(kwargs[dname])
            if np.iscomplexobj(raw):
                imag = np.imag(np.asarray(raw, dtype=np.complex128)).ravel()
                if imag.size and not np.all(np.isclose(imag, 0.0)):
                    raise TypeError(
                        "Invalid directional source parameter value for "
                        "DuffyRadial "
                        f"table build: {dname!r} must be real"
                    )
                raw = np.real(raw)
            vec = np.asarray(raw, dtype=np.float64).ravel()
            if vec.size != self.dim:
                raise ValueError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {dname!r} must have length {self.dim}, "
                    f"got {vec.size}"
                )
            if not np.all(np.isfinite(vec)):
                raise TypeError(
                    f"Invalid directional source parameter value for DuffyRadial "
                    f"table build: {dname!r} must contain finite values"
                )
            for ax, cname in enumerate(cnames):
                kernel_kwargs[cname] = float(vec[ax])
        elif all(has_comps):
            for cname in cnames:
                kernel_kwargs[cname] = _real_scalar(cname, kwargs[cname])
        else:
            missing_c = [
                n for ok, n in zip(has_comps, cnames, strict=True) if not ok
            ]
            raise ValueError(
                f"Missing directional source parameter value(s) for DuffyRadial "
                f"table build: {', '.join(missing_c)}"
            )

    missing = sorted(n for n in required if n not in kernel_kwargs)
    if missing:
        raise ValueError(
            "Missing required kernel parameter value(s) for DuffyRadial table "
            f"build: {', '.join(missing)}"
        )
    return kernel_kwargs


def _get_duffy_radial_node_data_impl(
    self, radial_rule, regular_quad_order, radial_quad_order, mp_dps
):
    dt, dim = self._get_geom_dtype(), self.dim
    if dim == 1:
        reg_n, reg_w = np.zeros((1, 0), dtype=dt), np.ones(1, dtype=dt)
    else:
        rn, rw = squad._duffy_regular_nodes_weights(dim - 1, regular_quad_order)
        reg_n, reg_w = np.asarray(rn, dtype=dt), np.asarray(rw, dtype=dt)
    rho_n, rho_w = squad._duffy_radial_nodes_weights(
        radial_rule, radial_quad_order, mp_dps
    )
    rho_n, rho_w = np.asarray(rho_n, dtype=dt), np.asarray(rho_w, dtype=dt)

    sign_vecs = np.asarray(list(product((-1.0, 1.0), repeat=dim)), dtype=dt)
    axis_perms = list(permutations(range(dim)))
    n_reg, n_rho = len(reg_w), len(rho_w)
    n_cone = n_reg * n_rho

    u_ord = np.empty((dim, n_reg, n_rho), dtype=dt)
    u_ord[0] = rho_n[None, :]
    for k in range(1, dim):
        u_ord[k] = u_ord[k - 1] * reg_n[:, k - 1 : k]
    u_ord = u_ord.reshape(dim, n_cone)

    jac = (rho_n[None, :] ** (dim - 1)) * (reg_w[:, None] * rho_w[None, :])
    for k in range(1, dim - 1):
        jac = jac * (reg_n[:, k - 1 : k] ** (dim - 1 - k))
    jac = jac.reshape(n_cone)

    n_perms, n_signs = len(axis_perms), len(sign_vecs)
    u_perms = np.empty((dim, n_perms, n_cone), dtype=dt)
    for ip, perm in enumerate(axis_perms):
        for k, ax in enumerate(perm):
            u_perms[ax, ip] = u_ord[k]
    u_per_sign = u_perms.reshape(dim, n_perms * n_cone)
    return {
        "n_nodes": n_signs * n_perms * n_cone,
        "node_u": np.ascontiguousarray(np.tile(u_per_sign, (1, n_signs)), dtype=dt),
        "node_sign": np.ascontiguousarray(
            np.repeat(sign_vecs.T, n_perms * n_cone, axis=1), dtype=dt
        ),
        "node_jac_base": np.ascontiguousarray(
            np.tile(jac, n_signs * n_perms), dtype=dt
        ),
        "n_cone_nodes": n_perms * n_cone,
        "cone_u": np.ascontiguousarray(u_per_sign, dtype=dt),
        "cone_jac_base": np.ascontiguousarray(np.tile(jac, n_perms), dtype=dt),
        "sign_vectors": sign_vecs,
    }


def _batched_duffy_values_for_local_indices_impl(
    self,
    queue,
    invariant_info,
    local_entry_indices,
    radial_rule,
    regular_quad_order,
    radial_quad_order,
    mp_dps,
    kernel_kwargs=None,
):
    from loopty import Rows

    from volumential._runtime.native_c_backend import native_c_available

    idx = np.asarray(local_entry_indices, dtype=np.int64)
    if idx.size == 0:
        return np.empty(0, dtype=self.dtype)
    nd = self._get_duffy_radial_node_data(
        radial_rule, regular_quad_order, radial_quad_order, mp_dps
    )
    dt = np.dtype(self._get_geom_dtype())
    acc_dt = np.dtype(self._get_batched_accumulation_dtype())
    cases = invariant_info["case_indices"][idx]
    tpts = invariant_info["target_point_indices"][idx]
    mode_axes = invariant_info["mode_axes"][idx]

    tgt_keys = cases.astype(np.int64) * np.int64(self.n_q_points) + tpts.astype(
        np.int64
    )
    order = np.argsort(tgt_keys, kind="stable")
    skeys = tgt_keys[order]
    tgt_mode_starts = np.flatnonzero(
        np.concatenate(([True], skeys[1:] != skeys[:-1], [True]))
    ).astype(np.int32)
    first = order[tgt_mode_starts[:-1]]
    target_points = np.ascontiguousarray(
        self._get_case_target_points()[:, cases[first], tpts[first]], dtype=dt
    )
    decomp = np.ascontiguousarray(
        np.clip(target_points, 0.0, self.source_box_extent), dtype=dt
    )
    extent = dt.type(self.source_box_extent)
    svecs = nd["sign_vectors"]
    lens_all = np.where(
        svecs[None, :, :] < 0, decomp.T[:, None, :], extent - decomp.T[:, None, :]
    )
    active_orth = np.all(lens_all > 0, axis=2)
    tgt_orth_starts = np.zeros(len(tgt_mode_starts), dtype=np.int32)
    tgt_orth_starts[1:] = np.cumsum(
        np.sum(active_orth, axis=1, dtype=np.int32), dtype=np.int32
    )
    ti, si = np.nonzero(active_orth)
    xi, bw = self._get_barycentric_data()
    xi = np.ascontiguousarray(xi, dtype=dt)
    bw = np.ascontiguousarray(bw, dtype=dt)
    interp_tol = dt.type(8.0 * np.finfo(dt).eps * float(self.source_box_extent))

    orth_signs_all = np.ascontiguousarray(svecs[si].T, dtype=dt)
    orth_lens_all = np.ascontiguousarray(lens_all[ti, si].T, dtype=dt)
    cone_u = np.ascontiguousarray(nd["cone_u"], dtype=dt)
    cone_jac = np.ascontiguousarray(nd["cone_jac_base"], dtype=dt)
    mode_i_sorted = np.ascontiguousarray(mode_axes[order].T, dtype=np.int32)

    n_targets = len(tgt_mode_starts) - 1
    n_nodes = int(cone_u.shape[1])
    t_minus_s = _kernel_uses_target_minus_source_displacement(self.integral_knl)
    kfunc = _get_duffy_kernel_evaluator(self.integral_knl, self.dim, kernel_kwargs)

    # Prefer Loopty Native-C on CPU/host; fall back to OpenCL on non-CPU queues
    # or native NumPy if no C compiler is present.
    cl_mod = sys.modules.get("pyopencl")
    is_cl_queue = (
        cl_mod is not None
        and hasattr(cl_mod, "CommandQueue")
        and isinstance(queue, cl_mod.CommandQueue)
    )
    is_gpu_cl = (
        cl_mod is not None
        and is_cl_queue
        and hasattr(queue, "device")
        and not bool(queue.device.type & cl_mod.device_type.CPU)
    )
    use_native_c = native_c_available() and not is_gpu_cl
    use_opencl = (not use_native_c) and is_cl_queue
    if use_native_c:
        knl_exec = _resolve_table_attr(
            "_compile_duffy_quad_accum_native_c", _compile_duffy_quad_accum_native_c
        )(self.dim, self.quad_order, dt.str, acc_dt.str)
        sched_ocl = None
    elif use_opencl:
        knl_exec = None
        sched_ocl = duffy_quad_accum_schedule(
            self.dim, self.quad_order, dt.str, acc_dt.str, target="opencl"
        )
    else:
        knl_exec = None
        sched_ocl = duffy_quad_accum_schedule(
            self.dim, self.quad_order, dt.str, acc_dt.str, target="c"
        )

    out_sorted = np.empty(int(idx.size), dtype=acc_dt)
    max_orth_per_chunk = max(1, _DUFFY_CHUNK_MAX_EVALS // max(1, n_nodes))
    t_beg = 0
    while t_beg < n_targets:
        t_end = t_beg + 1
        while t_end < n_targets and (
            int(tgt_orth_starts[t_end + 1]) - int(tgt_orth_starts[t_beg])
            <= max_orth_per_chunk
        ):
            t_end += 1

        o_beg = int(tgt_orth_starts[t_beg])
        o_end = int(tgt_orth_starts[t_end])
        m_beg = int(tgt_mode_starts[t_beg])
        m_end = int(tgt_mode_starts[t_end])
        n_orth_c = o_end - o_beg
        n_entries_c = m_end - m_beg

        if n_orth_c == 0:
            out_sorted[m_beg:m_end] = 0
            t_beg = t_end
            continue

        orth_off = np.ascontiguousarray(
            tgt_orth_starts[t_beg : t_end + 1] - o_beg, dtype=np.int64
        )
        mode_off = np.ascontiguousarray(
            tgt_mode_starts[t_beg : t_end + 1] - m_beg, dtype=np.int64
        )
        orth_ids_vals = np.arange(n_orth_c, dtype=np.int32)
        orth_signs_c = orth_signs_all[:, o_beg:o_end]
        orth_lens_c = orth_lens_all[:, o_beg:o_end]
        ti_c = ti[o_beg:o_end] - t_beg

        # Evaluate the symbolic sumpy kernel on active quadrature displacements.
        orth_vol = np.prod(orth_lens_c, axis=0)
        disp_axes = []
        r2 = np.zeros((n_orth_c, n_nodes), dtype=dt)
        for ax in range(self.dim):
            q_ax = (
                decomp[ax, t_beg + ti_c, None]
                + (orth_signs_c[ax] * orth_lens_c[ax])[:, None] * cone_u[ax, None, :]
            )
            tp_ax = target_points[ax, t_beg + ti_c, None]
            d_ax = (tp_ax - q_ax) if t_minus_s else (q_ax - tp_ax)
            disp_axes.append(d_ax)
            r2 += d_ax * d_ax
        active = r2 > 0
        kw_chunk = np.zeros((n_orth_c, n_nodes), dtype=acc_dt)
        if np.any(active):
            raw_k = kfunc(*(d_ax[active] for d_ax in disp_axes))
            kvals = np.broadcast_to(
                np.asarray(raw_k), (int(np.count_nonzero(active)),)
            )
            if np.issubdtype(acc_dt, np.floating) and np.iscomplexobj(kvals):
                imag_max = float(np.max(np.abs(np.imag(kvals))))
                real_scale = max(1.0, float(np.max(np.abs(np.real(kvals)))))
                if imag_max > 256.0 * np.finfo(np.float64).eps * real_scale:
                    raise RuntimeError(
                        f"Batched DuffyRadial kernel produced complex values "
                        f"(max imag {imag_max:.3e}) for real dtype {acc_dt}"
                    )
                kvals = np.real(kvals)
            w_all = orth_vol[:, None] * cone_jac[None, :]
            kw_chunk[active] = kvals.astype(acc_dt, copy=False) * w_all[active]

        is_complex_acc = acc_dt.kind == "c"
        if is_complex_acc:
            real_acc_dt = np.real(np.empty(0, dtype=acc_dt)).dtype
            res_re = np.empty(n_entries_c, dtype=real_acc_dt)
            res_im = np.empty(n_entries_c, dtype=real_acc_dt)
            call_kw = {
                "orth_ids": Rows(orth_ids_vals, offsets=orth_off),
                "kw_re": np.ascontiguousarray(kw_chunk.real, dtype=real_acc_dt),
                "kw_im": np.ascontiguousarray(kw_chunk.imag, dtype=real_acc_dt),
                "result_re": Rows(res_re, offsets=mode_off),
                "result_im": Rows(res_im, offsets=mode_off),
            }
        else:
            res_chunk = np.empty(n_entries_c, dtype=acc_dt)
            call_kw = {
                "orth_ids": Rows(orth_ids_vals, offsets=orth_off),
                "kw": np.ascontiguousarray(kw_chunk, dtype=acc_dt),
                "result": Rows(res_chunk, offsets=mode_off),
            }
        if self.quad_order > 1:
            call_kw.update(
                {
                    "interp_nodes": xi,
                    "bary_w": bw,
                    "interp_tol": interp_tol,
                }
            )
            for ax in range(self.dim):
                call_kw[f"decomp_{ax}"] = np.ascontiguousarray(
                    decomp[ax, t_beg:t_end], dtype=dt
                )
                call_kw[f"orth_s{ax}"] = np.ascontiguousarray(
                    orth_signs_c[ax], dtype=dt
                )
                call_kw[f"orth_l{ax}"] = np.ascontiguousarray(
                    orth_lens_c[ax], dtype=dt
                )
                call_kw[f"cone_u{ax}"] = np.ascontiguousarray(cone_u[ax], dtype=dt)
                call_kw[f"mode_i{ax}"] = Rows(
                    np.ascontiguousarray(
                        mode_i_sorted[ax, m_beg:m_end], dtype=np.int32
                    ),
                    offsets=mode_off,
                )

        if knl_exec is not None:
            knl_exec(**call_kw)
            if is_complex_acc:
                res_chunk = res_re + 1j * res_im
        elif use_opencl and sched_ocl is not None:
            try:
                import pyopencl.array as cla
            except ImportError as exc:
                raise ImportError(
                    "Install volumential[gpu] for OpenCL support "
                    "(optional dependency 'pyopencl' is not installed)."
                ) from exc

            cl_kw = {}
            for k_arg, v_arg in call_kw.items():
                if isinstance(v_arg, Rows):
                    cl_kw[k_arg] = Rows(
                        cla.to_device(queue, v_arg.values),
                        offsets=cla.to_device(queue, v_arg.offsets),
                    )
                elif isinstance(v_arg, np.ndarray):
                    cl_kw[k_arg] = cla.to_device(queue, v_arg)
                else:
                    cl_kw[k_arg] = v_arg
            sched_ocl.launch(queue, **cl_kw)
            if is_complex_acc:
                res_chunk = cl_kw["result_re"].values.get(queue) + 1j * cl_kw[
                    "result_im"
                ].values.get(queue)
            else:
                res_chunk = cl_kw["result"].values.get(queue)
        else:
            assert sched_ocl is not None
            if is_complex_acc:
                # Direct NumPy fallback invokes the unsplit @kernel.
                np_kw = {
                    k_arg: v_arg
                    for k_arg, v_arg in call_kw.items()
                    if k_arg not in ("kw_re", "kw_im", "result_re", "result_im")
                }
                res_chunk = np.empty(n_entries_c, dtype=acc_dt)
                np_kw["kw"] = np.ascontiguousarray(kw_chunk, dtype=acc_dt)
                np_kw["result"] = Rows(res_chunk, offsets=mode_off)
                sched_ocl.kernel(**np_kw)
            else:
                sched_ocl.kernel(**call_kw)

        out_sorted[m_beg:m_end] = res_chunk
        t_beg = t_end

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return self._entry_values_in_table_dtype(out, "Batched DuffyRadial kernel")


def build_table_via_duffy_radial_batched_impl(
    self,
    queue,
    radial_rule="tanh-sinh-fast",
    deg_theta=20,
    radial_quad_order=61,
    mp_dps=50,
    kernel_kwargs=None,
):
    """Populate this table via the target-grouped batched Duffy-radial kernel."""
    _require_integrable_duffy_kernel(self.integral_knl)
    t0 = time.perf_counter()
    if self.dim not in (1, 2, 3):
        raise NotImplementedError(
            "batched DuffyRadial path currently supports dimensions 1-3"
        )
    if self.integral_knl is None:
        raise ValueError("batched DuffyRadial path requires integral_knl")
    if not _is_sumpy_kernel_like(self.integral_knl):
        raise TypeError(
            "batched DuffyRadial path requires a sumpy-like integral_knl "
            "with get_expression/get_global_scaling_const"
        )
    if radial_rule == "adaptive":
        raise ValueError("batched DuffyRadial path does not support adaptive rule")

    t_inv0 = time.perf_counter()
    inv_info = self._get_invariant_entry_info()
    t_inv1 = time.perf_counter()
    inv_ids = inv_info["entry_ids"]
    n_entries = len(inv_ids)
    if n_entries == 0:
        self._record_build_routing("batched")
        self.is_built = True
        self._progress_step(_DUFFY_PROGRESS_STAGES)
        self.last_duffy_build_timings = {
            "invariant_info_s": t_inv1 - t_inv0,
            "quadrature_s": 0.0,
            "scatter_s": 0.0,
            "total_s": time.perf_counter() - t0,
            "n_entries": 0,
        }
        return

    t_q0 = time.perf_counter()
    host_vals = self._batched_duffy_values_for_local_indices(
        queue,
        inv_info,
        np.arange(n_entries, dtype=np.int64),
        radial_rule,
        deg_theta,
        radial_quad_order,
        mp_dps,
        kernel_kwargs=kernel_kwargs,
    )
    t_q1 = time.perf_counter()
    self._progress_step()
    t_s0 = time.perf_counter()
    self.set_reduced_table_data(inv_ids, host_vals)
    t_s1 = time.perf_counter()
    self._progress_step(2)
    self._record_build_routing("batched")
    self.is_built = True
    self.last_duffy_build_timings = {
        "invariant_info_s": t_inv1 - t_inv0,
        "quadrature_s": t_q1 - t_q0,
        "scatter_s": t_s1 - t_s0,
        "symmetry_fill_s": 0.0,
        "total_s": time.perf_counter() - t0,
        "n_entries": int(n_entries),
    }


def build_normalizer_table_impl(self, pb=None):
    """Build mode integrals on ``[0, source_box_extent]**2`` for 2D log kernels."""
    assert self.dim == 2
    rn, rw = np.polynomial.legendre.leggauss(self.quad_order)
    pts = 0.5 * self.source_box_extent * (rn + 1.0)
    wts = 0.5 * self.source_box_extent * rw
    xi = np.asarray(
        [p[1] for p in self.q_points[: self.quad_order]], dtype=np.float64
    )
    tol = 1024 * np.finfo(np.float64).eps * max(1.0, self.source_box_extent)
    if np.allclose(xi, pts, atol=tol, rtol=0.0):
        w1d = wts.astype(self.dtype)
    else:
        bw = barycentric_lagrange_weights(xi)
        w1d = np.array(
            [
                np.dot(wts, evaluate_lagrange_basis_1d(xi, k, pts, weights=bw))
                for k in range(self.quad_order)
            ],
            dtype=self.dtype,
        )
    self.mode_normalizers[:] = np.multiply.outer(w1d, w1d).reshape(-1)
    if pb is not None:
        pb.progress(self.n_q_points)


def _build_table_via_duffy_radial_scalar_impl(
    self,
    radial_rule,
    deg_theta,
    radial_quad_order,
    mp_dps,
    kernel_kwargs=None,
):
    reset = bool(kernel_kwargs) and self.integral_knl is not None
    prev_fn = self.kernel_func
    if reset:
        self.kernel_func = _resolve_table_attr(
            "sumpy_kernel_to_lambda", sumpy_kernel_to_lambda
        )(self.integral_knl, fallback_dim=self.dim, parameter_values=kernel_kwargs)
    try:
        t0 = time.perf_counter()
        inv_ids = [int(e) for e in self._get_invariant_entry_info()["entry_ids"]]
        t_inv = time.perf_counter()
        self._progress_step()
        vals = self._entry_values_in_table_dtype(
            [
                self.compute_table_entry_duffy_radial(
                    e,
                    radial_rule=radial_rule,
                    deg_theta=deg_theta,
                    radial_quad_order=radial_quad_order,
                    mp_dps=mp_dps,
                )[1]
                for e in inv_ids
            ],
            "Scalar DuffyRadial quadrature",
        )
        t_q = time.perf_counter()
        self._progress_step(2)
        self.set_reduced_table_data(inv_ids, vals)
        self.is_built = True
        self.last_duffy_build_timings = {
            "invariant_info_s": t_inv - t0,
            "quadrature_s": t_q - t_inv,
            "scatter_s": 0.0,
            "symmetry_fill_s": 0.0,
            "total_s": time.perf_counter() - t0,
            "n_entries": len(inv_ids),
        }
    finally:
        if reset:
            self.kernel_func = prev_fn


def _select_row_sum_check_targets(self) -> list[tuple[int, int]]:
    """Return representative worst-case ``(case_id, target_point_index)`` pairs."""
    dim = int(self.dim)
    vec_to_id = {
        tuple(int(c) for c in vec): idx
        for idx, vec in enumerate(self.interaction_case_vecs)
    }
    if dim == 1:
        candidates = [(0,), (4,), (3,)]
    elif dim == 2:
        candidates = [(0, 0), (4, 0), (3, 1), (4, 4)]
    elif dim == 3:
        candidates = [(0, 0, 0), (4, 0, 0), (3, 1, 1)]
    else:
        candidates = [tuple([0] * dim)]

    selected: list[tuple[int, int]] = []
    for cand in candidates:
        cid = vec_to_id.get(cand)
        if cid is not None:
            selected.append((cid, 0))
    if not selected and self.n_cases > 0 and self.n_q_points > 0:
        selected.append((0, 0))
    return selected


def _table_row_sum_for_target(self, case_id: int, target_point_index: int):
    """Sum all source-mode entries for *(case_id, target_point_index)*."""
    full_ids = (
        np.int64(case_id) * np.int64(self.n_pairs)
        + np.arange(self.n_q_points, dtype=np.int64) * np.int64(self.n_q_points)
        + np.int64(target_point_index)
    )
    if not self.table_data_is_symmetry_reduced:
        vals = np.asarray(self._data)[full_ids]
    else:
        structure = self._get_orbit_structure()
        if structure is not None:
            reps, signs = canonicalize_entries(structure, full_ids)
            vals = signs.astype(self.dtype, copy=False) * (
                self.get_entry_data_for_full_indices(reps)
            )
        else:
            vals = np.array(
                [self.get_entry_data(int(eid)) for eid in full_ids],
                dtype=self.dtype,
            )
    acc = np.complex128 if np.iscomplexobj(vals) else np.float64
    return acc(np.sum(vals, dtype=acc))


def _reference_constant_density_integral(
    self,
    target_point: np.ndarray,
    kfunc,
    t_minus_s: bool,
    ref_node_data: dict,
    acc_dt: np.dtype,
):
    """Evaluate ``int_{[0, extent]^d} K(target, y) dy`` via refined Duffy nodes."""
    extent = float(self.source_box_extent)
    tgt = np.asarray(target_point, dtype=np.float64)
    decomp = np.clip(tgt, 0.0, extent)
    svecs = np.asarray(ref_node_data["sign_vectors"], dtype=np.float64)
    cone_u = np.asarray(ref_node_data["cone_u"], dtype=np.float64)
    cone_jac = np.asarray(ref_node_data["cone_jac_base"], dtype=np.float64)

    total = np.complex128(0.0) if acc_dt.kind == "c" else np.float64(0.0)
    for svec in svecs:
        lens = np.where(svec < 0.0, decomp, extent - decomp)
        if np.any(lens <= 0.0):
            continue
        orth_vol = float(np.prod(lens))
        disp_axes = []
        r2 = np.zeros(cone_u.shape[1], dtype=np.float64)
        for ax in range(self.dim):
            q_ax = decomp[ax] + (svec[ax] * lens[ax]) * cone_u[ax]
            d_ax = (tgt[ax] - q_ax) if t_minus_s else (q_ax - tgt[ax])
            disp_axes.append(d_ax)
            r2 += d_ax * d_ax
        active = r2 > 0.0
        if not np.any(active):
            continue
        raw_k = kfunc(*(d_ax[active] for d_ax in disp_axes))
        kvals = np.broadcast_to(
            np.asarray(raw_k), (int(np.count_nonzero(active)),)
        )
        if np.issubdtype(acc_dt, np.floating) and np.iscomplexobj(kvals):
            kvals = np.real(kvals)
        w_act = (orth_vol * cone_jac)[active]
        total += np.sum(kvals.astype(acc_dt, copy=False) * w_act)
    return total


def _check_duffy_row_sum_consistency_impl(
    self,
    radial_rule,
    regular_quad_order,
    radial_quad_order,
    mp_dps,
    kernel_kwargs=None,
) -> float | None:
    """Verify constant-density row sums against refined Duffy quadrature.

    Because the tensor-product Lagrange source basis satisfies
    ``sum_m L_m(y) == 1`` identically on ``[0, extent]^dim``, the row sum
    over source modes for any target equals the constant-density kernel
    integral ``int K(target, y) dy``.  Emits a :class:`UserWarning` when
    representative worst-case targets disagree by more than
    :data:`DUFFY_ROW_SUM_WARN_TOL` (or ``1e-4`` for single-precision tables).
    """
    self.last_duffy_row_sum_error = None
    if (
        self.dim not in (1, 2, 3)
        or self.n_q_points <= 0
        or radial_rule == "adaptive"
    ):
        return None

    targets = _select_row_sum_check_targets(self)
    if not targets:
        return None

    if self.integral_knl is not None and _is_sumpy_kernel_like(self.integral_knl):
        kfunc = _get_duffy_kernel_evaluator(
            self.integral_knl, self.dim, kernel_kwargs
        )
        kname = self.integral_knl.__class__.__name__
    elif self.kernel_func is not None:
        kfunc = self.kernel_func
        kname = getattr(self.kernel_func, "__name__", "<kernel_func>")
    else:
        return None

    reg_i = int(regular_quad_order)
    rad_i = int(radial_quad_order)
    if self.dim == 1:
        ref_reg = 2
        ref_rad = max(rad_i + 60, int(1.5 * rad_i), 121)
    elif self.dim == 2:
        ref_reg = max(reg_i + 16, int(1.5 * reg_i), 48)
        ref_rad = max(rad_i + 60, int(1.5 * rad_i), 161)
    else:
        ref_reg = max(reg_i + 8, int(1.35 * reg_i), 24)
        ref_rad = max(rad_i + 40, int(1.35 * rad_i), 101)

    ref_node_data = self._get_duffy_radial_node_data(
        "tanh-sinh-fast", ref_reg, ref_rad, mp_dps
    )
    t_minus_s = _kernel_uses_target_minus_source_displacement(self.integral_knl)
    acc_dt = np.dtype(self._get_batched_accumulation_dtype())

    _, stored_vals = self.get_reduced_table_data()
    has_nonfinite_table = bool(
        stored_vals.size > 0 and not np.all(np.isfinite(stored_vals))
    )
    finite_vals = (
        stored_vals[np.isfinite(stored_vals)]
        if stored_vals.size > 0
        else stored_vals
    )
    table_scale = (
        float(np.max(np.abs(finite_vals))) if finite_vals.size > 0 else 1.0
    )
    if not np.isfinite(table_scale) or table_scale == 0.0:
        table_scale = 1.0

    case_targets = self._get_case_target_points()
    max_rel_err = float("inf") if has_nonfinite_table else 0.0
    for case_id, t_idx in targets:
        row_sum = _table_row_sum_for_target(self, case_id, t_idx)
        tgt_pt = case_targets[:, case_id, t_idx]
        try:
            ref_val = _reference_constant_density_integral(
                self, tgt_pt, kfunc, t_minus_s, ref_node_data, acc_dt
            )
        except (TypeError, ValueError):
            if self.integral_knl is None:
                return None
            raise
        if not (np.isfinite(row_sum) and np.isfinite(ref_val)):
            max_rel_err = float("inf")
            continue
        denom = max(table_scale, float(abs(ref_val)), 1e-30)
        rel_err = float(abs(row_sum - ref_val)) / denom
        if not np.isfinite(rel_err):
            max_rel_err = float("inf")
        else:
            max_rel_err = max(max_rel_err, rel_err)

    self.last_duffy_row_sum_error = max_rel_err
    real_dt = np.real(np.empty(0, dtype=self.dtype)).dtype
    warn_tol = (
        DUFFY_ROW_SUM_WARN_TOL if np.finfo(real_dt).eps <= 1e-12 else 1e-4
    )
    if max_rel_err > warn_tol:
        warnings.warn(
            f"Duffy table constant-density row-sum self-check failed for "
            f"{kname} (dim={self.dim}, q={self.quad_order}, "
            f"regular_quad_order={reg_i}, radial_quad_order={rad_i}): "
            f"max relative row-sum discrepancy {max_rel_err:.2e} exceeds "
            f"threshold {warn_tol:.1e}. Increase regular_quad_order and/or "
            f"radial_quad_order in DuffyBuildConfig (or leave them unset for "
            f"order-adaptive defaults).",
            UserWarning,
            stacklevel=3,
        )
    return max_rel_err


def build_table_via_duffy_radial_impl(
    self,
    radial_rule="tanh-sinh-fast",
    regular_quad_order=None,
    radial_quad_order=None,
    mp_dps=50,
    queue=None,
    cl_ctx=None,
    build_config=None,
    kernel_extra_kwargs=None,
    **kwargs,
):
    """Populate this table via batched or scalar Duffy-radial quadrature."""
    _require_integrable_duffy_kernel(self.integral_knl)
    if build_config is None:
        build_config = DuffyBuildConfig(
            radial_rule, regular_quad_order, radial_quad_order, mp_dps
        )
    elif not isinstance(build_config, DuffyBuildConfig):
        raise TypeError("build_config must be a DuffyBuildConfig")

    if (
        queue is not None
        and cl_ctx is not None
        and getattr(queue, "context", cl_ctx) != cl_ctx
    ):
        raise ValueError("queue context does not match cl_ctx")
    if (
        queue is None
        and cl_ctx is not None
        and self._supports_batched_duffy_builder()
    ):
        try:
            import pyopencl as cl_mod
        except ImportError as exc:
            raise ImportError(
                "Install volumential[gpu] for OpenCL support "
                "(optional dependency 'pyopencl' is not installed)."
            ) from exc
        queue = cl_mod.CommandQueue(cl_ctx)

    merged = dict(kwargs)
    if kernel_extra_kwargs is not None:
        if not isinstance(kernel_extra_kwargs, Mapping):
            raise TypeError("kernel_extra_kwargs must be a mapping")
        merged.update(kernel_extra_kwargs)
    kkw = self._extract_integral_kernel_runtime_kwargs(merged)
    cfg = self._resolve_duffy_build_config(
        build_config, queue=queue, kernel_kwargs=kkw
    )
    kname = (
        self.integral_knl.__class__.__name__
        if self.integral_knl is not None
        else "<no-sumpy-kernel>"
    )
    logger.info(
        "[duffy:start] dim=%d q=%d kernel=%s level=%s extent=%.6g dtype=%s "
        "rule=%s regular_q=%s radial_q=%s",
        self.dim,
        self.quad_order,
        kname,
        getattr(self, "source_box_level", "n/a"),
        float(self.source_box_extent),
        np.dtype(self.dtype).name,
        cfg.radial_rule,
        cfg.regular_quad_order,
        cfg.radial_quad_order,
    )
    if self.pb is not None:
        self.pb.draw()

    nmlz_s = 0.0
    self.has_normalizers = self.dim == 2
    if self.has_normalizers:
        t0 = time.perf_counter()
        self.build_normalizer_table(pb=self.pb)
        nmlz_s = time.perf_counter() - t0

    def _run_scalar(mode_label, err_prefix, reason=None):
        if not self._scalar_duffy_fallback_is_safe():
            raise RuntimeError(
                f"{err_prefix} for wrapped kernel {kname}; use a batched-capable "
                "configuration to preserve wrapper postprocessing"
            )
        logger.info(
            "[duffy:builder] mode=%s dim=%d kernel=%s", mode_label, self.dim, kname
        )
        ret = self._build_table_via_duffy_radial_scalar(
            cfg.radial_rule,
            int(cfg.regular_quad_order),
            int(cfg.radial_quad_order),
            cfg.mp_dps,
            kernel_kwargs=kkw,
        )
        self._record_build_routing(mode_label, reason=reason)
        return ret

    use_batched = False
    if cfg.radial_rule == "adaptive":
        ret = _run_scalar(
            "scalar-adaptive", "Adaptive DuffyRadial scalar build is not supported"
        )
    else:
        if self.integral_knl is None:
            raise ValueError(
                "DuffyRadial loopy builder requires sumpy_kernel (integral_knl)"
            )
        if cfg.radial_rule not in {"tanh-sinh-fast", "tanh-sinh"}:
            raise ValueError(
                "DuffyRadial loopy builder supports only tanh-sinh and "
                "tanh-sinh-fast radial rules"
            )
        use_batched = self._supports_batched_duffy_builder() and queue is not None
        if use_batched:
            try:
                ret = self.build_table_via_duffy_radial_batched(
                    queue,
                    radial_rule=cfg.radial_rule,
                    deg_theta=int(cfg.regular_quad_order),
                    radial_quad_order=int(cfg.radial_quad_order),
                    mp_dps=cfg.mp_dps,
                    kernel_kwargs=kkw,
                )
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if not self._scalar_duffy_fallback_is_safe():
                    raise RuntimeError(
                        "Batched DuffyRadial build failed for wrapped kernel "
                        f"{kname}; scalar fallback is disabled because it may "
                        "drop wrapper postprocessing"
                    ) from exc
                if _duffy_fallback_is_disabled():
                    raise RuntimeError(
                        f"Batched DuffyRadial build failed for {kname} "
                        f"(dim={self.dim}) and the scalar fallback is refused "
                        f"because {DUFFY_NO_FALLBACK_ENV_VAR} is set: {reason}"
                    ) from exc
                logger.warning(
                    "Batched DuffyRadial build failed for %s (%s); "
                    "falling back to scalar",
                    kname,
                    type(exc).__name__,
                    exc_info=exc,
                )
                warnings.warn(
                    f"Batched DuffyRadial table build failed for {kname} "
                    f"(dim={self.dim}); "
                    f"falling back to the scalar per-entry builder: {reason}. "
                    f"Set {DUFFY_NO_FALLBACK_ENV_VAR}=1 to make this an error.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                ret = _run_scalar(
                    "scalar-fallback", "Scalar fallback", reason=reason
                )
        else:
            ret = _run_scalar("scalar", "Scalar DuffyRadial build is not supported")

    self.duffy_build_config = cfg
    t_check0 = time.perf_counter()
    self._check_duffy_row_sum_consistency(
        cfg.radial_rule,
        int(cfg.regular_quad_order),
        int(cfg.radial_quad_order),
        cfg.mp_dps,
        kernel_kwargs=kkw,
    )
    check_s = time.perf_counter() - t_check0

    if self.last_duffy_build_timings is not None:
        self.last_duffy_build_timings["row_sum_check_s"] = check_s
        self.last_duffy_build_timings["normalizer_s"] = nmlz_s
        self.last_duffy_build_timings["total_with_normalizer_s"] = (
            self.last_duffy_build_timings["total_s"] + nmlz_s
        )
    if self.pb is not None:
        self.pb.finished()
    return ret


def build_kernel_exterior_normalizer_table_impl(
    self, cl_ctx=None, queue=None, *, config=None, **kwargs
):
    """Populate the exterior correction at this table's quadrature nodes."""
    del cl_ctx, queue, kwargs
    from volumential.kernels.free_space import FractionalLaplacianExterior

    order = getattr(self.integral_knl, "s", None)
    if config is None:
        if order is None:
            raise ValueError("provide FractionalLaplacianExterior(s) as config")
        config = FractionalLaplacianExterior(order)
    if not isinstance(config, FractionalLaplacianExterior):
        raise TypeError("config must be a FractionalLaplacianExterior")
    if order is not None and config.s != order:
        raise ValueError("fractional order differs from the table kernel")
    self.kernel_exterior_normalizers[:] = config.on_box(
        self.q_points, self.source_box_extent
    )
