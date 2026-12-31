# SPDX-License-Identifier: MIT
"""Duffy radial table-building mixin (scalar and batched Loopty)."""

from __future__ import annotations

import numbers
import sys
import time
import warnings
from collections.abc import Mapping
from dataclasses import replace as dataclass_replace
from itertools import permutations, product
from typing import Any

import numpy as np

from pytools import memoize_method

import volumential.tables.duffy as squad
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.tables.table import _helpers as _h
from volumential.tables.table._duffy_kernels import (
    _compile_duffy_quad_accum_native_c,
    _get_duffy_kernel_evaluator,
    duffy_quad_accum_schedule,
)


_ROW_CANDS = {
    1: ((0,), (4,), (3,)),
    2: ((0, 0), (4, 0), (3, 1), (4, 4)),
    3: ((0, 0, 0), (4, 0, 0), (3, 1, 1)),
}


def _c(arr, dt) -> np.ndarray:
    """Return *arr* as a C-contiguous NumPy array of dtype *dt*."""
    return np.ascontiguousarray(arr, dtype=dt)


def _import_pyopencl():
    """Import ``pyopencl`` with an actionable install hint."""
    try:
        import pyopencl as cl_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod


def _strip_imag(vals: np.ndarray, dt: np.dtype, producer: str):
    """Strip roundoff imaginary parts for real *dt*, or raise."""
    if not (np.issubdtype(dt, np.floating) and np.iscomplexobj(vals)):
        return vals
    im = float(np.max(np.abs(np.imag(vals)))) if vals.size else 0.0
    sc = max(1.0, float(np.max(np.abs(np.real(vals))))) if vals.size else 1.0
    tol = 256.0 * np.finfo(np.float64).eps * sc
    if im > tol:
        raise RuntimeError(
            f"{producer} complex output for {dt} (max imag {im:.3e} > {tol:.3e})"
        )
    return np.real(vals)


def _orthant_geom(t_pts, ext, svecs, dt):
    """Return clipped ``(dec, l_all, act_o)`` for ``(dim, n_tgts)`` targets."""
    dec = _c(np.clip(t_pts, 0.0, ext), dt)
    l_all = np.where(
        svecs[None, :, :] < 0, dec.T[:, None, :], ext - dec.T[:, None, :]
    )
    return dec, l_all, np.all(l_all > 0, axis=2)


def _eval_orthant_kw(
    dim: int, dec, tgt, osgn, olen, cu, cjac, kfunc, tms: bool, acc_dt, dt,
    *, strict_real: bool = True,
) -> np.ndarray:
    """Evaluate kernel * Jacobian weights on active orthant Duffy nodes."""
    disp, r2 = [], np.zeros((olen.shape[1], cu.shape[1]), dtype=dt)
    for ax in range(dim):
        q = dec[ax, :, None] + (osgn[ax] * olen[ax])[:, None] * cu[ax, None, :]
        d = (tgt[ax, :, None] - q) if tms else (q - tgt[ax, :, None])
        disp.append(d)
        r2 += d * d
    act, kw = r2 > 0, np.zeros(r2.shape, dtype=acc_dt)
    if np.any(act):
        kv = np.broadcast_to(
            np.asarray(kfunc(*(d[act] for d in disp))), (int(np.count_nonzero(act)),)
        )
        if strict_real:
            kv = _strip_imag(kv, acc_dt, "Batched DuffyRadial")
        elif np.issubdtype(acc_dt, np.floating) and np.iscomplexobj(kv):
            kv = np.real(kv)
        w = np.prod(olen, axis=0)[:, None] * cjac[None, :]
        kw[act] = kv.astype(acc_dt, copy=False) * w[act]
    return kw


def _val_real(name: str, val, n: int) -> np.ndarray:
    """Validate *val* as a finite real array of length *n*."""
    raw = np.asarray(val)
    if n == 1:
        flat = raw.ravel()
        item = (
            flat[0].item() if isinstance(val, np.ndarray) and flat.size == 1 else val
        )
        if flat.size != 1 or not isinstance(item, numbers.Number):
            raise TypeError(f"Invalid directional parameter {name}={val!r}")
    if np.iscomplexobj(raw):
        im = np.imag(np.asarray(raw, np.complex128)).ravel()
        if im.size and not np.all(np.isclose(im, 0.0)):
            raise TypeError(f"Directional parameter {name!r} must be real")
        raw = np.real(raw)
    try:
        vec = np.asarray(raw, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Directional parameter {name!r} must be numeric") from exc
    if vec.size != n:
        raise ValueError(f"Directional parameter {name!r} len {vec.size} != {n}")
    if not np.all(np.isfinite(vec)):
        raise TypeError(f"Directional parameter {name!r} must be finite")
    return vec


def _fallback_safe(knl) -> bool:
    """Return whether scalar Duffy fallback preserves *knl* wrapper semantics."""
    if knl is None or (gb := getattr(knl, "get_base_kernel", None)) is None:
        return True
    try:
        return gb() is knl
    except Exception:
        return False


def _dir_names(knl) -> tuple[str, ...]:
    """Return unique ``dir_vec_name`` entries on directional source wrappers."""
    out: list[str] = []
    while knl is not None:
        if knl.__class__.__name__ == "DirectionalSourceDerivative" and (
            nm := str(getattr(knl, "dir_vec_name", ""))
        ):
            out.append(nm)
        knl = getattr(knl, "inner_kernel", None)
    return tuple(dict.fromkeys(out))


def _ref_orders(dim: int, ri: int, rdi: int) -> tuple[int, int]:
    """Return refined ``(regular, radial)`` orders for row-sum self-check."""
    if dim == 1:
        return 2, max(rdi + 60, int(1.5 * rdi), 121)
    if dim == 2:
        return max(ri + 16, int(1.5 * ri), 48), max(rdi + 60, int(1.5 * rdi), 161)
    return max(ri + 8, int(1.35 * ri), 24), max(rdi + 40, int(1.35 * rdi), 101)


def _launch_opencl_chunk(queue, sched, ckw: dict[str, Any], is_c: bool):
    """Upload *ckw* to *queue*, launch *sched*, and read back chunk results."""
    from loopty import Rows

    _import_pyopencl()
    import pyopencl.array as cla

    def _dev(v):
        if isinstance(v, Rows):
            return Rows(
                cla.to_device(queue, v.values),
                offsets=cla.to_device(queue, v.offsets),
            )
        return cla.to_device(queue, v) if isinstance(v, np.ndarray) else v

    cl_kw: dict[str, Any] = {k: _dev(v) for k, v in ckw.items()}
    sched.launch(queue, **cl_kw)
    if is_c:
        return (
            cl_kw["result_re"].values.get(queue)
            + 1j * cl_kw["result_im"].values.get(queue)
        )
    return cl_kw["result"].values.get(queue)


class _DuffyBuildMixin:
    """Mixin providing scalar and batched Loopty Duffy radial table builders."""

    def _get_fused_invariant_duffy_table_program(
        self: Any, queue, n_entries, n_nodes
    ):
        """Return the cached Loopty schedule for Duffy quadrature accumulation."""
        del queue, n_entries, n_nodes
        return duffy_quad_accum_schedule(
            self.dim, self.quad_order, np.dtype(self._get_geom_dtype()).str,
            np.dtype(self._get_batched_accumulation_dtype()).str, target="c",
        )

    def _finish_duffy(
        self: Any, ids, vals, routing: str, t0, t_inv, t_q, t_s=0.0, reason=None
    ):
        """Store reduced entries and record routing, timings, and progress."""
        if routing not in _h.DUFFY_BUILD_ROUTINGS:
            raise ValueError(f"unknown DuffyRadial build routing {routing!r}")
        if len(ids):
            t_sc0 = time.perf_counter()
            self.set_reduced_table_data(ids, vals)
            t_s = time.perf_counter() - t_sc0 if t_s < 0 else t_s
            if self.pb is not None:
                self.pb.progress(2)
        elif self.pb is not None:
            self.pb.progress(_h._DUFFY_PROGRESS_STAGES)
        self.build_routing = routing
        self.build_fallback_reason = None if reason is None else str(reason)
        self.builder_revision, self.is_built = _h.DUFFY_BUILDER_REVISION, True
        self.last_duffy_build_timings = {
            "invariant_info_s": t_inv, "quadrature_s": t_q, "scatter_s": t_s,
            "symmetry_fill_s": 0.0, "total_s": time.perf_counter() - t0,
            "n_entries": len(ids),
        }

    def compute_table_entry_duffy_radial(
        self: Any, entry_id, radial_rule="tanh-sinh-fast", deg_theta=20,
        radial_quad_order=61, mp_dps=50,
    ):
        """Compute one near-field table entry via scalar Duffy-radial quadrature."""
        if self.kernel_func is None:
            if self.integral_knl is None:
                raise ValueError("scalar DuffyRadial needs kernel_func/sumpy_kernel")
            try:
                self.kernel_func = _h._knl_to_lambda()(self.integral_knl)
            except Exception as exc:
                raise RuntimeError("failed to derive kernel_func") from exc
        kfunc, info = self.kernel_func, self.decode_index(entry_id)
        mode = self.get_mode(info["source_mode_index"])
        tgt = self.find_target_point(info["target_point_index"], info["case_index"])
        tms = _h._kernel_uses_target_minus_source_displacement(self.integral_knl)
        kw = {
            "func": lambda *cs: mode(*cs) * kfunc(
                *(
                    (tgt[i] - cs[i]) if tms else (cs[i] - tgt[i])
                    for i in range(self.dim)
                )
            ),
            "singular_point": tgt, "args": (), "radial_rule": radial_rule,
            "radial_quad_order": radial_quad_order, "mp_dps": mp_dps,
        }
        ext = self.source_box_extent
        val, _ = (
            squad.box_quad_duffy_radial(
                a=0, b=ext, c=0, d=ext, deg_theta=deg_theta, **kw
            )
            if self.dim == 2
            else squad.box_quad_duffy_radial_nd(
                bounds=[(0.0, ext)] * self.dim, deg_regular=deg_theta, **kw
            )
        )
        return (entry_id, val)

    def _extract_integral_kernel_runtime_kwargs(self: Any, kwargs):
        """Extract and validate required runtime kernel parameters from *kwargs*."""
        if (get_args := getattr(self.integral_knl, "get_args", None)) is None:
            return {}
        kkw, req = {}, []
        for karg in get_args():
            if not (nm := getattr(getattr(karg, "loopy_arg", None), "name", None)):
                continue
            req.append(nm)
            if nm in kwargs:
                v = kwargs[nm]
                if not isinstance(v, numbers.Number) or not np.isfinite(
                    np.asarray(v)
                ):
                    raise TypeError(f"Invalid kernel parameter {nm}={v!r}")
                kkw[nm] = v
        for dname in _dir_names(self.integral_knl):
            cns = [f"{dname}{ax}" for ax in range(self.dim)]
            hv, hc = dname in kwargs, [n in kwargs for n in cns]
            if hv and any(hc):
                raise TypeError(f"Ambiguous directional parameter {dname!r}")
            if hv:
                vec = _val_real(dname, kwargs[dname], self.dim)
                kkw.update({cn: float(vec[ax]) for ax, cn in enumerate(cns)})
            elif all(hc):
                kkw.update(
                    {cn: float(_val_real(cn, kwargs[cn], 1)[0]) for cn in cns}
                )
            else:
                miss = [n for ok, n in zip(hc, cns, strict=True) if not ok]
                raise ValueError(f"Missing directional parameter(s): {miss}")
        if miss := sorted(n for n in req if n not in kkw):
            raise ValueError(f"Missing kernel parameter(s): {', '.join(miss)}")
        return kkw

    @memoize_method
    def _get_duffy_radial_node_data(
        self: Any, radial_rule, regular_quad_order, radial_quad_order, mp_dps
    ):
        """Precompute cone coordinates, Jacobians, and orthant sign vectors."""
        dt, dim = self._get_geom_dtype(), self.dim
        if dim == 1:
            reg_n, reg_w = np.zeros((1, 0), dt), np.ones(1, dt)
        else:
            rn, rw = squad._duffy_regular_nodes_weights(dim - 1, regular_quad_order)
            reg_n, reg_w = np.asarray(rn, dt), np.asarray(rw, dt)
        rn, rw = squad._duffy_radial_nodes_weights(
            radial_rule, radial_quad_order, mp_dps
        )
        rho_n, rho_w = np.asarray(rn, dt), np.asarray(rw, dt)
        svecs = np.asarray(list(product((-1.0, 1.0), repeat=dim)), dtype=dt)
        perms = list(permutations(range(dim)))
        n_reg, n_rho = len(reg_w), len(rho_w)
        n_cone, n_p, n_s = n_reg * n_rho, len(perms), len(svecs)
        u_ord = np.empty((dim, n_reg, n_rho), dtype=dt)
        u_ord[0] = rho_n[None, :]
        for k in range(1, dim):
            u_ord[k] = u_ord[k - 1] * reg_n[:, k - 1 : k]
        u_ord = u_ord.reshape(dim, n_cone)
        jac = (rho_n[None, :] ** (dim - 1)) * (reg_w[:, None] * rho_w[None, :])
        for k in range(1, dim - 1):
            jac = jac * (reg_n[:, k - 1 : k] ** (dim - 1 - k))
        jac = jac.reshape(n_cone)
        u_p = np.stack([u_ord[np.argsort(p)] for p in perms], axis=1)
        u_sgn = _c(u_p.reshape(dim, n_p * n_cone), dt)
        return {
            "n_nodes": n_s * n_p * n_cone,
            "node_u": _c(np.tile(u_sgn, (1, n_s)), dt),
            "node_sign": _c(np.repeat(svecs.T, n_p * n_cone, axis=1), dt),
            "node_jac_base": _c(np.tile(jac, n_s * n_p), dt),
            "n_cone_nodes": n_p * n_cone, "cone_u": u_sgn,
            "cone_jac_base": _c(np.tile(jac, n_p), dt), "sign_vectors": svecs,
        }

    def _select_batched_runner(self: Any, queue, dt: np.dtype, acc_dt: np.dtype):
        """Return ``(native_c_exec, schedule, use_opencl)`` for batched Duffy."""
        from volumential._runtime.native_c_backend import native_c_available

        cl_m = sys.modules.get("pyopencl")
        is_cl = bool(
            (q_cls := getattr(cl_m, "CommandQueue", None)) is not None
            and isinstance(queue, q_cls)
        )
        is_gpu = is_cl and hasattr(queue, "device") and not bool(
            queue.device.type & cl_m.device_type.CPU  # type: ignore[union-attr]
        )
        if native_c_available() and not is_gpu:
            fn = _h._resolve_table_attr(
                "_compile_duffy_quad_accum_native_c",
                _compile_duffy_quad_accum_native_c,
            )
            return fn(self.dim, self.quad_order, dt.str, acc_dt.str), None, False
        sched = duffy_quad_accum_schedule(
            self.dim, self.quad_order, dt.str, acc_dt.str,
            target="opencl" if is_cl else "c",
        )
        return None, sched, is_cl

    def _batched_duffy_values_for_local_indices(
        self: Any, queue, invariant_info, local_entry_indices,
        radial_rule, regular_quad_order, radial_quad_order, mp_dps,
        kernel_kwargs=None,
    ):
        """Evaluate batched target-grouped Duffy integrals for local indices."""
        from loopty import Rows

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
        tkeys = cases.astype(np.int64) * np.int64(self.n_q_points) + tpts
        order = np.argsort(tkeys, kind="stable")
        skeys = tkeys[order]
        m_st = np.flatnonzero(
            np.concatenate(([True], skeys[1:] != skeys[:-1], [True]))
        ).astype(np.int32)
        first = order[m_st[:-1]]
        t_pts = _c(self._get_case_target_points()[:, cases[first], tpts[first]], dt)
        svecs = nd["sign_vectors"]
        dec, l_all, act_o = _orthant_geom(
            t_pts, dt.type(self.source_box_extent), svecs, dt
        )
        o_st = np.zeros(len(m_st), dtype=np.int32)
        o_st[1:] = np.cumsum(np.sum(act_o, axis=1, dtype=np.int32))
        ti, si = np.nonzero(act_o)
        xi, bw = (_c(a, dt) for a in self._get_barycentric_data())
        tol = dt.type(8.0 * np.finfo(dt).eps * float(self.source_box_extent))
        o_sgn, o_len = _c(svecs[si].T, dt), _c(l_all[ti, si].T, dt)
        cu, cjac = _c(nd["cone_u"], dt), _c(nd["cone_jac_base"], dt)
        mi = _c(invariant_info["mode_axes"][idx][order].T, np.int32)
        kexec, sched, use_cl = self._select_batched_runner(queue, dt, acc_dt)
        n_tgts = len(m_st) - 1
        tms = _h._kernel_uses_target_minus_source_displacement(self.integral_knl)
        kfunc = _get_duffy_kernel_evaluator(
            self.integral_knl, self.dim, kernel_kwargs
        )
        out_s = np.empty(int(idx.size), dtype=acc_dt)
        max_o = max(1, _h._DUFFY_CHUNK_MAX_EVALS // max(1, int(cu.shape[1])))
        is_c, t0 = acc_dt.kind == "c", 0
        while t0 < n_tgts:
            t1 = t0 + 1
            while t1 < n_tgts and int(o_st[t1 + 1]) - int(o_st[t0]) <= max_o:
                t1 += 1
            ob, oe = int(o_st[t0]), int(o_st[t1])
            mb, me = int(m_st[t0]), int(m_st[t1])
            if oe == ob:
                out_s[mb:me], t0 = 0, t1
                continue
            o_off = _c(o_st[t0 : t1 + 1] - ob, np.int64)
            m_off = _c(m_st[t0 : t1 + 1] - mb, np.int64)
            os_c, ol_c, ti_c = o_sgn[:, ob:oe], o_len[:, ob:oe], ti[ob:oe]
            kw_c = _eval_orthant_kw(
                self.dim, dec[:, ti_c], t_pts[:, ti_c], os_c, ol_c,
                cu, cjac, kfunc, tms, acc_dt, dt, strict_real=True,
            )
            ckw: dict[str, Any] = {
                "orth_ids": Rows(np.arange(oe - ob, dtype=np.int32), offsets=o_off)
            }
            if is_c and (kexec is not None or use_cl):
                rdt = np.real(np.empty(0, acc_dt)).dtype
                r_re, r_im = np.empty(me - mb, rdt), np.empty(me - mb, rdt)
                ckw.update(
                    kw_re=_c(kw_c.real, rdt), kw_im=_c(kw_c.imag, rdt),
                    result_re=Rows(r_re, offsets=m_off),
                    result_im=Rows(r_im, offsets=m_off),
                )
            else:
                res_c = np.empty(me - mb, dtype=acc_dt)
                ckw.update(kw=_c(kw_c, acc_dt), result=Rows(res_c, offsets=m_off))
            if self.quad_order > 1:
                ckw.update(interp_nodes=xi, bary_w=bw, interp_tol=tol)
                for ax in range(self.dim):
                    ckw[f"decomp_{ax}"] = _c(dec[ax, t0:t1], dt)
                    ckw[f"orth_s{ax}"] = _c(os_c[ax], dt)
                    ckw[f"orth_l{ax}"] = _c(ol_c[ax], dt)
                    ckw[f"cone_u{ax}"] = _c(cu[ax], dt)
                    ckw[f"mode_i{ax}"] = Rows(
                        _c(mi[ax, mb:me], np.int32), offsets=m_off
                    )
            if kexec is not None:
                kexec(**ckw)
                if is_c:
                    res_c = r_re + 1j * r_im
            elif use_cl and sched is not None:
                res_c = _launch_opencl_chunk(queue, sched, ckw, is_c)
            else:
                assert sched is not None
                sched.kernel(**ckw)
            out_s[mb:me], t0 = res_c, t1
        out = np.empty_like(out_s)
        out[order] = out_s
        return _c(
            _strip_imag(out, np.dtype(self.dtype), "Batched Duffy"), self.dtype
        )

    def build_table_via_duffy_radial_batched(
        self: Any, queue, radial_rule="tanh-sinh-fast", deg_theta=20,
        radial_quad_order=61, mp_dps=50, kernel_kwargs=None,
    ):
        """Populate this table via the target-grouped batched Duffy kernel."""
        _h._require_integrable_duffy_kernel(self.integral_knl)
        t0 = time.perf_counter()
        if self.dim not in (1, 2, 3):
            raise NotImplementedError("batched DuffyRadial supports dims 1-3")
        if self.integral_knl is None:
            raise ValueError("batched DuffyRadial requires integral_knl")
        if not _h._is_sumpy_kernel_like(self.integral_knl):
            raise TypeError("batched DuffyRadial requires a sumpy-like kernel")
        if radial_rule == "adaptive":
            raise ValueError("batched DuffyRadial does not support adaptive rule")
        t_i0 = time.perf_counter()
        inv_info = self._get_invariant_entry_info()
        t_inv, inv_ids = time.perf_counter() - t_i0, inv_info["entry_ids"]
        t_q0 = time.perf_counter()
        vals = (
            self._batched_duffy_values_for_local_indices(
                queue, inv_info, np.arange(len(inv_ids), dtype=np.int64),
                radial_rule, deg_theta, radial_quad_order, mp_dps,
                kernel_kwargs=kernel_kwargs,
            )
            if len(inv_ids) else np.empty(0, self.dtype)
        )
        t_q = time.perf_counter() - t_q0 if len(inv_ids) else 0.0
        if len(inv_ids) and self.pb is not None:
            self.pb.progress(1)
        self._finish_duffy(
            inv_ids, vals, "batched", t0, t_inv, t_q,
            t_s=-1.0 if len(inv_ids) else 0.0,
        )

    def build_normalizer_table(self: Any, pb=None):
        """Build mode integrals on ``[0, source_box_extent]**2`` for 2D log."""
        assert self.dim == 2
        rn, rw = np.polynomial.legendre.leggauss(self.quad_order)
        ext = self.source_box_extent
        pts, wts = 0.5 * ext * (rn + 1.0), 0.5 * ext * rw
        xi = np.asarray([p[1] for p in self.q_points[: self.quad_order]], np.float64)
        tol = 1024 * np.finfo(np.float64).eps * max(1.0, ext)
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

    def _build_table_via_duffy_radial_scalar(
        self: Any, radial_rule, deg_theta, radial_quad_order, mp_dps,
        kernel_kwargs=None, routing="scalar", reason=None,
    ):
        """Populate this table entry-by-entry via scalar Duffy quadrature."""
        reset = bool(kernel_kwargs) and self.integral_knl is not None
        prev_fn = self.kernel_func
        if reset:
            self.kernel_func = _h._knl_to_lambda()(
                self.integral_knl,
                fallback_dim=self.dim,
                parameter_values=kernel_kwargs,
            )
        try:
            t0 = time.perf_counter()
            ids = [int(e) for e in self._get_invariant_entry_info()["entry_ids"]]
            t_inv = time.perf_counter() - t0
            if self.pb is not None:
                self.pb.progress(1)
            t_q0 = time.perf_counter()
            raw = [
                self.compute_table_entry_duffy_radial(
                    e, radial_rule, deg_theta, radial_quad_order, mp_dps
                )[1]
                for e in ids
            ]
            vals = _c(
                _strip_imag(np.asarray(raw), np.dtype(self.dtype), "Scalar Duffy"),
                self.dtype,
            )
            self._finish_duffy(
                ids, vals, routing, t0, t_inv, time.perf_counter() - t_q0,
                reason=reason,
            )
        finally:
            if reset:
                self.kernel_func = prev_fn

    def _check_duffy_row_sum_consistency(
        self: Any, radial_rule, regular_quad_order, radial_quad_order, mp_dps,
        kernel_kwargs=None,
    ) -> float | None:
        """Verify constant-density row sums against refined Duffy quadrature."""
        self.last_duffy_row_sum_error = None
        if (
            self.dim not in (1, 2, 3)
            or self.n_q_points <= 0
            or radial_rule == "adaptive"
        ):
            return None
        v2id = {
            tuple(map(int, v)): i for i, v in enumerate(self.interaction_case_vecs)
        }
        cands = _ROW_CANDS.get(int(self.dim), ((0,) * int(self.dim),))
        tgts = [(v2id[c], 0) for c in cands if c in v2id] or (
            [(0, 0)] if self.n_cases > 0 else []
        )
        knl = self.integral_knl
        if not tgts:
            return None
        if knl is not None and _h._is_sumpy_kernel_like(knl):
            kfunc = _get_duffy_kernel_evaluator(knl, self.dim, kernel_kwargs)
            kname = knl.__class__.__name__
        elif self.kernel_func is not None:
            kfunc = self.kernel_func
            kname = getattr(self.kernel_func, "__name__", "<fn>")
        else:
            return None
        ri, rdi = int(regular_quad_order), int(radial_quad_order)
        nd = self._get_duffy_radial_node_data(
            "tanh-sinh-fast", *_ref_orders(self.dim, ri, rdi), mp_dps
        )
        tms = _h._kernel_uses_target_minus_source_displacement(knl)
        acc_dt = np.dtype(self._get_batched_accumulation_dtype())
        f64 = np.dtype(np.float64)
        svecs = np.asarray(nd["sign_vectors"], f64)
        cu = np.asarray(nd["cone_u"], f64)
        cjac = np.asarray(nd["cone_jac_base"], f64)
        ext = float(self.source_box_extent)
        _, svals = self.get_reduced_table_data()
        fin = svals[np.isfinite(svals)] if svals.size else svals
        sc = float(np.max(np.abs(fin))) if fin.size else 1.0
        sc = 1.0 if not np.isfinite(sc) or sc == 0.0 else sc
        c_tgts = self._get_case_target_points()
        nq64, np64 = np.int64(self.n_q_points), np.int64(self.n_pairs)
        max_e = (
            float("inf") if svals.size and not np.all(np.isfinite(svals)) else 0.0
        )
        for cid, tid in tgts:
            fids = (
                np.int64(cid) * np64
                + np.arange(self.n_q_points, dtype=np.int64) * nq64
                + np.int64(tid)
            )
            rv = self._eval_full_ids(fids)
            acc = np.complex128 if np.iscomplexobj(rv) else np.float64
            rsum = acc(np.sum(rv, dtype=acc))
            tgt = np.asarray(c_tgts[:, cid, tid], f64)[:, None]
            dec, l_all, act_o = _orthant_geom(tgt, ext, svecs, f64)
            keep = act_o[0]
            try:
                if np.any(keep):
                    nk = int(np.count_nonzero(keep))
                    ref = np.sum(
                        _eval_orthant_kw(
                            self.dim, np.broadcast_to(dec, (self.dim, nk)),
                            np.broadcast_to(tgt, (self.dim, nk)),
                            svecs[keep].T, l_all[0, keep].T, cu, cjac,
                            kfunc, tms, acc_dt, f64, strict_real=False,
                        )
                    )
                else:
                    ref = acc_dt.type(0.0)
            except (TypeError, ValueError):
                if knl is None:
                    return None
                raise
            if not (np.isfinite(rsum) and np.isfinite(ref)):
                max_e = float("inf")
                continue
            rel = float(abs(rsum - ref)) / max(sc, float(abs(ref)), 1e-30)
            max_e = float("inf") if not np.isfinite(rel) else max(max_e, rel)
        self.last_duffy_row_sum_error = max_e
        rdt = np.real(np.empty(0, self.dtype)).dtype
        wtol = _h.DUFFY_ROW_SUM_WARN_TOL if np.finfo(rdt).eps <= 1e-12 else 1e-4
        if max_e > wtol:
            warnings.warn(
                f"Duffy table constant-density row-sum check failed for {kname} "
                f"(dim={self.dim}, q={self.quad_order}, reg={ri}, rad={rdi}): "
                f"max rel err {max_e:.2e} > {wtol:.1e}.",
                UserWarning, stacklevel=3,
            )
        return max_e

    def build_table_via_duffy_radial(
        self: Any, radial_rule="tanh-sinh-fast", regular_quad_order=None,
        radial_quad_order=None, mp_dps=50, queue=None, cl_ctx=None,
        build_config=None, kernel_extra_kwargs=None, **kwargs,
    ):
        """Populate this table via batched or scalar Duffy-radial quadrature."""
        _h._require_integrable_duffy_kernel(self.integral_knl)
        if build_config is None:
            build_config = _h.DuffyBuildConfig(
                radial_rule, regular_quad_order, radial_quad_order, mp_dps
            )
        elif not isinstance(build_config, _h.DuffyBuildConfig):
            raise TypeError("build_config must be a DuffyBuildConfig")
        if (
            queue is not None
            and cl_ctx is not None
            and getattr(queue, "context", cl_ctx) != cl_ctx
        ):
            raise ValueError("queue context does not match cl_ctx")
        if queue is None and cl_ctx is not None and self.integral_knl is not None:
            queue = _import_pyopencl().CommandQueue(cl_ctx)

        merged = dict(kwargs)
        if kernel_extra_kwargs is not None:
            if not isinstance(kernel_extra_kwargs, Mapping):
                raise TypeError("kernel_extra_kwargs must be a mapping")
            merged.update(kernel_extra_kwargs)
        kkw = self._extract_integral_kernel_runtime_kwargs(merged)
        res = build_config.resolve(self.dim, self.quad_order)
        assert isinstance(res.regular_quad_order, int)
        assert isinstance(res.radial_quad_order, int)
        reg, rad = res.regular_quad_order, res.radial_quad_order
        self.last_duffy_order_selection = {
            "selected_regular_quad_order": reg, "selected_radial_quad_order": rad,
        }
        cfg = dataclass_replace(
            build_config, regular_quad_order=reg, radial_quad_order=rad
        )
        kname = (
            self.integral_knl.__class__.__name__
            if self.integral_knl is not None else "<no-sumpy-kernel>"
        )
        if self.pb is not None:
            self.pb.draw()
        nmlz_s, self.has_normalizers = 0.0, self.dim == 2
        if self.has_normalizers:
            t0 = time.perf_counter()
            self.build_normalizer_table(pb=self.pb)
            nmlz_s = time.perf_counter() - t0

        def _scalar(mode_label, prefix, reason=None):
            if not _fallback_safe(self.integral_knl):
                raise RuntimeError(
                    f"{prefix} for wrapped kernel {kname}; use batched build"
                )
            return self._build_table_via_duffy_radial_scalar(
                cfg.radial_rule, reg, rad, cfg.mp_dps, kkw, mode_label, reason
            )

        if cfg.radial_rule == "adaptive":
            ret = _scalar("scalar-adaptive", "Adaptive scalar build unsupported")
        else:
            if self.integral_knl is None:
                raise ValueError("DuffyRadial builder requires sumpy_kernel")
            if cfg.radial_rule not in {"tanh-sinh-fast", "tanh-sinh"}:
                raise ValueError("DuffyRadial requires tanh-sinh or tanh-sinh-fast")
            if queue is not None:
                try:
                    ret = self.build_table_via_duffy_radial_batched(
                        queue, cfg.radial_rule, reg, rad, cfg.mp_dps,
                        kernel_kwargs=kkw,
                    )
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    if not _fallback_safe(self.integral_knl):
                        raise RuntimeError(
                            f"Batched Duffy failed for wrapped {kname}"
                        ) from exc
                    if _h._duffy_fallback_is_disabled():
                        raise RuntimeError(
                            f"Batched Duffy failed ({_h.DUFFY_NO_FALLBACK_ENV_VAR})"
                            f": {reason}"
                        ) from exc
                    warnings.warn(
                        f"Batched Duffy failed for {kname}; falling back to scalar: "
                        f"{reason}. Set {_h.DUFFY_NO_FALLBACK_ENV_VAR}=1 to error.",
                        RuntimeWarning, stacklevel=2,
                    )
                    ret = _scalar("scalar-fallback", "Scalar fallback", reason)
            else:
                ret = _scalar("scalar", "Scalar DuffyRadial unsupported")

        self.duffy_build_config = cfg
        t_c0 = time.perf_counter()
        self._check_duffy_row_sum_consistency(
            cfg.radial_rule, reg, rad, cfg.mp_dps, kernel_kwargs=kkw
        )
        if self.last_duffy_build_timings is not None:
            t_tot = self.last_duffy_build_timings["total_s"] + nmlz_s
            self.last_duffy_build_timings.update(
                row_sum_check_s=time.perf_counter() - t_c0,
                normalizer_s=nmlz_s, total_with_normalizer_s=t_tot,
            )
        if self.pb is not None:
            self.pb.finished()
        return ret

    def build_table(
        self: Any, cl_ctx=None, queue=None, build_config=None,
        kernel_extra_kwargs=None, **kwargs,
    ):
        """Fill in this table via the Duffy radial builder."""
        self.build_table_via_duffy_radial(
            queue=queue, cl_ctx=cl_ctx, build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs, **kwargs,
        )

    def build_kernel_exterior_normalizer_table(
        self: Any, cl_ctx=None, queue=None, *, config=None, **kwargs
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
