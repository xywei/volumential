# SPDX-License-Identifier: MIT
"""Sumpy boxcode specialization of the PDE-conforming leaf-stage engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential.fmm.pde_conforming.basis import (
    _mask_cross_parity,
    _mode_parity,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
    _residual_fold_tol,
    _sparsify_projected_matrix,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _parse_pde_kernel,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine._base import BasePDEConformingEngine
from volumential.fmm.pde_conforming.engine._helpers import (
    _require_pyopencl,
    _resolve_list1_traversal_arrays,
    _unwrap_single,
)
from volumential.fmm.pde_conforming.kernels import (
    _compact_index_array,
    run_direct_add_l2p,
    run_direct_add_l2p_batch,
    run_gather_scale_slice,
    run_gather_scale_slice_batch,
    run_verify_canonical_weights,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class PDEConformingBoxcodeEngine(BasePDEConformingEngine):
    """Self-contained leaf-stage accelerator attached to an
    :class:`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`.

    Supports 2D and 3D Laplace, Helmholtz, Yukawa, Biharmonic, Stokeslet,
    Stresslet, Elasticity (Navier--Cauchy), and Brinkmanlet potentials,
    including single- and multi-kernel axis target/source derivatives and
    multi-source-kernel P2M.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Initialize the Sumpy PDE-conforming engine."""
        super().__init__(wrangler, config)
        self._cached_src_w0_dev: pyopencl.array.Array | None = None
        self._p2m_level_starts_host: np.ndarray | None = None
        self._p2m_src_boxes_host: np.ndarray | None = None
        self._l2p_level_starts_host: np.ndarray | None = None
        self._l2p_tgt_boxes_host: np.ndarray | None = None

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        super().clear_transient_state()
        self._cached_src_w0_dev = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for a Sumpy *wrangler*."""
        import sumpy.expansion.local as sel
        import sumpy.expansion.multipole as sem

        tree = wrangler.tree
        dim = int(tree.dimensions)
        dtype = np.dtype(wrangler.dtype)
        if dtype.kind not in ("f", "c"):
            return False, f"unsupported dtype={dtype}"
        if getattr(wrangler, "screened_mixed_split", False):
            return False, "screened_mixed_split is active"

        ok, reason, parsed_tgts = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=tree,
            root_extent=float(tree.root_extent),
            dim=dim,
            counts=tree.box_target_counts_nonchild.get(wrangler.queue),
            box_levels=tree.box_levels.get(wrangler.queue),
        )
        if not ok:
            return False, reason

        ref0 = parsed_tgts[0]
        target_kernels = wrangler.tree_indep.target_kernels
        kkw = wrangler.kernel_extra_kwargs or {}
        needs_complex = (
            any(isinstance(v, complex) and v.imag != 0.0 for v in (ref0.sigma, ref0.mu, ref0.nu))
            or any(k.is_complex_valued for k in target_kernels)
        )
        if needs_complex and dtype.kind != "c":
            return False, f"complex kernel requires complex wrangler dtype, got {dtype}"

        source_kernels = getattr(wrangler.tree_indep, "expansion_source_kernels", None)
        if not source_kernels:
            return False, "missing expansion source kernels"
        parsed_srcs: list[_ParsedPDEKernel] = []
        for sknl in source_kernels:
            ps = _parse_pde_kernel(sknl, kkw)
            if ps is None or ps.base_kernel != ref0.base_kernel or ps.tgt_deriv_order != 0:
                return False, f"unsupported expansion source kernel {sknl!r}"
            parsed_srcs.append(ps)
        strength_usage = getattr(wrangler.tree_indep, "strength_usage", None)
        if strength_usage is not None and (
            len(strength_usage) != len(parsed_srcs)
            or any(isinstance(u, bool) or not isinstance(u, (int, np.integer)) or int(u) < 0 for u in strength_usage)
        ):
            return False, f"unsupported strength_usage={strength_usage!r}"
        if len(parsed_srcs) == 1:
            src_axes_sorted = sorted(parsed_srcs[0].src_axes)
            for pk in parsed_tgts:
                if sorted(pk.src_axes) != src_axes_sorted:
                    return False, f"source-derivative mismatch between target {pk.kernel!r} and source {source_kernels[0]!r}"
        else:
            allowed_src_axes = {tuple(sorted(ps.src_axes)) for ps in parsed_srcs}
            for pk in parsed_tgts:
                if pk.src_deriv_order != 0 and tuple(sorted(pk.src_axes)) not in allowed_src_axes:
                    return False, f"source-derivative mismatch between target {pk.kernel!r} and sources {source_kernels!r}"

        for ord_val in sorted({int(o) for o in wrangler.level_orders}):
            mp_exp = wrangler.tree_indep.multipole_expansion(ord_val)
            loc_exp = wrangler.tree_indep.local_expansion(ord_val)
            if not isinstance(mp_exp, sem.LinearPDEConformingVolumeTaylorMultipoleExpansion):
                return False, f"multipole expansion {type(mp_exp).__name__} is not LinearPDEConforming"
            if not isinstance(loc_exp, sel.LinearPDEConformingVolumeTaylorLocalExpansion):
                return False, f"local expansion {type(loc_exp).__name__} is not LinearPDEConforming"
        return True, "ok"

    def _probe_e2p(
        self,
        loc_exp: Any,
        out_knl: Any,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        col_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Probe Sumpy ``E2PFromSingleBox(loc_exp, [out_knl])`` on a box of extent *b_ext*."""
        return self._probe_sumpy_e2p_basis(
            self.wrangler._actx,
            loc_exp,
            out_knl,
            pts_c_unit,
            b_ext,
            rscale,
            dim=int(self.wrangler.tree.dimensions),
            col_indices=col_indices,
            probe_dtype=np.complex128 if self.dtype.kind == "c" else np.float64,
            out_dtype=self.dtype,
        )

    def _probe_p2m(
        self,
        mp_exp: Any,
        source_kernels: list[Any],
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy ``P2EFromSingleBox(mp_exp, source_kernels)`` on a box of extent *b_ext*."""
        from sumpy.p2e import P2EFromSingleBox

        actx = self.wrangler._actx
        dim = int(self.wrangler.tree.dimensions)
        n_q, n_src = V_src.shape
        str_dtype = np.complex128 if self.dtype.kind == "c" else np.float64
        str_p = np.ascontiguousarray(((b_ext**dim) * w_c_unit[:, None] * V_src).T.ravel(), dtype=str_dtype)
        mp_dev = _unwrap_single(
            P2EFromSingleBox(mp_exp, source_kernels)(
                actx,
                centers=actx.from_numpy(np.zeros((dim, n_src), dtype=np.float64)),
                sources=actx.from_numpy(np.tile(b_ext * pts_c_unit, (1, n_src))),
                source_boxes=actx.from_numpy(np.arange(n_src, dtype=np.int32)),
                box_source_starts=actx.from_numpy(
                    _compact_index_array(np.arange(n_src + 1, dtype=np.int64) * int(n_q))
                ),
                box_source_counts_nonchild=actx.from_numpy(np.full(n_src, n_q, dtype=np.int32)),
                strengths=[actx.from_numpy(str_p)],
                rscale=float(rscale),
                nboxes=n_src,
                tgt_base_ibox=0,
                **(self.wrangler.kernel_extra_kwargs or {}),
            )
        )
        return np.ascontiguousarray(actx.to_numpy(mp_dev).T, dtype=self.dtype)

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        _, cla = _require_pyopencl()

        import sumpy.expansion.local as sel

        w, cfg, queue, tree, trav = self.wrangler, self.config, self.wrangler.queue, self.wrangler.tree, self.wrangler.traversal
        dim, dtype, kkw = int(tree.dimensions), np.dtype(w.dtype), w.kernel_extra_kwargs or {}
        source_kernels = list(w.tree_indep.expansion_source_kernels)
        parsed_srcs = [p for k in source_kernels if (p := _parse_pde_kernel(k, kkw)) is not None]
        assert len(parsed_srcs) == len(source_kernels)
        raw_su = getattr(w.tree_indep, "strength_usage", None)
        strength_usage = tuple(int(u) for u in raw_su) if raw_su is not None else tuple(range(len(parsed_srcs)))

        def _probe_basis(
            loc_H: Any, base_knl: Any, pts_c_unit: np.ndarray, deg_H: int, n_tgt_H: int, b_l: float | None, lv: int | None
        ) -> np.ndarray:
            if lv is None or b_l is None:
                return self._probe_e2p(loc_H, base_knl, pts_c_unit, 1.0, 1.0)
            ord_lv = int(w.level_orders[lv])
            loc_lv_exp = w.tree_indep.local_expansion(ord_lv)
            use_rs = bool(getattr(loc_lv_exp, "use_rscale", getattr(loc_H, "use_rscale", True)))
            rs_l = float(w.level_to_rscale(lv)) if use_rs else 1.0
            if ord_lv >= deg_H:
                return self._probe_e2p(loc_lv_exp, base_knl, pts_c_unit, b_l, rs_l, col_indices=list(range(n_tgt_H)))
            return self._probe_e2p(
                sel.LinearPDEConformingVolumeTaylorLocalExpansion(base_knl, deg_H, use_rscale=use_rs),
                base_knl, pts_c_unit, b_l, rs_l,
            )

        trav_tboxes_host, trav_nstarts_host, trav_nlists_host, nlists_dev = (
            _resolve_list1_traversal_arrays(trav, tree, queue, cfg.traversal_mode)
        )
        common = self._setup_common(
            device_tree=tree,
            root_extent=float(tree.root_extent),
            nsources=int(tree.nsources),
            dim=dim,
            dtype=dtype,
            inv_scale_factor=1.0,
            raw_counts=tree.box_target_counts_nonchild.get(queue),
            box_centers_host=tree.box_centers.get(queue),
            box_levels_host=tree.box_levels.get(queue).astype(np.int32),
            box_starts_tgt_host=tree.box_target_starts.get(queue),
            box_starts_src_host=tree.box_source_starts.get(queue),
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=_probe_basis,
            engine_name="PDEConformingBoxcodeEngine",
        )

        pts_c_unit, w_c_unit, V_src = common["pts_c_unit"], common["w_c_unit"], common["V_src"]
        h_ids = common["h_ids"]
        h_par_raw = [_mode_parity(mi) for mi in h_ids]
        h_par = list(common["tgt_par"])
        n_raw_H = len(h_ids)
        m_h_to_q_unit = common["m_h_to_q_unit"]
        m_h_to_q_by_lev = common["m_h_to_q_by_lev"]
        V_H_base_unit, P_H_base_unit = common["V_H_base_unit"], common["P_H_base_unit"]
        V_H_base_by_lev, P_H_base_by_lev = common["V_H_base_by_lev"], common["P_H_base_by_lev"]
        deg_H, far_dt = self.harm_deg, self.far_dtype

        # Probe P2M once per distinct order (homogeneous) or per active source level (inhomogeneous)
        self._p2m_by_order: dict[int, tuple[list[tuple[_ParitySparseMatrixDev, int]], np.ndarray, bool]] = {}
        self._p2m_by_lev: dict[int, list[_ParitySparseMatrixDev]] = {}
        if self.is_homogeneous:
            for ord_val in sorted({int(o) for o in w.level_orders}):
                mp_exp = w.tree_indep.multipole_expansion(ord_val)
                mp_degs = np.array([sum(mi) for mi in mp_exp.get_coefficient_identifiers()], dtype=np.int32)
                pmats_ord = [
                    (
                        _pack_parity_matrix(
                            queue,
                            self._probe_p2m(mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, 1.0, 1.0).astype(far_dt, copy=False),
                        ),
                        psrc.src_deriv_order,
                    )
                    for sknl, psrc in zip(source_kernels, parsed_srcs, strict=True)
                ]
                self._p2m_by_order[ord_val] = (pmats_ord, mp_degs, bool(getattr(mp_exp, "use_rscale", True)))
        else:
            for lv in self._active_src_levels:
                mp_exp = w.tree_indep.multipole_expansion(int(w.level_orders[lv]))
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if bool(getattr(mp_exp, "use_rscale", True)) else 1.0
                self._p2m_by_lev[lv] = [
                    _pack_parity_matrix(
                        queue,
                        self._probe_p2m(mp_exp, [sknl], pts_c_unit, w_c_unit, V_src, b_l, rs_l).astype(far_dt, copy=False),
                    )
                    for sknl in source_kernels
                ]

        # Build L2P metadata per active target level for every target kernel
        def _build_tail_oct(
            loc_exp: Any, out_knl: Any, b_e: float, r_s: float, cols: list[int], par_flip: int, loc_ids: list[Any]
        ) -> _ParitySparseMatrixDev | None:
            if cfg.truncate_l2p or not cols:
                return None
            m_tail = self._probe_e2p(loc_exp, out_knl, pts_c_unit, b_e, r_s, col_indices=cols)
            return self._fold_and_pack_octant(m_tail, [_mode_parity(loc_ids[i]) ^ par_flip for i in cols], far_dt)

        def _pack_proj_d(p_h: np.ndarray, v_h: np.ndarray, v_k: np.ndarray, col_pars: list[int]) -> tuple[np.ndarray, _ParitySparseMatrixDev]:
            d_k = _sparsify_projected_matrix(
                _mask_cross_parity(p_h @ v_k, h_par, col_pars).astype(dtype, copy=False),
                v_h,
                w_c_unit,
                tol=1e-15,
            )
            return d_k, _pack_parity_matrix(queue, d_k.astype(far_dt, copy=False), tol=0.0)

        for st in self._target_states:
            pk = st.parsed
            out_knl, t_ord = pk.kernel, pk.tgt_deriv_order
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            unit_cache: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                loc_exp = w.tree_indep.local_expansion(ord_lv)
                loc_ids = list(loc_exp.get_coefficient_identifiers())
                n_loc = len(loc_ids)
                loc_degs = np.array([sum(mi) for mi in loc_ids], dtype=np.int32)
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = float(w.level_to_rscale(lv)) if bool(getattr(loc_exp, "use_rscale", True)) else 1.0

                if (
                    common.get("target_basis_is_sumpy_taylor", True)
                    and t_ord == 0
                    and (self.is_homogeneous or ord_lv >= deg_H)
                ):
                    n_copy = min(n_loc, n_raw_H)
                    if loc_ids[:n_copy] != h_ids[:n_copy]:
                        raise RuntimeError("Sumpy local expansion prefix does not match LinearPDEConforming basis")
                    tail_cols = list(range(n_raw_H, n_loc))
                    if self.is_homogeneous:
                        if ord_lv not in unit_cache:
                            entry_u: dict[str, Any] = {
                                "tail_oct": _build_tail_oct(loc_exp, out_knl, 1.0, 1.0, tail_cols, 0, loc_ids)
                            }
                            if m_h_to_q_unit is not None:
                                d_mq = _mask_cross_parity(
                                    m_h_to_q_unit[:, :n_copy], h_par, h_par_raw[:n_copy]
                                )
                                entry_u["D_pmat"] = _pack_parity_matrix(
                                    queue, d_mq.astype(far_dt, copy=False), tol=0.0
                                )
                            unit_cache[ord_lv] = entry_u
                        tail_oct_dev = unit_cache[ord_lv]["tail_oct"]
                        d_pmat_0 = unit_cache[ord_lv].get("D_pmat")
                        h_sc = ((b_l / rs_l) ** loc_degs[:n_copy]).astype(far_dt)
                        tail_sc = ((b_l / rs_l) ** loc_degs[n_raw_H:]).astype(far_dt)
                    else:
                        tail_oct_dev = _build_tail_oct(loc_exp, out_knl, b_l, rs_l, tail_cols, 0, loc_ids)
                        d_pmat_0 = None
                        if lv in m_h_to_q_by_lev:
                            d_mq = _mask_cross_parity(
                                m_h_to_q_by_lev[lv][:, :n_copy], h_par, h_par_raw[:n_copy]
                            )
                            d_pmat_0 = _pack_parity_matrix(
                                queue, d_mq.astype(far_dt, copy=False), tol=0.0
                            )
                        h_sc = np.ones(n_copy, dtype=far_dt)
                        tail_sc = np.ones(max(n_loc - n_raw_H, 0), dtype=far_dt)
                    l2p_by_lev[lv] = {
                        "is_direct_add": d_pmat_0 is None,
                        "n_copy": n_copy,
                        "h_scale_dev": cla.to_device(queue, h_sc),
                        "D_pmat": d_pmat_0,
                        "tail_offset": n_raw_H,
                        "tail_oct_pmat": tail_oct_dev,
                        "tail_scale_dev": cla.to_device(queue, tail_sc) if tail_oct_dev is not None else None,
                    }
                    continue

                max_copy_deg = deg_H + t_ord if self.is_homogeneous else deg_H
                copy_cols = [i for i, d in enumerate(loc_degs.tolist()) if d <= max_copy_deg]
                n_copy = len(copy_cols)
                assert copy_cols == list(range(n_copy)), "Expected ascending total-degree ordering in Sumpy local expansion"
                copy_pars = [_mode_parity(loc_ids[i]) ^ pk.tgt_parity_flip for i in copy_cols]
                if self.is_homogeneous:
                    if ord_lv not in unit_cache:
                        assert P_H_base_unit is not None and V_H_base_unit is not None
                        v_k = self._probe_e2p(loc_exp, out_knl, pts_c_unit, 1.0, 1.0, col_indices=copy_cols)
                        _, d_pmat = _pack_proj_d(P_H_base_unit, V_H_base_unit, v_k, copy_pars)
                        tail_oct_dev = _build_tail_oct(
                            loc_exp, out_knl, 1.0, 1.0, list(range(n_copy, n_loc)), pk.tgt_parity_flip, loc_ids
                        )
                        unit_cache[ord_lv] = {"D_pmat": d_pmat, "tail_oct": tail_oct_dev}
                    d_pmat = unit_cache[ord_lv]["D_pmat"]
                    tail_oct_dev = unit_cache[ord_lv]["tail_oct"]
                    slice_sc = ((b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[:n_copy])).astype(far_dt)
                    tail_sc_dev = (
                        cla.to_device(queue, ((b_l ** (-t_ord)) * ((b_l / rs_l) ** loc_degs[n_copy:])).astype(far_dt))
                        if tail_oct_dev is not None
                        else None
                    )
                    tail_offset = n_copy
                else:
                    p_lv, v_lv = P_H_base_by_lev[lv], V_H_base_by_lev[lv]
                    v_k_all = self._probe_e2p(
                        loc_exp, out_knl, pts_c_unit, b_l, rs_l,
                        col_indices=list(range(n_loc if not cfg.truncate_l2p else n_copy)),
                    )
                    d_k, d_pmat = _pack_proj_d(p_lv, v_lv, v_k_all[:, :n_copy], copy_pars)
                    slice_sc = np.ones(n_copy, dtype=far_dt)
                    tail_oct_dev, tail_sc_dev, tail_offset = None, None, 0
                    if not cfg.truncate_l2p:
                        m_rem = v_k_all.copy()
                        m_rem[:, :n_copy] -= v_lv @ d_k
                        if float(np.max(np.abs(m_rem))) > 1e-14 * max(float(np.max(np.abs(v_k_all))), 1.0):
                            rem_par = [_mode_parity(mi) ^ pk.tgt_parity_flip for mi in loc_ids]
                            # A residual: its parity is checked against the
                            # rounding of what it is the difference of, not
                            # against its own, smaller scale.
                            tail_oct_dev = self._fold_and_pack_octant(
                                m_rem, rem_par, far_dt,
                                verify_tol=_residual_fold_tol(m_rem, v_k_all, v_lv, d_k),
                            )
                            tail_sc_dev = cla.to_device(queue, np.ones(n_loc, dtype=far_dt))
                l2p_by_lev[lv] = {
                    "is_direct_add": False,
                    "n_copy": n_copy,
                    "h_scale_dev": cla.to_device(queue, slice_sc),
                    "D_pmat": d_pmat,
                    "tail_offset": tail_offset,
                    "tail_oct_pmat": tail_oct_dev,
                    "tail_scale_dev": tail_sc_dev,
                }
            st.l2p_by_lev = l2p_by_lev

        self._parsed_srcs = parsed_srcs
        self._strength_usage = strength_usage
        self._p2m_level_cache: dict[tuple[int, int], tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array | None]] = {}
        self._l2p_box_cache: dict[int, tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array | None]] = {}
        self._setup_done = True

    def _alloc_output_zeros(self) -> Any:
        """Allocate zeroed target-potential buffers in ``self.output_dtype``."""
        w = self.wrangler
        if self.output_dtype == self.wrangler_dtype:
            return w.output_zeros()
        _, cla = _require_pyopencl()
        return obj_array_1d(
            [cla.zeros(w.queue, (self._nsources,), dtype=self.output_dtype) for _ in range(self.n_target_kernels)]
        )

    def form_multipoles(self, level_start_source_box_nrs, source_boxes, src_weights):
        """Form Sumpy multipole expansions via parity-blocked Chebyshev modal P2M."""
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx = w.queue, w._actx
        mpoles = w.multipole_expansion_zeros(actx)

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts, src_boxes_host = self._p2m_level_starts_host, self._p2m_src_boxes_host
        assert src_boxes_host is not None

        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        encoded_by_u: dict[int, tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]] = {}
        for u_idx in dict.fromkeys(self._strength_usage):
            src_wu = src_weights[u_idx].with_queue(queue)
            s_raw, s_act, s_evt = self._encode_src_modes(src_wu, is_weighted=True)
            encoded_by_u[u_idx] = (s_raw, s_act, s_evt)
            if (
                len(self._parsed_srcs) == 1
                and self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
            ):
                s_raw.add_event(s_evt)
                s_act.add_event(s_evt)
                self._cached_src_raw, self._cached_src_act, self._cached_src_w0_dev = s_raw, s_act, src_wu

        evt_last: cl.Event | None = None
        far_src_by_u: dict[int, tuple[pyopencl.array.Array, cl.Event]] = {}
        for s_idx, u_idx in enumerate(self._strength_usage):
            if u_idx not in far_src_by_u:
                _, src_act_dev, s_evt = encoded_by_u[u_idx]
                if np.dtype(src_act_dev.dtype) != self.far_dtype:
                    s_evt.wait()
                    far_act = src_act_dev.with_queue(queue).astype(self.far_dtype, queue=queue)
                    far_src_by_u[u_idx] = (
                        far_act,
                        cl.enqueue_marker(queue, wait_for=list(getattr(far_act, "events", ())) or None),
                    )
                else:
                    far_src_by_u[u_idx] = (src_act_dev, s_evt)
            src_act_far, s_evt = far_src_by_u[u_idx]
            evt = (
                s_evt
                if evt_last is None
                else cl.enqueue_marker(queue, wait_for=[evt_last, s_evt])
            )
            for lev in range(w.tree.nlevels):
                start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
                if start == stop:
                    continue
                src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
                cache_key = (lev, s_idx)
                if self.is_homogeneous:
                    pmats_ord, mp_degs, mp_use_rscale = self._p2m_by_order[int(w.level_orders[lev])]
                    pmat, src_d_ord = pmats_ord[s_idx]
                else:
                    pmat = self._p2m_by_lev[lev][s_idx]
                if cache_key not in self._p2m_level_cache:
                    lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                    act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                    dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                    if self.is_homogeneous:
                        b_l = float(w.tree.root_extent) * (0.5**lev)
                        rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                        out_sc_dev = cla.to_device(
                            queue, ((b_l ** (self.dim - src_d_ord)) * ((b_l / rs_l) ** mp_degs)).astype(self.far_dtype)
                        )
                    else:
                        out_sc_dev = None
                    self._p2m_level_cache[cache_key] = (
                        cla.to_device(queue, act_ids),
                        cla.to_device(queue, dst_ids),
                        out_sc_dev,
                    )
                act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[cache_key]
                evt = self._run_parity_matvec(
                    src_act_far, pmat, mp_view, n_boxes=stop - start,
                    src_idx_dev=act_ids_dev, dst_idx_dev=dst_ids_dev,
                    out_scale_dev=out_sc_dev, accumulate=(s_idx > 0), wait_for=[evt],
                )
                mp_view.add_event(evt)
            evt_last = evt

        return mpoles, w._stage_timing(timing_start)

    def eval_direct(self, mode_coefs, *, defer_decode: bool = False):
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        cl, _ = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        f_dev = mode_coefs.with_queue(queue)
        if can_reuse and self.config.verify_reuse_encoded_src and not getattr(w, "_pde_canonical_src_weights", False):
            assert self._cached_src_w0_dev is not None
            diff_max, ref_max = run_verify_canonical_weights(
                queue, self._cached_src_w0_dev, f_dev, self._box_gidx_c_dev,
                self._inv_w_unit_f64_dev, self._act_inv_vol_f64_dev,
                transform=self.config.transform, allocator=self._mem_pool,
            )
            is_narrow = np.dtype(f_dev.dtype) in (np.dtype(np.float32), np.dtype(np.complex64))
            can_reuse = diff_max <= ((1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0) + (1e-6 if is_narrow else 1e-13))

        cached_raw, cached_act = self._cached_src_raw, self._cached_src_act
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        if can_reuse:
            assert cached_raw is not None and cached_act is not None
            src_raw_dev, src_act_dev = cached_raw, cached_act
            reuse_evts = list(
                dict.fromkeys(
                    (*getattr(src_raw_dev, "events", ()), *getattr(src_act_dev, "events", ()))
                )
            )
            evt = (
                reuse_evts[0]
                if len(reuse_evts) == 1
                else cl.enqueue_marker(queue, wait_for=reuse_evts)
            )
        else:
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(f_dev, is_weighted=False)

        pot = self._alloc_output_zeros()
        pending_list: list[Any] = []
        for k_idx, st in enumerate(self._target_states):
            u_H, evt = self._eval_direct_target(st, src_raw_dev, src_act_dev, pot[k_idx], defer_decode=defer_decode, evt=evt)
            if u_H is not None:
                pending_list.append(u_H)
            pot[k_idx].add_event(evt)

        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev
        self._mem_pool.free_held()
        self._pending_h_accum = pending_list if defer_decode else None
        return pot, w._stage_timing(timing_start)

    def eval_locals(self, level_start_target_box_nrs, target_boxes, local_exps, *, out_pot: Any = None):
        """Fuse Sumpy local expansions into :math:`\\mathcal{H}_p` and decode once.

        When *out_pot* is provided, accumulates decoded potentials directly into
        *out_pot* in place, avoiding a duplicate ``O(N)`` output buffer.
        """
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx, alloc, plan, tf = w.queue, w._actx, self._mem_pool, self.plan, self.config.transform

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts, tboxes_host = self._l2p_level_starts_host, self._l2p_tgt_boxes_host
        assert tboxes_host is not None

        lev_views = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[start:stop], int(tgt_lev_start_ibox), loc_ids_on_device=True
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            if int(tgt_pos_dev.size) > 0:
                lev_views.append((lev, loc_view, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev))

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        accumulate_pot = out_pot is not None
        pot = out_pot if accumulate_pot else self._alloc_output_zeros()

        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx]
                if pending_in is not None
                else cla.zeros(queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc)
            )
            u_H_evts = list(getattr(u_H, "events", ()))
            evt = (
                u_H_evts[0]
                if len(u_H_evts) == 1
                else cl.enqueue_marker(queue, wait_for=u_H_evts)
            )
            extra_tail_by_lev = {}

            for lev, loc_view, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv, n_copy = int(tgt_pos_dev.size), int(info["n_copy"])
                wait_loc = [evt, *getattr(loc_view, "events", ())]

                if info["is_direct_add"]:
                    evt = run_direct_add_l2p(
                        queue, loc_view, tgt_pos_dev, loc_ids_dev, info["h_scale_dev"], u_H,
                        n_copy=n_copy, transform=tf, wait_for=wait_loc,
                    )
                else:
                    loc_in = cla.empty(queue, (n_lv, n_copy), dtype=self.far_dtype, allocator=alloc)
                    evt = run_gather_scale_slice(
                        queue, loc_view, loc_ids_dev, info["h_scale_dev"], loc_in,
                        slice_offset=0, n_slice=n_copy, transform=tf, wait_for=wait_loc,
                    )
                    evt = self._run_parity_matvec(
                        loc_in, info["D_pmat"], u_H, n_boxes=n_lv,
                        src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_dev,
                        accumulate=True, wait_for=[evt],
                    )
                    del loc_in

                tail_pmat, tail_sc_dev = info["tail_oct_pmat"], info["tail_scale_dev"]
                if tail_pmat is not None and tail_sc_dev is not None:
                    n_tail = tail_pmat.n_in
                    tail_in = cla.empty(queue, (n_lv, n_tail), dtype=self.far_dtype, allocator=alloc)
                    evt = run_gather_scale_slice(
                        queue, loc_view, loc_ids_dev, tail_sc_dev, tail_in,
                        slice_offset=int(info["tail_offset"]), n_slice=n_tail,
                        transform=tf, wait_for=[evt, *getattr(loc_view, "events", ())],
                    )
                    extra_tail_by_lev[lev] = (tail_in, tail_pmat, tgt_pos_dev, tgt_gidx_lv_dev)

            decode_wait = [evt, *(getattr(pot[k_idx], "events", ()) if accumulate_pot else ())]
            evt = self._decode_u_H_to_pot(
                u_H, pot[k_idx], accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev or None, wait_for=decode_wait,
            )
            del u_H
            extra_tail_by_lev.clear()
            pot[k_idx].add_event(evt)

        del pending_in
        self._mem_pool.free_held()
        return pot, w._stage_timing(timing_start)

    def _alloc_batch_output_zeros(self, n_rhs: int) -> Any:
        """Allocate zero-initialized ``(n_rhs, ntargets)`` device outputs per target kernel."""
        _, cla = _require_pyopencl()
        w = self.wrangler
        queue = w.queue
        ntargets = int(w.tree.ntargets)
        arrs = [
            cla.zeros(queue, (n_rhs, ntargets), dtype=w.dtype)
            for _ in self._target_states
        ]
        return obj_array_1d(arrs)

    def eval_direct_batch(
        self,
        mode_coefs_batch: Any,
        *,
        defer_decode: bool = False,
        rhs_axis: int = 0,
    ) -> tuple[Any, Any]:
        """Evaluate near-field List 1 across ``K`` simultaneous source densities via GEMM.

        Accepts ``mode_coefs_batch`` of shape ``(K, n_pts)`` (``rhs_axis=0``) or
        ``(n_pts, K)`` (``rhs_axis=-1``) and shares Chebyshev encoding,
        particular-solution projection, canonical orbit table loads, and octant
        butterfly decoding across all ``K`` right-hand sides.
        """
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue = w.queue

        f_kn_dev, in_is_dev, is_trailing = self._normalize_batch_rhs_input(
            mode_coefs_batch, rhs_axis=rhs_axis
        )
        n_rhs = int(f_kn_dev.shape[0])

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act_batch is not None
            and self._cached_src_raw_batch is not None
            and int(self._cached_src_act_batch.shape[1]) == n_rhs
        )
        c_raw, c_act = self._cached_src_raw_batch, self._cached_src_act_batch
        self._cached_src_raw_batch = self._cached_src_act_batch = None
        if can_reuse:
            assert c_raw is not None and c_act is not None
            src_raw_batch, src_act_batch = c_raw, c_act
            reuse_evts = list(
                dict.fromkeys(
                    (
                        *getattr(src_raw_batch, "events", ()),
                        *getattr(src_act_batch, "events", ()),
                    )
                )
            )
            evt = (
                reuse_evts[0]
                if len(reuse_evts) == 1
                else cl.enqueue_marker(queue, wait_for=reuse_evts)
            )
        else:
            src_raw_batch, src_act_batch, evt = self._encode_src_modes_batch(
                f_kn_dev, is_weighted=False
            )

        pot_kn = self._alloc_batch_output_zeros(n_rhs)
        pending_list: list[Any] = []
        for k_idx, st in enumerate(self._target_states):
            u_H, evt = self._eval_direct_target_batch(
                st,
                src_raw_batch,
                src_act_batch,
                pot_kn[k_idx],
                defer_decode=defer_decode,
                evt=evt,
            )
            if u_H is not None:
                pending_list.append(u_H)
            pot_kn[k_idx].add_event(evt)

        if src_raw_batch is not src_act_batch:
            del src_raw_batch
        del src_act_batch
        self._mem_pool.free_held()
        self._pending_h_accum_batch = pending_list if defer_decode else None

        if is_trailing:
            evt.wait()
            out_arrs = []
            for p_k in pot_kn:
                host_nk = np.ascontiguousarray(p_k.get(queue=queue).T)
                out_arrs.append(cla.to_device(queue, host_nk) if in_is_dev else host_nk)
            pot_out = obj_array_1d(out_arrs)
        elif not in_is_dev:
            evt.wait()
            pot_out = obj_array_1d([p_k.get(queue=queue) for p_k in pot_kn])
        else:
            pot_out = pot_kn
        return pot_out, w._stage_timing(timing_start)

    def form_multipoles_batch(
        self,
        level_start_source_box_nrs: Any,
        source_boxes: Any,
        src_weights_batch: Any,
        *,
        rhs_axis: int = 0,
    ) -> tuple[list[Any], Any]:
        """Form Sumpy multipole expansions across ``K`` simultaneous RHSs via batched P2M."""
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx = w.queue, w._actx

        if self._p2m_level_starts_host is None:
            self._p2m_level_starts_host = actx.to_numpy(level_start_source_box_nrs)
            self._p2m_src_boxes_host = actx.to_numpy(source_boxes)
        level_starts, src_boxes_host = (
            self._p2m_level_starts_host,
            self._p2m_src_boxes_host,
        )
        assert src_boxes_host is not None

        # Normalize list of source-weight fields (one (K, N) array per source strength).
        if (
            isinstance(src_weights_batch, np.ndarray)
            and src_weights_batch.dtype == object
        ) or isinstance(src_weights_batch, (list, tuple)):
            field_list = list(src_weights_batch)
        else:
            field_list = [src_weights_batch]

        self._cached_src_raw_batch = self._cached_src_act_batch = None
        encoded_by_u: dict[int, tuple[pyopencl.array.Array, pyopencl.array.Array, cl.Event]] = {}
        n_rhs = 0
        for u_idx in dict.fromkeys(self._strength_usage):
            src_wu_kn, _, _ = self._normalize_batch_rhs_input(
                field_list[u_idx], rhs_axis=rhs_axis
            )
            n_rhs = int(src_wu_kn.shape[0])
            s_raw, s_act, s_evt = self._encode_src_modes_batch(
                src_wu_kn, is_weighted=True
            )
            encoded_by_u[u_idx] = (s_raw, s_act, s_evt)
            if (
                len(self._parsed_srcs) == 1
                and self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
            ):
                s_raw.add_event(s_evt)
                s_act.add_event(s_evt)
                self._cached_src_raw_batch, self._cached_src_act_batch = s_raw, s_act

        mpoles_list = [w.multipole_expansion_zeros(actx) for _ in range(n_rhs)]
        if n_rhs == 0:
            return mpoles_list, w._stage_timing(timing_start)

        evt_last: cl.Event | None = None
        for s_idx, u_idx in enumerate(self._strength_usage):
            _, src_act_batch, s_evt = encoded_by_u[u_idx]
            if np.dtype(src_act_batch.dtype) != self.far_dtype:
                s_evt.wait()
                src_act_far = src_act_batch.with_queue(queue).astype(
                    self.far_dtype, queue=queue
                )
                s_evt = cl.enqueue_marker(
                    queue, wait_for=list(getattr(src_act_far, "events", ())) or None
                )
            else:
                src_act_far = src_act_batch
            evt = (
                s_evt
                if evt_last is None
                else cl.enqueue_marker(queue, wait_for=[evt_last, s_evt])
            )
            n_act_tot = self.plan.n_active_boxes * n_rhs
            for lev in range(w.tree.nlevels):
                start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
                if start == stop:
                    continue
                n_lv = stop - start
                src_lev_start_ibox, _ = w.multipole_expansions_view(mpoles_list[0], lev)
                cache_key = (lev, s_idx)
                if self.is_homogeneous:
                    pmats_ord, mp_degs, mp_use_rscale = self._p2m_by_order[
                        int(w.level_orders[lev])
                    ]
                    pmat, src_d_ord = pmats_ord[s_idx]
                else:
                    pmat = self._p2m_by_lev[lev][s_idx]
                if cache_key not in self._p2m_level_cache:
                    lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                    act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                    dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                    if self.is_homogeneous:
                        b_l = float(w.tree.root_extent) * (0.5**lev)
                        rs_l = float(w.level_to_rscale(lev)) if mp_use_rscale else 1.0
                        out_sc_dev = cla.to_device(
                            queue,
                            (
                                (b_l ** (self.dim - src_d_ord))
                                * ((b_l / rs_l) ** mp_degs)
                            ).astype(self.far_dtype),
                        )
                    else:
                        out_sc_dev = None
                    self._p2m_level_cache[cache_key] = (
                        cla.to_device(queue, act_ids),
                        cla.to_device(queue, dst_ids),
                        out_sc_dev,
                    )
                act_ids_dev, dst_ids_dev, out_sc_dev = self._p2m_level_cache[cache_key]
                n_lv_k = n_lv * n_rhs
                mp_batch_dev = cla.empty(
                    queue, (n_lv, n_rhs, pmat.n_out), dtype=self.far_dtype, allocator=self._mem_pool
                )
                evt = self._run_parity_matvec(
                    src_act_far.reshape(n_act_tot, self.n_src),
                    pmat,
                    mp_batch_dev.reshape(n_lv_k, pmat.n_out),
                    n_boxes=n_lv_k,
                    src_idx_dev=self._get_batch_box_indices(act_ids_dev, n_lv, n_rhs),
                    dst_idx_dev=self._get_box_range(n_lv_k),
                    out_scale_dev=out_sc_dev,
                    accumulate=False,
                    wait_for=[evt],
                )
                evt.wait()
                mp_batch_h = mp_batch_dev.get(queue=queue)
                dst_ids_h = dst_ids_dev.get(queue=queue)
                del mp_batch_dev
                for k_i in range(n_rhs):
                    _, mp_view = w.multipole_expansions_view(mpoles_list[k_i], lev)
                    mp_h = mp_view.get(queue=queue)
                    if s_idx > 0:
                        mp_h[dst_ids_h] += mp_batch_h[:, k_i, :]
                    else:
                        mp_h[dst_ids_h] = mp_batch_h[:, k_i, :]
                    mp_view.set(np.ascontiguousarray(mp_h), queue=queue)
                evt = cl.enqueue_marker(queue)
            evt_last = evt

        return mpoles_list, w._stage_timing(timing_start)

    def eval_locals_batch(
        self,
        level_start_target_box_nrs: Any,
        target_boxes: Any,
        local_exps_list: Sequence[Any],
        *,
        out_pot_batch: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse batched Sumpy local expansions into :math:`\\mathcal{H}_p` and decode once."""
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        timing_start = w._start_stage_timing()
        queue, actx, alloc, plan, tf = (
            w.queue,
            w._actx,
            self._mem_pool,
            self.plan,
            self.config.transform,
        )
        n_rhs = len(local_exps_list)

        if self._l2p_level_starts_host is None:
            self._l2p_level_starts_host = actx.to_numpy(level_start_target_box_nrs)
            self._l2p_tgt_boxes_host = actx.to_numpy(target_boxes)
        level_starts, tboxes_host = (
            self._l2p_level_starts_host,
            self._l2p_tgt_boxes_host,
        )
        assert tboxes_host is not None

        lev_views = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, _loc0 = w.local_expansions_view(local_exps_list[0], lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[start:stop],
                    int(tgt_lev_start_ibox),
                    loc_ids_on_device=True,
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            if int(tgt_pos_dev.size) > 0:
                stacked_h = np.stack(
                    [
                        w.local_expansions_view(le, lev)[1].get(queue=queue)
                        for le in local_exps_list
                    ],
                    axis=0,
                )
                loc_stacked_dev = cla.to_device(
                    queue, np.ascontiguousarray(stacked_h), allocator=alloc
                )
                lev_views.append(
                    (lev, loc_stacked_dev, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev)
                )

        pending_in = self._pending_h_accum_batch
        self._pending_h_accum_batch = None
        accumulate_pot = out_pot_batch is not None
        pot_kn = (
            out_pot_batch if accumulate_pot else self._alloc_batch_output_zeros(n_rhs)
        )

        n_tot = plan.n_tboxes * n_rhs
        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx]
                if pending_in is not None
                else cla.zeros(
                    queue,
                    (plan.n_tboxes, n_rhs, self.n_tgt_H),
                    dtype=self.dtype,
                    allocator=alloc,
                )
            )
            u_H_evts = list(getattr(u_H, "events", ()))
            evt = (
                u_H_evts[0]
                if len(u_H_evts) == 1
                else cl.enqueue_marker(queue, wait_for=u_H_evts)
            )
            extra_tail_by_lev: dict[
                int,
                tuple[pyopencl.array.Array, _ParitySparseMatrixDev, pyopencl.array.Array, pyopencl.array.Array | None],
            ] = {}

            for lev, loc_stacked_dev, tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv, n_copy = int(tgt_pos_dev.size), int(info["n_copy"])
                n_lv_k = n_lv * n_rhs
                wait_loc = [evt, *getattr(loc_stacked_dev, "events", ())]

                if info["is_direct_add"]:
                    evt = run_direct_add_l2p_batch(
                        queue,
                        loc_stacked_dev,
                        tgt_pos_dev,
                        loc_ids_dev,
                        info["h_scale_dev"],
                        u_H,
                        n_copy=n_copy,
                        transform=tf,
                        wait_for=wait_loc,
                    )
                else:
                    loc_in = cla.empty(
                        queue,
                        (n_lv, n_rhs, n_copy),
                        dtype=self.far_dtype,
                        allocator=alloc,
                    )
                    evt = run_gather_scale_slice_batch(
                        queue,
                        loc_stacked_dev,
                        loc_ids_dev,
                        info["h_scale_dev"],
                        loc_in,
                        slice_offset=0,
                        n_slice=n_copy,
                        transform=tf,
                        wait_for=wait_loc,
                    )
                    evt = self._run_parity_matvec(
                        loc_in.reshape(n_lv_k, n_copy),
                        info["D_pmat"],
                        u_H.reshape(n_tot, self.n_tgt_H),
                        n_boxes=n_lv_k,
                        src_idx_dev=self._get_box_range(n_lv_k),
                        dst_idx_dev=self._get_batch_box_indices(
                            tgt_pos_dev, n_lv, n_rhs
                        ),
                        accumulate=True,
                        wait_for=[evt],
                    )
                    del loc_in

                tail_pmat, tail_sc_dev = info["tail_oct_pmat"], info["tail_scale_dev"]
                if tail_pmat is not None and tail_sc_dev is not None:
                    n_tail = tail_pmat.n_in
                    tail_in = cla.empty(
                        queue,
                        (n_lv, n_rhs, n_tail),
                        dtype=self.far_dtype,
                        allocator=alloc,
                    )
                    evt = run_gather_scale_slice_batch(
                        queue,
                        loc_stacked_dev,
                        loc_ids_dev,
                        tail_sc_dev,
                        tail_in,
                        slice_offset=int(info["tail_offset"]),
                        n_slice=n_tail,
                        transform=tf,
                        wait_for=[evt, *getattr(loc_stacked_dev, "events", ())],
                    )
                    extra_tail_by_lev[lev] = (
                        tail_in,
                        tail_pmat,
                        tgt_pos_dev,
                        tgt_gidx_lv_dev,
                    )

            decode_wait = [
                evt,
                *(getattr(pot_kn[k_idx], "events", ()) if accumulate_pot else ()),
            ]
            evt = self._decode_u_H_to_pot_batch(
                u_H,
                pot_kn[k_idx],
                accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev or None,
                wait_for=decode_wait,
            )
            del u_H
            extra_tail_by_lev.clear()
            pot_kn[k_idx].add_event(evt)

        lev_views.clear()
        del pending_in
        self._mem_pool.free_held()
        return pot_kn, w._stage_timing(timing_start)
