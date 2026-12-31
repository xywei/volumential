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
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _parse_pde_kernel,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine._base import BasePDEConformingEngine
from volumential.fmm.pde_conforming.engine._helpers import (
    _merge_events,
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
        """Drop any cached per-pass buffers (safe to call in ``finally``)."""
        super().clear_transient_state()
        self._cached_src_w0_dev = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for a Sumpy *wrangler*."""
        import sumpy.expansion.local as sel
        import sumpy.expansion.multipole as sem

        tree, dtype = wrangler.tree, np.dtype(wrangler.dtype)
        dim = int(tree.dimensions)
        if dtype.kind not in ("f", "c"):
            return False, f"unsupported dtype={dtype}"
        if getattr(wrangler, "screened_mixed_split", False):
            return False, "screened_mixed_split is active"
        ok, reason, parsed_tgts = (
            BasePDEConformingEngine._check_common_compatibility(
                wrangler, device_tree=tree, root_extent=float(tree.root_extent),
                dim=dim, counts=tree.box_target_counts_nonchild.get(wrangler.queue),
                box_levels=tree.box_levels.get(wrangler.queue),
            )
        )
        if not ok:
            return False, reason

        ref0, t_knls = parsed_tgts[0], wrangler.tree_indep.target_kernels
        kkw = wrangler.kernel_extra_kwargs or {}
        needs_cplx = any(
            isinstance(v, complex) and v.imag != 0.0
            for v in (ref0.sigma, ref0.mu, ref0.nu)
        ) or any(k.is_complex_valued for k in t_knls)
        if needs_cplx and dtype.kind != "c":
            return False, f"complex kernel requires complex dtype, got {dtype}"

        src_knls = getattr(wrangler.tree_indep, "expansion_source_kernels", None)
        if not src_knls:
            return False, "missing expansion source kernels"
        parsed_srcs: list[_ParsedPDEKernel] = []
        for sk in src_knls:
            ps = _parse_pde_kernel(sk, kkw)
            if (
                ps is None
                or ps.base_kernel != ref0.base_kernel
                or ps.tgt_deriv_order != 0
            ):
                return False, f"unsupported expansion source kernel {sk!r}"
            parsed_srcs.append(ps)
        su = getattr(wrangler.tree_indep, "strength_usage", None)
        if su is not None and (
            len(su) != len(parsed_srcs)
            or any(
                isinstance(u, bool)
                or not isinstance(u, (int, np.integer))
                or int(u) < 0
                for u in su
            )
        ):
            return False, f"unsupported strength_usage={su!r}"
        allowed = {tuple(sorted(ps.src_axes)) for ps in parsed_srcs}
        for pk in parsed_tgts:
            mismatch = (
                sorted(pk.src_axes) != sorted(parsed_srcs[0].src_axes)
                if len(parsed_srcs) == 1
                else (
                    pk.src_deriv_order != 0
                    and tuple(sorted(pk.src_axes)) not in allowed
                )
            )
            if mismatch:
                src_lbl = src_knls[0] if len(parsed_srcs) == 1 else src_knls
                return (
                    False,
                    f"source-derivative mismatch between target {pk.kernel!r} "
                    f"and source{'s' if len(parsed_srcs) > 1 else ''} {src_lbl!r}",
                )
        for o in sorted({int(v) for v in wrangler.level_orders}):
            mp = wrangler.tree_indep.multipole_expansion(o)
            loc = wrangler.tree_indep.local_expansion(o)
            if not isinstance(
                mp, sem.LinearPDEConformingVolumeTaylorMultipoleExpansion
            ):
                return (
                    False,
                    f"multipole expansion {type(mp).__name__} is not "
                    "LinearPDEConforming",
                )
            if not isinstance(
                loc, sel.LinearPDEConformingVolumeTaylorLocalExpansion
            ):
                return (
                    False,
                    f"local expansion {type(loc).__name__} is not "
                    "LinearPDEConforming",
                )
        return True, "ok"

    def _probe_e2p(
        self, loc_exp: Any, out_knl: Any, pts_c_unit: np.ndarray,
        b_ext: float, rscale: float, col_indices: list[int] | None = None,
    ) -> np.ndarray:
        """Probe Sumpy ``E2PFromSingleBox(loc_exp, [out_knl])`` at *b_ext*."""
        return self._probe_sumpy_e2p_basis(
            self.wrangler._actx, loc_exp, out_knl, pts_c_unit, b_ext, rscale,
            dim=int(self.wrangler.tree.dimensions), col_indices=col_indices,
            probe_dtype=np.complex128 if self.dtype.kind == "c" else np.float64,
            out_dtype=self.dtype,
        )

    def _probe_p2m(
        self, mp_exp: Any, source_kernels: list[Any], pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray, V_src: np.ndarray, b_ext: float, rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy ``P2EFromSingleBox(mp_exp, source_kernels)`` at *b_ext*."""
        from sumpy.p2e import P2EFromSingleBox

        actx, dim = self.wrangler._actx, int(self.wrangler.tree.dimensions)
        n_q, n_src = V_src.shape
        str_dt = np.complex128 if self.dtype.kind == "c" else np.float64
        str_p = np.ascontiguousarray(
            ((b_ext**dim) * w_c_unit[:, None] * V_src).T.ravel(), dtype=str_dt
        )
        starts = _compact_index_array(
            np.arange(n_src + 1, dtype=np.int64) * int(n_q)
        )
        mp_dev = _unwrap_single(
            P2EFromSingleBox(mp_exp, source_kernels)(
                actx,
                centers=actx.from_numpy(np.zeros((dim, n_src), dtype=np.float64)),
                sources=actx.from_numpy(np.tile(b_ext * pts_c_unit, (1, n_src))),
                source_boxes=actx.from_numpy(np.arange(n_src, dtype=np.int32)),
                box_source_starts=actx.from_numpy(starts),
                box_source_counts_nonchild=actx.from_numpy(
                    np.full(n_src, n_q, dtype=np.int32)
                ),
                strengths=[actx.from_numpy(str_p)], rscale=float(rscale),
                nboxes=n_src, tgt_base_ibox=0,
                **(self.wrangler.kernel_extra_kwargs or {}),
            )
        )
        return np.ascontiguousarray(actx.to_numpy(mp_dev).T, dtype=self.dtype)

    def _ensure_setup(self) -> None:
        """Build shared List 1 tables, Sumpy Chebyshev P2M, and fused L2P."""
        if self._setup_done:
            return
        _, cla = _require_pyopencl()
        import sumpy.expansion.local as sel

        w, cfg = self.wrangler, self.config
        queue, tree, trav = w.queue, w.tree, w.traversal
        dim, dtype = int(tree.dimensions), np.dtype(w.dtype)
        kkw = w.kernel_extra_kwargs or {}
        src_knls = list(w.tree_indep.expansion_source_kernels)
        parsed_srcs = [p for k in src_knls if (p := _parse_pde_kernel(k, kkw))]
        assert len(parsed_srcs) == len(src_knls)
        raw_su = getattr(w.tree_indep, "strength_usage", None)
        strength_usage = (
            tuple(int(u) for u in raw_su)
            if raw_su is not None else tuple(range(len(parsed_srcs)))
        )

        def _probe_basis(
            loc_H: Any, base_knl: Any, pts_u: np.ndarray, deg_H: int,
            n_tgt_H: int, b_l: float | None, lv: int | None,
        ) -> np.ndarray:
            """Probe Sumpy conforming Taylor basis on unit or level *lv* box."""
            if lv is None or b_l is None:
                return self._probe_e2p(loc_H, base_knl, pts_u, 1.0, 1.0)
            ord_lv = int(w.level_orders[lv])
            loc_lv = w.tree_indep.local_expansion(ord_lv)
            use_rs = bool(
                getattr(loc_lv, "use_rscale", getattr(loc_H, "use_rscale", True))
            )
            rs_l = float(w.level_to_rscale(lv)) if use_rs else 1.0
            if ord_lv >= deg_H:
                return self._probe_e2p(
                    loc_lv, base_knl, pts_u, b_l, rs_l,
                    col_indices=list(range(n_tgt_H)),
                )
            return self._probe_e2p(
                sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                    base_knl, deg_H, use_rscale=use_rs
                ),
                base_knl, pts_u, b_l, rs_l,
            )

        tb_h, ns_h, nl_h, nl_d = _resolve_list1_traversal_arrays(
            trav, tree, queue, cfg.traversal_mode
        )
        c = self._setup_common(
            device_tree=tree, root_extent=float(tree.root_extent),
            nsources=int(tree.nsources), dim=dim, dtype=dtype,
            inv_scale_factor=1.0,
            raw_counts=tree.box_target_counts_nonchild.get(queue),
            box_centers_host=tree.box_centers.get(queue),
            box_levels_host=tree.box_levels.get(queue).astype(np.int32),
            box_starts_tgt_host=tree.box_target_starts.get(queue),
            box_starts_src_host=tree.box_source_starts.get(queue),
            trav_tboxes_host=tb_h, trav_nstarts_host=ns_h,
            trav_nlists_host=nl_h, nlists_dev=nl_d,
            probe_conforming_basis=_probe_basis,
            engine_name="PDEConformingBoxcodeEngine",
        )
        pts_u, w_u, V_src, h_ids = (
            c["pts_c_unit"], c["w_c_unit"], c["V_src"], c["h_ids"]
        )
        h_par_raw, h_par, n_raw_H = (
            [_mode_parity(mi) for mi in h_ids], list(c["tgt_par"]), len(h_ids)
        )
        deg_H, far_dt = self.harm_deg, self.far_dtype

        self._p2m_by_order: dict[
            int, tuple[list[tuple[_ParitySparseMatrixDev, int]], np.ndarray, bool]
        ] = {}
        self._p2m_by_lev: dict[int, list[_ParitySparseMatrixDev]] = {}
        pack_p2m = lambda mp, sk, b, rs: _pack_parity_matrix(  # noqa: E731
            queue, self._probe_p2m(mp, [sk], pts_u, w_u, V_src, b, rs).astype(
                far_dt, copy=False
            )
        )
        if self.is_homogeneous:
            for ov in sorted({int(o) for o in w.level_orders}):
                mp = w.tree_indep.multipole_expansion(ov)
                degs = np.array(
                    [sum(mi) for mi in mp.get_coefficient_identifiers()], np.int32
                )
                pmats = [
                    (pack_p2m(mp, sk, 1.0, 1.0), ps.src_deriv_order)
                    for sk, ps in zip(src_knls, parsed_srcs, strict=True)
                ]
                self._p2m_by_order[ov] = (
                    pmats, degs, bool(getattr(mp, "use_rscale", True))
                )
        else:
            for lv in self._active_src_levels:
                mp = w.tree_indep.multipole_expansion(int(w.level_orders[lv]))
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = (
                    float(w.level_to_rscale(lv))
                    if bool(getattr(mp, "use_rscale", True)) else 1.0
                )
                self._p2m_by_lev[lv] = [
                    pack_p2m(mp, sk, b_l, rs_l) for sk in src_knls
                ]

        def _tail_oct(
            loc_exp: Any, out_knl: Any, b_e: float, r_s: float,
            cols: list[int], pf: int, loc_ids: list[Any],
        ) -> _ParitySparseMatrixDev | None:
            """Probe and fold high-order local tail columns into octant format."""
            if cfg.truncate_l2p or not cols:
                return None
            mt = self._probe_e2p(loc_exp, out_knl, pts_u, b_e, r_s, col_indices=cols)
            return self._fold_and_pack_octant(
                mt, [_mode_parity(loc_ids[i]) ^ pf for i in cols], far_dt
            )

        def _pack_mq(m_mat: np.ndarray | None, nc: int) -> Any:
            """Pack optional basis-change matrix ``M_H_to_Q`` into parity CSR."""
            if m_mat is None:
                return None
            dm = _mask_cross_parity(m_mat[:, :nc], h_par, h_par_raw[:nc])
            return _pack_parity_matrix(queue, dm.astype(far_dt, copy=False), tol=0.0)

        is_st = c.get("target_basis_is_sumpy_taylor", True)
        for st in self._target_states:
            pk = st.parsed
            out_knl, t_ord = pk.kernel, pk.tgt_deriv_order
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            uc: dict[int, tuple[Any, Any]] = {}
            for lv in self._active_tgt_levels:
                ov = int(w.level_orders[lv])
                loc_exp = w.tree_indep.local_expansion(ov)
                l_ids = list(loc_exp.get_coefficient_identifiers())
                n_loc = len(l_ids)
                l_degs = np.array([sum(mi) for mi in l_ids], dtype=np.int32)
                b_l = float(tree.root_extent) * (0.5**lv)
                rs_l = (
                    float(w.level_to_rscale(lv))
                    if bool(getattr(loc_exp, "use_rscale", True)) else 1.0
                )
                if is_st and t_ord == 0 and (self.is_homogeneous or ov >= deg_H):
                    n_copy = min(n_loc, n_raw_H)
                    if l_ids[:n_copy] != h_ids[:n_copy]:
                        raise RuntimeError(
                            "Sumpy local expansion prefix does not match "
                            "LinearPDEConforming basis"
                        )
                    t_cols = list(range(n_raw_H, n_loc))
                    if self.is_homogeneous:
                        if ov not in uc:
                            uc[ov] = (
                                _pack_mq(c["m_h_to_q_unit"], n_copy),
                                _tail_oct(
                                    loc_exp, out_knl, 1.0, 1.0, t_cols, 0, l_ids
                                ),
                            )
                        d_pmat, tail_oct = uc[ov]
                        h_sc = ((b_l / rs_l) ** l_degs[:n_copy]).astype(far_dt)
                        t_sc = ((b_l / rs_l) ** l_degs[n_raw_H:]).astype(far_dt)
                    else:
                        d_pmat = _pack_mq(c["m_h_to_q_by_lev"].get(lv), n_copy)
                        tail_oct = _tail_oct(
                            loc_exp, out_knl, b_l, rs_l, t_cols, 0, l_ids
                        )
                        h_sc = np.ones(n_copy, dtype=far_dt)
                        t_sc = np.ones(max(n_loc - n_raw_H, 0), dtype=far_dt)
                    is_da, t_off = d_pmat is None, n_raw_H
                    t_sc_d = (
                        cla.to_device(queue, t_sc) if tail_oct is not None else None
                    )
                else:
                    mdeg = deg_H + t_ord if self.is_homogeneous else deg_H
                    ccols = [i for i, d in enumerate(l_degs.tolist()) if d <= mdeg]
                    n_copy = len(ccols)
                    assert ccols == list(range(n_copy)), (
                        "Expected ascending total-degree ordering in "
                        "Sumpy local expansion"
                    )
                    cpars = [
                        _mode_parity(l_ids[i]) ^ pk.tgt_parity_flip for i in ccols
                    ]
                    is_da = False
                    if self.is_homogeneous:
                        if ov not in uc:
                            vk = self._probe_e2p(
                                loc_exp, out_knl, pts_u, 1.0, 1.0, col_indices=ccols
                            )
                            dp_u, _ = self._project_l2p_and_tail(
                                c["P_H_base_unit"], c["V_H_base_unit"], vk, w_u,
                                proj_dt=dtype, pack_dt=far_dt, truncate=True,
                                h_par=h_par, copy_pars=cpars,
                            )
                            uc[ov] = (
                                dp_u,
                                _tail_oct(
                                    loc_exp, out_knl, 1.0, 1.0,
                                    list(range(n_copy, n_loc)),
                                    pk.tgt_parity_flip, l_ids,
                                ),
                            )
                        d_pmat, tail_oct = uc[ov]
                        fac = b_l ** (-t_ord)
                        h_sc = (fac * ((b_l / rs_l) ** l_degs[:n_copy])).astype(
                            far_dt
                        )
                        t_sc = (fac * ((b_l / rs_l) ** l_degs[n_copy:])).astype(
                            far_dt
                        )
                        t_sc_d = (
                            cla.to_device(queue, t_sc)
                            if tail_oct is not None else None
                        )
                        t_off = n_copy
                    else:
                        n_pr = n_loc if not cfg.truncate_l2p else n_copy
                        vk_all = self._probe_e2p(
                            loc_exp, out_knl, pts_u, b_l, rs_l,
                            col_indices=list(range(n_pr)),
                        )
                        rem_p = [
                            _mode_parity(mi) ^ pk.tgt_parity_flip for mi in l_ids
                        ]
                        d_pmat, tail_oct = self._project_l2p_and_tail(
                            c["P_H_base_by_lev"][lv], c["V_H_base_by_lev"][lv],
                            vk_all, w_u, n_copy=n_copy, proj_dt=dtype,
                            pack_dt=far_dt, truncate=bool(cfg.truncate_l2p),
                            h_par=h_par, copy_pars=cpars, rem_pars=rem_p,
                        )
                        h_sc, t_off = np.ones(n_copy, dtype=far_dt), 0
                        t_sc_d = (
                            cla.to_device(queue, np.ones(n_loc, dtype=far_dt))
                            if tail_oct is not None else None
                        )
                l2p_by_lev[lv] = {
                    "is_direct_add": is_da, "n_copy": n_copy,
                    "h_scale_dev": cla.to_device(queue, h_sc), "D_pmat": d_pmat,
                    "tail_offset": t_off, "tail_oct_pmat": tail_oct,
                    "tail_scale_dev": t_sc_d,
                }
            st.l2p_by_lev = l2p_by_lev

        self._parsed_srcs, self._strength_usage = parsed_srcs, strength_usage
        self._p2m_level_cache: dict[tuple[int, int], tuple[Any, Any, Any]] = {}
        self._l2p_box_cache: dict[int, tuple[Any, Any, Any]] = {}
        self._setup_done = True

    def _alloc_output_zeros(self, n_rhs: int | None = None) -> Any:
        """Allocate zeroed single-RHS or batched output buffers per kernel."""
        _, cla = _require_pyopencl()
        w = self.wrangler
        if n_rhs is None:
            if self.output_dtype == self.wrangler_dtype:
                return w.output_zeros()
            return obj_array_1d([
                cla.zeros(w.queue, (self._nsources,), dtype=self.output_dtype)
                for _ in range(self.n_target_kernels)
            ])
        return obj_array_1d([
            cla.zeros(w.queue, (n_rhs, int(w.tree.ntargets)), dtype=w.dtype)
            for _ in self._target_states
        ])

    def _get_p2m_level_entry(
        self, lev: int, s_idx: int, src_lev_start_ibox: int,
        src_boxes_host: np.ndarray, start: int, stop: int,
    ) -> tuple[_ParitySparseMatrixDev, Any, Any, Any]:
        """Resolve P2M matrix and cached level index/scale arrays."""
        _, cla = _require_pyopencl()
        w, queue = self.wrangler, self.wrangler.queue
        if self.is_homogeneous:
            pmats, mp_degs, use_rs = self._p2m_by_order[int(w.level_orders[lev])]
            pmat, src_d = pmats[s_idx]
        else:
            pmat = self._p2m_by_lev[lev][s_idx]
            mp_degs, use_rs, src_d = None, False, 0

        key = (lev, s_idx)
        if key not in self._p2m_level_cache:
            lb = src_boxes_host[start:stop].astype(np.int32)
            out_sc = None
            if self.is_homogeneous:
                assert mp_degs is not None
                b_l = float(w.tree.root_extent) * (0.5**lev)
                rs_l = float(w.level_to_rscale(lev)) if use_rs else 1.0
                sc = (b_l ** (self.dim - src_d)) * ((b_l / rs_l) ** mp_degs)
                out_sc = cla.to_device(queue, sc.astype(self.far_dtype))
            dst_ids = (lb - int(src_lev_start_ibox)).astype(np.int32)
            self._p2m_level_cache[key] = (
                cla.to_device(queue, self._box_to_active[lb].astype(np.int32)),
                cla.to_device(queue, dst_ids),
                out_sc,
            )
        return pmat, *self._p2m_level_cache[key]

    def _cast_far_src(
        self, src_act: pyopencl.array.Array, s_evt: cl.Event
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Cast encoded source modes to ``self.far_dtype`` if narrower."""
        q = self.wrangler.queue
        if np.dtype(src_act.dtype) == self.far_dtype:
            return src_act, s_evt
        s_evt.wait()
        far = src_act.with_queue(q).astype(self.far_dtype, queue=q)
        return far, _merge_events(q, far)

    def _get_level_starts(
        self, kind: str, level_starts_dev: Any, boxes_dev: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cache host P2M or L2P level-start and box-index arrays."""
        s_attr = f"_{kind}_level_starts_host"
        b_attr = f"_{kind}_{'src' if kind == 'p2m' else 'tgt'}_boxes_host"
        if getattr(self, s_attr) is None:
            actx = self.wrangler._actx
            setattr(self, s_attr, actx.to_numpy(level_starts_dev))
            setattr(self, b_attr, actx.to_numpy(boxes_dev))
        return getattr(self, s_attr), getattr(self, b_attr)

    def _form_multipoles_core(
        self, level_start_source_box_nrs: Any, source_boxes: Any,
        src_weights: Any, *, rhs_axis: int | None,
    ) -> tuple[Any, Any]:
        """Unified single-RHS and batched Sumpy Chebyshev modal P2M."""
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        t0 = w._start_stage_timing()
        q, actx, batched = w.queue, w._actx, rhs_axis is not None
        lstarts, sboxes_h = self._get_level_starts(
            "p2m", level_start_source_box_nrs, source_boxes
        )
        can_cache = (
            len(self._parsed_srcs) == 1
            and self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
        )
        if batched:
            is_seq = (
                isinstance(src_weights, np.ndarray) and src_weights.dtype == object
            ) or isinstance(src_weights, (list, tuple))
            fields = list(src_weights) if is_seq else [src_weights]
            self._cached_src_raw_batch = self._cached_src_act_batch = None
        else:
            fields = src_weights
            self._cached_src_raw = self._cached_src_act = None
            self._cached_src_w0_dev = None

        enc_u: dict[int, tuple[Any, Any, Any]] = {}
        n_rhs = 1
        for u_idx in dict.fromkeys(self._strength_usage):
            if batched:
                assert rhs_axis is not None
                sw, _, _ = self._normalize_batch_rhs_input(
                    fields[u_idx], rhs_axis=rhs_axis
                )
                n_rhs = int(sw.shape[0])
                sr, sa, sev = self._encode_src_modes_batch(sw, is_weighted=True)
            else:
                f_u: Any = fields[u_idx]
                sw = f_u.with_queue(q)
                sr, sa, sev = self._encode_src_modes(sw, is_weighted=True)
            enc_u[u_idx] = (sr, sa, sev)
            if can_cache:
                sr.add_event(sev)
                sa.add_event(sev)
                if batched:
                    self._cached_src_raw_batch, self._cached_src_act_batch = sr, sa
                else:
                    self._cached_src_raw, self._cached_src_act = sr, sa
                    self._cached_src_w0_dev = sw

        mpoles: Any = (
            [w.multipole_expansion_zeros(actx) for _ in range(n_rhs)]
            if batched else w.multipole_expansion_zeros(actx)
        )
        if batched and n_rhs == 0:
            return mpoles, w._stage_timing(t0)

        evt_last: cl.Event | None = None
        far_u: dict[int, tuple[Any, Any]] = {}
        n_act_tot = self.plan.n_active_boxes * n_rhs
        for s_idx, u_idx in enumerate(self._strength_usage):
            if u_idx not in far_u:
                far_u[u_idx] = self._cast_far_src(enc_u[u_idx][1], enc_u[u_idx][2])
            s_far, sev = far_u[u_idx]
            evt = (
                sev if evt_last is None
                else cl.enqueue_marker(q, wait_for=[evt_last, sev])
            )
            for lev in range(w.tree.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                n_lv = s1 - s0
                l_start, mp0 = w.multipole_expansions_view(
                    mpoles[0] if batched else mpoles, lev
                )
                pmat, act_d, dst_d, out_sc = self._get_p2m_level_entry(
                    lev, s_idx, int(l_start), sboxes_h, s0, s1
                )
                if not batched:
                    evt = self._run_parity_matvec(
                        s_far, pmat, mp0, n_boxes=n_lv, src_idx_dev=act_d,
                        dst_idx_dev=dst_d, out_scale_dev=out_sc,
                        accumulate=(s_idx > 0), wait_for=[evt],
                    )
                    mp0.add_event(evt)
                else:
                    n_lk = n_lv * n_rhs
                    mp_b = cla.empty(
                        q, (n_lv, n_rhs, pmat.n_out),
                        dtype=self.far_dtype, allocator=self._mem_pool,
                    )
                    evt = self._run_parity_matvec(
                        s_far.reshape(n_act_tot, self.n_src), pmat,
                        mp_b.reshape(n_lk, pmat.n_out), n_boxes=n_lk,
                        src_idx_dev=self._get_batch_box_indices(act_d, n_lv, n_rhs),
                        dst_idx_dev=self._get_box_range(n_lk),
                        out_scale_dev=out_sc, accumulate=False, wait_for=[evt],
                    )
                    evt.wait()
                    mp_bh, dst_h = mp_b.get(queue=q), dst_d.get(queue=q)
                    del mp_b
                    for k_i in range(n_rhs):
                        _, mp_v = w.multipole_expansions_view(mpoles[k_i], lev)
                        mp_h = mp_v.get(queue=q)
                        if s_idx > 0:
                            mp_h[dst_h] += mp_bh[:, k_i, :]
                        else:
                            mp_h[dst_h] = mp_bh[:, k_i, :]
                        mp_v.set(np.ascontiguousarray(mp_h), queue=q)
                    evt = cl.enqueue_marker(q)
            evt_last = evt
        return mpoles, w._stage_timing(t0)

    def form_multipoles(
        self, level_start_source_box_nrs: Any, source_boxes: Any, src_weights: Any
    ) -> tuple[Any, Any]:
        """Form Sumpy multipole expansions via parity-blocked Chebyshev P2M."""
        return self._form_multipoles_core(
            level_start_source_box_nrs, source_boxes, src_weights, rhs_axis=None
        )

    def form_multipoles_batch(
        self, level_start_source_box_nrs: Any, source_boxes: Any,
        src_weights_batch: Any, *, rhs_axis: int = 0,
    ) -> tuple[list[Any], Any]:
        """Form Sumpy multipole expansions across ``K`` simultaneous RHSs."""
        return self._form_multipoles_core(
            level_start_source_box_nrs, source_boxes,
            src_weights_batch, rhs_axis=rhs_axis,
        )

    def _eval_direct_core(
        self, mode_coefs: Any, *, defer_decode: bool, rhs_axis: int | None
    ) -> tuple[Any, Any]:
        """Unified single-RHS and multi-RHS compressed List 1 evaluation."""
        _, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        t0, q, batched = w._start_stage_timing(), w.queue, rhs_axis is not None
        in_is_dev, is_tr, n_rhs = True, False, None

        if batched:
            assert rhs_axis is not None
            f_dev, in_is_dev, is_tr = self._normalize_batch_rhs_input(
                mode_coefs, rhs_axis=rhs_axis
            )
            n_rhs = int(f_dev.shape[0])
            c_raw, c_act = self._cached_src_raw_batch, self._cached_src_act_batch
            self._cached_src_raw_batch = self._cached_src_act_batch = None
            can_reuse = (
                self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
                and c_act is not None and c_raw is not None
                and int(c_act.shape[1]) == n_rhs
            )
        else:
            f_dev = mode_coefs.with_queue(q)
            c_raw, c_act, c_w0 = (
                self._cached_src_raw, self._cached_src_act, self._cached_src_w0_dev
            )
            self._cached_src_raw = self._cached_src_act = None
            self._cached_src_w0_dev = None
            can_reuse = (
                self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
                and c_act is not None and c_raw is not None and c_w0 is not None
            )
            if (
                can_reuse
                and self.config.verify_reuse_encoded_src
                and not getattr(w, "_pde_canonical_src_weights", False)
            ):
                assert c_w0 is not None
                dmax, rmax = run_verify_canonical_weights(
                    q, c_w0, f_dev, self._box_gidx_c_dev, self._inv_w_unit_f64_dev,
                    self._act_inv_vol_f64_dev, transform=self.config.transform,
                    allocator=self._mem_pool,
                )
                nar = np.dtype(f_dev.dtype) in (
                    np.dtype(np.float32), np.dtype(np.complex64)
                )
                can_reuse = dmax <= (
                    (1e-5 if nar else 1e-12) * max(rmax, 1.0)
                    + (1e-6 if nar else 1e-13)
                )

        if can_reuse:
            assert c_raw is not None and c_act is not None
            sr, sa, evt = c_raw, c_act, _merge_events(q, c_raw, c_act)
        else:
            enc = self._encode_src_modes_batch if batched else self._encode_src_modes
            sr, sa, evt = enc(f_dev, is_weighted=False)

        pot = self._alloc_output_zeros(n_rhs)
        ev_fn = (
            self._eval_direct_target_batch if batched else self._eval_direct_target
        )
        pending: list[Any] = []
        for k_idx, st in enumerate(self._target_states):
            u_H, evt = ev_fn(
                st, sr, sa, pot[k_idx], defer_decode=defer_decode, evt=evt
            )
            if u_H is not None:
                pending.append(u_H)
            pot[k_idx].add_event(evt)

        if sr is not sa:
            del sr
        del sa
        self._mem_pool.free_held()
        if batched:
            self._pending_h_accum_batch = pending if defer_decode else None
            if is_tr:
                evt.wait()
                pot = obj_array_1d([
                    cla.to_device(q, h) if in_is_dev else h
                    for p in pot
                    for h in (np.ascontiguousarray(p.get(queue=q).T),)
                ])
            elif not in_is_dev:
                evt.wait()
                pot = obj_array_1d([p.get(queue=q) for p in pot])
        else:
            self._pending_h_accum = pending if defer_decode else None
        return pot, w._stage_timing(t0)

    def eval_direct(
        self, mode_coefs: Any, *, defer_decode: bool = False
    ) -> tuple[Any, Any]:
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR."""
        return self._eval_direct_core(
            mode_coefs, defer_decode=defer_decode, rhs_axis=None
        )

    def eval_direct_batch(
        self, mode_coefs_batch: Any, *, defer_decode: bool = False,
        rhs_axis: int = 0,
    ) -> tuple[Any, Any]:
        """Evaluate near-field List 1 across ``K`` simultaneous source densities."""
        return self._eval_direct_core(
            mode_coefs_batch, defer_decode=defer_decode, rhs_axis=rhs_axis
        )

    def _eval_locals_core(
        self, level_start_target_box_nrs: Any, target_boxes: Any,
        local_exps_or_list: Any, *, out_pot: Any, n_rhs: int | None,
    ) -> tuple[Any, Any]:
        """Unified single-RHS and batched Sumpy L2P fusion & octant decode."""
        _, cla = _require_pyopencl()
        self._ensure_setup()
        w = self.wrangler
        t0 = w._start_stage_timing()
        q, alloc, plan, tf = (
            w.queue, self._mem_pool, self.plan, self.config.transform
        )
        batched, k_rhs = n_rhs is not None, (1 if n_rhs is None else int(n_rhs))
        lstarts, tboxes_h = self._get_level_starts(
            "l2p", level_start_target_box_nrs, target_boxes
        )

        lev_views = []
        for lev in range(w.tree.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            ref = local_exps_or_list[0] if batched else local_exps_or_list
            t_start, loc0 = w.local_expansions_view(ref, lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_h[s0:s1], int(t_start), loc_ids_on_device=True
                )
            tp_d, li_d, tg_d = self._l2p_box_cache[lev]
            if int(tp_d.size) == 0:
                continue
            loc_d = (
                cla.to_device(
                    q,
                    np.ascontiguousarray(np.stack([
                        w.local_expansions_view(le, lev)[1].get(queue=q)
                        for le in local_exps_or_list
                    ], axis=0)),
                    allocator=alloc,
                )
                if batched else loc0
            )
            lev_views.append((lev, loc_d, tp_d, li_d, tg_d))

        if batched:
            pending_in, self._pending_h_accum_batch = (
                self._pending_h_accum_batch, None
            )
        else:
            pending_in, self._pending_h_accum = self._pending_h_accum, None
        pot = out_pot if out_pot is not None else self._alloc_output_zeros(n_rhs)
        acc_pot, n_tot = out_pot is not None, plan.n_tboxes * k_rhs
        u_sh = (
            (plan.n_tboxes, k_rhs, self.n_tgt_H)
            if batched else (plan.n_tboxes, self.n_tgt_H)
        )
        g_fn = run_gather_scale_slice_batch if batched else run_gather_scale_slice

        def _gather(
            ld: Any, lid: Any, sc: Any, n_lv: int, off: int, n_sl: int, wf: list[Any]
        ) -> tuple[Any, Any]:
            """Allocate and gather-scale a slice of local expansion coefficients."""
            sh = (n_lv, k_rhs, n_sl) if batched else (n_lv, n_sl)
            buf = cla.empty(q, sh, dtype=self.far_dtype, allocator=alloc)
            return buf, g_fn(
                q, ld, lid, sc, buf, slice_offset=off, n_slice=n_sl,
                transform=tf, wait_for=wf,
            )

        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx] if pending_in is not None
                else cla.zeros(q, u_sh, dtype=self.dtype, allocator=alloc)
            )
            evt, extra_tail = _merge_events(q, u_H), {}
            for lev, loc_d, tp_d, li_d, tg_d in lev_views:
                info = st.l2p_by_lev[lev]
                n_lv, nc = int(tp_d.size), int(info["n_copy"])
                n_lk = n_lv * k_rhs
                wloc = [evt, *getattr(loc_d, "events", ())]
                if info["is_direct_add"]:
                    evt = (
                        run_direct_add_l2p_batch if batched else run_direct_add_l2p
                    )(
                        q, loc_d, tp_d, li_d, info["h_scale_dev"], u_H,
                        n_copy=nc, transform=tf, wait_for=wloc,
                    )
                else:
                    loc_in, evt = _gather(
                        loc_d, li_d, info["h_scale_dev"], n_lv, 0, nc, wloc
                    )
                    dst = (
                        self._get_batch_box_indices(tp_d, n_lv, k_rhs)
                        if batched else tp_d
                    )
                    evt = self._run_parity_matvec(
                        loc_in.reshape(n_lk, nc) if batched else loc_in,
                        info["D_pmat"],
                        u_H.reshape(n_tot, self.n_tgt_H) if batched else u_H,
                        n_boxes=n_lk, src_idx_dev=self._get_box_range(n_lk),
                        dst_idx_dev=dst, accumulate=True, wait_for=[evt],
                    )
                    del loc_in
                tp_m, tsc = info["tail_oct_pmat"], info["tail_scale_dev"]
                if tp_m is not None and tsc is not None:
                    t_in, evt = _gather(
                        loc_d, li_d, tsc, n_lv, int(info["tail_offset"]),
                        tp_m.n_in, [evt, *getattr(loc_d, "events", ())],
                    )
                    extra_tail[lev] = (t_in, tp_m, tp_d, tg_d)
            dwait = [evt, *(getattr(pot[k_idx], "events", ()) if acc_pot else ())]
            evt = (
                self._decode_u_H_to_pot_batch if batched else self._decode_u_H_to_pot
            )(
                u_H, pot[k_idx], accumulate=acc_pot,
                extra_tail_by_lev=extra_tail or None, wait_for=dwait,
            )
            del u_H
            extra_tail.clear()
            pot[k_idx].add_event(evt)

        lev_views.clear()
        del pending_in
        self._mem_pool.free_held()
        return pot, w._stage_timing(t0)

    def eval_locals(
        self, level_start_target_box_nrs: Any, target_boxes: Any,
        local_exps: Any, *, out_pot: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse Sumpy local expansions into :math:`\\mathcal{H}_p` and decode."""
        return self._eval_locals_core(
            level_start_target_box_nrs, target_boxes, local_exps,
            out_pot=out_pot, n_rhs=None,
        )

    def eval_locals_batch(
        self, level_start_target_box_nrs: Any, target_boxes: Any,
        local_exps_list: Sequence[Any], *, out_pot_batch: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse batched Sumpy local expansions into :math:`\\mathcal{H}_p`."""
        return self._eval_locals_core(
            level_start_target_box_nrs, target_boxes, local_exps_list,
            out_pot=out_pot_batch, n_rhs=len(local_exps_list),
        )
