# SPDX-License-Identifier: MIT
"""B3 orbit-resident PDE-conforming List-1 engine paired with ExpM2L."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import SumpyTimingFuture, collect_events, to_host
from volumential.fmm.exp_m2l.harmonics import (
    _sh_mode_parities,
    eval_regular_solid_harmonics,
)
from volumential.fmm.exp_m2l.kernels import _is_cl_array, _require_pyopencl
from volumential.fmm.exp_m2l.plans import _HostTimingFuture
from volumential.fmm.pde_conforming.basis import (
    _eval_conforming_taylor_basis_numpy,
    _mask_cross_parity,
    _pack_parity_matrix,
    _residual_fold_tol,
    _sparsify_projected_matrix,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine import (
    BasePDEConformingEngine,
    _resolve_list1_traversal_arrays,
)
from volumential.fmm.pde_conforming.kernels import run_verify_canonical_weights


if TYPE_CHECKING:
    import pyopencl.array


class ExpM2LPDEConformingEngine(BasePDEConformingEngine):
    """Wave-9d :math:`B_3` orbit-resident PDE-conforming leaf engine for
    :class:`ExpM2LFarFieldEngine`.

    Couples Volumential's
    :class:`~volumential.fmm.pde_conforming.engine.BasePDEConformingEngine`
    (Chebyshev source encoding, oblique muted-bubble stripping, :math:`B_3`
    orbit-resident compressed List 1, online :math:`u_p`, and octant-folded
    :math:`\\mathcal{H}_p` decoding) directly with :class:`ExpM2LFarFieldEngine`'s
    analytic real spherical-harmonic multipole/local expansions—with zero
    :mod:`sumpy` codegen and zero redundant leaf passes.
    """

    def __init__(
        self, wrangler: Any, config: PDEConformingConfig
    ) -> None:
        """Bind *wrangler* and PDE-conforming *config*."""
        super().__init__(wrangler, config)
        self._cached_src_w0_dev: Any = None
        self._p2m_by_lev: dict[int, Any] = {}
        self._p2m_box_cache: dict[
            int,
            tuple[
                pyopencl.array.Array,
                pyopencl.array.Array,
                pyopencl.array.Array | None,
            ],
        ] = {}
        self._p2m_box_host_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray | None]
        ] = {}
        self._l2p_box_cache: dict[
            int,
            tuple[
                pyopencl.array.Array,
                pyopencl.array.Array,
                pyopencl.array.Array | None,
            ],
        ] = {}
        self._l2p_box_host_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray | None]
        ] = {}

    def clear_transient_state(self) -> None:
        """Drop per-pass cached arrays and release pool VRAM."""
        super().clear_transient_state()
        self._cached_src_w0_dev = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for :class:`ExpM2LFarFieldEngine`."""
        tree = wrangler.tree
        if int(tree.dimensions) != 3:
            return (
                False,
                f"ExpM2LPDEConformingEngine requires dim=3, got {tree.dimensions}",
            )
        if not getattr(wrangler, "near_field_table", None):
            return False, "no near_field_table supplied"
        counts = to_host(wrangler.queue, tree.box_target_counts_nonchild)
        box_levels = to_host(wrangler.queue, tree.box_levels)

        def _exp_filter(pk: _ParsedPDEKernel) -> str | None:
            if pk.pde_kind not in ("laplace", "yukawa"):
                return f"unsupported pde_kind={pk.pde_kind!r}"
            if pk.tgt_deriv_order != 0 or pk.src_deriv_order != 0:
                return (
                    "derivatives are not supported in ExpM2L PDE-conforming coupling"
                )
            return None

        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=tree,
            root_extent=float(tree.root_extent),
            dim=3,
            counts=np.asarray(counts),
            box_levels=np.asarray(box_levels),
            target_filter=_exp_filter,
        )
        return ok, reason

    def _ensure_setup(self) -> None:
        """Build shared List-1 orbit tables, Chebyshev P2M, and fused
        :math:`\\mathcal{H}_p` L2P.
        """
        if self._setup_done:
            return

        w: Any = self.wrangler
        cfg = self.config
        queue = w.queue
        tree = w.tree
        trav = w.traversal
        dtype = np.dtype(w.dtype)
        far_dt = np.dtype(w.work_dtype)
        kkw = w.kernel_extra_kwargs or {}

        trav_tboxes_host, trav_nstarts_host, trav_nlists_host, nlists_dev = (
            _resolve_list1_traversal_arrays(trav, tree, queue, cfg.traversal_mode)
        )

        def _probe_basis(
            loc_h: Any,
            base_knl: Any,
            pts_c_unit: np.ndarray,
            _deg_h: int,
            _n_tgt_h: int,
            b_l: float | None,
            lv: int | None,
        ) -> np.ndarray:
            ext = 1.0 if (lv is None or b_l is None) else float(b_l)
            pts_scaled = ext * pts_c_unit
            mat = _eval_conforming_taylor_basis_numpy(
                loc_h,
                base_knl,
                pts_scaled,
                ext,
                kernel_extra_kwargs=kkw,
                out_dtype=np.dtype(np.float64),
            )
            if mat is None:
                raise RuntimeError(
                    "analytic NumPy conforming Taylor probe failed for ExpM2L"
                )
            return np.ascontiguousarray(mat, dtype=np.float64)

        inv_scale_factor = (
            1.0  # physical 1/(4*pi) is already in tables and far-field
        )
        common = self._setup_common(
            device_tree=tree,
            root_extent=float(tree.root_extent),
            nsources=int(tree.nsources),
            dim=3,
            dtype=dtype,
            inv_scale_factor=inv_scale_factor,
            raw_counts=to_host(queue, tree.box_target_counts_nonchild),
            box_centers_host=np.asarray(to_host(queue, tree.box_centers)),
            box_levels_host=np.asarray(to_host(queue, tree.box_levels)),
            box_starts_tgt_host=np.asarray(to_host(queue, tree.box_target_starts)),
            box_starts_src_host=np.asarray(to_host(queue, tree.box_source_starts)),
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=_probe_basis,
            engine_name="ExpM2LPDEConformingEngine",
        )

        pts_c_unit = common["pts_c_unit"]
        w_c_unit = common["w_c_unit"]
        v_src = common["V_src"]
        h_par = common["tgt_par"]
        p_h_unit = common["P_H_base_unit"]
        v_h_unit = common["V_H_base_unit"]
        p_h_by_lev = common["P_H_base_by_lev"]
        v_h_by_lev = common["V_H_base_by_lev"]

        p_ord = int(w.order)
        sh_pars = _sh_mode_parities(p_ord).tolist()
        x_u, y_u, z_u = pts_c_unit[0], pts_c_unit[1], pts_c_unit[2]

        # Build Chebyshev-modal P2M matrices: (n_sh, n_src) per active source level
        if self.is_homogeneous:
            r_unit = eval_regular_solid_harmonics(p_ord, x_u, y_u, z_u, kappa_b=0.0)
            p2m_unit = np.ascontiguousarray(
                (r_unit.T * w_c_unit[None, :]) @ v_src, dtype=far_dt
            )
            pmat_u = _pack_parity_matrix(queue, p2m_unit)
            for lv in self._active_src_levels:
                b_l = float(tree.root_extent) * (0.5**lv)
                self._p2m_by_lev[lv] = (pmat_u, float(b_l**3))
        else:
            for lv in self._active_src_levels:
                b_l = float(tree.root_extent) * (0.5**lv)
                gamma_l = float(w.kappa) * b_l
                r_lv = eval_regular_solid_harmonics(
                    p_ord, x_u, y_u, z_u, kappa_b=gamma_l
                )
                p2m_lv = np.ascontiguousarray(
                    ((b_l**3) * (r_lv.T * w_c_unit[None, :])) @ v_src, dtype=far_dt
                )
                self._p2m_by_lev[lv] = (_pack_parity_matrix(queue, p2m_lv), 1.0)

        # Build fused L2P projection matrices into H_p (plus optional tail octant
        # matrix)
        st0 = self._target_states[0]
        l2p_by_lev: dict[int, dict[str, Any]] = {}
        unit_l2p_entry: dict[str, Any] | None = None
        for lv in self._active_tgt_levels:
            b_l = float(tree.root_extent) * (0.5**lv)
            gamma_l = 0.0 if self.is_homogeneous else float(w.kappa) * b_l
            if self.is_homogeneous and unit_l2p_entry is not None:
                l2p_by_lev[lv] = unit_l2p_entry
                continue

            v_loc = eval_regular_solid_harmonics(
                p_ord, x_u, y_u, z_u, kappa_b=gamma_l
            )
            p_h = p_h_unit if self.is_homogeneous else p_h_by_lev[lv]
            v_h = v_h_unit if self.is_homogeneous else v_h_by_lev[lv]
            assert p_h is not None and v_h is not None

            d_mat = _sparsify_projected_matrix(
                _mask_cross_parity(p_h @ v_loc, h_par, sh_pars), v_h, w_c_unit
            )
            d_pmat = _pack_parity_matrix(
                queue, d_mat.astype(self.dtype, copy=False), tol=0.0
            )
            tail_oct_dev = None
            if not cfg.truncate_l2p:
                m_rem = v_loc - v_h @ d_mat
                max_v = max(float(np.max(np.abs(v_loc))), 1.0)
                if float(np.max(np.abs(m_rem))) > 1e-13 * max_v:
                    tail_oct_dev = self._fold_and_pack_octant(
                        m_rem,
                        sh_pars,
                        self.dtype,
                        verify_tol=_residual_fold_tol(m_rem, v_loc, v_h, d_mat),
                    )
            entry = {"D_pmat": d_pmat, "tail_oct_pmat": tail_oct_dev}
            if self.is_homogeneous:
                unit_l2p_entry = entry
            l2p_by_lev[lv] = entry

        st0.l2p_by_lev = l2p_by_lev
        self._setup_done = True

    def form_multipoles(
        self,
        level_start_source_box_nrs: Any,
        source_boxes: Any,
        src_weights: Any,
    ) -> tuple[list[Any], Any]:
        """Form real spherical-harmonic multipoles from Chebyshev-encoded sources."""
        self._ensure_setup()
        w: Any = self.wrangler
        if w._use_native_c:
            from volumential.fmm.pde_conforming._native_c import (
                run_parity_matvec_native_c,
            )

            t_s = time.perf_counter()
            mpoles = w._stage_level_zeros("mpole")
            hold = w._solver_calls.hold
            src_w0_h = hold("leaf weights", to_host(w.queue, src_weights[0]))
            src_raw_h, src_act_h = self._encode_src_modes_native_c(
                src_w0_h, is_weighted=True
            )
            self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = (
                None
            )
            if self.config.reuse_encoded_src and getattr(
                w, "_pde_driver_pass_active", False
            ):
                self._cached_src_raw = src_raw_h
                self._cached_src_act = src_act_h
                self._cached_src_w0_dev = src_w0_h
            far_dt = np.dtype(w.work_dtype)
            src_act_far = (
                src_act_h
                if np.dtype(src_act_h.dtype) == far_dt
                else hold("leaf modes far", src_act_h, far_dt)
            )
            lstarts = (
                w.traversal._structural_host["level_start_source_box_nrs"]
                if level_start_source_box_nrs
                is w.traversal.level_start_source_box_nrs
                else np.asarray(
                    to_host(w.queue, level_start_source_box_nrs), dtype=np.int64
                )
            )
            sboxes = (
                w.traversal._structural_host["source_boxes"]
                if source_boxes is w.traversal.source_boxes
                else np.asarray(to_host(w.queue, source_boxes), dtype=np.int32)
            )
            for lev in range(w.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                lev_start_ibox = int(w._level_start_box_nrs[lev])
                if lev not in self._p2m_box_host_cache:
                    lev_boxes = sboxes[s0:s1]
                    act_ids = np.ascontiguousarray(
                        self._box_to_active[lev_boxes], dtype=np.int32
                    )
                    dst_ids = np.ascontiguousarray(
                        lev_boxes - lev_start_ibox, dtype=np.int32
                    )
                    _, vol_scale_init = self._p2m_by_lev[lev]
                    box_sc_h = (
                        np.full(int(dst_ids.size), vol_scale_init, dtype=far_dt)
                        if vol_scale_init != 1.0
                        else None
                    )
                    self._p2m_box_host_cache[lev] = (act_ids, dst_ids, box_sc_h)
                act_ids_h, dst_ids_h, box_sc_h = self._p2m_box_host_cache[lev]
                pmat, _ = self._p2m_by_lev[lev]
                run_parity_matvec_native_c(
                    src_act_far,
                    pmat,
                    mpoles[lev],
                    src_idx=act_ids_h,
                    dst_idx=dst_ids_h,
                    box_scale=box_sc_h,
                    accumulate=False,
                    queue=w.queue,
                )
            return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

        cl, cla = _require_pyopencl()
        queue = w.queue
        t0 = cl.enqueue_marker(queue)
        mpoles = w.multipole_expansion_zeros()

        src_w0 = src_weights[0].with_queue(queue)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(
            src_w0, is_weighted=True
        )
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        if self.config.reuse_encoded_src and getattr(
            w, "_pde_driver_pass_active", False
        ):
            src_raw_dev.add_event(evt)
            src_act_dev.add_event(evt)
            self._cached_src_raw = src_raw_dev
            self._cached_src_act = src_act_dev
            self._cached_src_w0_dev = src_w0

        far_dt = np.dtype(w.work_dtype)
        if np.dtype(src_act_dev.dtype) != far_dt:
            evt.wait()
            src_act_far = src_act_dev.with_queue(queue).astype(far_dt, queue=queue)
            evt = cl.enqueue_marker(
                queue, wait_for=list(getattr(src_act_far, "events", ())) or None
            )
        else:
            src_act_far = src_act_dev

        lstarts = np.asarray(
            to_host(queue, level_start_source_box_nrs), dtype=np.int64
        )
        sboxes = np.asarray(to_host(queue, source_boxes), dtype=np.int32)

        for lev in range(w.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_start_ibox = int(w._level_start_box_nrs[lev])
            mp_view = mpoles[lev]
            if lev not in self._p2m_box_cache:
                lev_boxes = sboxes[s0:s1]
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                dst_ids = (lev_boxes - lev_start_ibox).astype(np.int32)
                _, vol_scale_init = self._p2m_by_lev[lev]
                box_sc_cached = (
                    cla.to_device(
                        queue,
                        np.full(int(dst_ids.size), vol_scale_init, dtype=far_dt),
                    )
                    if vol_scale_init != 1.0
                    else None
                )
                self._p2m_box_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(act_ids)),
                    cla.to_device(queue, np.ascontiguousarray(dst_ids)),
                    box_sc_cached,
                )
            act_ids_dev, dst_ids_dev, box_sc_dev = self._p2m_box_cache[lev]
            pmat, _ = self._p2m_by_lev[lev]
            n_lv = int(dst_ids_dev.size)
            evt = self._run_parity_matvec(
                src_act_far,
                pmat,
                mp_view,
                n_boxes=n_lv,
                src_idx_dev=act_ids_dev,
                dst_idx_dev=dst_ids_dev,
                box_scale_dev=box_sc_dev,
                accumulate=False,
                wait_for=[evt],
            )
            mp_view.add_event(evt)

        return mpoles, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )

    def eval_direct(
        self, mode_coefs: Any, *, defer_decode: bool = False
    ) -> tuple[Any, Any]:
        """Evaluate List 1 via Wave-9d :math:`B_3` orbit-resident engine."""
        self._ensure_setup()
        w: Any = self.wrangler
        if w._use_native_c:
            from volumential.fmm.pde_conforming._native_c import (
                run_verify_canonical_weights_native_c,
            )

            t_s = time.perf_counter()
            self._ensure_native_c_host_state()
            can_reuse = (
                self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
                and self._cached_src_act is not None
                and self._cached_src_raw is not None
                and self._cached_src_w0_dev is not None
            )
            f_h = w._solver_calls.hold(
                "leaf values", to_host(w.queue, mode_coefs), w.dtype
            )
            if (
                can_reuse
                and self.config.verify_reuse_encoded_src
                and not getattr(w, "_pde_canonical_src_weights", False)
            ):
                diff_max, ref_max = run_verify_canonical_weights_native_c(
                    np.asarray(self._cached_src_w0_dev),
                    f_h,
                    self._box_gidx_c_host,
                    self._nc_inv_w_unit_f64_host,
                    self._act_inv_vol_host,
                )
                is_narrow = np.dtype(f_h.dtype) == np.dtype(np.float32)
                can_reuse = diff_max <= (
                    (1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0)
                    + (1e-6 if is_narrow else 1e-13)
                )
            cached_raw, cached_act = self._cached_src_raw, self._cached_src_act
            self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = (
                None
            )
            if can_reuse:
                assert cached_raw is not None and cached_act is not None
                src_raw_h, src_act_h = cached_raw, cached_act
            else:
                src_raw_h, src_act_h = self._encode_src_modes_native_c(
                    f_h, is_weighted=False
                )
            pot_h = w._solver_calls.zeros(
                "pot list1", (int(w.tree.ntargets),), self.dtype
            )
            u_h = self._eval_direct_target_native_c(
                0, src_raw_h, src_act_h, pot_h, defer_decode=defer_decode
            )
            self._pending_h_accum = (
                [u_h] if (defer_decode and u_h is not None) else None
            )
            return obj_array_1d([pot_h]), _HostTimingFuture(
                time.perf_counter() - t_s
            )

        cl, cla = _require_pyopencl()
        queue = w.queue
        t0 = cl.enqueue_marker(queue)

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        f_dev = (
            mode_coefs.with_queue(queue)
            if _is_cl_array(mode_coefs)
            else cla.to_device(
                queue, np.ascontiguousarray(mode_coefs, dtype=w.dtype)
            )
        )
        if (
            can_reuse
            and self.config.verify_reuse_encoded_src
            and not getattr(w, "_pde_canonical_src_weights", False)
        ):
            assert self._cached_src_w0_dev is not None
            diff_max, ref_max = run_verify_canonical_weights(
                queue,
                self._cached_src_w0_dev,
                f_dev,
                self._box_gidx_c_dev,
                self._inv_w_unit_f64_dev,
                self._act_inv_vol_f64_dev,
                transform=self.config.transform,
                allocator=self._mem_pool,
            )
            is_narrow = np.dtype(f_dev.dtype) == np.dtype(np.float32)
            can_reuse = diff_max <= (
                (1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0)
                + (1e-6 if is_narrow else 1e-13)
            )

        cached_raw, cached_act = self._cached_src_raw, self._cached_src_act
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        if can_reuse:
            assert cached_raw is not None and cached_act is not None
            src_raw_dev, src_act_dev = cached_raw, cached_act
            reuse_evts = collect_events(None, src_raw_dev, src_act_dev)
            evt = cl.enqueue_marker(queue, wait_for=reuse_evts or None)
        else:
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(
                f_dev, is_weighted=False
            )

        pot_arr = cla.zeros(
            queue,
            (int(w.tree.ntargets),),
            dtype=self.dtype,
            allocator=self._mem_pool,
        )
        st0 = self._target_states[0]
        u_h, evt = self._eval_direct_target(
            st0,
            src_raw_dev,
            src_act_dev,
            pot_arr,
            defer_decode=defer_decode,
            evt=evt,
        )
        pot_arr.add_event(evt)
        self._pending_h_accum = [u_h] if (defer_decode and u_h is not None) else None
        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev
        self._mem_pool.free_held()
        out = obj_array_1d([pot_arr])
        return out, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )

    def eval_locals(
        self,
        level_start_target_box_nrs: Any,
        target_boxes: Any,
        local_exps: list[Any],
        *,
        out_pot: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse real spherical-harmonic local expansions into :math:`\\mathcal{H}_p`
        and
        decode once.
        """
        self._ensure_setup()
        w: Any = self.wrangler
        if w._use_native_c:
            from volumential.fmm.pde_conforming._native_c import (
                run_parity_matvec_native_c,
            )

            t_s = time.perf_counter()
            self._ensure_native_c_host_state()
            plan = self.plan
            lstarts = (
                w.traversal._structural_host["level_start_target_box_nrs"]
                if level_start_target_box_nrs
                is w.traversal.level_start_target_box_nrs
                else np.asarray(
                    to_host(w.queue, level_start_target_box_nrs), dtype=np.int64
                )
            )
            tboxes_host = (
                w.traversal._structural_host["target_boxes"]
                if target_boxes is w.traversal.target_boxes
                else np.asarray(to_host(w.queue, target_boxes), dtype=np.int32)
            )
            pending_in = self._pending_h_accum
            self._pending_h_accum = None
            accumulate_pot = out_pot is not None
            if accumulate_pot:
                pot = out_pot
                pot_h = (
                    pot[0]
                    if (isinstance(pot, np.ndarray) and pot.dtype == object)
                    else pot
                )
            else:
                pot_h = w._solver_calls.zeros(
                    "pot leaf far", (int(w.tree.ntargets),), self.dtype
                )
                pot = obj_array_1d([pot_h])

            st0 = self._target_states[0]
            u_h = (
                pending_in[0]
                if pending_in is not None
                else w._solver_calls.zeros(
                    "leaf far modes", (plan.n_tboxes, self.n_tgt_H), self.dtype
                )
            )
            extra_tail_by_lev_h: dict[int, Any] = {}
            for lev in range(w.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                loc_view = local_exps[lev]
                lev_start_ibox = int(w._level_start_box_nrs[lev])
                if lev not in self._l2p_box_host_cache:
                    tboxes_lv = tboxes_host[s0:s1].astype(np.int32)
                    tgt_pos = self._box_to_tgt_pos[tboxes_lv].astype(np.int32)
                    valid = tgt_pos >= 0
                    tboxes_lv, tgt_pos = tboxes_lv[valid], tgt_pos[valid]
                    loc_ids = np.ascontiguousarray(
                        tboxes_lv - lev_start_ibox, dtype=np.int32
                    )
                    tgt_gidx_lv = (
                        None
                        if self.is_homogeneous
                        else np.ascontiguousarray(
                            self._tgt_gidx_c_host[tgt_pos], dtype=np.int32
                        )
                    )
                    self._l2p_box_host_cache[lev] = (
                        np.ascontiguousarray(tgt_pos, dtype=np.int32),
                        loc_ids,
                        tgt_gidx_lv,
                    )
                tgt_pos_h, loc_ids_h, tgt_gidx_lv_h = self._l2p_box_host_cache[lev]
                if int(tgt_pos_h.size) == 0:
                    continue
                loc_in = (
                    loc_view
                    if np.dtype(loc_view.dtype) == self.dtype
                    else w._solver_calls.hold(
                        f"leaf local {lev}", loc_view, self.dtype
                    )
                )
                info = st0.l2p_by_lev[lev]
                run_parity_matvec_native_c(
                    loc_in,
                    info["D_pmat"],
                    u_h,
                    src_idx=loc_ids_h,
                    dst_idx=tgt_pos_h,
                    accumulate=True,
                    queue=w.queue,
                )
                if info["tail_oct_pmat"] is not None:
                    loc_lv_h = w._solver_calls.hold(
                        f"leaf tail {lev}", loc_in[loc_ids_h]
                    )
                    extra_tail_by_lev_h[lev] = (
                        loc_lv_h,
                        info["tail_oct_pmat"],
                        tgt_pos_h,
                        tgt_gidx_lv_h,
                    )
            self._decode_u_H_to_pot_native_c(
                u_h,
                pot_h,
                accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev_h or None,
            )
            return pot, _HostTimingFuture(time.perf_counter() - t_s)

        cl, cla = _require_pyopencl()
        queue = w.queue
        alloc = self._mem_pool
        plan = self.plan
        t0 = cl.enqueue_marker(queue)

        lstarts = np.asarray(
            to_host(queue, level_start_target_box_nrs), dtype=np.int64
        )
        tboxes_host = np.asarray(to_host(queue, target_boxes), dtype=np.int32)

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        accumulate_pot = out_pot is not None
        if accumulate_pot:
            pot = out_pot
            pot_arr = (
                pot[0]
                if (isinstance(pot, np.ndarray) and pot.dtype == object)
                else pot
            )
        else:
            pot_arr = cla.zeros(
                queue, (int(w.tree.ntargets),), dtype=self.dtype, allocator=alloc
            )
            pot = obj_array_1d([pot_arr])

        st0 = self._target_states[0]
        u_h = (
            pending_in[0]
            if pending_in is not None
            else cla.zeros(
                queue,
                (plan.n_tboxes, self.n_tgt_H),
                dtype=self.dtype,
                allocator=alloc,
            )
        )
        evt = cl.enqueue_marker(queue, wait_for=collect_events(None, u_h) or None)
        extra_tail_by_lev: dict[int, Any] = {}
        keep_alive: list[pyopencl.array.Array] = []

        for lev in range(w.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            loc_view = local_exps[lev]
            lev_start_ibox = int(w._level_start_box_nrs[lev])
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[s0:s1], lev_start_ibox, loc_ids_on_device=True
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            n_lv = int(tgt_pos_dev.size)
            if n_lv == 0:
                continue
            loc_in = (
                loc_view
                if np.dtype(loc_view.dtype) == self.dtype
                else loc_view.astype(self.dtype, queue=queue)
            )
            if loc_in is not loc_view:
                keep_alive.append(loc_in)
            info = st0.l2p_by_lev[lev]
            evt = self._run_parity_matvec(
                loc_in,
                info["D_pmat"],
                u_h,
                n_boxes=n_lv,
                src_idx_dev=loc_ids_dev,
                dst_idx_dev=tgt_pos_dev,
                accumulate=True,
                wait_for=collect_events([evt], loc_in),
            )
            if info["tail_oct_pmat"] is not None:
                # Gather target boxes' local expansions for tail decode
                loc_lv_h = loc_in.get(queue=queue)[loc_ids_dev.get(queue=queue)]
                loc_lv_dev = cla.to_device(queue, np.ascontiguousarray(loc_lv_h))
                keep_alive.append(loc_lv_dev)
                extra_tail_by_lev[lev] = (
                    loc_lv_dev,
                    info["tail_oct_pmat"],
                    tgt_pos_dev,
                    tgt_gidx_lv_dev,
                )

        decode_wait = collect_events([evt], *([pot_arr] if accumulate_pot else ()))
        assert isinstance(pot_arr, cla.Array)
        evt = self._decode_u_H_to_pot(
            u_h,
            pot_arr,
            accumulate=accumulate_pot,
            extra_tail_by_lev=extra_tail_by_lev or None,
            wait_for=decode_wait,
        )
        del u_h
        extra_tail_by_lev.clear()
        keep_alive.clear()
        pot_arr.add_event(evt)
        self._mem_pool.free_held()
        return pot, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )
