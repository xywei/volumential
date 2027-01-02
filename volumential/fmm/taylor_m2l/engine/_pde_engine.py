# SPDX-License-Identifier: MIT
"""PDE-conforming volume FMM engine bridge for Wave-11 Taylor M2L."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import collect_events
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
from volumential.fmm.taylor_m2l.basis import eval_taylor_basis
from volumential.fmm.taylor_m2l.engine._schedules import (
    _engine_to_host as to_host,
    _HostTimingFuture,
    _is_cl_array,
    _iter_nonempty_levels,
    _opencl_timing,
    _require_pyopencl,
    _resolve_host_idx,
)


if TYPE_CHECKING:
    from volumential.fmm.taylor_m2l.engine._far_engine import (
        TaylorM2LFarFieldEngine,
    )


def _within_reuse_tol(diff_max: float, ref_max: float, dt: Any) -> bool:
    rt, at = (1e-5, 1e-6) if np.dtype(dt) == np.dtype(np.float32) else (1e-12, 1e-13)
    return diff_max <= rt * max(ref_max, 1.0) + at


def _unwrap_pot(pot: Any) -> Any:
    return pot[0] if isinstance(pot, np.ndarray) and pot.dtype == object else pot


class TaylorM2LPDEConformingEngine(BasePDEConformingEngine):
    """Wave-9d :math:`B_3` orbit-resident PDE-conforming leaf engine for
    :class:`TaylorM2LFarFieldEngine`.
    """

    if TYPE_CHECKING:

        def __getattr__(self, name: str) -> Any:
            """Dynamic attributes initialized by ``BasePDEConformingEngine``."""
            ...

    def __init__(
        self, wrangler: TaylorM2LFarFieldEngine, config: PDEConformingConfig
    ) -> None:
        """Initialize PDE-conforming leaf bridge for *wrangler*."""
        super().__init__(wrangler, config)
        self._cached_src_w0_dev: Any = None
        self._p2m_by_lev: dict[int, Any] = {}
        self._p2m_box_cache: dict[int, Any] = {}
        self._p2m_box_host_cache: dict[int, Any] = {}
        self._l2p_box_cache: dict[int, Any] = {}
        self._l2p_box_host_cache: dict[int, Any] = {}

    def clear_transient_state(self) -> None:
        """Drop per-pass cached arrays and release pool VRAM."""
        super().clear_transient_state()
        self._cached_src_w0_dev = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for TaylorM2L PDE-conforming."""
        tree, dim = wrangler.tree, int(wrangler.tree.dimensions)
        if dim not in (2, 3):
            return False, (
                f"TaylorM2LPDEConformingEngine requires dim in (2, 3), got {dim}"
            )
        if not getattr(wrangler, "near_field_table", None):
            return False, "no near_field_table supplied"
        if getattr(wrangler, "is_complex", False):
            return False, "complex Helmholtz far-field uses direct List-1 coupling"

        def _flt(pk: _ParsedPDEKernel) -> str | None:
            if pk.pde_kind not in ("laplace", "yukawa", "biharmonic", "stokeslet"):
                return f"unsupported pde_kind={pk.pde_kind!r}"
            if pk.tgt_deriv_order != 0 or pk.src_deriv_order != 0:
                return "derivatives are not supported in TaylorM2L PDE-conforming"
            return None

        counts = np.asarray(to_host(wrangler.queue, tree.box_target_counts_nonchild))
        blevs = np.asarray(to_host(wrangler.queue, tree.box_levels))
        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler, device_tree=tree, root_extent=float(tree.root_extent),
            dim=dim, counts=counts, box_levels=blevs, target_filter=_flt,
        )
        return ok, reason

    @staticmethod
    def _engine_name() -> str:
        return "TaylorM2LPDEConformingEngine"

    def _reuse_unit_basis(self) -> bool:
        return self.is_homogeneous and not getattr(
            self.wrangler, "_has_varying_orders", False
        )

    def _eval_far_basis_and_parities(
        self, lv: int, pts_c_unit: np.ndarray, dim: int
    ) -> tuple[np.ndarray, list[int]]:
        bas = self.wrangler.basis_for_level(lv)
        return (
            eval_taylor_basis(bas, *(pts_c_unit[ax] for ax in range(dim))),
            bas.parities.tolist(),
        )

    def _resolve_lvl_boxes(
        self, lstarts: Any, boxes: Any, *, is_src: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        w, tr = self.wrangler, self.wrangler.traversal
        st = tr._structural_host
        kl = (
            "level_start_source_box_nrs" if is_src
            else "level_start_target_box_nrs"
        )
        kb = "source_boxes" if is_src else "target_boxes"
        return (
            _resolve_host_idx(w.queue, lstarts, getattr(tr, kl), st[kl], np.int64),
            _resolve_host_idx(w.queue, boxes, getattr(tr, kb), st[kb], np.int32),
        )

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        w: TaylorM2LFarFieldEngine = self.wrangler
        cfg, q, tree, trav = self.config, w.queue, w.tree, w.traversal
        dt, fdt, kkw = (
            np.dtype(w.dtype), np.dtype(w.work_dtype), w.kernel_extra_kwargs or {}
        )
        tb_h, ns_h, nl_h, nl_d = _resolve_list1_traversal_arrays(
            trav, tree, q, cfg.traversal_mode
        )

        def _probe(
            loc_h: Any, base_knl: Any, pts_u: np.ndarray, _dh: int, _nt: int,
            b_l: float | None, lv: int | None,
        ) -> np.ndarray:
            ext = 1.0 if (lv is None or b_l is None) else float(b_l)
            mat = _eval_conforming_taylor_basis_numpy(
                loc_h, base_knl, ext * pts_u, ext,
                kernel_extra_kwargs=kkw, out_dtype=np.dtype(np.float64),
            )
            if mat is None:
                raise RuntimeError("analytic NumPy conforming Taylor probe failed")
            if np.iscomplexobj(mat):
                mr, mi = np.real(mat), np.imag(mat)
                mat = (
                    mi if float(np.max(np.abs(mr))) == 0.0
                    and float(np.max(np.abs(mi))) > 0.0 else mr
                )
            return np.ascontiguousarray(mat, dtype=np.float64)

        dim, rext = int(tree.dimensions), float(tree.root_extent)
        cmn = self._setup_common(
            device_tree=tree, root_extent=rext, nsources=int(tree.nsources),
            dim=dim, dtype=dt, inv_scale_factor=1.0,
            raw_counts=to_host(q, tree.box_target_counts_nonchild),
            box_centers_host=np.asarray(to_host(q, tree.box_centers)),
            box_levels_host=np.asarray(to_host(q, tree.box_levels)),
            box_starts_tgt_host=np.asarray(to_host(q, tree.box_target_starts)),
            box_starts_src_host=np.asarray(to_host(q, tree.box_source_starts)),
            trav_tboxes_host=tb_h, trav_nstarts_host=ns_h, trav_nlists_host=nl_h,
            nlists_dev=nl_d, probe_conforming_basis=_probe,
            engine_name=self._engine_name(),
        )
        pts_u, w_u, v_s, h_par = (
            cmn["pts_c_unit"], cmn["w_c_unit"], cmn["V_src"], cmn["tgt_par"]
        )
        ph_u, vh_u = cmn["P_H_base_unit"], cmn["V_H_base_unit"]
        ph_lv, vh_lv = cmn["P_H_base_by_lev"], cmn["V_H_base_by_lev"]
        reuse = self._reuse_unit_basis()

        pmat_u = None
        if reuse:
            bm_u, _ = self._eval_far_basis_and_parities(0, pts_u, dim)
            pmat_u = _pack_parity_matrix(
                q, np.ascontiguousarray((bm_u.T * w_u[None, :]) @ v_s, dtype=fdt)
            )
        for lv in self._active_src_levels:
            vol = float((rext * (0.5**lv)) ** dim)
            if pmat_u is not None:
                self._p2m_by_lev[lv] = (pmat_u, vol)
            else:
                bm, _ = self._eval_far_basis_and_parities(lv, pts_u, dim)
                p2m = np.ascontiguousarray(
                    (vol * (bm.T * w_u[None, :])) @ v_s, dtype=fdt
                )
                self._p2m_by_lev[lv] = (_pack_parity_matrix(q, p2m), 1.0)

        l2p_by_lev: dict[int, dict[str, Any]] = {}
        u_ent: dict[str, Any] | None = None
        for lv in self._active_tgt_levels:
            if reuse and u_ent is not None:
                l2p_by_lev[lv] = u_ent
                continue
            v_loc, t_pars = self._eval_far_basis_and_parities(lv, pts_u, dim)
            ph = ph_u if self.is_homogeneous else ph_lv[lv]
            vh = vh_u if self.is_homogeneous else vh_lv[lv]
            assert ph is not None and vh is not None
            dm = _sparsify_projected_matrix(
                _mask_cross_parity(ph @ v_loc, h_par, t_pars), vh, w_u
            )
            dp = _pack_parity_matrix(q, dm.astype(self.dtype, copy=False), tol=0.0)
            tail = None
            if not cfg.truncate_l2p:
                mrem = v_loc - vh @ dm
                if float(np.max(np.abs(mrem))) > 1e-13 * max(
                    float(np.max(np.abs(v_loc))), 1.0
                ):
                    tail = self._fold_and_pack_octant(
                        mrem, t_pars, self.dtype,
                        verify_tol=_residual_fold_tol(mrem, v_loc, vh, dm),
                    )
            ent = {"D_pmat": dp, "tail_oct_pmat": tail}
            if reuse:
                u_ent = ent
            l2p_by_lev[lv] = ent
        self._target_states[0].l2p_by_lev = l2p_by_lev
        self._setup_done = True

    def _p2m_level_box_host(
        self, lev: int, lev_boxes: np.ndarray, far_dt: np.dtype[Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if lev not in self._p2m_box_host_cache:
            act = np.ascontiguousarray(self._box_to_active[lev_boxes], np.int32)
            dst = np.ascontiguousarray(
                lev_boxes - int(self.wrangler._level_start_box_nrs[lev]), np.int32
            )
            vsc = self._p2m_by_lev[lev][1]
            bsc = np.full(int(dst.size), vsc, dtype=far_dt) if vsc != 1.0 else None
            self._p2m_box_host_cache[lev] = (act, dst, bsc)
        return self._p2m_box_host_cache[lev]

    def _l2p_level_box_host(
        self, lev: int, tboxes_lv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if lev not in self._l2p_box_host_cache:
            tb = tboxes_lv.astype(np.int32)
            tp = self._box_to_tgt_pos[tb].astype(np.int32)
            ok = tp >= 0
            tb, tp = tb[ok], tp[ok]
            li = np.ascontiguousarray(
                tb - int(self.wrangler._level_start_box_nrs[lev]), np.int32
            )
            tg = (
                None if self.is_homogeneous
                else np.ascontiguousarray(self._tgt_gidx_c_host[tp], np.int32)
            )
            self._l2p_box_host_cache[lev] = (
                np.ascontiguousarray(tp, np.int32), li, tg
            )
        return self._l2p_box_host_cache[lev]

    def _stage_clock(self) -> tuple[bool, float, Any]:
        nc = self.wrangler._use_native_c
        return (
            nc, time.perf_counter() if nc else 0.0,
            None if nc else _require_pyopencl()[0].enqueue_marker(
                self.wrangler.queue
            ),
        )

    def _stage_future(self, nc: bool, t_s: float, t0: Any, evt: Any) -> Any:
        return (
            _HostTimingFuture(time.perf_counter() - t_s) if nc
            else _opencl_timing(self.wrangler.queue, t0, evt)
        )

    def form_multipoles(
        self, level_start_source_box_nrs: Any, source_boxes: Any, src_weights: Any
    ) -> tuple[list[Any], Any]:
        """Form Cartesian Taylor multipoles from Chebyshev-encoded sources."""
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        q, fdt = w.queue, np.dtype(w.work_dtype)
        nc, t_s, t0 = self._stage_clock()
        evt: Any = t0
        reuse = self.config.reuse_encoded_src and getattr(
            w, "_pde_driver_pass_active", False
        )
        mps = w._stage_level_zeros("mpole") if nc else w.multipole_expansion_zeros()
        ls, sb = self._resolve_lvl_boxes(
            level_start_source_box_nrs, source_boxes, is_src=True
        )
        if nc:
            from volumential.fmm.pde_conforming._native_c import (
                run_parity_matvec_native_c,
            )

            sw0 = w._solver_calls.hold("leaf weights", to_host(q, src_weights[0]))
            sr, sa = self._encode_src_modes_native_c(sw0, is_weighted=True)
            saf: Any = (
                sa if np.dtype(sa.dtype) == fdt
                else w._solver_calls.hold("leaf modes far", sa, fdt)
            )
        else:
            cl, cla = _require_pyopencl()
            sw0 = src_weights[0].with_queue(q)
            sr, sa, evt = self._encode_src_modes(sw0, is_weighted=True)
            if reuse:
                sr.add_event(evt)
                sa.add_event(evt)
            if np.dtype(sa.dtype) != fdt:
                evt.wait()
                saf = sa.with_queue(q).astype(fdt, queue=q)
                evt = cl.enqueue_marker(
                    q, wait_for=list(getattr(saf, "events", ())) or None
                )
            else:
                saf = sa

        self._cached_src_raw, self._cached_src_act, self._cached_src_w0_dev = (
            (sr, sa, sw0) if reuse else (None, None, None)
        )
        for lev, s0, s1 in _iter_nonempty_levels(ls, w.nlevels):
            if nc:
                act, dst, bsc = self._p2m_level_box_host(lev, sb[s0:s1], fdt)
                run_parity_matvec_native_c(
                    saf, self._p2m_by_lev[lev][0], mps[lev], src_idx=act,
                    dst_idx=dst, box_scale=bsc, accumulate=False, queue=q,
                )
            else:
                if lev not in self._p2m_box_cache:
                    ah, dh, bh = self._p2m_level_box_host(lev, sb[s0:s1], fdt)
                    self._p2m_box_cache[lev] = (
                        cla.to_device(q, ah), cla.to_device(q, dh),
                        cla.to_device(q, bh) if bh is not None else None,
                    )
                ad, dd, bd = self._p2m_box_cache[lev]
                evt = self._run_parity_matvec(
                    saf, self._p2m_by_lev[lev][0], mps[lev], n_boxes=int(dd.size),
                    src_idx_dev=ad, dst_idx_dev=dd, box_scale_dev=bd,
                    accumulate=False, wait_for=[evt],
                )
                mps[lev].add_event(evt)
        return mps, self._stage_future(nc, t_s, t0, evt)

    def eval_direct(
        self, mode_coefs: Any, *, defer_decode: bool = False
    ) -> tuple[Any, Any]:
        """Evaluate near-field List 1 via Wave-9d :math:`B_3` orbit engine."""
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        q = w.queue
        nc, t_s, t0 = self._stage_clock()
        can = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        vfy = (
            can and self.config.verify_reuse_encoded_src
            and not getattr(w, "_pde_canonical_src_weights", False)
        )
        cr, ca, cw0 = (
            self._cached_src_raw, self._cached_src_act, self._cached_src_w0_dev
        )
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None

        if nc:
            from volumential.fmm.pde_conforming._native_c import (
                run_verify_canonical_weights_native_c,
            )

            self._ensure_native_c_host_state()
            fh = w._solver_calls.hold(
                "leaf values", to_host(q, mode_coefs), w.dtype
            )
            if vfy:
                dm, rm = run_verify_canonical_weights_native_c(
                    np.asarray(cw0), fh, self._box_gidx_c_host,
                    self._nc_inv_w_unit_f64_host, self._act_inv_vol_host,
                )
                can = _within_reuse_tol(dm, rm, fh.dtype)
            sr, sa = (
                (cr, ca) if can
                else self._encode_src_modes_native_c(fh, is_weighted=False)
            )
            assert sr is not None and sa is not None
            pa: Any = w._solver_calls.zeros(
                "pot list1", (int(w.tree.ntargets),), self.dtype
            )
            uh = self._eval_direct_target_native_c(
                0, sr, sa, pa, defer_decode=defer_decode
            )
            evt: Any = None
        else:
            cl, cla = _require_pyopencl()
            fd = (
                mode_coefs.with_queue(q) if _is_cl_array(mode_coefs)
                else cla.to_device(
                    q, np.ascontiguousarray(mode_coefs, dtype=w.dtype)
                )
            )
            if vfy:
                assert cw0 is not None
                dm, rm = run_verify_canonical_weights(
                    q, cw0, fd, self._box_gidx_c_dev, self._inv_w_unit_f64_dev,
                    self._act_inv_vol_f64_dev, transform=self.config.transform,
                    allocator=self._mem_pool,
                )
                can = _within_reuse_tol(dm, rm, fd.dtype)
            if can:
                assert cr is not None and ca is not None
                sr, sa = cr, ca
                evt = cl.enqueue_marker(
                    q, wait_for=collect_events(None, sr, sa) or None
                )
            else:
                sr, sa, evt = self._encode_src_modes(fd, is_weighted=False)
            pa = cla.zeros(
                q, (int(w.tree.ntargets),), dtype=self.dtype,
                allocator=self._mem_pool,
            )
            uh, evt = self._eval_direct_target(
                self._target_states[0], sr, sa, pa,
                defer_decode=defer_decode, evt=evt,
            )
            pa.add_event(evt)
            del sr, sa
            self._mem_pool.free_held()
        self._pending_h_accum = [uh] if (defer_decode and uh is not None) else None
        return obj_array_1d([pa]), self._stage_future(nc, t_s, t0, evt)

    def eval_direct_batch(
        self, mode_coefs_batch: Any, *, defer_decode: bool = False
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate near-field List 1 across ``K`` simultaneous RHS densities."""
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        ai = np.ascontiguousarray(
            to_host(w.queue, mode_coefs_batch), dtype=self.dtype
        )
        if not w._use_native_c:
            po = np.empty(ai.shape, dtype=self.dtype)
            for k in range(int(ai.shape[1])):
                pk, _ = self.eval_direct(
                    np.ascontiguousarray(ai[:, k]), defer_decode=False
                )
                po[:, k] = np.asarray(
                    to_host(w.queue, _unwrap_pot(pk)), dtype=self.dtype
                )
            return po, None
        from volumential.fmm.taylor_m2l._batch_native_c import (
            encode_pde_src_modes_batch_native_c,
            eval_pde_direct_batch_native_c,
        )

        sr, sa = encode_pde_src_modes_batch_native_c(self, ai, is_weighted=False)
        pb = np.zeros((int(w.tree.ntargets), int(ai.shape[1])), dtype=self.dtype)
        return pb, eval_pde_direct_batch_native_c(
            self, sr, sa, pb, defer_decode=defer_decode
        )

    def eval_locals(
        self, level_start_target_box_nrs: Any, target_boxes: Any,
        local_exps: list[Any], *, out_pot: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse Cartesian Taylor local expansions into :math:`\\mathcal{H}_p`."""
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        q = w.queue
        nc, t_s, t0 = self._stage_clock()
        pend, self._pending_h_accum = self._pending_h_accum, None
        acc, st0 = out_pot is not None, self._target_states[0]
        ls, tb = self._resolve_lvl_boxes(
            level_start_target_box_nrs, target_boxes, is_src=False
        )
        if nc:
            self._ensure_native_c_host_state()

        def _zeros(lbl: str, sh: tuple[int, ...]) -> Any:
            return (
                w._solver_calls.zeros(lbl, sh, self.dtype) if nc
                else _require_pyopencl()[1].zeros(
                    q, sh, dtype=self.dtype, allocator=self._mem_pool
                )
            )

        if acc:
            pot, pa = out_pot, _unwrap_pot(out_pot)
        else:
            pa = _zeros("pot leaf far", (int(w.tree.ntargets),))
            pot = obj_array_1d([pa])
        uh = (
            pend[0] if pend is not None
            else _zeros("leaf far modes", (self.plan.n_tboxes, self.n_tgt_H))
        )
        evt: Any = (
            None if nc else _require_pyopencl()[0].enqueue_marker(
                q, wait_for=collect_events(None, uh) or None
            )
        )
        xt: dict[int, Any] = {}
        keep: list[Any] = []
        for lev, s0, s1 in _iter_nonempty_levels(ls, w.nlevels):
            info, lv = st0.l2p_by_lev[lev], local_exps[lev]
            if nc:
                from volumential.fmm.pde_conforming._native_c import (
                    run_parity_matvec_native_c,
                )

                tp, li, tg = self._l2p_level_box_host(lev, tb[s0:s1])
                if int(tp.size) == 0:
                    continue
                lin = (
                    lv if np.dtype(lv.dtype) == self.dtype
                    else w._solver_calls.hold(f"leaf local {lev}", lv, self.dtype)
                )
                run_parity_matvec_native_c(
                    lin, info["D_pmat"], uh, src_idx=li, dst_idx=tp,
                    accumulate=True, queue=q,
                )
                if info["tail_oct_pmat"] is not None:
                    xt[lev] = (
                        w._solver_calls.hold(f"leaf tail {lev}", lin[li]),
                        info["tail_oct_pmat"], tp, tg,
                    )
                continue
            _, cla = _require_pyopencl()
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tb[s0:s1], int(w._level_start_box_nrs[lev]),
                    loc_ids_on_device=True,
                )
            tpd, lid, tgd = self._l2p_box_cache[lev]
            if int(tpd.size) == 0:
                continue
            lin = (
                lv if np.dtype(lv.dtype) == self.dtype
                else lv.astype(self.dtype, queue=q)
            )
            if lin is not lv:
                keep.append(lin)
            evt = self._run_parity_matvec(
                lin, info["D_pmat"], uh, n_boxes=int(tpd.size), src_idx_dev=lid,
                dst_idx_dev=tpd, accumulate=True,
                wait_for=collect_events([evt], lin),
            )
            if info["tail_oct_pmat"] is not None:
                ld = cla.to_device(
                    q, np.ascontiguousarray(lin.get(queue=q)[lid.get(queue=q)])
                )
                keep.append(ld)
                xt[lev] = (ld, info["tail_oct_pmat"], tpd, tgd)

        if nc:
            self._decode_u_H_to_pot_native_c(
                uh, pa, accumulate=acc, extra_tail_by_lev=xt or None
            )
            return pot, self._stage_future(True, t_s, None, None)
        evt = self._decode_u_H_to_pot(
            uh, pa, accumulate=acc, extra_tail_by_lev=xt or None,
            wait_for=collect_events([evt], *([pa] if acc else ())),
        )
        del uh, xt, keep
        pa.add_event(evt)
        self._mem_pool.free_held()
        return pot, self._stage_future(False, t_s, t0, evt)
