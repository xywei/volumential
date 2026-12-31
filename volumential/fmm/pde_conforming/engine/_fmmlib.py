# SPDX-License-Identifier: MIT
"""FMMLib specialization of the PDE-conforming leaf-stage engine."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime import SumpyTimingFuture
from volumential.fmm.pde_conforming.basis import (
    _build_octant_butterfly_meta,
    _fmmlib_expansion_degrees,
    _OctantButterflyMeta,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine._base import BasePDEConformingEngine
from volumential.fmm.pde_conforming.engine._helpers import (
    _is_cl_array,
    _merge_events,
    _require_pyopencl,
    _resolve_list1_traversal_arrays,
)
from volumential.fmm.pde_conforming.kernels import run_gather_scale_slice


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _pack_host_pots(host_pots: list[np.ndarray]) -> Any:
    """Unwrap single-output potential or wrap multi-output list as object array."""
    return host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)


class FMMLibPDEConformingEngine(BasePDEConformingEngine):
    """Self-contained leaf-stage accelerator attached to an
    :class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Initialize the FMMLib PDE-conforming engine."""
        super().__init__(wrangler, config)
        self._p2m_setup_done = self._l2p_setup_done = False
        self._cached_p2m_f_host: np.ndarray | None = None
        self._cached_src_raw_im: pyopencl.array.Array | None = None
        self._cached_src_act_im: pyopencl.array.Array | None = None
        self._pending_h_accum_im: list[pyopencl.array.Array | None] | None = None
        self._oct_meta_expn: _OctantButterflyMeta | None = None

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally``)."""
        super().clear_transient_state()
        self._cached_p2m_f_host = self._pending_h_accum_im = None
        self._cached_src_raw_im = self._cached_src_act_im = None

    def _timing(self, t0: Any, evt: Any = None) -> SumpyTimingFuture:
        """Build a :class:`SumpyTimingFuture` between marker *t0* and *evt*."""
        cl, _ = _require_pyopencl()
        q = self.wrangler.queue
        end = cl.enqueue_marker(q, wait_for=[evt] if evt else None)
        return SumpyTimingFuture(q, [], markers=(t0, end))

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for an FMMLib *wrangler*."""
        if getattr(wrangler, "use_dipoles", False):
            return (
                False,
                "dipole sources (DirectionalSourceDerivative) are not supported",
            )
        if (eqn := wrangler.tree_indep.eqn_letter) not in ("l", "h"):
            return False, f"unsupported eqn_letter={eqn!r}"

        def _flt(pk: _ParsedPDEKernel) -> str | None:
            """Reject source derivatives and higher-order target derivatives."""
            if pk.src_deriv_order != 0:
                return f"source derivatives not supported in FMMLib ({pk.kernel!r})"
            if pk.tgt_deriv_order > 1:
                return (
                    f"higher-order target derivatives not supported ({pk.kernel!r})"
                )
            return None

        ht = wrangler.tree
        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler, device_tree=wrangler.device_tree,
            root_extent=float(ht.root_extent), dim=int(wrangler.dim),
            counts=np.asarray(ht.box_target_counts_nonchild),
            box_levels=np.asarray(ht.box_levels),
            target_filter=_flt, check_custom_table_extent=True,
        )
        return ok, reason

    def _probe_sumpy_e2p(
        self, loc_exp: Any, base_knl: Any, pts_c_unit: np.ndarray,
        b_ext: float, rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy's ``LinearPDEConformingVolumeTaylorLocalExpansion``."""
        try:
            from sumpy.array_context import (
                PyOpenCLArrayContext as SumpyPyOpenCLArrayContext,
            )
        except ImportError as exc:
            raise ImportError(
                "FMMLibPDEConformingEngine._probe_sumpy_e2p requires optional "
                "BIE/GPU dependencies ('sumpy', 'pyopencl'). "
                "Install volumential[inducer] (or volumential[gpu,bie])."
            ) from exc
        pdt = np.complex128 if base_knl.is_complex_valued else np.float64
        return self._probe_sumpy_e2p_basis(
            SumpyPyOpenCLArrayContext(self.wrangler.queue),
            loc_exp, base_knl, pts_c_unit, b_ext, rscale,
            dim=int(self.wrangler.dim), probe_dtype=pdt, out_dtype=np.dtype(pdt),
        )

    def _probe_fmmlib_formmp(
        self, pts_u: np.ndarray, w_u: np.ndarray, V_src: np.ndarray,
        b_ext: float, rscale: float, nterms: int,
    ) -> np.ndarray:
        """Probe FMMLib ``formmp`` on the *V_src* modal columns at *b_ext*."""
        w, formmp = self.wrangler, self.wrangler.tree_indep.get_routine("%ddformmp")
        n_mp, n_src = int(np.prod(w.expansion_shape(int(nterms)))), V_src.shape[1]
        pts_sc = np.asfortranarray(b_ext * pts_u, dtype=np.float64)
        ctr = np.zeros(int(w.dim), dtype=np.float64)
        chg = np.ascontiguousarray(
            (b_ext ** int(w.dim)) * w_u[:, None] * V_src, dtype=np.complex128
        )
        mat = np.empty((n_mp, n_src), dtype=np.complex128)
        for col in range(n_src):
            ier, mp = formmp(
                rscale=float(rscale), source=pts_sc, center=ctr,
                charge=np.ascontiguousarray(chg[:, col], dtype=np.complex128),
                nterms=int(nterms), **w.kernel_kwargs,
            )
            if np.any(np.asarray(ier) != 0):
                raise RuntimeError(f"FMMLib formmp probe failed with ier={ier!r}")
            mat[:, col] = np.asarray(mp, dtype=np.complex128).T.ravel()
        return mat

    def _probe_fmmlib_taeval(
        self, pts_u: np.ndarray, b_ext: float, rscale: float, nterms: int
    ) -> list[np.ndarray]:
        """Probe FMMLib ``taeval`` across all local-expansion basis entries."""
        w = self.wrangler
        taeval, sh = w.tree_indep.get_expn_eval_routine("ta"), w.expansion_shape(
            int(nterms)
        )
        n_loc = int(np.prod(sh))
        pts_sc = np.asfortranarray(b_ext * pts_u, dtype=np.float64)
        ctr = np.zeros(int(w.dim), dtype=np.float64)
        mats = [
            np.zeros((pts_u.shape[1], n_loc), dtype=np.complex128) for _ in w.outputs
        ]
        unit = np.zeros(sh, dtype=np.complex128)
        for j in range(n_loc):
            unit.flat[j] = 1.0
            pot, grad = taeval(
                rscale=float(rscale), center=ctr, expn=np.asfortranarray(unit.T),
                ztarg=pts_sc, **w.kernel_kwargs,
            )
            for k_idx, axes in enumerate(w.outputs):
                mats[k_idx][:, j] = grad[axes[0]] if axes else pot
            unit.flat[j] = 0.0
        return mats

    def _verify_laplace_p2m_scaling(
        self, M_u: np.ndarray, degs: np.ndarray, pts_u: np.ndarray, w_u: np.ndarray,
        V_src: np.ndarray, b_ext: float, rscale: float, nterms: int,
    ) -> np.ndarray | None:
        """Detect exact Laplace ``rscale`` exponent (+1 or -1) for P2M."""
        w, dim = self.wrangler, int(self.wrangler.dim)
        ct = np.random.default_rng(20260401).standard_normal(V_src.shape[1])
        ier, mp_ref = w.tree_indep.get_routine("%ddformmp")(
            rscale=float(rscale),
            source=np.asfortranarray(b_ext * pts_u, dtype=np.float64),
            center=np.zeros(dim, dtype=np.float64),
            charge=np.ascontiguousarray(
                (b_ext**dim) * w_u * (V_src @ ct), dtype=np.complex128
            ),
            nterms=int(nterms), **w.kernel_kwargs,
        )
        if np.any(np.asarray(ier) != 0):
            return None
        ref = np.asarray(mp_ref, dtype=np.complex128).T.ravel()
        rn, base = max(float(np.linalg.norm(ref)), 1e-30), M_u @ ct
        for sgn in (-1.0, 1.0):
            sc = ((b_ext**dim) * ((b_ext * (rscale**sgn)) ** degs)).astype(
                np.complex128
            )
            if float(np.linalg.norm(sc * base - ref)) / rn < 1e-11:
                return sc
        return None

    def _verify_laplace_l2p_scaling(
        self, V_u_k: list[np.ndarray], degs: np.ndarray, pts_u: np.ndarray,
        b_ext: float, rscale: float, nterms: int, d_ords: list[int],
    ) -> list[np.ndarray] | None:
        """Detect exact Laplace ``taeval`` scaling across all outputs."""
        w = self.wrangler
        sh = w.expansion_shape(int(nterms))
        n_loc, rng = int(np.prod(sh)), np.random.default_rng(20260402)
        ev = (rng.standard_normal(n_loc) + 1j * rng.standard_normal(n_loc)).astype(
            np.complex128
        )
        pot, grad = w.tree_indep.get_expn_eval_routine("ta")(
            rscale=float(rscale), center=np.zeros(int(w.dim), dtype=np.float64),
            expn=np.asfortranarray(ev.reshape(sh).T),
            ztarg=np.asfortranarray(b_ext * pts_u, dtype=np.float64),
            **w.kernel_kwargs,
        )
        refs = [
            np.asarray(grad[ax[0]] if ax else pot, dtype=np.complex128)
            for ax in w.outputs
        ]
        for sgn in (-1.0, 1.0):
            scales = []
            for Vu, rv, to in zip(V_u_k, refs, d_ords, strict=True):
                sc = ((b_ext ** (-to)) * ((b_ext * (rscale**sgn)) ** degs)).astype(
                    np.complex128
                )
                err = float(np.linalg.norm(Vu @ (sc * ev) - rv))
                if err / max(float(np.linalg.norm(rv)), 1e-30) >= 1e-11:
                    break
                scales.append(sc)
            else:
                return scales
        return None

    def _probe_by_level(
        self, levels: list[int], probe_fn: Callable[[float, float, int], Any],
        verify_fn: Callable[[Any, np.ndarray, float, float, int], Any],
    ) -> dict[int, tuple[Any, Any]]:
        """Probe per-level FMMLib operators reusing unit-box Laplace scaling."""
        w, uc, out = self.wrangler, {}, {}
        for lv in levels:
            ov = int(w.level_orders[lv])
            b_l = float(w.tree.root_extent) * (0.5**lv)
            rs_l = float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ov not in uc:
                    uc[ov] = (
                        probe_fn(1.0, 1.0, ov),
                        _fmmlib_expansion_degrees(
                            self.dim, w.tree_indep.eqn_letter, ov
                        ),
                    )
                u_val, degs = uc[ov]
                sc = verify_fn(u_val, degs, b_l, rs_l, ov)
                if sc is not None:
                    out[lv] = (u_val, sc)
                    continue
            out[lv] = (probe_fn(b_l, rs_l, ov), None)
        return out

    def _ensure_setup(self) -> None:
        """Build shared List 1 tables and initialize FMMLib leaf caches."""
        if self._setup_done:
            return
        w, q = self.wrangler, self.wrangler.queue
        ht, htr = w.tree, w.traversal
        tb_h, ns_h, nl_h, nl_d = _resolve_list1_traversal_arrays(
            htr, ht, q, self.config.traversal_mode
        )
        self._expn_dtype = np.dtype(w.tree_indep.dtype)
        self._is_real_pde = w.tree_indep.eqn_letter == "l"
        common = self._setup_common(
            device_tree=w.device_tree, root_extent=float(ht.root_extent),
            nsources=int(ht.nsources), dim=int(w.dim),
            dtype=np.dtype(np.float64) if self._is_real_pde else self._expn_dtype,
            inv_scale_factor=1.0 / float(w.get_scale_factor()),
            raw_counts=np.asarray(ht.box_target_counts_nonchild, np.int32),
            box_centers_host=np.asarray(ht.box_centers, np.float64),
            box_levels_host=np.asarray(ht.box_levels, np.int32),
            box_starts_tgt_host=np.asarray(ht.box_target_starts, np.int64),
            box_starts_src_host=np.asarray(ht.box_source_starts, np.int64),
            trav_tboxes_host=tb_h, trav_nstarts_host=ns_h,
            trav_nlists_host=nl_h, nlists_dev=nl_d,
            probe_conforming_basis=lambda lH, bk, pu, _d, _n, bl, lv: (
                self._probe_sumpy_e2p(
                    lH, bk, pu,
                    1.0 if (lv is None or bl is None) else bl,
                    1.0 if (lv is None or bl is None) else bl,
                )
            ),
            engine_name="FMMLibPDEConformingEngine",
        )
        for kn in (
            "pts_c_unit", "w_c_unit", "V_src", "V_H_base_unit",
            "P_H_base_unit", "V_H_base_by_lev", "P_H_base_by_lev",
        ):
            setattr(self, f"_{kn}", common[kn])
        self._p2m_by_lev: dict[
            int, tuple[_ParitySparseMatrixDev, pyopencl.array.Array | None]
        ] = {}
        self._p2m_level_cache: dict[int, tuple[Any, np.ndarray]] = {}
        self._l2p_box_cache: dict[int, tuple[Any, np.ndarray, Any]] = {}
        self._setup_done = True

    def _ensure_p2m_setup(self) -> None:
        """Lazily probe FMMLib ``formmp`` matrices on first P2M call."""
        self._ensure_setup()
        if self._p2m_setup_done:
            return
        _, cla = _require_pyopencl()
        q, dt = self.wrangler.queue, self._expn_dtype
        probed = self._probe_by_level(
            self._active_src_levels,
            lambda b, rs, o: self._probe_fmmlib_formmp(
                self._pts_c_unit, self._w_c_unit, self._V_src, b, rs, o
            ),
            lambda mu, degs, b, rs, o: self._verify_laplace_p2m_scaling(
                mu, degs, self._pts_c_unit, self._w_c_unit, self._V_src, b, rs, o
            ),
        )
        packed_by_ord: dict[int, _ParitySparseMatrixDev] = {}
        for lv, (mat, sc) in probed.items():
            ov = int(self.wrangler.level_orders[lv])
            if sc is not None:
                if ov not in packed_by_ord:
                    packed_by_ord[ov] = _pack_parity_matrix(q, mat.astype(dt))
                self._p2m_by_lev[lv] = (
                    packed_by_ord[ov], cla.to_device(q, sc.astype(dt))
                )
            else:
                self._p2m_by_lev[lv] = (_pack_parity_matrix(q, mat.astype(dt)), None)
        self._p2m_setup_done = True

    def _ensure_l2p_setup(self) -> None:
        """Lazily probe FMMLib ``taeval`` matrices on first L2P call."""
        self._ensure_setup()
        if self._l2p_setup_done:
            return
        _, cla = _require_pyopencl()
        w, cfg, q, dt = (
            self.wrangler, self.config, self.wrangler.queue, self._expn_dtype
        )
        d_ords = [pk.tgt_deriv_order for pk in self._parsed_tgts]
        mats = self._probe_by_level(
            self._active_tgt_levels,
            lambda b, rs, o: self._probe_fmmlib_taeval(self._pts_c_unit, b, rs, o),
            lambda vu, degs, b, rs, o: self._verify_laplace_l2p_scaling(
                vu, degs, self._pts_c_unit, b, rs, o, d_ords
            ),
        )
        u_pm: dict[tuple[int, int], tuple[Any, Any]] = {}
        for k_idx, st in enumerate(self._target_states):
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ov = int(w.level_orders[lv])
                v_list, sc_list = mats[lv]
                vl = v_list[k_idx]
                use_uc = sc_list is not None and self.is_homogeneous
                if use_uc and (k_idx, ov) in u_pm:
                    d_pmat, tail_oct = u_pm[(k_idx, ov)]
                else:
                    ph = (
                        self._P_H_base_unit
                        if self.is_homogeneous else self._P_H_base_by_lev[lv]
                    )
                    vh = (
                        self._V_H_base_unit
                        if self.is_homogeneous else self._V_H_base_by_lev[lv]
                    )
                    assert ph is not None and vh is not None
                    d_pmat, tail_oct = self._project_l2p_and_tail(
                        ph, vh, vl, self._w_c_unit, proj_dt=dt, pack_dt=dt,
                        truncate=bool(cfg.truncate_l2p),
                    )
                    if use_uc:
                        u_pm[(k_idx, ov)] = (d_pmat, tail_oct)
                l2p_by_lev[lv] = {
                    "n_loc": int(vl.shape[1]),
                    "in_scale_dev": (
                        cla.to_device(q, sc_list[k_idx].astype(dt))
                        if sc_list is not None else None
                    ),
                    "D_pmat": d_pmat, "tail_oct_pmat": tail_oct,
                }
            st.l2p_by_lev = l2p_by_lev
        self._l2p_setup_done = True

    def _to_device_1d(self, ary: Any) -> pyopencl.array.Array:
        """Upload or cast *ary* onto ``self.wrangler.queue`` with ``self.dtype``."""
        _, cla = _require_pyopencl()
        q = self.wrangler.queue
        if _is_cl_array(ary):
            d = ary.with_queue(q)
            return d if d.dtype == self.dtype else d.astype(self.dtype, queue=q)
        return cla.to_device(q, np.ascontiguousarray(ary, dtype=self.dtype))

    def _split_input_to_device(
        self, ary: Any, *, drop_zero_im: bool = True
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array | None]:
        """Convert *ary* into ``(re_dev, im_dev)`` matching ``self.dtype``."""
        _, cla = _require_pyopencl()
        q = self.wrangler.queue
        if not self._is_real_pde or (
            _is_cl_array(ary) and not np.issubdtype(ary.dtype, np.complexfloating)
        ):
            return self._to_device_1d(ary), None
        a_np = ary.get(queue=q) if _is_cl_array(ary) else np.asarray(ary)
        if not np.iscomplexobj(a_np):
            return (
                cla.to_device(q, np.ascontiguousarray(a_np, dtype=self.dtype)), None
            )
        re_d = cla.to_device(
            q, np.ascontiguousarray(np.real(a_np), dtype=self.dtype)
        )
        a_im = np.imag(a_np)
        im_d = (
            cla.to_device(q, np.ascontiguousarray(a_im, dtype=self.dtype))
            if ((not drop_zero_im) or bool(np.any(a_im != 0))) else None
        )
        return re_d, im_d

    def _encode_real_imag(
        self, ary: Any, *, is_weighted: bool, batched: bool,
        drop_zero_im: bool = True,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Split *ary* into real/imag parts and encode source Chebyshev modes."""
        cl, _ = _require_pyopencl()
        enc = self._encode_src_modes_batch if batched else self._encode_src_modes
        f_re, f_im = self._split_input_to_device(ary, drop_zero_im=drop_zero_im)
        sr, sa, evt = enc(f_re, is_weighted=is_weighted)
        sr_im = sa_im = None
        if f_im is not None:
            sr_im, sa_im, evt_im = enc(f_im, is_weighted=is_weighted)
            evt = cl.enqueue_marker(self.wrangler.queue, wait_for=[evt, evt_im])
        return sr, sa, sr_im, sa_im, evt

    def _clear_cached_src(self) -> None:
        """Clear cached P2M source mode buffers."""
        self._cached_src_raw = self._cached_src_act = None
        self._cached_src_raw_im = self._cached_src_act_im = None
        self._cached_p2m_f_host = None

    def form_multipoles(
        self, level_start_source_box_nrs: Any, source_boxes: Any, src_weights: Any
    ) -> tuple[np.ndarray, SumpyTimingFuture]:
        """Form FMMLib multipole expansions via Chebyshev modal P2M."""
        cl, cla = _require_pyopencl()
        self._ensure_p2m_setup()
        w, q, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0, mpoles = cl.enqueue_marker(q), w.multipole_expansion_zeros()
        if self.plan.n_active_boxes == 0:
            return mpoles, self._timing(t0)

        (w0_raw,) = src_weights
        sr, sa, sr_im, sa_im, evt = self._encode_real_imag(
            w0_raw, is_weighted=True, batched=False
        )
        self._clear_cached_src()
        if self.config.reuse_encoded_src and getattr(
            w, "_pde_driver_pass_active", False
        ):
            for a in (sr, sa, sr_im, sa_im):
                if a is not None:
                    a.add_event(evt)
            self._cached_src_raw, self._cached_src_act = sr, sa
            self._cached_src_raw_im, self._cached_src_act_im = sr_im, sa_im
            if self.config.verify_reuse_encoded_src:
                w0_h = (
                    w0_raw.get(queue=q) if _is_cl_array(w0_raw)
                    else np.asarray(w0_raw)
                )
                self._cached_p2m_f_host = (w0_h * self._inv_w_tree_host).astype(
                    self._expn_dtype, copy=False
                )

        if self.dtype != self._expn_dtype:
            evt.wait()
            sa_h = sa.get(queue=q)
            sa_c = (
                (sa_h + 1j * sa_im.get(queue=q)).astype(self._expn_dtype, copy=False)
                if sa_im is not None
                else np.ascontiguousarray(sa_h, dtype=self._expn_dtype)
            )
            sa_p2m = cla.to_device(q, sa_c)
        else:
            sa_p2m = sa

        lstarts, sboxes_h = (
            np.asarray(level_start_source_box_nrs), np.asarray(source_boxes)
        )
        for lev in range(w.tree.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            l_start, mp_v = w.multipole_expansions_view(mpoles, lev)
            if lev not in self._p2m_level_cache:
                lb = sboxes_h[s0:s1].astype(np.int32)
                aids = self._box_to_active[lb].astype(np.int32)
                v = aids >= 0
                self._p2m_level_cache[lev] = (
                    cla.to_device(q, np.ascontiguousarray(aids[v])),
                    (lb[v] - int(l_start)).astype(np.int32),
                )
            act_d, dst_h = self._p2m_level_cache[lev]
            if (n_lv := int(dst_h.size)) == 0:
                continue
            pmat, out_sc = self._p2m_by_lev[lev]
            mp_lv = cla.empty(
                q, (n_lv, pmat.n_out), dtype=self._expn_dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                sa_p2m, pmat, mp_lv, n_boxes=n_lv, src_idx_dev=act_d,
                dst_idx_dev=self._get_box_range(n_lv), out_scale_dev=out_sc,
                accumulate=False, wait_for=[evt],
            )
            mp_lv.add_event(evt)
            sh = w.expansion_shape(int(w.level_orders[lev]))
            mp_v[dst_h] = mp_lv.get(queue=q).reshape(n_lv, *sh)
            del mp_lv

        if sa_p2m is not sa:
            del sa_p2m
        return mpoles, self._timing(t0, evt)

    def _run_direct_targets_host(
        self, sr: Any, sa: Any, sr_im: Any, sa_im: Any, evt: cl.Event, *,
        pot_shape: tuple[int, ...], defer_decode: bool, batched: bool,
        is_trailing: bool = False,
    ) -> tuple[list[np.ndarray], list[Any], list[Any], cl.Event]:
        """Run real + optional imaginary direct target evaluation to host."""
        _, cla = _require_pyopencl()
        q, alloc = self.wrangler.queue, self._mem_pool
        ev_fn = (
            self._eval_direct_target_batch if batched else self._eval_direct_target
        )
        pots, pend, pend_im = [], [], []

        def _one(st: Any, r: Any, a: Any, ev: Any) -> tuple[np.ndarray, Any, Any]:
            """Evaluate one real or imaginary direct-target pass onto host."""
            pd = cla.zeros(q, pot_shape, dtype=self.dtype, allocator=alloc)
            uh, ev = ev_fn(st, r, a, pd, defer_decode=defer_decode, evt=ev)
            pd.add_event(ev)
            ph = pd.get(queue=q)
            del pd
            return ph, uh, ev

        for st in self._target_states:
            p_re, u_H, evt = _one(st, sr, sa, evt)
            if u_H is not None:
                pend.append(u_H)
            if sr_im is not None and sa_im is not None:
                p_im, u_im, evt = _one(st, sr_im, sa_im, evt)
                if defer_decode:
                    pend_im.append(u_im)
                p_h = (p_re + 1j * p_im).astype(self._expn_dtype)
            else:
                if defer_decode:
                    pend_im.append(None)
                p_h = p_re.astype(self._expn_dtype, copy=False)
            pots.append(
                np.ascontiguousarray(p_h.T) if (batched and is_trailing) else p_h
            )
        return pots, pend, pend_im, evt

    def _eval_direct_core(
        self, mode_coefs: Any, *, defer_decode: bool, rhs_axis: int | None
    ) -> tuple[Any, SumpyTimingFuture]:
        """Unified single-RHS and multi-RHS FMMLib compressed List 1 eval."""
        cl, _ = _require_pyopencl()
        self._ensure_setup()
        w, q, batched = self.wrangler, self.wrangler.queue, rhs_axis is not None
        t0, ntgt = cl.enqueue_marker(q), int(w.tree.ntargets)

        if batched:
            assert rhs_axis is not None
            f_in, _, is_tr = self._normalize_batch_rhs_input(
                mode_coefs, rhs_axis=rhs_axis
            )
            n_rhs = int(f_in.shape[0])
            if self.plan.n_tboxes == 0 or n_rhs == 0:
                sh = (ntgt, n_rhs) if is_tr else (n_rhs, ntgt)
                return _pack_host_pots([
                    np.zeros(sh, dtype=self._expn_dtype)
                    for _ in self._target_states
                ]), self._timing(t0)
            sr, sa, sr_i, sa_i, evt = self._encode_real_imag(
                f_in, is_weighted=False, batched=True, drop_zero_im=False
            )
            pots, _, _, evt = self._run_direct_targets_host(
                sr, sa, sr_i, sa_i, evt, pot_shape=(n_rhs, ntgt),
                defer_decode=defer_decode, batched=True, is_trailing=is_tr,
            )
            return _pack_host_pots(pots), self._timing(t0, evt)

        if self.plan.n_tboxes == 0:
            self._pending_h_accum = self._pending_h_accum_im = None
            return w.output_zeros(), self._timing(t0)
        cr, ca = self._cached_src_raw, self._cached_src_act
        cr_i, ca_i, cf_h = (
            self._cached_src_raw_im, self._cached_src_act_im, self._cached_p2m_f_host
        )
        self._clear_cached_src()
        reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and ca is not None and cr is not None
        )
        if (
            reuse
            and self.config.verify_reuse_encoded_src
            and not getattr(w, "_pde_canonical_src_weights", False)
        ):
            if cf_h is None:
                reuse = False
            else:
                mc_h = (
                    mode_coefs.get(queue=q).astype(self._expn_dtype, copy=False)
                    if _is_cl_array(mode_coefs)
                    else np.asarray(mode_coefs, dtype=self._expn_dtype)
                )
                m = self._inv_w_tree_host != 0
                reuse = mc_h.shape == cf_h.shape and bool(
                    np.allclose(mc_h[m], cf_h[m], rtol=1e-12, atol=1e-13)
                )
        if reuse:
            sr, sa, sr_i, sa_i = cr, ca, cr_i, ca_i
            evt = _merge_events(q, sr, sa, sr_i, sa_i)
        else:
            sr, sa, sr_i, sa_i, evt = self._encode_real_imag(
                mode_coefs, is_weighted=False, batched=False
            )
        pots, pend, pend_im, evt = self._run_direct_targets_host(
            sr, sa, sr_i, sa_i, evt, pot_shape=(ntgt,),
            defer_decode=defer_decode, batched=False,
        )
        self._pending_h_accum = pend if defer_decode else None
        self._pending_h_accum_im = pend_im if defer_decode else None
        return _pack_host_pots(pots), self._timing(t0, evt)

    def eval_direct(
        self, mode_coefs: Any, *, defer_decode: bool = False
    ) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR."""
        return self._eval_direct_core(
            mode_coefs, defer_decode=defer_decode, rhs_axis=None
        )

    def eval_direct_batch(
        self, mode_coefs_batch: Any, *, defer_decode: bool = False,
        rhs_axis: int = 0,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 across ``K`` simultaneous RHSs."""
        return self._eval_direct_core(
            mode_coefs_batch, defer_decode=defer_decode, rhs_axis=rhs_axis
        )

    def eval_locals(
        self, level_start_target_box_nrs: Any, target_boxes: Any, local_exps: Any
    ) -> tuple[Any, SumpyTimingFuture]:
        """Project FMMLib local expansions into :math:`\\mathcal{H}_p` and decode."""
        cl, cla = _require_pyopencl()
        self._ensure_l2p_setup()
        w, q, alloc, plan, tf = (
            self.wrangler, self.wrangler.queue, self._mem_pool,
            self.plan, self.config.transform,
        )
        t0 = cl.enqueue_marker(q)
        p_in, p_im_in = self._pending_h_accum, self._pending_h_accum_im
        self._pending_h_accum = self._pending_h_accum_im = None
        if plan.n_tboxes == 0:
            return w.output_zeros(), self._timing(t0)

        lstarts, tboxes_h = (
            np.asarray(level_start_target_box_nrs), np.asarray(target_boxes)
        )
        lev_ups = []
        for lev in range(w.tree.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            t_start, loc_v = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_h[s0:s1], int(t_start), loc_ids_on_device=False
                )
            tp_d, li_h, tg_d = self._l2p_box_cache[lev]
            if (n_lv := int(li_h.size)) > 0:
                lf = np.ascontiguousarray(
                    loc_v[li_h].reshape(n_lv, -1), dtype=self._expn_dtype
                )
                lev_ups.append((lev, cla.to_device(q, lf), tp_d, tg_d))

        ntgt, pots, last_evt = int(w.tree.ntargets), [], t0

        def _dec_real(u_p: np.ndarray, wev: cl.Event) -> tuple[np.ndarray, cl.Event]:
            """Decode one real ``u_H`` component into host target potentials."""
            ud = cla.to_device(q, u_p)
            pd = cla.zeros(q, (ntgt,), dtype=self.dtype, allocator=alloc)
            ev = self._decode_u_H_to_pot(
                ud, pd, accumulate=False, extra_tail_by_lev=None, wait_for=[wev]
            )
            del ud
            pd.add_event(ev)
            oh = pd.get(queue=q)
            del pd
            return oh, ev

        for k_idx, st in enumerate(self._target_states):
            u_H = (
                p_in[k_idx] if (not self._is_real_pde and p_in is not None)
                else cla.zeros(
                    q, (plan.n_tboxes, self.n_tgt_H),
                    dtype=self._expn_dtype, allocator=alloc,
                )
            )
            evt, extra_tail, keep = _merge_events(q, u_H), {}, []
            for lev, loc_d, tp_d, tg_d in lev_ups:
                info = st.l2p_by_lev[lev]
                n_lv, n_loc = int(tp_d.size), int(info["n_loc"])
                if info["in_scale_dev"] is not None:
                    loc_in = cla.empty(
                        q, (n_lv, n_loc), dtype=self._expn_dtype, allocator=alloc
                    )
                    evt = run_gather_scale_slice(
                        q, loc_d, self._get_box_range(n_lv), info["in_scale_dev"],
                        loc_in, slice_offset=0, n_slice=n_loc, transform=tf,
                        wait_for=[evt, *getattr(loc_d, "events", ())],
                    )
                else:
                    loc_in = loc_d
                evt = self._run_parity_matvec(
                    loc_in, info["D_pmat"], u_H, n_boxes=n_lv,
                    src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tp_d,
                    accumulate=True, wait_for=[evt],
                )
                if info["tail_oct_pmat"] is not None:
                    extra_tail[lev] = (loc_in, info["tail_oct_pmat"], tp_d, tg_d)
                    keep.append(loc_in)
                elif loc_in is not loc_d:
                    del loc_in

            if not self._is_real_pde:
                pd = cla.zeros(q, (ntgt,), dtype=self._expn_dtype, allocator=alloc)
                evt = self._decode_u_H_to_pot(
                    u_H, pd, accumulate=False,
                    extra_tail_by_lev=extra_tail or None, wait_for=[evt],
                )
                del u_H
                pd.add_event(evt)
                pots.append(pd.get(queue=q))
                del pd
            else:
                u_H.add_event(evt)
                u_loc = u_H.get(queue=q)
                del u_H
                u_re = np.ascontiguousarray(u_loc.real, dtype=self.dtype)
                u_im = np.ascontiguousarray(u_loc.imag, dtype=self.dtype)
                if p_in is not None:
                    u_re = u_re + p_in[k_idx].get(queue=q)
                has_pim = p_im_in is not None and p_im_in[k_idx] is not None
                if has_pim:
                    assert p_im_in is not None and p_im_in[k_idx] is not None
                    u_im = u_im + p_im_in[k_idx].get(queue=q)
                p_re, evt = _dec_real(u_re, evt)
                re_sc = max(float(np.max(np.abs(u_re))) if u_re.size else 0.0, 1.0)
                im_mx = float(np.max(np.abs(u_im))) if u_im.size else 0.0
                if has_pim or im_mx > 1e-14 * re_sc:
                    p_im, evt = _dec_real(u_im, evt)
                    p_tot = (p_re + 1j * p_im).astype(self._expn_dtype)
                else:
                    p_tot = p_re.astype(self._expn_dtype)
                if extra_tail:
                    if self._oct_meta_expn is None:
                        self._oct_meta_expn = _build_octant_butterfly_meta(
                            q, self.dim, self.q, self._expn_dtype
                        )
                    pt = cla.zeros(
                        q, (ntgt,), dtype=self._expn_dtype, allocator=alloc
                    )
                    evt = self._decode_extra_tail(
                        extra_tail, pt, self._oct_meta_expn,
                        dtype=self._expn_dtype, wait_for=[evt],
                    )
                    pt.add_event(evt)
                    p_tot = p_tot + pt.get(queue=q)
                    del pt
                pots.append(p_tot)

            extra_tail.clear()
            keep.clear()
            last_evt = evt

        return _pack_host_pots(pots), self._timing(t0, last_evt)
