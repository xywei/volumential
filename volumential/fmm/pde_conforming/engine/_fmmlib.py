# SPDX-License-Identifier: MIT
"""FMMLib specialization of the PDE-conforming leaf-stage engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime import SumpyTimingFuture
from volumential.fmm.pde_conforming.basis import (
    _build_octant_butterfly_meta,
    _fmmlib_expansion_degrees,
    _fold_general_to_octant_matrix,
    _OctantButterflyMeta,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
    _sparsify_projected_matrix,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine._base import BasePDEConformingEngine
from volumential.fmm.pde_conforming.engine._helpers import (
    _is_cl_array,
    _require_pyopencl,
    _resolve_list1_traversal_arrays,
)
from volumential.fmm.pde_conforming.kernels import run_gather_scale_slice


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class FMMLibPDEConformingEngine(BasePDEConformingEngine):
    """Self-contained leaf-stage accelerator attached to an
    :class:`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`.

    Supports 2D and 3D Laplace and Helmholtz volume potentials, including
    scalar potentials and ``AxisTargetDerivative`` (``ifgrad=True``) targets,
    while keeping all expansion arrays in FMMLib's native host NumPy format.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        """Initialize the FMMLib PDE-conforming engine."""
        super().__init__(wrangler, config)
        self._p2m_setup_done = False
        self._l2p_setup_done = False
        self._cached_p2m_f_host: np.ndarray | None = None
        self._cached_src_raw_im: pyopencl.array.Array | None = None
        self._cached_src_act_im: pyopencl.array.Array | None = None
        self._pending_h_accum_im: list[pyopencl.array.Array | None] | None = None
        self._oct_meta_expn: _OctantButterflyMeta | None = None

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        super().clear_transient_state()
        self._cached_p2m_f_host = None
        self._cached_src_raw_im = None
        self._cached_src_act_im = None
        self._pending_h_accum_im = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for an FMMLib *wrangler*."""
        if getattr(wrangler, "use_dipoles", False):
            return False, "dipole sources (DirectionalSourceDerivative) are not supported"
        if wrangler.tree_indep.eqn_letter not in ("l", "h"):
            return False, f"unsupported eqn_letter={wrangler.tree_indep.eqn_letter!r}"

        def _fmmlib_filter(pk: _ParsedPDEKernel) -> str | None:
            if pk.src_deriv_order != 0:
                return f"source derivatives not supported in FMMLib PDE-conforming ({pk.kernel!r})"
            if pk.tgt_deriv_order > 1:
                return f"higher-order target derivatives not supported ({pk.kernel!r})"
            return None

        host_tree = wrangler.tree
        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=wrangler.device_tree,
            root_extent=float(host_tree.root_extent),
            dim=int(wrangler.dim),
            counts=np.asarray(host_tree.box_target_counts_nonchild),
            box_levels=np.asarray(host_tree.box_levels),
            target_filter=_fmmlib_filter,
            check_custom_table_extent=True,
        )
        return ok, reason

    def _probe_sumpy_e2p(
        self, loc_exp: Any, base_knl: Any, pts_c_unit: np.ndarray, b_ext: float, rscale: float
    ) -> np.ndarray:
        """Probe Sumpy's ``LinearPDEConformingVolumeTaylorLocalExpansion`` basis."""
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
        probe_dt = np.complex128 if base_knl.is_complex_valued else np.float64
        return self._probe_sumpy_e2p_basis(
            SumpyPyOpenCLArrayContext(self.wrangler.queue),
            loc_exp,
            base_knl,
            pts_c_unit,
            b_ext,
            rscale,
            dim=int(self.wrangler.dim),
            probe_dtype=probe_dt,
            out_dtype=np.dtype(probe_dt),
        )

    def _probe_fmmlib_formmp(
        self, pts_c_unit: np.ndarray, w_c_unit: np.ndarray, V_src: np.ndarray,
        b_ext: float, rscale: float, nterms: int,
    ) -> np.ndarray:
        """Probe FMMLib ``formmp`` on the *V_src* modal columns at extent *b_ext*."""
        w = self.wrangler
        formmp = w.tree_indep.get_routine("%ddformmp")
        n_mp = int(np.prod(w.expansion_shape(int(nterms))))
        n_src = V_src.shape[1]
        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(int(w.dim), dtype=np.float64)
        charges = np.ascontiguousarray((b_ext ** int(w.dim)) * w_c_unit[:, None] * V_src, dtype=np.complex128)
        mat = np.empty((n_mp, n_src), dtype=np.complex128)
        for col in range(n_src):
            ier, mpole = formmp(
                rscale=float(rscale), source=pts_scaled, center=center,
                charge=np.ascontiguousarray(charges[:, col], dtype=np.complex128),
                nterms=int(nterms), **w.kernel_kwargs,
            )
            if np.any(np.asarray(ier) != 0):
                raise RuntimeError(f"FMMLib formmp probe failed with ier={ier!r}")
            mat[:, col] = np.asarray(mpole, dtype=np.complex128).T.ravel()
        return mat

    def _probe_fmmlib_taeval(
        self, pts_c_unit: np.ndarray, b_ext: float, rscale: float, nterms: int
    ) -> list[np.ndarray]:
        """Probe FMMLib ``taeval`` across all local-expansion basis entries for all outputs."""
        w = self.wrangler
        taeval = w.tree_indep.get_expn_eval_routine("ta")
        expn_shape = w.expansion_shape(int(nterms))
        n_loc = int(np.prod(expn_shape))
        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(int(w.dim), dtype=np.float64)
        mats = [np.zeros((pts_c_unit.shape[1], n_loc), dtype=np.complex128) for _ in w.outputs]
        unit = np.zeros(expn_shape, dtype=np.complex128)
        for j in range(n_loc):
            unit.flat[j] = 1.0
            pot, grad = taeval(
                rscale=float(rscale), center=center, expn=np.asfortranarray(unit.T),
                ztarg=pts_scaled, **w.kernel_kwargs,
            )
            for k_idx, axes in enumerate(w.outputs):
                mats[k_idx][:, j] = grad[axes[0]] if axes else pot
            unit.flat[j] = 0.0
        return mats

    def _verify_laplace_p2m_scaling(
        self, M_unit: np.ndarray, mp_degs: np.ndarray, pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray, V_src: np.ndarray, b_ext: float, rscale: float, nterms: int,
    ) -> np.ndarray | None:
        """Detect exact Laplace ``rscale`` exponent (+1 or -1) and verify on one test vector."""
        w, dim = self.wrangler, int(self.wrangler.dim)
        c_test = np.random.default_rng(20260401).standard_normal(V_src.shape[1])
        ier, mp_ref = w.tree_indep.get_routine("%ddformmp")(
            rscale=float(rscale),
            source=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            center=np.zeros(dim, dtype=np.float64),
            charge=np.ascontiguousarray((b_ext**dim) * w_c_unit * (V_src @ c_test), dtype=np.complex128),
            nterms=int(nterms),
            **w.kernel_kwargs,
        )
        if np.any(np.asarray(ier) != 0):
            return None
        ref_vec = np.asarray(mp_ref, dtype=np.complex128).T.ravel()
        ref_norm = max(float(np.linalg.norm(ref_vec)), 1e-30)
        base_vec = M_unit @ c_test
        for rs_sign in (-1.0, 1.0):
            out_sc = ((b_ext**dim) * ((b_ext * (rscale**rs_sign)) ** mp_degs)).astype(np.complex128)
            if float(np.linalg.norm(out_sc * base_vec - ref_vec)) / ref_norm < 1e-11:
                return out_sc
        return None

    def _verify_laplace_l2p_scaling(
        self, V_unit_by_k: list[np.ndarray], loc_degs: np.ndarray, pts_c_unit: np.ndarray,
        b_ext: float, rscale: float, nterms: int, tgt_deriv_orders: list[int],
    ) -> list[np.ndarray] | None:
        """Detect exact Laplace ``taeval`` scaling across all outputs via one test expansion."""
        w = self.wrangler
        expn_shape = w.expansion_shape(int(nterms))
        rng = np.random.default_rng(20260402)
        n_loc = int(np.prod(expn_shape))
        expn_vec = (rng.standard_normal(n_loc) + 1j * rng.standard_normal(n_loc)).astype(np.complex128)
        pot, grad = w.tree_indep.get_expn_eval_routine("ta")(
            rscale=float(rscale),
            center=np.zeros(int(w.dim), dtype=np.float64),
            expn=np.asfortranarray(expn_vec.reshape(expn_shape).T),
            ztarg=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            **w.kernel_kwargs,
        )
        ref_list = [np.asarray(grad[axes[0]] if axes else pot, dtype=np.complex128) for axes in w.outputs]
        for rs_sign in (-1.0, 1.0):
            scales: list[np.ndarray] = []
            for V_u, ref_v, t_ord in zip(V_unit_by_k, ref_list, tgt_deriv_orders, strict=True):
                sc = ((b_ext ** (-t_ord)) * ((b_ext * (rscale**rs_sign)) ** loc_degs)).astype(np.complex128)
                if float(np.linalg.norm(V_u @ (sc * expn_vec) - ref_v)) / max(float(np.linalg.norm(ref_v)), 1e-30) >= 1e-11:
                    break
                scales.append(sc)
            else:
                return scales
        return None

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        w, queue, host_tree, host_trav = self.wrangler, self.wrangler.queue, self.wrangler.tree, self.wrangler.traversal
        trav_tboxes_host, trav_nstarts_host, trav_nlists_host, nlists_dev = (
            _resolve_list1_traversal_arrays(
                host_trav, host_tree, queue, self.config.traversal_mode
            )
        )

        def _probe_basis(
            loc_H: Any, base_knl: Any, pts_c_unit: np.ndarray, _deg_H: int, _n_tgt_H: int, b_l: float | None, lv: int | None
        ) -> np.ndarray:
            ext = 1.0 if (lv is None or b_l is None) else b_l
            return self._probe_sumpy_e2p(loc_H, base_knl, pts_c_unit, ext, ext)

        self._expn_dtype = np.dtype(w.tree_indep.dtype)
        self._is_real_pde = w.tree_indep.eqn_letter == "l"
        common = self._setup_common(
            device_tree=w.device_tree,
            root_extent=float(host_tree.root_extent),
            nsources=int(host_tree.nsources),
            dim=int(w.dim),
            dtype=np.dtype(np.float64) if self._is_real_pde else self._expn_dtype,
            inv_scale_factor=1.0 / float(w.get_scale_factor()),
            raw_counts=np.asarray(host_tree.box_target_counts_nonchild, dtype=np.int32),
            box_centers_host=np.asarray(host_tree.box_centers, dtype=np.float64),
            box_levels_host=np.asarray(host_tree.box_levels, dtype=np.int32),
            box_starts_tgt_host=np.asarray(host_tree.box_target_starts, dtype=np.int64),
            box_starts_src_host=np.asarray(host_tree.box_source_starts, dtype=np.int64),
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=_probe_basis,
            engine_name="FMMLibPDEConformingEngine",
        )
        self._pts_c_unit, self._w_c_unit, self._V_src = common["pts_c_unit"], common["w_c_unit"], common["V_src"]
        self._V_H_base_unit, self._P_H_base_unit = common["V_H_base_unit"], common["P_H_base_unit"]
        self._V_H_base_by_lev, self._P_H_base_by_lev = common["V_H_base_by_lev"], common["P_H_base_by_lev"]
        self._p2m_by_lev: dict[
            int, tuple[_ParitySparseMatrixDev, pyopencl.array.Array | None]
        ] = {}
        self._p2m_level_cache: dict[
            int, tuple[pyopencl.array.Array, np.ndarray]
        ] = {}
        self._l2p_box_cache: dict[
            int,
            tuple[
                pyopencl.array.Array, np.ndarray, pyopencl.array.Array | None
            ],
        ] = {}
        self._setup_done = True

    def _ensure_p2m_setup(self) -> None:
        """Lazily probe FMMLib ``formmp`` matrices on first P2M call."""
        self._ensure_setup()
        if self._p2m_setup_done:
            return
        _, cla = _require_pyopencl()
        w, queue, dtype = self.wrangler, self.wrangler.queue, self._expn_dtype
        unit_cache: dict[int, tuple[np.ndarray, _ParitySparseMatrixDev, np.ndarray]] = {}
        for lv in self._active_src_levels:
            ord_lv = int(w.level_orders[lv])
            b_l, rs_l = float(w.tree.root_extent) * (0.5**lv), float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_cache:
                    m_u = self._probe_fmmlib_formmp(self._pts_c_unit, self._w_c_unit, self._V_src, 1.0, 1.0, ord_lv)
                    unit_cache[ord_lv] = (
                        m_u,
                        _pack_parity_matrix(queue, m_u.astype(dtype)),
                        _fmmlib_expansion_degrees(self.dim, w.tree_indep.eqn_letter, ord_lv),
                    )
                m_u, pmat_u, mp_degs = unit_cache[ord_lv]
                out_sc = self._verify_laplace_p2m_scaling(
                    m_u, mp_degs, self._pts_c_unit, self._w_c_unit, self._V_src, b_l, rs_l, ord_lv
                )
                if out_sc is not None:
                    self._p2m_by_lev[lv] = (pmat_u, cla.to_device(queue, out_sc.astype(dtype)))
                    continue
            m_lv = self._probe_fmmlib_formmp(self._pts_c_unit, self._w_c_unit, self._V_src, b_l, rs_l, ord_lv)
            self._p2m_by_lev[lv] = (_pack_parity_matrix(queue, m_lv.astype(dtype)), None)
        self._p2m_setup_done = True

    def _ensure_l2p_setup(self) -> None:
        """Lazily probe FMMLib ``taeval`` matrices on first L2P call."""
        self._ensure_setup()
        if self._l2p_setup_done:
            return
        _, cla = _require_pyopencl()
        w, cfg, queue, dtype = self.wrangler, self.config, self.wrangler.queue, self._expn_dtype
        tgt_deriv_orders = [pk.tgt_deriv_order for pk in self._parsed_tgts]
        unit_probe: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
        l2p_mats_by_lev: dict[int, tuple[list[np.ndarray], list[np.ndarray] | None]] = {}
        for lv in self._active_tgt_levels:
            ord_lv = int(w.level_orders[lv])
            b_l, rs_l = float(w.tree.root_extent) * (0.5**lv), float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_probe:
                    unit_probe[ord_lv] = (
                        self._probe_fmmlib_taeval(self._pts_c_unit, 1.0, 1.0, ord_lv),
                        _fmmlib_expansion_degrees(self.dim, w.tree_indep.eqn_letter, ord_lv),
                    )
                v_u, loc_degs = unit_probe[ord_lv]
                scales = self._verify_laplace_l2p_scaling(v_u, loc_degs, self._pts_c_unit, b_l, rs_l, ord_lv, tgt_deriv_orders)
                if scales is not None:
                    l2p_mats_by_lev[lv] = (v_u, scales)
                    continue
            l2p_mats_by_lev[lv] = (self._probe_fmmlib_taeval(self._pts_c_unit, b_l, rs_l, ord_lv), None)

        unit_pmat_cache: dict[tuple[int, int], tuple[_ParitySparseMatrixDev, _ParitySparseMatrixDev | None]] = {}
        for k_idx, st in enumerate(self._target_states):
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                v_list, scales_list = l2p_mats_by_lev[lv]
                v_loc_k = v_list[k_idx]
                use_uc = scales_list is not None and self.is_homogeneous
                p_h = self._P_H_base_unit if self.is_homogeneous else self._P_H_base_by_lev[lv]
                v_h = self._V_H_base_unit if self.is_homogeneous else self._V_H_base_by_lev[lv]
                assert p_h is not None and v_h is not None

                if use_uc and (k_idx, ord_lv) in unit_pmat_cache:
                    d_pmat, tail_oct_pmat = unit_pmat_cache[(k_idx, ord_lv)]
                else:
                    d_k = _sparsify_projected_matrix(
                        (p_h @ v_loc_k).astype(dtype, copy=False),
                        v_h,
                        self._w_c_unit,
                        tol=1e-15,
                    )
                    d_pmat = _pack_parity_matrix(queue, d_k, tol=0.0)
                    tail_oct_pmat = None
                    if not cfg.truncate_l2p:
                        m_rem = v_loc_k - v_h @ d_k
                        max_v = max(float(np.max(np.abs(v_loc_k))) if v_loc_k.size else 1.0, 1.0)
                        if m_rem.size and float(np.max(np.abs(m_rem))) > 1e-14 * max_v:
                            m_rem_oct = _fold_general_to_octant_matrix(m_rem, self._oct_meta)
                            tail_oct_pmat = _pack_parity_matrix(
                                queue, m_rem_oct.astype(dtype), tol=0.0, n_par_blocks=self._oct_meta.n_par
                            )
                    if use_uc:
                        unit_pmat_cache[(k_idx, ord_lv)] = (d_pmat, tail_oct_pmat)

                l2p_by_lev[lv] = {
                    "n_loc": int(v_loc_k.shape[1]),
                    "in_scale_dev": cla.to_device(queue, scales_list[k_idx].astype(dtype)) if scales_list is not None else None,
                    "D_pmat": d_pmat,
                    "tail_oct_pmat": tail_oct_pmat,
                }
            st.l2p_by_lev = l2p_by_lev
        self._l2p_setup_done = True

    def _to_device_1d(self, ary: Any) -> pyopencl.array.Array:
        _, cla = _require_pyopencl()
        queue = self.wrangler.queue
        if _is_cl_array(ary):
            dev = ary.with_queue(queue)
            return dev if dev.dtype == self.dtype else dev.astype(self.dtype, queue=queue)
        return cla.to_device(queue, np.ascontiguousarray(ary, dtype=self.dtype))

    def _split_input_to_device_1d(
        self, ary: Any
    ) -> tuple[pyopencl.array.Array, pyopencl.array.Array | None]:
        """Convert *ary* into ``(re_dev, im_dev)`` matching ``self.dtype``."""
        _, cla = _require_pyopencl()
        queue = self.wrangler.queue
        if not self._is_real_pde:
            return self._to_device_1d(ary), None
        is_dev = _is_cl_array(ary)
        if is_dev and not np.issubdtype(ary.dtype, np.complexfloating):
            return self._to_device_1d(ary), None
        ary_np = ary.get(queue=queue) if is_dev else np.asarray(ary)
        if not np.iscomplexobj(ary_np):
            return cla.to_device(queue, np.ascontiguousarray(ary_np, dtype=self.dtype)), None
        re_dev = cla.to_device(queue, np.ascontiguousarray(ary_np.real, dtype=self.dtype))
        im_dev = (
            cla.to_device(queue, np.ascontiguousarray(ary_np.imag, dtype=self.dtype))
            if bool(np.any(ary_np.imag != 0))
            else None
        )
        return re_dev, im_dev

    def _clear_cached_src(self) -> None:
        self._cached_src_raw = self._cached_src_act = None
        self._cached_src_raw_im = self._cached_src_act_im = None
        self._cached_p2m_f_host = None

    def form_multipoles(
        self, level_start_source_box_nrs: Any, source_boxes: Any, src_weights: Any
    ) -> tuple[np.ndarray, SumpyTimingFuture]:
        """Form FMMLib multipole expansions via Chebyshev modal P2M."""
        cl, cla = _require_pyopencl()
        self._ensure_p2m_setup()
        w, queue, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0 = cl.enqueue_marker(queue)
        mpoles = w.multipole_expansion_zeros()
        if self.plan.n_active_boxes == 0:
            return mpoles, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        (src_w0_raw,) = src_weights
        src_w0_re, src_w0_im = self._split_input_to_device_1d(src_w0_raw)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(src_w0_re, is_weighted=True)
        src_raw_im_dev = src_act_im_dev = None
        if src_w0_im is not None:
            src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes(src_w0_im, is_weighted=True)
            evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        self._clear_cached_src()
        if self.config.reuse_encoded_src and getattr(w, "_pde_driver_pass_active", False):
            for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev):
                if arr is not None:
                    arr.add_event(evt)
            self._cached_src_raw, self._cached_src_act = src_raw_dev, src_act_dev
            self._cached_src_raw_im, self._cached_src_act_im = src_raw_im_dev, src_act_im_dev
            if self.config.verify_reuse_encoded_src:
                w0_h = (
                    src_w0_raw.get(queue=queue)
                    if _is_cl_array(src_w0_raw)
                    else np.asarray(src_w0_raw)
                )
                self._cached_p2m_f_host = (w0_h * self._inv_w_tree_host).astype(self._expn_dtype, copy=False)

        if self.dtype != self._expn_dtype:
            evt.wait()
            src_act_h = src_act_dev.get(queue=queue)
            src_act_c = (
                (src_act_h + 1j * src_act_im_dev.get(queue=queue)).astype(self._expn_dtype, copy=False)
                if src_act_im_dev is not None
                else np.ascontiguousarray(src_act_h, dtype=self._expn_dtype)
            )
            src_act_p2m_dev = cla.to_device(queue, src_act_c)
        else:
            src_act_p2m_dev = src_act_dev

        level_starts, src_boxes_host = np.asarray(level_start_source_box_nrs), np.asarray(source_boxes)
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
            if lev not in self._p2m_level_cache:
                lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                valid = act_ids >= 0
                self._p2m_level_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(act_ids[valid])),
                    (lev_boxes[valid] - int(src_lev_start_ibox)).astype(np.int32),
                )
            act_ids_dev, dst_ids_host = self._p2m_level_cache[lev]
            n_lv = int(dst_ids_host.size)
            if n_lv == 0:
                continue
            pmat, out_sc_dev = self._p2m_by_lev[lev]
            mp_lev_dev = cla.empty(queue, (n_lv, pmat.n_out), dtype=self._expn_dtype, allocator=alloc)
            evt = self._run_parity_matvec(
                src_act_p2m_dev, pmat, mp_lev_dev, n_boxes=n_lv,
                src_idx_dev=act_ids_dev, dst_idx_dev=self._get_box_range(n_lv),
                out_scale_dev=out_sc_dev, accumulate=False, wait_for=[evt],
            )
            mp_lev_dev.add_event(evt)
            mp_view[dst_ids_host] = mp_lev_dev.get(queue=queue).reshape(n_lv, *w.expansion_shape(int(w.level_orders[lev])))
            del mp_lev_dev

        if src_act_p2m_dev is not src_act_dev:
            del src_act_p2m_dev
        return mpoles, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt])))

    def eval_direct(self, mode_coefs: Any, *, defer_decode: bool = False) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w, queue, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0 = cl.enqueue_marker(queue)

        if self.plan.n_tboxes == 0:
            self._pending_h_accum = self._pending_h_accum_im = None
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
        )
        if can_reuse and self.config.verify_reuse_encoded_src and not getattr(w, "_pde_canonical_src_weights", False):
            if self._cached_p2m_f_host is None:
                can_reuse = False
            else:
                mc_h = (
                    mode_coefs.get(queue=queue).astype(self._expn_dtype, copy=False)
                    if _is_cl_array(mode_coefs)
                    else np.asarray(mode_coefs, dtype=self._expn_dtype)
                )
                active_mask = self._inv_w_tree_host != 0
                can_reuse = mc_h.shape == self._cached_p2m_f_host.shape and bool(
                    np.allclose(mc_h[active_mask], self._cached_p2m_f_host[active_mask], rtol=1e-12, atol=1e-13)
                )

        c_raw, c_act, c_raw_im, c_act_im = (
            self._cached_src_raw, self._cached_src_act, self._cached_src_raw_im, self._cached_src_act_im
        )
        self._clear_cached_src()
        if can_reuse:
            assert c_raw is not None and c_act is not None
            src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev = c_raw, c_act, c_raw_im, c_act_im
            wait_evts = [
                e for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev)
                if arr is not None for e in getattr(arr, "events", ())
            ]
            evt = cl.enqueue_marker(queue, wait_for=wait_evts)
        else:
            f_re_dev, f_im_dev = self._split_input_to_device_1d(mode_coefs)
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(f_re_dev, is_weighted=False)
            src_raw_im_dev = src_act_im_dev = None
            if f_im_dev is not None:
                src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes(f_im_dev, is_weighted=False)
                evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        pending_list: list[pyopencl.array.Array] = []
        pending_im_list: list[pyopencl.array.Array | None] = []

        for st in self._target_states:
            pot_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
            u_H, evt = self._eval_direct_target(st, src_raw_dev, src_act_dev, pot_dev, defer_decode=defer_decode, evt=evt)
            if u_H is not None:
                pending_list.append(u_H)
            pot_dev.add_event(evt)
            pot_re_h = pot_dev.get(queue=queue)
            del pot_dev

            if src_raw_im_dev is not None and src_act_im_dev is not None:
                pot_im_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
                u_H_im, evt = self._eval_direct_target(st, src_raw_im_dev, src_act_im_dev, pot_im_dev, defer_decode=defer_decode, evt=evt)
                if defer_decode:
                    pending_im_list.append(u_H_im)
                pot_im_dev.add_event(evt)
                host_pots.append((pot_re_h + 1j * pot_im_dev.get(queue=queue)).astype(self._expn_dtype))
                del pot_im_dev
            else:
                if defer_decode:
                    pending_im_list.append(None)
                host_pots.append(pot_re_h.astype(self._expn_dtype, copy=False))

        for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev):
            if arr is not None:
                del arr

        self._pending_h_accum = pending_list if defer_decode else None
        self._pending_h_accum_im = pending_im_list if defer_decode else None
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt])))

    def eval_direct_batch(
        self,
        mode_coefs_batch: Any,
        *,
        defer_decode: bool = False,
        rhs_axis: int = 0,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 across ``K`` simultaneous RHSs for FMMLib wrangler."""
        cl, cla = _require_pyopencl()
        self._ensure_setup()
        w, queue, alloc = self.wrangler, self.wrangler.queue, self._mem_pool
        t0 = cl.enqueue_marker(queue)

        f_kn_dev, _, is_trailing = self._normalize_batch_rhs_input(
            mode_coefs_batch, rhs_axis=rhs_axis
        )
        n_rhs = int(f_kn_dev.shape[0])
        ntargets = int(w.tree.ntargets)
        if self.plan.n_tboxes == 0 or n_rhs == 0:
            shape = (ntargets, n_rhs) if is_trailing else (n_rhs, ntargets)
            zeros = [np.zeros(shape, dtype=self._expn_dtype) for _ in self._target_states]
            res = zeros[0] if len(zeros) == 1 else obj_array_1d(zeros)
            return res, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        f_h = f_kn_dev.get(queue=queue)
        if self._is_real_pde and np.iscomplexobj(f_h):
            f_re_dev = cla.to_device(queue, np.ascontiguousarray(f_h.real, dtype=self.dtype))
            f_im_dev: pyopencl.array.Array | None = cla.to_device(
                queue, np.ascontiguousarray(f_h.imag, dtype=self.dtype)
            )
        else:
            f_re_dev = cla.to_device(queue, np.ascontiguousarray(f_h, dtype=self.dtype))
            f_im_dev = None

        src_raw_dev, src_act_dev, evt = self._encode_src_modes_batch(
            f_re_dev, is_weighted=False
        )
        src_raw_im_dev = src_act_im_dev = None
        if f_im_dev is not None:
            src_raw_im_dev, src_act_im_dev, evt_im = self._encode_src_modes_batch(
                f_im_dev, is_weighted=False
            )
            evt = cl.enqueue_marker(queue, wait_for=[evt, evt_im])

        host_pots: list[np.ndarray] = []
        for st in self._target_states:
            pot_dev = cla.zeros(queue, (n_rhs, ntargets), dtype=self.dtype, allocator=alloc)
            _, evt = self._eval_direct_target_batch(
                st, src_raw_dev, src_act_dev, pot_dev, defer_decode=defer_decode, evt=evt
            )
            pot_dev.add_event(evt)
            pot_re_h = pot_dev.get(queue=queue)
            del pot_dev

            if src_raw_im_dev is not None and src_act_im_dev is not None:
                pot_im_dev = cla.zeros(
                    queue, (n_rhs, ntargets), dtype=self.dtype, allocator=alloc
                )
                _, evt = self._eval_direct_target_batch(
                    st,
                    src_raw_im_dev,
                    src_act_im_dev,
                    pot_im_dev,
                    defer_decode=defer_decode,
                    evt=evt,
                )
                pot_im_dev.add_event(evt)
                pot_kn_h = (pot_re_h + 1j * pot_im_dev.get(queue=queue)).astype(
                    self._expn_dtype
                )
                del pot_im_dev
            else:
                pot_kn_h = pot_re_h.astype(self._expn_dtype, copy=False)
            host_pots.append(
                np.ascontiguousarray(pot_kn_h.T) if is_trailing else pot_kn_h
            )

        for arr in (src_raw_dev, src_act_dev, src_raw_im_dev, src_act_im_dev):
            if arr is not None:
                del arr

        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )

    def eval_locals(
        self, level_start_target_box_nrs: Any, target_boxes: Any, local_exps: Any
    ) -> tuple[Any, SumpyTimingFuture]:
        """Project FMMLib local expansions into :math:`\\mathcal{H}_p` and decode once."""
        cl, cla = _require_pyopencl()
        self._ensure_l2p_setup()
        w, queue, alloc, plan, tf = self.wrangler, self.wrangler.queue, self._mem_pool, self.plan, self.config.transform
        t0 = cl.enqueue_marker(queue)

        pending_in, pending_im_in = self._pending_h_accum, self._pending_h_accum_im
        self._pending_h_accum = self._pending_h_accum_im = None
        if plan.n_tboxes == 0:
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue)))

        level_starts, tboxes_host = np.asarray(level_start_target_box_nrs), np.asarray(target_boxes)
        lev_uploads = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[start:stop], int(tgt_lev_start_ibox), loc_ids_on_device=False
                )
            tgt_pos_dev, loc_ids_host, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            n_lv = int(loc_ids_host.size)
            if n_lv > 0:
                loc_flat = np.ascontiguousarray(loc_view[loc_ids_host].reshape(n_lv, -1), dtype=self._expn_dtype)
                lev_uploads.append((lev, cla.to_device(queue, loc_flat), tgt_pos_dev, tgt_gidx_lv_dev))

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        last_evt = t0

        for k_idx, st in enumerate(self._target_states):
            u_H = (
                pending_in[k_idx]
                if (not self._is_real_pde and pending_in is not None)
                else cla.zeros(queue, (plan.n_tboxes, self.n_tgt_H), dtype=self._expn_dtype, allocator=alloc)
            )
            u_H_evts = list(getattr(u_H, "events", ()))
            evt = (
                u_H_evts[0]
                if len(u_H_evts) == 1
                else cl.enqueue_marker(queue, wait_for=u_H_evts)
            )
            extra_tail_by_lev = {}
            keep_alive: list[pyopencl.array.Array] = []

            for lev, loc_lv_dev, tgt_pos_dev, tgt_gidx_lv_dev in lev_uploads:
                info = st.l2p_by_lev[lev]
                n_lv, n_loc, in_sc_dev = int(tgt_pos_dev.size), int(info["n_loc"]), info["in_scale_dev"]
                if in_sc_dev is not None:
                    loc_in = cla.empty(queue, (n_lv, n_loc), dtype=self._expn_dtype, allocator=alloc)
                    evt = run_gather_scale_slice(
                        queue, loc_lv_dev, self._get_box_range(n_lv), in_sc_dev, loc_in,
                        slice_offset=0, n_slice=n_loc, transform=tf,
                        wait_for=[evt, *getattr(loc_lv_dev, "events", ())],
                    )
                else:
                    loc_in = loc_lv_dev
                evt = self._run_parity_matvec(
                    loc_in, info["D_pmat"], u_H, n_boxes=n_lv,
                    src_idx_dev=self._get_box_range(n_lv), dst_idx_dev=tgt_pos_dev,
                    accumulate=True, wait_for=[evt],
                )
                if info["tail_oct_pmat"] is not None:
                    extra_tail_by_lev[lev] = (loc_in, info["tail_oct_pmat"], tgt_pos_dev, tgt_gidx_lv_dev)
                    keep_alive.append(loc_in)
                elif loc_in is not loc_lv_dev:
                    del loc_in

            if not self._is_real_pde:
                pot_dev = cla.zeros(queue, (ntargets,), dtype=self._expn_dtype, allocator=alloc)
                evt = self._decode_u_H_to_pot(
                    u_H, pot_dev, accumulate=False, extra_tail_by_lev=extra_tail_by_lev or None, wait_for=[evt]
                )
                del u_H
                extra_tail_by_lev.clear()
                keep_alive.clear()
                pot_dev.add_event(evt)
                host_pots.append(pot_dev.get(queue=queue))
                del pot_dev
                last_evt = evt
                continue

            # Real PDE (Laplace): combine real/imag parts and decode through real V_H_oct
            u_H.add_event(evt)
            u_H_loc_h = u_H.get(queue=queue)
            del u_H
            u_H_re_h = np.ascontiguousarray(u_H_loc_h.real, dtype=self.dtype)
            u_H_im_h = np.ascontiguousarray(u_H_loc_h.imag, dtype=self.dtype)
            if pending_in is not None:
                u_H_re_h = u_H_re_h + pending_in[k_idx].get(queue=queue)
            p_im_present = pending_im_in is not None and pending_im_in[k_idx] is not None
            if p_im_present:
                assert pending_im_in is not None and pending_im_in[k_idx] is not None
                u_H_im_h = u_H_im_h + pending_im_in[k_idx].get(queue=queue)  # type: ignore[union-attr]

            def _decode_real_part(u_part_h: np.ndarray, wait_ev: cl.Event) -> tuple[np.ndarray, cl.Event]:
                u_dev = cla.to_device(queue, u_part_h)
                p_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
                ev = self._decode_u_H_to_pot(u_dev, p_dev, accumulate=False, extra_tail_by_lev=None, wait_for=[wait_ev])
                del u_dev
                p_dev.add_event(ev)
                out_h = p_dev.get(queue=queue)
                del p_dev
                return out_h, ev

            pot_re_h, evt = _decode_real_part(u_H_re_h, evt)
            re_scale = max(float(np.max(np.abs(u_H_re_h))) if u_H_re_h.size else 0.0, 1.0)
            im_max = float(np.max(np.abs(u_H_im_h))) if u_H_im_h.size else 0.0
            if p_im_present or im_max > 1e-14 * re_scale:
                pot_im_h, evt = _decode_real_part(u_H_im_h, evt)
                pot_total_h = (pot_re_h + 1j * pot_im_h).astype(self._expn_dtype)
            else:
                pot_total_h = pot_re_h.astype(self._expn_dtype)

            if extra_tail_by_lev:
                if self._oct_meta_expn is None:
                    self._oct_meta_expn = _build_octant_butterfly_meta(queue, self.dim, self.q, self._expn_dtype)
                pot_tail_dev = cla.zeros(queue, (ntargets,), dtype=self._expn_dtype, allocator=alloc)
                evt = self._decode_extra_tail(
                    extra_tail_by_lev, pot_tail_dev, self._oct_meta_expn, dtype=self._expn_dtype, wait_for=[evt]
                )
                pot_tail_dev.add_event(evt)
                pot_total_h = pot_total_h + pot_tail_dev.get(queue=queue)
                del pot_tail_dev

            extra_tail_by_lev.clear()
            keep_alive.clear()
            host_pots.append(pot_total_h)
            last_evt = evt

        lev_uploads.clear()
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[last_evt])))
