# SPDX-License-Identifier: MIT
"""PDE-conforming and modal-compressed leaf acceleration for FMMLib wranglers.

Accelerates the leaf stages (P2M, List 1, and L2P) of
:class:`~volumential.wranglers.fmmlib_backend.FPNDFMMLibExpansionWrangler` for
2D and 3D Laplace and Helmholtz volume potentials — including scalar potentials
and ``AxisTargetDerivative`` (``ifgrad=True``) outputs — by bridging FMMLib's
spherical/cylindrical expansions with Sumpy's
``LinearPDEConformingVolumeTaylor`` space :math:`\\mathcal{H}_p`:

1. **Separable Chebyshev source encoding** (:math:`O(q^{d+1})`) on the OpenCL
   device via portable transformed Loopy kernels, computed once in P2M and
   reused across all target kernels in List 1.
2. **Oblique muted-bubble elimination** (optional, default on): strips exact
   double-vanishing interior bubbles :math:`(-\\Delta + \\sigma)(\\Phi^2 w)`.
3. **Modal P2M**: probes FMMLib's ``formmp`` routine on the Chebyshev basis
   modes (once per order for Laplace with verified exact level/``rscale``
   scaling, or once per active source level for Helmholtz) and applies a
   sparse parity-blocked Loopy matvec directly into FMMLib's multipole arrays.
4. **Compressed List 1 + online local particular solution** :math:`u_p`:
   reuses the portable Loopy compressed List 1 CSR kernel accumulating into
   :math:`\\mathcal{H}_p` (``u_H``, in FMMLib's native scaling units) plus the
   octant-folded online particular solution :math:`u_p`.
5. **Modal L2P + fused octant-folded decode**: probes FMMLib's ``taeval``
   routine to project local expansions into ``u_H`` via
   :math:`D_k = P_{\\mathcal{H}} V_{\\mathrm{loc}, k}` (plus exact Walsh-
   Hadamard octant-folded residual tail when ``truncate_l2p=False``), then
   decodes the combined List 1 + L2P accumulator in a single Loopy butterfly
   scatter back to the :math:`q^d` leaf nodes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander

import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.array_context import PyOpenCLArrayContext as SumpyPyOpenCLArrayContext

from volumential._runtime import (
    SumpyTimingFuture,
    gather_leaf_particles,
    resolve_transform_kind,
    tensor_contract_nd,
)
from volumential.wranglers.box_layout import _compute_box_local_ids
from volumential.wranglers.kernel_symmetry import (
    CASE_ENCODING_BIAS_DEFAULT,
    _extract_symmetry_source_direction,
    check_single_table_source_levels,
    get_kernel_scaling_policy,
    scaling_power_and_log_flag,
)
from volumential.wranglers.list1_dispatch import _list1_eval_dtype
from volumential.wranglers.list1_gemm import (
    List1CanonicalCSRPlan,
    build_list1_loopy_plan,
)
from volumential.wranglers.pde_conforming import (
    PDEConformingBoxcodeEngine,
    PDEConformingConfig,
    _build_1d_gl_to_cheb,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _fold_modal_to_octant_matrix,
    _get_exec,
    _make_batched_matvec_kernel,
    _make_compressed_list1_csr_kernel,
    _make_extract_modes_kernel,
    _make_gather_scale_slice_kernel,
    _make_octant_butterfly_scatter_kernel,
    _make_parity_batched_matvec_kernel,
    _mode_parity,
    _OctantButterflyMeta,
    _pack_parity_matrix,
    _ParitySparseMatrixDev,
    _parse_pde_kernel,
    _ParsedPDEKernel,
    _strip_muted_bubbles_basis,
    select_chebyshev_mode_indices,
)
from volumential.wranglers.table_data import _table_data_fingerprint

logger = logging.getLogger(__name__)


def _fold_general_to_octant_matrix(
    mat_full: np.ndarray,
    oct_meta: _OctantButterflyMeta,
    *,
    verify_tol: float = 1e-11,
) -> np.ndarray:
    """Fold an arbitrary ``(n_q, n_in)`` nodal matrix into positive-octant
    parity sectors ``(n_par * n_oct, n_in)`` via the exact :math:`2^d`
    Walsh--Hadamard reflection transform.

    Unlike ``_fold_modal_to_octant_matrix``, this helper makes no
    assumption that each input column belongs to a single Cartesian parity
    sector, so it handles complex spherical/cylindrical FMMLib expansions
    (such as :math:`(x + iy)^n` or :math:`r^n Y_n^m`) identically.
    """
    n_q, n_in = mat_full.shape
    n_par, n_oct = oct_meta.n_par, oct_meta.n_oct
    if n_q != oct_meta.n_q:
        raise ValueError("Matrix row count does not match octant metadata")

    work_dtype = np.complex128 if np.iscomplexobj(mat_full) else np.float64
    m_oct = np.zeros((n_par * n_oct, n_in), dtype=work_dtype)
    node_oct = oct_meta.node_oct_idx_host
    par_signs = oct_meta.node_par_signs_host
    dim = int(round(math.log2(n_par)))

    for oi in range(n_oct):
        orbit_nodes = np.flatnonzero(node_oct == oi)
        orbit_size = int(orbit_nodes.size)
        if orbit_size == 0:
            continue
        active_mask = 0
        for ax in range(dim):
            if np.any(par_signs[orbit_nodes, 1 << ax] < 0):
                active_mask |= 1 << ax
        inv_size = 1.0 / float(orbit_size)
        for p in range(n_par):
            if (p & ~active_mask) != 0:
                continue
            m_oct[p * n_oct + oi, :] = inv_size * (
                par_signs[orbit_nodes, p] @ mat_full[orbit_nodes, :]
            )

    recon = np.zeros_like(mat_full, dtype=work_dtype)
    for p in range(n_par):
        recon += par_signs[:, p : p + 1] * m_oct[p * n_oct + node_oct, :]
    scale = max(float(np.max(np.abs(mat_full))) if mat_full.size else 1.0, 1.0)
    err = float(np.max(np.abs(recon - mat_full))) / scale if mat_full.size else 0.0
    if err > verify_tol:
        raise RuntimeError(
            f"General octant parity decomposition failed verification (rel err={err:.2e})"
        )
    return m_oct


def _fmmlib_expansion_degrees(dim: int, eqn_letter: str, nterms: int) -> np.ndarray:
    """Return per-flattened-coefficient harmonic degree array for Laplace FMMLib."""
    if dim == 2 and eqn_letter == "l":
        return np.arange(nterms + 1, dtype=np.int32)
    if dim == 3 and eqn_letter == "l":
        # Boxtree stores 3D expansions transposed as (2*nterms+1, nterms+1)
        # where axis 1 is harmonic degree n in [0, nterms].
        return np.broadcast_to(
            np.arange(nterms + 1, dtype=np.int32)[None, :],
            (2 * nterms + 1, nterms + 1),
        ).ravel()
    raise ValueError(f"Degree scaling only defined for Laplace, got ({dim}, {eqn_letter!r})")


@dataclass
class _FMMLibTargetState:
    """Precomputed compressed List 1, local u_p, and L2P operators for one target kernel."""

    parsed: _ParsedPDEKernel
    plan: List1CanonicalCSRPlan
    n_comp_cases: int
    T_cases_T_dev: cla.Array
    pair_cid_dev: cla.Array
    pair_scale_dev: cla.Array
    disp_w_src_dev: cla.Array | None
    disp_source_factor_dev: cla.Array | None
    S_up_oct_unit: _ParitySparseMatrixDev | None
    tbox_up_scale_dev: cla.Array | None
    S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev]
    l2p_by_lev: dict[int, dict[str, Any]]


class FMMLibPDEConformingEngine:
    """Self-contained leaf-stage accelerator attached to an
    :class:`~volumential.wranglers.fmmlib_backend.FPNDFMMLibExpansionWrangler`.

    Supports 2D and 3D Laplace and Helmholtz volume potentials, including
    scalar potentials and ``AxisTargetDerivative`` (``ifgrad=True``) targets,
    while keeping all expansion arrays in FMMLib's native host NumPy format.
    """

    def __init__(self, wrangler: Any, config: PDEConformingConfig) -> None:
        self.wrangler = wrangler
        self.config = config
        self._mem_pool = cl_tools.MemoryPool(
            cl_tools.ImmediateAllocator(wrangler.queue)
        )
        self._setup_done = False
        self._p2m_setup_done = False
        self._l2p_setup_done = False
        self._pending_h_accum: list[cla.Array] | None = None
        self._cached_src_raw: cla.Array | None = None
        self._cached_src_act: cla.Array | None = None
        self._cached_p2m_f_host: np.ndarray | None = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for an FMMLib *wrangler*."""
        tree = wrangler.device_tree
        host_tree = wrangler.tree
        dim = int(wrangler.dim)
        if dim not in (2, 3):
            return False, f"dim={dim} not in (2, 3)"
        q = int(wrangler.quad_order)
        if q < 2:
            return False, f"quad_order={q} < 2"
        if int(getattr(wrangler, "potential_kind", 1)) != 1:
            return False, f"potential_kind={wrangler.potential_kind} != 1"
        if getattr(wrangler, "use_dipoles", False):
            return False, "dipole sources (DirectionalSourceDerivative) are not supported"
        if wrangler.source_extra_kwargs:
            return False, "extra source kwargs present"
        if not getattr(tree, "sources_are_targets", False):
            return False, "tree.sources_are_targets is False"
        if wrangler.tree_indep.eqn_letter not in ("l", "h"):
            return False, f"unsupported eqn_letter={wrangler.tree_indep.eqn_letter!r}"

        target_kernels = wrangler.tree_indep.target_kernels
        if not target_kernels:
            return False, "empty target_kernels"

        kkw = wrangler.kernel_extra_kwargs or {}
        parsed_tgts: list[_ParsedPDEKernel] = []
        for knl in target_kernels:
            pk = _parse_pde_kernel(knl, kkw)
            if pk is None or pk.dim != dim:
                return False, f"unsupported target kernel {knl!r}"
            if pk.src_deriv_order != 0:
                return False, f"source derivatives not supported in FMMLib PDE-conforming ({knl!r})"
            if pk.tgt_deriv_order > 1:
                return False, f"higher-order target derivatives not supported ({knl!r})"
            parsed_tgts.append(pk)

        ref0 = parsed_tgts[0]
        allowed_kkeys = set(ref0.param_names)
        if set(kkw.keys()) - allowed_kkeys:
            return (
                False,
                f"unsupported extra kernel kwargs {sorted(set(kkw.keys()) - allowed_kkeys)}",
            )
        for pk in parsed_tgts[1:]:
            if pk.base_kernel != ref0.base_kernel or pk.sigma != ref0.sigma:
                return False, "mixed base kernels across target_kernels"

        # Verify all non-empty leaf boxes have full q^d nodes
        n_q = q**dim
        counts = np.asarray(host_tree.box_target_counts_nonchild)
        if np.any((counts != 0) & (counts != n_q)):
            return False, "partially populated boxes detected"

        # Guard Neumann particular-solver convergence radius for Helmholtz
        if ref0.sigma != 0.0:
            box_levels = np.asarray(host_tree.box_levels)
            active_mask = counts == n_q
            if np.any(active_mask):
                min_lev = int(np.min(box_levels[: len(counts)][active_mask]))
                b_max = float(host_tree.root_extent) * (0.5**min_lev)
                if abs(ref0.sigma) * (b_max * b_max) > 25.0:
                    return (
                        False,
                        f"|sigma|*b_max^2={abs(ref0.sigma) * b_max**2:.2f} exceeds "
                        "particular-solver convergence radius",
                    )

        # Verify near-field tables carry data and supported List 1 scaling policy
        for pk, out_knl in zip(parsed_tgts, target_kernels, strict=True):
            tables = wrangler.near_field_table[repr(out_knl)]
            if not tables:
                return False, f"missing near-field tables for {out_knl!r}"
            for tbl in tables:
                if not hasattr(tbl, "data") or not hasattr(tbl, "source_box_extent"):
                    return (
                        False,
                        f"near-field table for {out_knl!r} lacks required data attributes",
                    )
            tbl0 = tables[0]
            eval_dtype = _list1_eval_dtype(wrangler.dtype, out_knl)
            symmetry_source_direction = _extract_symmetry_source_direction(
                out_knl, wrangler.source_extra_kwargs, wrangler.queue
            )
            for tbl in tables:
                tbl.symmetry_source_direction = symmetry_source_direction
            cache_key = (
                repr(out_knl),
                tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
                tuple(int(np.asarray(tbl.data).size) for tbl in tables),
                tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
                np.dtype(eval_dtype).str,
                None
                if symmetry_source_direction is None
                else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
            )
            payload = wrangler._get_cached_nearfield_payload(
                cache_key, wrangler.queue, tbl0, tables, eval_dtype
            )
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(
                out_knl, n_tbl, wrangler.list1_extra_kwargs, box_name="sbox"
            )
            scaling_info = scaling_power_and_log_flag(
                out_knl, n_tbl, wrangler.list1_extra_kwargs
            )
            if scaling_info is None:
                return False, f"unsupported custom List 1 scaling policy for {out_knl!r}"
            if (
                policy.mode == "canonical_single_table"
                and scaling_info[0] != 2 - pk.total_deriv_order
            ):
                return (
                    False,
                    f"List 1 scaling power {scaling_info[0]} does not match "
                    f"expected {2 - pk.total_deriv_order} for {out_knl!r}",
                )
            if policy.mode in ("custom_single_table", "fixed_single_table"):
                tbl_ext = float(tbl0.source_box_extent)
                box_levels_chk = np.asarray(host_tree.box_levels)
                active_mask_chk = counts == n_q
                if np.any(active_mask_chk):
                    active_levs_chk = np.unique(
                        box_levels_chk[: len(counts)][active_mask_chk]
                    )
                    for lv in active_levs_chk.tolist():
                        b_lv = float(host_tree.root_extent) * (0.5 ** int(lv))
                        if abs(b_lv - tbl_ext) > 1e-12 * max(tbl_ext, 1.0):
                            return (
                                False,
                                f"List 1 {policy.mode} table extent {tbl_ext} does not "
                                f"match active leaf box extent {b_lv} on level {lv}",
                            )

        return True, "ok"

    def _probe_sumpy_e2p(
        self,
        loc_exp: Any,
        base_knl: Any,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
    ) -> np.ndarray:
        """Probe Sumpy's ``LinearPDEConformingVolumeTaylorLocalExpansion`` basis."""
        from sumpy.e2p import E2PFromSingleBox

        actx = SumpyPyOpenCLArrayContext(self.wrangler.queue)
        dim = int(self.wrangler.dim)
        n_q = pts_c_unit.shape[1]
        n_loc = len(loc_exp)
        probe_dtype = np.complex128 if base_knl.is_complex_valued else np.float64
        eye_mat = np.eye(n_loc, dtype=probe_dtype)

        l2p_knl = E2PFromSingleBox(loc_exp, [base_knl])
        pts_scaled = b_ext * pts_c_unit
        tgt_tile = np.tile(pts_scaled, (1, n_loc))
        starts = np.arange(n_loc + 1, dtype=np.int32) * n_q
        kkw = self.wrangler.kernel_extra_kwargs or {}
        pot_dev = l2p_knl(
            actx,
            centers=actx.from_numpy(np.zeros((dim, n_loc), dtype=np.float64)),
            targets=obj_array_1d(
                [actx.from_numpy(np.ascontiguousarray(tgt_tile[a])) for a in range(dim)]
            ),
            target_boxes=actx.from_numpy(np.arange(n_loc, dtype=np.int32)),
            box_target_starts=actx.from_numpy(starts),
            box_target_counts_nonchild=actx.from_numpy(np.full(n_loc, n_q, dtype=np.int32)),
            src_expansions=actx.from_numpy(eye_mat),
            rscale=float(rscale),
            src_base_ibox=0,
            **kkw,
        )
        if isinstance(pot_dev, (list, tuple)) or (
            isinstance(pot_dev, np.ndarray) and pot_dev.dtype == object
        ):
            pot_dev = pot_dev[0]
        return np.ascontiguousarray(actx.to_numpy(pot_dev).reshape(n_loc, n_q).T)

    def _probe_fmmlib_formmp(
        self,
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
    ) -> np.ndarray:
        """Probe FMMLib ``formmp`` on the *V_src* modal columns at extent *b_ext*."""
        w = self.wrangler
        dim = int(w.dim)
        formmp = w.tree_indep.get_routine("%ddformmp")
        expn_shape = w.expansion_shape(int(nterms))
        n_mp = int(np.prod(expn_shape))
        n_src = V_src.shape[1]

        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(dim, dtype=np.float64)
        charges = np.ascontiguousarray(
            (b_ext**dim) * w_c_unit[:, None] * V_src, dtype=np.complex128
        )

        mat = np.empty((n_mp, n_src), dtype=np.complex128)
        for col in range(n_src):
            ier, mpole = formmp(
                rscale=float(rscale),
                source=pts_scaled,
                center=center,
                charge=np.ascontiguousarray(charges[:, col], dtype=np.complex128),
                nterms=int(nterms),
                **w.kernel_kwargs,
            )
            if np.any(np.asarray(ier) != 0):
                raise RuntimeError(f"FMMLib formmp probe failed with ier={ier!r}")
            mat[:, col] = np.asarray(mpole, dtype=np.complex128).T.ravel()
        return mat

    def _probe_fmmlib_taeval(
        self,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
    ) -> list[np.ndarray]:
        """Probe FMMLib ``taeval`` across all local-expansion basis entries for all outputs."""
        w = self.wrangler
        dim = int(w.dim)
        taeval = w.tree_indep.get_expn_eval_routine("ta")
        expn_shape = w.expansion_shape(int(nterms))
        n_loc = int(np.prod(expn_shape))
        n_q = pts_c_unit.shape[1]

        pts_scaled = np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64)
        center = np.zeros(dim, dtype=np.float64)
        mats = [np.zeros((n_q, n_loc), dtype=np.complex128) for _ in w.outputs]
        unit = np.zeros(expn_shape, dtype=np.complex128)

        for j in range(n_loc):
            unit.flat[j] = 1.0
            pot, grad = taeval(
                rscale=float(rscale),
                center=center,
                expn=np.asfortranarray(unit.T),
                ztarg=pts_scaled,
                **w.kernel_kwargs,
            )
            for k_idx, axes in enumerate(w.outputs):
                if axes:
                    mats[k_idx][:, j] = grad[axes[0]]
                else:
                    mats[k_idx][:, j] = pot
            unit.flat[j] = 0.0
        return mats

    def _verify_laplace_p2m_scaling(
        self,
        M_unit: np.ndarray,
        mp_degs: np.ndarray,
        pts_c_unit: np.ndarray,
        w_c_unit: np.ndarray,
        V_src: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
    ) -> np.ndarray | None:
        """Detect exact Laplace ``rscale`` exponent (+1 or -1) and verify on one test vector."""
        w = self.wrangler
        dim = int(w.dim)
        formmp = w.tree_indep.get_routine("%ddformmp")
        rng = np.random.default_rng(20260401)
        c_test = rng.standard_normal(V_src.shape[1])
        q_test = np.ascontiguousarray(
            (b_ext**dim) * w_c_unit * (V_src @ c_test), dtype=np.complex128
        )
        ier, mp_ref = formmp(
            rscale=float(rscale),
            source=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            center=np.zeros(dim, dtype=np.float64),
            charge=q_test,
            nterms=int(nterms),
            **w.kernel_kwargs,
        )
        if np.any(np.asarray(ier) != 0):
            return None
        ref_vec = np.asarray(mp_ref, dtype=np.complex128).T.ravel()
        ref_norm = max(float(np.linalg.norm(ref_vec)), 1e-30)
        base_vec = M_unit @ c_test

        for rs_sign in (-1.0, 1.0):
            out_sc = (
                (b_ext**dim) * ((b_ext * (rscale**rs_sign)) ** mp_degs)
            ).astype(np.complex128)
            err = float(np.linalg.norm(out_sc * base_vec - ref_vec)) / ref_norm
            if err < 1e-11:
                return out_sc
        return None

    def _verify_laplace_l2p_scaling(
        self,
        V_unit_by_k: list[np.ndarray],
        loc_degs: np.ndarray,
        pts_c_unit: np.ndarray,
        b_ext: float,
        rscale: float,
        nterms: int,
        tgt_deriv_orders: list[int],
    ) -> list[np.ndarray] | None:
        """Detect exact Laplace ``taeval`` scaling across all outputs via one test expansion."""
        w = self.wrangler
        dim = int(w.dim)
        taeval = w.tree_indep.get_expn_eval_routine("ta")
        expn_shape = w.expansion_shape(int(nterms))
        n_loc = int(np.prod(expn_shape))
        rng = np.random.default_rng(20260402)
        expn_vec = (
            rng.standard_normal(n_loc) + 1j * rng.standard_normal(n_loc)
        ).astype(np.complex128)
        expn_arr = expn_vec.reshape(expn_shape)
        pot, grad = taeval(
            rscale=float(rscale),
            center=np.zeros(dim, dtype=np.float64),
            expn=np.asfortranarray(expn_arr.T),
            ztarg=np.asfortranarray(b_ext * pts_c_unit, dtype=np.float64),
            **w.kernel_kwargs,
        )
        ref_list = [
            np.asarray(grad[axes[0]] if axes else pot, dtype=np.complex128)
            for axes in w.outputs
        ]

        for rs_sign in (-1.0, 1.0):
            scales: list[np.ndarray] = []
            all_ok = True
            for k_idx, (V_u, ref_v, t_ord) in enumerate(
                zip(V_unit_by_k, ref_list, tgt_deriv_orders, strict=True)
            ):
                sc = (
                    (b_ext ** (-t_ord)) * ((b_ext * (rscale**rs_sign)) ** loc_degs)
                ).astype(np.complex128)
                pred = V_u @ (sc * expn_vec)
                ref_norm = max(float(np.linalg.norm(ref_v)), 1e-30)
                if float(np.linalg.norm(pred - ref_v)) / ref_norm >= 1e-11:
                    all_ok = False
                    break
                scales.append(sc)
            if all_ok:
                return scales
        return None

    def _ensure_setup(self) -> None:
        if self._setup_done:
            return

        import sumpy.expansion.local as sel

        w = self.wrangler
        cfg = self.config
        queue = w.queue
        tree = w.device_tree
        host_tree = w.tree
        host_trav = w.traversal
        dim = int(w.dim)
        q = int(w.quad_order)
        n_q = q**dim
        dtype = np.dtype(w.tree_indep.dtype)
        self.dtype = dtype

        scale_factor = float(w.get_scale_factor())
        inv_scale_factor = 1.0 / scale_factor

        kkw = w.kernel_extra_kwargs or {}
        target_kernels = list(w.tree_indep.target_kernels)
        parsed_tgts_raw = [_parse_pde_kernel(k, kkw) for k in target_kernels]
        assert all(p is not None for p in parsed_tgts_raw)
        parsed_tgts: list[_ParsedPDEKernel] = [p for p in parsed_tgts_raw if p is not None]
        ref0 = parsed_tgts[0]
        base_knl = ref0.base_kernel
        sigma = ref0.sigma
        is_homogeneous = sigma == 0.0

        # Host tree/traversal arrays
        aligned_nboxes = int(host_tree.box_centers.shape[1])
        raw_counts = np.asarray(host_tree.box_target_counts_nonchild, dtype=np.int32)
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(raw_counts)] = raw_counts
        box_centers_host = np.asarray(host_tree.box_centers, dtype=np.float64)
        box_levels_host = np.asarray(host_tree.box_levels, dtype=np.int32)
        box_starts_tgt_host = np.asarray(host_tree.box_target_starts, dtype=np.int64)
        box_starts_src_host = np.asarray(host_tree.box_source_starts, dtype=np.int64)
        trav_tboxes_host = np.asarray(host_trav.target_boxes, dtype=np.int32)
        trav_nstarts_host = np.asarray(host_trav.neighbor_source_boxes_starts, dtype=np.int64)
        trav_nlists_host = np.asarray(host_trav.neighbor_source_boxes_lists, dtype=np.int32)
        particle_local_ids_host = _compute_box_local_ids(queue, tree, n_q).get(queue)

        per_knl_raw: list[tuple[list[Any], Any, Any, List1CanonicalCSRPlan, bool]] = []
        nlists_dev = cla.to_device(queue, np.ascontiguousarray(trav_nlists_host))
        for out_knl in target_kernels:
            tables = w.near_field_table[repr(out_knl)]
            tbl0 = tables[0]
            table_ext = float(tbl0.source_box_extent)
            table_start_lev = int(round(math.log2(float(host_tree.root_extent) / table_ext)))
            eval_dtype = _list1_eval_dtype(w.dtype, out_knl)
            symmetry_source_direction = _extract_symmetry_source_direction(
                out_knl, w.source_extra_kwargs, queue
            )
            for tbl in tables:
                tbl.symmetry_source_direction = symmetry_source_direction
            cache_key = (
                repr(out_knl),
                tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in tables),
                tuple(int(np.asarray(tbl.data).size) for tbl in tables),
                tuple(_table_data_fingerprint(tbl.data) for tbl in tables),
                np.dtype(eval_dtype).str,
                None
                if symmetry_source_direction is None
                else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
            )
            payload = w._get_cached_nearfield_payload(
                cache_key, queue, tbl0, tables, eval_dtype
            )
            n_tbl = int(payload["table_data_shapes"]["n_tables"])
            policy = get_kernel_scaling_policy(
                out_knl, n_tbl, w.list1_extra_kwargs, box_name="sbox"
            )
            scaling_info = scaling_power_and_log_flag(
                out_knl, n_tbl, w.list1_extra_kwargs
            )
            if scaling_info is None:
                raise RuntimeError(
                    f"FMMLibPDEConformingEngine requires supported scaling policy for {out_knl!r}"
                )
            scaling_power, has_log_disp = scaling_info
            check_single_table_source_levels(
                queue,
                policy,
                nlists_dev,
                tree.box_levels,
                table_start_lev,
                validation_cache=w._table_layout_validation_cache,
            )
            case_encoding_bias = float(
                (w.list1_extra_kwargs or {}).get(
                    "case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT
                )
            )
            orbit_data = payload["get_grouped_orbit_matrices"]()
            plan = build_list1_loopy_plan(
                queue=queue,
                orbit_data=orbit_data,
                box_centers=box_centers_host,
                box_levels=box_levels_host,
                box_target_starts=box_starts_tgt_host,
                box_target_counts=counts_host,
                particle_local_ids=particle_local_ids_host,
                target_boxes=trav_tboxes_host,
                neighbor_source_boxes_starts=trav_nstarts_host,
                neighbor_source_boxes_lists=trav_nlists_host,
                root_extent=float(host_tree.root_extent),
                table_root_extent=float(table_ext),
                table_starting_level=int(table_start_lev),
                case_encoding_bias=case_encoding_bias,
                scaling_power=scaling_power,
                has_log_disp=has_log_disp,
                per_level_tables=(policy.mode == "per_level_tables"),
                potential_kind=int(w.potential_kind),
            )
            if plan is None:
                raise RuntimeError("FMMLibPDEConformingEngine requires fully populated q^d boxes")
            per_knl_raw.append(
                (tables, orbit_data, policy, plan, policy.mode == "per_level_tables")
            )

        # Reference canonical GL geometry
        tables0, _, _, plan0, _ = per_knl_raw[0]
        tbl0_ref = tables0[0]
        table_ext0 = float(tbl0_ref.source_box_extent)
        xi_1d, w_1d, _, C_gl_to_cheb_1d = _build_1d_gl_to_cheb(q)
        pts_tbl_unit = np.asarray(tbl0_ref.q_points, dtype=np.float64).T / table_ext0 - 0.5
        strides = np.array([q ** (dim - 1 - a) for a in range(dim)], dtype=np.int64)
        tbl_to_c = np.zeros(n_q, dtype=np.int64)
        for ax in range(dim):
            idx_ax = np.argmin(np.abs(pts_tbl_unit[ax, :, None] - xi_1d[None, :]), axis=1)
            tbl_to_c += idx_ax * strides[ax]
        if len(np.unique(tbl_to_c)) != n_q:
            raise RuntimeError("tbl0.q_points did not form a bijection with tensor-product GL grid")
        c_to_tbl = np.empty(n_q, dtype=np.int64)
        c_to_tbl[tbl_to_c] = np.arange(n_q, dtype=np.int64)

        box_gidx_c = np.ascontiguousarray(
            plan0.box_gather_idx_dev.get(queue=queue)[:, c_to_tbl], dtype=np.int64
        )
        tgt_gidx_c = np.ascontiguousarray(
            plan0.target_gather_idx_dev.get(queue=queue)[:, c_to_tbl], dtype=np.int64
        )

        grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
        pts_c_unit = np.stack([g.ravel() for g in grids], axis=0)
        w_c_unit = w_1d
        for _ in range(dim - 1):
            w_c_unit = np.multiply.outer(w_c_unit, w_1d)
        w_c_unit = w_c_unit.ravel()

        # Map box ids -> compact active_idx / tgt_pos and discover active levels
        n_boxes_total = int(box_levels_host.size)
        box_to_active = np.full(n_boxes_total, -1, dtype=np.int32)
        box_to_tgt_pos = np.full(n_boxes_total, -1, dtype=np.int32)
        min_pid_to_active = {
            int(np.min(box_gidx_c[i])): i for i in range(plan0.n_active_boxes)
        }
        min_pid_to_tgt_pos = {
            int(np.min(tgt_gidx_c[i])): i for i in range(plan0.n_tboxes)
        }
        for bid in range(n_boxes_total):
            if int(raw_counts[bid]) == n_q:
                ai = min_pid_to_active.get(int(box_starts_src_host[bid]), -1)
                if ai >= 0:
                    box_to_active[bid] = ai
                tp = min_pid_to_tgt_pos.get(int(box_starts_tgt_host[bid]), -1)
                if tp >= 0:
                    box_to_tgt_pos[bid] = tp

        tbox_levels = np.empty(plan0.n_tboxes, dtype=np.int32)
        tbox_active_idx = np.empty(plan0.n_tboxes, dtype=np.int32)
        for bid in range(n_boxes_total):
            tp = int(box_to_tgt_pos[bid])
            if tp >= 0:
                tbox_levels[tp] = int(box_levels_host[bid])
                tbox_active_idx[tp] = int(box_to_active[bid])
        tbox_ext = float(host_tree.root_extent) * (0.5 ** tbox_levels.astype(np.float64))

        active_src_levels = sorted({
            int(box_levels_host[bid])
            for bid in range(n_boxes_total)
            if int(box_to_active[bid]) >= 0
        })
        active_tgt_levels = sorted({int(lv) for lv in tbox_levels.tolist()})

        tgt_pos_by_lev_dev: dict[int, cla.Array] = {}
        tgt_act_by_lev_dev: dict[int, cla.Array] = {}
        for lv in active_tgt_levels:
            pos_lv = np.flatnonzero(tbox_levels == lv).astype(np.int32)
            tgt_pos_by_lev_dev[lv] = cla.to_device(queue, np.ascontiguousarray(pos_lv))
            tgt_act_by_lev_dev[lv] = cla.to_device(
                queue, np.ascontiguousarray(tbox_active_idx[pos_lv], dtype=np.int32)
            )

        oct_meta = _build_octant_butterfly_meta(queue, dim, q, dtype)

        # Chebyshev source basis + optional oblique muted-bubble stripping
        modes_src = select_chebyshev_mode_indices(dim, q, cfg.source_truncation)
        mode_flat_idx = np.array(
            [sum(m[a] * int(strides[a]) for a in range(dim)) for m in modes_src],
            dtype=np.int32,
        )
        n_src_raw = len(modes_src)
        src_raw_par = [_mode_parity(m) for m in modes_src]
        all_deriv_alphas = list(dict.fromkeys([pk.total_deriv_alpha for pk in parsed_tgts]))

        use_strip = bool(cfg.strip_muted) and (is_homogeneous or len(active_src_levels) <= 1)
        if use_strip:
            if is_homogeneous:
                strip_sigma_hat: float | complex = 0.0
            else:
                b_single = float(host_tree.root_extent) * (0.5 ** active_src_levels[0])
                strip_sigma_hat = (b_single * b_single) * sigma
            P_act, R_act, P_mut, U_mut_by_alpha = _strip_muted_bubbles_basis(
                dim,
                modes_src,
                pts_c_unit,
                sigma_hat=strip_sigma_hat,
                deriv_alphas=all_deriv_alphas,
            )
        else:
            eye_s = np.eye(n_src_raw, dtype=np.float64)
            P_act, R_act = eye_s, eye_s
            P_mut = np.zeros((0, n_src_raw), dtype=np.float64)
            U_mut_by_alpha = {
                a: np.zeros((n_q, 0), dtype=np.float64) for a in all_deriv_alphas
            }
        n_src = R_act.shape[1]

        V_axes = [chebvander(2.0 * pts_c_unit[a], q - 1) for a in range(dim)]
        V_src_raw = np.column_stack(
            [np.prod([V_axes[a][:, m[a]] for a in range(dim)], axis=0) for m in modes_src]
        )
        V_src = np.ascontiguousarray(V_src_raw @ R_act)

        # Build Sumpy's undifferentiated LinearPDEConformingVolumeTaylor target basis H_{deg_H}
        if q >= 4:
            if dim == 2:
                default_hd = (2 * q - 1) if q >= 6 else (2 * q - 3)
            else:
                default_hd = q + 1
        elif q == 3:
            default_hd = 3
        else:
            default_hd = 1
        deg_H = default_hd if cfg.harm_deg is None else int(cfg.harm_deg)
        loc_H = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
            base_knl, deg_H, use_rscale=True
        )
        n_tgt_H = len(loc_H)
        if n_tgt_H > n_q:
            raise ValueError(
                f"PDE-conforming basis H_{deg_H} has {n_tgt_H} modes, exceeding "
                f"{q}^{dim}={n_q} Gauss-Legendre nodes; reduce harm_deg."
            )
        h_ids = list(loc_H.get_coefficient_identifiers())
        h_par = [_mode_parity(mi) for mi in h_ids]

        V_H_base_unit: np.ndarray | None = None
        P_H_base_unit: np.ndarray | None = None
        V_H_oct_unit_dev: _ParitySparseMatrixDev | None = None
        V_H_base_by_lev: dict[int, np.ndarray] = {}
        P_H_base_by_lev: dict[int, np.ndarray] = {}
        V_H_oct_by_lev_dev: dict[int, _ParitySparseMatrixDev] = {}

        if is_homogeneous:
            V_H_base_unit = self._probe_sumpy_e2p(loc_H, base_knl, pts_c_unit, 1.0, 1.0)
            P_H_base_unit = PDEConformingBoxcodeEngine._build_equilibrated_projector(
                V_H_base_unit, w_c_unit, deg_H, q, dim
            )
            V_H_oct = _fold_modal_to_octant_matrix(V_H_base_unit, h_par, oct_meta)
            V_H_oct_unit_dev = _pack_parity_matrix(queue, V_H_oct.astype(dtype), tol=0.0)
        else:
            for lv in active_tgt_levels:
                b_l = float(host_tree.root_extent) * (0.5**lv)
                V_lv = self._probe_sumpy_e2p(loc_H, base_knl, pts_c_unit, b_l, b_l)
                P_lv = PDEConformingBoxcodeEngine._build_equilibrated_projector(
                    V_lv, w_c_unit, deg_H, q, dim
                )
                V_H_base_by_lev[lv] = V_lv
                P_H_base_by_lev[lv] = P_lv
                V_lv_oct = _fold_modal_to_octant_matrix(V_lv, h_par, oct_meta)
                V_H_oct_by_lev_dev[lv] = _pack_parity_matrix(
                    queue, V_lv_oct.astype(dtype), tol=0.0
                )

        # Local particular solutions u_p (and derivatives)
        S_up_unit_by_alpha: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        S_up_lev_by_alpha: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}
        if is_homogeneous:
            up_map = _build_particular_solver_derivatives(
                dim, modes_src, pts_c_unit, sigma_hat=0.0, deriv_alphas=all_deriv_alphas
            )
            for d_alpha, S_oh in up_map.items():
                S_act = np.ascontiguousarray(S_oh @ R_act)
                S_raw = (
                    np.ascontiguousarray(S_act @ P_act + U_mut_by_alpha[d_alpha] @ P_mut)
                    if P_mut.shape[0] > 0
                    else S_act
                )
                S_up_unit_by_alpha[d_alpha] = (S_act, S_raw)
        else:
            for lv in active_tgt_levels:
                b_l = float(host_tree.root_extent) * (0.5**lv)
                s_hat = (b_l * b_l) * sigma
                up_map = _build_particular_solver_derivatives(
                    dim, modes_src, pts_c_unit, sigma_hat=s_hat, deriv_alphas=all_deriv_alphas
                )
                for d_alpha, S_oh in up_map.items():
                    S_act = np.ascontiguousarray(S_oh @ R_act)
                    S_raw = (
                        np.ascontiguousarray(S_act @ P_act + U_mut_by_alpha[d_alpha] @ P_mut)
                        if P_mut.shape[0] > 0
                        else S_act
                    )
                    S_up_lev_by_alpha[(lv, d_alpha)] = (S_act, S_raw)

        # Defer FMMLib P2M/L2P probing to _ensure_p2m_setup() / _ensure_l2p_setup()
        # so eval_direct / list1_only never invokes pyfmmlib routines.
        self._p2m_by_lev: dict[int, tuple[_ParitySparseMatrixDev, cla.Array | None]] = {}

        # Precompute compressed List 1 and S_up operators for EVERY target kernel
        target_states: list[_FMMLibTargetState] = []
        total_table_bytes = 0

        for k_idx, (pk, (tables, orbit_data, _policy, plan, _is_per_lev)) in enumerate(
            zip(parsed_tgts, per_knl_raw, strict=True)
        ):
            tbl0 = tables[0]
            tbl_ext0 = float(tbl0.source_box_extent)
            d_alpha = pk.total_deriv_alpha
            d_ord = pk.total_deriv_order
            d_sgn = pk.deriv_sign
            up_col_par = [p ^ pk.total_parity_flip for p in src_raw_par]

            # Build octant-folded S_up operators (scaled into FMMLib units via inv_scale_factor)
            S_up_oct_unit: _ParitySparseMatrixDev | None = None
            tbox_up_scale_dev: cla.Array | None = None
            S_up_oct_by_lev: dict[int, _ParitySparseMatrixDev] = {}
            if is_homogeneous:
                _, S_raw_u = S_up_unit_by_alpha[d_alpha]
                S_oct = _fold_modal_to_octant_matrix(S_raw_u, up_col_par, oct_meta)
                S_up_oct_unit = _pack_parity_matrix(queue, S_oct.astype(dtype), tol=0.0)
                tbox_up_scale_dev = cla.to_device(
                    queue,
                    (inv_scale_factor * d_sgn * (tbox_ext ** (2 - d_ord))).astype(dtype),
                )
            else:
                for lv in active_tgt_levels:
                    b_l = float(host_tree.root_extent) * (0.5**lv)
                    _, S_raw_lv = S_up_lev_by_alpha[(lv, d_alpha)]
                    S_scaled = (inv_scale_factor * d_sgn * (b_l ** (2 - d_ord))) * S_raw_lv
                    S_oct_lv = _fold_modal_to_octant_matrix(S_scaled, up_col_par, oct_meta)
                    S_up_oct_by_lev[lv] = _pack_parity_matrix(
                        queue, S_oct_lv.astype(dtype), tol=0.0
                    )

            # Compress active List 1 cases onto undifferentiated H_{deg_H} (in FMMLib units)
            pair_case_host = plan.pair_case_dev.get(queue=queue)
            pair_mat_host = plan.pair_mat_id_dev.get(queue=queue)
            pair_scale_host = plan.pair_scale_dev.get(queue=queue)
            csr_starts_host = plan.csr_starts_dev.get(queue=queue)
            n_orbits = int(orbit_data.canonical_matrices.shape[1])

            if plan.n_pairs > 0:
                pair_tlev = pair_mat_host // n_orbits
                if is_homogeneous:
                    unique_keys: list[tuple[int, int, int]] = sorted({
                        (int(tl), 0, int(c))
                        for tl, c in zip(pair_tlev, pair_case_host, strict=True)
                    })
                    pair_tgt_lv = np.zeros(plan.n_pairs, dtype=np.int32)
                else:
                    row_lens = np.diff(csr_starts_host)
                    pair_tgt_lv = np.repeat(tbox_levels, row_lens)
                    unique_keys = sorted({
                        (int(tl), int(tlv), int(c))
                        for tl, tlv, c in zip(
                            pair_tlev, pair_tgt_lv, pair_case_host, strict=True
                        )
                    })
            else:
                unique_keys = [(0, active_tgt_levels[0] if active_tgt_levels else 0, 0)]
                pair_tlev = np.zeros(0, dtype=np.int32)
                pair_tgt_lv = np.zeros(0, dtype=np.int32)

            key_to_cid = {k: i for i, k in enumerate(unique_keys)}
            n_comp_cases = len(unique_keys)
            T_cases = np.empty((n_comp_cases, n_tgt_H, n_src), dtype=dtype)
            self_cids = {
                cid
                for cid, cv in enumerate(tbl0.interaction_case_vecs)
                if all(int(v) == 0 for v in cv)
            }
            for idx_k, (tlev, tgt_lv, cid) in enumerate(unique_keys):
                oid = int(orbit_data.case_to_orbit[cid])
                fwd = orbit_data.case_fwd_perm[cid]
                Mc = orbit_data.canonical_matrices[tlev, oid]
                M_tbl = Mc[np.ix_(fwd, fwd)].T
                M_c = M_tbl[np.ix_(c_to_tbl, c_to_tbl)]
                M_on_src = M_c @ V_src
                if cid in self_cids:
                    tbl_lev_ext = float(tables[tlev].source_box_extent)
                    S_act_use = (
                        S_up_unit_by_alpha[d_alpha][0]
                        if is_homogeneous
                        else S_up_lev_by_alpha[(tgt_lv, d_alpha)][0]
                    )
                    self_sign = float(orbit_data.case_sign[cid])
                    M_on_src = (
                        M_on_src
                        - (self_sign * d_sgn * (tbl_lev_ext ** (2 - d_ord))) * S_act_use
                    )
                P_H_use = P_H_base_unit if is_homogeneous else P_H_base_by_lev[tgt_lv]
                assert P_H_use is not None
                T_cases[idx_k] = (inv_scale_factor * (P_H_use @ M_on_src)).astype(
                    dtype, copy=False
                )

            if plan.n_pairs > 0:
                pair_comp_cid = np.array(
                    [
                        key_to_cid[(int(tl), int(tlv), int(c))]
                        for tl, tlv, c in zip(
                            pair_tlev, pair_tgt_lv, pair_case_host, strict=True
                        )
                    ],
                    dtype=np.int32,
                )
            else:
                pair_comp_cid = np.zeros(1, dtype=np.int32)

            T_cases_T_dev = cla.to_device(
                queue, np.ascontiguousarray(np.transpose(T_cases, (0, 2, 1)))
            )
            total_table_bytes += int(T_cases_T_dev.nbytes)

            # 2D Laplace rank-1 log displacement (scaled into FMMLib units)
            disp_w_src_dev: cla.Array | None = None
            disp_source_factor_dev: cla.Array | None = None
            if plan.disp_source_factor_dev is not None:
                assert V_H_base_unit is not None
                v0 = complex(V_H_base_unit[0, 0])
                if not np.allclose(V_H_base_unit[:, 0], v0, rtol=1e-12, atol=1e-13):
                    raise RuntimeError(
                        "Expected mode 0 of Sumpy LinearPDEConforming basis to be constant"
                    )
                int_V_src = (inv_scale_factor * (tbl_ext0**dim) / v0) * (w_c_unit @ V_src)
                disp_w_src_dev = cla.to_device(
                    queue, np.ascontiguousarray(int_V_src, dtype=dtype)
                )
                disp_source_factor_dev = cla.to_device(
                    queue, plan.disp_source_factor_dev.get(queue=queue).astype(dtype)
                )

            # L2P operators are populated lazily in _ensure_l2p_setup()
            target_states.append(
                _FMMLibTargetState(
                    parsed=pk,
                    plan=plan,
                    n_comp_cases=n_comp_cases,
                    T_cases_T_dev=T_cases_T_dev,
                    pair_cid_dev=cla.to_device(queue, pair_comp_cid),
                    pair_scale_dev=cla.to_device(queue, pair_scale_host.astype(dtype)),
                    disp_w_src_dev=disp_w_src_dev,
                    disp_source_factor_dev=disp_source_factor_dev,
                    S_up_oct_unit=S_up_oct_unit,
                    tbox_up_scale_dev=tbox_up_scale_dev,
                    S_up_oct_by_lev=S_up_oct_by_lev,
                    l2p_by_lev={},
                )
            )

        self.dim = dim
        self.q = q
        self.n_q = n_q
        self.n_src = n_src
        self.n_src_raw = n_src_raw
        self.n_tgt_H = n_tgt_H
        self.harm_deg = deg_H
        self.is_homogeneous = is_homogeneous
        self.pde_kind = ref0.pde_kind
        self.n_target_kernels = len(target_states)
        self.n_comp_cases = target_states[0].n_comp_cases
        self.plan = plan0
        self.table_bytes = total_table_bytes
        self._target_states = target_states
        self._parsed_tgts = parsed_tgts
        self._active_src_levels = active_src_levels
        self._active_tgt_levels = active_tgt_levels
        self._pts_c_unit = pts_c_unit
        self._w_c_unit = w_c_unit
        self._V_src = V_src
        self._V_H_base_unit = V_H_base_unit
        self._P_H_base_unit = P_H_base_unit
        self._V_H_base_by_lev = V_H_base_by_lev
        self._P_H_base_by_lev = P_H_base_by_lev
        self._oct_meta = oct_meta
        self._box_to_active = box_to_active
        self._box_to_tgt_pos = box_to_tgt_pos
        self._tbox_active_dev = cla.to_device(queue, tbox_active_idx)
        max_range = max(plan0.n_tboxes, plan0.n_active_boxes, 1)
        self._box_range_dev = cla.to_device(
            queue, np.arange(max_range, dtype=np.int32)
        )
        self._tgt_pos_by_lev_dev = tgt_pos_by_lev_dev
        self._tgt_act_by_lev_dev = tgt_act_by_lev_dev
        self._box_gidx_c_dev = cla.to_device(queue, box_gidx_c)
        self._tgt_gidx_c_dev = cla.to_device(queue, tgt_gidx_c)
        self._c1d_dev = tuple([cla.to_device(queue, C_gl_to_cheb_1d.astype(dtype))] * dim)
        self._mode_flat_idx_dev = cla.to_device(queue, mode_flat_idx)
        self._p_act_parity = (
            _pack_parity_matrix(queue, np.ascontiguousarray(P_act, dtype=dtype))
            if use_strip and n_src < n_src_raw
            else None
        )
        self._V_H_oct_unit_dev = V_H_oct_unit_dev
        self._V_H_oct_by_lev_dev = V_H_oct_by_lev_dev

        # Tree-order inverse canonical GL weights for recovering bare f from src_weights
        inv_w_tree = np.zeros(int(host_tree.nsources), dtype=dtype)
        for bid in range(n_boxes_total):
            ai = int(box_to_active[bid])
            if ai >= 0:
                b_l = float(host_tree.root_extent) * (0.5 ** int(box_levels_host[bid]))
                inv_w_tree[box_gidx_c[ai]] = (1.0 / ((b_l**dim) * w_c_unit)).astype(dtype)
        self._inv_w_tree_host = inv_w_tree
        self._inv_w_tree_dev = cla.to_device(queue, inv_w_tree)

        self._p2m_level_cache: dict[int, tuple[cla.Array, np.ndarray]] = {}
        self._l2p_box_cache: dict[int, tuple[cla.Array, np.ndarray]] = {}
        self._setup_done = True

    def _ensure_p2m_setup(self) -> None:
        """Lazily probe FMMLib ``formmp`` matrices on first P2M call."""
        self._ensure_setup()
        if self._p2m_setup_done:
            return
        w = self.wrangler
        queue = w.queue
        host_tree = w.tree
        dtype = self.dtype
        unit_p2m_cache: dict[
            int, tuple[np.ndarray, _ParitySparseMatrixDev, np.ndarray]
        ] = {}
        for lv in self._active_src_levels:
            ord_lv = int(w.level_orders[lv])
            b_l = float(host_tree.root_extent) * (0.5**lv)
            rs_l = float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_p2m_cache:
                    M_unit = self._probe_fmmlib_formmp(
                        self._pts_c_unit, self._w_c_unit, self._V_src, 1.0, 1.0, ord_lv
                    )
                    mp_degs = _fmmlib_expansion_degrees(
                        self.dim, w.tree_indep.eqn_letter, ord_lv
                    )
                    unit_p2m_cache[ord_lv] = (
                        M_unit,
                        _pack_parity_matrix(queue, M_unit.astype(dtype)),
                        mp_degs,
                    )
                M_unit, pmat_unit, mp_degs = unit_p2m_cache[ord_lv]
                out_sc = self._verify_laplace_p2m_scaling(
                    M_unit,
                    mp_degs,
                    self._pts_c_unit,
                    self._w_c_unit,
                    self._V_src,
                    b_l,
                    rs_l,
                    ord_lv,
                )
                if out_sc is not None:
                    self._p2m_by_lev[lv] = (
                        pmat_unit,
                        cla.to_device(queue, out_sc.astype(dtype)),
                    )
                    continue
            M_lv = self._probe_fmmlib_formmp(
                self._pts_c_unit, self._w_c_unit, self._V_src, b_l, rs_l, ord_lv
            )
            self._p2m_by_lev[lv] = (_pack_parity_matrix(queue, M_lv.astype(dtype)), None)
        self._p2m_setup_done = True

    def _ensure_l2p_setup(self) -> None:
        """Lazily probe FMMLib ``taeval`` matrices on first L2P call."""
        self._ensure_setup()
        if self._l2p_setup_done:
            return
        w = self.wrangler
        cfg = self.config
        queue = w.queue
        host_tree = w.tree
        dtype = self.dtype
        tgt_deriv_orders = [pk.tgt_deriv_order for pk in self._parsed_tgts]
        unit_l2p_probe_cache: dict[int, tuple[list[np.ndarray], np.ndarray]] = {}
        l2p_mats_by_lev: dict[int, tuple[list[np.ndarray], list[np.ndarray] | None]] = {}
        for lv in self._active_tgt_levels:
            ord_lv = int(w.level_orders[lv])
            b_l = float(host_tree.root_extent) * (0.5**lv)
            rs_l = float(w.level_to_rscale(lv))
            if self.is_homogeneous:
                if ord_lv not in unit_l2p_probe_cache:
                    V_unit_list = self._probe_fmmlib_taeval(
                        self._pts_c_unit, 1.0, 1.0, ord_lv
                    )
                    loc_degs = _fmmlib_expansion_degrees(
                        self.dim, w.tree_indep.eqn_letter, ord_lv
                    )
                    unit_l2p_probe_cache[ord_lv] = (V_unit_list, loc_degs)
                V_unit_list, loc_degs = unit_l2p_probe_cache[ord_lv]
                scales_list = self._verify_laplace_l2p_scaling(
                    V_unit_list,
                    loc_degs,
                    self._pts_c_unit,
                    b_l,
                    rs_l,
                    ord_lv,
                    tgt_deriv_orders,
                )
                if scales_list is not None:
                    l2p_mats_by_lev[lv] = (V_unit_list, scales_list)
                    continue
            V_lv_list = self._probe_fmmlib_taeval(self._pts_c_unit, b_l, rs_l, ord_lv)
            l2p_mats_by_lev[lv] = (V_lv_list, None)

        unit_l2p_pmat_cache: dict[
            tuple[int, int],
            tuple[_ParitySparseMatrixDev, _ParitySparseMatrixDev | None],
        ] = {}
        for k_idx, st in enumerate(self._target_states):
            l2p_by_lev: dict[int, dict[str, Any]] = {}
            for lv in self._active_tgt_levels:
                ord_lv = int(w.level_orders[lv])
                V_list, scales_list = l2p_mats_by_lev[lv]
                V_loc_k = V_list[k_idx]
                use_unit_cache = scales_list is not None and self.is_homogeneous
                P_H_use = (
                    self._P_H_base_unit
                    if self.is_homogeneous
                    else self._P_H_base_by_lev[lv]
                )
                V_H_use = (
                    self._V_H_base_unit
                    if self.is_homogeneous
                    else self._V_H_base_by_lev[lv]
                )
                assert P_H_use is not None and V_H_use is not None

                if use_unit_cache and (k_idx, ord_lv) in unit_l2p_pmat_cache:
                    D_pmat, tail_oct_pmat = unit_l2p_pmat_cache[(k_idx, ord_lv)]
                else:
                    D_k = (P_H_use @ V_loc_k).astype(dtype, copy=False)
                    D_pmat = _pack_parity_matrix(queue, D_k)
                    tail_oct_pmat = None
                    if not cfg.truncate_l2p:
                        M_rem = V_loc_k - V_H_use @ D_k
                        max_v = max(
                            float(np.max(np.abs(V_loc_k))) if V_loc_k.size else 1.0,
                            1.0,
                        )
                        if M_rem.size and float(np.max(np.abs(M_rem))) > 1e-14 * max_v:
                            M_rem_oct = _fold_general_to_octant_matrix(
                                M_rem, self._oct_meta
                            )
                            tail_oct_pmat = _pack_parity_matrix(
                                queue, M_rem_oct.astype(dtype)
                            )
                    if use_unit_cache:
                        unit_l2p_pmat_cache[(k_idx, ord_lv)] = (D_pmat, tail_oct_pmat)

                in_scale_dev = (
                    cla.to_device(queue, scales_list[k_idx].astype(dtype))
                    if scales_list is not None
                    else None
                )
                l2p_by_lev[lv] = {
                    "n_loc": int(V_loc_k.shape[1]),
                    "in_scale_dev": in_scale_dev,
                    "D_pmat": D_pmat,
                    "tail_oct_pmat": tail_oct_pmat,
                }
            st.l2p_by_lev = l2p_by_lev
        self._l2p_setup_done = True

    def _to_device_1d(self, ary: Any) -> cla.Array:
        queue = self.wrangler.queue
        if isinstance(ary, cla.Array):
            dev = ary.with_queue(queue)
            if dev.dtype != self.dtype:
                dev = dev.astype(self.dtype, queue=queue)
            return dev
        return cla.to_device(queue, np.ascontiguousarray(ary, dtype=self.dtype))

    def _encode_src_modes(
        self, values_tree_dev: cla.Array, *, is_weighted: bool
    ) -> tuple[cla.Array, cla.Array, cl.Event]:
        """Separable O(q^{d+1}) 1D Chebyshev transform -> ``(src_raw, src_act, evt)``."""
        queue = self.wrangler.queue
        tf = self.config.transform
        kind, wg = resolve_transform_kind(queue, tf)
        alloc = self._mem_pool
        n_act = self.plan.n_active_boxes
        q_shape = (self.q,) * self.dim

        f_flat, evt = gather_leaf_particles(
            queue,
            values_tree_dev.reshape(1, int(values_tree_dev.size)),
            self._box_gidx_c_dev,
            weights_dev=(self._inv_w_tree_dev if is_weighted else None),
            transform=tf,
            cache_owner=self,
            allocator=alloc,
        )
        f_nd = f_flat.reshape(n_act, *q_shape)
        cheb_nd, evt = tensor_contract_nd(
            queue,
            f_nd,
            self._c1d_dev,
            transform=tf,
            cache_owner=self,
            wait_for=[evt],
            allocator=alloc,
        )
        del f_flat, f_nd

        src_raw = cla.empty(queue, (n_act, self.n_src_raw), dtype=self.dtype, allocator=alloc)
        ex_ext = _get_exec(
            self,
            queue.context,
            ("extract_modes", self.dtype.str, kind, wg),
            lambda: _make_extract_modes_kernel(self.dtype, kind, wg),
        )
        evt, _ = ex_ext(
            queue,
            x=cheb_nd.reshape(n_act, self.n_q),
            mode_idx=self._mode_flat_idx_dev,
            out=src_raw,
            n_boxes=n_act,
            n_q=self.n_q,
            n_modes=self.n_src_raw,
            wait_for=[evt],
        )
        del cheb_nd
        if self._p_act_parity is None:
            return src_raw, src_raw, evt

        src_act = cla.empty(queue, (n_act, self.n_src), dtype=self.dtype, allocator=alloc)
        evt = self._run_parity_matvec(
            src_raw,
            self._p_act_parity,
            src_act,
            n_boxes=n_act,
            accumulate=False,
            wait_for=[evt],
        )
        return src_raw, src_act, evt

    def _run_parity_matvec(
        self,
        x_dev: cla.Array,
        pmat: _ParitySparseMatrixDev,
        out_dev: cla.Array,
        *,
        n_boxes: int,
        src_idx_dev: cla.Array | None = None,
        dst_idx_dev: cla.Array | None = None,
        box_scale_dev: cla.Array | None = None,
        out_scale_dev: cla.Array | None = None,
        accumulate: bool = False,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        queue = self.wrangler.queue
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        has_idx = src_idx_dev is not None
        has_bs = box_scale_dev is not None
        has_os = out_scale_dev is not None
        ex = _get_exec(
            self,
            queue.context,
            ("parity_mv", self.dtype.str, has_bs, has_os, has_idx, accumulate, kind, wg),
            lambda: _make_parity_batched_matvec_kernel(
                val_dtype=self.dtype,
                has_box_scale=has_bs,
                has_out_scale=has_os,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        kwargs: dict[str, Any] = dict(
            x=x_dev,
            mat_vals=pmat.mat_vals_dev,
            row_starts=pmat.row_starts_dev,
            col_idx=pmat.col_idx_dev,
            out=out_dev,
            n_boxes=n_boxes,
            n_in=pmat.n_in,
            n_out=pmat.n_out,
            n_nnz=pmat.n_nnz,
            wait_for=wait_for or [],
        )
        if has_idx:
            kwargs["n_x_boxes"] = int(x_dev.shape[0])
            kwargs["n_out_boxes"] = int(out_dev.shape[0])
            kwargs["src_idx"] = src_idx_dev
            kwargs["dst_idx"] = dst_idx_dev
        if has_bs:
            kwargs["box_scale"] = box_scale_dev
        if has_os:
            kwargs["out_scale"] = out_scale_dev
        evt, _ = ex(queue, **kwargs)
        return evt

    def _run_octant_butterfly_scatter(
        self,
        y_oct_dev: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        tgt_pos_dev: cla.Array | None = None,
        wait_for: list[cl.Event] | None = None,
    ) -> cl.Event:
        queue = self.wrangler.queue
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        om = self._oct_meta
        has_idx = tgt_pos_dev is not None
        ex = _get_exec(
            self,
            queue.context,
            (
                "oct_bfly",
                om.n_par,
                om.n_oct,
                om.n_q,
                self.dtype.str,
                has_idx,
                accumulate,
                kind,
                wg,
            ),
            lambda: _make_octant_butterfly_scatter_kernel(
                n_par=om.n_par,
                n_oct=om.n_oct,
                n_q=om.n_q,
                val_dtype=self.dtype,
                has_box_indices=has_idx,
                accumulate=accumulate,
                transform_kind=kind,
                wg_size=wg,
            ),
        )
        kwargs: dict[str, Any] = dict(
            y_oct=y_oct_dev,
            node_oct_idx=om.node_oct_idx_dev,
            node_par_signs=om.node_par_signs_dev,
            tgt_gidx=self._tgt_gidx_c_dev,
            pot=pot_dev,
            n_boxes=int(y_oct_dev.shape[0]),
            n_pts=int(pot_dev.size),
            wait_for=wait_for or [],
        )
        if has_idx:
            kwargs["n_tboxes"] = self.plan.n_tboxes
            kwargs["tgt_pos"] = tgt_pos_dev
        evt, _ = ex(queue, **kwargs)
        return evt

    def _decode_u_H_to_pot(
        self,
        u_H: cla.Array,
        pot_dev: cla.Array,
        *,
        accumulate: bool,
        extra_tail_by_lev: dict[int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array]] | None,
        wait_for: list[cl.Event],
    ) -> cl.Event:
        """Decode ``u_H`` (plus optional per-level tail) into ``pot_dev``."""
        queue = self.wrangler.queue
        alloc = self._mem_pool
        om = self._oct_meta
        plan = self.plan
        evt = cl.enqueue_marker(queue, wait_for=wait_for)

        if self.is_homogeneous:
            assert self._V_H_oct_unit_dev is not None
            y_oct_h = cla.empty(
                queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_unit_dev,
                y_oct_h,
                n_boxes=plan.n_tboxes,
                accumulate=False,
                wait_for=[evt],
            )
            if extra_tail_by_lev:
                for tail_in, tail_pmat, tgt_pos_dev in extra_tail_by_lev.values():
                    n_lv = int(tgt_pos_dev.size)
                    evt = self._run_parity_matvec(
                        tail_in,
                        tail_pmat,
                        y_oct_h,
                        n_boxes=n_lv,
                        src_idx_dev=self._box_range_dev[:n_lv],
                        dst_idx_dev=tgt_pos_dev,
                        accumulate=True,
                        wait_for=[evt],
                    )
            evt = self._run_octant_butterfly_scatter(
                y_oct_h, pot_dev, accumulate=accumulate, wait_for=[evt]
            )
            del y_oct_h
            return evt

        for lv in self._active_tgt_levels:
            if extra_tail_by_lev and lv in extra_tail_by_lev:
                tail_in, tail_pmat, tgt_pos_lv = extra_tail_by_lev[lv]
            else:
                tail_in, tail_pmat = None, None
                tgt_pos_lv = self._tgt_pos_by_lev_dev[lv]
            n_lv = int(tgt_pos_lv.size)
            y_oct_lv = cla.empty(
                queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                u_H,
                self._V_H_oct_by_lev_dev[lv],
                y_oct_lv,
                n_boxes=n_lv,
                src_idx_dev=tgt_pos_lv,
                dst_idx_dev=self._box_range_dev[:n_lv],
                accumulate=False,
                wait_for=[evt],
            )
            if tail_in is not None and tail_pmat is not None:
                evt = self._run_parity_matvec(
                    tail_in,
                    tail_pmat,
                    y_oct_lv,
                    n_boxes=n_lv,
                    accumulate=True,
                    wait_for=[evt],
                )
            evt = self._run_octant_butterfly_scatter(
                y_oct_lv,
                pot_dev,
                accumulate=accumulate,
                tgt_pos_dev=tgt_pos_lv,
                wait_for=[evt],
            )
            del y_oct_lv
        return evt

    def clear_transient_state(self) -> None:
        """Drop any cached per-pass buffers (safe to call in ``finally`` blocks)."""
        self._pending_h_accum = None
        self._cached_src_raw = None
        self._cached_src_act = None
        self._cached_p2m_f_host = None

    # --- Stage 1: Modal P2M into FMMLib multipole arrays ---

    def form_multipoles(
        self,
        level_start_source_box_nrs: Any,
        source_boxes: Any,
        src_weights: Any,
    ) -> tuple[np.ndarray, SumpyTimingFuture]:
        """Form FMMLib multipole expansions via Chebyshev modal P2M."""
        self._ensure_p2m_setup()
        w = self.wrangler
        queue = w.queue
        alloc = self._mem_pool
        t0 = cl.enqueue_marker(queue)

        mpoles = w.multipole_expansion_zeros()
        if self.plan.n_active_boxes == 0:
            t1 = cl.enqueue_marker(queue)
            return mpoles, SumpyTimingFuture(queue, [], markers=(t0, t1))

        (src_w0_raw,) = src_weights
        src_w0_dev = self._to_device_1d(src_w0_raw)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(
            src_w0_dev, is_weighted=True
        )
        if self.config.reuse_encoded_src and getattr(w, "_pde_driver_pass_active", False):
            src_raw_dev.add_event(evt)
            src_act_dev.add_event(evt)
            self._cached_src_raw = src_raw_dev
            self._cached_src_act = src_act_dev
            if isinstance(src_w0_raw, cla.Array):
                src_w0_host = src_w0_raw.get(queue=queue).astype(self.dtype, copy=False)
            else:
                src_w0_host = np.asarray(src_w0_raw, dtype=self.dtype)
            self._cached_p2m_f_host = src_w0_host * self._inv_w_tree_host
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_p2m_f_host = None

        level_starts = np.asarray(level_start_source_box_nrs)
        src_boxes_host = np.asarray(source_boxes)

        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            src_lev_start_ibox, mp_view = w.multipole_expansions_view(mpoles, lev)
            if lev not in self._p2m_level_cache:
                lev_boxes = src_boxes_host[start:stop].astype(np.int32)
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                valid = act_ids >= 0
                lev_boxes = lev_boxes[valid]
                act_ids = act_ids[valid]
                dst_ids = (lev_boxes - int(src_lev_start_ibox)).astype(np.int32)
                self._p2m_level_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(act_ids)),
                    dst_ids,
                )

            act_ids_dev, dst_ids_host = self._p2m_level_cache[lev]
            n_lv = int(dst_ids_host.size)
            if n_lv == 0:
                continue

            pmat, out_sc_dev = self._p2m_by_lev[lev]
            expn_shape = w.expansion_shape(int(w.level_orders[lev]))
            mp_lev_dev = cla.empty(
                queue, (n_lv, pmat.n_out), dtype=self.dtype, allocator=alloc
            )
            evt = self._run_parity_matvec(
                src_act_dev,
                pmat,
                mp_lev_dev,
                n_boxes=n_lv,
                src_idx_dev=act_ids_dev,
                dst_idx_dev=self._box_range_dev[:n_lv],
                out_scale_dev=out_sc_dev,
                accumulate=False,
                wait_for=[evt],
            )
            mp_lev_dev.add_event(evt)
            mp_lev_host = mp_lev_dev.get(queue=queue)
            mp_view[dst_ids_host] = mp_lev_host.reshape(n_lv, *expn_shape)
            del mp_lev_dev

        t1 = cl.enqueue_marker(queue, wait_for=[evt])
        return mpoles, SumpyTimingFuture(queue, [], markers=(t0, t1))

    # --- Stage 2: Compressed List 1 into H_{deg_H} + Online Octant-Folded u_p ---

    def eval_direct(
        self,
        mode_coefs: Any,
        *,
        defer_decode: bool = False,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Evaluate near-field List 1 via compressed :math:`\\mathcal{H}_p` CSR and online :math:`u_p`."""
        self._ensure_setup()
        w = self.wrangler
        queue = w.queue
        alloc = self._mem_pool
        om = self._oct_meta
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        t0 = cl.enqueue_marker(queue)

        if self.plan.n_tboxes == 0:
            self._pending_h_accum = None
            t1 = cl.enqueue_marker(queue)
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, t1))

        can_reuse_cached = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_p2m_f_host is not None
        )
        if can_reuse_cached:
            if isinstance(mode_coefs, cla.Array):
                mode_coefs_host = mode_coefs.get(queue=queue).astype(
                    self.dtype, copy=False
                )
            else:
                mode_coefs_host = np.asarray(mode_coefs, dtype=self.dtype)
            # Only reuse P2M-encoded modes when they match the supplied bare
            # density (e.g. canonical GL weights); otherwise re-encode mode_coefs.
            active_mask = self._inv_w_tree_host != 0
            can_reuse_cached = (
                mode_coefs_host.shape == self._cached_p2m_f_host.shape
                and bool(
                    np.allclose(
                        mode_coefs_host[active_mask],
                        self._cached_p2m_f_host[active_mask],
                        rtol=1e-12,
                        atol=1e-13,
                    )
                )
            )

        if can_reuse_cached:
            assert self._cached_src_raw is not None
            assert self._cached_src_act is not None
            src_raw_dev = self._cached_src_raw
            src_act_dev = self._cached_src_act
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_p2m_f_host = None
            evt = cl.enqueue_marker(
                queue,
                wait_for=list(getattr(src_raw_dev, "events", ()))
                + list(getattr(src_act_dev, "events", ())),
            )
        else:
            self._cached_src_raw = None
            self._cached_src_act = None
            self._cached_p2m_f_host = None
            f_dev = self._to_device_1d(mode_coefs)
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(
                f_dev, is_weighted=False
            )

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        pending_list: list[cla.Array] = []

        for st in self._target_states:
            plan = st.plan
            pot_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)

            # 1. Online local particular solution u_p
            if self.is_homogeneous:
                assert st.S_up_oct_unit is not None
                y_oct_up = cla.empty(
                    queue, (plan.n_tboxes, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
                )
                evt = self._run_parity_matvec(
                    src_raw_dev,
                    st.S_up_oct_unit,
                    y_oct_up,
                    n_boxes=plan.n_tboxes,
                    src_idx_dev=self._tbox_active_dev,
                    dst_idx_dev=self._box_range_dev[: plan.n_tboxes],
                    box_scale_dev=st.tbox_up_scale_dev,
                    accumulate=False,
                    wait_for=[evt],
                )
                evt = self._run_octant_butterfly_scatter(
                    y_oct_up, pot_dev, accumulate=False, wait_for=[evt]
                )
                del y_oct_up
            else:
                for lv in self._active_tgt_levels:
                    tgt_pos_lv = self._tgt_pos_by_lev_dev[lv]
                    tgt_act_lv = self._tgt_act_by_lev_dev[lv]
                    n_lv = int(tgt_pos_lv.size)
                    y_oct_up = cla.empty(
                        queue, (n_lv, om.n_par * om.n_oct), dtype=self.dtype, allocator=alloc
                    )
                    evt = self._run_parity_matvec(
                        src_raw_dev,
                        st.S_up_oct_by_lev[lv],
                        y_oct_up,
                        n_boxes=n_lv,
                        src_idx_dev=tgt_act_lv,
                        dst_idx_dev=self._box_range_dev[:n_lv],
                        accumulate=False,
                        wait_for=[evt],
                    )
                    evt = self._run_octant_butterfly_scatter(
                        y_oct_up,
                        pot_dev,
                        accumulate=False,
                        tgt_pos_dev=tgt_pos_lv,
                        wait_for=[evt],
                    )
                    del y_oct_up

            # 2. Compressed List 1 CSR into undifferentiated H_{deg_H}
            has_disp = st.disp_w_src_dev is not None
            box_disp_mass = None
            if has_disp:
                assert st.disp_source_factor_dev is not None
                assert st.disp_w_src_dev is not None
                ex_dm = _get_exec(
                    self,
                    queue.context,
                    ("matvec", self.dtype.str, True, False, False, False, kind, wg),
                    lambda: _make_batched_matvec_kernel(
                        val_dtype=self.dtype,
                        has_box_scale=True,
                        has_out_scale=False,
                        has_box_indices=False,
                        accumulate=False,
                        transform_kind=kind,
                        wg_size=wg,
                    ),
                )
                box_disp_mass = cla.empty(
                    queue, (plan.n_active_boxes, 1), dtype=self.dtype, allocator=alloc
                )
                evt, _ = ex_dm(
                    queue,
                    x=src_act_dev,
                    mat=st.disp_w_src_dev.reshape(1, self.n_src),
                    out=box_disp_mass,
                    box_scale=st.disp_source_factor_dev,
                    n_boxes=plan.n_active_boxes,
                    n_in=self.n_src,
                    n_out=1,
                    wait_for=[evt],
                )
                box_disp_mass = box_disp_mass.reshape(plan.n_active_boxes)

            u_H = cla.empty(
                queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
            )
            ex_l1 = _get_exec(
                self,
                queue.context,
                ("comp_list1", self.n_src, self.n_tgt_H, self.dtype.str, has_disp, kind, wg),
                lambda: _make_compressed_list1_csr_kernel(
                    n_src=self.n_src,
                    n_tgt=self.n_tgt_H,
                    val_dtype=self.dtype,
                    has_disp=has_disp,
                    transform_kind=kind,
                    wg_size=wg,
                ),
            )
            l1_kwargs: dict[str, Any] = dict(
                src_l2=src_act_dev,
                T_cases_T=st.T_cases_T_dev,
                csr_starts=plan.csr_starts_dev,
                pair_sbox=plan.pair_sbox_dev,
                pair_case_idx=st.pair_cid_dev,
                pair_scale=st.pair_scale_dev,
                u_H=u_H,
                n_active_boxes=plan.n_active_boxes,
                n_tboxes=plan.n_tboxes,
                n_pairs_buf=max(plan.n_pairs, 1),
                n_cases=st.n_comp_cases,
                wait_for=[evt],
            )
            if has_disp:
                l1_kwargs["box_disp_mass"] = box_disp_mass
            evt, _ = ex_l1(queue, **l1_kwargs)
            if box_disp_mass is not None:
                del box_disp_mass

            if defer_decode:
                u_H.add_event(evt)
                pending_list.append(u_H)
            else:
                evt = self._decode_u_H_to_pot(
                    u_H,
                    pot_dev,
                    accumulate=True,
                    extra_tail_by_lev=None,
                    wait_for=[evt],
                )
                del u_H

            pot_dev.add_event(evt)
            host_pots.append(pot_dev.get(queue=queue))
            del pot_dev

        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev

        self._pending_h_accum = pending_list if defer_decode else None
        t1 = cl.enqueue_marker(queue, wait_for=[evt])
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, t1))

    # --- Stage 3: Modal L2P + Single Octant-Folded Target Decode ---

    def eval_locals(
        self,
        level_start_target_box_nrs: Any,
        target_boxes: Any,
        local_exps: Any,
    ) -> tuple[Any, SumpyTimingFuture]:
        """Project FMMLib local expansions into :math:`\\mathcal{H}_p` and decode once."""
        self._ensure_l2p_setup()
        w = self.wrangler
        queue = w.queue
        alloc = self._mem_pool
        plan = self.plan
        kind, wg = resolve_transform_kind(queue, self.config.transform)
        t0 = cl.enqueue_marker(queue)

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        if plan.n_tboxes == 0:
            t1 = cl.enqueue_marker(queue)
            return w.output_zeros(), SumpyTimingFuture(queue, [], markers=(t0, t1))

        level_starts = np.asarray(level_start_target_box_nrs)
        tboxes_host = np.asarray(target_boxes)

        # Upload active target boxes' local expansions once per level across all kernels
        lev_uploads: list[tuple[int, cla.Array, cla.Array]] = []
        for lev in range(w.tree.nlevels):
            start, stop = int(level_starts[lev]), int(level_starts[lev + 1])
            if start == stop:
                continue
            tgt_lev_start_ibox, loc_view = w.local_expansions_view(local_exps, lev)
            if lev not in self._l2p_box_cache:
                lev_tboxes = tboxes_host[start:stop].astype(np.int32)
                tgt_pos = self._box_to_tgt_pos[lev_tboxes].astype(np.int32)
                valid = tgt_pos >= 0
                lev_tboxes = lev_tboxes[valid]
                tgt_pos = tgt_pos[valid]
                loc_ids = (lev_tboxes - int(tgt_lev_start_ibox)).astype(np.int32)
                self._l2p_box_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(tgt_pos)),
                    loc_ids,
                )
            tgt_pos_dev, loc_ids_host = self._l2p_box_cache[lev]
            n_lv = int(loc_ids_host.size)
            if n_lv == 0:
                continue
            loc_flat = np.ascontiguousarray(
                loc_view[loc_ids_host].reshape(n_lv, -1), dtype=self.dtype
            )
            lev_uploads.append((lev, cla.to_device(queue, loc_flat), tgt_pos_dev))

        ex_slice = _get_exec(
            self,
            queue.context,
            ("gather_scale_slice", self.dtype.str, kind, wg),
            lambda: _make_gather_scale_slice_kernel(self.dtype, kind, wg),
        )

        ntargets = int(w.tree.ntargets)
        host_pots: list[np.ndarray] = []
        last_evt = t0

        for k_idx, st in enumerate(self._target_states):
            if pending_in is not None:
                u_H = pending_in[k_idx]
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))
            else:
                u_H = cla.zeros(
                    queue, (plan.n_tboxes, self.n_tgt_H), dtype=self.dtype, allocator=alloc
                )
                evt = cl.enqueue_marker(queue, wait_for=list(getattr(u_H, "events", ())))

            extra_tail_by_lev: dict[
                int, tuple[cla.Array, _ParitySparseMatrixDev, cla.Array]
            ] = {}
            keep_alive: list[cla.Array] = []

            for lev, loc_lv_dev, tgt_pos_dev in lev_uploads:
                info = st.l2p_by_lev[lev]
                n_lv = int(tgt_pos_dev.size)
                n_loc = int(info["n_loc"])
                in_sc_dev = info["in_scale_dev"]

                if in_sc_dev is not None:
                    loc_in = cla.empty(
                        queue, (n_lv, n_loc), dtype=self.dtype, allocator=alloc
                    )
                    evt, _ = ex_slice(
                        queue,
                        local_exps=loc_lv_dev,
                        loc_idx=self._box_range_dev[:n_lv],
                        slice_scale=in_sc_dev,
                        slice_out=loc_in,
                        n_lev_boxes=n_lv,
                        n_loc_boxes=n_lv,
                        n_loc_coeffs=n_loc,
                        slice_offset=0,
                        n_slice=n_loc,
                        wait_for=[evt, *getattr(loc_lv_dev, "events", ())],
                    )
                else:
                    loc_in = loc_lv_dev

                evt = self._run_parity_matvec(
                    loc_in,
                    info["D_pmat"],
                    u_H,
                    n_boxes=n_lv,
                    src_idx_dev=self._box_range_dev[:n_lv],
                    dst_idx_dev=tgt_pos_dev,
                    accumulate=True,
                    wait_for=[evt],
                )

                tail_pmat = info["tail_oct_pmat"]
                if tail_pmat is not None:
                    extra_tail_by_lev[lev] = (loc_in, tail_pmat, tgt_pos_dev)
                    keep_alive.append(loc_in)
                elif loc_in is not loc_lv_dev:
                    del loc_in

            pot_dev = cla.zeros(queue, (ntargets,), dtype=self.dtype, allocator=alloc)
            evt = self._decode_u_H_to_pot(
                u_H,
                pot_dev,
                accumulate=False,
                extra_tail_by_lev=extra_tail_by_lev or None,
                wait_for=[evt],
            )
            del u_H
            extra_tail_by_lev.clear()
            keep_alive.clear()
            pot_dev.add_event(evt)
            host_pots.append(pot_dev.get(queue=queue))
            del pot_dev
            last_evt = evt

        lev_uploads.clear()
        t1 = cl.enqueue_marker(queue, wait_for=[last_evt])
        result = host_pots[0] if len(host_pots) == 1 else obj_array_1d(host_pots)
        return result, SumpyTimingFuture(queue, [], markers=(t0, t1))


__all__ = [
    "FMMLibPDEConformingEngine",
]
