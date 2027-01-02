# SPDX-License-Identifier: MIT
"""The :mod:`pyfmmlib`-based ``fpnd`` expansion wrangler and batched stages."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import pyopencl.array as cla
from boxtree.pyfmmlib_integration import (
    FMMLibExpansionWrangler,
    FMMLibTreeIndependentDataForWrangler,
    Kernel as FMMLibKernel,
)
from pytools import is_single_valued, memoize_method
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.kernel import (
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
)

from volumential._runtime.device import SumpyTimingFuture, inverse_id_map
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import (
    BoxIndexArray,
    FMMArray,
    StageResult,
    TreeIndependentDataForWranglerInterface,
)
from volumential.tables.list1 import apply_list1_tables


logger = logging.getLogger(__name__)
_SCALE_FACTORS: dict[tuple[str, int], float] = {
    ("l", 2): -0.5 / np.pi, ("h", 2): 1.0,
    ("l", 3): 0.25 / np.pi, ("h", 3): 0.25 / np.pi,
}


def _check_imany_ier(ier: Any, label: str) -> None:
    if (np.asarray(ier) != 0).any():
        raise RuntimeError(f"{label} failed")


class FMMLibBatchedStagesMixin:
    """Batched P2M and GEMM-based L2P mixed into the FMMLib wrangler."""

    _L2P_OFFSET_RTOL = 1e-12
    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Any: ...

    def _get_batched_formmp_routine(self) -> Any:
        if (
            self.use_dipoles or self.dim not in (2, 3)
            or self.tree_indep.eqn_letter not in ("l", "h")
        ):
            return None
        import pyfmmlib

        return getattr(
            pyfmmlib, f"{self.tree_indep.eqn_letter}{self.dim}dformmp_imany", None
        )

    def _form_multipoles_batched(
        self, formmp_imany: Any, level_starts: Any, source_boxes: Any,
        src_weights: Any,
    ) -> Any:
        (src_weights,) = src_weights
        tree, mpoles = self.tree, self.multipole_expansion_zeros()
        charge = np.ascontiguousarray(src_weights, np.complex128)
        all_src = self._get_single_sources_array()
        all_ctr = self._get_single_box_centers_array()
        for lev in range(tree.nlevels):
            lo, hi = level_starts[lev : lev + 2]
            boxes = np.asarray(source_boxes[lo:hi]) if lo != hi else np.empty(0, int)
            counts = tree.box_source_counts_nonchild[boxes] if len(boxes) else boxes
            boxes, counts = boxes[counts > 0], counts[counts > 0]
            if not len(boxes):
                continue
            lev_st, mp_v = self.multipole_expansions_view(mpoles, lev)
            seg = np.arange(len(boxes) + 1, dtype=np.int32)
            offs = np.asarray(tree.box_source_starts[boxes], np.int32)
            ier, expn = formmp_imany(
                **self.kernel_kwargs, rscale=self.level_to_rscale(lev),
                sources=all_src, sources_offsets=offs, sources_starts=seg,
                charge=charge, charge_offsets=offs, charge_starts=seg,
                nsources=np.asarray(counts, np.int32),
                nsources_offsets=np.arange(len(boxes), dtype=np.int32),
                nsources_starts=seg, centers=all_ctr,
                centers_offsets=np.asarray(boxes, np.int32),
                nterms=self.level_orders[lev],
            )
            _check_imany_ier(ier, f"formmp_imany on level {lev}")
            mp_v[boxes - lev_st] = expn.T
        return mpoles

    def _gemm_l2p_supported(self) -> bool:
        return (
            not self.tree_indep.ifgrad and self.dim in (2, 3)
            and self.tree_indep.eqn_letter in ("l", "h")
        )

    def _l2p_reference_offsets(
        self, lev: int, target_boxes: Any
    ) -> tuple[Any, Any]:
        _ = lev
        for ibox in target_boxes:
            ps = self._get_target_slice(ibox)
            if ps.stop - ps.start:
                ctr = self.tree.box_centers[:, ibox].reshape(-1, 1)
                return ibox, self._get_targets(ps) - ctr
        return None, None

    def _l2p_level_layout_ok(
        self, lev: int, boxes: Any, counts: Any, ref_offsets: np.ndarray
    ) -> bool:
        nref = ref_offsets.shape[1]
        if not (counts == nref).all():
            return False
        boxes = np.ascontiguousarray(boxes)
        cache = getattr(self, "_l2p_layout_cache", None)
        key = (
            (int(lev), boxes.shape, boxes.dtype.str,
             hashlib.sha1(boxes.tobytes()).hexdigest(), int(nref))
            if cache is not None else None
        )
        if cache is not None and key in cache:
            return cache[key]
        tol = self._L2P_OFFSET_RTOL * self.tree.root_extent * 2.0 ** (-lev)
        idx = np.asarray(self.box_target_starts())[boxes][:, None] + np.arange(nref)
        offs = (
            self._get_targets(slice(None))[:, idx]
            - self.tree.box_centers[:, boxes][:, :, None]
        )
        ok = bool(np.abs(offs - ref_offsets[:, None, :]).max() < tol)
        if cache is not None and key is not None:
            cache[key] = ok
        return ok

    @memoize_method
    def _l2p_matrix(self, lev: int, ref_ibox: int) -> np.ndarray:
        ps = self._get_target_slice(ref_ibox)
        ref_offs = (
            self._get_targets(ps) - self.tree.box_centers[:, ref_ibox].reshape(-1, 1)
        )
        taeval, rscale = (
            self.tree_indep.get_expn_eval_routine("ta"), self.level_to_rscale(lev)
        )
        eshape = self.expansion_shape(self.level_orders[lev])
        ncoefs, center = int(np.prod(eshape)), np.zeros(self.dim)
        mat = np.zeros((ref_offs.shape[1], ncoefs), np.complex128)
        unit = np.zeros(eshape, np.complex128)
        for j in range(ncoefs):
            unit.flat[j] = 1
            mat[:, j], _ = taeval(
                rscale=rscale, center=center, expn=unit.T, ztarg=ref_offs,
                **self.kernel_kwargs,
            )
            unit.flat[j] = 0
        return mat

    def _eval_locals_level_reference(
        self, lev: int, boxes: Any, local_v: Any, lev_st: int, output: Any
    ) -> None:
        taeval, rscale = (
            self.tree_indep.get_expn_eval_routine("ta"), self.level_to_rscale(lev)
        )
        for ibox in boxes:
            ps = self._get_target_slice(ibox)
            if ps.stop - ps.start:
                pot, _ = taeval(
                    rscale=rscale, center=self.tree.box_centers[:, ibox],
                    expn=local_v[ibox - lev_st].T, ztarg=self._get_targets(ps),
                    **self.kernel_kwargs,
                )
                output[ps] += pot

    def _eval_locals_gemm(
        self, level_starts: Any, target_boxes: Any, local_exps: Any
    ) -> Any:
        if not hasattr(self, "_l2p_layout_cache"):
            self._l2p_layout_cache = {}
        output: Any = FMMLibExpansionWrangler.output_zeros(self)  # type: ignore[arg-type]
        for lev in range(self.tree.nlevels):
            lo, hi = level_starts[lev : lev + 2]
            if lo == hi:
                continue
            lev_st, loc_v = self.local_expansions_view(local_exps, lev)
            boxes = np.asarray(target_boxes[lo:hi])
            counts = self.box_target_counts_nonchild()[boxes]
            boxes_ne, counts_ne = boxes[counts > 0], counts[counts > 0]
            if not len(boxes_ne):
                continue
            ref_ibox, ref_offs = self._l2p_reference_offsets(lev, boxes_ne)
            if not self._l2p_level_layout_ok(lev, boxes_ne, counts_ne, ref_offs):
                logger.warning("eval_locals: non-uniform layout on level %d", lev)
                self._eval_locals_level_reference(lev, boxes_ne, loc_v, lev_st, output)
                continue
            pots = (
                loc_v[boxes_ne - lev_st].reshape(len(boxes_ne), -1)
                @ self._l2p_matrix(lev, ref_ibox).T
            )
            flat = (
                self.box_target_starts()[boxes_ne][:, None]
                + np.arange(ref_offs.shape[1])
            ).ravel()
            output[flat] += pots.ravel()
        return output


class FPNDFMMLibTreeIndependentDataForWrangler(
    TreeIndependentDataForWranglerInterface, FMMLibTreeIndependentDataForWrangler,
):
    """Tree-independent state for :class:`FPNDFMMLibExpansionWrangler`."""

    def __init__(
        self, cl_context: Any, multipole_expansion_factory: Any,
        local_expansion_factory: Any, target_kernels: Any,
        exclude_self: bool = True, *args: Any, **kwargs: Any,
    ) -> None:
        _ = exclude_self, args, kwargs
        self.cl_context = cl_context
        self.multipole_expansion_factory = multipole_expansion_factory
        self.local_expansion_factory = local_expansion_factory
        self.target_kernels, self.exclude_self = target_kernels, True
        bases = [k.get_base_kernel() for k in target_kernels]
        if not bases or not all(type(k) is type(bases[0]) for k in bases):
            raise ValueError("FMMLib target_kernels must share one base kernel type")
        base = bases[0]
        f_knl = {
            LaplaceKernel: FMMLibKernel.LAPLACE,
            HelmholtzKernel: FMMLibKernel.HELMHOLTZ,
        }.get(type(base))
        if f_knl is None:
            raise ValueError("FMMLib supports only Laplace and Helmholtz kernels")
        FMMLibTreeIndependentDataForWrangler.__init__(
            self, base.dim, f_knl,
            ifgrad=any(isinstance(k, AxisTargetDerivative) for k in target_kernels),
        )

    def get_routine(self, name: str, suffix: str = "") -> Any:
        """Return a pyfmmlib routine, wrapping 3D Helmholtz dipole P2M."""
        routine = super().get_routine(name, suffix)
        if (self.eqn_letter, self.dim, name, suffix) not in (
            ("h", 3, "%ddformmp_dp", ""), ("h", 3, "%ddformmp_dp", "_imany"),
        ):
            return routine

        def form_dipole_multipoles(*, nterms: int, **kwargs: Any) -> Any:
            ier, coeffs = routine(nterms=nterms + 1, **kwargs)
            return ier, coeffs[:-1, 1:-1, ...]

        return form_dipole_multipoles

    def get_expn_eval_routine(self, expn_kind: str) -> Any:
        """Return a pyfmmlib evaluator, guarding 3D Helmholtz center gradients."""
        evaluate = super().get_expn_eval_routine(expn_kind)
        if (self.eqn_letter, self.dim, expn_kind, self.ifgrad) != ("h", 3, "ta", True):
            return evaluate

        def evaluate_local(
            *, center: Any, expn: Any, ztarg: Any, zk: Any, rscale: Any
        ) -> Any:
            at_c = np.all(ztarg == center[:, None], axis=0)
            kw = {"center": center, "expn": expn, "zk": zk, "rscale": rscale}
            if not np.any(at_c):
                return evaluate(ztarg=ztarg, **kw)
            p = expn.shape[0] - 1
            pot = np.full(ztarg.shape[1], expn[0, p], dtype=complex)
            grad = np.zeros(ztarg.shape, dtype=complex)
            if p:
                m_, ax_, p_ = expn[1, p - 1 : p + 2]
                grad[:, at_c] = (zk / (np.sqrt(6) * rscale)) * np.array(
                    [-(m_ + p_), 1j * (m_ - p_), np.sqrt(2) * ax_]
                )[:, None]
            if np.any(~at_c):
                pot[~at_c], grad[:, ~at_c] = evaluate(ztarg=ztarg[:, ~at_c], **kw)
            return pot, grad

        return evaluate_local

    def get_wrangler(
        self, queue: Any, tree: Any, dtype: Any, fmm_level_to_order: Any,
        near_field_table: Any, quad_order: int, potential_kind: int = 1,
        source_extra_kwargs: Any = None, kernel_extra_kwargs: Any = None,
        self_extra_kwargs: Any = None, list1_extra_kwargs: Any = None,
        *args: Any, **kwargs: Any,
    ) -> FPNDFMMLibExpansionWrangler:
        """Build a queue-bound :class:`FPNDFMMLibExpansionWrangler` for *tree*."""
        return FPNDFMMLibExpansionWrangler(
            self, queue, tree, near_field_table, dtype, fmm_level_to_order,
            quad_order, potential_kind, source_extra_kwargs or {},
            kernel_extra_kwargs, self_extra_kwargs, list1_extra_kwargs,
            *args, **kwargs,
        )


class FPNDFMMLibExpansionWrangler(
    _FPNDWranglerBase, FMMLibBatchedStagesMixin, FMMLibExpansionWrangler,
):
    """Volume FMM expansion wrangler using :mod:`pyfmmlib` for the far field."""

    def __init__(
        self, tree_indep: Any, queue: Any, tree: Any, near_field_table: Any,
        dtype: Any, fmm_level_to_order: Any, quad_order: int,
        potential_kind: int = 1, source_extra_kwargs: Any = None,
        kernel_extra_kwargs: Any = None, self_extra_kwargs: Any = None,
        list1_extra_kwargs: Any = None, *args: Any,
        list4_upsampling: Any = None, pde_conforming: Any = "auto", **kwargs: Any,
    ) -> None:
        _ = args
        self.tree_indep, self.queue, self.device_tree = tree_indep, queue, tree
        self.dtype, self.quad_order, self.potential_kind = (
            dtype, quad_order, potential_kind
        )
        self._l2p_layout_cache: dict[tuple[Any, ...], bool] = {}
        outputs, src_derivs, k_names = [], [], []
        for knl in self.tree_indep.target_kernels:
            if self.is_supported_helmknl(knl):
                outputs.append(())
                no_td = knl
            elif isinstance(knl, AxisTargetDerivative) and self.is_supported_helmknl(
                knl.inner_kernel
            ):
                outputs.append((knl.axis,))
                no_td = knl.inner_kernel
            else:
                raise ValueError("only 2/3D Laplace/Helmholtz kernels and derivs")
            src_derivs.append(
                no_td.dir_vec_name
                if isinstance(no_td, DirectionalSourceDerivative) else None
            )
            bk = knl.get_base_kernel()
            k_names.append(
                bk.helmholtz_k_name if isinstance(bk, HelmholtzKernel) else None
            )
        self.outputs = outputs
        if not is_single_valued(src_derivs) or not is_single_valued(k_names):
            raise ValueError("mismatched source-derivative or Helmholtz parameters")
        if "traversal" not in kwargs or not callable(fmm_level_to_order):
            raise TypeError("FMMLib wrangler requires traversal and level_to_order")

        self.source_extra_kwargs = source_extra_kwargs or {}
        self.kernel_extra_kwargs = kernel_extra_kwargs or {}
        self.self_extra_kwargs = self_extra_kwargs or {}
        self._init_nearfield_and_list4(
            near_field_table=near_field_table, tree=tree,
            traversal=kwargs["traversal"], queue=queue,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            list1_extra_kwargs=list1_extra_kwargs,
            list4_upsampling=list4_upsampling, assemble_mixed_screened=False,
        )
        hk = 0 if k_names[0] is None else kernel_extra_kwargs[k_names[0]]
        dip = (
            np.array(
                [d.get(queue=queue) for d in source_extra_kwargs[src_derivs[0]]],
                order="F",
            )
            if src_derivs[0] is not None else None
        )
        from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx

        self._fmmlib_actx = BoxtreeActx(queue)
        host_trav: Any = self._fmmlib_actx.to_numpy(kwargs["traversal"])
        rot = None
        if tree.dimensions == 3:
            from boxtree.pyfmmlib_integration import FMMLibRotationData

            rot = FMMLibRotationData(self._fmmlib_actx, host_trav)

        def _order_fn(tr: Any, lev: int) -> Any:
            knl = (
                LaplaceKernel(tr.dimensions)
                if hk == 0 else HelmholtzKernel(tr.dimensions)
            )
            return fmm_level_to_order(
                knl, frozenset() if hk == 0 else frozenset([("k", hk)]), tr, lev
            )

        FMMLibExpansionWrangler.__init__(
            self, tree_indep, host_trav, helmholtz_k=hk, dipole_vec=dip,
            dipoles_already_reordered=True, fmm_level_to_order=_order_fn,
            rotation_data=rot,
        )
        from volumential.fmm.pde_conforming.engine import FMMLibPDEConformingEngine

        self._init_pde_conforming(
            pde_conforming, FMMLibPDEConformingEngine, backend_label="FMMLib"
        )

    def _map_components(self, arr: FMMArray, fn: Any) -> FMMArray:
        return (
            obj_array_1d([fn(c) for c in arr])
            if isinstance(arr, np.ndarray) and arr.dtype == object else fn(arr)
        )

    def _delegate(self, name: str, *args: Any) -> StageResult:
        return getattr(FMMLibExpansionWrangler, name)(
            self, self._fmmlib_actx, *args
        ), None

    def validate_source_fields(self, n_fields: int, *, list1_only: bool) -> None:
        """Reject multi-field sources for FMMLib wranglers."""
        _ = list1_only
        if n_fields > 1:
            raise NotImplementedError("multiple source fields unsupported in FMMLib")

    def prepare_driver_inputs(
        self, traversal: Any, src_weights: FMMArray, src_func: FMMArray, queue: Any
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Transfer traversal and source arrays to host NumPy for FMMLib."""
        if queue is None:
            raise TypeError("unable to infer command queue for FMMLib wrangler")
        if hasattr(traversal, "get"):
            traversal = traversal.get(queue)
        else:
            from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx

            traversal = BoxtreeActx(queue).to_numpy(traversal)
        if isinstance(src_weights[0], cla.Array):
            src_weights = obj_array_1d([sw.get(queue) for sw in src_weights])
        if isinstance(src_func[0], cla.Array):
            src_func = obj_array_1d([sf.get(queue) for sf in src_func])
        return traversal, src_weights, src_func, queue

    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Convert direct P2P outputs for :meth:`finalize_potentials`."""
        inv_s = 1.0 / self.get_scale_factor()
        comps = [
            (c.get(self.queue) if isinstance(c, cla.Array) else np.asarray(c))
            * inv_s
            for c in p2p_out
        ]
        return comps[0] if len(comps) == 1 else obj_array_1d(comps)

    def get_scale_factor(self) -> float:
        """Return the factor bringing pyfmmlib's kernel normalization to sumpy's."""
        key = (self.tree_indep.eqn_letter, self.dim)
        if key not in _SCALE_FACTORS:
            raise NotImplementedError(f"scale factor for pyfmmlib {key}")
        return _SCALE_FACTORS[key]

    def multipole_expansion_zeros(self) -> FMMArray:
        """Return zeroed multipole-expansion storage for every box."""
        return FMMLibExpansionWrangler.multipole_expansion_zeros(self)

    def local_expansion_zeros(self) -> FMMArray:
        """Return zeroed local-expansion storage for every box."""
        return FMMLibExpansionWrangler.local_expansion_zeros(self)

    def output_zeros(self) -> FMMArray:
        """Return zeroed potential storage for every target."""
        comps = [
            np.zeros(self.tree.ntargets, self.tree_indep.dtype)
            for _ in self.outputs
        ]
        return comps[0] if len(comps) == 1 else obj_array_1d(comps)

    def add_potgrad_onto_output(
        self, output: Any, output_slice: Any, pot: Any, grad: Any
    ) -> None:
        """Select requested scalar/gradient components in target-kernel order."""
        arrs = [output] if len(self.outputs) == 1 else output
        for axes, values in zip(self.outputs, arrs, strict=True):
            values[output_slice] += (
                (grad[axes[0]] if np.ndim(grad) else grad) if axes else pot
            )

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Return *source_array*, given in user order, in tree source order."""
        return FMMLibExpansionWrangler.reorder_sources(self, source_array)

    def reorder_targets(self, target_array: FMMArray) -> FMMArray:
        """Return *target_array* permuted by the tree's target ordering."""
        if not hasattr(self.tree, "user_target_ids"):
            self.tree.user_target_ids = inverse_id_map(
                self.queue, self.tree.sorted_target_ids
            )
        return target_array[self.tree.user_target_ids]

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Return *potentials*, given in tree order, in user target order."""
        return self._map_components(
            potentials, lambda c: FMMLibExpansionWrangler.reorder_potentials(self, c)
        )

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Apply pyfmmlib's global scaling to reordered *potentials*."""
        return self._map_components(
            potentials,
            lambda c: FMMLibExpansionWrangler.finalize_potentials(
                self, self._fmmlib_actx, c
            ),
        )

    def form_multipoles(
        self, level_starts: BoxIndexArray, source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M via PDE-conforming modal P2M or the batched pyfmmlib path."""
        if self._pde_matches_traversal(
            (level_starts, self.traversal.level_start_source_box_nrs),
            (source_boxes, self.traversal.source_boxes),
        ):
            assert self._pde_conforming_engine is not None
            return self._pde_conforming_engine.form_multipoles(
                level_starts, source_boxes, src_weights
            )
        if (imany := self._get_batched_formmp_routine()) is not None:
            return self._form_multipoles_batched(
                imany, level_starts, source_boxes, src_weights
            ), None
        return self._delegate(
            "form_multipoles", level_starts, source_boxes, src_weights
        )

    def coarsen_multipoles(self, *args: Any) -> StageResult:
        """M2M: accumulate child multipole expansions into their parents."""
        return self._delegate("coarsen_multipoles", *args)

    def eval_direct_single_out_kernel(
        self, out_pot: FMMArray, out_kernel: Any, target_boxes: BoxIndexArray,
        nbr_starts: BoxIndexArray, nbr_lists: BoxIndexArray, mode_coefs: FMMArray,
    ) -> tuple[FMMArray, object]:
        """Near-field (List 1) contribution to *out_pot* for one target kernel."""
        is_dev = isinstance(out_pot, cla.Array)

        def to_dev(a: Any) -> Any:
            return (
                a if isinstance(a, cla.Array)
                else cla.to_device(self.queue, np.ascontiguousarray(a))
            )

        out_dev = to_dev(out_pot)
        res, evt = apply_list1_tables(
            self, queue=self.queue, tree=self.device_tree, out_pot=out_dev,
            out_kernel=out_kernel,
            near_field_tables=self.near_field_table[repr(out_kernel)],
            list1_extra_kwargs=self.list1_extra_kwargs,
            table_root_extent=self.root_table_source_box_extent,
            table_starting_level=self.table_starting_level,
            target_boxes=to_dev(target_boxes),
            neighbor_source_boxes_starts=to_dev(nbr_starts),
            neighbor_source_boxes_lists=to_dev(nbr_lists),
            mode_coefs=to_dev(mode_coefs),
        )
        if is_dev:
            assert res is out_dev
            res.finish()
            return out_dev / self.get_scale_factor(), evt
        return res.get(self.queue) / self.get_scale_factor(), evt

    def eval_direct(
        self, target_boxes: BoxIndexArray, nbr_starts: BoxIndexArray,
        nbr_lists: BoxIndexArray, mode_coefs: FMMArray,
    ) -> StageResult:
        """Near-field stage: PDE-conforming compressed List 1 or table pass."""
        tr = self.traversal
        if self._pde_matches_traversal(
            (target_boxes, tr.target_boxes),
            (nbr_starts, tr.neighbor_source_boxes_starts),
            (nbr_lists, tr.neighbor_source_boxes_lists),
        ):
            assert self._pde_conforming_engine is not None
            return self._pde_conforming_engine.eval_direct(
                mode_coefs, defer_decode=bool(self._pde_defer_list1_decode)
            )
        pot: Any = self.output_zeros()
        pot = pot if pot.dtype == object else obj_array_1d([pot])
        events = []
        for i, knl in enumerate(self.tree_indep.target_kernels):
            pot[i], evt = self.eval_direct_single_out_kernel(
                pot[i], knl, target_boxes, nbr_starts, nbr_lists, mode_coefs
            )
            events.append(evt)
        for out_pot in pot:
            if isinstance(out_pot, cla.Array):
                out_pot.finish()
        return (pot[0] if len(pot) == 1 else pot), SumpyTimingFuture(
            self.queue, events
        )

    def multipole_to_local(self, *args: Any) -> StageResult:
        """M2L: translate List 2 multipole expansions into local expansions."""
        return self._delegate("multipole_to_local", *args)

    def eval_multipoles(self, *args: Any) -> StageResult:
        """M2P: evaluate List 3 multipole expansions at targets."""
        return self._delegate("eval_multipoles", *args)

    def form_locals(
        self, level_starts: BoxIndexArray, tgt_boxes: BoxIndexArray,
        starts: BoxIndexArray, lists: BoxIndexArray, src_weights: FMMArray,
    ) -> StageResult:
        """P2L: form local expansions from List 4 sources."""
        if len(lists) == 0:
            self._last_stage_zero = True
            return (
                None if getattr(self, "_driver_skip_empty_stage_alloc", False)
                else self.local_expansion_zeros()
            ), None
        self._last_stage_zero = False
        upsampled = self._get_list4_upsampled_sources(lists, np.asarray)
        if upsampled is None:
            return self._delegate(
                "form_locals", level_starts, tgt_boxes, starts, lists, src_weights
            )
        (weights,) = src_weights
        local_exps = self.local_expansion_zeros()
        formta = self.tree_indep.get_routine("%ddformta", suffix="_imany")
        srcs, src_offs = (
            np.asfortranarray(upsampled.sources), upsampled.box_source_starts[lists]
        )
        nsrcs, centers = (
            upsampled.box_source_counts_nonchild,
            self._get_single_box_centers_array(),
        )
        charge = upsampled.upsample(weights)
        for lev in range(self.tree.nlevels):
            lo, hi = level_starts[lev : lev + 2]
            if lo == hi:
                continue
            tgt_st, tgt_v = self.local_expansions_view(local_exps, lev)
            tgt_arr: Any = tgt_v
            c_offs, s_st = tgt_boxes[lo:hi], starts[lo : 1 + hi]
            ier, expn = formta(
                rscale=self.level_to_rscale(lev), sources=srcs,
                sources_offsets=src_offs, sources_starts=s_st, nsources=nsrcs,
                nsources_starts=s_st, nsources_offsets=lists, centers=centers,
                centers_offsets=c_offs, nterms=self.level_orders[lev],
                charge=charge, charge_starts=s_st, charge_offsets=src_offs,
                **self.kernel_kwargs,
            )
            _check_imany_ier(ier, "formta")
            tgt_arr[c_offs - tgt_st] = expn.T
        return local_exps, None

    def refine_locals(self, *args: Any) -> StageResult:
        """L2L: push each parent's local expansion down to its children."""
        return self._delegate("refine_locals", *args)

    def eval_locals(
        self, level_starts: BoxIndexArray, target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2P via PDE-conforming modal L2P or the batched GEMM path."""
        if self._pde_matches_traversal(
            (level_starts, self.traversal.level_start_target_box_nrs),
            (target_boxes, self.traversal.target_boxes),
        ):
            assert self._pde_conforming_engine is not None
            return self._pde_conforming_engine.eval_locals(
                level_starts, target_boxes, local_exps
            )
        if self._gemm_l2p_supported():
            return self._eval_locals_gemm(level_starts, target_boxes, local_exps), None
        return self._delegate("eval_locals", level_starts, target_boxes, local_exps)

    def eval_direct_p2p(self, *args: Any) -> StageResult:
        """Evaluate near-field interactions directly via pyfmmlib P2P."""
        return self._delegate("eval_direct", *args)

    @staticmethod
    def is_supported_helmknl(knl: Any) -> bool:
        """Return whether pyfmmlib covers *knl* (2D/3D Laplace or Helmholtz)."""
        if isinstance(knl, DirectionalSourceDerivative):
            knl = knl.inner_kernel
        return isinstance(knl, (LaplaceKernel, HelmholtzKernel)) and knl.dim in (2, 3)


__all__ = [
    "FMMLibBatchedStagesMixin",
    "FPNDFMMLibExpansionWrangler",
    "FPNDFMMLibTreeIndependentDataForWrangler",
]
