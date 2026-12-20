# SPDX-License-Identifier: MIT
"""The :mod:`pyfmmlib`-based ``fpnd`` expansion wrangler and batched stages.

Uses :mod:`boxtree.pyfmmlib_integration` for the far field (2D/3D Laplace and
Helmholtz) with optional batched P2M (``*formmp_imany``), GEMM L2P, List 4
upsampling, and PDE-conforming leaf acceleration.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array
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


# {{{ Batched P2M and GEMM L2P mixin


class FMMLibBatchedStagesMixin:
    """Batched P2M and GEMM-based L2P mixed into :class:`FPNDFMMLibExpansionWrangler`."""

    _L2P_OFFSET_RTOL = 1e-12

    def _get_batched_formmp_routine(self):
        """Return ``{l,h}{2,3}dformmp_imany`` from :mod:`pyfmmlib`, or ``None``."""
        if self.use_dipoles or self.dim not in (2, 3):
            return None
        eqn_letter = self.tree_indep.eqn_letter
        if eqn_letter not in ("l", "h"):
            return None
        import pyfmmlib

        return getattr(pyfmmlib, f"{eqn_letter}{self.dim}dformmp_imany", None)

    def _form_multipoles_batched(
        self,
        formmp_imany,
        level_start_source_box_nrs,
        source_boxes,
        src_weights,
    ):
        """Evaluate P2M with one batched Fortran call per active level."""
        (src_weights,) = src_weights
        tree = self.tree
        mpoles = self.multipole_expansion_zeros()
        charge = np.ascontiguousarray(src_weights, dtype=np.complex128)
        all_sources = self._get_single_sources_array()
        all_centers = self._get_single_box_centers_array()

        for lev in range(tree.nlevels):
            start, stop = level_start_source_box_nrs[lev : lev + 2]
            if start == stop:
                continue
            boxes = np.asarray(source_boxes[start:stop])
            counts = tree.box_source_counts_nonchild[boxes]
            nonempty = counts > 0
            boxes = boxes[nonempty]
            counts = counts[nonempty]
            nboxes = len(boxes)
            if nboxes == 0:
                continue

            level_start_ibox, mpoles_view = self.multipole_expansions_view(
                mpoles, lev
            )
            rscale = self.level_to_rscale(lev)
            nterms = self.level_orders[lev]

            seg_starts = np.arange(nboxes + 1, dtype=np.int32)
            box_offsets = np.asarray(
                tree.box_source_starts[boxes], dtype=np.int32
            )
            count_offsets = np.arange(nboxes, dtype=np.int32)
            center_offsets = np.asarray(boxes, dtype=np.int32)

            ier, expn = formmp_imany(
                **self.kernel_kwargs,
                rscale=rscale,
                sources=all_sources,
                sources_offsets=box_offsets,
                sources_starts=seg_starts,
                charge=charge,
                charge_offsets=box_offsets,
                charge_starts=seg_starts,
                nsources=np.asarray(counts, dtype=np.int32),
                nsources_offsets=count_offsets,
                nsources_starts=seg_starts,
                centers=all_centers,
                centers_offsets=center_offsets,
                nterms=nterms,
            )
            if (np.asarray(ier) != 0).any():
                raise RuntimeError(
                    f"formmp_imany failed with nonzero ier "
                    f"on level {lev} ({nboxes} boxes)"
                )
            mpoles_view[boxes - level_start_ibox] = expn.T

        return mpoles

    def _gemm_l2p_supported(self) -> bool:
        """Return whether GEMM-based L2P applies to this wrangler."""
        return (
            not self.tree_indep.ifgrad
            and self.dim in (2, 3)
            and self.tree_indep.eqn_letter in ("l", "h")
        )

    def _l2p_reference_offsets(self, lev, target_boxes_of_level):
        """Return ``(ref_ibox, ref_offsets)`` for the first nonempty box on *lev*."""
        for tgt_ibox in target_boxes_of_level:
            pslice = self._get_target_slice(tgt_ibox)
            if pslice.stop - pslice.start == 0:
                continue
            offsets = (
                self._get_targets(pslice)
                - self.tree.box_centers[:, tgt_ibox].reshape(-1, 1)
            )
            return tgt_ibox, offsets
        return None, None

    def _l2p_level_layout_ok(self, lev, boxes, counts, ref_offsets):
        """Verify every target box on *lev* shares *ref_offsets* relative to its center."""
        nref = ref_offsets.shape[1]
        if not (counts == nref).all():
            return False
        boxes = np.ascontiguousarray(boxes)
        cache = getattr(self, "_l2p_layout_cache", None)
        cache_key = None
        if cache is not None:
            cache_key = (
                int(lev),
                boxes.shape,
                boxes.dtype.str,
                hashlib.sha1(boxes.tobytes()).hexdigest(),
                int(nref),
            )
            cached = cache.get(cache_key)
            if cached is not None:
                return cached
        box_size = self.tree.root_extent * 2.0 ** (-lev)
        tol = self._L2P_OFFSET_RTOL * box_size
        starts = np.asarray(self.box_target_starts())[boxes]
        index = starts[:, np.newaxis] + np.arange(nref)[np.newaxis, :]
        targets = self._get_targets(slice(None))
        offsets = (
            targets[:, index]
            - self.tree.box_centers[:, boxes][:, :, np.newaxis]
        )
        ok = bool(
            np.abs(offsets - ref_offsets[:, np.newaxis, :]).max() < tol
        )
        if cache is not None and cache_key is not None:
            cache[cache_key] = ok
        return ok

    @memoize_method
    def _l2p_matrix(self, lev, ref_ibox):
        """Build dense L2P evaluation matrix ``(ntargets_per_box, ncoefs)`` for *lev*."""
        pslice = self._get_target_slice(ref_ibox)
        ref_offsets = (
            self._get_targets(pslice)
            - self.tree.box_centers[:, ref_ibox].reshape(-1, 1)
        )
        taeval = self.tree_indep.get_expn_eval_routine("ta")
        rscale = self.level_to_rscale(lev)
        expn_shape = self.expansion_shape(self.level_orders[lev])
        ncoefs = int(np.prod(expn_shape))
        ntargets = ref_offsets.shape[1]
        center = np.zeros(self.dim)

        mat = np.zeros((ntargets, ncoefs), dtype=np.complex128)
        unit = np.zeros(expn_shape, dtype=np.complex128)
        for j in range(ncoefs):
            unit.flat[j] = 1
            pot, _grad = taeval(
                rscale=rscale,
                center=center,
                expn=unit.T,
                ztarg=ref_offsets,
                **self.kernel_kwargs,
            )
            mat[:, j] = pot
            unit.flat[j] = 0
        return mat

    def _eval_locals_level_reference(
        self, lev, boxes, local_exps_view, level_start_ibox, output
    ):
        """Per-box scalar L2P reference loop for one level."""
        taeval = self.tree_indep.get_expn_eval_routine("ta")
        rscale = self.level_to_rscale(lev)
        for tgt_ibox in boxes:
            tgt_pslice = self._get_target_slice(tgt_ibox)
            if tgt_pslice.stop - tgt_pslice.start == 0:
                continue
            tmp_pot, _tmp_grad = taeval(
                rscale=rscale,
                center=self.tree.box_centers[:, tgt_ibox],
                expn=local_exps_view[tgt_ibox - level_start_ibox].T,
                ztarg=self._get_targets(tgt_pslice),
                **self.kernel_kwargs,
            )
            output[tgt_pslice] += tmp_pot

    def _eval_locals_gemm(
        self, level_start_target_box_nrs, target_boxes, local_exps
    ):
        """GEMM-accelerated per-level L2P with automatic fallback for non-uniform boxes."""
        if not hasattr(self, "_l2p_layout_cache"):
            self._l2p_layout_cache = {}
        output = FMMLibExpansionWrangler.output_zeros(self)
        for lev in range(self.tree.nlevels):
            start, stop = level_start_target_box_nrs[lev : lev + 2]
            if start == stop:
                continue
            level_start_ibox, local_exps_view = self.local_expansions_view(
                local_exps, lev
            )
            boxes = np.asarray(target_boxes[start:stop])
            counts = self.box_target_counts_nonchild()[boxes]
            nonempty = counts > 0
            boxes_ne = boxes[nonempty]
            counts_ne = counts[nonempty]
            if len(boxes_ne) == 0:
                continue

            ref_ibox, ref_offsets = self._l2p_reference_offsets(lev, boxes_ne)
            if not self._l2p_level_layout_ok(
                lev, boxes_ne, counts_ne, ref_offsets
            ):
                logger.warning(
                    "eval_locals: target-node layout is not uniform on "
                    "level %d; falling back to per-box L2P for this level",
                    lev,
                )
                self._eval_locals_level_reference(
                    lev, boxes_ne, local_exps_view, level_start_ibox, output
                )
                continue

            mat = self._l2p_matrix(lev, ref_ibox)
            nboxes = len(boxes_ne)
            exps = local_exps_view[boxes_ne - level_start_ibox].reshape(
                nboxes, -1
            )
            pots = exps @ mat.T
            nref = ref_offsets.shape[1]
            box_target_starts = self.box_target_starts()
            flat_idx = (
                box_target_starts[boxes_ne][:, None] + np.arange(nref)[None, :]
            ).ravel()
            output[flat_idx] += pots.ravel()

        return output


# }}}


# {{{ Tree-independent data and FMMLib expansion wrangler


class FPNDFMMLibTreeIndependentDataForWrangler(
    TreeIndependentDataForWranglerInterface,
    FMMLibTreeIndependentDataForWrangler,
):
    """Tree-independent state for :class:`FPNDFMMLibExpansionWrangler`.

    Accepts the same constructor signature as
    :class:`~volumential.fmm.sumpy.FPNDSumpyTreeIndependentDataForWrangler`
    so the two backends can be swapped cleanly.
    """

    def __init__(
        self,
        cl_context,
        multipole_expansion_factory,
        local_expansion_factory,
        target_kernels,
        exclude_self=True,
        *args,
        **kwargs,
    ):
        self.cl_context = cl_context
        self.multipole_expansion_factory = multipole_expansion_factory
        self.local_expansion_factory = local_expansion_factory
        self.target_kernels = target_kernels
        self.exclude_self = True

        base_kernels = [kernel.get_base_kernel() for kernel in target_kernels]
        if not base_kernels:
            raise ValueError("target_kernels must not be empty")
        if not all(type(kernel) is type(base_kernels[0]) for kernel in base_kernels):
            raise ValueError("FMMLib target kernels must share one base kernel type")

        base_kernel = base_kernels[0]
        if isinstance(base_kernel, LaplaceKernel):
            fmmlib_kernel = FMMLibKernel.LAPLACE
        elif isinstance(base_kernel, HelmholtzKernel):
            fmmlib_kernel = FMMLibKernel.HELMHOLTZ
        else:
            raise ValueError("FMMLib supports only Laplace and Helmholtz kernels")

        ifgrad = any(
            isinstance(kernel, AxisTargetDerivative)
            for kernel in target_kernels
        )
        FMMLibTreeIndependentDataForWrangler.__init__(
            self,
            base_kernel.dim,
            fmmlib_kernel,
            ifgrad=ifgrad,
        )

    def get_routine(self, name: str, suffix: str = ""):
        """Return a pyfmmlib routine, wrapping 3D Helmholtz dipole P2M for box-center safety."""
        routine = super().get_routine(name, suffix)
        if (self.eqn_letter, self.dim, name, suffix) not in (
            ("h", 3, "%ddformmp_dp", ""),
            ("h", 3, "%ddformmp_dp", "_imany"),
        ):
            return routine

        def form_dipole_multipoles(*, nterms, **kwargs):
            ier, coefficients = routine(nterms=nterms + 1, **kwargs)
            return ier, coefficients[:-1, 1:-1, ...]

        return form_dipole_multipoles

    def get_expn_eval_routine(self, expn_kind: str):
        """Return a pyfmmlib evaluator, guarding 3D Helmholtz L2P gradients at box centers."""
        evaluate = super().get_expn_eval_routine(expn_kind)
        if (self.eqn_letter, self.dim, expn_kind, self.ifgrad) != (
            "h",
            3,
            "ta",
            True,
        ):
            return evaluate

        def evaluate_local(*, center, expn, ztarg, zk, rscale):
            at_center = np.all(ztarg == center[:, None], axis=0)
            kwargs = {
                "center": center,
                "expn": expn,
                "zk": zk,
                "rscale": rscale,
            }
            if not np.any(at_center):
                return evaluate(ztarg=ztarg, **kwargs)

            p = expn.shape[0] - 1
            potential = np.full(ztarg.shape[1], expn[0, p], dtype=complex)
            gradient = np.zeros(ztarg.shape, dtype=complex)
            if p:
                minus, axial, plus = expn[1, p - 1 : p + 2]
                factor = zk / (np.sqrt(6) * rscale)
                gradient[:, at_center] = factor * np.array(
                    [-(minus + plus), 1j * (minus - plus), np.sqrt(2) * axial]
                )[:, None]
            off_center = ~at_center
            if np.any(off_center):
                potential[off_center], gradient[:, off_center] = evaluate(
                    ztarg=ztarg[:, off_center], **kwargs
                )
            return potential, gradient

        return evaluate_local

    def get_wrangler(
        self,
        queue,
        tree,
        dtype,
        fmm_level_to_order,
        near_field_table,
        quad_order,
        potential_kind=1,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        self_extra_kwargs=None,
        list1_extra_kwargs=None,
        *args,
        **kwargs,
    ) -> FPNDFMMLibExpansionWrangler:
        """Build a queue-bound :class:`FPNDFMMLibExpansionWrangler` for *tree*."""
        if source_extra_kwargs is None:
            source_extra_kwargs = {}

        return FPNDFMMLibExpansionWrangler(
            self,
            queue,
            tree,
            near_field_table,
            dtype,
            fmm_level_to_order,
            quad_order,
            potential_kind,
            source_extra_kwargs,
            kernel_extra_kwargs,
            self_extra_kwargs,
            list1_extra_kwargs,
            *args,
            **kwargs,
        )


class FPNDFMMLibExpansionWrangler(
    _FPNDWranglerBase,
    FMMLibBatchedStagesMixin,
    FMMLibExpansionWrangler,
):
    """Volume FMM expansion wrangler using :mod:`pyfmmlib` for the far field
    and precomputed interaction tables for List 1 near-field interactions.
    """

    def __init__(
        self,
        tree_indep,
        queue,
        tree,
        near_field_table,
        dtype,
        fmm_level_to_order,
        quad_order,
        potential_kind=1,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        self_extra_kwargs=None,
        list1_extra_kwargs=None,
        *args,
        list4_upsampling=None,
        pde_conforming="auto",
        **kwargs,
    ):
        self.tree_indep = tree_indep
        self.queue = queue
        self.device_tree = tree
        self.dtype = dtype
        self.quad_order = quad_order
        self.potential_kind = potential_kind
        self._l2p_layout_cache: dict[tuple[Any, ...], bool] = {}

        outputs = []
        source_deriv_names = []
        k_names = []
        for out_knl in self.tree_indep.target_kernels:
            if self.is_supported_helmknl(out_knl):
                outputs.append(())
                no_target_deriv_knl = out_knl
            elif isinstance(
                out_knl, AxisTargetDerivative
            ) and self.is_supported_helmknl(out_knl.inner_kernel):
                outputs.append((out_knl.axis,))
                no_target_deriv_knl = out_knl.inner_kernel
            else:
                raise ValueError(
                    "only the 2/3D Laplace and Helmholtz kernel "
                    "and their derivatives are supported"
                )

            source_deriv_names.append(
                no_target_deriv_knl.dir_vec_name
                if isinstance(no_target_deriv_knl, DirectionalSourceDerivative)
                else None
            )
            base_knl = out_knl.get_base_kernel()
            k_names.append(
                base_knl.helmholtz_k_name
                if isinstance(base_knl, HelmholtzKernel)
                else None
            )

        self.outputs = outputs
        if not is_single_valued(source_deriv_names):
            raise ValueError(
                "not all kernels passed are the same in "
                "whether they represent a source derivative"
            )
        source_deriv_name = source_deriv_names[0]

        if not is_single_valued(k_names):
            raise ValueError(
                "not all kernels passed have the same Helmholtz parameter"
            )
        k_name = k_names[0]
        helmholtz_k = 0 if k_name is None else kernel_extra_kwargs[k_name]

        if "traversal" not in kwargs:
            raise TypeError("FMMLib wrangler requires traversal")

        self.source_extra_kwargs = source_extra_kwargs or {}
        self.kernel_extra_kwargs = kernel_extra_kwargs or {}
        self.self_extra_kwargs = self_extra_kwargs or {}

        self._init_nearfield_and_list4(
            near_field_table=near_field_table,
            tree=tree,
            traversal=kwargs["traversal"],
            queue=queue,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            list1_extra_kwargs=list1_extra_kwargs,
            list4_upsampling=list4_upsampling,
            assemble_mixed_screened=False,
        )

        if not callable(fmm_level_to_order):
            raise TypeError("fmm_level_to_order not passed")

        dipole_vec = None
        if source_deriv_name is not None:
            dipole_vec = np.array(
                [
                    d_i.get(queue=queue)
                    for d_i in source_extra_kwargs[source_deriv_name]
                ],
                order="F",
            )

        def inner_fmm_level_to_nterms(tree, level):
            if helmholtz_k == 0:
                return fmm_level_to_order(
                    LaplaceKernel(tree.dimensions), frozenset(), tree, level
                )
            return fmm_level_to_order(
                HelmholtzKernel(tree.dimensions),
                frozenset([("k", helmholtz_k)]),
                tree,
                level,
            )

        from boxtree.array_context import (
            PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
        )

        self._fmmlib_actx = BoxtreePyOpenCLArrayContext(queue)
        host_traversal = self._fmmlib_actx.to_numpy(kwargs["traversal"])

        rotation_data = None
        if tree.dimensions == 3:
            from boxtree.pyfmmlib_integration import FMMLibRotationData

            rotation_data = FMMLibRotationData(
                self._fmmlib_actx, host_traversal
            )

        FMMLibExpansionWrangler.__init__(
            self,
            tree_indep,
            host_traversal,
            helmholtz_k=helmholtz_k,
            dipole_vec=dipole_vec,
            dipoles_already_reordered=True,
            fmm_level_to_order=inner_fmm_level_to_nterms,
            rotation_data=rotation_data,
        )

        from volumential.fmm.pde_conforming.engine import (
            FMMLibPDEConformingEngine,
        )

        self._init_pde_conforming(
            pde_conforming, FMMLibPDEConformingEngine, backend_label="FMMLib"
        )

    @staticmethod
    def _matches_traversal_array(arr, ref) -> bool:
        if arr is ref:
            return True
        arr_np = np.asarray(arr)
        ref_np = np.asarray(ref)
        return arr_np.shape == ref_np.shape and bool(
            np.array_equal(arr_np, ref_np)
        )

    # --- Driver protocol hooks ---

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool
    ) -> None:
        """Reject multi-field sources for FMMLib wranglers."""
        _ = list1_only
        if n_fields > 1:
            raise NotImplementedError(
                "multiple source fields are not supported with FMMLib wranglers"
            )

    def prepare_driver_inputs(
        self,
        traversal: Any,
        src_weights: FMMArray,
        src_func: FMMArray,
        queue: Any,
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Transfer traversal and source arrays to host NumPy for FMMLib."""
        if queue is None:
            raise TypeError("unable to infer command queue for FMMLib wrangler")
        if hasattr(traversal, "get"):
            traversal = traversal.get(queue)
        else:
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )

            traversal = BoxtreePyOpenCLArrayContext(queue).to_numpy(traversal)
        if isinstance(src_weights[0], cl.array.Array):
            src_weights = obj_array_1d([sw.get(queue) for sw in src_weights])
        if isinstance(src_func[0], cl.array.Array):
            src_func = obj_array_1d([sf.get(queue) for sf in src_func])
        return traversal, src_weights, src_func, queue

    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Convert direct P2P outputs to host arrays scaled for :meth:`finalize_potentials`."""
        inv_scale = 1.0 / self.get_scale_factor()
        comps = [
            (
                comp.get(self.queue)
                if isinstance(comp, cl.array.Array)
                else np.asarray(comp)
            )
            * inv_scale
            for comp in p2p_out
        ]
        return comps[0] if len(comps) == 1 else obj_array_1d(comps)

    # --- Normalization & data vector utilities ---

    def get_scale_factor(self) -> float:
        """Return the factor bringing pyfmmlib's kernel normalization to sumpy's."""
        factors = {
            ("l", 2): -1 / (2 * np.pi),
            ("h", 2): 1.0,
            ("l", 3): 1 / (4 * np.pi),
            ("h", 3): 1 / (4 * np.pi),
        }
        key = (self.tree_indep.eqn_letter, self.dim)
        if key not in factors:
            raise NotImplementedError(
                f"scale factor for pyfmmlib {key[0]} for {key[1]} dimensions"
            )
        return factors[key]

    def multipole_expansion_zeros(self) -> FMMArray:
        """Return zeroed multipole-expansion storage for every box."""
        return FMMLibExpansionWrangler.multipole_expansion_zeros(self)

    def local_expansion_zeros(self) -> FMMArray:
        """Return zeroed local-expansion storage for every box."""
        return FMMLibExpansionWrangler.local_expansion_zeros(self)

    def output_zeros(self) -> FMMArray:
        """Return zeroed potential storage for every target."""
        components = [
            np.zeros(self.tree.ntargets, self.tree_indep.dtype)
            for _ in self.outputs
        ]
        return components[0] if len(components) == 1 else obj_array_1d(components)

    def add_potgrad_onto_output(self, output, output_slice, pot, grad):
        """Select requested scalar/gradient components in target-kernel order."""
        component_arrays = [output] if len(self.outputs) == 1 else output
        for axes, values in zip(self.outputs, component_arrays, strict=True):
            if axes:
                values[output_slice] += grad[axes[0]] if np.ndim(grad) else grad
            else:
                values[output_slice] += pot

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
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            return obj_array_1d(
                [
                    FMMLibExpansionWrangler.reorder_potentials(self, comp)
                    for comp in potentials
                ]
            )
        return FMMLibExpansionWrangler.reorder_potentials(self, potentials)

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Apply pyfmmlib's global scaling to reordered *potentials*."""
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            return obj_array_1d(
                [
                    FMMLibExpansionWrangler.finalize_potentials(
                        self, self._fmmlib_actx, comp
                    )
                    for comp in potentials
                ]
            )
        return FMMLibExpansionWrangler.finalize_potentials(
            self, self._fmmlib_actx, potentials
        )

    # --- Upward pass ---

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M via PDE-conforming modal P2M or the batched pyfmmlib path."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and self._matches_traversal_array(
                level_start_source_box_nrs,
                self.traversal.level_start_source_box_nrs,
            )
            and self._matches_traversal_array(
                source_boxes, self.traversal.source_boxes
            )
        ):
            return self._pde_conforming_engine.form_multipoles(
                level_start_source_box_nrs, source_boxes, src_weights
            )
        formmp_imany = self._get_batched_formmp_routine()
        if formmp_imany is not None:
            result = self._form_multipoles_batched(
                formmp_imany,
                level_start_source_box_nrs,
                source_boxes,
                src_weights,
            )
        else:
            result = FMMLibExpansionWrangler.form_multipoles(
                self,
                self._fmmlib_actx,
                level_start_source_box_nrs,
                source_boxes,
                src_weights,
            )
        return result, None

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> StageResult:
        """M2M: accumulate child multipole expansions into their parents."""
        return (
            FMMLibExpansionWrangler.coarsen_multipoles(
                self,
                self._fmmlib_actx,
                level_start_source_parent_box_nrs,
                source_parent_boxes,
                mpoles,
            ),
            None,
        )

    # --- List 1 near-field evaluation ---

    def eval_direct_single_out_kernel(
        self,
        out_pot: FMMArray,
        out_kernel,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
    ) -> tuple[FMMArray, object]:
        """Near-field (List 1) contribution to *out_pot* for one target kernel."""
        tree = self.device_tree
        output_is_device = isinstance(out_pot, cl.array.Array)

        def to_dev(array):
            if isinstance(array, cl.array.Array):
                return array
            return cl.array.to_device(self.queue, np.ascontiguousarray(array))

        out_pot_dev = to_dev(out_pot)
        res, evt = apply_list1_tables(
            self,
            queue=self.queue,
            tree=tree,
            out_pot=out_pot_dev,
            out_kernel=out_kernel,
            near_field_tables=self.near_field_table[repr(out_kernel)],
            list1_extra_kwargs=self.list1_extra_kwargs,
            table_root_extent=self.root_table_source_box_extent,
            table_starting_level=self.table_starting_level,
            target_boxes=to_dev(target_boxes),
            neighbor_source_boxes_starts=to_dev(neighbor_source_boxes_starts),
            neighbor_source_boxes_lists=to_dev(neighbor_source_boxes_lists),
            mode_coefs=to_dev(mode_coefs),
        )

        if output_is_device:
            assert res is out_pot_dev
            res.finish()
            out_val = out_pot_dev
        else:
            out_val = res.get(self.queue)

        return out_val / self.get_scale_factor(), evt

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
    ) -> StageResult:
        """Near-field stage: PDE-conforming compressed List 1 or table-based pass."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and self._matches_traversal_array(
                target_boxes, self.traversal.target_boxes
            )
            and self._matches_traversal_array(
                neighbor_source_boxes_starts,
                self.traversal.neighbor_source_boxes_starts,
            )
            and self._matches_traversal_array(
                neighbor_source_boxes_lists,
                self.traversal.neighbor_source_boxes_lists,
            )
        ):
            return self._pde_conforming_engine.eval_direct(
                mode_coefs, defer_decode=bool(self._pde_defer_list1_decode)
            )
        pot = self.output_zeros()
        if pot.dtype != object:
            pot = obj_array_1d([pot])
        events = []
        for i, out_knl in enumerate(self.tree_indep.target_kernels):
            pot[i], evt = self.eval_direct_single_out_kernel(
                pot[i],
                out_knl,
                target_boxes,
                neighbor_source_boxes_starts,
                neighbor_source_boxes_lists,
                mode_coefs,
            )
            events.append(evt)

        for out_pot in pot:
            if isinstance(out_pot, cl.array.Array):
                out_pot.finish()
        if len(pot) == 1:
            pot = pot[0]
        return pot, SumpyTimingFuture(self.queue, events)

    # --- Downward pass ---

    def multipole_to_local(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        src_box_starts: BoxIndexArray,
        src_box_lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2L: translate List 2 multipole expansions into local expansions."""
        return (
            FMMLibExpansionWrangler.multipole_to_local(
                self,
                self._fmmlib_actx,
                level_start_target_box_nrs,
                target_boxes,
                src_box_starts,
                src_box_lists,
                mpole_exps,
            ),
            None,
        )

    def eval_multipoles(
        self,
        target_boxes_by_source_level: BoxIndexArray,
        source_boxes_by_level: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2P: evaluate List 3 multipole expansions at targets."""
        return (
            FMMLibExpansionWrangler.eval_multipoles(
                self,
                self._fmmlib_actx,
                target_boxes_by_source_level,
                source_boxes_by_level,
                mpole_exps,
            ),
            None,
        )

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2L: form local expansions from List 4 sources (with optional upsampling)."""
        if len(lists) == 0:
            self._last_stage_zero = True
            out = (
                None
                if getattr(self, "_driver_skip_empty_stage_alloc", False)
                else self.local_expansion_zeros()
            )
            return out, None
        self._last_stage_zero = False
        upsampled = self._get_list4_upsampled_sources(lists, np.asarray)
        if upsampled is None:
            result = FMMLibExpansionWrangler.form_locals(
                self,
                self._fmmlib_actx,
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                starts,
                lists,
                src_weights,
            )
            return result, None

        (weights,) = src_weights
        local_exps = self.local_expansion_zeros()
        formta = self.tree_indep.get_routine("%ddformta", suffix="_imany")

        sources = np.asfortranarray(upsampled.sources)
        sources_offsets = upsampled.box_source_starts[lists]
        nsources = upsampled.box_source_counts_nonchild
        centers = self._get_single_box_centers_array()
        charge = upsampled.upsample(weights)

        for lev in range(self.tree.nlevels):
            lev_start, lev_stop = level_start_target_or_target_parent_box_nrs[
                lev : lev + 2
            ]
            if lev_start == lev_stop:
                continue

            target_box_start, target_local_exps_view = (
                self.local_expansions_view(local_exps, lev)
            )
            centers_offsets = target_or_target_parent_boxes[lev_start:lev_stop]
            sources_starts = starts[lev_start : 1 + lev_stop]

            kwargs = dict(self.kernel_kwargs)
            kwargs["charge"] = charge
            kwargs["charge_starts"] = sources_starts
            kwargs["charge_offsets"] = sources_offsets

            ier, expn = formta(
                rscale=self.level_to_rscale(lev),
                sources=sources,
                sources_offsets=sources_offsets,
                sources_starts=sources_starts,
                nsources=nsources,
                nsources_starts=sources_starts,
                nsources_offsets=lists,
                centers=centers,
                centers_offsets=centers_offsets,
                nterms=self.level_orders[lev],
                **kwargs,
            )
            if ier.any():
                raise RuntimeError("formta failed")
            target_local_exps_view[centers_offsets - target_box_start] = expn.T

        return local_exps, None

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2L: push each parent's local expansion down to its children."""
        return (
            FMMLibExpansionWrangler.refine_locals(
                self,
                self._fmmlib_actx,
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                local_exps,
            ),
            None,
        )

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2P via PDE-conforming modal L2P or the batched GEMM path."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and self._matches_traversal_array(
                level_start_target_box_nrs,
                self.traversal.level_start_target_box_nrs,
            )
            and self._matches_traversal_array(
                target_boxes, self.traversal.target_boxes
            )
        ):
            return self._pde_conforming_engine.eval_locals(
                level_start_target_box_nrs, target_boxes, local_exps
            )
        if self._gemm_l2p_supported():
            result = self._eval_locals_gemm(
                level_start_target_box_nrs, target_boxes, local_exps
            )
        else:
            result = FMMLibExpansionWrangler.eval_locals(
                self,
                self._fmmlib_actx,
                level_start_target_box_nrs,
                target_boxes,
                local_exps,
            )
        return result, None

    def eval_direct_p2p(
        self,
        target_boxes: BoxIndexArray,
        source_box_starts: BoxIndexArray,
        source_box_lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Evaluate near-field interactions directly via pyfmmlib P2P."""
        return (
            FMMLibExpansionWrangler.eval_direct(
                self,
                self._fmmlib_actx,
                target_boxes,
                source_box_starts,
                source_box_lists,
                src_weights,
            ),
            None,
        )

    @staticmethod
    def is_supported_helmknl(knl) -> bool:
        """Return whether pyfmmlib covers *knl* (2D/3D Laplace or Helmholtz)."""
        if isinstance(knl, DirectionalSourceDerivative):
            knl = knl.inner_kernel
        return isinstance(knl, (LaplaceKernel, HelmholtzKernel)) and knl.dim in (
            2,
            3,
        )


# }}}


__all__ = [
    "FMMLibBatchedStagesMixin",
    "FPNDFMMLibExpansionWrangler",
    "FPNDFMMLibTreeIndependentDataForWrangler",
]
