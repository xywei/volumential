# SPDX-License-Identifier: MIT
"""The pyfmmlib-based fpnd expansion wrangler.

Same fpnd strategy as :mod:`volumential.wranglers.sumpy_backend`, but the
far field runs through :mod:`boxtree.pyfmmlib_integration`.  Restricted to
the Laplace and Helmholtz kernels that pyfmmlib supports.
"""

from collections import OrderedDict
import logging

import numpy as np

import pyopencl as cl
import pyopencl.array
from boxtree.pyfmmlib_integration import (
    FMMLibExpansionWrangler,
    FMMLibTreeIndependentDataForWrangler,
    Kernel as FMMLibKernel,
)
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.kernel import (
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
)

from volumential.expansion_wrangler_interface import (
    BoxIndexArray,
    ExpansionWranglerInterface,
    FMMArray,
    StageResult,
    TreeIndependentDataForWranglerInterface,
)
from volumential.wranglers.device_arrays import inverse_id_map
from volumential.wranglers.fmmlib_batched import FMMLibBatchedStagesMixin
from volumential.wranglers.list1_dispatch import apply_list1_tables
from volumential.wranglers.list4_upsampling import List4UpsamplingMixin
from volumential.wranglers.nearfield_cache import NearFieldPayloadCacheMixin
from volumential.wranglers.table_data import (
    normalize_near_field_tables,
    validate_near_field_tables,
)
from volumential.wranglers.timing import SumpyTimingFuture

logger = logging.getLogger(__name__)


class FPNDFMMLibTreeIndependentDataForWrangler(
    TreeIndependentDataForWranglerInterface,
    FMMLibTreeIndependentDataForWrangler,
):
    """Objects of this type serve as a place to keep the code needed
    for ExpansionWrangler if it is using fmmlib to perform multipole
    expansion and manipulations.

    The interface is augmented with unnecessary arguments acting as
    placeholders, such that it can be a drop-in replacement of sumpy
    backend.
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

        ifgrad = any(isinstance(kernel, AxisTargetDerivative)
                     for kernel in target_kernels)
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
                ("h", 3, "%ddformmp_dp", ""), ("h", 3, "%ddformmp_dp", "_imany")):
            return routine

        def form_dipole_multipoles(*, nterms, **kwargs):
            # At a box center, jfuns3d in pyfmmlib 2026.1 initializes j_0
            # through j_p, but h3dformmp0_dp also reads j_(p+1) when
            # forming degree p. Request one extra degree so the recurrence
            # gets defined Bessel values for every coefficient we retain.
            ier, coefficients = routine(nterms=nterms + 1, **kwargs)
            return ier, coefficients[:-1, 1:-1, ...]

        return form_dipole_multipoles

    def get_expn_eval_routine(self, expn_kind: str):
        """Return a pyfmmlib expansion evaluator, guarding 3D Helmholtz L2P gradients at box centers."""
        evaluate = super().get_expn_eval_routine(expn_kind)
        if (self.eqn_letter, self.dim, expn_kind, self.ifgrad) != ("h", 3, "ta", True):
            return evaluate

        def evaluate_local(*, center, expn, ztarg, zk, rscale):
            at_center = np.all(ztarg == center[:, None], axis=0)
            kwargs = {"center": center, "expn": expn, "zk": zk, "rscale": rscale}
            if not np.any(at_center):
                return evaluate(ztarg=ztarg, **kwargs)

            # The native L2P gradient uses the same uninitialized j_(p+1)
            # at zero. At the origin the potential depends only on Y_0^0,
            # and its gradient only on the three degree-one solid harmonics.
            p = expn.shape[0] - 1
            potential = np.full(ztarg.shape[1], expn[0, p], dtype=complex)
            gradient = np.zeros(ztarg.shape, dtype=complex)
            if p:
                minus, axial, plus = expn[1, p-1:p+2]
                factor = zk/(np.sqrt(6)*rscale)
                gradient[:, at_center] = factor * np.array([
                    -(minus + plus), 1j*(minus - plus), np.sqrt(2)*axial
                ])[:, None]
            off_center = ~at_center
            if np.any(off_center):
                potential[off_center], gradient[:, off_center] = evaluate(
                    ztarg=ztarg[:, off_center], **kwargs)
            return potential, gradient

        return evaluate_local

    def get_wrangler(
        self,
        queue,
        tree,
        dtype,
        fmm_level_to_order,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        *args,
        **kwargs,
    ) -> "FPNDFMMLibExpansionWrangler":
        """Build a queue-bound :class:`FPNDFMMLibExpansionWrangler` for *tree*."""
        if source_extra_kwargs is None:
            source_extra_kwargs = {}

        return FPNDFMMLibExpansionWrangler(
            self,
            queue,
            tree,
            dtype,
            fmm_level_to_order,
            source_extra_kwargs,
            kernel_extra_kwargs,
            *args,
            **kwargs,
        )


class FPNDFMMLibExpansionWrangler(
    ExpansionWranglerInterface,
    NearFieldPayloadCacheMixin,
    FMMLibBatchedStagesMixin,
    List4UpsamplingMixin,
    FMMLibExpansionWrangler,
):
    """This expansion wrangler uses "fpnd" strategy. That is, Far field is
    computed via Particle approximation and Near field is computed Directly.
    The FMM is performed using FMMLib backend.

    .. attribute:: source_extra_kwargs

        Keyword arguments to be passed to interactions that involve
        the source field.

    .. attribute:: kernel_extra_kwargs

        Keyword arguments to be passed to interactions that involve
        expansions, but not the source field.

    Much of this class is borrowed from pytential.qbx.fmmlib.

    ``list4_upsampling`` is as for
    :class:`~volumential.wranglers.sumpy_backend.FPNDSumpyExpansionWrangler`:
    List 4 sources enter P2L from an upsampled rule with
    ``ceil(list4_upsampling * quad_order)`` Gauss nodes per axis, ``1`` gives
    point quadrature at their own nodes, and the default is 1.5 in 2-D and 1
    in 3-D.

    ``pde_conforming`` controls PDE-conforming and modal-compressed leaf
    acceleration (:class:`~volumential.wranglers.fmmlib_pde_conforming.FMMLibPDEConformingEngine`)
    for 2-D/3-D Laplace and Helmholtz potentials (including scalar potentials
    and ``AxisTargetDerivative`` / ``ifgrad=True`` outputs). Defaults to
    ``"auto"``, enabling acceleration automatically whenever
    ``quad_order >= 3`` and ``list1_backend == "auto"``. Pass ``True`` to force
    activation on compatible wranglers, ``False`` to disable, or a
    :class:`~volumential.wranglers.pde_conforming.PDEConformingConfig` / dict.
    Incompatible configurations fall back cleanly to the standard FMMLib path.
    """

    # {{{ constructor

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

        # {{{ digest target_kernels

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

        from pytools import is_single_valued

        if not is_single_valued(source_deriv_names):
            raise ValueError(
                "not all kernels passed are the same in "
                "whether they represent a source derivative"
            )

        source_deriv_name = source_deriv_names[0]

        if not is_single_valued(k_names):
            raise ValueError("not all kernels passed have the same Helmholtz parameter")

        k_name = k_names[0]

        if k_name is None:
            helmholtz_k = 0
        else:
            helmholtz_k = kernel_extra_kwargs[k_name]

        # }}}

        # {{{ table setup
        # TODO put this part into the inteferce class

        self.near_field_table, self.n_tables = normalize_near_field_tables(
            self.tree_indep.target_kernels, near_field_table
        )

        from volumential.mixed_laplace import validate_screened_mixed_tables
        if "traversal" not in kwargs:
            raise TypeError("FMMLib wrangler requires traversal")
        validate_screened_mixed_tables(
            self.near_field_table, kernel_extra_kwargs, tree,
            kwargs["traversal"], queue, source_extra_kwargs,
        )

        self.root_table_source_box_extent, self.table_starting_level = (
            validate_near_field_tables(
                self.tree_indep.target_kernels,
                self.near_field_table,
                self.n_tables,
                self.quad_order,
                tree,
            )
        )

        self.source_extra_kwargs = source_extra_kwargs or {}
        self.kernel_extra_kwargs = kernel_extra_kwargs or {}
        self.self_extra_kwargs = self_extra_kwargs or {}
        self._init_list4_upsampling(list4_upsampling, tree.dimensions)
        self._init_nearfield_caches(list1_extra_kwargs)

        # }}} End table setup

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
            else:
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

            rotation_data = FMMLibRotationData(self._fmmlib_actx, host_traversal)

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

        from volumential.wranglers.fmmlib_pde_conforming import (
            FMMLibPDEConformingEngine,
        )
        from volumential.wranglers.pde_conforming import (
            normalize_pde_conforming_config,
        )

        self._pde_conforming_auto = pde_conforming == "auto"
        if self._pde_conforming_auto:
            list1_backend = self.list1_extra_kwargs.get("list1_backend", "auto")
            self.pde_conforming = (
                normalize_pde_conforming_config(True)
                if list1_backend == "auto" and int(self.quad_order) >= 3
                else None
            )
        else:
            self.pde_conforming = normalize_pde_conforming_config(pde_conforming)
        self._pde_conforming_engine: FMMLibPDEConformingEngine | None = None
        self._pde_defer_list1_decode = False
        self._pde_driver_pass_active = False
        if self.pde_conforming is not None:
            ok, reason = FMMLibPDEConformingEngine.check_compatibility(self)
            if ok:
                self._pde_conforming_engine = FMMLibPDEConformingEngine(
                    self, self.pde_conforming
                )
            elif not self._pde_conforming_auto:
                logger.info(
                    "pde_conforming requested on FMMLib wrangler but falling back "
                    "to standard path: %s",
                    reason,
                )

    def _pde_conforming_active(self) -> bool:
        """Return whether the FMMLib PDE-conforming leaf engine is active."""
        if self._pde_conforming_engine is None:
            return False
        if (
            self._pde_conforming_auto
            and self.list1_extra_kwargs.get("list1_backend", "auto") != "auto"
        ):
            return False
        return True

    @staticmethod
    def _matches_traversal_array(arr, ref) -> bool:
        if arr is ref:
            return True
        arr_np = np.asarray(arr)
        ref_np = np.asarray(ref)
        return arr_np.shape == ref_np.shape and bool(np.array_equal(arr_np, ref_np))

    # }}} End constructor

    # {{{ scale factor for fmmlib

    def get_scale_factor(self) -> float:
        """Factor that brings pyfmmlib's kernel normalization to sumpy's."""
        factors = {("l", 2): -1 / (2 * np.pi), ("h", 2): 1.0, ("l", 3): 1 / (4 * np.pi), ("h", 3): 1 / (4 * np.pi)}
        key = (self.tree_indep.eqn_letter, self.dim)
        if key not in factors:
            raise NotImplementedError(f"scale factor for pyfmmlib {key[0]} for {key[1]} dimensions")
        return factors[key]

    # }}} End scale factor for fmmlib

    # {{{ data vector utilities

    def multipole_expansion_zeros(self) -> FMMArray:
        """Zeroed multipole-expansion storage for every box."""
        return FMMLibExpansionWrangler.multipole_expansion_zeros(self)

    def local_expansion_zeros(self) -> FMMArray:
        """Zeroed local-expansion storage for every box."""
        return FMMLibExpansionWrangler.local_expansion_zeros(self)

    def output_zeros(self) -> FMMArray:
        """Zeroed potential storage for every target."""
        components = [np.zeros(self.tree.ntargets, self.tree_indep.dtype)
                      for _ in self.outputs]
        return components[0] if len(components) == 1 else obj_array_1d(components)

    def add_potgrad_onto_output(self, output, output_slice, pot, grad):
        """Select requested scalar/gradient components in target-kernel order."""
        component_arrays = [output] if len(self.outputs) == 1 else output
        for axes, values in zip(self.outputs, component_arrays, strict=True):
            # An empty source row in FMMLib's direct loop supplies scalar zero.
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
            return obj_array_1d([
                FMMLibExpansionWrangler.reorder_potentials(self, comp)
                for comp in potentials
            ])
        return FMMLibExpansionWrangler.reorder_potentials(self, potentials)

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Apply pyfmmlib's global scaling to the reordered *potentials*."""
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            return obj_array_1d([
                FMMLibExpansionWrangler.finalize_potentials(
                    self, self._fmmlib_actx, comp
                )
                for comp in potentials
            ])
        return FMMLibExpansionWrangler.finalize_potentials(
            self, self._fmmlib_actx, potentials
        )

    # }}} End data vector utilities

    # {{{ formation & coarsening of multipoles

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M, through PDE-conforming modal P2M or the batched pyfmmlib path."""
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
                self, self._fmmlib_actx, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
            ),
            None,
        )

    # }}} End formation & coarsening of multipoles

    # {{{ direct evaluation of near field interactions

    def eval_direct_single_out_kernel(
        self,
        out_pot: FMMArray,
        out_kernel,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
    ) -> tuple[FMMArray, object]:
        """Near-field (list 1) contribution to *out_pot* for one target kernel.

        The interaction is read out of the precomputed tables instead of being
        evaluated point by point.  Returns ``(out_pot, event)``.
        """

        # NOTE: mode_coefs are similar to source_weights BUT
        # do not include quadrature weights (purely function
        # expansiona coefficients)
        tree = self.device_tree
        output_is_device = isinstance(out_pot, cl.array.Array)

        def to_device(array):
            if isinstance(array, cl.array.Array):
                return array
            return cl.array.to_device(self.queue, np.ascontiguousarray(array))

        out_pot = to_device(out_pot)
        target_boxes = to_device(target_boxes)
        neighbor_source_boxes_starts = to_device(neighbor_source_boxes_starts)
        neighbor_source_boxes_lists = to_device(neighbor_source_boxes_lists)
        mode_coefs = to_device(mode_coefs)

        kname = out_kernel.__repr__()

        res, evt = apply_list1_tables(
            self,
            queue=self.queue,
            tree=tree,
            out_pot=out_pot,
            out_kernel=out_kernel,
            near_field_tables=self.near_field_table[kname],
            list1_extra_kwargs=self.list1_extra_kwargs,
            table_root_extent=self.root_table_source_box_extent,
            table_starting_level=self.table_starting_level,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_source_boxes_starts,
            neighbor_source_boxes_lists=neighbor_source_boxes_lists,
            mode_coefs=mode_coefs,
        )

        if output_is_device:
            assert res is out_pot
            # FIXME: lazy evaluation sometimes returns incorrect results
            res.finish()
        else:
            out_pot = res.get(self.queue)

        # sorted_target_ids=self.tree.user_source_ids,
        # user_source_ids=self.tree.user_source_ids)

        scale_factor = self.get_scale_factor()
        return out_pot / scale_factor, evt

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
            pot = obj_array_1d(
                [
                    pot,
                ]
            )
        events = []
        for i in range(len(self.tree_indep.target_kernels)):
            # print("processing near-field of out_kernel", i)
            pot[i], evt = self.eval_direct_single_out_kernel(
                pot[i],
                self.tree_indep.target_kernels[i],
                target_boxes,
                neighbor_source_boxes_starts,
                neighbor_source_boxes_lists,
                mode_coefs,
            )
            events.append(evt)

        for out_pot in pot:
            if isinstance(out_pot, cl.array.Array):
                out_pot.finish()

        # boxtree.pyfmmlib_integration handles things differently
        # when target_kernels has only one element
        if len(pot) == 1:
            pot = pot[0]

        return (pot, SumpyTimingFuture(self.queue, events))

    # }}} End direct evaluation of near field interactions

    # {{{ downward pass of fmm

    def multipole_to_local(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        src_box_starts: BoxIndexArray,
        src_box_lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2L: translate list-2 multipole expansions into local expansions."""
        return (
            FMMLibExpansionWrangler.multipole_to_local(
                self, self._fmmlib_actx, level_start_target_box_nrs, target_boxes, src_box_starts, src_box_lists, mpole_exps
            ),
            None,
        )

    def eval_multipoles(
        self,
        target_boxes_by_source_level: BoxIndexArray,
        source_boxes_by_level: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2P: evaluate list-3 multipole expansions at the targets."""
        return (
            FMMLibExpansionWrangler.eval_multipoles(
                self, self._fmmlib_actx, target_boxes_by_source_level, source_boxes_by_level, mpole_exps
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
        """P2L: form local expansions from the list-4 sources.

        The sources are upsampled first unless ``list4_upsampling`` is 1.
        """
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

        # boxtree's FMMLibExpansionWrangler.form_locals, reading the sources
        # from the upsampled arrays instead of the tree's. Dipoles come with
        # per-source arguments, which never reach this point.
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

            target_box_start, target_local_exps_view = self.local_expansions_view(
                local_exps, lev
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
                self, self._fmmlib_actx, level_start_target_or_target_parent_box_nrs, target_or_target_parent_boxes, local_exps
            ),
            None,
        )

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2P, through PDE-conforming modal L2P or the batched GEMM path."""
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
            result = self._eval_locals_gemm(level_start_target_box_nrs, target_boxes, local_exps)
        else:
            result = FMMLibExpansionWrangler.eval_locals(
                self, self._fmmlib_actx, level_start_target_box_nrs, target_boxes, local_exps
            )
        return result, None

    def eval_direct_p2p(
        self,
        target_boxes: BoxIndexArray,
        source_box_starts: BoxIndexArray,
        source_box_lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Near-field stage done as pyfmmlib's plain P2P, bypassing the tables."""
        return (
            FMMLibExpansionWrangler.eval_direct(
                self, self._fmmlib_actx, target_boxes, source_box_starts, source_box_lists, src_weights
            ),
            None,
        )

    # }}} End direct evaluation of p2p interactions

    @staticmethod
    def is_supported_helmknl(knl) -> bool:
        """Whether pyfmmlib covers *knl*: 2D/3D Laplace or Helmholtz."""
        if isinstance(knl, DirectionalSourceDerivative):
            knl = knl.inner_kernel

        return isinstance(knl, (LaplaceKernel, HelmholtzKernel)) and knl.dim in (2, 3)

# vim: filetype=pyopencl:foldmethod=marker
