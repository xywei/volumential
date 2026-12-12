# SPDX-License-Identifier: MIT
__doc__ = """The sumpy-based fpnd expansion wrangler.

``fpnd`` = far field by Particle approximation, Near field Directly from
precomputed interaction tables.  This module owns the sumpy flavour of that
wrangler plus its tree-independent data, and the default aliases exported as
:class:`FPNDExpansionWrangler` / :class:`FPNDTreeIndependentDataForWrangler`.
"""

import logging
from collections import OrderedDict

import numpy as np

import pyopencl as cl
import pyopencl.array
from pytools import memoize_method
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.array_context import PyOpenCLArrayContext
from sumpy.fmm import (
    SumpyExpansionWrangler,
    SumpyTreeIndependentDataForWrangler,
)

from volumential.expansion_wrangler_interface import (
    BoxIndexArray,
    ExpansionWranglerInterface,
    FMMArray,
    StageResult,
    TreeIndependentDataForWranglerInterface,
)
from volumential.nearfield_potential_table import NearFieldInteractionTable
from volumential.wranglers.device_arrays import _resolve_queue, inverse_id_map
from volumential.wranglers.kernel_symmetry import (
    _derive_source_kernels_from_target_kernels,
    _target_kernels_include_source_derivatives,
)
from volumential.wranglers.list1_dispatch import apply_list1_tables
from volumential.wranglers.list4_upsampling import List4UpsamplingMixin
from volumential.wranglers.nearfield_cache import NearFieldPayloadCacheMixin
from volumential.wranglers.timing import SumpyTimingFuture


logger = logging.getLogger(__name__)


class FPNDSumpyTreeIndependentDataForWrangler(
    TreeIndependentDataForWranglerInterface, SumpyTreeIndependentDataForWrangler
):
    """Objects of this type serve as a place to keep the code needed
    for ExpansionWrangler if it is using sumpy to perform multipole
    expansion and manipulations.

    Since ``SumpyExpansionWrangler`` necessarily must have a
    ``pyopencl.CommandQueue``, but this queue is allowed to be
    more ephemeral than the code, the code's lifetime
    is decoupled by storing it in this object.
    """

    def __init__(
        self,
        cl_context,
        multipole_expansion_factory,
        local_expansion_factory,
        target_kernels,
        exclude_self=True,
        use_rscale=None,
        strength_usage=None,
        source_kernels=None,
        queue=None,
    ):
        target_has_source_derivatives = _target_kernels_include_source_derivatives(
            target_kernels
        )
        expansion_source_kernels = source_kernels
        if source_kernels is None:
            expansion_source_kernels = _derive_source_kernels_from_target_kernels(
                target_kernels,
                require_single=not target_has_source_derivatives,
            )
            if not target_has_source_derivatives:
                source_kernels = expansion_source_kernels

        owns_private_queue = queue is None
        if queue is None:
            queue = cl.CommandQueue(cl_context)
        actx = PyOpenCLArrayContext(queue)
        super_kwargs = dict(
            target_kernels=target_kernels,
            exclude_self=exclude_self,
            strength_usage=strength_usage,
            source_kernels=source_kernels,
        )
        if use_rscale is not None:
            super_kwargs["use_rscale"] = use_rscale

        super().__init__(
            actx,
            multipole_expansion_factory,
            local_expansion_factory,
            **super_kwargs,
        )
        self.expansion_source_kernels = expansion_source_kernels
        self._owns_private_queue = owns_private_queue
        self._context_clones = {}

    def _for_queue(self, queue):
        setup_queue = getattr(self._setup_actx, "queue", None)
        if queue is None or setup_queue is queue:
            return self

        # OpenCL programs and Sumpy translation units are scoped per Context,
        # not per CommandQueue. Reusing self on the same context preserves all
        # memoized expansions, P2M/M2M/M2L/L2L/L2P kernels, and FFT plans.
        if setup_queue is not None and setup_queue.context == queue.context:
            if getattr(self, "_owns_private_queue", False):
                self._setup_actx = PyOpenCLArrayContext(queue)
                self._owns_private_queue = False
            return self

        ctx_key = id(queue.context)
        cached = self._context_clones.get(ctx_key)
        if cached is not None and cached[0] == queue.context:
            return cached[1]

        ctor_kwargs = dict(
            exclude_self=self.exclude_self,
            strength_usage=self.strength_usage,
            source_kernels=self.source_kernels,
            queue=queue,
        )
        use_rscale = getattr(self, "use_rscale", None)
        if use_rscale is not None:
            ctor_kwargs["use_rscale"] = use_rscale

        tree_indep = type(self)(
            queue.context,
            self.multipole_expansion_factory,
            self.local_expansion_factory,
            self.target_kernels,
            **ctor_kwargs,
        )
        self._context_clones[ctx_key] = (queue.context, tree_indep)
        return tree_indep

    def get_wrangler(
        self,
        queue,
        traversal,
        dtype,
        fmm_level_to_order,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        self_extra_kwargs=None,
        *args,
        **kwargs,
    ) -> "FPNDSumpyExpansionWrangler":
        """Build a queue-bound wrangler for *traversal*.

        :returns: an :class:`FPNDSumpyExpansionWrangler`.
        """
        tree_indep = self._for_queue(queue)

        return FPNDSumpyExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=traversal,
            *args,
            dtype=dtype,
            fmm_level_to_order=fmm_level_to_order,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            self_extra_kwargs=self_extra_kwargs,
            **kwargs,
        )

    @memoize_method
    def p2m(self, tgt_order: int):
        """Sumpy's point-to-multipole translation for order *tgt_order*."""
        from sumpy.p2e import P2EFromSingleBox

        return P2EFromSingleBox(
            kernels=self.expansion_source_kernels,
            expansion=self.multipole_expansion(tgt_order),
            strength_usage=self.strength_usage,
            name="p2m",
        )

    @memoize_method
    def p2l(self, tgt_order: int):
        """Sumpy's point-to-local translation for order *tgt_order*."""
        from sumpy.p2e import P2EFromCSR

        return P2EFromCSR(
            kernels=self.expansion_source_kernels,
            expansion=self.local_expansion(tgt_order),
            strength_usage=self.strength_usage,
            name="p2l",
        )

    # NOTE: ``opencl_fft_app`` is deliberately *not* overridden.  This class
    # used to reimplement it as a bare call to ``sumpy.tools`` -- a copy of
    # sumpy's body with the ``memoize_in`` cache dropped, which rebuilt the
    # loopy translation unit or VkFFT plan on every FFT stage.  sumpy's own
    # hook caches by shape/dtype/direction (and, since
    # inducer/sumpy@16e0e3c5, by FFT backend), so inheriting it is both
    # faster and immune to further churn in that signature.


class FPNDSumpyExpansionWrangler(
    ExpansionWranglerInterface,
    NearFieldPayloadCacheMixin,
    List4UpsamplingMixin,
    SumpyExpansionWrangler,
):
    """This expansion wrangler uses "fpnd" strategy. That is, Far field is
    computed via Particle approximation and Near field is computed Directly.
    The FMM is performed using sumpy backend.

    For Helmholtz split mode, neighbor-list (list1) interactions are evaluated
    with the decomposition

    .. math::

        G_k(r) = G_0(r) + S_p(r) + R_p(r),

    where ``G_0`` is tabulated by Laplace near-field tables,
    ``S_p`` is the sum of pretabulated non-smooth split terms,
    and ``R_p`` is an analytic remainder evaluated online by P2P.

    Split terms kept in ``S_p`` are:

    - 2D: :math:`r^{2n}\\log r`, :math:`n=1,\\dots,p-1`.
    - 3D: :math:`r^{2j-1}`, :math:`j=1,\\dots,p-1`.

    Smooth polynomial terms (2D: constant and :math:`r^{2n}`;
    3D: even powers including constant) remain in ``R_p``.

    .. attribute:: source_extra_kwargs

        Keyword arguments to be passed to interactions that involve
        the source field.

    .. attribute:: kernel_extra_kwargs

        Keyword arguments to be passed to interactions that involve
        expansions, but not the source field.

    .. attribute:: self_extra_kwargs

        Keyword arguments to be passed for handling
        self interactions (singular integrals)
    """

    # {{{ constructor

    def __init__(
        self,
        tree_indep,
        queue,
        traversal,
        dtype,
        fmm_level_to_order,
        near_field_table,
        quad_order,
        potential_kind=1,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        self_extra_kwargs=None,
        list1_extra_kwargs=None,
        translation_classes_data=None,
        preprocessed_mpole_dtype=None,
        list4_upsampling=None,
        list4_precompute=False,
    ):
        """
        near_field_table can either one of three things:
            1. a single table, when len(target_kernels) = 1 (single level)
            2. a list of tables, when len(target_kernels) = 1 (multiple levels)
            3. otherwise, a dictionary from kernel.__repr__() to a list of its tables

        For parameterized kernels (Helmholtz/Yukawa), supply per-level near-field
        tables built directly or via
        :func:`~volumential.rke_table_assembly.assemble_windowed_parameterized_table`.

        ``list4_upsampling`` sets how List 4 sources enter the far field. A
        List 4 source box is twice the size of the target box and only half
        its own size away from it, too close for point quadrature at its
        nodes. Its density is interpolated to a tensor-product Gauss rule with
        ``ceil(list4_upsampling * quad_order)`` nodes per axis, and P2L runs
        from those nodes (:mod:`volumential.wranglers.list4_upsampling`).
        ``1`` gives point quadrature, as for every other far pair. ``None``
        (default) means 1.5 in 1-D and 2-D and 1 in 3-D, where the upsampled
        P2L often costs a tenth of the near-field time or more; pass 1.5 to
        turn it on there. Kernels that take per-source arguments, such as a
        directional source derivative, always get point quadrature.

        For repeated solves on a fixed tree, ``list4_precompute=True`` builds
        a coarse-strength-to-local matrix per geometry and level using sumpy.
        This experimental path takes binary64 3-D Laplace sources and an
        explicit upsampling factor. Its first solve pays the matrix build cost.
        """

        queue = _resolve_queue(queue, traversal, tree_indep)
        if hasattr(tree_indep, "_for_queue"):
            tree_indep = tree_indep._for_queue(queue)

        if source_extra_kwargs is None:
            source_extra_kwargs = {}

        if kernel_extra_kwargs is None:
            kernel_extra_kwargs = {}

        if self_extra_kwargs is None:
            self_extra_kwargs = {}

        super().__init__(
            tree_indep,
            traversal,
            dtype,
            fmm_level_to_order,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            self_extra_kwargs=self_extra_kwargs,
            translation_classes_data=translation_classes_data,
            preprocessed_mpole_dtype=preprocessed_mpole_dtype,
        )

        self.queue = queue

        if "target_to_source" in self.self_extra_kwargs:
            from volumential.wranglers.device_arrays import tree_order_self_map
            self.self_extra_kwargs = dict(self.self_extra_kwargs)
            self.self_extra_kwargs["target_to_source"] = tree_order_self_map(
                self.tree, self.self_extra_kwargs["target_to_source"], queue)

        self.near_field_table = {}
        # list of tables for a single out kernel
        if isinstance(near_field_table, list):
            assert len(self.tree_indep.target_kernels) == 1
            self.near_field_table[self.tree_indep.target_kernels[0].__repr__()] = (
                near_field_table
            )
            self.n_tables = len(near_field_table)

        # single table
        elif isinstance(near_field_table, NearFieldInteractionTable):
            assert len(self.tree_indep.target_kernels) == 1
            self.near_field_table[self.tree_indep.target_kernels[0].__repr__()] = [
                near_field_table
            ]
            self.n_tables = 1

        # dictionary of lists of tables
        elif isinstance(near_field_table, dict):
            self.n_tables = {}
            for out_knl in self.tree_indep.target_kernels:
                if repr(out_knl) not in near_field_table:
                    raise RuntimeError(
                        "Missing nearfield table for %s." % repr(out_knl)
                    )
                if isinstance(
                    near_field_table[repr(out_knl)], NearFieldInteractionTable
                ):
                    near_field_table[repr(out_knl)] = [near_field_table[repr(out_knl)]]
                else:
                    assert isinstance(near_field_table[repr(out_knl)], list)

                self.n_tables[repr(out_knl)] = len(near_field_table[repr(out_knl)])

            self.near_field_table = near_field_table
        else:
            raise RuntimeError("Table type unrecognized.")

        self.quad_order = quad_order
        self.potential_kind = potential_kind
        self._init_list4_upsampling(list4_upsampling, self.tree.dimensions)
        self._list4_upsampled_device = None
        self._list4_geometry_cache = None
        self.list4_precompute = list4_precompute
        if list4_precompute:
            from sumpy.kernel import LaplaceKernel

            kernels = self.tree_indep.expansion_source_kernels
            if (self.tree.dimensions != 3 or self.dtype != np.float64
                    or self.list4_upsampled_q_order <= self.quad_order
                    or kernels is None or len(kernels) != 1
                    or type(kernels[0]) is not LaplaceKernel
                    or self.source_extra_kwargs):
                raise ValueError(
                    "list4_precompute needs an upsampled scalar binary64 3D "
                    "Laplace source"
                )

        from volumential.mixed_laplace import (
            assemble_mixed_screened_tables_for_wrangler,
            validate_screened_mixed_tables,
        )

        self.screened_mixed_split = False
        mixed_tables = assemble_mixed_screened_tables_for_wrangler(
            self, source_extra_kwargs, kernel_extra_kwargs
        )
        if mixed_tables is not None:
            self.near_field_table = mixed_tables
            self.n_tables = {name: len(tables) for name, tables in mixed_tables.items()}
            self.screened_mixed_split = True
            list1_extra_kwargs = dict(
                list1_extra_kwargs or {},
                infer_kernel_scaling=False,
                kernel_scaling_code="1.0",
                kernel_displacement_code="0.0",
            )

        validate_screened_mixed_tables(
            self.near_field_table,
            kernel_extra_kwargs,
            self.tree,
            traversal,
            queue,
            source_extra_kwargs,
        )

        # TODO: make all parameters table-specific (allow using inhomogeneous tables)
        kname = repr(self.tree_indep.target_kernels[0])
        self.root_table_source_box_extent = self.near_field_table[kname][
            0
        ].source_box_extent
        table_starting_level = int(
            np.round(
                np.log(self.tree.root_extent / self.root_table_source_box_extent)
                / np.log(2)
            )
        )
        self.table_starting_level = table_starting_level
        for kid in range(len(self.tree_indep.target_kernels)):
            kname = self.tree_indep.target_kernels[kid].__repr__()
            for lev, table in zip(
                range(len(self.near_field_table[kname])),
                self.near_field_table[kname],
                strict=True,
            ):
                assert table.quad_order == self.quad_order

                if not table.is_built:
                    raise RuntimeError(
                        "Near field interaction table needs to be built "
                        "prior to being used"
                    )

                table_root_extent = table.source_box_extent * 2**lev
                assert (
                    abs(self.root_table_source_box_extent - table_root_extent) < 1e-15
                )

                # If the kernel cannot be scaled,
                # - tree_root_extent must be integral times of table_root_extent
                # - n_tables must be sufficient
                if not isinstance(self.n_tables, dict) and self.n_tables > 1:
                    if (
                        not abs(
                            int(self.tree.root_extent / table_root_extent)
                            * table_root_extent
                            - self.tree.root_extent
                        )
                        < 1e-15
                    ):
                        raise RuntimeError(
                            "Incompatible list of tables: the "
                            "source_box_extent of the root table must "
                            "divide the bounding box's extent by an integer."
                        )

            if not isinstance(self.n_tables, dict) and self.n_tables > 1:
                # this checks that the boxes at the highest level are covered
                if (
                    not self.tree.nlevels
                    <= len(self.near_field_table[kname]) + table_starting_level
                ):
                    raise RuntimeError(
                        "Insufficient list of tables: the "
                        "finest level mesh cells at level "
                        + str(self.tree.nlevels)
                        + " are not covered."
                    )

                # the check that the boxes at the coarsest level are covered is
                # deferred until trav.target_boxes is passed when invoking
                # eval_direct

        self.list1_extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
        self._table_layout_validation_cache = set()
        self._nearfield_device_payload_cache = OrderedDict()
        self._nearfield_device_payload_cache_max = 16
        self._list1_evaluators = OrderedDict()

    # }}} End constructor

    # {{{ data vector utilities

    @property
    def _actx(self):
        return self.tree_indep._setup_actx

    def multipole_expansion_zeros(self, actx=None) -> FMMArray:
        """Zeroed multipole-expansion storage, on *actx* or the wrangler's own."""
        if actx is None:
            actx = self._actx
        return SumpyExpansionWrangler.multipole_expansion_zeros(self, actx)

    def local_expansion_zeros(self, actx=None) -> FMMArray:
        """Zeroed local-expansion storage, on *actx* or the wrangler's own."""
        if actx is None:
            actx = self._actx
        return SumpyExpansionWrangler.local_expansion_zeros(self, actx)

    def output_zeros(self, actx=None) -> FMMArray:
        """Zeroed potential storage, on *actx* or the wrangler's own."""
        if actx is None:
            actx = self._actx
        return SumpyExpansionWrangler.output_zeros(self, actx)

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Return *source_array*, given in user order, in tree source order."""
        return SumpyExpansionWrangler.reorder_sources(self, source_array)

    def reorder_targets(self, target_array: FMMArray) -> FMMArray:
        """Return *target_array* permuted by the tree's target ordering."""
        if not hasattr(self, "_user_target_ids"):
            self._user_target_ids = inverse_id_map(
                self.queue, self.tree.sorted_target_ids
            )
        return target_array.with_queue(self.queue)[self._user_target_ids]

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Return *potentials*, given in tree order, in user target order."""
        return SumpyExpansionWrangler.reorder_potentials(self, potentials)

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        # return potentials
        """Apply sumpy's global scaling to the reordered *potentials*."""
        return SumpyExpansionWrangler.finalize_potentials(self, self._actx, potentials)

    # }}} End data vector utilities

    # {{{ stage timing

    def _start_stage_timing(self):
        """Enqueue the marker that opens a far-field stage's timing span.

        The marker goes on :attr:`queue`, the queue of the array context the
        sumpy stages run on (see ``_for_queue``).
        """
        return cl.enqueue_marker(self.queue)

    def _stage_timing(self, start_marker) -> SumpyTimingFuture:
        """Close the span opened by *start_marker* and return its future."""
        end_marker = cl.enqueue_marker(self.queue)
        return SumpyTimingFuture(self.queue, [], markers=(start_marker, end_marker))

    # }}} End stage timing

    # {{{ formation & coarsening of multipoles

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M: form multipole expansions in *source_boxes*."""
        timing_start = self._start_stage_timing()
        mpoles = SumpyExpansionWrangler.form_multipoles(
            self, self._actx, level_start_source_box_nrs, source_boxes, src_weights
        )
        return mpoles, self._stage_timing(timing_start)

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> StageResult:
        """M2M: accumulate child multipole expansions into their parents."""
        timing_start = self._start_stage_timing()
        mpoles = SumpyExpansionWrangler.coarsen_multipoles(
            self,
            self._actx,
            level_start_source_parent_box_nrs,
            source_parent_boxes,
            mpoles,
        )
        return mpoles, self._stage_timing(timing_start)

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
        near_field_tables=None,
        list1_extra_kwargs=None,
    ) -> tuple[FMMArray, object]:
        """Near-field (list 1) contribution to *out_pot* for one target kernel.

        The interaction is read out of the precomputed tables instead of being
        evaluated point by point.  Returns ``(out_pot, event)``.
        """

        # NOTE: mode_coefs are similar to source_weights BUT
        # do not include quadrature weights (purely function
        # expansiona coefficients)
        kname = out_kernel.__repr__()

        if near_field_tables is None:
            near_field_tables = self.near_field_table[kname]

        if list1_extra_kwargs is None:
            list1_extra_kwargs = self.list1_extra_kwargs

        table_root_extent = near_field_tables[0].source_box_extent
        table_starting_level = int(
            np.round(np.log(self.tree.root_extent / table_root_extent) / np.log(2))
        )

        res, evt = apply_list1_tables(
            self,
            queue=self.queue,
            tree=self.tree,
            out_pot=out_pot,
            out_kernel=out_kernel,
            near_field_tables=near_field_tables,
            list1_extra_kwargs=list1_extra_kwargs,
            table_root_extent=table_root_extent,
            table_starting_level=table_starting_level,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_source_boxes_starts,
            neighbor_source_boxes_lists=neighbor_source_boxes_lists,
            mode_coefs=mode_coefs,
        )

        assert res is out_pot
        return out_pot, evt

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
    ) -> StageResult:
        """Near-field stage: one table-based pass per target kernel."""
        pot = self.output_zeros()
        events = []
        for i in range(len(self.tree_indep.target_kernels)):
            out_knl = self.tree_indep.target_kernels[i]
            pot[i], evt = self.eval_direct_single_out_kernel(
                pot[i],
                out_knl,
                target_boxes,
                neighbor_source_boxes_starts,
                neighbor_source_boxes_lists,
                mode_coefs,
            )
            events.append(evt)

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
        timing_start = self._start_stage_timing()
        local_exps = SumpyExpansionWrangler.multipole_to_local(
            self,
            self._actx,
            level_start_target_box_nrs,
            target_boxes,
            src_box_starts,
            src_box_lists,
            mpole_exps,
        )
        return local_exps, self._stage_timing(timing_start)

    def eval_multipoles(
        self,
        target_boxes_by_source_level: BoxIndexArray,
        source_boxes_by_level: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2P: evaluate list-3 multipole expansions at the targets."""
        timing_start = self._start_stage_timing()
        pot = SumpyExpansionWrangler.eval_multipoles(
            self,
            self._actx,
            target_boxes_by_source_level,
            source_boxes_by_level,
            mpole_exps,
        )
        return pot, self._stage_timing(timing_start)

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2L: form local expansions from the list-4 sources.

        The sources are upsampled first unless ``list4_upsampling`` is 1 (see
        the constructor). The stage's timing span covers the upsampling too.
        """
        timing_start = self._start_stage_timing()

        def gather_coordinates(sources, indices):
            gather = cl.array.to_device(self.queue, indices.reshape(-1))
            return np.stack([
                axis.with_queue(self.queue)[gather].get().reshape(indices.shape)
                for axis in sources
            ])

        upsampled = self._get_list4_upsampled_sources(
            lists, lambda ary: ary.get(self.queue), gather_coordinates
        )
        if upsampled is None:
            local_exps = SumpyExpansionWrangler.form_locals(
                self,
                self._actx,
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                starts,
                lists,
                src_weights,
            )
            return local_exps, self._stage_timing(timing_start)

        if self.list4_precompute:
            from volumential.wranglers.list4_geometry import (
                apply_geometry_groups,
                build_geometry_groups,
            )

            # Bind the cache to the caller's traversal arrays and retain them.
            arrays = (upsampled, target_or_target_parent_boxes, starts, lists,
                      level_start_target_or_target_parent_box_nrs)
            cache = self._list4_geometry_cache
            if cache is None or any(
                a is not b for a, b in zip(arrays, cache[0], strict=True)
            ):
                groups = build_geometry_groups(
                    self, upsampled, target_or_target_parent_boxes, starts, lists,
                    level_starts=self._actx.to_numpy(level_start_target_or_target_parent_box_nrs),
                )
                self._list4_geometry_cache = arrays, groups
            weights, = src_weights
            result = apply_geometry_groups(self, self._list4_geometry_cache[1], weights)
            return result, self._stage_timing(timing_start)

        device = self._list4_upsampled_device
        if device is None or device[0] is not upsampled:
            queue = self.queue
            device = (
                upsampled,
                cl.array.to_device(queue, upsampled.gather),
                cl.array.to_device(queue, upsampled.matrix),
                {
                    "sources": obj_array_1d(
                        [
                            cl.array.to_device(queue, upsampled.sources[i])
                            for i in range(upsampled.sources.shape[0])
                        ]
                    ),
                    "box_source_starts": cl.array.to_device(
                        queue, upsampled.box_source_starts
                    ),
                    "box_source_counts_nonchild": cl.array.to_device(
                        queue, upsampled.box_source_counts_nonchild
                    ),
                },
            )
            self._list4_upsampled_device = device
        _, gather, matrix, source_kwargs = device

        upsampled_weights = [
            upsampled.upsample_device(self._actx, weights, gather, matrix)
            for weights in src_weights
        ]
        if isinstance(src_weights, np.ndarray):
            upsampled_weights = obj_array_1d(upsampled_weights)

        # sumpy's SumpyExpansionWrangler.form_locals, reading the sources from
        # the upsampled arrays instead of the tree's.
        actx = self._actx
        local_exps = self.local_expansion_zeros(actx)
        level_starts = actx.to_numpy(level_start_target_or_target_parent_box_nrs)

        kwargs = dict(self.extra_kwargs)
        kwargs.update(source_kwargs)

        for lev in range(self.tree.nlevels):
            start, stop = level_starts[lev : lev + 2]
            if start == stop:
                continue

            p2l = self.tree_indep.p2l(self.level_orders[lev])
            target_level_start_ibox, target_local_exps_view = (
                self.local_expansions_view(local_exps, lev)
            )
            result = p2l(
                actx,
                target_boxes=target_or_target_parent_boxes[start:stop],
                source_box_starts=starts[start : stop + 1],
                source_box_lists=lists,
                centers=self.tree.box_centers,
                strengths=upsampled_weights,
                tgt_expansions=target_local_exps_view,
                tgt_base_ibox=target_level_start_ibox,
                rscale=self.level_to_rscale(lev),
                **kwargs,
            )
            assert result is target_local_exps_view

        return local_exps, self._stage_timing(timing_start)

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2L: push each parent's local expansion down to its children."""
        timing_start = self._start_stage_timing()
        local_exps = SumpyExpansionWrangler.refine_locals(
            self,
            self._actx,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        )
        return local_exps, self._stage_timing(timing_start)

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2P: evaluate local expansions at the targets."""
        timing_start = self._start_stage_timing()
        pot = SumpyExpansionWrangler.eval_locals(
            self, self._actx, level_start_target_box_nrs, target_boxes, local_exps
        )
        return pot, self._stage_timing(timing_start)

    # }}} End downward pass of fmm

    # {{{ direct evaluation of p2p (discrete) interactions

    def eval_direct_p2p(
        self,
        target_boxes: BoxIndexArray,
        source_box_starts: BoxIndexArray,
        source_box_lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Near-field stage done as a plain P2P, bypassing the tables."""
        timing_start = self._start_stage_timing()
        pot = self.output_zeros(self._actx)

        kwargs = dict(self.extra_kwargs)
        kwargs.update(self.self_extra_kwargs)
        kwargs.update(self.box_source_list_kwargs())
        kwargs.update(self.box_target_list_kwargs())

        if "target_to_source" in kwargs and isinstance(
            kwargs["target_to_source"], np.ndarray
        ):
            kwargs["target_to_source"] = cl.array.to_device(
                self.queue, kwargs["target_to_source"]
            )

        pot_res = self.tree_indep.p2p()(
            self._actx,
            target_boxes=target_boxes,
            source_box_starts=source_box_starts,
            source_box_lists=source_box_lists,
            strength=src_weights,
            result=pot,
            max_nsources_in_one_box=self.max_nsources_in_one_box,
            max_ntargets_in_one_box=self.max_ntargets_in_one_box,
            **kwargs,
        )

        for pot_i, pot_res_i in zip(pot, pot_res, strict=True):
            assert pot_i is pot_res_i

        return pot, self._stage_timing(timing_start)

    # }}} End direct evaluation of p2p interactions


class FPNDTreeIndependentDataForWrangler(FPNDSumpyTreeIndependentDataForWrangler):
    """The default tree-independent-data class."""


class FPNDExpansionWrangler(FPNDSumpyExpansionWrangler):
    """The default wrangler class."""

# vim: filetype=pyopencl:foldmethod=marker
