# SPDX-License-Identifier: MIT
"""``FPNDSumpyExpansionWrangler`` and default ``FPNDExpansionWrangler`` alias."""

from __future__ import annotations

import inspect
import weakref
from typing import Any, cast

import numpy as np

import pyopencl as cl
import pyopencl.array as cl_array
from pytools import memoize_method
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.fmm import SumpyExpansionWrangler
from sumpy.tools import to_complex_dtype

from volumential._runtime.device import (
    SumpyTimingFuture,
    _resolve_queue,
    inverse_id_map,
    to_host,
    tree_order_self_map,
)
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import BoxIndexArray, FMMArray
from volumential.fmm.list4 import _lists_cache_key, build_list4_upsampled_sources
from volumential.fmm.sumpy import _stages


def _resolve_list4_precompute(
    flag: Any, dim: int, dtype: Any, up_q: int, q_ord: int, knls: Any, src_kw: Any
) -> bool:
    from sumpy.kernel import LaplaceKernel

    can_pre = (
        dim == 3 and dtype == np.float64 and up_q > q_ord
        and knls is not None and len(knls) == 1
        and type(knls[0]) is LaplaceKernel and not src_kw
    )
    if flag in (None, "auto"):
        return can_pre
    if isinstance(flag, bool):
        if flag and not can_pre:
            raise ValueError(
                "list4_precompute needs an upsampled scalar binary64 3D Laplace"
            )
        return flag
    raise ValueError(f"invalid list4_precompute={flag!r}")


class FPNDSumpyExpansionWrangler(_FPNDWranglerBase, SumpyExpansionWrangler):
    """Volume FMM expansion wrangler using :mod:`sumpy` for the far field and
    precomputed interaction tables for List 1 near-field interactions.
    """

    def __init__(
        self, tree_indep, queue, traversal, dtype, fmm_level_to_order,
        near_field_table, quad_order, potential_kind=1,
        source_extra_kwargs=None, kernel_extra_kwargs=None,
        self_extra_kwargs=None, list1_extra_kwargs=None,
        translation_classes_data=None, preprocessed_mpole_dtype=None,
        list4_upsampling=None, list4_precompute="auto",
        close_quadrature_order=None, p2m_quadrature_order=None,
        pde_conforming="auto", m2l_max_work_bytes=None,
    ):
        queue = _resolve_queue(queue, traversal, tree_indep)
        if hasattr(tree_indep, "_for_queue"):
            tree_indep = tree_indep._for_queue(queue)
        s_kw, k_kw, self_kw = (
            source_extra_kwargs or {}, kernel_extra_kwargs or {},
            self_extra_kwargs or {},
        )
        super().__init__(
            tree_indep, traversal, dtype, fmm_level_to_order,
            source_extra_kwargs=s_kw, kernel_extra_kwargs=k_kw,
            self_extra_kwargs=self_kw,
            translation_classes_data=translation_classes_data,
            preprocessed_mpole_dtype=preprocessed_mpole_dtype,
        )
        if getattr(self, "m2l_use_real_fft", False):
            self.m2l_use_real_fft = False
            self.preprocessed_mpole_dtype = (
                to_complex_dtype(self.dtype) if preprocessed_mpole_dtype is None
                else np.dtype(preprocessed_mpole_dtype)
            )
        self.queue = queue
        if "target_to_source" in self.self_extra_kwargs:
            self.self_extra_kwargs = dict(self.self_extra_kwargs)
            self.self_extra_kwargs["target_to_source"] = tree_order_self_map(
                self.tree, self.self_extra_kwargs["target_to_source"], queue
            )
        self.quad_order, self.potential_kind = quad_order, potential_kind
        self.close_quadrature_order = self._normalize_optional_quad_order(
            close_quadrature_order, quad_order, "close_quadrature_order"
        )
        self.p2m_quadrature_order = self._normalize_optional_quad_order(
            p2m_quadrature_order, quad_order, "p2m_quadrature_order"
        )
        self._list4_upsampled_device = self._list4_geometry_cache = None
        self._source_upsampled_device_cache: dict[Any, Any] = {}
        self._no_exclude_target_to_source_dev: Any = None
        self._kernel_repr_cache: dict[Any, str] = {}
        self._host_level_starts_cache: dict[str, tuple[Any, np.ndarray]] = {}
        self._m2l_level_plan_cache = self._m2m_level_plan_cache = None
        self._l2l_level_plan_cache = self._pde_accumulate_pot = None
        self._driver_collect_timings, self._last_stage_zero = True, False
        if m2l_max_work_bytes is not None and int(m2l_max_work_bytes) < 1:
            raise ValueError(f"m2l_max_work_bytes must be >= 1, got {m2l_max_work_bytes!r}")  # noqa: E501
        self.m2l_max_work_bytes = (
            None if m2l_max_work_bytes is None else int(m2l_max_work_bytes)
        )
        self._init_list4_upsampling(list4_upsampling, self.tree.dimensions)
        ti: Any = self.tree_indep
        self.list4_precompute = _resolve_list4_precompute(
            list4_precompute, self.tree.dimensions, self.dtype,
            self.list4_upsampled_q_order, self.quad_order,
            ti.expansion_source_kernels, self.source_extra_kwargs,
        )
        self._init_nearfield_and_list4(
            near_field_table=near_field_table, tree=self.tree, traversal=traversal,
            queue=queue, source_extra_kwargs=s_kw, kernel_extra_kwargs=k_kw,
            list1_extra_kwargs=list1_extra_kwargs,
            list4_upsampling=list4_upsampling, assemble_mixed_screened=True,
        )
        from volumential.fmm.pde_conforming.engine import PDEConformingBoxcodeEngine

        self._init_pde_conforming(
            pde_conforming, PDEConformingBoxcodeEngine, backend_label="Sumpy"
        )

    def validate_source_fields(self, n_fields: int, *, list1_only: bool) -> None:
        """Validate source field count for Sumpy wranglers."""
        if n_fields > 1 and not list1_only:
            raise NotImplementedError(
                "multiple source fields need list1_only=True for Sumpy wranglers"
            )

    def prepare_driver_inputs(
        self, traversal: Any, src_weights: FMMArray, src_func: FMMArray, queue: Any
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Verify source arrays are PyOpenCL device arrays."""
        assert all(isinstance(sw, cl_array.Array) for sw in src_weights)
        assert all(isinstance(sf, cl_array.Array) for sf in src_func)
        return traversal, src_weights, src_func, queue

    def can_auto_interpolate_targets(self) -> bool:
        """Return ``True``: Sumpy supports source-only target interpolation."""
        return True

    def build_source_only_context(
        self, traversal: Any, queue: Any
    ) -> tuple[Any, FPNDSumpyExpansionWrangler]:
        """Clone source-side geometry into a coincident traversal and wrangler."""
        from boxtree.array_context import (
            PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
        )
        from boxtree.traversal import FMMTraversalBuilder

        tree = traversal.tree
        cached = getattr(self, "_source_only_fmm_context", None)
        if cached and cached[0] is queue and cached[1] and cached[1]() is tree:
            return cached[2], cached[3]
        clone_fn = _stages._pkg_attr(
            "_clone_source_side_tree_as_targets",
            _stages._clone_source_side_tree_as_targets,
        )
        if (src_tree := clone_fn(tree, queue)) is None:
            raise ValueError("source-only solve requires cloning source-side tree")
        actx = BoxtreePyOpenCLArrayContext(queue)
        src_trav, _ = FMMTraversalBuilder(actx)(actx, src_tree)
        orders = tuple(int(o) for o in getattr(self, "level_orders", (12,)))
        self_ex = getattr(self, "self_extra_kwargs", None)
        if self_ex is not None:
            self_ex = dict(self_ex)
            if "target_to_source" in self_ex:
                nt = getattr(src_tree, "ntargets", None)
                if nt is None and getattr(src_tree, "targets", None) is not None:
                    nt = len(src_tree.targets[0])
                if nt is None:
                    t2s = self_ex["target_to_source"]
                    nt = (
                        int(t2s.size) if hasattr(t2s, "size")
                        else len(t2s) if hasattr(t2s, "__len__")
                        else len(t2s.get(queue)) if hasattr(t2s, "get") else None
                    )
                if nt is None:
                    raise ValueError("source-only tree missing target count")
                self_ex["target_to_source"] = np.arange(int(nt), dtype=np.int32)
        ckw: dict[str, Any] = {
            "tree_indep": self.tree_indep, "queue": queue, "traversal": src_trav,
            "near_field_table": self.near_field_table, "dtype": self.dtype,
            "fmm_level_to_order": (
                lambda _k, _ka, _t, lv: orders[min(lv, len(orders) - 1)]
            ),
            "quad_order": self.quad_order, "self_extra_kwargs": self_ex,
            "potential_kind": getattr(self, "potential_kind", 1),
            **{
                a: getattr(self, a, None) for a in (
                    "source_extra_kwargs", "kernel_extra_kwargs",
                    "list1_extra_kwargs",
                )
            },
        }
        try:
            params = inspect.signature(type(self).__init__).parameters
        except (TypeError, ValueError):
            params = {}
        varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        for a in (
            "translation_classes_data", "preprocessed_mpole_dtype",
            "list4_upsampling", "list4_precompute", "close_quadrature_order",
            "p2m_quadrature_order", "m2l_max_work_bytes",
        ):
            if (v := getattr(self, a, None)) is not None and (varkw or a in params):
                ckw[a] = v
        if varkw or "pde_conforming" in params:
            if hasattr(self, "_pde_conforming_arg"):
                ckw["pde_conforming"] = self._pde_conforming_arg
            elif hasattr(self, "pde_conforming"):
                ckw["pde_conforming"] = bool(self.pde_conforming)
        src_wr = type(self)(**ckw)
        try:
            tref: weakref.ref[Any] | None = weakref.ref(tree)
        except TypeError:
            tref = None
        self._source_only_fmm_context = (queue, tref, src_trav, src_wr)
        return src_trav, src_wr

    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Wrap direct P2P outputs as a 1D object array matching Sumpy stages."""
        return obj_array_1d(list(p2p_out))

    @property
    def _actx(self):
        return self.tree_indep._setup_actx

    @property
    @memoize_method
    def tree_level_start_box_nrs(self) -> np.ndarray:
        """Return host ``level_start_box_nrs`` promoted to ``int64``."""
        assert self.tree.level_start_box_nrs is not None
        return np.asarray(
            self._actx.to_numpy(self.tree.level_start_box_nrs), dtype=np.int64
        )

    def m2l_preproc_mpole_expansion_zeros(self, actx, template_ary):
        """Allocate per-level preprocessed M2L buffers with Python ``int`` shapes."""
        ls, tls = (
            self.m2l_preproc_mpole_expansions_level_starts(),
            self.tree_level_start_box_nrs,
        )
        return [
            actx.np.zeros(
                int(ls[lv + 1]) - int(ls[lv]), dtype=self.preprocessed_mpole_dtype
            ).reshape(int(tls[lv + 1]) - int(tls[lv]), -1)
            for lv in range(self.tree.nlevels)
        ]

    m2l_work_array_zeros = m2l_preproc_mpole_expansion_zeros

    def _host_level_starts(self, key: str, ary: Any) -> np.ndarray:
        if isinstance(ary, np.ndarray):
            return np.asarray(ary, dtype=np.int64)
        if (c := self._host_level_starts_cache.get(key)) is not None and c[0] is ary:
            return c[1]
        h = np.asarray(self._actx.to_numpy(ary), dtype=np.int64)
        self._host_level_starts_cache[key] = (ary, h)
        return h

    def run_opencl_fft(
        self, actx, input_vec, inverse: bool = False, wait_for=None,
        n: int | None = None,
    ):
        """Run OpenCL FFT with cached executors and Python ``int`` shapes."""
        if n is not None and n != input_vec.shape[-1]:
            raise ValueError(
                f"complex FFT of length {input_vec.shape[-1]} cannot return "
                f"length {n}"
            )
        if any(type(d) is not int for d in input_vec.shape):
            input_vec = input_vec.reshape(tuple(int(d) for d in input_vec.shape))
        rfn = getattr(self.tree_indep, "_resolve_fft_backend", None)
        if (
            SumpyExpansionWrangler.run_opencl_fft
            is not _stages._SUMPY_BASE_RUN_OPENCL_FFT or rfn is None
        ):
            return SumpyExpansionWrangler.run_opencl_fft(
                self, actx, input_vec, inverse=bool(inverse), wait_for=wait_for
            )
        from sumpy.tools import get_native_event

        ti: Any = self.tree_indep
        be = rfn(actx.queue)
        if getattr(be, "name", "").lower() == "loopy":
            exe = ti.loopy_fft_executor(
                actx, n_fft=int(input_vec.shape[-1]),
                n_batch_dims=len(input_vec.shape) - 1,
                dtype=np.dtype(input_vec.dtype), inverse=bool(inverse),
            )
            ekw: dict[str, Any] = {"y": input_vec}
            if wait_for:
                ekw["wait_for"] = wait_for
            if (alloc := getattr(actx, "allocator", None)) is not None:
                ekw["allocator"] = alloc
            evt, out_d = exe(actx.queue, **ekw)
            res = out_d["x"]
        else:
            from sumpy.tools import run_opencl_fft as _sumpy_fft

            app = ti.vkfft_app(
                actx, shape=tuple(int(d) for d in input_vec.shape),
                dtype=np.dtype(input_vec.dtype), inverse=bool(inverse), backend=be,
            )
            evt, res = _sumpy_fft(
                actx, app, input_vec, inverse=bool(inverse), wait_for=wait_for
            )
        nevt = get_native_event(evt)
        input_vec.add_event(nevt)
        res.add_event(nevt)
        return res

    def multipole_expansion_zeros(self, actx=None) -> FMMArray:
        """Return zeroed multipole-expansion storage."""
        return SumpyExpansionWrangler.multipole_expansion_zeros(
            self, self._actx if actx is None else actx
        )

    def local_expansion_zeros(self, actx=None) -> FMMArray:
        """Return zeroed local-expansion storage."""
        return SumpyExpansionWrangler.local_expansion_zeros(
            self, self._actx if actx is None else actx
        )

    def output_zeros(self, actx=None) -> FMMArray:
        """Return zeroed potential storage."""
        return SumpyExpansionWrangler.output_zeros(
            self, self._actx if actx is None else actx
        )

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Return *source_array*, given in user order, in tree source order."""
        return SumpyExpansionWrangler.reorder_sources(self, source_array)

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Return *potentials*, given in tree order, in user target order."""
        return SumpyExpansionWrangler.reorder_potentials(self, potentials)

    def reorder_targets(self, target_array: FMMArray) -> FMMArray:
        """Return *target_array* permuted by the tree's target ordering."""
        if not hasattr(self, "_user_target_ids"):
            self._user_target_ids = inverse_id_map(
                self.queue, cast(Any, self.tree.sorted_target_ids)
            )
        return target_array.with_queue(self.queue)[self._user_target_ids]

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Apply :mod:`sumpy`'s global scaling to reordered *potentials*."""
        return SumpyExpansionWrangler.finalize_potentials(
            self, self._actx, potentials
        )

    def _start_stage_timing(self):
        return (
            cl.enqueue_marker(self.queue)
            if getattr(self, "_driver_collect_timings", True) else None
        )

    def _stage_timing(self, start_marker) -> SumpyTimingFuture | None:
        return (
            None if start_marker is None else SumpyTimingFuture(
                self.queue, [], markers=(start_marker, cl.enqueue_marker(self.queue))
            )
        )

    def _timed_sumpy_stage(
        self, method, *args
    ) -> tuple[Any, SumpyTimingFuture | None]:
        t0 = self._start_stage_timing()
        return method(self, self._actx, *args), self._stage_timing(t0)

    @staticmethod
    def _normalize_optional_quad_order(
        order: Any, quad_order: int, name: str
    ) -> int | None:
        if order is None:
            return None
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
            raise TypeError(f"{name} must be an integer >= {quad_order}, got {order!r}")  # noqa: E501
        if (val := int(order)) < int(quad_order):
            raise ValueError(f"{name} must be >= {quad_order}, got {val}")
        return val

    def _get_upsampled_source_device_payload(
        self, lists: BoxIndexArray, fine_q_order: int | None
    ):
        if (
            fine_q_order is None or fine_q_order <= self.quad_order
            or int(lists.size) == 0
        ):
            return None
        if (reason := self._list4_upsampling_unsupported_reason()) is not None:
            _stages.logger.info(
                "Source box upsampling (order=%d) skipped: %s", fine_q_order, reason
            )
            return None
        key = (_lists_cache_key(lists), int(fine_q_order))
        if (c := self._source_upsampled_device_cache.get(key)) is not None:
            return c
        t, q = self.tree, self.queue
        up, build_reason = build_list4_upsampled_sources(
            lists=to_host(q, lists), sources=t.sources,
            gather_coordinates=lambda s, idx: _stages._gather_coordinates(q, s, idx),
            box_centers=to_host(q, t.box_centers),
            box_levels=to_host(q, t.box_levels), root_extent=t.root_extent,
            box_source_starts=to_host(q, t.box_source_starts),
            box_source_counts_nonchild=to_host(q, t.box_source_counts_nonchild),
            q_order=self.quad_order, fine_q_order=int(fine_q_order),
            compute_fine_sources=True,
        )
        if up is None or len(up.source_boxes) == 0:
            if up is None:
                _stages.logger.warning(
                    "Source upsampling (order=%d) fell back: %s",
                    fine_q_order, build_reason,
                )
            return None
        pl = _stages._upload_upsampled_device(q, up)
        if len(self._source_upsampled_device_cache) >= 8:
            self._source_upsampled_device_cache.clear()
        self._source_upsampled_device_cache[key] = pl
        return pl

    form_multipoles: Any = _stages.form_multipoles
    coarsen_multipoles: Any = _stages.coarsen_multipoles
    eval_direct_single_out_kernel: Any = _stages.eval_direct_single_out_kernel
    eval_direct: Any = _stages.eval_direct
    eval_direct_batch: Any = _stages.eval_direct_batch
    _resolve_m2l_max_work_bytes: Any = _stages.resolve_m2l_max_work_bytes
    multipole_to_local: Any = _stages.multipole_to_local
    eval_multipoles: Any = _stages.eval_multipoles
    form_locals: Any = _stages.form_locals
    refine_locals: Any = _stages.refine_locals
    eval_locals: Any = _stages.eval_locals
    eval_direct_p2p: Any = _stages.eval_direct_p2p


class FPNDExpansionWrangler(FPNDSumpyExpansionWrangler):
    """Default volume FMM expansion wrangler."""
