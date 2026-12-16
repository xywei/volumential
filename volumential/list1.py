# SPDX-License-Identifier: MIT
"""List 1 (near-field) potential evaluation from CSR tree data.

This module owns the loopy kernel that adds the near-field (list 1)
contribution to a volume potential: for every target box it walks its
neighboring source boxes, encodes the box-center displacement into an
interaction case id, looks the corresponding table entry up (densely, or
through one of the ORBIT reconstruction schemes) and accumulates the scaled
contribution.

:class:`NearFieldEvalBase` holds the table-shape bookkeeping and the kernel
scaling policy; :class:`NearFieldFromCSR` generates and runs the kernel.
"""

import logging
import weakref
from dataclasses import dataclass, fields
from weakref import WeakKeyDictionary

import numpy as np

import loopy
import pyopencl as cl

from volumential.kernel_cache import KernelCacheWrapper
from volumential.wranglers.box_layout import _array_layout_cache_token


logger = logging.getLogger(__name__)

# Process-wide compiled executor cache keyed by cl.Context -> (cache_key -> (knl, exec))
# so multiple NearFieldFromCSR instances sharing a generated kernel never re-JIT.
_LIST1_EXECUTOR_CACHE: WeakKeyDictionary = WeakKeyDictionary()


CASE_ENCODING_BIAS_DEFAULT = 1.0e-10


@dataclass(frozen=True)
class KernelScalingPolicy:
    """Describes how a List 1 evaluator selects and rescales table data."""

    kernel_name: str
    mode: str
    infer_kernel_scaling: bool
    single_table_scaling_supported: bool
    reference_table_level: int | None
    scaling_code: str
    displacement_code: str
    table_level_code: str
    notes: str


# {{{ near field eval base class


class NearFieldEvalBase(KernelCacheWrapper):
    """Base class of near-field evaluator."""

    default_name = "near_field_eval_base"

    def _supports_inferred_scaling(self) -> bool:
        return False

    def __init__(
        self,
        integral_kernel,
        table_data_shapes,
        potential_kind=1,
        options=None,
        name=None,
        device=None,
        **kwargs,
    ):
        """potential_kind:

        1 - The (weakly singular) volume potentials.
        2 - The (hypersingular) inverse potentials, like the fractional Laplacian.
            Here, the fractional Laplacian is the inverse of the (weakly singular)
            Riesz potential operator.

        The two kinds share the same far-field code, but the second kind requires
        exterior_mode_nmlz when computing the list1 interactions.
        """
        if options is None:
            options = []

        self.integral_kernel = integral_kernel

        self.n_tables = table_data_shapes["n_tables"]
        self.n_q_points = table_data_shapes["n_q_points"]
        self.n_table_entries = table_data_shapes["n_table_entries"]
        self.n_cases = table_data_shapes.get("n_cases", 0)
        self.reconstruction_kind = table_data_shapes.get("reconstruction_kind", "dense")
        self.n_arithmetic_case_orbits = table_data_shapes.get(
            "n_arithmetic_case_orbits", 0
        )
        self.potential_kind = potential_kind

        assert np.isreal(self.n_tables)
        assert np.isreal(self.n_q_points)
        assert np.isreal(self.n_table_entries)
        assert np.isreal(self.n_cases)
        assert self.reconstruction_kind in {
            "dense",
            "scalar-arithmetic-orbit",
            "signed-arithmetic-orbit",
        }

        self.options = options
        self.name = name or self.default_name
        self.device = device
        self.extra_kwargs = kwargs
        self.kname = self.integral_kernel.__repr__()
        self.dim = self.integral_kernel.dim
        self.quad_order = int(
            table_data_shapes.get(
                "quad_order",
                round(float(self.n_q_points) ** (1.0 / float(self.dim))),
            )
        )

        if "case_encoding_bias" not in self.extra_kwargs:
            self.extra_kwargs["case_encoding_bias"] = CASE_ENCODING_BIAS_DEFAULT
        self.extra_kwargs["case_encoding_bias"] = float(
            self.extra_kwargs["case_encoding_bias"]
        )

        if self.extra_kwargs.get("case_encoding_warn_tol") is not None:
            self.extra_kwargs["case_encoding_warn_tol"] = float(
                self.extra_kwargs["case_encoding_warn_tol"]
            )

        # Allow user to pass more tables to force using multiple tables
        # instead of performing kernel scaling
        if "infer_kernel_scaling" not in self.extra_kwargs:
            self.extra_kwargs["infer_kernel_scaling"] = (
                self.n_tables == 1 and self._supports_inferred_scaling()
            )

        if (
            self.extra_kwargs.get("infer_kernel_scaling", False)
            and not self._supports_inferred_scaling()
            and "kernel_scaling_code" not in self.extra_kwargs
        ):
            raise RuntimeError(
                "infer_kernel_scaling is unsupported for kernel "
                f"{self.integral_kernel!r}. For Helmholtz, "
                "K_k(h r) = h^{-1} K_{k h}(r): exact table scaling requires "
                "changing the effective wave number with box size, which a "
                "single fixed-k table cannot represent. Use multi-level tables "
                "or provide explicit custom scaling/displacement code."
            )

        # Do not infer scaling rules when user defined rules are present
        if ("kernel_scaling_code" in self.extra_kwargs) or (
            "kernel_displacement_code" in self.extra_kwargs
        ):
            self.extra_kwargs["infer_kernel_scaling"] = False
            # the two codes must be simultaneously given
            assert ("kernel_scaling_code" in self.extra_kwargs) and (
                "kernel_displacement_code" in self.extra_kwargs
            )

        self._single_table_level_check_cache_key = None
        self._executors = {}

    def _get_executor(self, knl, context):
        """Return the executor of *knl* for *context*, shared across instances.

        loopy's executor holds the compiled program, so sharing it by
        ``(self.get_cache_key(), context)`` avoids regenerating and re-JITting
        the OpenCL binary across evaluators that differ only in runtime sizes.
        """
        cached = self._executors.get(context)
        if cached is not None and cached[0] is knl:
            return cached[1]

        try:
            ctx_cache = _LIST1_EXECUTOR_CACHE.get(context)
            if ctx_cache is None:
                ctx_cache = {}
                _LIST1_EXECUTOR_CACHE[context] = ctx_cache
        except TypeError:
            ctx_cache = None

        cache_key = self.get_cache_key()
        if ctx_cache is not None:
            shared = ctx_cache.get(cache_key)
            if shared is not None and shared[0] == knl:
                shared_exec = shared[1]()
                if shared_exec is not None:
                    self._executors[context] = (knl, shared_exec)
                    return shared_exec

        knl_exec = knl.executor(context)
        if ctx_cache is not None:
            try:
                ctx_cache[cache_key] = (knl, weakref.ref(knl_exec))
            except TypeError:
                pass
        self._executors[context] = (knl, knl_exec)
        return knl_exec

    def get_cache_key(self) -> tuple:
        """Return the loopy kernel cache key for this evaluator."""
        return (
            type(self).__name__,
            self.name,
            self.kname,
            "infer_scaling=" + str(self.extra_kwargs["infer_kernel_scaling"]),
        )


# }}} End near field eval base class

# {{{ eval from CSR data


class NearFieldFromCSR(NearFieldEvalBase):
    """Evaluate the near-field potentials from CSR representation of the tree.
    The class supports auto-scaling of simple kernels.
    """

    default_name = "near_field_from_csr"

    def _base_kernel(self):
        return self.integral_kernel.get_base_kernel()

    def _inferred_scaling_spec(self) -> tuple[int, bool] | None:
        """Return ``(extent_power, has_2d_laplace_log_disp)`` if exact single-table scaling applies."""
        from sumpy.kernel import (
            AxisSourceDerivative,
            AxisTargetDerivative,
            LaplaceKernel,
        )

        if self.dim not in (2, 3):
            return None
        knl = self.integral_kernel
        base = self._base_kernel()
        if isinstance(knl, (AxisTargetDerivative, AxisSourceDerivative)) and isinstance(
            knl.inner_kernel.get_base_kernel(), LaplaceKernel
        ):
            return 1, False
        if isinstance(base, LaplaceKernel):
            return 2, self.dim == 2
        if self.kname in {f"CstKnl{self.dim}D", f"ConstantKernel{self.dim}D"} or (
            base.__class__.__name__ == "ConstantKernel"
        ):
            return self.dim, False
        return None

    def _supports_inferred_scaling(self) -> bool:
        return self._inferred_scaling_spec() is not None

    def _inferred_scaling_code(self) -> str:
        spec = self._inferred_scaling_spec()
        if spec is None:
            raise RuntimeError(f"no inferred scaling rule for {self.integral_kernel!r}")
        power = spec[0]
        if power == 1:
            return "BOX_extent / table_root_extent"
        num = " * ".join(["BOX_extent"] * power)
        den = " * ".join(["table_root_extent"] * power)
        return f"{num} / ({den})"

    def _inferred_displacement_code(self) -> str:
        spec = self._inferred_scaling_spec()
        if spec is None:
            raise RuntimeError(f"no inferred displacement rule for {self.integral_kernel!r}")
        if spec[1]:
            import math

            return (
                f"-0.5 / {math.pi!r} * scaling * "
                "log(BOX_extent / table_root_extent) * mode_nmlz[table_lev, sid]"
            )
        return "0.0"

    def _inferred_table_level_code(self) -> str:
        logger.info("scaling from table[0] for %s", self.kname)
        return "0.0"

    def get_kernel_scaling_policy(
        self, box_name: str = "sbox"
    ) -> KernelScalingPolicy:
        """Return the table-level and scaling policy used by generated List 1 code.

        ``mode == "canonical_single_table"`` means table level 0 is reused for
        all source-box levels with ``scaling_code`` and ``displacement_code``.
        ``mode == "fixed_single_table"`` means table level 0 is used without
        scaling and runtime checks require all source boxes to match the table
        starting level.
        ``mode == "per_level_tables"`` means no kernel scaling is applied and
        the table level is selected from the source-box level.
        """
        if self.extra_kwargs.get("infer_kernel_scaling", False):
            return KernelScalingPolicy(
                kernel_name=self.kname,
                mode="canonical_single_table",
                infer_kernel_scaling=True,
                single_table_scaling_supported=True,
                reference_table_level=0,
                scaling_code=self._inferred_scaling_code().replace("BOX", box_name),
                displacement_code=self._inferred_displacement_code().replace(
                    "BOX", box_name
                ),
                table_level_code=self._inferred_table_level_code().replace(
                    "BOX", box_name
                ),
                notes="Uses table level 0 for all source-box levels with inferred exact scaling.",
            )

        if "kernel_scaling_code" in self.extra_kwargs:
            return KernelScalingPolicy(
                kernel_name=self.kname,
                mode="custom_single_table",
                infer_kernel_scaling=False,
                single_table_scaling_supported=True,
                reference_table_level=0,
                scaling_code=self.extra_kwargs["kernel_scaling_code"].replace(
                    "BOX", box_name
                ),
                displacement_code=self.extra_kwargs["kernel_displacement_code"].replace(
                    "BOX", box_name
                ),
                table_level_code="0.0",
                notes="Uses user-provided scaling and displacement code with table level 0.",
            )

        if self.n_tables == 1:
            return KernelScalingPolicy(
                kernel_name=self.kname,
                mode="fixed_single_table",
                infer_kernel_scaling=False,
                single_table_scaling_supported=False,
                reference_table_level=0,
                scaling_code="1.0",
                displacement_code="0.0",
                table_level_code="0.0",
                notes=(
                    "Uses the only cached table level without kernel scaling; "
                    "runtime checks reject mixed source levels or a table level mismatch."
                ),
            )

        return KernelScalingPolicy(
            kernel_name=self.kname,
            mode="per_level_tables",
            infer_kernel_scaling=False,
            single_table_scaling_supported=False,
            reference_table_level=None,
            scaling_code="1.0",
            displacement_code="0.0",
            table_level_code=(
                "(0 if BOX_level < table_starting_level "
                "else (BOX_level - table_starting_level "
                "if BOX_level - table_starting_level < n_tables "
                "else n_tables - 1))"
            ).replace("BOX", box_name),
            notes="Selects one cached table level per source-box level without kernel scaling.",
        )

    def codegen_vec_component(self, d: int | None = None) -> str:
        """Generate the code for one component of the encoded case vector."""
        dimension = self.dim - 1 if d is None else d
        bias = float(self.extra_kwargs["case_encoding_bias"])
        # Keep encoded case ids away from integer truncation boundaries.
        # Some OpenCL stacks evaluate this expression slightly below the
        # mathematically integral value for non-dyadic box extents.
        return (
            f"((box_centers[{dimension}, target_box_id]"
            f"- box_centers[{dimension}, source_box_id]"
            ") / sbox_extent * 4.0 + encoding_shift"
            f" + {bias:.17g})"
        )

    def _to_host_array(self, queue, ary) -> np.ndarray:
        if isinstance(ary, np.ndarray):
            return ary
        if hasattr(ary, "get"):
            return ary.get(queue)
        return np.asarray(ary)

    def _warn_case_encoding_drift(
        self,
        queue,
        box_centers,
        box_levels,
        root_extent,
        target_boxes,
        neighbor_source_boxes_starts,
        neighbor_source_boxes_lists,
        encoding_shift,
        warn_tol,
    ):
        if warn_tol is None:
            return
        target_boxes_h = self._to_host_array(queue, target_boxes)
        if len(target_boxes_h) == 0:
            return
        starts_h = self._to_host_array(queue, neighbor_source_boxes_starts)
        lists_h = self._to_host_array(queue, neighbor_source_boxes_lists)
        if len(lists_h) == 0:
            return
        box_centers_h = self._to_host_array(queue, box_centers)
        box_levels_h = self._to_host_array(queue, box_levels)

        pair_t = np.repeat(target_boxes_h, np.diff(starts_h))
        pair_s = lists_h
        s_ext = float(root_extent) * (0.5 ** box_levels_h[pair_s].astype(np.float64))
        raw = (
            (box_centers_h[: self.dim, pair_t] - box_centers_h[: self.dim, pair_s])
            / s_ext[None, :]
            * 4.0
            + float(encoding_shift)
        )
        drift = np.abs(raw - np.rint(raw))
        flat_idx = int(np.argmax(drift))
        max_drift = float(drift.ravel()[flat_idx])
        if max_drift > warn_tol:
            worst_dim, pair_idx = divmod(flat_idx, raw.shape[1])
            logger.warning(
                "List1 case encoding drift %.3e exceeds %.3e for "
                "target box %d, source box %d, dim %d (raw %.17g)",
                max_drift,
                warn_tol,
                int(pair_t[pair_idx]),
                int(pair_s[pair_idx]),
                int(worst_dim),
                float(raw[worst_dim, pair_idx]),
            )

    def _check_single_table_source_levels(
        self, queue, neighbor_source_boxes_lists, box_levels, table_starting_level
    ):
        if not (
            self.n_tables == 1
            and not self.extra_kwargs.get("infer_kernel_scaling", False)
            and "kernel_scaling_code" not in self.extra_kwargs
        ):
            return
        cache_key = (
            _array_layout_cache_token(neighbor_source_boxes_lists, queue),
            _array_layout_cache_token(box_levels, queue),
            int(table_starting_level),
        )
        if cache_key == self._single_table_level_check_cache_key:
            return
        source_boxes_h = self._to_host_array(queue, neighbor_source_boxes_lists)
        if source_boxes_h.size:
            box_levels_h = self._to_host_array(queue, box_levels)
            source_levels = box_levels_h[source_boxes_h]
            min_lev, max_lev = int(np.min(source_levels)), int(np.max(source_levels))
            if min_lev != max_lev:
                raise RuntimeError(
                    "Single near-field table without scaling cannot be used "
                    f"with source boxes on multiple levels ({min_lev}..{max_lev}); "
                    "build per-level tables or provide explicit scaling rules."
                )
            if min_lev != int(table_starting_level):
                raise RuntimeError(
                    f"Single near-field table level mismatch: source level {min_lev} "
                    f"but table_starting_level is {int(table_starting_level)}. Build "
                    "the table at the active source level or provide scaling rules."
                )
        self._single_table_level_check_cache_key = cache_key

    def codegen_vec_id(self) -> str:
        """Generate the code that encodes a case vector into a single id."""
        code = "0.0"
        for d in range(self.dim):
            code = f"({code}) * encoding_base+{self.codegen_vec_component(d)}"
        return code

    def codegen_compute_scaling(self, box_name: str = "sbox") -> str:
        """C code for the kernel scaling factor applied to box *box_name*."""
        if "kernel_scaling_code" in self.extra_kwargs:
            assert isinstance(self.extra_kwargs["kernel_scaling_code"], str)
        return self.get_kernel_scaling_policy(box_name=box_name).scaling_code

    def codegen_compute_displacement(self, box_name: str = "sbox") -> str:
        """C code for the kernel displacement applied to box *box_name*."""
        if "kernel_displacement_code" in self.extra_kwargs:
            assert isinstance(self.extra_kwargs["kernel_displacement_code"], str)
        return self.get_kernel_scaling_policy(box_name=box_name).displacement_code

    def codegen_get_table_level(self, box_name: str = "sbox") -> str:
        """C code that picks which cached table level box *box_name* reads from."""
        return self.get_kernel_scaling_policy(box_name=box_name).table_level_code

    def codegen_exterior_part(self) -> str:
        """Computes the exterior contribution. This is nonzero for
        inverse-type potentials like the fractional Laplacian.
        """
        if self.potential_kind == 1:
            return "0.0"
        elif self.potential_kind == 2:
            return "source_coefs[target_id] * ext_nmlz"
        else:
            raise ValueError(f"Unsupported potential kind {self.potential_kind:d}")

    def get_kernel(self):
        """Generate the loopy kernel that evaluates the list 1 contribution."""
        if self.integral_kernel.is_complex_valued:
            potential_dtype = np.complex128
        else:
            potential_dtype = np.float64

        if self.reconstruction_kind in {
            "scalar-arithmetic-orbit",
            "signed-arithmetic-orbit",
        }:
            if self.dim not in (2, 3):
                raise NotImplementedError("arithmetic ORBIT supports dim 2 or 3")

            def select_axis(prefix, perm_name):
                expr = f"{prefix}_raw_{self.dim - 1}"
                for ax in range(self.dim - 2, -1, -1):
                    expr = f"({prefix}_raw_{ax} if {perm_name} == {ax} else {expr})"
                return expr

            def decode_axes(prefix, var):
                if self.dim == 2:
                    exprs = [f"{var} // quad_order", f"{var} % quad_order"]
                else:
                    exprs = [
                        f"{var} // (quad_order * quad_order)",
                        f"({var} // quad_order) % quad_order",
                        f"{var} % quad_order",
                    ]
                return "\n".join(
                    f"                        <> {prefix}_raw_{i} = {e}"
                    for i, e in enumerate(exprs)
                )

            decode_code = (
                decode_axes("src", "source_mode_id")
                + "\n"
                + decode_axes("tgt", "target_point_id")
            )

            # Compare-and-swap sorting network over axes sharing an orbit group.
            swap_stages = [(0, 1)] if self.dim == 2 else [(0, 1), (1, 2), (0, 1), (0, 2)]
            sort_lines = []
            prev_sfx = ""
            for st_idx, (a, b) in enumerate(swap_stages):
                sfx = "_s" if st_idx == len(swap_stages) - 1 else f"_{chr(97 + st_idx)}"
                sw = f"swap{a}{b}{sfx}"
                sort_lines.append(
                    f"                        <> {sw} = (1 if group{a} == group{b} "
                    f"and (src{b}{prev_sfx} < src{a}{prev_sfx} "
                    f"or (src{b}{prev_sfx} == src{a}{prev_sfx} "
                    f"and tgt{b}{prev_sfx} < tgt{a}{prev_sfx})) else 0)"
                )
                for ax in range(self.dim):
                    if ax == a:
                        s_rhs, t_rhs = f"(src{b}{prev_sfx} if {sw} else src{a}{prev_sfx})", f"(tgt{b}{prev_sfx} if {sw} else tgt{a}{prev_sfx})"
                    elif ax == b:
                        s_rhs, t_rhs = f"(src{a}{prev_sfx} if {sw} else src{b}{prev_sfx})", f"(tgt{a}{prev_sfx} if {sw} else tgt{b}{prev_sfx})"
                    else:
                        s_rhs, t_rhs = f"src{ax}{prev_sfx}", f"tgt{ax}{prev_sfx}"
                    sort_lines.append(f"                        <> src{ax}{sfx} = {s_rhs}")
                    sort_lines.append(f"                        <> tgt{ax}{sfx} = {t_rhs}")
                prev_sfx = sfx
            sort_code = "\n".join(sort_lines)

            pair_code = "\n".join(
                f"                        <> pair{i} = src{i}_s * quad_order + tgt{i}_s"
                for i in range(self.dim)
            ) + (
                "\n                        <> pair_count = quad_order * quad_order"
                "\n                        <> folded_pair_count = (pair_count + 1) // 2"
            )

            def fold_cmp(values, op):
                res = values[0]
                for v in values[1:]:
                    res = f"({res} if {res} {op} {v} else {v})"
                return res

            def tri(e):
                return f"(({e}) * (({e}) + 1)) // 2"

            def tet(e):
                return f"(({e}) * (({e}) + 1) * (({e}) + 2)) // 6"

            rank_lines = []
            for g in range(self.dim):
                sz = " + ".join(f"(1 if group{i} == {g} else 0)" for i in range(self.dim))
                zc = " + ".join(f"(1 if group{i} == {g} and axis_sign{i} == 0 else 0)" for i in range(self.dim))
                lo = fold_cmp([f"(pair{i} if group{i} == {g} else pair_count)" for i in range(self.dim)], "<=")
                hi = fold_cmp([f"(pair{i} if group{i} == {g} else -1)" for i in range(self.dim)], ">=")
                sm = " + ".join(f"(pair{i} if group{i} == {g} else 0)" for i in range(self.dim))
                al = f"group{g}_alphabet"
                glo, gmid, ghi = f"group{g}_lo", f"group{g}_mid", f"group{g}_hi"
                rank_lines.append(
                    f"""
                        <> group{g}_size = {sz}
                        <> group{g}_zero_count = {zc}
                        <> {al} = (folded_pair_count if group{g}_zero_count > 0 else pair_count)
                        <> {glo} = {lo}
                        <> {ghi} = {hi}
                        <> group{g}_sum = {sm}
                        <> {gmid} = group{g}_sum - {glo} - {ghi}
                        <> group{g}_value_count = (
                            1 if group{g}_size == 0 else (
                            {al} if group{g}_size == 1 else (
                            {tri(al)} if group{g}_size == 2 else {tet(al)})))
                        <> group{g}_rank = (
                            0 if group{g}_size == 0 else (
                            {glo} if group{g}_size == 1 else (
                            {tri(al)} - {tri(f"{al} - {glo}")} + ({ghi} - {glo})
                            if group{g}_size == 2 else
                            {tet(al)} - {tet(f"{al} - {glo}")}
                            + {tri(f"{al} - {glo}")} - {tri(f"{al} - {gmid}")}
                            + ({ghi} - {gmid}))))"""
                )
            rank_code = "\n".join(rank_lines)

            compact_pair_rank = "group0_rank"
            for g in range(1, self.dim):
                compact_pair_rank = f"({compact_pair_rank}) * group{g}_value_count + group{g}_rank"

            axis_code = "".join(
                f"""
                        <> perm{i} = arithmetic_case_axis_perm[case_id, {i}]
                        <> axis_sign{i} = arithmetic_case_axis_sign[case_id, {i}]
                        <> group{i} = arithmetic_case_axis_group[case_id, {i}]
                        <> sign_power{i} = arithmetic_axis_sign_power[perm{i}]
                        <> src{i}_raw_perm = {select_axis("src", f"perm{i}")}
                        <> tgt{i}_raw_perm = {select_axis("tgt", f"perm{i}")}
                        <> src{i}_fixed = (quad_order - 1 - src{i}_raw_perm if axis_sign{i} < 0 else src{i}_raw_perm)
                        <> tgt{i}_fixed = (quad_order - 1 - tgt{i}_raw_perm if axis_sign{i} < 0 else tgt{i}_raw_perm)
                        <> src{i}_flip = quad_order - 1 - src{i}_raw_perm
                        <> tgt{i}_flip = quad_order - 1 - tgt{i}_raw_perm
                        <> zero_flip{i} = (1 if axis_sign{i} == 0 and (src{i}_flip < src{i}_raw_perm or (src{i}_flip == src{i}_raw_perm and tgt{i}_flip < tgt{i}_raw_perm)) else 0)
                        <> src{i} = (src{i}_flip if zero_flip{i} else src{i}_fixed)
                        <> tgt{i} = (tgt{i}_flip if zero_flip{i} else tgt{i}_fixed)
                        <> transform_sign{i} = (-1 if axis_sign{i} < 0 or zero_flip{i} else 1)
                        <> direction_sign_factor{i} = (transform_sign{i} * arithmetic_axis_direction_signs[perm{i}] * arithmetic_axis_direction_signs[{i}] if arithmetic_direction_sign_axis == {i} else 1)
                        <> entry_sign_factor{i} = ((transform_sign{i} if sign_power{i} != 0 else 1) * direction_sign_factor{i})
                """
                for i in range(self.dim)
            )

            reconstruction_code = f"""
                        {decode_code}
                        {axis_code}
                        {sort_code}
                        {pair_code}
                        {rank_code}
                        <> arithmetic_case_rank = arithmetic_case_orbit_ranks[case_id]
                        <> compact_pair_rank = {compact_pair_rank}
                        <> entry_id = arithmetic_case_value_offsets[arithmetic_case_rank] + compact_pair_rank
                        <> entry_sign = {" * ".join(f"entry_sign_factor{i}" for i in range(self.dim))}
                        <> has_entry = 1
            """
            reconstruction_args = [
                loopy.GlobalArg(name, dtype, shape, is_input=True)
                for name, dtype, shape in (
                    ("arithmetic_case_orbit_ranks", np.uint16, "n_cases"),
                    ("arithmetic_case_axis_perm", np.uint8, "n_cases, dim"),
                    ("arithmetic_case_axis_sign", np.int8, "n_cases, dim"),
                    ("arithmetic_case_axis_group", np.uint8, "n_cases, dim"),
                    ("arithmetic_case_value_offsets", np.int32, "n_arithmetic_case_orbits + 1"),
                    ("arithmetic_axis_sign_power", np.uint8, "dim"),
                    ("arithmetic_axis_direction_signs", np.int8, "dim"),
                )
            ]
            reconstruction_value_arg_names = (
                ", quad_order, n_arithmetic_case_orbits, arithmetic_direction_sign_axis"
            )
        else:
            reconstruction_code = """
                        <> source_mode_id_sym = mode_qpoint_map[source_mode_id, source_mode_id]
                        <> target_point_id_sym = mode_qpoint_map[source_mode_id, target_point_id]
                        <> case_id_sym = mode_case_map[source_mode_id, case_id]
                        <> mode_map_sign = mode_case_scale[source_mode_id, case_id]
                        <> pair_id = source_mode_id_sym * n_q_points + target_point_id_sym
                        <> entry_id_full = case_id_sym * (n_q_points * n_q_points) + pair_id
                        <> entry_id = table_entry_ids[entry_id_full]
                        <> entry_sign = table_entry_scales[entry_id_full] * mode_map_sign
                        <> has_entry = entry_id >= 0
            """
            reconstruction_args = [
                loopy.GlobalArg(name, dtype, shape)
                for name, dtype, shape in (
                    ("table_entry_ids", np.int32, "n_cases*n_q_points*n_q_points"),
                    ("table_entry_scales", potential_dtype, "n_cases*n_q_points*n_q_points"),
                    ("mode_qpoint_map", np.int32, "n_q_points, n_q_points"),
                    ("mode_case_map", np.int32, "n_q_points, n_cases"),
                    ("mode_case_scale", potential_dtype, "n_q_points, n_cases"),
                )
            ]
            reconstruction_value_arg_names = ""

        kernel_domains = [
            "{ [ tbox ] : 0 <= tbox < n_tgt_boxes }",
            "{ [ tid ] : 0 <= tid < n_q_points }",
            "{ [ sbox ] : sbox_begin <= sbox < sbox_end }",
            "{ [ sid ] : 0 <= sid < n_box_sources }",
        ]

        lpknl = loopy.make_kernel(
            kernel_domains,
            """
            for tbox
                <> target_box_id    = target_boxes[tbox]
                <> box_target_beg   = box_target_starts[target_box_id]
                <> n_box_targets    = box_target_counts_nonchild[target_box_id]

                <> sbox_begin = neighbor_source_boxes_starts[tbox]
                <> sbox_end   = neighbor_source_boxes_starts[tbox+1]

                <> tbox_level  = box_levels[target_box_id]
                <> tbox_extent = root_extent * (1.0 / (2**tbox_level))

                for tid
                    if tid < n_box_targets
                    <> target_id = box_target_beg + tid
                    <> target_point_id = target_point_ids[target_id]
                    EXTERIOR_SETUP
                    end
                end

                for tid, sbox
                    if tid < n_box_targets
                    <> source_box_id  = source_boxes[sbox]
                    <> n_box_sources  = box_source_counts_nonchild[source_box_id]
                    <> box_source_beg = box_source_starts[source_box_id]

                    <> sbox_level  = box_levels[source_box_id]
                    <> sbox_extent = root_extent * (1.0 / (2**sbox_level))

                    table_lev_tmp = GET_TABLE_LEVEL {id=tab_lev_tmp}
                    table_lev = table_lev_tmp + 0.5 {id=tab_lev,dep=tab_lev_tmp}

                    vec_id_tmp = COMPUTE_VEC_ID {id=vec_id_tmp}
                    vec_id = vec_id_tmp + 0.5 {id=vec_id,dep=vec_id_tmp}
                    <> case_id = case_indices[vec_id] {dep=vec_id}

                    <> scaling = COMPUTE_SCALING

                    for sid

                        <> source_id = box_source_beg + sid
                        <> source_mode_id = source_mode_ids[source_id]
                        RECONSTRUCT_ENTRY

                        <> displacement = COMPUTE_DISPLACEMENT

                        <> integ = (
                                table_data[table_lev, entry_id] * entry_sign * scaling
                                + displacement
                                if has_entry
                                else 0) {id=integ,dep=tab_lev}
                        <> coef = source_coefs[source_id] {id=coef}

                    end
                    end
                end

                for tid
                    if tid < n_box_targets

                    result[target_id] = sum((sbox, sid),
                        coef * integ) + EXTERIOR_PART \
                            {id=write_result,dep=WRITE_RESULT_DEPS}
                    end
                end
            end
            """.replace("COMPUTE_VEC_ID", self.codegen_vec_id())
            .replace("RECONSTRUCT_ENTRY", reconstruction_code)
            .replace("COMPUTE_SCALING", self.codegen_compute_scaling())
            .replace("COMPUTE_DISPLACEMENT", self.codegen_compute_displacement())
            .replace("GET_TABLE_LEVEL", self.codegen_get_table_level())
            .replace(
                "EXTERIOR_SETUP",
                (
                    """
                    <> tgt_scaling = """
                    + self.codegen_compute_scaling("tbox")
                    + """
                    tgt_table_lev_tmp = """
                    + self.codegen_get_table_level("tbox")
                    + """ {id=tgttab_lev_tmp}
                    tgt_table_lev = tgt_table_lev_tmp + 0.5 {id=tgttab_lev,dep=tgttab_lev_tmp}
                    <> ext_nmlz = exterior_mode_nmlz[tgt_table_lev, target_point_id] * tgt_scaling {id=extnmlz,dep=tgttab_lev}
                    """
                )
                if self.potential_kind == 2
                else "",
            )
            .replace(
                "WRITE_RESULT_DEPS",
                "integ:coef:extnmlz" if self.potential_kind == 2 else "integ:coef",
            )
            .replace("EXTERIOR_PART", self.codegen_exterior_part()),
            [
                loopy.TemporaryVariable("vec_id", np.int32),
                loopy.TemporaryVariable("vec_id_tmp", np.float64),
                loopy.TemporaryVariable("table_lev", np.int32),
                loopy.TemporaryVariable("table_lev_tmp", np.float64),
            ]
            + (
                [
                    loopy.TemporaryVariable("tgt_table_lev", np.int32),
                    loopy.TemporaryVariable("tgt_table_lev_tmp", np.float64),
                ]
                if self.potential_kind == 2
                else []
            )
            + [
                loopy.ValueArg("encoding_base", np.int32),
                loopy.GlobalArg("mode_nmlz", potential_dtype, "n_tables, n_q_points"),
                loopy.GlobalArg(
                    "exterior_mode_nmlz", potential_dtype, "n_tables, n_q_points"
                ),
                loopy.GlobalArg(
                    "table_data", potential_dtype, "n_tables, n_table_entries"
                ),
                loopy.GlobalArg("source_boxes", np.int32, "n_source_boxes"),
                loopy.GlobalArg("box_centers", None, "dim, aligned_nboxes"),
                loopy.GlobalArg(
                    "box_source_counts_nonchild", np.int32, "aligned_nboxes"
                ),
                loopy.GlobalArg(
                    "box_target_counts_nonchild", np.int32, "aligned_nboxes"
                ),
                loopy.GlobalArg("source_mode_ids", np.int32, "n_source_particles"),
                loopy.GlobalArg("target_point_ids", np.int32, "n_target_particles"),
                loopy.ValueArg("aligned_nboxes", np.int32),
                loopy.ValueArg("table_root_extent", np.float64),
                loopy.ValueArg("table_starting_level", np.int32),
                loopy.ValueArg(
                    "dim, n_source_boxes, n_tables, n_q_points, n_cases, "
                    "n_table_entries, n_source_particles, n_target_particles"
                    + reconstruction_value_arg_names,
                    np.int32,
                ),
                "...",
                *reconstruction_args,
            ],
            name="near_field",
            lang_version=(2018, 2),
            silenced_warnings=("write_race(write_result)",),
        )

        return loopy.set_options(lpknl, return_dict=True)

    def get_cache_key(self) -> tuple:
        """Return the loopy kernel cache key for this evaluator."""
        return (
            type(self).__name__,
            "kernel-v15",
            self.name,
            self.kname,
            "complex_kernel=" + str(self.integral_kernel.is_complex_valued),
            f"potential_kind={self.potential_kind:d}",
            "reconstruction_kind=" + self.reconstruction_kind,
            f"list1_target_batch_size={self._target_batch_size():d}",
            "infer_scaling=" + str(self.extra_kwargs["infer_kernel_scaling"]),
            "case_encoding_bias=" + repr(self.extra_kwargs["case_encoding_bias"]),
            "scaling_policy=" + self.codegen_compute_scaling(),
            "displacement_policy=" + self.codegen_compute_displacement(),
            "table_level_policy=" + self.codegen_get_table_level(),
        )

    def _target_batch_size(self) -> int:
        target_batch_size = int(self.extra_kwargs.get("list1_target_batch_size", 1))
        if target_batch_size < 1:
            raise ValueError("list1_target_batch_size must be positive")
        return target_batch_size

    def get_optimized_kernel(self, ncpus=None):
        """Return the transformed kernel, tagged for hardware parallelism."""
        knl = self.get_kernel()
        target_batch_size = self._target_batch_size()
        if target_batch_size > 1:
            # Each target row is independent; keep the source-box/source-mode
            # reduction private to one work item while mapping neighboring target
            # points in a box to local lanes for warp/subgroup-friendly execution.
            knl = loopy.split_iname(
                knl,
                "tid",
                inner_length=target_batch_size,
                outer_tag="g.1",
                inner_tag="l.0",
                slabs=(0, 1),
            )

        knl = loopy.tag_inames(knl, {"tbox": "g.0"})
        knl = loopy.add_inames_for_unused_hw_axes(knl)
        return knl

    def __call__(self, queue, **kwargs):
        """Evaluate the list 1 contribution and return ``(result, event)``."""
        knl = self.get_cached_optimized_kernel()
        entry_knl = knl.default_entrypoint

        wait_for = list(kwargs.pop("wait_for", ()))
        for value in kwargs.values():
            if isinstance(value, cl.array.Array):
                wait_for.extend(value.events)

        direct_keys = (
            "result", "box_centers", "box_levels",
            "box_source_counts_nonchild", "box_source_starts",
            "box_target_counts_nonchild", "box_target_starts",
            "case_indices", "encoding_base", "encoding_shift",
            "root_extent", "table_root_extent", "table_starting_level",
            "neighbor_source_boxes_starts", "target_boxes",
            "source_mode_ids", "target_point_ids",
        )
        knl_args = {k: kwargs.pop(k) for k in direct_keys}
        knl_args["mode_nmlz"] = kwargs.pop("mode_nmlz_combined")
        knl_args["exterior_mode_nmlz"] = kwargs.pop("exterior_mode_nmlz_combined")
        knl_args["source_boxes"] = kwargs.pop("neighbor_source_boxes_lists")
        knl_args["source_coefs"] = kwargs.pop("mode_coefs")
        knl_args["table_data"] = kwargs.pop("table_data_combined")

        if self.reconstruction_kind in {
            "scalar-arithmetic-orbit",
            "signed-arithmetic-orbit",
        }:
            for k in (
                "arithmetic_case_orbit_ranks", "arithmetic_case_axis_perm",
                "arithmetic_case_axis_sign", "arithmetic_case_axis_group",
                "arithmetic_case_value_offsets", "arithmetic_axis_sign_power",
                "arithmetic_axis_direction_signs", "arithmetic_direction_sign_axis",
            ):
                knl_args[k] = kwargs.pop(k)
            knl_args["quad_order"] = self.quad_order
            knl_args["n_arithmetic_case_orbits"] = self.n_arithmetic_case_orbits
        else:
            for k in (
                "mode_qpoint_map", "mode_case_map", "mode_case_scale",
                "table_entry_ids", "table_entry_scales",
            ):
                knl_args[k] = kwargs.pop(k)

        self._check_single_table_source_levels(
            queue, knl_args["source_boxes"], knl_args["box_levels"], knl_args["table_starting_level"]
        )

        for field in fields(self.integral_kernel):
            if field.name in entry_knl.arg_dict:
                if field.name in knl_args:
                    raise TypeError(
                        f"integral kernel field {field.name!r} collides with a "
                        "list 1 argument"
                    )
                val = getattr(self.integral_kernel, field.name)
                if isinstance(val, int):
                    val = np.int32(val)
                elif isinstance(val, float):
                    val = np.float64(val)
                knl_args[field.name] = val

        self._warn_case_encoding_drift(
            queue=queue,
            box_centers=knl_args["box_centers"],
            box_levels=knl_args["box_levels"],
            root_extent=knl_args["root_extent"],
            target_boxes=knl_args["target_boxes"],
            neighbor_source_boxes_starts=knl_args["neighbor_source_boxes_starts"],
            neighbor_source_boxes_lists=knl_args["source_boxes"],
            encoding_shift=knl_args["encoding_shift"],
            warn_tol=self.extra_kwargs.get("case_encoding_warn_tol"),
        )

        knl_exec = self._get_executor(knl, queue.context)
        evt, res = knl_exec(
            queue,
            wait_for=list(dict.fromkeys(wait_for)),
            n_tables=self.n_tables,
            n_table_entries=self.n_table_entries,
            n_q_points=self.n_q_points,
            n_cases=self.n_cases,
            n_tgt_boxes=len(knl_args["target_boxes"]),
            n_source_boxes=len(knl_args["source_boxes"]),
            n_source_particles=len(knl_args["source_mode_ids"]),
            n_target_particles=len(knl_args["target_point_ids"]),
            **knl_args,
        )

        result = knl_args["result"]
        if evt not in res["result"].events:
            res["result"].add_event(evt)
        if isinstance(result, cl.array.Array):
            assert result is res["result"]
        else:
            assert isinstance(result, np.ndarray)
            result = res["result"].get(queue)

        logger.debug("list1 evaluation enqueued")
        return result, evt


# }}} End eval from CSR data
