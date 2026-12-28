# SPDX-License-Identifier: MIT
"""Introspection of :mod:`sumpy` kernels for near-field table symmetry and scaling.

Figures out how target kernels wrap their base kernel, which source kernels
they imply, what constant source direction (if any) a directional source
derivative carries, and which single-table or per-level scaling policy applies
during List 1 evaluation.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import pyopencl as cl
    import pyopencl.array
    from sumpy.kernel import AxisSourceDerivative, DirectionalSourceDerivative
except ImportError as exc:
    raise ImportError(
        "volumential.kernels.symmetry requires optional GPU/BIE kernel "
        "dependencies ('pyopencl' and 'sumpy'). "
        "Install volumential[inducer] (or volumential[gpu] and volumential[bie])."
    ) from exc

from volumential._runtime.device import (
    _array_layout_cache_token,
    _weak_set_add,
    to_host,
)


logger = logging.getLogger(__name__)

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


def inferred_scaling_spec(integral_kernel: Any) -> tuple[int | float, bool] | None:
    """Return ``(extent_power, has_2d_laplace_log_disp)`` if exact single-table scaling applies."""
    from sumpy.kernel import (
        AxisTargetDerivative,
        DirectionalDerivative,
        LaplaceKernel,
    )

    from volumential.kernels.free_space import (
        FractionalLaplacianKernel,
        RieszPotentialKernel,
    )

    dim = int(integral_kernel.dim)
    if dim not in (1, 2, 3):
        return None

    first_order_derivs = (
        AxisTargetDerivative,
        AxisSourceDerivative,
        DirectionalDerivative,
    )
    deriv_order = 0
    cur = integral_kernel
    while hasattr(cur, "inner_kernel"):
        if isinstance(cur, first_order_derivs):
            deriv_order += 1
            cur = cur.inner_kernel
        else:
            return None

    if isinstance(cur, RieszPotentialKernel):
        return 2.0 * float(cur.s) - deriv_order, False

    if isinstance(cur, FractionalLaplacianKernel):
        return -2.0 * float(cur.s) - deriv_order, False

    if dim not in (2, 3):
        return None

    if isinstance(cur, LaplaceKernel):
        return 2 - deriv_order, (dim == 2 and deriv_order == 0)

    kname = repr(integral_kernel)
    if deriv_order == 0 and (
        kname in {f"CstKnl{dim}D", f"ConstantKernel{dim}D"}
        or cur.__class__.__name__ == "ConstantKernel"
    ):
        return dim, False
    return None


def _normalize_scaling_extra_kwargs(
    integral_kernel: Any,
    n_tables: int,
    extra_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate and normalize List 1 scaling kwargs for *integral_kernel* and *n_tables*."""
    opts: dict[str, Any] = dict(extra_kwargs) if extra_kwargs else {}
    supports_inferred = inferred_scaling_spec(integral_kernel) is not None

    if "case_encoding_bias" not in opts:
        opts["case_encoding_bias"] = CASE_ENCODING_BIAS_DEFAULT
    opts["case_encoding_bias"] = float(opts["case_encoding_bias"])

    if opts.get("case_encoding_warn_tol") is not None:
        opts["case_encoding_warn_tol"] = float(opts["case_encoding_warn_tol"])

    if "infer_kernel_scaling" not in opts:
        opts["infer_kernel_scaling"] = int(n_tables) == 1 and supports_inferred

    if (
        opts.get("infer_kernel_scaling", False)
        and not supports_inferred
        and "kernel_scaling_code" not in opts
    ):
        raise RuntimeError(
            "infer_kernel_scaling is unsupported for kernel "
            f"{integral_kernel!r}. For Helmholtz, "
            "K_k(h r) = h^{-1} K_{k h}(r): exact table scaling requires "
            "changing the effective wave number with box size, which a "
            "single fixed-k table cannot represent. Use multi-level tables "
            "(arbitrary custom scaling/displacement expressions are not "
            "supported on the canonical-orbit List 1 path)."
        )

    if ("kernel_scaling_code" in opts) or ("kernel_displacement_code" in opts):
        opts["infer_kernel_scaling"] = False
        if not (
            "kernel_scaling_code" in opts and "kernel_displacement_code" in opts
        ):
            raise ValueError(
                "kernel_scaling_code and kernel_displacement_code must be "
                "provided together"
            )
        if not isinstance(opts["kernel_scaling_code"], str) or not isinstance(
            opts["kernel_displacement_code"], str
        ):
            raise TypeError(
                "kernel_scaling_code and kernel_displacement_code must be strings"
            )

    return opts


def get_kernel_scaling_policy(
    integral_kernel: Any,
    n_tables: int,
    extra_kwargs: Mapping[str, Any] | None = None,
    box_name: str = "sbox",
) -> KernelScalingPolicy:
    """Return the table-level and scaling policy used for List 1 evaluation.

    - ``mode == "canonical_single_table"``: table level 0 is reused for all
      source-box levels with exact inferred scaling and optional 2D Laplace
      logarithmic displacement.
    - ``mode == "custom_single_table"``: user-supplied scaling/displacement
      expressions with table level 0.
    - ``mode == "fixed_single_table"``: table level 0 without scaling; runtime
      checks require all source boxes to match ``table_starting_level``.
    - ``mode == "per_level_tables"``: selects one cached table level per
      source-box level without scaling.
    """
    opts = _normalize_scaling_extra_kwargs(integral_kernel, n_tables, extra_kwargs)
    kname = repr(integral_kernel)

    if opts.get("infer_kernel_scaling", False):
        spec = inferred_scaling_spec(integral_kernel)
        assert spec is not None
        power, has_log_disp = spec
        is_int_power = isinstance(power, int) or float(power).is_integer()
        int_power = round(power) if is_int_power else None
        if int_power == 0:
            sc_tmpl = "1.0"
        elif int_power == 1:
            sc_tmpl = "BOX_extent / table_root_extent"
        elif int_power is not None and int_power > 1:
            num = " * ".join(["BOX_extent"] * int_power)
            den = " * ".join(["table_root_extent"] * int_power)
            sc_tmpl = f"{num} / ({den})"
        elif int_power is not None:
            inv_power = -int_power
            if inv_power == 1:
                sc_tmpl = "table_root_extent / BOX_extent"
            else:
                num = " * ".join(["table_root_extent"] * inv_power)
                den = " * ".join(["BOX_extent"] * inv_power)
                sc_tmpl = f"{num} / ({den})"
        else:
            sc_tmpl = f"(BOX_extent / table_root_extent) ** ({float(power)!r})"
        dc_tmpl = (
            f"-0.5 / {math.pi!r} * scaling * "
            "log(BOX_extent / table_root_extent) * mode_nmlz[table_lev, sid]"
            if has_log_disp
            else "0.0"
        )
        logger.info("scaling from table[0] for %s", kname)
        return KernelScalingPolicy(
            kernel_name=kname,
            mode="canonical_single_table",
            infer_kernel_scaling=True,
            single_table_scaling_supported=True,
            reference_table_level=0,
            scaling_code=sc_tmpl.replace("BOX", box_name),
            displacement_code=dc_tmpl.replace("BOX", box_name),
            table_level_code="0.0",
            notes="Uses table level 0 for all source-box levels with inferred exact scaling.",
        )

    if "kernel_scaling_code" in opts:
        return KernelScalingPolicy(
            kernel_name=kname,
            mode="custom_single_table",
            infer_kernel_scaling=False,
            single_table_scaling_supported=True,
            reference_table_level=0,
            scaling_code=opts["kernel_scaling_code"].replace("BOX", box_name),
            displacement_code=opts["kernel_displacement_code"].replace("BOX", box_name),
            table_level_code="0.0",
            notes="Uses user-provided scaling and displacement code with table level 0.",
        )

    if int(n_tables) == 1:
        return KernelScalingPolicy(
            kernel_name=kname,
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
        kernel_name=kname,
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


def scaling_power_and_log_flag(
    integral_kernel: Any,
    n_tables: int,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> tuple[int | float, bool] | None:
    """Return ``(extent_power, has_2d_laplace_log_disp)`` if supported, else ``None``."""
    policy = get_kernel_scaling_policy(
        integral_kernel, n_tables, extra_kwargs, box_name="sbox"
    )
    if policy.mode in ("fixed_single_table", "per_level_tables"):
        return 0, False
    if policy.mode == "custom_single_table":
        sc = policy.scaling_code.strip()
        dc = policy.displacement_code.strip()
        if sc in ("1", "1.0") and dc in ("0", "0.0"):
            return 0, False
        return None
    if policy.mode == "canonical_single_table":
        return inferred_scaling_spec(integral_kernel)
    return None


def check_single_table_source_levels(
    queue: cl.CommandQueue,
    policy: KernelScalingPolicy,
    neighbor_source_boxes_lists: Any,
    box_levels: Any,
    table_starting_level: int,
    *,
    validation_cache: set[Any] | None = None,
) -> None:
    """Verify source box levels match *table_starting_level* for fixed single-table mode."""
    if policy.mode != "fixed_single_table":
        return
    cache_key = (
        "single_table_source_levels",
        _array_layout_cache_token(neighbor_source_boxes_lists, queue),
        _array_layout_cache_token(box_levels, queue),
        int(table_starting_level),
    )
    if validation_cache is not None and cache_key in validation_cache:
        return
    source_boxes_h = to_host(queue, neighbor_source_boxes_lists)
    if source_boxes_h.size:
        box_levels_h = to_host(queue, box_levels)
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
    if validation_cache is not None:
        stale = [
            k
            for k in validation_cache
            if isinstance(k, tuple) and k and k[0] == "single_table_source_levels"
        ]
        for k in stale:
            validation_cache.discard(k)
        _weak_set_add(
            validation_cache, cache_key, (neighbor_source_boxes_lists, box_levels)
        )


def warn_case_encoding_drift(
    *,
    queue: cl.CommandQueue,
    dim: int,
    box_centers: Any,
    box_levels: Any,
    root_extent: float,
    target_boxes: Any,
    neighbor_source_boxes_starts: Any,
    neighbor_source_boxes_lists: Any,
    encoding_shift: int,
    warn_tol: float | None,
) -> None:
    """Log a warning if any List 1 encoded case vector drifts from an integer by > *warn_tol*."""
    if warn_tol is None:
        return
    warn_tol_f = float(warn_tol)
    target_boxes_h = to_host(queue, target_boxes)
    if len(target_boxes_h) == 0:
        return
    starts_h = to_host(queue, neighbor_source_boxes_starts)
    lists_h = to_host(queue, neighbor_source_boxes_lists)
    if len(lists_h) == 0:
        return
    box_centers_h = to_host(queue, box_centers)
    box_levels_h = to_host(queue, box_levels)

    pair_t = np.repeat(target_boxes_h, np.diff(starts_h))
    pair_s = lists_h
    s_ext = float(root_extent) * (0.5 ** box_levels_h[pair_s].astype(np.float64))
    raw = (
        (box_centers_h[:dim, pair_t] - box_centers_h[:dim, pair_s])
        / s_ext[None, :]
        * 4.0
        + float(encoding_shift)
    )
    drift = np.abs(raw - np.rint(raw))
    flat_idx = int(np.argmax(drift))
    max_drift = float(drift.ravel()[flat_idx])
    if max_drift > warn_tol_f:
        worst_dim, pair_idx = divmod(flat_idx, raw.shape[1])
        logger.warning(
            "List1 case encoding drift %.3e exceeds %.3e for "
            "target box %d, source box %d, dim %d (raw %.17g)",
            max_drift,
            warn_tol_f,
            int(pair_t[pair_idx]),
            int(pair_s[pair_idx]),
            int(worst_dim),
            float(raw[worst_dim, pair_idx]),
        )


def _find_directional_source_derivative_kernel(kernel):
    if isinstance(kernel, DirectionalSourceDerivative):
        return kernel
    inner = getattr(kernel, "inner_kernel", None)
    if inner is None:
        return None
    return _find_directional_source_derivative_kernel(inner)


def _extract_symmetry_source_direction(out_kernel, source_extra_kwargs, queue):
    dknl = _find_directional_source_derivative_kernel(out_kernel)
    if dknl is None:
        return None

    dir_vec_name = getattr(dknl, "dir_vec_name", None)
    if not dir_vec_name or dir_vec_name not in source_extra_kwargs:
        return None

    dim = int(dknl.dim)
    dir_vec = source_extra_kwargs[dir_vec_name]

    def _constant_component_value(comp_data):
        arr = np.asarray(comp_data).ravel()
        if arr.size == 0:
            return None

        if np.iscomplexobj(arr):
            arr_c = np.asarray(arr, dtype=np.complex128)
            if not np.all(np.isclose(np.imag(arr_c), 0.0)):
                raise ValueError(
                    "symmetry_source_direction must be real-valued for all sources"
                )
            arr = np.real(arr_c)

        arr = np.asarray(arr, dtype=np.float64)
        first = float(arr.ravel()[0])
        if arr.size > 1 and not np.allclose(arr, first):
            raise ValueError(
                "symmetry_source_direction must be constant across sources"
            )
        return first

    if isinstance(dir_vec, cl.array.Array):
        dir_vec_h = np.asarray(dir_vec.get(queue=queue))
    else:
        dir_vec_h = np.asarray(dir_vec)

    if dir_vec_h.size == 0:
        return None

    if dir_vec_h.dtype != object:
        if dir_vec_h.ndim == 1:
            if dir_vec_h.size != dim:
                raise ValueError(
                    "symmetry_source_direction must have one component per axis "
                    f"(expected length {dim}, got {dir_vec_h.size})"
                )

            if np.iscomplexobj(dir_vec_h):
                imag = np.imag(np.asarray(dir_vec_h, dtype=np.complex128)).ravel()
                if imag.size and not np.all(np.isclose(imag, 0.0)):
                    raise ValueError(
                        "symmetry_source_direction must be real-valued with one "
                        f"component per axis (expected length {dim})"
                    )
                dir_vec_h = np.real(dir_vec_h)

            return np.asarray(dir_vec_h, dtype=np.float64)

        if dir_vec_h.ndim == 2:
            if dir_vec_h.shape[0] == dim:
                comp_rows = dir_vec_h
            elif dir_vec_h.shape[1] == dim:
                comp_rows = dir_vec_h.T
            else:
                raise ValueError(
                    "symmetry_source_direction has incompatible shape "
                    f"{dir_vec_h.shape}; expected ({dim}, nsources) or (nsources, {dim})"
                )

            comps = []
            for comp_row in comp_rows:
                comp_val = _constant_component_value(comp_row)
                if comp_val is None:
                    return None
                comps.append(comp_val)

            return np.asarray(comps, dtype=np.float64)

        raise ValueError(
            "symmetry_source_direction must be a vector or matrix, got "
            f"{dir_vec_h.ndim}D array"
        )

    try:
        components = list(dir_vec)
    except TypeError as exc:
        raise ValueError(
            "symmetry_source_direction must be vector-like with one component per axis"
        ) from exc

    if len(components) != dim:
        raise ValueError(
            "symmetry_source_direction must have one component per axis "
            f"(expected {dim}, got {len(components)})"
        )

    comps = []
    for comp in components:
        if isinstance(comp, cl.array.Array):
            comp_h = np.asarray(comp.get(queue=queue))
        else:
            comp_h = np.asarray(comp)
        comp_val = _constant_component_value(comp_h)
        if comp_val is None:
            return None
        comps.append(comp_val)

    return np.asarray(comps, dtype=np.float64)


def _derive_source_kernels_from_target_kernels(target_kernels, *, require_single=True):
    from sumpy.kernel import TargetTransformationRemover

    txr = TargetTransformationRemover()

    if not target_kernels:
        return None

    source_kernels = tuple(txr(knl) for knl in target_kernels)
    if not require_single:
        return source_kernels

    from pytools import single_valued

    try:
        source_knl = single_valued(source_kernels)
    except (AssertionError, ValueError) as exc:
        raise ValueError(
            "target kernels must share a single source-side kernel "
            "after removing target derivatives"
        ) from exc

    return (source_knl,)


def _target_kernels_include_source_derivatives(target_kernels):
    if target_kernels is None:
        return False

    for knl in target_kernels:
        cur_knl = knl
        while cur_knl is not None:
            if isinstance(cur_knl, (AxisSourceDerivative, DirectionalSourceDerivative)):
                return True
            cur_knl = getattr(cur_knl, "inner_kernel", None)

    return False

# vim: filetype=pyopencl:foldmethod=marker
