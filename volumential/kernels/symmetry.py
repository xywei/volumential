# SPDX-License-Identifier: MIT
"""Introspection of :mod:`sumpy` kernels for table symmetry and scaling."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import pyopencl as cl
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
    """Return ``(extent_power, has_2d_laplace_log_disp)`` for exact scaling."""
    from sumpy import kernel as sk

    from volumential.kernels import free_space as fs

    dim = int(integral_kernel.dim)
    if dim not in (1, 2, 3):
        return None
    ds = (sk.AxisTargetDerivative, AxisSourceDerivative, sk.DirectionalDerivative)
    order, cur = 0, integral_kernel
    while hasattr(cur, "inner_kernel"):
        if not isinstance(cur, ds):
            return None
        order, cur = order + 1, cur.inner_kernel
    if isinstance(cur, (fs.RieszPotentialKernel, fs.FractionalLaplacianKernel)):
        sgn = 2.0 if isinstance(cur, fs.RieszPotentialKernel) else -2.0
        return sgn * float(cur.s) - order, False
    if dim not in (2, 3):
        return None
    if isinstance(cur, sk.LaplaceKernel):
        return 2 - order, (dim == 2 and order == 0)
    if order == 0 and (
        repr(integral_kernel) in {f"CstKnl{dim}D", f"ConstantKernel{dim}D"}
        or cur.__class__.__name__ == "ConstantKernel"
    ):
        return dim, False
    return None

def _normalize_scaling_extra_kwargs(
    integral_kernel: Any, n_tables: int, extra_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    opts: dict[str, Any] = dict(extra_kwargs) if extra_kwargs else {}
    sup = inferred_scaling_spec(integral_kernel) is not None
    opts["case_encoding_bias"] = float(
        opts.get("case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT)
    )
    if opts.get("case_encoding_warn_tol") is not None:
        opts["case_encoding_warn_tol"] = float(opts["case_encoding_warn_tol"])
    opts.setdefault("infer_kernel_scaling", int(n_tables) == 1 and sup)
    sc_k, dc_k = "kernel_scaling_code", "kernel_displacement_code"
    if opts.get("infer_kernel_scaling", False) and not sup and sc_k not in opts:
        raise RuntimeError(
            f"infer_kernel_scaling is unsupported for {integral_kernel!r}."
        )
    has_sc, has_dc = sc_k in opts, dc_k in opts
    if has_sc or has_dc:
        opts["infer_kernel_scaling"] = False
        if not (has_sc and has_dc):
            raise ValueError(f"{sc_k} and {dc_k} must be paired")
        if not (isinstance(opts[sc_k], str) and isinstance(opts[dc_k], str)):
            raise TypeError("scaling and displacement code must be strings")
    return opts

def _extent_ratio_expr(power: int | float) -> str:
    if not (isinstance(power, int) or float(power).is_integer()):
        return f"(BOX_extent / table_root_extent) ** ({float(power)!r})"
    if (p := round(power)) == 0:
        return "1.0"
    num, den = (("BOX_extent", "table_root_extent") if p > 0
                else ("table_root_extent", "BOX_extent"))
    if (k := abs(p)) == 1:
        return f"{num} / {den}"
    return f"{' * '.join([num] * k)} / ({' * '.join([den] * k)})"

def get_kernel_scaling_policy(
    integral_kernel: Any, n_tables: int,
    extra_kwargs: Mapping[str, Any] | None = None, box_name: str = "sbox",
) -> KernelScalingPolicy:
    """Return the table-level and scaling policy used for List 1 evaluation."""
    opts = _normalize_scaling_extra_kwargs(integral_kernel, n_tables, extra_kwargs)
    kn = repr(integral_kernel)
    def _s(x: str) -> str:
        return x.replace("BOX", box_name)
    if opts.get("infer_kernel_scaling", False):
        spec = inferred_scaling_spec(integral_kernel)
        assert spec is not None
        pw, has_log = spec
        dc = (
            f"-0.5 / {math.pi!r} * scaling * log(BOX_extent / table_root_extent) "
            "* mode_nmlz[table_lev, sid]" if has_log else "0.0"
        )
        logger.info("scaling from table[0] for %s", kn)
        args = ("canonical_single_table", True, True, 0,
                _s(_extent_ratio_expr(pw)), _s(dc), "0.0", "Exact scaling.")
    elif "kernel_scaling_code" in opts:
        args = ("custom_single_table", False, True, 0,
                _s(opts["kernel_scaling_code"]),
                _s(opts["kernel_displacement_code"]), "0.0", "Custom scaling.")
    elif int(n_tables) == 1:
        args = ("fixed_single_table", False, False, 0, "1.0", "0.0", "0.0",
                "Single fixed table.")
    else:
        lvl = _s(
            "(0 if BOX_level < table_starting_level else "
            "(BOX_level - table_starting_level "
            "if BOX_level - table_starting_level < n_tables else n_tables - 1))"
        )
        args = ("per_level_tables", False, False, None, "1.0", "0.0", lvl,
                "Per-level tables.")
    return KernelScalingPolicy(kn, *args)

def scaling_power_and_log_flag(
    integral_kernel: Any, n_tables: int,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> tuple[int | float, bool] | None:
    """Return ``(extent_power, has_2d_laplace_log_disp)`` if supported, else None."""
    pol = get_kernel_scaling_policy(integral_kernel, n_tables, extra_kwargs)
    if pol.mode in ("fixed_single_table", "per_level_tables"):
        return 0, False
    if pol.mode == "custom_single_table":
        return (0, False) if (
            pol.scaling_code.strip() in ("1", "1.0")
            and pol.displacement_code.strip() in ("0", "0.0")
        ) else None
    return inferred_scaling_spec(integral_kernel)

def check_single_table_source_levels(
    queue: cl.CommandQueue, policy: KernelScalingPolicy,
    neighbor_source_boxes_lists: Any, box_levels: Any, table_starting_level: int,
    *, validation_cache: set[Any] | None = None,
) -> None:
    """Verify source box levels match *table_starting_level* in fixed-table mode."""
    if policy.mode != "fixed_single_table":
        return
    tag, sl = "single_table_source_levels", int(table_starting_level)
    key = (tag, _array_layout_cache_token(neighbor_source_boxes_lists, queue),
           _array_layout_cache_token(box_levels, queue), sl)
    if validation_cache is not None and key in validation_cache:
        return
    if (sboxes := to_host(queue, neighbor_source_boxes_lists)).size:
        levs = to_host(queue, box_levels)[sboxes]
        lo, hi = int(np.min(levs)), int(np.max(levs))
        if lo != hi:
            raise RuntimeError(f"Single unscaled table spans levels ({lo}..{hi}).")
        if lo != sl:
            raise RuntimeError(
                f"Single near-field table level mismatch: {lo} != {sl}; "
                "build per-level tables or a table at the active source level."
            )
    if validation_cache is not None:
        for k in [k for k in validation_cache
                  if isinstance(k, tuple) and k[:1] == (tag,)]:
            validation_cache.discard(k)
        _weak_set_add(validation_cache, key,
                      (neighbor_source_boxes_lists, box_levels))

def warn_case_encoding_drift(
    *, queue: cl.CommandQueue, dim: int, box_centers: Any, box_levels: Any,
    root_extent: float, target_boxes: Any, neighbor_source_boxes_starts: Any,
    neighbor_source_boxes_lists: Any, encoding_shift: int, warn_tol: float | None,
) -> None:
    """Log a warning if any List 1 encoded case vector drifts beyond *warn_tol*."""
    if warn_tol is None:
        return
    tboxes = to_host(queue, target_boxes)
    lists = to_host(queue, neighbor_source_boxes_lists)
    if not len(tboxes) or not len(lists):
        return
    centers, levels = to_host(queue, box_centers), to_host(queue, box_levels)
    pair_t = np.repeat(tboxes, np.diff(to_host(queue, neighbor_source_boxes_starts)))
    s_ext = float(root_extent) * (0.5 ** levels[lists].astype(np.float64))
    raw = ((centers[:dim, pair_t] - centers[:dim, lists]) / s_ext[None, :] * 4.0
           + float(encoding_shift))
    drift = np.abs(raw - np.rint(raw))
    flat = int(np.argmax(drift))
    if (md := float(drift.ravel()[flat])) > float(warn_tol):
        wd, pi = divmod(flat, raw.shape[1])
        logger.warning(
            "List1 case drift %.3e > %.3e (t=%d, s=%d, d=%d, raw=%.17g)", md,
            float(warn_tol), int(pair_t[pi]), int(lists[pi]), int(wd),
            float(raw[wd, pi]),
        )

def _find_directional_source_derivative_kernel(kernel):
    while kernel is not None:
        if isinstance(kernel, DirectionalSourceDerivative):
            return kernel
        kernel = getattr(kernel, "inner_kernel", None)
    return None

def _constant_real_component(comp_data, queue) -> float | None:
    if (arr := to_host(queue, comp_data).ravel()).size == 0:
        return None
    if np.iscomplexobj(arr):
        ac = np.asarray(arr, dtype=np.complex128)
        if not np.all(np.isclose(np.imag(ac), 0.0)):
            raise ValueError("symmetry_source_direction must be real-valued")
        arr = np.real(ac)
    af = np.asarray(arr, dtype=np.float64)
    if af.size > 1 and not np.allclose(af, float(af[0])):
        raise ValueError("symmetry_source_direction must be constant across sources")
    return float(af[0])

def _extract_symmetry_source_direction(out_kernel, source_extra_kwargs, queue):
    dknl = _find_directional_source_derivative_kernel(out_kernel)
    name = getattr(dknl, "dir_vec_name", None) if dknl is not None else None
    if dknl is None or not name or name not in source_extra_kwargs:
        return None
    dim, dvec = int(dknl.dim), source_extra_kwargs[name]
    if (hvec := to_host(queue, dvec)).size == 0:
        return None
    if hvec.dtype == object:
        try:
            rows: list[Any] = list(dvec)
        except TypeError as exc:
            raise ValueError("symmetry_source_direction not vector-like") from exc
        if len(rows) != dim:
            raise ValueError(f"symmetry_source_direction expected {dim} components")
    elif hvec.ndim == 1 and hvec.size == dim:
        rows = [hvec[i : i + 1] for i in range(dim)]
    elif hvec.ndim == 2 and dim in hvec.shape:
        rows = list(hvec if hvec.shape[0] == dim else hvec.T)
    else:
        raise ValueError(f"symmetry_source_direction bad shape {hvec.shape}")
    comps = [_constant_real_component(r, queue) for r in rows]
    return None if any(v is None for v in comps) else np.asarray(comps, np.float64)

def _derive_source_kernels_from_target_kernels(
    target_kernels, *, require_single=True
):
    from pytools import single_valued
    from sumpy.kernel import TargetTransformationRemover

    if not target_kernels:
        return None
    sks = tuple(TargetTransformationRemover()(knl) for knl in target_kernels)
    if not require_single:
        return sks
    try:
        return (single_valued(sks),)
    except (AssertionError, ValueError) as exc:
        raise ValueError(
            "target kernels must share a single source-side kernel"
        ) from exc

def _target_kernels_include_source_derivatives(target_kernels):
    for knl in target_kernels or ():
        cur = knl
        while cur is not None:
            if isinstance(cur, (AxisSourceDerivative, DirectionalSourceDerivative)):
                return True
            cur = getattr(cur, "inner_kernel", None)
    return False
