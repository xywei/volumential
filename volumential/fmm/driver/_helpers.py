# SPDX-License-Identifier: MIT
"""Array normalization, finiteness, coincident-tree, and close-list helpers."""

from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Callable, MutableMapping
from typing import TYPE_CHECKING, Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_host
from volumential._runtime.tensor_ops import contains_nonfinite
from volumential.fmm.driver._protocols import TimingRecorder, logger


if TYPE_CHECKING:
    import pyopencl as cl


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl`` array without importing it."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL driver paths."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


_COINCIDENT_WARN_STATE: dict[str, bool] = {"emitted": False}


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _cast_source_field_dtype(field: Any, dtype: Any) -> Any:
    target_dtype = np.dtype(dtype)
    if isinstance(field, np.ndarray):
        try:
            return field.astype(target_dtype, copy=False)
        except (TypeError, ValueError):
            return field
    field_dtype = getattr(field, "dtype", None)
    if field_dtype is not None:
        try:
            if np.dtype(field_dtype) == target_dtype:
                return field
        except (TypeError, ValueError):
            pass
    return (
        field.astype(target_dtype)
        if hasattr(field, "astype")
        else np.asarray(field, dtype=target_dtype)
    )


def _normalize_matrix_source_fields(
    values: Any, expected_length: int | None, field_name: str
) -> list[Any]:
    if expected_length is None:
        raise ValueError(
            f"{field_name} has ndim=2 but source length is unknown. "
            "Pass multiple source fields as an object array/list in (nfields,) form."
        )
    nrows, ncols = int(values.shape[0]), int(values.shape[1])
    if nrows == expected_length and ncols == expected_length:
        raise ValueError(
            f"{field_name} has ambiguous square shape {values.shape}; "
            "use an object array/list or an explicit (nfields, npoints) array."
        )
    if nrows == expected_length:
        if ncols == 1:
            return [values[:, 0]]
        raise ValueError(
            f"{field_name} has point-major shape {values.shape}. "
            "Use object-array/list input or transpose to (nfields, npoints)."
        )
    if ncols == expected_length:
        return [values[i] for i in range(nrows)]
    raise ValueError(
        f"{field_name} has shape {values.shape}, but one axis must match "
        f"the source count ({expected_length})."
    )


def _normalize_source_fields(
    values: Any,
    dtype: Any,
    *,
    expected_length: int | None = None,
    field_name: str = "source",
) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype == object:
        if values.ndim <= 1:
            fields = list(values.flat)
        elif values.ndim == 2:
            fields = _normalize_matrix_source_fields(
                values, expected_length, field_name
            )
        else:
            raise ValueError(
                f"{field_name} must be 1D or 2D, got ndim={values.ndim}"
            )
    elif isinstance(values, (list, tuple)):
        arr = np.asarray(values)
        if arr.ndim == 1 and arr.dtype != object:
            fields = [arr]
        elif arr.ndim == 2 and arr.dtype != object and expected_length is not None:
            fields = _normalize_matrix_source_fields(
                arr, expected_length, field_name
            )
        else:
            fields = list(values)
    elif hasattr(values, "ndim") and values.ndim == 2:
        fields = _normalize_matrix_source_fields(
            values, expected_length, field_name
        )
    elif hasattr(values, "ndim") and values.ndim > 2:
        raise ValueError(f"{field_name} must be 1D or 2D, got ndim={values.ndim}")
    else:
        fields = [values]
    return obj_array_1d([_cast_source_field_dtype(f, dtype) for f in fields])


def _is_obj_array(values: Any) -> bool:
    return isinstance(values, np.ndarray) and values.dtype == object


def _as_obj_array(potentials: Any) -> np.ndarray:
    return (
        potentials if _is_obj_array(potentials) else obj_array_1d([potentials])
    )


def _consume_stage_zero(wrangler: Any) -> bool:
    if getattr(wrangler, "_last_stage_zero", False):
        wrangler._last_stage_zero = False
        return True
    return False


def _add_obj_arrays(
    lhs: Any,
    rhs: Any,
    *,
    inplace: bool = False,
    empty: Callable[..., np.ndarray] | None = None,
) -> Any:
    """Add two potentials, in *lhs* arrays if *inplace* and shapes/dtypes fit.

    A new host array for a sum comes from ``empty(name, shape, dtype)`` if given.
    """
    lhs_oa, rhs_oa = _as_obj_array(lhs), _as_obj_array(rhs)
    if len(lhs_oa) != len(rhs_oa):
        raise ValueError("incompatible potential vector lengths")
    added = []
    for left, right in zip(lhs_oa, rhs_oa, strict=True):
        if (
            inplace
            and _is_cl_array(left)
            and _is_cl_array(right)
            and left.dtype == np.result_type(left.dtype, right.dtype)
            and left.shape == right.shape
        ):
            acc = left
            acc += right
            added.append(acc)
        elif (
            inplace
            and isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == np.result_type(left.dtype, right.dtype)
            and left.shape == right.shape
        ):
            added.append(np.add(left, right, out=left))
        elif (
            empty is not None
            and isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.shape == right.shape
        ):
            dtype = np.result_type(left.dtype, right.dtype)
            total = empty(f"potential {len(added)}", left.shape, dtype)
            added.append(np.add(left, right, out=total))
        else:
            added.append(left + right)
    if len(added) == 1 and not (_is_obj_array(lhs) or _is_obj_array(rhs)):
        return added[0]
    return obj_array_1d(added)


class _CombinedTimingFuture:
    """Sum multiple per-field timing futures into a scalar wall-time future."""

    def __init__(self, futures: list[Any]) -> None:
        self.futures = list(futures)

    def __call__(self) -> float:
        total = 0.0
        for fut in self.futures:
            val = fut() if fut is not None else None
            total += float(val) if isinstance(val, (int, float)) else np.nan
        return total


def _contains_nonfinite(
    values: Any, queue: cl.CommandQueue | None = None
) -> bool:
    for entry in _as_obj_array(values):
        if _is_cl_array(entry):
            if entry.size and entry.dtype.kind in "fc":
                q = queue if queue is not None else entry.queue
                if q is not None:
                    if contains_nonfinite(q, entry):
                        return True
                elif not np.all(np.isfinite(entry.get())):
                    return True
        else:
            arr = entry.get() if hasattr(entry, "get") else entry
            if not np.all(np.isfinite(arr)):
                return True
    return False


def _build_inverse_user_permutation(
    user_ids: Any, nitems: int, *, offset: int = 0
) -> np.ndarray | None:
    user_ids = np.asarray(user_ids)
    if user_ids.ndim != 1 or len(user_ids) != nitems:
        return None
    local = user_ids - int(offset)
    if np.any(local < 0) or np.any(local >= nitems):
        return None
    inv = np.full(nitems, -1, dtype=np.int64)
    inv[local] = np.arange(nitems, dtype=np.int64)
    return None if np.any(inv < 0) else inv


def _axes_allclose(
    sources: Any,
    targets: Any,
    dim: int,
    queue: Any,
    src_perm: np.ndarray | None = None,
    tgt_perm: np.ndarray | None = None,
) -> bool:
    for ax in range(int(dim)):
        sc = to_host(queue, sources[ax])
        tc = to_host(queue, targets[ax])
        if src_perm is not None:
            sc = sc[src_perm]
        if tgt_perm is not None:
            tc = tc[tgt_perm]
        if sc.shape != tc.shape:
            return False
        cdtype = np.result_type(sc.dtype, tc.dtype)
        atol = (
            max(1e-12, 64 * float(np.finfo(cdtype).eps))
            if np.issubdtype(cdtype, np.floating)
            else 0.0
        )
        if not np.allclose(sc, tc, rtol=0.0, atol=atol):
            return False
    return True


def _looks_like_coincident_source_target_setup(tree: Any, queue: Any) -> bool:
    if tree is None or getattr(tree, "sources_are_targets", False):
        return False
    ns = getattr(tree, "nsources", None)
    nt = getattr(tree, "ntargets", None)
    sources = getattr(tree, "sources", None)
    targets = getattr(tree, "targets", None)
    dim = getattr(tree, "dimensions", None)
    if any(v is None for v in (ns, nt, sources, targets, dim)) or int(ns) != int(nt):
        return False

    raw_usrc = getattr(tree, "user_source_ids", None)
    raw_utgt = getattr(tree, "user_target_ids", None)
    usrc = None if raw_usrc is None else to_host(queue, raw_usrc)
    utgt = None if raw_utgt is None else to_host(queue, raw_utgt)
    if usrc is None or utgt is None:
        return _axes_allclose(sources, targets, dim, queue)
    usrc, utgt = np.asarray(usrc), np.asarray(utgt)
    if usrc.shape != utgt.shape:
        return False
    if np.array_equal(usrc, utgt):
        return _axes_allclose(sources, targets, dim, queue)

    src_inv = _build_inverse_user_permutation(usrc, int(ns), offset=0)
    tgt_inv = _build_inverse_user_permutation(
        utgt, int(nt), offset=int(np.min(utgt))
    )
    if src_inv is None or tgt_inv is None:
        return False
    return _axes_allclose(sources, targets, dim, queue, src_inv, tgt_inv)


def _maybe_guard_coincident_source_target_tree(
    tree: Any, queue: Any, cache: MutableMapping[Any, bool] | None = None
) -> bool:
    looks: bool | None = None
    if cache is not None:
        try:
            looks = cache.get(tree)
        except TypeError:
            looks = None
    if looks is None:
        looks = _looks_like_coincident_source_target_setup(tree, queue)
        if cache is not None:
            with contextlib.suppress(TypeError):
                cache[tree] = looks
    if not looks:
        return False

    message = (
        "tree.sources_are_targets is False, but source/target geometry appears "
        "coincident (matching counts with equivalent user-id mappings, including "
        "offset user_target_ids, or coordinate-only fallback when user_target_ids "
        "are unavailable). Build the tree with targets=None when evaluating on "
        "source nodes."
    )
    if _env_flag_enabled("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE"):
        raise ValueError(message)
    pkg = sys.modules.get("volumential.fmm.driver")
    emitted = (
        bool(getattr(pkg, "_COINCIDENT_TREE_WARNING_EMITTED", False))
        if pkg is not None
        else _COINCIDENT_WARN_STATE["emitted"]
    )
    if not emitted:
        logger.warning(message)
        _COINCIDENT_WARN_STATE["emitted"] = True
        if pkg is not None:
            pkg._COINCIDENT_TREE_WARNING_EMITTED = True
    return True


def _get_extent_close_lists(
    traversal: Any, extent_aware: bool
) -> list[tuple[str, Any, Any]]:
    lists: list[tuple[str, Any, Any]] = []
    for size in ("smaller", "bigger"):
        starts = getattr(traversal, f"from_sep_close_{size}_starts", None)
        if starts is None:
            continue
        if not extent_aware:
            raise ValueError(
                "traversal has extent-based close interactions; "
                "pass extent_aware=True to evaluate them directly"
            )
        lists.append(
            (size, starts, getattr(traversal, f"from_sep_close_{size}_lists"))
        )
    return lists


def _apply_extent_close_lists(
    traversal: Any,
    close_lists: list[tuple[str, Any, Any]],
    wrangler: Any,
    src_weights: Any,
    potentials: Any,
    recorder: TimingRecorder | None,
) -> Any:
    for size, starts, lists in close_lists:
        correction, fut = wrangler.eval_direct_p2p(
            traversal.target_boxes, starts, lists, src_weights
        )
        potentials = _add_obj_arrays(potentials, correction)
        if recorder is not None:
            recorder.add(f"close_p2p_{size}", fut)
    return potentials
