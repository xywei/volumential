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

_COINCIDENT_WARN_STATE: dict[str, bool] = {"emitted": False}


def _is_cl_array(obj: Any) -> bool:
    cls = getattr(sys.modules.get("pyopencl.array"), "Array", None)
    return cls is not None and isinstance(obj, cls)


def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _is_obj_array(values: Any) -> bool:
    return isinstance(values, np.ndarray) and values.dtype == object


def _as_obj_array(potentials: Any) -> Any:
    return potentials if _is_obj_array(potentials) else obj_array_1d([potentials])


def _consume_stage_zero(wrangler: Any) -> bool:
    if not getattr(wrangler, "_last_stage_zero", False):
        return False
    wrangler._last_stage_zero = False
    return True


def _cast_source_field_dtype(field: Any, dtype: Any) -> Any:
    dt = np.dtype(dtype)
    if isinstance(field, np.ndarray):
        with contextlib.suppress(TypeError, ValueError):
            return field.astype(dt, copy=False)
        return field
    fdt = getattr(field, "dtype", None)
    with contextlib.suppress(TypeError, ValueError):
        if fdt is not None and np.dtype(fdt) == dt:
            return field
    return field.astype(dt) if hasattr(field, "astype") else np.asarray(field, dt)


def _normalize_matrix_source_fields(
    values: Any, expected_length: int | None, field_name: str
) -> list[Any]:
    if expected_length is None:
        raise ValueError(
            f"{field_name} has ndim=2 but source length is unknown; "
            "pass an object array/list in (nfields,) form."
        )
    nr, nc = int(values.shape[0]), int(values.shape[1])
    if nr == expected_length and nc == expected_length:
        raise ValueError(
            f"{field_name} has ambiguous square shape {values.shape}; "
            "use an object array/list or explicit (nfields, npoints) array."
        )
    if nr == expected_length:
        if nc == 1:
            return [values[:, 0]]
        raise ValueError(
            f"{field_name} has point-major shape {values.shape}. "
            "Use object-array/list input or transpose to (nfields, npoints)."
        )
    if nc == expected_length:
        return [values[i] for i in range(nr)]
    raise ValueError(
        f"{field_name} has shape {values.shape}; one axis must match "
        f"source count ({expected_length})."
    )


def _normalize_source_fields(
    values: Any, dtype: Any, *, expected_length: int | None = None,
    field_name: str = "source",
) -> Any:
    if isinstance(values, (list, tuple)):
        arr = np.asarray(values)
        if arr.ndim == 1 and arr.dtype != object:
            fields: list[Any] = [arr]
        elif arr.ndim == 2 and arr.dtype != object and expected_length is not None:
            fields = _normalize_matrix_source_fields(
                arr, expected_length, field_name
            )
        else:
            fields = list(values)
    elif (ndim := getattr(values, "ndim", 0)) > 2:
        raise ValueError(f"{field_name} must be 1D or 2D, got ndim={ndim}")
    elif ndim == 2:
        fields = _normalize_matrix_source_fields(values, expected_length, field_name)
    elif _is_obj_array(values):
        fields = list(values.flat)
    else:
        fields = [values]
    return obj_array_1d([_cast_source_field_dtype(f, dtype) for f in fields])


def _add_array_inplace(lhs: Any, rhs: Any) -> Any:
    if (
        _is_cl_array(lhs) and _is_cl_array(rhs) and lhs.shape == rhs.shape
        and lhs.dtype == np.result_type(lhs.dtype, rhs.dtype)
    ):
        lhs += rhs
        return lhs
    return lhs + rhs


def _add_obj_arrays(
    lhs: Any, rhs: Any, *, inplace: bool = False,
    empty: Callable[..., np.ndarray] | None = None,
) -> Any:
    loa, roa = _as_obj_array(lhs), _as_obj_array(rhs)
    if len(loa) != len(roa):
        raise ValueError("incompatible potential vector lengths")
    out = []
    for l_i, r_i in zip(loa, roa, strict=True):
        same = getattr(l_i, "shape", None) == getattr(r_i, "shape", None)
        if inplace and same and _is_cl_array(l_i) and _is_cl_array(r_i):
            out.append(_add_array_inplace(l_i, r_i))
        elif isinstance(l_i, np.ndarray) and isinstance(r_i, np.ndarray) and same:
            dt = np.result_type(l_i.dtype, r_i.dtype)
            if inplace and l_i.dtype == dt:
                out.append(np.add(l_i, r_i, out=l_i))
            elif empty is not None:
                out.append(
                    np.add(l_i, r_i, out=empty(f"pot {len(out)}", l_i.shape, dt))
                )
            else:
                out.append(l_i + r_i)
        else:
            out.append(l_i + r_i)
    return (
        out[0] if (len(out) == 1 and not (_is_obj_array(lhs) or _is_obj_array(rhs)))
        else obj_array_1d(out)
    )


class _CombinedTimingFuture:
    """Sum multiple per-field timing futures into a scalar wall-time future."""

    def __init__(self, futures: list[Any]) -> None:
        self.futures = list(futures)

    def __call__(self) -> float:
        tot = 0.0
        for f in self.futures:
            v = f() if f is not None else None
            tot += float(v) if isinstance(v, (int, float)) else np.nan
        return tot


def _contains_nonfinite(
    values: Any, queue: cl.CommandQueue | None = None
) -> bool:
    for e in _as_obj_array(values):
        if _is_cl_array(e):
            if e.size and e.dtype.kind in "fc":
                q = e.queue if queue is None else queue
                if (
                    contains_nonfinite(q, e) if q is not None
                    else not np.all(np.isfinite(e.get()))
                ):
                    return True
        elif not np.all(np.isfinite(e.get() if hasattr(e, "get") else e)):
            return True
    return False


def _build_inverse_user_permutation(
    user_ids: Any, nitems: int, *, offset: int = 0
) -> np.ndarray | None:
    ids = np.asarray(user_ids)
    if ids.ndim != 1 or len(ids) != nitems:
        return None
    loc = ids - int(offset)
    if np.any((loc < 0) | (loc >= nitems)):
        return None
    inv = np.full(nitems, -1, dtype=np.int64)
    inv[loc] = np.arange(nitems, dtype=np.int64)
    return None if np.any(inv < 0) else inv


def _axes_allclose(
    sources: Any, targets: Any, dim: int, queue: Any,
    src_perm: np.ndarray | None = None, tgt_perm: np.ndarray | None = None,
) -> bool:
    for ax in range(int(dim)):
        sc, tc = to_host(queue, sources[ax]), to_host(queue, targets[ax])
        sc = sc if src_perm is None else sc[src_perm]
        tc = tc if tgt_perm is None else tc[tgt_perm]
        if sc.shape != tc.shape:
            return False
        cdt = np.result_type(sc.dtype, tc.dtype)
        atol = (
            max(1e-12, 64 * float(np.finfo(cdt).eps))
            if np.issubdtype(cdt, np.floating) else 0.0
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
    if (
        ns is None or nt is None or sources is None
        or targets is None or dim is None or int(ns) != int(nt)
    ):
        return False
    rus = getattr(tree, "user_source_ids", None)
    rut = getattr(tree, "user_target_ids", None)
    if rus is None or rut is None:
        return _axes_allclose(sources, targets, dim, queue)
    us, ut = np.asarray(to_host(queue, rus)), np.asarray(to_host(queue, rut))
    if us.shape != ut.shape:
        return False
    if np.array_equal(us, ut):
        return _axes_allclose(sources, targets, dim, queue)
    si = _build_inverse_user_permutation(us, int(ns), offset=0)
    ti = _build_inverse_user_permutation(ut, int(nt), offset=int(np.min(ut)))
    return si is not None and ti is not None and _axes_allclose(
        sources, targets, dim, queue, si, ti
    )


def _maybe_guard_coincident_source_target_tree(
    tree: Any, queue: Any, cache: MutableMapping[Any, bool] | None = None
) -> bool:
    looks: bool | None = None
    if cache is not None:
        with contextlib.suppress(TypeError):
            looks = cache.get(tree)
    if looks is None:
        looks = _looks_like_coincident_source_target_setup(tree, queue)
        if cache is not None:
            with contextlib.suppress(TypeError):
                cache[tree] = looks
    if not looks:
        return False
    msg = (
        "tree.sources_are_targets is False, but source/target geometry appears "
        "coincident (matching counts with equivalent user-id mappings, including "
        "offset user_target_ids, or coordinate-only fallback when user_target_ids "
        "are unavailable). Build the tree with targets=None when evaluating on "
        "source nodes."
    )
    if _env_flag_enabled("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE"):
        raise ValueError(msg)
    pkg: Any = sys.modules.get("volumential.fmm.driver")
    emitted = (
        bool(getattr(pkg, "_COINCIDENT_TREE_WARNING_EMITTED", False))
        if pkg is not None else _COINCIDENT_WARN_STATE["emitted"]
    )
    if not emitted:
        logger.warning(msg)
        _COINCIDENT_WARN_STATE["emitted"] = True
        if pkg is not None:
            pkg._COINCIDENT_TREE_WARNING_EMITTED = True
    return True


def _get_extent_close_lists(
    traversal: Any, extent_aware: bool
) -> list[tuple[str, Any, Any]]:
    lists: list[tuple[str, Any, Any]] = []
    for sz in ("smaller", "bigger"):
        if (st := getattr(traversal, f"from_sep_close_{sz}_starts", None)) is None:
            continue
        if not extent_aware:
            raise ValueError(
                "traversal has extent-based close interactions; "
                "pass extent_aware=True to evaluate them directly"
            )
        lists.append((sz, st, getattr(traversal, f"from_sep_close_{sz}_lists")))
    return lists


def _apply_extent_close_lists(
    traversal: Any, close_lists: list[tuple[str, Any, Any]], wrangler: Any,
    src_weights: Any, potentials: Any, recorder: TimingRecorder | None,
) -> Any:
    for sz, st, ls in close_lists:
        corr, fut = wrangler.eval_direct_p2p(
            traversal.target_boxes, st, ls, src_weights
        )
        potentials = _add_obj_arrays(potentials, corr)
        if recorder is not None:
            recorder.add(f"close_p2p_{sz}", fut)
    return potentials
