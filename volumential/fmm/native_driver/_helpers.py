# SPDX-License-Identifier: MIT
"""Low-level array, canonical List-2 class, and wrangler helpers for native FMM."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_host
from volumential._runtime.traversal import NativeTreeGeometry


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl`` array without importing it."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL native driver."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


logger = logging.getLogger(__name__)


#: Native (zero-``boxtree.traversal``) traversal strategy selector.
NativeTraversalMode = Literal[
    "auto",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
]


#: Unified traversal mode selector accepted by drivers and engine configs.
FMMTraversalMode = Literal[
    "boxtree",
    "auto",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
]


#: Valid native traversal mode names.
VALID_NATIVE_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"auto", "implicit_morton", "dual_tree", "explicit_csr"}
)


#: Valid unified traversal mode names (including legacy ``"boxtree"``).
VALID_FMM_TRAVERSAL_MODES: frozenset[str] = frozenset(
    {"boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"}
)


def validate_traversal_mode(mode: str, *, allow_boxtree: bool = True) -> str:
    """Validate *mode* against allowed FMM traversal mode names."""
    valid = (
        VALID_FMM_TRAVERSAL_MODES if allow_boxtree else VALID_NATIVE_TRAVERSAL_MODES
    )
    if not isinstance(mode, str) or mode not in valid:
        raise ValueError(
            f"unknown traversal_mode={mode!r}; expected one of {sorted(valid)}"
        )
    return mode


def _to_host_np(arr: Any, queue: cl.CommandQueue | None = None) -> np.ndarray:
    """Return *arr* as a NumPy ``ndarray`` without mutating the source."""
    if isinstance(arr, np.ndarray):
        return arr
    if queue is not None and _is_cl_array(arr):
        return np.asarray(to_host(queue, arr))
    if hasattr(arr, "get"):
        return np.asarray(arr.get(queue) if queue is not None else arr.get())
    return np.asarray(arr)


def _tree_to_host(tree: Any, queue: cl.CommandQueue) -> Any:
    """Convert a device particle tree to host NumPy without importing ``boxtree``."""
    from dataclasses import fields as dc_fields, is_dataclass, replace

    def _conv(val: Any) -> Any:
        if val is None:
            return None
        if _is_cl_array(val):
            return val.get(queue=queue)
        if isinstance(val, np.ndarray) and val.dtype == object:
            return obj_array_1d([_conv(x) for x in val.flat])
        if isinstance(val, tuple):
            return tuple(_conv(x) for x in val)
        if isinstance(val, list):
            return [_conv(x) for x in val]
        return val

    if is_dataclass(tree):
        updates = {f.name: _conv(getattr(tree, f.name)) for f in dc_fields(tree)}
        return replace(tree, **updates)
    if hasattr(tree, "get"):
        return tree.get(queue)
    return tree


def _to_dev_if_queue(
    arr: np.ndarray, queue: cl.CommandQueue | None
) -> np.ndarray | pyopencl.array.Array:
    """Upload *arr* to *queue* if given, else return a contiguous host array."""
    host = np.ascontiguousarray(arr)
    if queue is None:
        return host
    _, cla = _require_pyopencl()
    return cla.to_device(queue, host)


def _array_nbytes(arr: Any) -> int:
    """Return byte footprint of a NumPy or PyOpenCL array, or ``0`` if ``None``."""
    if arr is None:
        return 0
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        return sum(_array_nbytes(x) for x in arr.flat)
    nbytes = getattr(arr, "nbytes", None)
    if isinstance(nbytes, (int, np.integer)):
        return int(nbytes)
    size = getattr(arr, "size", None)
    dtype = getattr(arr, "dtype", None)
    if size is not None and dtype is not None:
        return int(size) * int(np.dtype(dtype).itemsize)
    return 0


@lru_cache(maxsize=2)
def _canonical_list2_offsets(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return canonical List-2 integer offsets and direct lookup table.

    For same-level well-separated boxes (``well_sep_is_n_away == 1``), the
    integer coordinate difference ``d = coord[tgt] - coord[src]`` satisfies
    ``d[a] in {-3, -2, -1, 0, 1, 2, 3}`` and ``max(|d[a]|) >= 2``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(offsets, lut)`` where ``offsets`` has shape ``(n_classes, dim)``
        (``40`` in 2D, ``316`` in 3D) and ``lut`` maps packed shifted offsets
        in ``[0, 7**dim)`` to ``[0, n_classes)`` (``-1`` for non-List-2).
    """
    if dim == 2:
        offs = [
            (dx, dy)
            for dx in range(-3, 4)
            for dy in range(-3, 4)
            if max(abs(dx), abs(dy)) >= 2
        ]
        lut = np.full(49, -1, dtype=np.int32)
        for cid, (dx, dy) in enumerate(offs):
            lut[(dx + 3) * 7 + (dy + 3)] = cid
    elif dim == 3:
        offs = [
            (dx, dy, dz)
            for dx in range(-3, 4)
            for dy in range(-3, 4)
            for dz in range(-3, 4)
            if max(abs(dx), abs(dy), abs(dz)) >= 2
        ]
        lut = np.full(343, -1, dtype=np.int32)
        for cid, (dx, dy, dz) in enumerate(offs):
            lut[((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)] = cid
    else:
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return np.asarray(offs, dtype=np.int32), lut


def _encode_list2_edge_classes(
    box_coords: np.ndarray,
    tboxes: np.ndarray,
    sboxes: np.ndarray,
    dim: int,
    level_class_offset: int,
) -> np.ndarray:
    """Map same-level List-2 ``(tboxes, sboxes)`` pairs to canonical class IDs."""
    if tboxes.size == 0:
        return np.empty(0, dtype=np.int32)
    _, lut = _canonical_list2_offsets(dim)
    diff = box_coords[tboxes] - box_coords[sboxes]
    if dim == 2:
        packed = (diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)
    else:
        packed = ((diff[:, 0] + 3) * 7 + (diff[:, 1] + 3)) * 7 + (diff[:, 2] + 3)
    local_ids = lut[packed]
    if np.any(local_ids < 0):
        raise ValueError(
            "encountered non-List-2 offset while encoding translation classes"
        )
    return np.ascontiguousarray(
        local_ids + np.int32(level_class_offset), dtype=np.int32
    )


def _group_boxes_by_level(
    box_ids: np.ndarray,
    box_levels: np.ndarray,
    nlevels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort *box_ids* by level (stable within each level) and build level starts."""
    ids = np.ascontiguousarray(box_ids, dtype=np.int32)
    if ids.size == 0:
        return np.empty(0, dtype=np.int32), np.zeros(nlevels + 1, dtype=np.int32)
    levs = box_levels[ids]
    order = np.argsort(levs, kind="stable")
    sorted_ids = np.ascontiguousarray(ids[order], dtype=np.int32)
    counts = np.bincount(levs, minlength=nlevels)
    starts = np.zeros(nlevels + 1, dtype=np.int32)
    np.cumsum(counts[:nlevels], out=starts[1:])
    return sorted_ids, starts


def _extract_structural_box_lists(
    tree: Any,
    geom: NativeTreeGeometry,
    queue: cl.CommandQueue | None,
) -> dict[str, np.ndarray]:
    """Compute O(N_boxes) structural box lists directly from *tree* and *geom*."""
    nboxes = geom.n_boxes
    nlevels = int(getattr(tree, "nlevels", geom.n_levels))
    box_levels = geom.box_levels

    raw_src_nc = getattr(tree, "box_source_counts_nonchild", None)
    if raw_src_nc is not None:
        src_nc = _to_host_np(raw_src_nc, queue)[:nboxes]
        src_mask = src_nc > 0
    else:
        src_mask = geom.is_leaf_mask == 1

    raw_src_cumul = getattr(tree, "box_source_counts_cumul", None)
    if raw_src_cumul is not None:
        src_cumul = _to_host_np(raw_src_cumul, queue)[:nboxes]
        src_parent_mask = (src_cumul > 0) & (geom.is_leaf_mask == 0)
    else:
        geom.ensure_hierarchy()
        assert geom.parent_box_ids is not None
        src_parent_mask = np.zeros(nboxes, dtype=bool)
        cur = np.flatnonzero(src_mask)
        while cur.size > 0:
            parents = geom.parent_box_ids[cur]
            non_root = geom.box_levels[cur] > 0
            parents = np.unique(parents[non_root])
            if parents.size == 0:
                break
            new_p = parents[~src_parent_mask[parents]]
            if new_p.size == 0:
                break
            src_parent_mask[new_p] = True
            cur = new_p

    sources_are_targets = bool(getattr(tree, "sources_are_targets", False))
    if sources_are_targets:
        tgt_mask = src_mask
        totp_mask = src_mask | src_parent_mask
    else:
        raw_tgt_nc = getattr(tree, "box_target_counts_nonchild", None)
        if raw_tgt_nc is not None:
            tgt_nc = _to_host_np(raw_tgt_nc, queue)[:nboxes]
            tgt_mask = tgt_nc > 0
        else:
            tgt_mask = geom.is_leaf_mask == 1

        raw_tgt_cumul = getattr(tree, "box_target_counts_cumul", None)
        if raw_tgt_cumul is not None:
            tgt_cumul = _to_host_np(raw_tgt_cumul, queue)[:nboxes]
            totp_mask = tgt_cumul > 0
        else:
            geom.ensure_hierarchy()
            assert geom.parent_box_ids is not None
            totp_mask = tgt_mask.copy()
            cur = np.flatnonzero(tgt_mask)
            while cur.size > 0:
                non_root = geom.box_levels[cur] > 0
                parents = np.unique(geom.parent_box_ids[cur[non_root]])
                if parents.size == 0:
                    break
                new_p = parents[~totp_mask[parents]]
                if new_p.size == 0:
                    break
                totp_mask[new_p] = True
                cur = new_p

    source_boxes, level_start_source_box_nrs = _group_boxes_by_level(
        np.flatnonzero(src_mask).astype(np.int32), box_levels, nlevels
    )
    source_parent_boxes, level_start_source_parent_box_nrs = _group_boxes_by_level(
        np.flatnonzero(src_parent_mask).astype(np.int32), box_levels, nlevels
    )
    if sources_are_targets:
        target_boxes = source_boxes
        level_start_target_box_nrs = level_start_source_box_nrs
    else:
        target_boxes, level_start_target_box_nrs = _group_boxes_by_level(
            np.flatnonzero(tgt_mask).astype(np.int32), box_levels, nlevels
        )
    totp_boxes, level_start_totp_box_nrs = _group_boxes_by_level(
        np.flatnonzero(totp_mask).astype(np.int32), box_levels, nlevels
    )

    return {
        "source_boxes": source_boxes,
        "level_start_source_box_nrs": level_start_source_box_nrs,
        "source_parent_boxes": source_parent_boxes,
        "level_start_source_parent_box_nrs": level_start_source_parent_box_nrs,
        "target_boxes": target_boxes,
        "level_start_target_box_nrs": level_start_target_box_nrs,
        "target_or_target_parent_boxes": totp_boxes,
        "level_start_target_or_target_parent_box_nrs": level_start_totp_box_nrs,
    }


def _is_boxtree_style_wrangler(wrangler: Any) -> bool:
    """Return ``True`` for raw ``sumpy``/``boxtree`` wranglers taking ``actx``."""
    drv_mod = sys.modules.get("volumential.fmm.driver")
    iface_cls = (
        getattr(drv_mod, "ExpansionWranglerInterface", None)
        if drv_mod is not None
        else None
    )
    is_vol_wrangler = iface_cls is not None and isinstance(wrangler, iface_cls)
    return not is_vol_wrangler and hasattr(wrangler, "tree_indep")


def _resolve_wrangler_actx(wrangler: Any, queue: cl.CommandQueue | None) -> Any:
    """Return the ArrayContext associated with *wrangler*."""
    actx = getattr(wrangler, "_actx", None)
    if actx is not None:
        return actx
    tree_indep = getattr(wrangler, "tree_indep", None)
    setup_actx = getattr(tree_indep, "_setup_actx", None)
    if setup_actx is not None:
        return setup_actx
    if queue is not None:
        from sumpy.array_context import PyOpenCLArrayContext

        return PyOpenCLArrayContext(queue)
    return None


def _call_stage(
    wrangler: Any,
    method_name: str,
    *args: Any,
    actx: Any = None,
    boxtree_style: bool = False,
) -> tuple[Any, Any]:
    """Invoke a wrangler stage, normalizing ``(res, fut)`` vs raw ``res`` returns."""
    fn = getattr(wrangler, method_name)
    if boxtree_style:
        return fn(actx, *args), None
    out = fn(*args)
    if isinstance(out, tuple) and len(out) == 2:
        return out
    return out, None


def _is_sumpy_preprocessed_m2l(wrangler: Any) -> bool:
    """Return ``True`` when *wrangler* uses Sumpy preprocessed/FFT M2L."""
    tree_indep = getattr(wrangler, "tree_indep", None)
    m2l_trans = getattr(tree_indep, "m2l_translation", None)
    return bool(
        m2l_trans is not None
        and getattr(m2l_trans, "use_preprocessing", False)
        and getattr(wrangler, "supports_translation_classes", False)
    )


def _m2l_work_layout(
    wrangler: Any, n_postproc: int
) -> tuple[int, np.dtype[Any], dict[str, Any], dict[str, Any]]:
    """Return the M2L work array's width and dtype, and what they imply.

    A raw Sumpy wrangler may transform real data real-to-complex.  The M2L
    kernel then works on ``n // 2 + 1`` complex entries per box instead of
    ``n``, and the inverse transform must be told ``n``.  The last two results
    are the keyword arguments of ``tree_indep.m2l`` and of the inverse
    ``run_opencl_fft`` for that; a Sumpy without real transforms gets none.
    """
    dtype = np.dtype(wrangler.preprocessed_mpole_dtype)
    if not getattr(wrangler, "m2l_use_real_fft", False):
        return n_postproc, dtype, {}, {}
    return (
        n_postproc // 2 + 1,
        np.result_type(dtype, np.complex64),
        {"m2l_use_real_fft": True},
        {"n": n_postproc},
    )
