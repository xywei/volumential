# SPDX-License-Identifier: MIT
"""Backend resolution, Loopty intrinsic detection, and colleague LUTs."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Any, Literal

import loopty
import numpy as np
from loopty import math as lm

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.traversal import _check_dim, list1_case_specs_for_dim


DeviceBackend = Literal["auto", "loopty-c", "opencl", "numpy"]
ResolvedDeviceBackend = Literal["loopty-c", "opencl", "numpy"]
DeviceTraversalMode = Literal[
    "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr", "auto",
]

_HAS_LOOPTY_CLZ64: bool = hasattr(lm, "clz")
_HAS_LOOPTY_EXCLUSIVE_SCAN: bool = hasattr(loopty, "exclusive_scan")
_HAS_LOOPTY_SUBGROUP_BALLOT: bool = hasattr(loopty, "subgroup_ballot")

_RADIX_BITS, _RADIX_BINS = 8, 256
_RADIX_BLOCK_SIZE_CPU, _RADIX_BLOCK_SIZE_GPU = 1024, 256
_SCAN_BLOCK_SIZE, _COOP_LANES, _COOP_STACK_CAP = 256, 32, 192
_MORTON_BITS_2D, _MORTON_BITS_3D = 29, 20
_MAX_LEVEL_2D, _MAX_LEVEL_3D, _C_WALK_LEAF_BATCH = 28, 19, 256


def detect_device_primitives() -> dict[str, bool]:
    """Report availability of upstream Loopty intrinsics vs portable fallbacks."""
    return {
        "loopty_clz64": _HAS_LOOPTY_CLZ64,
        "loopty_exclusive_scan": _HAS_LOOPTY_EXCLUSIVE_SCAN,
        "loopty_subgroup_ballot": _HAS_LOOPTY_SUBGROUP_BALLOT,
        "native_c_available": native_c_available(),
    }


def _reject_out_of_order_queue(queue: Any) -> None:
    """Raise ``ValueError`` if *queue* enables out-of-order OpenCL execution."""
    try:
        import pyopencl as cl
    except ImportError:
        return
    ooo = cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE
    if getattr(queue, "properties", 0) & ooo:
        raise ValueError(
            "backend='opencl' requires an in-order OpenCL command queue"
        )


def resolve_device_backend(
    backend: DeviceBackend = "auto", *, queue: Any | None = None
) -> ResolvedDeviceBackend:
    """Resolve *backend* and optional OpenCL *queue* to a concrete backend."""
    if backend not in ("auto", "loopty-c", "opencl", "numpy"):
        raise ValueError(
            f"unknown backend={backend!r}; expected "
            "'auto', 'loopty-c', 'opencl', or 'numpy'"
        )
    if backend == "opencl":
        if queue is None:
            raise ValueError("backend='opencl' requires a PyOpenCL CommandQueue")
        _reject_out_of_order_queue(queue)
        return "opencl"
    if backend == "loopty-c":
        if not native_c_available():
            raise RuntimeError(
                "backend='loopty-c' requested but no C99 compiler is available"
            )
        return "loopty-c"
    if backend == "numpy":
        return "numpy"
    if queue is not None:
        _reject_out_of_order_queue(queue)
        return "opencl"
    return "loopty-c" if native_c_available() else "numpy"


def _clz64_portable(x: Any) -> Any:
    """Compute 64-bit leading-zero count via ``loopty.math.clz`` or fallback."""
    if _HAS_LOOPTY_CLZ64:
        return lm.clz(x)
    acc, cur = 0, x
    for th, sh in ((1 << 32, 32), (1 << 16, 16), (256, 8), (16, 4), (4, 2), (2, 1)):
        acc = acc + lm.where(cur < th, sh, 0)
        cur = lm.where(cur < th, cur, cur // th)
    return lm.where(x == 0, 64, acc)


@lru_cache(maxsize=2)
def _colleague_lut(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return static ``(parent_col_lut, child_oct_lut)`` of shape ``(2^d, 3^d)``."""
    d = _check_dim(dim)
    n_ch, n_col = 1 << d, 3**d
    offsets = tuple(itertools.product((-1, 0, 1), repeat=d))
    off_to_slot: dict[tuple[int, ...], int] = {
        tuple(off): idx for idx, off in enumerate(offsets)
    }
    parent_col_lut = np.zeros((n_ch, n_col), dtype=np.int32)
    child_oct_lut = np.zeros((n_ch, n_col), dtype=np.int32)
    for oct_id in range(n_ch):
        ob = tuple((oct_id >> a) & 1 for a in range(d))
        for s_idx, delta in enumerate(offsets):
            parent_col_lut[oct_id, s_idx] = off_to_slot[
                tuple((ob[a] + delta[a]) // 2 for a in range(d))
            ]
            child_oct_lut[oct_id, s_idx] = sum(
                ((ob[a] + delta[a]) % 2) << a for a in range(d)
            )
    return parent_col_lut, child_oct_lut


@lru_cache(maxsize=2)
def _colleague_list2_lut(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return static ``(pcol_slot_lut, coct_lut)`` of shape ``(2^d, 6^d - 3^d)``."""
    d = _check_dim(dim)
    n_ch, n_slots = 1 << d, (6**d) - (3**d)
    p_offsets = tuple(itertools.product((-1, 0, 1), repeat=d))
    pcol_lut = np.zeros((n_ch, n_slots), dtype=np.int32)
    coct_lut = np.zeros((n_ch, n_slots), dtype=np.int32)
    for oct_id in range(n_ch):
        ob = tuple((oct_id >> a) & 1 for a in range(d))
        slot = 0
        for p_idx, dp in enumerate(p_offsets):
            for co in range(n_ch):
                if (
                    max(abs(2 * dp[a] + ((co >> a) & 1) - ob[a]) for a in range(d))
                    >= 2
                ):
                    pcol_lut[oct_id, slot], coct_lut[oct_id, slot] = p_idx, co
                    slot += 1
    return pcol_lut, coct_lut


@lru_cache(maxsize=2)
def _colleague_list1_case_lut(
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map every 2:1 List-1 case specification to direct colleague lookups."""
    d = _check_dim(dim)
    n_ch = 1 << d
    specs = list1_case_specs_for_dim(d)
    n_cases = len(specs)
    off_to_slot: dict[tuple[int, ...], int] = {
        tuple(off): idx
        for idx, off in enumerate(itertools.product((-1, 0, 1), repeat=d))
    }
    case_dlev = np.zeros(n_cases, dtype=np.int32)
    same_slot = np.full(n_cases, -1, dtype=np.int32)
    coarser_slot = np.full((n_cases, n_ch), -1, dtype=np.int32)
    finer_lookup = np.full((n_cases, 2), -1, dtype=np.int32)
    for cid, (dlev, off) in enumerate(specs):
        case_dlev[cid] = dlev
        if dlev == 0:
            same_slot[cid] = off_to_slot[off]
        elif dlev == -1:
            pslot = off_to_slot[off]
            for oct_id in range(n_ch):
                if all(
                    off[a] * (2 * ((oct_id >> a) & 1) - 1) >= 0 for a in range(d)
                ):
                    coarser_slot[cid, oct_id] = pslot
        else:
            finer_lookup[cid, 0] = off_to_slot[tuple(off[a] // 2 for a in range(d))]
            finer_lookup[cid, 1] = sum((off[a] % 2) << a for a in range(d))
    return case_dlev, same_slot, coarser_slot, finer_lookup


@lru_cache(maxsize=2)
def _colleague_list34_luts(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return static LUTs ``(l3_col_slot, l3_child_oct, l4_non_touch_mask)``."""
    d = _check_dim(dim)
    n_ch, n_col = 1 << d, 3**d
    offsets = tuple(itertools.product((-1, 0, 1), repeat=d))
    l3_cols, l3_octs = [], []
    for s_idx, delta in enumerate(offsets):
        if any(delta):
            for co in range(n_ch):
                if not all(
                    -1 <= 2 * delta[a] + ((co >> a) & 1) <= 2 for a in range(d)
                ):
                    l3_cols.append(s_idx)
                    l3_octs.append(co)
    l4_mask = np.zeros((n_ch, n_col), dtype=np.int32)
    for oct_id in range(n_ch):
        for p_idx, dp in enumerate(offsets):
            if any(dp) and not all(
                dp[a] * (2 * ((oct_id >> a) & 1) - 1) >= 0 for a in range(d)
            ):
                l4_mask[oct_id, p_idx] = 1
    return np.asarray(l3_cols, np.int32), np.asarray(l3_octs, np.int32), l4_mask
