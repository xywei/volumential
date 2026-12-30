# SPDX-License-Identifier: MIT
"""Canonical-orbit metadata, unpacking, host caches, and device matrix upload.

Provides lightweight orbit metadata containers, arithmetic/dense canonical matrix
unpacking, device-resident matrix staging (including transposed layouts for
coalesced GPU reads), and lazy alternate-layout resolution.
"""

from __future__ import annotations

import hashlib
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import resolve_transform_kind


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL List 1 execution."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


# {{{ Data containers & canonical-orbit unpacking


@dataclass(frozen=True)
class GroupedOrbitMetadata:
    """Lightweight canonical-orbit metadata without materialized ``(n_q, n_q)`` matrices."""

    case_to_orbit: np.ndarray  # (n_cases,) int32
    case_fwd_perm: np.ndarray  # (n_cases, n_q) int32
    case_inv_perm: np.ndarray  # (n_cases, n_q) int32
    case_sign: np.ndarray  # (n_cases,) int8
    canon_cases: np.ndarray  # (n_orbits,) int32
    case_indices: np.ndarray  # (n_enc,) int32
    encoding_base: int
    encoding_shift: int
    n_q_points: int
    n_tables: int
    n_orbits: int
    dim: int
    quad_order: int


@dataclass(frozen=True)
class GroupedOrbitMatrices:
    """Canonical-orbit interaction matrices and per-case symmetry permutations."""

    canonical_matrices: np.ndarray  # (n_tables, n_orbits, n_q, n_q)
    case_to_orbit: np.ndarray  # (n_cases,) int32
    case_fwd_perm: np.ndarray  # (n_cases, n_q) int32
    case_inv_perm: np.ndarray  # (n_cases, n_q) int32
    case_sign: np.ndarray  # (n_cases,) int8
    mode_nmlz: np.ndarray  # (n_tables, n_q)
    exterior_mode_nmlz: np.ndarray  # (n_tables, n_q)
    case_indices: np.ndarray  # (n_enc,) int32
    encoding_base: int
    encoding_shift: int
    n_q_points: int
    n_tables: int
    dim: int
    canon_cases: np.ndarray | None = None  # (n_orbits,) int32

    @property
    def n_orbits(self) -> int:
        """Number of canonical case orbits stored in ``canonical_matrices``."""
        return int(self.canonical_matrices.shape[1])


@dataclass(frozen=True)
class GroupedOrbitDeviceData:
    """Device buffers for :class:`GroupedOrbitMatrices` cached per context.

    Stores only the single canonical-matrix layout optimal for the target
    device to avoid duplicating table VRAM: ``canon_mats_dev`` (``[mat, s, t]``,
    unit-stride in target ``t`` across GPU warp lanes) on GPUs, or
    ``canon_mats_T_dev`` (``[mat, t, s]``, unit-stride in source ``s`` for CPU
    SIMD dot products) on CPUs.
    """

    canon_mats_T_dev: pyopencl.array.Array | None  # (n_mats, n_q, n_q) [mat, t, s] (CPU)
    case_inv_perm_dev: pyopencl.array.Array  # (n_cases, n_q) int32
    case_fwd_perm_dev: pyopencl.array.Array  # (n_cases, n_q) int32
    mode_nmlz0_dev: pyopencl.array.Array  # (n_q,)
    exterior_mode_nmlz_dev: pyopencl.array.Array  # (n_tables, n_q)
    canon_mats_dev: pyopencl.array.Array | None = None  # (n_mats, n_q, n_q) [mat, s, t] (GPU)
    _lazy_alt_mats: dict[str, pyopencl.array.Array] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True)
class List1CanonicalCSRPlan:
    """Cached device-resident CSR plan for the Loopty canonical-orbit evaluator."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    box_gather_idx_dev: pyopencl.array.Array  # (n_active_boxes, n_q) int64
    target_gather_idx_dev: pyopencl.array.Array  # (n_tboxes, n_q) int64
    csr_starts_dev: pyopencl.array.Array  # (n_tboxes + 1,) int32
    pair_sbox_dev: pyopencl.array.Array  # (max(n_pairs, 1),) int32
    pair_mat_id_dev: pyopencl.array.Array  # (max(n_pairs, 1),) int32
    pair_case_dev: pyopencl.array.Array  # (max(n_pairs, 1),) int32
    pair_scale_dev: pyopencl.array.Array  # (max(n_pairs, 1),) float64
    disp_source_factor_dev: pyopencl.array.Array | None  # (n_active_boxes,) float64
    target_ext_table_lev_dev: pyopencl.array.Array | None  # (n_tboxes,) int32
    target_ext_scale_dev: pyopencl.array.Array | None  # (n_tboxes,) float64
    box_gather_idx_i32_dev: pyopencl.array.Array | None = None  # (n_active_boxes, n_q) int32
    target_gather_idx_i32_dev: pyopencl.array.Array | None = None  # (n_tboxes, n_q) int32
    csr_counts_i32_dev: pyopencl.array.Array | None = None  # (n_tboxes,) int32 (CPU staged only)
    max_pairs: int = 0
    pair_sbox_rows_dev: pyopencl.array.Array | None = None  # (n_pairs,) int32
    pair_mat_id_rows_dev: pyopencl.array.Array | None = None  # (n_pairs,) int32
    pair_case_rows_dev: pyopencl.array.Array | None = None  # (n_pairs,) int32
    pair_scale_rows_dev: pyopencl.array.Array | None = None  # (n_pairs,) float64
    _gpu_plan_cache: Any = field(
        default_factory=weakref.WeakKeyDictionary,
        init=False,
        repr=False,
        compare=False,
    )


def _arithmetic_block_window(
    c0: int,
    s0: int,
    s1: int,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compact rows and signs of source rows ``s0:s1`` of canonical case *c0*."""
    from volumential.tables.orbits import (
        decode_mode_axes_all,
        evaluate_case_compact_arithmetic_entries,
    )

    axes_raw = decode_mode_axes_all(q_order**dim, q_order, dim)
    return evaluate_case_compact_arithmetic_entries(
        int(c0),
        s_raw=axes_raw[s0:s1, None, :],
        t_raw=axes_raw[None, :, :],
        case_orbit_ranks=recon["case_orbit_ranks"],
        case_value_offsets=recon["case_value_offsets"],
        case_axis_perm=recon["case_axis_perm"],
        case_axis_sign=recon["case_axis_sign"],
        case_axis_group=recon["case_axis_group"],
        axis_sign_power=recon["axis_sign_power"],
        axis_direction_signs=recon["axis_direction_signs"],
        direction_sign_axis=int(recon["direction_sign_axis"]),
        q_order=q_order,
        dim=dim,
    )


def _dense_block_window(
    c0: int,
    s0: int,
    s1: int,
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray],
    n_q: int,
    scale_dtype: np.dtype,
    entry_map: Any,
    *,
    ones_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Value positions, scales and validity of source rows ``s0:s1`` of case *c0*.

    Each source mode ``s`` is moved by the transform the online symmetry
    maps choose for it, and the entry it lands on is read either from the
    per-entry arrays or, when *entry_map* is given, through the closed-form
    fold (sign cast to *scale_dtype*, as the per-entry scales are); the
    scale is then multiplied by the transform's sign.
    """
    mode_qpoint_map = symmetry_maps["mode_qpoint_map"]
    mode_case_map = symmetry_maps["mode_case_map"]
    mode_case_scale = symmetry_maps.get("mode_case_scale")
    if mode_case_scale is None:
        mode_case_scale = np.ones((n_q, mode_case_map.shape[1]), dtype=ones_dtype)

    s_idx = np.arange(s0, s1, dtype=np.int64)[:, None]
    t_idx = np.arange(n_q, dtype=np.int64)[None, :]
    s_sym = mode_qpoint_map[s_idx, s_idx]
    t_sym = mode_qpoint_map[s_idx, t_idx]
    pair_sym = s_sym * n_q + t_sym
    c_sym = mode_case_map[s_idx, c0]
    m_sign = mode_case_scale[s_idx, c0]
    full_id = c_sym.astype(np.int64) * (n_q * n_q) + pair_sym
    if entry_map is None:
        eid = table_entry_ids[full_id]
        esign = table_entry_scales[full_id] * m_sign
        return eid, esign, eid >= 0
    pos, sign = entry_map.positions_and_signs(full_id)
    esign = sign.astype(scale_dtype) * m_sign
    return pos, esign, np.ones(pos.shape, dtype=bool)


def _unpack_arithmetic_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
    *,
    window: int | None = None,
) -> np.ndarray:
    """Unpack canonical case matrices from arithmetic ORBIT data, a window of rows at a time."""
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES, _window_rows

    n_q = q_order**dim
    rows = _window_rows(n_q, ORBIT_BLOCK_WINDOW_ENTRIES if window is None else window)
    out = np.empty((table_data.shape[0], len(canon_cases), n_q, n_q), dtype=table_data.dtype)
    for o_idx, c0 in enumerate(canon_cases.tolist()):
        for s0 in range(0, n_q, rows):
            s1 = min(n_q, s0 + rows)
            entry_id, entry_sign = _arithmetic_block_window(
                int(c0), s0, s1, recon, q_order, dim
            )
            out[:, o_idx, s0:s1, :] = table_data[:, entry_id] * entry_sign[None, :, :]
    return out


def _unpack_dense_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray],
    n_q: int,
    *,
    entry_map: Any = None,
    window: int | None = None,
    promote_dtype: bool = False,
) -> np.ndarray:
    """Unpack canonical case matrices from dense ORBIT maps, a window of rows at a time.

    The per-entry arrays *table_entry_ids* and *table_entry_scales* are
    read, or, when *entry_map* (a
    :class:`~volumential.tables.orbits.ReducedEntryMap`) is given, the
    closed-form fold, with the sign in the dtype of *table_entry_scales*.
    """
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES, _window_rows

    rows = _window_rows(n_q, ORBIT_BLOCK_WINDOW_ENTRIES if window is None else window)
    scale_dtype = np.asarray(table_entry_scales).dtype
    out: np.ndarray | None = (
        None
        if promote_dtype
        else np.empty((table_data.shape[0], len(canon_cases), n_q, n_q), dtype=table_data.dtype)
    )
    for o_idx, c0 in enumerate(canon_cases.tolist()):
        for s0 in range(0, n_q, rows):
            s1 = min(n_q, s0 + rows)
            eid, esign, valid = _dense_block_window(
                int(c0), s0, s1, table_entry_ids, table_entry_scales,
                symmetry_maps, n_q, scale_dtype, entry_map,
                ones_dtype=table_data.dtype,
            )
            vals = table_data[:, np.where(valid, eid, 0)] * esign[None, :, :]
            if not np.all(valid):
                vals = np.where(valid[None, :, :], vals, 0)
            if out is None:
                out = np.empty((table_data.shape[0], len(canon_cases), n_q, n_q), dtype=vals.dtype)
            out[:, o_idx, s0:s1, :] = vals
    assert out is not None
    return out


_GROUPED_ORBIT_BASE_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ...]] = OrderedDict()


def _recon_maps_fingerprint(recon_maps: dict[str, Any]) -> tuple[Any, ...]:
    """Return a deterministic content fingerprint for orbit reconstruction maps."""
    parts: list[tuple[str, str, tuple[int, ...], str]] = []
    for name in ("transform_qpoint_map", "transform_case_map", "transform_signs"):
        arr = np.ascontiguousarray(recon_maps[name])
        digest = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()
        parts.append((name, arr.dtype.str, arr.shape, digest))
    return tuple(parts)


def build_grouped_orbit_metadata(
    table0,
    n_tables: int,
    base: int,
    shift: int,
) -> GroupedOrbitMetadata:
    """Build lightweight canonical-orbit index metadata without unpacking matrices."""
    recon_maps = table0._get_orbit_reconstruction_maps()
    cache_key = (table0._orbit_cache_key(), _recon_maps_fingerprint(recon_maps))
    cached = _GROUPED_ORBIT_BASE_CACHE.get(cache_key)
    if cached is not None:
        _GROUPED_ORBIT_BASE_CACHE.move_to_end(cache_key)
        case_to_orbit, case_fwd_perm, case_inv_perm, case_sign, canon_cases = cached
    else:
        n_cases = int(table0.n_cases)
        t_qmap = np.asarray(recon_maps["transform_qpoint_map"], dtype=np.int32)
        t_cmap = np.asarray(recon_maps["transform_case_map"], dtype=np.int32)
        t_signs = np.asarray(recon_maps["transform_signs"], dtype=np.int8)

        # For each case c, choose the group transform g minimizing t_cmap[g, c]
        best_g = np.argmin(t_cmap, axis=0)
        canon_cases, case_to_orbit_i = np.unique(
            t_cmap[best_g, np.arange(n_cases)], return_inverse=True
        )
        case_to_orbit = case_to_orbit_i.astype(np.int32)
        case_fwd_perm = np.ascontiguousarray(t_qmap[best_g], dtype=np.int32)
        case_inv_perm = np.ascontiguousarray(np.argsort(case_fwd_perm, axis=1), dtype=np.int32)
        case_sign = np.ascontiguousarray(t_signs[best_g], dtype=np.int8)
        canon_cases = np.ascontiguousarray(canon_cases, dtype=np.int32)
        _GROUPED_ORBIT_BASE_CACHE[cache_key] = (
            case_to_orbit, case_fwd_perm, case_inv_perm, case_sign, canon_cases
        )
        while len(_GROUPED_ORBIT_BASE_CACHE) > 32:
            _GROUPED_ORBIT_BASE_CACHE.popitem(last=False)

    return GroupedOrbitMetadata(
        case_to_orbit=case_to_orbit,
        case_fwd_perm=case_fwd_perm,
        case_inv_perm=case_inv_perm,
        case_sign=case_sign,
        canon_cases=canon_cases,
        case_indices=np.ascontiguousarray(table0.case_indices, dtype=np.int32),
        encoding_base=int(base),
        encoding_shift=int(shift),
        n_q_points=int(table0.n_q_points),
        n_tables=int(n_tables),
        n_orbits=int(canon_cases.size),
        dim=int(table0.dim),
        quad_order=int(table0.quad_order),
    )


def unpack_single_orbit_matrix(
    table_data_combined: np.ndarray,
    orbit_meta: GroupedOrbitMetadata,
    tlev: int,
    oid: int,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Unpack one ``(n_q, n_q)`` canonical orbit matrix for ``(tlev, oid)`` on demand.

    Rows are filled a window at a time; a dense reconstruction that carries
    an ``"entry_map"`` reads the reduced values through it instead of
    through *table_entry_ids* and *table_entry_scales*.
    """
    t = int(tlev)
    c0_arr = np.array([int(orbit_meta.canon_cases[int(oid)])], dtype=np.int32)
    row_slice = table_data_combined[t : t + 1]
    if reconstruction_info["kind"] in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        mats = _unpack_arithmetic_canonical_matrices(
            row_slice, c0_arr, reconstruction_info, int(orbit_meta.quad_order), int(orbit_meta.dim)
        )
    else:
        assert symmetry_maps is not None
        mats = _unpack_dense_canonical_matrices(
            row_slice, c0_arr, table_entry_ids, table_entry_scales, symmetry_maps,
            int(orbit_meta.n_q_points), entry_map=reconstruction_info.get("entry_map"),
            promote_dtype=True,
        )
    return np.ascontiguousarray(mats[0, 0])


def build_grouped_orbit_matrices(
    table0,
    table_data_combined: np.ndarray,
    mode_nmlz_combined: np.ndarray,
    exterior_mode_nmlz_combined: np.ndarray,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
    base: int,
    shift: int,
) -> GroupedOrbitMatrices:
    """Unpack canonical case orbits and per-case symmetry permutations once."""
    meta = build_grouped_orbit_metadata(
        table0, int(table_data_combined.shape[0]), base, shift
    )
    kind = reconstruction_info["kind"]
    if kind in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        canon_mats = _unpack_arithmetic_canonical_matrices(
            table_data_combined,
            meta.canon_cases,
            reconstruction_info,
            meta.quad_order,
            meta.dim,
        )
    else:
        assert symmetry_maps is not None
        canon_mats = _unpack_dense_canonical_matrices(
            table_data_combined,
            meta.canon_cases,
            table_entry_ids,
            table_entry_scales,
            symmetry_maps,
            meta.n_q_points,
            entry_map=reconstruction_info.get("entry_map"),
        )

    return GroupedOrbitMatrices(
        canonical_matrices=canon_mats,
        case_to_orbit=meta.case_to_orbit,
        case_fwd_perm=meta.case_fwd_perm,
        case_inv_perm=meta.case_inv_perm,
        case_sign=meta.case_sign,
        mode_nmlz=np.ascontiguousarray(mode_nmlz_combined),
        exterior_mode_nmlz=np.ascontiguousarray(exterior_mode_nmlz_combined),
        case_indices=meta.case_indices,
        encoding_base=meta.encoding_base,
        encoding_shift=meta.encoding_shift,
        n_q_points=meta.n_q_points,
        n_tables=meta.n_tables,
        dim=meta.dim,
        canon_cases=meta.canon_cases,
    )


def _to_device_transposed(queue: cl.CommandQueue, cm_flat: np.ndarray) -> pyopencl.array.Array:
    """Upload ``(n_mats, n, n)`` matrices transposed, a window of matrices at a time.

    The same device array as uploading ``swapaxes(cm_flat, -1, -2)`` made
    contiguous, without that whole-array host copy: each window is
    transposed into a host buffer of at most
    :data:`~volumential.tables.orbits.ORBIT_BLOCK_WINDOW_ENTRIES` entries
    (one matrix at least) and copied to its place.
    """
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES

    cl, cla = _require_pyopencl()
    n_mats = int(cm_flat.shape[0])
    per_mat = int(cm_flat.shape[1]) * int(cm_flat.shape[2])
    out = cla.empty(queue, cm_flat.shape, cm_flat.dtype)
    if n_mats == 0 or per_mat == 0:
        return out
    step = max(1, ORBIT_BLOCK_WINDOW_ENTRIES // per_mat)
    for start in range(0, n_mats, step):
        stop = min(n_mats, start + step)
        part = np.ascontiguousarray(np.swapaxes(cm_flat[start:stop], -1, -2))
        cl.enqueue_copy(
            queue, out.data, part,
            dst_offset=start * per_mat * cm_flat.dtype.itemsize,
        )
    return out


def upload_grouped_orbit_matrices(
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    *,
    transform: str = "auto",
) -> GroupedOrbitDeviceData:
    """Upload :class:`GroupedOrbitMatrices` arrays to the OpenCL device once.

    Uploads only the layout optimal for *queue*'s device: ``canon_mats_dev``
    (``[mat, s, t]``) on GPUs for coalesced warp loads in target ``t``, or
    ``canon_mats_T_dev`` (``[mat, t, s]``) on CPUs for contiguous SIMD dot
    products in source ``s``.
    """
    _, cla = _require_pyopencl()
    n_q_val = orbit_data.n_q_points
    kind, _ = resolve_transform_kind(queue, transform)
    cm_flat = np.ascontiguousarray(
        orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val)
    )
    if kind == "gpu":
        canon_mats_dev: pyopencl.array.Array | None = cla.to_device(queue, cm_flat)
        canon_mats_T_dev: pyopencl.array.Array | None = None
    else:
        canon_mats_dev = None
        canon_mats_T_dev = _to_device_transposed(queue, cm_flat)
    return GroupedOrbitDeviceData(
        canon_mats_T_dev=canon_mats_T_dev,
        case_inv_perm_dev=cla.to_device(queue, orbit_data.case_inv_perm),
        case_fwd_perm_dev=cla.to_device(queue, orbit_data.case_fwd_perm),
        mode_nmlz0_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.mode_nmlz[0])
        ),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.exterior_mode_nmlz)
        ),
        canon_mats_dev=canon_mats_dev,
    )


def _resolve_orbit_mats_dev(
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    orbit_dev: GroupedOrbitDeviceData,
    *,
    transposed: bool,
) -> pyopencl.array.Array:
    """Return device canonical matrices in ``[mat, t, s]`` or ``[mat, s, t]`` layout.

    Uses the primary device buffer when it matches *transposed*; only uploads
    the alternate layout lazily when a caller forces a cross-device transform
    (e.g. ``transform='gpu'`` on a CPU-uploaded :class:`GroupedOrbitDeviceData`).
    """
    primary = orbit_dev.canon_mats_T_dev if transposed else orbit_dev.canon_mats_dev
    if primary is not None:
        return primary
    key = "T" if transposed else "N"
    cached = orbit_dev._lazy_alt_mats.get(key)
    if cached is not None:
        return cached
    _, cla = _require_pyopencl()
    n_q_val = orbit_data.n_q_points
    cm_flat = np.ascontiguousarray(
        orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val)
    )
    _, cla = _require_pyopencl()
    buf = _to_device_transposed(queue, cm_flat) if transposed else cla.to_device(queue, cm_flat)
    orbit_dev._lazy_alt_mats[key] = buf
    return buf


# }}}
