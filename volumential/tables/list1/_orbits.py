# SPDX-License-Identifier: MIT
"""Canonical-orbit & implicit-:math:`B_d` metadata, unpacking, host geometry, and device upload."""

from __future__ import annotations

import hashlib
import math
import weakref
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import resolve_transform_kind
from volumential.tables import table as _tbl
from volumential.tables.orbits import CovariantDerivativeOrbitSpec
from volumential.tables.table import (
    CovariantDerivativeTableSet,
    NearFieldInteractionTable,
)
from volumential.tables.table._helpers import _require_pyopencl


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


@dataclass(frozen=True)
class GroupedOrbitMetadata:
    """Lightweight canonical-orbit metadata without materialized ``(n_q, n_q)`` matrices."""

    case_to_orbit: np.ndarray
    case_fwd_perm: np.ndarray
    case_inv_perm: np.ndarray
    case_sign: np.ndarray
    canon_cases: np.ndarray
    case_indices: np.ndarray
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

    canonical_matrices: np.ndarray
    case_to_orbit: np.ndarray
    case_fwd_perm: np.ndarray
    case_inv_perm: np.ndarray
    case_sign: np.ndarray
    mode_nmlz: np.ndarray
    exterior_mode_nmlz: np.ndarray
    case_indices: np.ndarray
    encoding_base: int
    encoding_shift: int
    n_q_points: int
    n_tables: int
    dim: int
    canon_cases: np.ndarray | None = None

    @property
    def n_orbits(self) -> int:
        """Number of canonical case orbits stored in ``canonical_matrices``."""
        return int(self.canonical_matrices.shape[1])


@dataclass(frozen=True)
class GroupedOrbitDeviceData:
    """Device buffers for :class:`GroupedOrbitMatrices` cached per context."""

    canon_mats_T_dev: pyopencl.array.Array | None
    case_inv_perm_dev: pyopencl.array.Array
    case_fwd_perm_dev: pyopencl.array.Array
    mode_nmlz0_dev: pyopencl.array.Array
    exterior_mode_nmlz_dev: pyopencl.array.Array
    canon_mats_dev: pyopencl.array.Array | None = None
    _lazy_alt_mats: dict[str, pyopencl.array.Array] = field(default_factory=dict, init=False, repr=False, compare=False)


@dataclass(frozen=True)
class List1CanonicalCSRPlan:
    """Cached device-resident CSR plan for the Loopty canonical-orbit evaluator."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    box_gather_idx_dev: pyopencl.array.Array
    target_gather_idx_dev: pyopencl.array.Array
    csr_starts_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_mat_id_dev: pyopencl.array.Array
    pair_case_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array
    disp_source_factor_dev: pyopencl.array.Array | None
    target_ext_table_lev_dev: pyopencl.array.Array | None
    target_ext_scale_dev: pyopencl.array.Array | None
    box_gather_idx_i32_dev: pyopencl.array.Array | None = None
    target_gather_idx_i32_dev: pyopencl.array.Array | None = None
    csr_counts_i32_dev: pyopencl.array.Array | None = None
    max_pairs: int = 0
    pair_sbox_rows_dev: pyopencl.array.Array | None = None
    pair_mat_id_rows_dev: pyopencl.array.Array | None = None
    pair_case_rows_dev: pyopencl.array.Array | None = None
    pair_scale_rows_dev: pyopencl.array.Array | None = None
    _gpu_plan_cache: Any = field(default_factory=weakref.WeakKeyDictionary, init=False, repr=False, compare=False)


@dataclass(frozen=True)
class ImplicitBdOrbitDeviceData:
    """Zero-``case_fwd_perm`` device buffers for implicit-:math:`B_d` List 1 evaluation."""

    canon_mats_T_dev: pyopencl.array.Array | None
    canon_mats_dev: pyopencl.array.Array | None
    mode_nmlz0_dev: pyopencl.array.Array
    exterior_mode_nmlz_dev: pyopencl.array.Array
    dim: int
    quad_order: int
    n_q_points: int
    n_tables: int
    n_orbits: int
    _host_canon_mats: np.ndarray | None = field(default=None, repr=False, compare=False)
    _lazy_alt_mats: dict[str, pyopencl.array.Array] = field(default_factory=dict, init=False, repr=False, compare=False)

    def vram_bytes(self) -> int:
        """Total device memory in bytes occupied by canonical matrices and normalizers."""
        return int(self.mode_nmlz0_dev.nbytes + self.exterior_mode_nmlz_dev.nbytes + (self.canon_mats_dev.nbytes if self.canon_mats_dev is not None else 0) + (self.canon_mats_T_dev.nbytes if self.canon_mats_T_dev is not None else 0))


@dataclass(frozen=True)
class List1ImplicitBdCSRPlan:
    """Cached zero-``case_fwd_perm`` CSR plan using 1-byte ``pair_b_code`` per pair."""

    dim: int
    quad_order: int
    n_q_points: int
    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    box_gather_idx_dev: pyopencl.array.Array
    target_gather_idx_dev: pyopencl.array.Array
    csr_starts_dev: pyopencl.array.Array
    pair_sbox_dev: pyopencl.array.Array
    pair_mat_id_dev: pyopencl.array.Array
    pair_b_code_dev: pyopencl.array.Array
    pair_scale_dev: pyopencl.array.Array
    disp_source_factor_dev: pyopencl.array.Array | None = None
    target_ext_table_lev_dev: pyopencl.array.Array | None = None
    target_ext_scale_dev: pyopencl.array.Array | None = None

    def pair_metadata_bytes(self) -> int:
        """Total device memory in bytes of per-pair CSR arrays."""
        return int(self.csr_starts_dev.nbytes + self.pair_sbox_dev.nbytes + self.pair_mat_id_dev.nbytes + self.pair_b_code_dev.nbytes + self.pair_scale_dev.nbytes)


@dataclass(frozen=True)
class CovariantOrbitDeviceBundle:
    """Device-resident canonical orbit matrices for a covariant derivative/tensor family."""

    spec: CovariantDerivativeOrbitSpec
    orbit_dev: ImplicitBdOrbitDeviceData
    canonical_mat_offsets: dict[tuple[int, ...], int]
    canonical_n_orbits: dict[tuple[int, ...], int]
    canonical_case_to_orbit: dict[tuple[int, ...], np.ndarray]
    gallery_vecs: tuple[tuple[int, ...], ...]
    case_encode: Callable[[Sequence[int]], int]
    case_indices: np.ndarray
    encoding_base: int
    encoding_shift: int

    def vram_bytes(self) -> int:
        """Total device VRAM in bytes of all canonical component tables."""
        return self.orbit_dev.vram_bytes()


def _arithmetic_block_window(c0: int, s0: int, s1: int, recon: dict[str, Any], q_order: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Compact rows and signs of source rows ``s0:s1`` of canonical case *c0*."""
    from volumential.tables import orbits as _orb

    axes_raw = _orb.decode_mode_axes_all(q_order**dim, q_order, dim)
    return _orb.evaluate_case_compact_arithmetic_entries(
        int(c0), s_raw=axes_raw[s0:s1, None, :], t_raw=axes_raw[None, :, :],
        case_orbit_ranks=recon["case_orbit_ranks"], case_value_offsets=recon["case_value_offsets"],
        case_axis_perm=recon["case_axis_perm"], case_axis_sign=recon["case_axis_sign"],
        case_axis_group=recon["case_axis_group"], axis_sign_power=recon["axis_sign_power"],
        axis_direction_signs=recon["axis_direction_signs"],
        direction_sign_axis=int(recon["direction_sign_axis"]), q_order=q_order, dim=dim,
    )


def _dense_block_window(
    c0: int, s0: int, s1: int, table_entry_ids: np.ndarray, table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray], n_q: int, scale_dtype: np.dtype, entry_map: Any, *, ones_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Value positions, scales and validity of source rows ``s0:s1`` of case *c0*."""
    mqm, mcm = symmetry_maps["mode_qpoint_map"], symmetry_maps["mode_case_map"]
    mcs = symmetry_maps.get("mode_case_scale")
    if mcs is None:
        mcs = np.ones((n_q, mcm.shape[1]), dtype=ones_dtype)
    s_idx, t_idx = np.arange(s0, s1, dtype=np.int64)[:, None], np.arange(n_q, dtype=np.int64)[None, :]
    full_id = mcm[s_idx, c0].astype(np.int64) * (n_q * n_q) + mqm[s_idx, s_idx] * n_q + mqm[s_idx, t_idx]
    m_sign = mcs[s_idx, c0]
    if entry_map is None:
        eid = table_entry_ids[full_id]
        return eid, table_entry_scales[full_id] * m_sign, eid >= 0
    pos, sign = entry_map.positions_and_signs(full_id)
    return pos, sign.astype(scale_dtype) * m_sign, np.ones(pos.shape, dtype=bool)


def _unpack_windowed_matrices(
    table_data: np.ndarray, canon_cases: np.ndarray, n_q: int, window: int | None,
    block_fn: Callable[[int, int, int], np.ndarray], *, promote_dtype: bool = False,
) -> np.ndarray:
    """Fill ``(n_tables, n_orbits, n_q, n_q)`` canonical matrices one source-row window at a time."""
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES, _window_rows

    rows = _window_rows(n_q, ORBIT_BLOCK_WINDOW_ENTRIES if window is None else window)
    out: np.ndarray | None = None if promote_dtype else np.empty((table_data.shape[0], len(canon_cases), n_q, n_q), dtype=table_data.dtype)
    for o_idx, c0 in enumerate(canon_cases.tolist()):
        for s0 in range(0, n_q, rows):
            s1 = min(n_q, s0 + rows)
            vals = block_fn(int(c0), s0, s1)
            if out is None:
                out = np.empty((table_data.shape[0], len(canon_cases), n_q, n_q), dtype=vals.dtype)
            out[:, o_idx, s0:s1, :] = vals
    assert out is not None
    return out


def _unpack_arithmetic_canonical_matrices(
    table_data: np.ndarray, canon_cases: np.ndarray, recon: dict[str, Any], q_order: int, dim: int, *, window: int | None = None
) -> np.ndarray:
    """Unpack canonical case matrices from arithmetic ORBIT data, a window of rows at a time."""
    def _blk(c0: int, s0: int, s1: int) -> np.ndarray:
        eid, esign = _arithmetic_block_window(c0, s0, s1, recon, q_order, dim)
        return table_data[:, eid] * esign[None, :, :]

    return _unpack_windowed_matrices(table_data, canon_cases, q_order**dim, window, _blk)


def _unpack_dense_canonical_matrices(
    table_data: np.ndarray, canon_cases: np.ndarray, table_entry_ids: np.ndarray, table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray], n_q: int, *, entry_map: Any = None, window: int | None = None, promote_dtype: bool = False,
) -> np.ndarray:
    """Unpack canonical case matrices from dense ORBIT maps, a window of rows at a time."""
    scale_dt = np.asarray(table_entry_scales).dtype

    def _blk(c0: int, s0: int, s1: int) -> np.ndarray:
        eid, esign, valid = _dense_block_window(
            c0, s0, s1, table_entry_ids, table_entry_scales, symmetry_maps, n_q, scale_dt, entry_map, ones_dtype=table_data.dtype
        )
        vals = table_data[:, np.where(valid, eid, 0)] * esign[None, :, :]
        return vals if np.all(valid) else np.where(valid[None, :, :], vals, 0)

    return _unpack_windowed_matrices(table_data, canon_cases, n_q, window, _blk, promote_dtype=promote_dtype)


_GROUPED_ORBIT_BASE_CACHE: OrderedDict[tuple[Any, ...], tuple[np.ndarray, ...]] = OrderedDict()


def _recon_maps_fingerprint(recon_maps: dict[str, Any]) -> tuple[Any, ...]:
    """Return a deterministic content fingerprint for orbit reconstruction maps."""
    return tuple(
        (name, arr.dtype.str, arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest())
        for name in ("transform_qpoint_map", "transform_case_map", "transform_signs")
        for arr in (np.ascontiguousarray(recon_maps[name]),)
    )


def build_grouped_orbit_metadata(table0, n_tables: int, base: int, shift: int) -> GroupedOrbitMetadata:
    """Build lightweight canonical-orbit index metadata without unpacking matrices."""
    recon_maps = table0._get_orbit_reconstruction_maps()
    cache_key = (table0._orbit_cache_key(), _recon_maps_fingerprint(recon_maps))
    cached = _GROUPED_ORBIT_BASE_CACHE.get(cache_key)
    if cached is not None:
        _GROUPED_ORBIT_BASE_CACHE.move_to_end(cache_key)
        c2o, fwd, inv, sgn, ccases = cached
    else:
        t_qmap = np.asarray(recon_maps["transform_qpoint_map"], dtype=np.int32)
        t_cmap = np.asarray(recon_maps["transform_case_map"], dtype=np.int32)
        t_signs = np.asarray(recon_maps["transform_signs"], dtype=np.int8)
        best_g = np.argmin(t_cmap, axis=0)
        ccases, c2o_i = np.unique(t_cmap[best_g, np.arange(int(table0.n_cases))], return_inverse=True)
        c2o, fwd = c2o_i.astype(np.int32), np.ascontiguousarray(t_qmap[best_g], dtype=np.int32)
        inv = np.ascontiguousarray(np.argsort(fwd, axis=1), dtype=np.int32)
        sgn, ccases = np.ascontiguousarray(t_signs[best_g], dtype=np.int8), np.ascontiguousarray(ccases, dtype=np.int32)
        _GROUPED_ORBIT_BASE_CACHE[cache_key] = (c2o, fwd, inv, sgn, ccases)
        while len(_GROUPED_ORBIT_BASE_CACHE) > 32:
            _GROUPED_ORBIT_BASE_CACHE.popitem(last=False)
    return GroupedOrbitMetadata(
        case_to_orbit=c2o, case_fwd_perm=fwd, case_inv_perm=inv, case_sign=sgn, canon_cases=ccases,
        case_indices=np.ascontiguousarray(table0.case_indices, dtype=np.int32),
        encoding_base=int(base), encoding_shift=int(shift), n_q_points=int(table0.n_q_points),
        n_tables=int(n_tables), n_orbits=int(ccases.size), dim=int(table0.dim), quad_order=int(table0.quad_order),
    )


def _unpack_canon_dispatch(
    table_data: np.ndarray, canon_cases: np.ndarray, meta: GroupedOrbitMetadata, recon: dict[str, Any],
    eids: np.ndarray, escales: np.ndarray, sym_maps: dict[str, np.ndarray] | None, *, promote_dtype: bool = False,
) -> np.ndarray:
    """Dispatch canonical matrix unpacking across arithmetic and dense modes."""
    if recon["kind"] in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        return _unpack_arithmetic_canonical_matrices(table_data, canon_cases, recon, int(meta.quad_order), int(meta.dim))
    assert sym_maps is not None
    return _unpack_dense_canonical_matrices(
        table_data, canon_cases, eids, escales, sym_maps, int(meta.n_q_points),
        entry_map=recon.get("entry_map"), promote_dtype=promote_dtype,
    )


def unpack_single_orbit_matrix(
    table_data_combined: np.ndarray, orbit_meta: GroupedOrbitMetadata, tlev: int, oid: int,
    reconstruction_info: dict[str, Any], table_entry_ids: np.ndarray, table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Unpack one ``(n_q, n_q)`` canonical orbit matrix for ``(tlev, oid)`` on demand."""
    t = int(tlev)
    mats = _unpack_canon_dispatch(
        table_data_combined[t : t + 1], np.array([int(orbit_meta.canon_cases[int(oid)])], dtype=np.int32),
        orbit_meta, reconstruction_info, table_entry_ids, table_entry_scales, symmetry_maps, promote_dtype=True,
    )
    return np.ascontiguousarray(mats[0, 0])


def build_grouped_orbit_matrices(
    table0, table_data_combined: np.ndarray, mode_nmlz_combined: np.ndarray, exterior_mode_nmlz_combined: np.ndarray,
    reconstruction_info: dict[str, Any], table_entry_ids: np.ndarray, table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None, base: int, shift: int,
) -> GroupedOrbitMatrices:
    """Unpack canonical case orbits and per-case symmetry permutations once."""
    meta = build_grouped_orbit_metadata(table0, int(table_data_combined.shape[0]), base, shift)
    canon_mats = _unpack_canon_dispatch(
        table_data_combined, meta.canon_cases, meta, reconstruction_info, table_entry_ids, table_entry_scales, symmetry_maps
    )
    return GroupedOrbitMatrices(
        canonical_matrices=canon_mats, case_to_orbit=meta.case_to_orbit, case_fwd_perm=meta.case_fwd_perm,
        case_inv_perm=meta.case_inv_perm, case_sign=meta.case_sign,
        mode_nmlz=np.ascontiguousarray(mode_nmlz_combined), exterior_mode_nmlz=np.ascontiguousarray(exterior_mode_nmlz_combined),
        case_indices=meta.case_indices, encoding_base=meta.encoding_base, encoding_shift=meta.encoding_shift,
        n_q_points=meta.n_q_points, n_tables=meta.n_tables, dim=meta.dim, canon_cases=meta.canon_cases,
    )


def _to_device_transposed(queue: cl.CommandQueue, cm_flat: np.ndarray) -> pyopencl.array.Array:
    """Upload ``(n_mats, n, n)`` matrices transposed, a window of matrices at a time."""
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES

    cl, cla = _require_pyopencl()
    n_mats, per_mat = int(cm_flat.shape[0]), int(cm_flat.shape[1]) * int(cm_flat.shape[2])
    out = cla.empty(queue, cm_flat.shape, cm_flat.dtype)
    if n_mats == 0 or per_mat == 0:
        return out
    step = max(1, ORBIT_BLOCK_WINDOW_ENTRIES // per_mat)
    for start in range(0, n_mats, step):
        part = np.ascontiguousarray(np.swapaxes(cm_flat[start : min(n_mats, start + step)], -1, -2))
        cl.enqueue_copy(queue, out.data, part, dst_offset=start * per_mat * cm_flat.dtype.itemsize)
    return out


def _upload_orbit_base_buffers(
    queue: cl.CommandQueue, cm_flat: np.ndarray, mode_nmlz0: np.ndarray, ext_nmlz: np.ndarray, transform: str = "auto"
) -> tuple[pyopencl.array.Array | None, pyopencl.array.Array | None, pyopencl.array.Array, pyopencl.array.Array]:
    """Upload optimal-layout canonical matrices together with mode/exterior normalizers."""
    _, cla = _require_pyopencl()
    mats_dev, mats_T_dev = (cla.to_device(queue, cm_flat), None) if resolve_transform_kind(queue, transform)[0] == "gpu" else (None, _to_device_transposed(queue, cm_flat))
    return mats_dev, mats_T_dev, cla.to_device(queue, np.ascontiguousarray(mode_nmlz0)), cla.to_device(queue, np.ascontiguousarray(ext_nmlz))


def _resolve_lazy_mats(
    queue: cl.CommandQueue, primary: pyopencl.array.Array | None, alt_cache: dict[str, pyopencl.array.Array],
    *, transposed: bool, get_cm_flat: Callable[[], np.ndarray],
) -> pyopencl.array.Array:
    """Return *primary* or lazily materialize and cache the alternate layout."""
    if primary is not None:
        return primary
    key = "T" if transposed else "N"
    if key not in alt_cache:
        _, cla = _require_pyopencl()
        cm = get_cm_flat()
        alt_cache[key] = _to_device_transposed(queue, cm) if transposed else cla.to_device(queue, cm)
    return alt_cache[key]


def upload_grouped_orbit_matrices(queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices, *, transform: str = "auto") -> GroupedOrbitDeviceData:
    """Upload :class:`GroupedOrbitMatrices` arrays to the OpenCL device once."""
    _, cla = _require_pyopencl()
    n_q_val = orbit_data.n_q_points
    cm_flat = np.ascontiguousarray(orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val))
    mats_dev, mats_T_dev, nmlz0_dev, ext_dev = _upload_orbit_base_buffers(queue, cm_flat, orbit_data.mode_nmlz[0], orbit_data.exterior_mode_nmlz, transform)
    return GroupedOrbitDeviceData(mats_T_dev, cla.to_device(queue, orbit_data.case_inv_perm), cla.to_device(queue, orbit_data.case_fwd_perm), nmlz0_dev, ext_dev, mats_dev)


def _resolve_orbit_mats_dev(queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices, orbit_dev: GroupedOrbitDeviceData, *, transposed: bool) -> pyopencl.array.Array:
    """Return device canonical matrices in ``[mat, t, s]`` or ``[mat, s, t]`` layout."""
    n_q_val = orbit_data.n_q_points
    return _resolve_lazy_mats(
        queue, orbit_dev.canon_mats_T_dev if transposed else orbit_dev.canon_mats_dev, orbit_dev._lazy_alt_mats,
        transposed=transposed, get_cm_flat=lambda: np.ascontiguousarray(orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val)),
    )


def _make_implicit_bd_dev(
    queue: cl.CommandQueue, cm_flat: np.ndarray, mode_nmlz0: np.ndarray, ext_nmlz: np.ndarray,
    dim: int, q_val: int, n_q_val: int, n_tables: int, n_orbits: int, transform: str,
) -> ImplicitBdOrbitDeviceData:
    """Upload canonical matrices and normalizers into :class:`ImplicitBdOrbitDeviceData`."""
    mats_dev, mats_T_dev, nmlz0_dev, ext_dev = _upload_orbit_base_buffers(queue, cm_flat, mode_nmlz0, ext_nmlz, transform)
    return ImplicitBdOrbitDeviceData(mats_T_dev, mats_dev, nmlz0_dev, ext_dev, dim, q_val, n_q_val, n_tables, n_orbits, cm_flat)


def upload_implicit_bd_orbit_matrices(queue: cl.CommandQueue, orbit_data: GroupedOrbitMatrices, *, transform: str = "auto") -> ImplicitBdOrbitDeviceData:
    """Upload canonical orbit matrices without ``case_fwd_perm`` or ``case_inv_perm``."""
    n_q_val, dim = int(orbit_data.n_q_points), int(orbit_data.dim)
    q_val = round(n_q_val ** (1.0 / dim))
    if q_val**dim != n_q_val:
        raise ValueError(f"n_q_points={n_q_val} is not a perfect {dim}-th power")
    cm_flat = np.ascontiguousarray(orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val))
    return _make_implicit_bd_dev(queue, cm_flat, orbit_data.mode_nmlz[0], orbit_data.exterior_mode_nmlz, dim, q_val, n_q_val, int(orbit_data.n_tables), int(orbit_data.n_orbits), transform)


def _resolve_implicit_bd_mats_dev(queue: cl.CommandQueue, orbit_dev: ImplicitBdOrbitDeviceData, *, transposed: bool) -> pyopencl.array.Array:
    """Return canonical orbit matrices in ``[mat, t, s]`` or ``[mat, s, t]`` layout."""
    def _get_cm() -> np.ndarray:
        if orbit_dev._host_canon_mats is not None:
            return orbit_dev._host_canon_mats
        other = orbit_dev.canon_mats_dev if transposed else orbit_dev.canon_mats_T_dev
        assert other is not None
        cm = np.ascontiguousarray(other.get(queue=queue))
        return cm if transposed else np.ascontiguousarray(np.swapaxes(cm, -1, -2))

    return _resolve_lazy_mats(queue, orbit_dev.canon_mats_T_dev if transposed else orbit_dev.canon_mats_dev, orbit_dev._lazy_alt_mats, transposed=transposed, get_cm_flat=_get_cm)


def build_covariant_orbit_device_data(queue: cl.CommandQueue, table_set: CovariantDerivativeTableSet, *, eval_dtype: np.dtype | type = np.float64, transform: str = "auto") -> CovariantOrbitDeviceBundle:
    """Unpack and upload ONLY the canonical component tables of *table_set* to device."""
    dt, spec = np.dtype(eval_dtype), table_set.spec
    mats_parts, offsets, n_orbits_map, c2o_map, cur = [], {}, {}, {}, 0
    first_orbit: GroupedOrbitMatrices | None = None
    first_tbl: NearFieldInteractionTable | None = None
    for comp in spec.canonical_components:
        tbl = table_set.canonical_tables[comp]
        first_tbl = tbl if first_tbl is None else first_tbl
        raw = _tbl._unpack_raw_orbit_matrices([tbl], dt)
        first_orbit = raw if first_orbit is None else first_orbit
        cm = np.ascontiguousarray(raw.canonical_matrices.reshape(-1, raw.n_q_points, raw.n_q_points), dtype=dt)
        offsets[comp], n_orbits_map[comp], c2o_map[comp] = cur, int(raw.n_orbits), raw.case_to_orbit
        mats_parts.append(cm)
        cur += int(cm.shape[0])
    assert first_orbit is not None and first_tbl is not None
    combined = np.ascontiguousarray(np.concatenate(mats_parts, axis=0), dtype=dt)
    orbit_dev = _make_implicit_bd_dev(
        queue, combined, np.asarray(first_orbit.mode_nmlz[0], dtype=dt), np.asarray(first_orbit.exterior_mode_nmlz, dtype=dt),
        int(first_tbl.dim), int(first_tbl.quad_order), int(first_tbl.n_q_points), 1, int(combined.shape[0]), transform,
    )
    return CovariantOrbitDeviceBundle(
        spec, orbit_dev, offsets, n_orbits_map, c2o_map,
        tuple(tuple(int(v) for v in vec) for vec in first_tbl.interaction_case_vecs),
        first_tbl.case_encode, np.ascontiguousarray(first_tbl.case_indices, dtype=np.int32),
        int(first_orbit.encoding_base), int(first_orbit.encoding_shift),
    )


def _prepare_list1_host_geometry(
    *, n_q: int, box_levels: np.ndarray, box_target_starts: np.ndarray, box_target_counts: np.ndarray,
    particle_local_ids: np.ndarray, target_boxes: np.ndarray, neighbor_source_boxes_starts: np.ndarray,
    neighbor_source_boxes_lists: np.ndarray, root_extent: float, table_root_extent: float,
    table_starting_level: int, scaling_power: int, per_level_tables: bool, n_tables: int, potential_kind: int,
) -> dict[str, Any] | None:
    """Filter active List 1 boxes/pairs and compute gather indices and exterior scales."""
    target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
    if target_boxes_i32.size == 0:
        return {"empty": True}
    starts_i64, lists_i32 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64), np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
    counts_i32, starts_pt_i64 = np.asarray(box_target_counts, dtype=np.int32), np.asarray(box_target_starts, dtype=np.int64)
    lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)
    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
        return None
    nonempty_tmask = tbox_counts == n_q
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]
    n_tboxes = int(nonempty_tboxes.size)
    if n_tboxes == 0:
        return {"empty": True}
    if np.all(nonempty_tmask):
        pair_tgt_pos, pair_sbox = np.repeat(np.arange(n_tboxes, dtype=np.int32), np.diff(starts_i64)), lists_i32
    else:
        t_parts, s_parts = [], []
        for tgt_pos, idx in enumerate(np.flatnonzero(nonempty_tmask)):
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tgt_pos = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        pair_sbox = np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)
    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q)):
            return None
        s_nonempty = s_cnts == n_q
        if not np.all(s_nonempty):
            pair_tgt_pos, pair_sbox = pair_tgt_pos[s_nonempty], pair_sbox[s_nonempty]
    active_boxes = np.unique(np.concatenate([nonempty_tboxes, pair_sbox])) if pair_sbox.size else np.unique(nonempty_tboxes)
    n_active = int(active_boxes.size)
    box_to_active = np.full(len(box_levels), -1, dtype=np.int32)
    box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)
    raw_idx = starts_pt_i64[active_boxes, None] + np.arange(n_q, dtype=np.int64)[None, :]
    box_lids = lids_i32[raw_idx]
    if np.array_equal(box_lids[0], np.arange(n_q, dtype=np.int32)) and np.all(box_lids == box_lids[0:1]):
        gather_idx = np.ascontiguousarray(raw_idx, dtype=np.int64)
    else:
        gather_idx = np.empty((n_active, n_q), dtype=np.int64)
        gather_idx[np.arange(n_active, dtype=np.int64)[:, None], box_lids] = raw_idx
    needs_i64 = bool(gather_idx.size and int(gather_idx.max()) >= 2**31)
    gidx_dt = np.int64 if needs_i64 else np.int32
    ext_tlev = ext_scale = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        ext_tlev = np.ascontiguousarray(np.clip(t_levs - table_starting_level, 0, n_tables - 1).astype(np.int32) if per_level_tables else np.zeros(n_tboxes, dtype=np.int32))
        ext_scale = np.ascontiguousarray(
            np.ones(n_tboxes, dtype=np.float64) if scaling_power == 0
            else (float(root_extent) * (0.5 ** t_levs.astype(np.float64)) / float(table_root_extent)) ** scaling_power
        )
    return {
        "empty": False, "nonempty_tboxes": nonempty_tboxes, "n_tboxes": n_tboxes, "active_boxes": active_boxes,
        "n_active": n_active, "box_to_active": box_to_active,
        "box_gather_idx": np.ascontiguousarray(gather_idx, dtype=gidx_dt),
        "target_gather_idx": np.ascontiguousarray(gather_idx[box_to_active[nonempty_tboxes]], dtype=gidx_dt),
        "needs_i64_gidx": needs_i64, "pair_tgt_pos": pair_tgt_pos, "pair_sbox": pair_sbox,
        "n_pairs": int(pair_sbox.size), "target_ext_table_lev": ext_tlev, "target_ext_scale": ext_scale,
    }


def _encode_pair_cases(
    box_centers: np.ndarray, pair_tbox: np.ndarray, pair_sbox: np.ndarray, s_ext: np.ndarray,
    dim: int, encoding_base: int, encoding_shift: int, case_encoding_bias: float, case_indices: np.ndarray,
) -> np.ndarray:
    """Vectorized List 1 interaction case-ID encoding for source-target box pairs."""
    vec_id_f = np.zeros(int(pair_sbox.size), dtype=np.float64)
    base_f, shift_f, bias_f = float(encoding_base), float(encoding_shift), float(case_encoding_bias)
    for d in range(dim):
        vec_id_f = vec_id_f * base_f + ((box_centers[d, pair_tbox] - box_centers[d, pair_sbox]) / s_ext * 4.0 + shift_f + bias_f)
    return case_indices[(vec_id_f + 0.5).astype(np.int64)].astype(np.int32)


def _compute_pair_mat_and_scale(
    s_levs: np.ndarray, s_ext: np.ndarray, pair_orbs: np.ndarray, pair_signs: np.ndarray, *,
    mat_off: int = 0, n_orbits: int, table_root_extent: float, table_starting_level: int,
    scaling_power: int, per_level_tables: bool, n_tables: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-pair ``(pair_mat_id, pair_scales)`` for canonical or implicit-Bd plans."""
    tlev = np.clip(s_levs - table_starting_level, 0, n_tables - 1).astype(np.int32) if per_level_tables else np.zeros(int(s_levs.size), dtype=np.int32)
    mat_id = (int(mat_off) + tlev * int(n_orbits) + pair_orbs.astype(np.int32)).astype(np.int32)
    scales = pair_signs if scaling_power == 0 else ((s_ext / float(table_root_extent)) ** scaling_power) * pair_signs
    return mat_id, scales


def _build_canon_pair_arrays(
    geom: dict[str, Any], orbit_data: GroupedOrbitMatrices | GroupedOrbitMetadata,
    box_centers: np.ndarray, box_levels: np.ndarray, root_extent: float, table_root_extent: float,
    table_starting_level: int, case_encoding_bias: float, scaling_power: int, per_level_tables: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(pair_tgt_pos, pair_s_act, pair_mat_id, pair_case, pair_scales)``."""
    pair_tgt_pos, pair_sbox = geom["pair_tgt_pos"], geom["pair_sbox"]
    s_levs = box_levels[pair_sbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    pair_case = _encode_pair_cases(
        box_centers, geom["nonempty_tboxes"][pair_tgt_pos], pair_sbox, s_ext, int(orbit_data.dim),
        orbit_data.encoding_base, orbit_data.encoding_shift, case_encoding_bias, orbit_data.case_indices,
    )
    pair_mat_id, pair_scales = _compute_pair_mat_and_scale(
        s_levs, s_ext, orbit_data.case_to_orbit[pair_case], orbit_data.case_sign[pair_case].astype(np.float64),
        n_orbits=int(orbit_data.n_orbits), table_root_extent=table_root_extent,
        table_starting_level=table_starting_level, scaling_power=scaling_power,
        per_level_tables=per_level_tables, n_tables=int(orbit_data.n_tables),
    )
    return pair_tgt_pos, geom["box_to_active"][pair_sbox].astype(np.int32), pair_mat_id, pair_case, pair_scales


def _compute_log_disp_factor(box_levels: np.ndarray, active_boxes: np.ndarray, root_extent: float, table_root_extent: float) -> np.ndarray | None:
    """Return per-active-box 2D Laplace log-displacement factor or ``None`` if all zero."""
    act_ratio = (float(root_extent) * (0.5 ** box_levels[active_boxes].astype(np.float64))) / float(table_root_extent)
    disp = (-0.5 / math.pi) * (act_ratio**2) * np.log(act_ratio)
    return np.ascontiguousarray(disp, dtype=np.float64) if np.any(disp != 0.0) else None


def _csr_starts_from_targets(tgt_pos: np.ndarray, n_tboxes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(csr_starts, counts_per_t)`` for target-sorted pair positions."""
    counts_i64 = np.bincount(tgt_pos, minlength=n_tboxes).astype(np.int64)
    starts_i64 = np.empty(n_tboxes + 1, dtype=np.int64)
    starts_i64[0] = 0
    np.cumsum(counts_i64, out=starts_i64[1:])
    return (starts_i64 if int(starts_i64[-1]) >= 2**31 else starts_i64.astype(np.int32)), counts_i64.astype(np.int32)
