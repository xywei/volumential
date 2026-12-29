# SPDX-License-Identifier: MIT
"""Zero-``case_fwd_perm`` implicit-:math:`B_d` List 1 kernels, plans, and evaluators.

Defines the 2D (:math:`B_2`) and 3D (:math:`B_3`) implicit hyperoctahedral
symmetry CSR kernels and schedules, covariant derivative orbit bundles,
device-resident matrix staging, plan builders, and single-RHS execution.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Ragged,
    Rows,
    Schedule,
    kernel,
    reduce_sum,
    scratch,
)

from volumential._runtime.device import collect_events, resolve_transform_kind
from volumential._runtime.schedule import specialize_schedule
from volumential._runtime.tensor_ops import pack_int_to_inexact
from volumential.tables.list1._execute import _launch_checked
from volumential.tables.list1._kernels import (
    T_coef,
    T_mat,
    T_res,
    list1_add_disp_schedule,
    list1_add_ext_schedule,
    list1_box_disp_mass_schedule,
    list1_zero_targets_schedule,
    n_active_boxes,
    n_mats,
    n_pts,
    n_tboxes,
    q_ord,
)
from volumential.tables.list1._orbits import (
    GroupedOrbitMatrices,
    _require_pyopencl,
    _to_device_transposed,
)
from volumential.tables.orbit_kernels import (
    _b2_perm_read,
    _b2_reflect_read,
    _b3_perm_read,
    _b3_reflect_read,
)
from volumential.tables.orbits import (
    CovariantDerivativeOrbitSpec,
    box_pairs_to_canonical_orbits_batch,
)
from volumential.tables.table import (
    CovariantDerivativeTableSet,
    NearFieldInteractionTable,
    _unpack_raw_orbit_matrices,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

_CASE_ENCODING_BIAS_DEFAULT = 1.0e-10


# {{{ Zero-case_fwd_perm implicit-B_d List 1 kernels, plans & covariant evaluators


@kernel
def list1_implicit_b2_csr(
    canon_mats: Arr[
        Fin[n_mats], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_mat
    ],
    mode_coefs: Arr[Fin[n_pts], T_coef],
    result: Arr[Fin[n_pts], T_res],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    target_gather_idx: Arr[
        Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]
    ],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *,
    accumulate: Const[bool] = False,
    transposed: Const[bool] = False,
):
    """Zero-``case_fwd_perm`` 2D List 1 CSR kernel driven by 3-bit ``b_code``.

    Applies the :math:`B_2` reflection and axis swap on the fly from the 1-byte
    ``pair_b_code`` per interaction pair; ``pair_scale`` carries level scaling
    and any covariant derivative sign.
    """
    for ti in target_gather_idx.dom:
        y_acc = scratch((q_ord, q_ord), dtype=T_res)
        for z0, z1 in target_gather_idx.dom[ti]:
            y_acc[z0, z1] = 0.0
        for p in pair_sbox.dom[ti]:
            x_raw = scratch((q_ord, q_ord), dtype=T_res)
            x_ref = scratch((q_ord, q_ord), dtype=T_res)
            x_can = scratch((q_ord, q_ord), dtype=T_res)
            y_can = scratch((q_ord, q_ord), dtype=T_res)
            y_ref = scratch((q_ord, q_ord), dtype=T_res)
            code = pair_b_code[ti, p]
            sw = code % 2
            sm = code // 2
            sbox = pair_sbox[ti, p]
            mid = pair_mat_id[ti, p]
            sc = pair_scale[ti, p]
            for s0, s1 in box_gather_idx.dom[0]:
                x_raw[s0, s1] = sc * mode_coefs[box_gather_idx[sbox, s0, s1]]
            for rf0, rf1 in box_gather_idx.dom[0]:
                x_ref[rf0, rf1] = _b2_reflect_read(x_raw, sm, q_ord, rf0, rf1)
            for c0, c1 in box_gather_idx.dom[0]:
                x_can[c0, c1] = _b2_perm_read(x_ref, sw, c0, c1)
            for ct0, ct1 in target_gather_idx.dom[ti]:
                if transposed:
                    y_can[ct0, ct1] = reduce_sum(
                        x_can[cs0, cs1]
                        * canon_mats[mid, ct0, ct1, cs0, cs1]
                        for cs0 in box_gather_idx.dom[0]
                        for cs1 in box_gather_idx.dom[0, 0]
                    )
                else:
                    y_can[ct0, ct1] = reduce_sum(
                        x_can[cs0, cs1]
                        * canon_mats[mid, cs0, cs1, ct0, ct1]
                        for cs0 in box_gather_idx.dom[0]
                        for cs1 in box_gather_idx.dom[0, 0]
                    )
            for r0, r1 in target_gather_idx.dom[ti]:
                y_ref[r0, r1] = _b2_perm_read(y_can, sw, r0, r1)
            for a0, a1 in target_gather_idx.dom[ti]:
                y_acc[a0, a1] += _b2_reflect_read(y_ref, sm, q_ord, a0, a1)
        for o0, o1 in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, o0, o1]] += y_acc[o0, o1]
            else:
                result[target_gather_idx[ti, o0, o1]] = y_acc[o0, o1]


@kernel
def list1_implicit_b3_csr(
    canon_mats: Arr[
        Fin[n_mats],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        T_mat,
    ],
    mode_coefs: Arr[Fin[n_pts], T_coef],
    result: Arr[Fin[n_pts], T_res],
    box_gather_idx: Arr[
        Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]
    ],
    target_gather_idx: Arr[
        Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]
    ],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *,
    accumulate: Const[bool] = False,
    transposed: Const[bool] = False,
):
    """Zero-``case_fwd_perm`` 3D List 1 CSR kernel driven by 6-bit ``b_code``.

    Applies the :math:`B_3` reflection and axis permutation on the fly from the
    1-byte ``pair_b_code`` per interaction pair instead of reading
    ``case_fwd_perm[139, N_q]`` / ``case_inv_perm[139, N_q]`` from VRAM;
    ``pair_scale`` carries level scaling and any covariant derivative sign.
    """
    for ti in target_gather_idx.dom:
        y_acc = scratch((q_ord, q_ord, q_ord), dtype=T_res)
        for z0, z1, z2 in target_gather_idx.dom[ti]:
            y_acc[z0, z1, z2] = 0.0
        for p in pair_sbox.dom[ti]:
            x_raw = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            x_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            x_can = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            y_can = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            y_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            code = pair_b_code[ti, p]
            pidx = code % 8
            sm = code // 8
            sbox = pair_sbox[ti, p]
            mid = pair_mat_id[ti, p]
            sc = pair_scale[ti, p]
            for s0, s1, s2 in box_gather_idx.dom[0]:
                x_raw[s0, s1, s2] = sc * mode_coefs[box_gather_idx[sbox, s0, s1, s2]]
            for rf0, rf1, rf2 in box_gather_idx.dom[0]:
                x_ref[rf0, rf1, rf2] = _b3_reflect_read(
                    x_raw, sm, q_ord, rf0, rf1, rf2
                )
            for c0, c1, c2 in box_gather_idx.dom[0]:
                x_can[c0, c1, c2] = _b3_perm_read(
                    x_ref, pidx, c0, c1, c2, inverse=False
                )
            for ct0, ct1, ct2 in target_gather_idx.dom[ti]:
                if transposed:
                    y_can[ct0, ct1, ct2] = reduce_sum(
                        x_can[cs0, cs1, cs2]
                        * canon_mats[mid, ct0, ct1, ct2, cs0, cs1, cs2]
                        for cs0 in box_gather_idx.dom[0]
                        for cs1 in box_gather_idx.dom[0, 0]
                        for cs2 in box_gather_idx.dom[0, 0, 0]
                    )
                else:
                    y_can[ct0, ct1, ct2] = reduce_sum(
                        x_can[cs0, cs1, cs2]
                        * canon_mats[mid, cs0, cs1, cs2, ct0, ct1, ct2]
                        for cs0 in box_gather_idx.dom[0]
                        for cs1 in box_gather_idx.dom[0, 0]
                        for cs2 in box_gather_idx.dom[0, 0, 0]
                    )
            for r0, r1, r2 in target_gather_idx.dom[ti]:
                y_ref[r0, r1, r2] = _b3_perm_read(
                    y_can, pidx, r0, r1, r2, inverse=True
                )
            for a0, a1, a2 in target_gather_idx.dom[ti]:
                y_acc[a0, a1, a2] += _b3_reflect_read(
                    y_ref, sm, q_ord, a0, a1, a2
                )
        for o0, o1, o2 in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, o0, o1, o2]] += y_acc[o0, o1, o2]
            else:
                result[target_gather_idx[ti, o0, o1, o2]] = y_acc[o0, o1, o2]


@lru_cache(maxsize=64)
def list1_implicit_b2_csr_schedule(
    q_order: int,
    transform_kind: str = "cpu",
    wg_size: int = 32,
    *,
    coef_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64,
    work_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transposed: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_implicit_b2_csr``."""
    q_val = int(q_order)
    if q_val < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    del work_dtype
    kern = list1_implicit_b2_csr.specialize(
        T_coef=c_dt,
        T_mat=m_dt,
        T_res=r_dt,
        accumulate=bool(accumulate),
        transposed=bool(transposed),
    )
    sched = (
        Schedule(kern, target="opencl")
        .assume(kern.q_ord == q_val)
        .set_memory(kern.y_acc, "private")
        .set_memory(kern.x_raw, "private")
        .set_memory(kern.x_ref, "private")
        .set_memory(kern.x_can, "private")
        .set_memory(kern.y_can, "private")
        .set_memory(kern.y_ref, "private")
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return sched.split(kern.ti, wg).on_groups(kern.ti.outer).on_items(kern.ti.inner)
    return sched.on_groups(kern.ti)


@lru_cache(maxsize=64)
def list1_implicit_b3_csr_schedule(
    q_order: int,
    transform_kind: str = "cpu",
    wg_size: int = 32,
    *,
    coef_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64,
    work_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transposed: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_implicit_b3_csr``."""
    q_val = int(q_order)
    if q_val < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    del work_dtype
    kern = list1_implicit_b3_csr.specialize(
        T_coef=c_dt,
        T_mat=m_dt,
        T_res=r_dt,
        accumulate=bool(accumulate),
        transposed=bool(transposed),
    )
    sched = (
        Schedule(kern, target="opencl")
        .assume(kern.q_ord == q_val)
        .set_memory(kern.y_acc, "private")
        .set_memory(kern.x_raw, "private")
        .set_memory(kern.x_ref, "private")
        .set_memory(kern.x_can, "private")
        .set_memory(kern.y_can, "private")
        .set_memory(kern.y_ref, "private")
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return sched.split(kern.ti, wg).on_groups(kern.ti.outer).on_items(kern.ti.inner)
    return sched.on_groups(kern.ti)


@dataclass(frozen=True)
class ImplicitBdOrbitDeviceData:
    """Zero-``case_fwd_perm`` device buffers for implicit-:math:`B_d` List 1 evaluation.

    Unlike :class:`GroupedOrbitDeviceData`, stores zero ``case_fwd_perm`` and
    zero ``case_inv_perm`` arrays in device memory: the reflection and axis
    permutation are decoded on the fly from each pair's 1-byte ``b_code``.
    """

    canon_mats_T_dev: pyopencl.array.Array | None  # (n_mats, n_q, n_q) [mat, t, s] (CPU)
    canon_mats_dev: pyopencl.array.Array | None  # (n_mats, n_q, n_q) [mat, s, t] (GPU)
    mode_nmlz0_dev: pyopencl.array.Array  # (n_q,)
    exterior_mode_nmlz_dev: pyopencl.array.Array  # (n_tables, n_q)
    dim: int
    quad_order: int
    n_q_points: int
    n_tables: int
    n_orbits: int
    _host_canon_mats: np.ndarray | None = field(default=None, repr=False, compare=False)
    _lazy_alt_mats: dict[str, pyopencl.array.Array] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )

    def vram_bytes(self) -> int:
        """Total device memory in bytes occupied by canonical matrices and normalizers."""
        total = int(self.mode_nmlz0_dev.nbytes + self.exterior_mode_nmlz_dev.nbytes)
        if self.canon_mats_dev is not None:
            total += int(self.canon_mats_dev.nbytes)
        if self.canon_mats_T_dev is not None:
            total += int(self.canon_mats_T_dev.nbytes)
        return total


@dataclass(frozen=True)
class List1ImplicitBdCSRPlan:
    """Cached zero-``case_fwd_perm`` CSR plan using 1-byte ``pair_b_code`` per pair."""

    dim: int
    quad_order: int
    n_q_points: int
    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    box_gather_idx_dev: pyopencl.array.Array  # (n_active_boxes, n_q) int32
    target_gather_idx_dev: pyopencl.array.Array  # (n_tboxes, n_q) int32
    csr_starts_dev: pyopencl.array.Array  # (n_tboxes + 1,) int32
    pair_sbox_dev: pyopencl.array.Array  # (n_pairs,) int32
    pair_mat_id_dev: pyopencl.array.Array  # (n_pairs,) int32
    pair_b_code_dev: pyopencl.array.Array  # (n_pairs,) uint8
    pair_scale_dev: pyopencl.array.Array  # (n_pairs,) float64
    disp_source_factor_dev: pyopencl.array.Array | None = None
    target_ext_table_lev_dev: pyopencl.array.Array | None = None
    target_ext_scale_dev: pyopencl.array.Array | None = None

    def pair_metadata_bytes(self) -> int:
        """Total device memory in bytes of per-pair CSR arrays."""
        return int(
            self.csr_starts_dev.nbytes
            + self.pair_sbox_dev.nbytes
            + self.pair_mat_id_dev.nbytes
            + self.pair_b_code_dev.nbytes
            + self.pair_scale_dev.nbytes
        )


def upload_implicit_bd_orbit_matrices(
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    *,
    transform: str = "auto",
) -> ImplicitBdOrbitDeviceData:
    """Upload canonical orbit matrices without ``case_fwd_perm`` or ``case_inv_perm``."""
    _, cla = _require_pyopencl()
    n_q_val = int(orbit_data.n_q_points)
    dim = int(orbit_data.dim)
    q_val = round(n_q_val ** (1.0 / dim))
    if q_val**dim != n_q_val:
        raise ValueError(f"n_q_points={n_q_val} is not a perfect {dim}-th power")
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
    return ImplicitBdOrbitDeviceData(
        canon_mats_T_dev=canon_mats_T_dev,
        canon_mats_dev=canon_mats_dev,
        mode_nmlz0_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.mode_nmlz[0])
        ),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.exterior_mode_nmlz)
        ),
        dim=dim,
        quad_order=q_val,
        n_q_points=n_q_val,
        n_tables=int(orbit_data.n_tables),
        n_orbits=int(orbit_data.n_orbits),
        _host_canon_mats=cm_flat,
    )


def _resolve_implicit_bd_mats_dev(
    queue: cl.CommandQueue,
    orbit_dev: ImplicitBdOrbitDeviceData,
    *,
    transposed: bool,
) -> pyopencl.array.Array:
    """Return canonical orbit matrices in ``[mat, t, s]`` or ``[mat, s, t]`` layout."""
    primary = orbit_dev.canon_mats_T_dev if transposed else orbit_dev.canon_mats_dev
    if primary is not None:
        return primary
    key = "T" if transposed else "N"
    cached = orbit_dev._lazy_alt_mats.get(key)
    if cached is not None:
        return cached
    if orbit_dev._host_canon_mats is None:
        other = orbit_dev.canon_mats_dev if transposed else orbit_dev.canon_mats_T_dev
        assert other is not None
        cm_flat = np.ascontiguousarray(other.get(queue=queue))
        if not transposed:
            cm_flat = np.ascontiguousarray(np.swapaxes(cm_flat, -1, -2))
    else:
        cm_flat = orbit_dev._host_canon_mats
    _, cla = _require_pyopencl()
    buf = _to_device_transposed(queue, cm_flat) if transposed else cla.to_device(queue, cm_flat)
    orbit_dev._lazy_alt_mats[key] = buf
    return buf


@dataclass(frozen=True)
class CovariantOrbitDeviceBundle:
    """Device-resident canonical orbit matrices for a covariant derivative/tensor family.

    Stores ONLY the ``1`` (gradient) or ``2`` (symmetric rank-2) canonical
    component tables on device, with zero ``case_fwd_perm`` / ``case_inv_perm``
    arrays, plus compact per-component case routing tables.
    """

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


def build_covariant_orbit_device_data(
    queue: cl.CommandQueue,
    table_set: CovariantDerivativeTableSet,
    *,
    eval_dtype: np.dtype | type = np.float64,
    transform: str = "auto",
) -> CovariantOrbitDeviceBundle:
    """Unpack and upload ONLY the canonical component tables of *table_set* to device.

    Zero ``case_fwd_perm`` and zero ``case_inv_perm`` arrays are allocated on
    device; non-canonical components (e.g., ``Dy``, ``Dz``, ``S_yy``, ``S_yz``)
    are evaluated on the fly from the canonical matrices via 1-byte ``b_code``
    and covariant sign routing.
    """
    _, cla = _require_pyopencl()
    dt = np.dtype(eval_dtype)
    spec = table_set.spec
    mats_parts: list[np.ndarray] = []
    offsets: dict[tuple[int, ...], int] = {}
    n_orbits_map: dict[tuple[int, ...], int] = {}
    c2o_map: dict[tuple[int, ...], np.ndarray] = {}
    first_orbit: GroupedOrbitMatrices | None = None
    first_tbl: NearFieldInteractionTable | None = None

    cur_offset = 0
    for comp in spec.canonical_components:
        tbl = table_set.canonical_tables[comp]
        if first_tbl is None:
            first_tbl = tbl
        raw = _unpack_raw_orbit_matrices([tbl], dt)
        if first_orbit is None:
            first_orbit = raw
        cm = np.ascontiguousarray(
            raw.canonical_matrices.reshape(-1, raw.n_q_points, raw.n_q_points),
            dtype=dt,
        )
        offsets[comp] = cur_offset
        n_orbits_map[comp] = int(raw.n_orbits)
        c2o_map[comp] = raw.case_to_orbit
        mats_parts.append(cm)
        cur_offset += int(cm.shape[0])

    assert first_orbit is not None and first_tbl is not None
    combined_mats = np.ascontiguousarray(np.concatenate(mats_parts, axis=0), dtype=dt)
    kind, _ = resolve_transform_kind(queue, transform)
    if kind == "gpu":
        canon_mats_dev: pyopencl.array.Array | None = cla.to_device(queue, combined_mats)
        canon_mats_T_dev: pyopencl.array.Array | None = None
    else:
        canon_mats_dev = None
        canon_mats_T_dev = _to_device_transposed(queue, combined_mats)

    orbit_dev = ImplicitBdOrbitDeviceData(
        canon_mats_T_dev=canon_mats_T_dev,
        canon_mats_dev=canon_mats_dev,
        mode_nmlz0_dev=cla.to_device(
            queue, np.ascontiguousarray(first_orbit.mode_nmlz[0], dtype=dt)
        ),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.ascontiguousarray(first_orbit.exterior_mode_nmlz, dtype=dt)
        ),
        dim=int(first_tbl.dim),
        quad_order=int(first_tbl.quad_order),
        n_q_points=int(first_tbl.n_q_points),
        n_tables=1,
        n_orbits=int(combined_mats.shape[0]),
        _host_canon_mats=combined_mats,
    )
    return CovariantOrbitDeviceBundle(
        spec=spec,
        orbit_dev=orbit_dev,
        canonical_mat_offsets=offsets,
        canonical_n_orbits=n_orbits_map,
        canonical_case_to_orbit=c2o_map,
        gallery_vecs=tuple(tuple(int(v) for v in vec) for vec in first_tbl.interaction_case_vecs),
        case_encode=first_tbl.case_encode,
        case_indices=np.ascontiguousarray(first_tbl.case_indices, dtype=np.int32),
        encoding_base=int(first_orbit.encoding_base),
        encoding_shift=int(first_orbit.encoding_shift),
    )


def build_list1_implicit_bd_plan(
    *,
    queue: cl.CommandQueue,
    dim: int,
    quad_order: int,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_target_starts: np.ndarray,
    box_target_counts: np.ndarray,
    particle_local_ids: np.ndarray,
    target_boxes: np.ndarray,
    neighbor_source_boxes_starts: np.ndarray,
    neighbor_source_boxes_lists: np.ndarray,
    root_extent: float,
    table_root_extent: float,
    table_starting_level: int = 0,
    scaling_power: int = 0,
    has_log_disp: bool = False,
    per_level_tables: bool = False,
    n_tables: int = 1,
    potential_kind: int = 1,
    covariant_bundle: CovariantOrbitDeviceBundle | None = None,
    component: Sequence[int] | None = None,
    case_encoding_bias: float = _CASE_ENCODING_BIAS_DEFAULT,
) -> List1ImplicitBdCSRPlan | None:
    """Build a zero-``case_fwd_perm`` implicit-:math:`B_d` CSR plan.

    For scalar kernels (``covariant_bundle is None``), derives
    ``(orbit_id, b_code)`` directly from box centers and radii via
    :func:`~volumential.tables.orbits.box_pairs_to_canonical_orbits_batch` with
    zero :class:`~volumential.tables.orbits.TreeBox` gallery lookup. For
    covariant derivative/tensor families, routes *component* into the canonical
    component tables of *covariant_bundle* via 1-byte ``b_code`` and covariant
    sign folded into ``pair_scale``.
    """
    _, cla = _require_pyopencl()
    d = int(dim)
    q_val = int(quad_order)
    n_q_val = q_val**d
    target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
    if len(target_boxes_i32) == 0:
        return List1ImplicitBdCSRPlan(
            dim=d,
            quad_order=q_val,
            n_q_points=n_q_val,
            n_active_boxes=0,
            n_tboxes=0,
            n_pairs=0,
            box_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q_val), dtype=np.int32)),
            target_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q_val), dtype=np.int32)),
            csr_starts_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_sbox_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_mat_id_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_b_code_dev=cla.empty(queue, (0,), dtype=np.uint8),
            pair_scale_dev=cla.empty(queue, (0,), dtype=np.float64),
        )

    starts_i64 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64)
    lists_i32 = np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
    counts_i32 = np.asarray(box_target_counts, dtype=np.int32)
    starts_pt_i64 = np.asarray(box_target_starts, dtype=np.int64)
    lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)

    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q_val)):
        return None
    nonempty_tmask = tbox_counts == n_q_val
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]
    n_tboxes_val = len(nonempty_tboxes)
    if n_tboxes_val == 0:
        return List1ImplicitBdCSRPlan(
            dim=d,
            quad_order=q_val,
            n_q_points=n_q_val,
            n_active_boxes=0,
            n_tboxes=0,
            n_pairs=0,
            box_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q_val), dtype=np.int32)),
            target_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q_val), dtype=np.int32)),
            csr_starts_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_sbox_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_mat_id_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_b_code_dev=cla.empty(queue, (0,), dtype=np.uint8),
            pair_scale_dev=cla.empty(queue, (0,), dtype=np.float64),
        )

    row_lens = np.diff(starts_i64)
    if np.all(nonempty_tmask):
        pair_tgt_pos = np.repeat(np.arange(n_tboxes_val, dtype=np.int32), row_lens)
        pair_sbox = lists_i32
    else:
        kept_rows = np.flatnonzero(nonempty_tmask)
        t_parts, s_parts = [], []
        for tgt_pos, idx in enumerate(kept_rows):
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tgt_pos = np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        pair_sbox = np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)

    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q_val)):
            return None
        s_nonempty = s_cnts == n_q_val
        if not np.all(s_nonempty):
            pair_tgt_pos = pair_tgt_pos[s_nonempty]
            pair_sbox = pair_sbox[s_nonempty]

    active_boxes = (
        np.unique(np.concatenate([nonempty_tboxes, pair_sbox]))
        if pair_sbox.size
        else np.unique(nonempty_tboxes)
    )
    n_active = len(active_boxes)
    box_to_active = np.full(len(box_levels), -1, dtype=np.int32)
    box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)

    raw_idx = starts_pt_i64[active_boxes, None] + np.arange(n_q_val, dtype=np.int64)[None, :]
    box_lids = lids_i32[raw_idx]
    if np.array_equal(box_lids[0], np.arange(n_q_val, dtype=np.int32)) and np.all(
        box_lids == box_lids[0:1]
    ):
        gather_idx = np.ascontiguousarray(raw_idx, dtype=np.int64)
    else:
        gather_idx = np.empty((n_active, n_q_val), dtype=np.int64)
        gather_idx[np.arange(n_active, dtype=np.int64)[:, None], box_lids] = raw_idx
    needs_i64_gidx = bool(gather_idx.size and int(gather_idx.max()) >= 2**31)
    gidx_dt = np.int64 if needs_i64_gidx else np.int32
    box_gather_idx_dev = cla.to_device(
        queue, np.ascontiguousarray(gather_idx, dtype=gidx_dt)
    )
    target_gather_idx_dev = cla.to_device(
        queue,
        np.ascontiguousarray(gather_idx[box_to_active[nonempty_tboxes]], dtype=gidx_dt),
    )

    target_ext_table_lev_dev = target_ext_scale_dev = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        t_ext_tlev = (
            np.clip(t_levs - table_starting_level, 0, n_tables - 1).astype(np.int32)
            if per_level_tables
            else np.zeros(n_tboxes_val, dtype=np.int32)
        )
        t_ext_scale = (
            np.ones(n_tboxes_val, dtype=np.float64)
            if scaling_power == 0
            else (float(root_extent) * (0.5 ** t_levs.astype(np.float64)) / float(table_root_extent))
            ** scaling_power
        )
        target_ext_table_lev_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_tlev))
        target_ext_scale_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_scale))

    n_pairs_val = int(pair_sbox.size)
    if n_pairs_val == 0:
        return List1ImplicitBdCSRPlan(
            dim=d,
            quad_order=q_val,
            n_q_points=n_q_val,
            n_active_boxes=n_active,
            n_tboxes=n_tboxes_val,
            n_pairs=0,
            box_gather_idx_dev=box_gather_idx_dev,
            target_gather_idx_dev=target_gather_idx_dev,
            csr_starts_dev=cla.to_device(queue, np.zeros(n_tboxes_val + 1, dtype=np.int32)),
            pair_sbox_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_mat_id_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_b_code_dev=cla.empty(queue, (0,), dtype=np.uint8),
            pair_scale_dev=cla.empty(queue, (0,), dtype=np.float64),
            target_ext_table_lev_dev=target_ext_table_lev_dev,
            target_ext_scale_dev=target_ext_scale_dev,
        )

    pair_tbox = nonempty_tboxes[pair_tgt_pos]
    s_levs = box_levels[pair_sbox].astype(np.int32)
    t_levs_p = box_levels[pair_tbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    t_ext = float(root_extent) * (0.5 ** t_levs_p.astype(np.float64))
    c_src = np.ascontiguousarray(box_centers[:d, pair_sbox].T, dtype=np.float64)
    c_tgt = np.ascontiguousarray(box_centers[:d, pair_tbox].T, dtype=np.float64)

    if covariant_bundle is not None:
        if component is None:
            raise ValueError("component must be specified when covariant_bundle is provided")
        comp = tuple(int(a) for a in component)
        canon_comp, canon_cids, case_b_codes, case_cov_signs = (
            covariant_bundle.spec.case_map_for_component(
                comp,
                covariant_bundle.gallery_vecs,
                covariant_bundle.case_encode,
                covariant_bundle.case_indices,
            )
        )
        vec_id_f = np.zeros(n_pairs_val, dtype=np.float64)
        base_f = float(covariant_bundle.encoding_base)
        shift_f = float(covariant_bundle.encoding_shift)
        bias_f = float(case_encoding_bias)
        for ax in range(d):
            comp_off = (c_tgt[:, ax] - c_src[:, ax]) / s_ext * 4.0 + shift_f + bias_f
            vec_id_f = vec_id_f * base_f + comp_off
        vec_id = (vec_id_f + 0.5).astype(np.int64)
        pair_case = covariant_bundle.case_indices[vec_id].astype(np.int32)
        pair_canon_cid = canon_cids[pair_case]
        pair_orbit = covariant_bundle.canonical_case_to_orbit[canon_comp][pair_canon_cid].astype(
            np.int32
        )
        pair_b_code = case_b_codes[pair_case].astype(np.uint8)
        pair_cov_sign = case_cov_signs[pair_case].astype(np.float64)
        mat_offset = int(covariant_bundle.canonical_mat_offsets[canon_comp])
        n_orbits_val = int(covariant_bundle.canonical_n_orbits[canon_comp])
    else:
        _, pair_orbit, pair_b_code = box_pairs_to_canonical_orbits_batch(
            c_src, 0.5 * s_ext, c_tgt, 0.5 * t_ext
        )
        if np.any(pair_orbit < 0):
            return None
        pair_cov_sign = np.ones(n_pairs_val, dtype=np.float64)
        mat_offset = 0
        n_orbits_val = 7 if d == 2 else 10

    pair_tlev = (
        np.clip(s_levs - table_starting_level, 0, n_tables - 1).astype(np.int32)
        if per_level_tables
        else np.zeros(n_pairs_val, dtype=np.int32)
    )
    pair_mat_id = (mat_offset + pair_tlev * n_orbits_val + pair_orbit).astype(np.int32)
    pair_s_act = box_to_active[pair_sbox].astype(np.int32)
    if scaling_power == 0:
        pair_scales = pair_cov_sign
    else:
        ratio = s_ext / float(table_root_extent)
        pair_scales = (ratio**scaling_power) * pair_cov_sign

    order = np.lexsort((pair_b_code, pair_mat_id, pair_tgt_pos))
    s_tgt_pos = pair_tgt_pos[order]
    s_sbox = np.ascontiguousarray(pair_s_act[order], dtype=np.int32)
    s_mat_id = np.ascontiguousarray(pair_mat_id[order], dtype=np.int32)
    s_b_code = np.ascontiguousarray(pair_b_code[order], dtype=np.uint8)
    s_scale = np.ascontiguousarray(pair_scales[order], dtype=np.float64)

    counts_per_t = np.bincount(s_tgt_pos, minlength=n_tboxes_val).astype(np.int64)
    csr_starts_i64 = np.empty(n_tboxes_val + 1, dtype=np.int64)
    csr_starts_i64[0] = 0
    np.cumsum(counts_per_t, out=csr_starts_i64[1:])
    csr_starts = (
        csr_starts_i64
        if int(csr_starts_i64[-1]) >= 2**31
        else csr_starts_i64.astype(np.int32)
    )

    disp_source_factor_dev = None
    if has_log_disp:
        act_levs = box_levels[active_boxes].astype(np.float64)
        act_ratio = (float(root_extent) * (0.5**act_levs)) / float(table_root_extent)
        disp_factor = (-0.5 / math.pi) * (act_ratio**2) * np.log(act_ratio)
        if np.any(disp_factor != 0.0):
            disp_source_factor_dev = cla.to_device(
                queue, np.ascontiguousarray(disp_factor, dtype=np.float64)
            )

    return List1ImplicitBdCSRPlan(
        dim=d,
        quad_order=q_val,
        n_q_points=n_q_val,
        n_active_boxes=n_active,
        n_tboxes=n_tboxes_val,
        n_pairs=n_pairs_val,
        box_gather_idx_dev=box_gather_idx_dev,
        target_gather_idx_dev=target_gather_idx_dev,
        csr_starts_dev=cla.to_device(queue, csr_starts),
        pair_sbox_dev=cla.to_device(queue, s_sbox),
        pair_mat_id_dev=cla.to_device(queue, s_mat_id),
        pair_b_code_dev=cla.to_device(queue, s_b_code),
        pair_scale_dev=cla.to_device(queue, s_scale),
        disp_source_factor_dev=disp_source_factor_dev,
        target_ext_table_lev_dev=target_ext_table_lev_dev,
        target_ext_scale_dev=target_ext_scale_dev,
    )


def execute_list1_implicit_bd(
    *,
    queue: cl.CommandQueue,
    orbit_dev: ImplicitBdOrbitDeviceData,
    plan: List1ImplicitBdCSRPlan,
    mode_coefs,
    out_pot,
    transform: str = "auto",
    accumulate: bool = False,
) -> tuple[Any, cl.Event]:
    """Execute zero-``case_fwd_perm`` implicit-:math:`B_d` List 1 CSR evaluation."""
    cl, cla = _require_pyopencl()
    if plan.n_tboxes == 0:
        marker_wait = collect_events(
            None,
            out_pot if isinstance(out_pot, cla.Array) else None,
            mode_coefs if isinstance(mode_coefs, cla.Array) else None,
        )
        evt = cl.enqueue_marker(queue, wait_for=marker_wait or None)
        if isinstance(out_pot, cla.Array):
            out_pot.add_event(evt)
        return out_pot, evt

    mode_coefs_dev = (
        mode_coefs
        if isinstance(mode_coefs, cla.Array)
        else cla.to_device(queue, np.ascontiguousarray(mode_coefs))
    )
    out_is_dev = isinstance(out_pot, cla.Array)
    out_pot_dev = out_pot if out_is_dev else cla.to_device(queue, np.ascontiguousarray(out_pot))

    d = int(plan.dim)
    q_val = int(plan.quad_order)
    coef_dtype = np.dtype(mode_coefs_dev.dtype)
    primary_mats = (
        orbit_dev.canon_mats_dev
        if orbit_dev.canon_mats_dev is not None
        else orbit_dev.canon_mats_T_dev
    )
    assert primary_mats is not None
    mat_dtype = np.dtype(primary_mats.dtype)
    work_dtype = np.result_type(
        np.float64 if not np.issubdtype(coef_dtype, np.inexact) else coef_dtype,
        mat_dtype,
    )
    if not np.issubdtype(coef_dtype, np.inexact):
        mode_coefs_dev = pack_int_to_inexact(
            queue,
            mode_coefs_dev,
            work_dtype,
            wait_for=list(getattr(mode_coefs_dev, "events", ())) or None,
        )
        coef_dtype = work_dtype

    res_dtype = np.dtype(out_pot_dev.dtype)
    acc_flag = bool(accumulate)
    transform_kind, gpu_wg_cap = resolve_transform_kind(queue, transform)
    use_transposed = transform_kind == "cpu"
    last_evt: cl.Event | None = None

    if plan.n_pairs == 0:
        if not acc_flag:
            z_sched = specialize_schedule(
                list1_zero_targets_schedule(transform_kind), ("T_res", res_dtype)
            )
            last_evt = _launch_checked(
                z_sched,
                queue,
                last_evt,
                ("target_gather_idx",),
                n_q=int(plan.n_q_points),
                result=out_pot_dev,
                target_gather_idx=plan.target_gather_idx_dev,
            )
    else:
        mats_dev = _resolve_implicit_bd_mats_dev(
            queue, orbit_dev, transposed=use_transposed
        )
        n_mats_val = int(mats_dev.shape[0])
        mats_nd = mats_dev.reshape((n_mats_val, *([q_val] * (2 * d))))
        box_g_nd = plan.box_gather_idx_dev.reshape((plan.n_active_boxes, *([q_val] * d)))
        tgt_g_nd = plan.target_gather_idx_dev.reshape((plan.n_tboxes, *([q_val] * d)))
        wg_sz = min(32, max(1, int(gpu_wg_cap))) if transform_kind == "gpu" else 1
        sched_fn = (
            list1_implicit_b2_csr_schedule
            if d == 2
            else list1_implicit_b3_csr_schedule
        )
        sched = sched_fn(
            q_val,
            transform_kind,
            wg_sz,
            coef_dtype=coef_dtype,
            mat_dtype=mat_dtype,
            res_dtype=res_dtype,
            work_dtype=work_dtype,
            accumulate=acc_flag,
            transposed=use_transposed,
        )
        last_evt = _launch_checked(
            sched,
            queue,
            last_evt,
            ("box_gather_idx", "target_gather_idx", "pair_sbox", "pair_mat_id"),
            canon_mats=mats_nd,
            mode_coefs=mode_coefs_dev,
            result=out_pot_dev,
            box_gather_idx=box_g_nd,
            target_gather_idx=tgt_g_nd,
            pair_sbox=Rows(plan.pair_sbox_dev, offsets=plan.csr_starts_dev),
            pair_mat_id=Rows(plan.pair_mat_id_dev, offsets=plan.csr_starts_dev),
            pair_b_code=Rows(plan.pair_b_code_dev, offsets=plan.csr_starts_dev),
            pair_scale=Rows(plan.pair_scale_dev, offsets=plan.csr_starts_dev),
        )

    if plan.disp_source_factor_dev is not None:
        disp_sched = list1_box_disp_mass_schedule()
        box_disp_mass_dev = cla.empty(queue, (plan.n_active_boxes,), dtype=work_dtype)
        last_evt = _launch_checked(
            specialize_schedule(
                disp_sched, ("T_coef", coef_dtype), ("T_mat", mat_dtype), ("T_work", work_dtype)
            ),
            queue,
            last_evt,
            ("box_gather_idx",),
            n_q=int(plan.n_q_points),
            mode_coefs=mode_coefs_dev,
            box_gather_idx=plan.box_gather_idx_dev,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev,
            disp_source_factor=plan.disp_source_factor_dev,
            box_disp_mass=box_disp_mass_dev,
        )
        add_disp_sched = list1_add_disp_schedule(transform_kind)
        last_evt = _launch_checked(
            specialize_schedule(
                add_disp_sched, ("T_res", res_dtype), ("T_work", work_dtype), ("accumulate", True)
            ),
            queue,
            last_evt,
            ("target_gather_idx", "pair_sbox"),
            n_q=int(plan.n_q_points),
            result=out_pot_dev,
            target_gather_idx=plan.target_gather_idx_dev,
            pair_sbox=Rows(plan.pair_sbox_dev, offsets=plan.csr_starts_dev),
            box_disp_mass=box_disp_mass_dev,
        )

    if plan.target_ext_table_lev_dev is not None and plan.target_ext_scale_dev is not None:
        add_ext_sched = list1_add_ext_schedule(transform_kind)
        last_evt = _launch_checked(
            add_ext_sched,
            queue,
            last_evt,
            ("target_gather_idx", "target_ext_table_lev"),
            n_q=int(plan.n_q_points),
            mode_coefs=mode_coefs_dev,
            result=out_pot_dev,
            target_gather_idx=plan.target_gather_idx_dev,
            ext_nmlz=orbit_dev.exterior_mode_nmlz_dev,
            target_ext_table_lev=plan.target_ext_table_lev_dev,
            target_ext_scale=plan.target_ext_scale_dev,
            accumulate=True,
        )

    evt = (
        last_evt
        if last_evt is not None
        else cl.enqueue_marker(queue, wait_for=collect_events(None, out_pot_dev, mode_coefs_dev) or None)
    )
    if out_is_dev:
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return out_pot_dev, evt
    evt.wait()
    out_pot[...] = out_pot_dev.get(queue=queue)
    return out_pot, evt


# }}}
