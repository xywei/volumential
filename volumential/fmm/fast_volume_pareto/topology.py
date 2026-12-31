# SPDX-License-Identifier: MIT
"""Sparse 3-stage separable List-1 sweep topology builders and split-table cache."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volumential._runtime._weak_cache import WeakIdentityMap
from volumential.fmm.fast_volume_pareto.types import _as_ro_f64, _as_ro_i32


@dataclass(frozen=True)
class SparseSweepTopology:
    """Exact 3-stage separable ``X -> Y -> Z`` topology for a level's boxes.

    For any set of active boxes :math:`S_0` at a given tree level, constructs
    minimal intermediate box sets :math:`S_1, S_2` and neighbor index tables
    ``x_nbr (|S1|, 3)``, ``y_nbr (|S2|, 3)``, ``z_nbr (|S0|, 3)`` so a 3-stage
    separable sweep produces the exact same result as summing over all
    colleague pairs :math:`(t, s) \\in S_0 \\times S_0` with
    :math:`\\|t - s\\|_\\infty \\le 1` — with zero missed diagonal pairs and
    zero dense grid allocation.
    """

    n_s0: int
    n_s1: int
    n_s2: int
    x_nbr: np.ndarray  # (n_s1, 3) int32
    y_nbr: np.ndarray  # (n_s2, 3) int32
    z_nbr: np.ndarray  # (n_s0, 3) int32


_SplitNbrAxis = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]


def _split_nbr_table(nbr: np.ndarray) -> _SplitNbrAxis:
    """Split ``(n_dst, 3)`` neighbor table into ``Fin`` indices and 0/1 masks."""
    p_m = nbr[:, 0] >= 0
    s_m = nbr[:, 1] >= 0
    n_m = nbr[:, 2] >= 0
    p_idx = _as_ro_i32(np.where(p_m, nbr[:, 0], 0))
    s_idx = _as_ro_i32(np.where(s_m, nbr[:, 1], 0))
    n_idx = _as_ro_i32(np.where(n_m, nbr[:, 2], 0))
    p_sc = _as_ro_f64(p_m.astype(np.float64))
    s_sc = _as_ro_f64(s_m.astype(np.float64))
    n_sc = _as_ro_f64(n_m.astype(np.float64))
    return p_idx, p_sc, s_idx, s_sc, n_idx, n_sc


_SPLIT_TOPO_CACHE: WeakIdentityMap[
    SparseSweepTopology,
    tuple[_SplitNbrAxis, _SplitNbrAxis, _SplitNbrAxis],
] = WeakIdentityMap()


def _get_split_topo(
    topology: SparseSweepTopology,
) -> tuple[_SplitNbrAxis, _SplitNbrAxis, _SplitNbrAxis]:
    """Return cached read-only split ``(x, y, z)`` neighbor tables for *topology*."""
    cached = _SPLIT_TOPO_CACHE.get(topology)
    if cached is not None:
        return cached
    tables = (
        _split_nbr_table(topology.x_nbr),
        _split_nbr_table(topology.y_nbr),
        _split_nbr_table(topology.z_nbr),
    )
    _SPLIT_TOPO_CACHE[topology] = tables
    return tables


def build_uniform_sweep_topology(
    nx: int, ny: int, nz: int, *, periodic: bool = False
) -> SparseSweepTopology:
    """Build the 3-stage separable topology for a uniform ``(nx, ny, nz)`` grid."""
    n_b = nx * ny * nz
    ar_x = np.arange(nx, dtype=np.int32)
    ar_y = np.arange(ny, dtype=np.int32)
    ar_z = np.arange(nz, dtype=np.int32)
    bx, by, bz = np.meshgrid(ar_x, ar_y, ar_z, indexing="ij")
    bx_f = bx.ravel()
    by_f = by.ravel()
    bz_f = bz.ravel()
    nyz = ny * nz
    self_id = np.arange(n_b, dtype=np.int32)

    def _axis_nbr(coord: np.ndarray, dim_n: int, stride: int) -> np.ndarray:
        out = np.empty((n_b, 3), dtype=np.int32)
        prev_c = coord - 1
        next_c = coord + 1
        if periodic:
            prev_c = np.where(prev_c < 0, dim_n - 1, prev_c)
            next_c = np.where(next_c >= dim_n, 0, next_c)
            out[:, 0] = self_id + (prev_c - coord) * stride
            out[:, 1] = self_id
            out[:, 2] = self_id + (next_c - coord) * stride
        else:
            out[:, 0] = np.where(prev_c >= 0, self_id - stride, -1)
            out[:, 1] = self_id
            out[:, 2] = np.where(next_c < dim_n, self_id + stride, -1)
        return np.ascontiguousarray(out, dtype=np.int32)

    return SparseSweepTopology(
        n_s0=n_b,
        n_s1=n_b,
        n_s2=n_b,
        x_nbr=_axis_nbr(bx_f, nx, nyz),
        y_nbr=_axis_nbr(by_f, ny, nz),
        z_nbr=_axis_nbr(bz_f, nz, 1),
    )


def build_sparse_sweep_topology(coords: np.ndarray) -> SparseSweepTopology:
    """Build exact 3-stage separable topology for arbitrary integer box *coords*.

    :arg coords: Integer array of shape ``(n_boxes, 3)`` with distinct
        ``(ix, iy, iz)`` box coordinates at a single octree level.
    :returns: :class:`SparseSweepTopology` with exact colleague path coverage.
    """
    pts = np.ascontiguousarray(coords, dtype=np.int64)
    n0 = int(pts.shape[0])
    if n0 == 0:
        empty = np.zeros((0, 3), dtype=np.int32)
        return SparseSweepTopology(0, 0, 0, empty, empty, empty)

    s0_map: dict[tuple[int, int, int], int] = {
        (int(pts[i, 0]), int(pts[i, 1]), int(pts[i, 2])): i for i in range(n0)
    }

    # S2: all (tx, ty, tz + dz) needed by Z-sweep into S0
    s2_map: dict[tuple[int, int, int], int] = {}
    s2_coords: list[tuple[int, int, int]] = []
    # Also track which (tx, ty, sz) actually receive nonzero input from S1:
    # A point (px, py, pz) in S2 is active iff there exists s in S0 with
    # |s_x - px| <= 1, |s_y - py| <= 1, s_z == pz.
    s1_map: dict[tuple[int, int, int], int] = {}
    s1_coords: list[tuple[int, int, int]] = []

    z_nbr = np.full((n0, 3), -1, dtype=np.int32)
    for ti in range(n0):
        tx, ty, tz = int(pts[ti, 0]), int(pts[ti, 1]), int(pts[ti, 2])
        for slot_z, dz in enumerate((-1, 0, 1)):
            sz = tz + dz
            # Check if any source exists at (tx + dx, ty + dy, sz)
            has_src_for_p2 = False
            for dy in (-1, 0, 1):
                sy = ty + dy
                for dx in (-1, 0, 1):
                    if (tx + dx, sy, sz) in s0_map:
                        has_src_for_p2 = True
                        break
                if has_src_for_p2:
                    break
            if not has_src_for_p2:
                continue
            key2 = (tx, ty, sz)
            id2 = s2_map.get(key2)
            if id2 is None:
                id2 = len(s2_coords)
                s2_map[key2] = id2
                s2_coords.append(key2)
            z_nbr[ti, slot_z] = id2

    n2 = len(s2_coords)
    y_nbr = np.full((n2, 3), -1, dtype=np.int32)
    for i2, (px, py, pz) in enumerate(s2_coords):
        for slot_y, dy in enumerate((-1, 0, 1)):
            sy = py + dy
            has_src_for_p1 = False
            for dx in (-1, 0, 1):
                if (px + dx, sy, pz) in s0_map:
                    has_src_for_p1 = True
                    break
            if not has_src_for_p1:
                continue
            key1 = (px, sy, pz)
            id1 = s1_map.get(key1)
            if id1 is None:
                id1 = len(s1_coords)
                s1_map[key1] = id1
                s1_coords.append(key1)
            y_nbr[i2, slot_y] = id1

    n1 = len(s1_coords)
    x_nbr = np.full((n1, 3), -1, dtype=np.int32)
    for i1, (px, py, pz) in enumerate(s1_coords):
        for slot_x, dx in enumerate((-1, 0, 1)):
            sid = s0_map.get((px + dx, py, pz))
            if sid is not None:
                x_nbr[i1, slot_x] = sid

    return SparseSweepTopology(
        n_s0=n0,
        n_s1=n1,
        n_s2=n2,
        x_nbr=np.ascontiguousarray(x_nbr, dtype=np.int32),
        y_nbr=np.ascontiguousarray(y_nbr, dtype=np.int32),
        z_nbr=np.ascontiguousarray(z_nbr, dtype=np.int32),
    )
