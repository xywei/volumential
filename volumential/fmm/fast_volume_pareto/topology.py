# SPDX-License-Identifier: MIT
"""Sparse 2D/3D separable List-1 sweep topology builders and split-table cache."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volumential._runtime._weak_cache import WeakIdentityMap
from volumential.fmm.fast_volume_pareto.types import _as_ro_f64, _as_ro_i32


@dataclass(frozen=True)
class SparseSweepTopology:
    """Exact separable ``X -> Y [-> Z]`` topology for a 2D or 3D level's boxes."""

    n_s0: int
    n_s1: int
    n_s2: int
    x_nbr: np.ndarray
    y_nbr: np.ndarray
    z_nbr: np.ndarray
    dim: int = 3


_SplitNbrAxis = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]


def _split_nbr_table(nbr: np.ndarray) -> _SplitNbrAxis:
    """Split ``(n_dst, 3)`` neighbor table into ``Fin`` indices and 0/1 masks."""
    p_m, s_m, n_m = nbr[:, 0] >= 0, nbr[:, 1] >= 0, nbr[:, 2] >= 0
    return (
        _as_ro_i32(np.where(p_m, nbr[:, 0], 0)), _as_ro_f64(p_m.astype(np.float64)),
        _as_ro_i32(np.where(s_m, nbr[:, 1], 0)), _as_ro_f64(s_m.astype(np.float64)),
        _as_ro_i32(np.where(n_m, nbr[:, 2], 0)), _as_ro_f64(n_m.astype(np.float64)),
    )


_SPLIT_TOPO_CACHE: WeakIdentityMap[
    SparseSweepTopology, tuple[_SplitNbrAxis, ...]
] = WeakIdentityMap()


def _get_split_topo(topology: SparseSweepTopology) -> tuple[_SplitNbrAxis, ...]:
    """Return cached read-only split axis neighbor tables for *topology*."""
    cached = _SPLIT_TOPO_CACHE.get(topology)
    if cached is not None:
        return cached
    nbrs = (
        (topology.x_nbr, topology.y_nbr)
        if topology.dim == 2
        else (topology.x_nbr, topology.y_nbr, topology.z_nbr)
    )
    tables = tuple(_split_nbr_table(arr) for arr in nbrs)
    _SPLIT_TOPO_CACHE[topology] = tables
    return tables


def _uniform_axis_nbr(
    coord: np.ndarray, sid: np.ndarray, dim_n: int, stride: int, periodic: bool
) -> np.ndarray:
    """Build ``(n_b, 3)`` neighbor index table along one Cartesian axis."""
    out = np.empty((coord.size, 3), dtype=np.int32)
    pc, nc = coord - 1, coord + 1
    out[:, 1] = sid
    if periodic:
        out[:, 0] = sid + (np.where(pc < 0, dim_n - 1, pc) - coord) * stride
        out[:, 2] = sid + (np.where(nc >= dim_n, 0, nc) - coord) * stride
    else:
        out[:, 0] = np.where(pc >= 0, sid - stride, -1)
        out[:, 2] = np.where(nc < dim_n, sid + stride, -1)
    return np.ascontiguousarray(out, dtype=np.int32)


def build_uniform_sweep_topology(
    nx: int, ny: int, nz: int | None = None, *, periodic: bool = False
) -> SparseSweepTopology:
    """Build separable topology for a uniform 2D or 3D Cartesian grid."""
    dims = (nx, ny) if nz is None else (nx, ny, nz)
    n_b, sid = int(np.prod(dims)), np.arange(int(np.prod(dims)), dtype=np.int32)
    mg = [g.ravel() for g in np.meshgrid(
        *[np.arange(n, dtype=np.int32) for n in dims], indexing="ij"
    )]
    strides = (ny, 1) if nz is None else (ny * nz, nz, 1)
    nbrs = [
        _uniform_axis_nbr(mg[a], sid, dims[a], strides[a], periodic)
        for a in range(len(dims))
    ]
    if nz is None:
        nbrs.append(np.zeros((0, 3), dtype=np.int32))
    return SparseSweepTopology(n_b, n_b, n_b, *nbrs, dim=len(dims))


def build_sparse_sweep_topology(coords: np.ndarray) -> SparseSweepTopology:
    """Build exact 2D or 3D separable topology for arbitrary integer *coords*."""
    pts = np.ascontiguousarray(coords, dtype=np.int64)
    n0, dim = int(pts.shape[0]), int(pts.shape[1]) if pts.ndim == 2 else 3
    if n0 == 0:
        e = np.zeros((0, 3), dtype=np.int32)
        return SparseSweepTopology(0, 0, 0, e, e, e, dim=dim)

    def _stage_back(
        dst_c: list[tuple[int, ...]], ax: int, s0_m: dict[tuple[int, ...], int],
        n_free: int,
    ) -> tuple[np.ndarray, list[tuple[int, ...]]]:
        nbr = np.full((len(dst_c), 3), -1, dtype=np.int32)
        src_m: dict[tuple[int, ...], int] = {}
        src_l: list[tuple[int, ...]] = []
        for i, c in enumerate(dst_c):
            for slot, delta in enumerate((-1, 0, 1)):
                key = (*c[:ax], c[ax] + delta, *c[ax + 1 :])
                if n_free == 0:
                    sid = s0_m.get(key)
                    if sid is not None:
                        nbr[i, slot] = sid
                    continue
                exists = (
                    any((key[0] + dx, key[1], *key[2:]) in s0_m for dx in (-1, 0, 1))
                    if n_free == 1
                    else any(
                        (key[0] + dx, key[1] + dy, key[2]) in s0_m
                        for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                    )
                )
                if exists:
                    sid = src_m.get(key)
                    if sid is None:
                        sid = len(src_l)
                        src_m[key] = sid
                        src_l.append(key)
                    nbr[i, slot] = sid
        return np.ascontiguousarray(nbr, dtype=np.int32), src_l

    s0_c = [tuple(int(pts[i, a]) for a in range(dim)) for i in range(n0)]
    s0_m = {c: i for i, c in enumerate(s0_c)}
    if dim == 2:
        y_n, s1_c = _stage_back(s0_c, 1, s0_m, 1)
        x_n, _ = _stage_back(s1_c, 0, s0_m, 0)
        return SparseSweepTopology(
            n0, len(s1_c), n0, x_n, y_n, np.zeros((0, 3), np.int32), dim=2
        )
    z_n, s2_c = _stage_back(s0_c, 2, s0_m, 2)
    y_n, s1_c = _stage_back(s2_c, 1, s0_m, 1)
    x_n, _ = _stage_back(s1_c, 0, s0_m, 0)
    return SparseSweepTopology(n0, len(s1_c), len(s2_c), x_n, y_n, z_n, dim=3)
