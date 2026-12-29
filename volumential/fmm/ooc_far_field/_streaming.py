# SPDX-License-Identifier: MIT
"""Streaming source providers, output sinks, and Morton converters."""

from __future__ import annotations

import itertools
import math
from abc import (
    ABC,
    abstractmethod,
)
from collections.abc import Callable
from pathlib import Path
from typing import (
    Any,
    Literal,
)

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.traversal import NativeTreeGeometry
from volumential.fmm.ooc_far_field._morton import encode_morton_level_i64


def mesh_tree_to_morton_leaf_slabs(
    tree: Any,
    geom: NativeTreeGeometry,
    user_values: np.ndarray,
    quad_order: int,
    queue: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reorder uniform-tree user DOF array into Morton ``(N_leaves, q^d)`` slabs.

    Aligns each box's internal quadrature points to the canonical tensor-product
    ``meshgrid(0.5 * leggauss(q), ..., indexing="ij")`` ordering used by
    :class:`~volumential.fmm.exp_m2l.ExpM2LFarFieldEngine` and
    :class:`~volumential.fmm.taylor_m2l.engine.TaylorM2LFarFieldEngine`.
    """
    from volumential._runtime.device import to_host

    d = int(geom.dim)
    q = int(quad_order)
    n_q = q**d
    assert geom.leaf_box_ids is not None
    leaf_ids = np.asarray(geom.leaf_box_ids, dtype=np.int64)
    leaf_levels = geom.box_levels[leaf_ids]
    max_lev = int(leaf_levels[0])
    if not bool(np.all(leaf_levels == max_lev)):
        raise ValueError(
            "mesh_tree_to_morton_leaf_slabs requires a uniform leaf-level tree"
        )
    leaf_coords = geom.box_coords[leaf_ids]
    morton_keys = encode_morton_level_i64(leaf_coords, d, level=max_lev)

    uid = np.asarray(to_host(queue, tree.user_source_ids), dtype=np.int64)
    vals_tree = np.asarray(user_values, dtype=np.float64)[uid]
    box_starts = np.asarray(to_host(queue, tree.box_source_starts), dtype=np.int64)
    box_centers = np.asarray(to_host(queue, tree.box_centers), dtype=np.float64)
    sources = np.asarray([to_host(queue, c) for c in tree.sources], dtype=np.float64)
    b_l = float(tree.root_extent) * (0.5**max_lev)
    xi_1d, _ = leggauss(q)
    xi_u = 0.5 * xi_1d
    strides = np.array([q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64)

    n_leaves = 1 << (d * max_lev)
    slabs = np.zeros((n_leaves, n_q), dtype=vals_tree.dtype)
    tree_gidx_by_morton = np.empty((n_leaves, n_q), dtype=np.int64)

    for idx_b in range(int(leaf_ids.size)):
        bid = int(leaf_ids[idx_b])
        mk = int(morton_keys[idx_b])
        s0 = int(box_starts[bid])
        pts_rel = (sources[:, s0 : s0 + n_q] - box_centers[:, bid : bid + 1]) / b_l
        c_pos = sum(
            np.argmin(np.abs(pts_rel[ax, :, None] - xi_u[None, :]), axis=1)
            * strides[ax]
            for ax in range(d)
        )
        inv_p = np.empty(n_q, dtype=np.int64)
        inv_p[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int64)
        tree_gidx_by_morton[mk] = inv_p
        slabs[mk] = vals_tree[inv_p]

    meta = {
        "user_source_ids": uid,
        "tree_gidx_by_morton": tree_gidx_by_morton,
        "n_pts": int(vals_tree.size),
        "level": max_lev,
        "dim": d,
        "quad_order": q,
        "root_extent": float(tree.root_extent),
    }
    return slabs, meta

def morton_leaf_slabs_to_tree_order(
    slabs: np.ndarray,
    meta: dict[str, Any],
) -> np.ndarray:
    """Invert :func:`mesh_tree_to_morton_leaf_slabs` back to user DOF order."""
    n_pts = int(meta["n_pts"])
    uid = meta["user_source_ids"]
    gidx = meta["tree_gidx_by_morton"]
    pot_tree = np.empty(n_pts, dtype=slabs.dtype)
    pot_tree[gidx.ravel()] = slabs.ravel()
    pot_user = np.empty_like(pot_tree)
    pot_user[uid] = pot_tree
    return pot_user

def extract_uniform_list1_table_matrices(
    near_field_table: Any,
    *,
    level: int,
    root_extent: float,
    kernel_type: str = "laplace",
    dim: int = 3,
) -> dict[tuple[int, ...], np.ndarray]:
    """Extract all ``3**dim`` same-level ``(q^d, q^d)`` List-1 matrices from a table.

    Applies the exact homogeneous box-extent scaling for uniform level *level*
    so Pass 3 of :class:`HierarchicalOOCFMMEngine` matches in-core
    ``apply_list1_tables`` to machine precision.
    """
    tbl = near_field_table
    if isinstance(tbl, (list, tuple)):
        tbl = tbl[0]
    b_l = float(root_extent) * (0.5 ** int(level))
    tbl_ext = float(tbl.source_box_extent)
    ratio = b_l / tbl_ext
    ktype = str(kernel_type).lower()
    if ktype == "yukawa":
        scale = 1.0 if abs(ratio - 1.0) < 1e-12 else ratio**2
    else:
        scale = ratio**2

    n_q = int(tbl.n_q_points)
    tbl_data = np.asarray(tbl.data, dtype=np.float64)
    vec_to_cid: dict[tuple[int, ...], int] = {}
    for cid, vec in enumerate(tbl.interaction_case_vecs):
        v_arr = np.asarray(vec, dtype=np.float64)
        key = tuple(round(float(x)) for x in v_arr)
        vec_to_cid[key] = cid

    out: dict[tuple[int, ...], np.ndarray] = {}
    for off in itertools.product((-1, 0, 1), repeat=int(dim)):
        cid = vec_to_cid.get(off)
        if cid is None:
            cid = vec_to_cid.get(tuple(2 * v for v in off))
        if cid is None:
            continue
        mat = np.empty((n_q, n_q), dtype=np.float64)
        for src_m in range(n_q):
            for tgt_q in range(n_q):
                eid = int(tbl.get_entry_index(src_m, tgt_q, cid))
                mat[tgt_q, src_m] = tbl_data[eid]
        out[off] = np.ascontiguousarray(scale * mat, dtype=np.float64)
    return out


class StreamingSourceProvider(ABC):
    """Abstract provider supplying leaf box source DOFs by Morton key/coords."""

    @abstractmethod
    def read_leaves(
        self,
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
    ) -> np.ndarray:
        """Return contiguous ``(len(morton_keys), dofs_per_box)`` leaf sources."""

class ArraySourceProvider(StreamingSourceProvider):
    """Source provider backed by an in-memory ``np.ndarray`` or ``np.memmap``."""

    def __init__(self, leaf_values: np.ndarray) -> None:
        arr = np.asarray(leaf_values)
        if arr.ndim != 2:
            raise ValueError(
                "leaf_values must have shape (n_leaves, dofs_per_box), "
                f"got {arr.shape!r}"
            )
        self._arr = leaf_values

    @property
    def array(self) -> np.ndarray:
        """Return the underlying leaf array or memmap."""
        return self._arr

    def read_leaves(
        self,
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
    ) -> np.ndarray:
        """Gather requested Morton-indexed leaf rows into a contiguous array."""
        _ = (coords, level)
        if morton_keys.size == 0:
            return np.empty((0, self._arr.shape[1]), dtype=self._arr.dtype)
        # Fast contiguous slice path when keys form a unit-stride range
        k0 = int(morton_keys[0])
        k1 = int(morton_keys[-1])
        n_rows = int(self._arr.shape[0])
        if k0 < 0 or k1 >= n_rows:
            raise IndexError(
                f"Morton key range [{k0}, {k1}] out of bounds for source array "
                f"with {n_rows} leaves"
            )
        if k1 - k0 + 1 == int(morton_keys.size) and bool(
            np.all(morton_keys[1:] == morton_keys[:-1] + 1)
        ):
            return np.ascontiguousarray(self._arr[k0 : k1 + 1])
        return np.ascontiguousarray(self._arr[morton_keys])

class MemmapSourceProvider(ArraySourceProvider):
    """Disk-backed ``np.memmap`` source provider for bounded Host RAM streaming."""

    def __init__(
        self,
        path: str | Path,
        shape: tuple[int, int],
        dtype: Any = "float64",
        *,
        mode: Literal["r", "r+", "w+", "c"] = "r+",
    ) -> None:
        self._path = Path(path)
        mm = np.memmap(self._path, dtype=np.dtype(dtype), mode=mode, shape=shape)
        super().__init__(mm)

    @property
    def path(self) -> Path:
        """Return the backing file path of the ``np.memmap`` slab."""
        return self._path

    def flush(self) -> None:
        """Flush any pending memmap writes to disk."""
        if isinstance(self._arr, np.memmap):
            self._arr.flush()

class ProceduralSourceProvider(StreamingSourceProvider):
    """Callback-driven procedural source provider for ``100B-1T`` DOF streaming.

    Evaluates ``eval_fn(coords, morton_keys, level, root_extent, quad_order)``
    on demand for each streamed brick without storing ``O(N_leaves)`` source
    arrays in RAM or on disk.
    """

    def __init__(
        self,
        eval_fn: Callable[[np.ndarray, np.ndarray, int, float, int], np.ndarray],
        *,
        root_extent: float = 2.0,
        quad_order: int = 4,
        dtype: Any = "float64",
    ) -> None:
        self._eval_fn = eval_fn
        self._root_extent = float(root_extent)
        self._quad_order = int(quad_order)
        self._dtype = np.dtype(dtype)

    def read_leaves(
        self,
        coords: np.ndarray,
        morton_keys: np.ndarray,
        level: int,
    ) -> np.ndarray:
        """Procedurally generate leaf source DOFs for the requested Morton brick."""
        out = self._eval_fn(
            coords, morton_keys, int(level), self._root_extent, self._quad_order
        )
        return np.ascontiguousarray(out, dtype=self._dtype)

class StreamingOutputSink(ABC):
    """Abstract sink receiving evaluated leaf potentials brick by brick."""

    @abstractmethod
    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Commit a contiguous brick of evaluated leaf potentials."""

    @abstractmethod
    def finalize(self) -> Any:
        """Flush and return the finalized output object or summary."""

class ArrayOutputSink(StreamingOutputSink):
    """In-memory ``np.ndarray`` or ``np.memmap`` output sink."""

    def __init__(self, out_array: np.ndarray) -> None:
        if out_array.ndim != 2:
            raise ValueError(
                "out_array must have shape (n_leaves, dofs_per_box), "
                f"got {out_array.shape!r}"
            )
        self._arr = out_array

    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Write leaf brick potentials into ``out_array`` at ``morton_keys``."""
        if morton_keys.size == 0:
            return
        k0 = int(morton_keys[0])
        k1 = int(morton_keys[-1])
        if k1 - k0 + 1 == int(morton_keys.size) and bool(
            np.all(morton_keys[1:] == morton_keys[:-1] + 1)
        ):
            self._arr[k0 : k1 + 1] = values
        else:
            self._arr[morton_keys] = values

    def finalize(self) -> np.ndarray:
        """Flush (if memmap) and return the output array."""
        if isinstance(self._arr, np.memmap):
            self._arr.flush()
        return self._arr

class MemmapOutputSink(ArrayOutputSink):
    """Disk-backed ``np.memmap`` output sink keeping Host RAM strictly bounded."""

    def __init__(
        self,
        path: str | Path,
        shape: tuple[int, int],
        dtype: Any = "float64",
    ) -> None:
        self._path = Path(path)
        mm = np.memmap(self._path, dtype=np.dtype(dtype), mode="w+", shape=shape)
        super().__init__(mm)

    @property
    def path(self) -> Path:
        """Return the backing file path of the output ``np.memmap``."""
        return self._path

class ReducingOutputSink(StreamingOutputSink):
    """Constant-RAM streaming reduction sink for ``100B-1T`` DOF verification.

    Accumulates exact running L2 norm, max absolute value, leaf/DOF counts,
    and optionally retains the most recently written brick for point-wise
    verification without allocating ``O(N_leaves)`` storage.
    """

    def __init__(self, *, keep_samples: bool = False) -> None:
        self.l2_norm_sq: float = 0.0
        self.max_abs: float = 0.0
        self.n_leaves_written: int = 0
        self.n_dofs_written: int = 0
        self.min_morton_key: int | None = None
        self.max_morton_key: int | None = None
        self._keep_samples = bool(keep_samples)
        self.samples: dict[int, np.ndarray] = {}

    def write_leaves(self, morton_keys: np.ndarray, values: np.ndarray) -> None:
        """Accumulate streaming norms and optional sample rows."""
        if morton_keys.size == 0:
            return
        v64 = np.asarray(values, dtype=np.float64)
        self.l2_norm_sq += float(np.sum(v64 * v64))
        cur_max = float(np.max(np.abs(v64)))
        self.max_abs = max(self.max_abs, cur_max)
        self.n_leaves_written += int(morton_keys.size)
        self.n_dofs_written += int(values.size)
        lo = int(morton_keys.min())
        hi = int(morton_keys.max())
        self.min_morton_key = (
            lo if self.min_morton_key is None else min(self.min_morton_key, lo)
        )
        self.max_morton_key = (
            hi if self.max_morton_key is None else max(self.max_morton_key, hi)
        )
        if self._keep_samples:
            self.samples[int(morton_keys[0])] = np.array(values, copy=True)

    def finalize(self) -> dict[str, Any]:
        """Return summary statistics of all streamed leaf potentials."""
        return {
            "l2_norm": math.sqrt(self.l2_norm_sq),
            "max_abs": self.max_abs,
            "n_leaves_written": self.n_leaves_written,
            "n_dofs_written": self.n_dofs_written,
            "min_morton_key": self.min_morton_key,
            "max_morton_key": self.max_morton_key,
        }
