# SPDX-License-Identifier: MIT
"""List 4 source upsampling and precomputed P2L geometry groups."""

from __future__ import annotations

import hashlib
import logging
import math
import weakref
from collections import namedtuple
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise, permutations, product
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Arr, Distinct, Fin, Ragged, Rows, Schedule, kernel, reduce_sum
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    _array_layout_cache_token,
    resolve_transform_kind,
    to_device,
)
from volumential._runtime.tensor_ops import tensor_contract_nd
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

# pyright: reportUndefinedVariable=false, reportInvalidTypeForm=false
# pyright: reportInvalidTypeArguments=false
logger = logging.getLogger(__name__)
#: Default upsampling factor (``ceil(1.5 * q_order)`` Gauss nodes per axis).
LIST4_UPSAMPLING: float = 1.5
_NODE_MATCH_TOL = 1.0e-6
_B3_CANONICAL_QUARTER = (
    (1, 1, 5), (1, 3, 5), (1, 5, 5), (3, 3, 5), (3, 5, 5), (5, 5, 5),
)
_B3_CANONICAL_INDEX = {t: i for i, t in enumerate(_B3_CANONICAL_QUARTER)}
_LevelPlan = namedtuple(
    "_LevelPlan",
    "lev_start lev_stop n_lev_boxes dst_box starts matrix_ids octant_ids "
    "source_rows matrices signs",
)
_HostMatrixGroup = namedtuple(
    "_HostMatrixGroup", "dst_boxes octant_ids source_rows matrix_t"
)
_HostLevelPlan = namedtuple(
    "_HostLevelPlan", "lev_start lev_stop n_lev_boxes ncoeff signs groups"
)


def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support ('pyopencl' missing)."
        ) from exc
    return cl_mod, cla_mod


def default_list4_upsampling(dim: int) -> float:
    """Return the default ``list4_upsampling`` factor for dimension *dim*."""
    _ = int(dim)
    return float(LIST4_UPSAMPLING)


def normalize_list4_upsampling(list4_upsampling: Any, dim: int) -> float:
    """Validate a ``list4_upsampling`` argument and return it as a float."""
    if list4_upsampling is None:
        return default_list4_upsampling(dim)
    msg = f"list4_upsampling must be a finite real >= 1, not {list4_upsampling!r}"
    if isinstance(list4_upsampling, bool) or not isinstance(list4_upsampling, Real):
        raise TypeError(msg)
    factor = float(list4_upsampling)
    if not math.isfinite(factor) or factor < 1:
        raise ValueError(msg)
    return factor


def list4_upsampled_q_order(q_order: int, list4_upsampling: float) -> int:
    """Return Gauss nodes per axis of the upsampled List 4 rule."""
    q = int(q_order)
    return max(q, math.ceil(float(list4_upsampling) * q - 1e-9))


def _lagrange_basis_values(nodes: np.ndarray, points: np.ndarray) -> np.ndarray:
    return evaluate_lagrange_basis_1d_all(nodes, points).T


@lru_cache(maxsize=32)
def _list4_upsampling_1d(q_order: int, fine_q: int) -> tuple[np.ndarray, np.ndarray]:
    cn, cw = np.polynomial.legendre.leggauss(q_order)
    fn, fw = np.polynomial.legendre.leggauss(fine_q)
    m1 = np.ascontiguousarray(
        fw[:, None] * _lagrange_basis_values(cn, fn) / cw[None, :], np.float64
    )
    fn.setflags(write=False)
    m1.setflags(write=False)
    return fn, m1


@lru_cache(maxsize=32)
def _list4_upsampling_rule(
    q_order: int, fine_q: int, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    fn, m1 = _list4_upsampling_1d(q_order, fine_q)
    mat = m1
    for _ in range(dim - 1):
        mat = np.kron(mat, m1)
    ref = np.ascontiguousarray(
        fn[np.array(list(product(range(fine_q), repeat=dim)))].T
    )
    mat.setflags(write=False)
    ref.setflags(write=False)
    return ref, mat


def list4_upsampling_matrix(
    q_order: int, fine_q_order: int, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cached reference-box upsampling rule ``(ref_nodes, matrix)``."""
    return _list4_upsampling_rule(int(q_order), int(fine_q_order), int(dim))


def _fine_box_nodes(
    centers: np.ndarray, hs: np.ndarray, ref_nodes: np.ndarray, dim: int, dtype: Any
) -> np.ndarray:
    pts = centers[:, :, None] + hs[None, :, None] * ref_nodes[:, None, :]
    return np.ascontiguousarray(pts.reshape(dim, -1).astype(dtype, copy=False))


@dataclass(frozen=True)
class List4UpsampledSources:
    """Upsampled sources of a traversal's List 4 source boxes on the host."""

    source_boxes: np.ndarray
    gather: np.ndarray
    matrix: np.ndarray
    sources: np.ndarray
    box_source_starts: np.ndarray
    box_source_counts_nonchild: np.ndarray
    matrix_1d: np.ndarray | None = None
    _u1_dev_cache: dict[Any, pyopencl.array.Array] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _get_u1_dev(self, queue: cl.CommandQueue) -> pyopencl.array.Array:
        if queue.context not in self._u1_dev_cache:
            assert self.matrix_1d is not None
            self._u1_dev_cache[queue.context] = to_device(
                queue, np.ascontiguousarray(self.matrix_1d)
            )
        return self._u1_dev_cache[queue.context]

    @property
    def nsources(self) -> int:
        """Number of upsampled sources."""
        return int(self.sources.shape[1])

    def _upsample_separable_host(self, coarse: np.ndarray) -> np.ndarray:
        nbox, dim = self.gather.shape[0], self.sources.shape[0]
        dt = np.result_type(coarse.dtype, self.matrix.dtype)
        if nbox == 0:
            return np.empty(0, dtype=dt)
        if self.matrix_1d is None or dim not in (1, 2, 3):
            out = coarse @ self.matrix.astype(dt, copy=False).T
            return np.ascontiguousarray(out.reshape(-1))
        c_q, u1 = self.matrix_1d.shape[1], np.ascontiguousarray(self.matrix_1d, dt)
        out = np.ascontiguousarray(coarse, dt).reshape((nbox, *([c_q] * dim)))
        for _ in range(dim):
            out = np.tensordot(out, u1, axes=([1], [1]))
        return np.ascontiguousarray(out.reshape(-1))

    def upsample(self, strengths: np.ndarray) -> np.ndarray:
        """Return upsampled strengths in the order of :attr:`sources`."""
        return self.upsample_gathered(np.asarray(strengths)[self.gather])

    def upsample_device(
        self, actx: Any, strengths: Any, gather: Any, matrix: Any
    ) -> Any:
        """Interpolate tree-order strengths on device via 1D sum factorization."""
        q, nbox, dim = actx.queue, self.gather.shape[0], self.sources.shape[0]
        if nbox == 0:
            dt = np.result_type(strengths.dtype, self.matrix.dtype)
            return _require_pyopencl()[1].empty(q, (0,), dtype=dt)
        coarse = strengths.with_queue(q)[gather.reshape(-1)]
        if self.matrix_1d is not None and dim in (1, 2, 3):
            c_q = int(self.matrix_1d.shape[1])
            sh = (nbox, *([c_q] * dim))
            out, _ = tensor_contract_nd(
                q, coarse.reshape(sh), [self._get_u1_dev(q)] * dim
            )
        else:
            out, _ = tensor_contract_nd(
                q, coarse.reshape(self.gather.shape), [matrix]
            )
        return out.reshape(-1)

    def upsample_gathered(self, coarse: np.ndarray) -> np.ndarray:
        """Return upsampled strengths from strengths in :attr:`gather` order."""
        return self._upsample_separable_host(
            np.asarray(coarse).reshape(self.gather.shape)
        )


def build_list4_upsampled_sources(
    *, lists: Any, sources: Any, box_centers: Any, box_levels: Any,
    root_extent: float, box_source_starts: Any, box_source_counts_nonchild: Any,
    q_order: int, fine_q_order: int, gather_coordinates: Any = None,
    compute_fine_sources: bool = True,
) -> tuple[List4UpsampledSources | None, str | None]:
    """Place the upsampled nodes of the List 4 source boxes in *lists*."""
    lists = np.asarray(lists)
    centers_all, levels = np.asarray(box_centers), np.asarray(box_levels)
    starts = np.asarray(box_source_starts)
    counts = np.asarray(box_source_counts_nonchild)
    dim, cdt, q_ord, fq = (
        len(sources), sources[0].dtype, int(q_order), int(fine_q_order)
    )
    nq = q_ord**dim
    ref_nodes, matrix = list4_upsampling_matrix(q_ord, fq, dim)
    _, mat_1d = _list4_upsampling_1d(q_ord, fq)
    sboxes = np.unique(lists.astype(np.int64))
    sboxes = sboxes[counts[sboxes] > 0]
    new_st = np.zeros(len(counts), starts.dtype)
    new_cnt = np.zeros(len(counts), counts.dtype)
    if len(sboxes) == 0:
        return List4UpsampledSources(
            sboxes, np.zeros((0, nq), np.int64), matrix,
            np.zeros((dim, 0), cdt), new_st, new_cnt, mat_1d,
        ), None
    bad = np.unique(counts[sboxes][counts[sboxes] != nq])
    if len(bad):
        return None, (
            f"List 4 boxes hold {bad.tolist()} sources where "
            f"q_order**dim = {nq} is needed"
        )

    gather = starts[sboxes].astype(np.int64)[:, None] + np.arange(nq)
    centers, hs = centers_all[:, sboxes], 0.5 * float(root_extent) / 2.0 ** levels[sboxes]
    coords = (
        np.stack([ax[gather] for ax in sources])
        if gather_coordinates is None else gather_coordinates(sources, gather)
    )
    ref = (coords - centers[:, :, None]) / hs[None, :, None]
    gnodes = np.polynomial.legendre.leggauss(q_ord)[0]
    nearest = np.searchsorted(0.5 * (gnodes[1:] + gnodes[:-1]), ref)
    mismatch = float(np.max(np.abs(ref - gnodes[nearest])))
    if mismatch > _NODE_MATCH_TOL:
        return None, f"List 4 sources off {q_ord}-pt Gauss nodes by {mismatch:.1e}"
    tidx = np.zeros(nearest.shape[1:], np.int64)
    for ax in range(dim):
        tidx = tidx * q_ord + nearest[ax]
    if not np.all(np.sort(tidx, axis=1) == np.arange(nq)):
        return None, "a List 4 source box has two sources at the same node"
    gather = np.take_along_axis(gather, np.argsort(tidx, axis=1), axis=1)
    fine_src = (
        _fine_box_nodes(centers, hs, ref_nodes, dim, cdt)
        if compute_fine_sources else np.zeros((dim, 0), cdt)
    )
    n_fine = int(ref_nodes.shape[1])
    new_st[sboxes], new_cnt[sboxes] = np.arange(len(sboxes)) * n_fine, n_fine
    return List4UpsampledSources(
        sboxes, gather, matrix, fine_src, new_st, new_cnt, mat_1d
    ), None


def _lists_cache_key(lists: Any) -> tuple[Any, ...]:
    if isinstance(lists, np.ndarray):
        dig = hashlib.sha1(np.ascontiguousarray(lists).tobytes()).hexdigest()
        return ("host", lists.shape, lists.dtype.str, dig)
    return (_array_layout_cache_token(lists), int(lists.size))


class List4UpsamplingMixin:
    """Wrangler state for upsampled List 4 P2L evaluation."""

    if TYPE_CHECKING:
        quad_order: int
        tree: Any
        source_extra_kwargs: dict[str, Any]

    def _init_list4_upsampling(self, list4_upsampling: Any, dim: int) -> None:
        self.list4_upsampling = normalize_list4_upsampling(list4_upsampling, dim)
        self._list4_upsampling_cache: Any = None
        self._list4_upsampling_logged = False

    @property
    def list4_upsampled_q_order(self) -> int:
        """Gauss nodes per axis of the rule List 4 sources are upsampled to."""
        return list4_upsampled_q_order(self.quad_order, self.list4_upsampling)

    def _list4_upsampling_unsupported_reason(self) -> str | None:
        if getattr(self, "source_extra_kwargs", None):
            keys = ", ".join(sorted(self.source_extra_kwargs))
            return f"the source kernels take per-source arguments ({keys})"
        return None

    def _get_list4_upsampled_sources(
        self, lists: Any, to_host: Any, gather_coordinates: Any = None,
        *, compute_fine_sources: bool = True,
    ) -> List4UpsampledSources | None:
        fine_q = self.list4_upsampled_q_order
        if fine_q <= self.quad_order or int(lists.size) == 0:
            return None
        reason, log, upsampled = (
            self._list4_upsampling_unsupported_reason(), logger.info, None
        )
        if reason is None:
            log, key, c = (
                logger.warning, (_lists_cache_key(lists), fine_q),
                self._list4_upsampling_cache,
            )
            if (
                c is not None and c[0] == key
                and (c[3] is None or c[3]() is not None)
                and (
                    not compute_fine_sources or c[1] is None
                    or c[1].sources.shape[1] > 0 or len(c[1].source_boxes) == 0
                )
            ):
                _, upsampled, reason, _ = c
            else:
                tr = self.tree
                srcs = (
                    tr.sources if gather_coordinates is not None
                    else np.stack([to_host(ax) for ax in tr.sources])
                )
                upsampled, reason = build_list4_upsampled_sources(
                    lists=to_host(lists), sources=srcs,
                    gather_coordinates=gather_coordinates,
                    box_centers=to_host(tr.box_centers),
                    box_levels=to_host(tr.box_levels), root_extent=tr.root_extent,
                    box_source_starts=to_host(tr.box_source_starts),
                    box_source_counts_nonchild=to_host(
                        tr.box_source_counts_nonchild
                    ),
                    q_order=self.quad_order, fine_q_order=fine_q,
                    compute_fine_sources=compute_fine_sources,
                )
                ref: Any = None
                if not isinstance(lists, np.ndarray):
                    try:
                        ref = weakref.ref(lists)
                    except TypeError:
                        self._list4_upsampling_cache, ref = None, False
                if ref is not False:
                    self._list4_upsampling_cache = (key, upsampled, reason, ref)
        if upsampled is not None and len(upsampled.source_boxes) == 0:
            return None
        if upsampled is None and not self._list4_upsampling_logged:
            self._list4_upsampling_logged = True
            log("List 4 fallback (%g): %s", self.list4_upsampling, reason)
        return upsampled


@kernel
def list4_geometry_apply(
    out: Arr[Fin[n_out_boxes], Fin[ncoeff], np.float64],  # noqa: F821
    weights: Arr[Fin[n_weights], np.float64],  # noqa: F821
    gather: Arr[Fin[n_src_rows], Fin[ncoarse], Fin[n_weights]],  # noqa: F821
    dst_box: Arr[Fin[n_rows], Distinct[Fin[n_out_boxes]]],  # noqa: F821
    matrix_ids: Arr[Fin[n_rows], Ragged["pairs"], Fin[n_mats]],  # noqa: F821, UP037
    octant_ids: Arr[Fin[n_rows], Ragged["pairs"], Fin[n_octants]],  # noqa: F821, UP037
    source_rows: Arr[Fin[n_rows], Ragged["pairs"], Fin[n_src_rows]],  # noqa: F821, UP037
    matrices: Arr[Fin[n_mats], Fin[ncoeff], Fin[ncoarse], np.float64],  # noqa: F821
    signs: Arr[Fin[n_octants], Fin[ncoeff], np.float64],  # noqa: F821
    perms: Arr[Fin[n_octants], Fin[ncoarse], Fin[ncoarse]],  # noqa: F821
):
    """Accumulate List 4 P2L geometry-group contributions for one target level."""
    for row in dst_box.dom:
        for k in out.dom[0]:
            out[dst_box[row], k] = reduce_sum(
                signs[octant_ids[row, pair], k]
                * matrices[matrix_ids[row, pair], k, c]
                * weights[
                    gather[source_rows[row, pair], perms[octant_ids[row, pair], c]]
                ]
                for pair in matrix_ids.dom[row]
                for c in gather.dom[0]
            )


@lru_cache(maxsize=64)
def list4_geometry_schedule(
    transform_kind: str, wg_size: int = 1, *, split_k: bool = False
) -> Schedule:
    """Build a checked OpenCL schedule for ``list4_geometry_apply``."""
    k = list4_geometry_apply
    sched = Schedule(k, target="opencl").on_groups(k.row)
    if transform_kind == "gpu":
        if split_k:
            if wg_size < 1:
                raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
            return sched.split(k.k, int(wg_size)).on_items(k.k.inner)
        return sched.on_items(k.k)
    if transform_kind != "cpu":
        raise ValueError(f"unknown transform_kind={transform_kind!r}")
    return sched


def _unit_columns(
    wrangler: Any, level: int, nodes: np.ndarray, center: np.ndarray,
    *, rscale: Any = None,
) -> np.ndarray:
    _, cla = _require_pyopencl()
    q = wrangler.queue

    def up(x: Any) -> Any:
        return cla.to_device(q, np.ascontiguousarray(x))

    n, order = nodes.shape[1], wrangler.level_orders[level]
    ncoeff = len(wrangler.tree_indep.local_expansion(order))
    ids = up(np.arange(n, dtype=np.int32))
    return wrangler.tree_indep.p2l(order)(
        wrangler._actx, target_boxes=ids,
        source_box_starts=up(np.arange(n + 1, dtype=np.int32)),
        source_box_lists=ids, box_source_starts=ids,
        box_source_counts_nonchild=up(np.ones(n, dtype=np.int32)),
        centers=up(center), sources=obj_array_1d([up(x) for x in nodes]),
        strengths=obj_array_1d([up(np.ones(n))]),
        tgt_expansions=cla.empty(q, (n, ncoeff), np.float64), tgt_base_ibox=0,
        rscale=wrangler.level_to_rscale(level) if rscale is None else rscale,
    ).get(q)


def _compose_columns(
    cols: np.ndarray, n_groups: int, nfine: int, ncoeff: int, matrix: np.ndarray
) -> np.ndarray:
    return cols.reshape(n_groups, nfine, ncoeff).transpose(0, 2, 1) @ matrix


def _physical_bank(
    wrangler: Any, layout: List4UpsampledSources, level: int,
    centers: np.ndarray, levels: np.ndarray, source: np.ndarray, target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = np.column_stack(
        (levels[source], (centers[:, target] - centers[:, source]).T)
    )
    _, first, mat_ids = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    nfine, ncoarse = layout.matrix.shape
    st_fine = layout.box_source_starts[source[first]]
    ncoeff = len(wrangler.tree_indep.local_expansion(wrangler.level_orders[level]))
    bank = np.empty((len(first), ncoeff, ncoarse), np.float64)
    has_fine = layout.sources.shape[1] > 0
    if not has_fine:
        fq = (
            int(layout.matrix_1d.shape[0])
            if layout.matrix_1d is not None else round(nfine ** (1 / 3))
        )
        ref_nodes, _ = list4_upsampling_matrix(int(wrangler.quad_order), fq, 3)
        root_ext = float(wrangler.tree.root_extent)
    batch = max(1, (8 * 1024**2) // (8 * ncoeff * nfine))
    for beg in range(0, len(first), batch):
        end = min(beg + batch, len(first))
        if has_fine:
            nodes = layout.sources[:, (st_fine[beg:end, None] + np.arange(nfine)).ravel()]
        else:
            sb = source[first[beg:end]]
            hs = 0.5 * root_ext / (2.0 ** levels[sb])
            nodes = _fine_box_nodes(centers[:, sb], hs, ref_nodes, 3, np.float64)
        ctrs = np.repeat(centers[:, target[first[beg:end]]], nfine, axis=1)
        cols = _unit_columns(wrangler, level, nodes, ctrs)
        bank[beg:end] = _compose_columns(
            cols, end - beg, nfine, ncoeff, layout.matrix
        )
    return bank, mat_ids, np.zeros(len(mat_ids), np.int32), np.ones((8, ncoeff))


def _octant_reflection_signs(expansion: Any) -> np.ndarray:
    cids = np.asarray(expansion.get_coefficient_identifiers(), np.int32)
    act = np.arange(8, dtype=np.int32)[:, None] & ((cids % 2) @ np.array([1, 2, 4], np.int32))
    odd = ((act & 1) + ((act >> 1) & 1) + ((act >> 2) & 1)) & 1
    return np.where(odd, -1.0, 1.0).astype(np.float64)


def _inv_perm(p: Sequence[int]) -> tuple[int, int, int]:
    inv = [0, 0, 0]
    for r, ax in enumerate(p):
        inv[ax] = r
    return (inv[0], inv[1], inv[2])


def _build_pos_octant_b3_map() -> tuple[
    tuple[int, ...], dict[int, int], tuple[tuple[int, tuple[int, int, int]], ...]
]:
    codes, to_slot, info = [], {}, []
    for c in range(27):
        t = (2 * (c // 9) + 1, 2 * ((c // 3) % 3) + 1, 2 * (c % 3) + 1)
        if max(t) >= 5:
            p = tuple(sorted((0, 1, 2), key=lambda a: t[a]))
            to_slot[c] = len(codes)
            codes.append(c)
            info.append((_B3_CANONICAL_INDEX[(t[p[0]], t[p[1]], t[p[2]])], (p[0], p[1], p[2])))
    return tuple(codes), to_slot, tuple(info)


_POS_OCTANT_CODES, _POS_OCTANT_CODE_TO_SLOT, _POS_OCTANT_B3_INFO = (
    _build_pos_octant_b3_map()
)


def _laplace3d_taylor_recurrence(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, order: int
) -> list[list[np.ndarray]]:
    n_pts, inv_r2 = int(dx.shape[0]), 1.0 / (dx * dx + dy * dy + dz * dz)
    dx2, dy2, dz2 = dx * inv_r2, dy * inv_r2, dz * inv_r2
    prev2: list[np.ndarray] | None = None
    prev1: list[np.ndarray] = [np.sqrt(inv_r2).reshape(1, n_pts)]
    layers: list[list[np.ndarray]] = [prev1]
    for n in range(1, order + 1):
        c1, c2 = -(2 * n - 1) / float(n), (-(n - 1) / float(n)) * inv_r2
        cur: list[np.ndarray] = []
        for i in range(n + 1):
            row = np.zeros((n - i + 1, n_pts), np.float64)
            if i >= 1:
                row += prev1[i - 1] * dx2
            if i <= n - 1:
                row[1:] += prev1[i] * dy2
                row[:-1] += prev1[i] * dz2
            row *= c1
            if n >= 2 and prev2 is not None:
                if i >= 2:
                    row += prev2[i - 2] * c2
                if i <= n - 2:
                    p2i = prev2[i] * c2
                    row[2:] += p2i
                    row[:-2] += p2i
            cur.append(row)
        layers.append(cur)
        prev2, prev1 = prev1, cur
    return layers


def _contract_3d_separable(arr: np.ndarray, mat_1d: np.ndarray, q: int) -> np.ndarray:
    nm, ng = int(arr.shape[0]), int(arr.shape[1])
    out = np.empty((nm, ng, q, q, q), np.float64)
    for b0 in range(0, nm, 32):
        cur = arr[b0 : min(b0 + 32, nm)]
        for _ in range(3):
            cur = np.tensordot(cur, mat_1d, axes=([2], [0]))
        out[b0 : b0 + cur.shape[0]] = cur
    return out


def _eval_laplace3d_unit_maps_arbitrary(
    canon_xyz: np.ndarray, cids: tuple[tuple[int, int, int], ...],
    q_order: int, fine_order: int, order: int,
) -> np.ndarray:
    ng = int(canon_xyz.shape[0])
    fn1d, mat_1d = _list4_upsampling_1d(q_order, fine_order)
    dx, dy, dz = (
        (canon_xyz[:, ax : ax + 1] - g.ravel()[None, :]).ravel()
        for ax, g in enumerate(np.meshgrid(*([0.5 * fn1d] * 3), indexing="ij"))
    )
    layers = _laplace3d_taylor_recurrence(dx, dy, dz, order)
    facts = [float(math.factorial(k)) for k in range(order + 1)]
    raw = np.empty((len(cids), ng * fine_order**3), np.float64)
    for m, (i, j, k) in enumerate(cids):
        raw[m] = layers[i + j + k][i][j] * (facts[i] * facts[j] * facts[k])
    c3 = _contract_3d_separable(
        raw.reshape(len(cids), ng, fine_order, fine_order, fine_order),
        mat_1d, q_order,
    )
    return np.ascontiguousarray(
        c3.transpose(1, 0, 2, 3, 4).reshape(ng, len(cids), q_order**3)
    )


@lru_cache(maxsize=32)
def _b3_canonical_laplace3d_bank(
    q_order: int, fine_order: int, order: int,
    cids: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    fn1d, mat_1d = _list4_upsampling_1d(q_order, fine_order)
    f_ref, canon6 = 0.5 * fn1d, np.asarray(_B3_CANONICAL_QUARTER, np.float64) / 4.0
    ia, ib = np.triu_indices(fine_order)
    rf, od = np.arange(fine_order), ia != ib

    def _pair(a: np.ndarray, b: np.ndarray, zf: bool) -> tuple[np.ndarray, ...]:
        if zf:
            return (np.repeat(rf, len(a)), np.tile(a, fine_order), np.tile(b, fine_order))
        return (np.repeat(a, fine_order), np.repeat(b, fine_order), np.tile(rf, len(a)))

    xy, yz = _pair(ia, ib, False), _pair(ia, ib, True)
    xy_od, yz_od = _pair(ib[od], ia[od], False), _pair(ib[od], ia[od], True)
    full_i = tuple(g.ravel() for g in np.meshgrid(rf, rf, rf, indexing="ij"))
    tri = [
        (a, b, c) for a in range(fine_order)
        for b in range(a, fine_order) for c in range(b, fine_order)
    ]
    tri_i = tuple(np.array([p[a] for p in tri], dtype=np.intp) for a in range(3))
    specs = ((0, xy), (3, xy), (2, yz), (4, yz), (1, full_i), (5, tri_i))
    coords = [[canon6[g, ax] - f_ref[idx[ax]] for g, idx in specs] for ax in range(3)]
    st = np.cumsum([0, *(int(a.shape[0]) for a in coords[0])])
    sls = {g: slice(int(st[k]), int(st[k + 1])) for k, (g, _) in enumerate(specs)}
    dx, dy, dz = (np.concatenate(c) for c in coords)
    layers = _laplace3d_taylor_recurrence(dx, dy, dz, order)
    facts = [float(math.factorial(k)) for k in range(order + 1)]
    needed = sorted({p for mi in cids for p in permutations(mi)})
    mi_row = {mi: idx for idx, mi in enumerate(needed)}
    full = np.empty((len(needed), 6, fine_order, fine_order, fine_order), np.float64)
    m_xy, m_yz = np.repeat(od, fine_order), np.tile(od, fine_order)
    s3_tri = tuple(
        (_inv_perm(p), tuple(tri_i[a] for a in p)) for p in permutations((0, 1, 2))
    )
    for r_i, mi in enumerate(needed):
        i, j, k = mi
        deg, fac = i + j + k, facts[i] * facts[j] * facts[k]
        val, vji, vik = (
            layers[deg][i][j] * fac, layers[deg][j][i] * fac, layers[deg][i][k] * fac
        )
        for g in (0, 3):
            full[r_i, g, xy[0], xy[1], xy[2]] = val[sls[g]]
            full[r_i, g, xy_od[0], xy_od[1], xy_od[2]] = vji[sls[g]][m_xy]
        for g in (2, 4):
            full[r_i, g, yz[0], yz[1], yz[2]] = val[sls[g]]
            full[r_i, g, yz_od[0], yz_od[1], yz_od[2]] = vik[sls[g]][m_yz]
        full[r_i, 1] = val[sls[1]].reshape(fine_order, fine_order, fine_order)
        for inv_p, (p0, p1, p2) in s3_tri:
            full[r_i, 5, p0, p1, p2] = (
                layers[deg][mi[inv_p[0]]][mi[inv_p[1]]][sls[5]] * fac
            )

    canon_c = _contract_3d_separable(full, mat_1d, q_order)
    ncoeff, ncoarse = len(cids), q_order**3
    bank19 = np.empty((len(_POS_OCTANT_CODES), ncoeff, ncoarse), np.float64)
    for slot, (ci, perm) in enumerate(_POS_OCTANT_B3_INFO):
        inv_p = _inv_perm(perm)
        rows = np.array(
            [mi_row[(mi[perm[0]], mi[perm[1]], mi[perm[2]])] for mi in cids],
            dtype=np.intp,
        )
        axes = (0, 1 + inv_p[0], 1 + inv_p[1], 1 + inv_p[2])
        bank19[slot] = np.transpose(canon_c[rows, ci], axes).reshape(ncoeff, ncoarse)
    bank19.setflags(write=False)
    return bank19


def clear_list4_canonical_cache() -> None:
    """Clear the process-level :math:`B_3`-canonical 3D Laplace List 4 cache."""
    _b3_canonical_laplace3d_bank.cache_clear()


def _laplace3d_symmetric_bank(
    wrangler: Any, expansion: Any, level: int, centers: np.ndarray,
    levels: np.ndarray, source: np.ndarray, target: np.ndarray, fine_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order, q_order = int(wrangler.level_orders[level]), int(wrangler.quad_order)
    widths = float(wrangler.tree.root_extent) * (0.5 ** levels[source].astype(np.int64))
    delta = (centers[:, target] - centers[:, source]).T / widths[:, None]
    oct_ids, abs_d = (delta < 0) @ np.array([1, 2, 4], np.int32), np.abs(delta)
    cids: tuple[tuple[int, int, int], ...] = tuple(
        (int(mi[0]), int(mi[1]), int(mi[2]))
        for mi in expansion.get_coefficient_identifiers()
    )
    degs = np.array([sum(mi) for mi in cids], np.int64)
    signs = _octant_reflection_signs(expansion)
    rscale = float(wrangler.level_to_rscale(level))
    qtr = np.rint(4.0 * abs_d).astype(np.int64)
    if (
        np.all(widths == widths[0]) and np.all((qtr >= 1) & (qtr <= 5) & (qtr % 2 == 1))
        and np.all(np.max(qtr, axis=1) == 5)
        and np.allclose(qtr, 4.0 * abs_d, atol=32 * np.finfo(float).eps, rtol=0.0)
    ):
        present, mat_ids = np.unique(
            (qtr // 2) @ np.array([9, 3, 1], np.int64), return_inverse=True
        )
        slots = np.array([_POS_OCTANT_CODE_TO_SLOT[int(c)] for c in present], np.intp)
        h0 = float(widths[0])
        bank = _b3_canonical_laplace3d_bank(q_order, fine_order, order, cids)[slots]
        bank = bank * (((rscale / h0) ** degs) / h0)[None, :, None]
    else:
        keys, first, mat_ids = np.unique(
            np.column_stack((levels[source], abs_d)),
            axis=0, return_index=True, return_inverse=True,
        )
        cw = widths[first]
        scale = (((rscale / cw)[:, None] ** degs[None, :]) / cw[:, None])[:, :, None]
        bank = (
            _eval_laplace3d_unit_maps_arbitrary(
                keys[:, 1:], cids, q_order, fine_order, order
            ) * scale
        )
    return bank, mat_ids, oct_ids, signs


def build_geometry_groups(
    wrangler: Any, layout: List4UpsampledSources, targets: Any,
    starts: Any, lists: Any, *, level_starts: Any,
) -> tuple[Any, Any, list[Any]]:
    """Compose unit-source P2L columns with interpolation once per geometry."""
    from sumpy.expansion.local import VolumeTaylorLocalExpansionBase
    from sumpy.kernel import LaplaceKernel

    if wrangler.tree.dimensions != 3:
        raise ValueError("build_geometry_groups requires a 3D tree")
    q = wrangler.queue
    use_host = resolve_transform_kind(q, "auto")[0] == "cpu"
    centers, levels = wrangler.tree.box_centers.get(q), wrangler.tree.box_levels.get(q)
    tgt_ids, st_h, srcs = targets.get(q), starts.get(q), lists.get(q)
    offsets, plans, q_ord = (
        wrangler.local_expansions_level_starts(), [], int(wrangler.quad_order)
    )
    ids = np.arange(q_ord**3, dtype=np.int32).reshape((q_ord,) * 3)
    perms = np.stack([
        np.flip(ids, axis=tuple(i for i in range(3) if m & (1 << i))).ravel()
        for m in range(8)
    ])
    fq = (
        int(layout.matrix_1d.shape[0])
        if layout.matrix_1d is not None else round(layout.matrix.shape[0] ** (1 / 3))
    )

    def up_i32(x: Any) -> Any:
        return _require_pyopencl()[1].to_device(q, np.ascontiguousarray(x, np.int32))

    for level, (lo, hi) in enumerate(pairwise(level_starts)):
        source = srcs[st_h[lo] : st_h[hi]]
        if not source.size:
            continue
        target = np.repeat(tgt_ids[lo:hi], np.diff(st_h[lo : hi + 1]))
        valid = layout.box_source_counts_nonchild[source] != 0
        source, target = source[valid], target[valid]
        if not source.size:
            continue
        expn = wrangler.tree_indep.local_expansion(wrangler.level_orders[level])
        ncoeff = len(expn)
        can_ref = (
            type(expn.kernel) is LaplaceKernel
            and isinstance(expn, VolumeTaylorLocalExpansionBase)
            and expn.use_rscale
        )
        bank, mat_ids, oct_ids, signs = (
            _laplace3d_symmetric_bank(
                wrangler, expn, level, centers, levels, source, target, fq
            )
            if can_ref
            else _physical_bank(wrangler, layout, level, centers, levels, source, target)
        )
        ls, le = int(offsets[level]), int(offsets[level + 1])
        n_lb, lstart = (le - ls) // ncoeff, wrangler.tree_level_start_box_nrs[level]
        srows = np.searchsorted(layout.source_boxes, source).astype(np.int32, copy=False)
        if use_host:
            dst = (target - lstart).astype(np.int32, copy=False)
            mi, oi = np.asarray(mat_ids, np.int32), np.asarray(oct_ids, np.int32)
            om = np.argsort(mi, kind="stable")
            ms, ds, os_, ss = mi[om], dst[om], oi[om], srows[om]
            bnds = np.r_[0, np.flatnonzero(ms[1:] != ms[:-1]) + 1, len(ms)]
            grps = tuple(
                _HostMatrixGroup(
                    np.ascontiguousarray(ds[a:b]), np.ascontiguousarray(os_[a:b]),
                    np.ascontiguousarray(ss[a:b]),
                    np.ascontiguousarray(bank[int(ms[a])].T, np.float64),
                )
                for a, b in pairwise(bnds)
            )
            plans.append(_HostLevelPlan(
                ls, le, n_lb, ncoeff, np.ascontiguousarray(signs, np.float64), grps
            ))
        else:
            _, cla = _require_pyopencl()
            rs = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
            plans.append(_LevelPlan(
                ls, le, n_lb, up_i32(target[rs] - lstart),
                up_i32(np.r_[rs, len(target)]), up_i32(mat_ids), up_i32(oct_ids),
                up_i32(srows), cla.to_device(q, np.ascontiguousarray(bank, np.float64)),
                cla.to_device(q, np.ascontiguousarray(signs, np.float64)),
            ))
    if use_host:
        return (
            np.ascontiguousarray(layout.gather, np.int32),
            np.ascontiguousarray(perms, np.int32), plans,
        )
    return up_i32(layout.gather), up_i32(perms), plans


def _cla_to_host_1d_f64(
    queue: cl.CommandQueue, ary: pyopencl.array.Array
) -> np.ndarray:
    if ary.flags.c_contiguous:
        return np.asarray(ary.get(queue), np.float64)
    cl_mod, cla = _require_pyopencl()
    n, stride = int(ary.shape[0]), int(ary.strides[0])
    if n == 0:
        return np.empty(0, np.float64)
    if stride > 0:
        raw = np.empty((n - 1) * stride + int(ary.dtype.itemsize), np.uint8)
        cl_mod.enqueue_copy(
            queue, raw, ary.base_data, src_offset=int(ary.offset), is_blocking=True
        )
        return np.ascontiguousarray(
            np.ndarray((n,), dtype=ary.dtype, buffer=raw, strides=(stride,)),
            np.float64,
        )
    return np.asarray(ary[cla.arange(queue, n, dtype=np.int32)].get(queue), np.float64)


def apply_geometry_groups(wrangler: Any, groups: Any, strengths: Any) -> Any:
    """Accumulate all List 4 geometry-group source pairs across target levels."""
    q, w = wrangler.queue, strengths.with_queue(wrangler.queue)
    if w.dtype.kind == "c":
        raise ValueError("a real Laplace geometry plan needs real strengths")
    if w.dtype != np.float64 and w.dtype.kind == "f":
        w = w.astype(np.float64, queue=q)
    gather, perms, plans = groups
    if isinstance(gather, np.ndarray):
        out_h = np.zeros(int(wrangler.local_expansions_level_starts()[-1]), np.float64)
        if not plans:
            return wrangler._actx.from_numpy(out_h)
        sbo = np.ascontiguousarray(
            _cla_to_host_1d_f64(q, w)[gather][:, perms].transpose(1, 0, 2)
        )
        for p in plans:
            ol = out_h[p.lev_start : p.lev_stop].reshape(p.n_lev_boxes, p.ncoeff)
            for g in p.groups:
                ym = sbo[g.octant_ids, g.source_rows] @ g.matrix_t
                ym *= p.signs[g.octant_ids]
                np.add.at(ol, g.dst_boxes, ym)
        return wrangler._actx.from_numpy(out_h)

    res = wrangler.local_expansion_zeros(wrangler._actx)
    tk, wg = resolve_transform_kind(q, "auto")
    chk = ("gather", "dst_box", "matrix_ids", "octant_ids", "source_rows", "perms")
    for p in plans:
        nc = p.matrices.shape[1]
        arrs = (
            res, w, gather, perms, p.dst_box, p.starts, p.matrix_ids,
            p.octant_ids, p.source_rows, p.matrices, p.signs,
        )
        split_k = tk == "gpu" and nc > wg
        evt = list4_geometry_schedule(
            tk, int(wg) if split_k else 1, split_k=split_k
        ).launch(
            q, wait_for=[e for a in arrs for e in a.events] or None,
            checking_once=chk, auto_events=False,
            out=res[p.lev_start : p.lev_stop].reshape(p.n_lev_boxes, nc),
            weights=w, gather=gather, dst_box=p.dst_box,
            matrix_ids=Rows(p.matrix_ids, offsets=p.starts),
            octant_ids=Rows(p.octant_ids, offsets=p.starts),
            source_rows=Rows(p.source_rows, offsets=p.starts),
            matrices=p.matrices, signs=p.signs, perms=perms,
        )
        if evt is not None:
            res.add_event(evt)
    return res


__all__ = [
    "LIST4_UPSAMPLING", "List4UpsampledSources", "List4UpsamplingMixin",
    "apply_geometry_groups", "build_geometry_groups",
    "build_list4_upsampled_sources", "clear_list4_canonical_cache",
    "default_list4_upsampling", "list4_geometry_apply",
    "list4_geometry_schedule", "list4_upsampled_q_order",
    "list4_upsampling_matrix", "normalize_list4_upsampling",
]
