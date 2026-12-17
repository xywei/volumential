# SPDX-License-Identifier: MIT
"""List 4 source upsampling and precomputed P2L geometry groups.

On a 2:1 balanced tree a List 4 source box is a leaf colleague of the target
box's parent: twice the size of the target box and only half its own size away.
Point quadrature at the box's ``q_order**dim`` nodes is much less accurate at
that distance than for Lists 2 and 3, so wranglers form the List 4 local
expansion from an upsampled tensor-product Gauss rule
(:func:`list4_upsampling_matrix`, :class:`List4UpsampledSources`,
:class:`List4UpsamplingMixin`).

For repeated solves on a fixed 3D Laplace tree, :func:`build_geometry_groups`
and :func:`apply_geometry_groups` precompute per-geometry P2L matrices and
evaluate them via the top-level ``loopty 0.8`` kernel
``list4_geometry_apply`` and its checked schedule
:func:`list4_geometry_schedule`.
"""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise, product
from numbers import Real
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from loopty import Arr, Distinct, Fin, Ragged, Rows, Schedule, kernel, reduce_sum
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import resolve_transform_kind, to_device
from volumential._runtime.tensor_ops import tensor_contract_nd
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.mesh.meshgen import _array_layout_cache_token

logger = logging.getLogger(__name__)


#: The upsampling factor wranglers use where it is on by default
#: (``ceil(1.5 * q_order)`` Gauss nodes per axis).
LIST4_UPSAMPLING = 1.5

# Largest distance, in the reference coordinates of a box ([-1, 1] per axis),
# between a source and the Gauss node it is matched to.
_NODE_MATCH_TOL = 1.0e-6


# {{{ Upsampling rules and host/device layout


def default_list4_upsampling(dim: int) -> float:
    """Return the default ``list4_upsampling`` factor for dimension *dim*.

    Returns :data:`LIST4_UPSAMPLING` in 1-D and 2-D, and ``1.0`` (point
    quadrature) in 3-D where upsampled P2L is significantly more expensive.
    """
    return float(LIST4_UPSAMPLING) if int(dim) < 3 else 1.0


def normalize_list4_upsampling(list4_upsampling, dim: int) -> float:
    """Validate a ``list4_upsampling`` argument and return it as a float.

    ``None`` stands for :func:`default_list4_upsampling` of *dim*; ``1`` turns
    upsampling off.
    """
    if list4_upsampling is None:
        return default_list4_upsampling(dim)
    if isinstance(list4_upsampling, bool) or not isinstance(
        list4_upsampling, Real
    ):
        raise TypeError(
            "list4_upsampling must be a real number >= 1 (1 turns it off), "
            f"not {list4_upsampling!r}"
        )
    factor = float(list4_upsampling)
    if not math.isfinite(factor) or factor < 1:
        raise ValueError(
            "list4_upsampling must be a finite number >= 1 (1 turns it off), "
            f"not {list4_upsampling!r}"
        )
    return factor


def list4_upsampled_q_order(q_order: int, list4_upsampling: float) -> int:
    """Return Gauss nodes per axis of the upsampled List 4 rule.

    Computes ``ceil(list4_upsampling * q_order)``; a result equal to *q_order*
    means no upsampling.
    """
    q_order = int(q_order)
    return max(q_order, math.ceil(float(list4_upsampling) * q_order - 1e-9))


def _gauss_legendre(order: int):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes, weights


def _lagrange_basis_values(nodes, points):
    """Evaluate 1D barycentric Lagrange basis polynomials of *nodes* at *points*."""
    return evaluate_lagrange_basis_1d_all(nodes, points).T


@lru_cache(maxsize=32)
def _list4_upsampling_1d(
    q_order: int, fine_q_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fine_nodes_1d, matrix_1d)`` of shapes ``(fine_q_order,)`` and ``(fine_q_order, q_order)``."""
    coarse_nodes, coarse_weights = _gauss_legendre(q_order)
    fine_nodes, fine_weights = _gauss_legendre(fine_q_order)
    basis = _lagrange_basis_values(coarse_nodes, fine_nodes)
    mat_1d = np.ascontiguousarray(
        fine_weights[:, None] * basis / coarse_weights[None, :],
        dtype=np.float64,
    )
    fine_nodes.setflags(write=False)
    mat_1d.setflags(write=False)
    return fine_nodes, mat_1d


@lru_cache(maxsize=32)
def _list4_upsampling_rule(q_order: int, fine_q_order: int, dim: int):
    fine_nodes, mat_1d = _list4_upsampling_1d(q_order, fine_q_order)
    fine_index = np.array(list(product(range(fine_q_order), repeat=dim)))
    matrix = mat_1d
    for _ in range(dim - 1):
        matrix = np.kron(matrix, mat_1d)
    ref_nodes = np.ascontiguousarray(fine_nodes[fine_index].T)
    matrix.setflags(write=False)
    ref_nodes.setflags(write=False)
    return ref_nodes, matrix


def list4_upsampling_matrix(q_order: int, fine_q_order: int, dim: int):
    """Return the cached reference-box upsampling rule ``(ref_nodes, matrix)``.

    *ref_nodes* has shape ``(dim, fine_q_order**dim)`` on :math:`[-1, 1]^d`.
    *matrix* has shape ``(fine_q_order**dim, q_order**dim)`` mapping coarse
    strengths in tensor order to finer-rule strengths.
    """
    return _list4_upsampling_rule(int(q_order), int(fine_q_order), int(dim))


@dataclass(frozen=True)
class List4UpsampledSources:
    """Upsampled sources of a traversal's List 4 source boxes on the host."""

    #: Unique List 4 source boxes holding sources.
    source_boxes: np.ndarray
    #: Tree-order source indices of each box's nodes in tensor order.
    gather: np.ndarray
    #: Reference-box upsampling matrix from :func:`list4_upsampling_matrix`.
    matrix: np.ndarray
    #: Finer-rule nodes, box after box, of shape ``(dim, nsources)``.
    sources: np.ndarray
    #: Per-box starting offset into :attr:`sources`.
    box_source_starts: np.ndarray
    #: Per-box finer-node counts (zero for non-List-4 boxes).
    box_source_counts_nonchild: np.ndarray
    #: 1D separable upsampling operator ``(fine_q_order, q_order)`` when known.
    matrix_1d: np.ndarray | None = None
    _u1_dev_cache: dict[Any, cla.Array] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _get_u1_dev(self, queue: cl.CommandQueue) -> cla.Array:
        """Return ``matrix_1d`` on *queue*'s device, cached once per OpenCL context."""
        ctx = queue.context
        cached = self._u1_dev_cache.get(ctx)
        if cached is not None:
            return cached
        assert self.matrix_1d is not None
        u1_dev = to_device(queue, np.ascontiguousarray(self.matrix_1d))
        self._u1_dev_cache[ctx] = u1_dev
        return u1_dev

    @property
    def nsources(self) -> int:
        """Number of upsampled sources."""
        return int(self.sources.shape[1])

    def _upsample_separable_host(self, coarse: np.ndarray) -> np.ndarray:
        """Apply the tensor-product upsampling operator via 1D BLAS contractions."""
        nbox = self.gather.shape[0]
        if nbox == 0:
            dtype = np.result_type(coarse.dtype, self.matrix.dtype)
            return np.empty(0, dtype=dtype)
        dim = self.sources.shape[0]
        if self.matrix_1d is None or dim not in (1, 2, 3):
            dtype = np.result_type(coarse.dtype, self.matrix.dtype)
            mat = self.matrix.astype(dtype, copy=False)
            return np.ascontiguousarray((coarse @ mat.T).reshape(-1))
        f_q, c_q = self.matrix_1d.shape
        dtype = np.result_type(coarse.dtype, self.matrix_1d.dtype)
        u1 = np.ascontiguousarray(self.matrix_1d, dtype=dtype)
        u1_t = np.ascontiguousarray(u1.T)
        arr = np.ascontiguousarray(coarse, dtype=dtype)
        if dim == 1:
            return np.ascontiguousarray((arr @ u1_t).reshape(-1))
        if dim == 2:
            t1 = (arr.reshape(nbox * c_q, c_q) @ u1_t).reshape(nbox, c_q, f_q)
            return np.ascontiguousarray(np.matmul(u1, t1).reshape(-1))
        t1 = (arr.reshape(nbox * c_q * c_q, c_q) @ u1_t).reshape(
            nbox, c_q, c_q, f_q
        )
        t2 = np.matmul(u1, t1.reshape(nbox * c_q, c_q, f_q)).reshape(
            nbox, c_q, f_q, f_q
        )
        out = np.matmul(u1, t2.reshape(nbox, c_q, f_q * f_q))
        return np.ascontiguousarray(out.reshape(-1))

    def upsample(self, strengths: np.ndarray) -> np.ndarray:
        """Return upsampled strengths in the order of :attr:`sources`."""
        return self.upsample_gathered(np.asarray(strengths)[self.gather])

    def upsample_device(self, actx, strengths, gather, matrix):
        """Interpolate tree-order strengths on device using 1D sum-factorized contractions."""
        queue = actx.queue
        coarse = strengths.with_queue(queue)[gather.reshape(-1)]
        nbox = self.gather.shape[0]
        dim = self.sources.shape[0]
        if nbox == 0:
            out_dtype = np.result_type(strengths.dtype, self.matrix.dtype)
            return cla.empty(queue, (0,), dtype=out_dtype)
        if self.matrix_1d is not None and dim in (1, 2, 3):
            c_q = int(self.matrix_1d.shape[1])
            u1_dev = self._get_u1_dev(queue)
            out, _ = tensor_contract_nd(
                queue,
                coarse.reshape((nbox, *([c_q] * dim))),
                [u1_dev] * dim,
            )
            return out.reshape(-1)
        out, _ = tensor_contract_nd(
            queue,
            coarse.reshape(self.gather.shape),
            [matrix],
        )
        return out.reshape(-1)

    def upsample_gathered(self, coarse: np.ndarray) -> np.ndarray:
        """Return upsampled strengths from strengths already gathered in :attr:`gather` order."""
        coarse = np.asarray(coarse).reshape(self.gather.shape)
        return self._upsample_separable_host(coarse)


def build_list4_upsampled_sources(
    *,
    lists,
    sources,
    box_centers,
    box_levels,
    root_extent,
    box_source_starts,
    box_source_counts_nonchild,
    q_order,
    fine_q_order,
    gather_coordinates=None,
):
    """Place the upsampled nodes of the List 4 source boxes in *lists*.

    Returns ``(upsampled, None)`` or ``(None, reason)`` if the tree layout
    does not permit upsampling.
    """
    lists = np.asarray(lists)
    box_centers = np.asarray(box_centers)
    box_levels = np.asarray(box_levels)
    starts = np.asarray(box_source_starts)
    counts = np.asarray(box_source_counts_nonchild)

    dim = len(sources)
    coord_dtype = sources[0].dtype
    q_order = int(q_order)
    fine_q_order = int(fine_q_order)
    n_q_points = q_order**dim
    ref_nodes, matrix = list4_upsampling_matrix(q_order, fine_q_order, dim)
    _, mat_1d = _list4_upsampling_1d(q_order, fine_q_order)
    n_fine = int(ref_nodes.shape[1])

    source_boxes = np.unique(lists.astype(np.int64))
    source_boxes = source_boxes[counts[source_boxes] > 0]

    nboxes = len(counts)
    new_starts = np.zeros(nboxes, dtype=starts.dtype)
    new_counts = np.zeros(nboxes, dtype=counts.dtype)
    nbox = len(source_boxes)

    if nbox == 0:
        return (
            List4UpsampledSources(
                source_boxes=source_boxes,
                gather=np.zeros((0, n_q_points), dtype=np.int64),
                matrix=matrix,
                sources=np.zeros((dim, 0), dtype=coord_dtype),
                box_source_starts=new_starts,
                box_source_counts_nonchild=new_counts,
                matrix_1d=mat_1d,
            ),
            None,
        )

    bad_counts = np.unique(
        counts[source_boxes][counts[source_boxes] != n_q_points]
    )
    if len(bad_counts):
        return (
            None,
            f"List 4 source boxes hold {bad_counts.tolist()} sources where "
            f"q_order**dim = {n_q_points} is needed",
        )

    gather = starts[source_boxes].astype(np.int64)[:, None] + np.arange(
        n_q_points
    )
    centers = box_centers[:, source_boxes]
    half_sizes = 0.5 * float(root_extent) / 2.0 ** box_levels[source_boxes]

    if gather_coordinates is None:
        coordinates = np.stack([axis[gather] for axis in sources])
    else:
        coordinates = gather_coordinates(sources, gather)
    ref = (coordinates - centers[:, :, None]) / half_sizes[None, :, None]
    gauss_nodes, _ = _gauss_legendre(q_order)
    nearest = np.searchsorted(0.5 * (gauss_nodes[1:] + gauss_nodes[:-1]), ref)
    mismatch = float(np.max(np.abs(ref - gauss_nodes[nearest])))
    if mismatch > _NODE_MATCH_TOL:
        return (
            None,
            "the sources of a List 4 source box are not at the box's "
            f"{q_order}-point Gauss nodes (off by {mismatch:.1e} in reference "
            "coordinates)",
        )

    tensor_index = np.zeros(nearest.shape[1:], dtype=np.int64)
    for axis in range(dim):
        tensor_index = tensor_index * q_order + nearest[axis]
    if not np.all(np.sort(tensor_index, axis=1) == np.arange(n_q_points)):
        return None, "a List 4 source box has two sources at the same node"

    order = np.argsort(tensor_index, axis=1)
    gather = np.take_along_axis(gather, order, axis=1)

    fine_sources = (
        centers[:, :, None] + half_sizes[None, :, None] * ref_nodes[:, None, :]
    ).reshape(dim, -1)

    new_starts[source_boxes] = np.arange(nbox) * n_fine
    new_counts[source_boxes] = n_fine

    return (
        List4UpsampledSources(
            source_boxes=source_boxes,
            gather=gather,
            matrix=matrix,
            sources=np.ascontiguousarray(fine_sources.astype(coord_dtype)),
            box_source_starts=new_starts,
            box_source_counts_nonchild=new_counts,
            matrix_1d=mat_1d,
        ),
        None,
    )


def _lists_cache_key(lists):
    """Return a cache key identifying the List 4 index array *lists*."""
    if isinstance(lists, np.ndarray):
        return (
            "host",
            lists.shape,
            lists.dtype.str,
            hashlib.sha1(np.ascontiguousarray(lists).tobytes()).hexdigest(),
        )
    return (_array_layout_cache_token(lists), int(lists.size))


class List4UpsamplingMixin:
    """Wrangler state for upsampled List 4 P2L evaluation."""

    def _init_list4_upsampling(self, list4_upsampling, dim: int) -> None:
        self.list4_upsampling = normalize_list4_upsampling(
            list4_upsampling, dim
        )
        self._list4_upsampling_cache = None
        self._list4_upsampling_logged = False

    @property
    def list4_upsampled_q_order(self) -> int:
        """Gauss nodes per axis of the rule List 4 sources are upsampled to."""
        return list4_upsampled_q_order(self.quad_order, self.list4_upsampling)

    def _list4_upsampling_unsupported_reason(self):
        """Return why this wrangler's far field cannot be upsampled, or ``None``."""
        if getattr(self, "source_extra_kwargs", None):
            return (
                "the source kernels take per-source arguments "
                f"({', '.join(sorted(self.source_extra_kwargs))})"
            )
        return None

    def _get_list4_upsampled_sources(
        self, lists, to_host, gather_coordinates=None
    ):
        """Return :class:`List4UpsampledSources` for *lists*, or ``None``."""
        fine_q_order = self.list4_upsampled_q_order
        if fine_q_order <= self.quad_order or int(lists.size) == 0:
            return None

        reason = self._list4_upsampling_unsupported_reason()
        log = logger.info
        upsampled = None
        if reason is None:
            log = logger.warning
            key = (_lists_cache_key(lists), fine_q_order)
            cache = self._list4_upsampling_cache
            if cache is not None and cache[0] == key:
                _, upsampled, reason = cache
            else:
                tree = self.tree
                upsampled, reason = build_list4_upsampled_sources(
                    lists=to_host(lists),
                    sources=(
                        tree.sources
                        if gather_coordinates is not None
                        else np.stack([to_host(axis) for axis in tree.sources])
                    ),
                    gather_coordinates=gather_coordinates,
                    box_centers=to_host(tree.box_centers),
                    box_levels=to_host(tree.box_levels),
                    root_extent=tree.root_extent,
                    box_source_starts=to_host(tree.box_source_starts),
                    box_source_counts_nonchild=to_host(
                        tree.box_source_counts_nonchild
                    ),
                    q_order=self.quad_order,
                    fine_q_order=fine_q_order,
                )
                self._list4_upsampling_cache = (key, upsampled, reason)

        if upsampled is not None and len(upsampled.source_boxes) == 0:
            return None
        if upsampled is None and not self._list4_upsampling_logged:
            self._list4_upsampling_logged = True
            log(
                "List 4 sources fall back to point quadrature "
                "(list4_upsampling=%g): %s",
                self.list4_upsampling,
                reason,
            )
        return upsampled


# }}}


# {{{ Precomputed List 4 geometry-group Loopty 0.8 kernel and runtime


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
                    gather[
                        source_rows[row, pair], perms[octant_ids[row, pair], c]
                    ]
                ]
                for pair in matrix_ids.dom[row]
                for c in gather.dom[0]
            )


@lru_cache(maxsize=64)
def list4_geometry_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    split_k: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for ``list4_geometry_apply``."""
    k = list4_geometry_apply
    sched = Schedule(k, target="opencl").on_groups(k.row)
    if transform_kind == "gpu":
        if split_k:
            if wg_size < 1:
                raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
            sched = sched.split(k.k, int(wg_size)).on_items(k.k.inner)
        else:
            sched = sched.on_items(k.k)
    elif transform_kind != "cpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    return sched


@dataclass(frozen=True)
class _LevelPlan:
    """CSR source pairs and their translation matrices for one target level."""

    lev_start: int
    lev_stop: int
    n_lev_boxes: int
    dst_box: cla.Array
    starts: cla.Array
    matrix_ids: cla.Array
    octant_ids: cla.Array
    source_rows: cla.Array
    matrices: cla.Array
    signs: cla.Array


def _get_list4_compiled(
    wrangler,
    ctx: cl.Context,
    transform_kind: str,
    wg_size: int,
    *,
    split_k: bool,
):
    """Return a context-cached compiled Loopty call for :func:`apply_geometry_groups`."""
    eff_wg = int(wg_size) if (transform_kind == "gpu" and split_k) else 1
    key = (transform_kind, eff_wg, bool(split_k))

    local_cache = getattr(wrangler, "_list4_loopty_compiled", None)
    if local_cache is None:
        local_cache = {}
        wrangler._list4_loopty_compiled = local_cache
    cached = local_cache.get(key)
    if cached is not None and cached.context == ctx:
        return cached

    sched = list4_geometry_schedule(transform_kind, eff_wg, split_k=split_k)
    compiled = sched.compiled(ctx).checking_once(
        "gather", "dst_box", "matrix_ids", "octant_ids", "source_rows", "perms"
    )
    local_cache[key] = compiled
    return compiled


def _unit_columns(wrangler, level, nodes, center, *, rscale=None):
    """Evaluate sumpy P2L on one unit source per synthetic target."""
    queue = wrangler.queue

    def upload(x):
        return cla.to_device(queue, np.ascontiguousarray(x))

    n = nodes.shape[1]
    order = wrangler.level_orders[level]
    ncoeff = len(wrangler.tree_indep.local_expansion(order))
    ids = upload(np.arange(n, dtype=np.int32))
    cols = wrangler.tree_indep.p2l(order)(
        wrangler._actx,
        target_boxes=ids,
        source_box_starts=upload(np.arange(n + 1, dtype=np.int32)),
        source_box_lists=ids,
        box_source_starts=ids,
        box_source_counts_nonchild=upload(np.ones(n, dtype=np.int32)),
        centers=upload(center),
        sources=obj_array_1d([upload(x) for x in nodes]),
        strengths=obj_array_1d([upload(np.ones(n))]),
        tgt_expansions=cla.empty(queue, (n, ncoeff), np.float64),
        tgt_base_ibox=0,
        rscale=wrangler.level_to_rscale(level) if rscale is None else rscale,
    )
    return cols.get(queue)


def _compose_columns(columns, count, nfine, ncoeff, weights):
    """Compose synthetic unit-source P2L columns with the upsampling matrix."""
    return columns.reshape(count, nfine, ncoeff).transpose(0, 2, 1) @ weights


def _physical_bank(wrangler, layout, level, centers, levels, source, target):
    """Build per-geometry P2L matrices directly in physical coordinates."""
    keys = np.column_stack(
        (levels[source], (centers[:, target] - centers[:, source]).T)
    )
    _, first, matrix_ids = np.unique(
        keys, axis=0, return_index=True, return_inverse=True
    )
    nfine, ncoarse = layout.matrix.shape
    starts_fine = layout.box_source_starts[source[first]]
    order = wrangler.level_orders[level]
    ncoeff = len(wrangler.tree_indep.local_expansion(order))
    bank = np.empty((len(first), ncoeff, ncoarse), dtype=np.float64)
    batch = max(1, (8 * 1024**2) // (8 * ncoeff * nfine))
    for begin in range(0, len(first), batch):
        end = min(begin + batch, len(first))
        fine = starts_fine[begin:end, None] + np.arange(nfine)
        nodes = layout.sources[:, fine.ravel()]
        tgt = np.repeat(centers[:, target[first[begin:end]]], nfine, axis=1)
        coeffs = _unit_columns(wrangler, level, nodes, tgt)
        bank[begin:end] = _compose_columns(
            coeffs, end - begin, nfine, ncoeff, layout.matrix
        )
    octant_ids = np.zeros(len(matrix_ids), dtype=np.int32)
    signs = np.ones((8, ncoeff), dtype=np.float64)
    return bank, matrix_ids, octant_ids, signs


def _octant_reflection_signs(expansion) -> np.ndarray:
    """Return ``(8, ncoeff)`` reflection parity signs ``±1.0`` for Taylor modes."""
    degree_masks = (
        np.asarray(expansion.get_coefficient_identifiers(), dtype=np.int32) % 2
    ) @ np.array([1, 2, 4], dtype=np.int32)
    active = np.arange(8, dtype=np.int32)[:, None] & degree_masks[None, :]
    odd_parity = ((active & 1) + ((active >> 1) & 1) + ((active >> 2) & 1)) & 1
    return np.where(odd_parity, -1.0, 1.0).astype(np.float64)


def build_geometry_groups(
    wrangler, layout, targets, starts, lists, *, level_starts
):
    """Compose unit-source P2L columns with interpolation once per geometry.

    For 3D Laplace ``VolumeTaylorLocalExpansionBase`` with ``use_rscale=True``,
    exploits octant reflection symmetry and kernel homogeneity to evaluate at
    most 19 canonical positive-octant unit-box P2L maps across all tree levels.
    """
    from sumpy.expansion.local import VolumeTaylorLocalExpansionBase
    from sumpy.kernel import LaplaceKernel

    if wrangler.tree.dimensions != 3:
        raise ValueError("build_geometry_groups requires a 3D tree")

    q = wrangler.queue
    centers = wrangler.tree.box_centers.get(q)
    levels = wrangler.tree.box_levels.get(q)
    target_ids = targets.get(q)
    starts_host = starts.get(q)
    sources = lists.get(q)
    offsets = wrangler.local_expansions_level_starts()
    plans = []

    canonical = {}
    q_order = int(wrangler.quad_order)
    ids = np.arange(q_order**3, dtype=np.int32).reshape((q_order,) * 3)
    permutations = np.stack(
        [
            np.flip(
                ids, axis=tuple(i for i in range(3) if mask & (1 << i))
            ).ravel()
            for mask in range(8)
        ]
    )
    fine_order = (
        int(layout.matrix_1d.shape[0])
        if layout.matrix_1d is not None
        else round(layout.matrix.shape[0] ** (1 / 3))
    )
    fine_reference, _ = list4_upsampling_matrix(q_order, fine_order, 3)
    fine_reference = fine_reference * 0.5

    def upload_i32(x):
        return cla.to_device(q, np.ascontiguousarray(x, dtype=np.int32))

    for level, (lo, hi) in enumerate(pairwise(level_starts)):
        source = sources[starts_host[lo] : starts_host[hi]]
        if not source.size:
            continue
        target = np.repeat(target_ids[lo:hi], np.diff(starts_host[lo : hi + 1]))
        valid = layout.box_source_counts_nonchild[source] != 0
        source, target = source[valid], target[valid]
        if not source.size:
            continue

        order = wrangler.level_orders[level]
        expansion = wrangler.tree_indep.local_expansion(order)
        ncoeff = len(expansion)
        can_reflect = (
            wrangler.tree.dimensions == 3
            and type(expansion.kernel) is LaplaceKernel
            and isinstance(expansion, VolumeTaylorLocalExpansionBase)
            and expansion.use_rscale
        )
        if not can_reflect:
            bank, matrix_ids, octant_ids, signs = _physical_bank(
                wrangler, layout, level, centers, levels, source, target
            )
        else:
            nfine, _ = layout.matrix.shape
            widths = float(wrangler.tree.root_extent) * (
                0.5 ** levels[source].astype(np.int64)
            )
            delta = (centers[:, target] - centers[:, source]).T / widths[:, None]
            octant_ids = (delta < 0) @ np.array([1, 2, 4], dtype=np.int32)
            abs_delta = np.abs(delta)
            # On a 2:1 balanced 3D stencil there are at most 19 positive-octant
            # geometries whose quarter-width displacements use odd digits 1, 3, 5.
            quarter = np.rint(4.0 * abs_delta).astype(np.int64)
            if (
                np.all(widths == widths[0])
                and np.all(quarter >= 1)
                and np.all(quarter <= 5)
                and np.all(quarter % 2 == 1)
                and np.allclose(
                    quarter,
                    4.0 * abs_delta,
                    atol=32 * np.finfo(float).eps,
                    rtol=0.0,
                )
            ):
                codes = (quarter // 2) @ np.array([9, 3, 1], dtype=np.int64)
                present, matrix_ids = np.unique(codes, return_inverse=True)
                canon_xyz = (
                    2 * np.array(np.unravel_index(present, (3, 3, 3))).T + 1
                ) / 4.0
                canon_widths = np.full(len(present), widths[0])
            else:
                keys, first, matrix_ids = np.unique(
                    np.column_stack((levels[source], abs_delta)),
                    axis=0,
                    return_index=True,
                    return_inverse=True,
                )
                canon_xyz, canon_widths = keys[:, 1:], widths[first]

            signs = _octant_reflection_signs(expansion)
            level_rscale = float(wrangler.level_to_rscale(level))
            canonical_keys = [
                (order, level_rscale / float(h), float(x), float(y), float(z))
                for h, (x, y, z) in zip(canon_widths, canon_xyz, strict=True)
            ]
            for rscale in {key[1] for key in canonical_keys}:
                missing = [
                    key
                    for key in canonical_keys
                    if key[1] == rscale and key not in canonical
                ]
                batch = max(1, (8 * 1024**2) // (8 * ncoeff * nfine))
                for begin in range(0, len(missing), batch):
                    chunk = missing[begin : begin + batch]
                    nodes = np.tile(fine_reference, (1, len(chunk)))
                    target_points = np.repeat(
                        np.array([key[2:] for key in chunk]).T, nfine, axis=1
                    )
                    raw = _unit_columns(
                        wrangler, level, nodes, target_points, rscale=rscale
                    )
                    mats = _compose_columns(
                        raw, len(chunk), nfine, ncoeff, layout.matrix
                    )
                    canonical.update(zip(chunk, mats, strict=True))
            bank = np.stack(
                [
                    canonical[key] / float(h)
                    for key, h in zip(canonical_keys, canon_widths, strict=True)
                ]
            )

        row_starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
        starts_level = np.r_[row_starts, len(target)]
        lev_start = int(offsets[level])
        lev_stop = int(offsets[level + 1])
        n_lev_boxes = (lev_stop - lev_start) // ncoeff
        dst_box = target[row_starts] - wrangler.tree_level_start_box_nrs[level]

        plans.append(
            _LevelPlan(
                lev_start=lev_start,
                lev_stop=lev_stop,
                n_lev_boxes=n_lev_boxes,
                dst_box=upload_i32(dst_box),
                starts=upload_i32(starts_level),
                matrix_ids=upload_i32(matrix_ids),
                octant_ids=upload_i32(octant_ids),
                source_rows=upload_i32(
                    np.searchsorted(layout.source_boxes, source)
                ),
                matrices=cla.to_device(
                    q, np.ascontiguousarray(bank, dtype=np.float64)
                ),
                signs=cla.to_device(
                    q, np.ascontiguousarray(signs, dtype=np.float64)
                ),
            )
        )
    return upload_i32(layout.gather), upload_i32(permutations), plans


def apply_geometry_groups(wrangler, groups, strengths):
    """Accumulate all List 4 geometry-group source pairs with one launch per level."""
    queue = wrangler.queue
    result = wrangler.local_expansion_zeros(wrangler._actx)
    weights = strengths.with_queue(queue)
    if weights.dtype.kind == "c":
        raise ValueError("a real Laplace geometry plan needs real strengths")
    if weights.dtype != np.float64 and weights.dtype.kind == "f":
        weights = weights.astype(np.float64, queue=queue)

    gather, permutations, plans = groups
    transform_kind, wg_size = resolve_transform_kind(queue, "auto")

    for plan in plans:
        _, ncoeff, _ = plan.matrices.shape
        out_level = result[plan.lev_start : plan.lev_stop].reshape(
            plan.n_lev_boxes, ncoeff
        )
        arrays = (
            result,
            weights,
            gather,
            permutations,
            plan.dst_box,
            plan.starts,
            plan.matrix_ids,
            plan.octant_ids,
            plan.source_rows,
            plan.matrices,
            plan.signs,
        )
        wait_for = [e for a in arrays for e in a.events]

        split_k = transform_kind == "gpu" and ncoeff > wg_size
        compiled = _get_list4_compiled(
            wrangler, queue.context, transform_kind, wg_size, split_k=split_k
        )
        compiled(
            queue=queue,
            wait_for=wait_for or None,
            out=out_level,
            weights=weights,
            gather=gather,
            dst_box=plan.dst_box,
            matrix_ids=Rows(plan.matrix_ids, offsets=plan.starts),
            octant_ids=Rows(plan.octant_ids, offsets=plan.starts),
            source_rows=Rows(plan.source_rows, offsets=plan.starts),
            matrices=plan.matrices,
            signs=plan.signs,
            perms=permutations,
        )
        if compiled.last_event is not None:
            result.add_event(compiled.last_event)
    return result


# }}}


__all__ = [
    "LIST4_UPSAMPLING",
    "List4UpsampledSources",
    "List4UpsamplingMixin",
    "apply_geometry_groups",
    "build_geometry_groups",
    "build_list4_upsampled_sources",
    "default_list4_upsampling",
    "list4_geometry_apply",
    "list4_geometry_schedule",
    "list4_upsampled_q_order",
    "list4_upsampling_matrix",
    "normalize_list4_upsampling",
]
