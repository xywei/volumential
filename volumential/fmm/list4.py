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
import weakref
import math
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import pairwise, product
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

logger = logging.getLogger(__name__)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL List 4 paths."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


#: The upsampling factor wranglers use where it is on by default
#: (``ceil(1.5 * q_order)`` Gauss nodes per axis).
LIST4_UPSAMPLING = 1.5

# Largest distance, in the reference coordinates of a box ([-1, 1] per axis),
# between a source and the Gauss node it is matched to.
_NODE_MATCH_TOL = 1.0e-6


# {{{ Upsampling rules and host/device layout


def default_list4_upsampling(dim: int) -> float:
    """Return the default ``list4_upsampling`` factor for dimension *dim*.

    Returns :data:`LIST4_UPSAMPLING` (``1.5``) in all dimensions. In 3-D,
    binary64 scalar Laplace wranglers automatically pair this with the
    :math:`B_3`-canonical precomputed geometry-group P2L path so first-call
    and warm-solve overhead stays negligible.
    """
    _ = int(dim)
    return float(LIST4_UPSAMPLING)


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
    _u1_dev_cache: dict[Any, pyopencl.array.Array] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _get_u1_dev(self, queue: cl.CommandQueue) -> pyopencl.array.Array:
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
            _, cla = _require_pyopencl()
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
    compute_fine_sources: bool = True,
):
    """Place the upsampled nodes of the List 4 source boxes in *lists*.

    Returns ``(upsampled, None)`` or ``(None, reason)`` if the tree layout
    does not permit upsampling. When *compute_fine_sources* is ``False``,
    skips materializing the physical upsampled node coordinates (used by
    precomputed geometry-group P2L paths that operate directly on coarse
    strengths).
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

    if compute_fine_sources:
        fine_sources = np.ascontiguousarray(
            (
                centers[:, :, None]
                + half_sizes[None, :, None] * ref_nodes[:, None, :]
            )
            .reshape(dim, -1)
            .astype(coord_dtype)
        )
    else:
        fine_sources = np.zeros((dim, 0), dtype=coord_dtype)

    new_starts[source_boxes] = np.arange(nbox) * n_fine
    new_counts[source_boxes] = n_fine

    return (
        List4UpsampledSources(
            source_boxes=source_boxes,
            gather=gather,
            matrix=matrix,
            sources=fine_sources,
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
        self,
        lists,
        to_host,
        gather_coordinates=None,
        *,
        compute_fine_sources: bool = True,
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
            if (
                cache is not None
                and cache[0] == key
                and (cache[3] is None or cache[3]() is not None)
                and (
                    not compute_fine_sources
                    or cache[1] is None
                    or cache[1].sources.shape[1] > 0
                    or len(cache[1].source_boxes) == 0
                )
            ):
                _, upsampled, reason, _ = cache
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
                    compute_fine_sources=compute_fine_sources,
                )
                if isinstance(lists, np.ndarray):
                    self._list4_upsampling_cache = (key, upsampled, reason, None)
                else:
                    try:
                        lists_ref = weakref.ref(lists)
                    except TypeError:
                        self._list4_upsampling_cache = None
                    else:
                        self._list4_upsampling_cache = (
                            key,
                            upsampled,
                            reason,
                            lists_ref,
                        )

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
    dst_box: pyopencl.array.Array
    starts: pyopencl.array.Array
    matrix_ids: pyopencl.array.Array
    octant_ids: pyopencl.array.Array
    source_rows: pyopencl.array.Array
    matrices: pyopencl.array.Array
    signs: pyopencl.array.Array


@dataclass(frozen=True)
class _HostMatrixGroup:
    """Pairs sharing one canonical matrix on a single target level."""

    dst_boxes: np.ndarray
    octant_ids: np.ndarray
    source_rows: np.ndarray
    matrix_t: np.ndarray


@dataclass(frozen=True)
class _HostLevelPlan:
    """Host grouped-GEMM plan for CPU OpenCL devices (zero launch overhead)."""

    lev_start: int
    lev_stop: int
    n_lev_boxes: int
    ncoeff: int
    signs: np.ndarray
    groups: tuple[_HostMatrixGroup, ...]


def _unit_columns(wrangler, level, nodes, center, *, rscale=None):
    """Evaluate sumpy P2L on one unit source per synthetic target."""
    _, cla = _require_pyopencl()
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
    has_fine_sources = layout.sources.shape[1] > 0
    if not has_fine_sources:
        q_order = int(wrangler.quad_order)
        fine_order = (
            int(layout.matrix_1d.shape[0])
            if layout.matrix_1d is not None
            else round(nfine ** (1 / 3))
        )
        ref_nodes, _ = list4_upsampling_matrix(q_order, fine_order, 3)
        root_extent = float(wrangler.tree.root_extent)
    batch = max(1, (8 * 1024**2) // (8 * ncoeff * nfine))
    for begin in range(0, len(first), batch):
        end = min(begin + batch, len(first))
        if has_fine_sources:
            fine = starts_fine[begin:end, None] + np.arange(nfine)
            nodes = layout.sources[:, fine.ravel()]
        else:
            src_boxes = source[first[begin:end]]
            half_sizes = 0.5 * root_extent / (2.0 ** levels[src_boxes])
            nodes = (
                centers[:, src_boxes, None]
                + half_sizes[None, :, None] * ref_nodes[:, None, :]
            ).reshape(3, -1)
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


# The 6 B_3-canonical sorted positive-octant quarter-width displacements
# (x <= y <= z) in {1, 3, 5}^3 \ {1, 3}^3, and the mapping from all 19
# positive-octant base-3 codes (0..26) to (canon_idx, sort_perm).
_B3_CANONICAL_QUARTER = (
    (1, 1, 5),
    (1, 3, 5),
    (1, 5, 5),
    (3, 3, 5),
    (3, 5, 5),
    (5, 5, 5),
)
_B3_CANONICAL_INDEX = {triple: idx for idx, triple in enumerate(_B3_CANONICAL_QUARTER)}


def _build_pos_octant_b3_map() -> tuple[
    tuple[int, ...], dict[int, int], tuple[tuple[int, tuple[int, int, int]], ...]
]:
    """Return ``(codes_19, code_to_slot, slot_to_canon_and_perm)``."""
    codes: list[int] = []
    code_to_slot: dict[int, int] = {}
    slot_info: list[tuple[int, tuple[int, int, int]]] = []
    for code in range(27):
        q0, rem = divmod(code, 9)
        q1, q2 = divmod(rem, 3)
        triple = (2 * q0 + 1, 2 * q1 + 1, 2 * q2 + 1)
        if max(triple) < 5:
            continue
        perm = tuple(sorted((0, 1, 2), key=lambda ax: triple[ax]))
        sorted_triple = (triple[perm[0]], triple[perm[1]], triple[perm[2]])
        code_to_slot[code] = len(codes)
        codes.append(code)
        slot_info.append((_B3_CANONICAL_INDEX[sorted_triple], perm))
    return tuple(codes), code_to_slot, tuple(slot_info)


_POS_OCTANT_CODES, _POS_OCTANT_CODE_TO_SLOT, _POS_OCTANT_B3_INFO = (
    _build_pos_octant_b3_map()
)


def _laplace3d_taylor_recurrence(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, order: int
) -> list[list[np.ndarray]]:
    """Compute exact normalized 3D Laplace Taylor derivatives up to *order*.

    Returns ``layers[n][i]`` of shape ``(n - i + 1, N)`` holding
    :math:`T_{i, j, n-i-j}(\\mathbf{d}) = \\frac{1}{i! j! k!}
    \\partial_x^i \\partial_y^j \\partial_z^k (1 / \\|\\mathbf{d}\\|)` for
    ``j = 0 .. n - i``.
    """
    n_pts = int(dx.shape[0])
    inv_r2 = 1.0 / (dx * dx + dy * dy + dz * dz)
    inv_r = np.sqrt(inv_r2)
    dx2 = dx * inv_r2
    dy2 = dy * inv_r2
    dz2 = dz * inv_r2

    prev2: list[np.ndarray] | None = None
    prev1: list[np.ndarray] = [inv_r.reshape(1, n_pts)]
    layers: list[list[np.ndarray]] = [prev1]
    for n in range(1, order + 1):
        c1 = -(2 * n - 1) / float(n)
        c2_r2 = (-(n - 1) / float(n)) * inv_r2 if n >= 2 else None
        cur: list[np.ndarray] = []
        for i in range(n + 1):
            m = n - i + 1
            row = np.zeros((m, n_pts), dtype=np.float64)
            if i >= 1:
                row += prev1[i - 1] * dx2
            if i <= n - 1:
                p1i = prev1[i]
                row[1:] += p1i * dy2
                row[:-1] += p1i * dz2
            row *= c1
            if c2_r2 is not None and prev2 is not None:
                if i >= 2:
                    row += prev2[i - 2] * c2_r2
                if i <= n - 2:
                    p2i = prev2[i] * c2_r2
                    row[2:] += p2i
                    row[:-2] += p2i
            cur.append(row)
        layers.append(cur)
        prev2, prev1 = prev1, cur
    return layers


def _contract_3d_separable(
    arr: np.ndarray, mat_1d: np.ndarray, q_order: int, fine_order: int
) -> np.ndarray:
    """Contract ``(M, n_geom, fine_order, fine_order, fine_order)`` with *mat_1d*.

    Applies three cache-blocked 2D BLAS contractions along the fine tensor
    axes to produce ``(M, n_geom, q_order, q_order, q_order)``.
    """
    n_modes, n_geom = int(arr.shape[0]), int(arr.shape[1])
    out = np.empty((n_modes, n_geom, q_order, q_order, q_order), dtype=np.float64)
    blk = 32
    for b0 in range(0, n_modes, blk):
        b1 = min(b0 + blk, n_modes)
        nb = (b1 - b0) * n_geom
        x1 = (
            arr[b0:b1].reshape(nb * fine_order * fine_order, fine_order) @ mat_1d
        ).reshape(nb, fine_order, fine_order, q_order)
        x2 = (
            x1.transpose(0, 1, 3, 2).reshape(nb * fine_order * q_order, fine_order)
            @ mat_1d
        ).reshape(nb, fine_order, q_order, q_order)
        x3 = (
            x2.transpose(0, 2, 3, 1).reshape(nb * q_order * q_order, fine_order)
            @ mat_1d
        ).reshape(b1 - b0, n_geom, q_order, q_order, q_order)
        out[b0:b1] = x3.transpose(0, 1, 4, 3, 2)
    return out


def _eval_laplace3d_unit_maps_arbitrary(
    canon_xyz: np.ndarray,
    cids: tuple[tuple[int, int, int], ...],
    q_order: int,
    fine_order: int,
    order: int,
) -> np.ndarray:
    """Evaluate dimensionless unit-box P2L maps at arbitrary positive displacements."""
    n_geom = int(canon_xyz.shape[0])
    fine_nodes_1d, mat_1d = _list4_upsampling_1d(q_order, fine_order)
    f_ref = 0.5 * fine_nodes_1d
    gx, gy, gz = np.meshgrid(f_ref, f_ref, f_ref, indexing="ij")
    dx = (canon_xyz[:, 0:1] - gx.ravel()[None, :]).ravel()
    dy = (canon_xyz[:, 1:2] - gy.ravel()[None, :]).ravel()
    dz = (canon_xyz[:, 2:3] - gz.ravel()[None, :]).ravel()

    layers = _laplace3d_taylor_recurrence(dx, dy, dz, order)
    facts = [float(math.factorial(k)) for k in range(order + 1)]
    ncoeff = len(cids)
    n_fine = fine_order**3
    raw = np.empty((ncoeff, n_geom * n_fine), dtype=np.float64)
    for m, (i, j, k) in enumerate(cids):
        raw[m] = layers[i + j + k][i][j] * (facts[i] * facts[j] * facts[k])
    contracted = _contract_3d_separable(
        raw.reshape(ncoeff, n_geom, fine_order, fine_order, fine_order),
        mat_1d,
        q_order,
        fine_order,
    )
    return np.ascontiguousarray(
        contracted.transpose(1, 0, 2, 3, 4).reshape(n_geom, ncoeff, q_order**3)
    )


@lru_cache(maxsize=32)
def _b3_canonical_laplace3d_bank(
    q_order: int,
    fine_order: int,
    order: int,
    cids: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    """Return cached ``(19, ncoeff, q_order**3)`` dimensionless unit-box P2L maps.

    Evaluates the exact 3D Laplace Taylor recurrence only on the 6
    :math:`B_3`-canonical positive-octant displacements (further exploiting
    each displacement's internal coordinate symmetries), contracts once along
    the three tensor axes with the 1-D Gauss upsampling matrix, and expands
    all 19 positive-octant 2:1 List 4 maps by exact axis permutations.
    """
    fine_nodes_1d, mat_1d = _list4_upsampling_1d(q_order, fine_order)
    f_ref = 0.5 * fine_nodes_1d
    canon6 = np.asarray(_B3_CANONICAL_QUARTER, dtype=np.float64) / 4.0

    # Unique fine nodes per canonical displacement exploiting internal symmetry:
    # g=0 (1,1,5), g=3 (3,3,5): x <= y symmetry
    # g=2 (1,5,5), g=4 (3,5,5): y <= z symmetry
    # g=1 (1,3,5): full fine_order**3 grid
    # g=5 (5,5,5): x <= y <= z full S_3 symmetry
    ia, ib = np.triu_indices(fine_order)
    n_pair = int(ia.shape[0])
    ia_z = np.repeat(ia, fine_order)
    ib_z = np.repeat(ib, fine_order)
    iz_xy = np.tile(np.arange(fine_order), n_pair)

    ix_yz = np.repeat(np.arange(fine_order), n_pair)
    iy_yz = np.tile(ia, fine_order)
    iz_yz = np.tile(ib, fine_order)

    gx, gy, gz = np.meshgrid(f_ref, f_ref, f_ref, indexing="ij")
    gx_f, gy_f, gz_f = gx.ravel(), gy.ravel(), gz.ravel()

    tri = [
        (a, b, c)
        for a in range(fine_order)
        for b in range(a, fine_order)
        for c in range(b, fine_order)
    ]
    ta = np.array([p[0] for p in tri], dtype=np.intp)
    tb = np.array([p[1] for p in tri], dtype=np.intp)
    tc = np.array([p[2] for p in tri], dtype=np.intp)

    # Order segments: [g0, g3, g2, g4, g1, g5]
    dxs = [
        canon6[0, 0] - f_ref[ia_z],
        canon6[3, 0] - f_ref[ia_z],
        canon6[2, 0] - f_ref[ix_yz],
        canon6[4, 0] - f_ref[ix_yz],
        canon6[1, 0] - gx_f,
        canon6[5, 0] - f_ref[ta],
    ]
    dys = [
        canon6[0, 1] - f_ref[ib_z],
        canon6[3, 1] - f_ref[ib_z],
        canon6[2, 1] - f_ref[iy_yz],
        canon6[4, 1] - f_ref[iy_yz],
        canon6[1, 1] - gy_f,
        canon6[5, 1] - f_ref[tb],
    ]
    dzs = [
        canon6[0, 2] - f_ref[iz_xy],
        canon6[3, 2] - f_ref[iz_xy],
        canon6[2, 2] - f_ref[iz_yz],
        canon6[4, 2] - f_ref[iz_yz],
        canon6[1, 2] - gz_f,
        canon6[5, 2] - f_ref[tc],
    ]
    seg_lens = [int(a.shape[0]) for a in dxs]
    seg_starts = np.cumsum([0, *seg_lens])
    dx = np.concatenate(dxs)
    dy = np.concatenate(dys)
    dz = np.concatenate(dzs)

    layers = _laplace3d_taylor_recurrence(dx, dy, dz, order)
    facts = [float(math.factorial(k)) for k in range(order + 1)]

    # Determine the exact minimal set of canonical multi-indices needed across
    # all 6 permutations of cids.
    needed_set: set[tuple[int, int, int]] = set()
    for a, b, c in cids:
        needed_set.update(
            (
                (a, b, c),
                (a, c, b),
                (b, a, c),
                (b, c, a),
                (c, a, b),
                (c, b, a),
            )
        )
    needed_indices = sorted(needed_set)
    mi_to_row = {mi: idx for idx, mi in enumerate(needed_indices)}
    n_needed = len(needed_indices)

    # Unpack symmetric unique-point values into full (n_needed, 6, fq, fq, fq).
    full = np.empty(
        (n_needed, 6, fine_order, fine_order, fine_order), dtype=np.float64
    )
    sl_g0 = slice(int(seg_starts[0]), int(seg_starts[1]))
    sl_g3 = slice(int(seg_starts[1]), int(seg_starts[2]))
    sl_g2 = slice(int(seg_starts[2]), int(seg_starts[3]))
    sl_g4 = slice(int(seg_starts[3]), int(seg_starts[4]))
    sl_g1 = slice(int(seg_starts[4]), int(seg_starts[5]))
    sl_g5 = slice(int(seg_starts[5]), int(seg_starts[6]))

    off_diag_pair = ia != ib
    ia_od = np.repeat(ia[off_diag_pair], fine_order)
    ib_od = np.repeat(ib[off_diag_pair], fine_order)
    iz_od = np.tile(np.arange(fine_order), int(np.count_nonzero(off_diag_pair)))
    mask_od_xy = np.repeat(off_diag_pair, fine_order)

    ix_od_yz = np.repeat(np.arange(fine_order), int(np.count_nonzero(off_diag_pair)))
    iy_od_yz = np.tile(ia[off_diag_pair], fine_order)
    iz_od_yz = np.tile(ib[off_diag_pair], fine_order)
    mask_od_yz = np.tile(off_diag_pair, fine_order)

    # S_3 permutations for g=5 (5, 5, 5): (p0, p1, p2) maps canonical (a,b,c)
    # to grid (p0, p1, p2) and requires multi-index (i_p0, i_p1, i_p2).
    s3_tri = (
        ((0, 1, 2), (ta, tb, tc)),
        ((0, 2, 1), (ta, tc, tb)),
        ((1, 0, 2), (tb, ta, tc)),
        ((1, 2, 0), (tb, tc, ta)),
        ((2, 0, 1), (tc, ta, tb)),
        ((2, 1, 0), (tc, tb, ta)),
    )

    for row_idx, (i, j, k) in enumerate(needed_indices):
        deg = i + j + k
        fac = facts[i] * facts[j] * facts[k]
        val = layers[deg][i][j] * fac
        val_ji = layers[deg][j][i] * fac
        val_ik = layers[deg][i][k] * fac

        # g=0 (1,1,5) and g=3 (3,3,5): x <-> y swaps (i,j,k) <-> (j,i,k)
        for g_idx, sl in ((0, sl_g0), (3, sl_g3)):
            seg = val[sl]
            full[row_idx, g_idx, ia_z, ib_z, iz_xy] = seg
            full[row_idx, g_idx, ib_od, ia_od, iz_od] = val_ji[sl][mask_od_xy]

        # g=2 (1,5,5) and g=4 (3,5,5): y <-> z swaps (i,j,k) <-> (i,k,j)
        for g_idx, sl in ((2, sl_g2), (4, sl_g4)):
            seg = val[sl]
            full[row_idx, g_idx, ix_yz, iy_yz, iz_yz] = seg
            full[row_idx, g_idx, ix_od_yz, iz_od_yz, iy_od_yz] = val_ik[sl][
                mask_od_yz
            ]

        # g=1 (1,3,5): no internal symmetry
        full[row_idx, 1] = val[sl_g1].reshape(fine_order, fine_order, fine_order)

        # g=5 (5,5,5): full S_3 symmetry
        mi_tuple = (i, j, k)
        for perm, (p0, p1, p2) in s3_tri:
            # Grid point (p0, p1, p2) has axes permuted from (ta, tb, tc) by
            # inv_perm; the matching derivative in the (ta, tb, tc) frame is
            # (mi[inv_perm[0]], mi[inv_perm[1]], mi[inv_perm[2]]).
            inv_p = [0, 0, 0]
            for r, ax in enumerate(perm):
                inv_p[ax] = r
            mi_p = (mi_tuple[inv_p[0]], mi_tuple[inv_p[1]], mi_tuple[inv_p[2]])
            full[row_idx, 5, p0, p1, p2] = (
                layers[deg][mi_p[0]][mi_p[1]][sl_g5] * fac
            )

    # Contract all 6 canonical geometries once along the 3 fine axes -> coarse q^3.
    canon_coarse = _contract_3d_separable(full, mat_1d, q_order, fine_order)

    # Expand the 6 canonical coarse tensors into all 19 positive-octant maps.
    ncoeff = len(cids)
    ncoarse = q_order**3
    bank19 = np.empty((len(_POS_OCTANT_CODES), ncoeff, ncoarse), dtype=np.float64)
    for slot, (canon_idx, perm) in enumerate(_POS_OCTANT_B3_INFO):
        inv_perm = [0, 0, 0]
        for r, ax in enumerate(perm):
            inv_perm[ax] = r
        mode_rows = np.array(
            [mi_to_row[(mi[perm[0]], mi[perm[1]], mi[perm[2]])] for mi in cids],
            dtype=np.intp,
        )
        permuted = np.transpose(
            canon_coarse[mode_rows, canon_idx],
            (0, 1 + inv_perm[0], 1 + inv_perm[1], 1 + inv_perm[2]),
        )
        bank19[slot] = permuted.reshape(ncoeff, ncoarse)

    bank19.setflags(write=False)
    return bank19


def clear_list4_canonical_cache() -> None:
    """Clear the process-level :math:`B_3`-canonical 3D Laplace List 4 cache."""
    _b3_canonical_laplace3d_bank.cache_clear()


def build_geometry_groups(
    wrangler, layout, targets, starts, lists, *, level_starts
):
    """Compose unit-source P2L columns with interpolation once per geometry.

    For 3D Laplace ``VolumeTaylorLocalExpansionBase`` with ``use_rscale=True``,
    exploits full :math:`B_3` cube symmetry (8 octant reflections combined with
    6 axis permutations) and Laplace :math:`1/h` scale homogeneity to evaluate
    only 6 canonical positive-octant unit-box P2L maps via the exact 3D Laplace
    Taylor recurrence, cached once per ``(q_order, fine_order, order)``.
    """
    from sumpy.expansion.local import VolumeTaylorLocalExpansionBase
    from sumpy.kernel import LaplaceKernel

    if wrangler.tree.dimensions != 3:
        raise ValueError("build_geometry_groups requires a 3D tree")

    q = wrangler.queue
    transform_kind, _ = resolve_transform_kind(q, "auto")
    use_host_gemm = transform_kind == "cpu"
    centers = wrangler.tree.box_centers.get(q)
    levels = wrangler.tree.box_levels.get(q)
    target_ids = targets.get(q)
    starts_host = starts.get(q)
    sources = lists.get(q)
    offsets = wrangler.local_expansions_level_starts()
    plans: list[_LevelPlan | _HostLevelPlan] = []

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

    def upload_i32(x):
        _, cla = _require_pyopencl()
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
            widths = float(wrangler.tree.root_extent) * (
                0.5 ** levels[source].astype(np.int64)
            )
            delta = (centers[:, target] - centers[:, source]).T / widths[:, None]
            octant_ids = (delta < 0) @ np.array([1, 2, 4], dtype=np.int32)
            abs_delta = np.abs(delta)
            cids = tuple(
                tuple(int(v) for v in mi)
                for mi in expansion.get_coefficient_identifiers()
            )
            degrees = np.array([sum(mi) for mi in cids], dtype=np.int64)
            signs = _octant_reflection_signs(expansion)
            level_rscale = float(wrangler.level_to_rscale(level))

            # On a 2:1 balanced 3D stencil there are at most 19 positive-octant
            # geometries (6 B_3-canonical orbits) whose quarter-width
            # displacements use odd digits 1, 3, 5 with max == 5.
            quarter = np.rint(4.0 * abs_delta).astype(np.int64)
            if (
                np.all(widths == widths[0])
                and np.all(quarter >= 1)
                and np.all(quarter <= 5)
                and np.all(quarter % 2 == 1)
                and np.all(np.max(quarter, axis=1) == 5)
                and np.allclose(
                    quarter,
                    4.0 * abs_delta,
                    atol=32 * np.finfo(float).eps,
                    rtol=0.0,
                )
            ):
                codes = (quarter // 2) @ np.array([9, 3, 1], dtype=np.int64)
                present, matrix_ids = np.unique(codes, return_inverse=True)
                slots = np.array(
                    [_POS_OCTANT_CODE_TO_SLOT[int(c)] for c in present],
                    dtype=np.intp,
                )
                unit_bank19 = _b3_canonical_laplace3d_bank(
                    q_order, fine_order, int(order), cids
                )
                h0 = float(widths[0])
                rscale_unit = level_rscale / h0
                row_scale = (rscale_unit**degrees) / h0
                bank = unit_bank19[slots] * row_scale[None, :, None]
            else:
                keys, first, matrix_ids = np.unique(
                    np.column_stack((levels[source], abs_delta)),
                    axis=0,
                    return_index=True,
                    return_inverse=True,
                )
                canon_xyz, canon_widths = keys[:, 1:], widths[first]
                unit_maps = _eval_laplace3d_unit_maps_arbitrary(
                    canon_xyz, cids, q_order, fine_order, int(order)
                )
                rscale_units = level_rscale / canon_widths
                row_scales = (
                    rscale_units[:, None] ** degrees[None, :]
                ) / canon_widths[:, None]
                bank = unit_maps * row_scales[:, :, None]

        lev_start = int(offsets[level])
        lev_stop = int(offsets[level + 1])
        n_lev_boxes = (lev_stop - lev_start) // ncoeff
        src_rows_host = np.searchsorted(layout.source_boxes, source).astype(
            np.int32, copy=False
        )

        if use_host_gemm:
            dst_all = (
                target - wrangler.tree_level_start_box_nrs[level]
            ).astype(np.int32, copy=False)
            mat_ids_i32 = np.asarray(matrix_ids, dtype=np.int32)
            oct_ids_i32 = np.asarray(octant_ids, dtype=np.int32)
            order_m = np.argsort(mat_ids_i32, kind="stable")
            m_sorted = mat_ids_i32[order_m]
            d_sorted = dst_all[order_m]
            o_sorted = oct_ids_i32[order_m]
            s_sorted = src_rows_host[order_m]
            cuts = np.flatnonzero(m_sorted[1:] != m_sorted[:-1]) + 1
            seg_bounds = np.r_[0, cuts, len(m_sorted)]
            host_groups = tuple(
                _HostMatrixGroup(
                    dst_boxes=np.ascontiguousarray(d_sorted[a:b]),
                    octant_ids=np.ascontiguousarray(o_sorted[a:b]),
                    source_rows=np.ascontiguousarray(s_sorted[a:b]),
                    matrix_t=np.ascontiguousarray(
                        bank[int(m_sorted[a])].T, dtype=np.float64
                    ),
                )
                for a, b in pairwise(seg_bounds)
            )
            plans.append(
                _HostLevelPlan(
                    lev_start=lev_start,
                    lev_stop=lev_stop,
                    n_lev_boxes=n_lev_boxes,
                    ncoeff=ncoeff,
                    signs=np.ascontiguousarray(signs, dtype=np.float64),
                    groups=host_groups,
                )
            )
        else:
            _, cla = _require_pyopencl()
            row_starts = np.r_[0, np.flatnonzero(target[1:] != target[:-1]) + 1]
            starts_level = np.r_[row_starts, len(target)]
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
                    source_rows=upload_i32(src_rows_host),
                    matrices=cla.to_device(
                        q, np.ascontiguousarray(bank, dtype=np.float64)
                    ),
                    signs=cla.to_device(
                        q, np.ascontiguousarray(signs, dtype=np.float64)
                    ),
                )
            )
    if use_host_gemm:
        return (
            np.ascontiguousarray(layout.gather, dtype=np.int32),
            np.ascontiguousarray(permutations, dtype=np.int32),
            plans,
        )
    return upload_i32(layout.gather), upload_i32(permutations), plans


def _cla_to_host_1d_f64(queue: cl.CommandQueue, ary: pyopencl.array.Array) -> np.ndarray:
    """Copy a 1-D PyOpenCL array (contiguous or strided) to host float64."""
    if ary.flags.c_contiguous:
        return np.asarray(ary.get(queue), dtype=np.float64)
    cl, cla = _require_pyopencl()
    n = int(ary.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    itemsize = int(ary.dtype.itemsize)
    stride = int(ary.strides[0])
    if stride > 0:
        nbytes = (n - 1) * stride + itemsize
        raw = np.empty(nbytes, dtype=np.uint8)
        cl.enqueue_copy(
            queue,
            raw,
            ary.base_data,
            src_offset=int(ary.offset),
            is_blocking=True,
        )
        view = np.ndarray(
            shape=(n,), dtype=ary.dtype, buffer=raw, strides=(stride,)
        )
        return np.ascontiguousarray(view, dtype=np.float64)
    idx = cla.arange(queue, n, dtype=np.int32)
    return np.asarray(ary[idx].get(queue), dtype=np.float64)


def apply_geometry_groups(wrangler, groups, strengths):
    """Accumulate all List 4 geometry-group source pairs across target levels."""
    queue = wrangler.queue
    weights = strengths.with_queue(queue)
    if weights.dtype.kind == "c":
        raise ValueError("a real Laplace geometry plan needs real strengths")
    if weights.dtype != np.float64 and weights.dtype.kind == "f":
        weights = weights.astype(np.float64, queue=queue)

    gather, permutations, plans = groups
    if isinstance(gather, np.ndarray):
        out_host = np.zeros(
            int(wrangler.local_expansions_level_starts()[-1]), dtype=np.float64
        )
        if not plans:
            return wrangler._actx.from_numpy(out_host)
        w_host = _cla_to_host_1d_f64(queue, weights)
        src_coarse = w_host[gather]
        src_by_oct = np.ascontiguousarray(src_coarse[:, permutations].transpose(1, 0, 2))
        for plan in plans:
            assert isinstance(plan, _HostLevelPlan)
            out_level = out_host[plan.lev_start : plan.lev_stop].reshape(
                plan.n_lev_boxes, plan.ncoeff
            )
            for grp in plan.groups:
                x_mat = src_by_oct[grp.octant_ids, grp.source_rows]
                y_mat = x_mat @ grp.matrix_t
                y_mat *= plan.signs[grp.octant_ids]
                np.add.at(out_level, grp.dst_boxes, y_mat)
        return wrangler._actx.from_numpy(out_host)

    result = wrangler.local_expansion_zeros(wrangler._actx)
    transform_kind, wg_size = resolve_transform_kind(queue, "auto")

    for plan in plans:
        assert isinstance(plan, _LevelPlan)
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
        eff_wg = int(wg_size) if split_k else 1
        evt = list4_geometry_schedule(
            transform_kind, eff_wg, split_k=split_k
        ).launch(
            queue,
            wait_for=wait_for or None,
            checking_once=(
                "gather",
                "dst_box",
                "matrix_ids",
                "octant_ids",
                "source_rows",
                "perms",
            ),
            auto_events=False,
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
        if evt is not None:
            result.add_event(evt)
    return result


# }}}


__all__ = [
    "LIST4_UPSAMPLING",
    "List4UpsampledSources",
    "List4UpsamplingMixin",
    "apply_geometry_groups",
    "build_geometry_groups",
    "build_list4_upsampled_sources",
    "clear_list4_canonical_cache",
    "default_list4_upsampling",
    "list4_geometry_apply",
    "list4_geometry_schedule",
    "list4_upsampled_q_order",
    "list4_upsampling_matrix",
    "normalize_list4_upsampling",
]
