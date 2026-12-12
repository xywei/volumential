# SPDX-License-Identifier: MIT
__doc__ = """Upsampled P2L for List 4 sources.

On a 2:1 balanced tree a List 4 source box is a leaf colleague of the target
box's parent. It is twice the size of the target box and only half its own
size away from it, where a List 2 or List 3 source is never closer than its
own size. Point quadrature at the box's ``q_order**dim`` nodes is much less
accurate at that distance than for the other far pairs, and the gap grows
with ``q_order``.

So the wranglers form the local expansion of a List 4 pair from an upsampled
source instead: the box's nodal density is interpolated to a tensor-product
Gauss rule with more nodes per axis, and P2L runs from those nodes. The
interpolation and the change of weights fold into one matrix that depends only
on ``q_order``, the finer order and ``dim``
(:func:`list4_upsampling_matrix`), so a source box's upsampled strengths are
that matrix times its own strengths. Every other far pair keeps point
quadrature.

A higher-order Gauss rule on the whole box is used rather than the same rule
on each sub-box: for the same number of nodes it is far more accurate at the
List 4 distance. At :data:`LIST4_UPSAMPLING` times ``q_order`` nodes per axis,
the error of these pairs falls below that of the far pairs one to two source
sizes away, in 2-D and 3-D.

The upsampling is on by default in 1-D and 2-D and off in 3-D
(:func:`default_list4_upsampling`), by its cost on a CPU device. On 2-D graded
trees, P2L from the finer nodes added 1.7 to 4% to the near-field time. On 3-D
ones it added 1.5 to 45%, and 10% or more on six of the ten trees and orders
measured: the finer rule has 3.4 to 4.6 times as many nodes there, and at low
``q_order`` P2L costs more per node than the near field.
"""

import hashlib
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from numbers import Real

import numpy as np

from volumential.wranglers.barycentric import _barycentric_interp_matrix
from volumential.wranglers.box_layout import _array_layout_cache_token


logger = logging.getLogger(__name__)


#: The upsampling factor the wranglers use where it is on by default. The
#: upsampled rule then has ``ceil(1.5 * q_order)`` Gauss nodes per axis.
LIST4_UPSAMPLING = 1.5

# Largest distance, in the reference coordinates of a box ([-1, 1] per axis),
# between a source and the Gauss node it is matched to.
_NODE_MATCH_TOL = 1.0e-6


def default_list4_upsampling(dim: int) -> float:
    """The wranglers' ``list4_upsampling`` when none is given.

    :data:`LIST4_UPSAMPLING` in 1-D and 2-D, and 1 (point quadrature) in 3-D,
    where the upsampled P2L often costs a tenth of the near-field time or more.
    """
    return float(LIST4_UPSAMPLING) if int(dim) < 3 else 1.0


def normalize_list4_upsampling(list4_upsampling, dim: int) -> float:
    """Validate a ``list4_upsampling`` argument and return it as a float.

    ``None`` stands for :func:`default_list4_upsampling` of *dim*; ``1`` turns
    the upsampling off.

    :raises TypeError: for a value that is not a real number, booleans
        included.
    :raises ValueError: for a value below 1 or not finite.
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
    """Gauss nodes per axis of the upsampled rule for a List 4 source box.

    That is ``ceil(list4_upsampling * q_order)``; a result equal to
    *q_order* means no upsampling.
    """
    q_order = int(q_order)
    # The tolerance keeps 1.5 * 4 at 6 in the presence of rounding.
    return max(q_order, math.ceil(float(list4_upsampling) * q_order - 1e-9))


def _gauss_legendre(order: int):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes, weights


def _lagrange_basis_values(nodes, points):
    """``values[i, j]``: the Lagrange basis polynomial of ``nodes[j]`` at
    ``points[i]``, in the barycentric form of
    :func:`volumential.wranglers.barycentric._barycentric_interp_matrix`."""
    return _barycentric_interp_matrix(nodes, points)


@lru_cache(maxsize=32)
def _list4_upsampling_1d(q_order: int, fine_q_order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fine_nodes_1d, matrix_1d)`` of shape ``(fine_q_order,)`` and ``(fine_q_order, q_order)``."""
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
    """The upsampled rule for one source box, on the reference box.

    :returns: ``(ref_nodes, matrix)``. *ref_nodes* has shape
        ``(dim, fine_q_order**dim)`` and holds the tensor-product Gauss nodes
        on :math:`[-1, 1]^d`. *matrix* has shape
        ``(fine_q_order**dim, q_order**dim)``: it maps a box's strengths
        (density times quadrature weight) at its own nodes, in tensor order,
        to the strengths at the finer nodes. Row ``i`` is the finer weight of
        node ``i`` times the value there of each coarse node's Lagrange basis
        polynomial, divided by that coarse node's weight. The box size cancels,
        so one matrix serves every level.

    Both arrays are cached per ``(q_order, fine_q_order, dim)`` and read-only.
    """
    return _list4_upsampling_rule(int(q_order), int(fine_q_order), int(dim))


@dataclass(frozen=True)
class List4UpsampledSources:
    """The upsampled sources of a traversal's List 4 source boxes, on the
    host. :attr:`box_source_starts` and :attr:`box_source_counts_nonchild`
    replace the tree's arrays of the same names in P2L, and :attr:`sources`
    the tree's sources."""

    #: The List 4 source boxes that hold sources, each once.
    source_boxes: np.ndarray
    #: The tree-order source index of each box's nodes, in tensor order, of
    #: shape ``(len(source_boxes), q_order**dim)``.
    gather: np.ndarray
    #: The matrix of :func:`list4_upsampling_matrix`.
    matrix: np.ndarray
    #: The finer nodes, box after box, of shape
    #: ``(dim, len(source_boxes) * fine_q_order**dim)``.
    sources: np.ndarray
    #: Per box, where its finer nodes start in :attr:`sources` (zero for the
    #: boxes that are not List 4 sources).
    box_source_starts: np.ndarray
    #: Per box, how many finer nodes it has (zero for the boxes that are not
    #: List 4 sources).
    box_source_counts_nonchild: np.ndarray
    #: 1D separable upsampling operator ``(fine_q_order, q_order)`` when known.
    matrix_1d: np.ndarray | None = None

    @property
    def nsources(self) -> int:
        """Number of upsampled sources."""
        return int(self.sources.shape[1])

    def _upsample_separable_host(self, coarse: np.ndarray) -> np.ndarray:
        """Apply the tensor-product upsampling operator via O(d * q_f * q^d) 1D BLAS contractions."""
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
        # dim == 3: 3-step sum-factorized BLAS contraction
        t1 = (arr.reshape(nbox * c_q * c_q, c_q) @ u1_t).reshape(nbox, c_q, c_q, f_q)
        t2 = np.matmul(u1, t1.reshape(nbox * c_q, c_q, f_q)).reshape(nbox, c_q, f_q, f_q)
        out = np.matmul(u1, t2.reshape(nbox, c_q, f_q * f_q))
        return np.ascontiguousarray(out.reshape(-1))

    def upsample(self, strengths: np.ndarray) -> np.ndarray:
        """Upsampled strengths, in the order of :attr:`sources`.

        :arg strengths: host array of the strengths of every source of the
            tree, in tree order.
        """
        return self.upsample_gathered(np.asarray(strengths)[self.gather])

    def upsample_device(self, actx, strengths, gather, matrix):
        """Interpolate tree-order strengths on device using 1D sum-factorized contractions.

        Uses sequential 1D tensor contractions via :attr:`matrix_1d` when
        available (O(d * q_fine * q^d) FLOPs instead of O(q_fine^d * q^d)) while
        keeping *strengths* entirely on device.
        """
        coarse = strengths.with_queue(actx.queue)[gather.reshape(-1)]
        nbox = self.gather.shape[0]
        dim = self.sources.shape[0]
        if self.matrix_1d is not None and nbox > 0 and dim in (1, 2, 3):
            import pyopencl.array as cla

            c_q = self.matrix_1d.shape[1]
            u1_dev = cla.to_device(actx.queue, np.ascontiguousarray(self.matrix_1d))
            if dim == 1:
                return actx.einsum("fi,bi->bf", u1_dev, coarse.reshape(nbox, c_q)).reshape(-1)
            if dim == 2:
                t1 = actx.einsum("gj,bij->big", u1_dev, coarse.reshape(nbox, c_q, c_q))
                return actx.einsum("fi,big->bfg", u1_dev, t1).reshape(-1)
            t1 = actx.einsum("hk,bijk->bijh", u1_dev, coarse.reshape(nbox, c_q, c_q, c_q))
            t2 = actx.einsum("gj,bijh->bigh", u1_dev, t1)
            return actx.einsum("fi,bigh->bfgh", u1_dev, t2).reshape(-1)
        return actx.einsum(
            "fc,bc->bf", matrix, coarse.reshape(self.gather.shape)
        ).reshape(-1)

    def upsample_gathered(self, coarse: np.ndarray) -> np.ndarray:
        """Upsampled strengths from the strengths at :attr:`gather` only.

        :arg coarse: host array of the strengths at the sources that
            :attr:`gather` lists, in its order (flat or of its shape).
        """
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

    By default the inputs are host arrays: *lists* is the traversal's
    ``from_sep_bigger_lists`` and the others are the tree's arrays of the same
    names (*sources* with shape ``(dim, nsources)``).

    With device coordinates, *gather_coordinates* copies the coordinates
    selected by the two-dimensional tree index array to the host.

    Each source box must hold ``q_order**dim`` sources at the tensor-product
    Gauss nodes of the box, in any order, as the box mesh places them.

    :returns: ``(upsampled, reason)``: a :class:`List4UpsampledSources` and
        ``None``, or ``None`` and why the layout does not allow upsampling.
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
        return List4UpsampledSources(
            source_boxes=source_boxes,
            gather=np.zeros((0, n_q_points), dtype=np.int64),
            matrix=matrix,
            sources=np.zeros((dim, 0), dtype=coord_dtype),
            box_source_starts=new_starts,
            box_source_counts_nonchild=new_counts,
            matrix_1d=mat_1d,
        ), None

    bad_counts = np.unique(counts[source_boxes][counts[source_boxes] != n_q_points])
    if len(bad_counts):
        return None, (
            f"List 4 source boxes hold {bad_counts.tolist()} sources where "
            f"q_order**dim = {n_q_points} is needed"
        )

    gather = starts[source_boxes].astype(np.int64)[:, None] + np.arange(n_q_points)
    centers = box_centers[:, source_boxes]
    half_sizes = 0.5 * float(root_extent) / 2.0 ** box_levels[source_boxes]

    # Reference coordinates of every node, shape (dim, nbox, n_q_points).
    if gather_coordinates is None:
        coordinates = np.stack([axis[gather] for axis in sources])
    else:
        coordinates = gather_coordinates(sources, gather)
    ref = (coordinates - centers[:, :, None]) / half_sizes[None, :, None]
    gauss_nodes, _ = _gauss_legendre(q_order)
    nearest = np.searchsorted(0.5 * (gauss_nodes[1:] + gauss_nodes[:-1]), ref)
    mismatch = float(np.max(np.abs(ref - gauss_nodes[nearest])))
    if mismatch > _NODE_MATCH_TOL:
        return None, (
            "the sources of a List 4 source box are not at the box's "
            f"{q_order}-point Gauss nodes (off by {mismatch:.1e} in reference "
            "coordinates)"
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

    return List4UpsampledSources(
        source_boxes=source_boxes,
        gather=gather,
        matrix=matrix,
        sources=np.ascontiguousarray(fine_sources.astype(coord_dtype)),
        box_source_starts=new_starts,
        box_source_counts_nonchild=new_counts,
        matrix_1d=mat_1d,
    ), None


def _lists_cache_key(lists):
    """A key that identifies the List 4 lists a wrangler was handed.

    A device array is identified by its buffer, which the traversal keeps
    alive; a host array, which the FMMLib path makes anew for every solve, by
    its contents.
    """
    if isinstance(lists, np.ndarray):
        return (
            "host",
            lists.shape,
            lists.dtype.str,
            hashlib.sha1(np.ascontiguousarray(lists).tobytes()).hexdigest(),
        )
    return (_array_layout_cache_token(lists), int(lists.size))


class List4UpsamplingMixin:
    """Wrangler state for the upsampled List 4 P2L.

    A wrangler calls ``_init_list4_upsampling`` from its constructor, after
    it has set ``quad_order``, and ``_get_list4_upsampled_sources`` from
    ``form_locals``, which falls back to point quadrature when that returns
    ``None``.

    .. attribute:: list4_upsampling

        The upsampling factor, at least 1; 1 means point quadrature.
    """

    def _init_list4_upsampling(self, list4_upsampling, dim: int) -> None:
        self.list4_upsampling = normalize_list4_upsampling(list4_upsampling, dim)
        self._list4_upsampling_cache = None
        self._list4_upsampling_logged = False

    @property
    def list4_upsampled_q_order(self) -> int:
        """Gauss nodes per axis of the rule List 4 sources are upsampled to.

        Equal to ``quad_order`` when the upsampling is off.
        """
        return list4_upsampled_q_order(self.quad_order, self.list4_upsampling)

    def _list4_upsampling_unsupported_reason(self):
        """Why this wrangler's far field cannot be upsampled, or ``None``."""
        if getattr(self, "source_extra_kwargs", None):
            return (
                "the source kernels take per-source arguments "
                f"({', '.join(sorted(self.source_extra_kwargs))})"
            )
        return None

    def _get_list4_upsampled_sources(self, lists, to_host, gather_coordinates=None):
        """The upsampled List 4 sources for *lists*, or ``None``.

        ``None`` means point quadrature: the upsampling is off, the wrangler
        cannot use it, or the tree's layout does not allow it. The last two
        are logged once per wrangler.

        :arg lists: the traversal's ``from_sep_bigger_lists``.
        :arg to_host: callable that returns a host copy of a tree array.
        """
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
                        tree.sources if gather_coordinates is not None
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


# vim: filetype=pyopencl:foldmethod=marker
