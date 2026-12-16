# SPDX-License-Identifier: MIT
"""Native ``ctypes`` bridge to Flatiron Institute's Fortran ``BoxDMK`` library.

Provides a zero-table volume-potential evaluator wrapping ``boxdmk_bdmk`` from
``flatironinstitute/BoxDMK`` (``libboxdmk.so`` / ``libboxdmk.dylib``) directly
on uniform or 2:1-graded adaptive Volumential :class:`boxtree.Tree` meshes:

* :func:`load_boxdmk_library`: discovers and configures ``libboxdmk`` via
  *lib_path*, ``BOXDMK_LIB``, or ``BDMK_LIB`` with exact Fortran ``bind(C)``
  pointer ``argtypes``.
* :func:`boxtree_to_bdmk_tree` and :class:`BDMKTreeLayout`: converts a
  Volumential :class:`boxtree.Tree` into Flatiron ``BoxDMK``'s 1-based Fortran
  level-sorted ``itree`` / ``iptr(1..8)`` layout with origin-centered
  ``centers`` and exact F-order (``x`` fastest) to Volumential particle-order
  gather/scatter maps.
* :class:`FlatironBoxDMKSolver` and :func:`make_flatiron_bdmk_solver`:
  evaluates single- or multi-RHS 2D/3D Laplace, Yukawa, and square-root
  Laplace volume potentials (plus optional gradients, Hessians, and off-grid
  target evaluations) normalized to Volumential / :mod:`sumpy` physical Green's
  function conventions.
"""

from __future__ import annotations

import ctypes
import itertools
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla

from volumential.dmk.kernels import LaplaceDMKKernel, YukawaDMKKernel


#: Flatiron ``BoxDMK`` ``ikernel`` integer identifiers.
BDMK_KERNEL_IDS: dict[str, int] = {
    "yukawa": 0,
    "laplace": 1,
    "sqrt_laplace": 2,
}

#: Multiplicative normalization mapping raw ``BoxDMK`` output to :mod:`sumpy`.
BDMK_SUMPY_SCALES: dict[tuple[str, int], float] = {
    ("yukawa", 2): 1.0 / (2.0 * math.pi),
    ("yukawa", 3): 1.0 / (4.0 * math.pi),
    ("laplace", 2): -1.0 / (2.0 * math.pi),
    ("laplace", 3): 1.0 / (4.0 * math.pi),
    ("sqrt_laplace", 2): 1.0,
    ("sqrt_laplace", 3): 1.0,
}

_C_INT_P = ctypes.POINTER(ctypes.c_int)
_C_DBL_P = ctypes.POINTER(ctypes.c_double)

# Exact 27-argument C ABI for ``boxdmk_bdmk`` in ``src/bdmk/bdmk_c_api.f90``.
# Every Fortran scalar argument lacks the ``value`` attribute and is passed by
# pointer.
_BOXDMK_BDMK_ARGTYPES: list[Any] = [
    _C_INT_P,  # nd
    _C_INT_P,  # ndim
    _C_DBL_P,  # eps
    _C_INT_P,  # ikernel
    _C_DBL_P,  # beta
    _C_INT_P,  # ipoly
    _C_INT_P,  # norder
    _C_INT_P,  # npbox
    _C_INT_P,  # nboxes
    _C_INT_P,  # nlevels
    _C_INT_P,  # ltree
    _C_INT_P,  # itree
    _C_INT_P,  # iptr
    _C_DBL_P,  # centers
    _C_DBL_P,  # boxsize
    _C_DBL_P,  # fvals
    _C_INT_P,  # ifpgh
    _C_DBL_P,  # pot
    _C_DBL_P,  # grad
    _C_DBL_P,  # hess
    _C_INT_P,  # ntarg
    _C_DBL_P,  # targs
    _C_INT_P,  # ifpghtarg
    _C_DBL_P,  # pote
    _C_DBL_P,  # grade
    _C_DBL_P,  # hesse
    _C_DBL_P,  # tottimeinfo
]


def _to_host(ary: Any, queue: cl.CommandQueue | None) -> np.ndarray:
    """Copy a PyOpenCL array or array-like to a host NumPy array."""
    if isinstance(ary, cla.Array):
        return np.asarray(ary.get(queue) if queue is not None else ary.get())
    return np.asarray(ary)


def _normalize_bdmk_kernel(
    kernel: Any, dim: int | None, lam: float | None
) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, LaplaceDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim, None
    if isinstance(kernel, YukawaDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_val = float(kernel.lam) if lam is None else float(lam)
        if not math.isfinite(lam_val) or lam_val <= 0.0:
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return "yukawa", k_dim, lam_val
    if isinstance(kernel, LaplaceKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim, None
    if isinstance(kernel, YukawaKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        if lam is None or not math.isfinite(float(lam)) or float(lam) <= 0.0:
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return "yukawa", k_dim, float(lam)
    if isinstance(kernel, str):
        raw = kernel.strip().lower().replace("-", "_")
        aliases = {
            "yukawa": "yukawa",
            "laplace": "laplace",
            "sqrtlaplace": "sqrt_laplace",
            "sqrt_laplace": "sqrt_laplace",
        }
        if raw not in aliases:
            raise ValueError(
                f"Unsupported BoxDMK kernel {kernel!r}; expected 'laplace', "
                "'yukawa', or 'sqrt_laplace'."
            )
        if dim is None:
            raise ValueError("dim must be provided when kernel is given as a string")
        k_dim = int(dim)
        if k_dim not in (2, 3):
            raise ValueError(f"BoxDMK supports dim in (2, 3), got {k_dim}")
        name = aliases[raw]
        if name == "yukawa":
            if lam is None or not math.isfinite(float(lam)) or float(lam) <= 0.0:
                raise ValueError(
                    "lam must be finite and positive for Yukawa kernels"
                )
            return name, k_dim, float(lam)
        return name, k_dim, None
    raise ValueError(
        f"Unsupported BoxDMK kernel {kernel!r}; expected 'laplace', 'yukawa', "
        "'sqrt_laplace', or a matching DMK/Sumpy kernel."
    )


def load_boxdmk_library(
    lib_path: str | os.PathLike[str] | None = None,
) -> ctypes.CDLL:
    """Load Flatiron's ``libboxdmk`` shared library and bind ``boxdmk_bdmk``.

    Resolution order:

    1. Explicit *lib_path* argument, if provided.
    2. ``BOXDMK_LIB`` environment variable.
    3. ``BDMK_LIB`` environment variable.
    4. Default dynamic-loader names (``libboxdmk.dylib`` / ``libboxdmk`` on
       macOS; ``libboxdmk.so`` / ``libboxdmk`` on Linux).

    Parameters
    ----------
    lib_path:
        Optional explicit path or shared-library name overriding environment
        variables.

    Returns
    -------
    ctypes.CDLL
        Loaded shared library with ``boxdmk_bdmk`` ``argtypes`` and
        ``restype`` configured.

    Raises
    ------
    ImportError
        If ``libboxdmk`` cannot be loaded or does not expose ``boxdmk_bdmk``.
    """
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    raw_override: str | None = None
    if lib_path is not None:
        raw_override = os.fspath(lib_path)
    else:
        raw_override = os.environ.get("BOXDMK_LIB") or os.environ.get("BDMK_LIB")

    candidates: list[str] = []
    if raw_override:
        candidates.append(raw_override)
        if not raw_override.endswith(suffix):
            candidates.append(raw_override + suffix)
    else:
        candidates.extend([f"libboxdmk{suffix}", "libboxdmk"])

    errors: list[str] = []
    loaded: ctypes.CDLL | None = None
    for cand in candidates:
        try:
            loaded = ctypes.CDLL(cand)
            break
        except OSError as exc:
            errors.append(f"{cand}: {exc}")

    if loaded is None:
        detail = "; ".join(errors)
        raise ImportError(
            "Flatiron BoxDMK backend requires the compiled shared library "
            f"'libboxdmk' (tried: {detail}). Build libboxdmk from "
            "https://github.com/flatironinstitute/BoxDMK and set BOXDMK_LIB "
            "(or BDMK_LIB) to its path, or pass a custom `backend` callable."
        )

    bdmk_fn = getattr(loaded, "boxdmk_bdmk", None)
    if bdmk_fn is None:
        raise ImportError(
            f"Loaded BoxDMK library {loaded._name!r} does not export symbol "
            "'boxdmk_bdmk'. Rebuild Flatiron BoxDMK with bdmk_c_api.f90 "
            "(https://github.com/flatironinstitute/BoxDMK)."
        )
    bdmk_fn.argtypes = _BOXDMK_BDMK_ARGTYPES
    bdmk_fn.restype = None
    return loaded


@dataclass(frozen=True)
class BDMKTreeLayout:
    """Flatiron ``BoxDMK`` 1-based Fortran tree structure and node-order maps."""

    #: Spatial dimension (2 or 3).
    ndim: int
    #: Number of 1D Gauss-Legendre nodes per box axis.
    q_order: int
    #: Number of tensor-product nodes per leaf box (``q_order**ndim``).
    npbox: int
    #: Total number of boxes in the tree.
    nboxes: int
    #: Finest tree level (levels run ``0 .. nlevels``).
    nlevels: int
    #: Length of ``itree`` (satisfies ``iptr[7] == ltree + 1``).
    ltree: int
    #: Contiguous ``int32`` 1-based packed Fortran tree array of length ``ltree``.
    itree: np.ndarray
    #: Contiguous ``int32`` length-8 array of 1-based offsets into ``itree``.
    iptr: np.ndarray
    #: Fortran-order ``float64`` array ``(ndim, nboxes)`` of origin-shifted centers.
    centers: np.ndarray
    #: Contiguous ``float64`` array ``(nlevels + 1,)`` of edge lengths per level.
    boxsize: np.ndarray
    #: Physical center of the root box in Volumential coordinates, shape ``(ndim,)``.
    root_center: np.ndarray
    #: Physical edge length of the root box.
    root_extent: float
    #: 0-based index map ``boxtree_box_id -> bdmk_box_index``.
    boxtree_to_bdmk: np.ndarray
    #: 0-based index map ``bdmk_box_index -> boxtree_box_id``.
    bdmk_to_boxtree: np.ndarray
    #: 0-based BDMK box indices of all leaf boxes, shape ``(n_leaves,)``.
    leaf_bdmk_boxes: np.ndarray
    #: ``int64`` ``(n_leaves, npbox)`` map from Fortran leaf nodes to tree indices.
    leaf_f_gather_idx: np.ndarray
    #: Permutation from Volumential user order to tree order, shape ``(n_pts,)``.
    user_source_ids: np.ndarray
    #: Inverse permutation from tree order back to user order, shape ``(n_pts,)``.
    sorted_target_ids: np.ndarray
    #: Total number of quadrature points across all leaf boxes.
    n_pts: int


def boxtree_to_bdmk_tree(
    queue: cl.CommandQueue,
    tree: Any,
    q_order: int | None = None,
) -> BDMKTreeLayout:
    """Convert a Volumential :class:`boxtree.Tree` into a :class:`BDMKTreeLayout`.

    Sorts boxes level-by-level so ``laddr(2, 0:nlevels)`` spans contiguous
    1-based box ranges, computes child slots matching ``get_child_box_sign``
    (``x`` as bit 0, ``y`` as bit 1, ``z`` as bit 2), builds complete
    same-level colleague lists (including self), shifts box centers so the root
    box is centered at the origin, and precomputes exact Fortran-order
    (``x`` fastest) gather/scatter index maps for all leaf Gauss-Legendre
    quadrature nodes.

    Parameters
    ----------
    queue:
        OpenCL command queue used to copy tree arrays to host.
    tree:
        Uniform or 2:1-graded adaptive Volumential :class:`boxtree.Tree`.
    q_order:
        Optional 1D Gauss-Legendre quadrature order per axis; inferred from
        leaf particle count when omitted.

    Returns
    -------
    BDMKTreeLayout
        Fully populated 1-based Fortran tree structure and permutation maps.
    """
    ndim = int(tree.dimensions)
    if ndim not in (2, 3):
        raise ValueError(f"Flatiron BoxDMK supports dim in (2, 3), got {ndim}")

    nboxes = int(tree.nboxes)
    if nboxes < 1:
        raise ValueError("tree must contain at least one box")

    box_levels = _to_host(tree.box_levels, queue).astype(np.int64)
    box_centers = _to_host(tree.box_centers, queue).astype(np.float64)
    box_child_ids = _to_host(tree.box_child_ids, queue).astype(np.int64)
    box_parent_ids = _to_host(tree.box_parent_ids, queue).astype(np.int64)
    box_source_starts = _to_host(tree.box_source_starts, queue).astype(np.int64)
    box_source_counts = _to_host(
        tree.box_source_counts_nonchild, queue
    ).astype(np.int64)
    root_extent = float(tree.root_extent)

    nlevels = int(np.max(box_levels))
    root_candidates = np.flatnonzero(box_levels == 0)
    if root_candidates.size != 1:
        raise ValueError(
            f"Expected exactly one level-0 root box, found {root_candidates.size}"
        )
    root_bt_id = int(root_candidates[0])
    root_center = np.ascontiguousarray(box_centers[:, root_bt_id], dtype=np.float64)

    # Sort boxes level-by-level so laddr(2, 0:nlevels) is contiguous and 1-based.
    level_bt_lists: list[np.ndarray] = []
    laddr = np.empty((2, nlevels + 1), dtype=np.int32, order="F")
    cursor = 0
    for lev in range(nlevels + 1):
        bt_ids = np.flatnonzero(box_levels == lev).astype(np.int64)
        level_bt_lists.append(bt_ids)
        cnt = int(bt_ids.size)
        if cnt > 0:
            laddr[0, lev] = cursor + 1
            laddr[1, lev] = cursor + cnt
            cursor += cnt
        else:
            laddr[0, lev] = 1
            laddr[1, lev] = 0

    bdmk_to_boxtree = np.ascontiguousarray(
        np.concatenate(level_bt_lists), dtype=np.int64
    )
    boxtree_to_bdmk = np.empty(nboxes, dtype=np.int64)
    boxtree_to_bdmk[bdmk_to_boxtree] = np.arange(nboxes, dtype=np.int64)

    # Origin-centered box centers and dyadic box sizes.
    centers = np.asfortranarray(
        box_centers[:, bdmk_to_boxtree] - root_center[:, None], dtype=np.float64
    )
    boxsize = np.ascontiguousarray(
        [root_extent * (0.5**lev) for lev in range(nlevels + 1)], dtype=np.float64
    )

    mc = 1 << ndim
    mnbors = 3**ndim

    # Exact 1-based Fortran pointers matching tree_vol_coeffs.f:
    #   iptr(1) = laddr, iptr(2) = ilevel, iptr(3) = iparent,
    #   iptr(4) = nchild, iptr(5) = ichild, iptr(6) = ncoll,
    #   iptr(7) = coll, iptr(8) = ltree + 1.
    iptr = np.empty(8, dtype=np.int32)
    iptr[0] = 1
    iptr[1] = 2 * (nlevels + 1) + 1
    iptr[2] = iptr[1] + nboxes
    iptr[3] = iptr[2] + nboxes
    iptr[4] = iptr[3] + nboxes
    iptr[5] = iptr[4] + mc * nboxes
    iptr[6] = iptr[5] + nboxes
    iptr[7] = iptr[6] + mnbors * nboxes
    ltree = int(iptr[7] - 1)

    itree = np.zeros(ltree, dtype=np.int32)

    ilevel = box_levels[bdmk_to_boxtree].astype(np.int32)
    iparent = np.full(nboxes, -1, dtype=np.int32)
    nchild = np.zeros(nboxes, dtype=np.int32)
    ichild = np.full((mc, nboxes), -1, dtype=np.int32, order="F")

    for b in range(nboxes):
        bt = int(bdmk_to_boxtree[b])
        if ilevel[b] > 0:
            bt_parent = int(box_parent_ids[bt])
            iparent[b] = int(boxtree_to_bdmk[bt_parent]) + 1
        children = box_child_ids[:, bt]
        valid = children[children != 0]
        nchild[b] = int(valid.size)
        p_ctr = box_centers[:, bt]
        for bt_ch in valid.tolist():
            c_ctr = box_centers[:, bt_ch]
            slot = 0
            for d in range(ndim):
                if c_ctr[d] > p_ctr[d]:
                    slot |= 1 << d
            ichild[slot, b] = int(boxtree_to_bdmk[bt_ch]) + 1

    # Same-level colleagues via O(N) integer lattice lookup.
    ncoll = np.zeros(nboxes, dtype=np.int32)
    coll = np.full((mnbors, nboxes), -1, dtype=np.int32, order="F")
    root_min_shifted = np.full(ndim, -0.5 * root_extent, dtype=np.float64)
    offsets = list(itertools.product((-1, 0, 1), repeat=ndim))

    for lev in range(nlevels + 1):
        b_start = int(laddr[0, lev]) - 1
        b_end = int(laddr[1, lev])
        if b_end <= b_start:
            continue
        bs = float(boxsize[lev])
        grid_to_bdmk: dict[tuple[int, ...], int] = {}
        coords_lev: list[tuple[int, ...]] = []
        for b in range(b_start, b_end):
            gidx = tuple(
                int(v)
                for v in np.rint(
                    (centers[:, b] - root_min_shifted) / bs - 0.5
                ).tolist()
            )
            grid_to_bdmk[gidx] = b
            coords_lev.append(gidx)
        for idx_local, b in enumerate(range(b_start, b_end)):
            gidx = coords_lev[idx_local]
            c_idx = 0
            for delta in offsets:
                nb_key = tuple(g + dg for g, dg in zip(gidx, delta, strict=True))
                nb_b = grid_to_bdmk.get(nb_key)
                if nb_b is not None:
                    coll[c_idx, b] = nb_b + 1
                    c_idx += 1
            ncoll[b] = c_idx

    # Pack all sections into 1-based Fortran ``itree``.
    itree[iptr[0] - 1 : iptr[1] - 1] = laddr.ravel(order="F")
    itree[iptr[1] - 1 : iptr[2] - 1] = ilevel
    itree[iptr[2] - 1 : iptr[3] - 1] = iparent
    itree[iptr[3] - 1 : iptr[4] - 1] = nchild
    itree[iptr[4] - 1 : iptr[5] - 1] = ichild.ravel(order="F")
    itree[iptr[5] - 1 : iptr[6] - 1] = ncoll
    itree[iptr[6] - 1 : iptr[7] - 1] = coll.ravel(order="F")

    # Leaf boxes and particle coordinates (tree order).
    leaf_bdmk_boxes = np.flatnonzero(nchild == 0).astype(np.int64)
    n_leaves = int(leaf_bdmk_boxes.size)
    if n_leaves == 0:
        raise ValueError("tree has no leaf boxes")

    tree_sources = np.ascontiguousarray(
        np.stack(
            [
                _to_host(tree.sources[a], queue).astype(np.float64)
                for a in range(ndim)
            ],
            axis=0,
        )
    )
    n_pts = int(tree_sources.shape[1])

    if q_order is None:
        first_bt = int(bdmk_to_boxtree[leaf_bdmk_boxes[0]])
        n_q0 = int(box_source_counts[first_bt])
        q_guess = round(n_q0 ** (1.0 / ndim))
        if q_guess**ndim != n_q0:
            raise ValueError(
                f"leaf point count {n_q0} is not a {ndim}D tensor power; "
                "pass q_order explicitly"
            )
        q_order = q_guess
    q_int = int(q_order)
    if q_int < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    npbox = q_int**ndim

    # Build exact F-order (x fastest) leaf gather indices matching BoxDMK's
    # ``polytens.f`` Gauss-Legendre tensor-product grid ordering.
    q_nodes_1d = np.ascontiguousarray(leggauss(q_int)[0], dtype=np.float64)
    strides_f = np.array([q_int**ax for ax in range(ndim)], dtype=np.int64)
    leaf_f_gather_idx = np.empty((n_leaves, npbox), dtype=np.int64)

    for li, b_idx in enumerate(leaf_bdmk_boxes.tolist()):
        bt_id = int(bdmk_to_boxtree[b_idx])
        cnt = int(box_source_counts[bt_id])
        if cnt != npbox:
            raise ValueError(
                f"leaf box {bt_id} has {cnt} points, "
                f"expected q_order**ndim = {npbox}"
            )
        beg = int(box_source_starts[bt_id])
        pts = tree_sources[:, beg : beg + npbox]  # (ndim, npbox)
        b_ext = float(boxsize[int(ilevel[b_idx])])
        ctr_phys = box_centers[:, bt_id]
        ref = 2.0 * (pts - ctr_phys[:, None]) / b_ext

        local_f = np.zeros(npbox, dtype=np.int64)
        for ax in range(ndim):
            diffs = np.abs(ref[ax, :, None] - q_nodes_1d[None, :])
            idx_ax = np.argmin(diffs, axis=1)
            if float(np.max(diffs[np.arange(npbox), idx_ax])) > 1e-6:
                raise ValueError(
                    f"leaf box {bt_id} points do not lie on the {q_int}-point "
                    "tensor-product Gauss-Legendre grid"
                )
            local_f += idx_ax * strides_f[ax]

        if not np.all(np.bincount(local_f, minlength=npbox) == 1):
            raise ValueError(
                f"leaf box {bt_id} contains duplicate or missing nodes on the "
                f"{q_int}-point tensor-product Gauss-Legendre grid"
            )

        order = np.empty(npbox, dtype=np.int64)
        order[local_f] = np.arange(beg, beg + npbox, dtype=np.int64)
        leaf_f_gather_idx[li] = order

    if getattr(tree, "user_source_ids", None) is not None:
        user_source_ids = _to_host(tree.user_source_ids, queue).astype(np.int64)
    else:
        user_source_ids = np.arange(n_pts, dtype=np.int64)
    # Always invert user_source_ids rather than reading tree.sorted_target_ids,
    # which has length ntargets on split source/target trees.
    inv = np.empty(n_pts, dtype=np.int64)
    inv[user_source_ids] = np.arange(n_pts, dtype=np.int64)
    sorted_target_ids = inv

    return BDMKTreeLayout(
        ndim=ndim,
        q_order=q_int,
        npbox=npbox,
        nboxes=nboxes,
        nlevels=nlevels,
        ltree=ltree,
        itree=np.ascontiguousarray(itree, dtype=np.int32),
        iptr=np.ascontiguousarray(iptr, dtype=np.int32),
        centers=centers,
        boxsize=boxsize,
        root_center=root_center,
        root_extent=root_extent,
        boxtree_to_bdmk=boxtree_to_bdmk,
        bdmk_to_boxtree=bdmk_to_boxtree,
        leaf_bdmk_boxes=leaf_bdmk_boxes,
        leaf_f_gather_idx=np.ascontiguousarray(leaf_f_gather_idx, dtype=np.int64),
        user_source_ids=user_source_ids,
        sorted_target_ids=sorted_target_ids,
        n_pts=n_pts,
    )


@dataclass(frozen=True)
class BDMKResult:
    """Structured output returned by :meth:`FlatironBoxDMKSolver.evaluate_full`."""

    #: Volume potential at leaf nodes with shape ``(n_pts,)`` or ``(nd, n_pts)``.
    pot: np.ndarray | cla.Array
    #: Optional potential gradient at leaf nodes (``ifpgh >= 2``).
    grad: np.ndarray | cla.Array | None = None
    #: Optional potential Hessian at leaf nodes (``ifpgh >= 3``).
    hess: np.ndarray | cla.Array | None = None
    #: Optional potential at off-grid targets (``ifpghtarg >= 1``).
    pote: np.ndarray | cla.Array | None = None
    #: Optional gradient at off-grid targets (``ifpghtarg >= 2``).
    grade: np.ndarray | cla.Array | None = None
    #: Optional Hessian at off-grid targets (``ifpghtarg >= 3``).
    hesse: np.ndarray | cla.Array | None = None
    #: Stage timing breakdown reported by ``boxdmk_bdmk``.
    timeinfo: np.ndarray | None = None


class FlatironBoxDMKSolver:
    """Table-free volume-potential solver backed by Flatiron ``BoxDMK``.

    Converts a Volumential :class:`boxtree.Tree` once into Flatiron
    ``BoxDMK``'s 1-based Fortran tree layout (:class:`BDMKTreeLayout`) and
    evaluates single- or multi-RHS 2D/3D Laplace, Yukawa, or square-root
    Laplace volume potentials, gradients, and Hessians without any precomputed
    near-field interaction tables.

    Parameters
    ----------
    queue:
        OpenCL command queue used for host/device transfers.
    tree:
        Uniform or 2:1-graded adaptive Volumential :class:`boxtree.Tree`.
    kernel:
        ``"laplace"``, ``"yukawa"``, ``"sqrt_laplace"``, or a matching
        :mod:`volumential.dmk.kernels` / :mod:`sumpy.kernel` object.
    q_order:
        Optional 1D Gauss-Legendre quadrature order per axis (inferred from
        *tree* when omitted).
    eps:
        Requested ``BoxDMK`` tolerance in ``[8e-13, 1.0)`` (default ``1e-9``;
        upstream ``bdmk4.f`` only assigns proxy orders for ``eps >= 0.8e-12``).
    lam:
        Yukawa screening parameter :math:`\\lambda > 0` (required for Yukawa).
    ipoly:
        Polynomial basis flag passed to ``boxdmk_bdmk``; only ``0`` (Legendre,
        matching Volumential's Gauss-Legendre leaf nodes) is supported.
    backend:
        Optional Python callable overriding ``libboxdmk.boxdmk_bdmk`` (useful
        for analytical unit tests without a compiled Fortran library).
    lib_path:
        Optional explicit path to ``libboxdmk.so`` / ``libboxdmk.dylib``.
    backend_scale:
        Multiplicative normalization mapping raw ``BoxDMK`` output to
        Volumential's physical Green's function (``"auto"`` uses
        :data:`BDMK_SUMPY_SCALES`).
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        kernel: Any,
        *,
        q_order: int | None = None,
        eps: float = 1e-9,
        lam: float | None = None,
        ipoly: int = 0,
        backend: Callable[..., Any] | None = None,
        lib_path: str | os.PathLike[str] | None = None,
        backend_scale: float | str = "auto",
    ) -> None:
        inferred_dim = int(tree.dimensions)
        kernel_name, k_dim, lam_val = _normalize_bdmk_kernel(
            kernel, inferred_dim, lam
        )
        if k_dim != inferred_dim:
            raise ValueError(
                f"kernel dim ({k_dim}) != tree.dimensions ({inferred_dim})"
            )
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val < 8e-13 or eps_val >= 1.0:
            raise ValueError(
                "BoxDMK eps must be finite and in [8e-13, 1.0) "
                "(upstream bdmk4.f requires eps >= 0.8e-12), "
                f"got {eps!r}"
            )
        if int(ipoly) != 0:
            raise ValueError(
                "FlatironBoxDMKSolver only supports ipoly=0 (Legendre, matching "
                "Volumential's Gauss-Legendre leaf nodes); Chebyshev (ipoly=1) "
                f"interpolation is not implemented (got ipoly={ipoly!r})."
            )

        self.queue = queue
        self.tree = tree
        self.dim = k_dim
        self.kernel_name = kernel_name
        self.ikernel = BDMK_KERNEL_IDS[kernel_name]
        self.lam = lam_val
        self.eps = float(eps)
        self.ipoly = int(ipoly)

        if backend_scale == "auto":
            self.backend_scale = float(BDMK_SUMPY_SCALES[(kernel_name, k_dim)])
        elif isinstance(backend_scale, (int, float, np.number)):
            self.backend_scale = float(backend_scale)
        else:
            raise ValueError(
                f"backend_scale must be 'auto' or a float, got {backend_scale!r}"
            )

        self.layout = boxtree_to_bdmk_tree(queue, tree, q_order=q_order)
        self.q_order = self.layout.q_order
        self.n_pts = self.layout.n_pts

        self._backend_callable: Callable[..., Any] | None
        self._lib: ctypes.CDLL | None
        if backend is not None:
            self._backend_callable = backend
            self._lib = None
        else:
            self._backend_callable = None
            self._lib = load_boxdmk_library(lib_path)

    def _invoke_bdmk(
        self,
        *,
        nd: int,
        fvals: np.ndarray,
        ifpgh: int,
        pot: np.ndarray,
        grad: np.ndarray,
        hess: np.ndarray,
        ntarg: int,
        targs: np.ndarray,
        ifpghtarg: int,
        pote: np.ndarray,
        grade: np.ndarray,
        hesse: np.ndarray,
        timeinfo: np.ndarray,
    ) -> None:
        layout = self.layout
        beta = 0.0 if self.lam is None else float(self.lam)

        if self._backend_callable is not None:
            self._backend_callable(
                nd=nd,
                ndim=layout.ndim,
                eps=self.eps,
                ikernel=self.ikernel,
                beta=beta,
                ipoly=self.ipoly,
                norder=layout.q_order,
                npbox=layout.npbox,
                nboxes=layout.nboxes,
                nlevels=layout.nlevels,
                ltree=layout.ltree,
                itree=layout.itree,
                iptr=layout.iptr,
                centers=layout.centers,
                boxsize=layout.boxsize,
                fvals=fvals,
                ifpgh=ifpgh,
                pot=pot,
                grad=grad,
                hess=hess,
                ntarg=ntarg,
                targs=targs,
                ifpghtarg=ifpghtarg,
                pote=pote,
                grade=grade,
                hesse=hesse,
                tottimeinfo=timeinfo,
            )
            return

        assert self._lib is not None
        c_nd = ctypes.c_int(nd)
        c_ndim = ctypes.c_int(layout.ndim)
        c_eps = ctypes.c_double(self.eps)
        c_ikernel = ctypes.c_int(self.ikernel)
        c_beta = ctypes.c_double(beta)
        c_ipoly = ctypes.c_int(self.ipoly)
        c_norder = ctypes.c_int(layout.q_order)
        c_npbox = ctypes.c_int(layout.npbox)
        c_nboxes = ctypes.c_int(layout.nboxes)
        c_nlevels = ctypes.c_int(layout.nlevels)
        c_ltree = ctypes.c_int(layout.ltree)
        c_ifpgh = ctypes.c_int(ifpgh)
        c_ntarg = ctypes.c_int(ntarg)
        c_ifpghtarg = ctypes.c_int(ifpghtarg)

        # Upstream flatironinstitute/BoxDMK (src/bdmk/bdmk_c_api.f90) exposes
        # ``boxdmk_bdmk`` as a void subroutine with no status/error out-param,
        # so ABI-compatible calls cannot inspect a C return code.
        self._lib.boxdmk_bdmk(
            ctypes.byref(c_nd),
            ctypes.byref(c_ndim),
            ctypes.byref(c_eps),
            ctypes.byref(c_ikernel),
            ctypes.byref(c_beta),
            ctypes.byref(c_ipoly),
            ctypes.byref(c_norder),
            ctypes.byref(c_npbox),
            ctypes.byref(c_nboxes),
            ctypes.byref(c_nlevels),
            ctypes.byref(c_ltree),
            layout.itree.ctypes.data_as(_C_INT_P),
            layout.iptr.ctypes.data_as(_C_INT_P),
            layout.centers.ctypes.data_as(_C_DBL_P),
            layout.boxsize.ctypes.data_as(_C_DBL_P),
            fvals.ctypes.data_as(_C_DBL_P),
            ctypes.byref(c_ifpgh),
            pot.ctypes.data_as(_C_DBL_P),
            grad.ctypes.data_as(_C_DBL_P),
            hess.ctypes.data_as(_C_DBL_P),
            ctypes.byref(c_ntarg),
            targs.ctypes.data_as(_C_DBL_P),
            ctypes.byref(c_ifpghtarg),
            pote.ctypes.data_as(_C_DBL_P),
            grade.ctypes.data_as(_C_DBL_P),
            hesse.ctypes.data_as(_C_DBL_P),
            timeinfo.ctypes.data_as(_C_DBL_P),
        )

    def _wrap_out(
        self, arr: np.ndarray, *, return_device: bool
    ) -> np.ndarray | cla.Array:
        arr_c = np.ascontiguousarray(arr, dtype=np.float64)
        if return_device:
            return cla.to_device(self.queue, arr_c)
        return arr_c

    def evaluate_full(
        self,
        density: np.ndarray | cla.Array,
        *,
        ifpgh: int = 1,
        targets: np.ndarray | cla.Array | None = None,
        ifpghtarg: int = 0,
        in_tree_order: bool = False,
        return_device: bool = True,
    ) -> BDMKResult:
        """Evaluate volume potential, optional derivatives, and off-grid targets.

        Parameters
        ----------
        density:
            Single-RHS density of shape ``(n_pts,)`` or multi-RHS density of
            shape ``(nd, n_pts)`` (host NumPy array or device ``cla.Array``).
        ifpgh:
            Output level at boxtree nodes: ``1`` (potential), ``2`` (potential
            + gradient), or ``3`` (potential + gradient + Hessian).
        targets:
            Optional off-grid target coordinates of shape ``(ndim, ntarg)`` in
            Volumential physical coordinates.
        ifpghtarg:
            Output level at *targets*: ``0`` (auto-promoted to ``1`` when
            *targets* is given), ``1`` (potential), ``2`` (potential +
            gradient), or ``3`` (potential + gradient + Hessian).
        in_tree_order:
            If ``True``, interpret *density* and return leaf outputs in
            :class:`boxtree.Tree` internal particle order; otherwise use
            Volumential user order (default).
        return_device:
            If ``True`` (default), return output arrays as OpenCL device
            arrays on ``self.queue``; otherwise return host NumPy arrays.

        Returns
        -------
        BDMKResult
            Structured result holding scaled outputs and timing info.
        """
        ifpgh_i = int(ifpgh)
        if ifpgh_i not in (1, 2, 3):
            raise ValueError(f"ifpgh must be 1, 2, or 3, got {ifpgh!r}")

        layout = self.layout
        raw_density = _to_host(density, self.queue)
        if np.iscomplexobj(raw_density):
            raise ValueError(
                "FlatironBoxDMKSolver only supports real-valued densities, "
                f"got complex dtype {raw_density.dtype}"
            )
        f_host = raw_density.astype(np.float64, copy=False)
        if f_host.ndim == 1:
            if f_host.shape != (layout.n_pts,):
                raise ValueError(
                    f"density must have shape {(layout.n_pts,)}, got {f_host.shape}"
                )
            single_rhs = True
            f_2d = f_host[None, :]
        elif f_host.ndim == 2:
            if f_host.shape[1] != layout.n_pts:
                raise ValueError(
                    f"multi-RHS density must have shape (nd, {layout.n_pts}), "
                    f"got {f_host.shape}"
                )
            if f_host.shape[0] < 1:
                raise ValueError("multi-RHS density must have nd >= 1")
            single_rhs = False
            f_2d = f_host
        else:
            raise ValueError(
                f"density must be 1D or 2D, got shape {f_host.shape}"
            )

        nd = int(f_2d.shape[0])
        f_tree = f_2d if in_tree_order else f_2d[:, layout.user_source_ids]

        # Gather tree-ordered leaf density into Fortran-order (nd, npbox, nboxes).
        fvals = np.zeros(
            (nd, layout.npbox, layout.nboxes), dtype=np.float64, order="F"
        )
        fvals[:, :, layout.leaf_bdmk_boxes] = f_tree[:, layout.leaf_f_gather_idx.T]

        ndim = layout.ndim
        nhess = ndim * (ndim + 1) // 2

        if targets is not None:
            raw_targets = _to_host(targets, self.queue)
            if np.iscomplexobj(raw_targets):
                raise ValueError(
                    "FlatironBoxDMKSolver requires real-valued target "
                    f"coordinates, got complex dtype {raw_targets.dtype}"
                )
            t_host = raw_targets.astype(np.float64, copy=False)
            if t_host.ndim != 2 or t_host.shape[0] != ndim:
                raise ValueError(
                    f"targets must have shape ({ndim}, ntarg), got {t_host.shape}"
                )
            ntarg = int(t_host.shape[1])
            ifpghtarg_i = 1 if int(ifpghtarg) == 0 else int(ifpghtarg)
            if ifpghtarg_i not in (1, 2, 3):
                raise ValueError(
                    f"ifpghtarg must be 0, 1, 2, or 3, got {ifpghtarg!r}"
                )
            if ntarg > 0:
                targs_shifted = np.asfortranarray(
                    t_host - layout.root_center[:, None], dtype=np.float64
                )
            else:
                targs_shifted = np.zeros((ndim, 1), dtype=np.float64, order="F")
                ifpghtarg_i = 0
        else:
            ntarg = 0
            ifpghtarg_i = 0
            targs_shifted = np.zeros((ndim, 1), dtype=np.float64, order="F")

        # Upstream BoxDMK interpolates target gradients/Hessians from the leaf
        # grad/hess arrays, so leaf buffers must be sized for max(ifpgh, ifpghtarg).
        native_ifpgh = max(ifpgh_i, ifpghtarg_i)

        pot_raw = np.zeros(
            (nd, layout.npbox, layout.nboxes), dtype=np.float64, order="F"
        )
        grad_raw = (
            np.zeros(
                (nd, ndim, layout.npbox, layout.nboxes),
                dtype=np.float64,
                order="F",
            )
            if native_ifpgh >= 2
            else np.zeros((1,), dtype=np.float64, order="F")
        )
        hess_raw = (
            np.zeros(
                (nd, nhess, layout.npbox, layout.nboxes),
                dtype=np.float64,
                order="F",
            )
            if native_ifpgh >= 3
            else np.zeros((1,), dtype=np.float64, order="F")
        )

        pote_raw = (
            np.zeros((nd, ntarg), dtype=np.float64, order="F")
            if ntarg > 0 and ifpghtarg_i >= 1
            else np.zeros((1,), dtype=np.float64, order="F")
        )
        grade_raw = (
            np.zeros((nd, ndim, ntarg), dtype=np.float64, order="F")
            if ntarg > 0 and ifpghtarg_i >= 2
            else np.zeros((1,), dtype=np.float64, order="F")
        )
        hesse_raw = (
            np.zeros((nd, nhess, ntarg), dtype=np.float64, order="F")
            if ntarg > 0 and ifpghtarg_i >= 3
            else np.zeros((1,), dtype=np.float64, order="F")
        )
        timeinfo = np.zeros(20, dtype=np.float64)

        self._invoke_bdmk(
            nd=nd,
            fvals=fvals,
            ifpgh=native_ifpgh,
            pot=pot_raw,
            grad=grad_raw,
            hess=hess_raw,
            ntarg=ntarg,
            targs=targs_shifted,
            ifpghtarg=ifpghtarg_i,
            pote=pote_raw,
            grade=grade_raw,
            hesse=hesse_raw,
            timeinfo=timeinfo,
        )

        scale = self.backend_scale
        gather_t = layout.leaf_f_gather_idx.T
        leaves = layout.leaf_bdmk_boxes

        pot_tree = np.empty((nd, layout.n_pts), dtype=np.float64)
        pot_tree[:, gather_t] = scale * pot_raw[:, :, leaves]
        pot_final = (
            pot_tree if in_tree_order else pot_tree[:, layout.sorted_target_ids]
        )
        pot_out = self._wrap_out(
            pot_final[0] if single_rhs else pot_final,
            return_device=return_device,
        )

        grad_out: np.ndarray | cla.Array | None = None
        if ifpgh_i >= 2:
            grad_tree = np.empty((nd, ndim, layout.n_pts), dtype=np.float64)
            grad_tree[:, :, gather_t] = scale * grad_raw[:, :, :, leaves]
            grad_final = (
                grad_tree
                if in_tree_order
                else grad_tree[:, :, layout.sorted_target_ids]
            )
            grad_out = self._wrap_out(
                grad_final[0] if single_rhs else grad_final,
                return_device=return_device,
            )

        hess_out: np.ndarray | cla.Array | None = None
        if ifpgh_i >= 3:
            hess_tree = np.empty((nd, nhess, layout.n_pts), dtype=np.float64)
            hess_tree[:, :, gather_t] = scale * hess_raw[:, :, :, leaves]
            hess_final = (
                hess_tree
                if in_tree_order
                else hess_tree[:, :, layout.sorted_target_ids]
            )
            hess_out = self._wrap_out(
                hess_final[0] if single_rhs else hess_final,
                return_device=return_device,
            )

        pote_out: np.ndarray | cla.Array | None = None
        grade_out: np.ndarray | cla.Array | None = None
        hesse_out: np.ndarray | cla.Array | None = None
        if ntarg > 0 and ifpghtarg_i >= 1:
            pote_scaled = scale * pote_raw
            pote_out = self._wrap_out(
                pote_scaled[0] if single_rhs else pote_scaled,
                return_device=return_device,
            )
        if ntarg > 0 and ifpghtarg_i >= 2:
            grade_scaled = scale * grade_raw
            grade_out = self._wrap_out(
                grade_scaled[0] if single_rhs else grade_scaled,
                return_device=return_device,
            )
        if ntarg > 0 and ifpghtarg_i >= 3:
            hesse_scaled = scale * hesse_raw
            hesse_out = self._wrap_out(
                hesse_scaled[0] if single_rhs else hesse_scaled,
                return_device=return_device,
            )

        return BDMKResult(
            pot=pot_out,
            grad=grad_out,
            hess=hess_out,
            pote=pote_out,
            grade=grade_out,
            hesse=hesse_out,
            timeinfo=timeinfo,
        )

    def evaluate(
        self,
        density: np.ndarray | cla.Array,
        *,
        ifpgh: int = 1,
        targets: np.ndarray | cla.Array | None = None,
        ifpghtarg: int = 0,
        in_tree_order: bool = False,
        return_device: bool = True,
    ) -> np.ndarray | cla.Array | BDMKResult:
        """Evaluate the volume potential (returning ``pot`` or :class:`BDMKResult`).

        Returns the potential array directly when ``ifpgh == 1`` and
        ``targets is None`` (matching
        :class:`~volumential.dmk.box_dmk.BoxDMKLocalEvaluator` and
        :class:`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`), and returns
        a :class:`BDMKResult` whenever derivatives or off-grid targets are
        requested.
        """
        res = self.evaluate_full(
            density,
            ifpgh=ifpgh,
            targets=targets,
            ifpghtarg=ifpghtarg,
            in_tree_order=in_tree_order,
            return_device=return_device,
        )
        if int(ifpgh) == 1 and targets is None:
            return res.pot
        return res


def make_flatiron_bdmk_solver(
    queue: cl.CommandQueue,
    tree: Any,
    kernel: Any,
    **kwargs: Any,
) -> FlatironBoxDMKSolver:
    """Factory constructing a configured :class:`FlatironBoxDMKSolver`."""
    return FlatironBoxDMKSolver(queue, tree, kernel, **kwargs)


__all__ = [
    "BDMK_KERNEL_IDS",
    "BDMK_SUMPY_SCALES",
    "BDMKResult",
    "BDMKTreeLayout",
    "FlatironBoxDMKSolver",
    "boxtree_to_bdmk_tree",
    "load_boxdmk_library",
    "make_flatiron_bdmk_solver",
]
