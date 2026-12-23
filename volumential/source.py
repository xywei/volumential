# SPDX-License-Identifier: MIT
"""First-class :mod:`pytential` interoperability for volume potentials.

Provides :class:`VolumePotentialSource`, a subclass of
:class:`pytential.source.LayerPotentialSourceBase` backed by a vertex-free
tensor-product :class:`meshmode.discretization.Discretization` over a
Volumential :class:`~volumential.mesh.tree.BoxTree`, together with the
symbolic volume-potential helper :func:`V` and the optemplate preprocessor
:class:`VolumePotentialPreprocessor`.

After ``import volumential``, users can mix :class:`VolumePotentialSource`
and :class:`~pytential.qbx.QBXLayerPotentialSource` inside a single
:class:`~pytential.collection.GeometryCollection`, compose standard
:mod:`pytential` symbolic expressions (``sym.IntG``, ``sym.S``, ``sym.grad``,
:func:`V`), bind them, and solve coupled volume-boundary integral equations with
``BoundExpression.scipy_op`` and ``pytential.linalg.gmres.gmres``.
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import warnings
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, override

import numpy as np
from arraycontext import PyOpenCLArrayContext, flatten, unflatten
from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array
from constantdict import constantdict

import modepy as mp
import pyopencl as cl
import pyopencl.array as cla
import pytential.symbolic.primitives as pp
from meshmode.discretization import Discretization
from meshmode.discretization.poly_element import (
    GaussLegendreTensorProductElementGroup,
    GaussLegendreTensorProductGroupFactory,
)
from meshmode.mesh import TensorProductElementGroup, make_mesh
from pymbolic.geometric_algebra import componentwise
from pytential.source import LayerPotentialSourceBase, evaluate_kernel_arguments
from pytential.symbolic.mappers import IdentityMapper
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    attach_event,
    create_fp64_context,
    device_supports_fp64,
    to_device,
    to_host,
)
from volumential._runtime.tensor_ops import permute_leaf_dofs, scatter_boxes
from volumential.mesh.interpolation import (
    _compute_interpolation_lookup_tol,
    interpolate_volume_potential,
)
from volumential.mesh.meshgen import MeshGenBase
from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    _tree_of_boxes_from_leaf_keys,
    build_particle_tree_from_box_tree,
)
from volumential.tables.cache import NearFieldInteractionTableManager, TableRequest
from volumential.tables.table import DuffyBuildConfig, NearFieldInteractionTable


if TYPE_CHECKING:
    from pytential.collection import GeometryCollection
    from pytential.symbolic.compiler import ComputePotential
    from pytential.symbolic.execution import BoundExpression
    from pytential.symbolic.primitives import IntG
    from sumpy.kernel import Kernel


logger = logging.getLogger(__name__)

_SUPPORTED_BACKENDS = frozenset(
    {
        "auto",
        "sumpy",
        "fmmlib",
        "flatiron",
        "dmk",
        "box_dmk",
        "pydmk",
        "flatiron_pdmk",
        "flatiron_bdmk",
        "bdmk",
    }
)
_DEFAULT_DMK_EPS = 1e-9
_FMM_ORDER_BACKENDS = frozenset({"auto", "sumpy", "fmmlib"})
_DMK_EPS_BACKENDS = frozenset(
    {"dmk", "box_dmk", "flatiron", "pydmk", "flatiron_pdmk", "flatiron_bdmk", "bdmk"}
)
_SUMPY_EXTRA_KWARGS = frozenset(
    {
        "expansion_factory",
        "list1_extra_kwargs",
        "list4_upsampling",
        "list4_precompute",
        "potential_kind",
    }
)
_PYDMK_EXTRA_KWARGS = frozenset(
    {
        "eval_path",
        "gpu_device_id",
        "reuse_tree",
        "tree_api",
        "rescale_to_unit_box",
        "backend",
        "backend_scale",
    }
)
_BDMK_EXTRA_KWARGS = frozenset({"lib_path", "backend", "backend_scale", "ipoly"})
_BACKEND_EXTRA_KWARGS: dict[str, frozenset[str]] = {
    "auto": _SUMPY_EXTRA_KWARGS,
    "sumpy": _SUMPY_EXTRA_KWARGS,
    "fmmlib": frozenset({"expansion_factory"}),
    "flatiron": frozenset({"backend", "backend_scale"}),
    "dmk": frozenset(),
    "box_dmk": frozenset(),
    "pydmk": _PYDMK_EXTRA_KWARGS,
    "flatiron_pdmk": _PYDMK_EXTRA_KWARGS,
    "flatiron_bdmk": _BDMK_EXTRA_KWARGS,
    "bdmk": _BDMK_EXTRA_KWARGS,
}
_AXIS_SUFFIXES = ("Dx", "Dy", "Dz")


def _extract_real_kernel_param(
    scalar_args: Mapping[str, Any],
    param_name: str,
    err_prefix: str,
    real_desc: str = "real positive",
) -> float:
    """Validate and extract a real float scalar kernel parameter."""
    if param_name not in scalar_args:
        raise ValueError(f"Missing kernel argument {param_name!r} for {err_prefix}")
    val = scalar_args[param_name]
    if isinstance(val, (complex, np.complexfloating)):
        if abs(val.imag) > 1e-14 * max(1.0, abs(val.real)):
            raise ValueError(
                f"{err_prefix} requires {real_desc} {param_name}, got {val!r}"
            )
        return float(val.real)
    return float(val)


def _extract_windowed_parameter(
    scalar_args: Mapping[str, Any], param_name: str, family: str
) -> float | complex:
    """The parameter of a windowed table: real, or a wavenumber with ``Im k > 0``."""
    err_prefix = f"Windowed RKE {family} table assembly"
    val = scalar_args.get(param_name)
    if (
        family == "Helmholtz"
        and isinstance(val, (complex, np.complexfloating))
        and abs(val.imag) > 1e-14 * max(1.0, abs(val.real))
    ):
        if val.imag < 0.0:
            raise ValueError(
                f"{err_prefix} requires a wavenumber {param_name} whose imaginary "
                f"part is not negative, got {val!r}"
            )
        return complex(val)
    return _extract_real_kernel_param(scalar_args, param_name, err_prefix)


def _default_table_cache_dir() -> str:
    """Return a writable user-scoped directory for default SQLite table caches.

    Uses ``$XDG_CACHE_HOME/volumential`` (defaulting to
    ``~/.cache/volumential``) when writable, falling back to a per-UID
    subdirectory under :func:`tempfile.gettempdir` otherwise.
    """
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = (
        os.path.expanduser(xdg_cache)
        if xdg_cache
        else os.path.join(os.path.expanduser("~"), ".cache")
    )
    primary = os.path.join(base, "volumential")
    try:
        os.makedirs(primary, exist_ok=True)
        if os.access(primary, os.W_OK | os.X_OK):
            return primary
    except OSError:
        pass

    uid_suffix = (
        f"volumential-{os.getuid()}" if hasattr(os, "getuid") else "volumential"
    )
    fallback = os.path.join(tempfile.gettempdir(), uid_suffix)
    os.makedirs(fallback, exist_ok=True)
    return fallback


# {{{ ArrayContext creation helper


def create_array_context(
    queue: cl.CommandQueue | None = None,
    *,
    profiling: bool = False,
) -> PyOpenCLArrayContext:
    """Create a :mod:`pytential` :class:`~arraycontext.PyOpenCLArrayContext` on an
    fp64 OpenCL device.

    When *queue* is ``None``, creates an fp64 OpenCL context via
    ``volumential.create_fp64_context`` (honoring ``PYOPENCL_CTX``) and opens
    a command queue on it (with
    :attr:`pyopencl.command_queue_properties.PROFILING_ENABLE` when
    *profiling* is ``True``).  When an explicit *queue* is provided, its
    device is validated for fp64 support (raising :exc:`RuntimeError` if
    unsupported).

    Parameters
    ----------
    queue:
        Optional existing :class:`pyopencl.CommandQueue` on an fp64-capable
        OpenCL device.
    profiling:
        If ``True``, enable OpenCL command-queue profiling.  Raises
        :exc:`ValueError` if an explicit *queue* is passed without
        ``PROFILING_ENABLE``.

    Returns
    -------
    PyOpenCLArrayContext
        A :class:`pytential.array_context.PyOpenCLArrayContext` bound to *queue*.
    """
    from pytential.array_context import (
        PyOpenCLArrayContext as PytentialPyOpenCLArrayContext,
    )

    if queue is None:
        ctx = create_fp64_context()
        props = cl.command_queue_properties.PROFILING_ENABLE if profiling else 0
        queue = cl.CommandQueue(ctx, properties=props)
    else:
        if not device_supports_fp64(queue.device):
            dev_name = getattr(queue.device, "name", repr(queue.device))
            raise RuntimeError(
                "create_array_context requires an fp64-capable OpenCL device, "
                f"but queue device {dev_name!r} does not support cl_khr_fp64."
            )
        if profiling and not (
            queue.properties & cl.command_queue_properties.PROFILING_ENABLE
        ):
            raise ValueError(
                "profiling=True requires a command queue created with "
                "pyopencl.command_queue_properties.PROFILING_ENABLE"
            )
    return PytentialPyOpenCLArrayContext(queue)


# }}}


# {{{ Symbolic helper and optemplate preprocessor


def V(  # noqa: N802
    kernel: Kernel,
    density: Any,
    source: Any = None,
    target: Any = None,
    *,
    qbx_forced_limit: Any = None,
    kernel_arguments: Any = None,
    **kwargs: Any,
) -> Any:
    """Symbolic volume potential operator wrapping ``pytential`` ``int_g_vec``.

    Constructs a standard :mod:`pytential`
    :class:`~pytential.symbolic.primitives.IntG`
    expression with ``qbx_forced_limit=None`` by default (since volume potentials
    have no one-sided jump across boundaries).  Supports scalar and vector
    densities, target differentiation via ``sym.grad``, and arbitrary kernel
    parameters passed via *kernel_arguments* or keyword arguments.

    Parameters
    ----------
    kernel:
        Free-space ``sumpy.kernel.Kernel`` (e.g. ``LaplaceKernel(2)``,
        ``HelmholtzKernel(2)``, ``YukawaKernel(3)``).
    density:
        Symbolic source density (scalar or object array of expressions).
    source:
        Optional source :class:`~pytential.symbolic.dof_desc.DOFDescriptor` or
        geometry identifier in the
        :class:`~pytential.collection.GeometryCollection`.
    target:
        Optional target :class:`~pytential.symbolic.dof_desc.DOFDescriptor` or
        geometry identifier.
    qbx_forced_limit:
        Kept for compatibility with :mod:`pytential`; defaults to ``None`` and
        is normalized to ``None`` by :class:`VolumePotentialPreprocessor`.
    kernel_arguments:
        Optional mapping of symbolic kernel arguments.
    **kwargs:
        Additional keyword arguments forwarded as symbolic kernel arguments
        (for example ``k=sym.var("k")`` for Helmholtz).

    Returns
    -------
    Any
        Symbolic :class:`~pytential.symbolic.primitives.IntG` (or object array
        thereof) representing the volume potential.
    """
    return pp.int_g_vec(
        kernel,
        density,
        qbx_forced_limit=qbx_forced_limit,
        source=source,
        target=target,
        kernel_arguments=kernel_arguments,
        **kwargs,
    )


@dataclass(frozen=True)
class VolumePotentialPreprocessor(IdentityMapper):
    """Dedicated optemplate preprocessor for :class:`VolumePotentialSource`.

    Rewrites only :class:`~pytential.symbolic.primitives.IntG` nodes whose
    ``source.geometry`` equals ``geometry``, normalizing
    ``qbx_forced_limit=None``.  Operators belonging to other sources in the
    same :class:`~pytential.collection.GeometryCollection` (such as a
    :class:`~pytential.qbx.QBXLayerPotentialSource`) are preserved verbatim,
    while nested volume-potential densities inside them are still visited.
    """

    geometry: Hashable
    places: GeometryCollection

    @override
    def map_int_g(self, expr: pp.IntG):
        """Normalize *expr* for ``self.geometry``; otherwise recurse only."""
        densities = tuple(self.rec(d) for d in expr.densities)
        kernel_arguments = constantdict(
            {
                name: componentwise(self.rec_arith, arg_expr)
                for name, arg_expr in expr.kernel_arguments.items()
            }
        )

        if expr.source.geometry != self.geometry:
            return replace(
                expr,
                densities=densities,
                kernel_arguments=kernel_arguments,
            )

        return replace(
            expr,
            qbx_forced_limit=None,
            densities=densities,
            kernel_arguments=kernel_arguments,
        )


# }}}


# {{{ BoxTree <-> meshmode Discretization geometry bridge


def _local_axis_reversal_perm(dim: int, q_order: int) -> np.ndarray:
    """Return the involution mapping ``modepy`` F-order DOFs to C-order DOFs."""
    n_q = q_order**dim
    grid = np.arange(n_q, dtype=np.int32).reshape((q_order,) * dim)
    return np.ascontiguousarray(
        np.transpose(grid, tuple(reversed(range(dim)))).ravel(),
        dtype=np.int32,
    )


def _factor_leaf_permutation(
    perm: np.ndarray,
    n_leaves: int,
    n_q: int,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """Factor a ``(n_leaves * n_q,)`` permutation into ``(leaf_map, local_perm)``.

    Returns ``(leaf_map, local_perm, True)`` when ``perm[l * n_q + q] ==
    leaf_map[l] * n_q + local_perm[q]`` for every leaf ``l`` and local node ``q``
    (with ``leaf_map is None`` when leaves are not reordered), or
    ``(None, None, False)`` when the permutation does not factor cleanly.
    """
    if n_leaves == 0 or n_q == 0:
        return None, np.arange(n_q, dtype=np.int32), True
    perm_2d = np.asarray(perm, dtype=np.int32).reshape(n_leaves, n_q)
    leaf_part = perm_2d // n_q
    local_part = perm_2d % n_q
    if not bool(np.all(leaf_part == leaf_part[:, :1])):
        return None, None, False
    local_perm = np.ascontiguousarray(local_part[0], dtype=np.int32)
    if not bool(np.all(local_part == local_perm[None, :])):
        return None, None, False
    leaf_ids = np.ascontiguousarray(leaf_part[:, 0], dtype=np.int32)
    if bool(np.array_equal(leaf_ids, np.arange(n_leaves, dtype=np.int32))):
        return None, local_perm, True
    return leaf_ids, local_perm, True


def _build_discretization_from_boxtree(
    actx: PyOpenCLArrayContext,
    boxtree: BoxTree,
    q_order: int,
) -> tuple[Discretization, np.ndarray]:
    """Build a vertex-free tensor-product :mod:`meshmode` discretization.

    Returns ``(discr, local_perm)`` where ``local_perm`` is the involution
    mapping ``modepy`` F-order per-box DOFs to and from Volumential's boxtree
    C-order quadrature nodes.
    """
    tob = boxtree._tree
    dim = int(tob.dimensions)
    if dim not in (1, 2, 3):
        raise ValueError(f"VolumePotentialSource supports 1 <= dim <= 3, got {dim}")
    if q_order < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order}")

    leaves = np.asarray(tob.leaf_boxes, dtype=np.int64)
    levels = np.asarray(tob.box_levels[leaves], dtype=np.int64)
    centers = np.asarray(tob.box_centers[:, leaves], dtype=np.float64)
    half_extents = (
        0.5 * float(boxtree.root_extent) * np.exp2(-levels.astype(np.float64))
    )

    shape = mp.Hypercube(dim)
    space = mp.space_for_shape(shape, 1)
    unit_corners = mp.edge_clustered_nodes_for_space(space, shape)
    corner_nodes = (
        centers[:, :, None] + half_extents[None, :, None] * unit_corners[:, None, :]
    ).astype(boxtree.coord_dtype, copy=False)

    meg = TensorProductElementGroup.make_group(
        order=1,
        vertex_indices=None,
        nodes=np.ascontiguousarray(corner_nodes),
        dim=dim,
    )
    mesh = make_mesh(
        vertices=None,
        groups=[meg],
        nodal_adjacency=False,
        facial_adjacency_groups=False,
        is_conforming=None,
        skip_element_orientation_test=True,
    )
    discr = Discretization(
        actx, mesh, GaussLegendreTensorProductGroupFactory(q_order - 1)
    )

    local_perm = _local_axis_reversal_perm(dim, q_order)
    return discr, local_perm


def _boxtree_and_perms_from_discretization(
    actx: PyOpenCLArrayContext,
    discr: Discretization,
) -> tuple[BoxTree, int, np.ndarray, np.ndarray]:
    """Reconstruct a :class:`~volumential.mesh.tree.BoxTree` and DOF maps."""
    dim = int(discr.ambient_dim)
    if discr.dim != dim:
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a volume "
            f"discretization (discr.dim == discr.ambient_dim), got dim={discr.dim}, "
            f"ambient_dim={dim}"
        )
    if dim not in (1, 2, 3):
        raise ValueError(f"VolumePotentialSource supports 1 <= dim <= 3, got {dim}")
    if not discr.groups:
        raise ValueError("discr has no element groups")

    q_orders: set[int] = set()
    el_mins_list: list[np.ndarray] = []
    el_maxs_list: list[np.ndarray] = []
    for grp in discr.groups:
        if not isinstance(grp, GaussLegendreTensorProductElementGroup):
            raise TypeError(
                "VolumePotentialSource.from_discretization requires "
                "GaussLegendreTensorProductElementGroup elements, got "
                f"{type(grp).__name__}"
            )
        q_orders.add(int(grp.order) + 1)
        meg_nodes = np.asarray(grp.mesh_el_group.nodes, dtype=np.float64)
        el_mins_list.append(np.min(meg_nodes, axis=2))
        el_maxs_list.append(np.max(meg_nodes, axis=2))

    if len(q_orders) != 1:
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a uniform "
            f"quadrature order across groups, got {sorted(q_orders)}"
        )
    q_order = next(iter(q_orders))

    el_mins = np.concatenate(el_mins_list, axis=1)
    el_maxs = np.concatenate(el_maxs_list, axis=1)
    el_extents = el_maxs - el_mins
    n_elements = int(el_mins.shape[1])
    if n_elements == 0:
        raise ValueError("discr has no elements")

    root_min = np.min(el_mins, axis=1)
    root_max = np.max(el_maxs, axis=1)
    root_spans = root_max - root_min
    root_extent = float(np.max(root_spans))
    if root_extent <= 0.0:
        raise ValueError("discr has degenerate bounding box")
    if not np.allclose(
        root_spans, root_extent, rtol=1e-11, atol=1e-12 * root_extent
    ):
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a cubic "
            f"(equal-extent) root domain, got spans {root_spans.tolist()}"
        )

    leaf_keys: list[tuple[int, tuple[int, ...]]] = []
    key_to_el: dict[tuple[int, tuple[int, ...]], int] = {}
    volume_sum = 0.0
    for iel in range(n_elements):
        ext = el_extents[:, iel]
        h = float(np.mean(ext))
        if h <= 0.0 or not np.allclose(
            ext, h, rtol=1e-11, atol=1e-12 * root_extent
        ):
            raise ValueError(
                f"element {iel} is not an axis-aligned hypercube: "
                f"extents={ext.tolist()}"
            )
        level_f = math.log2(root_extent / h)
        level = round(level_f)
        if level < 0 or abs(level_f - level) > 1e-9:
            raise ValueError(
                f"element {iel} extent {h:g} is not a dyadic fraction of "
                f"root_extent {root_extent:g}"
            )
        center = 0.5 * (el_mins[:, iel] + el_maxs[:, iel])
        gidx_f = (center - root_min) / h - 0.5
        gidx_r = np.rint(gidx_f)
        if not np.allclose(gidx_f, gidx_r, atol=1e-8):
            raise ValueError(
                f"element {iel} center {center.tolist()} does not align with "
                "a dyadic boxtree grid"
            )
        key = (int(level), tuple(int(v) for v in gidx_r.tolist()))
        if key in key_to_el:
            raise ValueError(f"duplicate dyadic box key {key} in discretization")
        key_to_el[key] = iel
        leaf_keys.append(key)
        volume_sum += 2.0 ** (-dim * level)

    if not math.isclose(volume_sum, 1.0, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(
            "discr elements do not form a complete partition of the root box "
            f"(covered fraction={volume_sum:.12g})"
        )

    boxtree = BoxTree()
    boxtree.generate_uniform_boxtree(
        actx.queue,
        nlevels=1,
        root_extent=root_extent,
        root_vertex=root_min.astype(np.float64),
    )
    boxtree._tree = _tree_of_boxes_from_leaf_keys(boxtree._tree, leaf_keys)
    boxtree._sync_device_views()

    if boxtree.n_active_boxes != n_elements:
        raise ValueError(
            "discr elements are not 2:1 level-restricted: enforcing 2:1 balance "
            f"changed leaf count from {n_elements} to {boxtree.n_active_boxes}"
        )

    tob = boxtree._tree
    leaves = np.asarray(tob.leaf_boxes, dtype=np.int64)
    levels = np.asarray(tob.box_levels[leaves], dtype=np.int64)
    centers = np.asarray(tob.box_centers[:, leaves], dtype=np.float64)
    extents = root_extent * np.exp2(-levels.astype(np.float64))

    leaf_to_el = np.empty(n_elements, dtype=np.int32)
    for l_idx in range(n_elements):
        lv = int(levels[l_idx])
        gidx = tuple(
            int(v)
            for v in np.rint(
                (centers[:, l_idx] - root_min) / extents[l_idx] - 0.5
            ).tolist()
        )
        key = (lv, gidx)
        if key not in key_to_el:
            raise ValueError(
                f"reconstructed boxtree leaf {key} not present in discretization"
            )
        leaf_to_el[l_idx] = key_to_el[key]

    n_q = q_order**dim
    local_perm = _local_axis_reversal_perm(dim, q_order)
    dof_to_boxtree = np.ascontiguousarray(
        (leaf_to_el[:, None] * n_q + local_perm[None, :]).ravel(),
        dtype=np.int32,
    )

    quad = QuadratureOnBoxTree(
        boxtree, mp.LegendreGaussQuadrature(q_order - 1, force_dim_axis=True)
    )
    q_points_host = quad.get_q_points_host()
    discr_nodes_flat = np.stack(
        [
            actx.to_numpy(flatten(coord, actx, leaf_class=None))
            for coord in discr.nodes()
        ],
        axis=-1,
    )
    max_diff = float(
        np.max(np.abs(discr_nodes_flat[dof_to_boxtree] - q_points_host))
    )
    if max_diff > 1e-11 * max(1.0, root_extent):
        # Fallback for elements with non-standard local axis orientation:
        # match each box's local DOFs by coordinate proximity.
        dof_to_boxtree = np.empty(n_elements * n_q, dtype=np.int32)
        for l_idx in range(n_elements):
            iel = int(leaf_to_el[l_idx])
            src_slice = discr_nodes_flat[iel * n_q : (iel + 1) * n_q]
            ref_slice = q_points_host[l_idx * n_q : (l_idx + 1) * n_q]
            dists = np.linalg.norm(
                ref_slice[:, None, :] - src_slice[None, :, :], axis=-1
            )
            matched = np.argmin(dists, axis=1)
            if (
                len(np.unique(matched)) != n_q
                or float(np.max(np.min(dists, axis=1)))
                > 1e-11 * max(1.0, root_extent)
            ):
                raise ValueError(
                    "discr Gauss-Legendre nodes do not coincide with boxtree "
                    f"quadrature nodes on element {iel}"
                )
            dof_to_boxtree[l_idx * n_q : (l_idx + 1) * n_q] = (
                iel * n_q + matched.astype(np.int32)
            )

    boxtree_to_dof = np.empty_like(dof_to_boxtree)
    boxtree_to_dof[dof_to_boxtree] = np.arange(len(dof_to_boxtree), dtype=np.int32)
    return boxtree, q_order, dof_to_boxtree, np.ascontiguousarray(boxtree_to_dof)


# }}}


# {{{ Kernel classification helpers


def _scalar_kernel_arg_value(val: Any) -> Any:
    """Convert a scalar array/number kernel argument to a Python scalar."""
    if isinstance(val, cla.Array):
        arr = val.get()
        return arr.item() if arr.ndim == 0 or arr.size == 1 else arr
    if isinstance(val, np.ndarray):
        return val.item() if val.ndim == 0 or val.size == 1 else val
    return val


def _freeze_cache_key_value(val: Any) -> Hashable:
    """Return a hashable representation of a scalar or tuple kernel argument."""
    scalar = _scalar_kernel_arg_value(val)
    if isinstance(scalar, (int, float, complex, str, bytes, bool, type(None))):
        return scalar
    if isinstance(scalar, np.generic):
        return scalar.item()
    return (type(scalar).__name__, id(scalar))


def _generic_table_cache_name(
    knl: Kernel,
    scalar_args: Mapping[str, Any],
) -> str:
    """Return a deterministic cache name for an arbitrary :mod:`sumpy` kernel."""
    base = repr(knl)
    if not scalar_args:
        return base
    params = ",".join(
        f"{name}={_freeze_cache_key_value(val)!r}"
        for name, val in sorted(scalar_args.items())
    )
    return f"{base}[{params}]"


def _classify_sumpy_kernel(
    knl: Kernel,
) -> tuple[str | None, int, str | None]:
    """Return ``(family, dim, deriv_tag)`` for a :mod:`sumpy` kernel.

    ``family`` is ``"Laplace"``, ``"Helmholtz"``, ``"Yukawa"``, or
    ``"Biharmonic"`` for built-in fast paths, and ``None`` for any other
    :mod:`sumpy` kernel.  The table of such a kernel comes from the table
    manager's automatic builder, by a recipe where it has one and by Duffy
    quadrature otherwise.
    ``deriv_tag`` is ``None`` for undifferentiated kernels, ``"Dx"``/``"Dy"``/
    ``"Dz"`` for first-order target derivatives, or ``"SrcDx"``/``"SrcDy"``/
    ``"SrcDz"`` for first-order source derivatives.
    """
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        BiharmonicKernel,
        HelmholtzKernel,
        LaplaceKernel,
        YukawaKernel,
    )

    deriv_tag: str | None = None
    inner = knl
    if isinstance(inner, AxisTargetDerivative):
        deriv_tag = _AXIS_SUFFIXES[int(inner.axis)]
        inner = inner.inner_kernel
    elif isinstance(inner, AxisSourceDerivative):
        deriv_tag = f"Src{_AXIS_SUFFIXES[int(inner.axis)]}"
        inner = inner.inner_kernel

    for cls_t, name in (
        (LaplaceKernel, "Laplace"),
        (HelmholtzKernel, "Helmholtz"),
        (YukawaKernel, "Yukawa"),
        (BiharmonicKernel, "Biharmonic"),
    ):
        if isinstance(inner, cls_t):
            return name, int(inner.dim), deriv_tag
    return None, int(knl.dim), deriv_tag


def _to_dmk_kernel(
    knl: Kernel,
    kernel_args: Mapping[str, Any],
):
    """Convert an undifferentiated :mod:`sumpy` kernel to a DMK kernel."""
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel, YukawaKernel

    from volumential.dmk.kernels import (
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(knl, LaplaceKernel):
        return LaplaceDMKKernel(int(knl.dim))
    if isinstance(knl, HelmholtzKernel):
        k_val = _scalar_kernel_arg_value(kernel_args[knl.helmholtz_k_name])
        k_c = complex(k_val)
        if not (math.isfinite(k_c.real) and math.isfinite(k_c.imag)):
            raise ValueError(
                "HelmholtzDMKKernel requires a finite real positive "
                f"wavenumber k; got k={k_val!r}."
            )
        if k_c.imag != 0.0:
            raise ValueError(
                "HelmholtzDMKKernel only supports real positive wavenumbers "
                f"(zero imaginary part); got k={k_val!r}."
            )
        return HelmholtzDMKKernel(int(knl.dim), k=float(k_c.real))
    if isinstance(knl, YukawaKernel):
        lam_val = _scalar_kernel_arg_value(kernel_args[knl.yukawa_lambda_name])
        return YukawaDMKKernel(int(knl.dim), lam=float(np.real(lam_val)))
    raise ValueError(
        f"DMK backend supports scalar Laplace, Helmholtz, and Yukawa kernels "
        f"(got {knl!r})."
    )


# }}}


# {{{ Cached target routing metadata


@dataclass(frozen=True)
class _TargetRoutingEntry:
    """Cached classification and AreaQuery data for a non-self target geometry."""

    n_targets: int
    in_box_indices: np.ndarray
    out_box_indices: np.ndarray
    in_box_indices_dev: cla.Array | None
    out_box_indices_dev: cla.Array | None
    in_box_coords_dev: Any
    out_box_coords_dev: Any
    area_starts_dev: Any
    area_lists_dev: Any
    near_boundary_out_box: bool
    min_out_dist: float


# }}}


# {{{ VolumePotentialSource


class VolumePotentialSource(LayerPotentialSourceBase):
    """First-class :mod:`pytential` potential source for Volumential box meshes.

    Subclasses :class:`pytential.source.LayerPotentialSourceBase` and exposes a
    vertex-free tensor-product :class:`meshmode.discretization.Discretization`
    as ``density_discr`` whose Gauss-Legendre nodes coincide with the
    underlying :class:`~volumential.mesh.tree.BoxTree` quadrature points up to
    an exact local axis-reversal permutation (:meth:`boxtree_from_dof` /
    :meth:`dof_from_boxtree`).

    Parameters
    ----------
    actx:
        :class:`~arraycontext.PyOpenCLArrayContext` owning the OpenCL queue.
    boxtree:
        Uniform or 2:1-balanced adaptive :class:`~volumential.mesh.tree.BoxTree`.
    q_order:
        Number of 1D Gauss-Legendre quadrature nodes per box axis (``>= 1``).
    backend:
        Volume evaluator backend: ``"auto"`` (default), ``"sumpy"``,
        ``"fmmlib"``, ``"flatiron"``, ``"dmk"``, ``"box_dmk"``,
        ``"pydmk"`` (alias ``"flatiron_pdmk"``), or ``"flatiron_bdmk"``
        (alias ``"bdmk"``).
    fmm_level_to_order:
        Optional callable ``(kernel, kernel_args, tree, level) -> int``
        controlling the multipole/local expansion order for FMM backends.
    fmm_order:
        Optional constant integer FMM expansion order (mutually exclusive with
        *fmm_level_to_order*).
    pde_conforming:
        Optional PDE-conforming leaf acceleration setting forwarded to Sumpy /
        FMMLib wranglers (``None`` defaults to ``"auto"``).
    table_manager:
        Optional :class:`~volumential.tables.cache.NearFieldInteractionTableManager`
        used to fetch or cache near-field interaction tables.
    near_field_table:
        Optional prebuilt
        :class:`~volumential.tables.table.NearFieldInteractionTable`
        (or list / dict thereof) bypassing automatic table resolution.
    table_cache_path:
        Optional SQLite cache path used when *table_manager* is not provided.
    build_config:
        Optional :class:`~volumential.tables.table.DuffyBuildConfig` for
        on-demand near-field table assembly.
    dmk_eps:
        Target accuracy tolerance for ``"dmk"``, ``"box_dmk"``, ``"pydmk"`` /
        ``"flatiron_pdmk"``, and ``"flatiron_bdmk"`` / ``"bdmk"`` backends
        (default ``1e-9``).
    extra_kwargs:
        Optional dictionary of extra backend-specific keyword arguments.
    """

    def __init__(
        self,
        actx: PyOpenCLArrayContext,
        boxtree: BoxTree,
        q_order: int,
        *,
        backend: str = "auto",
        fmm_level_to_order: Callable[..., int] | None = None,
        fmm_order: int | None = None,
        pde_conforming: Any = None,
        table_manager: NearFieldInteractionTableManager | None = None,
        near_field_table: Any = None,
        table_cache_path: str | os.PathLike[str] | None = None,
        build_config: DuffyBuildConfig | None = None,
        dmk_eps: float | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
        _discr: Discretization | None = None,
        _dof_to_boxtree: np.ndarray | None = None,
        _boxtree_to_dof: np.ndarray | None = None,
        _perm_state: tuple[Any, ...] | None = None,
        _snapshot_boxtree: bool = True,
    ) -> None:
        if backend not in _SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unknown backend {backend!r}; expected one of "
                f"{sorted(_SUPPORTED_BACKENDS)}"
            )
        if fmm_order is not None and fmm_level_to_order is not None:
            raise TypeError(
                "may not specify both fmm_order and fmm_level_to_order"
            )
        if q_order < 1:
            raise ValueError(f"q_order must be >= 1, got {q_order}")

        dmk_eps_explicit = dmk_eps is not None
        dmk_eps_val = float(_DEFAULT_DMK_EPS if dmk_eps is None else dmk_eps)
        if not math.isfinite(dmk_eps_val) or dmk_eps_val <= 0.0:
            raise ValueError(
                f"dmk_eps must be finite and positive, got {dmk_eps!r}"
            )
        if backend in ("flatiron_bdmk", "bdmk") and (
            dmk_eps_val < 8e-13 or dmk_eps_val >= 1.0
        ):
            raise ValueError(
                f"backend={backend!r} requires dmk_eps in [8e-13, 1.0), "
                f"got {dmk_eps_val!r}"
            )

        if (
            fmm_order is not None or fmm_level_to_order is not None
        ) and backend not in _FMM_ORDER_BACKENDS:
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) ignores "
                "fmm_order / fmm_level_to_order; control accuracy via dmk_eps "
                "instead.",
                UserWarning,
                stacklevel=2,
            )
        if dmk_eps_explicit and backend not in _DMK_EPS_BACKENDS:
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) ignores dmk_eps; "
                "control FMM accuracy via fmm_order / fmm_level_to_order "
                "instead.",
                UserWarning,
                stacklevel=2,
            )

        self._actx = actx
        self._boxtree = boxtree.copy() if _snapshot_boxtree else boxtree
        self._q_order = int(q_order)
        self._backend = backend
        self._fmm_order = fmm_order
        if fmm_level_to_order is not None:
            self._fmm_level_to_order = fmm_level_to_order
        elif fmm_order is not None:
            order_int = int(fmm_order)
            self._fmm_level_to_order = (
                lambda kernel, kernel_args, tree, level, _o=order_int: _o
            )
        else:
            default_order = min(16, max(10, 2 * self._q_order + 4))
            self._fmm_level_to_order = (
                lambda kernel, kernel_args, tree, level, _o=default_order: _o
            )

        self._pde_conforming = pde_conforming
        self._table_manager = table_manager
        self._near_field_table = near_field_table
        self._table_cache_path = (
            os.fspath(table_cache_path) if table_cache_path is not None else None
        )
        self._build_config = build_config
        self._dmk_eps = dmk_eps_val
        self._extra_kwargs: dict[str, Any] = (
            dict(extra_kwargs) if extra_kwargs is not None else {}
        )
        unknown_extra = sorted(
            set(self._extra_kwargs) - _BACKEND_EXTRA_KWARGS[backend]
        )
        if unknown_extra:
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) does not use "
                f"extra_kwargs keys {unknown_extra}; they will be ignored.",
                UserWarning,
                stacklevel=2,
            )

        def _init_perm(
            perm: np.ndarray,
        ) -> tuple[bool, cla.Array | None, cla.Array | None, cla.Array | None]:
            leaf_map, local_p, ok = _factor_leaf_permutation(
                perm, self._n_leaves, self._n_q
            )
            if ok:
                assert local_p is not None
                return (
                    True,
                    None
                    if leaf_map is None
                    else cla.to_device(actx.queue, leaf_map),
                    cla.to_device(actx.queue, local_p),
                    None,
                )
            return False, None, None, cla.to_device(actx.queue, perm)

        if _discr is None:
            discr, local_perm = _build_discretization_from_boxtree(
                actx, self._boxtree, self._q_order
            )
            super().__init__(discr)
            self._n_leaves = int(self._boxtree.n_active_boxes)
            self._n_q = int(self._q_order**self.ambient_dim)
            local_perm_dev = cla.to_device(actx.queue, local_perm)
            self._dof_to_boxtree_host = self._boxtree_to_dof_host = None
            self._dof_to_boxtree_dev = self._boxtree_to_dof_dev = None
            self._d2b_factored = self._b2d_factored = True
            self._d2b_leaf_map_dev = self._b2d_leaf_map_dev = None
            self._d2b_local_perm_dev = self._b2d_local_perm_dev = local_perm_dev
        elif _perm_state is not None:
            super().__init__(_discr)
            self._n_leaves = int(self._boxtree.n_active_boxes)
            self._n_q = int(self._q_order**self.ambient_dim)
            (
                self._dof_to_boxtree_host,
                self._boxtree_to_dof_host,
                self._dof_to_boxtree_dev,
                self._boxtree_to_dof_dev,
                self._d2b_factored,
                self._d2b_leaf_map_dev,
                self._d2b_local_perm_dev,
                self._b2d_factored,
                self._b2d_leaf_map_dev,
                self._b2d_local_perm_dev,
            ) = _perm_state
        else:
            assert _dof_to_boxtree is not None and _boxtree_to_dof is not None
            super().__init__(_discr)
            self._n_leaves = int(self._boxtree.n_active_boxes)
            self._n_q = int(self._q_order**self.ambient_dim)
            self._dof_to_boxtree_host = np.ascontiguousarray(
                _dof_to_boxtree, dtype=np.int32
            )
            self._boxtree_to_dof_host = np.ascontiguousarray(
                _boxtree_to_dof, dtype=np.int32
            )
            (
                self._d2b_factored,
                self._d2b_leaf_map_dev,
                self._d2b_local_perm_dev,
                self._dof_to_boxtree_dev,
            ) = _init_perm(self._dof_to_boxtree_host)
            (
                self._b2d_factored,
                self._b2d_leaf_map_dev,
                self._b2d_local_perm_dev,
                self._boxtree_to_dof_dev,
            ) = _init_perm(self._boxtree_to_dof_host)

        quad_formula = mp.LegendreGaussQuadrature(
            self._q_order - 1, force_dim_axis=True
        )
        self._quadrature = QuadratureOnBoxTree(self._boxtree, quad_formula)
        self._q_points_host = self._quadrature.get_q_points_host()
        self._q_weights_host = self._quadrature.get_q_weights_host()
        self._q_points_dev = obj_array_1d(
            [
                cla.to_device(
                    actx.queue, np.ascontiguousarray(self._q_points_host[:, ax])
                )
                for ax in range(self.ambient_dim)
            ]
        )
        self._q_weights_dev = cla.to_device(
            actx.queue, np.ascontiguousarray(self._q_weights_host)
        )

        self._tree: Any = None
        self._traversal: Any = None
        self._table_cache: dict[tuple[Any, ...], Any] = {}
        self._solver_cache: dict[tuple[Any, ...], Any] = {}
        self._target_routing_cache: dict[
            int, tuple[weakref.ref[Any], _TargetRoutingEntry]
        ] = {}

    # {{{ Classmethod constructors

    @classmethod
    def from_box(
        cls,
        actx: PyOpenCLArrayContext,
        q_order: int,
        nlevels: int,
        bbox: Sequence[tuple[float, float]] | None = None,
        *,
        dim: int | None = None,
        **kwargs: Any,
    ) -> VolumePotentialSource:
        """Create a uniform :class:`VolumePotentialSource` over an axis-aligned box.

        Parameters
        ----------
        actx:
            :class:`~arraycontext.PyOpenCLArrayContext` owning the OpenCL queue.
        q_order:
            1D Gauss-Legendre quadrature order per axis.
        nlevels:
            Number of uniform refinement levels (``nlevels=1`` is a single root
            box; ``nlevels=L`` yields :math:`2^{d(L-1)}` leaf boxes).
        bbox:
            Optional sequence of ``(low, high)`` bounds per axis.  Defaults to
            ``((-0.5, 0.5),) * dim`` with ``dim=2`` if omitted.
        dim:
            Optional spatial dimension when *bbox* is omitted.
        **kwargs:
            Forwarded to :class:`VolumePotentialSource`.
        """
        if bbox is None:
            d = 2 if dim is None else int(dim)
            bbox_seq = tuple((-0.5, 0.5) for _ in range(d))
        else:
            bbox_seq = tuple((float(lo), float(hi)) for lo, hi in bbox)
            if dim is not None and int(dim) != len(bbox_seq):
                raise ValueError(
                    f"dim={dim} does not match len(bbox)={len(bbox_seq)}"
                )

        lows = np.array([lo for lo, _ in bbox_seq], dtype=np.float64)
        highs = np.array([hi for _, hi in bbox_seq], dtype=np.float64)
        spans = highs - lows
        if np.any(spans <= 0.0):
            raise ValueError(f"bbox must have positive extents, got {bbox_seq!r}")
        root_extent = float(np.max(spans))
        if not np.allclose(
            spans, root_extent, rtol=1e-11, atol=1e-12 * root_extent
        ):
            raise ValueError(
                "VolumePotentialSource.from_box requires equal extents along all "
                f"axes, got spans {spans.tolist()}"
            )

        boxtree = BoxTree()
        boxtree.generate_uniform_boxtree(
            actx.queue,
            nlevels=int(nlevels),
            root_extent=root_extent,
            root_vertex=lows,
        )
        return cls(actx, boxtree, q_order, _snapshot_boxtree=False, **kwargs)

    @classmethod
    def from_meshgen(
        cls,
        actx: PyOpenCLArrayContext,
        mesh: MeshGenBase,
        **kwargs: Any,
    ) -> VolumePotentialSource:
        """Wrap an existing :class:`~volumential.mesh.meshgen.MeshGen2D` or
        :class:`~volumential.mesh.meshgen.MeshGen3D` instance.
        """
        if not isinstance(mesh, MeshGenBase):
            raise TypeError(
                f"expected MeshGenBase instance, got {type(mesh).__name__}"
            )
        return cls(actx, mesh.boxtree, mesh.degree, **kwargs)

    @classmethod
    def from_boxtree(
        cls,
        actx: PyOpenCLArrayContext,
        boxtree: BoxTree,
        q_order: int,
        **kwargs: Any,
    ) -> VolumePotentialSource:
        """Wrap an existing uniform or adaptive
        :class:`~volumential.mesh.tree.BoxTree`.
        """
        if not isinstance(boxtree, BoxTree):
            raise TypeError(
                f"expected BoxTree instance, got {type(boxtree).__name__}"
            )
        return cls(actx, boxtree, q_order, **kwargs)

    @classmethod
    def from_discretization(
        cls,
        actx: PyOpenCLArrayContext,
        discr: Discretization,
        **kwargs: Any,
    ) -> VolumePotentialSource:
        """Wrap an existing tensor-product Gauss-Legendre
        :class:`~meshmode.discretization.Discretization`.
        """
        if not isinstance(discr, Discretization):
            raise TypeError(
                f"expected Discretization instance, got {type(discr).__name__}"
            )
        boxtree, q_order, dof_to_boxtree, boxtree_to_dof = (
            _boxtree_and_perms_from_discretization(actx, discr)
        )
        return cls(
            actx,
            boxtree,
            q_order,
            _discr=discr,
            _dof_to_boxtree=dof_to_boxtree,
            _boxtree_to_dof=boxtree_to_dof,
            _snapshot_boxtree=False,
            **kwargs,
        )

    # }}}

    # {{{ Properties and copy

    @property
    def boxtree(self) -> BoxTree:
        """Underlying Volumential :class:`~volumential.mesh.tree.BoxTree`."""
        return self._boxtree

    @property
    def q_order(self) -> int:
        """Number of 1D Gauss-Legendre quadrature nodes per box axis."""
        return self._q_order

    @property
    def backend(self) -> str:
        """Selected volume evaluator backend name."""
        return self._backend

    @property
    def fmm_level_to_order(self) -> Callable[..., int]:
        """Callable returning the FMM expansion order at each tree level."""
        return self._fmm_level_to_order

    @property
    def pde_conforming(self) -> Any:
        """PDE-conforming leaf acceleration setting (``None`` means ``"auto"``)."""
        return self._pde_conforming

    @property
    def table_manager(self) -> NearFieldInteractionTableManager:
        """SQLite near-field interaction table manager."""
        if self._table_manager is None:
            cache_path = self._table_cache_path
            if cache_path is None:
                root_tag = f"{float(self._boxtree.root_extent):.12g}".replace(
                    ".", "p"
                )
                cache_path = os.path.join(
                    _default_table_cache_dir(),
                    f"volumential_source_nft_re{root_tag}.sqlite",
                )
            self._table_manager = NearFieldInteractionTableManager(
                cache_path,
                root_extent=float(self._boxtree.root_extent),
                dtype=self.real_dtype,
                queue=self._actx.queue,
            )
        return self._table_manager

    @property
    def extra_kwargs(self) -> dict[str, Any]:
        """Extra backend-specific keyword arguments."""
        return dict(self._extra_kwargs)

    @property
    def q_points(self) -> Any:
        """Boxtree quadrature nodes on device as a ``(dim,)`` object array."""
        return self._q_points_dev

    @property
    def q_weights(self) -> cla.Array:
        """Boxtree quadrature weights on device in boxtree user order."""
        return self._q_weights_dev

    def _ensure_tree(self) -> Any:
        """Lazily build and cache only the :mod:`boxtree` particle tree."""
        if self._tree is None:
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )

            bt_actx = BoxtreePyOpenCLArrayContext(self._actx.queue)
            self._tree = build_particle_tree_from_box_tree(
                bt_actx, self._boxtree, self._q_points_host
            )
        return self._tree

    def _ensure_traversal(self) -> Any:
        """Lazily build and cache the :mod:`boxtree` FMM traversal."""
        if self._traversal is None:
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )
            from boxtree.traversal import FMMTraversalBuilder

            tree = self._ensure_tree()
            bt_actx = BoxtreePyOpenCLArrayContext(self._actx.queue)
            self._traversal, _ = FMMTraversalBuilder(bt_actx)(bt_actx, tree)
        return self._traversal

    def _ensure_tree_and_traversal(self) -> tuple[Any, Any]:
        """Lazily build and cache the :mod:`boxtree` particle tree and traversal."""
        return self._ensure_tree(), self._ensure_traversal()

    @property
    def tree(self) -> Any:
        """Particle :class:`boxtree.Tree` whose leaves match :attr:`boxtree`."""
        return self._ensure_tree()

    @property
    def traversal(self) -> Any:
        """:class:`boxtree.traversal.FMMTraversalInfo` for :attr:`tree`."""
        return self._ensure_traversal()

    def copy(
        self,
        *,
        density_discr: Discretization | None = None,
        backend: str | None = None,
        fmm_level_to_order: Callable[..., int] | None = None,
        fmm_order: int | None = None,
        pde_conforming: Any = ...,
        table_manager: NearFieldInteractionTableManager | None = None,
        near_field_table: Any = ...,
        table_cache_path: str | os.PathLike[str] | None = None,
        build_config: DuffyBuildConfig | None = None,
        dmk_eps: float | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
    ) -> VolumePotentialSource:
        """Return a shallow copy of this source with optional parameter overrides."""
        target_backend = self._backend if backend is None else backend
        resolved_l2o, resolved_order = fmm_level_to_order, fmm_order
        if (
            resolved_l2o is None
            and resolved_order is None
            and target_backend in _FMM_ORDER_BACKENDS
        ):
            if self._fmm_order is not None:
                resolved_order = self._fmm_order
            else:
                resolved_l2o = self._fmm_level_to_order

        common_kwargs: dict[str, Any] = {
            "backend": target_backend,
            "fmm_level_to_order": resolved_l2o,
            "fmm_order": resolved_order,
            "pde_conforming": (
                self._pde_conforming if pde_conforming is ... else pde_conforming
            ),
            "table_manager": (
                self._table_manager if table_manager is None else table_manager
            ),
            "near_field_table": (
                self._near_field_table
                if near_field_table is ...
                else near_field_table
            ),
            "table_cache_path": (
                self._table_cache_path
                if table_cache_path is None
                else table_cache_path
            ),
            "build_config": (
                self._build_config if build_config is None else build_config
            ),
            "dmk_eps": (
                dmk_eps
                if dmk_eps is not None
                else (
                    self._dmk_eps if target_backend in _DMK_EPS_BACKENDS else None
                )
            ),
            "extra_kwargs": (
                self._extra_kwargs if extra_kwargs is None else extra_kwargs
            ),
        }
        if density_discr is not None and density_discr is not self.density_discr:
            return type(self).from_discretization(
                self._actx, density_discr, **common_kwargs
            )

        return type(self)(
            self._actx,
            self._boxtree,
            self._q_order,
            _discr=self.density_discr,
            _perm_state=(
                self._dof_to_boxtree_host,
                self._boxtree_to_dof_host,
                self._dof_to_boxtree_dev,
                self._boxtree_to_dof_dev,
                self._d2b_factored,
                self._d2b_leaf_map_dev,
                self._d2b_local_perm_dev,
                self._b2d_factored,
                self._b2d_leaf_map_dev,
                self._b2d_local_perm_dev,
            ),
            _snapshot_boxtree=False,
            **common_kwargs,
        )

    # }}}

    # {{{ O(N) DOF <-> BoxTree local axis-reversal conversion

    def boxtree_from_dof(
        self,
        actx: PyOpenCLArrayContext,
        dof_ary: Any,
    ) -> cla.Array:
        """Map a :class:`~meshmode.dof_array.DOFArray` (or scalar/flat array)
        on ``density_discr`` into Volumential's boxtree C-order layout.
        """
        queue = actx.queue
        from arraycontext.typing import is_scalar_like

        if is_scalar_like(dof_ary):
            scalar_val = _scalar_kernel_arg_value(dof_ary)
            dt = (
                self.complex_dtype
                if isinstance(scalar_val, (complex, np.complexfloating))
                else self.real_dtype
            )
            arr = cla.empty(queue, self.ndofs, dtype=dt)
            arr.fill(scalar_val, queue=queue)
            return arr

        flat = flatten(dof_ary, actx)
        if not isinstance(flat, cla.Array):
            flat = cla.to_device(queue, np.ascontiguousarray(flat))
        elif not flat.flags.c_contiguous:
            flat = flat.copy(queue=queue)
        if flat.size != self.ndofs:
            raise ValueError(
                f"Expected {self.ndofs} DOFs for VolumePotentialSource, "
                f"got {flat.size}"
            )
        if self._d2b_factored:
            assert self._d2b_local_perm_dev is not None
            out_2d, _ = permute_leaf_dofs(
                queue,
                flat.reshape(self._n_leaves, self._n_q),
                self._d2b_local_perm_dev,
                leaf_map_dev=self._d2b_leaf_map_dev,
            )
            return out_2d.ravel()
        assert self._dof_to_boxtree_dev is not None
        return cla.take(flat.ravel(), self._dof_to_boxtree_dev, queue=queue)

    def dof_from_boxtree(
        self,
        actx: PyOpenCLArrayContext,
        ary: Any,
    ) -> Any:
        """Map a 1D array in Volumential's boxtree C-order layout onto a
        :class:`~meshmode.dof_array.DOFArray` on ``density_discr``.
        """
        queue = actx.queue
        dev_ary = to_device(queue, ary, contiguous=True)
        if dev_ary.size != self.ndofs:
            raise ValueError(
                f"Expected {self.ndofs} boxtree entries, got {dev_ary.size}"
            )
        if self._b2d_factored:
            assert self._b2d_local_perm_dev is not None
            flat_dof_2d, _ = permute_leaf_dofs(
                queue,
                dev_ary.reshape(self._n_leaves, self._n_q),
                self._b2d_local_perm_dev,
                leaf_map_dev=self._b2d_leaf_map_dev,
            )
            flat_dof = flat_dof_2d.ravel()
        else:
            assert self._boxtree_to_dof_dev is not None
            flat_dof = cla.take(
                dev_ary.ravel(), self._boxtree_to_dof_dev, queue=queue
            )
        return self._unflatten_flat_dof(actx, self.density_discr, flat_dof)

    # }}}

    # {{{ NumPy / DOFArray convenience helpers

    def nodes_numpy(
        self,
        actx: PyOpenCLArrayContext | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Return host quadrature node coordinates in ``density_discr`` DOF order.

        Parameters
        ----------
        actx:
            Optional :class:`~arraycontext.PyOpenCLArrayContext`.  Defaults to
            the array context supplied when this source was constructed.

        Returns
        -------
        tuple[numpy.ndarray, ...]
            A ``dim``-tuple of 1D NumPy arrays ``(x, y, ...)``, each of length
            ``ndofs``, aligned with :meth:`dof_from_numpy` and
            :meth:`to_numpy`.
        """
        ctx = self._actx if actx is None else actx
        nodes = self.density_discr.nodes()
        return tuple(
            np.asarray(ctx.to_numpy(flatten(coord, ctx))) for coord in nodes
        )

    def dof_from_numpy(
        self,
        arr: Any,
        actx: PyOpenCLArrayContext | None = None,
    ) -> Any:
        """Upload a NumPy array as a ``DOFArray`` on ``density_discr``.

        Parameters
        ----------
        arr:
            Array-like of length ``ndofs`` (1D flat or shaped like the
            discretization element group) in ``density_discr`` DOF order, or an
            object array of such component arrays.
        actx:
            Optional :class:`~arraycontext.PyOpenCLArrayContext`.  Defaults to
            the array context supplied when this source was constructed.

        Returns
        -------
        meshmode.dof_array.DOFArray | numpy.ndarray
            A :class:`~meshmode.dof_array.DOFArray` on ``density_discr`` (or a
            matching object array of ``DOFArray`` components).
        """

        ctx = self._actx if actx is None else actx
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            out = np.empty(arr.shape, dtype=object)
            for idx, comp in enumerate(arr.flat):
                out.flat[idx] = self.dof_from_numpy(comp, actx=ctx)
            return out

        np_arr = np.asarray(arr)
        if np_arr.size != self.ndofs:
            raise ValueError(
                f"Expected {self.ndofs} entries for VolumePotentialSource, "
                f"got shape {np_arr.shape} ({np_arr.size} entries)"
            )
        dev_flat = cla.to_device(ctx.queue, np.ascontiguousarray(np_arr.ravel()))
        return self._unflatten_flat_dof(ctx, self.density_discr, dev_flat)

    def to_numpy(
        self,
        dof: Any,
        actx: PyOpenCLArrayContext | None = None,
    ) -> np.ndarray:
        """Convert a ``DOFArray``, device array, or component array to NumPy.

        Parameters
        ----------
        dof:
            A :class:`~meshmode.dof_array.DOFArray` on ``density_discr``, a
            :class:`pyopencl.array.Array`, a NumPy array, or an object array of
            field components (such as a gradient).
        actx:
            Optional :class:`~arraycontext.PyOpenCLArrayContext`.  Defaults to
            the array context supplied when this source was constructed.

        Returns
        -------
        numpy.ndarray
            1D NumPy array of length ``ndofs`` for scalar inputs, or shape
            ``(*dof.shape, ndofs)`` for object-array inputs.
        """
        ctx = self._actx if actx is None else actx
        if isinstance(dof, np.ndarray) and dof.dtype == object:
            comps = [self.to_numpy(comp, actx=ctx) for comp in dof.flat]
            return np.stack(comps, axis=0).reshape((*dof.shape, -1))
        if isinstance(dof, cla.Array):
            return np.asarray(dof.get(ctx.queue)).ravel()
        if isinstance(dof, np.ndarray):
            return np.asarray(dof).ravel()
        return np.asarray(ctx.to_numpy(flatten(dof, ctx))).ravel()

    def evaluate(
        self,
        kernel: Kernel,
        density: Any,
        *,
        actx: PyOpenCLArrayContext | None = None,
        to_numpy: bool = False,
        **kernel_kwargs: Any,
    ) -> Any:
        """Evaluate the volume potential :math:`V_G[f]` on ``density_discr``.

        Convenience wrapper around :func:`pytential.bind` and :func:`V` that
        accepts a :class:`~meshmode.dof_array.DOFArray`, a device
        :class:`pyopencl.array.Array` (in ``density_discr`` DOF order), or a
        NumPy array, and returns a :class:`~meshmode.dof_array.DOFArray` by
        default (or a flat NumPy array when ``to_numpy=True``).

        Parameters
        ----------
        kernel:
            Free-space ``sumpy.kernel.Kernel`` (for example
            ``LaplaceKernel(2)``, ``HelmholtzKernel(2)``, or
            ``YukawaKernel(3)``).
        density:
            Source density as a :class:`~meshmode.dof_array.DOFArray`,
            :class:`pyopencl.array.Array`, or NumPy array-like of length
            ``ndofs`` (in ``density_discr`` DOF order).
        actx:
            Optional :class:`~arraycontext.PyOpenCLArrayContext`.  Defaults to
            the array context supplied when this source was constructed.
        to_numpy:
            If ``True``, convert the evaluated potential to a flat NumPy array
            via :meth:`to_numpy`.  Defaults to ``False``, returning a
            :class:`~meshmode.dof_array.DOFArray`.
        **kernel_kwargs:
            Scalar kernel parameters forwarded to :func:`V` and
            :func:`pytential.bind` (for example ``k=5.0`` or ``lam=2.0``).

        Returns
        -------
        meshmode.dof_array.DOFArray | numpy.ndarray
            Evaluated volume potential on ``density_discr``.
        """
        from meshmode.dof_array import DOFArray
        from pytential import bind, sym

        ctx = self._actx if actx is None else actx
        if isinstance(density, DOFArray):
            density_dof = density
        elif isinstance(density, cla.Array):
            if density.size != self.ndofs:
                raise ValueError(
                    f"Expected {self.ndofs} entries for VolumePotentialSource, "
                    f"got shape {density.shape} ({density.size} entries)"
                )
            dev_contig = (
                density
                if density.flags.c_contiguous
                else density.copy(queue=ctx.queue)
            )
            density_dof = self._unflatten_flat_dof(
                ctx, self.density_discr, dev_contig
            )
        else:
            density_dof = self.dof_from_numpy(density, actx=ctx)

        sym_kernel_args = {name: sym.var(name) for name in kernel_kwargs}
        expr = V(kernel, sym.var("_vol_density"), **sym_kernel_args)
        result = bind(self, expr)(
            ctx, _vol_density=density_dof, **kernel_kwargs
        )
        if to_numpy:
            return self.to_numpy(result, actx=ctx)
        return result

    # }}}

    # {{{ pytential LayerPotentialSourceBase protocol

    @override
    def op_group_features(self, expr: IntG) -> tuple[Hashable, ...]:
        """Group volume operators sharing source, densities, and base kernel."""
        from pytential.utils import sort_arrays_together

        return (
            expr.source,
            *sort_arrays_together(expr.source_kernels, expr.densities, key=str),
            expr.target_kernel.get_base_kernel(),
        )

    @override
    def preprocess_optemplate(
        self,
        name: Hashable,
        discretizations: GeometryCollection,
        expr: Any,
    ) -> Any:
        """Preprocess only :class:`~pytential.symbolic.primitives.IntG` nodes
        whose source geometry matches *name*.
        """
        return VolumePotentialPreprocessor(name, discretizations)(expr)

    def cost_model_compute_potential_insn(
        self,
        actx: PyOpenCLArrayContext,
        insn: ComputePotential,
        bound_expr: BoundExpression[Any],
        evaluate: Any,
        calibration_params: dict[str, float],
        per_box: bool,
    ) -> Any:
        """Cost modeling is not implemented for :class:`VolumePotentialSource`."""
        raise NotImplementedError(
            "cost_model_compute_potential_insn is not implemented for "
            "VolumePotentialSource"
        )

    # }}}

    # {{{ Near-field table resolution

    def _active_leaf_level_range(self) -> tuple[int, int]:
        """Return ``(min_leaf_level, max_leaf_level)`` of :attr:`boxtree`."""
        tob = self._boxtree._tree
        leaf_levels = np.asarray(tob.box_levels[tob.leaf_boxes], dtype=np.int64)
        return int(np.min(leaf_levels)), int(np.max(leaf_levels))

    def _get_level_tables(
        self, fetch_level: Callable[[int], NearFieldInteractionTable]
    ) -> NearFieldInteractionTable | list[NearFieldInteractionTable]:
        """Fetch near-field tables across all active leaf levels."""
        min_lev, max_lev = self._active_leaf_level_range()
        tables = [fetch_level(lev) for lev in range(min_lev, max_lev + 1)]
        return tables[0] if len(tables) == 1 else tables

    def _get_table_for_kernel(
        self,
        knl: Kernel,
        kernel_args: Mapping[str, Any],
        queue: cl.CommandQueue,
    ) -> NearFieldInteractionTable | list[NearFieldInteractionTable]:
        """Fetch or build the near-field interaction table(s) for *knl*."""
        if self._near_field_table is not None:
            if isinstance(self._near_field_table, dict):
                kname = repr(knl)
                if kname in self._near_field_table:
                    return self._near_field_table[kname]
            else:
                return self._near_field_table

        family, dim, deriv_tag = _classify_sumpy_kernel(knl)
        if dim != self.ambient_dim:
            raise ValueError(
                f"Kernel dimension {dim} does not match "
                f"source dimension {self.ambient_dim}"
            )

        scalar_args = {
            name: _scalar_kernel_arg_value(val)
            for name, val in kernel_args.items()
        }
        scalar_args_key = tuple(
            (name, _freeze_cache_key_value(val))
            for name, val in sorted(scalar_args.items())
        )
        cache_key = (repr(knl), scalar_args_key)
        if cache_key in self._table_cache:
            return self._table_cache[cache_key]

        table_kwargs: dict[str, Any] = (
            {"build_config": self._build_config}
            if self._build_config is not None
            else {}
        )
        result_tbl: Any

        if family == "Laplace" and deriv_tag in (None, "Dx", "Dy", "Dz"):
            kernel_name = family if deriv_tag is None else f"{family}-{deriv_tag}"
            result_tbl, _ = self.table_manager.get_table(
                dim, kernel_name, self._q_order, source_box_level=0,
                queue=queue, **table_kwargs,
            )
        elif family == "Biharmonic" and deriv_tag in (None, "Dx", "Dy", "Dz"):
            # the source derivatives have a recipe under the generic name below
            kernel_name = family if deriv_tag is None else f"{family}-{deriv_tag}"
            if deriv_tag is not None:
                table_kwargs["dtype"] = np.result_type(
                    self.table_manager.dtype, self.real_dtype)

            def _fetch_biharmonic(lev: int) -> NearFieldInteractionTable:
                mgr = self.table_manager

                def fetch(name: str, **own: Any) -> NearFieldInteractionTable:
                    return mgr.get_table(
                        dim, name, self._q_order, source_box_level=lev,
                        queue=queue, **own, **table_kwargs,
                    )[0]

                try:
                    return fetch(kernel_name)
                except RuntimeError:
                    # A read-only cache without a table that fits the request:
                    # an earlier version stored the derivatives under repr(knl).
                    older_name = _generic_table_cache_name(knl, scalar_args)
                    if deriv_tag is None or not mgr._read_only or (
                        not mgr._record_exists(TableRequest.from_args(
                            dim, older_name, self._q_order, lev))):
                        raise
                    warnings.warn(
                        f"The read-only table cache {mgr.filename} holds no table "
                        f"{kernel_name!r} at level {lev} that fits this request; "
                        "serving the one an earlier version stored as "
                        f"{older_name!r}, built by Duffy quadrature. Open the "
                        "cache writable to build the new one.",
                        RuntimeWarning, stacklevel=2,
                    )
                    return fetch(older_name, sumpy_knl=knl)

            result_tbl = self._get_level_tables(_fetch_biharmonic)
        elif family in ("Helmholtz", "Yukawa") and deriv_tag is None:
            base_knl = knl.get_base_kernel()
            param_name = (
                base_knl.helmholtz_k_name
                if family == "Helmholtz"
                else base_knl.yukawa_lambda_name
            )
            from volumential.tables.windowed_rke import (
                MAX_AUTOMATIC_WINDOWED_ORDER,
                WindowedTable,
                assemble_windowed_table,
            )

            parameter = _extract_windowed_parameter(scalar_args, param_name, family)
            if self._q_order > MAX_AUTOMATIC_WINDOWED_ORDER:
                warnings.warn(
                    f"assembling a windowed {family} table at order "
                    f"{self._q_order}; these tables are measured against "
                    f"references up to order {MAX_AUTOMATIC_WINDOWED_ORDER} only",
                    RuntimeWarning, stacklevel=2,
                )
            rke_cache = self._table_cache_path or os.path.join(
                _default_table_cache_dir(), "volumential_source_windowed_rke.sqlite"
            )
            windowed = WindowedTable(dim, family, parameter)
            result_tbl = self._get_level_tables(
                lambda lev: assemble_windowed_table(
                    rke_cache, windowed, self._q_order,
                    source_box_level=lev,
                    root_extent=float(self._boxtree.root_extent),
                )[0]
            )
        elif family == "Yukawa" and deriv_tag in ("Dx", "Dy", "Dz"):
            param_name = knl.get_base_kernel().yukawa_lambda_name
            param_float = _extract_real_kernel_param(
                scalar_args,
                param_name,
                "Yukawa derivative table assembly",
                "a real screening parameter",
            )
            kernel_name = f"Yukawa-{deriv_tag}"
            table_param_name = (
                self.table_manager.get_sumpy_kernel(dim, kernel_name)
                .get_base_kernel()
                .yukawa_lambda_name
            )
            result_tbl = self._get_level_tables(
                lambda lev: self.table_manager.get_table(
                    dim, kernel_name, self._q_order, source_box_level=lev,
                    queue=queue,
                    kernel_extra_kwargs={table_param_name: param_float},
                    **table_kwargs,
                )[0]
            )
        else:
            from volumential.kernels.symmetry import inferred_scaling_spec

            needs_complex = bool(getattr(knl, "is_complex_valued", False)) or any(
                isinstance(val, (complex, np.complexfloating)) and abs(val.imag) > 0
                for val in scalar_args.values()
            )
            table_dtype = np.result_type(
                self.table_manager.dtype,
                self.complex_dtype if needs_complex else self.real_dtype,
            )
            from volumential.tables.recipes import ordered_tensor_component

            # one table for components (i, j) and (j, i) of a symmetric tensor
            ordered_knl = ordered_tensor_component(knl)
            ordered_key = (repr(ordered_knl), scalar_args_key)

            def _fetch_generic(lev: int) -> NearFieldInteractionTable:
                mgr = self.table_manager
                own_name, name = (
                    _generic_table_cache_name(k, scalar_args)
                    for k in (knl, ordered_knl)
                )
                table_knl = ordered_knl
                if name != own_name:
                    # an earlier version stored each order in its own slot
                    own_stored, stored = (
                        mgr._record_exists(
                            TableRequest.from_args(dim, k, self._q_order, lev))
                        for k in (own_name, name)
                    )
                    if own_stored and not stored:
                        name, table_knl = own_name, knl
                return mgr.get_table(
                    dim, name, self._q_order, sumpy_knl=table_knl,
                    source_box_level=lev, queue=queue, dtype=table_dtype,
                    kernel_extra_kwargs=scalar_args, **table_kwargs,
                )[0]

            if ordered_key in self._table_cache:
                result_tbl = self._table_cache[ordered_key]
            else:
                result_tbl = (
                    _fetch_generic(0)
                    if inferred_scaling_spec(knl) is not None
                    else self._get_level_tables(_fetch_generic)
                )
                self._table_cache[ordered_key] = result_tbl

        self._table_cache[cache_key] = result_tbl
        return result_tbl

    def _build_table_dict(
        self,
        unique_target_kernels: tuple[Kernel, ...],
        kernel_args: Mapping[str, Any],
        queue: cl.CommandQueue,
    ) -> Any:
        """Build the near-field table argument accepted by FPND wranglers."""
        if len(unique_target_kernels) == 1:
            return self._get_table_for_kernel(
                unique_target_kernels[0], kernel_args, queue
            )
        return {
            repr(knl): self._get_table_for_kernel(knl, kernel_args, queue)
            for knl in unique_target_kernels
        }

    # }}}

    # {{{ Volume potential backend evaluation

    def _eval_volume_potentials_boxtree(
        self,
        actx: PyOpenCLArrayContext,
        unique_target_kernels: tuple[Kernel, ...],
        source_kernels: tuple[Kernel, ...],
        densities_boxtree: list[cla.Array],
        kernel_args: Mapping[str, Any],
        output_dtype: np.dtype[Any],
    ) -> list[cla.Array]:
        """Evaluate *unique_target_kernels* at all boxtree nodes in user order."""
        queue = actx.queue
        backend = "sumpy" if self._backend == "auto" else self._backend
        scalar_args = {
            name: _scalar_kernel_arg_value(val)
            for name, val in kernel_args.items()
        }
        scalar_args_key = tuple(
            (name, _freeze_cache_key_value(val))
            for name, val in sorted(scalar_args.items())
        )

        if backend in ("flatiron_bdmk", "bdmk"):
            return self._eval_flatiron_bdmk_backend(
                queue, self._ensure_tree(), unique_target_kernels, source_kernels,
                densities_boxtree, scalar_args, scalar_args_key,
            )

        tree, trav = self._ensure_tree_and_traversal()
        if backend in ("sumpy", "fmmlib"):
            return self._eval_fmm_wrangler_backend(
                backend, queue, trav, unique_target_kernels, source_kernels,
                densities_boxtree, scalar_args, scalar_args_key, output_dtype,
            )

        if len(unique_target_kernels) != 1 or len(densities_boxtree) != 1:
            raise ValueError(
                f"Backend {backend!r} supports a single scalar target kernel and "
                f"single density; got {len(unique_target_kernels)} target kernels "
                f"and {len(densities_boxtree)} densities. "
                "Use backend='sumpy' or backend='auto'."
            )
        knl = unique_target_kernels[0]
        if knl != knl.get_base_kernel():
            raise ValueError(
                f"Backend {backend!r} does not support derivative kernel {knl!r}; "
                "use backend='sumpy' or backend='auto'."
            )
        if backend in ("dmk", "box_dmk", "flatiron", "pydmk", "flatiron_pdmk"):
            return [
                self._eval_scalar_solver_backend(
                    backend, queue, tree, trav, knl, densities_boxtree[0],
                    scalar_args, scalar_args_key,
                )
            ]
        raise ValueError(f"Unsupported backend {backend!r}")

    def _eval_fmm_wrangler_backend(
        self,
        backend: str,
        queue: cl.CommandQueue,
        trav: Any,
        unique_target_kernels: tuple[Kernel, ...],
        source_kernels: tuple[Kernel, ...],
        densities_boxtree: list[cla.Array],
        scalar_args: dict[str, Any],
        scalar_args_key: tuple[tuple[str, Hashable], ...],
        output_dtype: np.dtype[Any],
    ) -> list[cla.Array]:
        """Evaluate volume potentials via Sumpy or FMMLib FPND wrangler."""
        from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler

        cache_key = (
            backend,
            tuple(repr(k) for k in unique_target_kernels),
            tuple(repr(k) for k in source_kernels),
            scalar_args_key,
            np.dtype(output_dtype).str,
        )
        wrangler = self._solver_cache.get(cache_key)
        if wrangler is None:
            nftable = self._build_table_dict(
                unique_target_kernels, scalar_args, queue
            )
            pde_cfg = (
                "auto" if self._pde_conforming is None else self._pde_conforming
            )
            extra_opts = {
                k: self._extra_kwargs[k]
                for k in _BACKEND_EXTRA_KWARGS[backend]
                if k in self._extra_kwargs
            }
            if backend == "sumpy" and any(
                sk != sk.get_base_kernel() for sk in source_kernels
            ):
                extra_opts["source_kernels"] = list(source_kernels)
            wrangler = make_volume_fmm_wrangler(
                queue, trav, unique_target_kernels, nftable, self._q_order,
                fmm_level_to_order=self._fmm_level_to_order, backend=backend,
                dtype=np.dtype(output_dtype), kernel_extra_kwargs=scalar_args,
                pde_conforming=pde_cfg, **extra_opts,
            )
            self._solver_cache[cache_key] = wrangler

        src_funcs = [
            d.astype(output_dtype, queue=queue) if d.dtype != output_dtype else d
            for d in densities_boxtree
        ]
        src_weights = [d * self._q_weights_dev for d in src_funcs]
        raw = drive_volume_fmm(
            trav, wrangler,
            src_weights[0] if len(src_weights) == 1 else obj_array_1d(src_weights),
            src_funcs[0] if len(src_funcs) == 1 else obj_array_1d(src_funcs),
            canonical_src_weights=True,
        )
        if isinstance(raw, np.ndarray) and raw.dtype == object:
            return [to_device(queue, p, contiguous=True) for p in raw]
        return [to_device(queue, raw, contiguous=True)]

    def _eval_scalar_solver_backend(
        self,
        backend: str,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        knl: Kernel,
        density_dev: cla.Array,
        scalar_args: dict[str, Any],
        scalar_args_key: tuple[tuple[str, Hashable], ...],
    ) -> cla.Array:
        """Evaluate scalar volume potential via DMK/Box-DMK/Flatiron/PyDMK."""
        canon = "pydmk" if backend == "flatiron_pdmk" else backend
        cache_key = (canon, repr(knl), scalar_args_key, self._dmk_eps)
        solver = self._solver_cache.get(cache_key)
        if solver is None:
            extra_opts = {
                k: self._extra_kwargs[k]
                for k in _BACKEND_EXTRA_KWARGS[backend]
                if k in self._extra_kwargs
            }
            if canon == "dmk":
                from volumential.dmk.volume_list1 import make_volume_dmk_solver

                solver = make_volume_dmk_solver(
                    queue, tree, trav, _to_dmk_kernel(knl, scalar_args),
                    self._get_table_for_kernel(knl, scalar_args, queue),
                    eps=self._dmk_eps, quad_order=self._q_order,
                    dtype=self.real_dtype,
                )
            elif canon == "box_dmk":
                from volumential.dmk.box_dmk import make_box_dmk_solver

                solver = make_box_dmk_solver(
                    queue, tree, _to_dmk_kernel(knl, scalar_args), trav=trav,
                    eps=self._dmk_eps, q_order=self._q_order, dtype=self.real_dtype,
                )
            elif canon == "flatiron":
                from sumpy.kernel import HelmholtzKernel

                from volumential.fmm.flatiron import make_flatiron_fmm_solver

                if isinstance(knl, HelmholtzKernel):
                    extra_opts["helmholtz_k"] = complex(
                        scalar_args[knl.helmholtz_k_name]
                    )
                solver = make_flatiron_fmm_solver(
                    queue, tree, trav, knl,
                    self._get_table_for_kernel(knl, scalar_args, queue),
                    eps=self._dmk_eps, **extra_opts,
                )
            else:
                from sumpy.kernel import YukawaKernel

                from volumential.dmk.pydmk_backend import make_pydmk_volume_solver

                if isinstance(knl, YukawaKernel):
                    extra_opts["lam"] = float(
                        np.real(scalar_args[knl.yukawa_lambda_name])
                    )
                solver = make_pydmk_volume_solver(
                    queue, tree, trav, knl,
                    self._get_table_for_kernel(knl, scalar_args, queue),
                    eps=self._dmk_eps, quad_order=self._q_order, **extra_opts,
                )
            self._solver_cache[cache_key] = solver

        eval_kw: dict[str, Any] = {"return_device": True}
        if canon == "dmk":
            eval_kw["q_weights"] = self._q_weights_dev
        return to_device(
            queue, solver.evaluate(density_dev, **eval_kw), contiguous=True
        )

    def _eval_flatiron_bdmk_backend(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        unique_target_kernels: tuple[Kernel, ...],
        source_kernels: tuple[Kernel, ...],
        densities_boxtree: list[cla.Array],
        scalar_args: dict[str, Any],
        scalar_args_key: tuple[tuple[str, Hashable], ...],
    ) -> list[cla.Array]:
        """Evaluate volume potentials/gradients via ``make_flatiron_bdmk_solver``."""
        from sumpy.kernel import (
            AxisTargetDerivative,
            LaplaceKernel,
            YukawaKernel,
        )

        from volumential.dmk.flatiron_bdmk import make_flatiron_bdmk_solver

        if len(densities_boxtree) != 1:
            raise ValueError(
                "Backend 'flatiron_bdmk' supports a single scalar density; "
                f"got {len(densities_boxtree)} densities."
            )
        if any(sk != sk.get_base_kernel() for sk in source_kernels):
            raise ValueError(
                "Backend 'flatiron_bdmk' does not support source-derivative "
                f"kernels {source_kernels!r}; use backend='sumpy' or 'auto'."
            )
        base_kernels = {knl.get_base_kernel() for knl in unique_target_kernels}
        if len(base_kernels) != 1:
            raise ValueError(
                "Backend 'flatiron_bdmk' requires all target kernels to share a "
                f"single base kernel; got {unique_target_kernels!r}."
            )
        base_knl = next(iter(base_kernels))
        if not isinstance(base_knl, (LaplaceKernel, YukawaKernel)):
            raise ValueError(
                "Backend 'flatiron_bdmk' supports Laplace and Yukawa kernels "
                f"(and their first-order target gradients); got {base_knl!r}."
            )
        need_grad = False
        for knl in unique_target_kernels:
            if knl == base_knl:
                continue
            if (
                isinstance(knl, AxisTargetDerivative)
                and knl.inner_kernel == base_knl
            ):
                need_grad = True
            else:
                raise ValueError(
                    f"Backend 'flatiron_bdmk' does not support target kernel "
                    f"{knl!r}; only base Laplace/Yukawa potentials and "
                    "first-order target gradients are supported."
                )

        cache_key = ("flatiron_bdmk", repr(base_knl), scalar_args_key, self._dmk_eps)
        solver = self._solver_cache.get(cache_key)
        if solver is None:
            bdmk_kwargs: dict[str, Any] = {
                "q_order": self._q_order,
                "eps": self._dmk_eps,
                **{
                    k: self._extra_kwargs[k]
                    for k in ("lib_path", "backend", "backend_scale", "ipoly")
                    if k in self._extra_kwargs
                },
            }
            if isinstance(base_knl, YukawaKernel):
                bdmk_kwargs["lam"] = float(
                    np.real(scalar_args[base_knl.yukawa_lambda_name])
                )
            solver = make_flatiron_bdmk_solver(queue, tree, base_knl, **bdmk_kwargs)
            self._solver_cache[cache_key] = solver

        res = solver.evaluate_full(
            densities_boxtree[0], ifpgh=2 if need_grad else 1, return_device=False
        )
        return [
            to_device(
                queue,
                res.pot if knl == base_knl else res.grad[int(knl.axis)],  # type: ignore[union-attr,index]
                contiguous=True,
            )
            for knl in unique_target_kernels
        ]

    # }}}

    # {{{ Target routing (self / in_box / out_box) and interpolation

    def _build_target_routing_from_coords(
        self,
        queue: cl.CommandQueue,
        tgt_coords_host: np.ndarray,
    ) -> _TargetRoutingEntry:
        """Build classification and ``AreaQuery`` routing for ``(dim, N)`` coords."""
        tree = self._ensure_tree()
        dim = self.ambient_dim
        n_targets = int(tgt_coords_host.shape[1])

        root_min = np.asarray(self._boxtree.root_vertex, dtype=np.float64)
        root_max = root_min + float(self._boxtree.root_extent)
        tol = float(_compute_interpolation_lookup_tol(tree))

        in_box_mask = np.all(
            (tgt_coords_host >= root_min[:, None] - tol)
            & (tgt_coords_host <= root_max[:, None] + tol),
            axis=0,
        )
        in_box_indices = np.flatnonzero(in_box_mask).astype(np.int32)
        out_box_indices = np.flatnonzero(~in_box_mask).astype(np.int32)

        def _upload_coords(pts: np.ndarray) -> Any:
            return obj_array_1d(
                [
                    cla.to_device(
                        queue, np.array(pts[ax], dtype=tree.coord_dtype, copy=True)
                    )
                    for ax in range(dim)
                ]
            )

        in_box_coords_dev = area_starts_dev = area_lists_dev = None
        if in_box_indices.size > 0:
            from boxtree.area_query import AreaQueryBuilder
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )

            in_box_coords_dev = _upload_coords(tgt_coords_host[:, in_box_indices])
            radii_dev = cla.to_device(
                queue, np.full(in_box_indices.size, tol, dtype=tree.coord_dtype)
            )
            bt_actx = BoxtreePyOpenCLArrayContext(queue)
            area_query, evt = AreaQueryBuilder(bt_actx)(
                bt_actx, tree, in_box_coords_dev, radii_dev
            )
            if evt is not None:
                evt.wait()
            area_starts_dev = area_query.leaves_near_ball_starts
            area_lists_dev = area_query.leaves_near_ball_lists

        out_box_coords_dev = None
        near_boundary_out_box = False
        min_out_dist = float("inf")
        if out_box_indices.size > 0:
            out_pts = tgt_coords_host[:, out_box_indices]
            out_box_coords_dev = _upload_coords(out_pts)
            dists = np.linalg.norm(
                np.maximum(0.0, root_min[:, None] - out_pts)
                + np.maximum(0.0, out_pts - root_max[:, None]),
                axis=0,
            )
            min_out_dist = float(np.min(dists))
            _, max_lev = self._active_leaf_level_range()
            near_boundary_out_box = min_out_dist < float(
                self._boxtree.root_extent
            ) * (0.5**max_lev)

        return _TargetRoutingEntry(
            n_targets=n_targets,
            in_box_indices=in_box_indices,
            out_box_indices=out_box_indices,
            in_box_indices_dev=(
                cla.to_device(queue, in_box_indices) if in_box_indices.size else None
            ),
            out_box_indices_dev=(
                cla.to_device(queue, out_box_indices)
                if out_box_indices.size
                else None
            ),
            in_box_coords_dev=in_box_coords_dev,
            out_box_coords_dev=out_box_coords_dev,
            area_starts_dev=area_starts_dev,
            area_lists_dev=area_lists_dev,
            near_boundary_out_box=near_boundary_out_box,
            min_out_dist=min_out_dist,
        )

    def _get_target_routing(
        self,
        actx: PyOpenCLArrayContext,
        target_key: Hashable,
        target_or_discr: Any,
    ) -> _TargetRoutingEntry:
        """Classify non-self target points into ``in_box`` and ``out_box`` and
        cache the ``AreaQuery`` lookup for immutable
        :class:`~meshmode.discretization.Discretization` targets.
        """
        is_cacheable = isinstance(target_or_discr, Discretization)
        cache_key = id(target_or_discr)
        if is_cacheable:
            cached = self._target_routing_cache.get(cache_key)
            if cached is not None:
                cached_ref, cached_entry = cached
                if cached_ref() is target_or_discr:
                    return cached_entry

        queue = actx.queue
        tgt_coords_host = np.stack(
            [
                to_host(queue, flatten(coord, actx))
                for coord in target_or_discr.nodes()
            ],
            axis=0,
        )
        entry = self._build_target_routing_from_coords(queue, tgt_coords_host)
        if is_cacheable:
            def _evict(
                _ref: weakref.ref[Any],
                _k: int = cache_key,
            ) -> None:
                cur = self._target_routing_cache.get(_k)
                if cur is not None and cur[0] is _ref:
                    self._target_routing_cache.pop(_k, None)

            self._target_routing_cache[cache_key] = (
                weakref.ref(target_or_discr, _evict),
                entry,
            )
        return entry

    def _coerce_boxtree_field(
        self,
        actx: PyOpenCLArrayContext,
        field: Any,
    ) -> cla.Array:
        """Normalize a ``DOFArray`` or flat boxtree array into boxtree order."""
        from meshmode.dof_array import DOFArray

        if isinstance(field, DOFArray):
            return self.boxtree_from_dof(actx, field)
        dev_arr = to_device(actx.queue, field, contiguous=True)
        if dev_arr.ndim != 1 or dev_arr.size != self.ndofs:
            raise ValueError(
                f"Expected a DOFArray or 1D boxtree-ordered array of length "
                f"{self.ndofs}, got shape {dev_arr.shape}"
            )
        return dev_arr

    def _unflatten_flat_dof(
        self,
        actx: PyOpenCLArrayContext,
        discr: Discretization,
        flat_dev: cla.Array,
    ) -> Any:
        """Unflatten a 1D contiguous device array onto *discr* as ``DOFArray``."""
        from meshmode.dof_array import DOFArray

        node0 = discr.nodes()[0]
        if len(node0) == 1:
            return DOFArray(
                actx, (to_tagged_cl_array(flat_dev.reshape(node0[0].shape)),)
            )
        return unflatten(
            actx.thaw(node0),
            to_tagged_cl_array(flat_dev.ravel()),
            actx,
            strict=False,
        )

    def _interpolate_in_box(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        routing: _TargetRoutingEntry,
        field_dev: cla.Array,
        dtype: np.dtype[Any],
    ) -> cla.Array:
        """Interpolate a boxtree-ordered field onto *routing*'s interior targets."""
        return interpolate_volume_potential(
            routing.in_box_coords_dev, trav, None, field_dev,
            potential_in_tree_order=False, dim=self.ambient_dim, tree=tree,
            queue=queue, q_order=self._q_order, dtype=dtype,
            leaves_near_ball_starts=routing.area_starts_dev,
            leaves_near_ball_lists=routing.area_lists_dev,
        )

    def _extract_target_coords_host(
        self, actx: PyOpenCLArrayContext, targets: Any
    ) -> np.ndarray:
        """Extract ``(dim, N)`` host target coordinates from *targets*."""
        queue, dim = actx.queue, self.ambient_dim
        if isinstance(targets, cla.Array) or (
            isinstance(targets, np.ndarray) and targets.dtype != object
        ):
            raw = to_host(queue, targets) if isinstance(targets, cla.Array) else (
                targets
            )
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[0] != dim:
                raise ValueError(
                    f"targets array must have shape ({dim}, N), got {arr.shape}"
                )
            return arr
        if (
            isinstance(targets, np.ndarray) and targets.dtype == object
        ) or isinstance(targets, (list, tuple)):
            comps = list(targets)
            if len(comps) != dim:
                raise ValueError(
                    f"targets sequence must have length {dim}, got {len(comps)}"
                )
            host_comps = [
                np.asarray(to_host(queue, c), dtype=np.float64) for c in comps
            ]
            if any(c.ndim != 1 for c in host_comps):
                raise ValueError(
                    "each coordinate entry in targets must be a 1D array"
                )
            n_pts = host_comps[0].shape[0]
            if any(c.shape[0] != n_pts for c in host_comps):
                raise ValueError(
                    "all coordinate arrays in targets must have equal length"
                )
            return np.stack(host_comps, axis=0)
        raise TypeError(
            "targets must be a Discretization, PointsTarget, (dim, N) array, "
            f"or sequence of coordinate arrays; got {type(targets).__name__}"
        )

    def interpolate(
        self,
        actx: PyOpenCLArrayContext,
        field: Any,
        targets: Any,
    ) -> Any:
        """Interpolate a box-node field onto arbitrary interior *targets*.

        Uses tensor-product barycentric Lagrange interpolation on each leaf box
        via cached :mod:`boxtree` ``AreaQuery`` lookups.

        Parameters
        ----------
        actx:
            :class:`~arraycontext.PyOpenCLArrayContext` owning the OpenCL queue.
        field:
            Scalar :class:`~meshmode.dof_array.DOFArray` on ``density_discr``,
            flat 1D boxtree-ordered array (:class:`pyopencl.array.Array` or
            :class:`numpy.ndarray`), or an object array of multiple components.
        targets:
            Evaluation targets: a ``(dim, N)`` NumPy or PyOpenCL coordinate
            array, a sequence / ``obj_array_1d`` of *dim* 1D coordinate arrays,
            a :class:`~pytential.target.PointsTarget`, or a
            :class:`~meshmode.discretization.Discretization`.

        Returns
        -------
        Any
            A :class:`~meshmode.dof_array.DOFArray` when *targets* is a
            :class:`~meshmode.discretization.Discretization`, otherwise a 1D
            :class:`pyopencl.array.Array` on ``actx.queue``.  For object-array
            *field* inputs, returns a matching object array of interpolated
            components.
        """
        is_obj_field = isinstance(field, np.ndarray) and field.dtype == object
        flat_components = (
            [self._coerce_boxtree_field(actx, comp) for comp in field.flat]
            if is_obj_field
            else [self._coerce_boxtree_field(actx, field)]
        )
        if targets is self.density_discr:
            outputs: list[Any] = [
                self.dof_from_boxtree(actx, comp) for comp in flat_components
            ]
        else:
            is_discr = isinstance(targets, Discretization)
            routing = (
                self._get_target_routing(actx, ("interpolate", id(targets)), targets)
                if hasattr(targets, "nodes") and callable(targets.nodes)
                else self._build_target_routing_from_coords(
                    actx.queue, self._extract_target_coords_host(actx, targets)
                )
            )
            if routing.out_box_indices.size > 0:
                raise ValueError(
                    "VolumePotentialSource.interpolate requires all targets to "
                    "lie inside the volume bounding box; "
                    f"{routing.out_box_indices.size} of {routing.n_targets} "
                    "target(s) lie outside."
                )

            queue = actx.queue
            tree, trav = self._ensure_tree_and_traversal()
            outputs = []
            for comp in flat_components:
                interp_dtype = np.result_type(comp.dtype, self.real_dtype)
                if routing.n_targets == 0:
                    interp_dev = cla.empty(queue, 0, dtype=interp_dtype)
                else:
                    if np.dtype(comp.dtype) == interp_dtype:
                        comp_in = comp
                    elif np.dtype(comp.dtype) == np.bool_:
                        comp_in = cla.to_device(
                            queue,
                            np.ascontiguousarray(
                                to_host(queue, comp), dtype=interp_dtype
                            ),
                        )
                    else:
                        comp_in = comp.astype(interp_dtype, queue=queue)
                    interp_dev = self._interpolate_in_box(
                        queue, tree, trav, routing, comp_in, interp_dtype
                    )
                outputs.append(
                    self._unflatten_flat_dof(actx, targets, interp_dev)
                    if is_discr
                    else interp_dev
                )

        if is_obj_field:
            out_arr = np.empty(field.shape, dtype=object)
            for idx, val in enumerate(outputs):
                out_arr.flat[idx] = val
            return out_arr
        return outputs[0]

    def _eval_target_from_boxtree(
        self,
        actx: PyOpenCLArrayContext,
        target_key: Hashable,
        target_or_discr: Any,
        target_kernel: Kernel,
        source_kernels: tuple[Kernel, ...],
        pot_boxtree: cla.Array,
        densities_boxtree: list[cla.Array],
        kernel_args: Mapping[str, Any],
    ) -> Any:
        """Route a solved boxtree potential to *target_or_discr*."""
        if target_or_discr is self.density_discr:
            return self.dof_from_boxtree(actx, pot_boxtree)

        queue = actx.queue
        tree, trav = self._ensure_tree_and_traversal()
        routing = self._get_target_routing(actx, target_key, target_or_discr)

        in_pot_dev = (
            self._interpolate_in_box(
                queue, tree, trav, routing, pot_boxtree, np.dtype(pot_boxtree.dtype)
            )
            if routing.in_box_indices.size > 0
            else None
        )
        out_pot_dev: cla.Array | None = None
        if routing.out_box_indices.size > 0:
            if routing.near_boundary_out_box:
                warnings.warn(
                    "One or more exterior (out_box) targets lie within one leaf "
                    "box width of the volume bounding box (min distance "
                    f"{routing.min_out_dist:.3e}); smooth point quadrature may "
                    "lose accuracy near the box boundary. Consider enlarging "
                    "the bounding box.",
                    UserWarning,
                    stacklevel=3,
                )
            p2p = self.get_p2p(
                actx,
                target_kernels=(target_kernel,),
                source_kernels=source_kernels,
            )
            p2p_out = p2p(
                actx,
                targets=obj_array_1d(
                    [to_tagged_cl_array(c) for c in routing.out_box_coords_dev]
                ),
                sources=obj_array_1d(
                    [to_tagged_cl_array(c) for c in self._q_points_dev]
                ),
                strength=[
                    to_tagged_cl_array(d * self._q_weights_dev)
                    for d in densities_boxtree
                ],
                **kernel_args,
            )
            out_pot_dev = to_device(queue, p2p_out[0], contiguous=True)

        if routing.out_box_indices.size == 0:
            assert in_pot_dev is not None
            flat_result = in_pot_dev
        elif routing.in_box_indices.size == 0:
            assert out_pot_dev is not None
            flat_result = out_pot_dev
        else:
            assert in_pot_dev is not None and out_pot_dev is not None
            assert routing.in_box_indices_dev is not None
            assert routing.out_box_indices_dev is not None
            result_dtype = np.result_type(in_pot_dev.dtype, out_pot_dev.dtype)
            in_cast = (
                in_pot_dev
                if np.dtype(in_pot_dev.dtype) == result_dtype
                else in_pot_dev.astype(result_dtype, queue=queue)
            )
            out_cast = (
                out_pot_dev
                if np.dtype(out_pot_dev.dtype) == result_dtype
                else out_pot_dev.astype(result_dtype, queue=queue)
            )
            flat_result = cla.empty(queue, routing.n_targets, dtype=result_dtype)
            _, evt_in = scatter_boxes(
                queue, in_cast, routing.in_box_indices_dev, flat_result,
                accumulate=False,
            )
            _, evt_out = scatter_boxes(
                queue, out_cast, routing.out_box_indices_dev, flat_result,
                accumulate=False, wait_for=[evt_in],
            )
            attach_event(flat_result, evt_out)

        if isinstance(target_or_discr, Discretization):
            return self._unflatten_flat_dof(actx, target_or_discr, flat_result)
        return to_tagged_cl_array(flat_result)

    # }}}

    # {{{ Main pytential execution hook

    def exec_compute_potential_insn(
        self,
        actx: PyOpenCLArrayContext,
        insn: ComputePotential,
        bound_expr: BoundExpression[Any],
        evaluate: Any,
    ) -> list[tuple[str, Any]]:
        """Execute a compiled :class:`~pytential.symbolic.compiler.ComputePotential`
        instruction for this volume potential source.

        Deduplicates ``insn.target_kernels`` so multiple target geometries
        sharing the same kernel and density perform a single volume FMM/DMK
        solve and reuse the box-node potential across all targets.
        """
        kernel_args = evaluate_kernel_arguments(
            actx, evaluate, insn.kernel_arguments, flat=False
        )
        evaluated_densities = [evaluate(density) for density in insn.densities]
        densities_boxtree = [
            self.boxtree_from_dof(actx, density) for density in evaluated_densities
        ]

        # Deduplicate target kernels while preserving deterministic order.
        unique_target_kernels = tuple(dict.fromkeys(insn.target_kernels))
        kernel_to_unique_idx = {
            knl: idx for idx, knl in enumerate(unique_target_kernels)
        }

        output_dtype = self.get_fmm_output_and_expansion_dtype(
            unique_target_kernels, evaluated_densities[0]
        )
        boxtree_potentials = self._eval_volume_potentials_boxtree(
            actx,
            unique_target_kernels,
            insn.source_kernels,
            densities_boxtree,
            kernel_args,
            output_dtype,
        )

        results: list[tuple[str, Any]] = []
        for o in insn.outputs:
            target_knl = insn.target_kernels[o.target_kernel_index]
            pot_boxtree = boxtree_potentials[kernel_to_unique_idx[target_knl]]
            target_or_discr = bound_expr.places.get_target_or_discretization(
                o.target_name.geometry, o.target_name.discr_stage
            )
            value = self._eval_target_from_boxtree(
                actx,
                o.target_name,
                target_or_discr,
                target_knl,
                insn.source_kernels,
                pot_boxtree,
                densities_boxtree,
                kernel_args,
            )
            results.append((o.name, value))

        return results

    # }}}


# }}}


__all__ = [
    "V",
    "VolumePotentialPreprocessor",
    "VolumePotentialSource",
    "create_array_context",
]
