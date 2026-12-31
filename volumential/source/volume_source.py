# SPDX-License-Identifier: MIT
"""Core :class:`~volumential.source.VolumePotentialSource` and symbolic ``V``."""

from __future__ import annotations

import math
import os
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
from pytential.collection import GeometryCollection
from pytential.source import LayerPotentialSourceBase, evaluate_kernel_arguments
from pytential.symbolic.compiler import ComputePotential
from pytential.symbolic.execution import BoundExpression
from pytential.symbolic.mappers import IdentityMapper
from pytential.symbolic.primitives import IntG
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.kernel import ScalarKernel as Kernel

from volumential._runtime.device import to_device
from volumential._runtime.tensor_ops import permute_leaf_dofs
from volumential.mesh.interpolation import interpolate_volume_potential
from volumential.mesh.meshgen import MeshGenBase
from volumential.mesh.tree import (
    BoxTree,
    QuadratureOnBoxTree,
    _tree_of_boxes_from_leaf_keys,
    build_particle_tree_from_box_tree,
)
from volumential.source._evaluation import (
    _eval_flatiron_bdmk_backend_impl,
    _eval_fmm_wrangler_backend_impl,
    _eval_scalar_solver_backend_impl,
    _eval_volume_potentials_boxtree_impl,
    _get_table_for_kernel_impl,
)
from volumential.source._helpers import (
    _BACKEND_EXTRA_KWARGS,
    _DEFAULT_DMK_EPS,
    _DMK_EPS_BACKENDS,
    _FMM_ORDER_BACKENDS,
    _SUPPORTED_BACKENDS,
    _default_table_cache_dir,
    _scalar_kernel_arg_value,
)
from volumential.source._routing import (
    _build_target_routing_from_coords_impl,
    _eval_target_from_boxtree_impl,
    _extract_target_coords_host_impl,
    _get_target_routing_impl,
    _interpolate_impl,
    _TargetRoutingEntry,
)
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig, NearFieldInteractionTable


if TYPE_CHECKING:
    import pyopencl.array


def V(  # noqa: N802
    kernel: Kernel, density: Any, source: Any = None, target: Any = None, *,
    qbx_forced_limit: Any = None, kernel_arguments: Any = None, **kwargs: Any,
) -> Any:
    """Symbolic volume potential wrapping ``pytential.symbolic.primitives``."""
    return pp.int_g_vec(
        kernel, density, qbx_forced_limit=qbx_forced_limit, source=source,
        target=target, kernel_arguments=kernel_arguments, **kwargs,
    )

@dataclass(frozen=True)
class VolumePotentialPreprocessor(IdentityMapper):
    """Optemplate preprocessor normalizing ``qbx_forced_limit=None``."""

    geometry: Hashable
    places: GeometryCollection

    @override
    def map_int_g(self, expr: pp.IntG):  # pyright: ignore[reportGeneralTypeIssues]
        """Normalize *expr* for ``self.geometry``; otherwise recurse only."""
        dens = tuple(self.rec(d) for d in expr.densities)
        kargs = constantdict({
            k: componentwise(self.rec_arith, v)
            for k, v in expr.kernel_arguments.items()
        })
        if expr.source.geometry != self.geometry:
            return replace(expr, densities=dens, kernel_arguments=kargs)
        return replace(
            expr, qbx_forced_limit=None, densities=dens, kernel_arguments=kargs
        )

def _local_axis_reversal_perm(dim: int, q_order: int) -> np.ndarray:
    g = np.arange(q_order**dim, dtype=np.int32).reshape((q_order,) * dim)
    return np.ascontiguousarray(
        np.transpose(g, tuple(reversed(range(dim)))).ravel(), dtype=np.int32
    )

def _factor_leaf_permutation(
    perm: np.ndarray, n_leaves: int, n_q: int
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    if n_leaves == 0 or n_q == 0:
        return None, np.arange(n_q, dtype=np.int32), True
    p2d = np.asarray(perm, dtype=np.int32).reshape(n_leaves, n_q)
    lp, loc = p2d // n_q, p2d % n_q
    if not bool(np.all(lp == lp[:, :1])):
        return None, None, False
    local_p = np.ascontiguousarray(loc[0], dtype=np.int32)
    if not bool(np.all(loc == local_p[None, :])):
        return None, None, False
    lids = np.ascontiguousarray(lp[:, 0], dtype=np.int32)
    return (
        None if bool(np.array_equal(lids, np.arange(n_leaves, dtype=np.int32)))
        else lids
    ), local_p, True

def _build_discretization_from_boxtree(
    actx: PyOpenCLArrayContext, boxtree: BoxTree, q_order: int
) -> tuple[Discretization, np.ndarray]:
    tob = boxtree._tree
    assert tob is not None and boxtree.root_extent is not None
    dim = int(tob.dimensions)
    if dim not in (1, 2, 3):
        raise ValueError(f"VolumePotentialSource supports 1 <= dim <= 3, got {dim}")
    if q_order < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order}")
    leaves = np.asarray(tob.leaf_boxes, np.int64)
    lvs = np.asarray(tob.box_levels[leaves], np.int64)
    cens = np.asarray(tob.box_centers[:, leaves], np.float64)
    half = 0.5 * float(boxtree.root_extent) * np.exp2(-lvs.astype(np.float64))
    sh = mp.Hypercube(dim)
    uc = mp.edge_clustered_nodes_for_space(mp.space_for_shape(sh, 1), sh)
    cn = (cens[:, :, None] + half[None, :, None] * uc[:, None, :]).astype(
        boxtree.coord_dtype, copy=False
    )
    meg = TensorProductElementGroup.make_group(
        order=1, vertex_indices=None, nodes=np.ascontiguousarray(cn), dim=dim
    )
    mesh = make_mesh(
        vertices=None, groups=[meg], nodal_adjacency=False,
        facial_adjacency_groups=False, is_conforming=None,
        skip_element_orientation_test=True,
    )
    grp = GaussLegendreTensorProductGroupFactory(q_order - 1)
    return Discretization(actx, mesh, grp), _local_axis_reversal_perm(dim, q_order)

def _boxtree_and_perms_from_discretization(
    actx: PyOpenCLArrayContext, discr: Discretization
) -> tuple[BoxTree, int, np.ndarray, np.ndarray]:
    dim = int(discr.ambient_dim)
    if discr.dim != dim:
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a volume "
            f"discretization (discr.dim == discr.ambient_dim), got "
            f"dim={discr.dim}, ambient_dim={dim}"
        )
    if dim not in (1, 2, 3):
        raise ValueError(f"VolumePotentialSource supports 1 <= dim <= 3, got {dim}")
    if not discr.groups:
        raise ValueError("discr has no element groups")
    q_orders, mins_l, maxs_l = set(), [], []
    for grp in discr.groups:
        if not isinstance(grp, GaussLegendreTensorProductElementGroup):
            raise TypeError(
                "VolumePotentialSource.from_discretization requires "
                "GaussLegendreTensorProductElementGroup elements, "
                f"got {type(grp).__name__}"
            )
        q_orders.add(int(grp.order) + 1)
        mn = np.asarray(grp.mesh_el_group.nodes, np.float64)
        mins_l.append(np.min(mn, axis=2))
        maxs_l.append(np.max(mn, axis=2))
    if len(q_orders) != 1:
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a uniform "
            f"quadrature order across groups, got {sorted(q_orders)}"
        )
    q_order = next(iter(q_orders))
    el_lo, el_hi = np.concatenate(mins_l, axis=1), np.concatenate(maxs_l, axis=1)
    el_ext, n_el = el_hi - el_lo, int(el_lo.shape[1])
    if n_el == 0:
        raise ValueError("discr has no elements")
    r_lo, r_hi = np.min(el_lo, axis=1), np.max(el_hi, axis=1)
    r_spans = r_hi - r_lo
    rext = float(np.max(r_spans))
    if rext <= 0.0:
        raise ValueError("discr has degenerate bounding box")
    if not np.allclose(r_spans, rext, rtol=1e-11, atol=1e-12 * rext):
        raise ValueError(
            "VolumePotentialSource.from_discretization requires a cubic "
            f"(equal-extent) root domain, got spans {r_spans.tolist()}"
        )
    h = np.mean(el_ext, axis=0)
    bad_c = np.flatnonzero(
        (h <= 0.0)
        | ~np.all(np.isclose(el_ext, h[None, :], rtol=1e-11, atol=1e-12 * rext), 0)
    )
    if bad_c.size:
        iel = int(bad_c[0])
        raise ValueError(
            f"element {iel} is not an axis-aligned hypercube: "
            f"extents={el_ext[:, iel].tolist()}"
        )
    lv_f = np.log2(rext / h)
    lv_el = np.rint(lv_f).astype(np.int64)
    if (bad_lv := np.flatnonzero((lv_el < 0) | (np.abs(lv_f - lv_el) > 1e-9))).size:
        iel = int(bad_lv[0])
        raise ValueError(
            f"element {iel} extent {float(h[iel]):g} is not a dyadic fraction "
            f"of root_extent {rext:g}"
        )
    cen_el = 0.5 * (el_lo + el_hi)
    gf = (cen_el - r_lo[:, None]) / h[None, :] - 0.5
    gr = np.rint(gf)
    if (bad_g := np.flatnonzero(~np.all(np.isclose(gf, gr, atol=1e-8), 0))).size:
        iel = int(bad_g[0])
        raise ValueError(
            f"element {iel} center {cen_el[:, iel].tolist()} does not align "
            "with a dyadic boxtree grid"
        )
    leaf_keys: list[tuple[int, tuple[int, ...]]] = []
    k2el: dict[tuple[int, tuple[int, ...]], int] = {}
    for iel, (lv, g) in enumerate(
        zip(lv_el.tolist(), gr.astype(np.int64).T.tolist(), strict=True)
    ):
        key = (lv, tuple(g))
        if key in k2el:
            raise ValueError(f"duplicate dyadic box key {key} in discretization")
        k2el[key] = iel
        leaf_keys.append(key)
    vsum = float(np.sum(np.exp2(-dim * lv_el.astype(np.float64))))
    if not math.isclose(vsum, 1.0, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(
            "discr elements do not form a complete partition of the root box "
            f"(covered fraction={vsum:.12g})"
        )
    bt = BoxTree()
    bt.generate_uniform_boxtree(
        actx.queue, nlevels=1, root_extent=rext, root_vertex=r_lo.astype(np.float64)  # pyright: ignore[reportArgumentType]
    )
    bt._tree = _tree_of_boxes_from_leaf_keys(bt._tree, leaf_keys)
    bt._sync_device_views()
    if bt.n_active_boxes != n_el:
        raise ValueError(
            "discr elements are not 2:1 level-restricted: enforcing 2:1 balance "
            f"changed leaf count from {n_el} to {bt.n_active_boxes}"
        )
    tob = bt._tree
    assert tob is not None
    leaves = np.asarray(tob.leaf_boxes, np.int64)
    lvs = np.asarray(tob.box_levels[leaves], np.int64)
    cens = np.asarray(tob.box_centers[:, leaves], np.float64)
    exts = rext * np.exp2(-lvs.astype(np.float64))
    bt_gi = np.rint((cens - r_lo[:, None]) / exts[None, :] - 0.5).astype(
        np.int64
    ).T.tolist()
    l2e = np.empty(n_el, dtype=np.int32)
    for li, (lv, g) in enumerate(zip(lvs.tolist(), bt_gi, strict=True)):
        if (key := (lv, tuple(g))) not in k2el:
            raise ValueError(
                f"reconstructed boxtree leaf {key} not present in discretization"
            )
        l2e[li] = k2el[key]
    n_q, lp = q_order**dim, _local_axis_reversal_perm(dim, q_order)
    d2b = np.ascontiguousarray((l2e[:, None] * n_q + lp[None, :]).ravel(), np.int32)
    qpts = QuadratureOnBoxTree(
        bt, mp.LegendreGaussQuadrature(q_order - 1, force_dim_axis=True)
    ).get_q_points_host()
    dnodes = np.stack(
        [actx.to_numpy(flatten(c, actx, leaf_class=None)) for c in discr.nodes()], -1
    )
    if float(np.max(np.abs(dnodes[d2b] - qpts))) > 1e-11 * max(1.0, rext):
        d2b = np.empty(n_el * n_q, dtype=np.int32)
        for li in range(n_el):
            iel = int(l2e[li])
            ds = np.linalg.norm(
                qpts[li * n_q : (li + 1) * n_q, None, :]
                - dnodes[None, iel * n_q : (iel + 1) * n_q, :], axis=-1,
            )
            m = np.argmin(ds, axis=1)
            if (
                len(np.unique(m)) != n_q
                or float(np.max(np.min(ds, axis=1))) > 1e-11 * max(1.0, rext)
            ):
                raise ValueError(
                    "discr Gauss-Legendre nodes do not coincide with boxtree "
                    f"quadrature nodes on element {iel}"
                )
            d2b[li * n_q : (li + 1) * n_q] = iel * n_q + m.astype(np.int32)
    b2d = np.empty_like(d2b)
    b2d[d2b] = np.arange(len(d2b), dtype=np.int32)
    return bt, q_order, d2b, np.ascontiguousarray(b2d)

@dataclass(frozen=True)
class _PermPlan:
    factored: bool
    leaf_map_dev: pyopencl.array.Array | None
    local_perm_dev: pyopencl.array.Array | None
    flat_perm_dev: pyopencl.array.Array | None

    @classmethod
    def from_array(
        cls, queue: cl.CommandQueue, perm: np.ndarray, n_lv: int, n_q: int
    ) -> _PermPlan:
        lmap, lp, ok = _factor_leaf_permutation(perm, n_lv, n_q)
        if ok:
            assert lp is not None
            return cls(
                True, None if lmap is None else cla.to_device(queue, lmap),
                cla.to_device(queue, lp), None,
            )
        return cls(
            False, None, None,
            cla.to_device(queue, np.ascontiguousarray(perm, np.int32)),
        )

    def apply(
        self, queue: cl.CommandQueue, flat: pyopencl.array.Array, n_lv: int, n_q: int
    ) -> pyopencl.array.Array:
        if self.factored:
            assert self.local_perm_dev is not None
            return permute_leaf_dofs(
                queue, flat.reshape(n_lv, n_q), self.local_perm_dev,
                leaf_map_dev=self.leaf_map_dev,
            )[0].ravel()
        assert self.flat_perm_dev is not None
        return cla.take(flat.ravel(), self.flat_perm_dev, queue=queue)


class VolumePotentialSource(LayerPotentialSourceBase):
    """First-class :mod:`pytential` potential source for Volumential box meshes."""

    def __init__(
        self, actx: PyOpenCLArrayContext, boxtree: BoxTree, q_order: int, *,
        backend: str = "auto",
        fmm_level_to_order: Callable[..., int] | None = None,
        fmm_order: int | None = None, pde_conforming: Any = None,
        table_manager: NearFieldInteractionTableManager | None = None,
        near_field_table: Any = None,
        table_cache_path: str | os.PathLike[str] | None = None,
        build_config: DuffyBuildConfig | None = None,
        dmk_eps: float | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
        _discr: Discretization | None = None,
        _dof_to_boxtree: np.ndarray | None = None,
        _boxtree_to_dof: np.ndarray | None = None,
        _perm_plans: tuple[_PermPlan, _PermPlan] | None = None,
        _snapshot_boxtree: bool = True,
    ) -> None:
        if backend not in _SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unknown backend {backend!r}; "
                f"expected one of {sorted(_SUPPORTED_BACKENDS)}"
            )
        if fmm_order is not None and fmm_level_to_order is not None:
            raise TypeError("may not specify both fmm_order and fmm_level_to_order")
        if q_order < 1:
            raise ValueError(f"q_order must be >= 1, got {q_order}")
        eps = float(_DEFAULT_DMK_EPS if dmk_eps is None else dmk_eps)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"dmk_eps must be finite and positive, got {dmk_eps!r}")
        if backend in ("flatiron_bdmk", "bdmk") and not (8e-13 <= eps < 1.0):
            raise ValueError(
                f"backend={backend!r} requires dmk_eps in [8e-13, 1.0), got {eps!r}"
            )
        if (
            fmm_order is not None or fmm_level_to_order is not None
        ) and backend not in _FMM_ORDER_BACKENDS:
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) ignores fmm_order / "
                "fmm_level_to_order; control accuracy via dmk_eps instead.",
                UserWarning, stacklevel=2,
            )
        if dmk_eps is not None and backend not in _DMK_EPS_BACKENDS:
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) ignores dmk_eps; "
                "control FMM accuracy via fmm_order / fmm_level_to_order instead.",
                UserWarning, stacklevel=2,
            )
        self._actx = actx
        self._boxtree = boxtree.copy() if _snapshot_boxtree else boxtree
        self._q_order, self._backend = int(q_order), backend
        self._fmm_order = fmm_order
        if fmm_level_to_order is not None:
            self._fmm_level_to_order = fmm_level_to_order
        else:
            oi = int(fmm_order) if fmm_order is not None else min(
                16, max(10, 2 * self._q_order + 4)
            )
            self._fmm_level_to_order = lambda k, ka, tr, lv, _o=oi: _o
        self._pde_conforming, self._table_manager = pde_conforming, table_manager
        self._near_field_table = near_field_table
        self._table_cache_path = (
            os.fspath(table_cache_path) if table_cache_path is not None else None
        )
        self._build_config, self._dmk_eps = build_config, eps
        self._extra_kwargs: dict[str, Any] = (
            dict(extra_kwargs) if extra_kwargs is not None else {}
        )
        if unk := sorted(set(self._extra_kwargs) - _BACKEND_EXTRA_KWARGS[backend]):
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) does not use "
                f"extra_kwargs keys {unk}; they will be ignored.",
                UserWarning, stacklevel=2,
            )
        if _discr is None:
            discr, lp = _build_discretization_from_boxtree(
                actx, self._boxtree, self._q_order
            )
            super().__init__(discr)
            self._n_leaves = int(self._boxtree.n_active_boxes)
            self._n_q = int(self._q_order**self.ambient_dim)
            self._d2b = self._b2d = _PermPlan(
                True, None, cla.to_device(actx.queue, lp), None
            )
        else:
            super().__init__(_discr)
            self._n_leaves = int(self._boxtree.n_active_boxes)
            self._n_q = int(self._q_order**self.ambient_dim)
            if _perm_plans is not None:
                self._d2b, self._b2d = _perm_plans
            else:
                assert _dof_to_boxtree is not None and _boxtree_to_dof is not None
                self._d2b = _PermPlan.from_array(
                    actx.queue, _dof_to_boxtree, self._n_leaves, self._n_q
                )
                self._b2d = _PermPlan.from_array(
                    actx.queue, _boxtree_to_dof, self._n_leaves, self._n_q
                )
        self._quadrature = QuadratureOnBoxTree(
            self._boxtree,
            mp.LegendreGaussQuadrature(self._q_order - 1, force_dim_axis=True),
        )
        self._q_points_host = self._quadrature.get_q_points_host()
        self._q_weights_host = self._quadrature.get_q_weights_host()
        qph = self._q_points_host
        self._q_points_dev = obj_array_1d([
            cla.to_device(actx.queue, np.ascontiguousarray(qph[:, a]))
            for a in range(self.ambient_dim)
        ])
        self._q_weights_dev = cla.to_device(
            actx.queue, np.ascontiguousarray(self._q_weights_host)
        )
        self._tree = self._traversal = None
        self._table_cache: dict[tuple[Any, ...], Any] = {}
        self._table_cache_warnings: dict[
            tuple[Any, ...], list[tuple[str, type[Warning]]]
        ] = {}
        self._solver_cache: dict[tuple[Any, ...], Any] = {}
        self._target_routing_cache: dict[
            int, tuple[weakref.ref[Any], _TargetRoutingEntry]
        ] = {}

    @classmethod
    def from_box(
        cls, actx: PyOpenCLArrayContext, q_order: int, nlevels: int,
        bbox: Sequence[tuple[float, float]] | None = None, *,
        dim: int | None = None, **kwargs: Any,
    ) -> VolumePotentialSource:
        """Create a uniform :class:`VolumePotentialSource` over a cubic box."""
        if bbox is None:
            bseq = tuple((-0.5, 0.5) for _ in range(2 if dim is None else int(dim)))
        else:
            bseq = tuple((float(lo), float(hi)) for lo, hi in bbox)
            if dim is not None and int(dim) != len(bseq):
                raise ValueError(f"dim={dim} does not match len(bbox)={len(bseq)}")
        lows = np.array([lo for lo, _ in bseq], np.float64)
        spans = np.array([hi for _, hi in bseq], np.float64) - lows
        if np.any(spans <= 0.0):
            raise ValueError(f"bbox must have positive extents, got {bseq!r}")
        rext = float(np.max(spans))
        if not np.allclose(spans, rext, rtol=1e-11, atol=1e-12 * rext):
            raise ValueError(
                "VolumePotentialSource.from_box requires equal extents along all "
                f"axes, got spans {spans.tolist()}"
            )
        bt = BoxTree()
        bt.generate_uniform_boxtree(
            actx.queue, nlevels=int(nlevels), root_extent=rext, root_vertex=lows  # pyright: ignore[reportArgumentType]
        )
        return cls(actx, bt, q_order, _snapshot_boxtree=False, **kwargs)

    @classmethod
    def from_meshgen(
        cls, actx: PyOpenCLArrayContext, mesh: MeshGenBase, **kwargs: Any
    ) -> VolumePotentialSource:
        """Wrap an existing :class:`~volumential.mesh.meshgen.MeshGenBase`."""
        if not isinstance(mesh, MeshGenBase):
            raise TypeError(
                f"expected MeshGenBase instance, got {type(mesh).__name__}"
            )
        return cls(actx, mesh.boxtree, mesh.degree, **kwargs)

    @classmethod
    def from_boxtree(
        cls, actx: PyOpenCLArrayContext, boxtree: BoxTree, q_order: int,
        **kwargs: Any,
    ) -> VolumePotentialSource:
        """Wrap an existing :class:`~volumential.mesh.tree.BoxTree`."""
        if not isinstance(boxtree, BoxTree):
            raise TypeError(
                f"expected BoxTree instance, got {type(boxtree).__name__}"
            )
        return cls(actx, boxtree, q_order, **kwargs)

    @classmethod
    def from_discretization(
        cls, actx: PyOpenCLArrayContext, discr: Discretization, **kwargs: Any
    ) -> VolumePotentialSource:
        """Wrap an existing Gauss-Legendre ``Discretization``."""
        if not isinstance(discr, Discretization):
            raise TypeError(
                f"expected Discretization instance, got {type(discr).__name__}"
            )
        bt, qo, d2b, b2d = _boxtree_and_perms_from_discretization(actx, discr)
        return cls(
            actx, bt, qo, _discr=discr, _dof_to_boxtree=d2b,
            _boxtree_to_dof=b2d, _snapshot_boxtree=False, **kwargs,
        )

    @property
    def _d2b_factored(self) -> bool: return self._d2b.factored
    @property
    def _b2d_factored(self) -> bool: return self._b2d.factored
    @property
    def _d2b_leaf_map_dev(self) -> Any: return self._d2b.leaf_map_dev
    @property
    def _b2d_leaf_map_dev(self) -> Any: return self._b2d.leaf_map_dev
    @property
    def _dof_to_boxtree_dev(self) -> Any: return self._d2b.flat_perm_dev
    @property
    def _boxtree_to_dof_dev(self) -> Any: return self._b2d.flat_perm_dev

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
            assert self._boxtree.root_extent is not None
            re_f = float(self._boxtree.root_extent)
            fn = f"volumential_source_nft_re{re_f:.12g}".replace(".", "p")
            cp = (
                self._table_cache_path
                if self._table_cache_path is not None
                else os.path.join(_default_table_cache_dir(), f"{fn}.sqlite")
            )
            mgr_cls: Any = NearFieldInteractionTableManager
            self._table_manager = mgr_cls(
                cp, root_extent=re_f, dtype=self.real_dtype,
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
    def q_weights(self) -> pyopencl.array.Array:
        """Boxtree quadrature weights on device in boxtree user order."""
        return self._q_weights_dev

    def _ensure_tree(self) -> Any:
        if self._tree is None:
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )

            self._tree = build_particle_tree_from_box_tree(
                BoxtreePyOpenCLArrayContext(self._actx.queue),
                self._boxtree, self._q_points_host,
            )
        return self._tree

    def _ensure_traversal(self) -> Any:
        if self._traversal is None:
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )
            from boxtree.traversal import FMMTraversalBuilder

            ba = BoxtreePyOpenCLArrayContext(self._actx.queue)
            self._traversal, _ = FMMTraversalBuilder(ba)(ba, self._ensure_tree())
        return self._traversal

    def _ensure_tree_and_traversal(self) -> tuple[Any, Any]:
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
        self, *, density_discr: Discretization | None = None,
        backend: str | None = None,
        fmm_level_to_order: Callable[..., int] | None = None,
        fmm_order: int | None = None, pde_conforming: Any = ...,
        table_manager: NearFieldInteractionTableManager | None = None,
        near_field_table: Any = ...,
        table_cache_path: str | os.PathLike[str] | None = None,
        build_config: DuffyBuildConfig | None = None,
        dmk_eps: float | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
    ) -> VolumePotentialSource:
        """Return a shallow copy of this source with optional overrides."""
        be = self._backend if backend is None else backend
        l2o, fo = fmm_level_to_order, fmm_order
        if l2o is None and fo is None and be in _FMM_ORDER_BACKENDS:
            fo, l2o = (
                (self._fmm_order, None)
                if self._fmm_order is not None else (None, self._fmm_level_to_order)
            )
        kw: dict[str, Any] = {
            "backend": be, "fmm_level_to_order": l2o, "fmm_order": fo,
            "pde_conforming": (
                self._pde_conforming if pde_conforming is ... else pde_conforming
            ),
            "table_manager": (
                self._table_manager if table_manager is None else table_manager
            ),
            "near_field_table": (
                self._near_field_table
                if near_field_table is ... else near_field_table
            ),
            "table_cache_path": (
                self._table_cache_path
                if table_cache_path is None else table_cache_path
            ),
            "build_config": (
                self._build_config if build_config is None else build_config
            ),
            "dmk_eps": dmk_eps if dmk_eps is not None else (
                self._dmk_eps if be in _DMK_EPS_BACKENDS else None
            ),
            "extra_kwargs": (
                self._extra_kwargs if extra_kwargs is None else extra_kwargs
            ),
        }
        if density_discr is not None and density_discr is not self.density_discr:
            return type(self).from_discretization(self._actx, density_discr, **kw)
        return type(self)(
            self._actx, self._boxtree, self._q_order, _discr=self.density_discr,
            _perm_plans=(self._d2b, self._b2d), _snapshot_boxtree=False, **kw,
        )

    def boxtree_from_dof(
        self, actx: PyOpenCLArrayContext, dof_ary: Any
    ) -> pyopencl.array.Array:
        """Map a ``DOFArray`` (or scalar/flat array) into boxtree C-order."""
        q = actx.queue
        from arraycontext.typing import is_scalar_like

        if is_scalar_like(dof_ary):
            sv = _scalar_kernel_arg_value(dof_ary)
            dt = (
                self.complex_dtype if isinstance(sv, (complex, np.complexfloating))
                else self.real_dtype
            )
            arr = cla.empty(q, self.ndofs, dtype=dt)
            arr.fill(sv, queue=q)
            return arr
        flat = flatten(dof_ary, actx)
        if not isinstance(flat, cla.Array):
            flat = cla.to_device(q, np.ascontiguousarray(flat))
        elif not flat.flags.c_contiguous:
            flat = flat.copy(queue=q)
        if flat.size != self.ndofs:
            raise ValueError(
                f"Expected {self.ndofs} DOFs for VolumePotentialSource, "
                f"got {flat.size}"
            )
        return self._d2b.apply(q, flat, self._n_leaves, self._n_q)

    def dof_from_boxtree(self, actx: PyOpenCLArrayContext, ary: Any) -> Any:
        """Map a 1D boxtree-ordered array onto a ``DOFArray``."""
        q = actx.queue
        dev = to_device(q, ary, contiguous=True)
        if dev.size != self.ndofs:
            raise ValueError(
                f"Expected {self.ndofs} boxtree entries, got {dev.size}"
            )
        return self._unflatten_flat_dof(
            actx, self.density_discr,
            self._b2d.apply(q, dev, self._n_leaves, self._n_q),
        )

    def nodes_numpy(
        self, actx: PyOpenCLArrayContext | None = None
    ) -> tuple[np.ndarray, ...]:
        """Return host quadrature node coordinates in ``density_discr`` order."""
        ctx = self._actx if actx is None else actx
        return tuple(
            np.asarray(ctx.to_numpy(flatten(c, ctx)))
            for c in self.density_discr.nodes()
        )

    def dof_from_numpy(
        self, arr: Any, actx: PyOpenCLArrayContext | None = None
    ) -> Any:
        """Upload a NumPy array as a ``DOFArray`` on ``density_discr``."""
        ctx = self._actx if actx is None else actx
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            out = np.empty(arr.shape, dtype=object)
            for idx, comp in enumerate(arr.flat):
                out.flat[idx] = self.dof_from_numpy(comp, actx=ctx)
            return out
        na = np.asarray(arr)
        if na.size != self.ndofs:
            raise ValueError(
                f"Expected {self.ndofs} entries for VolumePotentialSource, "
                f"got shape {na.shape} ({na.size} entries)"
            )
        return self._unflatten_flat_dof(
            ctx, self.density_discr,
            cla.to_device(ctx.queue, np.ascontiguousarray(na.ravel())),
        )

    def to_numpy(
        self, dof: Any, actx: PyOpenCLArrayContext | None = None
    ) -> np.ndarray:
        """Convert a ``DOFArray``, device array, or component array to NumPy."""
        ctx = self._actx if actx is None else actx
        if isinstance(dof, np.ndarray) and dof.dtype == object:
            return np.stack(
                [self.to_numpy(c, actx=ctx) for c in dof.flat], axis=0
            ).reshape((*dof.shape, -1))
        if isinstance(dof, cla.Array):
            return np.asarray(dof.get(ctx.queue)).ravel()
        if isinstance(dof, np.ndarray):
            return np.asarray(dof).ravel()
        return np.asarray(ctx.to_numpy(flatten(dof, ctx))).ravel()

    def evaluate(
        self, kernel: Kernel, density: Any, *,
        actx: PyOpenCLArrayContext | None = None, to_numpy: bool = False,
        **kernel_kwargs: Any,
    ) -> Any:
        """Evaluate the volume potential :math:`V_G[f]` on ``density_discr``."""
        from meshmode.dof_array import DOFArray
        from pytential import bind, sym

        ctx = self._actx if actx is None else actx
        if isinstance(density, DOFArray):
            ddof = density
        elif isinstance(density, cla.Array):
            if density.size != self.ndofs:
                raise ValueError(
                    f"Expected {self.ndofs} entries for VolumePotentialSource, "
                    f"got shape {density.shape} ({density.size} entries)"
                )
            contig = (
                density if density.flags.c_contiguous
                else density.copy(queue=ctx.queue)
            )
            ddof = self._unflatten_flat_dof(ctx, self.density_discr, contig)
        else:
            ddof = self.dof_from_numpy(density, actx=ctx)
        expr = V(
            kernel, sym.var("_vol_density"),
            **{k: sym.var(k) for k in kernel_kwargs},
        )
        res = bind(self, expr)(ctx, _vol_density=ddof, **kernel_kwargs)
        return self.to_numpy(res, actx=ctx) if to_numpy else res

    @override
    def op_group_features(self, expr: IntG) -> tuple[Hashable, ...]:  # pyright: ignore[reportGeneralTypeIssues]
        """Group volume operators sharing source, densities, and base kernel."""
        from pytential.utils import sort_arrays_together

        return (
            expr.source,
            *sort_arrays_together(expr.source_kernels, expr.densities, key=str),
            expr.target_kernel.get_base_kernel(),
        )

    @override
    def preprocess_optemplate(
        self, name: Hashable, discretizations: GeometryCollection, expr: Any
    ) -> Any:  # pyright: ignore[reportGeneralTypeIssues]
        """Preprocess only :class:`IntG` nodes whose source is *name*."""
        return VolumePotentialPreprocessor(name, discretizations)(expr)

    def cost_model_compute_potential_insn(
        self, actx: PyOpenCLArrayContext, insn: ComputePotential,
        bound_expr: BoundExpression[Any], evaluate: Any,
        calibration_params: dict[str, float], per_box: bool,
    ) -> Any:
        """Cost modeling is not implemented for :class:`VolumePotentialSource`."""
        raise NotImplementedError(
            "cost_model_compute_potential_insn is not implemented for "
            "VolumePotentialSource"
        )

    def _active_leaf_level_range(self) -> tuple[int, int]:
        tob = self._boxtree._tree
        assert tob is not None
        lvs = np.asarray(tob.box_levels[tob.leaf_boxes], np.int64)
        return int(np.min(lvs)), int(np.max(lvs))

    def _get_level_tables(
        self, fetch_level: Callable[[int], NearFieldInteractionTable]
    ) -> NearFieldInteractionTable | list[NearFieldInteractionTable]:
        lo, hi = self._active_leaf_level_range()
        tbls = [fetch_level(lev) for lev in range(lo, hi + 1)]
        return tbls[0] if len(tbls) == 1 else tbls

    def _build_table_dict(
        self, unique_tks: tuple[Kernel, ...],
        kernel_args: Mapping[str, Any], queue: cl.CommandQueue,
    ) -> Any:
        if len(unique_tks) == 1:
            return self._get_table_for_kernel(unique_tks[0], kernel_args, queue)
        return {
            repr(k): self._get_table_for_kernel(k, kernel_args, queue)
            for k in unique_tks
        }

    def _coerce_boxtree_field(
        self, actx: PyOpenCLArrayContext, field: Any
    ) -> pyopencl.array.Array:
        from meshmode.dof_array import DOFArray

        if isinstance(field, DOFArray):
            return self.boxtree_from_dof(actx, field)
        dev = to_device(actx.queue, field, contiguous=True)
        if dev.ndim != 1 or dev.size != self.ndofs:
            raise ValueError(
                f"Expected a DOFArray or 1D boxtree-ordered array of length "
                f"{self.ndofs}, got shape {dev.shape}"
            )
        return dev

    def _unflatten_flat_dof(
        self, actx: PyOpenCLArrayContext, discr: Discretization,
        flat_dev: pyopencl.array.Array,
    ) -> Any:
        from meshmode.dof_array import DOFArray

        n0 = discr.nodes()[0]
        if len(n0) == 1:
            return DOFArray(
                actx, (to_tagged_cl_array(flat_dev.reshape(n0[0].shape)),)
            )
        return unflatten(
            actx.thaw(n0), to_tagged_cl_array(flat_dev.ravel()), actx, strict=False
        )

    def _interpolate_in_box(
        self, queue: cl.CommandQueue, tree: Any, trav: Any,
        rt: _TargetRoutingEntry, field_dev: pyopencl.array.Array,
        dtype: np.dtype[Any],
    ) -> pyopencl.array.Array:
        return interpolate_volume_potential(
            rt.in_box_coords_dev, trav, None, field_dev,
            potential_in_tree_order=False, dim=self.ambient_dim, tree=tree,
            queue=queue, q_order=self._q_order, dtype=dtype,
            leaves_near_ball_starts=rt.area_starts_dev,
            leaves_near_ball_lists=rt.area_lists_dev,
        )

    _get_table_for_kernel = _get_table_for_kernel_impl
    _eval_volume_potentials_boxtree = _eval_volume_potentials_boxtree_impl
    _eval_fmm_wrangler_backend = _eval_fmm_wrangler_backend_impl
    _eval_scalar_solver_backend = _eval_scalar_solver_backend_impl
    _eval_flatiron_bdmk_backend = _eval_flatiron_bdmk_backend_impl
    _build_target_routing_from_coords = _build_target_routing_from_coords_impl
    _get_target_routing = _get_target_routing_impl
    _extract_target_coords_host = _extract_target_coords_host_impl
    interpolate = _interpolate_impl
    _eval_target_from_boxtree = _eval_target_from_boxtree_impl

    def exec_compute_potential_insn(
        self, actx: PyOpenCLArrayContext, insn: ComputePotential,
        bound_expr: BoundExpression[Any], evaluate: Any,
    ) -> list[tuple[str, Any]]:
        """Execute a compiled :class:`ComputePotential` instruction."""
        kargs = evaluate_kernel_arguments(
            actx, evaluate, insn.kernel_arguments, flat=False
        )
        edens = [evaluate(d) for d in insn.densities]
        dbt = [self.boxtree_from_dof(actx, d) for d in edens]
        utks = tuple(dict.fromkeys(insn.target_kernels))
        tidx = {k: i for i, k in enumerate(utks)}
        odt = self.get_fmm_output_and_expansion_dtype(utks, edens[0])
        pots = self._eval_volume_potentials_boxtree(
            actx, utks, insn.source_kernels, dbt, kargs, odt
        )
        return [
            (
                o.name,
                self._eval_target_from_boxtree(
                    actx, o.target_name,
                    bound_expr.places.get_target_or_discretization(
                        o.target_name.geometry, o.target_name.discr_stage
                    ),
                    insn.target_kernels[o.target_kernel_index],
                    insn.source_kernels,
                    pots[tidx[insn.target_kernels[o.target_kernel_index]]],
                    dbt, kargs,
                ),
            )
            for o in insn.outputs
        ]
