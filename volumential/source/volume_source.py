# SPDX-License-Identifier: MIT
"""Core :class:`~volumential.source.VolumePotentialSource` and symbolic ``V``."""

from __future__ import annotations

import math
import os
import warnings
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, override

import numpy as np
from arraycontext import PyOpenCLArrayContext, flatten, unflatten
from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array
from constantdict import constantdict

import modepy as mp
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
from volumential.source import _evaluation as _ev, _helpers as _h, _routing as _rt
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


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
        kargs = constantdict({k: componentwise(self.rec_arith, v)
                              for k, v in expr.kernel_arguments.items()})
        kw = ({"qbx_forced_limit": None}
              if expr.source.geometry == self.geometry else {})
        return replace(expr, densities=dens, kernel_arguments=kargs, **kw)

def _local_axis_reversal_perm(dim: int, q_order: int) -> np.ndarray:
    g = np.arange(q_order**dim, dtype=np.int32).reshape((q_order,) * dim)
    return np.ascontiguousarray(
        np.transpose(g, tuple(reversed(range(dim)))).ravel(), np.int32
    )

def _factor_leaf_permutation(perm: np.ndarray, n_leaves: int, n_q: int):
    if n_leaves == 0 or n_q == 0:
        return None, np.arange(n_q, dtype=np.int32), True
    p2d = np.asarray(perm, np.int32).reshape(n_leaves, n_q)
    lp, loc = p2d // n_q, p2d % n_q
    if not np.all(lp == lp[:, :1]):
        return None, None, False
    local_p = np.ascontiguousarray(loc[0], np.int32)
    if not np.all(loc == local_p[None]):
        return None, None, False
    lids = np.ascontiguousarray(lp[:, 0], np.int32)
    return (None if np.array_equal(lids, np.arange(n_leaves, dtype=np.int32))
            else lids), local_p, True

def _build_discr(actx, boxtree: BoxTree, q_order: int):
    tob = boxtree._tree
    assert tob is not None and boxtree.root_extent is not None
    if (dim := int(tob.dimensions)) not in (1, 2, 3) or q_order < 1:
        raise ValueError(f"invalid dim={dim} or q_order={q_order}")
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
    return (Discretization(actx, mesh, GaussLegendreTensorProductGroupFactory(
        q_order - 1)), _local_axis_reversal_perm(dim, q_order))

def _boxtree_from_discr(actx, discr: Discretization):
    dim = int(discr.ambient_dim)
    if discr.dim != dim or dim not in (1, 2, 3) or not discr.groups:
        raise ValueError(f"expected non-empty volume discr (dim={dim})")
    q_orders, mins, maxs = set(), [], []
    for g in discr.groups:
        if not isinstance(g, GaussLegendreTensorProductElementGroup):
            raise TypeError(f"expected GaussLegendre group, got {type(g).__name__}")
        q_orders.add(int(g.order) + 1)
        mn = np.asarray(g.mesh_el_group.nodes, np.float64)
        mins.append(np.min(mn, axis=2))
        maxs.append(np.max(mn, axis=2))
    if len(q_orders) != 1:
        raise ValueError(f"non-uniform quadrature orders {sorted(q_orders)}")
    qo = next(iter(q_orders))
    lo, hi = np.concatenate(mins, axis=1), np.concatenate(maxs, axis=1)
    ext, nel = hi - lo, int(lo.shape[1])
    if nel == 0:
        raise ValueError("discr has no elements")
    rlo, rhi = np.min(lo, axis=1), np.max(hi, axis=1)
    rext = float(np.max(rsp := rhi - rlo))
    if rext <= 0.0 or not np.allclose(rsp, rext, rtol=1e-11, atol=1e-12 * rext):
        raise ValueError(f"expected cubic positive root, got {rsp.tolist()}")
    h = np.mean(ext, axis=0)
    if np.any((h <= 0.0) | ~np.all(
        np.isclose(ext, h[None], rtol=1e-11, atol=1e-12 * rext), 0
    )):
        raise ValueError("discr contains non-cubic or non-axis-aligned element")
    lv_f = np.log2(rext / h)
    lv_el = np.rint(lv_f).astype(np.int64)
    if np.any((lv_el < 0) | (np.abs(lv_f - lv_el) > 1e-9)):
        raise ValueError("element extent is not a dyadic fraction of root_extent")
    gf = (0.5 * (lo + hi) - rlo[:, None]) / h[None] - 0.5
    gr = np.rint(gf)
    if not np.all(np.isclose(gf, gr, atol=1e-8)):
        raise ValueError("element center does not align with dyadic boxtree grid")
    lkeys, k2e = [], {}
    for iel, (lv, g) in enumerate(
        zip(lv_el.tolist(), gr.astype(np.int64).T.tolist(), strict=True)
    ):
        if (key := (lv, tuple(g))) in k2e:
            raise ValueError(f"duplicate dyadic box key {key}")
        k2e[key] = iel
        lkeys.append(key)
    vsum = float(np.sum(np.exp2(-dim * lv_el.astype(np.float64))))
    if not math.isclose(vsum, 1.0, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"discr does not partition root box ({vsum:.12g})")
    bt = BoxTree()
    bt.generate_uniform_boxtree(actx.queue, nlevels=1, root_extent=rext,
                                root_vertex=rlo.astype(np.float64))  # pyright: ignore[reportArgumentType]
    bt._tree = _tree_of_boxes_from_leaf_keys(bt._tree, lkeys)
    bt._sync_device_views()
    if bt.n_active_boxes != nel:
        raise ValueError(f"discr not 2:1 balanced ({nel} -> {bt.n_active_boxes})")
    tob = bt._tree
    leaves = np.asarray(tob.leaf_boxes, np.int64)
    lvs = np.asarray(tob.box_levels[leaves], np.int64)
    exts = rext * np.exp2(-lvs.astype(np.float64))
    bgi = np.rint((np.asarray(tob.box_centers[:, leaves], np.float64) - rlo[:, None])
                  / exts[None] - 0.5).astype(np.int64).T
    l2e = np.empty(nel, np.int32)
    for li, (lv, g) in enumerate(zip(lvs.tolist(), bgi.tolist(), strict=True)):
        if (key := (lv, tuple(g))) not in k2e:
            raise ValueError(f"reconstructed leaf {key} missing from discr")
        l2e[li] = k2e[key]
    nq, lp = qo**dim, _local_axis_reversal_perm(dim, qo)
    d2b = np.ascontiguousarray((l2e[:, None] * nq + lp[None]).ravel(), np.int32)
    qpts = QuadratureOnBoxTree(
        bt, mp.LegendreGaussQuadrature(qo - 1, force_dim_axis=True)
    ).get_q_points_host()
    dnodes = np.stack([actx.to_numpy(flatten(c, actx, leaf_class=None))
                       for c in discr.nodes()], -1)
    tol = 1e-11 * max(1.0, rext)
    if float(np.max(np.abs(dnodes[d2b] - qpts))) > tol:
        d2b = np.empty(nel * nq, np.int32)
        for li in range(nel):
            iel = int(l2e[li])
            ds = np.linalg.norm(qpts[li * nq : (li + 1) * nq, None]
                                - dnodes[None, iel * nq : (iel + 1) * nq], axis=-1)
            m = np.argmin(ds, axis=1)
            if len(np.unique(m)) != nq or float(np.max(np.min(ds, 1))) > tol:
                raise ValueError(f"GL nodes mismatch on element {iel}")
            d2b[li * nq : (li + 1) * nq] = iel * nq + m.astype(np.int32)
    b2d = np.empty_like(d2b)
    b2d[d2b] = np.arange(len(d2b), dtype=np.int32)
    return bt, qo, d2b, np.ascontiguousarray(b2d)

@dataclass(frozen=True)
class _PermPlan:
    factored: bool
    leaf_map_dev: Any
    local_perm_dev: Any
    flat_perm_dev: Any
    @classmethod
    def from_array(cls, q, perm: np.ndarray, nlv: int, nq: int) -> _PermPlan:
        lm, lp, ok = _factor_leaf_permutation(perm, nlv, nq)
        if ok:
            return cls(True, None if lm is None else cla.to_device(q, lm),
                       cla.to_device(q, lp), None)
        return cls(False, None, None,
                   cla.to_device(q, np.ascontiguousarray(perm, np.int32)))
    def apply(self, q, flat, nlv: int, nq: int):
        if self.factored:
            return permute_leaf_dofs(
                q, flat.reshape(nlv, nq), self.local_perm_dev,
                leaf_map_dev=self.leaf_map_dev,
            )[0].ravel()
        return cla.take(flat.ravel(), self.flat_perm_dev, queue=q)


class VolumePotentialSource(LayerPotentialSourceBase):
    """First-class :mod:`pytential` potential source for Volumential box meshes."""

    def __init__(
        self, actx: PyOpenCLArrayContext, boxtree: BoxTree, q_order: int, *,
        backend: str = "auto", fmm_level_to_order: Callable[..., int] | None = None,
        fmm_order: int | None = None, pde_conforming: Any = None,
        table_manager: NearFieldInteractionTableManager | None = None,
        near_field_table: Any = None,
        table_cache_path: str | os.PathLike[str] | None = None,
        build_config: DuffyBuildConfig | None = None, dmk_eps: float | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
        _discr: Discretization | None = None,
        _dof_to_boxtree: np.ndarray | None = None,
        _boxtree_to_dof: np.ndarray | None = None,
        _perm_plans: tuple[_PermPlan, _PermPlan] | None = None,
        _snapshot_boxtree: bool = True,
    ) -> None:
        if backend not in _h._SUPPORTED_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}")
        if fmm_order is not None and fmm_level_to_order is not None:
            raise TypeError("may not specify both fmm_order and fmm_level_to_order")
        if q_order < 1:
            raise ValueError(f"q_order must be >= 1, got {q_order}")
        eps = float(_h._DEFAULT_DMK_EPS if dmk_eps is None else dmk_eps)
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"dmk_eps must be finite and positive, got {dmk_eps!r}")
        if backend in ("flatiron_bdmk", "bdmk") and not (8e-13 <= eps < 1.0):
            raise ValueError(f"backend={backend!r} requires dmk_eps in [8e-13, 1.0)")
        if (fmm_order is not None or fmm_level_to_order is not None) and (
            backend not in _h._FMM_ORDER_BACKENDS
        ):
            warnings.warn(f"backend={backend!r} ignores fmm_order/level_to_order",
                          UserWarning, stacklevel=2)
        if dmk_eps is not None and backend not in _h._DMK_EPS_BACKENDS:
            warnings.warn(f"backend={backend!r} ignores dmk_eps",
                          UserWarning, stacklevel=2)
        self._actx = actx
        self._boxtree = boxtree.copy() if _snapshot_boxtree else boxtree
        self._q_order, self._backend = int(q_order), backend
        self._fmm_order = fmm_order
        oi = (int(fmm_order) if fmm_order is not None
              else min(16, max(10, 2 * self._q_order + 4)))
        self._fmm_level_to_order = (
            fmm_level_to_order if fmm_level_to_order is not None
            else (lambda k, ka, tr, lv, _o=oi: _o)
        )
        self._pde_conforming, self._table_manager = pde_conforming, table_manager
        self._near_field_table, self._build_config = near_field_table, build_config
        self._dmk_eps = eps
        self._table_cache_path = (
            None if table_cache_path is None else os.fspath(table_cache_path)
        )
        self._extra_kwargs: dict[str, Any] = dict(extra_kwargs or {})
        if unk := sorted(
            set(self._extra_kwargs) - _h._BACKEND_EXTRA_KWARGS[backend]
        ):
            warnings.warn(
                f"VolumePotentialSource(backend={backend!r}) does not use "
                f"extra_kwargs keys {unk}; they will be ignored.",
                UserWarning, stacklevel=2,
            )
        if _discr is None:
            discr, lp = _build_discr(actx, self._boxtree, self._q_order)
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
            self._d2b, self._b2d = (_perm_plans if _perm_plans is not None else (
                _PermPlan.from_array(actx.queue, _dof_to_boxtree,  # type: ignore[arg-type]
                                     self._n_leaves, self._n_q),
                _PermPlan.from_array(actx.queue, _boxtree_to_dof,  # type: ignore[arg-type]
                                     self._n_leaves, self._n_q),
            ))
        self._quadrature = QuadratureOnBoxTree(
            self._boxtree,
            mp.LegendreGaussQuadrature(self._q_order - 1, force_dim_axis=True),
        )
        self._q_points_host = qph = self._quadrature.get_q_points_host()
        self._q_weights_host = self._quadrature.get_q_weights_host()
        self._q_points_dev = _h._upload_coord_obj_array(
            actx.queue, qph.T, qph.dtype
        )
        self._q_weights_dev = cla.to_device(
            actx.queue, np.ascontiguousarray(self._q_weights_host)
        )
        self._tree = self._traversal = None
        self._table_cache: dict[tuple[Any, ...], Any] = {}
        self._table_cache_warnings: dict[tuple[Any, ...], list[Any]] = {}
        self._solver_cache: dict[tuple[Any, ...], Any] = {}
        self._target_routing_cache: dict[int, tuple[weakref.ref[Any], Any]] = {}

    @classmethod
    def from_box(
        cls, actx: PyOpenCLArrayContext, q_order: int, nlevels: int,
        bbox: Sequence[tuple[float, float]] | None = None, *,
        dim: int | None = None, **kwargs: Any,
    ) -> VolumePotentialSource:
        """Create a uniform :class:`VolumePotentialSource` over a cubic box."""
        bseq = (tuple((-0.5, 0.5) for _ in range(2 if dim is None else int(dim)))
                if bbox is None else tuple((float(a), float(b)) for a, b in bbox))
        if dim is not None and int(dim) != len(bseq):
            raise ValueError(f"dim={dim} != len(bbox)={len(bseq)}")
        lows = np.array([lo for lo, _ in bseq], np.float64)
        spans = np.array([hi for _, hi in bseq], np.float64) - lows
        rext = float(np.max(spans))
        if np.any(spans <= 0.0) or not np.allclose(
            spans, rext, rtol=1e-11, atol=1e-12 * rext
        ):
            raise ValueError(f"from_box requires equal positive extents: {spans}")
        bt = BoxTree()
        bt.generate_uniform_boxtree(actx.queue, nlevels=int(nlevels),
                                    root_extent=rext, root_vertex=lows)  # pyright: ignore[reportArgumentType]
        return cls(actx, bt, q_order, _snapshot_boxtree=False, **kwargs)

    @classmethod
    def from_meshgen(
        cls, actx: PyOpenCLArrayContext, mesh: MeshGenBase, **kwargs: Any
    ) -> VolumePotentialSource:
        """Wrap an existing :class:`~volumential.mesh.meshgen.MeshGenBase`."""
        if not isinstance(mesh, MeshGenBase):
            raise TypeError(f"expected MeshGenBase, got {type(mesh).__name__}")
        return cls(actx, mesh.boxtree, mesh.degree, **kwargs)

    @classmethod
    def from_boxtree(
        cls, actx: PyOpenCLArrayContext, boxtree: BoxTree, q_order: int,
        **kwargs: Any,
    ) -> VolumePotentialSource:
        """Wrap an existing :class:`~volumential.mesh.tree.BoxTree`."""
        if not isinstance(boxtree, BoxTree):
            raise TypeError(f"expected BoxTree, got {type(boxtree).__name__}")
        return cls(actx, boxtree, q_order, **kwargs)

    @classmethod
    def from_discretization(
        cls, actx: PyOpenCLArrayContext, discr: Discretization, **kwargs: Any
    ) -> VolumePotentialSource:
        """Wrap an existing Gauss-Legendre ``Discretization``."""
        if not isinstance(discr, Discretization):
            raise TypeError(f"expected Discretization, got {type(discr).__name__}")
        bt, qo, d2b, b2d = _boxtree_from_discr(actx, discr)
        return cls(actx, bt, qo, _discr=discr, _dof_to_boxtree=d2b,
                   _boxtree_to_dof=b2d, _snapshot_boxtree=False, **kwargs)

    _d2b_factored = property(lambda s: s._d2b.factored)
    _b2d_factored = property(lambda s: s._b2d.factored)
    _d2b_leaf_map_dev = property(lambda s: s._d2b.leaf_map_dev)
    _b2d_leaf_map_dev = property(lambda s: s._b2d.leaf_map_dev)
    _dof_to_boxtree_dev = property(lambda s: s._d2b.flat_perm_dev)
    _boxtree_to_dof_dev = property(lambda s: s._b2d.flat_perm_dev)
    boxtree = property(
        lambda s: s._boxtree,
        doc="Underlying :class:`~volumential.mesh.tree.BoxTree`.",
    )
    q_order = property(lambda s: s._q_order, doc="1D GL nodes per box axis.")
    backend = property(lambda s: s._backend, doc="Selected volume backend name.")
    fmm_level_to_order = property(
        lambda s: s._fmm_level_to_order, doc="FMM expansion order callable."
    )
    pde_conforming = property(
        lambda s: s._pde_conforming, doc="PDE-conforming leaf setting."
    )
    extra_kwargs = property(
        lambda s: dict(s._extra_kwargs), doc="Extra backend keyword arguments."
    )
    q_points = property(
        lambda s: s._q_points_dev, doc="Device quadrature nodes ``(dim,)``."
    )
    q_weights = property(
        lambda s: s._q_weights_dev, doc="Device quadrature weights."
    )
    tree = property(lambda s: s._ensure_tree(), doc="Particle ``boxtree.Tree``.")
    traversal = property(
        lambda s: s._ensure_traversal(), doc="FMM traversal for :attr:`tree`."
    )

    @property
    def table_manager(self) -> NearFieldInteractionTableManager:
        """SQLite near-field interaction table manager."""
        if self._table_manager is None:
            re_f = float(self._boxtree.root_extent)
            fn = f"volumential_source_nft_re{re_f:.12g}".replace(".", "p")
            cp = (self._table_cache_path if self._table_cache_path is not None
                  else os.path.join(_h._default_table_cache_dir(), f"{fn}.sqlite"))
            mgr_cls: Any = NearFieldInteractionTableManager
            self._table_manager = mgr_cls(
                cp, root_extent=re_f, dtype=self.real_dtype, queue=self._actx.queue
            )
        return self._table_manager

    def _ensure_tree(self) -> Any:
        if self._tree is None:
            from boxtree.array_context import PyOpenCLArrayContext as BtActx

            self._tree = build_particle_tree_from_box_tree(
                BtActx(self._actx.queue), self._boxtree, self._q_points_host
            )
        return self._tree

    def _ensure_traversal(self) -> Any:
        if self._traversal is None:
            from boxtree.array_context import PyOpenCLArrayContext as BtActx
            from boxtree.traversal import FMMTraversalBuilder

            ba = BtActx(self._actx.queue)
            self._traversal, _ = FMMTraversalBuilder(ba)(ba, self._ensure_tree())
        return self._traversal

    def _ensure_tree_and_traversal(self):
        return self._ensure_tree(), self._ensure_traversal()

    def _check_ndofs(self, size: int) -> None:
        if size != self.ndofs:
            raise ValueError(f"Expected {self.ndofs} DOFs, got {size}")

    def copy(
        self, *, density_discr: Discretization | None = None,
        backend: str | None = None,
        fmm_level_to_order: Callable[..., int] | None = None,
        fmm_order: int | None = None, pde_conforming: Any = ...,
        table_manager: NearFieldInteractionTableManager | None = None,
        near_field_table: Any = ...,
        table_cache_path: str | os.PathLike[str] | None = None,
        build_config: DuffyBuildConfig | None = None, dmk_eps: float | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
    ) -> VolumePotentialSource:
        """Return a shallow copy of this source with optional overrides."""
        be = self._backend if backend is None else backend
        l2o, fo = fmm_level_to_order, fmm_order
        if l2o is None and fo is None and be in _h._FMM_ORDER_BACKENDS:
            fo, l2o = ((self._fmm_order, None) if self._fmm_order is not None
                       else (None, self._fmm_level_to_order))
        ov = {"pde_conforming": pde_conforming, "near_field_table": near_field_table}
        opt = {"table_manager": table_manager, "table_cache_path": table_cache_path,
               "build_config": build_config, "extra_kwargs": extra_kwargs}
        kw = {
            "backend": be, "fmm_level_to_order": l2o, "fmm_order": fo,
            **{k: getattr(self, f"_{k}") if v is ... else v for k, v in ov.items()},
            **{k: getattr(self, f"_{k}") if v is None else v
               for k, v in opt.items()},
            "dmk_eps": dmk_eps if dmk_eps is not None else (
                self._dmk_eps if be in _h._DMK_EPS_BACKENDS else None),
        }
        if density_discr is not None and density_discr is not self.density_discr:
            return type(self).from_discretization(self._actx, density_discr, **kw)
        return type(self)(
            self._actx, self._boxtree, self._q_order, _discr=self.density_discr,
            _perm_plans=(self._d2b, self._b2d), _snapshot_boxtree=False, **kw,
        )

    def boxtree_from_dof(self, actx: PyOpenCLArrayContext, dof_ary: Any) -> Any:
        """Map a ``DOFArray`` (or scalar/flat array) into boxtree C-order."""
        q = actx.queue
        from arraycontext.typing import is_scalar_like

        if is_scalar_like(dof_ary):
            sv = _h._scalar_kernel_arg_value(dof_ary)
            dt = (self.complex_dtype if isinstance(sv, (complex, np.complexfloating))
                  else self.real_dtype)
            arr = cla.empty(q, self.ndofs, dtype=dt)
            arr.fill(sv, queue=q)
            return arr
        flat = to_device(q, flatten(dof_ary, actx), contiguous=True)
        self._check_ndofs(flat.size)
        return self._d2b.apply(q, flat, self._n_leaves, self._n_q)

    def dof_from_boxtree(self, actx: PyOpenCLArrayContext, ary: Any) -> Any:
        """Map a 1D boxtree-ordered array onto a ``DOFArray``."""
        dev = to_device(actx.queue, ary, contiguous=True)
        self._check_ndofs(dev.size)
        return self._unflatten_flat_dof(
            actx, self.density_discr,
            self._b2d.apply(actx.queue, dev, self._n_leaves, self._n_q),
        )

    def nodes_numpy(
        self, actx: PyOpenCLArrayContext | None = None
    ) -> tuple[np.ndarray, ...]:
        """Return host quadrature node coordinates in ``density_discr`` order."""
        ctx = self._actx if actx is None else actx
        return tuple(np.asarray(ctx.to_numpy(flatten(c, ctx)))
                     for c in self.density_discr.nodes())

    def dof_from_numpy(
        self, arr: Any, actx: PyOpenCLArrayContext | None = None
    ) -> Any:
        """Upload a NumPy array as a ``DOFArray`` on ``density_discr``."""
        ctx = self._actx if actx is None else actx

        def _one(item: Any) -> Any:
            na = np.asarray(item)
            self._check_ndofs(na.size)
            return self._unflatten_flat_dof(
                ctx,
                self.density_discr,
                cla.to_device(ctx.queue, np.ascontiguousarray(na.ravel())),
            )

        return _h._map_obj_array(arr, _one)

    def to_numpy(
        self, dof: Any, actx: PyOpenCLArrayContext | None = None
    ) -> np.ndarray:
        """Convert a ``DOFArray``, device array, or component array to NumPy."""
        ctx = self._actx if actx is None else actx
        if isinstance(dof, np.ndarray) and dof.dtype == object:
            return np.stack([self.to_numpy(c, actx=ctx) for c in dof.flat], 0
                            ).reshape((*dof.shape, -1))
        if isinstance(dof, cla.Array):
            return np.asarray(dof.get(ctx.queue)).ravel()
        if isinstance(dof, np.ndarray):
            return np.asarray(dof).ravel()
        return np.asarray(ctx.to_numpy(flatten(dof, ctx))).ravel()

    def make_wideband_far_field_evaluator(
        self,
        k: complex,
        *,
        tol: float | None = None,
        include_near_field: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Build a reusable 2D/3D wideband Helmholtz far-field adapter.

        Lazily delegates to ``make_wideband_far_field_evaluator`` in
        :mod:`volumential.fmm.wideband_helmholtz_2d` or
        :mod:`volumential.fmm.wideband_helmholtz_3d`, binding this source's
        boxtree quadrature nodes and weights directly.
        """
        factory = _ev._load_wideband_far_field_factory(self.ambient_dim)
        eff_tol = self._dmk_eps if tol is None else float(tol)
        return factory(
            np.ascontiguousarray(self._q_points_host.T),
            weights=self._q_weights_host,
            k=k,
            tol=eff_tol,
            include_near_field=include_near_field,
            **kwargs,
        )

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
            self._check_ndofs(density.size)
            ddof = self._unflatten_flat_dof(
                ctx, self.density_discr,
                to_device(ctx.queue, density, contiguous=True),
            )
        else:
            ddof = self.dof_from_numpy(density, actx=ctx)
        expr = V(kernel, sym.var("_vol_density"),
                 **{k: sym.var(k) for k in kernel_kwargs})
        res = bind(self, expr)(ctx, _vol_density=ddof, **kernel_kwargs)
        return self.to_numpy(res, actx=ctx) if to_numpy else res

    @override
    def op_group_features(self, expr: IntG) -> tuple[Hashable, ...]:  # pyright: ignore[reportGeneralTypeIssues]
        """Group volume operators sharing source, densities, and base kernel."""
        from pytential.utils import sort_arrays_together

        return (expr.source,
                *sort_arrays_together(expr.source_kernels, expr.densities, key=str),
                expr.target_kernel.get_base_kernel())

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
        raise NotImplementedError("cost_model_compute_potential_insn unimplemented")

    def _active_leaf_level_range(self):
        tob = self._boxtree._tree
        lvs = np.asarray(tob.box_levels[tob.leaf_boxes], np.int64)
        return int(np.min(lvs)), int(np.max(lvs))

    def _get_level_tables(self, fetch_level):
        lo, hi = self._active_leaf_level_range()
        tbls = [fetch_level(lev) for lev in range(lo, hi + 1)]
        return tbls[0] if len(tbls) == 1 else tbls

    def _build_table_dict(self, utks, kargs, q):
        if len(utks) == 1:
            return self._get_table_for_kernel(utks[0], kargs, q)
        return {repr(k): self._get_table_for_kernel(k, kargs, q) for k in utks}

    def _coerce_boxtree_field(self, actx, field):
        from meshmode.dof_array import DOFArray

        if isinstance(field, DOFArray):
            return self.boxtree_from_dof(actx, field)
        dev = to_device(actx.queue, field, contiguous=True)
        if dev.ndim != 1 or dev.size != self.ndofs:
            raise ValueError(f"Expected 1D length {self.ndofs}, got {dev.shape}")
        return dev

    def _unflatten_flat_dof(self, actx, discr, flat_dev):
        from meshmode.dof_array import DOFArray

        n0 = discr.nodes()[0]
        if len(n0) == 1:
            t = to_tagged_cl_array(flat_dev.reshape(n0[0].shape))
            return DOFArray(actx, (t,))
        return unflatten(
            actx.thaw(n0), to_tagged_cl_array(flat_dev.ravel()), actx, strict=False
        )

    def _interpolate_in_box(self, q, tree, trav, rt, field_dev, dt):
        return interpolate_volume_potential(
            rt.in_box_coords_dev, trav, None, field_dev,
            potential_in_tree_order=False, dim=self.ambient_dim, tree=tree, queue=q,
            q_order=self._q_order, dtype=dt,
            leaves_near_ball_starts=rt.area_starts_dev,
            leaves_near_ball_lists=rt.area_lists_dev,
        )

    _get_table_for_kernel = _ev._get_table_for_kernel_impl
    _eval_volume_potentials_boxtree = _ev._eval_volume_potentials_boxtree_impl
    _eval_fmm_wrangler_backend = _ev._eval_fmm_wrangler_backend_impl
    _eval_scalar_solver_backend = _ev._eval_scalar_solver_backend_impl
    _eval_flatiron_bdmk_backend = _ev._eval_flatiron_bdmk_backend_impl
    _build_target_routing_from_coords = _rt._build_target_routing_from_coords_impl
    _get_target_routing = _rt._get_target_routing_impl
    _extract_target_coords_host = _rt._extract_target_coords_host_impl
    interpolate = _rt._interpolate_impl
    _eval_target_from_boxtree = _rt._eval_target_from_boxtree_impl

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
        return [(o.name, self._eval_target_from_boxtree(
            actx, o.target_name,
            bound_expr.places.get_target_or_discretization(
                o.target_name.geometry, o.target_name.discr_stage
            ), insn.target_kernels[o.target_kernel_index], insn.source_kernels,
            pots[tidx[insn.target_kernels[o.target_kernel_index]]], dbt, kargs,
        )) for o in insn.outputs]
