# SPDX-License-Identifier: MIT
"""Core :class:`~volumential.source.VolumePotentialSource` implementation."""

from __future__ import annotations

import math
import os
import warnings
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, override

import numpy as np
from arraycontext import PyOpenCLArrayContext, flatten, unflatten
from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array

import modepy as mp
import pyopencl as cl
import pyopencl.array as cla
from meshmode.discretization import Discretization
from pytential.collection import GeometryCollection
from pytential.source import LayerPotentialSourceBase, evaluate_kernel_arguments
from pytential.symbolic.compiler import ComputePotential
from pytential.symbolic.execution import BoundExpression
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
    build_particle_tree_from_box_tree,
)
from volumential.source._discretization import (
    _boxtree_and_perms_from_discretization,
    _build_discretization_from_boxtree,
    _factor_leaf_permutation,
    _TargetRoutingEntry,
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
)
from volumential.source._symbolic import V, VolumePotentialPreprocessor
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig, NearFieldInteractionTable


if TYPE_CHECKING:
    import pyopencl.array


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
        ) -> tuple[
            bool,
            pyopencl.array.Array | None,
            pyopencl.array.Array | None,
            pyopencl.array.Array | None,
        ]:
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
        self._table_cache_warnings: dict[
            tuple[Any, ...], list[tuple[str, type[Warning]]]
        ] = {}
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
            root_extent=root_extent,  # pyright: ignore[reportArgumentType]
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
            assert self._boxtree.root_extent is not None
            root_extent_f = float(self._boxtree.root_extent)
            cache_path = self._table_cache_path
            if cache_path is None:
                root_tag = f"{root_extent_f:.12g}".replace(".", "p")
                cache_path = os.path.join(
                    _default_table_cache_dir(),
                    f"volumential_source_nft_re{root_tag}.sqlite",
                )
            self._table_manager = NearFieldInteractionTableManager(
                cache_path,
                root_extent=root_extent_f,  # pyright: ignore[reportArgumentType]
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
    def q_weights(self) -> pyopencl.array.Array:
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
    ) -> pyopencl.array.Array:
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
    def op_group_features(  # pyright: ignore[reportGeneralTypeIssues]
        self, expr: IntG
    ) -> tuple[Hashable, ...]:
        """Group volume operators sharing source, densities, and base kernel."""
        from pytential.utils import sort_arrays_together

        return (
            expr.source,
            *sort_arrays_together(expr.source_kernels, expr.densities, key=str),
            expr.target_kernel.get_base_kernel(),
        )

    @override
    def preprocess_optemplate(  # pyright: ignore[reportGeneralTypeIssues]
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
        assert tob is not None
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
        return _get_table_for_kernel_impl(self, knl, kernel_args, queue)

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
        densities_boxtree: list[pyopencl.array.Array],
        kernel_args: Mapping[str, Any],
        output_dtype: np.dtype[Any],
    ) -> list[pyopencl.array.Array]:
        """Evaluate *unique_target_kernels* at all boxtree nodes in user order."""
        return _eval_volume_potentials_boxtree_impl(
            self,
            actx,
            unique_target_kernels,
            source_kernels,
            densities_boxtree,
            kernel_args,
            output_dtype,
        )

    def _eval_fmm_wrangler_backend(
        self,
        backend: str,
        queue: cl.CommandQueue,
        trav: Any,
        unique_target_kernels: tuple[Kernel, ...],
        source_kernels: tuple[Kernel, ...],
        densities_boxtree: list[pyopencl.array.Array],
        scalar_args: dict[str, Any],
        scalar_args_key: tuple[tuple[str, Hashable], ...],
        output_dtype: np.dtype[Any],
    ) -> list[pyopencl.array.Array]:
        """Evaluate volume potentials via Sumpy or FMMLib FPND wrangler."""
        return _eval_fmm_wrangler_backend_impl(
            self,
            backend,
            queue,
            trav,
            unique_target_kernels,
            source_kernels,
            densities_boxtree,
            scalar_args,
            scalar_args_key,
            output_dtype,
        )

    def _eval_scalar_solver_backend(
        self,
        backend: str,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        knl: Kernel,
        density_dev: pyopencl.array.Array,
        scalar_args: dict[str, Any],
        scalar_args_key: tuple[tuple[str, Hashable], ...],
    ) -> pyopencl.array.Array:
        """Evaluate scalar volume potential via DMK/Box-DMK/Flatiron/PyDMK."""
        return _eval_scalar_solver_backend_impl(
            self,
            backend,
            queue,
            tree,
            trav,
            knl,
            density_dev,
            scalar_args,
            scalar_args_key,
        )

    def _eval_flatiron_bdmk_backend(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        unique_target_kernels: tuple[Kernel, ...],
        source_kernels: tuple[Kernel, ...],
        densities_boxtree: list[pyopencl.array.Array],
        scalar_args: dict[str, Any],
        scalar_args_key: tuple[tuple[str, Hashable], ...],
    ) -> list[pyopencl.array.Array]:
        """Evaluate volume potentials/gradients via ``make_flatiron_bdmk_solver``."""
        return _eval_flatiron_bdmk_backend_impl(
            self,
            queue,
            tree,
            unique_target_kernels,
            source_kernels,
            densities_boxtree,
            scalar_args,
            scalar_args_key,
        )

    # }}}

    # {{{ Target routing (self / in_box / out_box) and interpolation

    def _build_target_routing_from_coords(
        self,
        queue: cl.CommandQueue,
        tgt_coords_host: np.ndarray,
    ) -> _TargetRoutingEntry:
        """Build classification and ``AreaQuery`` routing for ``(dim, N)`` coords."""
        return _build_target_routing_from_coords_impl(self, queue, tgt_coords_host)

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
        return _get_target_routing_impl(self, actx, target_key, target_or_discr)

    def _coerce_boxtree_field(
        self,
        actx: PyOpenCLArrayContext,
        field: Any,
    ) -> pyopencl.array.Array:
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
        flat_dev: pyopencl.array.Array,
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
        field_dev: pyopencl.array.Array,
        dtype: np.dtype[Any],
    ) -> pyopencl.array.Array:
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
        return _extract_target_coords_host_impl(self, actx, targets)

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
        return _interpolate_impl(self, actx, field, targets)

    def _eval_target_from_boxtree(
        self,
        actx: PyOpenCLArrayContext,
        target_key: Hashable,
        target_or_discr: Any,
        target_kernel: Kernel,
        source_kernels: tuple[Kernel, ...],
        pot_boxtree: pyopencl.array.Array,
        densities_boxtree: list[pyopencl.array.Array],
        kernel_args: Mapping[str, Any],
    ) -> Any:
        """Route a solved boxtree potential to *target_or_discr*."""
        return _eval_target_from_boxtree_impl(
            self,
            actx,
            target_key,
            target_or_discr,
            target_kernel,
            source_kernels,
            pot_boxtree,
            densities_boxtree,
            kernel_args,
        )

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

