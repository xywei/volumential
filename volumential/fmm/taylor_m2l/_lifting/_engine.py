# SPDX-License-Identifier: MIT
"""Shared-T2E/E2E vector/tensor lifted TaylorM2L engine and solver factories."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import HostScratchPool
from volumential.fmm.taylor_m2l._lifting._diff_ops import (
    diff_op_gradient,
    diff_op_hessian,
)
from volumential.fmm.taylor_m2l._lifting._dispatch import (
    _build_vector_lifting_tables,
    _VectorConeLiftingTables,
)
from volumential.fmm.taylor_m2l._lifting._kernels import (
    _lift_1ch_acc_sched,
    _lift_2ch_acc_sched,
    clear_lifting_native_c_cache,
    taylor_exp_lift_1ch_schedule,
    taylor_exp_lift_1ch_vec_schedule,
    taylor_exp_lift_2ch_schedule,
    taylor_exp_lift_2ch_vec_schedule,
)
from volumential.fmm.taylor_m2l._lifting._specs import (
    PlaneWaveLiftingSpec,
    lifting_spec_from_diff_op,
    lifting_spec_kelvin_elasticity,
    lifting_spec_stokeslet,
)
from volumential.fmm.taylor_m2l._lifting._vec_native_c import (
    _run_level_vec_m2l_native_c_impl,
)
from volumential.fmm.taylor_m2l._lifting._vec_opencl import (
    _run_level_vec_m2l_opencl_impl,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


class VectorLiftedTaylorM2LEngine:
    """Multi-component vector/tensor ``TaylorM2L`` far-field solver sharing ONE
    scalar ``T2E``/``E2E`` basis and table across all output/source components.

    Computes

    .. math::

        u_i(\\mathbf{x}) = \\sum_{j=0}^{n_{\\text{src}}-1}
        \\int_{\\Omega_{\\text{far}}} K_{ij}(\\mathbf{x} - \\mathbf{y})\\,
        f_j(\\mathbf{y})\\, d\\mathbf{y}, \\qquad i = 0, \\dots,
        n_{\\text{out}} - 1,

    running ``T2E`` and ``E2E`` only ``n_src`` times (not ``n_out * n_src``
    times), applying the exact :math:`n_{\\text{out}} \\times n_{\\text{src}}`
    plane-wave lifting symbol contraction in exponential space, and running
    ``E2T`` only ``n_out`` times — supporting both OpenCL and
    ``backend="loopty-c"`` (Native-C AVX-512) on uniform and 2:1-balanced
    adaptive trees in 2D and 3D.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree_or_plan: Any,
        *,
        quad_order: int,
        kernels_grid: Sequence[Sequence[Any]],
        specs_grid: Sequence[Sequence[PlaneWaveLiftingSpec]],
        config: Any | None = None,
        dtype: Any = np.float64,
        kernel_extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the shared-``T2E``/``E2E`` vector lifted engine."""
        from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel
        from volumential.fmm.taylor_m2l.engine import (
            TaylorM2LConfig,
            TaylorM2LFarFieldEngine,
        )

        self.n_out: int = len(specs_grid)
        self.n_src: int = len(specs_grid[0])
        if self.n_out < 1 or self.n_src < 1:
            raise ValueError("specs_grid must be non-empty")
        self.specs_grid: tuple[tuple[PlaneWaveLiftingSpec, ...], ...] = tuple(
            tuple(row) for row in specs_grid
        )
        self.kernels_grid: tuple[tuple[Any, ...], ...] = tuple(
            tuple(row) for row in kernels_grid
        )
        if len(self.kernels_grid) != self.n_out or any(
            len(r) != self.n_src for r in self.specs_grid
        ) or any(len(r) != self.n_src for r in self.kernels_grid):
            raise ValueError(
                "specs_grid and kernels_grid must be rectangular with identical "
                "shape (n_out, n_src)"
            )
        spec0 = self.specs_grid[0][0]
        self.dim: int = spec0.dim
        self.n_channels: int = spec0.n_channels
        for i in range(self.n_out):
            for j in range(self.n_src):
                sp_ij = self.specs_grid[i][j]
                if (
                    sp_ij.dim != spec0.dim
                    or sp_ij.n_channels != spec0.n_channels
                    or sp_ij.base_kind != spec0.base_kind
                    or sp_ij.pde_order != spec0.pde_order
                    or abs(sp_ij.kappa - spec0.kappa) > 1e-14
                ):
                    raise ValueError(
                        f"specs_grid[{i}][{j}] ({sp_ij.label!r}) is incompatible "
                        f"with anchor spec {spec0.label!r}: expected "
                        f"(dim={spec0.dim}, n_channels={spec0.n_channels}, "
                        f"base_kind={spec0.base_kind!r}, "
                        f"pde_order={spec0.pde_order}, kappa={spec0.kappa}), got "
                        f"(dim={sp_ij.dim}, n_channels={sp_ij.n_channels}, "
                        f"base_kind={sp_ij.base_kind!r}, "
                        f"pde_order={sp_ij.pde_order}, kappa={sp_ij.kappa})"
                    )
        anchor_parsed = parse_taylor_kernel(
            self.kernels_grid[0][0],
            kernel_extra_kwargs=kernel_extra_kwargs,
        )
        for i in range(self.n_out):
            for j in range(self.n_src):
                pk_ij = parse_taylor_kernel(
                    self.kernels_grid[i][j],
                    kernel_extra_kwargs=kernel_extra_kwargs,
                )
                if (
                    pk_ij.dim != anchor_parsed.dim
                    or pk_ij.pde_order != anchor_parsed.pde_order
                    or abs(
                        pk_ij.sigma_at_extent(1.0)
                        - anchor_parsed.sigma_at_extent(1.0)
                    )
                    > 1e-14
                ):
                    raise ValueError(
                        f"kernels_grid[{i}][{j}] has basis "
                        f"(dim={pk_ij.dim}, pde_order={pk_ij.pde_order}, "
                        f"sigma={pk_ij.sigma_at_extent(1.0)}) incompatible with "
                        f"anchor basis (dim={anchor_parsed.dim}, "
                        f"pde_order={anchor_parsed.pde_order}, "
                        f"sigma={anchor_parsed.sigma_at_extent(1.0)})"
                    )

        cfg = TaylorM2LConfig(m2l_mode="monomial_exp") if config is None else config
        # Anchor engine provides tree, traversal, basis, P2M/M2M/L2L/L2P, and
        # the single shared scalar MonomialLevelDeviceOps per level!
        self._anchor: Any = TaylorM2LFarFieldEngine(
            queue,
            tree_or_plan,
            quad_order=quad_order,
            config=cfg,
            dtype=dtype,
            kernel=self.kernels_grid[0][0],
            kernel_extra_kwargs=kernel_extra_kwargs,
        )
        self.queue = self._anchor.queue
        self.config = self._anchor.config
        self.backend = self._anchor.backend
        self._use_native_c = self._anchor._use_native_c
        self.dtype = self._anchor.dtype
        self.work_dtype = self._anchor.work_dtype
        self.order = self._anchor.order
        self.n_modes = self._anchor.n_modes
        self.nlevels = self._anchor.nlevels

        # Component engines (reusing the same NativeFMMPlan!) are created ONLY
        # for adaptive List-3 / List-4 when the tree has adaptive levels.
        self._comp_engines: dict[tuple[int, int], TaylorM2LFarFieldEngine] = {
            (0, 0): self._anchor
        }
        self._vec_tables_by_lev: dict[int, _VectorConeLiftingTables] = {}
        self._nc_scratch: HostScratchPool = HostScratchPool()

        # Pre-build reference lifting tables at ref_lev for telemetry
        ref_lev = min(2, max(0, self.nlevels - 1))
        self._ref_vec_tables = self._get_vec_tables(ref_lev)

    def _get_comp_engine(self, i: int, j: int) -> Any:
        """Return lazily constructed component engine for adaptive List-3/4."""
        eng = self._comp_engines.get((i, j))
        if eng is None:
            from volumential.fmm.taylor_m2l.engine import TaylorM2LFarFieldEngine

            eng = TaylorM2LFarFieldEngine(
                self.queue,
                self._anchor.native_plan,
                quad_order=self._anchor.quad_order,
                config=self.config,
                dtype=self.dtype,
                kernel=self.kernels_grid[i][j],
                kernel_extra_kwargs=self._anchor.kernel_extra_kwargs,
            )
            self._comp_engines[(i, j)] = eng
        return eng

    def _get_vec_tables(self, level: int) -> _VectorConeLiftingTables:
        """Build or retrieve cached per-level packed lifting symbol tables."""
        hit = self._vec_tables_by_lev.get(level)
        if hit is not None:
            return hit
        plan_lv = self._anchor._get_m2l_level_plan(level)
        assert plan_lv.monomial_ops is not None
        b_l = self._anchor._root_extent * (0.5**level)
        tbl = _build_vector_lifting_tables(
            self.queue,
            self.specs_grid,
            plan_lv.monomial_ops.ops.rule,
            b_l,
            self.work_dtype,
        )
        self._vec_tables_by_lev[level] = tbl
        return tbl

    def memory_metrics(self) -> dict[str, Any]:
        """Return shared scalar + vector lifting table telemetry."""
        base = dict(self._anchor.memory_metrics())
        scale_dt = float(self.work_dtype.itemsize) / 8.0
        # Subtract single-component anchor symbol bytes and add full tensor bytes
        anchor_sym = (
            self._anchor._ref_mono_ops.lifting_ops.table_bytes_f64
            if (
                self._anchor._ref_mono_ops is not None
                and self._anchor._ref_mono_ops.lifting_ops is not None
            )
            else 0
        )
        vec_sym = self._ref_vec_tables.table_bytes_f64
        delta = round((vec_sym - anchor_sym) * scale_dt)
        base["table_bytes_total"] = int(base.get("table_bytes_total", 0)) + delta
        base["vector_lifting_symbol_bytes"] = round(vec_sym * scale_dt)
        base["n_out_components"] = self.n_out
        base["n_src_components"] = self.n_src
        base["shared_e2e_passes"] = self.n_src
        base["naive_e2e_passes"] = self.n_out * self.n_src
        return base


    def _run_level_vec_m2l_opencl(
        self,
        level: int,
        mp_list: Sequence[pyopencl.array.Array],
        loc_list: Sequence[pyopencl.array.Array],
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Run shared-``T2E``/``E2E`` vector lifted M2L on OpenCL for *level*."""
        return _run_level_vec_m2l_opencl_impl(
            self, level, mp_list, loc_list, wait_for
        )

    def _run_level_vec_m2l_native_c(
        self,
        level: int,
        mp_list: Sequence[np.ndarray],
        loc_list: Sequence[np.ndarray],
    ) -> None:
        """Run shared-``T2E``/``E2E`` vector lifted M2L on Native-C AVX-512."""
        _run_level_vec_m2l_native_c_impl(self, level, mp_list, loc_list)

    def solve_far_field(
        self,
        source_weights: Sequence[Any],
        *,
        timing_out: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the full far-field vector/tensor potential (List 2 + 3 + 4)
        sharing ONE scalar ``T2E``/``E2E`` pass per source component.

        Parameters
        ----------
        source_weights:
            Sequence of length ``n_src`` of quadrature-weighted source arrays
            (in user order, matching ``tree.nsources``).
        timing_out:
            Optional dictionary populated with stage timings in seconds.

        Returns
        -------
        tuple of :class:`numpy.ndarray`
            ``n_out`` host arrays of far-field potentials in user target order.
        """
        cl: Any = None
        cla: Any = None
        try:
            import pyopencl as cl
            import pyopencl.array as cla
        except ImportError:
            pass
        cla_array_type: type[Any] | tuple[type[Any], ...] = (
            cla.Array if cla is not None else ()
        )
        if len(source_weights) != self.n_src:
            raise ValueError(
                f"expected {self.n_src} source weight arrays, got "
                f"{len(source_weights)}"
            )
        w = self._anchor
        trav = w.traversal
        t_total = time.perf_counter()

        # 1. Reorder source weights and run P2M + M2M once per source j
        t_up = time.perf_counter()
        sw_tree: list[Any] = []
        mpoles_src: list[Any] = []
        for j in range(self.n_src):
            sw_j = source_weights[j]
            if not self._use_native_c and not isinstance(sw_j, cla_array_type):
                assert cla is not None
                sw_j = cla.to_device(
                    self.queue, np.ascontiguousarray(sw_j, dtype=self.dtype)
                )
            elif self._use_native_c and isinstance(sw_j, cla_array_type):
                sw_j = np.ascontiguousarray(
                    to_host(self.queue, sw_j), dtype=self.dtype
                )
            elif self._use_native_c:
                sw_j = np.ascontiguousarray(sw_j, dtype=self.dtype)
            sw_ordered = w.reorder_sources(sw_j)
            sw_tree.append(sw_ordered)
            mp_j, _ = w.form_multipoles(
                trav.level_start_source_box_nrs,
                trav.source_boxes,
                (sw_ordered,),
            )
            mp_j, _ = w.coarsen_multipoles(
                trav.level_start_source_parent_box_nrs,
                trav.source_parent_boxes,
                mp_j,
            )
            mpoles_src.append(mp_j)
        if not self._use_native_c:
            self.queue.finish()
        t_up_s = time.perf_counter() - t_up

        # 2. Shared-T2E/E2E Vector Lifted List-2 M2L across all levels
        t_m2l = time.perf_counter()
        locals_out = [w.local_expansion_zeros() for _ in range(self.n_out)]
        lstarts = trav._structural_host[
            "level_start_target_or_target_parent_box_nrs"
        ]
        if self._use_native_c:
            for lev in range(2, self.nlevels):
                if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                    continue
                self._run_level_vec_m2l_native_c(
                    lev,
                    [mpoles_src[j][lev] for j in range(self.n_src)],
                    [locals_out[i][lev] for i in range(self.n_out)],
                )
        else:
            evt = cl.enqueue_marker(self.queue)
            for lev in range(2, self.nlevels):
                if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                    continue
                evt = self._run_level_vec_m2l_opencl(
                    lev,
                    [mpoles_src[j][lev] for j in range(self.n_src)],
                    [locals_out[i][lev] for i in range(self.n_out)],
                    [evt],
                )
            evt.wait()
            w._mem_pool.free_held()
        t_m2l_s = time.perf_counter() - t_m2l

        # 3. Adaptive List 4 (P2L) and List 3 (M2P) if tree has non-empty lists
        l3_pairs = w.native_plan.traversal_plan.query_list3_pairs(queue=None)
        l4_pairs = w.native_plan.traversal_plan.query_list4_pairs(queue=None)
        has_l3 = int(l3_pairs[0].size) > 0
        has_l4 = int(l4_pairs[0].size) > 0

        if has_l4:
            for i in range(self.n_out):
                for j in range(self.n_src):
                    eng_ij = self._get_comp_engine(i, j)
                    loc_l4, _ = eng_ij.form_locals(
                        trav.level_start_target_or_target_parent_box_nrs,
                        trav.target_or_target_parent_boxes,
                        trav.from_sep_bigger_starts,
                        trav.from_sep_bigger_lists,
                        (sw_tree[j],),
                    )
                    locals_out[i] += loc_l4

        # 4. Downward L2L + L2P once per output component i (+ List 3 if any)
        t_dn = time.perf_counter()
        results: list[np.ndarray] = []
        for i in range(self.n_out):
            loc_i, _ = w.refine_locals(
                trav.level_start_target_or_target_parent_box_nrs,
                trav.target_or_target_parent_boxes,
                locals_out[i],
            )
            pot_i, _ = w.eval_locals(
                trav.level_start_target_box_nrs,
                trav.target_boxes,
                loc_i,
            )
            pot_arr = pot_i[0]
            if has_l3:
                for j in range(self.n_src):
                    eng_ij = self._get_comp_engine(i, j)
                    p3_ij, _ = eng_ij.eval_multipoles(
                        trav.target_boxes_sep_smaller_by_source_level,
                        trav.from_sep_smaller_by_level,
                        mpoles_src[j],
                    )
                    pot_arr = pot_arr + p3_ij[0]
            pot_user = w.reorder_potentials(pot_arr)
            if isinstance(pot_user, cla_array_type):
                results.append(
                    np.ascontiguousarray(to_host(self.queue, pot_user))
                )
            else:
                results.append(np.ascontiguousarray(pot_user))
        if not self._use_native_c:
            self.queue.finish()
        t_dn_s = time.perf_counter() - t_dn

        if timing_out is not None:
            timing_out["upward_s"] = t_up_s
            timing_out["m2l_s"] = t_m2l_s
            timing_out["downward_s"] = t_dn_s
            timing_out["total_s"] = time.perf_counter() - t_total

        return tuple(results)


def make_stokeslet_vector_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    mu: float = 1.0,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D vector Stokeslet solver."""
    import sumpy.kernel as sk

    d = int(dim)
    stokes_cls = (
        sk.StokesletComponentKernel
        if hasattr(sk, "StokesletComponentKernel")
        else sk.StokesletKernel
    )
    k_grid = tuple(
        tuple(stokes_cls(d, i, j) for j in range(d)) for i in range(d)
    )
    s_grid = tuple(
        tuple(lifting_spec_stokeslet(d, i, j, mu=mu) for j in range(d))
        for i in range(d)
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
        kernel_extra_kwargs={"mu": float(mu)},
    )


def make_kelvin_vector_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    mu: float = 1.0,
    nu: float = 0.25,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Kelvin elasticity solver."""
    import sumpy.kernel as sk

    d = int(dim)
    elas_cls = (
        sk.ElasticityComponentKernel
        if hasattr(sk, "ElasticityComponentKernel")
        else sk.ElasticityKernel
    )
    k_grid = tuple(
        tuple(elas_cls(d, i, j) for j in range(d)) for i in range(d)
    )
    s_grid = tuple(
        tuple(
            lifting_spec_kelvin_elasticity(d, i, j, mu=mu, nu=nu)
            for j in range(d)
        )
        for i in range(d)
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
        kernel_extra_kwargs={"mu": float(mu), "nu": float(nu)},
    )


def make_laplace_gradient_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Laplace gradient solver
    computing :math:`\\nabla G_{\\text{Lap}}` with ONE scalar ``T2E``/``E2E``."""
    import sumpy.kernel as sk

    d = int(dim)
    base = sk.LaplaceKernel(d)
    grad_ops = diff_op_gradient(d)
    k_grid = tuple((sk.AxisTargetDerivative(i, base),) for i in range(d))
    s_grid = tuple(
        (lifting_spec_from_diff_op(grad_ops[i], base_kind="laplace"),)
        for i in range(d)
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
    )


def make_laplace_hessian_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Laplace Hessian solver
    computing all unique :math:`\\partial_i\\partial_j G_{\\text{Lap}}`
    (:math:`i \\le j`) with ONE scalar ``T2E``/``E2E``."""
    import sumpy.kernel as sk

    d = int(dim)
    base = sk.LaplaceKernel(d)
    hess_ops = diff_op_hessian(d)
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    k_grid = tuple(
        (sk.AxisTargetDerivative(i, sk.AxisTargetDerivative(j, base)),)
        for i, j in pairs
    )
    s_grid = tuple(
        (lifting_spec_from_diff_op(hess_ops[i][j], base_kind="laplace"),)
        for i, j in pairs
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
    )


def clear_lifting_compiled_cache() -> None:
    """Release all cached lifting schedules and Native-C binaries."""
    clear_lifting_native_c_cache()
    with contextlib.suppress(Exception):
        taylor_exp_lift_1ch_schedule.cache_clear()
        taylor_exp_lift_2ch_schedule.cache_clear()
        _lift_1ch_acc_sched.cache_clear()
        _lift_2ch_acc_sched.cache_clear()
        taylor_exp_lift_1ch_vec_schedule.cache_clear()
        taylor_exp_lift_2ch_vec_schedule.cache_clear()
