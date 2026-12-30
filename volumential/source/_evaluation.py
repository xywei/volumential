# SPDX-License-Identifier: MIT
"""Near-field table resolution and backend volume-potential evaluators."""

from __future__ import annotations

import os
import warnings
from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from arraycontext import PyOpenCLArrayContext

import pyopencl as cl
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_device
from volumential.source._helpers import (
    _BACKEND_EXTRA_KWARGS,
    _classify_sumpy_kernel,
    _default_table_cache_dir,
    _extract_real_kernel_param,
    _extract_windowed_parameter,
    _freeze_cache_key_value,
    _generic_table_cache_name,
    _scalar_kernel_arg_value,
    _to_dmk_kernel,
)
from volumential.tables.cache import TableRequest
from volumential.tables.table import NearFieldInteractionTable


if TYPE_CHECKING:
    import pyopencl.array
    from sumpy.kernel import Kernel


def _get_table_for_kernel_impl(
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
    warn_cache: dict[tuple[Any, ...], list[tuple[str, type[Warning]]]] = (
        getattr(self, "_table_cache_warnings", {})
    )
    if cache_key in self._table_cache:
        for warn_msg, warn_cls in warn_cache.get(cache_key, ()):
            warnings.warn(warn_msg, warn_cls, stacklevel=2)
        return self._table_cache[cache_key]

    emitted_warnings: list[tuple[str, type[Warning]]] = []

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
                warn_msg = (
                    f"The read-only table cache {mgr.filename} holds no table "
                    f"{kernel_name!r} at level {lev} that fits this request; "
                    "serving the one an earlier version stored as "
                    f"{older_name!r}, built by Duffy quadrature. Open the "
                    "cache writable to build the new one."
                )
                emitted_warnings.append((warn_msg, RuntimeWarning))
                warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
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
            warn_msg = (
                f"assembling a windowed {family} table at order "
                f"{self._q_order}; these tables are measured against "
                f"references up to order {MAX_AUTOMATIC_WINDOWED_ORDER} only"
            )
            emitted_warnings.append((warn_msg, RuntimeWarning))
            warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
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
    if emitted_warnings and hasattr(self, "_table_cache_warnings"):
        self._table_cache_warnings[cache_key] = emitted_warnings
    return result_tbl



def _eval_volume_potentials_boxtree_impl(
    self,
    actx: PyOpenCLArrayContext,
    unique_target_kernels: tuple[Kernel, ...],
    source_kernels: tuple[Kernel, ...],
    densities_boxtree: list[pyopencl.array.Array],
    kernel_args: Mapping[str, Any],
    output_dtype: np.dtype[Any],
) -> list[pyopencl.array.Array]:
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



def _eval_fmm_wrangler_backend_impl(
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
            fmm_level_to_order=self._fmm_level_to_order,
            backend=backend,  # pyright: ignore[reportArgumentType]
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



def _eval_scalar_solver_backend_impl(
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



def _eval_flatiron_bdmk_backend_impl(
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

