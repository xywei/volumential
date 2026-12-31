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


def _extra(self, backend: str) -> dict[str, Any]:
    return {
        k: self._extra_kwargs[k]
        for k in _BACKEND_EXTRA_KWARGS[backend] if k in self._extra_kwargs
    }

def _get_table_for_kernel_impl(
    self, knl: Kernel, kernel_args: Mapping[str, Any], queue: cl.CommandQueue
) -> NearFieldInteractionTable | list[NearFieldInteractionTable]:
    if self._near_field_table is not None:
        if isinstance(self._near_field_table, dict):
            if repr(knl) in self._near_field_table:
                return self._near_field_table[repr(knl)]
        else:
            return self._near_field_table

    fam, dim, deriv = _classify_sumpy_kernel(knl)
    if dim != self.ambient_dim:
        raise ValueError(
            f"Kernel dimension {dim} does not match source dimension "
            f"{self.ambient_dim}"
        )
    sargs = {k: _scalar_kernel_arg_value(v) for k, v in kernel_args.items()}
    skey = tuple((k, _freeze_cache_key_value(v)) for k, v in sorted(sargs.items()))
    ckey = (repr(knl), skey)
    if ckey in self._table_cache:
        for msg, wcls in getattr(self, "_table_cache_warnings", {}).get(ckey, ()):
            warnings.warn(msg, wcls, stacklevel=2)
        return self._table_cache[ckey]

    emitted: list[tuple[str, type[Warning]]] = []
    tkw: dict[str, Any] = (
        {"build_config": self._build_config}
        if self._build_config is not None else {}
    )
    res: Any

    def _gt(name: str, lev: int, **kw: Any) -> NearFieldInteractionTable:
        return self.table_manager.get_table(
            dim, name, self._q_order, source_box_level=lev, queue=queue, **tkw, **kw
        )[0]

    if fam == "Laplace" and deriv in (None, "Dx", "Dy", "Dz"):
        res = _gt(fam if deriv is None else f"{fam}-{deriv}", 0)
    elif fam == "Biharmonic" and deriv in (None, "Dx", "Dy", "Dz"):
        kname = fam if deriv is None else f"{fam}-{deriv}"
        if deriv is not None:
            tkw["dtype"] = np.result_type(self.table_manager.dtype, self.real_dtype)

        def _fetch_bih(lev: int) -> NearFieldInteractionTable:
            mgr = self.table_manager
            try:
                return _gt(kname, lev)
            except RuntimeError:
                old = _generic_table_cache_name(knl, sargs)
                if (
                    deriv is None or not mgr._read_only
                    or not mgr._record_exists(
                        TableRequest.from_args(dim, old, self._q_order, lev)
                    )
                ):
                    raise
                msg = (
                    f"The read-only table cache {mgr.filename} holds no table "
                    f"{kname!r} at level {lev} that fits this request; serving "
                    f"the one an earlier version stored as {old!r}, built by "
                    "Duffy quadrature. Open the cache writable to build the "
                    "new one."
                )
                emitted.append((msg, RuntimeWarning))
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
                return _gt(old, lev, sumpy_knl=knl)

        res = self._get_level_tables(_fetch_bih)
    elif fam in ("Helmholtz", "Yukawa") and deriv is None:
        bk = knl.get_base_kernel()
        pn = bk.helmholtz_k_name if fam == "Helmholtz" else bk.yukawa_lambda_name
        from volumential.tables.windowed_rke import (
            MAX_AUTOMATIC_WINDOWED_ORDER,
            WindowedTable,
            assemble_windowed_table,
        )

        param = _extract_windowed_parameter(sargs, pn, fam)
        if self._q_order > MAX_AUTOMATIC_WINDOWED_ORDER:
            msg = (
                f"assembling a windowed {fam} table at order {self._q_order}; "
                "these tables are measured against references up to order "
                f"{MAX_AUTOMATIC_WINDOWED_ORDER} only"
            )
            emitted.append((msg, RuntimeWarning))
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        cp = (
            self._table_cache_path
            if self._table_cache_path is not None
            else os.path.join(
                _default_table_cache_dir(), "volumential_source_windowed_rke.sqlite"
            )
        )
        wtbl = WindowedTable(dim, fam, param)
        res = self._get_level_tables(
            lambda lv: assemble_windowed_table(
                cp, wtbl, self._q_order, source_box_level=lv,
                root_extent=float(self._boxtree.root_extent),
            )[0]
        )
    elif fam == "Yukawa" and deriv in ("Dx", "Dy", "Dz"):
        pf = _extract_real_kernel_param(
            sargs, knl.get_base_kernel().yukawa_lambda_name,
            "Yukawa derivative table assembly", "a real screening parameter",
        )
        kname = f"Yukawa-{deriv}"
        tp = self.table_manager.get_sumpy_kernel(
            dim, kname
        ).get_base_kernel().yukawa_lambda_name
        res = self._get_level_tables(
            lambda lv: _gt(kname, lv, kernel_extra_kwargs={tp: pf})
        )
    else:
        from volumential.kernels.symmetry import inferred_scaling_spec
        from volumential.tables.recipes import ordered_tensor_component

        nc = bool(getattr(knl, "is_complex_valued", False)) or any(
            isinstance(v, (complex, np.complexfloating)) and abs(v.imag) > 0
            for v in sargs.values()
        )
        tdt = np.result_type(
            self.table_manager.dtype, self.complex_dtype if nc else self.real_dtype
        )
        oknl = ordered_tensor_component(knl)
        okey = (repr(oknl), skey)

        def _fetch_gen(lv: int) -> NearFieldInteractionTable:
            mgr = self.table_manager
            own, name = (_generic_table_cache_name(k, sargs) for k in (knl, oknl))
            tk = oknl
            if (
                name != own
                and mgr._record_exists(
                    TableRequest.from_args(dim, own, self._q_order, lv)
                )
                and not mgr._record_exists(
                    TableRequest.from_args(dim, name, self._q_order, lv)
                )
            ):
                name, tk = own, knl
            return _gt(name, lv, sumpy_knl=tk, dtype=tdt, kernel_extra_kwargs=sargs)

        if okey in self._table_cache:
            res = self._table_cache[okey]
        else:
            res = (
                _fetch_gen(0) if inferred_scaling_spec(knl) is not None
                else self._get_level_tables(_fetch_gen)
            )
            self._table_cache[okey] = res

    self._table_cache[ckey] = res
    if emitted and hasattr(self, "_table_cache_warnings"):
        self._table_cache_warnings[ckey] = emitted
    return res

def _eval_volume_potentials_boxtree_impl(
    self, actx: PyOpenCLArrayContext, unique_target_kernels: tuple[Kernel, ...],
    source_kernels: tuple[Kernel, ...],
    densities_boxtree: list[pyopencl.array.Array],
    kernel_args: Mapping[str, Any], output_dtype: np.dtype[Any],
) -> list[pyopencl.array.Array]:
    q, be = actx.queue, ("sumpy" if self._backend == "auto" else self._backend)
    sargs = {k: _scalar_kernel_arg_value(v) for k, v in kernel_args.items()}
    skey = tuple((k, _freeze_cache_key_value(v)) for k, v in sorted(sargs.items()))
    if be in ("flatiron_bdmk", "bdmk"):
        return self._eval_flatiron_bdmk_backend(
            q, self._ensure_tree(), unique_target_kernels, source_kernels,
            densities_boxtree, sargs, skey,
        )
    tree, trav = self._ensure_tree_and_traversal()
    if be in ("sumpy", "fmmlib"):
        return self._eval_fmm_wrangler_backend(
            be, q, trav, unique_target_kernels, source_kernels,
            densities_boxtree, sargs, skey, output_dtype,
        )
    if len(unique_target_kernels) != 1 or len(densities_boxtree) != 1:
        raise ValueError(
            f"Backend {be!r} supports a single scalar target kernel and single "
            f"density; got {len(unique_target_kernels)} target kernels and "
            f"{len(densities_boxtree)} densities. "
            "Use backend='sumpy' or backend='auto'."
        )
    knl = unique_target_kernels[0]
    if knl != knl.get_base_kernel():
        raise ValueError(
            f"Backend {be!r} does not support derivative kernel {knl!r}; "
            "use backend='sumpy' or backend='auto'."
        )
    if be in ("dmk", "box_dmk", "flatiron", "pydmk", "flatiron_pdmk"):
        return [self._eval_scalar_solver_backend(
            be, q, tree, trav, knl, densities_boxtree[0], sargs, skey
        )]
    raise ValueError(f"Unsupported backend {be!r}")

def _eval_fmm_wrangler_backend_impl(
    self, backend: str, queue: cl.CommandQueue, trav: Any,
    unique_target_kernels: tuple[Kernel, ...], source_kernels: tuple[Kernel, ...],
    densities_boxtree: list[pyopencl.array.Array], scalar_args: dict[str, Any],
    scalar_args_key: tuple[tuple[str, Hashable], ...],
    output_dtype: np.dtype[Any],
) -> list[pyopencl.array.Array]:
    from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler

    ckey = (
        backend, tuple(repr(k) for k in unique_target_kernels),
        tuple(repr(k) for k in source_kernels), scalar_args_key,
        np.dtype(output_dtype).str,
    )
    if (wr := self._solver_cache.get(ckey)) is None:
        nft = self._build_table_dict(unique_target_kernels, scalar_args, queue)
        extra = _extra(self, backend)
        if backend == "sumpy" and any(
            sk != sk.get_base_kernel() for sk in source_kernels
        ):
            extra["source_kernels"] = list(source_kernels)
        wr = self._solver_cache[ckey] = make_volume_fmm_wrangler(
            queue, trav, unique_target_kernels, nft, self._q_order,
            fmm_level_to_order=self._fmm_level_to_order,
            backend=backend,  # pyright: ignore[reportArgumentType]
            dtype=np.dtype(output_dtype), kernel_extra_kwargs=scalar_args,
            pde_conforming=(
                "auto" if self._pde_conforming is None else self._pde_conforming
            ),
            **extra,
        )
    sf = [
        d.astype(output_dtype, queue=queue) if d.dtype != output_dtype else d
        for d in densities_boxtree
    ]
    sw = [d * self._q_weights_dev for d in sf]
    raw = drive_volume_fmm(
        trav, wr, sw[0] if len(sw) == 1 else obj_array_1d(sw),
        sf[0] if len(sf) == 1 else obj_array_1d(sf), canonical_src_weights=True,
    )
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        return [to_device(queue, p, contiguous=True) for p in raw]
    return [to_device(queue, raw, contiguous=True)]

def _eval_scalar_solver_backend_impl(
    self, backend: str, queue: cl.CommandQueue, tree: Any, trav: Any,
    knl: Kernel, density_dev: pyopencl.array.Array, scalar_args: dict[str, Any],
    scalar_args_key: tuple[tuple[str, Hashable], ...],
) -> pyopencl.array.Array:
    canon = "pydmk" if backend == "flatiron_pdmk" else backend
    ckey = (canon, repr(knl), scalar_args_key, self._dmk_eps)
    if (solver := self._solver_cache.get(ckey)) is None:
        extra = _extra(self, backend)
        if canon == "dmk":
            from volumential.dmk.volume_list1 import make_volume_dmk_solver

            solver = make_volume_dmk_solver(
                queue, tree, trav, _to_dmk_kernel(knl, scalar_args),
                self._get_table_for_kernel(knl, scalar_args, queue),
                eps=self._dmk_eps, quad_order=self._q_order, dtype=self.real_dtype,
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
                extra["helmholtz_k"] = complex(scalar_args[knl.helmholtz_k_name])
            solver = make_flatiron_fmm_solver(
                queue, tree, trav, knl,
                self._get_table_for_kernel(knl, scalar_args, queue),
                eps=self._dmk_eps, **extra,
            )
        else:
            from sumpy.kernel import YukawaKernel

            from volumential.dmk.pydmk_backend import make_pydmk_volume_solver

            if isinstance(knl, YukawaKernel):
                extra["lam"] = float(np.real(scalar_args[knl.yukawa_lambda_name]))
            solver = make_pydmk_volume_solver(
                queue, tree, trav, knl,
                self._get_table_for_kernel(knl, scalar_args, queue),
                eps=self._dmk_eps, quad_order=self._q_order, **extra,
            )
        self._solver_cache[ckey] = solver
    ekw: dict[str, Any] = {"return_device": True}
    if canon == "dmk":
        ekw["q_weights"] = self._q_weights_dev
    return to_device(queue, solver.evaluate(density_dev, **ekw), contiguous=True)

def _eval_flatiron_bdmk_backend_impl(
    self, queue: cl.CommandQueue, tree: Any,
    unique_target_kernels: tuple[Kernel, ...], source_kernels: tuple[Kernel, ...],
    densities_boxtree: list[pyopencl.array.Array], scalar_args: dict[str, Any],
    scalar_args_key: tuple[tuple[str, Hashable], ...],
) -> list[pyopencl.array.Array]:
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel, YukawaKernel

    from volumential.dmk.flatiron_bdmk import make_flatiron_bdmk_solver

    if len(densities_boxtree) != 1:
        raise ValueError(
            "Backend 'flatiron_bdmk' supports a single scalar density; "
            f"got {len(densities_boxtree)} densities."
        )
    if any(sk != sk.get_base_kernel() for sk in source_kernels):
        raise ValueError(
            "Backend 'flatiron_bdmk' does not support source-derivative kernels "
            f"{source_kernels!r}; use backend='sumpy' or 'auto'."
        )
    bks = {knl.get_base_kernel() for knl in unique_target_kernels}
    if len(bks) != 1:
        raise ValueError(
            "Backend 'flatiron_bdmk' requires all target kernels to share a "
            f"single base kernel; got {unique_target_kernels!r}."
        )
    bk = next(iter(bks))
    if not isinstance(bk, (LaplaceKernel, YukawaKernel)):
        raise ValueError(
            "Backend 'flatiron_bdmk' supports Laplace and Yukawa kernels "
            f"(and their first-order target gradients); got {bk!r}."
        )
    need_g = False
    for knl in unique_target_kernels:
        if knl == bk:
            continue
        if isinstance(knl, AxisTargetDerivative) and knl.inner_kernel == bk:
            need_g = True
        else:
            raise ValueError(
                f"Backend 'flatiron_bdmk' does not support target kernel {knl!r}; "
                "only base Laplace/Yukawa potentials and first-order target "
                "gradients are supported."
            )
    ckey = ("flatiron_bdmk", repr(bk), scalar_args_key, self._dmk_eps)
    if (solver := self._solver_cache.get(ckey)) is None:
        bkw: dict[str, Any] = {
            "q_order": self._q_order, "eps": self._dmk_eps,
            **_extra(self, "flatiron_bdmk"),
        }
        if isinstance(bk, YukawaKernel):
            bkw["lam"] = float(np.real(scalar_args[bk.yukawa_lambda_name]))
        solver = self._solver_cache[ckey] = make_flatiron_bdmk_solver(
            queue, tree, bk, **bkw
        )
    res = solver.evaluate_full(
        densities_boxtree[0], ifpgh=2 if need_g else 1, return_device=False
    )
    return [
        to_device(
            queue,
            res.pot if knl == bk else res.grad[int(knl.axis)],  # type: ignore[union-attr,index]
            contiguous=True,
        ) for knl in unique_target_kernels
    ]
