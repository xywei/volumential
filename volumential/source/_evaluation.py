# SPDX-License-Identifier: MIT
"""Near-field table resolution and backend volume-potential evaluators."""

from __future__ import annotations

import os
import warnings
from typing import Any

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_device
from volumential.source import _helpers as _h
from volumential.source._helpers import _classify_sumpy_kernel
from volumential.tables.cache import TableRequest


def _extra(self, backend: str) -> dict[str, Any]:
    return {k: self._extra_kwargs[k]
            for k in _h._BACKEND_EXTRA_KWARGS[backend] if k in self._extra_kwargs}

def _sargs_key(kargs):
    sa = {k: _h._scalar_kernel_arg_value(v) for k, v in kargs.items()}
    return sa, tuple((k, _h._freeze_cache_key_value(v))
                     for k, v in sorted(sa.items()))

def _get_table_for_kernel_impl(self, knl, kernel_args, queue) -> Any:
    if (nft := self._near_field_table) is not None:
        if not isinstance(nft, dict):
            return nft
        if repr(knl) in nft:
            return nft[repr(knl)]
    fam, dim, deriv = _classify_sumpy_kernel(knl)
    if dim != self.ambient_dim:
        raise ValueError(f"Kernel dim {dim} != source dim {self.ambient_dim}")
    sargs, skey = _sargs_key(kernel_args)
    ckey = (repr(knl), skey)
    if ckey in self._table_cache:
        for msg, wcls in getattr(self, "_table_cache_warnings", {}).get(ckey, ()):
            warnings.warn(msg, wcls, stacklevel=2)
        return self._table_cache[ckey]
    emitted: list[tuple[str, type[Warning]]] = []
    tkw = ({"build_config": self._build_config}
           if self._build_config is not None else {})

    def _warn(msg: str) -> None:
        emitted.append((msg, RuntimeWarning))
        warnings.warn(msg, RuntimeWarning, stacklevel=3)

    def _gt(name: str, lev: int, **kw: Any) -> Any:
        return self.table_manager.get_table(
            dim, name, self._q_order, source_box_level=lev, queue=queue, **tkw, **kw
        )[0]

    if fam == "Laplace" and deriv in (None, "Dx", "Dy", "Dz"):
        res = _gt(fam if deriv is None else f"{fam}-{deriv}", 0)
    elif fam == "Biharmonic" and deriv in (None, "Dx", "Dy", "Dz"):
        kname = fam if deriv is None else f"{fam}-{deriv}"
        if deriv is not None:
            tkw["dtype"] = np.result_type(self.table_manager.dtype, self.real_dtype)

        def _fetch_bih(lev: int) -> Any:
            mgr = self.table_manager
            try:
                return _gt(kname, lev)
            except RuntimeError:
                old = _h._generic_table_cache_name(knl, sargs)
                if (deriv is None or not mgr._read_only or not mgr._record_exists(
                    TableRequest.from_args(dim, old, self._q_order, lev)
                )):
                    raise
                _warn(
                    f"Read-only cache {mgr.filename} lacks {kname!r} at level "
                    f"{lev}; serving the one an earlier version stored as "
                    f"{old!r}, built by Duffy quadrature."
                )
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

        param = _h._extract_windowed_parameter(sargs, pn, fam)
        if self._q_order > MAX_AUTOMATIC_WINDOWED_ORDER:
            _warn(f"assembling windowed {fam} table at order {self._q_order}; "
                  f"validated up to order {MAX_AUTOMATIC_WINDOWED_ORDER} only")
        cp = (self._table_cache_path if self._table_cache_path is not None else
              os.path.join(_h._default_table_cache_dir(),
                           "volumential_source_windowed_rke.sqlite"))
        wtbl = WindowedTable(dim, fam, param)
        res = self._get_level_tables(lambda lv: assemble_windowed_table(
            cp, wtbl, self._q_order, source_box_level=lv,
            root_extent=float(self._boxtree.root_extent),
        )[0])
    elif fam == "Yukawa" and deriv in ("Dx", "Dy", "Dz"):
        pf = _h._extract_real_kernel_param(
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
        tdt = np.result_type(self.table_manager.dtype,
                             self.complex_dtype if nc else self.real_dtype)
        oknl = ordered_tensor_component(knl)
        okey = (repr(oknl), skey)

        def _fetch_gen(lv: int) -> Any:
            mgr = self.table_manager
            own, name = (_h._generic_table_cache_name(k, sargs)
                         for k in (knl, oknl))
            tk = oknl
            req = lambda n: TableRequest.from_args(dim, n, self._q_order, lv)  # noqa: E731
            if (name != own and mgr._record_exists(req(own))
                    and not mgr._record_exists(req(name))):
                name, tk = own, knl
            return _gt(name, lv, sumpy_knl=tk, dtype=tdt, kernel_extra_kwargs=sargs)

        res = self._table_cache.get(okey)
        if res is None:
            res = (_fetch_gen(0) if inferred_scaling_spec(knl) is not None
                   else self._get_level_tables(_fetch_gen))
            self._table_cache[okey] = res
    self._table_cache[ckey] = res
    if emitted and hasattr(self, "_table_cache_warnings"):
        self._table_cache_warnings[ckey] = emitted
    return res

def _eval_volume_potentials_boxtree_impl(
    self, actx, utks, sks, dens_bt, kargs, odt
) -> list[Any]:
    q, be = actx.queue, ("sumpy" if self._backend == "auto" else self._backend)
    sargs, skey = _sargs_key(kargs)
    if be in ("flatiron_bdmk", "bdmk"):
        return self._eval_flatiron_bdmk_backend(
            q, self._ensure_tree(), utks, sks, dens_bt, sargs, skey
        )
    tree, trav = self._ensure_tree_and_traversal()
    if be in ("sumpy", "fmmlib"):
        return self._eval_fmm_wrangler_backend(
            be, q, trav, utks, sks, dens_bt, sargs, skey, odt
        )
    if len(utks) != 1 or len(dens_bt) != 1:
        raise ValueError(f"Backend {be!r} supports a single scalar kernel/density")
    if (knl := utks[0]) != knl.get_base_kernel():
        raise ValueError(f"Backend {be!r} does not support derivative {knl!r}")
    if be in (
        "dmk", "box_dmk", "flatiron", "pydmk", "flatiron_pdmk",
        "wideband_helmholtz", "wideband",
    ):
        return [self._eval_scalar_solver_backend(
            be, q, tree, trav, knl, dens_bt[0], sargs, skey
        )]
    raise ValueError(f"Unsupported backend {be!r}")

def _eval_fmm_wrangler_backend_impl(
    self, backend, q, trav, utks, sks, dens_bt, sargs, skey, odt
) -> list[Any]:
    from volumential.fmm.driver import drive_volume_fmm, make_volume_fmm_wrangler

    ckey = (backend, tuple(repr(k) for k in utks), tuple(repr(k) for k in sks),
            skey, np.dtype(odt).str)
    if (wr := self._solver_cache.get(ckey)) is None:
        ex = _extra(self, backend)
        if backend == "sumpy" and any(sk != sk.get_base_kernel() for sk in sks):
            ex["source_kernels"] = list(sks)
        wr = self._solver_cache[ckey] = make_volume_fmm_wrangler(
            q, trav, utks, self._build_table_dict(utks, sargs, q), self._q_order,
            fmm_level_to_order=self._fmm_level_to_order, backend=backend,
            dtype=np.dtype(odt), kernel_extra_kwargs=sargs,
            pde_conforming=("auto" if self._pde_conforming is None
                            else self._pde_conforming), **ex,
        )
    sf = [d.astype(odt, queue=q) if d.dtype != odt else d for d in dens_bt]
    sw = [d * self._q_weights_dev for d in sf]
    raw = drive_volume_fmm(
        trav, wr, sw[0] if len(sw) == 1 else obj_array_1d(sw),
        sf[0] if len(sf) == 1 else obj_array_1d(sf), canonical_src_weights=True,
    )
    items = raw if (isinstance(raw, np.ndarray) and raw.dtype == object) else (raw,)
    return [to_device(q, p, contiguous=True) for p in items]

def _load_wideband_far_field_factory(dim: int) -> Any:
    """Lazily import ``make_wideband_far_field_evaluator`` for 2D or 3D."""
    import importlib

    if dim not in (2, 3):
        raise ValueError(f"wideband_helmholtz supports dim 2 or 3, got {dim}")
    mod_name = f"volumential.fmm.wideband_helmholtz_{dim}d"
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as exc:
        raise ImportError(
            f"backend='wideband_helmholtz' requires {mod_name!r}, which is "
            "unavailable in this installation."
        ) from exc
    fn = getattr(mod, "make_wideband_far_field_evaluator", None)
    if fn is None:
        raise ImportError(
            f"{mod_name!r} does not export 'make_wideband_far_field_evaluator'"
        )
    return fn


def _eval_helmholtz_green(dim: int, k_val: complex, dx: np.ndarray) -> np.ndarray:
    """Evaluate 2D/3D free-space Helmholtz Green's function for List-1 correction."""
    r = np.sqrt(np.sum(dx * dx, axis=0))
    if dim == 2:
        from scipy.special import hankel1

        return 0.25j * hankel1(0, k_val * r)
    return np.exp(1j * k_val * r) / (4.0 * np.pi * r)


class _WidebandHelmholtzVolumeEvaluator:
    """Bridge ``WidebandVolumeFarFieldAdapter`` with List-1 table correction."""

    def __init__(
        self,
        queue: Any,
        tree: Any,
        trav: Any,
        *,
        dim: int,
        k_val: complex,
        tol: float,
        quad_order: int,
        near_field_table: Any | None,
        extra_kwargs: dict[str, Any],
    ) -> None:
        from volumential._runtime.device import to_host
        from volumential.tables.list1 import FusedPointQuadList1Correction
        from volumential.tables.table import _normalize_table_list

        self.queue = queue
        self.dim = int(dim)
        self.n_pts = int(tree.nsources)
        self.eval_dtype = np.dtype(np.complex128)
        self.sources_tree = np.ascontiguousarray(
            np.stack([to_host(queue, tree.sources[a]).astype(np.float64)
                      for a in range(self.dim)])
        )
        uid = getattr(tree, "user_source_ids", None)
        stid = getattr(tree, "sorted_target_ids", None)
        self.user_source_ids = (
            to_host(queue, uid).astype(np.int64)
            if uid is not None
            else np.arange(self.n_pts, dtype=np.int64)
        )
        if stid is not None:
            self.sorted_target_ids = to_host(queue, stid).astype(np.int64)
        else:
            self.sorted_target_ids = np.empty(self.n_pts, dtype=np.int64)
            self.sorted_target_ids[self.user_source_ids] = np.arange(
                self.n_pts, dtype=np.int64
            )

        ex = dict(extra_kwargs)
        include_nf = bool(ex.pop("include_near_field", True))
        eff_tol = float(ex.pop("tol", tol))
        self.include_near_field = include_nf

        if include_nf:
            assert near_field_table is not None
            tbls = _normalize_table_list(near_field_table)
            self._corr: Any | None = FusedPointQuadList1Correction(
                queue,
                tree,
                trav,
                tbls,
                lambda dx: _eval_helmholtz_green(self.dim, k_val, dx),
                scale_rule="none",
                scaling_power=0.0,
                log_coeff=0.0,
                eval_dtype=self.eval_dtype,
                quad_order=quad_order,
            )
            w_tree = self._corr.q_weights_tree
        else:
            self._corr = None
            w_tree = None

        factory = _load_wideband_far_field_factory(self.dim)
        self.adapter = factory(
            self.sources_tree,
            weights=w_tree,
            k=k_val,
            tol=eff_tol,
            normalization="green",
            include_near_field=include_nf,
            **ex,
        )

    def evaluate(
        self,
        density: Any,
        *,
        q_weights: Any | None = None,
        return_device: bool = True,
    ) -> Any:
        """Evaluate the wideband Helmholtz volume potential on boxtree nodes."""
        import pyopencl.array as cla

        from volumential._runtime.device import to_host

        q = self.queue
        f_h = np.asarray(to_host(q, density), dtype=self.eval_dtype).ravel()
        f_tree = f_h[self.user_source_ids]
        w_override = None
        if not self.include_near_field and q_weights is not None:
            w_h = np.asarray(to_host(q, q_weights), dtype=np.float64).ravel()
            w_override = w_h[self.user_source_ids]
        u_pt = np.asarray(
            self.adapter.apply(f_tree, weights=w_override, pg=1),
            dtype=self.eval_dtype,
        )
        if self._corr is not None:
            out_dev = cla.to_device(q, np.ascontiguousarray(u_pt, self.eval_dtype))
            f_dev = cla.to_device(q, np.ascontiguousarray(f_tree, self.eval_dtype))
            self._corr.accumulate(f_dev, out_dev, queue=q).wait()
            out_t = out_dev.get(q)
        else:
            out_t = u_pt
        out_f = np.ascontiguousarray(out_t[self.sorted_target_ids], self.eval_dtype)
        return cla.to_device(q, out_f) if return_device else out_f


def _eval_scalar_solver_backend_impl(
    self, backend, q, tree, trav, knl, dens_dev, sargs, skey
) -> Any:
    canon = (
        "pydmk" if backend == "flatiron_pdmk"
        else ("wideband_helmholtz" if backend == "wideband" else backend)
    )
    ckey = (canon, repr(knl), skey, self._dmk_eps)
    if (sol := self._solver_cache.get(ckey)) is None:
        ex = _extra(self, backend)
        if canon == "dmk":
            from volumential.dmk.volume_list1 import make_volume_dmk_solver

            sol = make_volume_dmk_solver(
                q, tree, trav, _h._to_dmk_kernel(knl, sargs),
                self._get_table_for_kernel(knl, sargs, q),
                eps=self._dmk_eps, quad_order=self._q_order, dtype=self.real_dtype,
            )
        elif canon == "box_dmk":
            from volumential.dmk.box_dmk import make_box_dmk_solver

            sol = make_box_dmk_solver(
                q, tree, _h._to_dmk_kernel(knl, sargs), trav=trav,
                eps=self._dmk_eps, q_order=self._q_order, dtype=self.real_dtype,
            )
        elif canon == "flatiron":
            from sumpy.kernel import HelmholtzKernel

            from volumential.fmm.flatiron import make_flatiron_fmm_solver

            if isinstance(knl, HelmholtzKernel):
                ex["helmholtz_k"] = _h._extract_helmholtz_wavenumber(
                    sargs, knl, err="flatiron Helmholtz backend"
                )
            sol = make_flatiron_fmm_solver(
                q, tree, trav, knl, self._get_table_for_kernel(knl, sargs, q),
                eps=self._dmk_eps, **ex,
            )
        elif canon == "wideband_helmholtz":
            from sumpy.kernel import HelmholtzKernel

            if not isinstance(knl, HelmholtzKernel):
                raise ValueError(
                    "backend='wideband_helmholtz' supports HelmholtzKernel only; "
                    f"got {knl!r}"
                )
            k_val = _h._extract_helmholtz_wavenumber(
                sargs, knl, err="wideband_helmholtz backend"
            )
            include_nf = bool(ex.get("include_near_field", True))
            nft = (
                self._get_table_for_kernel(knl, sargs, q)
                if include_nf
                else None
            )
            sol = _WidebandHelmholtzVolumeEvaluator(
                q,
                tree,
                trav,
                dim=self.ambient_dim,
                k_val=k_val,
                tol=self._dmk_eps,
                quad_order=self._q_order,
                near_field_table=nft,
                extra_kwargs=ex,
            )
        else:
            from sumpy.kernel import YukawaKernel

            from volumential.dmk.pydmk_backend import make_pydmk_volume_solver

            if isinstance(knl, YukawaKernel):
                ex["lam"] = float(np.real(sargs[knl.yukawa_lambda_name]))
            sol = make_pydmk_volume_solver(
                q, tree, trav, knl, self._get_table_for_kernel(knl, sargs, q),
                eps=self._dmk_eps, quad_order=self._q_order, **ex,
            )
        self._solver_cache[ckey] = sol
    ekw = {
        "return_device": True,
        **({"q_weights": self._q_weights_dev}
           if canon in ("dmk", "wideband_helmholtz") else {}),
    }
    return to_device(q, sol.evaluate(dens_dev, **ekw), contiguous=True)

def _eval_flatiron_bdmk_backend_impl(
    self, q, tree, utks, sks, dens_bt, sargs, skey
) -> list[Any]:
    from sumpy.kernel import AxisTargetDerivative, LaplaceKernel, YukawaKernel

    from volumential.dmk.flatiron_bdmk import make_flatiron_bdmk_solver

    if len(dens_bt) != 1 or any(sk != sk.get_base_kernel() for sk in sks):
        raise ValueError("flatiron_bdmk requires 1 density and no source derivs")
    bks = {knl.get_base_kernel() for knl in utks}
    if len(bks) != 1 or not isinstance(bk := next(iter(bks)),
                                       (LaplaceKernel, YukawaKernel)):
        raise ValueError(f"flatiron_bdmk requires one Laplace/Yukawa base: {utks!r}")
    need_g = False
    for knl in utks:
        if knl == bk:
            continue
        if isinstance(knl, AxisTargetDerivative) and knl.inner_kernel == bk:
            need_g = True
        else:
            raise ValueError(f"flatiron_bdmk rejects target kernel {knl!r}")
    ckey = ("flatiron_bdmk", repr(bk), skey, self._dmk_eps)
    if (sol := self._solver_cache.get(ckey)) is None:
        bkw = {"q_order": self._q_order, "eps": self._dmk_eps,
               **_extra(self, "flatiron_bdmk")}
        if isinstance(bk, YukawaKernel):
            bkw["lam"] = float(np.real(sargs[bk.yukawa_lambda_name]))
        sol = make_flatiron_bdmk_solver(q, tree, bk, **bkw)
        self._solver_cache[ckey] = sol
    res = sol.evaluate_full(
        dens_bt[0], ifpgh=2 if need_g else 1, return_device=False
    )
    return [to_device(q, res.pot if k == bk else res.grad[int(k.axis)],
                      contiguous=True) for k in utks]
