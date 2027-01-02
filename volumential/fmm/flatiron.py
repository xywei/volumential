# SPDX-License-Identifier: MIT
"""Flatiron ``fmm2dpy`` / ``fmm3dpy`` volume-FMM bridge and ``finufft`` hook."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import hankel1

from volumential._runtime.device import to_host
from volumential.tables.list1 import FusedPointQuadList1Correction
from volumential.tables.table import (
    NearFieldInteractionTable,
    _extract_table_kernel_provenance,
    _normalize_table_list,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

    from volumential.tables.cache import NearFieldInteractionTableManager

_SUPPORTED_FLATIRON_KERNELS: dict[tuple[str, int], tuple[str, tuple[str, ...]]] = {
    ("laplace", 2): ("fmm2dpy", ("lfmm2d",)),
    ("helmholtz", 2): ("fmm2dpy", ("hfmm2d",)),
    ("stokes", 2): ("fmm2dpy", ("stfmm2d",)),
    ("biharmonic", 2): ("fmm2dpy", ("bhfmm2d",)),
    ("laplace", 3): ("fmm3dpy", ("lfmm3d",)),
    ("helmholtz", 3): ("fmm3dpy", ("hfmm3d",)),
    ("stokes", 3): ("fmm3dpy", ("stfmm3d",)),
}
_FMM3D_LAPLACE_PG2_EPS_THRESHOLD = 1e-8


def _require_pyopencl_array() -> Any:
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support ('pyopencl' missing)."
        ) from exc
    return cla_mod


def _resolve_fmm3d_laplace_pg(
    eps: float, *, pg: int = 1, pgt: int = 0
) -> tuple[int, int]:
    if float(eps) < _FMM3D_LAPLACE_PG2_EPS_THRESHOLD:
        return (2 if pg == 1 else pg), (2 if pgt == 1 else pgt)
    return pg, pgt


def _call_fmm3d_laplace(
    backend: Callable[..., Any], *, eps: float, sources: np.ndarray,
    charges: np.ndarray, targets: np.ndarray | None = None,
    pg: int = 1, pgt: int = 0,
) -> Any:
    eff_pg, eff_pgt = _resolve_fmm3d_laplace_pg(
        eps, pg=pg, pgt=pgt if targets is not None else 0
    )
    extra = {} if targets is None else {"targets": targets, "pgt": eff_pgt}
    return backend(eps=eps, sources=sources, charges=charges, pg=eff_pg, **extra)


def _normalize_kernel_name(kernel: Any, dim: int | None) -> tuple[str, int]:
    from sumpy.kernel import BiharmonicKernel, HelmholtzKernel, LaplaceKernel

    if isinstance(kernel, str):
        if dim is None:
            raise ValueError("dim must be provided when kernel is a string")
        return kernel.strip().lower(), int(dim)
    for cls, name in (
        (LaplaceKernel, "laplace"), (HelmholtzKernel, "helmholtz"),
        (BiharmonicKernel, "biharmonic"),
    ):
        if isinstance(kernel, cls):
            k_dim = int(kernel.dim)
            if dim is not None and int(dim) != k_dim:
                raise ValueError(f"kernel.dim={k_dim} != dim={dim}")
            return name, k_dim
    raise ValueError(f"Unsupported Flatiron FMM kernel {kernel!r}")


def _eval_scalar_green(
    kernel_name: str, dim: int, dx: np.ndarray,
    *, helmholtz_k: float | complex | None = None,
) -> np.ndarray:
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)
    if kernel_name == "laplace":
        return (-0.5 / math.pi) * np.log(r) if dim == 2 else (0.25 / math.pi) / r
    if kernel_name == "helmholtz":
        assert helmholtz_k is not None
        return (
            0.25j * hankel1(0, helmholtz_k * r)
            if dim == 2 else np.exp(1j * helmholtz_k * r) / (4.0 * math.pi * r)
        )
    if kernel_name == "biharmonic" and dim == 2:
        return (0.125 / math.pi) * r2 * np.log(r)
    raise ValueError(f"Unsupported scalar kernel {kernel_name!r} in {dim}D")


def _eval_stokes_component_green(
    dim: int, i: int, j: int, dx: np.ndarray, *, mu: float = 1.0, sign: float = 1.0
) -> np.ndarray:
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)
    if dim == 2:
        return (sign / (4.0 * math.pi * mu)) * (
            (dx[i] * dx[j]) / r2 - (np.log(r) if i == j else 0.0)
        )
    return (sign / (8.0 * math.pi * mu)) * (
        (dx[i] * dx[j]) / (r * r2) + (1.0 / r if i == j else 0.0)
    )


def _extract_pot_array(res: Any) -> np.ndarray:
    ier = getattr(res, "ier", None)
    if ier is not None and np.any(np.asarray(ier) != 0):
        raise RuntimeError(f"Flatiron FMM failed with nonzero ier={ier!r}")
    for attr in ("pot", "vel"):
        val = getattr(res, attr, None)
        if val is not None:
            return np.asarray(val)
    return np.asarray(res)


def _validate_scalar_table_provenance(
    tables: list[NearFieldInteractionTable], kernel_name: str,
    *, is_complex: bool, helmholtz_k: float | complex | None = None,
) -> None:
    expected = {
        "laplace": "Laplace", "helmholtz": "Helmholtz", "biharmonic": "Biharmonic"
    }[kernel_name]
    for idx, tbl in enumerate(tables):
        dt = np.dtype(getattr(tbl, "dtype", np.float64))
        if is_complex != (dt.kind == "c"):
            raise ValueError(f"near_field_table[{idx}] dtype {dt} != {kernel_name!r}")
        fam, params = _extract_table_kernel_provenance(tbl)
        if fam != expected:
            raise ValueError(
                f"near_field_table[{idx}] kernel family {fam!r} != {expected!r}"
            )
        if kernel_name == "helmholtz":
            assert helmholtz_k is not None
            k_t = complex(helmholtz_k)
            if "k" not in params:
                raise ValueError(f"near_field_table[{idx}] lacks Helmholtz 'k'")
            tv = complex(params["k"])
            if abs(tv - k_t) > 1e-12 * max(1.0, abs(k_t)):
                raise ValueError(
                    f"near_field_table[{idx}] parameter k={tv} != {k_t}"
                )


def _validate_stokes_table_provenance(
    stokes_tables: dict[tuple[int, int], list[NearFieldInteractionTable]],
    dim: int, *, mu: float, stokes_sign: float,
) -> None:
    dx_p = np.array([2.0, 1.3] if dim == 2 else [2.0, 1.3, 0.7], np.float64)
    pt = tuple(float(v) for v in dx_p)
    for i in range(dim):
        for j in range(dim):
            ref = float(_eval_stokes_component_green(
                dim, i, j, dx_p[:, None], mu=mu, sign=stokes_sign
            )[0])
            for idx, tbl in enumerate(stokes_tables[(i, j)]):
                tag = f"Stokes near_field_table component ({i}, {j})[{idx}]"
                if np.dtype(getattr(tbl, "dtype", np.float64)).kind == "c":
                    raise ValueError(f"{tag} has complex dtype")
                kfunc = getattr(tbl, "kernel_func", None)
                if kfunc is not None:
                    val = float(np.real(kfunc(*pt)))
                    if abs(val - ref) > 1e-6 * max(abs(ref), 1e-12):
                        raise ValueError(
                            f"{tag} (mu={mu}) {val!r} != {ref!r}"
                        )
                else:
                    fam, params = _extract_table_kernel_provenance(tbl)
                    if fam is None or "stokes" not in fam.lower():
                        raise ValueError(f"{tag} lacks Stokes provenance")
                    if "mu" in params and (
                        abs(float(np.real(params["mu"])) - mu)
                        > 1e-12 * max(1.0, abs(mu))
                    ):
                        raise ValueError(
                            f"{tag} mu={params['mu']} != mu={mu}"
                        )


def _supports_nd_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "nd" for p in params)


def make_bhfmm2d_scalar_adapter(
    bhfmm2d_fn: Callable[..., Any],
) -> Callable[..., np.ndarray]:
    """Wrap an upstream ``fmm2dpy.bhfmm2d`` callable as a 2D Biharmonic backend."""
    use_nd2 = _supports_nd_kwarg(bhfmm2d_fn)
    legacy = (
        "make_bhfmm2d_scalar_adapter requires Flatiron fmm2d's two-channel "
        "(2, N) / (nd, 2, N) bhfmm2d API; legacy fmm2dpy 0.0.5 is unsupported."
    )

    def _call(src_f: np.ndarray, ch: np.ndarray, eps: float, pg: int, **kw: Any):
        try:
            return _extract_pot_array(
                bhfmm2d_fn(eps=eps, sources=src_f, charges=ch, pg=pg, **kw)
            )
        except AssertionError as exc:
            raise NotImplementedError(legacy) from exc

    def _scalar_biharmonic_backend(
        *, eps: float, sources: np.ndarray, charges: np.ndarray, pg: int = 1
    ) -> np.ndarray:
        src_f = np.asfortranarray(sources, np.float64)
        if src_f.ndim != 2 or src_f.shape[0] != 2:
            raise ValueError(f"bhfmm2d expects sources (2, N), got {src_f.shape}")
        n, q = int(src_f.shape[1]), np.asarray(charges, np.float64)
        if q.shape != (n,):
            raise ValueError(f"bhfmm2d expects charges ({n},), got {q.shape}")
        if n == 0:
            return np.zeros(0, np.float64)
        xs = src_f[0] - 0.5 * (float(np.min(src_f[0])) + float(np.max(src_f[0])))
        ys = src_f[1] - 0.5 * (float(np.min(src_f[1])) + float(np.max(src_f[1])))
        r2 = xs * xs + ys * ys
        bh_ch = np.zeros((2, 2, n), np.complex128, order="F")
        bh_ch[0, 0, :], bh_ch[1, 0, :] = q + 1j * (q * r2), (q * xs) + 1j * (q * ys)
        if use_nd2:
            pot = _call(src_f, bh_ch, eps, pg, nd=2)
            if pot.shape != (2, n):
                raise ValueError(f"bhfmm2d(nd=2) returned {pot.shape}, want (2,{n})")
            v0, v1 = np.asarray(pot[0], np.complex128), np.asarray(pot[1], np.complex128)
        else:
            vals = []
            for ch in (bh_ch[0], bh_ch[1]):
                p = _call(src_f, np.asfortranarray(ch, np.complex128), eps, pg)
                p = p[0] if p.ndim == 2 and p.shape[0] == 1 else p
                if p.shape != (n,):
                    raise ValueError(f"bhfmm2d(nd=1) returned {p.shape}, want ({n},)")
                vals.append(np.asarray(p, np.complex128))
            v0, v1 = vals
        return 0.5 * (r2 * v0.real - 2.0 * (xs * v1.real + ys * v1.imag) + v0.imag)

    return _scalar_biharmonic_backend


def _load_flatiron_routine(kernel_name: str, dim: int) -> Callable[..., Any]:
    pkg, fn_names = _SUPPORTED_FLATIRON_KERNELS[(kernel_name, dim)]
    try:
        mod = __import__(pkg)
    except ImportError as exc:
        raise ImportError(
            f"Flatiron {dim}D {kernel_name} requires {pkg!r} (pip install {pkg})."
        ) from exc
    for fn_name in fn_names:
        fn = getattr(mod, fn_name, None)
        if fn is not None:
            return (
                make_bhfmm2d_scalar_adapter(fn)
                if (kernel_name, dim) == ("biharmonic", 2) else fn
            )
    raise ImportError(f"Package {pkg!r} does not expose {fn_names!r}.")


def _normalize_stokes_tables(
    dim: int, near_field_table: Any, *, mu: float = 1.0
) -> dict[tuple[int, int], list[NearFieldInteractionTable]]:
    from sumpy.kernel import StokesletComponentKernel

    out: dict[tuple[int, int], list[NearFieldInteractionTable]] = {}
    if isinstance(near_field_table, Mapping):
        for i in range(dim):
            for j in range(dim):
                raw = near_field_table.get((i, j), near_field_table.get((j, i)))
                if raw is None:
                    cands = [
                        repr(StokesletComponentKernel(dim, a, b))
                        for a, b in ((i, j), (j, i))
                    ]
                    try:
                        from volumential.kernels import free_space as op

                        cands += [
                            repr(op.stokes_velocity(dim, a, b, mu=mu))
                            for a, b in ((i, j), (j, i))
                        ]
                    except (ImportError, AttributeError):
                        pass
                    raw = next(
                        (near_field_table[k] for k in cands if k in near_field_table),
                        None,
                    )
                    if raw is None:
                        raise KeyError(f"Missing Stokes table for {(i, j)}")
                out[(i, j)] = _normalize_table_list(raw)
        return out
    if isinstance(near_field_table, Sequence) and len(near_field_table) == dim:
        for i, row in enumerate(near_field_table):
            if not isinstance(row, Sequence) or len(row) != dim:
                raise ValueError(f"Stokes table sequence must be ({dim}, {dim})")
            for j, item in enumerate(row):
                out[(i, j)] = _normalize_table_list(item)
        return out
    raise TypeError(f"Stokes table must be a mapping or ({dim}, {dim}) sequence")


def _infer_stokes_sign(
    dim: int, table00: NearFieldInteractionTable,
    *, mu: float, stokes_sign: float | str,
) -> float:
    if isinstance(stokes_sign, (int, float, np.integer, np.floating)):
        sgn = float(stokes_sign)
        if sgn not in (-1.0, 1.0):
            raise ValueError(f"stokes_sign must be +-1 or 'auto', got {stokes_sign!r}")
        return sgn
    if stokes_sign != "auto":
        raise ValueError(f"stokes_sign must be +-1 or 'auto', got {stokes_sign!r}")
    kfunc = getattr(table00, "kernel_func", None)
    if kfunc is None:
        raise ValueError("Cannot infer stokes_sign without table[(0, 0)].kernel_func")
    probe = (2.0, 0.0) if dim == 2 else (2.0, 0.0, 0.0)
    val = float(np.real(kfunc(*probe)))
    ref = float(_eval_stokes_component_green(
        dim, 0, 0, np.array(probe)[:, None], mu=mu, sign=1.0
    )[0])
    if abs(val + ref) < 1e-6 * abs(ref):
        return -1.0
    if abs(val - ref) < 1e-6 * abs(ref):
        return 1.0
    raise ValueError(f"Cannot infer stokes_sign: {val!r} != +-{ref!r}")


class FlatironFMMVolumeSolver:
    """Volume-potential solver bridging Flatiron ``fmm2dpy``/``fmm3dpy`` with
    Volumential's fused canonical-orbit List 1 tables.
    """

    def __init__(
        self, queue: cl.CommandQueue, tree: Any, trav: Any, kernel: Any,
        near_field_table: Any, *, dim: int | None = None, eps: float = 1e-12,
        helmholtz_k: float | complex | None = None, mu: float = 1.0,
        stokes_sign: float | str = "auto",
        backend: Callable[..., Any] | None = None,
        backend_scale: float | complex | str = "auto",
        quad_order: int | None = None, potential_kind: int = 1,
        transform: str = "auto", case_encoding_bias: float = 1e-4,
    ) -> None:
        k_name, k_dim = _normalize_kernel_name(
            kernel, int(tree.dimensions) if dim is None else int(dim)
        )
        if k_dim != int(tree.dimensions):
            raise ValueError(f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})")
        if (k_name, k_dim) not in _SUPPORTED_FLATIRON_KERNELS:
            raise ValueError(f"Unsupported Flatiron FMM ({k_name!r}, {k_dim})")
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError("FlatironFMMVolumeSolver requires sources_are_targets=True")
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")
        hk_val: complex | None = None
        if k_name == "helmholtz":
            if helmholtz_k is None or complex(helmholtz_k) == 0.0:
                raise ValueError("helmholtz_k must be nonzero for Helmholtz")
            hk_val = complex(helmholtz_k)
        mu_val = float(mu)
        if k_name == "stokes" and (not math.isfinite(mu_val) or mu_val <= 0.0):
            raise ValueError(f"mu must be finite and positive, got {mu!r}")

        self.queue, self.tree, self.trav = queue, tree, trav
        self.dim, self.kernel_name = k_dim, k_name
        self.eps, self.mu, self.helmholtz_k = float(eps), mu_val, hk_val
        self.is_vector, self.is_complex = k_name == "stokes", k_name == "helmholtz"
        self.eval_dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_pts, self.transform = int(tree.nsources), transform
        self._backend = backend or _load_flatiron_routine(k_name, k_dim)
        self.sources_tree = np.asfortranarray(np.stack([
            to_host(queue, tree.sources[a]).astype(np.float64) for a in range(k_dim)
        ]))
        uid, stid = (
            getattr(tree, "user_source_ids", None),
            getattr(tree, "sorted_target_ids", None),
        )
        self.user_source_ids = (
            to_host(queue, uid).astype(np.int64) if uid is not None
            else np.arange(self.n_pts, np.int64)
        )
        if stid is not None:
            self.sorted_target_ids = to_host(queue, stid).astype(np.int64)
        else:
            self.sorted_target_ids = np.empty(self.n_pts, np.int64)
            self.sorted_target_ids[self.user_source_ids] = np.arange(self.n_pts, np.int64)

        self._scalar_corr: FusedPointQuadList1Correction | None = None
        self._stokes_corrs: dict[tuple[int, int], FusedPointQuadList1Correction] = {}
        self.stokes_sign = 1.0
        ckw = {
            "eval_dtype": self.eval_dtype, "quad_order": quad_order,
            "potential_kind": potential_kind, "transform": transform,
            "case_encoding_bias": case_encoding_bias,
        }
        if not self.is_vector:
            tbls = _normalize_table_list(near_field_table)
            _validate_scalar_table_provenance(
                tbls, k_name, is_complex=self.is_complex, helmholtz_k=hk_val
            )
            sr, sp, lc = {
                ("laplace", 2): ("log_const", 2.0, -0.5 / math.pi),
                ("laplace", 3): ("homogeneous", 2.0, 0.0),
                ("biharmonic", 2): ("biharmonic_2d", 4.0, 0.0),
            }.get((k_name, k_dim), ("none", 0.0, 0.0))
            self._scalar_corr = FusedPointQuadList1Correction(
                queue, tree, trav, tbls,
                lambda dx: _eval_scalar_green(k_name, k_dim, dx, helmholtz_k=hk_val),
                scale_rule=sr, scaling_power=sp, log_coeff=lc, **ckw,
            )
            first_corr = self._scalar_corr
        else:
            st_tbls = _normalize_stokes_tables(k_dim, near_field_table, mu=mu_val)
            self.stokes_sign = _infer_stokes_sign(
                k_dim, st_tbls[(0, 0)][0], mu=mu_val, stokes_sign=stokes_sign
            )
            _validate_stokes_table_provenance(
                st_tbls, k_dim, mu=mu_val, stokes_sign=self.stokes_sign
            )
            for i in range(k_dim):
                for j in range(k_dim):
                    is_log = k_dim == 2 and i == j
                    lc = (-self.stokes_sign / (4.0 * math.pi * mu_val)) if is_log else 0.0
                    self._stokes_corrs[(i, j)] = FusedPointQuadList1Correction(
                        queue, tree, trav, st_tbls[(i, j)],
                        lambda dx, _i=i, _j=j: _eval_stokes_component_green(
                            k_dim, _i, _j, dx, mu=mu_val, sign=self.stokes_sign
                        ),
                        scale_rule="log_const" if is_log else "homogeneous",
                        scaling_power=2.0, log_coeff=lc, **ckw,
                    )
            first_corr = self._stokes_corrs[(0, 0)]
        self.quad_order = first_corr.quad_order
        self.q_weights_tree = first_corr.q_weights_tree

        self.backend_scale: float | complex
        if backend_scale == "auto":
            self.backend_scale = self._calibrate_backend_scale()
        elif isinstance(backend_scale, (int, float, complex, np.number)):
            if self.is_complex:
                self.backend_scale = complex(backend_scale)
            elif isinstance(backend_scale, (complex, np.complexfloating)):
                raise TypeError("real kernel requires real backend_scale")
            else:
                self.backend_scale = float(np.real(backend_scale))
        else:
            raise ValueError(f"invalid backend_scale={backend_scale!r}")

    def _call_backend(
        self, sources: np.ndarray, weighted_strengths: np.ndarray
    ) -> np.ndarray:
        src_f = np.asfortranarray(sources, np.float64)
        if self.kernel_name == "helmholtz":
            res = self._backend(
                eps=self.eps, zk=self.helmholtz_k, sources=src_f,
                charges=np.ascontiguousarray(weighted_strengths, np.complex128), pg=1,
            )
            return _extract_pot_array(res).astype(np.complex128, copy=False)
        if self.kernel_name == "stokes":
            stok = np.asfortranarray(weighted_strengths, np.float64)
            try:
                res = self._backend(eps=self.eps, sources=src_f, stoklet=stok, ifppreg=1)
            except TypeError:
                res = self._backend(eps=self.eps, sources=src_f, stoklet=stok, pg=1)
            pot = _extract_pot_array(res)
            pot = pot[0] if pot.ndim == 3 and pot.shape[0] == 1 else pot
            if pot.shape != (self.dim, src_f.shape[1]):
                raise ValueError(f"Stokes returned {pot.shape}, want {(self.dim, src_f.shape[1])}")
            return pot.astype(np.float64, copy=False)
        ch = np.ascontiguousarray(weighted_strengths, np.float64)
        res = (
            _call_fmm3d_laplace(self._backend, eps=self.eps, sources=src_f, charges=ch, pg=1)
            if (self.kernel_name, self.dim) == ("laplace", 3)
            else self._backend(eps=self.eps, sources=src_f, charges=ch, pg=1)
        )
        pot = _extract_pot_array(res)
        return np.asarray(pot.real if (np.iscomplexobj(pot) and not self.is_complex) else pot, np.float64)

    def _calibrate_backend_scale(self) -> float | complex:
        rp = (
            1.0 / max(abs(self.helmholtz_k), 1.0)
            if (self.kernel_name == "helmholtz" and self.helmholtz_k is not None)
            else 2.0
        )
        pts = np.zeros((self.dim, 2), np.float64, order="F")
        pts[0, 1] = rp
        dx = pts[:, 1:2].copy()
        if self.is_vector:
            stok = np.zeros((self.dim, 2), np.float64, order="F")
            stok[0, 0] = 1.0
            m = float(self._call_backend(pts, stok)[0, 1])
            ref = float(_eval_stokes_component_green(
                self.dim, 0, 0, dx, mu=self.mu, sign=self.stokes_sign
            )[0])
            if not math.isfinite(m) or abs(m) == 0.0:
                raise RuntimeError(f"Stokes probe returned invalid {m!r}")
            return ref / m
        if self.kernel_name == "biharmonic":
            pts_bh = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 1.5]], np.float64, order="F")
            out_bh = self._call_backend(pts_bh, np.array([1.0, 0.0, 0.0]))
            ref_bh = _eval_scalar_green("biharmonic", 2, pts_bh[:, 1:])
            scales = []
            for idx, r_v in enumerate((0.5, 1.5)):
                mv = float(out_bh[idx + 1])
                if not math.isfinite(mv) or abs(mv) == 0.0:
                    raise RuntimeError(f"2D biharmonic probe at r={r_v} gave {mv!r}")
                scales.append(float(ref_bh[idx]) / mv)
            rel = abs(scales[0] - scales[1]) / max(abs(scales[0]), abs(scales[1]))
            tol = min(1e-2, max(1e-8, 1e2 * self.eps))
            if rel > tol:
                raise ValueError(
                    "2D biharmonic multi-displacement calibration failed "
                    f"(rel_diff={rel:.3e} > {tol:.1e})"
                )
            return 0.5 * (scales[0] + scales[1])
        out = self._call_backend(pts, np.array([1.0, 0.0], dtype=self.eval_dtype))
        mv = complex(out[1]) if self.is_complex else float(out[1])
        if not np.isfinite(mv) or abs(mv) == 0.0:
            raise RuntimeError(f"Probe for {self.dim}D {self.kernel_name} gave {mv!r}")
        ratio = (
            _eval_scalar_green(
                self.kernel_name, self.dim, dx, helmholtz_k=self.helmholtz_k
            )[0] / mv
        )
        return complex(ratio) if self.is_complex else float(np.real(ratio))

    def evaluate(
        self, density: np.ndarray | pyopencl.array.Array,
        weights: np.ndarray | pyopencl.array.Array | None = None,
        *, in_tree_order: bool = False, return_device: bool = False,
    ) -> np.ndarray | pyopencl.array.Array:
        """Evaluate the volume potential for *density* on the boxtree nodes."""
        q = self.queue
        f_h = to_host(q, density).astype(self.eval_dtype, copy=False)
        exp_sh = (self.dim, self.n_pts) if self.is_vector else (self.n_pts,)
        if f_h.shape != exp_sh:
            raise ValueError(f"density must have shape {exp_sh}, got {f_h.shape}")
        f_tree = f_h if in_tree_order else f_h[..., self.user_source_ids]
        if weights is None:
            w_tree = self.q_weights_tree
        else:
            w_h = to_host(q, weights).astype(np.float64, copy=False)
            if w_h.shape != (self.n_pts,):
                raise ValueError(f"weights shape {w_h.shape} != {(self.n_pts,)}")
            w_tree = w_h if in_tree_order else w_h[self.user_source_ids]
            if not np.allclose(w_tree, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError(
                    "Explicit weights must match canonical leaf Gauss-Legendre weights"
                )

        u_pt = self.backend_scale * self._call_backend(
            self.sources_tree, f_tree * (w_tree[None, :] if self.is_vector else w_tree)
        )
        cla = _require_pyopencl_array()

        def to_dev(a: np.ndarray) -> Any:
            return cla.to_device(q, np.ascontiguousarray(a, dtype=self.eval_dtype))

        if not self.is_vector:
            assert self._scalar_corr is not None
            out_dev = to_dev(u_pt)
            self._scalar_corr.accumulate(to_dev(f_tree), out_dev, queue=q).wait()
            if in_tree_order and return_device:
                return out_dev
            out_t = out_dev.get(q)
        else:
            out_ds = [to_dev(u_pt[i]) for i in range(self.dim)]
            f_ds = [to_dev(f_tree[j]) for j in range(self.dim)]
            for ev in [
                self._stokes_corrs[(i, j)].accumulate(f_ds[j], out_ds[i], queue=q)
                for i in range(self.dim) for j in range(self.dim)
            ]:
                ev.wait()
            out_t = np.stack([c.get(q) for c in out_ds], axis=0)
        out_f = out_t if in_tree_order else out_t[..., self.sorted_target_ids]
        return cla.to_device(q, np.ascontiguousarray(out_f)) if return_device else out_f


def stokes_near_field_tables(
    table_manager: NearFieldInteractionTableManager, dim: int, q_order: int,
    *, mu: float = 1.0, source_box_level: int = 0, **kwargs: Any,
) -> dict[tuple[int, int], NearFieldInteractionTable]:
    """Return symmetric Stokes component near-field tables for *table_manager*."""
    from volumential.kernels.free_space import stokes_velocity

    tables = {}
    for i in range(dim):
        for j in range(i, dim):
            knl = stokes_velocity(dim, i, j, mu=mu)
            tables[i, j], _ = table_manager.get_table(
                dim, repr(knl), q_order, source_box_level=source_box_level,
                sumpy_knl=knl, **kwargs,
            )
    return tables


def make_flatiron_fmm_solver(
    queue: cl.CommandQueue, tree: Any, trav: Any, kernel: Any,
    near_field_table: Any, **kwargs: Any,
) -> FlatironFMMVolumeSolver:
    """Factory constructing a configured :class:`FlatironFMMVolumeSolver`."""
    return FlatironFMMVolumeSolver(queue, tree, trav, kernel, near_field_table, **kwargs)


def make_finufft_smooth_backend(
    dim: int, spectral_symbol: Callable[[np.ndarray], np.ndarray], *,
    n_modes: int | tuple[int, ...], domain_extent: float,
    domain_origin: Sequence[float] | None = None, eps: float = 1e-12,
    finufft_module: Any = None,
) -> Callable[..., np.ndarray]:
    """Build a standalone ``finufft`` type-1/type-2 periodic spectral hook."""
    if dim not in (2, 3) or domain_extent <= 0.0:
        raise ValueError(f"invalid dim={dim} or domain_extent={domain_extent!r}")
    if finufft_module is None:
        try:
            import finufft as finufft_module  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "make_finufft_smooth_backend requires 'finufft' "
                "(pip install finufft)."
            ) from exc
    mt: tuple[int, ...] = (
        tuple(int(m) for m in n_modes) if isinstance(n_modes, tuple)
        else (int(n_modes),) * dim
    )
    if len(mt) != dim or any(m <= 0 for m in mt):
        raise ValueError(f"invalid n_modes={n_modes!r} for dim={dim}")
    origin = (
        np.zeros(dim, np.float64)
        if domain_origin is None else np.asarray(domain_origin, np.float64)
    )
    if origin.shape != (dim,):
        raise ValueError(f"domain_origin length {origin.shape} != ({dim},)")
    sx = 2.0 * math.pi / float(domain_extent)
    axes = [(np.arange(m, dtype=np.float64) - m // 2) * sx for m in mt]
    k_vec = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")])
    hat = (
        np.asarray(spectral_symbol(k_vec), np.complex128).reshape(mt)
        / (float(domain_extent) ** dim)
    )
    t1, t2 = getattr(finufft_module, f"nufft{dim}d1"), getattr(finufft_module, f"nufft{dim}d2")

    def _backend(
        *, eps: float = eps, sources: np.ndarray, charges: np.ndarray,
        pg: int = 1, **_extra: Any,
    ) -> np.ndarray:
        _ = pg
        coords = [
            np.ascontiguousarray((sources[a] - origin[a]) * sx, np.float64)
            for a in range(dim)
        ]
        f_hat = t1(
            *coords, np.ascontiguousarray(charges, np.complex128),
            mt, isign=-1, eps=float(eps),
        )
        return np.asarray(t2(*coords, f_hat * hat, isign=+1, eps=float(eps)))

    return _backend


__all__ = [
    "FlatironFMMVolumeSolver", "FusedPointQuadList1Correction",
    "make_bhfmm2d_scalar_adapter", "make_finufft_smooth_backend",
    "make_flatiron_fmm_solver", "stokes_near_field_tables",
]
