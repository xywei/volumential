# SPDX-License-Identifier: MIT
"""Optional Flatiron ``dmk`` (``pdmk``) backend and benchmark reference."""

from __future__ import annotations

import inspect
import math
import sys
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.special import k0

from volumential._runtime.device import to_host
from volumential.dmk.kernels import (
    LaplaceDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

PYDMK_KERNEL_IDS: dict[str, int] = {"yukawa": 0, "laplace": 1, "sqrt_laplace": 2, "stokeslet": 3, "stresslet": 4, "laplace_dipole": 5}
_3D_ONLY = frozenset({"stokeslet", "stresslet", "laplace_dipole"})
_SCALAR = frozenset({"yukawa", "laplace", "sqrt_laplace"})
_VELOCITY = frozenset({"stokeslet", "stresslet"})
_TREE_API_NAMES = ("pdmk_tree_create", "pdmk_tree_update_charges", "pdmk_tree_eval", "pdmk_tree_destroy")
_ALIASES = {
    "yukawa": "yukawa", "laplace": "laplace", "sqrtlaplace": "sqrt_laplace", "sqrt_laplace": "sqrt_laplace",
    "stokes": "stokeslet", "stokeslet": "stokeslet", "stresslet": "stresslet",
    "laplacedipole": "laplace_dipole", "laplace_dipole": "laplace_dipole",
}
_SCALE_EXPS: dict[tuple[str, int], tuple[int, int | None]] = {
    ("laplace", 2): (0, 1), ("laplace", 3): (1, 2), ("yukawa", 2): (0, 1), ("yukawa", 3): (1, 2),
    ("sqrt_laplace", 2): (1, 2), ("sqrt_laplace", 3): (2, 3),
    ("stokeslet", 3): (1, None), ("stresslet", 3): (2, None), ("laplace_dipole", 3): (2, 3),
}
_KERNEL_ENUMS = {0: ("YUKAWA", "DMK_YUKAWA"), 1: ("LAPLACE", "DMK_LAPLACE"), 2: ("SQRT_LAPLACE", "DMK_SQRT_LAPLACE"), 3: ("STOKESLET", "DMK_STOKESLET"), 4: ("STRESSLET", "DMK_STRESSLET"), 5: ("LAPLACE_DIPOLE", "DMK_LAPLACE_DIPOLE")}
_EVAL_ENUMS = {0: "NO_RESULT", 1: "POTENTIAL", 2: "POTENTIAL_GRAD", 3: "VELOCITY"}


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL device transfers."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support (optional dependency 'pyopencl' is not installed).") from exc
    return cla_mod


def _require_tables_opencl() -> tuple[Any, Any]:
    """Lazily import ``volumential.tables`` OpenCL helpers with an actionable error."""
    try:
        from volumential.tables import list1 as tables_list1, table as tables_table
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support (required by PyDMKVolumeSolver near-field table helpers).") from exc
    return tables_list1, tables_table


def _normalize_pydmk_kernel(kernel: Any, dim: int | None, lam: float | None) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, str):
        name = _ALIASES.get(kernel.strip().lower().replace("-", "_"), "")
        if not name:
            raise ValueError(f"Unsupported pydmk kernel {kernel!r}; expected one of {sorted(PYDMK_KERNEL_IDS)}.")
        if dim is None and name not in _3D_ONLY:
            raise ValueError("dim must be provided when kernel is given as a string")
        k_dim, lam_in = (3 if dim is None else int(dim)), lam
    else:
        name = next((kn for cls_t, kn in (((LaplaceDMKKernel, LaplaceKernel), "laplace"), ((YukawaDMKKernel, YukawaKernel), "yukawa"), ((StokesDMKKernel,), "stokeslet")) if isinstance(kernel, cls_t)), "")
        if not name:
            raise ValueError(f"Unsupported pydmk kernel {kernel!r}; expected one of {sorted(PYDMK_KERNEL_IDS)} or a matching DMK/Sumpy kernel.")
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_in = float(kernel.lam) if (isinstance(kernel, YukawaDMKKernel) and lam is None) else lam
    if k_dim not in (2, 3):
        raise ValueError(f"pydmk supports dim in (2, 3), got {k_dim}")
    if name in _3D_ONLY and k_dim != 3:
        raise ValueError(f"pydmk kernel {name!r} is only supported in 3D, got dim={k_dim}")
    if name == "yukawa":
        if lam_in is None or not math.isfinite(float(lam_in)) or float(lam_in) <= 0.0:
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return name, k_dim, float(lam_in)
    return name, k_dim, None


def _eval_pydmk_green(kernel_name: str, dim: int, dx: np.ndarray, *, lam: float | None = None) -> np.ndarray:
    """Evaluate Volumential's physical scalar Green's function on ``dx (dim, M)``."""
    r = np.sqrt(np.sum(dx * dx, axis=0))
    if kernel_name == "laplace":
        return (-0.5 / math.pi) * np.log(r) if dim == 2 else (0.25 / math.pi) / r
    if kernel_name == "yukawa":
        assert lam is not None
        return (0.5 / math.pi) * k0(lam * r) if dim == 2 else np.exp(-lam * r) / (4.0 * math.pi * r)
    if kernel_name == "sqrt_laplace":
        return (0.5 / math.pi) / r if dim == 2 else (0.5 / (math.pi * math.pi)) / (r * r)
    raise ValueError(f"Unsupported scalar pydmk kernel {kernel_name!r}")


def _load_pydmk_routine(fn_name: str = "pdmk") -> Callable[..., Any]:
    """Import ``pdmk`` or ``bdmk`` from optional ``pydmk`` (or ``dmk``) package."""
    for mod_name in ("pydmk", "dmk"):
        try:
            fn = getattr(__import__(mod_name), fn_name, None)
        except ImportError:
            continue
        if fn is not None:
            return fn
    raise ImportError(
        f"PyDMK backend requires the optional Flatiron DMK Python bindings ('dmk' or 'pydmk', exposing {fn_name!r}). "
        "Install Flatiron's DMK Python bindings from source (https://github.com/flatironinstitute/dmk) or pass a custom `backend` callable."
    )


def _extract_tree_api(obj: Any) -> dict[str, Callable[..., Any]] | None:
    """Extract the four ``pdmk_tree_*`` callables from a module, namespace, or dict."""
    if obj is None:
        return None
    out = {n: (obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)) for n in _TREE_API_NAMES}
    return out if all(callable(v) for v in out.values()) else None


def _is_official_dmk_pdmk(fn: Callable[..., Any]) -> bool:
    """Return ``True`` when *fn* uses Flatiron ``dmk`` 1.0.0's 10-argument signature."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        mod = sys.modules.get(getattr(fn, "__module__", ""))
        return mod is not None and any(hasattr(mod, a) for a in ("PdmkParams", "PDMKParams", "pdmk_params"))
    return len(params) >= 10 and ([p.name for p in params[:2]] == ["comm", "params"])


def _out_dim_for(kernel_name: str, dim: int, ifgrad: bool) -> int:
    """Return Flatiron interleaved output components per point."""
    return dim if kernel_name in _VELOCITY else ((1 + dim) if ifgrad else 1)


def _unpack_official_output(raw_out: np.ndarray, kernel_name: str, dim: int, n_src: int, ifgrad: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Unpack interleaved Flatiron ``dmk`` output into ``(pot_or_vel, grad_or_None)``."""
    if kernel_name in _VELOCITY:
        if raw_out.shape == (dim, n_src):
            return np.ascontiguousarray(raw_out, dtype=np.float64), None
        if raw_out.size != dim * n_src:
            raise ValueError(f"pydmk backend returned size {raw_out.size}, expected {dim * n_src}")
        return np.ascontiguousarray(raw_out.reshape(n_src, dim).T, dtype=np.float64), None
    if ifgrad:
        if raw_out.size != (1 + dim) * n_src:
            raise ValueError(f"pydmk backend returned size {raw_out.size}, expected {(1 + dim) * n_src}")
        packed = raw_out.reshape(n_src, 1 + dim)
        return np.ascontiguousarray(packed[:, 0], dtype=np.float64), np.ascontiguousarray(packed[:, 1:].T, dtype=np.float64)
    if raw_out.shape != (n_src,):
        raise ValueError(f"pydmk backend returned shape {raw_out.shape}, expected {(n_src,)}")
    return raw_out, None


def _build_official_dmk_params(
    fn: Callable[..., Any], *, dim: int, ikernel: int, eps: float, lam: float | None,
    iperiod: int, eval_path: str = "cpu", gpu_device_id: int = 0, ifgrad: bool = False,
) -> Any:
    """Build an initialized Flatiron ``dmk`` 1.0.0 ``PdmkParams`` object."""
    ep = eval_path.strip().lower()
    if ep not in ("cpu", "gpu"):
        raise ValueError(f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}")
    if ikernel in (3, 4) and ifgrad:
        raise ValueError("ifgrad=True is not supported for velocity kernels ('stokeslet', 'stresslet')")
    eval_path_i, eval_src_i = (1 if ep == "gpu" else 0), (3 if ikernel in (3, 4) else (2 if ifgrad else 1))
    mod = sys.modules.get(getattr(fn, "__module__", "")) or sys.modules.get("dmk")
    k_val, es_val, et_val, ep_val = ikernel, eval_src_i, 0, eval_path_i
    if mod is not None:
        if ikernel in _KERNEL_ENUMS:
            em, lc = _KERNEL_ENUMS[ikernel]
            ke = getattr(mod, "Kernel", None)
            k_val = getattr(ke, em) if (ke is not None and hasattr(ke, em)) else getattr(mod, lc, ikernel)
        if (ee := getattr(mod, "EvalType", None)) is not None:
            es_val, et_val = getattr(ee, _EVAL_ENUMS[eval_src_i], eval_src_i), getattr(ee, "NO_RESULT", 0)
        if (pe := getattr(mod, "EvalPath", None)) is not None:
            ep_val = getattr(pe, "GPU" if eval_path_i else "CPU", eval_path_i)
    init_def = getattr(mod, "pdmk_init_default_params", None) if mod is not None else None
    p_cls = (getattr(mod, "PdmkParams", None) or getattr(mod, "PDMKParams", None) or getattr(mod, "pdmk_params", None)) if mod is not None else None
    params: Any = None
    if callable(init_def):
        params = init_def()
    elif p_cls is not None:
        try:
            params = p_cls()
        except TypeError:
            params = p_cls(n_dim=dim, eps=eps, kernel=k_val, pgh_src=es_val, pgh_trg=et_val)
    fields = {
        "n_dim": dim, "ndim": dim, "eps": eps, "kernel": k_val, "ikernel": ikernel,
        "pgh_src": es_val, "pgh_trg": et_val, "eval_src": es_val, "eval_trg": et_val,
        "ifpgh": eval_src_i, "iperiod": iperiod, "use_periodic": int(bool(iperiod)),
        "eval_path": ep_val, "gpu_device_id": int(gpu_device_id),
    }
    if params is None:
        return SimpleNamespace(**fields, fparam=lam, beta=lam, n_per_leaf=80)
    for attr, val in fields.items():
        if hasattr(params, attr):
            setattr(params, attr, val)
    if hasattr(params, "n_per_leaf") and int(params.n_per_leaf or 0) <= 0:
        params.n_per_leaf = 80
    if lam is not None:
        if hasattr(params, "fparam"):
            if isinstance(params.fparam, np.ndarray) and params.fparam.size > 0:
                params.fparam[0] = lam
            else:
                params.fparam = float(lam)
        if hasattr(params, "beta"):
            params.beta = float(lam)
    return params


def _rescale_to_unit_box(sources: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Map ``sources (dim, N)`` into ``[0, 1)^dim`` returning ``(scaled, origin, L)``."""
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    x_min, x_max = np.min(sources, axis=1), np.max(sources, axis=1)
    if bool(np.all(x_min >= 0.0)) and bool(np.all(x_max < 1.0)):
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    ext = x_max - x_min
    scale_l = max(float(np.max(ext)), 1e-12) * (1.0 + 1e-4)
    pad = 0.5 * (scale_l - ext)
    return np.asfortranarray(((sources - x_min[:, None]) + pad[:, None]) / scale_l, dtype=np.float64), x_min - pad, scale_l


def _wrap_periodic_unit_box(sources: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Wrap periodic ``sources (dim, N)`` modulo 1 into ``[0, 1)^dim``."""
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    w = np.mod(sources, 1.0)
    return np.asfortranarray(np.where(w >= 1.0, 0.0, w), dtype=np.float64), np.zeros(dim, dtype=np.float64), 1.0


def _postscale_pydmk_output(
    *, kernel_name: str, dim: int, backend_scale: float, scale_l: float,
    charges: np.ndarray, pot_raw: np.ndarray, grad_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Undo unit-box rescaling and apply ``backend_scale`` to potential/gradient."""
    s, ell = float(backend_scale), float(scale_l)
    if ell == 1.0:
        return s * pot_raw, (None if grad_raw is None else s * grad_raw)
    if (exps := _SCALE_EXPS.get((kernel_name, dim))) is None:
        raise ValueError(f"Unsupported pydmk kernel {kernel_name!r}")
    pot_e, grad_e = exps
    pot_out = (s / (ell**pot_e)) * pot_raw if pot_e else s * pot_raw
    if kernel_name == "laplace" and dim == 2:
        pot_out = pot_out - (math.log(ell) / (2.0 * math.pi)) * (float(np.sum(charges)) - charges)
    return pot_out, (None if (grad_raw is None or grad_e is None) else (s / (ell**grad_e)) * grad_raw)


def _validate_pydmk_table_provenance(tables: list[Any], kernel_name: str, *, lam: float | None = None) -> None:
    """Verify every near-field table matches *(kernel_name, lam)*."""
    exp_fam = {"laplace": "Laplace", "yukawa": "Yukawa"}.get(kernel_name)
    for idx, tbl in enumerate(tables):
        if np.dtype(getattr(tbl, "dtype", np.float64)).kind == "c":
            raise ValueError(f"near_field_table[{idx}] has complex dtype for real pydmk kernel {kernel_name!r}")
        tbl_fam, tbl_prms = _require_tables_opencl()[1]._extract_table_kernel_provenance(tbl)
        if exp_fam is not None:
            if tbl_fam is None:
                raise ValueError(f"near_field_table[{idx}] does not carry kernel provenance metadata; cannot verify it matches {exp_fam}")
            if tbl_fam != exp_fam:
                raise ValueError(f"near_field_table[{idx}] kernel family {tbl_fam!r} does not match {kernel_name!r} (expected {exp_fam!r})")
            if kernel_name == "yukawa":
                assert lam is not None
                if "lam" not in tbl_prms:
                    raise ValueError(f"near_field_table[{idx}] does not record Yukawa parameter 'lam'; cannot verify it matches lam={lam}")
                if abs(float(np.real(tbl_prms["lam"])) - float(lam)) > 1e-12 * max(1.0, abs(float(lam))):
                    raise ValueError(f"near_field_table[{idx}] parameter lam={tbl_prms['lam']} does not match Yukawa lam={lam}")
        elif tbl_fam in ("Laplace", "Yukawa", "Helmholtz", "Biharmonic"):
            raise ValueError(f"near_field_table[{idx}] kernel family {tbl_fam!r} does not match {kernel_name!r}")


def _extract_pydmk_pot(res: Any) -> np.ndarray:
    """Extract a potential/velocity array from a ``pydmk`` return value."""
    return np.asarray(res.pot if hasattr(res, "pot") else (res["pot"] if isinstance(res, dict) and "pot" in res else res), dtype=np.float64)


def _extract_pydmk_pot_and_grad(res: Any, dim: int, n_src: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(pot, grad)`` from a legacy ``pydmk`` return value."""
    if hasattr(res, "pot") and hasattr(res, "grad"):
        pot, grad = np.asarray(res.pot, dtype=np.float64), np.asarray(res.grad, dtype=np.float64)
    elif isinstance(res, dict) and "pot" in res and "grad" in res:
        pot, grad = np.asarray(res["pot"], dtype=np.float64), np.asarray(res["grad"], dtype=np.float64)
    elif isinstance(res, tuple) and len(res) == 2:
        pot, grad = np.asarray(res[0], dtype=np.float64), np.asarray(res[1], dtype=np.float64)
    else:
        raise ValueError("pydmk backend with ifgrad=True must return both 'pot' and 'grad'")
    if pot.shape != (n_src,):
        raise ValueError(f"pydmk backend returned pot shape {pot.shape}, expected {(n_src,)}")
    if grad.shape == (dim, n_src):
        return pot, np.ascontiguousarray(grad, dtype=np.float64)
    if grad.shape == (n_src, dim):
        return pot, np.ascontiguousarray(grad.T, dtype=np.float64)
    raise ValueError(f"pydmk backend returned grad shape {grad.shape}, expected {(dim, n_src)}")


def _prepare_charges_and_normals(kernel_name: str, dim: int, n_src: int, charges: np.ndarray, normals: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and pack *charges* and *normals* for Flatiron ``dmk`` 1.0.0."""
    chg = np.asarray(charges, dtype=np.float64)
    if kernel_name in _SCALAR:
        if chg.shape != (n_src,):
            raise ValueError(f"charges must have shape {(n_src,)}, got {chg.shape}")
        if normals is not None:
            raise ValueError(f"normals is only supported for 'stresslet', not {kernel_name!r}")
        chg_c = np.ascontiguousarray(chg, dtype=np.float64)
        return chg_c, chg_c, None
    if chg.shape != (dim, n_src):
        raise ValueError(f"charges for {kernel_name!r} must have shape {(dim, n_src)}, got {chg.shape}")
    chg_c = np.ascontiguousarray(chg.T, dtype=np.float64).ravel()
    if kernel_name == "stresslet":
        if normals is None:
            raise ValueError("normals of shape (3, N) is required for 'stresslet'")
        nrm = np.asarray(normals, dtype=np.float64)
        if nrm.shape != (dim, n_src):
            raise ValueError(f"normals for 'stresslet' must have shape {(dim, n_src)}, got {nrm.shape}")
        return chg, chg_c, np.ascontiguousarray(nrm.T, dtype=np.float64).ravel()
    if normals is not None:
        raise ValueError(f"normals is only supported for 'stresslet', not {kernel_name!r}")
    return chg, chg_c, None


def _safe_destroy_tree(destroy_fn: Callable[[Any], Any], handle_box: list[Any]) -> None:
    """Destroy a persistent ``pdmk`` tree handle at most once."""
    if (h := handle_box[0]) is not None:
        handle_box[0] = None
        destroy_fn(h)


class PersistentPDMKTree:
    """Managed persistent Flatiron ``dmk`` tree handle for repeated evaluations."""

    def __init__(
        self, *, tree_api: dict[str, Callable[..., Any]], handle: Any, kernel_name: str,
        dim: int, n_src: int, origin: np.ndarray, scale_l: float, backend_scale: float, ifgrad: bool,
    ) -> None:
        self._tree_api, self._handle_box, self._lock = tree_api, [handle], threading.RLock()
        self.kernel_name, self.dim, self.n_src = kernel_name, int(dim), int(n_src)
        self.origin = np.ascontiguousarray(origin, dtype=np.float64)
        self.scale_l, self.backend_scale, self.ifgrad = float(scale_l), float(backend_scale), bool(ifgrad)
        self._finalizer = weakref.finalize(self, _safe_destroy_tree, tree_api["pdmk_tree_destroy"], self._handle_box)

    @property
    def is_closed(self) -> bool:
        """Return ``True`` once the underlying tree handle has been destroyed."""
        with self._lock:
            return self._handle_box[0] is None

    def close(self) -> None:
        """Destroy the persistent ``dmk`` tree handle (idempotent)."""
        with self._lock:
            if self._handle_box[0] is not None:
                self._finalizer.detach()
                _safe_destroy_tree(self._tree_api["pdmk_tree_destroy"], self._handle_box)

    def __enter__(self) -> PersistentPDMKTree:
        """Enter context manager returning *self*."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Destroy the persistent tree on context-manager exit."""
        _ = exc_type, exc, tb
        self.close()

    def _eval_scaled(self, charges: np.ndarray, normals: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        chg_l, chg_c, nrm_c = _prepare_charges_and_normals(self.kernel_name, self.dim, self.n_src, charges, normals)
        pot_src = np.zeros(_out_dim_for(self.kernel_name, self.dim, self.ifgrad) * self.n_src, dtype=np.float64)
        with self._lock:
            if (h := self._handle_box[0]) is None:
                raise RuntimeError("PersistentPDMKTree has already been closed")
            for k_fn, args in (("pdmk_tree_update_charges", (h, chg_c, nrm_c)), ("pdmk_tree_eval", (h, pot_src, None))):
                rc = self._tree_api[k_fn](*args)
                if isinstance(rc, (int, np.integer)) and int(rc) != 0:
                    raise RuntimeError(f"{k_fn} failed with nonzero status {rc}")
        pot_r, grad_r = _unpack_official_output(pot_src, self.kernel_name, self.dim, self.n_src, self.ifgrad)
        return _postscale_pydmk_output(kernel_name=self.kernel_name, dim=self.dim, backend_scale=self.backend_scale, scale_l=self.scale_l, charges=chg_l, pot_raw=pot_r, grad_raw=grad_r)

    def evaluate(self, charges: np.ndarray, *, normals: np.ndarray | None = None) -> np.ndarray:
        """Update charges and evaluate the potential (or velocity) on the tree."""
        return self._eval_scaled(charges, normals)[0]

    def evaluate_with_grad(self, charges: np.ndarray, *, normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Update charges and return ``(pot, grad)`` on a gradient-enabled tree."""
        if not self.ifgrad:
            raise ValueError("evaluate_with_grad requires a tree created with ifgrad=True")
        pot, grad = self._eval_scaled(charges, normals)
        assert grad is not None
        return pot, grad


class PyDMKParticleSolver:
    """Point-particle wrapper around Flatiron ``dmk.pdmk`` (or compatible mock)."""

    def __init__(
        self, kernel: Any, *, dim: int | None = None, eps: float = 1e-9, lam: float | None = None,
        iperiod: int = 0, eval_path: str = "cpu", gpu_device_id: int = 0, ifgrad: bool = False,
        reuse_tree: bool = True, rescale_to_unit_box: bool | str = "auto",
        backend: Callable[..., Any] | None = None, bdmk_backend: Callable[..., Any] | None = None,
        tree_api: Any = None, backend_scale: float | str = "auto",
    ) -> None:
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(kernel, dim, lam)
        ep = str(eval_path).strip().lower()
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")
        if ep not in ("cpu", "gpu"):
            raise ValueError(f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}")
        if int(gpu_device_id) < 0:
            raise ValueError(f"gpu_device_id must be >= 0, got {gpu_device_id!r}")
        if kernel_name in _VELOCITY and ifgrad:
            raise ValueError(f"ifgrad=True is not supported for velocity kernel {kernel_name!r}")
        if int(iperiod) != 0 and kernel_name not in _SCALAR:
            raise ValueError(f"periodic mode (iperiod={iperiod}) is only supported for scalar kernels, not {kernel_name!r}")
        if ep == "gpu" and (k_dim != 3 or int(iperiod) != 0 or kernel_name not in _SCALAR):
            raise ValueError(f"eval_path='gpu' is only supported in 3D for non-periodic scalar kernels, got dim={k_dim}, iperiod={iperiod}, kernel={kernel_name!r}")

        self.kernel_name, self.dim, self.ikernel = kernel_name, k_dim, PYDMK_KERNEL_IDS[kernel_name]
        self.lam, self.eps, self.iperiod = lam_val, float(eps), int(iperiod)
        self.eval_path, self.gpu_device_id, self.ifgrad, self.reuse_tree = ep, int(gpu_device_id), bool(ifgrad), bool(reuse_tree)
        self._pdmk = backend if backend is not None else _load_pydmk_routine("pdmk")
        self._bdmk, self._is_official = bdmk_backend, _is_official_dmk_pdmk(self._pdmk)
        if rescale_to_unit_box == "auto":
            self.rescale_to_unit_box = self._is_official
        elif isinstance(rescale_to_unit_box, bool):
            self.rescale_to_unit_box = rescale_to_unit_box
        else:
            raise ValueError(f"rescale_to_unit_box must be 'auto', True, or False, got {rescale_to_unit_box!r}")
        if tree_api is not None:
            if (resolved := _extract_tree_api(tree_api)) is None:
                raise ValueError(f"tree_api must expose callables {', '.join(_TREE_API_NAMES)}")
            self._tree_api: dict[str, Callable[..., Any]] | None = resolved
            self._tree_api_injected = True
        else:
            self._tree_api = _extract_tree_api(sys.modules.get(getattr(self._pdmk, "__module__", "")))
            self._tree_api_injected = False
        if backend_scale == "auto":
            self.backend_scale = self._calibrate_backend_scale()
        elif isinstance(backend_scale, (int, float, np.number)):
            self.backend_scale = float(backend_scale)
        else:
            raise ValueError(f"backend_scale must be 'auto' or a float, got {backend_scale!r}")

    @property
    def has_tree_api(self) -> bool:
        """Return ``True`` when the persistent ``pdmk_tree_*`` API is available."""
        return self._tree_api is not None

    def _call_legacy_pdmk(self, src_f: np.ndarray, charges: np.ndarray, normals: np.ndarray | None, lam_use: float | None, ifgrad: bool) -> tuple[np.ndarray, np.ndarray | None]:
        n_src = int(src_f.shape[1])
        chg_l = np.ascontiguousarray(charges, dtype=np.float64) if self.kernel_name in _SCALAR else np.asfortranarray(charges, dtype=np.float64)
        kw: dict[str, Any] = {"sources": src_f, "charges": chg_l, "ikernel": self.ikernel, "eps": self.eps, "iperiod": self.iperiod, "ifpgh": 2 if ifgrad else 1}
        if lam_use is not None:
            kw["beta"] = lam_use
        if normals is not None:
            kw["normals"] = np.asfortranarray(normals, dtype=np.float64)
        try:
            res = self._pdmk(**kw)
        except TypeError:
            acc = {"iperiod": False, "ifpgh": ifgrad, "normals": normals is not None}
            try:
                sig = inspect.signature(self._pdmk)
                has_vk = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                acc = {k: (k in sig.parameters or has_vk) for k in acc}
            except (TypeError, ValueError):
                pass
            if self.iperiod != 0 and not acc["iperiod"]:
                raise ValueError(f"pydmk backend {self._pdmk!r} does not accept 'iperiod', so non-zero iperiod={self.iperiod} cannot be honored") from None
            if ifgrad and not acc["ifpgh"]:
                raise ValueError(f"pydmk backend {self._pdmk!r} does not accept 'ifpgh', so ifgrad=True cannot be honored") from None
            if normals is not None and not acc["normals"]:
                raise ValueError(f"pydmk backend {self._pdmk!r} does not accept 'normals'") from None
            pkw: dict[str, Any] = {"ikernel": self.ikernel, "eps": self.eps}
            if acc["iperiod"]:
                pkw["iperiod"] = self.iperiod
            if lam_use is not None:
                pkw["beta"] = lam_use
            if acc["ifpgh"]:
                pkw["ifpgh"] = 2 if ifgrad else 1
            if normals is not None:
                pkw["normals"] = np.asfortranarray(normals, dtype=np.float64)
            try:
                res = self._pdmk(src_f, chg_l, **pkw)
            except TypeError:
                if ifgrad or normals is not None or "ifpgh" not in pkw:
                    raise
                pkw.pop("ifpgh")
                res = self._pdmk(src_f, chg_l, **pkw)
        if ifgrad:
            return _extract_pydmk_pot_and_grad(res, self.dim, n_src)
        pot = _extract_pydmk_pot(res)
        exp = (self.dim, n_src) if self.kernel_name in _VELOCITY else (n_src,)
        if pot.shape != exp:
            raise ValueError(f"pydmk backend returned shape {pot.shape}, expected {exp}")
        return pot, None

    def _call_pdmk_raw(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None = None, lam: float | None = None, ifgrad: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        src_f = np.asfortranarray(sources, dtype=np.float64)
        n_src = int(src_f.shape[1])
        _, chg_c, nrm_c = _prepare_charges_and_normals(self.kernel_name, self.dim, n_src, charges, normals)
        lam_use = self.lam if lam is None else lam
        if not self._is_official:
            return self._call_legacy_pdmk(src_f, charges, normals, lam_use, ifgrad)
        params = _build_official_dmk_params(self._pdmk, dim=self.dim, ikernel=self.ikernel, eps=self.eps, lam=lam_use, iperiod=self.iperiod, eval_path=self.eval_path, gpu_device_id=self.gpu_device_id, ifgrad=ifgrad)
        pot_src, empty = np.zeros(_out_dim_for(self.kernel_name, self.dim, ifgrad) * n_src, dtype=np.float64), np.empty(0, dtype=np.float64)
        res = self._pdmk(None, params, n_src, np.ascontiguousarray(sources.T, dtype=np.float64).ravel(), chg_c, nrm_c, 0, empty, pot_src, empty)
        if isinstance(res, (int, np.integer)) and int(res) != 0:
            raise RuntimeError(f"dmk.pdmk failed with nonzero status {res}")
        return _unpack_official_output(pot_src if (res is None or isinstance(res, (int, np.integer))) else _extract_pydmk_pot(res), self.kernel_name, self.dim, n_src, ifgrad)

    def _calibrate_backend_scale(self) -> float:
        r_p = min(0.25, 0.5 / max(self.lam, 1.0)) if (self.kernel_name == "yukawa" and self.lam is not None) else 0.25
        pts = np.full((self.dim, 2), 0.25, dtype=np.float64, order="F")
        pts[0, 1] = 0.25 + r_p
        dx = np.zeros((self.dim, 1), dtype=np.float64)
        dx[0, 0] = r_p
        if self.kernel_name in _SCALAR:
            out, _ = self._call_pdmk_raw(pts, np.array([1.0, 0.0], dtype=np.float64), lam=self.lam, ifgrad=self.ifgrad)
            measured, ref = float(out[1]), float(_eval_pydmk_green(self.kernel_name, self.dim, dx, lam=self.lam)[0])
        else:
            chg = np.zeros((3, 2), dtype=np.float64)
            chg[0, 0] = 1.0
            out, _ = self._call_pdmk_raw(pts, chg, normals=(chg.copy() if self.kernel_name == "stresslet" else None), ifgrad=(self.ifgrad if self.kernel_name == "laplace_dipole" else False))
            measured = float(out[0, 1] if self.kernel_name in _VELOCITY else out[1])
            ref = {"stokeslet": 1.0 / (4.0 * math.pi * r_p), "stresslet": -3.0 / (4.0 * math.pi * r_p * r_p), "laplace_dipole": 1.0 / (4.0 * math.pi * r_p * r_p)}[self.kernel_name]
        if not math.isfinite(measured) or abs(measured) == 0.0:
            raise RuntimeError(f"pydmk probe for {self.dim}D {self.kernel_name} returned invalid value {measured!r}")
        return ref / measured

    def _prepare_sources(self, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float | None]:
        src = np.asarray(sources, dtype=np.float64)
        if src.ndim != 2 or src.shape[0] != self.dim:
            raise ValueError(f"sources must have shape ({self.dim}, N), got {src.shape}")
        src_u, org, ell = (_wrap_periodic_unit_box(src) if self.iperiod != 0 else _rescale_to_unit_box(src)) if self.rescale_to_unit_box else (np.asfortranarray(src, dtype=np.float64), np.zeros(self.dim, dtype=np.float64), 1.0)
        return src_u, org, ell, (self.lam * ell if (self.kernel_name == "yukawa" and self.lam is not None) else self.lam)

    def create_tree(self, sources: np.ndarray, *, ifgrad: bool | None = None) -> PersistentPDMKTree:
        """Create a persistent Flatiron ``dmk`` tree for fixed *sources*."""
        if self._tree_api is None:
            raise RuntimeError("Persistent tree reuse requires the Flatiron dmk 1.0.0 pdmk_tree_* API (not exposed by the configured backend)")
        use_g = self.ifgrad if ifgrad is None else bool(ifgrad)
        if use_g and self.kernel_name in _VELOCITY:
            raise ValueError(f"ifgrad=True is not supported for velocity kernel {self.kernel_name!r}")
        src_u, org, ell, lam_e = self._prepare_sources(sources)
        n_src = int(src_u.shape[1])
        if not self.rescale_to_unit_box and not self._tree_api_injected and n_src > 0 and (bool(np.any(src_u < 0.0)) or bool(np.any(src_u >= 1.0))):
            raise ValueError("Native Flatiron dmk pdmk_tree_create requires all coordinates in [0, 1)^dim; pass rescale_to_unit_box=True or rescale sources.")
        params = _build_official_dmk_params(self._pdmk, dim=self.dim, ikernel=self.ikernel, eps=self.eps, lam=lam_e, iperiod=self.iperiod, eval_path=self.eval_path, gpu_device_id=self.gpu_device_id, ifgrad=use_g)
        handle = self._tree_api["pdmk_tree_create"](None, params, n_src, np.ascontiguousarray(src_u.T, dtype=np.float64).ravel(), np.zeros(n_src if self.kernel_name in _SCALAR else self.dim * n_src, dtype=np.float64), np.zeros(self.dim * n_src, dtype=np.float64) if self.kernel_name == "stresslet" else None, 0, None)
        return PersistentPDMKTree(tree_api=self._tree_api, handle=handle, kernel_name=self.kernel_name, dim=self.dim, n_src=n_src, origin=org, scale_l=ell, backend_scale=self.backend_scale, ifgrad=use_g)

    def _eval_scaled(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None, ifgrad: bool) -> tuple[np.ndarray, np.ndarray | None]:
        src_u, _, ell, lam_e = self._prepare_sources(sources)
        chg_l, _, _ = _prepare_charges_and_normals(self.kernel_name, self.dim, int(src_u.shape[1]), charges, normals)
        pot_r, grad_r = self._call_pdmk_raw(src_u, charges, normals=normals, lam=lam_e, ifgrad=ifgrad)
        return _postscale_pydmk_output(kernel_name=self.kernel_name, dim=self.dim, backend_scale=self.backend_scale, scale_l=ell, charges=chg_l, pot_raw=pot_r, grad_raw=grad_r)

    def evaluate(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None = None) -> np.ndarray:
        """Evaluate punctured particle potential/velocity at *sources* ``(dim, N)``."""
        return self._eval_scaled(sources, charges, normals=normals, ifgrad=self.ifgrad)[0]

    def evaluate_with_grad(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(pot, grad)`` at *sources* ``(dim, N)`` with ``grad (dim, N)``."""
        if self.kernel_name in _VELOCITY:
            raise ValueError(f"evaluate_with_grad is not supported for velocity kernel {self.kernel_name!r}")
        pot, grad = self._eval_scaled(sources, charges, normals=normals, ifgrad=True)
        assert grad is not None
        return pot, grad

    def evaluate_box_source(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``pydmk.bdmk`` (or injected *bdmk_backend*) directly."""
        fn = self._bdmk if self._bdmk is not None else _load_pydmk_routine("bdmk")
        kwargs.setdefault("ikernel", self.ikernel)
        kwargs.setdefault("eps", self.eps)
        if self.lam is not None:
            kwargs.setdefault("beta", self.lam)
        return fn(*args, **kwargs)


class PyDMKVolumeSolver:
    """List-1-corrected volume-potential solver bridging ``dmk.pdmk`` and Volumential."""

    def __init__(
        self, queue: cl.CommandQueue, tree: Any, trav: Any, kernel: Any, near_field_table: Any, *,
        dim: int | None = None, eps: float = 1e-9, lam: float | None = None, eval_path: str = "cpu",
        gpu_device_id: int = 0, ifgrad: bool = False, reuse_tree: bool = True, rescale_to_unit_box: bool | str = "auto",
        backend: Callable[..., Any] | None = None, tree_api: Any = None, backend_scale: float | str = "auto",
        quad_order: int | None = None, potential_kind: int = 1, transform: str = "auto", case_encoding_bias: float = 1e-4,
    ) -> None:
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(kernel, int(tree.dimensions) if dim is None else int(dim), lam)
        if kernel_name not in _SCALAR:
            raise ValueError(f"PyDMKVolumeSolver supports scalar kernels ('laplace', 'yukawa', 'sqrt_laplace'), got {kernel_name!r}")
        if k_dim != int(tree.dimensions):
            raise ValueError(f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})")
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError("PyDMKVolumeSolver requires a coincident tree (sources_are_targets=True)")

        self.queue, self.tree, self.trav = queue, tree, trav
        self.dim, self.kernel_name, self.lam, self.eps = k_dim, kernel_name, lam_val, float(eps)
        self.eval_path, self.gpu_device_id, self.ifgrad, self.reuse_tree = str(eval_path).strip().lower(), int(gpu_device_id), bool(ifgrad), bool(reuse_tree)
        self.n_pts, self.eval_dtype = int(tree.nsources), np.dtype(np.float64)
        self.particle_solver = PyDMKParticleSolver(kernel_name, dim=k_dim, eps=eps, lam=lam_val, eval_path=eval_path, gpu_device_id=gpu_device_id, ifgrad=ifgrad, reuse_tree=reuse_tree, rescale_to_unit_box=rescale_to_unit_box, backend=backend, tree_api=tree_api, backend_scale=backend_scale)
        self.backend_scale = self.particle_solver.backend_scale
        self.sources_tree = np.asfortranarray(np.stack([to_host(queue, tree.sources[a]).astype(np.float64) for a in range(k_dim)], axis=0))
        u_raw, s_raw = getattr(tree, "user_source_ids", None), getattr(tree, "sorted_target_ids", None)
        self.user_source_ids = to_host(queue, u_raw).astype(np.int64) if u_raw is not None else np.arange(self.n_pts, dtype=np.int64)
        if s_raw is not None:
            self.sorted_target_ids = to_host(queue, s_raw).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv

        tables_list1, tables_table = _require_tables_opencl()
        tables = tables_table._normalize_table_list(near_field_table)
        _validate_pydmk_table_provenance(tables, kernel_name, lam=lam_val)
        sr, sp, lc = {("laplace", 2): ("log_const", 2.0, -0.5 / math.pi), ("laplace", 3): ("homogeneous", 2.0, 0.0), ("sqrt_laplace", 2): ("homogeneous", 1.0, 0.0), ("sqrt_laplace", 3): ("homogeneous", 1.0, 0.0)}.get((kernel_name, k_dim), ("none", 0.0, 0.0))
        self._list1_corr = tables_list1.FusedPointQuadList1Correction(queue, tree, trav, tables, lambda dx: _eval_pydmk_green(kernel_name, k_dim, dx, lam=lam_val), eval_dtype=self.eval_dtype, scale_rule=sr, scaling_power=sp, log_coeff=lc, quad_order=quad_order, potential_kind=potential_kind, transform=transform, case_encoding_bias=case_encoding_bias)
        self.quad_order, self.q_weights_tree = self._list1_corr.quad_order, self._list1_corr.q_weights_tree
        self._persistent_tree: PersistentPDMKTree | None = self.particle_solver.create_tree(self.sources_tree, ifgrad=self.ifgrad) if (self.reuse_tree and self.particle_solver.has_tree_api) else None

    def close(self) -> None:
        """Release any persistent Flatiron ``dmk`` tree handle (idempotent)."""
        if self._persistent_tree is not None:
            self._persistent_tree.close()
            self._persistent_tree = None

    def __enter__(self) -> PyDMKVolumeSolver:
        """Enter context manager returning *self*."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Release persistent resources on context-manager exit."""
        _ = exc_type, exc, tb
        self.close()

    def evaluate(self, density: np.ndarray | pyopencl.array.Array, weights: np.ndarray | pyopencl.array.Array | None = None, *, in_tree_order: bool = False, return_device: bool = False) -> np.ndarray | pyopencl.array.Array:
        """Evaluate the volume potential for *density* on the boxtree nodes."""
        f_h = to_host(self.queue, density).astype(np.float64, copy=False)
        if f_h.shape != (self.n_pts,):
            raise ValueError(f"density must have shape {(self.n_pts,)}, got {f_h.shape}")
        f_t = f_h if in_tree_order else f_h[self.user_source_ids]
        if weights is None:
            w_t = self.q_weights_tree
        else:
            w_h = to_host(self.queue, weights).astype(np.float64, copy=False)
            if w_h.shape != (self.n_pts,):
                raise ValueError(f"weights must have shape {(self.n_pts,)}, got {w_h.shape}")
            w_t = w_h if in_tree_order else w_h[self.user_source_ids]
            if not np.allclose(w_t, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError("Explicit weights must match the canonical leaf Gauss-Legendre quadrature weights used by FusedPointQuadList1Correction (within rtol=1e-12, atol=1e-13).")
        weighted = f_t * w_t
        u_pt = self._persistent_tree.evaluate(weighted) if (self._persistent_tree is not None and not self._persistent_tree.is_closed) else self.particle_solver.evaluate(self.sources_tree, weighted)
        cla = _require_pyopencl_array()
        out_dev = cla.to_device(self.queue, np.ascontiguousarray(u_pt, dtype=np.float64))
        self._list1_corr.accumulate(cla.to_device(self.queue, np.ascontiguousarray(f_t, dtype=np.float64)), out_dev, queue=self.queue).wait()
        if in_tree_order and return_device:
            return out_dev
        out_t = out_dev.get(self.queue)
        out_f = out_t if in_tree_order else out_t[self.sorted_target_ids]
        return cla.to_device(self.queue, np.ascontiguousarray(out_f)) if return_device else out_f


def make_pydmk_volume_solver(queue: cl.CommandQueue, tree: Any, trav: Any, kernel: Any, near_field_table: Any, **kwargs: Any) -> PyDMKVolumeSolver:
    """Factory constructing a configured :class:`PyDMKVolumeSolver`."""
    return PyDMKVolumeSolver(queue, tree, trav, kernel, near_field_table, **kwargs)


@dataclass(frozen=True)
class DMKComparisonResult:
    """Timing and accuracy summary comparing Volumential DMK with ``pdmk``."""

    volumential_time_s: float
    pydmk_time_s: float
    speedup: float
    rel_l2_error: float
    rel_linf_error: float
    volumential_pot: np.ndarray
    pydmk_pot: np.ndarray


def compare_with_pydmk(
    volumential_solver: Any, pydmk_solver: PyDMKParticleSolver | PyDMKVolumeSolver,
    density: np.ndarray | pyopencl.array.Array, *, weights: np.ndarray | pyopencl.array.Array | None = None,
    n_warmup: int = 1, n_runs: int = 3,
) -> DMKComparisonResult:
    """Benchmark and cross-check Volumential's DMK solver against ``pdmk``."""
    if n_runs < 1 or n_warmup < 0:
        raise ValueError(f"Expected n_runs >= 1 and n_warmup >= 0, got n_runs={n_runs}, n_warmup={n_warmup}")
    queue = getattr(volumential_solver, "queue", None)
    f_h = to_host(queue, density).astype(np.float64, copy=False)
    w_h = None if weights is None else to_host(queue, weights).astype(np.float64, copy=False)
    is_vol = isinstance(pydmk_solver, PyDMKVolumeSolver)
    if is_vol:
        w_use, src_t, chg_t, s_ids = (w_h if w_h is not None else pydmk_solver.q_weights_tree[pydmk_solver.sorted_target_ids]), None, None, None
    else:
        w_use = None
        tree = volumential_solver.tree
        src_t = np.asfortranarray(np.stack([to_host(queue, tree.sources[a]).astype(np.float64) for a in range(pydmk_solver.dim)], axis=0))
        u_ids, s_ids = getattr(volumential_solver, "user_source_ids_host", None), getattr(volumential_solver, "sorted_target_ids_host", None)
        chg_t = f_h[u_ids] if u_ids is not None else f_h

    def _run_vol() -> np.ndarray:
        res = volumential_solver.evaluate(f_h, q_weights=w_use) if is_vol else volumential_solver.evaluate(f_h)
        if queue is not None:
            queue.finish()
        return to_host(queue, res).astype(np.float64, copy=False)

    def _run_pdmk() -> np.ndarray:
        if is_vol:
            assert isinstance(pydmk_solver, PyDMKVolumeSolver)
            return np.asarray(pydmk_solver.evaluate(f_h, weights=w_h), dtype=np.float64)
        assert isinstance(pydmk_solver, PyDMKParticleSolver) and src_t is not None and chg_t is not None
        p_t = pydmk_solver.evaluate(src_t, chg_t)
        return p_t[s_ids] if s_ids is not None else p_t

    for _ in range(n_warmup):
        _run_vol()
        _run_pdmk()
    vt, pt, v_pot, p_pot = [], [], None, None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        v_pot = _run_vol()
        vt.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        p_pot = _run_pdmk()
        pt.append(time.perf_counter() - t1)
    assert v_pot is not None and p_pot is not None
    diff = v_pot - p_pot
    vm, pm = float(np.median(vt)), float(np.median(pt))
    return DMKComparisonResult(vm, pm, pm / vm if vm > 0.0 else float("inf"), float(np.linalg.norm(diff) / max(float(np.linalg.norm(p_pot)), 1e-30)), float(np.max(np.abs(diff)) / max(float(np.max(np.abs(p_pot))), 1e-30)), v_pot, p_pot)


__all__ = ["PYDMK_KERNEL_IDS", "DMKComparisonResult", "PersistentPDMKTree", "PyDMKParticleSolver", "PyDMKVolumeSolver", "compare_with_pydmk", "make_pydmk_volume_solver"]
