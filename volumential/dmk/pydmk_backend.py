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

from volumential._runtime.device import to_host
from volumential.dmk.kernels import (
    LaplaceDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
)
from volumential.kernels.registry import CANONICAL_KERNELS


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

PYDMK_KERNEL_IDS: dict[str, int] = {
    "yukawa": 0, "laplace": 1, "sqrt_laplace": 2,
    "stokeslet": 3, "stresslet": 4, "laplace_dipole": 5,
}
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
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support (optional dependency 'pyopencl' is not installed).") from exc
    return cla_mod


def _require_tables_opencl() -> tuple[Any, Any]:
    try:
        from volumential.tables import list1 as tables_list1, table as tables_table
    except ImportError as exc:
        raise ImportError("Install volumential[gpu] for OpenCL support (required by PyDMKVolumeSolver near-field table helpers).") from exc
    return tables_list1, tables_table


def _normalize_pydmk_kernel(kernel: Any, dim: int | None, lam: float | None) -> tuple[str, int, float | None]:
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, str):
        name = _ALIASES.get(kernel.strip().lower().replace("-", "_"), "")
        if not name:
            raise ValueError(f"Unsupported pydmk kernel {kernel!r}; expected one of {sorted(PYDMK_KERNEL_IDS)}.")
        if dim is None and name not in _3D_ONLY:
            raise ValueError("dim must be provided when kernel is given as a string")
        k_dim, lam_in = (3 if dim is None else int(dim)), lam
    else:
        name = next((kn for ct, kn in (((LaplaceDMKKernel, LaplaceKernel), "laplace"), ((YukawaDMKKernel, YukawaKernel), "yukawa"), ((StokesDMKKernel,), "stokeslet")) if isinstance(kernel, ct)), "")
        if not name:
            raise ValueError(f"Unsupported pydmk kernel {kernel!r}; expected one of {sorted(PYDMK_KERNEL_IDS)}.")
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_in = float(kernel.lam) if (isinstance(kernel, YukawaDMKKernel) and lam is None) else lam
    if k_dim not in (2, 3):
        raise ValueError(f"pydmk supports dim in (2, 3), got {k_dim}")
    if name in _3D_ONLY and k_dim != 3:
        raise ValueError(f"pydmk kernel {name!r} is only supported in 3D (got dim={k_dim})")
    if name == "yukawa":
        if lam_in is None or not math.isfinite(float(lam_in)) or float(lam_in) <= 0.0:
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return name, k_dim, float(lam_in)
    return name, k_dim, None


def _eval_pydmk_green(kernel_name: str, dim: int, dx: np.ndarray, *, lam: float | None = None) -> np.ndarray:
    """Evaluate Volumential's physical scalar Green's function on ``dx (dim, M)``."""
    if kernel_name in ("laplace", "yukawa"):
        return np.asarray(CANONICAL_KERNELS[kernel_name].fundamental_solution_numpy(dx.T, dim=dim, param=lam), dtype=np.float64)
    if kernel_name == "sqrt_laplace":
        r = np.sqrt(np.sum(dx * dx, axis=0))
        return (0.5 / math.pi) / r if dim == 2 else (0.5 / (math.pi * math.pi)) / (r * r)
    raise ValueError(f"Unsupported scalar pydmk kernel {kernel_name!r}")


def _load_pydmk_routine(fn_name: str = "pdmk") -> Callable[..., Any]:
    for mod_name in ("pydmk", "dmk"):
        try:
            fn = getattr(__import__(mod_name), fn_name, None)
        except ImportError:
            continue
        if fn is not None:
            return fn
    raise ImportError(
        f"PyDMK backend requires 'dmk' or 'pydmk' (https://github.com/flatironinstitute/dmk) exposing {fn_name!r}, or pass `backend`."
    )


def _extract_tree_api(obj: Any) -> dict[str, Callable[..., Any]] | None:
    if obj is None:
        return None
    raw = {n: (obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)) for n in _TREE_API_NAMES}
    if not all(callable(v) for v in raw.values()):
        return None
    return {k: v for k, v in raw.items() if callable(v)}


def _is_official_dmk_pdmk(fn: Callable[..., Any]) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        mod = sys.modules.get(getattr(fn, "__module__", ""))
        return mod is not None and any(hasattr(mod, a) for a in ("PdmkParams", "PDMKParams", "pdmk_params"))
    return len(params) >= 10 and [p.name for p in params[:2]] == ["comm", "params"]


def _out_dim_for(kname: str, dim: int, ifgrad: bool) -> int:
    return dim if kname in _VELOCITY else ((1 + dim) if ifgrad else 1)


def _unpack_official_output(raw: np.ndarray, kname: str, dim: int, n_src: int, ifgrad: bool) -> tuple[np.ndarray, np.ndarray | None]:
    if kname in _VELOCITY:
        if raw.shape == (dim, n_src):
            return np.ascontiguousarray(raw, np.float64), None
        if raw.size != dim * n_src:
            raise ValueError(f"pydmk returned size {raw.size}, expected {dim * n_src}")
        return np.ascontiguousarray(raw.reshape(n_src, dim).T, np.float64), None
    if ifgrad:
        if raw.size != (1 + dim) * n_src:
            raise ValueError(f"pydmk returned size {raw.size}, expected {(1 + dim) * n_src}")
        pk = raw.reshape(n_src, 1 + dim)
        return np.ascontiguousarray(pk[:, 0], np.float64), np.ascontiguousarray(pk[:, 1:].T, np.float64)
    if raw.shape != (n_src,):
        raise ValueError(f"pydmk returned shape {raw.shape}, expected {(n_src,)}")
    return raw, None


def _build_official_dmk_params(
    fn: Callable[..., Any], *, dim: int, ikernel: int, eps: float, lam: float | None,
    iperiod: int, eval_path: str = "cpu", gpu_device_id: int = 0, ifgrad: bool = False,
) -> Any:
    ep = eval_path.strip().lower()
    if ep not in ("cpu", "gpu"):
        raise ValueError(f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}")
    if ikernel in (3, 4) and ifgrad:
        raise ValueError("ifgrad=True is not supported for velocity kernels")
    ep_i, es_i = int(ep == "gpu"), (3 if ikernel in (3, 4) else (2 if ifgrad else 1))
    mod = sys.modules.get(getattr(fn, "__module__", "")) or sys.modules.get("dmk")
    kv, esv, etv, epv = ikernel, es_i, 0, ep_i
    if mod is not None:
        if ikernel in _KERNEL_ENUMS:
            em, lc = _KERNEL_ENUMS[ikernel]
            ke = getattr(mod, "Kernel", None)
            kv = getattr(ke, em) if (ke is not None and hasattr(ke, em)) else getattr(mod, lc, ikernel)
        if (ee := getattr(mod, "EvalType", None)) is not None:
            esv, etv = getattr(ee, _EVAL_ENUMS[es_i], es_i), getattr(ee, "NO_RESULT", 0)
        if (pe := getattr(mod, "EvalPath", None)) is not None:
            epv = getattr(pe, "GPU" if ep_i else "CPU", ep_i)
    init_def = getattr(mod, "pdmk_init_default_params", None) if mod is not None else None
    p_cls = (getattr(mod, "PdmkParams", None) or getattr(mod, "PDMKParams", None) or getattr(mod, "pdmk_params", None)) if mod is not None else None
    params: Any = None
    if callable(init_def):
        params = init_def()
    elif p_cls is not None:
        try:
            params = p_cls()
        except TypeError:
            params = p_cls(n_dim=dim, eps=eps, kernel=kv, pgh_src=esv, pgh_trg=etv)
    fields = {
        "n_dim": dim, "ndim": dim, "eps": eps, "kernel": kv, "ikernel": ikernel,
        "pgh_src": esv, "pgh_trg": etv, "eval_src": esv, "eval_trg": etv,
        "ifpgh": es_i, "iperiod": iperiod, "use_periodic": int(bool(iperiod)),
        "eval_path": epv, "gpu_device_id": int(gpu_device_id),
    }
    if params is None:
        return SimpleNamespace(**fields, fparam=lam, beta=lam, n_per_leaf=80)
    for a, v in fields.items():
        if hasattr(params, a):
            setattr(params, a, v)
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
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, np.float64), 1.0
    x0, x1 = np.min(sources, axis=1), np.max(sources, axis=1)
    if bool(np.all(x0 >= 0.0)) and bool(np.all(x1 < 1.0)):
        return sources, np.zeros(dim, np.float64), 1.0
    ext = x1 - x0
    ell = max(float(np.max(ext)), 1e-12) * (1.0 + 1e-4)
    pad = 0.5 * (ell - ext)
    return np.asfortranarray(((sources - x0[:, None]) + pad[:, None]) / ell, np.float64), x0 - pad, ell


def _postscale_pydmk_output(
    *, kernel_name: str, dim: int, backend_scale: float, scale_l: float,
    charges: np.ndarray, pot_raw: np.ndarray, grad_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    s, ell = float(backend_scale), float(scale_l)
    if ell == 1.0:
        return s * pot_raw, (None if grad_raw is None else s * grad_raw)
    if (exps := _SCALE_EXPS.get((kernel_name, dim))) is None:
        raise ValueError(f"Unsupported pydmk kernel {kernel_name!r}")
    pe, ge = exps
    po = (s / (ell**pe)) * pot_raw if pe else s * pot_raw
    if kernel_name == "laplace" and dim == 2:
        po = po - (math.log(ell) / (2.0 * math.pi)) * (float(np.sum(charges)) - charges)
    return po, (None if (grad_raw is None or ge is None) else (s / (ell**ge)) * grad_raw)


def _validate_pydmk_table_provenance(tables: list[Any], kname: str, *, lam: float | None = None) -> None:
    exp_fam = {"laplace": "Laplace", "yukawa": "Yukawa"}.get(kname)
    for idx, tbl in enumerate(tables):
        if np.dtype(getattr(tbl, "dtype", np.float64)).kind == "c":
            raise ValueError(f"near_field_table[{idx}] complex dtype for real {kname!r}")
        tf, tp = _require_tables_opencl()[1]._extract_table_kernel_provenance(tbl)
        if exp_fam is not None:
            if tf != exp_fam:
                raise ValueError(
                    f"near_field_table[{idx}] kernel family {tf!r} != {exp_fam!r}"
                )
            if kname == "yukawa":
                assert lam is not None
                if "lam" not in tp or abs(float(np.real(tp["lam"])) - float(lam)) > 1e-12 * max(1.0, abs(float(lam))):
                    raise ValueError(
                        f"near_field_table[{idx}] Yukawa parameter lam={lam} mismatch"
                    )
        elif tf in ("Laplace", "Yukawa", "Helmholtz", "Biharmonic"):
            raise ValueError(f"near_field_table[{idx}] provenance {tf!r} != {kname!r}")


def _extract_pydmk_pot(res: Any) -> np.ndarray:
    return np.asarray(res.pot if hasattr(res, "pot") else (res["pot"] if isinstance(res, dict) and "pot" in res else res), np.float64)


def _extract_pydmk_pot_and_grad(res: Any, dim: int, n_src: int) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(res, "pot") and hasattr(res, "grad"):
        pot, grad = np.asarray(res.pot, np.float64), np.asarray(res.grad, np.float64)
    elif isinstance(res, dict) and "pot" in res and "grad" in res:
        pot, grad = np.asarray(res["pot"], np.float64), np.asarray(res["grad"], np.float64)
    elif isinstance(res, tuple) and len(res) == 2:
        pot, grad = np.asarray(res[0], np.float64), np.asarray(res[1], np.float64)
    else:
        raise ValueError("pydmk backend with ifgrad=True must return both 'pot' and 'grad'")
    if pot.shape != (n_src,):
        raise ValueError(f"pydmk pot shape {pot.shape} != {(n_src,)}")
    if grad.shape == (dim, n_src):
        return pot, np.ascontiguousarray(grad, np.float64)
    if grad.shape == (n_src, dim):
        return pot, np.ascontiguousarray(grad.T, np.float64)
    raise ValueError(f"pydmk grad shape {grad.shape} != {(dim, n_src)}")


def _prepare_charges_and_normals(kname: str, dim: int, n_src: int, charges: np.ndarray, normals: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    chg = np.asarray(charges, np.float64)
    if kname in _SCALAR:
        if chg.shape != (n_src,) or normals is not None:
            raise ValueError(f"invalid charges {chg.shape}/normals for {kname!r}")
        cc = np.ascontiguousarray(chg, np.float64)
        return cc, cc, None
    if chg.shape != (dim, n_src):
        raise ValueError(f"charges for {kname!r} must have shape {(dim, n_src)}, got {chg.shape}")
    cc = np.ascontiguousarray(chg.T, np.float64).ravel()
    if kname == "stresslet":
        if normals is None or np.asarray(normals, np.float64).shape != (dim, n_src):
            raise ValueError("normals of shape (3, N) is required for 'stresslet'")
        return chg, cc, np.ascontiguousarray(np.asarray(normals, np.float64).T, np.float64).ravel()
    if normals is not None:
        raise ValueError(f"normals is only supported for 'stresslet', not {kname!r}")
    return chg, cc, None


def _safe_destroy_tree(destroy_fn: Callable[[Any], Any], box: list[Any]) -> None:
    if (h := box[0]) is not None:
        box[0] = None
        destroy_fn(h)


class PersistentPDMKTree:
    """Managed persistent Flatiron ``dmk`` tree handle for repeated evaluations."""

    def __init__(
        self, *, tree_api: dict[str, Callable[..., Any]], handle: Any, kernel_name: str,
        dim: int, n_src: int, origin: np.ndarray, scale_l: float, backend_scale: float, ifgrad: bool,
    ) -> None:
        self._tree_api, self._handle_box, self._lock = tree_api, [handle], threading.RLock()
        self.kernel_name, self.dim, self.n_src = kernel_name, int(dim), int(n_src)
        self.origin = np.ascontiguousarray(origin, np.float64)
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
        return self

    def __exit__(self, *_a: Any) -> None:
        self.close()

    def _eval_scaled(self, charges: np.ndarray, normals: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        cl, cc, nc = _prepare_charges_and_normals(self.kernel_name, self.dim, self.n_src, charges, normals)
        ps = np.zeros(_out_dim_for(self.kernel_name, self.dim, self.ifgrad) * self.n_src, np.float64)
        with self._lock:
            if (h := self._handle_box[0]) is None:
                raise RuntimeError("PersistentPDMKTree has already been closed")
            for kn, args in (("pdmk_tree_update_charges", (h, cc, nc)), ("pdmk_tree_eval", (h, ps, None))):
                rc = self._tree_api[kn](*args)
                if isinstance(rc, (int, np.integer)) and int(rc) != 0:
                    raise RuntimeError(f"{kn} failed with nonzero status {rc}")
        pr, gr = _unpack_official_output(ps, self.kernel_name, self.dim, self.n_src, self.ifgrad)
        return _postscale_pydmk_output(kernel_name=self.kernel_name, dim=self.dim, backend_scale=self.backend_scale, scale_l=self.scale_l, charges=cl, pot_raw=pr, grad_raw=gr)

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
        kn, kd, lv = _normalize_pydmk_kernel(kernel, dim, lam)
        ep = str(eval_path).strip().lower()
        if float(eps) <= 0.0 or ep not in ("cpu", "gpu") or int(gpu_device_id) < 0:
            raise ValueError(f"invalid eps={eps!r}/eval_path={eval_path!r}/gpu_device_id={gpu_device_id!r}")
        if ep == "gpu":
            if kd != 3:
                raise ValueError("eval_path='gpu' is only supported in 3D")
            if int(iperiod) != 0:
                raise ValueError("eval_path='gpu' is only supported for non-periodic (iperiod=0) problems")
            if kn not in _SCALAR:
                raise ValueError(f"eval_path='gpu' only supports scalar kernels, got {kn!r}")
        if (kn in _VELOCITY and ifgrad) or (int(iperiod) != 0 and kn not in _SCALAR):
            raise ValueError(f"unsupported pydmk combination: kernel={kn!r}, dim={kd}, iperiod={iperiod}, ifgrad={ifgrad}")
        self.kernel_name, self.dim, self.ikernel = kn, kd, PYDMK_KERNEL_IDS[kn]
        self.lam, self.eps, self.iperiod = lv, float(eps), int(iperiod)
        self.eval_path, self.gpu_device_id, self.ifgrad, self.reuse_tree = ep, int(gpu_device_id), bool(ifgrad), bool(reuse_tree)
        self._pdmk = backend if backend is not None else _load_pydmk_routine("pdmk")
        self._bdmk, self._is_official = bdmk_backend, _is_official_dmk_pdmk(self._pdmk)
        if rescale_to_unit_box == "auto":
            self.rescale_to_unit_box = self._is_official
        elif isinstance(rescale_to_unit_box, bool):
            self.rescale_to_unit_box = rescale_to_unit_box
        else:
            raise ValueError(f"invalid rescale_to_unit_box={rescale_to_unit_box!r}")
        if tree_api is not None:
            if (resolved := _extract_tree_api(tree_api)) is None:
                raise ValueError(f"tree_api must expose {', '.join(_TREE_API_NAMES)}")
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
            raise ValueError(f"invalid backend_scale={backend_scale!r}")

    @property
    def has_tree_api(self) -> bool:
        """Return ``True`` when the persistent ``pdmk_tree_*`` API is available."""
        return self._tree_api is not None

    def _call_legacy_pdmk(self, src_f: np.ndarray, charges: np.ndarray, normals: np.ndarray | None, lam_use: float | None, ifgrad: bool) -> tuple[np.ndarray, np.ndarray | None]:
        n_src = int(src_f.shape[1])
        cl = np.ascontiguousarray(charges, np.float64) if self.kernel_name in _SCALAR else np.asfortranarray(charges, np.float64)
        kw: dict[str, Any] = {"sources": src_f, "charges": cl, "ikernel": self.ikernel, "eps": self.eps, "iperiod": self.iperiod, "ifpgh": 2 if ifgrad else 1}
        if lam_use is not None:
            kw["beta"] = lam_use
        if normals is not None:
            kw["normals"] = np.asfortranarray(normals, np.float64)
        try:
            res = self._pdmk(**kw)
        except TypeError:
            acc = {"iperiod": False, "ifpgh": ifgrad, "normals": normals is not None}
            try:
                sig = inspect.signature(self._pdmk)
                hvk = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                acc = {k: (k in sig.parameters or hvk) for k in acc}
            except (TypeError, ValueError):
                pass
            for req_k, active in (("iperiod", bool(self.iperiod)), ("ifpgh", ifgrad), ("normals", normals is not None)):
                if active and not acc[req_k]:
                    raise ValueError(f"pydmk backend {self._pdmk!r} does not accept {req_k!r}") from None
            pkw: dict[str, Any] = {"ikernel": self.ikernel, "eps": self.eps, **({"iperiod": self.iperiod} if acc["iperiod"] else {}), **({"beta": lam_use} if lam_use is not None else {}), **({"ifpgh": 2 if ifgrad else 1} if acc["ifpgh"] else {}), **({"normals": np.asfortranarray(normals, np.float64)} if normals is not None else {})}
            try:
                res = self._pdmk(src_f, cl, **pkw)
            except TypeError:
                if ifgrad or normals is not None or "ifpgh" not in pkw:
                    raise
                pkw.pop("ifpgh")
                res = self._pdmk(src_f, cl, **pkw)
        if ifgrad:
            return _extract_pydmk_pot_and_grad(res, self.dim, n_src)
        pot = _extract_pydmk_pot(res)
        exp = (self.dim, n_src) if self.kernel_name in _VELOCITY else (n_src,)
        if pot.shape != exp:
            raise ValueError(f"pydmk returned shape {pot.shape}, expected {exp}")
        return pot, None

    def _call_pdmk_raw(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None = None, lam: float | None = None, ifgrad: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        src_f = np.asfortranarray(sources, np.float64)
        n_src = int(src_f.shape[1])
        _, cc, nc = _prepare_charges_and_normals(self.kernel_name, self.dim, n_src, charges, normals)
        lu = self.lam if lam is None else lam
        if not self._is_official:
            return self._call_legacy_pdmk(src_f, charges, normals, lu, ifgrad)
        params = _build_official_dmk_params(self._pdmk, dim=self.dim, ikernel=self.ikernel, eps=self.eps, lam=lu, iperiod=self.iperiod, eval_path=self.eval_path, gpu_device_id=self.gpu_device_id, ifgrad=ifgrad)
        ps, emp = np.zeros(_out_dim_for(self.kernel_name, self.dim, ifgrad) * n_src, np.float64), np.empty(0, np.float64)
        res = self._pdmk(None, params, n_src, np.ascontiguousarray(sources.T, np.float64).ravel(), cc, nc, 0, emp, ps, emp)
        if isinstance(res, (int, np.integer)) and int(res) != 0:
            raise RuntimeError(f"dmk.pdmk failed with nonzero status {res}")
        return _unpack_official_output(ps if (res is None or isinstance(res, (int, np.integer))) else _extract_pydmk_pot(res), self.kernel_name, self.dim, n_src, ifgrad)

    def _calibrate_backend_scale(self) -> float:
        rp = min(0.25, 0.5 / max(self.lam, 1.0)) if (self.kernel_name == "yukawa" and self.lam is not None) else 0.25
        pts = np.full((self.dim, 2), 0.25, dtype=np.float64, order="F")
        pts[0, 1] = 0.25 + rp
        dx = np.zeros((self.dim, 1), np.float64)
        dx[0, 0] = rp
        if self.kernel_name in _SCALAR:
            out, _ = self._call_pdmk_raw(pts, np.array([1.0, 0.0]), lam=self.lam, ifgrad=self.ifgrad)
            m, ref = float(out[1]), float(_eval_pydmk_green(self.kernel_name, self.dim, dx, lam=self.lam)[0])
        else:
            chg = np.zeros((3, 2), np.float64)
            chg[0, 0] = 1.0
            out, _ = self._call_pdmk_raw(pts, chg, normals=(chg.copy() if self.kernel_name == "stresslet" else None), ifgrad=(self.ifgrad if self.kernel_name == "laplace_dipole" else False))
            m = float(out[0, 1] if self.kernel_name in _VELOCITY else out[1])
            ref = {"stokeslet": 1.0 / (4.0 * math.pi * rp), "stresslet": -3.0 / (4.0 * math.pi * rp * rp), "laplace_dipole": 1.0 / (4.0 * math.pi * rp * rp)}[self.kernel_name]
        if not math.isfinite(m) or abs(m) == 0.0:
            raise RuntimeError(f"pydmk probe returned invalid value {m!r}")
        return ref / m

    def _prepare_sources(self, sources: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float | None]:
        src = np.asarray(sources, np.float64)
        if src.ndim != 2 or src.shape[0] != self.dim:
            raise ValueError(f"sources shape {src.shape} != ({self.dim}, N)")
        if self.rescale_to_unit_box:
            if self.iperiod:
                w = np.mod(src, 1.0) if src.shape[1] else src
                su, org, ell = (np.asfortranarray(np.where(w >= 1.0, 0.0, w), np.float64), np.zeros(self.dim), 1.0)
            else:
                su, org, ell = _rescale_to_unit_box(src)
        else:
            su, org, ell = np.asfortranarray(src, np.float64), np.zeros(self.dim), 1.0
        return su, org, ell, (self.lam * ell if (self.kernel_name == "yukawa" and self.lam is not None) else self.lam)

    def create_tree(self, sources: np.ndarray, *, ifgrad: bool | None = None) -> PersistentPDMKTree:
        """Create a persistent Flatiron ``dmk`` tree for fixed *sources*."""
        if self._tree_api is None:
            raise RuntimeError("Persistent tree reuse requires pdmk_tree_* API")
        ug = self.ifgrad if ifgrad is None else bool(ifgrad)
        if ug and self.kernel_name in _VELOCITY:
            raise ValueError(f"ifgrad=True unsupported for {self.kernel_name!r}")
        su, org, ell, le = self._prepare_sources(sources)
        ns = int(su.shape[1])
        if not self.rescale_to_unit_box and not self._tree_api_injected and ns > 0 and (bool(np.any(su < 0.0)) or bool(np.any(su >= 1.0))):
            raise ValueError("pdmk_tree_create requires coordinates in [0, 1)^dim; pass rescale_to_unit_box=True.")
        params = _build_official_dmk_params(self._pdmk, dim=self.dim, ikernel=self.ikernel, eps=self.eps, lam=le, iperiod=self.iperiod, eval_path=self.eval_path, gpu_device_id=self.gpu_device_id, ifgrad=ug)
        h = self._tree_api["pdmk_tree_create"](None, params, ns, np.ascontiguousarray(su.T, np.float64).ravel(), np.zeros(ns if self.kernel_name in _SCALAR else self.dim * ns), np.zeros(self.dim * ns) if self.kernel_name == "stresslet" else None, 0, None)
        return PersistentPDMKTree(tree_api=self._tree_api, handle=h, kernel_name=self.kernel_name, dim=self.dim, n_src=ns, origin=org, scale_l=ell, backend_scale=self.backend_scale, ifgrad=ug)

    def _eval_scaled(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None, ifgrad: bool) -> tuple[np.ndarray, np.ndarray | None]:
        su, _, ell, le = self._prepare_sources(sources)
        cl, _, _ = _prepare_charges_and_normals(self.kernel_name, self.dim, int(su.shape[1]), charges, normals)
        pr, gr = self._call_pdmk_raw(su, charges, normals=normals, lam=le, ifgrad=ifgrad)
        return _postscale_pydmk_output(kernel_name=self.kernel_name, dim=self.dim, backend_scale=self.backend_scale, scale_l=ell, charges=cl, pot_raw=pr, grad_raw=gr)

    def evaluate(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None = None) -> np.ndarray:
        """Evaluate punctured particle potential/velocity at *sources* ``(dim, N)``."""
        return self._eval_scaled(sources, charges, normals=normals, ifgrad=self.ifgrad)[0]

    def evaluate_with_grad(self, sources: np.ndarray, charges: np.ndarray, *, normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(pot, grad)`` at *sources* ``(dim, N)`` with ``grad (dim, N)``."""
        if self.kernel_name in _VELOCITY:
            raise ValueError(f"evaluate_with_grad unsupported for {self.kernel_name!r}")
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
        kn, kd, lv = _normalize_pydmk_kernel(kernel, int(tree.dimensions) if dim is None else int(dim), lam)
        if kn not in _SCALAR or kd != int(tree.dimensions) or not getattr(tree, "sources_are_targets", False):
            raise ValueError(f"PyDMKVolumeSolver requires coincident scalar kernel matching dim={tree.dimensions}, got {kn!r}")
        self.queue, self.tree, self.trav = queue, tree, trav
        self.dim, self.kernel_name, self.lam, self.eps = kd, kn, lv, float(eps)
        self.eval_path, self.gpu_device_id, self.ifgrad, self.reuse_tree = str(eval_path).strip().lower(), int(gpu_device_id), bool(ifgrad), bool(reuse_tree)
        self.n_pts, self.eval_dtype = int(tree.nsources), np.dtype(np.float64)
        self.particle_solver = PyDMKParticleSolver(kn, dim=kd, eps=eps, lam=lv, eval_path=eval_path, gpu_device_id=gpu_device_id, ifgrad=ifgrad, reuse_tree=reuse_tree, rescale_to_unit_box=rescale_to_unit_box, backend=backend, tree_api=tree_api, backend_scale=backend_scale)
        self.backend_scale = self.particle_solver.backend_scale
        self.sources_tree = np.asfortranarray(np.stack([to_host(queue, tree.sources[a]).astype(np.float64) for a in range(kd)], 0))
        ur, sr = getattr(tree, "user_source_ids", None), getattr(tree, "sorted_target_ids", None)
        self.user_source_ids = to_host(queue, ur).astype(np.int64) if ur is not None else np.arange(self.n_pts, dtype=np.int64)
        if sr is not None:
            self.sorted_target_ids = to_host(queue, sr).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv
        tl1, tt = _require_tables_opencl()
        tbls = tt._normalize_table_list(near_field_table)
        _validate_pydmk_table_provenance(tbls, kn, lam=lv)
        srule, spow, lc = {("laplace", 2): ("log_const", 2.0, -0.5 / math.pi), ("laplace", 3): ("homogeneous", 2.0, 0.0), ("sqrt_laplace", 2): ("homogeneous", 1.0, 0.0), ("sqrt_laplace", 3): ("homogeneous", 1.0, 0.0)}.get((kn, kd), ("none", 0.0, 0.0))
        self._list1_corr = tl1.FusedPointQuadList1Correction(queue, tree, trav, tbls, lambda dx: _eval_pydmk_green(kn, kd, dx, lam=lv), eval_dtype=self.eval_dtype, scale_rule=srule, scaling_power=spow, log_coeff=lc, quad_order=quad_order, potential_kind=potential_kind, transform=transform, case_encoding_bias=case_encoding_bias)
        self.quad_order, self.q_weights_tree = self._list1_corr.quad_order, self._list1_corr.q_weights_tree
        self._persistent_tree = self.particle_solver.create_tree(self.sources_tree, ifgrad=self.ifgrad) if (self.reuse_tree and self.particle_solver.has_tree_api) else None

    def close(self) -> None:
        """Release any persistent Flatiron ``dmk`` tree handle (idempotent)."""
        if self._persistent_tree is not None:
            self._persistent_tree.close()
            self._persistent_tree = None

    def __enter__(self) -> PyDMKVolumeSolver:
        return self

    def __exit__(self, *_a: Any) -> None:
        self.close()

    def evaluate(self, density: np.ndarray | pyopencl.array.Array, weights: np.ndarray | pyopencl.array.Array | None = None, *, in_tree_order: bool = False, return_device: bool = False) -> np.ndarray | pyopencl.array.Array:
        """Evaluate the volume potential for *density* on the boxtree nodes."""
        fh = to_host(self.queue, density).astype(np.float64, copy=False)
        if fh.shape != (self.n_pts,):
            raise ValueError(f"density shape {fh.shape} != {(self.n_pts,)}")
        ft = fh if in_tree_order else fh[self.user_source_ids]
        if weights is None:
            wt = self.q_weights_tree
        else:
            wh = to_host(self.queue, weights).astype(np.float64, copy=False)
            if wh.shape != (self.n_pts,):
                raise ValueError(f"weights shape {wh.shape} != {(self.n_pts,)}")
            wt = wh if in_tree_order else wh[self.user_source_ids]
            if not np.allclose(wt, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError(
                    "Explicit weights must match canonical leaf Gauss-Legendre weights."
                )
        wchg = ft * wt
        upt = self._persistent_tree.evaluate(wchg) if (self._persistent_tree is not None and not self._persistent_tree.is_closed) else self.particle_solver.evaluate(self.sources_tree, wchg)
        cla = _require_pyopencl_array()
        od = cla.to_device(self.queue, np.ascontiguousarray(upt, np.float64))
        self._list1_corr.accumulate(cla.to_device(self.queue, np.ascontiguousarray(ft, np.float64)), od, queue=self.queue).wait()
        if in_tree_order and return_device:
            return od
        ot = od.get(self.queue)
        of = ot if in_tree_order else ot[self.sorted_target_ids]
        return cla.to_device(self.queue, np.ascontiguousarray(of)) if return_device else of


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
        raise ValueError(f"Expected n_runs >= 1 and n_warmup >= 0, got {n_runs}, {n_warmup}")
    q = getattr(volumential_solver, "queue", None)
    fh = to_host(q, density).astype(np.float64, copy=False)
    wh = None if weights is None else to_host(q, weights).astype(np.float64, copy=False)
    is_v = isinstance(pydmk_solver, PyDMKVolumeSolver)
    if is_v:
        wuse, st, ct, sids = (wh if wh is not None else pydmk_solver.q_weights_tree[pydmk_solver.sorted_target_ids]), None, None, None
    else:
        wuse = None
        tr = volumential_solver.tree
        st = np.asfortranarray(np.stack([to_host(q, tr.sources[a]).astype(np.float64) for a in range(pydmk_solver.dim)], 0))
        uids, sids = getattr(volumential_solver, "user_source_ids_host", None), getattr(volumential_solver, "sorted_target_ids_host", None)
        ct = fh[uids] if uids is not None else fh

    def _rv() -> np.ndarray:
        r = volumential_solver.evaluate(fh, q_weights=wuse) if is_v else volumential_solver.evaluate(fh)
        if q is not None:
            q.finish()
        return to_host(q, r).astype(np.float64, copy=False)

    def _rp() -> np.ndarray:
        if is_v:
            assert isinstance(pydmk_solver, PyDMKVolumeSolver)
            return np.asarray(pydmk_solver.evaluate(fh, weights=wh), np.float64)
        assert isinstance(pydmk_solver, PyDMKParticleSolver) and st is not None and ct is not None
        pt = pydmk_solver.evaluate(st, ct)
        return pt[sids] if sids is not None else pt

    for _ in range(n_warmup):
        _rv()
        _rp()
    vt, pt_l, vp, pp = [], [], None, None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        vp = _rv()
        vt.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        pp = _rp()
        pt_l.append(time.perf_counter() - t1)
    assert vp is not None and pp is not None
    df, vm, pm = vp - pp, float(np.median(vt)), float(np.median(pt_l))
    return DMKComparisonResult(vm, pm, pm / vm if vm > 0.0 else float("inf"), float(np.linalg.norm(df) / max(float(np.linalg.norm(pp)), 1e-30)), float(np.max(np.abs(df)) / max(float(np.max(np.abs(pp))), 1e-30)), vp, pp)


__all__ = ["PYDMK_KERNEL_IDS", "DMKComparisonResult", "PersistentPDMKTree", "PyDMKParticleSolver", "PyDMKVolumeSolver", "compare_with_pydmk", "make_pydmk_volume_solver"]
