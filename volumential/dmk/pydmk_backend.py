# SPDX-License-Identifier: MIT
"""Optional Flatiron ``dmk`` (``pdmk``) backend and benchmark reference.

Wraps Flatiron Institute's Dual-Space Multilevel Kernel-Splitting library
(``flatironinstitute/dmk`` v1.0.0 ``pdmk`` / ``pdmk_tree_*``, or legacy
``pydmk``, or an injectable compatible callable) in three complementary modes:

1. **Point-particle DMK** (:class:`PyDMKParticleSolver` and
   :class:`PersistentPDMKTree`): evaluates punctured free-space particle sums
   for 2D/3D Laplace (``ikernel=1``), Yukawa (``ikernel=0``), square-root
   Laplace (``ikernel=2``), and 3D Stokeslet (``ikernel=3``), Stresslet
   (``ikernel=4``), and Laplace dipole (``ikernel=5``), with exact unit-box
   ``[0, 1)^d`` coordinate/kernel rescaling, optional CPU/GPU execution path
   selection, optional potential + gradient evaluation, and persistent tree
   reuse across repeated solves.
2. **Volume-potential List-1-corrected bridge** (:class:`PyDMKVolumeSolver` and
   :func:`make_pydmk_volume_solver`): evaluates ``pdmk`` (reusing a persistent
   Flatiron tree when available) on the :math:`q^d` Gauss--Legendre quadrature
   nodes and applies Volumential's fused ``(M_vol - M_pt_quad)`` canonical-orbit
   List 1 correction
   (:class:`~volumential.tables.list1.FusedPointQuadList1Correction`).
3. **Comparison & benchmark helper** (:func:`compare_with_pydmk`): measures
   median wall time and relative :math:`L_2` / :math:`L_\\infty` agreement
   between Volumential's DMK solver and ``pdmk``.
"""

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


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL device transfers."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def _require_tables_opencl() -> tuple[Any, Any]:
    """Lazily import ``volumential.tables`` OpenCL helpers with an actionable error."""
    try:
        from volumential.tables import list1 as tables_list1, table as tables_table
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(required by PyDMKVolumeSolver near-field table helpers)."
        ) from exc
    return tables_list1, tables_table


#: Standard Flatiron ``dmk`` 1.0.0 ``ikernel`` integer identifiers.
PYDMK_KERNEL_IDS: dict[str, int] = {
    "yukawa": 0,
    "laplace": 1,
    "sqrt_laplace": 2,
    "stokeslet": 3,
    "stresslet": 4,
    "laplace_dipole": 5,
}

_3D_ONLY_KERNELS = frozenset({"stokeslet", "stresslet", "laplace_dipole"})
_SCALAR_KERNELS = frozenset({"yukawa", "laplace", "sqrt_laplace"})
_VELOCITY_KERNELS = frozenset({"stokeslet", "stresslet"})

_TREE_API_NAMES = (
    "pdmk_tree_create",
    "pdmk_tree_update_charges",
    "pdmk_tree_eval",
    "pdmk_tree_destroy",
)

_KERNEL_ALIASES: dict[str, str] = {
    "yukawa": "yukawa",
    "laplace": "laplace",
    "sqrtlaplace": "sqrt_laplace",
    "sqrt_laplace": "sqrt_laplace",
    "stokes": "stokeslet",
    "stokeslet": "stokeslet",
    "stresslet": "stresslet",
    "laplacedipole": "laplace_dipole",
    "laplace_dipole": "laplace_dipole",
}

# Homogeneity exponents (pot_exp, grad_exp) under unit-box rescaling x -> x / L:
# physical_pot = (s / L**pot_exp) * raw_pot, physical_grad = (s / L**grad_exp) * raw_grad.
_SCALE_EXPONENTS: dict[tuple[str, int], tuple[int, int | None]] = {
    ("laplace", 2): (0, 1),
    ("laplace", 3): (1, 2),
    ("yukawa", 2): (0, 1),
    ("yukawa", 3): (1, 2),
    ("sqrt_laplace", 2): (1, 2),
    ("sqrt_laplace", 3): (2, 3),
    ("stokeslet", 3): (1, None),
    ("stresslet", 3): (2, None),
    ("laplace_dipole", 3): (2, 3),
}

_KERNEL_ENUM_NAMES: dict[int, tuple[str, str]] = {
    0: ("YUKAWA", "DMK_YUKAWA"),
    1: ("LAPLACE", "DMK_LAPLACE"),
    2: ("SQRT_LAPLACE", "DMK_SQRT_LAPLACE"),
    3: ("STOKESLET", "DMK_STOKESLET"),
    4: ("STRESSLET", "DMK_STRESSLET"),
    5: ("LAPLACE_DIPOLE", "DMK_LAPLACE_DIPOLE"),
}

_EVAL_ENUM_NAMES: dict[int, str] = {
    0: "NO_RESULT",
    1: "POTENTIAL",
    2: "POTENTIAL_GRAD",
    3: "VELOCITY",
}


def _normalize_pydmk_kernel(
    kernel: Any, dim: int | None, lam: float | None
) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, str):
        raw = kernel.strip().lower().replace("-", "_")
        if raw not in _KERNEL_ALIASES:
            raise ValueError(
                f"Unsupported pydmk kernel {kernel!r}; expected one of "
                f"{sorted(PYDMK_KERNEL_IDS)}."
            )
        name = _KERNEL_ALIASES[raw]
        if dim is None:
            if name in _3D_ONLY_KERNELS:
                k_dim = 3
            else:
                raise ValueError("dim must be provided when kernel is given as a string")
        else:
            k_dim = int(dim)
        lam_in = lam
    else:
        type_map = (
            ((LaplaceDMKKernel, LaplaceKernel), "laplace"),
            ((YukawaDMKKernel, YukawaKernel), "yukawa"),
            ((StokesDMKKernel,), "stokeslet"),
        )
        name = ""
        for cls_tup, kname in type_map:
            if isinstance(kernel, cls_tup):
                name = kname
                break
        if not name:
            raise ValueError(
                f"Unsupported pydmk kernel {kernel!r}; expected one of "
                f"{sorted(PYDMK_KERNEL_IDS)} or a matching DMK/Sumpy kernel."
            )
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_in = float(kernel.lam) if (isinstance(kernel, YukawaDMKKernel) and lam is None) else lam

    if k_dim not in (2, 3):
        raise ValueError(f"pydmk supports dim in (2, 3), got {k_dim}")
    if name in _3D_ONLY_KERNELS and k_dim != 3:
        raise ValueError(f"pydmk kernel {name!r} is only supported in 3D, got dim={k_dim}")
    if name == "yukawa":
        if lam_in is None or not math.isfinite(float(lam_in)) or float(lam_in) <= 0.0:
            raise ValueError("lam must be finite and positive for Yukawa kernels")
        return name, k_dim, float(lam_in)
    return name, k_dim, None


def _eval_pydmk_green(
    kernel_name: str, dim: int, dx: np.ndarray, *, lam: float | None = None
) -> np.ndarray:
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
            mod = __import__(mod_name)
        except ImportError:
            continue
        fn = getattr(mod, fn_name, None)
        if fn is not None:
            return fn
    raise ImportError(
        f"PyDMK backend requires the optional Flatiron DMK Python bindings "
        f"('dmk' or 'pydmk', exposing {fn_name!r}). Install Flatiron's DMK "
        "Python bindings from source (https://github.com/flatironinstitute/dmk) "
        "or pass a custom `backend` callable."
    )


def _extract_tree_api(obj: Any) -> dict[str, Callable[..., Any]] | None:
    """Extract the four ``pdmk_tree_*`` callables from a module, namespace, or dict."""
    if obj is None:
        return None
    out: dict[str, Callable[..., Any]] = {}
    for name in _TREE_API_NAMES:
        fn = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if not callable(fn):
            return None
        out[name] = fn
    return out


def _is_official_dmk_pdmk(fn: Callable[..., Any]) -> bool:
    """Return ``True`` when *fn* uses Flatiron ``dmk`` 1.0.0's 10-argument signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        mod = sys.modules.get(getattr(fn, "__module__", ""))
        return mod is not None and any(
            hasattr(mod, attr) for attr in ("PdmkParams", "PDMKParams", "pdmk_params")
        )
    params = list(sig.parameters.values())
    if len(params) >= 10:
        names = [p.name for p in params[:4]]
        return names[:2] == ["comm", "params"] or names == ["comm", "params", "n_src", "r_src"]
    return False


def _resolve_official_eval_type(ikernel: int, ifgrad: bool) -> int:
    """Return the Flatiron ``EvalType`` integer for *(ikernel, ifgrad)*."""
    if ikernel in (3, 4):
        if ifgrad:
            raise ValueError(
                "ifgrad=True is not supported for velocity kernels ('stokeslet', 'stresslet')"
            )
        return 3
    return 2 if ifgrad else 1


def _out_dim_for(kernel_name: str, dim: int, ifgrad: bool) -> int:
    """Return Flatiron interleaved output components per point."""
    if kernel_name in _VELOCITY_KERNELS:
        return dim
    return (1 + dim) if ifgrad else 1


def _unpack_official_output(
    raw_out: np.ndarray, kernel_name: str, dim: int, n_src: int, ifgrad: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Unpack interleaved Flatiron ``dmk`` output into ``(pot_or_vel, grad_or_None)``."""
    if kernel_name in _VELOCITY_KERNELS:
        if raw_out.shape == (dim, n_src):
            return np.ascontiguousarray(raw_out, dtype=np.float64), None
        if raw_out.size != dim * n_src:
            raise ValueError(f"pydmk backend returned size {raw_out.size}, expected {dim * n_src}")
        return np.ascontiguousarray(raw_out.reshape(n_src, dim).T, dtype=np.float64), None
    if ifgrad:
        if raw_out.size != (1 + dim) * n_src:
            raise ValueError(
                f"pydmk backend returned size {raw_out.size}, expected {(1 + dim) * n_src}"
            )
        packed = raw_out.reshape(n_src, 1 + dim)
        return (
            np.ascontiguousarray(packed[:, 0], dtype=np.float64),
            np.ascontiguousarray(packed[:, 1:].T, dtype=np.float64),
        )
    if raw_out.shape != (n_src,):
        raise ValueError(f"pydmk backend returned shape {raw_out.shape}, expected {(n_src,)}")
    return raw_out, None


def _build_official_dmk_params(
    fn: Callable[..., Any],
    *,
    dim: int,
    ikernel: int,
    eps: float,
    lam: float | None,
    iperiod: int,
    eval_path: str = "cpu",
    gpu_device_id: int = 0,
    ifgrad: bool = False,
) -> Any:
    """Build an initialized Flatiron ``dmk`` 1.0.0 ``PdmkParams`` object."""
    eval_path_norm = eval_path.strip().lower()
    if eval_path_norm not in ("cpu", "gpu"):
        raise ValueError(f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}")
    eval_path_int = 1 if eval_path_norm == "gpu" else 0
    eval_src_int = _resolve_official_eval_type(ikernel, ifgrad)

    mod = sys.modules.get(getattr(fn, "__module__", "")) or sys.modules.get("dmk")
    kernel_val: Any = ikernel
    eval_src_val: Any = eval_src_int
    eval_trg_val: Any = 0
    eval_path_val: Any = eval_path_int

    if mod is not None:
        if ikernel in _KERNEL_ENUM_NAMES:
            enum_member, legacy_const = _KERNEL_ENUM_NAMES[ikernel]
            kernel_enum = getattr(mod, "Kernel", None)
            kernel_val = (
                getattr(kernel_enum, enum_member)
                if (kernel_enum is not None and hasattr(kernel_enum, enum_member))
                else getattr(mod, legacy_const, ikernel)
            )
        eval_enum = getattr(mod, "EvalType", None)
        if eval_enum is not None:
            eval_src_val = getattr(eval_enum, _EVAL_ENUM_NAMES[eval_src_int], eval_src_int)
            eval_trg_val = getattr(eval_enum, "NO_RESULT", 0)
        path_enum = getattr(mod, "EvalPath", None)
        if path_enum is not None:
            eval_path_val = getattr(path_enum, "GPU" if eval_path_int == 1 else "CPU", eval_path_int)

    init_default = getattr(mod, "pdmk_init_default_params", None) if mod is not None else None
    params_cls = (
        getattr(mod, "PdmkParams", None)
        or getattr(mod, "PDMKParams", None)
        or getattr(mod, "pdmk_params", None)
        if mod is not None
        else None
    )

    params: Any = None
    if callable(init_default):
        params = init_default()
    elif params_cls is not None:
        try:
            params = params_cls()
        except TypeError:
            params = params_cls(
                n_dim=dim, eps=eps, kernel=kernel_val, pgh_src=eval_src_val, pgh_trg=eval_trg_val
            )

    fields: dict[str, Any] = {
        "n_dim": dim,
        "ndim": dim,
        "eps": eps,
        "kernel": kernel_val,
        "ikernel": ikernel,
        "pgh_src": eval_src_val,
        "pgh_trg": eval_trg_val,
        "eval_src": eval_src_val,
        "eval_trg": eval_trg_val,
        "ifpgh": eval_src_int,
        "iperiod": iperiod,
        "use_periodic": int(bool(iperiod)),
        "eval_path": eval_path_val,
        "gpu_device_id": int(gpu_device_id),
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
            cur = params.fparam
            if isinstance(cur, np.ndarray) and cur.size > 0:
                cur[0] = lam
            else:
                params.fparam = float(lam)
        if hasattr(params, "beta"):
            params.beta = float(lam)
    return params


def _get_mpi_comm() -> Any:
    """Return ``None`` (official Flatiron ``dmk`` self-communicator mode)."""
    return None


def _rescale_to_unit_box(sources: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Map ``sources (dim, N)`` into ``[0, 1)^dim`` returning ``(scaled, origin, L)``."""
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    x_min = np.min(sources, axis=1)
    x_max = np.max(sources, axis=1)
    if bool(np.all(x_min >= 0.0)) and bool(np.all(x_max < 1.0)):
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    extents = x_max - x_min
    scale_l = max(float(np.max(extents)), 1e-12) * (1.0 + 1e-4)
    pad = 0.5 * (scale_l - extents)
    origin = x_min - pad
    # Subtract x_min before adding pad so large shared offsets do not absorb pad.
    src_scaled = np.asfortranarray(((sources - x_min[:, None]) + pad[:, None]) / scale_l, dtype=np.float64)
    return src_scaled, origin, scale_l


def _wrap_periodic_unit_box(sources: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Wrap periodic ``sources (dim, N)`` modulo 1 into ``[0, 1)^dim``."""
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    wrapped = np.mod(sources, 1.0)
    wrapped = np.where(wrapped >= 1.0, 0.0, wrapped)
    return np.asfortranarray(wrapped, dtype=np.float64), np.zeros(dim, dtype=np.float64), 1.0


def _postscale_pydmk_output(
    *,
    kernel_name: str,
    dim: int,
    backend_scale: float,
    scale_l: float,
    charges: np.ndarray,
    pot_raw: np.ndarray,
    grad_raw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Undo unit-box rescaling and apply ``backend_scale`` to potential/gradient."""
    s, ell = float(backend_scale), float(scale_l)
    if ell == 1.0:
        return s * pot_raw, (None if grad_raw is None else s * grad_raw)
    exps = _SCALE_EXPONENTS.get((kernel_name, dim))
    if exps is None:
        raise ValueError(f"Unsupported pydmk kernel {kernel_name!r}")
    pot_exp, grad_exp = exps
    pot_out = (s / (ell**pot_exp)) * pot_raw if pot_exp else s * pot_raw
    if kernel_name == "laplace" and dim == 2:
        log_shift = math.log(ell) / (2.0 * math.pi)
        pot_out = pot_out - log_shift * (float(np.sum(charges)) - charges)
    grad_out = (
        None
        if (grad_raw is None or grad_exp is None)
        else (s / (ell**grad_exp)) * grad_raw
    )
    return pot_out, grad_out


def _validate_pydmk_table_provenance(
    tables: list[Any], kernel_name: str, *, lam: float | None = None
) -> None:
    """Verify every near-field table matches *(kernel_name, lam)*."""
    expected_family = {"laplace": "Laplace", "yukawa": "Yukawa"}.get(kernel_name)
    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if tbl_dtype.kind == "c":
            raise ValueError(
                f"near_field_table[{idx}] has complex dtype {tbl_dtype} for "
                f"real pydmk kernel {kernel_name!r}"
            )
        _, tables_table = _require_tables_opencl()
        tbl_family, tbl_params = tables_table._extract_table_kernel_provenance(tbl)
        if expected_family is not None:
            if tbl_family is None:
                raise ValueError(
                    f"near_field_table[{idx}] does not carry kernel provenance "
                    f"metadata; cannot verify it matches {expected_family}"
                )
            if tbl_family != expected_family:
                raise ValueError(
                    f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                    f"match {kernel_name!r} (expected {expected_family!r})"
                )
            if kernel_name == "yukawa":
                assert lam is not None
                if "lam" not in tbl_params:
                    raise ValueError(
                        f"near_field_table[{idx}] does not record Yukawa parameter "
                        f"'lam'; cannot verify it matches lam={lam}"
                    )
                tval = float(np.real(tbl_params["lam"]))
                if abs(tval - float(lam)) > 1e-12 * max(1.0, abs(float(lam))):
                    raise ValueError(
                        f"near_field_table[{idx}] parameter lam={tval} does not "
                        f"match Yukawa lam={lam}"
                    )
        elif tbl_family in ("Laplace", "Yukawa", "Helmholtz", "Biharmonic"):
            raise ValueError(
                f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                f"match {kernel_name!r}"
            )


def _extract_pydmk_pot(res: Any) -> np.ndarray:
    """Extract a potential/velocity array from a ``pydmk`` return value."""
    if hasattr(res, "pot"):
        return np.asarray(res.pot, dtype=np.float64)
    if isinstance(res, dict) and "pot" in res:
        return np.asarray(res["pot"], dtype=np.float64)
    return np.asarray(res, dtype=np.float64)


def _extract_pydmk_pot_and_grad(
    res: Any, dim: int, n_src: int
) -> tuple[np.ndarray, np.ndarray]:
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
        grad = np.ascontiguousarray(grad, dtype=np.float64)
    elif grad.shape == (n_src, dim):
        grad = np.ascontiguousarray(grad.T, dtype=np.float64)
    else:
        raise ValueError(f"pydmk backend returned grad shape {grad.shape}, expected {(dim, n_src)}")
    return pot, grad


def _prepare_charges_and_normals(
    kernel_name: str,
    dim: int,
    n_src: int,
    charges: np.ndarray,
    normals: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and pack *charges* and *normals* for Flatiron ``dmk`` 1.0.0."""
    chg = np.asarray(charges, dtype=np.float64)
    if kernel_name in _SCALAR_KERNELS:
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
    handle = handle_box[0]
    if handle is not None:
        handle_box[0] = None
        destroy_fn(handle)


class PersistentPDMKTree:
    """Managed persistent Flatiron ``dmk`` tree handle for repeated evaluations.

    Built once on fixed particle coordinates (automatically rescaled into
    ``[0, 1)^d`` when required) via ``pdmk_tree_create``, and reused across
    multiple charge vectors via ``pdmk_tree_update_charges`` +
    ``pdmk_tree_eval``.  Releases the underlying C handle deterministically on
    :meth:`close`, context-manager exit, or garbage collection via
    :class:`weakref.finalize`.
    """

    def __init__(
        self,
        *,
        tree_api: dict[str, Callable[..., Any]],
        handle: Any,
        kernel_name: str,
        dim: int,
        n_src: int,
        origin: np.ndarray,
        scale_l: float,
        backend_scale: float,
        ifgrad: bool,
    ) -> None:
        self._tree_api = tree_api
        self._handle_box: list[Any] = [handle]
        self._lock = threading.RLock()
        self.kernel_name = kernel_name
        self.dim = int(dim)
        self.n_src = int(n_src)
        self.origin = np.ascontiguousarray(origin, dtype=np.float64)
        self.scale_l = float(scale_l)
        self.backend_scale = float(backend_scale)
        self.ifgrad = bool(ifgrad)
        self._finalizer = weakref.finalize(
            self, _safe_destroy_tree, tree_api["pdmk_tree_destroy"], self._handle_box
        )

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

    def _eval_scaled(
        self, charges: np.ndarray, normals: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        chg_logical, chg_c, nrm_c = _prepare_charges_and_normals(
            self.kernel_name, self.dim, self.n_src, charges, normals
        )
        out_dim = _out_dim_for(self.kernel_name, self.dim, self.ifgrad)
        pot_src = np.zeros(out_dim * self.n_src, dtype=np.float64)
        with self._lock:
            handle = self._handle_box[0]
            if handle is None:
                raise RuntimeError("PersistentPDMKTree has already been closed")
            for fn_key, args in (
                ("pdmk_tree_update_charges", (handle, chg_c, nrm_c)),
                ("pdmk_tree_eval", (handle, pot_src, None)),
            ):
                rc = self._tree_api[fn_key](*args)
                if isinstance(rc, (int, np.integer)) and int(rc) != 0:
                    raise RuntimeError(f"{fn_key} failed with nonzero status {rc}")

        pot_raw, grad_raw = _unpack_official_output(
            pot_src, self.kernel_name, self.dim, self.n_src, self.ifgrad
        )
        return _postscale_pydmk_output(
            kernel_name=self.kernel_name,
            dim=self.dim,
            backend_scale=self.backend_scale,
            scale_l=self.scale_l,
            charges=chg_logical,
            pot_raw=pot_raw,
            grad_raw=grad_raw,
        )

    def evaluate(
        self, charges: np.ndarray, *, normals: np.ndarray | None = None
    ) -> np.ndarray:
        """Update charges and evaluate the potential (or velocity) on the tree."""
        return self._eval_scaled(charges, normals)[0]

    def evaluate_with_grad(
        self, charges: np.ndarray, *, normals: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update charges and return ``(pot, grad)`` on a gradient-enabled tree."""
        if not self.ifgrad:
            raise ValueError("evaluate_with_grad requires a tree created with ifgrad=True")
        pot_out, grad_out = self._eval_scaled(charges, normals)
        assert grad_out is not None
        return pot_out, grad_out


class PyDMKParticleSolver:
    """Point-particle wrapper around Flatiron ``dmk.pdmk`` (or compatible mock).

    Evaluates punctured free-space particle interactions

    .. math::

        u(\\mathbf{x}_i) = \\sum_{j \\neq i} G(\\mathbf{x}_i - \\mathbf{x}_j) q_j

    for 2D/3D Laplace (``ikernel=1``), Yukawa (``ikernel=0``), square-root
    Laplace (``ikernel=2``), and 3D Stokeslet (``ikernel=3``), Stresslet
    (``ikernel=4``), and Laplace dipole (``ikernel=5``), scaled automatically
    to Volumential's physical Green's function conventions via a two-point
    probe when ``backend_scale="auto"``.

    When calling official Flatiron ``dmk`` 1.0.0 (or when
    ``rescale_to_unit_box=True``), particle coordinates outside ``[0, 1)^d``
    are mapped into ``(0, 1)^d`` and the resulting potential/gradient (and
    Yukawa parameter ``lam``) are rescaled exactly back to physical coordinates.
    """

    def __init__(
        self,
        kernel: Any,
        *,
        dim: int | None = None,
        eps: float = 1e-9,
        lam: float | None = None,
        iperiod: int = 0,
        eval_path: str = "cpu",
        gpu_device_id: int = 0,
        ifgrad: bool = False,
        reuse_tree: bool = True,
        rescale_to_unit_box: bool | str = "auto",
        backend: Callable[..., Any] | None = None,
        bdmk_backend: Callable[..., Any] | None = None,
        tree_api: Any = None,
        backend_scale: float | str = "auto",
    ) -> None:
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(kernel, dim, lam)
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")
        eval_path_norm = str(eval_path).strip().lower()
        if eval_path_norm not in ("cpu", "gpu"):
            raise ValueError(f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}")
        if int(gpu_device_id) < 0:
            raise ValueError(f"gpu_device_id must be >= 0, got {gpu_device_id!r}")
        if kernel_name in _VELOCITY_KERNELS and ifgrad:
            raise ValueError(f"ifgrad=True is not supported for velocity kernel {kernel_name!r}")
        if int(iperiod) != 0 and kernel_name not in _SCALAR_KERNELS:
            raise ValueError(
                f"periodic mode (iperiod={iperiod}) is only supported for scalar "
                f"kernels, not {kernel_name!r}"
            )
        if eval_path_norm == "gpu":
            if k_dim != 3:
                raise ValueError(f"eval_path='gpu' is only supported in 3D, got dim={k_dim}")
            if int(iperiod) != 0:
                raise ValueError(
                    "eval_path='gpu' requires free-space non-periodic mode "
                    f"(iperiod=0), got iperiod={iperiod}"
                )
            if kernel_name not in _SCALAR_KERNELS:
                raise ValueError(
                    "eval_path='gpu' requires a scalar kernel "
                    f"('yukawa', 'laplace', 'sqrt_laplace'), got {kernel_name!r}"
                )

        self.kernel_name = kernel_name
        self.dim = k_dim
        self.ikernel = PYDMK_KERNEL_IDS[kernel_name]
        self.lam = lam_val
        self.eps = float(eps)
        self.iperiod = int(iperiod)
        self.eval_path = eval_path_norm
        self.gpu_device_id = int(gpu_device_id)
        self.ifgrad = bool(ifgrad)
        self.reuse_tree = bool(reuse_tree)

        self._pdmk = backend if backend is not None else _load_pydmk_routine("pdmk")
        self._bdmk = bdmk_backend
        self._is_official = _is_official_dmk_pdmk(self._pdmk)

        if rescale_to_unit_box == "auto":
            self.rescale_to_unit_box = self._is_official
        elif isinstance(rescale_to_unit_box, bool):
            self.rescale_to_unit_box = rescale_to_unit_box
        else:
            raise ValueError(
                f"rescale_to_unit_box must be 'auto', True, or False, got {rescale_to_unit_box!r}"
            )

        if tree_api is not None:
            resolved_tree_api = _extract_tree_api(tree_api)
            if resolved_tree_api is None:
                raise ValueError(f"tree_api must expose callables {', '.join(_TREE_API_NAMES)}")
            self._tree_api: dict[str, Callable[..., Any]] | None = resolved_tree_api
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

    def _call_legacy_pdmk(
        self,
        src_f: np.ndarray,
        charges: np.ndarray,
        normals: np.ndarray | None,
        lam_use: float | None,
        ifgrad: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        n_src = int(src_f.shape[1])
        chg_legacy = (
            np.ascontiguousarray(charges, dtype=np.float64)
            if self.kernel_name in _SCALAR_KERNELS
            else np.asfortranarray(charges, dtype=np.float64)
        )
        kwargs: dict[str, Any] = {
            "sources": src_f,
            "charges": chg_legacy,
            "ikernel": self.ikernel,
            "eps": self.eps,
            "iperiod": self.iperiod,
            "ifpgh": 2 if ifgrad else 1,
        }
        if lam_use is not None:
            kwargs["beta"] = lam_use
        if normals is not None:
            kwargs["normals"] = np.asfortranarray(normals, dtype=np.float64)
        try:
            res = self._pdmk(**kwargs)
        except TypeError:
            accepts = {"iperiod": False, "ifpgh": ifgrad, "normals": normals is not None}
            try:
                sig = inspect.signature(self._pdmk)
                has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                for k in accepts:
                    accepts[k] = k in sig.parameters or has_varkw
            except (TypeError, ValueError):
                pass
            if self.iperiod != 0 and not accepts["iperiod"]:
                raise ValueError(
                    f"pydmk backend {self._pdmk!r} does not accept 'iperiod', "
                    f"so non-zero iperiod={self.iperiod} cannot be honored"
                ) from None
            if ifgrad and not accepts["ifpgh"]:
                raise ValueError(
                    f"pydmk backend {self._pdmk!r} does not accept 'ifpgh', "
                    "so ifgrad=True cannot be honored"
                ) from None
            if normals is not None and not accepts["normals"]:
                raise ValueError(f"pydmk backend {self._pdmk!r} does not accept 'normals'") from None

            pos_kw: dict[str, Any] = {"ikernel": self.ikernel, "eps": self.eps}
            if accepts["iperiod"]:
                pos_kw["iperiod"] = self.iperiod
            if lam_use is not None:
                pos_kw["beta"] = lam_use
            if accepts["ifpgh"]:
                pos_kw["ifpgh"] = 2 if ifgrad else 1
            if normals is not None:
                pos_kw["normals"] = np.asfortranarray(normals, dtype=np.float64)
            try:
                res = self._pdmk(src_f, chg_legacy, **pos_kw)
            except TypeError:
                if ifgrad or normals is not None or "ifpgh" not in pos_kw:
                    raise
                pos_kw.pop("ifpgh")
                res = self._pdmk(src_f, chg_legacy, **pos_kw)

        if ifgrad:
            return _extract_pydmk_pot_and_grad(res, self.dim, n_src)
        pot = _extract_pydmk_pot(res)
        expected = (self.dim, n_src) if self.kernel_name in _VELOCITY_KERNELS else (n_src,)
        if pot.shape != expected:
            raise ValueError(f"pydmk backend returned shape {pot.shape}, expected {expected}")
        return pot, None

    def _call_pdmk_raw(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        lam: float | None = None,
        ifgrad: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        src_f = np.asfortranarray(sources, dtype=np.float64)
        n_src = int(src_f.shape[1])
        _, chg_c, nrm_c = _prepare_charges_and_normals(
            self.kernel_name, self.dim, n_src, charges, normals
        )
        lam_use = self.lam if lam is None else lam
        if not self._is_official:
            return self._call_legacy_pdmk(src_f, charges, normals, lam_use, ifgrad)

        params = _build_official_dmk_params(
            self._pdmk,
            dim=self.dim,
            ikernel=self.ikernel,
            eps=self.eps,
            lam=lam_use,
            iperiod=self.iperiod,
            eval_path=self.eval_path,
            gpu_device_id=self.gpu_device_id,
            ifgrad=ifgrad,
        )
        r_src_c = np.ascontiguousarray(sources.T, dtype=np.float64).ravel()
        pot_src = np.zeros(_out_dim_for(self.kernel_name, self.dim, ifgrad) * n_src, dtype=np.float64)
        empty = np.empty(0, dtype=np.float64)
        res = self._pdmk(
            _get_mpi_comm(), params, n_src, r_src_c, chg_c, nrm_c, 0, empty, pot_src, empty
        )
        if res is None:
            raw_out = pot_src
        elif isinstance(res, (int, np.integer)):
            if int(res) != 0:
                raise RuntimeError(f"dmk.pdmk failed with nonzero status {res}")
            raw_out = pot_src
        else:
            raw_out = _extract_pydmk_pot(res)
        return _unpack_official_output(raw_out, self.kernel_name, self.dim, n_src, ifgrad)

    def _calibrate_backend_scale(self) -> float:
        r_probe = (
            min(0.25, 0.5 / max(self.lam, 1.0))
            if self.kernel_name == "yukawa" and self.lam is not None
            else 0.25
        )
        pts = np.full((self.dim, 2), 0.25, dtype=np.float64, order="F")
        pts[0, 1] = 0.25 + r_probe
        dx = np.zeros((self.dim, 1), dtype=np.float64)
        dx[0, 0] = r_probe

        if self.kernel_name in _SCALAR_KERNELS:
            out, _ = self._call_pdmk_raw(
                pts, np.array([1.0, 0.0], dtype=np.float64), lam=self.lam, ifgrad=self.ifgrad
            )
            measured = float(out[1])
            ref = float(_eval_pydmk_green(self.kernel_name, self.dim, dx, lam=self.lam)[0])
        else:
            chg = np.zeros((3, 2), dtype=np.float64)
            chg[0, 0] = 1.0
            nrm = chg.copy() if self.kernel_name == "stresslet" else None
            use_grad = self.ifgrad if self.kernel_name == "laplace_dipole" else False
            out, _ = self._call_pdmk_raw(pts, chg, normals=nrm, ifgrad=use_grad)
            measured = float(out[0, 1] if self.kernel_name in _VELOCITY_KERNELS else out[1])
            refs = {
                "stokeslet": 1.0 / (4.0 * math.pi * r_probe),
                "stresslet": -3.0 / (4.0 * math.pi * r_probe * r_probe),
                "laplace_dipole": 1.0 / (4.0 * math.pi * r_probe * r_probe),
            }
            ref = refs[self.kernel_name]

        if not math.isfinite(measured) or abs(measured) == 0.0:
            raise RuntimeError(
                f"pydmk probe for {self.dim}D {self.kernel_name} returned invalid value {measured!r}"
            )
        return ref / measured

    def _prepare_sources(
        self, sources: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, float | None]:
        src = np.asarray(sources, dtype=np.float64)
        if src.ndim != 2 or src.shape[0] != self.dim:
            raise ValueError(f"sources must have shape ({self.dim}, N), got {src.shape}")
        if self.rescale_to_unit_box:
            src_use, origin, scale_l = (
                _wrap_periodic_unit_box(src) if self.iperiod != 0 else _rescale_to_unit_box(src)
            )
        else:
            src_use = np.asfortranarray(src, dtype=np.float64)
            origin, scale_l = np.zeros(self.dim, dtype=np.float64), 1.0
        lam_eff = (
            self.lam * scale_l
            if self.kernel_name == "yukawa" and self.lam is not None
            else self.lam
        )
        return src_use, origin, scale_l, lam_eff

    def create_tree(
        self, sources: np.ndarray, *, ifgrad: bool | None = None
    ) -> PersistentPDMKTree:
        """Create a persistent Flatiron ``dmk`` tree for fixed *sources*."""
        if self._tree_api is None:
            raise RuntimeError(
                "Persistent tree reuse requires the Flatiron dmk 1.0.0 "
                "pdmk_tree_* API (not exposed by the configured backend)"
            )
        use_grad = self.ifgrad if ifgrad is None else bool(ifgrad)
        if use_grad and self.kernel_name in _VELOCITY_KERNELS:
            raise ValueError(
                f"ifgrad=True is not supported for velocity kernel {self.kernel_name!r}"
            )
        src_use, origin, scale_l, lam_eff = self._prepare_sources(sources)
        n_src = int(src_use.shape[1])
        if (
            not self.rescale_to_unit_box
            and not self._tree_api_injected
            and n_src > 0
            and (bool(np.any(src_use < 0.0)) or bool(np.any(src_use >= 1.0)))
        ):
            raise ValueError(
                "Native Flatiron dmk pdmk_tree_create requires all coordinates "
                "in [0, 1)^dim; pass rescale_to_unit_box=True or rescale sources."
            )
        params = _build_official_dmk_params(
            self._pdmk,
            dim=self.dim,
            ikernel=self.ikernel,
            eps=self.eps,
            lam=lam_eff,
            iperiod=self.iperiod,
            eval_path=self.eval_path,
            gpu_device_id=self.gpu_device_id,
            ifgrad=use_grad,
        )
        r_src_c = np.ascontiguousarray(src_use.T, dtype=np.float64).ravel()
        init_chg = np.zeros(
            n_src if self.kernel_name in _SCALAR_KERNELS else self.dim * n_src, dtype=np.float64
        )
        init_nrm = (
            np.zeros(self.dim * n_src, dtype=np.float64)
            if self.kernel_name == "stresslet"
            else None
        )
        handle = self._tree_api["pdmk_tree_create"](
            _get_mpi_comm(), params, n_src, r_src_c, init_chg, init_nrm, 0, None
        )
        return PersistentPDMKTree(
            tree_api=self._tree_api,
            handle=handle,
            kernel_name=self.kernel_name,
            dim=self.dim,
            n_src=n_src,
            origin=origin,
            scale_l=scale_l,
            backend_scale=self.backend_scale,
            ifgrad=use_grad,
        )

    def _eval_scaled(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None,
        ifgrad: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        src_use, _, scale_l, lam_eff = self._prepare_sources(sources)
        chg_logical, _, _ = _prepare_charges_and_normals(
            self.kernel_name, self.dim, int(src_use.shape[1]), charges, normals
        )
        pot_raw, grad_raw = self._call_pdmk_raw(
            src_use, charges, normals=normals, lam=lam_eff, ifgrad=ifgrad
        )
        return _postscale_pydmk_output(
            kernel_name=self.kernel_name,
            dim=self.dim,
            backend_scale=self.backend_scale,
            scale_l=scale_l,
            charges=chg_logical,
            pot_raw=pot_raw,
            grad_raw=grad_raw,
        )

    def evaluate(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate punctured particle potential/velocity at *sources* ``(dim, N)``."""
        return self._eval_scaled(sources, charges, normals=normals, ifgrad=self.ifgrad)[0]

    def evaluate_with_grad(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(pot, grad)`` at *sources* ``(dim, N)`` with ``grad (dim, N)``."""
        if self.kernel_name in _VELOCITY_KERNELS:
            raise ValueError(
                f"evaluate_with_grad is not supported for velocity kernel {self.kernel_name!r}"
            )
        pot_out, grad_out = self._eval_scaled(sources, charges, normals=normals, ifgrad=True)
        assert grad_out is not None
        return pot_out, grad_out

    def evaluate_box_source(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke ``pydmk.bdmk`` (or injected *bdmk_backend*) directly."""
        fn = self._bdmk if self._bdmk is not None else _load_pydmk_routine("bdmk")
        kwargs.setdefault("ikernel", self.ikernel)
        kwargs.setdefault("eps", self.eps)
        if self.lam is not None:
            kwargs.setdefault("beta", self.lam)
        return fn(*args, **kwargs)


class PyDMKVolumeSolver:
    """List-1-corrected volume-potential solver bridging ``dmk.pdmk`` and Volumential.

    Evaluates ``pdmk`` on the :math:`q^d` weighted Gauss--Legendre quadrature
    nodes of a Volumential :class:`boxtree.Tree` — reusing a persistent
    :class:`PersistentPDMKTree` when the ``pdmk_tree_*`` API is available and
    ``reuse_tree=True`` — and replaces List 1 point interactions with
    Volumential's singular volume near-field table in a single fused
    canonical-orbit pass
    (:class:`~volumential.tables.list1.FusedPointQuadList1Correction`).
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        kernel: Any,
        near_field_table: Any,
        *,
        dim: int | None = None,
        eps: float = 1e-9,
        lam: float | None = None,
        eval_path: str = "cpu",
        gpu_device_id: int = 0,
        ifgrad: bool = False,
        reuse_tree: bool = True,
        rescale_to_unit_box: bool | str = "auto",
        backend: Callable[..., Any] | None = None,
        tree_api: Any = None,
        backend_scale: float | str = "auto",
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        inferred_dim = int(tree.dimensions) if dim is None else int(dim)
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(kernel, inferred_dim, lam)
        if kernel_name not in _SCALAR_KERNELS:
            raise ValueError(
                "PyDMKVolumeSolver supports scalar kernels "
                f"('laplace', 'yukawa', 'sqrt_laplace'), got {kernel_name!r}"
            )
        if k_dim != int(tree.dimensions):
            raise ValueError(f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})")
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError("PyDMKVolumeSolver requires a coincident tree (sources_are_targets=True)")

        self.queue, self.tree, self.trav = queue, tree, trav
        self.dim, self.kernel_name, self.lam = k_dim, kernel_name, lam_val
        self.eps = float(eps)
        self.eval_path = str(eval_path).strip().lower()
        self.gpu_device_id = int(gpu_device_id)
        self.ifgrad = bool(ifgrad)
        self.reuse_tree = bool(reuse_tree)
        self.n_pts = int(tree.nsources)
        self.eval_dtype = np.dtype(np.float64)

        self.particle_solver = PyDMKParticleSolver(
            kernel_name,
            dim=k_dim,
            eps=eps,
            lam=lam_val,
            eval_path=eval_path,
            gpu_device_id=gpu_device_id,
            ifgrad=ifgrad,
            reuse_tree=reuse_tree,
            rescale_to_unit_box=rescale_to_unit_box,
            backend=backend,
            tree_api=tree_api,
            backend_scale=backend_scale,
        )
        self.backend_scale = self.particle_solver.backend_scale

        self.sources_tree = np.asfortranarray(
            np.stack([to_host(queue, tree.sources[a]).astype(np.float64) for a in range(k_dim)], axis=0)
        )
        u_raw = getattr(tree, "user_source_ids", None)
        self.user_source_ids = (
            to_host(queue, u_raw).astype(np.int64)
            if u_raw is not None
            else np.arange(self.n_pts, dtype=np.int64)
        )
        s_raw = getattr(tree, "sorted_target_ids", None)
        if s_raw is not None:
            self.sorted_target_ids = to_host(queue, s_raw).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv

        tables_list1, tables_table = _require_tables_opencl()
        tables = tables_table._normalize_table_list(near_field_table)
        _validate_pydmk_table_provenance(tables, kernel_name, lam=lam_val)

        scale_cfg = {
            ("laplace", 2): ("log_const", 2.0, -0.5 / math.pi),
            ("laplace", 3): ("homogeneous", 2.0, 0.0),
            ("sqrt_laplace", 2): ("homogeneous", 1.0, 0.0),
            ("sqrt_laplace", 3): ("homogeneous", 1.0, 0.0),
        }
        scale_rule, scaling_power, log_coeff = scale_cfg.get((kernel_name, k_dim), ("none", 0.0, 0.0))

        self._list1_corr = tables_list1.FusedPointQuadList1Correction(
            queue,
            tree,
            trav,
            tables,
            lambda dx: _eval_pydmk_green(kernel_name, k_dim, dx, lam=lam_val),
            eval_dtype=self.eval_dtype,
            scale_rule=scale_rule,
            scaling_power=scaling_power,
            log_coeff=log_coeff,
            quad_order=quad_order,
            potential_kind=potential_kind,
            transform=transform,
            case_encoding_bias=case_encoding_bias,
        )
        self.quad_order = self._list1_corr.quad_order
        self.q_weights_tree = self._list1_corr.q_weights_tree

        self._persistent_tree: PersistentPDMKTree | None = (
            self.particle_solver.create_tree(self.sources_tree, ifgrad=self.ifgrad)
            if (self.reuse_tree and self.particle_solver.has_tree_api)
            else None
        )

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

    def evaluate(
        self,
        density: np.ndarray | pyopencl.array.Array,
        weights: np.ndarray | pyopencl.array.Array | None = None,
        *,
        in_tree_order: bool = False,
        return_device: bool = False,
    ) -> np.ndarray | pyopencl.array.Array:
        """Evaluate the volume potential for *density* on the boxtree nodes."""
        queue = self.queue
        f_host = to_host(queue, density).astype(np.float64, copy=False)
        if f_host.shape != (self.n_pts,):
            raise ValueError(f"density must have shape {(self.n_pts,)}, got {f_host.shape}")
        f_tree = f_host if in_tree_order else f_host[self.user_source_ids]

        if weights is None:
            w_tree = self.q_weights_tree
        else:
            w_host = to_host(queue, weights).astype(np.float64, copy=False)
            if w_host.shape != (self.n_pts,):
                raise ValueError(f"weights must have shape {(self.n_pts,)}, got {w_host.shape}")
            w_tree = w_host if in_tree_order else w_host[self.user_source_ids]
            if not np.allclose(w_tree, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError(
                    "Explicit weights must match the canonical leaf Gauss-Legendre "
                    "quadrature weights used by FusedPointQuadList1Correction "
                    "(within rtol=1e-12, atol=1e-13)."
                )

        weighted = f_tree * w_tree
        u_pt = (
            self._persistent_tree.evaluate(weighted)
            if (self._persistent_tree is not None and not self._persistent_tree.is_closed)
            else self.particle_solver.evaluate(self.sources_tree, weighted)
        )

        cla_mod = _require_pyopencl_array()
        out_dev = cla_mod.to_device(queue, np.ascontiguousarray(u_pt, dtype=np.float64))
        f_dev = cla_mod.to_device(queue, np.ascontiguousarray(f_tree, dtype=np.float64))
        self._list1_corr.accumulate(f_dev, out_dev, queue=queue).wait()
        if in_tree_order and return_device:
            return out_dev
        out_tree = out_dev.get(queue)
        out_final = out_tree if in_tree_order else out_tree[self.sorted_target_ids]
        return cla_mod.to_device(queue, np.ascontiguousarray(out_final)) if return_device else out_final


def make_pydmk_volume_solver(
    queue: cl.CommandQueue,
    tree: Any,
    trav: Any,
    kernel: Any,
    near_field_table: Any,
    **kwargs: Any,
) -> PyDMKVolumeSolver:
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
    volumential_solver: Any,
    pydmk_solver: PyDMKParticleSolver | PyDMKVolumeSolver,
    density: np.ndarray | pyopencl.array.Array,
    *,
    weights: np.ndarray | pyopencl.array.Array | None = None,
    n_warmup: int = 1,
    n_runs: int = 3,
) -> DMKComparisonResult:
    """Benchmark and cross-check Volumential's DMK solver against ``pdmk``."""
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0, got {n_warmup}")

    queue = getattr(volumential_solver, "queue", None)
    f_host = to_host(queue, density).astype(np.float64, copy=False)
    w_host = None if weights is None else to_host(queue, weights).astype(np.float64, copy=False)

    is_vol = isinstance(pydmk_solver, PyDMKVolumeSolver)
    if is_vol:
        w_use_vol = (
            w_host
            if w_host is not None
            else pydmk_solver.q_weights_tree[pydmk_solver.sorted_target_ids]
        )
        src_tree = chg_tree = s_ids = None
    else:
        w_use_vol = None
        tree = volumential_solver.tree
        src_tree = np.asfortranarray(
            np.stack(
                [to_host(queue, tree.sources[a]).astype(np.float64) for a in range(pydmk_solver.dim)],
                axis=0,
            )
        )
        u_ids = getattr(volumential_solver, "user_source_ids_host", None)
        s_ids = getattr(volumential_solver, "sorted_target_ids_host", None)
        chg_tree = f_host[u_ids] if u_ids is not None else f_host

    def _run_volumential() -> np.ndarray:
        res = (
            volumential_solver.evaluate(f_host, q_weights=w_use_vol)
            if is_vol
            else volumential_solver.evaluate(f_host)
        )
        if queue is not None:
            queue.finish()
        return to_host(queue, res).astype(np.float64, copy=False)

    def _run_pydmk() -> np.ndarray:
        if is_vol:
            assert isinstance(pydmk_solver, PyDMKVolumeSolver)
            return np.asarray(pydmk_solver.evaluate(f_host, weights=w_host), dtype=np.float64)
        assert isinstance(pydmk_solver, PyDMKParticleSolver)
        assert src_tree is not None and chg_tree is not None
        pot_tree = pydmk_solver.evaluate(src_tree, chg_tree)
        return pot_tree[s_ids] if s_ids is not None else pot_tree

    for _ in range(n_warmup):
        _run_volumential()
        _run_pydmk()

    vol_times: list[float] = []
    pydmk_times: list[float] = []
    vol_pot = pydmk_pot = None
    for _ in range(n_runs):
        t0 = time.perf_counter()
        vol_pot = _run_volumential()
        vol_times.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        pydmk_pot = _run_pydmk()
        pydmk_times.append(time.perf_counter() - t1)

    assert vol_pot is not None and pydmk_pot is not None
    diff = vol_pot - pydmk_pot
    vol_med, pydmk_med = float(np.median(vol_times)), float(np.median(pydmk_times))
    return DMKComparisonResult(
        volumential_time_s=vol_med,
        pydmk_time_s=pydmk_med,
        speedup=(pydmk_med / vol_med if vol_med > 0.0 else float("inf")),
        rel_l2_error=float(np.linalg.norm(diff) / max(float(np.linalg.norm(pydmk_pot)), 1e-30)),
        rel_linf_error=float(np.max(np.abs(diff)) / max(float(np.max(np.abs(pydmk_pot))), 1e-30)),
        volumential_pot=vol_pot,
        pydmk_pot=pydmk_pot,
    )


__all__ = [
    "PYDMK_KERNEL_IDS",
    "DMKComparisonResult",
    "PersistentPDMKTree",
    "PyDMKParticleSolver",
    "PyDMKVolumeSolver",
    "compare_with_pydmk",
    "make_pydmk_volume_solver",
]
