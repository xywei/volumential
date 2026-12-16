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
from typing import Any

import numpy as np
from scipy.special import k0

import pyopencl as cl
import pyopencl.array as cla

from volumential.dmk.kernels import (
    LaplaceDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
)
from volumential.tables.list1 import FusedPointQuadList1Correction
from volumential.tables.table import (
    _extract_table_kernel_provenance,
    _normalize_table_list,
)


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


def _to_host(ary: Any, queue: cl.CommandQueue | None) -> np.ndarray:
    """Copy a PyOpenCL array or array-like to a host NumPy array."""
    if isinstance(ary, cla.Array):
        return np.asarray(ary.get(queue) if queue is not None else ary.get())
    return np.asarray(ary)


def _normalize_pydmk_kernel(
    kernel: Any, dim: int | None, lam: float | None
) -> tuple[str, int, float | None]:
    """Normalize a string, DMK kernel, or Sumpy kernel to ``(name, dim, lam)``."""
    from sumpy.kernel import LaplaceKernel, YukawaKernel

    if isinstance(kernel, LaplaceDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim, None
    if isinstance(kernel, YukawaDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        lam_val = float(kernel.lam) if lam is None else float(lam)
        return "yukawa", k_dim, lam_val
    if isinstance(kernel, StokesDMKKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        if k_dim != 3:
            raise ValueError(
                f"pydmk kernel 'stokeslet' is only supported in 3D, got dim={k_dim}"
            )
        return "stokeslet", 3, None
    if isinstance(kernel, LaplaceKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim, None
    if isinstance(kernel, YukawaKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        if lam is None or float(lam) <= 0.0:
            raise ValueError("lam must be positive for Yukawa kernels")
        return "yukawa", k_dim, float(lam)
    if isinstance(kernel, str):
        raw = kernel.strip().lower().replace("-", "_")
        aliases = {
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
        if raw not in aliases:
            raise ValueError(
                f"Unsupported pydmk kernel {kernel!r}; expected one of "
                f"{sorted(PYDMK_KERNEL_IDS)}."
            )
        name = aliases[raw]
        if dim is None:
            if name in _3D_ONLY_KERNELS:
                k_dim = 3
            else:
                raise ValueError(
                    "dim must be provided when kernel is given as a string"
                )
        else:
            k_dim = int(dim)
        if k_dim not in (2, 3):
            raise ValueError(f"pydmk supports dim in (2, 3), got {k_dim}")
        if name in _3D_ONLY_KERNELS and k_dim != 3:
            raise ValueError(
                f"pydmk kernel {name!r} is only supported in 3D, got dim={k_dim}"
            )
        if name == "yukawa":
            if lam is None or not math.isfinite(float(lam)) or float(lam) <= 0.0:
                raise ValueError(
                    "lam must be finite and positive for Yukawa kernels"
                )
            return name, k_dim, float(lam)
        return name, k_dim, None
    raise ValueError(
        f"Unsupported pydmk kernel {kernel!r}; expected one of "
        f"{sorted(PYDMK_KERNEL_IDS)} or a matching DMK/Sumpy kernel."
    )


def _eval_pydmk_green(
    kernel_name: str, dim: int, dx: np.ndarray, *, lam: float | None = None
) -> np.ndarray:
    """Evaluate Volumential's physical scalar Green's function on ``dx (dim, M)``."""
    r = np.sqrt(np.sum(dx * dx, axis=0))
    if kernel_name == "laplace":
        if dim == 2:
            return (-0.5 / math.pi) * np.log(r)
        return (0.25 / math.pi) / r
    if kernel_name == "yukawa":
        assert lam is not None
        if dim == 2:
            return (0.5 / math.pi) * k0(lam * r)
        return np.exp(-lam * r) / (4.0 * math.pi * r)
    if kernel_name == "sqrt_laplace":
        if dim == 2:
            return (0.5 / math.pi) / r
        return (0.5 / (math.pi * math.pi)) / (r * r)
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
        return mod is not None and (
            hasattr(mod, "PdmkParams")
            or hasattr(mod, "PDMKParams")
            or hasattr(mod, "pdmk_params")
        )
    params = list(sig.parameters.values())
    if len(params) >= 10:
        names = [p.name for p in params[:4]]
        if names[:2] == ["comm", "params"] or names[:4] == [
            "comm",
            "params",
            "n_src",
            "r_src",
        ]:
            return True
    return False


def _resolve_official_eval_type(ikernel: int, ifgrad: bool) -> int:
    """Return the Flatiron ``EvalType`` integer for *(ikernel, ifgrad)*."""
    if ikernel in (3, 4):
        if ifgrad:
            raise ValueError(
                "ifgrad=True is not supported for velocity kernels "
                "('stokeslet', 'stresslet')"
            )
        return 3  # EvalType.VELOCITY
    return 2 if ifgrad else 1  # EvalType.POTENTIAL_GRAD / EvalType.POTENTIAL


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
    mod = sys.modules.get(getattr(fn, "__module__", "")) or sys.modules.get("dmk")
    init_default = (
        getattr(mod, "pdmk_init_default_params", None) if mod is not None else None
    )
    params_cls = None
    if mod is not None:
        params_cls = (
            getattr(mod, "PdmkParams", None)
            or getattr(mod, "PDMKParams", None)
            or getattr(mod, "pdmk_params", None)
        )

    kernel_member_names = {
        0: ("YUKAWA", "DMK_YUKAWA"),
        1: ("LAPLACE", "DMK_LAPLACE"),
        2: ("SQRT_LAPLACE", "DMK_SQRT_LAPLACE"),
        3: ("STOKESLET", "DMK_STOKESLET"),
        4: ("STRESSLET", "DMK_STRESSLET"),
        5: ("LAPLACE_DIPOLE", "DMK_LAPLACE_DIPOLE"),
    }
    kernel_val: Any = ikernel
    if mod is not None and ikernel in kernel_member_names:
        enum_member, legacy_const = kernel_member_names[ikernel]
        kernel_enum = getattr(mod, "Kernel", None)
        if kernel_enum is not None and hasattr(kernel_enum, enum_member):
            kernel_val = getattr(kernel_enum, enum_member)
        else:
            kernel_val = getattr(mod, legacy_const, ikernel)

    eval_src_int = _resolve_official_eval_type(ikernel, ifgrad)
    eval_src_val: Any = eval_src_int
    eval_trg_val: Any = 0
    if mod is not None:
        eval_enum = getattr(mod, "EvalType", None)
        if eval_enum is not None:
            eval_names = {
                0: "NO_RESULT",
                1: "POTENTIAL",
                2: "POTENTIAL_GRAD",
                3: "VELOCITY",
            }
            eval_src_val = getattr(eval_enum, eval_names[eval_src_int], eval_src_int)
            eval_trg_val = getattr(eval_enum, "NO_RESULT", 0)

    eval_path_norm = eval_path.strip().lower()
    if eval_path_norm not in ("cpu", "gpu"):
        raise ValueError(
            f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}"
        )
    eval_path_int = 1 if eval_path_norm == "gpu" else 0
    eval_path_val: Any = eval_path_int
    if mod is not None:
        path_enum = getattr(mod, "EvalPath", None)
        if path_enum is not None:
            eval_path_val = getattr(
                path_enum,
                "GPU" if eval_path_int == 1 else "CPU",
                eval_path_int,
            )

    params: Any = None
    if callable(init_default):
        params = init_default()
    elif params_cls is not None:
        try:
            params = params_cls()
        except TypeError:
            params = params_cls(
                n_dim=dim,
                eps=eps,
                kernel=kernel_val,
                pgh_src=eval_src_val,
                pgh_trg=eval_trg_val,
            )

    if params is not None:
        for attr, val in (
            ("n_dim", dim),
            ("ndim", dim),
            ("eps", eps),
            ("kernel", kernel_val),
            ("ikernel", ikernel),
            ("pgh_src", eval_src_val),
            ("pgh_trg", eval_trg_val),
            ("eval_src", eval_src_val),
            ("eval_trg", eval_trg_val),
            ("ifpgh", eval_src_int),
            ("iperiod", iperiod),
            ("use_periodic", int(bool(iperiod))),
            ("eval_path", eval_path_val),
            ("gpu_device_id", int(gpu_device_id)),
        ):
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

    return SimpleNamespace(
        n_dim=dim,
        ndim=dim,
        eps=eps,
        kernel=kernel_val,
        ikernel=ikernel,
        fparam=lam,
        beta=lam,
        pgh_src=eval_src_val,
        pgh_trg=eval_trg_val,
        eval_src=eval_src_val,
        eval_trg=eval_trg_val,
        n_per_leaf=80,
        iperiod=iperiod,
        use_periodic=int(bool(iperiod)),
        eval_path=eval_path_val,
        gpu_device_id=int(gpu_device_id),
    )


def _get_mpi_comm() -> Any:
    """Return ``None`` (official Flatiron ``dmk`` self-communicator mode).

    The upstream ``dmk.pdmk`` ctypes wrapper expects an integer MPI handle or
    ``None`` (never an ``mpi4py.MPI.Comm`` object directly). Single-rank
    Volumential calls therefore use the documented ``None`` self-communicator.
    """
    return None


def _rescale_to_unit_box(
    sources: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Map ``sources (dim, N)`` into ``[0, 1)^dim`` returning ``(scaled, origin, L)``.

    Uses a zero-copy fast path (``scale_L = 1.0``) when all coordinates already
    satisfy ``0 <= x < 1``.
    """
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    x_min = np.min(sources, axis=1)
    x_max = np.max(sources, axis=1)
    if bool(np.all(x_min >= 0.0)) and bool(np.all(x_max < 1.0)):
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    extents = x_max - x_min
    span = float(np.max(extents))
    scale_l = max(span, 1e-12) * (1.0 + 1e-4)
    pad = 0.5 * (scale_l - extents)
    origin = x_min - pad
    # Subtract x_min before adding pad so large shared coordinate offsets
    # (e.g. ~2**52) do not absorb pad via floating-point rounding.
    src_scaled = np.asfortranarray(
        ((sources - x_min[:, None]) + pad[:, None]) / scale_l,
        dtype=np.float64,
    )
    return src_scaled, origin, scale_l


def _wrap_periodic_unit_box(
    sources: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Wrap periodic ``sources (dim, N)`` modulo 1 into ``[0, 1)^dim``."""
    dim, n_src = sources.shape
    if n_src == 0:
        return sources, np.zeros(dim, dtype=np.float64), 1.0
    wrapped = np.mod(sources, 1.0)
    # Clamp tiny negative values where np.mod(x, 1.0) rounds to 1.0.
    wrapped = np.where(wrapped >= 1.0, 0.0, wrapped)
    return (
        np.asfortranarray(wrapped, dtype=np.float64),
        np.zeros(dim, dtype=np.float64),
        1.0,
    )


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
    s = float(backend_scale)
    ell = float(scale_l)
    if ell == 1.0:
        pot_out = s * pot_raw
        grad_out = None if grad_raw is None else (s * grad_raw)
        return pot_out, grad_out

    if kernel_name == "laplace":
        if dim == 2:
            log_shift = math.log(ell) / (2.0 * math.pi)
            pot_out = s * pot_raw - log_shift * (float(np.sum(charges)) - charges)
            grad_out = None if grad_raw is None else ((s / ell) * grad_raw)
            return pot_out, grad_out
        pot_out = (s / ell) * pot_raw
        grad_out = None if grad_raw is None else ((s / (ell * ell)) * grad_raw)
        return pot_out, grad_out

    if kernel_name == "yukawa":
        if dim == 2:
            pot_out = s * pot_raw
            grad_out = None if grad_raw is None else ((s / ell) * grad_raw)
            return pot_out, grad_out
        pot_out = (s / ell) * pot_raw
        grad_out = None if grad_raw is None else ((s / (ell * ell)) * grad_raw)
        return pot_out, grad_out

    if kernel_name == "sqrt_laplace":
        if dim == 2:
            pot_out = (s / ell) * pot_raw
            grad_out = None if grad_raw is None else ((s / (ell * ell)) * grad_raw)
            return pot_out, grad_out
        pot_out = (s / (ell * ell)) * pot_raw
        grad_out = None if grad_raw is None else ((s / (ell**3)) * grad_raw)
        return pot_out, grad_out

    if kernel_name == "stokeslet":
        return (s / ell) * pot_raw, None

    if kernel_name == "stresslet":
        return (s / (ell * ell)) * pot_raw, None

    if kernel_name == "laplace_dipole":
        pot_out = (s / (ell * ell)) * pot_raw
        grad_out = None if grad_raw is None else ((s / (ell**3)) * grad_raw)
        return pot_out, grad_out

    raise ValueError(f"Unsupported pydmk kernel {kernel_name!r}")


def _validate_pydmk_table_provenance(
    tables: list[Any],
    kernel_name: str,
    *,
    lam: float | None = None,
) -> None:
    """Verify every near-field table matches *(kernel_name, lam)*."""
    expected_families = {
        "laplace": "Laplace",
        "yukawa": "Yukawa",
    }
    expected_family = expected_families.get(kernel_name)

    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if tbl_dtype.kind == "c":
            raise ValueError(
                f"near_field_table[{idx}] has complex dtype {tbl_dtype} for "
                f"real pydmk kernel {kernel_name!r}"
            )

        tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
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
        pot = np.asarray(res.pot, dtype=np.float64)
        grad = np.asarray(res.grad, dtype=np.float64)
    elif isinstance(res, dict) and "pot" in res and "grad" in res:
        pot = np.asarray(res["pot"], dtype=np.float64)
        grad = np.asarray(res["grad"], dtype=np.float64)
    elif isinstance(res, tuple) and len(res) == 2:
        pot = np.asarray(res[0], dtype=np.float64)
        grad = np.asarray(res[1], dtype=np.float64)
    else:
        raise ValueError(
            "pydmk backend with ifgrad=True must return both 'pot' and 'grad'"
        )
    if pot.shape != (n_src,):
        raise ValueError(
            f"pydmk backend returned pot shape {pot.shape}, expected {(n_src,)}"
        )
    if grad.shape == (dim, n_src):
        grad = np.ascontiguousarray(grad, dtype=np.float64)
    elif grad.shape == (n_src, dim):
        grad = np.ascontiguousarray(grad.T, dtype=np.float64)
    else:
        raise ValueError(
            f"pydmk backend returned grad shape {grad.shape}, expected {(dim, n_src)}"
        )
    return pot, grad


def _prepare_charges_and_normals(
    kernel_name: str,
    dim: int,
    n_src: int,
    charges: np.ndarray,
    normals: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and pack *charges* and *normals* for Flatiron ``dmk`` 1.0.0.

    Returns ``(chg_logical, chg_interleaved, normal_interleaved)``.
    """
    chg = np.asarray(charges, dtype=np.float64)
    if kernel_name in _SCALAR_KERNELS:
        if chg.shape != (n_src,):
            raise ValueError(
                f"charges must have shape {(n_src,)}, got {chg.shape}"
            )
        if normals is not None:
            raise ValueError(
                f"normals is only supported for 'stresslet', not {kernel_name!r}"
            )
        chg_c = np.ascontiguousarray(chg, dtype=np.float64)
        return chg_c, chg_c, None

    if chg.shape != (dim, n_src):
        raise ValueError(
            f"charges for {kernel_name!r} must have shape {(dim, n_src)}, "
            f"got {chg.shape}"
        )
    chg_c = np.ascontiguousarray(chg.T, dtype=np.float64).ravel()
    if kernel_name == "stresslet":
        if normals is None:
            raise ValueError("normals of shape (3, N) is required for 'stresslet'")
        nrm = np.asarray(normals, dtype=np.float64)
        if nrm.shape != (dim, n_src):
            raise ValueError(
                f"normals for 'stresslet' must have shape {(dim, n_src)}, "
                f"got {nrm.shape}"
            )
        nrm_c = np.ascontiguousarray(nrm.T, dtype=np.float64).ravel()
        return chg, chg_c, nrm_c

    if normals is not None:
        raise ValueError(
            f"normals is only supported for 'stresslet', not {kernel_name!r}"
        )
    return chg, chg_c, None


def _safe_destroy_tree(
    destroy_fn: Callable[[Any], Any], handle_box: list[Any]
) -> None:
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
            self,
            _safe_destroy_tree,
            tree_api["pdmk_tree_destroy"],
            self._handle_box,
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
                _safe_destroy_tree(
                    self._tree_api["pdmk_tree_destroy"], self._handle_box
                )

    def __enter__(self) -> PersistentPDMKTree:
        """Enter context manager returning *self*."""
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Destroy the persistent tree on context-manager exit."""
        _ = exc_type, exc, tb
        self.close()

    def _eval_raw(
        self, charges: np.ndarray, normals: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        chg_logical, chg_c, nrm_c = _prepare_charges_and_normals(
            self.kernel_name, self.dim, self.n_src, charges, normals
        )
        if self.kernel_name in _VELOCITY_KERNELS:
            out_dim = self.dim
        elif self.ifgrad:
            out_dim = 1 + self.dim
        else:
            out_dim = 1

        pot_src = np.zeros(out_dim * self.n_src, dtype=np.float64)
        with self._lock:
            handle = self._handle_box[0]
            if handle is None:
                raise RuntimeError("PersistentPDMKTree has already been closed")

            rc_upd = self._tree_api["pdmk_tree_update_charges"](
                handle, chg_c, nrm_c
            )
            if isinstance(rc_upd, (int, np.integer)) and int(rc_upd) != 0:
                raise RuntimeError(
                    f"pdmk_tree_update_charges failed with nonzero status {rc_upd}"
                )

            rc_eval = self._tree_api["pdmk_tree_eval"](handle, pot_src, None)
            if isinstance(rc_eval, (int, np.integer)) and int(rc_eval) != 0:
                raise RuntimeError(
                    f"pdmk_tree_eval failed with nonzero status {rc_eval}"
                )

        if self.kernel_name in _VELOCITY_KERNELS:
            vel_raw = np.ascontiguousarray(
                pot_src.reshape(self.n_src, self.dim).T, dtype=np.float64
            )
            return chg_logical, vel_raw, None
        if self.ifgrad:
            packed = pot_src.reshape(self.n_src, 1 + self.dim)
            pot_raw = np.ascontiguousarray(packed[:, 0], dtype=np.float64)
            grad_raw = np.ascontiguousarray(packed[:, 1:].T, dtype=np.float64)
            return chg_logical, pot_raw, grad_raw
        return chg_logical, pot_src, None

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update charges and evaluate the potential (or velocity) on the tree."""
        chg_logical, pot_raw, grad_raw = self._eval_raw(charges, normals)
        pot_out, _ = _postscale_pydmk_output(
            kernel_name=self.kernel_name,
            dim=self.dim,
            backend_scale=self.backend_scale,
            scale_l=self.scale_l,
            charges=chg_logical,
            pot_raw=pot_raw,
            grad_raw=grad_raw,
        )
        return pot_out

    def evaluate_with_grad(
        self,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update charges and return ``(pot, grad)`` on a gradient-enabled tree."""
        if not self.ifgrad:
            raise ValueError(
                "evaluate_with_grad requires a tree created with ifgrad=True"
            )
        chg_logical, pot_raw, grad_raw = self._eval_raw(charges, normals)
        assert grad_raw is not None
        pot_out, grad_out = _postscale_pydmk_output(
            kernel_name=self.kernel_name,
            dim=self.dim,
            backend_scale=self.backend_scale,
            scale_l=self.scale_l,
            charges=chg_logical,
            pot_raw=pot_raw,
            grad_raw=grad_raw,
        )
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

    Parameters
    ----------
    kernel:
        One of ``"yukawa"``, ``"laplace"``, ``"sqrt_laplace"``,
        ``"stokeslet"``, ``"stresslet"``, ``"laplace_dipole"``, or a matching
        :mod:`volumential.dmk.kernels` / :mod:`sumpy.kernel` object.
    dim:
        Spatial dimension (2 or 3); inferred when *kernel* carries ``.dim`` or
        is a 3D-only kernel.
    eps:
        Requested DMK accuracy (default ``1e-9``).
    lam:
        Yukawa screening parameter :math:`\\lambda > 0` (required for Yukawa).
    iperiod:
        Periodicity flag passed to ``pdmk`` (``0`` for free space).
    eval_path:
        Execution path for official ``dmk`` 1.0.0: ``"cpu"`` (default) or
        ``"gpu"`` (requires 3D free-space scalar kernel).
    gpu_device_id:
        CUDA device index when ``eval_path="gpu"`` (default ``0``).
    ifgrad:
        If ``True``, request ``EvalType.POTENTIAL_GRAD`` by default.
    reuse_tree:
        If ``True`` (default), expose persistent tree reuse when the loaded
        ``dmk`` module (or *tree_api*) provides ``pdmk_tree_*``.
    rescale_to_unit_box:
        ``"auto"`` (default: enabled for official ``dmk`` 1.0.0 signatures,
        disabled for legacy custom callables), ``True``, or ``False``.
    backend:
        Optional callable overriding ``dmk.pdmk`` / ``pydmk.pdmk``.
    bdmk_backend:
        Optional callable overriding ``pydmk.bdmk`` for box-source evaluation.
    tree_api:
        Optional module, namespace, or mapping providing
        ``pdmk_tree_create``, ``pdmk_tree_update_charges``, ``pdmk_tree_eval``,
        and ``pdmk_tree_destroy``.
    backend_scale:
        Multiplicative normalization mapping *backend* output to Volumential's
        physical Green's function (``"auto"`` calibrates via a two-point probe).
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
            raise ValueError(
                f"eval_path must be 'cpu' or 'gpu', got {eval_path!r}"
            )
        if int(gpu_device_id) < 0:
            raise ValueError(
                f"gpu_device_id must be >= 0, got {gpu_device_id!r}"
            )
        if kernel_name in _VELOCITY_KERNELS and ifgrad:
            raise ValueError(
                f"ifgrad=True is not supported for velocity kernel {kernel_name!r}"
            )
        if int(iperiod) != 0 and kernel_name not in _SCALAR_KERNELS:
            raise ValueError(
                f"periodic mode (iperiod={iperiod}) is only supported for scalar "
                f"kernels, not {kernel_name!r}"
            )
        if eval_path_norm == "gpu":
            if k_dim != 3:
                raise ValueError(
                    f"eval_path='gpu' is only supported in 3D, got dim={k_dim}"
                )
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
                "rescale_to_unit_box must be 'auto', True, or False, "
                f"got {rescale_to_unit_box!r}"
            )

        if tree_api is not None:
            resolved_tree_api = _extract_tree_api(tree_api)
            if resolved_tree_api is None:
                raise ValueError(
                    "tree_api must expose callables "
                    f"{', '.join(_TREE_API_NAMES)}"
                )
            self._tree_api: dict[str, Callable[..., Any]] | None = resolved_tree_api
            self._tree_api_injected = True
        else:
            mod = sys.modules.get(getattr(self._pdmk, "__module__", ""))
            self._tree_api = _extract_tree_api(mod)
            self._tree_api_injected = False

        if backend_scale == "auto":
            self.backend_scale = self._calibrate_backend_scale()
        elif isinstance(backend_scale, (int, float, np.number)):
            self.backend_scale = float(backend_scale)
        else:
            raise ValueError(
                f"backend_scale must be 'auto' or a float, got {backend_scale!r}"
            )

    @property
    def has_tree_api(self) -> bool:
        """Return ``True`` when the persistent ``pdmk_tree_*`` API is available."""
        return self._tree_api is not None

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

        if self._is_official:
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
            comm = _get_mpi_comm()
            # Upstream dmk.pdmk passes r_src through ctypes.from_buffer, which
            # requires a C-contiguous interleaved (n_src * dim,) float64 buffer.
            r_src_c = np.ascontiguousarray(sources.T, dtype=np.float64).ravel()
            if self.kernel_name in _VELOCITY_KERNELS:
                out_dim = self.dim
            elif ifgrad:
                out_dim = 1 + self.dim
            else:
                out_dim = 1
            pot_src = np.zeros(out_dim * n_src, dtype=np.float64)
            r_trg = np.empty(0, dtype=np.float64)
            pot_trg = np.empty(0, dtype=np.float64)
            res = self._pdmk(
                comm,
                params,
                n_src,
                r_src_c,
                chg_c,
                nrm_c,
                0,
                r_trg,
                pot_src,
                pot_trg,
            )
            if res is None:
                raw_out = pot_src
            elif isinstance(res, (int, np.integer)):
                if int(res) != 0:
                    raise RuntimeError(
                        f"dmk.pdmk failed with nonzero status {res}"
                    )
                raw_out = pot_src
            else:
                raw_out = _extract_pydmk_pot(res)

            if self.kernel_name in _VELOCITY_KERNELS:
                if raw_out.shape == (self.dim, n_src):
                    return np.ascontiguousarray(raw_out, dtype=np.float64), None
                if raw_out.size != self.dim * n_src:
                    raise ValueError(
                        f"pydmk backend returned size {raw_out.size}, "
                        f"expected {self.dim * n_src}"
                    )
                vel = np.ascontiguousarray(
                    raw_out.reshape(n_src, self.dim).T, dtype=np.float64
                )
                return vel, None

            if ifgrad:
                if raw_out.size != (1 + self.dim) * n_src:
                    raise ValueError(
                        f"pydmk backend returned size {raw_out.size}, "
                        f"expected {(1 + self.dim) * n_src}"
                    )
                packed = raw_out.reshape(n_src, 1 + self.dim)
                pot = np.ascontiguousarray(packed[:, 0], dtype=np.float64)
                grad = np.ascontiguousarray(packed[:, 1:].T, dtype=np.float64)
                return pot, grad

            if raw_out.shape != (n_src,):
                raise ValueError(
                    f"pydmk backend returned shape {raw_out.shape}, "
                    f"expected {(n_src,)}"
                )
            return raw_out, None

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
            accepts_iperiod = False
            accepts_ifpgh = ifgrad
            accepts_normals = normals is not None
            try:
                sig = inspect.signature(self._pdmk)
                has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in sig.parameters.values()
                )
                accepts_iperiod = "iperiod" in sig.parameters or has_varkw
                accepts_ifpgh = "ifpgh" in sig.parameters or has_varkw
                accepts_normals = "normals" in sig.parameters or has_varkw
            except (TypeError, ValueError):
                pass

            if self.iperiod != 0 and not accepts_iperiod:
                raise ValueError(
                    f"pydmk backend {self._pdmk!r} does not accept 'iperiod', "
                    f"so non-zero iperiod={self.iperiod} cannot be honored"
                ) from None
            if ifgrad and not accepts_ifpgh:
                raise ValueError(
                    f"pydmk backend {self._pdmk!r} does not accept 'ifpgh', "
                    "so ifgrad=True cannot be honored"
                ) from None
            if normals is not None and not accepts_normals:
                raise ValueError(
                    f"pydmk backend {self._pdmk!r} does not accept 'normals'"
                ) from None

            pos_kw: dict[str, Any] = {
                "ikernel": self.ikernel,
                "eps": self.eps,
            }
            if accepts_iperiod:
                pos_kw["iperiod"] = self.iperiod
            if lam_use is not None:
                pos_kw["beta"] = lam_use
            if accepts_ifpgh:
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
        expected_shape = (
            (self.dim, n_src) if self.kernel_name in _VELOCITY_KERNELS else (n_src,)
        )
        if pot.shape != expected_shape:
            raise ValueError(
                f"pydmk backend returned shape {pot.shape}, "
                f"expected {expected_shape}"
            )
        return pot, None

    def _calibrate_backend_scale(self) -> float:
        # Keep both probe points strictly inside (0, 1)^dim (as required by
        # Flatiron's official dmk.pdmk binding) and away from r = 1 where
        # 2D Laplace -log(r)/(2*pi) vanishes.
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
                pts,
                np.array([1.0, 0.0], dtype=np.float64),
                lam=self.lam,
                ifgrad=self.ifgrad,
            )
            measured = float(out[1])
            ref = float(
                _eval_pydmk_green(self.kernel_name, self.dim, dx, lam=self.lam)[0]
            )
        elif self.kernel_name == "stokeslet":
            chg = np.zeros((3, 2), dtype=np.float64)
            chg[0, 0] = 1.0
            out, _ = self._call_pdmk_raw(pts, chg, ifgrad=False)
            measured = float(out[0, 1])
            # Physical 3D Stokeslet G_xx(r, 0, 0) = (1/(8*pi)) * (1/r + r^2/r^3)
            ref = 1.0 / (4.0 * math.pi * r_probe)
        elif self.kernel_name == "stresslet":
            chg = np.zeros((3, 2), dtype=np.float64)
            nrm = np.zeros((3, 2), dtype=np.float64)
            chg[0, 0] = 1.0
            nrm[0, 0] = 1.0
            out, _ = self._call_pdmk_raw(pts, chg, normals=nrm, ifgrad=False)
            measured = float(out[0, 1])
            # Physical 3D Stresslet: -(3/(4*pi)) * (dx.q)(dx.n) dx_x / r^5
            ref = -3.0 / (4.0 * math.pi * r_probe * r_probe)
        elif self.kernel_name == "laplace_dipole":
            chg = np.zeros((3, 2), dtype=np.float64)
            chg[0, 0] = 1.0
            out, _ = self._call_pdmk_raw(pts, chg, ifgrad=self.ifgrad)
            measured = float(out[1])
            # Physical 3D Laplace dipole: (dx . mu) / (4*pi*r^3)
            ref = 1.0 / (4.0 * math.pi * r_probe * r_probe)
        else:
            raise ValueError(f"Unsupported pydmk kernel {self.kernel_name!r}")

        if not math.isfinite(measured) or abs(measured) == 0.0:
            raise RuntimeError(
                f"pydmk probe for {self.dim}D {self.kernel_name} returned "
                f"invalid value {measured!r}"
            )
        return ref / measured

    def _prepare_sources(
        self, sources: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, float | None]:
        src = np.asarray(sources, dtype=np.float64)
        if src.ndim != 2 or src.shape[0] != self.dim:
            raise ValueError(
                f"sources must have shape ({self.dim}, N), got {src.shape}"
            )
        if self.rescale_to_unit_box:
            if self.iperiod != 0:
                src_use, origin, scale_l = _wrap_periodic_unit_box(src)
            else:
                src_use, origin, scale_l = _rescale_to_unit_box(src)
        else:
            src_use = np.asfortranarray(src, dtype=np.float64)
            origin = np.zeros(self.dim, dtype=np.float64)
            scale_l = 1.0
        lam_eff = (
            self.lam * scale_l
            if self.kernel_name == "yukawa" and self.lam is not None
            else self.lam
        )
        return src_use, origin, scale_l, lam_eff

    def create_tree(
        self,
        sources: np.ndarray,
        *,
        ifgrad: bool | None = None,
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
                f"ifgrad=True is not supported for velocity kernel "
                f"{self.kernel_name!r}"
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
        comm = _get_mpi_comm()
        r_src_c = np.ascontiguousarray(src_use.T, dtype=np.float64).ravel()
        chg_len = n_src if self.kernel_name in _SCALAR_KERNELS else self.dim * n_src
        init_chg = np.zeros(chg_len, dtype=np.float64)
        init_nrm = (
            np.zeros(self.dim * n_src, dtype=np.float64)
            if self.kernel_name == "stresslet"
            else None
        )
        handle = self._tree_api["pdmk_tree_create"](
            comm, params, n_src, r_src_c, init_chg, init_nrm, 0, None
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

    def evaluate(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        *,
        normals: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate punctured particle potential/velocity at *sources* ``(dim, N)``."""
        src_use, _, scale_l, lam_eff = self._prepare_sources(sources)
        n_src = int(src_use.shape[1])
        chg_logical, _, _ = _prepare_charges_and_normals(
            self.kernel_name, self.dim, n_src, charges, normals
        )
        pot_raw, grad_raw = self._call_pdmk_raw(
            src_use,
            charges,
            normals=normals,
            lam=lam_eff,
            ifgrad=self.ifgrad,
        )
        pot_out, _ = _postscale_pydmk_output(
            kernel_name=self.kernel_name,
            dim=self.dim,
            backend_scale=self.backend_scale,
            scale_l=scale_l,
            charges=chg_logical,
            pot_raw=pot_raw,
            grad_raw=grad_raw,
        )
        return pot_out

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
                f"evaluate_with_grad is not supported for velocity kernel "
                f"{self.kernel_name!r}"
            )
        src_use, _, scale_l, lam_eff = self._prepare_sources(sources)
        n_src = int(src_use.shape[1])
        chg_logical, _, _ = _prepare_charges_and_normals(
            self.kernel_name, self.dim, n_src, charges, normals
        )
        pot_raw, grad_raw = self._call_pdmk_raw(
            src_use,
            charges,
            normals=normals,
            lam=lam_eff,
            ifgrad=True,
        )
        assert grad_raw is not None
        pot_out, grad_out = _postscale_pydmk_output(
            kernel_name=self.kernel_name,
            dim=self.dim,
            backend_scale=self.backend_scale,
            scale_l=scale_l,
            charges=chg_logical,
            pot_raw=pot_raw,
            grad_raw=grad_raw,
        )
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
        kernel_name, k_dim, lam_val = _normalize_pydmk_kernel(
            kernel, inferred_dim, lam
        )
        if kernel_name not in _SCALAR_KERNELS:
            raise ValueError(
                "PyDMKVolumeSolver supports scalar kernels "
                f"('laplace', 'yukawa', 'sqrt_laplace'), got {kernel_name!r}"
            )
        if k_dim != int(tree.dimensions):
            raise ValueError(
                f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})"
            )
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError(
                "PyDMKVolumeSolver requires a coincident tree "
                "(sources_are_targets=True)"
            )

        self.queue = queue
        self.tree = tree
        self.trav = trav
        self.dim = k_dim
        self.kernel_name = kernel_name
        self.lam = lam_val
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
            np.stack(
                [
                    _to_host(tree.sources[a], queue).astype(np.float64)
                    for a in range(k_dim)
                ],
                axis=0,
            )
        )
        if getattr(tree, "user_source_ids", None) is not None:
            self.user_source_ids = _to_host(tree.user_source_ids, queue).astype(
                np.int64
            )
        else:
            self.user_source_ids = np.arange(self.n_pts, dtype=np.int64)
        if getattr(tree, "sorted_target_ids", None) is not None:
            self.sorted_target_ids = _to_host(
                tree.sorted_target_ids, queue
            ).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv

        tables = _normalize_table_list(near_field_table)
        _validate_pydmk_table_provenance(tables, kernel_name, lam=lam_val)

        if kernel_name == "laplace":
            scale_rule = "log_const" if k_dim == 2 else "homogeneous"
            scaling_power = 2.0
            log_coeff = (-0.5 / math.pi) if k_dim == 2 else 0.0
        elif kernel_name == "sqrt_laplace":
            scale_rule = "homogeneous"
            scaling_power = 1.0
            log_coeff = 0.0
        else:
            scale_rule = "none"
            scaling_power = 0.0
            log_coeff = 0.0

        self._list1_corr = FusedPointQuadList1Correction(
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

        self._persistent_tree: PersistentPDMKTree | None = None
        if self.reuse_tree and self.particle_solver.has_tree_api:
            self._persistent_tree = self.particle_solver.create_tree(
                self.sources_tree, ifgrad=self.ifgrad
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
        density: np.ndarray | cla.Array,
        weights: np.ndarray | cla.Array | None = None,
        *,
        in_tree_order: bool = False,
        return_device: bool = False,
    ) -> np.ndarray | cla.Array:
        """Evaluate the volume potential for *density* on the boxtree nodes."""
        queue = self.queue
        f_host = _to_host(density, queue).astype(np.float64, copy=False)
        if f_host.shape != (self.n_pts,):
            raise ValueError(
                f"density must have shape {(self.n_pts,)}, got {f_host.shape}"
            )
        f_tree = f_host if in_tree_order else f_host[self.user_source_ids]

        if weights is None:
            w_tree = self.q_weights_tree
        else:
            w_host = _to_host(weights, queue).astype(np.float64, copy=False)
            if w_host.shape != (self.n_pts,):
                raise ValueError(
                    f"weights must have shape {(self.n_pts,)}, got {w_host.shape}"
                )
            w_tree = w_host if in_tree_order else w_host[self.user_source_ids]
            if not np.allclose(w_tree, self.q_weights_tree, rtol=1e-12, atol=1e-13):
                raise ValueError(
                    "Explicit weights must match the canonical leaf Gauss-Legendre "
                    "quadrature weights used by FusedPointQuadList1Correction "
                    "(within rtol=1e-12, atol=1e-13)."
                )

        weighted = f_tree * w_tree
        if self._persistent_tree is not None and not self._persistent_tree.is_closed:
            u_pt = self._persistent_tree.evaluate(weighted)
        else:
            u_pt = self.particle_solver.evaluate(self.sources_tree, weighted)

        out_dev = cla.to_device(
            queue, np.ascontiguousarray(u_pt, dtype=np.float64)
        )
        f_dev = cla.to_device(
            queue, np.ascontiguousarray(f_tree, dtype=np.float64)
        )
        evt = self._list1_corr.accumulate(f_dev, out_dev, queue=queue)
        evt.wait()
        if in_tree_order and return_device:
            return out_dev
        out_tree = out_dev.get(queue)
        out_final = out_tree if in_tree_order else out_tree[self.sorted_target_ids]
        return (
            cla.to_device(queue, np.ascontiguousarray(out_final))
            if return_device
            else out_final
        )


def make_pydmk_volume_solver(
    queue: cl.CommandQueue,
    tree: Any,
    trav: Any,
    kernel: Any,
    near_field_table: Any,
    **kwargs: Any,
) -> PyDMKVolumeSolver:
    """Factory constructing a configured :class:`PyDMKVolumeSolver`."""
    return PyDMKVolumeSolver(
        queue,
        tree,
        trav,
        kernel,
        near_field_table,
        **kwargs,
    )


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
    density: np.ndarray | cla.Array,
    *,
    weights: np.ndarray | cla.Array | None = None,
    n_warmup: int = 1,
    n_runs: int = 3,
) -> DMKComparisonResult:
    """Benchmark and cross-check Volumential's DMK solver against ``pdmk``.

    Supports both:

    * **Volume DMK** comparison: *volumential_solver* from
      :func:`~volumential.dmk.volume_list1.make_volume_dmk_solver` against
      :class:`PyDMKVolumeSolver` (passing *density* and optional *weights*).
    * **Point-particle DMK** comparison: *volumential_solver*
      (:class:`~volumential.dmk.solver.DMKBoxTreeSolver`) against
      :class:`PyDMKParticleSolver` (passing *density* as particle charges).
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be >= 1, got {n_runs}")
    if n_warmup < 0:
        raise ValueError(f"n_warmup must be >= 0, got {n_warmup}")

    queue = getattr(volumential_solver, "queue", None)
    f_host = _to_host(density, queue).astype(np.float64, copy=False)
    w_host = (
        None
        if weights is None
        else _to_host(weights, queue).astype(np.float64, copy=False)
    )

    if isinstance(pydmk_solver, PyDMKVolumeSolver):
        w_use_vol = (
            w_host
            if w_host is not None
            else pydmk_solver.q_weights_tree[pydmk_solver.sorted_target_ids]
        )
        src_tree: np.ndarray | None = None
        chg_tree: np.ndarray | None = None
        s_ids: np.ndarray | None = None
    else:
        w_use_vol = None
        tree = volumential_solver.tree
        src_tree = np.asfortranarray(
            np.stack(
                [
                    _to_host(tree.sources[a], queue).astype(np.float64)
                    for a in range(pydmk_solver.dim)
                ],
                axis=0,
            )
        )
        u_ids = getattr(volumential_solver, "user_source_ids_host", None)
        s_ids = getattr(volumential_solver, "sorted_target_ids_host", None)
        chg_tree = f_host[u_ids] if u_ids is not None else f_host

    def _run_volumential() -> np.ndarray:
        if isinstance(pydmk_solver, PyDMKVolumeSolver):
            res = volumential_solver.evaluate(f_host, q_weights=w_use_vol)
        else:
            res = volumential_solver.evaluate(f_host)
        if queue is not None:
            queue.finish()
        return _to_host(res, queue).astype(np.float64, copy=False)

    def _run_pydmk() -> np.ndarray:
        if isinstance(pydmk_solver, PyDMKVolumeSolver):
            return np.asarray(
                pydmk_solver.evaluate(f_host, weights=w_host), dtype=np.float64
            )
        assert src_tree is not None and chg_tree is not None
        pot_tree = pydmk_solver.evaluate(src_tree, chg_tree)
        return pot_tree[s_ids] if s_ids is not None else pot_tree

    for _ in range(n_warmup):
        _run_volumential()
        _run_pydmk()

    vol_times: list[float] = []
    pydmk_times: list[float] = []
    vol_pot: np.ndarray | None = None
    pydmk_pot: np.ndarray | None = None

    for _ in range(n_runs):
        t0 = time.perf_counter()
        vol_pot = _run_volumential()
        vol_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        pydmk_pot = _run_pydmk()
        pydmk_times.append(time.perf_counter() - t1)

    assert vol_pot is not None and pydmk_pot is not None
    diff = vol_pot - pydmk_pot
    rel_l2 = float(
        np.linalg.norm(diff) / max(float(np.linalg.norm(pydmk_pot)), 1e-30)
    )
    rel_linf = float(
        np.max(np.abs(diff)) / max(float(np.max(np.abs(pydmk_pot))), 1e-30)
    )
    vol_med = float(np.median(vol_times))
    pydmk_med = float(np.median(pydmk_times))
    speedup = pydmk_med / vol_med if vol_med > 0.0 else float("inf")

    return DMKComparisonResult(
        volumential_time_s=vol_med,
        pydmk_time_s=pydmk_med,
        speedup=speedup,
        rel_l2_error=rel_l2,
        rel_linf_error=rel_linf,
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
