# SPDX-License-Identifier: MIT
"""Backend configuration constants, array-context creation, and kernel helpers."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from arraycontext import PyOpenCLArrayContext

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import create_fp64_context, device_supports_fp64


if TYPE_CHECKING:
    from sumpy.kernel import Kernel

logger = logging.getLogger(__name__)
_DEFAULT_DMK_EPS = 1e-9
_FMM_ORDER_BACKENDS = frozenset({"auto", "sumpy", "fmmlib"})
_DMK_EPS_BACKENDS = frozenset({
    "dmk", "box_dmk", "flatiron", "pydmk", "flatiron_pdmk", "flatiron_bdmk", "bdmk",
})
_SUPPORTED_BACKENDS = _FMM_ORDER_BACKENDS | _DMK_EPS_BACKENDS
_SUMPY_EK = frozenset({"expansion_factory", "list1_extra_kwargs",
                       "list4_upsampling", "list4_precompute", "potential_kind"})
_PYDMK_EK = frozenset({"eval_path", "gpu_device_id", "reuse_tree", "tree_api",
                       "rescale_to_unit_box", "backend", "backend_scale"})
_BDMK_EK = frozenset({"lib_path", "backend", "backend_scale", "ipoly"})
_BACKEND_EXTRA_KWARGS: dict[str, frozenset[str]] = {
    "auto": _SUMPY_EK, "sumpy": _SUMPY_EK,
    "fmmlib": frozenset({"expansion_factory"}),
    "flatiron": frozenset({"backend", "backend_scale"}), "dmk": frozenset(),
    "box_dmk": frozenset(), "pydmk": _PYDMK_EK, "flatiron_pdmk": _PYDMK_EK,
    "flatiron_bdmk": _BDMK_EK, "bdmk": _BDMK_EK,
}
_AXIS_SUFFIXES = ("Dx", "Dy", "Dz")

def _extract_real_kernel_param(sargs, pname: str, err: str,
                               real_desc: str = "real positive") -> float:
    if pname not in sargs:
        raise ValueError(f"Missing kernel argument {pname!r} for {err}")
    v = sargs[pname]
    if isinstance(v, (complex, np.complexfloating)):
        if abs(v.imag) > 1e-14 * max(1.0, abs(v.real)):
            raise ValueError(f"{err} requires {real_desc} {pname}, got {v!r}")
        return float(v.real)
    return float(v)

def _extract_windowed_parameter(sargs, pname: str, fam: str) -> float | complex:
    err, v = f"Windowed RKE {fam} table assembly", sargs.get(pname)
    if (fam == "Helmholtz" and isinstance(v, (complex, np.complexfloating))
            and abs(v.imag) > 1e-14 * max(1.0, abs(v.real))):
        if v.imag < 0.0:
            raise ValueError(
                f"{err} requires a wavenumber {pname} whose "
                f"imaginary part is not negative, got {v!r}"
            )
        return complex(v)
    return _extract_real_kernel_param(sargs, pname, err)

def _default_table_cache_dir() -> str:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = os.path.expanduser(xdg) if xdg else os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    prim = os.path.join(base, "volumential")
    try:
        os.makedirs(prim, exist_ok=True)
        if os.access(prim, os.W_OK | os.X_OK):
            return prim
    except OSError:
        pass
    sfx = f"volumential-{os.getuid()}" if hasattr(os, "getuid") else "volumential"
    fb = os.path.join(tempfile.gettempdir(), sfx)
    os.makedirs(fb, exist_ok=True)
    return fb

def create_array_context(
    queue: cl.CommandQueue | None = None, *, profiling: bool = False
) -> PyOpenCLArrayContext:
    """Create a :mod:`pytential` ``PyOpenCLArrayContext`` on an fp64 CL device."""
    from pytential.array_context import (
        PyOpenCLArrayContext as PytentialPyOpenCLArrayContext,
    )

    pe = cl.command_queue_properties.PROFILING_ENABLE
    if queue is None:
        props = pe if profiling else 0
        queue = cl.CommandQueue(create_fp64_context(), properties=props)  # pyright: ignore[reportArgumentType]
    else:
        if not device_supports_fp64(queue.device):
            dn = getattr(queue.device, "name", repr(queue.device))
            raise RuntimeError(f"create_array_context requires fp64; {dn!r}")
        if profiling and not (queue.properties & pe):
            raise ValueError("profiling=True requires PROFILING_ENABLE on queue")
    return PytentialPyOpenCLArrayContext(queue)

def _scalar_kernel_arg_value(val: Any) -> Any:
    a = val.get() if isinstance(val, cla.Array) else val
    if isinstance(a, np.ndarray):
        return a.item() if a.ndim == 0 or a.size == 1 else a
    return a

def _freeze_cache_key_value(val: Any) -> Hashable:
    s = _scalar_kernel_arg_value(val)
    if isinstance(s, (int, float, complex, str, bytes, bool, type(None))):
        return s
    if isinstance(s, np.generic):
        return s.item()
    if isinstance(s, np.ndarray):
        a = np.ascontiguousarray(s)
        d = hashlib.blake2b(a.tobytes(), digest_size=16).hexdigest()
        return ("ndarray", a.dtype.str, a.shape, d)
    if isinstance(s, (tuple, list)):
        return (type(s).__name__, tuple(_freeze_cache_key_value(x) for x in s))
    if isinstance(s, (frozenset, set)):
        return ("set", tuple(sorted((_freeze_cache_key_value(x) for x in s),
                                    key=repr)))
    try:
        hash(s)
    except TypeError:
        return (type(s).__name__, repr(s))
    return (type(s).__name__, s)

def _generic_table_cache_name(knl: Kernel, sargs: Mapping[str, Any]) -> str:
    base = repr(knl)
    if not sargs:
        return base
    p = ",".join(f"{k}={_freeze_cache_key_value(v)!r}"
                 for k, v in sorted(sargs.items()))
    return f"{base}[{p}]"

def _classify_sumpy_kernel(knl: Kernel) -> tuple[str | None, int, str | None]:
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        BiharmonicKernel,
        HelmholtzKernel,
        LaplaceKernel,
        YukawaKernel,
    )

    deriv, inner = None, knl
    if isinstance(inner, AxisTargetDerivative):
        deriv, inner = _AXIS_SUFFIXES[int(inner.axis)], inner.inner_kernel
    elif isinstance(inner, AxisSourceDerivative):
        deriv, inner = f"Src{_AXIS_SUFFIXES[int(inner.axis)]}", inner.inner_kernel
    for cls_t, name in ((LaplaceKernel, "Laplace"), (HelmholtzKernel, "Helmholtz"),
                        (YukawaKernel, "Yukawa"), (BiharmonicKernel, "Biharmonic")):
        if isinstance(inner, cls_t):
            return name, int(inner.dim), deriv
    return None, int(knl.dim), deriv

def _to_dmk_kernel(knl: Kernel, kernel_args: Mapping[str, Any]):
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel, YukawaKernel

    from volumential.dmk.kernels import (
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(knl, LaplaceKernel):
        return LaplaceDMKKernel(int(knl.dim))
    if isinstance(knl, HelmholtzKernel):
        kv = _scalar_kernel_arg_value(kernel_args[knl.helmholtz_k_name])
        kc = complex(kv)
        if not (math.isfinite(kc.real) and math.isfinite(kc.imag)) or kc.imag != 0.0:
            raise ValueError(
                "HelmholtzDMKKernel only supports real positive wavenumbers "
                f"(zero imaginary part); got k={kv!r}."
            )
        return HelmholtzDMKKernel(int(knl.dim), k=float(kc.real))
    if isinstance(knl, YukawaKernel):
        lam = float(np.real(_scalar_kernel_arg_value(
            kernel_args[knl.yukawa_lambda_name]
        )))
        return YukawaDMKKernel(int(knl.dim), lam=lam)
    raise ValueError(f"DMK supports Laplace/Helmholtz/Yukawa (got {knl!r}).")
