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

_SUPPORTED_BACKENDS = frozenset(
    {
        "auto",
        "sumpy",
        "fmmlib",
        "flatiron",
        "dmk",
        "box_dmk",
        "pydmk",
        "flatiron_pdmk",
        "flatiron_bdmk",
        "bdmk",
    }
)
_DEFAULT_DMK_EPS = 1e-9
_FMM_ORDER_BACKENDS = frozenset({"auto", "sumpy", "fmmlib"})
_DMK_EPS_BACKENDS = frozenset(
    {"dmk", "box_dmk", "flatiron", "pydmk", "flatiron_pdmk", "flatiron_bdmk", "bdmk"}
)
_SUMPY_EXTRA_KWARGS = frozenset(
    {
        "expansion_factory",
        "list1_extra_kwargs",
        "list4_upsampling",
        "list4_precompute",
        "potential_kind",
    }
)
_PYDMK_EXTRA_KWARGS = frozenset(
    {
        "eval_path",
        "gpu_device_id",
        "reuse_tree",
        "tree_api",
        "rescale_to_unit_box",
        "backend",
        "backend_scale",
    }
)
_BDMK_EXTRA_KWARGS = frozenset({"lib_path", "backend", "backend_scale", "ipoly"})
_BACKEND_EXTRA_KWARGS: dict[str, frozenset[str]] = {
    "auto": _SUMPY_EXTRA_KWARGS,
    "sumpy": _SUMPY_EXTRA_KWARGS,
    "fmmlib": frozenset({"expansion_factory"}),
    "flatiron": frozenset({"backend", "backend_scale"}),
    "dmk": frozenset(),
    "box_dmk": frozenset(),
    "pydmk": _PYDMK_EXTRA_KWARGS,
    "flatiron_pdmk": _PYDMK_EXTRA_KWARGS,
    "flatiron_bdmk": _BDMK_EXTRA_KWARGS,
    "bdmk": _BDMK_EXTRA_KWARGS,
}
_AXIS_SUFFIXES = ("Dx", "Dy", "Dz")


def _extract_real_kernel_param(
    scalar_args: Mapping[str, Any],
    param_name: str,
    err_prefix: str,
    real_desc: str = "real positive",
) -> float:
    """Validate and extract a real float scalar kernel parameter."""
    if param_name not in scalar_args:
        raise ValueError(f"Missing kernel argument {param_name!r} for {err_prefix}")
    val = scalar_args[param_name]
    if isinstance(val, (complex, np.complexfloating)):
        if abs(val.imag) > 1e-14 * max(1.0, abs(val.real)):
            raise ValueError(
                f"{err_prefix} requires {real_desc} {param_name}, got {val!r}"
            )
        return float(val.real)
    return float(val)


def _extract_windowed_parameter(
    scalar_args: Mapping[str, Any], param_name: str, family: str
) -> float | complex:
    """The parameter of a windowed table: real, or a wavenumber with ``Im k > 0``."""
    err_prefix = f"Windowed RKE {family} table assembly"
    val = scalar_args.get(param_name)
    if (
        family == "Helmholtz"
        and isinstance(val, (complex, np.complexfloating))
        and abs(val.imag) > 1e-14 * max(1.0, abs(val.real))
    ):
        if val.imag < 0.0:
            raise ValueError(
                f"{err_prefix} requires a wavenumber {param_name} whose imaginary "
                f"part is not negative, got {val!r}"
            )
        return complex(val)
    return _extract_real_kernel_param(scalar_args, param_name, err_prefix)


def _default_table_cache_dir() -> str:
    """Return a writable user-scoped directory for default SQLite table caches.

    Uses ``$XDG_CACHE_HOME/volumential`` (defaulting to
    ``~/.cache/volumential``) when writable, falling back to a per-UID
    subdirectory under :func:`tempfile.gettempdir` otherwise.
    """
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = (
        os.path.expanduser(xdg_cache)
        if xdg_cache
        else os.path.join(os.path.expanduser("~"), ".cache")
    )
    primary = os.path.join(base, "volumential")
    try:
        os.makedirs(primary, exist_ok=True)
        if os.access(primary, os.W_OK | os.X_OK):
            return primary
    except OSError:
        pass

    uid_suffix = (
        f"volumential-{os.getuid()}" if hasattr(os, "getuid") else "volumential"
    )
    fallback = os.path.join(tempfile.gettempdir(), uid_suffix)
    os.makedirs(fallback, exist_ok=True)
    return fallback


# {{{ ArrayContext creation helper


def create_array_context(
    queue: cl.CommandQueue | None = None,
    *,
    profiling: bool = False,
) -> PyOpenCLArrayContext:
    """Create a :mod:`pytential` :class:`~arraycontext.PyOpenCLArrayContext` on an
    fp64 OpenCL device.

    When *queue* is ``None``, creates an fp64 OpenCL context via
    ``volumential.create_fp64_context`` (honoring ``PYOPENCL_CTX``) and opens
    a command queue on it (with
    :attr:`pyopencl.command_queue_properties.PROFILING_ENABLE` when
    *profiling* is ``True``).  When an explicit *queue* is provided, its
    device is validated for fp64 support (raising :exc:`RuntimeError` if
    unsupported).

    Parameters
    ----------
    queue:
        Optional existing :class:`pyopencl.CommandQueue` on an fp64-capable
        OpenCL device.
    profiling:
        If ``True``, enable OpenCL command-queue profiling.  Raises
        :exc:`ValueError` if an explicit *queue* is passed without
        ``PROFILING_ENABLE``.

    Returns
    -------
    PyOpenCLArrayContext
        A :class:`pytential.array_context.PyOpenCLArrayContext` bound to *queue*.
    """
    from pytential.array_context import (
        PyOpenCLArrayContext as PytentialPyOpenCLArrayContext,
    )

    if queue is None:
        ctx = create_fp64_context()
        props = cl.command_queue_properties.PROFILING_ENABLE if profiling else 0
        queue = cl.CommandQueue(ctx, properties=props)  # pyright: ignore[reportArgumentType]
    else:
        if not device_supports_fp64(queue.device):
            dev_name = getattr(queue.device, "name", repr(queue.device))
            raise RuntimeError(
                "create_array_context requires an fp64-capable OpenCL device, "
                f"but queue device {dev_name!r} does not support cl_khr_fp64."
            )
        if profiling and not (
            queue.properties & cl.command_queue_properties.PROFILING_ENABLE
        ):
            raise ValueError(
                "profiling=True requires a command queue created with "
                "pyopencl.command_queue_properties.PROFILING_ENABLE"
            )
    return PytentialPyOpenCLArrayContext(queue)


# }}}


# {{{ Kernel classification helpers


def _scalar_kernel_arg_value(val: Any) -> Any:
    """Convert a scalar array/number kernel argument to a Python scalar."""
    if isinstance(val, cla.Array):
        arr = val.get()
        return arr.item() if arr.ndim == 0 or arr.size == 1 else arr
    if isinstance(val, np.ndarray):
        return val.item() if val.ndim == 0 or val.size == 1 else val
    return val


def _freeze_cache_key_value(val: Any) -> Hashable:
    """Return a deterministic hashable representation of a kernel argument."""
    scalar = _scalar_kernel_arg_value(val)
    if isinstance(scalar, (int, float, complex, str, bytes, bool, type(None))):
        return scalar
    if isinstance(scalar, np.generic):
        return scalar.item()
    if isinstance(scalar, np.ndarray):
        arr = np.ascontiguousarray(scalar)
        digest = hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()
        return ("ndarray", arr.dtype.str, arr.shape, digest)
    if isinstance(scalar, (tuple, list)):
        return (
            type(scalar).__name__,
            tuple(_freeze_cache_key_value(item) for item in scalar),
        )
    if isinstance(scalar, (frozenset, set)):
        frozen_items = (_freeze_cache_key_value(item) for item in scalar)
        return ("set", tuple(sorted(frozen_items, key=repr)))
    try:
        hash(scalar)
    except TypeError:
        return (type(scalar).__name__, repr(scalar))
    return (type(scalar).__name__, scalar)


def _generic_table_cache_name(
    knl: Kernel,
    scalar_args: Mapping[str, Any],
) -> str:
    """Return a deterministic cache name for an arbitrary :mod:`sumpy` kernel."""
    base = repr(knl)
    if not scalar_args:
        return base
    params = ",".join(
        f"{name}={_freeze_cache_key_value(val)!r}"
        for name, val in sorted(scalar_args.items())
    )
    return f"{base}[{params}]"


def _classify_sumpy_kernel(
    knl: Kernel,
) -> tuple[str | None, int, str | None]:
    """Return ``(family, dim, deriv_tag)`` for a :mod:`sumpy` kernel.

    ``family`` is ``"Laplace"``, ``"Helmholtz"``, ``"Yukawa"``, or
    ``"Biharmonic"`` for built-in fast paths, and ``None`` for any other
    :mod:`sumpy` kernel.  The table of such a kernel comes from the table
    manager's automatic builder, by a recipe where it has one and by Duffy
    quadrature otherwise.
    ``deriv_tag`` is ``None`` for undifferentiated kernels, ``"Dx"``/``"Dy"``/
    ``"Dz"`` for first-order target derivatives, or ``"SrcDx"``/``"SrcDy"``/
    ``"SrcDz"`` for first-order source derivatives.
    """
    from sumpy.kernel import (
        AxisSourceDerivative,
        AxisTargetDerivative,
        BiharmonicKernel,
        HelmholtzKernel,
        LaplaceKernel,
        YukawaKernel,
    )

    deriv_tag: str | None = None
    inner = knl
    if isinstance(inner, AxisTargetDerivative):
        deriv_tag = _AXIS_SUFFIXES[int(inner.axis)]
        inner = inner.inner_kernel
    elif isinstance(inner, AxisSourceDerivative):
        deriv_tag = f"Src{_AXIS_SUFFIXES[int(inner.axis)]}"
        inner = inner.inner_kernel

    for cls_t, name in (
        (LaplaceKernel, "Laplace"),
        (HelmholtzKernel, "Helmholtz"),
        (YukawaKernel, "Yukawa"),
        (BiharmonicKernel, "Biharmonic"),
    ):
        if isinstance(inner, cls_t):
            return name, int(inner.dim), deriv_tag
    return None, int(knl.dim), deriv_tag


def _to_dmk_kernel(
    knl: Kernel,
    kernel_args: Mapping[str, Any],
):
    """Convert an undifferentiated :mod:`sumpy` kernel to a DMK kernel."""
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel, YukawaKernel

    from volumential.dmk.kernels import (
        HelmholtzDMKKernel,
        LaplaceDMKKernel,
        YukawaDMKKernel,
    )

    if isinstance(knl, LaplaceKernel):
        return LaplaceDMKKernel(int(knl.dim))
    if isinstance(knl, HelmholtzKernel):
        k_val = _scalar_kernel_arg_value(kernel_args[knl.helmholtz_k_name])
        k_c = complex(k_val)
        if not (math.isfinite(k_c.real) and math.isfinite(k_c.imag)):
            raise ValueError(
                "HelmholtzDMKKernel requires a finite real positive "
                f"wavenumber k; got k={k_val!r}."
            )
        if k_c.imag != 0.0:
            raise ValueError(
                "HelmholtzDMKKernel only supports real positive wavenumbers "
                f"(zero imaginary part); got k={k_val!r}."
            )
        return HelmholtzDMKKernel(int(knl.dim), k=float(k_c.real))
    if isinstance(knl, YukawaKernel):
        lam_val = _scalar_kernel_arg_value(kernel_args[knl.yukawa_lambda_name])
        return YukawaDMKKernel(int(knl.dim), lam=float(np.real(lam_val)))
    raise ValueError(
        f"DMK backend supports scalar Laplace, Helmholtz, and Yukawa kernels "
        f"(got {knl!r})."
    )


# }}}

