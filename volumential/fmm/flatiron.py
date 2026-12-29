# SPDX-License-Identifier: MIT
"""Flatiron ``fmm2dpy`` / ``fmm3dpy`` volume-FMM bridge (plus optional ``finufft`` hook).

Connects Flatiron Institute's point-particle FMM libraries (``fmm2dpy`` and
``fmm3dpy``) — or any compatible callable backend — to Volumential's
precomputed singular volume near-field tables via a **single fused Loopy List 1
pass**.

For a volume potential

.. math::

    u(\\mathbf{x}_i) = \\int_\\Omega G(\\mathbf{x}_i - \\mathbf{y})
        f(\\mathbf{y}) \\, d\\mathbf{y},

the Flatiron point FMM evaluates the punctured point-quadrature sum

.. math::

    u_{\\mathrm{pt}}(\\mathbf{x}_i)
    = \\sum_{j \\neq i} G(\\mathbf{x}_i - \\mathbf{x}_j) w_j f_j,

and :class:`~volumential.tables.list1.FusedPointQuadList1Correction` replaces all List 1 point-quadrature
interactions with Volumential's singular volume table :math:`T^{(G)}` in one
portable transformed Loopy canonical-orbit pass (:mod:`volumential.tables.list1`)
using the fused per-orbit correction matrix

.. math::

    M^{\\mathrm{corr}}_{\\ell_s, c_0}[s, t]
    = T^{(G)}_{\\ell_s, c_0}[s, t] - M^{\\mathrm{pt}}_{\\ell_s, c_0}[s, t],

where :math:`M^{\\mathrm{pt}}[s, t] = G(\\mathbf{x}_t - \\mathbf{y}_s) w_s`
for non-self pairs (and for :math:`s \\neq t` on self boxes) and
:math:`M^{\\mathrm{pt}}[t, t] = 0` on self boxes.

Supported kernels and normalizations
------------------------------------
Volumential uses physical free-space Green's functions:

* **2D Laplace** (``fmm2dpy.lfmm2d``): :math:`G(r) = -\\frac{1}{2\\pi}\\ln r`
  (Flatiron ``lfmm2d`` evaluates :math:`\\ln r`, scale factor :math:`-\\frac{1}{2\\pi}`).
* **3D Laplace** (``fmm3dpy.lfmm3d``): :math:`G(r) = \\frac{1}{4\\pi r}`
  (Flatiron ``lfmm3d`` evaluates :math:`\\frac{1}{r}` in v1.x or
  :math:`\\frac{1}{4\\pi r}` in v2.1+).  When ``eps < 1e-8``, the bridge
  automatically upgrades potential-only calls (``pg=1`` / ``pgt=1``) to
  potential-and-gradient (``pg=2`` / ``pgt=2``) and discards the gradient.
  This works around a roundoff loss in FMM3D 2.1.0's potential-only local
  evaluator, which reconstructs :math:`\\sin\\theta = \\sqrt{(1 - x)(1 + x)}`
  from the rounded cosine :math:`x` and loses digits (up to
  :math:`\\sim 10^{-9}` relative potential error) for targets within an angle of
  roughly :math:`10^{-8}` of the vertical (:math:`z`-aligned) line through any
  box center.
* **2D Helmholtz** (``fmm2dpy.hfmm2d``): :math:`G(r) = \\frac{i}{4} H_0^{(1)}(kr)`
  (Flatiron ``hfmm2d`` evaluates :math:`H_0^{(1)}(kr)` or
  :math:`\\frac{i}{4} H_0^{(1)}(kr)`).
* **3D Helmholtz** (``fmm3dpy.hfmm3d``): :math:`G(r) = \\frac{e^{ikr}}{4\\pi r}`
  (Flatiron ``hfmm3d`` evaluates :math:`\\frac{e^{ikr}}{r}` in v1.x or
  :math:`\\frac{e^{ikr}}{4\\pi r}` in v2.1+).
* **2D Biharmonic** (``fmm2dpy.bhfmm2d`` via
  :func:`make_bhfmm2d_scalar_adapter`, or a custom scalar ``backend=``
  callable): :math:`G(r) = \\frac{1}{8\\pi} r^2 \\ln r`.  Upstream
  ``fmm2dpy.bhfmm2d`` evaluates the 2-channel complex Goursat kernel
  :math:`v(z) = \\sum_{j \\neq i} [2 c_{j,1} \\ln|z - z_j| + c_{j,2} (z - z_j)/\\overline{(z - z_j)}]`;
  the native adapter expands
  :math:`|\\tilde{\\mathbf{x}}_i - \\tilde{\\mathbf{x}}_j|^2 = |\\tilde{\\mathbf{x}}_i|^2 - 2\\tilde{\\mathbf{x}}_i \\cdot \\tilde{\\mathbf{x}}_j + |\\tilde{\\mathbf{x}}_j|^2`
  about the bounding-box center and packs the four real logarithmic sums into
  two complex ``c1`` densities (``c2 = 0``, ``nd = 2``), recovering the exact
  scalar :math:`r^2 \\ln r` potential with zero :math:`\\ln r`, constant, or
  anisotropic contamination.
* **2D / 3D Stokes** (``fmm2dpy.stfmm2d`` / ``fmm3dpy.stfmm3d``):
  :math:`G_{ij}(\\mathbf{r}) = \\frac{s}{4\\pi\\mu}(-\\delta_{ij}\\ln r + r_i r_j / r^2)` in 2D and
  :math:`G_{ij}(\\mathbf{r}) = \\frac{s}{8\\pi\\mu}(\\delta_{ij}/r + r_i r_j / r^3)` in 3D,
  auto-matching the sign :math:`s \\in \\{+1, -1\\}` of the supplied near-field tables.

With ``backend_scale="auto"`` (the default), a lightweight two-point calibration
probe automatically reconciles any library version normalization difference
(e.g. ``fmm3dpy`` v1.x vs v2.1+ or ``hfmm2d`` conventions).
"""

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


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL Flatiron List 1 correction."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod

_SUPPORTED_FLATIRON_KERNELS: dict[tuple[str, int], tuple[str, tuple[str, ...]]] = {
    ("laplace", 2): ("fmm2dpy", ("lfmm2d",)),
    ("helmholtz", 2): ("fmm2dpy", ("hfmm2d",)),
    ("stokes", 2): ("fmm2dpy", ("stfmm2d",)),
    ("biharmonic", 2): ("fmm2dpy", ("bhfmm2d",)),
    ("laplace", 3): ("fmm3dpy", ("lfmm3d",)),
    ("helmholtz", 3): ("fmm3dpy", ("hfmm3d",)),
    ("stokes", 3): ("fmm3dpy", ("stfmm3d",)),
}

# In FMM3D 2.1.0, ``lfmm3d`` with potential-only flags (``pg=1`` or ``pgt=1``)
# reconstructs sin(theta) = sqrt((1 - x) * (1 + x)) from the rounded cosine x
# during local-expansion evaluation.  Below an angle of ~1e-8 from the vertical
# (z-aligned) line through a box center, x rounds to +-1 and the potential
# loses digits (up to ~1.2e-9 relative error regardless of eps).  Requesting
# potential and gradient (``pg=2`` / ``pgt=2``) takes a different recursion
# free of this loss; upgrade automatically below this tolerance threshold.
_FMM3D_LAPLACE_PG2_EPS_THRESHOLD = 1e-8


def _resolve_fmm3d_laplace_pg(
    eps: float,
    *,
    pg: int = 1,
    pgt: int = 0,
) -> tuple[int, int]:
    """Return ``(pg, pgt)`` for 3D Laplace ``fmm3dpy.lfmm3d`` calls.

    Upgrades potential-only requests (``pg=1`` and/or ``pgt=1``) to
    potential-and-gradient (``pg=2`` / ``pgt=2``) whenever ``eps < 1e-8``,
    avoiding FMM3D 2.1.0's cosine-roundoff loss near vertical (:math:`z`-axis)
    lines through box centers.  Other flag values (``0``, ``2``, ``3``) are
    returned unchanged.
    """
    if float(eps) < _FMM3D_LAPLACE_PG2_EPS_THRESHOLD:
        if pg == 1:
            pg = 2
        if pgt == 1:
            pgt = 2
    return pg, pgt


def _call_fmm3d_laplace(
    backend: Callable[..., Any],
    *,
    eps: float,
    sources: np.ndarray,
    charges: np.ndarray,
    targets: np.ndarray | None = None,
    pg: int = 1,
    pgt: int = 0,
) -> Any:
    """Invoke a 3D Laplace ``fmm3dpy.lfmm3d``-compatible backend with the z-axis workaround.

    For ``eps < 1e-8``, upgrades ``pg=1`` to ``pg=2`` (and ``pgt=1`` to
    ``pgt=2`` when *targets* are supplied) so FMM3D uses its gradient-enabled
    local-expansion recursion; potential-only callers discard any returned
    gradient array.
    """
    eff_pg, eff_pgt = _resolve_fmm3d_laplace_pg(
        eps, pg=pg, pgt=pgt if targets is not None else 0
    )
    if targets is None:
        return backend(
            eps=eps,
            sources=sources,
            charges=charges,
            pg=eff_pg,
        )
    return backend(
        eps=eps,
        sources=sources,
        charges=charges,
        targets=targets,
        pg=eff_pg,
        pgt=eff_pgt,
    )


def _normalize_kernel_name(kernel: Any, dim: int | None) -> tuple[str, int]:
    """Normalize a string or Sumpy kernel instance to ``(kernel_name, dim)``."""
    from sumpy.kernel import BiharmonicKernel, HelmholtzKernel, LaplaceKernel

    if isinstance(kernel, str):
        name = kernel.strip().lower()
        if dim is None:
            raise ValueError("dim must be provided when kernel is given as a string")
        return name, int(dim)
    if isinstance(kernel, LaplaceKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "laplace", k_dim
    if isinstance(kernel, HelmholtzKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "helmholtz", k_dim
    if isinstance(kernel, BiharmonicKernel):
        k_dim = int(kernel.dim)
        if dim is not None and int(dim) != k_dim:
            raise ValueError(f"kernel.dim={k_dim} does not match dim={dim}")
        return "biharmonic", k_dim
    raise ValueError(
        f"Unsupported Flatiron FMM kernel {kernel!r}; expected one of "
        "'laplace', 'helmholtz', 'stokes', 'biharmonic' (or a matching Sumpy kernel)."
    )


def _eval_scalar_green(
    kernel_name: str,
    dim: int,
    dx: np.ndarray,
    *,
    helmholtz_k: float | complex | None = None,
) -> np.ndarray:
    """Evaluate Volumential's physical scalar free-space Green's function on ``dx (dim, M)``."""
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)
    if kernel_name == "laplace":
        if dim == 2:
            return (-0.5 / math.pi) * np.log(r)
        return (0.25 / math.pi) / r
    if kernel_name == "helmholtz":
        assert helmholtz_k is not None
        if dim == 2:
            return 0.25j * hankel1(0, helmholtz_k * r)
        return np.exp(1j * helmholtz_k * r) / (4.0 * math.pi * r)
    if kernel_name == "biharmonic":
        if dim != 2:
            raise ValueError("Biharmonic Flatiron FMM is supported only in 2D")
        return (0.125 / math.pi) * r2 * np.log(r)
    raise ValueError(f"Unsupported scalar kernel {kernel_name!r}")


def _eval_stokes_component_green(
    dim: int,
    i: int,
    j: int,
    dx: np.ndarray,
    *,
    mu: float = 1.0,
    sign: float = 1.0,
) -> np.ndarray:
    """Evaluate Stokeslet velocity component ``(i, j)`` on ``dx (dim, M)``."""
    r2 = np.sum(dx * dx, axis=0)
    r = np.sqrt(r2)
    if dim == 2:
        coeff = sign / (4.0 * math.pi * mu)
        val = (dx[i] * dx[j]) / r2
        if i == j:
            val = val - np.log(r)
        return coeff * val
    coeff = sign / (8.0 * math.pi * mu)
    val = (dx[i] * dx[j]) / (r * r2)
    if i == j:
        val = val + 1.0 / r
    return coeff * val


def _extract_pot_array(res: Any) -> np.ndarray:
    """Extract the potential array from a Flatiron FMM output object or raw ndarray."""
    ier = getattr(res, "ier", None)
    if ier is not None and np.any(np.asarray(ier) != 0):
        raise RuntimeError(
            f"Flatiron FMM backend failed with nonzero error code ier={ier!r}"
        )
    if hasattr(res, "pot") and res.pot is not None:
        return np.asarray(res.pot)
    if hasattr(res, "vel") and res.vel is not None:
        return np.asarray(res.vel)
    return np.asarray(res)


def _validate_scalar_table_provenance(
    tables: list[NearFieldInteractionTable],
    kernel_name: str,
    *,
    is_complex: bool,
    helmholtz_k: float | complex | None = None,
) -> None:
    """Verify every scalar near-field table matches *(kernel_name, helmholtz_k)*."""
    expected_family = {
        "laplace": "Laplace",
        "helmholtz": "Helmholtz",
        "biharmonic": "Biharmonic",
    }[kernel_name]

    for idx, tbl in enumerate(tables):
        tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
        if is_complex and tbl_dtype.kind != "c":
            raise ValueError(
                f"near_field_table[{idx}] has real dtype {tbl_dtype} for "
                f"complex kernel {kernel_name!r}"
            )
        if not is_complex and tbl_dtype.kind == "c":
            raise ValueError(
                f"near_field_table[{idx}] has complex dtype {tbl_dtype} for "
                f"real kernel {kernel_name!r}"
            )

        tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
        if tbl_family is None:
            raise ValueError(
                f"near_field_table[{idx}] does not carry kernel provenance metadata; "
                f"cannot verify it matches {expected_family}"
            )
        if tbl_family != expected_family:
            raise ValueError(
                f"near_field_table[{idx}] kernel family {tbl_family!r} does not "
                f"match {kernel_name!r} (expected {expected_family!r})"
            )

        if kernel_name == "helmholtz":
            assert helmholtz_k is not None
            k_target = complex(helmholtz_k)
            if "k" not in tbl_params:
                raise ValueError(
                    f"near_field_table[{idx}] does not record Helmholtz parameter 'k'; "
                    f"cannot verify it matches helmholtz_k={k_target}"
                )
            tval = complex(tbl_params["k"])
            if abs(tval - k_target) > 1e-12 * max(1.0, abs(k_target)):
                raise ValueError(
                    f"near_field_table[{idx}] parameter k={tval} does not match "
                    f"helmholtz_k={k_target}"
                )


def _validate_stokes_table_provenance(
    stokes_tables: dict[tuple[int, int], list[NearFieldInteractionTable]],
    dim: int,
    *,
    mu: float,
    stokes_sign: float,
) -> None:
    """Verify every Stokes component table matches component ``(i, j)``, ``mu``, and sign."""
    dx_probe = (
        np.array([2.0, 1.3], dtype=np.float64)
        if dim == 2
        else np.array([2.0, 1.3, 0.7], dtype=np.float64)
    )
    probe_tuple = tuple(float(v) for v in dx_probe)
    for i in range(dim):
        for j in range(dim):
            ref_val = float(
                _eval_stokes_component_green(
                    dim, i, j, dx_probe[:, None], mu=mu, sign=stokes_sign
                )[0]
            )
            for idx, tbl in enumerate(stokes_tables[(i, j)]):
                tbl_dtype = np.dtype(getattr(tbl, "dtype", np.float64))
                if tbl_dtype.kind == "c":
                    raise ValueError(
                        f"Stokes near_field_table[({i}, {j})][{idx}] has complex "
                        f"dtype {tbl_dtype}; expected real dtype"
                    )
                kfunc = getattr(tbl, "kernel_func", None)
                if kfunc is not None:
                    val = float(np.real(kfunc(*probe_tuple)))
                    if abs(val - ref_val) > 1e-6 * max(abs(ref_val), 1e-12):
                        raise ValueError(
                            f"Stokes near_field_table[({i}, {j})][{idx}] kernel_func"
                            f"{probe_tuple}={val!r} does not match expected Stokeslet "
                            f"component ({i}, {j}) value {ref_val!r} for mu={mu}, "
                            f"stokes_sign={stokes_sign}"
                        )
                else:
                    tbl_family, tbl_params = _extract_table_kernel_provenance(tbl)
                    if tbl_family is None or "stokes" not in tbl_family.lower():
                        raise ValueError(
                            f"Stokes near_field_table[({i}, {j})][{idx}] has neither "
                            "kernel_func nor Stokes provenance metadata"
                        )
                    if "mu" in tbl_params:
                        t_mu = float(np.real(tbl_params["mu"]))
                        if abs(t_mu - mu) > 1e-12 * max(1.0, abs(mu)):
                            raise ValueError(
                                f"Stokes near_field_table[({i}, {j})][{idx}] parameter "
                                f"mu={t_mu} does not match solver mu={mu}"
                            )


def _supports_nd_kwarg(fn: Callable[..., Any]) -> bool:
    """Return True if *fn* accepts a keyword argument ``nd`` (or ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return True
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "nd":
            return True
    return False


def make_bhfmm2d_scalar_adapter(
    bhfmm2d_fn: Callable[..., Any],
) -> Callable[..., np.ndarray]:
    """Wrap an upstream ``fmm2dpy.bhfmm2d`` callable as a scalar 2D Biharmonic backend.

    Upstream ``fmm2dpy.bhfmm2d`` evaluates the 2-channel complex Goursat sum

    .. math::

        v(z_i) = \\sum_{j \\neq i} \\left[
            2 c_{j,1} \\ln |z_i - z_j|
            + c_{j,2} \\frac{z_i - z_j}{\\overline{z_i - z_j}}
        \\right]

    with ``charges`` of shape ``(2, N)`` (``nd=1``) or ``(nd, 2, N)``
    (``nd > 1``), complex128.  Setting channel 1 (``c2``) to zero and expanding

    .. math::

        |\\mathbf{x}_i - \\mathbf{x}_j|^2
        = |\\tilde{\\mathbf{x}}_i|^2
          - 2 (\\tilde{x}_i \\tilde{x}_j + \\tilde{y}_i \\tilde{y}_j)
          + |\\tilde{\\mathbf{x}}_j|^2

    about the bounding-box center
    :math:`\\tilde{\\mathbf{x}}_j = \\mathbf{x}_j - \\mathbf{c}` packs all four
    real logarithmic sums into two complex densities:

    * density 0: :math:`c_{0,1,j} = q_j + i q_j |\\tilde{\\mathbf{x}}_j|^2`,
      :math:`c_{0,2,j} = 0`
    * density 1: :math:`c_{1,1,j} = q_j \\tilde{x}_j + i q_j \\tilde{y}_j`,
      :math:`c_{1,2,j} = 0`

    recombining the real and imaginary parts of ``out.pot`` into the exact
    punctured scalar sum
    :math:`\\sum_{j \\neq i} q_j |\\mathbf{x}_i - \\mathbf{x}_j|^2 \\ln |\\mathbf{x}_i - \\mathbf{x}_j|`.
    When *bhfmm2d_fn* accepts ``nd=2``, both densities are evaluated in a
    single tree traversal; otherwise two ``(2, N)`` ``nd=1`` calls are issued.

    Requires Flatiron's two-channel ``(2, N)`` / ``(nd, 2, N)`` ``bhfmm2d``
    source API (``flatironinstitute/fmm2d``). Legacy ``fmm2dpy 0.0.5`` wheels
    expect single-channel ``(nd, N)`` conjugate-coupled charges and are
    rejected with a clear :class:`NotImplementedError`.
    """
    use_nd2 = _supports_nd_kwarg(bhfmm2d_fn)
    legacy_msg = (
        "make_bhfmm2d_scalar_adapter requires Flatiron fmm2d's two-channel "
        "(2, N) / (nd, 2, N) bhfmm2d source API (flatironinstitute/fmm2d). "
        "The legacy fmm2dpy 0.0.5 wheel expects single-channel (nd, N) "
        "conjugate-coupled charges and is not supported by this adapter; "
        "install fmm2dpy from source or pass an explicit scalar backend= callable."
    )

    def _scalar_biharmonic_backend(
        *,
        eps: float,
        sources: np.ndarray,
        charges: np.ndarray,
        pg: int = 1,
    ) -> np.ndarray:
        src_f = np.asfortranarray(sources, dtype=np.float64)
        if src_f.ndim != 2 or src_f.shape[0] != 2:
            raise ValueError(
                f"bhfmm2d adapter expects sources of shape (2, N), got {src_f.shape}"
            )
        n = int(src_f.shape[1])
        q = np.asarray(charges, dtype=np.float64)
        if q.shape != (n,):
            raise ValueError(
                f"bhfmm2d adapter expects 1D scalar charges of shape ({n},), got {q.shape}"
            )
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        # Center coordinates about bounding-box midpoint to preserve translation
        # invariance and avoid floating-point cancellation on shifted domains.
        x = src_f[0]
        y = src_f[1]
        cx = 0.5 * (float(np.min(x)) + float(np.max(x)))
        cy = 0.5 * (float(np.min(y)) + float(np.max(y)))
        xs = x - cx
        ys = y - cy
        r2 = xs * xs + ys * ys

        bh_charges = np.zeros((2, 2, n), dtype=np.complex128, order="F")
        bh_charges[0, 0, :] = q + 1j * (q * r2)
        bh_charges[1, 0, :] = (q * xs) + 1j * (q * ys)

        if use_nd2:
            try:
                res = bhfmm2d_fn(eps=eps, sources=src_f, charges=bh_charges, pg=pg, nd=2)
            except AssertionError as exc:
                raise NotImplementedError(legacy_msg) from exc
            pot = _extract_pot_array(res)
            if pot.shape != (2, n):
                raise ValueError(f"bhfmm2d(nd=2) returned pot with shape {pot.shape}, expected {(2, n)}")
            v0, v1 = np.asarray(pot[0], dtype=np.complex128), np.asarray(pot[1], dtype=np.complex128)
        else:
            def _eval_nd1(ch: np.ndarray) -> np.ndarray:
                try:
                    res = bhfmm2d_fn(eps=eps, sources=src_f, charges=np.asfortranarray(ch, dtype=np.complex128), pg=pg)
                except AssertionError as exc:
                    raise NotImplementedError(legacy_msg) from exc
                p = _extract_pot_array(res)
                if p.ndim == 2 and p.shape[0] == 1:
                    p = p[0]
                if p.shape != (n,):
                    raise ValueError(f"bhfmm2d(nd=1) returned pot with shape {p.shape}, expected {(n,)}")
                return np.asarray(p, dtype=np.complex128)

            v0, v1 = _eval_nd1(bh_charges[0]), _eval_nd1(bh_charges[1])

        # Upstream bhfmm2d evaluates 2 * c1 * log|z_i - z_j|; multiplying by 0.5
        # recovers sum_{j != i} q_j |x_i - x_j|^2 log|x_i - x_j|.
        return 0.5 * (
            r2 * v0.real
            - 2.0 * (xs * v1.real + ys * v1.imag)
            + v0.imag
        )

    return _scalar_biharmonic_backend


def _load_flatiron_routine(kernel_name: str, dim: int) -> Callable[..., Any]:
    """Import and return the Flatiron ``fmm2dpy``/``fmm3dpy`` routine for *(kernel_name, dim)*."""
    pkg_name, fn_names = _SUPPORTED_FLATIRON_KERNELS[(kernel_name, dim)]
    try:
        mod = __import__(pkg_name)
    except ImportError as exc:
        raise ImportError(
            f"FlatironFMMVolumeSolver for {dim}D {kernel_name} requires the "
            f"optional package {pkg_name!r}. Install it with "
            f"`pip install {pkg_name}` (or pass a custom `backend` callable)."
        ) from exc

    for fn_name in fn_names:
        fn = getattr(mod, fn_name, None)
        if fn is not None:
            if kernel_name == "biharmonic" and dim == 2:
                return make_bhfmm2d_scalar_adapter(fn)
            return fn
    raise ImportError(
        f"Package {pkg_name!r} does not expose any of {fn_names!r} required "
        f"for {dim}D {kernel_name}. Install a version of {pkg_name!r} exposing "
        f"{fn_names[0]!r} or pass a custom `backend` callable."
    )


def _normalize_stokes_tables(
    dim: int,
    near_field_table: Any,
    *,
    mu: float = 1.0,
) -> dict[tuple[int, int], list[NearFieldInteractionTable]]:
    """Normalize Stokes component tables into a full ``(i, j) -> list[table]`` mapping."""
    from sumpy.kernel import StokesletComponentKernel

    out: dict[tuple[int, int], list[NearFieldInteractionTable]] = {}
    if isinstance(near_field_table, Mapping):
        for i in range(dim):
            for j in range(dim):
                if (i, j) in near_field_table:
                    raw = near_field_table[(i, j)]
                elif (j, i) in near_field_table:
                    raw = near_field_table[(j, i)]
                else:
                    candidates = [
                        repr(StokesletComponentKernel(dim, i, j)),
                        repr(StokesletComponentKernel(dim, j, i)),
                    ]
                    try:
                        from volumential.kernels import free_space as op

                        candidates.extend([
                            repr(op.stokes_velocity(dim, i, j, mu=mu)),
                            repr(op.stokes_velocity(dim, j, i, mu=mu)),
                        ])
                    except (ImportError, AttributeError):
                        pass
                    matched = None
                    for key in candidates:
                        if key in near_field_table:
                            matched = near_field_table[key]
                            break
                    if matched is None:
                        raise KeyError(
                            f"Missing Stokes near-field table for component {(i, j)}"
                        )
                    raw = matched
                out[(i, j)] = _normalize_table_list(raw)
        return out

    if isinstance(near_field_table, Sequence) and len(near_field_table) == dim:
        for i in range(dim):
            row = near_field_table[i]
            if not isinstance(row, Sequence) or len(row) != dim:
                raise ValueError(
                    f"Stokes near_field_table sequence must have shape ({dim}, {dim})"
                )
            for j in range(dim):
                out[(i, j)] = _normalize_table_list(row[j])
        return out

    raise TypeError(
        "Stokes near_field_table must be a mapping keyed by (i, j) (or kernel repr) "
        f"or a ({dim}, {dim}) nested sequence of NearFieldInteractionTable objects"
    )


def _infer_stokes_sign(
    dim: int,
    table00: NearFieldInteractionTable,
    *,
    mu: float,
    stokes_sign: float | str,
) -> float:
    """Infer Stokeslet sign convention (+1 physical vs -1 Sumpy) from *table00*."""
    if isinstance(stokes_sign, (int, float, np.integer, np.floating)):
        sgn = float(stokes_sign)
        if sgn not in (-1.0, 1.0):
            raise ValueError(f"stokes_sign must be +1, -1, or 'auto'; got {stokes_sign!r}")
        return sgn
    if stokes_sign != "auto":
        raise ValueError(f"stokes_sign must be +1, -1, or 'auto'; got {stokes_sign!r}")

    kfunc = getattr(table00, "kernel_func", None)
    if kfunc is None:
        raise ValueError(
            "Cannot automatically infer stokes_sign because near_field_table[(0, 0)] "
            "has no kernel_func; pass stokes_sign=+1 or stokes_sign=-1 explicitly."
        )
    probe = (2.0, 0.0) if dim == 2 else (2.0, 0.0, 0.0)
    val = float(np.real(kfunc(*probe)))
    ref_pos = float(
        _eval_stokes_component_green(
            dim, 0, 0, np.array(probe, dtype=np.float64)[:, None], mu=mu, sign=1.0
        )[0]
    )
    if abs(val + ref_pos) < 1e-6 * abs(ref_pos):
        return -1.0
    if abs(val - ref_pos) < 1e-6 * abs(ref_pos):
        return 1.0
    raise ValueError(
        f"Cannot automatically infer stokes_sign: table kernel_func{probe}={val!r} "
        f"matches neither +{ref_pos!r} nor -{ref_pos!r} for mu={mu}; "
        "check mu or pass stokes_sign=+1 or stokes_sign=-1 explicitly."
    )


class FlatironFMMVolumeSolver:
    """Volume-potential solver bridging Flatiron ``fmm2dpy``/``fmm3dpy`` with
    Volumential's fused Loopy canonical-orbit List 1 tables.

    Evaluates the punctured point-quadrature potential through Flatiron's FMM
    (or an injected *backend* callable) and corrects all List 1 interactions to
    Volumential's singular volume quadrature in a single device-resident Loopy
    pass.

    Parameters
    ----------
    queue:
        PyOpenCL command queue.
    tree:
        Device :class:`boxtree.Tree` with ``sources_are_targets=True``.
    trav:
        :class:`boxtree.traversal.FMMTraversalInfo` for *tree*.
    kernel:
        Kernel name (``"laplace"``, ``"helmholtz"``, ``"stokes"``,
        ``"biharmonic"``) or matching :mod:`sumpy.kernel` object.
    near_field_table:
        Built :class:`~volumential.tables.table.NearFieldInteractionTable`
        (or per-level sequence) for scalar kernels, or a ``(i, j)`` mapping /
        ``(dim, dim)`` matrix of tables for Stokes
        (:func:`stokes_near_field_tables` builds one).
    dim:
        Spatial dimension (2 or 3); inferred from *tree* when omitted.
    eps:
        Requested FMM accuracy passed to ``fmm2dpy``/``fmm3dpy``.  For 3D
        Laplace when ``eps < 1e-8``, the solver automatically requests
        ``pg=2`` (potential and gradient) and discards the gradient to avoid
        FMM3D 2.1.0's potential-only cosine-roundoff loss near vertical
        (:math:`z`-aligned) lines through box centers.
    helmholtz_k:
        Wave number :math:`k` (required for Helmholtz kernels).
    mu:
        Dynamic viscosity :math:`\\mu` (for Stokes kernels, default ``1.0``).
    stokes_sign:
        Stokeslet sign convention: ``"auto"`` (default, inferred from the
        ``(0, 0)`` table's ``kernel_func``), ``+1.0`` (physical
        :math:`-\\mu\\Delta u + \\nabla p = f`), or ``-1.0`` (Sumpy
        ``StokesletKernel`` sign).
    backend:
        Optional callable overriding the default ``fmm2dpy``/``fmm3dpy`` routine.
        Called with Flatiron-style keyword arguments (``eps``, ``sources``,
        ``charges``/``stoklet``, ``pg=1`` — or ``pg=2`` for 3D Laplace when
        ``eps < 1e-8``, discarding any returned gradient — / ``ifppreg=1``,
        plus ``zk`` for Helmholtz) and expected to return either an object with
        a ``.pot`` attribute or a NumPy array directly.
    backend_scale:
        Multiplicative normalization mapping *backend*'s output to Volumential's
        physical Green's function.  ``"auto"`` (default) calibrates the factor
        via a probe at setup time (and verifies consistency across two distinct
        orthogonal displacements for 2D biharmonic to confirm pure
        :math:`r^2 \\ln r` scaling).
    quad_order:
        Optional quadrature order per axis; inferred from *near_field_table*.
    potential_kind:
        ``1`` (default) for standard volume potentials or ``2`` for exterior-
        normalized potentials.
    transform:
        Loopy transform kind (``"auto"``, ``"cpu"``, or ``"gpu"``).
    case_encoding_bias:
        Rounding bias matching Volumential's List 1 case encoder.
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
        eps: float = 1e-12,
        helmholtz_k: float | complex | None = None,
        mu: float = 1.0,
        stokes_sign: float | str = "auto",
        backend: Callable[..., Any] | None = None,
        backend_scale: float | complex | str = "auto",
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        inferred_dim = int(tree.dimensions) if dim is None else int(dim)
        kernel_name, k_dim = _normalize_kernel_name(kernel, inferred_dim)
        if k_dim != int(tree.dimensions):
            raise ValueError(
                f"kernel dim ({k_dim}) != tree.dimensions ({tree.dimensions})"
            )
        if (kernel_name, k_dim) not in _SUPPORTED_FLATIRON_KERNELS:
            raise ValueError(
                f"Unsupported Flatiron FMM combination (kernel={kernel_name!r}, dim={k_dim}). "
                f"Supported pairs: {sorted(_SUPPORTED_FLATIRON_KERNELS)}"
            )
        if not getattr(tree, "sources_are_targets", False):
            raise ValueError(
                "FlatironFMMVolumeSolver requires a coincident tree (sources_are_targets=True)"
            )
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps!r}")

        if kernel_name == "helmholtz":
            if helmholtz_k is None or complex(helmholtz_k) == 0.0:
                raise ValueError(
                    "helmholtz_k must be specified and nonzero for Helmholtz kernels"
                )
            k_val: float | complex | None = complex(helmholtz_k)
        else:
            k_val = None

        if kernel_name == "stokes":
            mu_val = float(mu)
            if not math.isfinite(mu_val) or mu_val <= 0.0:
                raise ValueError(f"mu must be finite and positive, got {mu!r}")
        else:
            mu_val = float(mu)

        self.queue = queue
        self.tree = tree
        self.trav = trav
        self.dim = k_dim
        self.kernel_name = kernel_name
        self.eps = float(eps)
        self.helmholtz_k = k_val
        self.mu = mu_val
        self.is_vector = kernel_name == "stokes"
        self.is_complex = kernel_name == "helmholtz"
        self.eval_dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.n_pts = int(tree.nsources)
        self.transform = transform

        if backend is not None:
            self._backend = backend
        else:
            self._backend = _load_flatiron_routine(kernel_name, k_dim)

        # Extract tree-order coordinates and user<->tree permutations once
        self.sources_tree = np.asfortranarray(
            np.stack(
                [to_host(queue, tree.sources[a]).astype(np.float64) for a in range(k_dim)],
                axis=0,
            )
        )
        if getattr(tree, "user_source_ids", None) is not None:
            self.user_source_ids = to_host(queue, tree.user_source_ids).astype(
                np.int64
            )
        else:
            self.user_source_ids = np.arange(self.n_pts, dtype=np.int64)
        if getattr(tree, "sorted_target_ids", None) is not None:
            self.sorted_target_ids = to_host(
                queue, tree.sorted_target_ids
            ).astype(np.int64)
        else:
            inv = np.empty(self.n_pts, dtype=np.int64)
            inv[self.user_source_ids] = np.arange(self.n_pts, dtype=np.int64)
            self.sorted_target_ids = inv

        # Build fused (M_vol - M_pt_quad) canonical-orbit Loopy List 1 corrector(s)
        self._scalar_corr: FusedPointQuadList1Correction | None = None
        self._stokes_corrs: dict[tuple[int, int], FusedPointQuadList1Correction] = {}
        self.stokes_sign = 1.0

        if not self.is_vector:
            scalar_tables = _normalize_table_list(near_field_table)
            _validate_scalar_table_provenance(
                scalar_tables,
                kernel_name,
                is_complex=self.is_complex,
                helmholtz_k=self.helmholtz_k,
            )
            if kernel_name == "laplace":
                scale_rule = "log_const" if k_dim == 2 else "homogeneous"
                scaling_power = 2.0
                log_coeff = (-0.5 / math.pi) if k_dim == 2 else 0.0
            elif kernel_name == "biharmonic":
                scale_rule = "biharmonic_2d"
                scaling_power = 4.0
                log_coeff = 0.0
            else:
                scale_rule = "none"
                scaling_power = 0.0
                log_coeff = 0.0

            self._scalar_corr = FusedPointQuadList1Correction(
                queue,
                tree,
                trav,
                scalar_tables,
                lambda dx: _eval_scalar_green(
                    kernel_name, k_dim, dx, helmholtz_k=self.helmholtz_k
                ),
                eval_dtype=self.eval_dtype,
                scale_rule=scale_rule,
                scaling_power=scaling_power,
                log_coeff=log_coeff,
                quad_order=quad_order,
                potential_kind=potential_kind,
                transform=transform,
                case_encoding_bias=case_encoding_bias,
            )
            self.quad_order = self._scalar_corr.quad_order
            self.q_weights_tree = self._scalar_corr.q_weights_tree
        else:
            stokes_tables = _normalize_stokes_tables(k_dim, near_field_table, mu=mu_val)
            self.stokes_sign = _infer_stokes_sign(
                k_dim, stokes_tables[(0, 0)][0], mu=mu_val, stokes_sign=stokes_sign
            )
            _validate_stokes_table_provenance(
                stokes_tables, k_dim, mu=mu_val, stokes_sign=self.stokes_sign
            )
            for i in range(k_dim):
                for j in range(k_dim):
                    if k_dim == 2 and i == j:
                        s_rule = "log_const"
                        s_log = -self.stokes_sign / (4.0 * math.pi * mu_val)
                    else:
                        s_rule = "homogeneous"
                        s_log = 0.0
                    self._stokes_corrs[(i, j)] = FusedPointQuadList1Correction(
                        queue,
                        tree,
                        trav,
                        stokes_tables[(i, j)],
                        lambda dx, _i=i, _j=j: _eval_stokes_component_green(
                            k_dim, _i, _j, dx, mu=mu_val, sign=self.stokes_sign
                        ),
                        eval_dtype=self.eval_dtype,
                        scale_rule=s_rule,
                        scaling_power=2.0,
                        log_coeff=s_log,
                        quad_order=quad_order,
                        potential_kind=potential_kind,
                        transform=transform,
                        case_encoding_bias=case_encoding_bias,
                    )
            self.quad_order = self._stokes_corrs[(0, 0)].quad_order
            self.q_weights_tree = self._stokes_corrs[(0, 0)].q_weights_tree

        # Calibrate or set multiplicative backend normalization scale
        if backend_scale == "auto":
            self.backend_scale = self._calibrate_backend_scale()
        elif isinstance(backend_scale, (int, float, complex, np.number)):
            self.backend_scale = (
                complex(backend_scale) if self.is_complex else float(backend_scale)
            )
        else:
            raise ValueError(
                f"backend_scale must be 'auto' or a numeric scalar, got {backend_scale!r}"
            )

    def _call_backend(
        self, sources: np.ndarray, weighted_strengths: np.ndarray
    ) -> np.ndarray:
        """Invoke the Flatiron FMM backend on tree-order *sources* and *weighted_strengths*."""
        src_f = np.asfortranarray(sources, dtype=np.float64)
        if self.kernel_name == "helmholtz":
            res = self._backend(
                eps=self.eps,
                zk=self.helmholtz_k,
                sources=src_f,
                charges=np.ascontiguousarray(weighted_strengths, dtype=np.complex128),
                pg=1,
            )
            return _extract_pot_array(res).astype(np.complex128, copy=False)

        if self.kernel_name == "stokes":
            stok = np.asfortranarray(weighted_strengths, dtype=np.float64)
            try:
                res = self._backend(
                    eps=self.eps,
                    sources=src_f,
                    stoklet=stok,
                    ifppreg=1,
                )
            except TypeError:
                res = self._backend(
                    eps=self.eps,
                    sources=src_f,
                    stoklet=stok,
                    pg=1,
                )
            pot = _extract_pot_array(res)
            if pot.ndim == 3 and pot.shape[0] == 1:
                pot = pot[0]
            if pot.shape != (self.dim, src_f.shape[1]):
                raise ValueError(
                    f"Stokes backend returned shape {pot.shape}, "
                    f"expected {(self.dim, src_f.shape[1])}"
                )
            return pot.astype(np.float64, copy=False)

        # Scalar real kernels: 2D/3D Laplace, 2D Biharmonic
        charges = np.ascontiguousarray(weighted_strengths, dtype=np.float64)
        if self.kernel_name == "laplace" and self.dim == 3:
            res = _call_fmm3d_laplace(
                self._backend,
                eps=self.eps,
                sources=src_f,
                charges=charges,
                pg=1,
            )
        else:
            res = self._backend(
                eps=self.eps,
                sources=src_f,
                charges=charges,
                pg=1,
            )
        pot = _extract_pot_array(res)
        if np.iscomplexobj(pot) and not self.is_complex:
            pot = pot.real
        return np.asarray(pot, dtype=np.float64)

    def _calibrate_backend_scale(self) -> float | complex:
        """Measure the exact multiplicative scale mapping backend output to physical G."""
        r_probe = (
            1.0 / max(abs(self.helmholtz_k), 1.0)
            if self.kernel_name == "helmholtz" and self.helmholtz_k is not None
            else 2.0
        )
        pts = np.zeros((self.dim, 2), dtype=np.float64, order="F")
        pts[0, 1] = r_probe
        dx = np.zeros((self.dim, 1), dtype=np.float64)
        dx[0, 0] = r_probe

        if self.is_vector:
            stok = np.zeros((self.dim, 2), dtype=np.float64, order="F")
            stok[0, 0] = 1.0
            out = self._call_backend(pts, stok)
            measured = float(out[0, 1])
            ref = float(
                _eval_stokes_component_green(
                    self.dim, 0, 0, dx, mu=self.mu, sign=self.stokes_sign
                )[0]
            )
            if not math.isfinite(measured) or abs(measured) == 0.0:
                raise RuntimeError(
                    f"Stokes backend probe returned invalid value {measured!r}"
                )
            return ref / measured

        if self.kernel_name == "biharmonic":
            # Multi-displacement probe at r1 = 0.5 (along x) and r2 = 1.5 (along y):
            # distinct radii on opposite sides of r = 1 plus orthogonal directions
            # prove true r^2 log(r) scaling and catch any log(r), constant, r^2,
            # or anisotropic channel contamination.
            pts_bh = np.array(
                [[0.0, 0.5, 0.0], [0.0, 0.0, 1.5]],
                dtype=np.float64,
                order="F",
            )
            charges_bh = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            out_bh = self._call_backend(pts_bh, charges_bh)
            dx_bh = pts_bh[:, 1:]
            ref_bh = _eval_scalar_green("biharmonic", 2, dx_bh)
            scales: list[float] = []
            for idx, r_val in enumerate((0.5, 1.5)):
                m_val = float(out_bh[idx + 1])
                if not math.isfinite(m_val) or abs(m_val) == 0.0:
                    raise RuntimeError(
                        f"Backend probe for 2D biharmonic at r={r_val} "
                        f"returned invalid value {m_val!r}"
                    )
                scales.append(float(ref_bh[idx]) / m_val)
            rel_diff = abs(scales[0] - scales[1]) / max(
                abs(scales[0]), abs(scales[1])
            )
            tol = min(1e-2, max(1e-8, 1e2 * self.eps))
            if rel_diff > tol:
                raise ValueError(
                    "2D biharmonic backend failed multi-displacement Green's "
                    f"function calibration: scale(r=0.5)={scales[0]:.12g} vs "
                    f"scale(r=1.5)={scales[1]:.12g} "
                    f"(rel_diff={rel_diff:.3e} > {tol:.1e}). "
                    "Expected scalar kernel proportional to r^2 log(r) without "
                    "spurious log(r), constant, or anisotropic channel terms."
                )
            return 0.5 * (scales[0] + scales[1])

        charges = np.array([1.0, 0.0], dtype=self.eval_dtype)
        out = self._call_backend(pts, charges)
        measured_val = complex(out[1]) if self.is_complex else float(out[1])
        ref_val = _eval_scalar_green(
            self.kernel_name, self.dim, dx, helmholtz_k=self.helmholtz_k
        )[0]
        if not np.isfinite(measured_val) or abs(measured_val) == 0.0:
            raise RuntimeError(
                f"Backend probe for {self.dim}D {self.kernel_name} returned invalid value {measured_val!r}"
            )
        ratio = ref_val / measured_val
        return complex(ratio) if self.is_complex else float(np.real(ratio))

    def evaluate(
        self,
        density: np.ndarray | pyopencl.array.Array,
        weights: np.ndarray | pyopencl.array.Array | None = None,
        *,
        in_tree_order: bool = False,
        return_device: bool = False,
    ) -> np.ndarray | pyopencl.array.Array:
        """Evaluate the volume potential for *density* on the boxtree quadrature nodes.

        Parameters
        ----------
        density:
            Source density ``(n_pts,)`` for scalar kernels or ``(dim, n_pts)``
            for Stokes, in user order (unless ``in_tree_order=True``).
        weights:
            Optional quadrature weights ``(n_pts,)``.  When omitted, exact
            tensor-product Gauss--Legendre leaf weights are used.
        in_tree_order:
            If ``True``, *density*, *weights*, and the returned potential use
            boxtree order directly.
        return_device:
            If ``True``, return a :class:`pyopencl.array.Array` on ``self.queue``
            (only valid when ``in_tree_order=True`` or after reordering).
        """
        queue = self.queue
        f_host = to_host(queue, density).astype(self.eval_dtype, copy=False)

        if self.is_vector:
            if f_host.shape != (self.dim, self.n_pts):
                raise ValueError(
                    f"Stokes density must have shape {(self.dim, self.n_pts)}, got {f_host.shape}"
                )
            f_tree = f_host if in_tree_order else f_host[:, self.user_source_ids]
        else:
            if f_host.shape != (self.n_pts,):
                raise ValueError(
                    f"Scalar density must have shape {(self.n_pts,)}, got {f_host.shape}"
                )
            f_tree = f_host if in_tree_order else f_host[self.user_source_ids]

        if weights is None:
            w_tree = self.q_weights_tree
        else:
            w_host = to_host(queue, weights).astype(np.float64, copy=False)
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

        # 1. Global punctured point-quadrature potential via Flatiron FMM
        weighted_f = f_tree * (w_tree[None, :] if self.is_vector else w_tree)
        u_pt = self.backend_scale * self._call_backend(self.sources_tree, weighted_f)

        # 2. Single fused (M_vol - M_pt_quad) Loopy canonical-orbit List 1 pass
        cla = _require_pyopencl_array()
        if not self.is_vector:
            assert self._scalar_corr is not None
            out_dev = cla.to_device(
                queue, np.ascontiguousarray(u_pt, dtype=self.eval_dtype)
            )
            f_dev = cla.to_device(
                queue, np.ascontiguousarray(f_tree, dtype=self.eval_dtype)
            )
            evt = self._scalar_corr.accumulate(f_dev, out_dev, queue=queue)
            evt.wait()
            if in_tree_order and return_device:
                return out_dev
            out_tree = out_dev.get(queue)
            out_final = out_tree if in_tree_order else out_tree[self.sorted_target_ids]
            return cla.to_device(queue, np.ascontiguousarray(out_final)) if return_device else out_final

        out_comps_dev = [
            cla.to_device(queue, np.ascontiguousarray(u_pt[i], dtype=self.eval_dtype))
            for i in range(self.dim)
        ]
        f_comps_dev = [
            cla.to_device(queue, np.ascontiguousarray(f_tree[j], dtype=self.eval_dtype))
            for j in range(self.dim)
        ]
        events: list[cl.Event] = []
        for i in range(self.dim):
            for j in range(self.dim):
                events.append(
                    self._stokes_corrs[(i, j)].accumulate(
                        f_comps_dev[j], out_comps_dev[i], queue=queue
                    )
                )
        for evt in events:
            evt.wait()
        out_tree = np.stack([c.get(queue) for c in out_comps_dev], axis=0)
        out_final = out_tree if in_tree_order else out_tree[:, self.sorted_target_ids]
        return cla.to_device(queue, np.ascontiguousarray(out_final)) if return_device else out_final


def stokes_near_field_tables(
    table_manager: NearFieldInteractionTableManager,
    dim: int,
    q_order: int,
    *,
    mu: float = 1.0,
    source_box_level: int = 0,
    **kwargs: Any,
) -> dict[tuple[int, int], NearFieldInteractionTable]:
    """The Stokes tables :class:`FlatironFMMVolumeSolver` takes, from *table_manager*.

    One table per component ``(i, j)`` with ``i <= j``, of
    :func:`~volumential.kernels.free_space.stokes_velocity`: Sumpy's sign, which
    the solver detects.  The other components are the same tables.  By default
    they are assembled from identity-built tables, without Duffy quadrature
    (:mod:`volumential.tables.recipes`).

    :arg mu: the dynamic viscosity, to be given to the solver as well.
    :arg source_box_level: the solver rescales a table to the tree's levels, so
        any one level will do.
    :arg kwargs: passed to
        :meth:`~volumential.tables.cache.NearFieldInteractionTableManager.get_table`.
    """
    from volumential.kernels.free_space import stokes_velocity

    tables = {}
    for i in range(dim):
        for j in range(i, dim):
            knl = stokes_velocity(dim, i, j, mu=mu)
            tables[i, j], _ = table_manager.get_table(
                dim, repr(knl), q_order, source_box_level=source_box_level,
                sumpy_knl=knl, **kwargs)
    return tables


def make_flatiron_fmm_solver(
    queue: cl.CommandQueue,
    tree: Any,
    trav: Any,
    kernel: Any,
    near_field_table: Any,
    **kwargs: Any,
) -> FlatironFMMVolumeSolver:
    """Factory constructing a configured :class:`FlatironFMMVolumeSolver`."""
    return FlatironFMMVolumeSolver(
        queue,
        tree,
        trav,
        kernel,
        near_field_table,
        **kwargs,
    )


def make_finufft_smooth_backend(
    dim: int,
    spectral_symbol: Callable[[np.ndarray], np.ndarray],
    *,
    n_modes: int | tuple[int, ...],
    domain_extent: float,
    domain_origin: Sequence[float] | None = None,
    eps: float = 1e-12,
    finufft_module: Any = None,
) -> Callable[..., np.ndarray]:
    """Build a standalone ``finufft`` type-1/type-2 periodic spectral convolution hook.

    Returns a callable that evaluates a smooth periodic Fourier-space
    convolution on arbitrary non-uniform volume nodes using ``finufft``'s
    :math:`O(N + M \\log M)` NUFFT transforms.  Note that this evaluates a
    periodic spectral convolution and is intended as a standalone smooth-part
    building block rather than a drop-in free-space
    :class:`FlatironFMMVolumeSolver` backend.
    """
    if dim not in (2, 3):
        raise ValueError(f"finufft smooth backend requires dim in (2, 3), got {dim}")
    if domain_extent <= 0.0:
        raise ValueError(f"domain_extent must be positive, got {domain_extent!r}")

    if finufft_module is None:
        try:
            import finufft as finufft_module  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "make_finufft_smooth_backend requires the optional package 'finufft'. "
                "Install it with `pip install finufft`."
            ) from exc

    mode_tuple = (
        (int(n_modes),) * dim
        if isinstance(n_modes, (int, np.integer))
        else tuple(int(m) for m in n_modes)
    )
    if len(mode_tuple) != dim or any(m <= 0 for m in mode_tuple):
        raise ValueError(f"invalid n_modes={n_modes!r} for dim={dim}")

    origin = (
        np.zeros(dim, dtype=np.float64)
        if domain_origin is None
        else np.asarray(domain_origin, dtype=np.float64)
    )
    if origin.shape != (dim,):
        raise ValueError(f"domain_origin must have length {dim}, got {origin.shape}")

    scale_x = 2.0 * math.pi / float(domain_extent)
    # Standard centered FFT integer mode grids matching finufft modeord=0
    k_axes = [
        (np.arange(m, dtype=np.float64) - (m // 2)) * scale_x for m in mode_tuple
    ]
    k_mesh = np.meshgrid(*k_axes, indexing="ij")
    k_vec = np.stack([g.ravel() for g in k_mesh], axis=0)
    hat_vals = np.asarray(spectral_symbol(k_vec), dtype=np.complex128).reshape(mode_tuple)
    norm = 1.0 / (float(domain_extent) ** dim)

    t1_fn = getattr(finufft_module, f"nufft{dim}d1")
    t2_fn = getattr(finufft_module, f"nufft{dim}d2")

    def _backend(
        *,
        eps: float = eps,
        sources: np.ndarray,
        charges: np.ndarray,
        pg: int = 1,
        **_extra: Any,
    ) -> np.ndarray:
        _ = pg
        coords = [
            np.ascontiguousarray((sources[a] - origin[a]) * scale_x, dtype=np.float64)
            for a in range(dim)
        ]
        c_in = np.ascontiguousarray(charges, dtype=np.complex128)
        f_hat = t1_fn(*coords, c_in, mode_tuple, isign=-1, eps=float(eps))
        u_vals = t2_fn(*coords, f_hat * hat_vals * norm, isign=+1, eps=float(eps))
        return np.asarray(u_vals)

    return _backend


__all__ = [
    "FlatironFMMVolumeSolver",
    "FusedPointQuadList1Correction",
    "make_bhfmm2d_scalar_adapter",
    "make_finufft_smooth_backend",
    "make_flatiron_fmm_solver",
    "stokes_near_field_tables",
]
