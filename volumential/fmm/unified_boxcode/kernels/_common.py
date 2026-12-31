# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Shared Loopty symbolic dimensions and polynomial/Chebyshev tracing helpers."""

from __future__ import annotations

from typing import Any

from loopty import DType, Ragged, Real, dims, let
from loopty.math import where


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


(
    n_pts,
    n_boxes,
    n_chunks,
    n_modes,
    n_pairs,
    n_m,
    n_k,
    n_n,
    n_blk,
    n_rhs,
    q_ord,
    tile_m,
    blk,
    deg_p1,
) = dims(
    "n_pts n_boxes n_chunks n_modes n_pairs n_m n_k n_n n_blk "
    "n_rhs q_ord tile_m blk deg_p1"
)

bpts = Ragged("bpts")
cnbr = Ragged("cnbr")
T_val = DType("T_val", default=Real, kind="floating")


def _horner_expr(u: Any, poly_c: Any, deg_p1: int) -> Any:
    """Build an unrolled pure Horner polynomial expression for Loopty tracing."""
    val = poly_c[deg_p1 - 1]
    for d in range(deg_p1 - 2, -1, -1):
        val = val * u + poly_c[d]
    return val


def _estrin_evenodd_expr(z: Any, z2: Any, poly_c: Any, deg_p1: int) -> Any:
    """Evaluate ``P_even(z^2) + z * P_odd(z^2)`` with half-depth FMA chains."""
    if deg_p1 <= 1:
        return poly_c[0]
    if deg_p1 == 2:
        return poly_c[0] + z * poly_c[1]
    last_e = deg_p1 - 1 if (deg_p1 - 1) % 2 == 0 else deg_p1 - 2
    ve = poly_c[last_e]
    for d in range(last_e - 2, -1, -2):
        ve = ve * z2 + poly_c[d]
    last_o = deg_p1 - 1 if (deg_p1 - 1) % 2 == 1 else deg_p1 - 2
    vo = poly_c[last_o]
    for d in range(last_o - 2, 0, -2):
        vo = vo * z2 + poly_c[d]
    return ve + z * vo


def _cheb_tuple(xi: Any, q_ord: int) -> tuple[Any, ...]:
    """Build scalar Chebyshev basis tuple ``(T_0(xi), ..., T_{q-1}(xi))``."""
    vals: list[Any] = [let(1.0 + 0.0 * xi)]
    if q_ord > 1:
        vals.append(let(xi))
    for k in range(2, q_ord):
        vals.append(let(2.0 * xi * vals[k - 1] - vals[k - 2]))
    return tuple(vals)


def _select_cheb(vals: tuple[Any, ...], idx: Any) -> Any:
    """Branchlessly select ``vals[idx]`` in registers (zero private arrays)."""
    res = vals[0]
    for k in range(1, len(vals)):
        res = where(idx == k, vals[k], res)
    return res


def _ant_term(
    coords: tuple[Any, ...],
    centers: tuple[Any, ...],
    wp: Any,
    inv_half_h: Any,
    idxs: tuple[Any, ...],
    q_ord: int,
) -> Any:
    """Single d-dimensional point contribution to Chebyshev mode *idxs*."""
    prod = wp
    for p, c, idx in zip(coords, centers, idxs, strict=True):
        prod = prod * _select_cheb(
            _cheb_tuple(let((p - c) * inv_half_h), q_ord), idx
        )
    return prod
