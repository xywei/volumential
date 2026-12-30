# SPDX-License-Identifier: MIT
"""Shared Loopty dimensions, ragged tags, and Horner helper for local-ball."""

from __future__ import annotations

from typing import Any

from loopty import DType, Ragged, Real, dims


(
    n_panels,
    n_quads,
    n_pts,
    n_boxes,
    n_chunks,
    n_modes,
    n_rhs,
    q_ord,
    n_t,
    n_b,
    n_fine,
    blk,
    deg_p1,
    n_qbx_m,
) = dims(
    "n_panels n_quads n_pts n_boxes n_chunks n_modes n_rhs "
    "q_ord n_t n_b n_fine blk deg_p1 n_qbx_m"
)

bpts = Ragged("bpts")
cnbr = Ragged("cnbr")

T_val = DType("T_val", default=Real, kind="floating")


def _horner_expr(u: Any, poly_c: Any, deg_p1_c: int) -> Any:
    """Build an unrolled pure Horner polynomial expression for Loopty tracing."""
    val = poly_c[deg_p1_c - 1]
    for d in range(deg_p1_c - 2, -1, -1):
        val = val * u + poly_c[d]
    return val
