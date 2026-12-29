# SPDX-License-Identifier: MIT
"""Verified sparse block packing and operator conditioning diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class FallbackConditioningReport:
    """Lightweight conditioning report matching ``loopty.ConditioningReport``
    when running on ``loopty<0.16``.
    """

    name: str
    ok: bool
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    dynamic_range: float
    min_col_norm: float
    max_col_norm: float
    dead_columns: tuple[int, ...]
    dead_rows: tuple[int, ...]
    cond_2: float | None
    max_col_rel_err: float = 0.0
    frobenius_rel_err: float = 0.0


def _pack_sparse_verified_fallback(
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    mode: Literal[
        "structural", "relative", "row_relative", "frobenius"
    ] = "relative",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "operator",
) -> tuple[np.ndarray, np.ndarray]:
    """Column-relative verified sparse packing fallback for ``loopty<0.16``.

    Matches ``loopty.pack_sparse_verified`` semantics: never applies an absolute
    magnitude threshold, preserves small-norm columns (e.g. ``1/p!`` at
    :math:`p \\ge 18`), and raises :class:`ValueError` if any nonzero column
    would be silently dropped or exceed ``tol``.
    """
    if mode not in ("structural", "relative", "row_relative", "frobenius"):
        raise ValueError(
            f"unknown mode {mode!r}; expected 'structural', 'relative', "
            f"'row_relative', or 'frobenius'"
        )
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")

    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols == 0:
        return (
            np.zeros((1, max(n_rows, 1)), dtype=arr.dtype),
            np.zeros((1, max(n_rows, 1)), dtype=np.int32),
        )
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )
    col_norms = np.linalg.norm(work, axis=0)
    row_norms = np.linalg.norm(work, axis=1)
    frob_norm = float(np.linalg.norm(work))
    keep = arr != 0

    if mode != "structural" and tol_f > 0.0:
        sq = np.abs(work) ** 2
        if mode == "relative":
            for j in range(n_cols):
                cn = float(col_norms[j])
                if cn == 0.0:
                    keep[:, j] = False
                    continue
                cand_rows = np.flatnonzero(keep[:, j])
                if cand_rows.size == 0:
                    continue
                budget_sq = (tol_f * cn) ** 2
                order = cand_rows[np.argsort(sq[cand_rows, j], kind="mergesort")]
                acc_sq = 0.0
                dropped: list[int] = []
                for r in order:
                    e = float(sq[r, j])
                    if acc_sq + e <= budget_sq:
                        keep[r, j] = False
                        acc_sq += e
                        dropped.append(int(r))
                    else:
                        break
                while dropped:
                    if float(np.linalg.norm(work[~keep[:, j], j])) <= tol_f * cn:
                        break
                    keep[dropped.pop(), j] = True
        elif mode == "row_relative":
            for i in range(n_rows):
                rn = float(row_norms[i])
                if rn == 0.0:
                    keep[i, :] = False
                    continue
                cand_cols = np.flatnonzero(keep[i, :])
                if cand_cols.size == 0:
                    continue
                budget_sq = (tol_f * rn) ** 2
                order = cand_cols[np.argsort(sq[i, cand_cols], kind="mergesort")]
                acc_sq = 0.0
                dropped = []
                for c in order:
                    e = float(sq[i, c])
                    if acc_sq + e <= budget_sq:
                        keep[i, c] = False
                        acc_sq += e
                        dropped.append(int(c))
                    else:
                        break
                while dropped:
                    if float(np.linalg.norm(work[i, ~keep[i, :]])) <= tol_f * rn:
                        break
                    keep[i, dropped.pop()] = True
        elif mode == "frobenius" and frob_norm > 0.0:
            cand_flat = np.flatnonzero(keep.ravel())
            if cand_flat.size > 0:
                sq_flat = sq.ravel()
                order = cand_flat[np.argsort(sq_flat[cand_flat], kind="mergesort")]
                keep_flat = keep.ravel()
                budget_sq = (tol_f * frob_norm) ** 2
                acc_sq = 0.0
                dropped = []
                for idx_f in order:
                    e = float(sq_flat[idx_f])
                    if acc_sq + e <= budget_sq:
                        keep_flat[idx_f] = False
                        acc_sq += e
                        dropped.append(int(idx_f))
                    else:
                        break
                while dropped:
                    if float(np.linalg.norm(work[~keep])) <= tol_f * frob_norm:
                        break
                    keep_flat[dropped.pop()] = True

    hat = np.where(keep, work, 0.0)
    hat_col_norms = np.linalg.norm(hat, axis=0)
    hat_row_norms = np.linalg.norm(hat, axis=1)
    dropped_cols = tuple(
        int(j)
        for j in range(n_cols)
        if col_norms[j] > 0.0 and hat_col_norms[j] == 0.0
    )
    dropped_rows = tuple(
        int(i)
        for i in range(n_rows)
        if row_norms[i] > 0.0 and hat_row_norms[i] == 0.0
    )
    if dropped_cols and not allow_dropped_columns:
        raise ValueError(
            f"pack_sparse_block_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_cols)} nonzero column(s) dropped"
        )
    if dropped_rows and not allow_dropped_rows:
        raise ValueError(
            f"pack_sparse_block_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_rows)} nonzero row(s) dropped"
        )
    diff = work - hat
    nz_cols = col_norms > 0.0
    max_col_rel = (
        float(np.max(np.linalg.norm(diff[:, nz_cols], axis=0) / col_norms[nz_cols]))
        if np.any(nz_cols)
        else 0.0
    )
    if mode == "relative" and max_col_rel > tol_f * (1.0 + 1e-12):
        raise ValueError(
            f"pack_sparse_block_verified({name!r}) exceeded tol={tol_f:.3e}: "
            f"max_col_rel_err={max_col_rel:.3e}"
        )

    row_counts = np.sum(keep, axis=1)
    k_max = max(int(np.max(row_counts)), 1)
    vals = np.zeros((k_max, n_rows), dtype=arr.dtype)
    cols = np.zeros((k_max, n_rows), dtype=np.int32)
    for r in range(n_rows):
        c_idx = np.flatnonzero(keep[r])
        if c_idx.size > 0:
            vals[: c_idx.size, r] = arr[r, c_idx]
            cols[: c_idx.size, r] = c_idx.astype(np.int32)
    return np.ascontiguousarray(vals), np.ascontiguousarray(cols)


def pack_sparse_block_verified(
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    mode: Literal[
        "structural", "relative", "row_relative", "frobenius"
    ] = "relative",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "operator",
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a sparse ``(n_out, n_in)`` matrix into verified ``(k_max, n_out)``
    ``(vals, cols)`` arrays using ``loopty.pack_sparse_verified`` when available.

    Uses column-relative compression by default (``mode="relative"``,
    ``allow_dropped_columns=False``) so small-norm high-degree modes (such as
    ``1/p!`` at :math:`p \\ge 18`) are never silently zeroed out. Falls back to
    an identical column-relative verified packer on ``loopty<0.16``.
    """
    arr = np.asarray(mat)
    n_out, n_in = arr.shape
    if n_out == 0 or n_in == 0:
        return (
            np.zeros((1, max(n_out, 1)), dtype=arr.dtype),
            np.zeros((1, max(n_out, 1)), dtype=np.int32),
        )
    try:
        import loopty

        pack_fn = getattr(loopty, "pack_sparse_verified", None)
    except Exception:
        pack_fn = None

    if callable(pack_fn):
        packed: Any = pack_fn(
            arr,
            tol=tol,
            mode=mode,
            allow_dropped_columns=allow_dropped_columns,
            allow_dropped_rows=allow_dropped_rows,
            name=name,
        )
        max_nnz = int(packed.val.shape[1])
        if max_nnz == 0:
            return (
                np.zeros((1, n_out), dtype=arr.dtype),
                np.zeros((1, n_out), dtype=np.int32),
            )
        return (
            np.ascontiguousarray(packed.val.T, dtype=arr.dtype),
            np.ascontiguousarray(packed.col.T, dtype=np.int32),
        )

    return _pack_sparse_verified_fallback(
        arr,
        tol=tol,
        mode=mode,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name,
    )


def equilibrate_operator_pair_verified(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    *,
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str = "operator_pair",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equilibrate a two-stage matrix product ``B @ A`` using exact diagonal
    scaling ``(B @ diag(d), diag(1/d) @ A, d)``.

    Delegates to ``loopty.equilibrate_operator_pair`` when available (``loopty``
    ``>= 0.16`` / ``#858``), and falls back to the identical geometric-mean
    radix-2 equilibration on ``loopty 0.15.x``.
    """
    try:
        import loopty

        eq_fn = getattr(loopty, "equilibrate_operator_pair", None)
    except Exception:
        eq_fn = None

    if callable(eq_fn):
        eq: Any = eq_fn(b_mat, a_mat, radix2=radix2, norm=norm, name=name)
        return (
            np.asarray(eq.B_scaled),
            np.asarray(eq.A_scaled),
            np.asarray(eq.scale, dtype=np.float64),
        )

    b_arr = np.asarray(b_mat)
    a_arr = np.asarray(a_mat)
    if b_arr.ndim != 2 or a_arr.ndim != 2 or b_arr.shape[1] != a_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes for {name}: B={b_arr.shape}, A={a_arr.shape}"
        )
    k = int(b_arr.shape[1])
    ord_val: int | float = {"l2": 2, "l1": 1, "linf": np.inf}[norm]
    b_norms = np.linalg.norm(b_arr, ord=ord_val, axis=0)
    a_norms = np.linalg.norm(a_arr, ord=ord_val, axis=1)
    d = np.ones(k, dtype=np.float64)
    inv_d = np.ones(k, dtype=np.float64)
    both_nz = (a_norms > 0.0) & (b_norms > 0.0)
    if np.any(both_nz):
        log2_ratio = 0.5 * (np.log2(a_norms[both_nz]) - np.log2(b_norms[both_nz]))
        if radix2:
            exp_i = np.clip(np.rint(log2_ratio).astype(np.int64), -500, 500)
            d[both_nz] = np.ldexp(1.0, exp_i)
            inv_d[both_nz] = np.ldexp(1.0, -exp_i)
        else:
            d[both_nz] = np.exp2(log2_ratio)
            inv_d[both_nz] = np.exp2(-log2_ratio)
    b_scaled = np.ascontiguousarray(b_arr * d[None, :], dtype=b_arr.dtype)
    a_scaled = np.ascontiguousarray(a_arr * inv_d[:, None], dtype=a_arr.dtype)
    return b_scaled, a_scaled, d


def audit_operator_conditioning(
    matrix_or_tables: Any,
    *,
    name: str = "operator",
    dynamic_range_warn: float = 1e8,
    dynamic_range_fail: float = 1e12,
    compute_svd_cond: bool = True,
) -> Any:
    """Audit operator conditioning via ``loopty.check_conditioning`` (with
    clean fallback on ``loopty<0.16``).
    """
    try:
        import loopty

        chk_fn = getattr(loopty, "check_conditioning", None)
    except Exception:
        chk_fn = None

    if callable(chk_fn):
        return chk_fn(
            matrix_or_tables,
            name=name,
            dynamic_range_warn=dynamic_range_warn,
            dynamic_range_fail=dynamic_range_fail,
            compute_svd_cond=compute_svd_cond,
        )

    arr = np.asarray(matrix_or_tables)
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )
    if work.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {work.shape}")
    col_norms = np.linalg.norm(work, axis=0)
    row_norms = np.linalg.norm(work, axis=1)
    nz_cols = col_norms[col_norms > 0.0]
    min_cn = float(np.min(nz_cols)) if nz_cols.size > 0 else 0.0
    max_cn = float(np.max(nz_cols)) if nz_cols.size > 0 else 0.0
    dyn = max_cn / min_cn if min_cn > 0.0 else 1.0
    dead_cols = tuple(int(j) for j in range(work.shape[1]) if col_norms[j] == 0.0)
    dead_rows = tuple(int(i) for i in range(work.shape[0]) if row_norms[i] == 0.0)
    cond_2: float | None = None
    if compute_svd_cond and work.size > 0:
        svals = np.linalg.svd(work, compute_uv=False)
        nz_s = svals[svals > 0.0]
        cond_2 = float(nz_s[0] / nz_s[-1]) if nz_s.size > 0 else math.inf
    warns: list[str] = []
    errs: list[str] = []
    if dyn > dynamic_range_fail:
        errs.append(f"{name}: dynamic_range={dyn:.3e} > {dynamic_range_fail:.3e}")
    elif dyn > dynamic_range_warn:
        warns.append(f"{name}: dynamic_range={dyn:.3e} > {dynamic_range_warn:.3e}")
    return FallbackConditioningReport(
        name=name,
        ok=len(errs) == 0,
        warnings=tuple(warns),
        errors=tuple(errs),
        dynamic_range=dyn,
        min_col_norm=min_cn,
        max_col_norm=max_cn,
        dead_columns=dead_cols,
        dead_rows=dead_rows,
        cond_2=cond_2,
    )


def audit_sparse_pack(
    dense: np.ndarray,
    vals: np.ndarray,
    cols: np.ndarray,
    *,
    tol: float = 1e-14,
    name: str = "sparse_operator",
    allow_dropped_columns: bool = False,
) -> Any:
    """Verify ``(k_max, n_out)`` packed sparse tables against *dense* via
    ``loopty.check_sparse_pack`` (with fallback on ``loopty<0.16``).
    """
    try:
        import loopty

        chk_fn = getattr(loopty, "check_sparse_pack", None)
    except Exception:
        chk_fn = None

    if callable(chk_fn):
        return chk_fn(
            dense,
            vals.T,
            cols.T,
            tol=tol,
            name=name,
            allow_dropped_columns=allow_dropped_columns,
        )

    dense_arr = np.asarray(dense)
    work = np.asarray(
        dense_arr,
        dtype=np.complex128 if np.iscomplexobj(dense_arr) else np.float64,
    )
    n_rows, n_cols = work.shape
    hat = np.zeros_like(work)
    k_max = int(vals.shape[0])
    for k in range(k_max):
        v_k = vals[k]
        c_k = cols[k]
        for r in range(n_rows):
            if v_k[r] != 0:
                hat[r, int(c_k[r])] += v_k[r]
    col_norms = np.linalg.norm(work, axis=0)
    hat_col_norms = np.linalg.norm(hat, axis=0)
    dropped = tuple(
        int(j)
        for j in range(n_cols)
        if col_norms[j] > 0.0 and hat_col_norms[j] == 0.0
    )
    diff = work - hat
    nz_cols = col_norms > 0.0
    max_col_rel = (
        float(np.max(np.linalg.norm(diff[:, nz_cols], axis=0) / col_norms[nz_cols]))
        if np.any(nz_cols)
        else 0.0
    )
    frob = float(np.linalg.norm(work))
    frob_rel = float(np.linalg.norm(diff) / frob) if frob > 0.0 else 0.0
    nz_vals = col_norms[nz_cols]
    min_cn = float(np.min(nz_vals)) if nz_vals.size > 0 else 0.0
    max_cn = float(np.max(nz_vals)) if nz_vals.size > 0 else 0.0
    dyn = max_cn / min_cn if min_cn > 0.0 else 1.0
    errs: list[str] = []
    if dropped and not allow_dropped_columns:
        errs.append(f"{name}: {len(dropped)} nonzero columns dropped")
    if max_col_rel > float(tol) * (1.0 + 1e-12):
        errs.append(f"{name}: max_col_rel_err={max_col_rel:.3e} > tol={tol:.3e}")
    return FallbackConditioningReport(
        name=name,
        ok=len(errs) == 0,
        warnings=(),
        errors=tuple(errs),
        dynamic_range=dyn,
        min_col_norm=min_cn,
        max_col_norm=max_cn,
        dead_columns=dropped,
        dead_rows=(),
        cond_2=None,
        max_col_rel_err=max_col_rel,
        frobenius_rel_err=frob_rel,
    )


def pack_sparse_block_matrix(
    mat: np.ndarray, *, tol: float = 1e-14
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a structurally sparse ``(n_out, n_in)`` matrix into ``(k_max, n_out)``
    value/col arrays using column-relative verified compression.
    """
    return pack_sparse_block_verified(
        mat,
        tol=tol,
        mode="relative",
        allow_dropped_columns=False,
        name="sparse_block",
    )


