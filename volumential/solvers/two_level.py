# SPDX-License-Identifier: MIT
"""Two-level Lippmann-Schwinger and volume-scattering preconditioners & solver."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.solvers.krylov import (
    KrylovSolveResult,
    fgmres,
    gmres,
    resolve_solver_precision_budget,
)
from volumential.solvers.mixed_precision._fgmres import (
    _as_mv,
    _is_cl_array,
    _match_residency,
    _SchedKind,
    _VectorOps,
)


TwoLevelSolveResult = KrylovSolveResult
PreconditionerMode = Literal[
    "auto", "fredholm", "coarse_only", "additive", "multiplicative"
]


def _lagrange_eval_matrix_1d(
    src_nodes: np.ndarray, tgt_nodes: np.ndarray
) -> np.ndarray:
    """Build 1D barycentric Lagrange interpolation matrix *src* -> *tgt*."""
    s = np.asarray(src_nodes, dtype=np.float64)
    t = np.asarray(tgt_nodes, dtype=np.float64)
    diff_s = s[:, None] - s[None, :]
    np.fill_diagonal(diff_s, 1.0)
    bary = 1.0 / np.prod(diff_s, axis=1)
    dist = t[:, None] - s[None, :]
    zero_mask = np.abs(dist) <= 1e-15
    safe_dist = np.where(zero_mask, 1.0, dist)
    weights = bary[None, :] / safe_dist
    mat = weights / np.sum(weights, axis=1, keepdims=True)
    if np.any(zero_mask):
        rows, cols = np.nonzero(zero_mask)
        mat[rows, :] = 0.0
        mat[rows, cols] = 1.0
    return np.ascontiguousarray(mat, dtype=np.float64)


def _axis_transfer_1d(
    fine_q: int, coarse_q: int, ratio: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D prolongation ``(ratio*fine_q, coarse_q)`` and ``L^2`` restriction."""
    if fine_q < 1 or coarse_q < 1 or ratio < 1:
        raise ValueError(
            f"fine_q, coarse_q, ratio must be >= 1; got {(fine_q, coarse_q, ratio)}"
        )
    if ratio * fine_q < coarse_q:
        raise ValueError(
            f"Fine space (ratio * fine_q = {ratio * fine_q}) must have at least "
            f"as many 1D DOFs as coarse space (coarse_q = {coarse_q})"
        )
    xi_c, _ = leggauss(coarse_q)
    xi_f, w_f = leggauss(fine_q)
    fine_pts = np.concatenate(
        [-1.0 + (2.0 * s + 1.0 + xi_f) / ratio for s in range(ratio)]
    )
    fine_w = np.tile(w_f / ratio, ratio)
    p1d = _lagrange_eval_matrix_1d(xi_c, fine_pts)
    gram = (p1d.T * fine_w[None, :]) @ p1d
    r1d = np.linalg.solve(gram, p1d.T * fine_w[None, :])
    return (
        np.ascontiguousarray(p1d, dtype=np.float64),
        np.ascontiguousarray(r1d, dtype=np.float64),
    )


def _normalize_per_axis(
    val: int | tuple[int, ...], dim: int, name: str
) -> tuple[int, ...]:
    """Normalize an integer or ``dim``-tuple box count per axis."""
    if isinstance(val, (int, np.integer)):
        out = (int(val),) * dim
    else:
        out = tuple(int(v) for v in val)
    if len(out) != dim or any(v < 1 for v in out):
        raise ValueError(f"{name} must be positive int or {dim}-tuple, got {val!r}")
    return out


def _apply_separable_1d(
    arr: np.ndarray,
    mats: tuple[np.ndarray, ...],
    *,
    in_axes: tuple[int, ...],
) -> np.ndarray:
    """Contract 1D operators along *in_axes* without forming a dense matrix."""
    out = arr
    for ax, mat in zip(in_axes, mats, strict=True):
        out = np.tensordot(out, mat, axes=([ax], [1]))
        out = np.moveaxis(out, -1, ax)
    return np.ascontiguousarray(out)


@dataclass(frozen=True)
class BoxTransferOperators:
    """Separable polynomial prolongation and ``L^2`` restriction on box grids.

    Supports p-coarsening (``coarse_q_order < fine_q_order``), h-coarsening
    (``fine_n_boxes_per_axis = ratio * coarse_n_boxes_per_axis``), and combined
    hp-coarsening in 1D, 2D, and 3D. Satisfies the projection identity
    :math:`R P = I_c` to machine precision.
    """

    dim: int
    fine_q_order: int
    coarse_q_order: int
    fine_n_boxes_per_axis: tuple[int, ...]
    coarse_n_boxes_per_axis: tuple[int, ...]
    p_1d: tuple[np.ndarray, ...]
    r_1d: tuple[np.ndarray, ...]
    fine_box_perm: np.ndarray | None = None
    fine_box_inv_perm: np.ndarray | None = None
    coarse_box_perm: np.ndarray | None = None
    coarse_box_inv_perm: np.ndarray | None = None

    @property
    def n_fine_boxes(self) -> int:
        """Total number of fine leaf boxes."""
        return int(math.prod(self.fine_n_boxes_per_axis))

    @property
    def n_coarse_boxes(self) -> int:
        """Total number of coarse leaf boxes."""
        return int(math.prod(self.coarse_n_boxes_per_axis))

    @property
    def n_fine(self) -> int:
        """Total number of fine quadrature DOFs."""
        return self.n_fine_boxes * (self.fine_q_order**self.dim)

    @property
    def n_coarse(self) -> int:
        """Total number of coarse quadrature DOFs."""
        return self.n_coarse_boxes * (self.coarse_q_order**self.dim)

    def _ratios(self) -> tuple[int, ...]:
        return tuple(
            nf // nc
            for nf, nc in zip(
                self.fine_n_boxes_per_axis, self.coarse_n_boxes_per_axis, strict=True
            )
        )

    def prolong(self, x_coarse: Any) -> Any:
        """Interpolate a coarse box-node vector onto the fine box-node grid."""
        is_dev = _is_cl_array(x_coarse)
        q = getattr(x_coarse, "queue", None) if is_dev else None
        arr = (
            x_coarse.get(queue=q) if is_dev else np.asarray(x_coarse)
        ).ravel()
        if arr.size != self.n_coarse:
            raise ValueError(
                f"Expected coarse vector of length {self.n_coarse}, got {arr.size}"
            )
        d = self.dim
        nq_c, nq_f = self.coarse_q_order**d, self.fine_q_order**d
        ratios = self._ratios()
        boxes_c = arr.reshape(self.n_coarse_boxes, nq_c)
        if self.coarse_box_inv_perm is not None:
            boxes_c = boxes_c[self.coarse_box_inv_perm]
        grid_c = boxes_c.reshape(
            *self.coarse_n_boxes_per_axis, *(self.coarse_q_order,) * d
        )
        fine_local = _apply_separable_1d(
            grid_c, self.p_1d, in_axes=tuple(range(d, 2 * d))
        )
        # Split each local axis (ratio_a * fine_q_order) -> (ratio_a, fine_q_order)
        split_shape = (
            *self.coarse_n_boxes_per_axis,
            *(dim_sz for r in ratios for dim_sz in (r, self.fine_q_order)),
        )
        t = fine_local.reshape(split_shape)
        # Reorder to (cb_0, r_0, cb_1, r_1, ..., fq_0, fq_1, ...)
        perm_axes = [
            idx
            for a in range(d)
            for idx in (a, d + 2 * a)
        ] + [d + 2 * a + 1 for a in range(d)]
        boxes_f = np.transpose(t, perm_axes).reshape(self.n_fine_boxes, nq_f)
        if self.fine_box_perm is not None:
            boxes_f = boxes_f[self.fine_box_perm]
        out = np.ascontiguousarray(boxes_f.ravel(), dtype=arr.dtype)
        return _match_residency(out, is_dev, q, out.dtype) if is_dev else out

    def restrict(self, x_fine: Any) -> Any:
        """Project a fine box-node vector onto the coarse box-node grid (``L^2``)."""
        is_dev = _is_cl_array(x_fine)
        q = getattr(x_fine, "queue", None) if is_dev else None
        arr = (x_fine.get(queue=q) if is_dev else np.asarray(x_fine)).ravel()
        if arr.size != self.n_fine:
            raise ValueError(
                f"Expected fine vector of length {self.n_fine}, got {arr.size}"
            )
        d = self.dim
        nq_c, nq_f = self.coarse_q_order**d, self.fine_q_order**d
        ratios = self._ratios()
        boxes_f = arr.reshape(self.n_fine_boxes, nq_f)
        if self.fine_box_inv_perm is not None:
            boxes_f = boxes_f[self.fine_box_inv_perm]
        # Reshape (cb_0, r_0, cb_1, r_1, ..., fq_0, fq_1, ...)
        interleaved_shape = (
            *(sz for nc, r in zip(self.coarse_n_boxes_per_axis, ratios, strict=True)
              for sz in (nc, r)),
            *(self.fine_q_order,) * d,
        )
        t = boxes_f.reshape(interleaved_shape)
        # Reorder to (cb_0, ..., cb_{d-1}, r_0, fq_0, r_1, fq_1, ...)
        perm_axes = [2 * a for a in range(d)] + [
            idx for a in range(d) for idx in (2 * a + 1, 2 * d + a)
        ]
        grouped_shape = (
            *self.coarse_n_boxes_per_axis,
            *(r * self.fine_q_order for r in ratios),
        )
        grouped = np.transpose(t, perm_axes).reshape(grouped_shape)
        grid_c = _apply_separable_1d(
            grouped, self.r_1d, in_axes=tuple(range(d, 2 * d))
        )
        boxes_c = grid_c.reshape(self.n_coarse_boxes, nq_c)
        if self.coarse_box_perm is not None:
            boxes_c = boxes_c[self.coarse_box_perm]
        out = np.ascontiguousarray(boxes_c.ravel(), dtype=arr.dtype)
        return _match_residency(out, is_dev, q, out.dtype) if is_dev else out


def _invert_perm(
    perm: np.ndarray | None, n: int, name: str
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate a box permutation of length *n* and return ``(perm, inv_perm)``."""
    if perm is None:
        return None, None
    p = np.ascontiguousarray(perm, dtype=np.int64).ravel()
    if p.size != n:
        raise ValueError(f"{name} length {p.size} != expected {n} boxes")
    inv = np.empty(n, dtype=np.int64)
    inv[p] = np.arange(n, dtype=np.int64)
    if np.unique(p).size != n or int(p.min()) < 0 or int(p.max()) >= n:
        raise ValueError(f"{name} must be a valid permutation of 0..{n - 1}")
    return p, inv


def build_box_transfer_operators(
    dim: int,
    fine_q_order: int,
    coarse_q_order: int,
    *,
    fine_n_boxes_per_axis: int | tuple[int, ...] = 1,
    coarse_n_boxes_per_axis: int | tuple[int, ...] | None = None,
    fine_box_perm: np.ndarray | None = None,
    coarse_box_perm: np.ndarray | None = None,
) -> BoxTransferOperators:
    """Build exact high-order ``P`` / ``R`` transfer operators for tensor box grids.

    :arg dim: spatial dimension (1, 2, or 3).
    :arg fine_q_order: 1D Gauss-Legendre order on the fine grid.
    :arg coarse_q_order: 1D Gauss-Legendre order on the coarse grid.
    :arg fine_n_boxes_per_axis: boxes per axis on the fine grid.
    :arg coarse_n_boxes_per_axis: boxes per axis on the coarse grid (defaults
        to *fine_n_boxes_per_axis* for pure p-coarsening).
    :arg fine_box_perm: optional permutation mapping lexicographic box index to
        the solver's fine box ordering (e.g., Morton leaf order).
    :arg coarse_box_perm: optional permutation mapping lexicographic coarse box
        index to the coarse solver's box ordering.
    """
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2, or 3; got {dim!r}")
    fn = _normalize_per_axis(fine_n_boxes_per_axis, d, "fine_n_boxes_per_axis")
    cn = (
        fn
        if coarse_n_boxes_per_axis is None
        else _normalize_per_axis(
            coarse_n_boxes_per_axis, d, "coarse_n_boxes_per_axis"
        )
    )
    ratios = []
    for a, (nf, nc) in enumerate(zip(fn, cn, strict=True)):
        if nf % nc != 0:
            raise ValueError(
                f"fine_n_boxes_per_axis[{a}]={nf} must be a multiple of "
                f"coarse_n_boxes_per_axis[{a}]={nc}"
            )
        ratios.append(nf // nc)
    pairs = [
        _axis_transfer_1d(int(fine_q_order), int(coarse_q_order), r)
        for r in ratios
    ]
    p_1d = tuple(p for p, _ in pairs)
    r_1d = tuple(r for _, r in pairs)
    fp, fip = _invert_perm(fine_box_perm, int(math.prod(fn)), "fine_box_perm")
    cp, cip = _invert_perm(coarse_box_perm, int(math.prod(cn)), "coarse_box_perm")
    return BoxTransferOperators(
        dim=d,
        fine_q_order=int(fine_q_order),
        coarse_q_order=int(coarse_q_order),
        fine_n_boxes_per_axis=fn,
        coarse_n_boxes_per_axis=cn,
        p_1d=p_1d,
        r_1d=r_1d,
        fine_box_perm=fp,
        fine_box_inv_perm=fip,
        coarse_box_perm=cp,
        coarse_box_inv_perm=cip,
    )


def build_lippmann_schwinger_operator(
    potential_apply: Callable[[Any], Any] | Any,
    contrast: Any,
    *,
    wavenumber: float | complex = 1.0,
    sign: float = 1.0,
    contrast_side: Literal["left", "right"] = "left",
) -> Callable[[Any], Any]:
    """Construct the second-kind volume-scattering operator :math:`I + s k^2 q V`.

    :arg potential_apply: volume-potential evaluator ``V[f]`` (callable or
        ``LinearOperator``).
    :arg contrast: scalar or nodal array representing the scatterer contrast
        :math:`q(x)`.
    :arg wavenumber: wavenumber :math:`k` (Helmholtz) or screening parameter
        :math:`\\lambda` (Yukawa); enters as ``sign * (wavenumber ** 2)``.
        Pass ``wavenumber=1.0`` when *contrast* already includes :math:`k^2`.
    :arg sign: sign multiplier (``+1.0`` for :math:`I + k^2 q V`, ``-1.0`` for
        :math:`I - k^2 q V`).
    :arg contrast_side: ``"left"`` for :math:`(I + s k^2 q V) u` or
        ``"right"`` for :math:`(I + s k^2 V (q u))`.
    """
    if contrast_side not in ("left", "right"):
        raise ValueError(
            f"contrast_side must be 'left' or 'right', got {contrast_side!r}"
        )
    v_op = _as_mv(potential_apply)
    coeff = complex(sign) * (complex(wavenumber) ** 2)
    is_real_coeff = coeff.imag == 0.0
    eff_coeff: float | complex = float(coeff.real) if is_real_coeff else coeff
    if np.isscalar(contrast):
        raw_c = np.asarray(contrast).item()
        c_val: Any = (
            eff_coeff * complex(raw_c)
            if isinstance(raw_c, (complex, np.complexfloating))
            else eff_coeff * float(raw_c)
        )
    else:
        c_val = eff_coeff * np.asarray(contrast)

    if contrast_side == "left":
        return lambda u: u + c_val * v_op(u)
    return lambda u: u + v_op(c_val * u)


class TwoLevelPreconditioner:
    """Two-level preconditioner for Lippmann-Schwinger / volume-scattering IEs.

    Combines an inexpensive coarse-grid or low-order volume-scattering solver
    with optional prolongation/restriction transfer operators (*P*, *R*) and
    optional fine-grid smoothing:

    - ``mode="fredholm"`` (default with *P*, *R*):
      :math:`M(r) = (I - P R) r + P A_c^{-1} R r` (Brakhage/Atkinson/Nystrom
      two-grid preconditioner for second-kind Fredholm operators; requires
      **zero** fine-grid matvecs per application).
    - ``mode="coarse_only"`` (default without *P*, *R*):
      :math:`M(r) = A_c^{-1} r` (same-grid low-order / coarse-tolerance /
      reduced-precision operator preconditioner).
    - ``mode="additive"``:
      :math:`M(r) = S(r) + P A_c^{-1} R r` (with :math:`S = I - P R` if no
      smoother is given).
    - ``mode="multiplicative"``:
      V-cycle using *smoother*, *fine_matvec*, and coarse-grid residual
      correction.

    Implements the adaptive FGMRES preconditioner protocol (``apply_step``,
    ``inner_matvecs``) as well as plain ``__call__`` so it plugs into both
    :func:`~volumential.solvers.mixed_precision.fgmres` and
    :func:`~volumential.solvers.krylov.gmres`.
    """

    def __init__(
        self,
        *,
        coarse_matvec: Callable[[Any], Any] | Any | None = None,
        coarse_solve: Callable[[Any], Any] | None = None,
        prolong: Callable[[Any], Any] | None = None,
        restrict: Callable[[Any], Any] | None = None,
        transfer: BoxTransferOperators | None = None,
        fine_matvec: Callable[[Any], Any] | Any | None = None,
        smoother: Callable[[Any], Any] | Any | None = None,
        mode: PreconditionerMode = "auto",
        coarse_solver: Literal["gmres", "fgmres"] = "gmres",
        coarse_rtol: float = 1e-2,
        coarse_rtol_max: float = 1e-1,
        coarse_tol_schedule: _SchedKind = "adaptive",
        target_rtol: float = 1e-10,
        coarse_maxiter: int = 80,
        coarse_restart: int | None = None,
        coarse_dtype: np.dtype[Any] | type | None = None,
        precision_budget: Any | None = None,
        post_smooth: bool = True,
        queue: Any | None = None,
    ) -> None:
        if coarse_matvec is None and coarse_solve is None:
            raise ValueError("Specify at least one of coarse_matvec or coarse_solve")
        if transfer is not None:
            if prolong is not None or restrict is not None:
                raise ValueError("Cannot pass both transfer= and prolong=/restrict=")
            prolong, restrict = transfer.prolong, transfer.restrict
        if (prolong is None) != (restrict is None):
            raise ValueError("prolong and restrict must be provided together")
        if coarse_solver not in ("gmres", "fgmres"):
            raise ValueError(f"Unknown coarse_solver={coarse_solver!r}")
        if mode not in (
            "auto", "fredholm", "coarse_only", "additive", "multiplicative"
        ):
            raise ValueError(f"Unknown preconditioner mode={mode!r}")

        has_tr = prolong is not None and restrict is not None
        if mode == "auto":
            if smoother is not None and fine_matvec is not None:
                eff_mode: PreconditionerMode = "multiplicative"
            elif smoother is not None:
                eff_mode = "additive"
            elif has_tr:
                eff_mode = "fredholm"
            else:
                eff_mode = "coarse_only"
        else:
            eff_mode = mode
        if eff_mode == "multiplicative" and fine_matvec is None:
            raise ValueError("mode='multiplicative' requires fine_matvec=...")
        if eff_mode == "fredholm" and not has_tr:
            eff_mode = "coarse_only"

        self._coarse_mv = None if coarse_matvec is None else _as_mv(coarse_matvec)
        self._coarse_solve = coarse_solve
        self._prolong = prolong
        self._restrict = restrict
        self._fine_mv = None if fine_matvec is None else _as_mv(fine_matvec)
        self._smoother = None if smoother is None else _as_mv(smoother)
        self.mode: PreconditionerMode = eff_mode
        self.coarse_solver = coarse_solver
        self.coarse_rtol = float(coarse_rtol)
        self.coarse_rtol_max = float(max(coarse_rtol, coarse_rtol_max))
        self.coarse_tol_schedule: _SchedKind = coarse_tol_schedule
        self.target_rtol = float(target_rtol)
        self.coarse_maxiter = int(coarse_maxiter)
        self.coarse_restart = coarse_restart
        self.coarse_dtype = coarse_dtype
        self.precision_budget = precision_budget
        self.post_smooth = bool(post_smooth)
        self.queue = queue

        self.coarse_solves: int = 0
        self.inner_matvecs: int = 0
        self.coarse_time_s: float = 0.0
        self.transfer_time_s: float = 0.0
        self.smoother_calls: int = 0
        self.precision_report: dict[str, Any] | None = None
        self._resolved_coarse_dtype: np.dtype[Any] | None = None

    def _effective_coarse_tol(self, rel_res: float) -> float:
        """Compute inner coarse tolerance for current outer relative residual."""
        t0, t1 = self.coarse_rtol, self.coarse_rtol_max
        if self.coarse_tol_schedule == "fixed":
            return t0
        r = max(float(rel_res), 1e-300)
        if self.coarse_tol_schedule == "eisenstat_walker":
            return max(t0, min(t1, 0.5 * math.sqrt(r)))
        if self.coarse_tol_schedule == "adaptive":
            return max(t0, min(t1, 0.1 * self.target_rtol / r))
        raise ValueError(f"Unknown coarse_tol_schedule={self.coarse_tol_schedule!r}")

    def _solve_coarse(self, r_c: Any, *, rel_res: float) -> Any:
        """Approximately solve :math:`A_c e_c = r_c` with unit-norm scaling."""
        q = self.queue or (
            getattr(r_c, "queue", None) if _is_cl_array(r_c) else None
        )
        ops_c = _VectorOps.from_array(r_c, queue=q)
        rn = ops_c.norm(r_c)
        if rn == 0.0 or not math.isfinite(rn):
            return ops_c.zeros()

        eff_tol = self._effective_coarse_tol(rel_res)
        work_dt, pb_info = resolve_solver_precision_budget(
            self.precision_budget, r_c, rtol=eff_tol, dtype=self.coarse_dtype
        )
        if pb_info is not None:
            self.precision_report = pb_info
        c_dt = ops_c.dtype if work_dt is None else np.dtype(work_dt)
        self._resolved_coarse_dtype = c_dt

        t0 = time.perf_counter()
        if self._coarse_solve is not None:
            r_in = (
                _match_residency(
                    ops_c.scale(r_c, 1.0 / rn), ops_c.is_device, ops_c.queue, c_dt
                )
                if c_dt != ops_c.dtype
                else r_c
            )
            z_raw = self._coarse_solve(r_in)
            z_c = (
                ops_c.scale(
                    _match_residency(
                        z_raw, ops_c.is_device, ops_c.queue, ops_c.dtype
                    ),
                    rn,
                )
                if c_dt != ops_c.dtype
                else ops_c.coerce(z_raw)
            )
            self.coarse_solves += 1
            self.inner_matvecs += 1
        else:
            assert self._coarse_mv is not None
            r_unit = _match_residency(
                ops_c.scale(r_c, 1.0 / rn), ops_c.is_device, ops_c.queue, c_dt
            )
            solver_fn = fgmres if self.coarse_solver == "fgmres" else gmres
            res_c = solver_fn(
                self._coarse_mv,
                r_unit,
                rtol=eff_tol,
                atol=0.0,
                maxiter=self.coarse_maxiter,
                restart=self.coarse_restart,
                queue=ops_c.queue,
                dtype=c_dt,
            )
            z_c = ops_c.scale(
                _match_residency(res_c.x, ops_c.is_device, ops_c.queue, ops_c.dtype),
                rn,
            )
            self.coarse_solves += 1
            self.inner_matvecs += int(res_c.outer_fp64_matvecs)
        self.coarse_time_s += time.perf_counter() - t0
        return z_c

    def _apply_restrict(self, v: Any) -> Any:
        if self._restrict is None:
            return v
        t0 = time.perf_counter()
        out = self._restrict(v)
        self.transfer_time_s += time.perf_counter() - t0
        return out

    def _apply_prolong(self, v: Any) -> Any:
        if self._prolong is None:
            return v
        t0 = time.perf_counter()
        out = self._prolong(v)
        self.transfer_time_s += time.perf_counter() - t0
        return out

    def apply_step(
        self, v: Any, *, rel_res: float = 1.0, outer_step: int = 0
    ) -> Any:
        """Apply the two-level preconditioner to fine-grid residual *v*."""
        _ = outer_step
        q = self.queue or (getattr(v, "queue", None) if _is_cl_array(v) else None)
        ops = _VectorOps.from_array(v, queue=q)
        vf = ops.coerce(v)

        if self.mode == "coarse_only":
            return ops.coerce(self._solve_coarse(vf, rel_res=rel_res))

        if self.mode == "fredholm":
            r_c = self._apply_restrict(vf)
            e_c = self._solve_coarse(r_c, rel_res=rel_res)
            ops_c = _VectorOps.from_array(r_c, queue=q)
            diff_c = ops_c.axpy(ops_c.coerce(e_c), -1.0, ops_c.coerce(r_c))
            return ops.axpy(vf, 1.0, ops.coerce(self._apply_prolong(diff_c)))

        if self.mode == "additive":
            r_c = self._apply_restrict(vf)
            e_c = self._solve_coarse(r_c, rel_res=rel_res)
            if self._smoother is not None:
                self.smoother_calls += 1
                z_sm = ops.coerce(self._smoother(vf))
            else:
                z_sm = ops.axpy(vf, -1.0, ops.coerce(self._apply_prolong(r_c)))
            return ops.axpy(z_sm, 1.0, ops.coerce(self._apply_prolong(e_c)))

        # Multiplicative V-cycle
        assert self._fine_mv is not None
        if self._smoother is not None:
            self.smoother_calls += 1
            z = ops.coerce(self._smoother(vf))
            r1 = ops.axpy(vf, -1.0, ops.coerce(self._fine_mv(z)))
        else:
            z, r1 = ops.zeros(), vf
        r_c = self._apply_restrict(r1)
        e_c = self._solve_coarse(r_c, rel_res=rel_res)
        z = ops.axpy(z, 1.0, ops.coerce(self._apply_prolong(e_c)))
        if self.post_smooth and self._smoother is not None:
            self.smoother_calls += 1
            r2 = ops.axpy(vf, -1.0, ops.coerce(self._fine_mv(z)))
            z = ops.axpy(z, 1.0, ops.coerce(self._smoother(r2)))
        return z

    def __call__(self, v: Any) -> Any:
        """Apply the preconditioner to *v* (``LinearOperator``-compatible)."""
        return self.apply_step(v, rel_res=1.0, outer_step=0)

    def telemetry(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry dictionary for the preconditioner."""
        return {
            "preconditioner_mode": self.mode,
            "coarse_solver": self.coarse_solver,
            "coarse_solves": int(self.coarse_solves),
            "coarse_matvecs": int(self.inner_matvecs),
            "coarse_time_s": float(self.coarse_time_s),
            "transfer_time_s": float(self.transfer_time_s),
            "smoother_calls": int(self.smoother_calls),
            "coarse_dtype": (
                None
                if self._resolved_coarse_dtype is None
                else str(self._resolved_coarse_dtype.name)
            ),
            "coarse_precision_budget": self.precision_report,
        }


def two_level_lippmann_schwinger_solve(
    fine_matvec: Callable[[Any], Any] | Any,
    rhs: Any,
    *,
    coarse_matvec: Callable[[Any], Any] | Any | None = None,
    coarse_solve: Callable[[Any], Any] | None = None,
    preconditioner: (
        TwoLevelPreconditioner | Callable[[Any], Any] | Any | None
    ) = None,
    prolong: Callable[[Any], Any] | None = None,
    restrict: Callable[[Any], Any] | None = None,
    transfer: BoxTransferOperators | None = None,
    smoother: Callable[[Any], Any] | Any | None = None,
    preconditioner_mode: PreconditionerMode = "auto",
    outer_solver: Literal["fgmres", "gmres"] = "fgmres",
    rtol: float = 1e-10,
    atol: float = 0.0,
    maxiter: int = 100,
    restart: int | None = None,
    coarse_solver: Literal["gmres", "fgmres"] = "gmres",
    coarse_rtol: float = 1e-2,
    coarse_rtol_max: float = 1e-1,
    coarse_tol_schedule: _SchedKind = "adaptive",
    coarse_maxiter: int = 80,
    coarse_restart: int | None = None,
    dtype: np.dtype[Any] | type | None = None,
    coarse_dtype: np.dtype[Any] | type | None = None,
    precision_budget: Any | None = None,
    coarse_precision_budget: Any | None = None,
    x0: Any | None = None,
    verify_true_residual: bool = True,
    callback: Callable[[int, float], None] | None = None,
    queue: Any | None = None,
) -> Any:
    """Solve a volume-scattering / Lippmann-Schwinger system via two-level Krylov.

    Pairs a fine-grid operator callback (*fine_matvec*) with either a
    coarse-grid / low-order operator callback (*coarse_matvec*), a custom
    coarse solver callback (*coarse_solve*), or a pre-built *preconditioner*.
    Uses right-preconditioned
    :func:`~volumential.solvers.mixed_precision.fgmres` by default so
    inexact or adaptive-tolerance coarse solves remain mathematically exact on
    the outer Krylov residual.

    Supports both real (e.g., Yukawa / screened Laplace) and complex (e.g.,
    Helmholtz) scattering systems, host NumPy arrays and OpenCL device arrays,
    and declarative :class:`~volumential._runtime.precision.PrecisionPolicy` /
    ``loopty`` ``PrecisionBudget`` objects.
    """
    if outer_solver not in ("fgmres", "gmres"):
        raise ValueError(
            f"outer_solver must be 'fgmres' or 'gmres', got {outer_solver!r}"
        )
    if preconditioner is not None and (
        coarse_matvec is not None or coarse_solve is not None
    ):
        raise ValueError(
            "Pass either preconditioner=... or coarse_matvec=/coarse_solve="
        )

    pre_obj: Any
    if preconditioner is not None:
        pre_obj = preconditioner
    elif coarse_matvec is not None or coarse_solve is not None:
        pre_obj = TwoLevelPreconditioner(
            coarse_matvec=coarse_matvec,
            coarse_solve=coarse_solve,
            prolong=prolong,
            restrict=restrict,
            transfer=transfer,
            fine_matvec=fine_matvec,
            smoother=smoother,
            mode=preconditioner_mode,
            coarse_solver=coarse_solver,
            coarse_rtol=coarse_rtol,
            coarse_rtol_max=coarse_rtol_max,
            coarse_tol_schedule=coarse_tol_schedule,
            target_rtol=rtol,
            coarse_maxiter=coarse_maxiter,
            coarse_restart=coarse_restart,
            coarse_dtype=coarse_dtype,
            precision_budget=coarse_precision_budget,
            queue=queue,
        )
    else:
        pre_obj = None

    eff_dt, pb_info = resolve_solver_precision_budget(
        precision_budget, rhs, rtol=rtol, dtype=dtype
    )
    label = (
        f"two_level:{pre_obj.mode}"
        if isinstance(pre_obj, TwoLevelPreconditioner)
        else ("custom" if pre_obj is not None else "none")
    )
    if outer_solver == "fgmres":
        res = fgmres(
            fine_matvec,
            rhs,
            x0=x0,
            M=pre_obj,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            restart=restart,
            callback=callback,
            queue=queue,
            dtype=eff_dt,
            inner_precision_label=label,
            verify_true_residual=verify_true_residual,
        )
    else:
        res = gmres(
            fine_matvec,
            rhs,
            x0=x0,
            M=pre_obj,
            rtol=rtol,
            atol=atol,
            maxiter=maxiter,
            restart=restart,
            callback=callback,
            queue=queue,
            dtype=eff_dt,
            verify_true_residual=verify_true_residual,
        )
        res.inner_precision = label

    res.speedup_breakdown["method"] = "two_level_lippmann_schwinger"
    res.speedup_breakdown["outer_solver"] = outer_solver
    if pb_info is not None:
        res.speedup_breakdown["precision_budget"] = pb_info
    if isinstance(pre_obj, TwoLevelPreconditioner):
        res.inner_low_matvecs = int(pre_obj.inner_matvecs)
        res.speedup_breakdown.update(pre_obj.telemetry())
    return res


__all__ = [
    "BoxTransferOperators",
    "PreconditionerMode",
    "TwoLevelPreconditioner",
    "TwoLevelSolveResult",
    "build_box_transfer_operators",
    "build_lippmann_schwinger_operator",
    "two_level_lippmann_schwinger_solve",
]
