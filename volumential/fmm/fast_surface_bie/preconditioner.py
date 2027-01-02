# SPDX-License-Identifier: MIT
"""Two-level spectral coarse-grid surface BIE preconditioner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy import linalg as sla

from volumential.fmm._bie_common.dispatch import as_f64
from volumential.fmm._bie_common.quadrature import (
    cached_leggauss,
    eval_intrinsic_patch_chart_batched,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQOperator,
    CompressedBlock,
    IntrinsicPatchSurface,
    eval_windowed_kernel,
)
from volumential.fmm.fast_surface_bie._backend import (
    _assemble_coarse_far_matrix_loopty,
    _pack_far_csr,
)


def build_spectral_grid_transfer_1d(
    q_fine: int, q_coarse: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D Gauss--Legendre restriction ``R_1d`` and prolongation ``P_1d``."""
    if q_coarse < 2:
        raise ValueError(f"q_coarse must be >= 2, got {q_coarse!r}")
    if q_fine <= q_coarse:
        raise ValueError(
            f"q_fine ({q_fine}) must be strictly greater than q_coarse ({q_coarse})"
        )
    x_f, w_f = cached_leggauss(q_fine)
    x_c, _ = cached_leggauss(q_coarse)
    sc = np.sqrt((2.0 * np.arange(q_coarse, dtype=np.float64) + 1.0) * 0.5)
    v_f, v_c = legvander(x_f, q_coarse - 1) * sc, legvander(x_c, q_coarse - 1) * sc
    return (
        as_f64(v_c @ (v_f.T * w_f[None, :])),
        as_f64(lagrange_1d_val_deriv(x_c, x_f)[0]),
    )


def _apply_1d_transfer(field: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Separably apply a 1D ``(q_out, q_in)`` transfer matrix on each patch."""
    q_o, q_i = mat.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_i * q_i)
    return np.matmul(np.matmul(mat, arr.reshape(n_p, q_i, q_i)), mat.T).reshape(
        n_p * q_o * q_o
    )


def restrict_patch_field(field: np.ndarray, r_1d: np.ndarray) -> np.ndarray:
    """Separably restrict a nodal patch field from ``q_fine`` to ``q_coarse``."""
    return _apply_1d_transfer(field, r_1d)


def prolongate_patch_field(field: np.ndarray, p_1d: np.ndarray) -> np.ndarray:
    """Separably prolongate a nodal patch field from ``q_coarse`` to ``q_fine``."""
    return _apply_1d_transfer(field, p_1d)


def _sample_coarse_patch_geometry(
    surface: IntrinsicPatchSurface, q_coarse: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact intrinsic coarse patch ``(nodes, normals, weights)``."""
    x_c, w_c = cached_leggauss(q_coarse)
    gu, gv = np.meshgrid(x_c, x_c, indexing="ij")
    lu, du = lagrange_1d_val_deriv(surface.gl_x, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, gv.ravel())
    pn = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(pn, lu, du, lv, dv)
    wts = jac * (w_c[:, None] * w_c[None, :]).ravel()[None, :]
    return (
        as_f64(coords.reshape(-1, 3)),
        as_f64(nrms.reshape(-1, 3)),
        as_f64(wts.reshape(-1)),
    )


def _project_block_to_coarse(
    blk: CompressedBlock, r_2d: np.ndarray, p_2d: np.ndarray, dt: np.dtype[Any]
) -> np.ndarray:
    """Compute exact Galerkin coarse block ``R_2d @ B @ P_2d``."""
    if blk.rank == 0:
        return np.zeros((r_2d.shape[0], r_2d.shape[0]), dtype=dt)
    p_col = p_2d[blk.col_idx, :]
    if blk.is_dense_active or blk.v_factor is None:
        return (r_2d[:, blk.row_idx] @ blk.u_factor.astype(dt, copy=False)) @ p_col
    vp = blk.v_factor.astype(dt, copy=False) @ p_col
    if blk.skel_rows is not None and blk.rest_rows is not None:
        ru = r_2d[:, blk.skel_rows].astype(dt, copy=True)
        if len(blk.rest_rows) > 0:
            ru = ru + r_2d[:, blk.rest_rows] @ blk.u_factor.astype(dt, copy=False)
        return ru @ vp
    return (r_2d[:, blk.row_idx] @ blk.u_factor.astype(dt, copy=False)) @ vp


@dataclass(frozen=True)
class TwoLevelPreconditionerStats:
    """Setup timing and compression stats for two-level coarse preconditioning."""

    q_fine: int
    q_coarse: int
    n_fine_dofs: int
    n_coarse_dofs: int
    dof_reduction_ratio: float
    coarse_far_eval_ms: float
    coarse_near_project_ms: float
    coarse_lu_ms: float
    self_inv_ms: float
    total_setup_ms: float
    coarse_matrix_mb: float
    use_self_smoother: bool


class _TwoLevelCoarsePreconditionerBase:
    """Shared coarse-grid assembly, LU factor, self-smoother, and apply base."""

    def _init_coarse_far(
        self, surface: IntrinsicPatchSurface, *, family: str, param: float,
        alpha: complex | float, beta: complex | float, gamma: complex | float,
        far_neighbors: Any, q_coarse: int, use_self_smoother: bool,
        is_complex: bool, n_threads: int, use_compiled: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype[Any], Any, float]:
        """Initialize transfer operators and assemble the coarse far matrix."""
        self.surface = surface
        self.q_fine, self.q_coarse = surface.quad_order, int(q_coarse)
        self.n_panels, self.n_b, self.n_c = (
            surface.n_panels, surface.n_b, self.q_coarse**2
        )
        self.n_fine_dofs = surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.alpha, self.beta, self.gamma = (
            complex(alpha), complex(beta), complex(gamma)
        )
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = bool(is_complex)
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = as_f64(np.kron(self.r_1d, self.r_1d))
        p_2d = as_f64(np.kron(self.p_1d, self.p_1d))

        t0 = time.perf_counter()
        c_nodes, c_nrms, c_wts = _sample_coarse_patch_geometry(
            surface, self.q_coarse
        )
        f_ptr, f_src = _pack_far_csr(far_neighbors)
        a_c = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)
        if not (
            bool(use_compiled)
            and _assemble_coarse_far_matrix_loopty(
                self.n_panels, self.n_c, family, float(param), self.beta,
                self.gamma, f_ptr, f_src, c_nodes, c_nrms, c_wts, a_c,
                n_threads=n_threads,
            )
        ):
            cp = c_nodes.reshape(self.n_panels, self.n_c, 3)
            cn = c_nrms.reshape(self.n_panels, self.n_c, 3)
            cw = c_wts.reshape(self.n_panels, self.n_c)
            s_dl = BBQKernelSpec(family, "double", param)
            s_sl = BBQKernelSpec(family, "single", param)
            bv: Any = self.beta if self.is_complex else float(self.beta.real)
            gv: Any = self.gamma if self.is_complex else float(self.gamma.real)
            for i, f_idx in enumerate(far_neighbors):
                if not f_idx:
                    continue
                fa = np.asarray(f_idx, dtype=np.int32)
                diff = cp[i][:, None, :] - cp[fa].reshape(-1, 3)[None, :, :]
                kt = np.zeros((self.n_c, len(fa) * self.n_c), dtype=dt)
                if abs(self.beta) > 0.0:
                    nf = cn[fa].reshape(-1, 3)[None, :, :]
                    kt += bv * eval_windowed_kernel(diff, nf, s_dl, part="full")
                if abs(self.gamma) > 0.0:
                    kt += gv * eval_windowed_kernel(diff, None, s_sl, part="full")
                kt *= cw[fa].reshape(1, -1)
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                for lk, j in enumerate(f_idx):
                    a_c[i0:i1, j * self.n_c : (j + 1) * self.n_c] = kt[
                        :, lk * self.n_c : (lk + 1) * self.n_c
                    ]
        far_ms = (time.perf_counter() - t0) * 1e3
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        idx = np.arange(self.n_coarse_dofs)
        a_c[idx, idx] += a_val
        return a_c, r_2d, p_2d, dt, a_val, far_ms

    def _finalize_coarse_and_smoother(
        self, a_coarse: np.ndarray, self_blocks: np.ndarray,
        dt: np.dtype[Any], a_val: Any,
    ) -> tuple[float, float, float]:
        """Factor ``a_coarse`` and invert diagonal self blocks if enabled."""
        mb = float(a_coarse.nbytes / (1024.0 * 1024.0))
        t0 = time.perf_counter()
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        lu_ms = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            eye = np.eye(self.n_b, dtype=dt)[None, :, :]
            d_self = a_val * np.broadcast_to(
                eye, (self.n_panels, self.n_b, self.n_b)
            ).copy()
            d_self += self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self.total_apply_ms, self.n_applies = 0.0, 0
        return mb, lu_ms, (time.perf_counter() - t1) * 1e3

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms, self.n_applies = 0.0, 0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the two-level preconditioner ``M^{-1} r``."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_c = self.is_complex or bool(np.iscomplexobj(vec))
        v_in = vec.astype(np.complex128 if is_c else np.float64, copy=False)
        r_c = restrict_patch_field(v_in, self.r_1d)
        z_c = (
            sla.lu_solve(self._lu_piv, np.real(r_c), check_finite=False)
            + 1j * sla.lu_solve(self._lu_piv, np.imag(r_c), check_finite=False)
            if (is_c and not self.is_complex)
            else sla.lu_solve(self._lu_piv, r_c, check_finite=False)
        )
        r_hi = v_in - prolongate_patch_field(r_c, self.p_1d)
        if self._self_inv is not None:
            z_hi = np.matmul(
                self._self_inv, r_hi.reshape(self.n_panels, self.n_b, 1)
            ).reshape(self.n_fine_dofs)
        else:
            inv_a: Any = (1.0 / self.alpha) if abs(self.alpha) > 0.0 else 1.0
            z_hi = (inv_a if is_c else float(complex(inv_a).real)) * r_hi
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return prolongate_patch_field(z_c, self.p_1d) + z_hi


class TwoLevelCoarseBIEPreconditioner(_TwoLevelCoarsePreconditionerBase):
    """Two-level spectral coarse-grid right preconditioner for 3D surface BIEs."""

    def __init__(
        self, *, alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0, q_coarse: int = 4,
        use_self_smoother: bool = True, n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        ref = op_dl if op_dl is not None else op_sl
        if ref is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if ref.config.windowed_dmk:
            raise ValueError(
                "TwoLevelCoarseBIEPreconditioner requires windowed_dmk=False"
            )
        if ref.spec.is_stokeslet:
            raise ValueError(
                "TwoLevelCoarseBIEPreconditioner supports scalar kernels only"
            )
        a_c = complex(alpha)
        b_c = complex(beta) if op_dl is not None else 0.0j
        g_c = complex(gamma) if op_sl is not None else 0.0j
        is_c = bool(
            ref.spec.is_complex or a_c.imag != 0.0
            or b_c.imag != 0.0 or g_c.imag != 0.0
        )
        a_coarse, r_2d, p_2d, dt, a_val, far_ms = self._init_coarse_far(
            ref.surface, family=ref.spec.family, param=float(ref.spec.param),
            alpha=a_c, beta=b_c, gamma=g_c, far_neighbors=ref._far_neighbors,
            q_coarse=q_coarse, use_self_smoother=use_self_smoother,
            is_complex=is_c, n_threads=n_threads, use_compiled=use_compiled,
        )
        tn = time.perf_counter()
        self_sum = np.zeros((self.n_panels, self.n_b, self.n_b), dtype=dt)
        for op_cur, c in ((op_dl, b_c), (op_sl, g_c)):
            if op_cur is None or abs(c) == 0.0:
                continue
            coeff: Any = c if is_c else float(c.real)
            sb = op_cur.self_blocks.astype(dt, copy=False)
            self_sum += coeff * sb
            sb_c = np.matmul(np.matmul(r_2d, sb), p_2d)
            for i in range(self.n_panels):
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                a_coarse[i0:i1, i0:i1] += coeff * sb_c[i]
            for blk in op_cur.near_blocks:
                if blk.rank > 0:
                    i0 = int(blk.target_patch) * self.n_c
                    j0 = int(blk.source_patch) * self.n_c
                    a_coarse[i0 : i0 + self.n_c, j0 : j0 + self.n_c] += (
                        coeff * _project_block_to_coarse(blk, r_2d, p_2d, dt)
                    )
        near_ms = (time.perf_counter() - tn) * 1e3
        mb, lu_ms, si_ms = self._finalize_coarse_and_smoother(
            a_coarse, self_sum, dt, a_val
        )
        self.stats = TwoLevelPreconditionerStats(
            self.q_fine, self.q_coarse, self.n_fine_dofs, self.n_coarse_dofs,
            float(self.n_fine_dofs) / float(self.n_coarse_dofs), far_ms, near_ms,
            lu_ms, si_ms, (time.perf_counter() - t0) * 1e3, mb,
            self.use_self_smoother,
        )
