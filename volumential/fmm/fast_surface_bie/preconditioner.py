# SPDX-License-Identifier: MIT
"""Two-level spectral coarse-grid surface BIE preconditioner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy import linalg as sla

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQOperator,
    CompressedBlock,
    IntrinsicPatchSurface,
    eval_intrinsic_patch_chart_batched,
    eval_windowed_kernel,
    lagrange_1d_val_deriv,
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
    x_f, w_f = leggauss(q_fine)
    x_c, _ = leggauss(q_coarse)
    norm_sc = np.sqrt((2.0 * np.arange(q_coarse, dtype=np.float64) + 1.0) * 0.5)
    v_f, v_c = (
        legvander(x_f, q_coarse - 1) * norm_sc[None, :],
        legvander(x_c, q_coarse - 1) * norm_sc[None, :],
    )
    r_1d = np.ascontiguousarray(v_c @ (v_f.T * w_f[None, :]), dtype=np.float64)
    p_1d = np.ascontiguousarray(lagrange_1d_val_deriv(x_c, x_f)[0], dtype=np.float64)
    return r_1d, p_1d


def restrict_patch_field(field: np.ndarray, r_1d: np.ndarray) -> np.ndarray:
    """Separably restrict a nodal patch field from ``q_fine`` to ``q_coarse``."""
    q_c, q_f = r_1d.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_f * q_f)
    return np.matmul(np.matmul(r_1d, arr.reshape(n_p, q_f, q_f)), r_1d.T).reshape(
        n_p * q_c * q_c
    )


def prolongate_patch_field(field: np.ndarray, p_1d: np.ndarray) -> np.ndarray:
    """Separably prolongate a nodal patch field from ``q_coarse`` to ``q_fine``."""
    q_f, q_c = p_1d.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_c * q_c)
    return np.matmul(np.matmul(p_1d, arr.reshape(n_p, q_c, q_c)), p_1d.T).reshape(
        n_p * q_f * q_f
    )


def _sample_coarse_patch_geometry(
    surface: IntrinsicPatchSurface, q_coarse: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact intrinsic coarse patch ``(nodes, normals, weights)``."""
    x_c, w_c = leggauss(q_coarse)
    gu, gv = np.meshgrid(x_c, x_c, indexing="ij")
    lu, du = lagrange_1d_val_deriv(surface.gl_x, gu.ravel())
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, gv.ravel())
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(
        surface.panel_nodes.reshape(
            surface.n_panels, surface.quad_order, surface.quad_order, 3
        ),
        lu,
        du,
        lv,
        dv,
    )
    weights = jac * (w_c[:, None] * w_c[None, :]).ravel()[None, :]
    return (
        np.ascontiguousarray(coords.reshape(-1, 3), dtype=np.float64),
        np.ascontiguousarray(nrms.reshape(-1, 3), dtype=np.float64),
        np.ascontiguousarray(weights.reshape(-1), dtype=np.float64),
    )


def _project_block_to_coarse(
    blk: CompressedBlock,
    r_2d: np.ndarray,
    p_2d: np.ndarray,
    dt: np.dtype[Any],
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
        self,
        surface: IntrinsicPatchSurface,
        *,
        family: str,
        param: float,
        alpha: complex | float,
        beta: complex | float,
        gamma: complex | float,
        far_neighbors: Any,
        q_coarse: int,
        use_self_smoother: bool,
        is_complex: bool,
        n_threads: int,
        use_compiled: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype[Any], Any, float]:
        """Initialize transfer operators and assemble the coarse far matrix."""
        self.surface = surface
        self.q_fine, self.q_coarse = surface.quad_order, int(q_coarse)
        self.n_panels, self.n_b, self.n_c = (
            surface.n_panels,
            surface.n_b,
            self.q_coarse**2,
        )
        self.n_fine_dofs = surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.alpha = complex(alpha)
        self.beta = complex(beta)
        self.gamma = complex(gamma)
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = bool(is_complex)
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)

        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = np.ascontiguousarray(np.kron(self.r_1d, self.r_1d), dtype=np.float64)
        p_2d = np.ascontiguousarray(np.kron(self.p_1d, self.p_1d), dtype=np.float64)

        t_far0 = time.perf_counter()
        c_nodes, c_nrms, c_weights = _sample_coarse_patch_geometry(
            surface, self.q_coarse
        )
        far_row_ptr, far_src = _pack_far_csr(far_neighbors)
        a_coarse = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)
        if not (
            bool(use_compiled)
            and _assemble_coarse_far_matrix_loopty(
                self.n_panels,
                self.n_c,
                family,
                float(param),
                self.beta,
                self.gamma,
                far_row_ptr,
                far_src,
                c_nodes,
                c_nrms,
                c_weights,
                a_coarse,
                n_threads=n_threads,
            )
        ):
            c_pts = c_nodes.reshape(self.n_panels, self.n_c, 3)
            c_pr = c_nrms.reshape(self.n_panels, self.n_c, 3)
            c_pw = c_weights.reshape(self.n_panels, self.n_c)
            spec_dl = BBQKernelSpec(family, "double", param)
            spec_sl = BBQKernelSpec(family, "single", param)
            bv: Any = self.beta if self.is_complex else float(self.beta.real)
            gv: Any = self.gamma if self.is_complex else float(self.gamma.real)
            for i, f_idx in enumerate(far_neighbors):
                if not f_idx:
                    continue
                fa = np.asarray(f_idx, dtype=np.int32)
                diff = c_pts[i][:, None, :] - c_pts[fa].reshape(-1, 3)[None, :, :]
                k_tot = np.zeros((self.n_c, len(fa) * self.n_c), dtype=dt)
                if abs(self.beta) > 0.0:
                    k_tot += bv * eval_windowed_kernel(
                        diff,
                        c_pr[fa].reshape(-1, 3)[None, :, :],
                        spec_dl,
                        part="full",
                    )
                if abs(self.gamma) > 0.0:
                    k_tot += gv * eval_windowed_kernel(
                        diff, None, spec_sl, part="full"
                    )
                k_tot *= c_pw[fa].reshape(1, -1)
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                for loc_k, j in enumerate(f_idx):
                    a_coarse[i0:i1, j * self.n_c : (j + 1) * self.n_c] = k_tot[
                        :, loc_k * self.n_c : (loc_k + 1) * self.n_c
                    ]
        coarse_far_ms = (time.perf_counter() - t_far0) * 1e3
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        idx = np.arange(self.n_coarse_dofs)
        a_coarse[idx, idx] += a_val
        return a_coarse, r_2d, p_2d, dt, a_val, coarse_far_ms

    def _finalize_coarse_and_smoother(
        self,
        a_coarse: np.ndarray,
        self_blocks: np.ndarray,
        dt: np.dtype[Any],
        a_val: Any,
    ) -> tuple[float, float, float]:
        """Factor ``a_coarse`` and invert diagonal self blocks if enabled."""
        coarse_mb = float(a_coarse.nbytes / (1024.0 * 1024.0))
        t_lu0 = time.perf_counter()
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        coarse_lu_ms = (time.perf_counter() - t_lu0) * 1e3
        t_si0 = time.perf_counter()
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            d_self = a_val * np.broadcast_to(
                np.eye(self.n_b, dtype=dt)[None, :, :],
                (self.n_panels, self.n_b, self.n_b),
            ).copy() + self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self_inv_ms = (time.perf_counter() - t_si0) * 1e3
        self.total_apply_ms = 0.0
        self.n_applies = 0
        return coarse_mb, coarse_lu_ms, self_inv_ms

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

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
        r_high = v_in - prolongate_patch_field(r_c, self.p_1d)
        if self._self_inv is not None:
            z_high = np.matmul(
                self._self_inv, r_high.reshape(self.n_panels, self.n_b, 1)
            ).reshape(self.n_fine_dofs)
        else:
            inv_a: Any = (1.0 / self.alpha) if abs(self.alpha) > 0.0 else 1.0
            z_high = (inv_a if is_c else float(complex(inv_a).real)) * r_high
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return prolongate_patch_field(z_c, self.p_1d) + z_high


class TwoLevelCoarseBIEPreconditioner(_TwoLevelCoarsePreconditionerBase):
    """Two-level spectral coarse-grid right preconditioner for 3D surface BIEs."""

    def __init__(
        self,
        *,
        alpha: complex | float = -0.5,
        op_dl: CompressedBBQOperator | None = None,
        beta: complex | float = 1.0,
        op_sl: CompressedBBQOperator | None = None,
        gamma: complex | float = 0.0,
        q_coarse: int = 4,
        use_self_smoother: bool = True,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t_all0 = time.perf_counter()
        ref_op = op_dl if op_dl is not None else op_sl
        if ref_op is None:
            raise ValueError("At least one of op_dl or op_sl must be provided")
        if ref_op.config.windowed_dmk:
            raise ValueError(
                "TwoLevelCoarseBIEPreconditioner requires direct-G_full mode "
                "(windowed_dmk=False)"
            )
        if ref_op.spec.is_stokeslet:
            raise ValueError(
                "TwoLevelCoarseBIEPreconditioner supports scalar kernels "
                "(laplace, yukawa, helmholtz) only"
            )
        b_c = complex(beta) if op_dl is not None else 0.0j
        g_c = complex(gamma) if op_sl is not None else 0.0j
        a_c = complex(alpha)
        is_cplx = bool(
            ref_op.spec.is_complex
            or a_c.imag != 0.0
            or b_c.imag != 0.0
            or g_c.imag != 0.0
        )
        a_coarse, r_2d, p_2d, dt, a_val, coarse_far_ms = self._init_coarse_far(
            ref_op.surface,
            family=ref_op.spec.family,
            param=float(ref_op.spec.param),
            alpha=a_c,
            beta=b_c,
            gamma=g_c,
            far_neighbors=ref_op._far_neighbors,
            q_coarse=q_coarse,
            use_self_smoother=use_self_smoother,
            is_complex=is_cplx,
            n_threads=n_threads,
            use_compiled=use_compiled,
        )
        t_near0 = time.perf_counter()
        ops_c = [
            (op_cur, (c if is_cplx else float(c.real)))
            for op_cur, c in ((op_dl, b_c), (op_sl, g_c))
            if op_cur is not None and abs(c) > 0.0
        ]
        self_sum = np.zeros((self.n_panels, self.n_b, self.n_b), dtype=dt)
        for op_cur, coeff in ops_c:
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
        coarse_near_ms = (time.perf_counter() - t_near0) * 1e3
        coarse_mb, coarse_lu_ms, self_inv_ms = self._finalize_coarse_and_smoother(
            a_coarse, self_sum, dt, a_val
        )
        self.stats = TwoLevelPreconditionerStats(
            q_fine=self.q_fine,
            q_coarse=self.q_coarse,
            n_fine_dofs=self.n_fine_dofs,
            n_coarse_dofs=self.n_coarse_dofs,
            dof_reduction_ratio=float(self.n_fine_dofs) / float(self.n_coarse_dofs),
            coarse_far_eval_ms=coarse_far_ms,
            coarse_near_project_ms=coarse_near_ms,
            coarse_lu_ms=coarse_lu_ms,
            self_inv_ms=self_inv_ms,
            total_setup_ms=(time.perf_counter() - t_all0) * 1e3,
            coarse_matrix_mb=coarse_mb,
            use_self_smoother=self.use_self_smoother,
        )
