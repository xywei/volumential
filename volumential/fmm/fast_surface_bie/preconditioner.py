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
    """Build exact 1D Gauss--Legendre restriction ``R_1d`` and prolongation ``P_1d``.

    - ``P_1d`` of shape ``(q_fine, q_coarse)`` performs exact Lagrange
      interpolation from the ``q_coarse`` coarse Gauss--Legendre nodes to the
      ``q_fine`` fine nodes.
    - ``R_1d`` of shape ``(q_coarse, q_fine)`` performs exact
      :math:`L^2([-1, 1])`-orthogonal spectral projection onto Legendre modes
      :math:`0, \\dots, q_{\\mathrm{coarse}} - 1` evaluated at the coarse nodes.

    Satisfies ``R_1d @ P_1d == I`` to machine precision and makes
    ``P_1d @ R_1d`` an exact :math:`L^2([-1, 1])`-orthogonal projector.
    """
    if q_coarse < 2:
        raise ValueError(f"q_coarse must be >= 2, got {q_coarse!r}")
    if q_fine <= q_coarse:
        raise ValueError(
            f"q_fine ({q_fine}) must be strictly greater than q_coarse ({q_coarse})"
        )
    x_f, w_f = leggauss(q_fine)
    x_c, _ = leggauss(q_coarse)
    norm_scale = np.sqrt(
        (2.0 * np.arange(q_coarse, dtype=np.float64) + 1.0) * 0.5
    )
    v_f = legvander(x_f, q_coarse - 1) * norm_scale[None, :]
    v_c = legvander(x_c, q_coarse - 1) * norm_scale[None, :]
    # Exact L2 projection onto degree-(q_coarse-1) Legendre basis at coarse nodes
    r_1d = np.ascontiguousarray(v_c @ (v_f.T * w_f[None, :]), dtype=np.float64)
    p_1d_raw, _ = lagrange_1d_val_deriv(x_c, x_f)
    p_1d = np.ascontiguousarray(p_1d_raw, dtype=np.float64)
    return r_1d, p_1d


def restrict_patch_field(field: np.ndarray, r_1d: np.ndarray) -> np.ndarray:
    """Separably restrict a nodal patch field from ``q_fine`` to ``q_coarse``."""
    q_c, q_f = r_1d.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_f * q_f)
    grid = arr.reshape(n_p, q_f, q_f)
    out = np.matmul(np.matmul(r_1d, grid), r_1d.T)
    return out.reshape(n_p * q_c * q_c)


def prolongate_patch_field(field: np.ndarray, p_1d: np.ndarray) -> np.ndarray:
    """Separably prolongate a nodal patch field from ``q_coarse`` to ``q_fine``."""
    q_f, q_c = p_1d.shape
    arr = np.asarray(field)
    n_p = arr.size // (q_c * q_c)
    grid = arr.reshape(n_p, q_c, q_c)
    out = np.matmul(np.matmul(p_1d, grid), p_1d.T)
    return out.reshape(n_p * q_f * q_f)


def _sample_coarse_patch_geometry(
    surface: IntrinsicPatchSurface, q_coarse: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact intrinsic coarse patch ``(nodes, normals, weights)``."""
    x_c, w_c = leggauss(q_coarse)
    gu, gv = np.meshgrid(x_c, x_c, indexing="ij")
    u_c = gu.ravel()
    v_c = gv.ravel()
    w2d = (w_c[:, None] * w_c[None, :]).ravel()
    lu, du = lagrange_1d_val_deriv(surface.gl_x, u_c)
    lv, dv = lagrange_1d_val_deriv(surface.gl_x, v_c)
    p_grid = surface.panel_nodes.reshape(
        surface.n_panels, surface.quad_order, surface.quad_order, 3
    )
    coords, nrms, jac = eval_intrinsic_patch_chart_batched(p_grid, lu, du, lv, dv)
    weights = jac * w2d[None, :]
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
    n_c = r_2d.shape[0]
    if blk.rank == 0:
        return np.zeros((n_c, n_c), dtype=dt)
    p_col = p_2d[blk.col_idx, :]
    if blk.is_dense_active or blk.v_factor is None:
        r_row = r_2d[:, blk.row_idx]
        u = blk.u_factor.astype(dt, copy=False)
        return (r_row @ u) @ p_col
    v = blk.v_factor.astype(dt, copy=False)
    vp = v @ p_col
    if blk.skel_rows is not None and blk.rest_rows is not None:
        ru = r_2d[:, blk.skel_rows].astype(dt, copy=True)
        if len(blk.rest_rows) > 0:
            ru = ru + r_2d[:, blk.rest_rows] @ blk.u_factor.astype(dt, copy=False)
        return ru @ vp
    ru = r_2d[:, blk.row_idx] @ blk.u_factor.astype(dt, copy=False)
    return ru @ vp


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


class TwoLevelCoarseBIEPreconditioner:
    """Two-level spectral coarse-grid right preconditioner for 3D surface BIEs.

    Restricts fine patch densities from ``q_fine`` to ``q_coarse`` Legendre
    modes via exact separable 1D :math:`L^2`-orthogonal restriction :math:`R`,
    solves the small Galerkin/Nystrom coarse BIE system :math:`A_c` via dense
    LU, and combines the prolongated coarse solve with a high-frequency
    complement smoother:

    .. math::

        M^{-1} r = P A_c^{-1} R r + S_{\\mathrm{hi}} (I - P R) r,

    where :math:`S_{\\mathrm{hi}} = D_{\\mathrm{self}}^{-1}` (exact per-patch
    self-block inverse) when ``use_self_smoother=True`` or
    :math:`\\alpha^{-1} I` (pure Nystrom two-grid) when ``False``.
    """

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

        self.surface = ref_op.surface
        self.q_fine = self.surface.quad_order
        self.q_coarse = int(q_coarse)
        self.n_panels = self.surface.n_panels
        self.n_b = self.surface.n_b
        self.n_c = self.q_coarse * self.q_coarse
        self.n_fine_dofs = self.surface.n_nodes
        self.n_coarse_dofs = self.n_panels * self.n_c
        self.alpha = complex(alpha)
        self.beta = complex(beta) if op_dl is not None else 0.0j
        self.gamma = complex(gamma) if op_sl is not None else 0.0j
        self.use_self_smoother = bool(use_self_smoother)
        self.is_complex = bool(
            ref_op.spec.is_complex
            or self.alpha.imag != 0.0
            or self.beta.imag != 0.0
            or self.gamma.imag != 0.0
        )
        dt = np.dtype(np.complex128 if self.is_complex else np.float64)

        self.r_1d, self.p_1d = build_spectral_grid_transfer_1d(
            self.q_fine, self.q_coarse
        )
        r_2d = np.ascontiguousarray(np.kron(self.r_1d, self.r_1d), dtype=np.float64)
        p_2d = np.ascontiguousarray(np.kron(self.p_1d, self.p_1d), dtype=np.float64)

        # 1. Assemble coarse far-field matrix on coarse intrinsic patch nodes
        t_far0 = time.perf_counter()
        c_nodes, c_nrms, c_weights = _sample_coarse_patch_geometry(
            self.surface, self.q_coarse
        )
        far_row_ptr, far_src = _pack_far_csr(ref_op._far_neighbors)
        a_coarse = np.zeros((self.n_coarse_dofs, self.n_coarse_dofs), dtype=dt)

        used_loopty = bool(use_compiled) and _assemble_coarse_far_matrix_loopty(
            self.n_panels,
            self.n_c,
            ref_op.spec.family,
            float(ref_op.spec.param),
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
        if not used_loopty:
            # Pure-NumPy fallback
            c_pnodes = c_nodes.reshape(self.n_panels, self.n_c, 3)
            c_pnrms = c_nrms.reshape(self.n_panels, self.n_c, 3)
            c_pw = c_weights.reshape(self.n_panels, self.n_c)
            spec_dl = BBQKernelSpec(ref_op.spec.family, "double", ref_op.spec.param)
            spec_sl = BBQKernelSpec(ref_op.spec.family, "single", ref_op.spec.param)
            b_val: Any = self.beta if self.is_complex else float(self.beta.real)
            g_val: Any = self.gamma if self.is_complex else float(self.gamma.real)
            for i in range(self.n_panels):
                f_idx = ref_op._far_neighbors[i]
                if not f_idx:
                    continue
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                ti = c_pnodes[i]
                f_arr = np.asarray(f_idx, dtype=np.int32)
                s_pts = c_pnodes[f_arr].reshape(-1, 3)
                s_w = c_pw[f_arr].reshape(-1)
                diff = ti[:, None, :] - s_pts[None, :, :]
                k_tot = np.zeros((self.n_c, len(s_pts)), dtype=dt)
                if abs(self.beta) > 0.0:
                    s_nrm = c_pnrms[f_arr].reshape(-1, 3)[None, :, :]
                    k_tot += b_val * eval_windowed_kernel(
                        diff, s_nrm, spec_dl, part="full"
                    )
                if abs(self.gamma) > 0.0:
                    k_tot += g_val * eval_windowed_kernel(
                        diff, None, spec_sl, part="full"
                    )
                k_tot *= s_w[None, :]
                for loc_k, j in enumerate(f_idx):
                    j0, j1 = j * self.n_c, (j + 1) * self.n_c
                    a_coarse[i0:i1, j0:j1] = k_tot[
                        :, loc_k * self.n_c : (loc_k + 1) * self.n_c
                    ]
        coarse_far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. Exact Galerkin projection of fine near-field blocks into A_coarse
        t_near0 = time.perf_counter()
        a_val: Any = self.alpha if self.is_complex else float(self.alpha.real)
        b_val2: Any = self.beta if self.is_complex else float(self.beta.real)
        g_val2: Any = self.gamma if self.is_complex else float(self.gamma.real)

        # Diagonal alpha * I_c
        diag_idx = np.arange(self.n_coarse_dofs)
        a_coarse[diag_idx, diag_idx] += a_val

        # Self blocks + near blocks for DL and SL
        ops_with_coeff: list[tuple[CompressedBBQOperator, Any]] = []
        if op_dl is not None and abs(self.beta) > 0.0:
            ops_with_coeff.append((op_dl, b_val2))
        if op_sl is not None and abs(self.gamma) > 0.0:
            ops_with_coeff.append((op_sl, g_val2))

        for op_cur, coeff in ops_with_coeff:
            # Batched self-block projection: (n_p, n_c, n_c) via BLAS matmul
            sb = op_cur.self_blocks.astype(dt, copy=False)
            sb_c = np.matmul(np.matmul(r_2d, sb), p_2d)
            for i in range(self.n_panels):
                i0, i1 = i * self.n_c, (i + 1) * self.n_c
                a_coarse[i0:i1, i0:i1] += coeff * sb_c[i]
            for blk in op_cur.near_blocks:
                if blk.rank == 0:
                    continue
                i0 = int(blk.target_patch) * self.n_c
                j0 = int(blk.source_patch) * self.n_c
                blk_c = _project_block_to_coarse(blk, r_2d, p_2d, dt)
                a_coarse[i0 : i0 + self.n_c, j0 : j0 + self.n_c] += coeff * blk_c
        coarse_near_ms = (time.perf_counter() - t_near0) * 1e3

        # 3. Dense LU factorization of small coarse matrix A_c
        coarse_mb = float(a_coarse.nbytes / (1024.0 * 1024.0))
        t_lu0 = time.perf_counter()
        self._lu_piv = sla.lu_factor(a_coarse, overwrite_a=True, check_finite=False)
        coarse_lu_ms = (time.perf_counter() - t_lu0) * 1e3

        # 4. Optional exact per-patch self-block high-frequency smoother
        t_si0 = time.perf_counter()
        self._self_inv: np.ndarray | None = None
        if self.use_self_smoother:
            eye_b = np.eye(self.n_b, dtype=dt)[None, :, :]
            d_self = a_val * np.broadcast_to(
                eye_b, (self.n_panels, self.n_b, self.n_b)
            ).copy()
            for op_cur, coeff in ops_with_coeff:
                d_self += coeff * op_cur.self_blocks.astype(dt, copy=False)
            self._self_inv = np.ascontiguousarray(np.linalg.inv(d_self), dtype=dt)
        self_inv_ms = (time.perf_counter() - t_si0) * 1e3

        total_setup_ms = (time.perf_counter() - t_all0) * 1e3
        self.stats = TwoLevelPreconditionerStats(
            q_fine=self.q_fine,
            q_coarse=self.q_coarse,
            n_fine_dofs=self.n_fine_dofs,
            n_coarse_dofs=self.n_coarse_dofs,
            dof_reduction_ratio=float(self.n_fine_dofs) / float(self.n_coarse_dofs),
            coarse_far_eval_ms=float(coarse_far_ms),
            coarse_near_project_ms=float(coarse_near_ms),
            coarse_lu_ms=float(coarse_lu_ms),
            self_inv_ms=float(self_inv_ms),
            total_setup_ms=float(total_setup_ms),
            coarse_matrix_mb=coarse_mb,
            use_self_smoother=self.use_self_smoother,
        )
        self.total_apply_ms: float = 0.0
        self.n_applies: int = 0

    def reset_timers(self) -> None:
        """Reset accumulated preconditioner apply time and call counter."""
        self.total_apply_ms = 0.0
        self.n_applies = 0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Apply the two-level preconditioner ``M^{-1} r``."""
        t0 = time.perf_counter()
        vec = np.asarray(r).reshape(self.n_fine_dofs)
        is_cplx = self.is_complex or bool(np.iscomplexobj(vec))
        dt = np.complex128 if is_cplx else np.float64
        v_in = vec.astype(dt, copy=False)

        r_c = restrict_patch_field(v_in, self.r_1d)
        if is_cplx and not self.is_complex:
            z_c = sla.lu_solve(
                self._lu_piv, np.real(r_c), check_finite=False
            ) + 1j * sla.lu_solve(self._lu_piv, np.imag(r_c), check_finite=False)
        else:
            z_c = sla.lu_solve(self._lu_piv, r_c, check_finite=False)

        z_coarse = prolongate_patch_field(z_c, self.p_1d)
        r_high = v_in - prolongate_patch_field(r_c, self.p_1d)

        if self._self_inv is not None:
            z_high = np.matmul(
                self._self_inv,
                r_high.reshape(self.n_panels, self.n_b, 1),
            ).reshape(self.n_fine_dofs)
        else:
            inv_alpha: Any = (
                (1.0 / self.alpha) if is_cplx else float(1.0 / self.alpha.real)
            )
            z_high = inv_alpha * r_high

        out = z_coarse + z_high
        self.total_apply_ms += (time.perf_counter() - t0) * 1e3
        self.n_applies += 1
        return out

