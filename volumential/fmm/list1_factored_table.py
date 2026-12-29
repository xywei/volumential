# SPDX-License-Identifier: MIT
"""Factored :math:`O(q^4)` 3D List 1 boxcode tables via muted-mode removal and
PDE-conforming orthonormal bases.

Standard 3D order-:math:`q` List 1 boxcode tables store up to 26 dense
non-self neighbor matrices plus 1 self-interaction matrix of shape
:math:`q^3 \\times q^3` (:math:`O(q^6)` storage and work per neighbor).
For constant-coefficient elliptic PDE kernels (3D Laplace, Yukawa, and
Helmholtz), this module reduces per-neighbor table storage and application
from :math:`O(q^6)` to :math:`O(q^4)` while sharing only **3** canonical
non-self core tables across all 26 neighbors via the 48-element
hyperoctahedral group :math:`B_3`:

1. **Source-side muted-mode removal**:
   Double-vanishing interior bubble sources
   :math:`f_{\\mathrm{mut}} = \\mathcal{L}(\\Phi^2 w)` with
   :math:`\\Phi(\\hat{\\mathbf{x}}) = \\prod_{a=1}^3 (1 - 4\\hat{x}_a^2)`
   generate identically zero potential outside the source box by Green's
   second identity and have exact analytic self-potential :math:`\\Phi^2 w`
   inside the source box. Stripping them in the Chebyshev basis cuts active
   source DOFs from :math:`q^3` to
   :math:`M_{\\mathrm{src}} = q^3 - \\max(0, q - 4)^3 = 12 q^2 - 48 q + 64 = O(q^2)`
   with exact :math:`B_3` equivariance and machine-precision accuracy.

2. **Target-side PDE-conforming orthonormal basis & exact orbit factoring**:
   Two complementary factoring modes are provided:

   - ``"pde_conforming"``: Projects target potentials (after subtracting the
     exact :math:`O_h`-symmetric local polynomial particular solution
     :math:`u_p` of the whole density on the self box) onto a
     :math:`B_3`-equivariant :math:`L^2(w)`-orthonormal homogeneous PDE basis
     :math:`U_{\\mathrm{pde}} \\in \\mathbb{K}^{q^3 \\times M_{\\mathrm{tgt}}}`
     with :math:`M_{\\mathrm{tgt}} \\le (p + 1)^2 = O(q^2)` built from
     :mod:`volumential.fmm.pde_recurrence`. Taking :math:`u_p` of the active
     part alone would leave a homogeneous remainder of degree up to
     :math:`3 q - 3` that :math:`U_{\\mathrm{pde}}` cannot represent; the muted
     modes' share of the self-residual is known analytically, so it is folded
     into the stored particular operator. The self core keeps its
     :math:`M_{\\mathrm{src}}` active columns, and storage and apply cost do
     not change. Only **3** canonical
     :math:`M_{\\mathrm{tgt}} \\times M_{\\mathrm{src}}` (:math:`O(q^4)`) core
     tables (face, edge, vertex) and 1 parity-block-diagonal self-residual
     core are stored; box-level encoding and octant-folded decoding are
     amortized across all 26 neighbors.
   - ``"exact_orbit"``: Keeps exact muted-mode source stripping and compresses
     each of the **3** canonical non-self orbits via truncated SVD at relative
     tolerance ``svd_tol`` (e.g. ``1e-13``), plus exact 48-element :math:`B_3`
     Weyl-chamber compression of the self-interaction matrix. Reconstructs
     every individual dense :math:`q^3 \\times q^3` neighbor and self matrix
     to ``< svd_tol`` (even on non-smooth nodal inputs).

3. **Hyperoctahedral :math:`B_3` symmetry sharing**:
   All 26 non-self List 1 offsets
   :math:`\\Delta \\in \\{-1, 0, 1\\}^3 \\setminus \\{(0, 0, 0)\\}` partition
   into 3 :math:`B_3` orbits (6 face, 12 edge, 8 vertex), and the self box
   is invariant under all 48 elements of :math:`B_3`.
"""

from __future__ import annotations

import atexit
import math
import os
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss

from volumential.fmm._array_memory import retained_bytes
from volumential.fmm.list1_fold import (
    List1Fold,
    folds_uniform_grid,
    validate_list1_fold,
)
from volumential.fmm.pde_conforming.basis import (
    BDEquivariantTargetBasis,
    _build_1d_gl_to_cheb,
    _build_particular_solver_derivatives,
    _mode_parity,
    _octant_host_tables,
    _strip_muted_bubbles_basis,
    _whole_density_particular_operator,
    build_bd_equivariant_target_basis,
    build_bd_source_mode_maps,
    decode_bd_code,
    infer_bd_code_from_node_perm,
    select_chebyshev_mode_indices,
)
from volumential.fmm.pde_recurrence.recurrences import (
    eval_helmholtz_3d,
    eval_laplace_3d,
    eval_yukawa_3d,
)
from volumential.tables.identity import identity_cardinal_rows
from volumential.tables.orbits import (
    all_b_codes,
    b_code_apply_vector,
    b_code_node_permutation,
    offset_vec_to_canonical_orbit,
    reduced_entry_map,
)
from volumential.tables.windowed_rke import (
    _build_radial_ppoly,
    _windowed_coefficients,
    damped_kernel_radial,
    separable_windowed_channel_family_batch,
    windowed_remainder_profile,
)


#: Supported constant-coefficient 3D elliptic PDE kernel families.
KernelKind = Literal["laplace", "yukawa", "helmholtz"]

#: Supported List 1 table factoring strategies.
FactoringMode = Literal["pde_conforming", "exact_orbit"]

#: Canonical integer box-unit offsets for the 3 non-self 3D List 1 orbits.
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0),  # face (6 neighbors)
    (-1, -1, 0),  # edge (12 neighbors)
    (-1, -1, -1),  # vertex (8 neighbors)
)

#: Canonical orbit names corresponding to :data:`CANONICAL_NONSELF_OFFSETS_3D`.
CANONICAL_ORBIT_NAMES_3D: tuple[str, ...] = ("face", "edge", "vertex")

#: All 26 non-self 3D same-level List 1 integer offsets.
ALL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)

_CANON_KEY_TO_ORBIT_ID: dict[tuple[int, int, int], int] = {
    (-4, 0, 0): 0,
    (-4, -4, 0): 1,
    (-4, -4, -4): 2,
}


def _validate_kernel_and_param(
    kernel: str, param: float
) -> tuple[KernelKind, float, float | complex, np.dtype[Any]]:
    """Validate *kernel* and *param*, returning ``(kind, param_f, sigma, dtype)``."""
    kind = str(kernel).lower().strip()
    p_val = float(param)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"param must be finite and >= 0, got {param!r}")
    if kind == "laplace":
        if p_val != 0.0:
            raise ValueError(f"laplace kernel requires param=0.0, got {param!r}")
        return "laplace", 0.0, 0.0, np.dtype(np.float64)
    if kind == "yukawa":
        if p_val <= 0.0:
            raise ValueError(f"yukawa kernel requires param > 0, got {param!r}")
        return "yukawa", p_val, p_val * p_val, np.dtype(np.float64)
    if kind == "helmholtz":
        if p_val <= 0.0:
            raise ValueError(f"helmholtz kernel requires param > 0, got {param!r}")
        return "helmholtz", p_val, -(p_val * p_val), np.dtype(np.complex128)
    raise ValueError(
        f"unsupported kernel={kernel!r}; "
        "expected 'laplace', 'yukawa', or 'helmholtz'"
    )


def _unit_box_gl_grid_3d(
    q_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pts_c, pts_01, w3, v_cheb_1d, c_gl_to_cheb_1d)`` on 3D GL."""
    q = int(q_order)
    if q < 2:
        raise ValueError(f"quad_order must be >= 2, got {q_order!r}")
    xi_1d, w_1d, v_1d, c_1d = _build_1d_gl_to_cheb(q)
    gx, gy, gz = np.meshgrid(xi_1d, xi_1d, xi_1d, indexing="ij")
    pts_c = np.ascontiguousarray(
        np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), dtype=np.float64
    )
    pts_01 = np.ascontiguousarray(pts_c + 0.5, dtype=np.float64)
    w3 = np.ascontiguousarray(
        np.einsum("i,j,k->ijk", w_1d, w_1d, w_1d).ravel(), dtype=np.float64
    )
    return pts_c, pts_01, w3, v_1d, c_1d


def _solid_harmonic_axis_parities_3d(order: int) -> list[int]:
    """Return exact 3D axis-reflection parity bitmasks for ``eval_*_3d`` modes.

    In :mod:`volumential.fmm.pde_recurrence.recurrences`, 3D modes are indexed
    by ``idx(n, m) = n * (n + 1) + m`` with ``m >= 0`` giving
    :math:`\\mathrm{Re}((x + i y)^m) P_n^m(z, r^2)` and ``m < 0`` giving
    :math:`\\mathrm{Im}((x + i y)^{|m|}) P_n^{|m|}(z, r^2)`.
    """
    p = int(order)
    parities = [0] * ((p + 1) * (p + 1))
    for n in range(p + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            z_par = (n - am) & 1
            if m >= 0:
                x_par = am & 1
                y_par = 0
            else:
                x_par = (am + 1) & 1
                y_par = 1
            parities[n * (n + 1) + m] = x_par | (y_par << 1) | (z_par << 2)
    return parities


_BLAS_POOL_LOCK = threading.Lock()
_BLAS_POOLS: dict[int, ThreadPoolExecutor] = {}


def _omp_worker_count() -> int:
    """Return active OpenMP thread count from ``OMP_NUM_THREADS`` or affinity."""
    first = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    if first.isdigit() and int(first) > 0:
        return int(first)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _get_blas_thread_pool() -> tuple[int, ThreadPoolExecutor | None]:
    """Return ``(n_workers, pool)`` for parallel BLAS fan-out across threads."""
    n_workers = _omp_worker_count()
    if n_workers <= 1:
        return 1, None
    with _BLAS_POOL_LOCK:
        pool = _BLAS_POOLS.get(n_workers)
        if pool is None:
            pool = ThreadPoolExecutor(
                max_workers=n_workers, thread_name_prefix="vol_blas"
            )
            _BLAS_POOLS[n_workers] = pool
            atexit.register(pool.shutdown, wait=False)
    return n_workers, pool


def _parallel_matmul(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Row-sharded ``out = mat_a @ mat_b`` fanning out across OpenMP threads.

    Avoids the single-threaded NumPy/BLAS bottleneck when ``OMP_NUM_THREADS > 1``
    and BLAS runs single-threaded (e.g. ``OPENBLAS_NUM_THREADS=1``).
    """
    m_rows, k_cols = mat_a.shape
    _, n_cols = mat_b.shape
    dt = np.result_type(mat_a.dtype, mat_b.dtype)
    out_arr = np.empty((m_rows, n_cols), dtype=dt) if out is None else out
    if m_rows == 0 or n_cols == 0:
        return out_arr
    if k_cols == 0:
        out_arr.fill(0)
        return out_arr

    n_workers, pool = _get_blas_thread_pool()
    if (
        pool is None
        or m_rows < 2 * n_workers
        or m_rows * k_cols * n_cols < 2_000_000
    ):
        np.matmul(mat_a, mat_b, out=out_arr)
        return out_arr

    step = (m_rows + n_workers - 1) // n_workers
    futs = [
        pool.submit(
            np.matmul,
            mat_a[i0 : min(i0 + step, m_rows)],
            mat_b,
            out=out_arr[i0 : min(i0 + step, m_rows)],
        )
        for i0 in range(0, m_rows, step)
    ]
    for fut in futs:
        fut.result()
    return out_arr


def _default_harm_deg_3d(q_order: int) -> int:
    """Return default 3D PDE-conforming harmonic degree for *q_order*.

    Scales linearly as :math:`O(q)` so the target basis dimension
    :math:`M_q \\le (p + 1)^2 = O(q^2)` while achieving near-machine-precision
    accuracy on smooth assembled 3D volume potentials (including ``q = 16`` at
    ``p = 32``).
    """
    q = int(q_order)
    if q <= 4:
        return 2 * q
    return min(2 * q, 32)


def _decode_orbit_b_code(
    delta: tuple[int, int, int],
) -> tuple[int, int, tuple[int, int, int], int, int]:
    """Map box offset *delta* to ``(orbit_id, b_code, perm, perm_idx, refl_mask)``.

    The returned :math:`B_3` element :math:`g` satisfies
    ``g(delta) == CANONICAL_NONSELF_OFFSETS_3D[orbit_id]`` and
    ``T_delta[i, j] == T_canon[fwd[i], fwd[j]]`` where
    ``fwd == b_code_node_permutation(b_code, q, 3)``.
    """
    d = (int(delta[0]), int(delta[1]), int(delta[2]))
    if d == (0, 0, 0) or max(abs(c) for c in d) > 1:
        raise ValueError(
            "delta must be a non-self List 1 offset in {-1, 0, 1}^3 \\ {0}, "
            f"got {delta!r}"
        )
    canon_key, b_code_u8 = offset_vec_to_canonical_orbit(
        (4 * d[0], 4 * d[1], 4 * d[2])
    )
    orbit_id = _CANON_KEY_TO_ORBIT_ID[
        (int(canon_key[0]), int(canon_key[1]), int(canon_key[2]))
    ]
    b_code = int(b_code_u8)
    fwd_2 = b_code_node_permutation(b_code, 2, 3)
    bd_code = infer_bd_code_from_node_perm(fwd_2, 2, 3)
    perm_t, refl_mask = decode_bd_code(bd_code, 3)
    perm = (int(perm_t[0]), int(perm_t[1]), int(perm_t[2]))
    perm_idx = int(bd_code >> 3)
    return orbit_id, b_code, perm, perm_idx, int(refl_mask)


def _stabilizer_b_codes_3d(delta: tuple[int, int, int]) -> list[int]:
    """Return all ``b_code`` elements of :math:`B_3` fixing *delta*."""
    d_arr = np.asarray(delta, dtype=np.int64)
    out: list[int] = []
    for code in all_b_codes(3).tolist():
        if np.array_equal(b_code_apply_vector(code, d_arr, 3), d_arr):
            out.append(int(code))
    return out


def _orbit_row_representatives_3d(
    q_order: int, delta: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute minimal target-row representatives under the :math:`B_3` stabilizer.

    Returns ``(rep_rows, row_to_rep_idx, row_to_stab_idx, stab_perms)`` where
    for every target row ``i``:

    ``T_delta[i, :] == T_delta[rep_rows[r_i], stab_perms[s_i]]``.
    """
    q = int(q_order)
    n_q = q**3
    stab_codes = _stabilizer_b_codes_3d(delta)
    stab_perms = [
        np.ascontiguousarray(b_code_node_permutation(c, q, 3), dtype=np.int64)
        for c in stab_codes
    ]
    # Stack (n_stab, n_q): mapped[s, i] = perm_s[i]
    mapped = np.stack(stab_perms, axis=0)
    # Canonical representative of row i is min_s mapped[s, i]
    best_s = np.argmin(mapped, axis=0)
    canon_row = mapped[best_s, np.arange(n_q)]
    rep_rows, row_to_rep = np.unique(canon_row, return_inverse=True)
    return (
        np.ascontiguousarray(rep_rows, dtype=np.int64),
        np.ascontiguousarray(row_to_rep, dtype=np.int32),
        np.ascontiguousarray(best_s, dtype=np.int32),
        stab_perms,
    )


def _unfold_stabilizer_rows(
    rep_mat: np.ndarray,
    row_to_rep: np.ndarray,
    row_to_stab: np.ndarray,
    stab_perms: Sequence[np.ndarray],
) -> np.ndarray:
    """Reconstruct a full ``(q^3, q^3)`` matrix from :math:`B_3`-stabilizer rows."""
    n_q = int(row_to_rep.size)
    out = np.empty((n_q, n_q), dtype=rep_mat.dtype)
    for s_idx, perm in enumerate(stab_perms):
        rows_s = np.flatnonzero(row_to_stab == s_idx)
        if rows_s.size:
            out[rows_s, :] = rep_mat[row_to_rep[rows_s][:, None], perm[None, :]]
    return out


def _apply_separable_3d(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray:
    """Apply identical 1D operator ``mat_1d (q_out, q_in)`` along all 3 tensor axes.

    Input *arr* has shape ``(..., q_in**3)``; output has shape ``(..., q_out**3)``.
    Cost is :math:`3 q^4` FLOPs per box via BLAS GEMM instead of :math:`q^6`.
    """
    lead = arr.shape[:-1]
    q_out, q_in = mat_1d.shape
    mt = np.ascontiguousarray(mat_1d.T)
    n_batch = int(math.prod(lead)) if lead else 1
    if n_batch == 0:
        return np.empty(
            (*lead, q_out**3), dtype=np.result_type(arr.dtype, mat_1d.dtype)
        )
    # (B, i, j, k) -> contract k -> (B, i, j, c)
    y = (arr.reshape(n_batch * q_in * q_in, q_in) @ mt).reshape(
        n_batch, q_in, q_in, q_out
    )
    # (B, i, c, j) -> contract j -> (B, i, c, b)
    y = (
        np.ascontiguousarray(np.swapaxes(y, 2, 3)).reshape(
            n_batch * q_in * q_out, q_in
        )
        @ mt
    ).reshape(n_batch, q_in, q_out, q_out)
    # (B, c, b, i) -> contract i -> (B, c, b, a) -> transpose -> (B, a, b, c)
    y = (
        np.ascontiguousarray(np.moveaxis(y, 1, 3)).reshape(
            n_batch * q_out * q_out, q_in
        )
        @ mt
    ).reshape(n_batch, q_out, q_out, q_out)
    return np.ascontiguousarray(np.transpose(y, (0, 3, 2, 1))).reshape(
        *lead, q_out**3
    )


def _evaluate_windowed_rke_rows(
    targets_01: np.ndarray,
    q_order: int,
    zeta_unit: complex,
    *,
    is_real_yukawa: bool,
    window_theta: float | None = None,
    p_star: int = 6,
    q_quad: int | None = None,
) -> np.ndarray:
    """Evaluate exact 3D Yukawa/Helmholtz cardinal rows on ``[0, 1]^3``."""
    q_i = int(q_order)
    theta_abs = float(math.sqrt(abs(zeta_unit)))
    if window_theta is None:
        window_theta = max(4.0, math.ceil(theta_abs + 2.0))
    if q_quad is None:
        q_quad = max(q_i + 6, math.ceil(2.0 * window_theta) + max(q_i - 2, 4))

    ch = separable_windowed_channel_family_batch(
        targets_01,
        dim=3,
        q_order=q_i,
        source_box_extent=1.0,
        window_theta=float(window_theta),
        p_star=int(p_star),
        quadrature_order=16,
    )
    w_scale = 1.0 / (float(window_theta) * float(window_theta))
    coeffs = (1.0 / (4.0 * math.pi)) * _windowed_coefficients(
        complex(zeta_unit) * w_scale, int(p_star)
    )
    t_sing = np.tensordot(ch, coeffs, axes=([1], [0])).reshape(
        targets_01.shape[0], q_i**3
    )

    kern = damped_kernel_radial(3, complex(zeta_unit))
    rem_fn = windowed_remainder_profile(
        3, complex(zeta_unit), kern, w_scale, int(p_star)
    )
    t_q, _ = leggauss(q_i)
    t_g, w_g = leggauss(int(q_quad))
    x_g = 0.5 * (t_g + 1.0)
    w_g_unit = 0.5 * w_g
    l1 = chebvander(t_g, q_i - 1) @ np.linalg.inv(chebvander(t_q, q_i - 1))
    lw1 = np.ascontiguousarray(l1 * w_g_unit[:, None], dtype=np.float64)

    gx, gy, gz = np.meshgrid(x_g, x_g, x_g, indexing="ij")
    y_quad = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    # Analytic upper bound on max |x - y| over y in [0, 1]^3
    max_axis_dist = np.maximum(np.abs(targets_01), np.abs(targets_01 - 1.0))
    r_max = float(np.max(np.linalg.norm(max_axis_dist, axis=1))) + 1.0e-6
    r_cut = 4.0 / float(window_theta)
    pp = _build_radial_ppoly(rem_fn, 0.0, r_max, r_cut)

    n_tgt = int(targets_01.shape[0])
    out_dt = np.float64 if is_real_yukawa else np.complex128
    t_rem = np.empty((n_tgt, q_i**3), dtype=np.complex128)
    chunk = 64
    lw1_t = np.ascontiguousarray(lw1.T)
    for start in range(0, n_tgt, chunk):
        end = min(n_tgt, start + chunk)
        r_blk = np.linalg.norm(
            targets_01[start:end, None, :] - y_quad[None, :, :], axis=2
        )
        r_vals = pp(r_blk).reshape(end - start, int(q_quad) ** 3)
        t_rem[start:end] = _apply_separable_3d(r_vals, lw1_t)
    res = t_sing + t_rem
    if is_real_yukawa:
        return np.ascontiguousarray(res.real, dtype=out_dt)
    return np.ascontiguousarray(res, dtype=out_dt)


def build_canonical_dense_list1_tables(
    q_order: int,
    *,
    kernel: KernelKind = "laplace",
    param: float = 0.0,
    box_extent: float = 1.0,
) -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
    """Build exact dense 3D canonical List 1 blocks.

    Returns ``(T_self, canonical_neighbors)``.

    Exploits the exact :math:`B_3` stabilizer of each canonical offset (48x fewer
    rows for self, 8x for face, 4x for edge, 6x for vertex) and uses the
    dimension-reducing identity builder for 3D Laplace and windowed RKE for 3D
    Yukawa and Helmholtz.

    :arg q_order: 1D Gauss--Legendre polynomial order :math:`q \\ge 2`.
    :arg kernel: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    :arg param: Screening :math:`\\kappa > 0` for Yukawa, wavenumber
        :math:`k > 0` for Helmholtz, or ``0.0`` for Laplace.
    :arg box_extent: Physical width :math:`b > 0` of a leaf box.
    :returns: ``(T_self, canonical_neighbors)`` where ``T_self`` has shape
        ``(q^3, q^3)`` and ``canonical_neighbors`` maps each canonical offset
        in :data:`CANONICAL_NONSELF_OFFSETS_3D` to its ``(q^3, q^3)`` matrix.
    """
    q = int(q_order)
    h = float(box_extent)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"box_extent must be finite and > 0, got {box_extent!r}")
    kind, _p_val, sigma, _ = _validate_kernel_and_param(kernel, param)
    _, pts_01, _, _, _ = _unit_box_gl_grid_3d(q)

    all_deltas = ((0, 0, 0), *CANONICAL_NONSELF_OFFSETS_3D)
    stab_meta = {d: _orbit_row_representatives_3d(q, d) for d in all_deltas}

    # Gather all unique stabilizer-representative target points across all 4 orbits
    tgt_chunks: list[np.ndarray] = []
    slices: dict[tuple[int, int, int], slice] = {}
    offset_row = 0
    for d in all_deltas:
        rep_rows = stab_meta[d][0]
        pts_d = pts_01[rep_rows] + np.asarray(d, dtype=np.float64)[None, :]
        tgt_chunks.append(pts_d)
        slices[d] = slice(offset_row, offset_row + rep_rows.size)
        offset_row += int(rep_rows.size)
    all_tgts_unit = np.ascontiguousarray(np.vstack(tgt_chunks), dtype=np.float64)

    if kind == "laplace":
        all_rows = identity_cardinal_rows(
            all_tgts_unit, q, kernel_type="Laplace", source_box_extent=1.0
        )
        # Scale [0, 1]^3 to [0, h]^3: int G(h x - h y) h^3 dy = h^2 * T_unit
        all_rows = np.ascontiguousarray((h * h) * all_rows, dtype=np.float64)
    else:
        # On [0, h]^3: physical block equals h^2 * T_unit(zeta_unit = sigma * h^2)
        zeta_unit = complex(sigma) * (h * h)
        all_rows = _evaluate_windowed_rke_rows(
            all_tgts_unit,
            q,
            zeta_unit,
            is_real_yukawa=(kind == "yukawa"),
        )
        all_rows = np.ascontiguousarray((h * h) * all_rows)

    unfolded: dict[tuple[int, int, int], np.ndarray] = {}
    for d in all_deltas:
        _, row_to_rep, row_to_stab, stab_perms = stab_meta[d]
        unfolded[d] = _unfold_stabilizer_rows(
            all_rows[slices[d]], row_to_rep, row_to_stab, stab_perms
        )

    t_self = unfolded[(0, 0, 0)]
    canon_neighbors = {d: unfolded[d] for d in CANONICAL_NONSELF_OFFSETS_3D}
    return t_self, canon_neighbors


def reconstruct_dense_neighbor_via_b3(
    canonical_neighbors: Mapping[tuple[int, int, int], np.ndarray],
    delta: tuple[int, int, int],
    q_order: int,
) -> np.ndarray:
    """Reconstruct dense ``(q^3, q^3)`` matrix for *delta* from canonical orbits."""
    orbit_id, b_code, _, _, _ = _decode_orbit_b_code(delta)
    canon_delta = CANONICAL_NONSELF_OFFSETS_3D[orbit_id]
    t_canon = canonical_neighbors[canon_delta]
    perm = b_code_node_permutation(b_code, int(q_order), 3)
    return np.ascontiguousarray(t_canon[np.ix_(perm, perm)])


@dataclass(frozen=True)
class List1FactoredConfig:
    """Configuration for building a factored :math:`O(q^4)` 3D List 1 table.

    :arg quad_order: 1D Gauss--Legendre order :math:`q \\ge 2` (:math:`q^3` DOFs).
    :arg kernel: PDE kernel family (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
    :arg param: Kernel parameter (:math:`\\kappa > 0` for Yukawa, :math:`k > 0`
        for Helmholtz, ``0.0`` for Laplace).
    :arg box_extent: Physical width :math:`b > 0` of a leaf box.
    :arg factoring_mode: ``"pde_conforming"`` (shared orthonormal PDE target
        basis + muted-mode source stripping + local particular solution) or
        ``"exact_orbit"`` (muted-mode source stripping + exact truncated-SVD
        compression of the 3 canonical orbits + 48-element :math:`B_3` Weyl-chamber
        self compression).
    :arg harm_deg: Harmonic degree :math:`p` for ``"pde_conforming"`` target
        basis :math:`\\mathcal{H}_p`. ``None`` selects ``min(2 * quad_order, 32)``.
    :arg strip_muted: Strip exact double-vanishing muted bubbles
        :math:`\\mathcal{L}(\\Phi^2 w)` on the source side.
    :arg svd_tol: Relative SVD truncation tolerance for canonical neighbor
        factors (``None`` disables SVD compression in ``"pde_conforming"`` mode;
        defaults to ``1e-13`` in ``"exact_orbit"`` mode).
    :arg svd_rank_ratio: In ``"pde_conforming"`` mode, store a canonical core
        in SVD-factored form only when
        ``r * (M_tgt + M_src) < svd_rank_ratio * M_tgt * M_src``.
    :arg list1_fold: Let mirrored neighbours share one matrix product in
        :meth:`List1FactoredTable.apply_grid` (:mod:`.list1_fold`). ``True``
        raises without a C compiler. ``"auto"`` folds where it was measured to
        be faster; ``False`` never folds.
    """

    quad_order: int
    kernel: KernelKind = "laplace"
    param: float = 0.0
    box_extent: float = 1.0
    factoring_mode: FactoringMode = "pde_conforming"
    harm_deg: int | None = None
    strip_muted: bool = True
    svd_tol: float | None = 1.0e-13
    svd_rank_ratio: float = 0.85
    list1_fold: List1Fold = "auto"

    def __post_init__(self) -> None:
        if isinstance(self.quad_order, bool) or int(self.quad_order) < 2:
            raise ValueError(
                f"quad_order must be an integer >= 2, got {self.quad_order!r}"
            )
        _validate_kernel_and_param(self.kernel, self.param)
        if (
            not math.isfinite(float(self.box_extent))
            or float(self.box_extent) <= 0.0
        ):
            raise ValueError(
                f"box_extent must be finite and > 0, got {self.box_extent!r}"
            )
        if self.factoring_mode not in ("pde_conforming", "exact_orbit"):
            raise ValueError(
                "factoring_mode must be 'pde_conforming' or 'exact_orbit', "
                f"got {self.factoring_mode!r}"
            )
        if self.harm_deg is not None and (
            isinstance(self.harm_deg, bool) or int(self.harm_deg) < 1
        ):
            raise ValueError(
                f"harm_deg must be an integer >= 1, got {self.harm_deg!r}"
            )
        if self.svd_tol is not None and (
            not math.isfinite(float(self.svd_tol))
            or not (0.0 < float(self.svd_tol) < 1.0)
        ):
            raise ValueError(f"svd_tol must lie in (0, 1), got {self.svd_tol!r}")
        object.__setattr__(self, "list1_fold", validate_list1_fold(self.list1_fold))


@dataclass(frozen=True)
class MemoryReport:
    """Memory footprint and compression breakdown of a :class:`List1FactoredTable`.

    All byte counts are exact NumPy array storage sizes in the table's dtype.
    They count matrices only. The index and sign arrays of the apply are not
    included; :meth:`.NearFieldManager.memory_bytes` counts every array.
    """

    quad_order: int
    n_q: int
    n_src_active: int
    n_muted_removed: int
    n_tgt_modes: int
    orbit_ranks: tuple[int, int, int]
    dense_26_neighbors_bytes: int
    dense_all_27_bytes: int
    factored_cores_bytes: int
    factored_self_bytes: int
    shared_basis_bytes: int
    factored_total_bytes: int
    neighbor_compression_ratio: float
    total_compression_ratio: float
    #: Kept by folded applies next to the table, not part of the total above.
    list1_fold_bytes: int = 0


@dataclass(frozen=True)
class _CanonicalOrbitFactor:
    """Storage for one of the 3 canonical non-self :math:`B_3` neighbor orbits."""

    orbit_id: int
    name: str
    canonical_offset: tuple[int, int, int]
    is_svd: bool
    rank: int
    # Dense core of shape (M_tgt, M_src) when is_svd is False
    core: np.ndarray | None
    # Low-rank SVD factors (U_left @ V_right) when is_svd is True:
    # U_left has shape (M_tgt, rank), V_right has shape (rank, M_src)
    u_left: np.ndarray | None
    v_right: np.ndarray | None

    @property
    def nbytes(self) -> int:
        """Exact NumPy payload size in bytes."""
        if self.is_svd:
            assert self.u_left is not None and self.v_right is not None
            return int(self.u_left.nbytes + self.v_right.nbytes)
        assert self.core is not None
        return int(self.core.nbytes)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply this canonical orbit operator to ``x`` of shape ``(..., M_src)``."""
        if self.is_svd:
            assert self.u_left is not None and self.v_right is not None
            tmp = x @ self.v_right.T
            return tmp @ self.u_left.T
        assert self.core is not None
        return x @ self.core.T

    def materialize_core(self) -> np.ndarray:
        """Return the ``(M_tgt, M_src)`` dense core matrix."""
        if self.is_svd:
            assert self.u_left is not None and self.v_right is not None
            return np.ascontiguousarray(self.u_left @ self.v_right)
        assert self.core is not None
        return self.core


@dataclass(frozen=True)
class _WeylCompressedSelf:
    """Exact 48-element :math:`B_3` Weyl-chamber compression of ``T_self``."""

    rep_rows: np.ndarray
    row_to_rep: np.ndarray
    row_to_stab: np.ndarray
    stab_perms: tuple[np.ndarray, ...]
    # Stored minimal rows of shape (n_rep, q^3) — up to 48x smaller than q^6!
    rep_mat: np.ndarray

    @property
    def nbytes(self) -> int:
        """Exact NumPy payload size in bytes."""
        return int(self.rep_mat.nbytes)

    def reconstruct_dense(self) -> np.ndarray:
        """Reconstruct full ``(q^3, q^3)`` self matrix to machine precision."""
        return _unfold_stabilizer_rows(
            self.rep_mat, self.row_to_rep, self.row_to_stab, self.stab_perms
        )

    def apply(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply ``T_self`` to ``f_boxes`` of shape ``(n_boxes, q^3)``."""
        # Compute all n_rep Weyl rows per stabilizer permutation or materialize once
        # For batched evaluation, apply each stabilizer group directly via BLAS GEMM:
        n_boxes, n_q = f_boxes.shape
        out = np.empty(
            (n_boxes, n_q), dtype=np.result_type(f_boxes.dtype, self.rep_mat.dtype)
        )
        for s_idx, perm in enumerate(self.stab_perms):
            rows_s = np.flatnonzero(self.row_to_stab == s_idx)
            if rows_s.size == 0:
                continue
            # f_perm[:, j] = f[:, perm_inv[j]]? Wait:
            # T_self[i, k] = rep_mat[rep(i), perm[k]], so
            # sum_k T_self[i, k] f[b, k] = sum_k rep_mat[rep(i), perm[k]] f[b, k]
            #                            = sum_m rep_mat[rep(i), m] f[b, inv_perm[m]]
            inv_perm = np.argsort(perm)
            reps_s = self.row_to_rep[rows_s]
            out[:, rows_s] = f_boxes[:, inv_perm] @ self.rep_mat[reps_s, :].T
        return out


@dataclass(frozen=True)
class _ParityBlockDiagSelf:
    """8-way parity-block-diagonal :math:`B_3`-invariant self-residual core."""

    n_tgt: int
    n_src: int
    src_blocks: tuple[np.ndarray, ...]
    tgt_blocks: tuple[np.ndarray, ...]
    mat_blocks: tuple[np.ndarray, ...]

    @property
    def nbytes(self) -> int:
        """Exact NumPy payload size in bytes."""
        return sum(int(m.nbytes) for m in self.mat_blocks)

    def apply(self, src_act: np.ndarray) -> np.ndarray:
        """Apply parity-blocked self-residual core to ``(..., M_src)``."""
        lead = src_act.shape[:-1]
        dtype = np.result_type(
            src_act.dtype, *(m.dtype for m in self.mat_blocks if m.size)
        )
        out = np.zeros((*lead, self.n_tgt), dtype=dtype)
        for s_idx, t_idx, blk in zip(
            self.src_blocks, self.tgt_blocks, self.mat_blocks, strict=True
        ):
            if s_idx.size and t_idx.size:
                out[..., t_idx] = src_act[..., s_idx] @ blk.T
        return out

    def materialize_dense(self) -> np.ndarray:
        """Return full ``(M_tgt, M_src)`` core matrix."""
        dtype = self.mat_blocks[0].dtype if self.mat_blocks else np.float64
        out = np.zeros((self.n_tgt, self.n_src), dtype=dtype)
        for s_idx, t_idx, blk in zip(
            self.src_blocks, self.tgt_blocks, self.mat_blocks, strict=True
        ):
            if s_idx.size and t_idx.size:
                out[np.ix_(t_idx, s_idx)] = blk
        return out


def _eval_3d_pde_conforming_basis(
    pts_centered: np.ndarray,
    harm_deg: int,
    kernel: KernelKind,
    param: float,
    box_extent: float,
) -> np.ndarray:
    """Evaluate the 3D :math:`L^2(\\hat{B}^3)`-orthonormal PDE basis on a cube."""
    r_ball = 0.5 * math.sqrt(3.0)
    if kernel == "laplace":
        return eval_laplace_3d(pts_centered, harm_deg, radius=r_ball)
    scaled_param = float(param) * float(box_extent)
    if kernel == "yukawa":
        return eval_yukawa_3d(pts_centered, harm_deg, scaled_param, radius=r_ball)
    if kernel == "helmholtz":
        return eval_helmholtz_3d(pts_centered, harm_deg, scaled_param, radius=r_ball)
    raise ValueError(f"unsupported kernel={kernel!r}")


def _compress_orbit_svd(
    mat: np.ndarray,
    *,
    tol: float | None,
    rank_ratio: float,
    force_svd: bool,
) -> tuple[bool, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Optionally compress *mat* ``(m, n)`` into rank-``r`` SVD factors."""
    m, n = mat.shape
    if tol is None:
        return False, min(m, n), np.ascontiguousarray(mat), None, None
    u, s, vh = np.linalg.svd(mat, full_matrices=False)
    if s.size == 0 or float(s[0]) == 0.0:
        r = 0
    else:
        r = int(np.sum(s > float(tol) * float(s[0])))
        r = max(1, min(r, int(s.size)))
    if force_svd or (r * (m + n) < float(rank_ratio) * m * n):
        sqrt_s = np.sqrt(s[:r])
        u_left = np.ascontiguousarray(u[:, :r] * sqrt_s[None, :])
        v_right = np.ascontiguousarray(sqrt_s[:, None] * vh[:r, :])
        return True, r, None, u_left, v_right
    return False, min(m, n), np.ascontiguousarray(mat), None, None


def _build_parity_blocked_self_core(
    t_self_rem_core: np.ndarray,
    src_par: np.ndarray,
    tgt_par: np.ndarray,
) -> _ParityBlockDiagSelf:
    """Pack a parity-preserving self-residual core into 8 diagonal parity blocks."""
    n_tgt, n_src = t_self_rem_core.shape
    src_blocks: list[np.ndarray] = []
    tgt_blocks: list[np.ndarray] = []
    mat_blocks: list[np.ndarray] = []
    for p in range(8):
        s_idx = np.flatnonzero(src_par == p).astype(np.int32)
        t_idx = np.flatnonzero(tgt_par == p).astype(np.int32)
        src_blocks.append(s_idx)
        tgt_blocks.append(t_idx)
        if s_idx.size and t_idx.size:
            mat_blocks.append(
                np.ascontiguousarray(t_self_rem_core[np.ix_(t_idx, s_idx)])
            )
        else:
            mat_blocks.append(
                np.zeros((t_idx.size, s_idx.size), dtype=t_self_rem_core.dtype)
            )
    return _ParityBlockDiagSelf(
        n_tgt=n_tgt,
        n_src=n_src,
        src_blocks=tuple(src_blocks),
        tgt_blocks=tuple(tgt_blocks),
        mat_blocks=tuple(mat_blocks),
    )


class List1FactoredTable:
    """Factored :math:`O(q^4)` 3D List 1 boxcode interaction table.

    Stores **3** canonical non-self :math:`B_3` neighbor orbit factors (face,
    edge, vertex) and **1** :math:`B_3`-symmetric self-interaction operator,
    together with shared box-level muted-mode removal and PDE-conforming
    projection/lifting operators.

    Construct via :func:`build_list1_factored_table`,
    :meth:`from_canonical_tables`, or :func:`factor_near_field_table`.
    """

    def __init__(
        self,
        *,
        config: List1FactoredConfig,
        dtype: np.dtype[Any],
        v_cheb_1d: np.ndarray,
        c_gl_to_cheb_1d: np.ndarray,
        p_act: np.ndarray,
        r_act: np.ndarray,
        p_mut: np.ndarray,
        act_col_indices: np.ndarray,
        src_par: np.ndarray,
        src_perm_gather: np.ndarray,
        orbit_factors: tuple[Any, Any, Any],
        bd_target: BDEquivariantTargetBasis | None,
        u_oct_by_par: tuple[np.ndarray, ...] | None,
        oct_node_idx: np.ndarray,
        oct_par_signs: np.ndarray,
        s_raw_self: np.ndarray | None,
        self_residual_core: Any | None,
        self_weyl: Any | None,
    ) -> None:
        self.config = config
        self.dtype = np.dtype(dtype)
        self.quad_order = int(config.quad_order)
        self.n_q = self.quad_order**3
        self.v_cheb_1d = v_cheb_1d
        self.c_gl_to_cheb_1d = c_gl_to_cheb_1d
        self.act_col_indices = act_col_indices
        self.n_src_active = int(r_act.shape[1])
        self.n_muted_removed = int(p_mut.shape[0])
        self.src_par = src_par
        self.src_perm_gather = src_perm_gather
        self.orbit_factors = orbit_factors
        self._u_oct_by_par = u_oct_by_par
        self._oct_node_idx = oct_node_idx
        self._oct_par_signs = oct_par_signs
        self._self_residual_core = self_residual_core
        self._self_weyl = self_weyl
        self._grid_folds: dict[Any, Any] = {}

        self.n_tgt_modes = (
            int(bd_target.n_orth) if bd_target is not None else self.n_q
        )
        self.tgt_par = (
            np.asarray(bd_target.q_par, dtype=np.int32)
            if bd_target is not None
            else np.zeros(0, dtype=np.int32)
        )

        # The dense operators that this constructor gets are not kept. Their
        # parity blocks below hold the same numbers, and the methods that need a
        # dense form (reconstruct_*, u_pde, p_pde) rebuild it from them.

        # Precompute sparse parity-blocked muted-column mixing for fast O(q^4) encode
        all_modes = select_chebyshev_mode_indices(3, self.quad_order, "max")
        cheb_par = np.asarray([_mode_parity(m) for m in all_modes], dtype=np.int32)
        self._cheb_par_indices = tuple(
            np.flatnonzero(cheb_par == p).astype(np.int32) for p in range(8)
        )
        act_mask = np.zeros(self.n_q, dtype=bool)
        act_mask[act_col_indices] = True
        mut_cols = np.flatnonzero(~act_mask).astype(np.int32)
        self._mut_col_indices = mut_cols
        self._p_act_mut_blocks: tuple[
            tuple[np.ndarray, np.ndarray, np.ndarray], ...
        ] = tuple(
            (
                np.flatnonzero(self.src_par == p).astype(np.int32),
                mut_cols[cheb_par[mut_cols] == p],
                np.ascontiguousarray(
                    p_act[
                        np.ix_(
                            np.flatnonzero(self.src_par == p),
                            mut_cols[cheb_par[mut_cols] == p],
                        )
                    ]
                ),
            )
            for p in range(8)
        )

        # Precompute octant-folded parity blocks of s_raw_self (64x smaller!)
        oct_flat, _, _ = _octant_host_tables(3, self.quad_order)
        if s_raw_self is not None:
            s_oct = s_raw_self[oct_flat, :]
            self._s_raw_oct_by_par: tuple[np.ndarray, ...] | None = tuple(
                np.ascontiguousarray(s_oct[:, self._cheb_par_indices[p]])
                for p in range(8)
            )
        else:
            self._s_raw_oct_by_par = None

        # Precompute B_3 reflection sign tables for all 8 reflection masks
        masks = np.arange(8, dtype=np.int32)[:, None]
        src_bits = masks & self.src_par[None, :]
        src_pop = (src_bits & 1) + ((src_bits >> 1) & 1) + ((src_bits >> 2) & 1)
        self._src_refl_signs = np.ascontiguousarray(
            np.where((src_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
        )
        if bd_target is not None:
            tgt_bits = masks & self.tgt_par[None, :]
            tgt_pop = (tgt_bits & 1) + ((tgt_bits >> 1) & 1) + ((tgt_bits >> 2) & 1)
            self._tgt_refl_signs = np.ascontiguousarray(
                np.where((tgt_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
            )
            # Precompute per-parity indices for octant-folded decode
            self._tgt_par_indices = tuple(
                np.flatnonzero(self.tgt_par == p).astype(np.int32) for p in range(8)
            )
            # Precompute parity-blocked S_3 permutation actions A_pi (8x smaller!)
            perm_blocks: list[
                tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None
            ] = []
            for p_idx, a_perm in enumerate(bd_target.A_Q_by_perm):
                if a_perm is None:
                    perm_blocks.append(None)
                    continue
                mat = np.asarray(a_perm, dtype=self.dtype)
                pi = bd_target.perm_list[p_idx]
                blocks_pi: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for p_in in range(8):
                    cols_in = self._tgt_par_indices[p_in]
                    if cols_in.size == 0:
                        continue
                    # Output parity p_out has bit a = bit pi[a] of p_in
                    p_out = 0
                    for a, src_a in enumerate(pi):
                        if (p_in >> src_a) & 1:
                            p_out |= 1 << a
                    rows_out = self._tgt_par_indices[p_out]
                    blocks_pi.append(
                        (
                            rows_out,
                            cols_in,
                            np.ascontiguousarray(mat[np.ix_(rows_out, cols_in)].T),
                        )
                    )
                perm_blocks.append(tuple(blocks_pi))
            self._a_perm_blocks = tuple(perm_blocks)
        else:
            self._tgt_refl_signs = np.zeros((8, 0), dtype=np.float64)
            self._tgt_par_indices = ()
            self._a_perm_blocks = ()

        # Precompute B_3 lookup for all 26 non-self offsets grouped by orbit
        self._offset_meta: dict[
            tuple[int, int, int], tuple[int, int, tuple[int, int, int], int, int]
        ] = {d: _decode_orbit_b_code(d) for d in ALL_NONSELF_OFFSETS_3D}
        self._offsets_by_orbit: tuple[tuple[tuple[int, int, int], ...], ...] = tuple(
            tuple(
                d for d in ALL_NONSELF_OFFSETS_3D if self._offset_meta[d][0] == oid
            )
            for oid in range(3)
        )

        # Precompute node permutations for exact_orbit mode
        self._offset_node_perm: dict[tuple[int, int, int], np.ndarray] = {}
        if config.factoring_mode == "exact_orbit":
            for d, (_, b_code, _, _, _) in self._offset_meta.items():
                self._offset_node_perm[d] = b_code_node_permutation(
                    b_code, self.quad_order, 3
                )

    @classmethod
    def from_canonical_tables(
        cls,
        config: List1FactoredConfig,
        t_self: np.ndarray,
        canonical_neighbors: Mapping[tuple[int, int, int], np.ndarray],
    ) -> List1FactoredTable:
        """Factor pre-built canonical 3D List 1 blocks into a factored table.

        :arg config: Factoring configuration.
        :arg t_self: Dense ``(q^3, q^3)`` self-interaction matrix.
        :arg canonical_neighbors: Mapping from the 3 canonical offsets in
            :data:`CANONICAL_NONSELF_OFFSETS_3D` to their ``(q^3, q^3)`` matrices.
        """
        q = int(config.quad_order)
        n_q = q**3
        kind, p_val, sigma, dtype = _validate_kernel_and_param(
            config.kernel, config.param
        )
        h = float(config.box_extent)
        sigma_hat = sigma * (h * h)

        t_self_arr = np.ascontiguousarray(t_self, dtype=dtype)
        if t_self_arr.shape != (n_q, n_q):
            raise ValueError(
                f"t_self must have shape {(n_q, n_q)}, got {t_self_arr.shape}"
            )
        canon_mats: list[np.ndarray] = []
        for d in CANONICAL_NONSELF_OFFSETS_3D:
            if d not in canonical_neighbors:
                raise KeyError(
                    f"canonical_neighbors missing required canonical offset {d!r}"
                )
            arr = np.ascontiguousarray(canonical_neighbors[d], dtype=dtype)
            if arr.shape != (n_q, n_q):
                raise ValueError(
                    f"canonical_neighbors[{d!r}] must have shape "
                    f"{(n_q, n_q)}, got {arr.shape}"
                )
            canon_mats.append(arr)

        pts_c, _, w3, v_1d, c_1d = _unit_box_gl_grid_3d(q)
        modes_src = select_chebyshev_mode_indices(3, q, "max")

        if config.strip_muted:
            p_act, r_act, p_mut, u_mut_map = _strip_muted_bubbles_basis(
                3, modes_src, pts_c.T, sigma_hat=sigma_hat
            )
            u_mut_0 = u_mut_map[(0, 0, 0)]
        else:
            p_act = np.eye(n_q, dtype=np.float64)
            r_act = np.eye(n_q, dtype=np.float64)
            p_mut = np.zeros((0, n_q), dtype=np.float64)
            u_mut_0 = np.zeros((n_q, 0), dtype=np.float64)

        act_cols = np.asarray(
            [
                int(np.flatnonzero(np.abs(r_act[:, j]) > 1e-14)[0])
                for j in range(r_act.shape[1])
            ],
            dtype=np.int32,
        )
        modes_act = [modes_src[int(i)] for i in act_cols]
        src_par, src_perm_gather, is_sd_inv = build_bd_source_mode_maps(modes_act, 3)
        if not is_sd_inv:
            raise RuntimeError(
                "Active muted-stripped source modes lost S_3 invariance"
            )

        # Build V_src = V_3 @ R_act via separable 1D basis at selected active cols
        # Notice R_act selects columns act_cols of V_3!
        v_src = np.empty((n_q, act_cols.size), dtype=np.float64)
        idx_m = np.asarray(modes_act, dtype=np.int32)
        g0, g1, g2 = np.meshgrid(
            np.arange(q), np.arange(q), np.arange(q), indexing="ij"
        )
        i0, i1, i2 = g0.ravel(), g1.ravel(), g2.ravel()
        v_src = np.ascontiguousarray(
            v_1d[i0[:, None], idx_m[None, :, 0]]
            * v_1d[i1[:, None], idx_m[None, :, 1]]
            * v_1d[i2[:, None], idx_m[None, :, 2]],
            dtype=np.float64,
        )

        oct_flat, oct_node_idx, oct_par_signs = _octant_host_tables(3, q)

        if config.factoring_mode == "pde_conforming":
            harm_deg = (
                _default_harm_deg_3d(q)
                if config.harm_deg is None
                else int(config.harm_deg)
            )
            v_pde = _eval_3d_pde_conforming_basis(pts_c, harm_deg, kind, p_val, h)
            h_par = _solid_harmonic_axis_parities_3d(harm_deg)
            bd_target = build_bd_equivariant_target_basis(v_pde, w3, q, 3, h_par)
            if not bd_target.is_sd_equivariant:
                raise RuntimeError(
                    "PDE-conforming orthonormal target basis failed S_3 equivariance"
                )
            p_q = np.ascontiguousarray(bd_target.P_Q, dtype=dtype)
            q_h = np.ascontiguousarray(bd_target.Q_H, dtype=dtype)

            # Precompute octant-folded target decode blocks (8x smaller!)
            q_par_arr = np.asarray(bd_target.q_par, dtype=np.int32)
            q_oct_rows = q_h[oct_flat, :]
            u_oct_by_par = tuple(
                np.ascontiguousarray(q_oct_rows[:, np.flatnonzero(q_par_arr == p)])
                for p in range(8)
            )

            # Build the 3 canonical O(q^4) non-self core tables in parallel
            v_src_dt = np.ascontiguousarray(v_src, dtype=dtype)
            orbits_list: list[_CanonicalOrbitFactor] = []
            for oid, (cname, c_delta, t_mat) in enumerate(
                zip(
                    CANONICAL_ORBIT_NAMES_3D,
                    CANONICAL_NONSELF_OFFSETS_3D,
                    canon_mats,
                    strict=True,
                )
            ):
                pq_t = _parallel_matmul(p_q, t_mat)
                core_c = np.ascontiguousarray(
                    _parallel_matmul(pq_t, v_src_dt), dtype=dtype
                )
                is_svd, rank, c_dense, u_l, v_r = _compress_orbit_svd(
                    core_c,
                    tol=config.svd_tol,
                    rank_ratio=config.svd_rank_ratio,
                    force_svd=False,
                )
                orbits_list.append(
                    _CanonicalOrbitFactor(
                        orbit_id=oid,
                        name=cname,
                        canonical_offset=c_delta,
                        is_svd=is_svd,
                        rank=rank,
                        core=c_dense,
                        u_left=u_l,
                        v_right=v_r,
                    )
                )

            # Exact O_h-symmetric local particular solution S_up on [0, h]^3:
            # (-Delta_phys + sigma) u_p = f
            # <=> (-Delta_unit + h^2 sigma) (u_p / h^2) = f
            s_up_unit = _build_particular_solver_derivatives(
                3, modes_src, pts_c.T, sigma_hat=sigma_hat
            )[(0, 0, 0)]
            s_up_phys = (h * h) * s_up_unit
            s_act_phys = np.ascontiguousarray(s_up_phys @ r_act, dtype=dtype)
            # u_p is taken of the whole density, not of its active part alone:
            # the muted modes' projected self-residual is folded in here.
            s_raw_self = np.ascontiguousarray(
                _whole_density_particular_operator(
                    s_up_phys, r_act, p_act, (h * h) * u_mut_0, p_mut, q_h, p_q
                ),
                dtype=dtype,
            )

            # The self-residual (T_self V_3 - S_up) is homogeneous & B_3-invariant.
            # Only its active columns need a stored core:
            t_self_v = _parallel_matmul(t_self_arr, v_src_dt)
            t_self_v -= s_act_phys
            t_self_rem_core = np.ascontiguousarray(
                _parallel_matmul(p_q, t_self_v), dtype=dtype
            )
            self_res_core = _build_parity_blocked_self_core(
                t_self_rem_core, src_par, q_par_arr
            )

            return cls(
                config=config,
                dtype=dtype,
                v_cheb_1d=v_1d,
                c_gl_to_cheb_1d=c_1d,
                p_act=np.ascontiguousarray(p_act, dtype=np.float64),
                r_act=np.ascontiguousarray(r_act, dtype=np.float64),
                p_mut=np.ascontiguousarray(p_mut, dtype=np.float64),
                act_col_indices=act_cols,
                src_par=src_par,
                src_perm_gather=src_perm_gather,
                orbit_factors=(orbits_list[0], orbits_list[1], orbits_list[2]),
                bd_target=bd_target,
                u_oct_by_par=u_oct_by_par,
                oct_node_idx=oct_node_idx,
                oct_par_signs=oct_par_signs,
                s_raw_self=s_raw_self,
                self_residual_core=self_res_core,
                self_weyl=None,
            )

        # exact_orbit mode: exact muted-mode stripping + 3 canonical orbit SVDs
        # + 48-element B_3 Weyl-chamber self compression!
        v_src_dt_eo = np.ascontiguousarray(v_src, dtype=dtype)
        eff_tol = 1.0e-13 if config.svd_tol is None else float(config.svd_tol)
        orbits_list = []
        for oid, (cname, c_delta, t_mat) in enumerate(
            zip(
                CANONICAL_ORBIT_NAMES_3D,
                CANONICAL_NONSELF_OFFSETS_3D,
                canon_mats,
                strict=True,
            )
        ):
            # Exact source-muted matrix (q^3, M_src)
            a_c = np.ascontiguousarray(
                _parallel_matmul(t_mat, v_src_dt_eo), dtype=dtype
            )
            is_svd, rank, c_dense, u_l, v_r = _compress_orbit_svd(
                a_c,
                tol=eff_tol,
                rank_ratio=1.0,
                force_svd=True,
            )
            orbits_list.append(
                _CanonicalOrbitFactor(
                    orbit_id=oid,
                    name=cname,
                    canonical_offset=c_delta,
                    is_svd=is_svd,
                    rank=rank,
                    core=c_dense,
                    u_left=u_l,
                    v_right=v_r,
                )
            )

        rep_rows, row_to_rep, row_to_stab, stab_perms = (
            _orbit_row_representatives_3d(q, (0, 0, 0))
        )
        self_weyl = _WeylCompressedSelf(
            rep_rows=rep_rows,
            row_to_rep=row_to_rep,
            row_to_stab=row_to_stab,
            stab_perms=tuple(stab_perms),
            rep_mat=np.ascontiguousarray(t_self_arr[rep_rows, :], dtype=dtype),
        )
        return cls(
            config=config,
            dtype=dtype,
            v_cheb_1d=v_1d,
            c_gl_to_cheb_1d=c_1d,
            p_act=np.ascontiguousarray(p_act, dtype=np.float64),
            r_act=np.ascontiguousarray(r_act, dtype=np.float64),
            p_mut=np.ascontiguousarray(p_mut, dtype=np.float64),
            act_col_indices=act_cols,
            src_par=src_par,
            src_perm_gather=src_perm_gather,
            orbit_factors=(orbits_list[0], orbits_list[1], orbits_list[2]),
            bd_target=None,
            u_oct_by_par=None,
            oct_node_idx=oct_node_idx,
            oct_par_signs=oct_par_signs,
            s_raw_self=None,
            self_residual_core=None,
            self_weyl=self_weyl,
        )

    @property
    def u_pde(self) -> np.ndarray | None:
        """Shared :math:`L^2(w)`-orthonormal PDE target basis ``(q^3, M_tgt)``."""
        if self._u_oct_by_par is None:
            return None
        return self._unfold_octant_blocks(self._u_oct_by_par, self._tgt_par_indices)

    @property
    def p_pde(self) -> np.ndarray | None:
        """Shared :math:`L^2(w)`-orthogonal PDE projector ``(M_tgt, q^3)``."""
        u_pde = self.u_pde
        if u_pde is None:
            return None
        w3 = _unit_box_gl_grid_3d(self.quad_order)[2]
        return np.ascontiguousarray(u_pde.conj().T * w3[None, :])

    @property
    def p_act(self) -> np.ndarray:
        """Oblique projector ``(M_src, q^3)`` of Chebyshev on active modes."""
        out = np.zeros((self.n_src_active, self.n_q), dtype=np.float64)
        out[np.arange(self.n_src_active), self.act_col_indices] = 1.0
        for a_rows, m_cols, blk in self._p_act_mut_blocks:
            out[np.ix_(a_rows, m_cols)] = blk
        return out

    def _unfold_octant_blocks(
        self, blocks: Sequence[np.ndarray], columns: Sequence[np.ndarray]
    ) -> np.ndarray:
        """Return the dense nodal matrix of 8 parity blocks on the octant."""
        out = np.zeros((self.n_q, sum(c.size for c in columns)), dtype=self.dtype)
        for p, (blk, cols) in enumerate(zip(blocks, columns, strict=True)):
            signs = self._oct_par_signs[:, p : p + 1]
            out[:, cols] = signs * blk[self._oct_node_idx, :]
        return out

    def encode_source_boxes(
        self, f_boxes: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode nodal source boxes ``(..., q^3)`` into ``(src_act, cheb_raw)``.

        Performs separable 3D Chebyshev projection in :math:`O(q^4)` FLOPs per box
        followed by sparse parity-blocked oblique muted-bubble removal
        yielding ``M_src = q^3 - max(0, q - 4)^3 = O(q^2)`` active modes per box.
        """
        f_arr = np.asarray(f_boxes)
        if f_arr.shape[-1] != self.n_q:
            raise ValueError(
                f"Expected trailing axis {self.n_q}, got shape {f_arr.shape}"
            )
        lead = f_arr.shape[:-1]
        n_boxes = int(math.prod(lead)) if lead else 1
        n_workers, pool = _get_blas_thread_pool()
        c1d = self.c_gl_to_cheb_1d
        use_par = (
            pool is not None
            and n_boxes >= 2 * n_workers
            and n_boxes * self.n_q >= 8192
        )
        if use_par:
            assert pool is not None
            f_flat = f_arr.reshape(n_boxes, self.n_q)
            out_dt = np.result_type(f_arr.dtype, c1d.dtype)
            c_flat = np.empty((n_boxes, self.n_q), dtype=out_dt)
            step = (n_boxes + n_workers - 1) // n_workers

            def _sep_chunk(i0: int, i1: int) -> None:
                c_flat[i0:i1] = _apply_separable_3d(f_flat[i0:i1], c1d)

            futs = [
                pool.submit(_sep_chunk, i0, min(i0 + step, n_boxes))
                for i0 in range(0, n_boxes, step)
            ]
            for fut in futs:
                fut.result()
            cheb_raw = c_flat.reshape(*lead, self.n_q)
        else:
            cheb_raw = _apply_separable_3d(f_arr, c1d)
        if self.n_muted_removed == 0:
            return cheb_raw, cheb_raw
        c_flat = cheb_raw.reshape(-1, self.n_q)
        src_act = np.ascontiguousarray(c_flat[:, self.act_col_indices])
        if use_par:
            assert pool is not None

            def _strip_parity(
                a_rows: np.ndarray, m_cols: np.ndarray, blk: np.ndarray
            ) -> None:
                src_act[:, a_rows] += c_flat[:, m_cols] @ blk.T

            futs = [
                pool.submit(_strip_parity, a_rows, m_cols, blk)
                for a_rows, m_cols, blk in self._p_act_mut_blocks
                if a_rows.size and m_cols.size
            ]
            for fut in futs:
                fut.result()
        else:
            for a_rows, m_cols, blk in self._p_act_mut_blocks:
                if a_rows.size and m_cols.size:
                    src_act[:, a_rows] += c_flat[:, m_cols] @ blk.T
        return src_act.reshape(*lead, self.n_src_active), cheb_raw

    def decode_target_modes(
        self,
        u_modes: np.ndarray,
        *,
        cheb_self: np.ndarray | None = None,
    ) -> np.ndarray:
        """Lift accumulated PDE target modes ``(..., M_tgt)`` to ``(..., q^3)``.

        Uses 8-way parity-blocked positive-octant folding and butterfly
        reconstruction (8x fewer operations than dense lifting), and folds the
        local particular solution :math:`u_p` of the whole density (with the
        muted modes' projected self-residual) directly into the octant
        parity sectors when *cheb_self* is provided (64x fewer FLOPs than dense).
        """
        if self._u_oct_by_par is None:
            raise RuntimeError(
                "decode_target_modes requires factoring_mode='pde_conforming'"
            )
        lead = u_modes.shape[:-1]
        n_oct = int(self._u_oct_by_par[0].shape[0])
        out_dt = np.result_type(u_modes.dtype, self.dtype)
        u_flat = u_modes.reshape(-1, self.n_tgt_modes)
        n_boxes = u_flat.shape[0]
        c_flat = (
            cheb_self.reshape(n_boxes, self.n_q) if cheb_self is not None else None
        )
        # Butterfly accumulate directly over the 8 parity sectors
        out = np.zeros((n_boxes, self.n_q), dtype=out_dt)
        node_oct = self._oct_node_idx
        par_signs = self._oct_par_signs
        for p in range(8):
            cols_p = self._tgt_par_indices[p]
            oct_p = (
                u_flat[:, cols_p] @ self._u_oct_by_par[p].T
                if cols_p.size
                else np.zeros((n_boxes, n_oct), dtype=out_dt)
            )
            if c_flat is not None and self._s_raw_oct_by_par is not None:
                c_cols_p = self._cheb_par_indices[p]
                if c_cols_p.size:
                    oct_p = oct_p + c_flat[:, c_cols_p] @ self._s_raw_oct_by_par[p].T
            out += oct_p[:, node_oct] * par_signs[None, :, p]
        return np.ascontiguousarray(out.reshape(*lead, self.n_q), dtype=out_dt)

    def _transform_src_modes_for_b3(
        self, src_act: np.ndarray, perm_idx: int, refl_mask: int
    ) -> np.ndarray:
        """Apply :math:`B_3` element ``(perm_idx, refl_mask)`` to source modes."""
        x = src_act[..., self.src_perm_gather[perm_idx]]
        if refl_mask != 0:
            x = x * self._src_refl_signs[refl_mask]
        return x

    def _transform_tgt_modes_for_b3(
        self, tgt_modes: np.ndarray, perm_idx: int, refl_mask: int
    ) -> np.ndarray:
        """Apply :math:`B_3` target action ``A_pi @ D_r`` in parity blocks."""
        y = tgt_modes
        if refl_mask != 0:
            y = y * self._tgt_refl_signs[refl_mask]
        blocks_pi = self._a_perm_blocks[perm_idx]
        if blocks_pi is None:
            return y
        lead = y.shape[:-1]
        y_flat = y.reshape(-1, self.n_tgt_modes)
        out = np.empty_like(y_flat)
        for rows_out, cols_in, blk_t in blocks_pi:
            out[:, rows_out] = y_flat[:, cols_in] @ blk_t
        return out.reshape(*lead, self.n_tgt_modes)

    def apply_neighbor_modes(
        self, delta: tuple[int, int, int], src_act: np.ndarray
    ) -> np.ndarray:
        """Apply non-self List 1 neighbor *delta* to source modes ``(..., M_src)``.

        In ``"pde_conforming"`` mode returns target PDE modes ``(..., M_tgt)``;
        in ``"exact_orbit"`` mode returns nodal target values ``(..., q^3)``.
        """
        orbit_id, _, _, perm_idx, refl_mask = self._offset_meta[
            (int(delta[0]), int(delta[1]), int(delta[2]))
        ]
        orb = self.orbit_factors[orbit_id]
        src_t = self._transform_src_modes_for_b3(src_act, perm_idx, refl_mask)
        y_canon = orb.apply(src_t)
        if self.config.factoring_mode == "pde_conforming":
            return self._transform_tgt_modes_for_b3(y_canon, perm_idx, refl_mask)
        # exact_orbit: permute canonical target nodes to delta's orientation
        perm = self._offset_node_perm[(int(delta[0]), int(delta[1]), int(delta[2]))]
        return y_canon[..., perm]

    def reconstruct_neighbor_matrix(self, delta: tuple[int, int, int]) -> np.ndarray:
        """Reconstruct the ``(q^3, q^3)`` nodal interaction matrix for *delta*."""
        d = (int(delta[0]), int(delta[1]), int(delta[2]))
        orbit_id, b_code, _, perm_idx, refl_mask = self._offset_meta[d]
        orb = self.orbit_factors[orbit_id]
        core_c = orb.materialize_core()

        # Reconstruct nodal canonical matrix first or via modal B_3 transform!
        # Using modal B_3 transform directly tests the exact B_3 equivariant path:
        if self.config.factoring_mode == "pde_conforming":
            u_pde = self.u_pde
            assert u_pde is not None
            # Modal core for delta: (A_pi D_r) @ core_c @ S_g
            # Source S_g maps c_act -> c_act[gather[pi]] * signs[r]
            g_idx = self.src_perm_gather[perm_idx]
            s_sgn = self._src_refl_signs[refl_mask]
            # (core_c @ S_g)[:, j] = sum_m core_c[:, m] s_sgn[m] delta_{g_idx[m], j}
            inv_g = np.argsort(g_idx)
            core_d = core_c[:, inv_g] * s_sgn[None, inv_g]
            core_d = self._transform_tgt_modes_for_b3(
                core_d.T, perm_idx, refl_mask
            ).T
            # Lift to nodal: Q_H @ core_d @ P_act @ C_3
            t_cheb = np.ascontiguousarray(
                (u_pde @ core_d) @ self.p_act, dtype=self.dtype
            )
            # Apply C_3^T on the right via separable 3D contraction on rows!
            return _apply_separable_3d(t_cheb, self.c_gl_to_cheb_1d.T)

        # exact_orbit: core_c is (q^3, M_src) in canonical frame
        # T_delta = P_fwd @ (core_c @ S_g @ P_act @ C_3)
        perm = b_code_node_permutation(b_code, self.quad_order, 3)
        g_idx = self.src_perm_gather[perm_idx]
        s_sgn = self._src_refl_signs[refl_mask]
        inv_g = np.argsort(g_idx)
        a_d = core_c[perm, :][:, inv_g] * s_sgn[None, inv_g]
        t_cheb = np.ascontiguousarray(a_d @ self.p_act, dtype=self.dtype)
        return _apply_separable_3d(t_cheb, self.c_gl_to_cheb_1d.T)

    def reconstruct_self_matrix(self) -> np.ndarray:
        """Reconstruct the ``(q^3, q^3)`` self-interaction matrix."""
        if self.config.factoring_mode == "exact_orbit":
            assert self._self_weyl is not None
            return self._self_weyl.reconstruct_dense()
        u_pde = self.u_pde
        assert (
            u_pde is not None
            and self._self_residual_core is not None
            and self._s_raw_oct_by_par is not None
        )
        res_dense = self._self_residual_core.materialize_dense()
        s_raw = self._unfold_octant_blocks(
            self._s_raw_oct_by_par, self._cheb_par_indices
        )
        t_cheb = s_raw + (u_pde @ res_dense) @ self.p_act
        return _apply_separable_3d(
            np.ascontiguousarray(t_cheb, dtype=self.dtype), self.c_gl_to_cheb_1d.T
        )

    def apply_stencil_27(
        self,
        f_stencil: Mapping[tuple[int, int, int], np.ndarray] | np.ndarray,
    ) -> np.ndarray:
        """Evaluate the full 27-box List 1 potential on the center target box.

        :arg f_stencil: Either a mapping ``offset -> f_box (q^3,)`` where
            ``offset = target_box - source_box`` in ``{-1, 0, 1}^3``, or an
            array of shape ``(3, 3, 3, q^3)`` indexed by
            ``(dx + 1, dy + 1, dz + 1)`` for ``source_offset = (dx, dy, dz)``
            relative to the target box (so ``delta = (-dx, -dy, -dz)``).
        :returns: Target potential at the center box's ``q^3`` nodes.
        """
        if isinstance(f_stencil, Mapping):
            offsets = list(f_stencil.keys())
            f_stack = np.stack([np.asarray(f_stencil[o]) for o in offsets], axis=0)
            src_act_all, cheb_all = self.encode_source_boxes(f_stack)
            idx_map = {
                (int(o[0]), int(o[1]), int(o[2])): i for i, o in enumerate(offsets)
            }
            if self.config.factoring_mode == "pde_conforming":
                assert self._self_residual_core is not None
                out_dt = np.result_type(f_stack.dtype, self.dtype)
                acc = np.zeros(self.n_tgt_modes, dtype=out_dt)
                cheb_self: np.ndarray | None = None
                if (0, 0, 0) in idx_map:
                    i0 = idx_map[(0, 0, 0)]
                    cheb_self = cheb_all[i0]
                    acc = acc + self._self_residual_core.apply(src_act_all[i0])
                for d, idx in idx_map.items():
                    if d != (0, 0, 0):
                        acc = acc + self.apply_neighbor_modes(d, src_act_all[idx])
                return self.decode_target_modes(acc, cheb_self=cheb_self)

            assert self._self_weyl is not None
            out_dt = np.result_type(f_stack.dtype, self.dtype)
            out = np.zeros(self.n_q, dtype=out_dt)
            if (0, 0, 0) in idx_map:
                i0 = idx_map[(0, 0, 0)]
                out = out + self._self_weyl.apply(f_stack[i0 : i0 + 1])[0]
            for d, idx in idx_map.items():
                if d != (0, 0, 0):
                    out = out + self.apply_neighbor_modes(d, src_act_all[idx])
            return out

        arr = np.asarray(f_stencil)
        if arr.shape != (3, 3, 3, self.n_q):
            raise ValueError(
                f"Expected f_stencil shape (3, 3, 3, {self.n_q}), got {arr.shape}"
            )
        f_flat = arr.reshape(27, self.n_q)
        src_act_all, cheb_all = self.encode_source_boxes(f_flat)
        if self.config.factoring_mode == "pde_conforming":
            assert self._self_residual_core is not None
            out_dt = np.result_type(arr.dtype, self.dtype)
            acc = self._self_residual_core.apply(src_act_all[13]).astype(
                out_dt, copy=True
            )
            for idx, (sx, sy, sz) in enumerate(
                (ix, iy, iz)
                for ix in (-1, 0, 1)
                for iy in (-1, 0, 1)
                for iz in (-1, 0, 1)
            ):
                if (sx, sy, sz) == (0, 0, 0):
                    continue
                delta = (-sx, -sy, -sz)
                acc = acc + self.apply_neighbor_modes(delta, src_act_all[idx])
            return self.decode_target_modes(acc, cheb_self=cheb_all[13])

        assert self._self_weyl is not None
        out = self._self_weyl.apply(f_flat[13:14])[0].astype(
            np.result_type(arr.dtype, self.dtype), copy=True
        )
        for idx, (sx, sy, sz) in enumerate(
            (ix, iy, iz)
            for ix in (-1, 0, 1)
            for iy in (-1, 0, 1)
            for iz in (-1, 0, 1)
        ):
            if (sx, sy, sz) == (0, 0, 0):
                continue
            delta = (-sx, -sy, -sz)
            out = out + self.apply_neighbor_modes(delta, src_act_all[idx])
        return out

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        list1_fold: List1Fold | None = None,
    ) -> np.ndarray:
        """Apply the 3D List 1 operator to a uniform ``(nx, ny, nz, q^3)`` grid.

        Amortizes the :math:`O(q^4)` box-level Chebyshev encoding and
        muted-mode removal once per box across all 26 neighbors, batches each
        neighbor offset into a single BLAS GEMM across all interacting box
        pairs, and performs one octant-folded PDE decode per target box.

        :arg f_grid: Nodal source densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap neighbor indices periodically;
            otherwise use free-space open boundaries.
        :arg list1_fold: Overrides the option of the same name in the config.
            The folded path keeps its own packed copy of the matrices, see
            ``list1_fold_bytes`` in :meth:`memory_report`.
        :returns: List 1 potentials of shape ``(nx, ny, nz, q^3)``.
        """
        arr = np.asarray(f_grid)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        nx, ny, nz, _ = arr.shape
        out_dt = np.result_type(arr.dtype, self.dtype)

        # 1. Single amortized O(q^4) encode across all boxes!
        src_act, cheb_raw = self.encode_source_boxes(arr)

        fold_opt = self.config.list1_fold if list1_fold is None else list1_fold
        if arr.size and folds_uniform_grid(
            fold_opt, quad_order=self.quad_order, n_boxes=nx * ny * nz
        ):
            u_fold = self.apply_folded_grid_modes(
                src_act, cheb_raw, periodic=periodic
            )
            if self.config.factoring_mode == "pde_conforming":
                u_fold = self.decode_target_modes(u_fold, cheb_self=cheb_raw)
            return np.ascontiguousarray(u_fold, dtype=out_dt)

        if self.config.factoring_mode == "pde_conforming":
            assert self._self_residual_core is not None
            # 2. Self-interaction residual in modal space (parity-blocked)
            u_modes = self._self_residual_core.apply(src_act).astype(
                out_dt, copy=True
            )

            # 3. Orbit-batched BLAS GEMM: ONLY 3 GEMMs across all 26 neighbors!
            for oid in range(3):
                orb = self.orbit_factors[oid]
                chunks: list[np.ndarray] = []
                meta_chunks: list[
                    tuple[
                        tuple[int, int, int],
                        tuple[slice, slice, slice] | None,
                        tuple[int, int, int],
                        int,
                        int,
                    ]
                ] = []
                for delta in self._offsets_by_orbit[oid]:
                    dx, dy, dz = delta
                    _, _, _, perm_idx, refl_mask = self._offset_meta[delta]
                    if periodic:
                        sub = np.roll(
                            np.roll(np.roll(src_act, dx, axis=0), dy, axis=1),
                            dz,
                            axis=2,
                        )
                        t_sl = None
                        shp = (nx, ny, nz)
                    else:
                        tx = slice(max(0, dx), nx + min(0, dx))
                        ty = slice(max(0, dy), ny + min(0, dy))
                        tz = slice(max(0, dz), nz + min(0, dz))
                        sx = slice(max(0, -dx), nx + min(0, -dx))
                        sy = slice(max(0, -dy), ny + min(0, -dy))
                        sz = slice(max(0, -dz), nz + min(0, -dz))
                        sub = src_act[sx, sy, sz, :]
                        if sub.size == 0:
                            continue
                        t_sl = (tx, ty, tz)
                        shp = (sub.shape[0], sub.shape[1], sub.shape[2])
                    sub_t = self._transform_src_modes_for_b3(
                        sub.reshape(-1, self.n_src_active), perm_idx, refl_mask
                    )
                    chunks.append(sub_t)
                    meta_chunks.append((delta, t_sl, shp, perm_idx, refl_mask))
                if not chunks:
                    continue
                x_all = np.ascontiguousarray(np.vstack(chunks))
                y_all = orb.apply(x_all)
                row_off = 0
                for _, t_sl, shp, perm_idx, refl_mask in meta_chunks:
                    cnt = shp[0] * shp[1] * shp[2]
                    y_sub = self._transform_tgt_modes_for_b3(
                        y_all[row_off : row_off + cnt], perm_idx, refl_mask
                    ).reshape(*shp, self.n_tgt_modes)
                    row_off += cnt
                    if t_sl is None:
                        u_modes += y_sub
                    else:
                        u_modes[t_sl[0], t_sl[1], t_sl[2], :] += y_sub

            # 4. Single amortized octant-folded PDE decode + particular solution
            return self.decode_target_modes(u_modes, cheb_self=cheb_raw)

        # exact_orbit mode: also batch all 26 neighbors into 3 canonical orbit GEMMs!
        assert self._self_weyl is not None
        out = (
            self._self_weyl.apply(arr.reshape(-1, self.n_q))
            .reshape(nx, ny, nz, self.n_q)
            .astype(out_dt, copy=True)
        )

        for oid in range(3):
            orb = self.orbit_factors[oid]
            chunks_ex: list[np.ndarray] = []
            meta_ex: list[
                tuple[
                    tuple[int, int, int],
                    tuple[slice, slice, slice] | None,
                    tuple[int, int, int],
                ]
            ] = []
            for delta in self._offsets_by_orbit[oid]:
                dx, dy, dz = delta
                _, _, _, perm_idx, refl_mask = self._offset_meta[delta]
                if periodic:
                    sub = np.roll(
                        np.roll(np.roll(src_act, dx, axis=0), dy, axis=1),
                        dz,
                        axis=2,
                    )
                    t_sl = None
                    shp = (nx, ny, nz)
                else:
                    tx = slice(max(0, dx), nx + min(0, dx))
                    ty = slice(max(0, dy), ny + min(0, dy))
                    tz = slice(max(0, dz), nz + min(0, dz))
                    sx = slice(max(0, -dx), nx + min(0, -dx))
                    sy = slice(max(0, -dy), ny + min(0, -dy))
                    sz = slice(max(0, -dz), nz + min(0, -dz))
                    sub = src_act[sx, sy, sz, :]
                    if sub.size == 0:
                        continue
                    t_sl = (tx, ty, tz)
                    shp = (sub.shape[0], sub.shape[1], sub.shape[2])
                chunks_ex.append(
                    self._transform_src_modes_for_b3(
                        sub.reshape(-1, self.n_src_active), perm_idx, refl_mask
                    )
                )
                meta_ex.append((delta, t_sl, shp))
            if not chunks_ex:
                continue
            x_all = np.ascontiguousarray(np.vstack(chunks_ex))
            y_all = orb.apply(x_all)
            row_off = 0
            for delta, t_sl, shp in meta_ex:
                cnt = shp[0] * shp[1] * shp[2]
                perm = self._offset_node_perm[delta]
                y_sub = y_all[row_off : row_off + cnt, :][:, perm].reshape(
                    *shp, self.n_q
                )
                row_off += cnt
                if t_sl is None:
                    out += y_sub
                else:
                    out[t_sl[0], t_sl[1], t_sl[2], :] += y_sub
        return out

    def apply_folded_grid_modes(
        self, src_act: np.ndarray, cheb_raw: np.ndarray, *, periodic: bool = False
    ) -> np.ndarray:
        """Apply the folded List 1 to the output of :meth:`encode_source_boxes`.

        :returns: PDE target modes ``(nx, ny, nz, M_tgt)`` in
            ``"pde_conforming"`` mode, the potential ``(nx, ny, nz, q^3)`` in
            ``"exact_orbit"`` mode.
        """
        from volumential.fmm._list1_grid_fold import get_grid_fold

        nx, ny, nz = src_act.shape[:3]
        fold = get_grid_fold(self, (nx, ny, nz), periodic)
        return fold.apply(src_act, cheb_raw)

    def __getstate__(self) -> dict[str, Any]:
        """Leave out the folded plans; the next folded apply builds them again."""
        return {**self.__dict__, "_grid_folds": {}}

    def memory_report(self) -> MemoryReport:
        """Return exact byte-level storage and compression ratios vs dense."""
        itemsize = int(self.dtype.itemsize)
        dense_one = self.n_q * self.n_q * itemsize
        dense_26 = 26 * dense_one
        dense_27 = 27 * dense_one

        cores_bytes = sum(o.nbytes for o in self.orbit_factors)
        if self.config.factoring_mode == "pde_conforming":
            assert (
                self._self_residual_core is not None
                and self._u_oct_by_par is not None
                and self._s_raw_oct_by_par is not None
            )
            self_bytes = self._self_residual_core.nbytes
            # Shared box-level operators: 1D Cheb mats, octant-folded U_pde,
            # particular solver (muted modes' self-residual folded in),
            # parity-blocked S_3 perm mats, muted block
            shared_bytes = (
                int(self.v_cheb_1d.nbytes + self.c_gl_to_cheb_1d.nbytes)
                + sum(int(u.nbytes) for u in self._u_oct_by_par)
                + sum(int(s.nbytes) for s in self._s_raw_oct_by_par)
                + sum(
                    int(blk.nbytes)
                    for blocks in self._a_perm_blocks
                    if blocks is not None
                    for _, _, blk in blocks
                )
                + sum(int(blk.nbytes) for _, _, blk in self._p_act_mut_blocks)
            )
        else:
            assert self._self_weyl is not None
            self_bytes = self._self_weyl.nbytes
            shared_bytes = int(
                self.v_cheb_1d.nbytes + self.c_gl_to_cheb_1d.nbytes
            ) + sum(int(blk.nbytes) for _, _, blk in self._p_act_mut_blocks)

        total_bytes = cores_bytes + self_bytes + shared_bytes
        return MemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_src_active=self.n_src_active,
            n_muted_removed=self.n_muted_removed,
            n_tgt_modes=self.n_tgt_modes,
            orbit_ranks=(
                self.orbit_factors[0].rank,
                self.orbit_factors[1].rank,
                self.orbit_factors[2].rank,
            ),
            dense_26_neighbors_bytes=dense_26,
            dense_all_27_bytes=dense_27,
            factored_cores_bytes=cores_bytes,
            factored_self_bytes=self_bytes,
            shared_basis_bytes=shared_bytes,
            factored_total_bytes=total_bytes,
            neighbor_compression_ratio=dense_26 / max(cores_bytes, 1),
            total_compression_ratio=dense_27 / max(total_bytes, 1),
            list1_fold_bytes=retained_bytes(self._grid_folds),
        )

    def to_projected_payload(self) -> Any:
        """Pack this factored table into a cached :class:`ProjectedTablePayload`."""
        from volumential.fmm.pde_conforming._projected_cache import (
            ProjectedTablePayload,
        )

        extra: dict[str, np.ndarray] = {
            "v_cheb_1d": self.v_cheb_1d,
            "c_gl_to_cheb_1d": self.c_gl_to_cheb_1d,
            "act_col_indices": self.act_col_indices,
            "src_par": self.src_par,
            "src_perm_gather": self.src_perm_gather,
            "tgt_par": self.tgt_par,
            "oct_node_idx": self._oct_node_idx,
            "oct_par_signs": self._oct_par_signs,
        }
        for p, (a_rows, m_cols, blk) in enumerate(self._p_act_mut_blocks):
            extra[f"pmut_a_{p}"] = a_rows
            extra[f"pmut_m_{p}"] = m_cols
            extra[f"pmut_b_{p}"] = blk

        orbit_meta: list[dict[str, Any]] = []
        for oid, orb in enumerate(self.orbit_factors):
            orbit_meta.append(
                {
                    "orbit_id": int(orb.orbit_id),
                    "name": str(orb.name),
                    "canonical_offset": list(orb.canonical_offset),
                    "is_svd": bool(orb.is_svd),
                    "rank": int(orb.rank),
                }
            )
            if orb.is_svd:
                assert orb.u_left is not None and orb.v_right is not None
                extra[f"orb_{oid}_u"] = orb.u_left
                extra[f"orb_{oid}_v"] = orb.v_right
            else:
                assert orb.core is not None
                extra[f"orb_{oid}_c"] = orb.core

        meta: dict[str, Any] = {
            "dtype": self.dtype.str,
            "n_src_active": int(self.n_src_active),
            "n_muted_removed": int(self.n_muted_removed),
            "n_tgt_modes": int(self.n_tgt_modes),
            "orbits": orbit_meta,
            "has_u_oct": self._u_oct_by_par is not None,
            "has_s_raw_oct": self._s_raw_oct_by_par is not None,
            "has_self_res": self._self_residual_core is not None,
            "has_self_weyl": self._self_weyl is not None,
        }
        if self._u_oct_by_par is not None:
            for p, blk in enumerate(self._u_oct_by_par):
                extra[f"u_oct_{p}"] = blk
        if self._s_raw_oct_by_par is not None:
            for p, blk in enumerate(self._s_raw_oct_by_par):
                extra[f"s_oct_{p}"] = blk
        if self._self_residual_core is not None:
            sc = self._self_residual_core
            meta["self_res_shape"] = [int(sc.n_tgt), int(sc.n_src)]
            for p in range(8):
                extra[f"sres_s_{p}"] = sc.src_blocks[p]
                extra[f"sres_t_{p}"] = sc.tgt_blocks[p]
                extra[f"sres_m_{p}"] = sc.mat_blocks[p]
        if self._self_weyl is not None:
            sw = self._self_weyl
            extra["weyl_rep_rows"] = sw.rep_rows
            extra["weyl_row_to_rep"] = sw.row_to_rep
            extra["weyl_row_to_stab"] = sw.row_to_stab
            extra["weyl_stab_perms"] = np.stack(sw.stab_perms, axis=0)
            extra["weyl_rep_mat"] = sw.rep_mat

        perm_counts: list[int] = []
        for p_idx, p_blks in enumerate(self._a_perm_blocks):
            if p_blks is None:
                perm_counts.append(-1)
            else:
                perm_counts.append(len(p_blks))
                for b_idx, (r_out, c_in, blk_t) in enumerate(p_blks):
                    extra[f"aperm_{p_idx}_{b_idx}_r"] = r_out
                    extra[f"aperm_{p_idx}_{b_idx}_c"] = c_in
                    extra[f"aperm_{p_idx}_{b_idx}_m"] = blk_t
        meta["a_perm_counts"] = perm_counts

        return ProjectedTablePayload(
            T_cases=np.zeros((1,), dtype=self.dtype),
            extra_arrays=extra,
            metadata=meta,
            from_cache=False,
        )

    @classmethod
    def from_projected_payload(
        cls, config: List1FactoredConfig, payload: Any
    ) -> List1FactoredTable:
        """Reconstruct a :class:`List1FactoredTable` from a cached payload."""
        extra: dict[str, np.ndarray] = payload.extra_arrays
        meta: dict[str, Any] = payload.metadata

        obj = object.__new__(cls)
        obj.config = config
        obj.dtype = np.dtype(meta["dtype"])
        obj.quad_order = int(config.quad_order)
        obj.n_q = obj.quad_order**3
        obj.v_cheb_1d = extra["v_cheb_1d"]
        obj.c_gl_to_cheb_1d = extra["c_gl_to_cheb_1d"]
        obj.act_col_indices = extra["act_col_indices"]
        obj.n_src_active = int(meta["n_src_active"])
        obj.n_muted_removed = int(meta["n_muted_removed"])
        obj.n_tgt_modes = int(meta["n_tgt_modes"])
        obj.src_par = extra["src_par"]
        obj.src_perm_gather = extra["src_perm_gather"]
        obj.tgt_par = extra["tgt_par"]
        obj._oct_node_idx = extra["oct_node_idx"]
        obj._oct_par_signs = extra["oct_par_signs"]
        obj._grid_folds = {}

        orbits: list[_CanonicalOrbitFactor] = []
        for oid, om in enumerate(meta["orbits"]):
            is_svd = bool(om["is_svd"])
            co = om["canonical_offset"]
            orbits.append(
                _CanonicalOrbitFactor(
                    orbit_id=int(om["orbit_id"]),
                    name=str(om["name"]),
                    canonical_offset=(int(co[0]), int(co[1]), int(co[2])),
                    is_svd=is_svd,
                    rank=int(om["rank"]),
                    core=None if is_svd else extra[f"orb_{oid}_c"],
                    u_left=extra[f"orb_{oid}_u"] if is_svd else None,
                    v_right=extra[f"orb_{oid}_v"] if is_svd else None,
                )
            )
        obj.orbit_factors = (orbits[0], orbits[1], orbits[2])

        obj._u_oct_by_par = (
            tuple(extra[f"u_oct_{p}"] for p in range(8))
            if meta["has_u_oct"]
            else None
        )
        obj._s_raw_oct_by_par = (
            tuple(extra[f"s_oct_{p}"] for p in range(8))
            if meta["has_s_raw_oct"]
            else None
        )
        if meta["has_self_res"]:
            n_t, n_s = meta["self_res_shape"]
            obj._self_residual_core = _ParityBlockDiagSelf(
                n_tgt=int(n_t),
                n_src=int(n_s),
                src_blocks=tuple(extra[f"sres_s_{p}"] for p in range(8)),
                tgt_blocks=tuple(extra[f"sres_t_{p}"] for p in range(8)),
                mat_blocks=tuple(extra[f"sres_m_{p}"] for p in range(8)),
            )
        else:
            obj._self_residual_core = None

        if meta["has_self_weyl"]:
            stab_2d = extra["weyl_stab_perms"]
            obj._self_weyl = _WeylCompressedSelf(
                rep_rows=extra["weyl_rep_rows"],
                row_to_rep=extra["weyl_row_to_rep"],
                row_to_stab=extra["weyl_row_to_stab"],
                stab_perms=tuple(
                    np.ascontiguousarray(stab_2d[i]) for i in range(stab_2d.shape[0])
                ),
                rep_mat=extra["weyl_rep_mat"],
            )
        else:
            obj._self_weyl = None

        all_modes = select_chebyshev_mode_indices(3, obj.quad_order, "max")
        cheb_par = np.asarray([_mode_parity(m) for m in all_modes], dtype=np.int32)
        obj._cheb_par_indices = tuple(
            np.flatnonzero(cheb_par == p).astype(np.int32) for p in range(8)
        )
        act_mask = np.zeros(obj.n_q, dtype=bool)
        act_mask[obj.act_col_indices] = True
        obj._mut_col_indices = np.flatnonzero(~act_mask).astype(np.int32)
        obj._p_act_mut_blocks = tuple(
            (extra[f"pmut_a_{p}"], extra[f"pmut_m_{p}"], extra[f"pmut_b_{p}"])
            for p in range(8)
        )

        masks = np.arange(8, dtype=np.int32)[:, None]
        src_bits = masks & obj.src_par[None, :]
        src_pop = (src_bits & 1) + ((src_bits >> 1) & 1) + ((src_bits >> 2) & 1)
        obj._src_refl_signs = np.ascontiguousarray(
            np.where((src_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
        )
        if obj.tgt_par.size > 0:
            tgt_bits = masks & obj.tgt_par[None, :]
            tgt_pop = (
                (tgt_bits & 1) + ((tgt_bits >> 1) & 1) + ((tgt_bits >> 2) & 1)
            )
            obj._tgt_refl_signs = np.ascontiguousarray(
                np.where((tgt_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
            )
            obj._tgt_par_indices = tuple(
                np.flatnonzero(obj.tgt_par == p).astype(np.int32) for p in range(8)
            )
            perm_blocks: list[
                tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None
            ] = []
            for p_idx, cnt in enumerate(meta["a_perm_counts"]):
                if cnt < 0:
                    perm_blocks.append(None)
                else:
                    perm_blocks.append(
                        tuple(
                            (
                                extra[f"aperm_{p_idx}_{b_idx}_r"],
                                extra[f"aperm_{p_idx}_{b_idx}_c"],
                                extra[f"aperm_{p_idx}_{b_idx}_m"],
                            )
                            for b_idx in range(int(cnt))
                        )
                    )
            obj._a_perm_blocks = tuple(perm_blocks)
        else:
            obj._tgt_refl_signs = np.zeros((8, 0), dtype=np.float64)
            obj._tgt_par_indices = ()
            obj._a_perm_blocks = ()

        obj._offset_meta = {
            d: _decode_orbit_b_code(d) for d in ALL_NONSELF_OFFSETS_3D
        }
        obj._offsets_by_orbit = tuple(
            tuple(
                d for d in ALL_NONSELF_OFFSETS_3D if obj._offset_meta[d][0] == oid
            )
            for oid in range(3)
        )
        obj._offset_node_perm = {}
        if config.factoring_mode == "exact_orbit":
            for d, (_, b_code, _, _, _) in obj._offset_meta.items():
                obj._offset_node_perm[d] = b_code_node_permutation(
                    b_code, obj.quad_order, 3
                )
        return obj


def build_list1_factored_table(
    config: List1FactoredConfig,
) -> List1FactoredTable:
    """Build a factored :math:`O(q^4)` 3D List 1 table directly from *config*.

    Constructs the 4 canonical :math:`B_3` interaction blocks (self, face,
    edge, vertex) using stabilizer-reduced exact builders and factors them
    according to *config*.
    """
    t_self, canon_neighbors = build_canonical_dense_list1_tables(
        config.quad_order,
        kernel=config.kernel,
        param=config.param,
        box_extent=config.box_extent,
    )
    return List1FactoredTable.from_canonical_tables(config, t_self, canon_neighbors)


def factor_near_field_table(
    table: Any,
    *,
    kernel: KernelKind = "laplace",
    param: float = 0.0,
    factoring_mode: FactoringMode = "pde_conforming",
    harm_deg: int | None = None,
    strip_muted: bool = True,
    svd_tol: float | None = 1.0e-13,
) -> List1FactoredTable:
    """Opt-in bridge factoring a 3D near-field interaction table.

    Wraps an existing 3D
    :class:`~volumential.tables.table.NearFieldInteractionTable`, extracting
    only the 4 same-level canonical :math:`B_3` blocks (self, face, edge,
    vertex) and returning a :class:`List1FactoredTable`.
    """
    if int(table.dim) != 3:
        raise ValueError(
            f"factor_near_field_table requires dim=3, got {table.dim!r}"
        )
    q = int(table.quad_order)
    h = float(table.source_box_extent)
    n_q = q**3

    # Map table node order to canonical lexicographic GL node order
    _, pts_01, _, _, _ = _unit_box_gl_grid_3d(q)
    pts_tbl = np.asarray(table.q_points, dtype=np.float64) / h
    # Match each canonical GL point to its index in table.q_points
    dists = np.linalg.norm(pts_01[:, None, :] - pts_tbl[None, :, :], axis=2)
    c_to_tbl = np.argmin(dists, axis=1)
    if float(np.max(dists[np.arange(n_q), c_to_tbl])) > 1.0e-12:
        raise ValueError(
            "NearFieldInteractionTable nodes do not match canonical 3D "
            "Gauss--Legendre grid"
        )

    entry_map = reduced_entry_map(table)
    raw_data = np.asarray(table.data)

    def _extract_case_matrix(qtr_vec: tuple[int, int, int]) -> np.ndarray:
        cid = int(table.case_indices[table.case_encode(qtr_vec)])
        if cid < 0:
            raise ValueError(f"Case vector {qtr_vec!r} not present in table gallery")
        # Full entry id layout: (cid * n_q + mode) * n_q + target
        full_ids = np.arange(cid * n_q * n_q, (cid + 1) * n_q * n_q, dtype=np.int64)
        if entry_map is not None:
            pos, signs = entry_map.positions_and_signs(full_ids)
            vals = raw_data[pos] * signs
        else:
            vals = raw_data[full_ids]
        raw = vals.reshape(n_q, n_q).T
        return np.ascontiguousarray(raw[np.ix_(c_to_tbl, c_to_tbl)])

    t_self = _extract_case_matrix((0, 0, 0))
    canon_neighbors = {
        (-1, 0, 0): _extract_case_matrix((-4, 0, 0)),
        (-1, -1, 0): _extract_case_matrix((-4, -4, 0)),
        (-1, -1, -1): _extract_case_matrix((-4, -4, -4)),
    }
    cfg = List1FactoredConfig(
        quad_order=q,
        kernel=kernel,
        param=param,
        box_extent=h,
        factoring_mode=factoring_mode,
        harm_deg=harm_deg,
        strip_muted=strip_muted,
        svd_tol=svd_tol,
    )
    return List1FactoredTable.from_canonical_tables(cfg, t_self, canon_neighbors)


__all__ = [
    "ALL_NONSELF_OFFSETS_3D",
    "CANONICAL_NONSELF_OFFSETS_3D",
    "CANONICAL_ORBIT_NAMES_3D",
    "FactoringMode",
    "KernelKind",
    "List1FactoredConfig",
    "List1FactoredTable",
    "MemoryReport",
    "build_canonical_dense_list1_tables",
    "build_list1_factored_table",
    "factor_near_field_table",
    "reconstruct_dense_neighbor_via_b3",
]
