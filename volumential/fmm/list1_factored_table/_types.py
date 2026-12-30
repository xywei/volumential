# SPDX-License-Identifier: MIT
"""Configuration, constants, and factor records for List 1 factored tables."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm._list1_factored_kernels import loopty_matmul
from volumential.fmm.list1_fold import List1Fold, validate_list1_fold


#: Supported constant-coefficient 3D elliptic PDE kernel families.
KernelKind = Literal["laplace", "yukawa", "helmholtz"]

#: Supported List 1 table factoring strategies.
FactoringMode = Literal["pde_conforming", "exact_orbit", "dense_orbit"]

#: Canonical integer box-unit offsets for the 3 non-self 3D List 1 orbits.
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0),  # face (6 neighbors)
    (-1, -1, 0),  # edge (12 neighbors)
    (-1, -1, -1),  # vertex (8 neighbors)
)

#: Canonical quarter-box-unit offsets for the 6 cross-size 3D 2-to-1 List 1 orbits
#: (3 fine-target/coarse-source + 3 coarse-target/fine-source = 112 cases).
CANONICAL_CROSS_SIZE_QUARTER_VECS_3D: tuple[tuple[int, int, int], ...] = (
    (-3, -1, -1),  # fine target, face-adjacent (24 cases)
    (-3, -3, -1),  # fine target, edge-adjacent (24 cases)
    (-3, -3, -3),  # fine target, vertex-adjacent (8 cases)
    (-6, -2, -2),  # coarse target, face-adjacent (24 cases)
    (-6, -6, -2),  # coarse target, edge-adjacent (24 cases)
    (-6, -6, -6),  # coarse target, vertex-adjacent (8 cases)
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
    from volumential.fmm.pde_conforming.basis import _build_1d_gl_to_cheb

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


def _parallel_matmul(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Compute ``out = mat_a @ mat_b`` via compiled BLIS-packed Loopty GEMM.

    Delegates to :func:`volumential.fmm._list1_factored_kernels.loopty_matmul`,
    providing OpenMP 2D panel parallelism and host SIMD FMA without Python
    thread pools when BLAS runs single-threaded (e.g. ``OPENBLAS_NUM_THREADS=1``).
    """
    return loopty_matmul(mat_a, mat_b, out=out)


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




@dataclass(frozen=True)
class List1FactoredConfig:
    """Configuration for building a factored :math:`O(q^4)` 3D List 1 table.

    :arg quad_order: 1D Gauss--Legendre order :math:`q \\ge 2` (:math:`q^3` DOFs).
    :arg kernel: PDE kernel family (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
    :arg param: Kernel parameter (:math:`\\kappa > 0` for Yukawa, :math:`k > 0`
        for Helmholtz, ``0.0`` for Laplace).
    :arg box_extent: Physical width :math:`b > 0` of a leaf box.
    :arg factoring_mode: ``"pde_conforming"`` (shared orthonormal PDE target
        basis + muted-mode source stripping + local particular solution),
        ``"exact_orbit"`` (muted-mode source stripping + exact truncated-SVD
        compression of the 3 canonical orbits + 48-element :math:`B_3` Weyl-chamber
        self compression), or ``"dense_orbit"`` (exact dense canonical orbit
        blocks without low-rank SVD or parameter-dependent muted-mode
        projection, ideal for machine-precision folding and parameter reuse).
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
        if self.factoring_mode not in (
            "pde_conforming",
            "exact_orbit",
            "dense_orbit",
        ):
            raise ValueError(
                "factoring_mode must be 'pde_conforming', 'exact_orbit', or "
                f"'dense_orbit', got {self.factoring_mode!r}"
            )
        if self.factoring_mode == "dense_orbit":
            object.__setattr__(self, "strip_muted", False)
            object.__setattr__(self, "svd_tol", None)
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
    #: Number of cross-size (2:1 unequal-level) neighbor cases represented.
    n_cross_size_cases: int = 0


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


