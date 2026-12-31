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
CANONICAL_NONSELF_OFFSETS_3D = ((-1, 0, 0), (-1, -1, 0), (-1, -1, -1))
CANONICAL_CROSS_SIZE_QUARTER_VECS_3D = (
    (-3, -1, -1), (-3, -3, -1), (-3, -3, -3),
    (-6, -2, -2), (-6, -6, -2), (-6, -6, -6),
)
CANONICAL_ORBIT_NAMES_3D = ("face", "edge", "vertex")
ALL_NONSELF_OFFSETS_3D = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)
_CANON_KEY_TO_ORBIT_ID = {(-4, 0, 0): 0, (-4, -4, 0): 1, (-4, -4, -4): 2}
_parallel_matmul = loopty_matmul


def _validate_kernel_and_param(
    kernel: str, param: float
) -> tuple[KernelKind, float, float | complex, np.dtype[Any]]:
    """Validate *kernel* and *param*, returning ``(kind, param, sigma, dtype)``."""
    kind, p = str(kernel).lower().strip(), float(param)
    if not math.isfinite(p) or p < 0.0:
        raise ValueError(f"param must be finite and >= 0, got {param!r}")
    if kind == "laplace":
        if p != 0.0:
            raise ValueError(f"laplace requires param=0.0, got {param!r}")
        return "laplace", 0.0, 0.0, np.dtype(np.float64)
    if kind in ("yukawa", "helmholtz"):
        if p <= 0.0:
            raise ValueError(f"{kind} requires param > 0, got {param!r}")
        if kind == "yukawa":
            return "yukawa", p, p * p, np.dtype(np.float64)
        return "helmholtz", p, -(p * p), np.dtype(np.complex128)
    raise ValueError(f"unsupported kernel={kernel!r}")


def _unit_box_gl_grid_3d(
    q_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pts_c, pts_01, w3, v_cheb_1d, c_gl_to_cheb_1d)`` on 3D GL."""
    q = int(q_order)
    if q < 2:
        raise ValueError(f"quad_order must be >= 2, got {q_order!r}")
    from volumential.fmm.pde_conforming.basis import _build_1d_gl_to_cheb

    xi, w1, v1, c1 = _build_1d_gl_to_cheb(q)
    gx, gy, gz = np.meshgrid(xi, xi, xi, indexing="ij")
    pc = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1))
    w3 = np.ascontiguousarray(np.einsum("i,j,k->ijk", w1, w1, w1).ravel())
    return pc, np.ascontiguousarray(pc + 0.5), w3, v1, c1


def _canonical_gl_node_map(table0: Any, q_order: int) -> np.ndarray:
    """Return permutation mapping canonical 3D GL nodes to *table0*."""
    pts_01 = _unit_box_gl_grid_3d(q_order)[1]
    pts_t = np.asarray(table0.q_points, np.float64) / float(table0.source_box_extent)
    d = np.linalg.norm(pts_01[:, None, :] - pts_t[None, :, :], axis=2)
    idx = np.argmin(d, axis=1).astype(np.int64)
    if float(np.max(d[np.arange(pts_01.shape[0]), idx])) > 1.0e-12:
        raise ValueError("table nodes do not match canonical 3D GL grid")
    return idx


def _solid_harmonic_axis_parities_3d(order: int) -> list[int]:
    """Return 3D axis-reflection parity bitmasks for ``eval_*_3d`` modes."""
    p = int(order)
    par = [0] * ((p + 1) * (p + 1))
    for n in range(p + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            xp, yp = (am & 1, 0) if m >= 0 else ((am + 1) & 1, 1)
            par[n * (n + 1) + m] = xp | (yp << 1) | (((n - am) & 1) << 2)
    return par


def _default_harm_deg_3d(q_order: int) -> int:
    """Return default 3D PDE-conforming harmonic degree for *q_order*."""
    q = int(q_order)
    return 2 * q if q <= 4 else min(2 * q, 32)


@dataclass(frozen=True)
class List1FactoredConfig:
    """Configuration for building a factored :math:`O(q^4)` 3D List 1 table."""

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
            raise ValueError(f"quad_order must be >= 2, got {self.quad_order!r}")
        _validate_kernel_and_param(self.kernel, self.param)
        if not math.isfinite(float(self.box_extent)) or float(self.box_extent) <= 0:
            raise ValueError(f"box_extent must be > 0, got {self.box_extent!r}")
        if self.factoring_mode not in (
            "pde_conforming",
            "exact_orbit",
            "dense_orbit",
        ):
            raise ValueError(f"invalid factoring_mode={self.factoring_mode!r}")
        if self.factoring_mode == "dense_orbit":
            object.__setattr__(self, "strip_muted", False)
            object.__setattr__(self, "svd_tol", None)
        if self.harm_deg is not None and (
            isinstance(self.harm_deg, bool) or int(self.harm_deg) < 1
        ):
            raise ValueError(f"harm_deg must be >= 1, got {self.harm_deg!r}")
        if self.svd_tol is not None and (
            not math.isfinite(float(self.svd_tol)) or not 0 < float(self.svd_tol) < 1
        ):
            raise ValueError(f"svd_tol must lie in (0, 1), got {self.svd_tol!r}")
        object.__setattr__(self, "list1_fold", validate_list1_fold(self.list1_fold))


@dataclass(frozen=True)
class MemoryReport:
    """Memory footprint and compression summary of :class:`List1FactoredTable`."""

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
    list1_fold_bytes: int = 0
    n_cross_size_cases: int = 0


@dataclass(frozen=True)
class _CanonicalOrbitFactor:
    """Storage for one canonical non-self :math:`B_3` neighbor orbit."""

    orbit_id: int
    name: str
    canonical_offset: tuple[int, int, int]
    is_svd: bool
    rank: int
    core: np.ndarray | None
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
            return (x @ self.v_right.T) @ self.u_left.T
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
        dt = np.result_type(
            src_act.dtype, *(m.dtype for m in self.mat_blocks if m.size)
        )
        out = np.zeros((*src_act.shape[:-1], self.n_tgt), dtype=dt)
        for s_i, t_i, blk in zip(
            self.src_blocks, self.tgt_blocks, self.mat_blocks, strict=True
        ):
            if s_i.size and t_i.size:
                out[..., t_i] = src_act[..., s_i] @ blk.T
        return out

    def materialize_dense(self) -> np.ndarray:
        """Return full ``(M_tgt, M_src)`` core matrix."""
        dt = self.mat_blocks[0].dtype if self.mat_blocks else np.float64
        out = np.zeros((self.n_tgt, self.n_src), dtype=dt)
        for s_i, t_i, blk in zip(
            self.src_blocks, self.tgt_blocks, self.mat_blocks, strict=True
        ):
            if s_i.size and t_i.size:
                out[np.ix_(t_i, s_i)] = blk
        return out
