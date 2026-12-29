# SPDX-License-Identifier: MIT
"""Wave-11 Symbolic Cartesian Taylor 6-Cone Volume FMM Engine and PDE-Conforming
Bridge.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace as dataclass_replace
from functools import lru_cache
from typing import Any, Literal, cast

import numpy as np
from loopty import Rows
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla
import pyopencl.tools as cl_tools
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    SumpyTimingFuture,
    _resolve_queue,
    collect_events,
    to_host,
)
from volumential._runtime.native_c_backend import (
    CPUBackend,
    HostScratchPool,
    NativeCUnavailableError,
    SolverCalls,
    native_c_available,
    normalize_cpu_backend,
)
from volumential._runtime.precision import (
    DEFAULT_PRECISION_POLICY,
    PrecisionPolicy,
    PrecisionReport,
    resolve_precision,
)
from volumential._runtime.traversal import NativeTreeGeometry
from volumential.fmm._base import _FPNDWranglerBase, warn_missing_near_field
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.list4 import (
    list4_upsampled_q_order,
    list4_upsampling_matrix,
)
from volumential.fmm.native_driver import (
    NativeFMMPlan,
    NativeTraversalAdapter,
    build_native_fmm_plan,
    drive_native_fmm,
)
from volumential.fmm.pde_conforming.basis import (
    _eval_conforming_taylor_basis_numpy,
    _mask_cross_parity,
    _pack_parity_matrix,
    _residual_fold_tol,
    _sparsify_projected_matrix,
)
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig,
    _ParsedPDEKernel,
)
from volumential.fmm.pde_conforming.engine import (
    BasePDEConformingEngine,
    _resolve_list1_traversal_arrays,
)
from volumential.fmm.pde_conforming.kernels import run_verify_canonical_weights
from volumential.fmm.pde_recurrence import (
    PDESymmetryResult,
    detect_pde_symmetry,
)
from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    TaylorBasisSpec,
    build_taylor_basis,
    build_taylor_octant_m2m,
    eval_kernel_taylor_derivatives,
    eval_taylor_basis,
    parse_taylor_kernel,
    walsh_hadamard,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_1d,
    launch_2d,
    taylor_biharmonic_monopole_csr_schedule,
    taylor_dense_matvec_complex_schedule,
    taylor_dense_matvec_schedule,
    taylor_e2e_biharmonic_sep_csr_schedule,
    taylor_e2e_merge_schedule,
    taylor_e2e_sep_csr_schedule,
    taylor_e2e_sep_fp16_csr_schedule,
    taylor_e2e_split_y_schedule,
    taylor_e2e_split_z_schedule,
    taylor_e2t_azimuthal_rec_schedule,
    taylor_e2t_bessel_radial_schedule,
    taylor_e2t_biharmonic_radial_horner_schedule,
    taylor_e2t_radial_horner_schedule,
    taylor_gather_box_weights_schedule,
    taylor_l2l_apply_wh_schedule,
    taylor_l2p_volume_schedule,
    taylor_list34_csr_schedule,
    taylor_m2m_apply_wh_schedule,
    taylor_octant_wh_backward_schedule,
    taylor_octant_wh_forward_schedule,
    taylor_p2m_volume_schedule,
    taylor_scatter_box_pot_schedule,
    taylor_sparse_apply_schedule,
    taylor_svd_m2l_complex_csr_schedule,
    taylor_svd_m2l_csr_schedule,
    taylor_t2e_azimuthal_rec_schedule,
    taylor_t2e_bessel_radial_schedule,
    taylor_t2e_biharmonic_radial_horner_schedule,
    taylor_t2e_radial_horner_schedule,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    AUTO_LEGENDRE_KB_THRESHOLD,
    AUTO_LEGENDRE_ORDER_THRESHOLD,
    LegendreBasisSpec,
    _quantize_pde_terms,
    adjoint_pde_terms,
    build_legendre_all_orthant_m2m,
    build_legendre_basis,
    build_legendre_octant_m2m,
    eval_legendre_m2p_kernel_mat,
    eval_legendre_p2l_kernel_mat,
    is_self_adjoint_pde,
    normalize_pde_terms,
    parse_symbolic_pde,
    pde_order_from_terms,
    resolve_basis_kind,
    select_adaptive_orders_by_level,
)
from volumential.fmm.taylor_m2l.operators import (
    compute_m2l_memory_metrics,
    select_taylor_m2l_order,
)
from volumential.fmm.taylor_m2l.plans import (
    BesselLevelDeviceOps,
    LevelHierarchyPlan,
    LevelM2LPlan,
    List4DevicePlan,
    List34LevelPlan,
    MonomialLevelDeviceOps,
    SVDLevelDeviceOps,
    build_level_m2l_plan,
    upload_bessel_level_ops,
    upload_monomial_level_ops,
    upload_svd_level_ops,
)
from volumential.fmm.taylor_m2l.recurrence_basis import (
    RecurrenceBasisSpec,
    build_recurrence_all_orthant_m2m,
    build_recurrence_basis,
    build_recurrence_octant_m2m,
    eval_recurrence_m2p_kernel_mat,
    eval_recurrence_p2l_kernel_mat,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    RSR_SUPPORTED_KINDS,
    SO3BasisSpec,
    apply_rsr_l2l_numpy,
    apply_rsr_m2m_numpy,
    build_rsr_dense_octant_m2m,
    build_rsr_m2m_operators,
    build_so3_basis,
    eval_so3_m2p_kernel_mat,
    eval_so3_p2l_kernel_mat,
    resolve_m2m_mode,
)
from volumential.fmm.unequal_lists import (
    LevelModes,
    UnequalLists,
    UnequalListsReport,
    check_unequal_lists_route,
)
from volumential.tables.list1 import apply_list1_tables


logger = logging.getLogger(__name__)


# Cached accumulate=False / accumulate=True schedule wrappers
@lru_cache(maxsize=64)
def _m2m_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_m2m_apply_wh_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _sparse_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_sparse_apply_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _sparse_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_sparse_apply_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _dense_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _dense_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _dense_cplx_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_complex_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _dense_cplx_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_complex_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _l2p_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_l2p_volume_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _list34_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_list34_csr_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _list34_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_list34_csr_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _e2t_bessel_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_e2t_bessel_radial_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _e2t_bessel_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_e2t_bessel_radial_schedule(tk, wg, owg, accumulate=True)


@dataclass(frozen=True)
class TaylorM2LConfig:
    """Configuration for :class:`TaylorM2LFarFieldEngine`.

    Parameters
    ----------
    tol:
        Target relative far-field accuracy in ``(0, 0.1]`` (default ``1e-9``).
    order:
        Optional explicit Cartesian Taylor expansion order :math:`p`. When
        ``None``, selected automatically via
        :func:`~volumential.fmm.taylor_m2l.operators.select_taylor_m2l_order`.
    m2l_mode:
        6-cone M2L compression mode: ``"auto"`` (uses ``"monomial_exp"`` for
        Laplace, Yukawa, Biharmonic, and low-to-moderate-frequency 2D/3D
        Helmholtz :math:`k b \\le 6`, and ``"svd"`` for high-frequency
        Helmholtz, Stokeslet, Elasticity, and arbitrary symbolic kernels),
        ``"monomial_exp"``, or ``"svd"``.
    precision:
        Precision tier: ``"auto"``, ``"fp64"``, ``"fp32"``, or
        ``"fp16_mixed"`` (per-box rescaled IEEE-754 binary16 E2E storage with
        FP32 accumulation).
    precision_policy:
        Optional :class:`~volumential._runtime.precision.PrecisionPolicy`.
    transform:
        Loopty schedule target: ``"auto"``, ``"cpu"``, or ``"gpu"``.
    use_merge_shift:
        Enable Cheng--Greengard--Rokhlin (1999) parent-level merge-and-shift
        on ``±z`` (2D merge) and ``±y`` (1D merge) cones in ``monomial_exp``
        mode (default ``True``).
    pde_conforming:
        Wave-9d PDE-conforming List 1 acceleration config: ``"auto"``,
        ``bool``,
        :class:`~volumential.fmm.pde_conforming.config.PDEConformingConfig`,
        or ``dict``.
    traversal_mode:
        Wave-9c native traversal strategy: ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``.
    list4_upsampling:
        List-4 source upsampling factor (``None`` uses default ``1.5``).
    kernel_type:
        Kernel family when ``kernel`` is not supplied: ``"laplace"``,
        ``"yukawa"``, ``"helmholtz"``, ``"biharmonic"``, or ``"stokeslet_ij"``.
    kappa:
        Yukawa screening parameter :math:`\\kappa \\ge 0`.
    helmholtz_k:
        Helmholtz wavenumber :math:`k \\ge 0`.
    backend : str
        CPU execution backend: ``"opencl"`` (default) or ``"loopty-c"``
        (compiled Native-C AVX-512 OpenMP kernels running directly on host
        NumPy arrays with zero PyOpenCL / PoCL dispatch overhead).
    use_native_c:
        Convenience boolean selecting ``backend="loopty-c"`` when ``backend``
        is left at its default.
    basis:
        Local/multipole polynomial basis: ``"auto"`` (uses Wave-14d
        :func:`~volumential.fmm.pde_recurrence.symmetry.select_pde_basis` to
        select ``"recurrence"`` for symmetric 2D/3D PDEs up to :math:`p \\le 36`
        in 3D or any :math:`p` in 2D, falling back to ``"legendre"`` for
        non-symmetric PDEs or :math:`p > 36` in 3D), ``"monomial"``,
        ``"legendre"``, or ``"recurrence"``.
    order_by_level:
        Optional per-level adaptive expansion order specification: ``None``
        (uniform ``order`` across all levels), ``"auto"`` (excess-bandwidth
        level-adaptive order :math:`p(L)`), a ``dict[int, int]`` mapping level
        index to order, or a ``Sequence[int]`` of length ``nlevels``.
    pde_terms:
        Optional physical constant-coefficient linear PDE specification
        mapping derivative multi-index ``beta`` to coefficient ``c_beta``
        (requires ``basis="legendre"`` or ``basis="auto"`` and pairs
        automatically with 2-shell collocation / SVD M2L).
    pde_expr:
        Optional symbolic constant-coefficient PDE expression (SymPy, Pymbolic,
        or :mod:`sumpy` kernel) parsed via
        :func:`~volumential.fmm.taylor_m2l.legendre_basis.parse_symbolic_pde`.
    pde_diff_vars:
        Optional sequence of differentiation variables ``(dx, dy, ...)`` for
        *pde_expr*.
    pde_params:
        Optional mapping of symbolic parameter substitutions for *pde_expr*.
    m2m_mode:
        M2M / L2L translation algorithm: ``"auto"`` (selects :math:`O(p^3)`
        ``"rotate_shift_rotate"`` in 3D ``basis="legendre"`` at high order
        :math:`p \\ge p^*` and :math:`O(p^4)` 8x Walsh--Hadamard ``"dense_wh"``
        at lower orders), ``"dense_wh"``, or ``"rotate_shift_rotate"``.
    unequal_lists:
        How List 3 and List 4 apply their matrices: ``"symmetric"`` (one matrix
        per symmetry class of box positions, see
        :mod:`volumential.fmm.unequal_lists`), ``"stored"`` (one matrix per box
        position), or ``"auto"`` (``"symmetric"`` with ``backend="loopty-c"``,
        else ``"stored"``). ``"planewave"`` raises: it is a route of
        :mod:`volumential.fmm.exp_m2l`.
    """

    tol: float = 1e-9
    order: int | None = None
    m2l_mode: str = "auto"
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    transform: str = "auto"
    use_merge_shift: bool = True
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto"
    traversal_mode: str = "auto"
    list4_upsampling: float | None = None
    kernel_type: str = "laplace"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    backend: CPUBackend = "opencl"
    use_native_c: bool = False
    basis: str = "auto"
    order_by_level: dict | Sequence[int] | Literal["auto"] | None = None
    pde_terms: dict | None = None
    pde_expr: Any = None
    pde_diff_vars: Sequence[Any] | None = None
    pde_params: dict | None = None
    m2m_mode: str = "auto"
    unequal_lists: str = "auto"

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolved CPU execution backend (``'opencl'`` or ``'loopty-c'``)."""
        if self.backend == "loopty-c" or self.use_native_c:
            return "loopty-c"
        return "opencl"

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        tol_f = float(self.tol)
        if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if self.order is not None and int(self.order) < 2:
            raise ValueError(f"order must be >= 2, got {self.order!r}")
        if self.m2l_mode not in ("auto", "monomial_exp", "svd"):
            raise ValueError(
                f"unknown m2l_mode={self.m2l_mode!r}; expected 'auto', "
                f"'monomial_exp', or 'svd'"
            )
        if self.transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={self.transform!r}; expected 'auto', "
                f"'cpu', or 'gpu'"
            )
        if self.basis not in ("auto", "monomial", "legendre", "recurrence"):
            raise ValueError(
                f"unknown basis={self.basis!r}; expected 'auto', 'monomial', "
                f"'legendre', or 'recurrence'"
            )
        if self.m2m_mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
            raise ValueError(
                f"unknown m2m_mode={self.m2m_mode!r}; expected 'auto', "
                f"'dense_wh', or 'rotate_shift_rotate'"
            )
        check_unequal_lists_route(self.unequal_lists)
        if self.pde_terms is not None and self.pde_expr is not None:
            raise ValueError("Specify at most one of pde_terms or pde_expr")
        if self.order_by_level is not None and self.order_by_level != "auto":
            if isinstance(self.order_by_level, dict):
                for lv_k, p_v in self.order_by_level.items():
                    if int(p_v) < 2:
                        raise ValueError(
                            f"order_by_level[{lv_k}] must be >= 2, got {p_v!r}"
                        )
            elif isinstance(self.order_by_level, Sequence) and not isinstance(
                self.order_by_level, (str, bytes)
            ):
                for idx_k, p_v in enumerate(self.order_by_level):
                    if int(p_v) < 2:
                        raise ValueError(
                            f"order_by_level[{idx_k}] must be >= 2, got {p_v!r}"
                        )
            else:
                raise TypeError(
                    "order_by_level must be None, 'auto', dict[int, int], or "
                    f"Sequence[int], got {type(self.order_by_level).__name__}"
                )
        if not isinstance(self.use_native_c, bool):
            raise TypeError(
                "use_native_c must be a bool, "
                f"got {type(self.use_native_c).__name__}"
            )
        resolved = normalize_cpu_backend(
            None
            if (self.use_native_c and self.backend == "opencl")
            else self.backend,
            use_native_c=self.use_native_c,
        )
        object.__setattr__(self, "backend", resolved)
        if resolved == "loopty-c" and not native_c_available():
            raise NativeCUnavailableError(
                "TaylorM2LConfig(backend='loopty-c') requires a working C99 "
                "compiler; install gcc/clang or use backend='opencl'."
            )


class _HostTimingFuture:
    """Zero-OpenCL wall-time future compatible with :class:`TimingRecorder`."""

    def __init__(self, elapsed_s: float) -> None:
        """Record elapsed host wall time in seconds."""
        self._elapsed_s = float(elapsed_s)

    def __call__(self) -> float:
        """Return recorded wall time in seconds."""
        return self._elapsed_s


class _SplitComplexLevel:
    """Split-complex SoA ``(re, im)`` expansion buffer for one tree level."""

    def __init__(self, re: cla.Array, im: cla.Array) -> None:
        """Store real and imaginary device arrays."""
        self.re = re
        self.im = im

    def __iadd__(self, other: _SplitComplexLevel) -> _SplitComplexLevel:
        """In-place complex addition."""
        self.re += other.re
        self.im += other.im
        return self

    def __add__(self, other: _SplitComplexLevel) -> _SplitComplexLevel:
        """Out-of-place complex addition."""
        return _SplitComplexLevel(self.re + other.re, self.im + other.im)


def _real_levels(levels: Any, is_complex: bool) -> list[list[Any]]:
    """Return per-level real arrays, for complex data the real parts first."""
    if not is_complex:
        return [list(levels)]
    return [[lv.re for lv in levels], [lv.im for lv in levels]]


def _any_pairs(infos: Any) -> bool:
    """Return whether any level of a List 3 has pairs."""
    counts = (int(getattr(inf, "count", 0)) for inf in infos if inf is not None)
    return any(n > 0 for n in counts)


class _LevelExpansionList(list):
    """Per-level expansion list supporting ``+`` and ``+=`` for native drivers."""

    def __iadd__(self, other: Any) -> _LevelExpansionList:
        """In-place level-wise addition."""
        for i in range(len(self)):
            self[i] += other[i]
        return self

    def __add__(self, other: Any) -> _LevelExpansionList:
        """Out-of-place level-wise addition."""
        out = _LevelExpansionList()
        for i in range(len(self)):
            out.append(self[i] + other[i])
        return out


class _TaylorTreeIndepProxy:
    """Minimal tree-independent metadata container expected by
    ``BasePDEConformingEngine``.
    """

    def __init__(self, target_kernels: Sequence[Any]) -> None:
        """Store *target_kernels* tuple."""
        self.target_kernels = tuple(target_kernels)


def _quantize_fp16_box_rows(
    queue: cl.CommandQueue,
    arr_dev: cla.Array,
    allocator: Any,
) -> tuple[cla.Array, cla.Array]:
    """Per-box rescale *arr_dev* ``(n_b, n_exp)`` into IEEE-754 binary16 ``uint16`` +
    FP32 scale.
    """
    host = np.asarray(to_host(queue, arr_dev), dtype=np.float32)
    row_max = np.max(np.abs(host), axis=1)
    scales = np.where(
        row_max > 0.0,
        np.maximum(row_max / np.float32(32768.0), np.float32(1e-30)),
        np.float32(1.0),
    ).astype(np.float32)
    scaled = np.where(
        row_max[:, None] > 0.0, host / scales[:, None], np.float32(0.0)
    )
    bits = np.ascontiguousarray(scaled.astype(np.float16)).view(np.uint16)
    return (
        cla.to_device(queue, bits, allocator=allocator),
        cla.to_device(queue, np.ascontiguousarray(scales), allocator=allocator),
    )


def _run_sep_e2e_csr(
    queue: cl.CommandQueue,
    w_re: cla.Array,
    w_im: cla.Array,
    dec_pow: cla.Array,
    u_re_pow: cla.Array,
    u_im_pow: cla.Array,
    v_re_pow: cla.Array,
    v_im_pow: cla.Array,
    cid_du_abs: cla.Array,
    cid_du_sgn: cla.Array,
    cid_dv_abs: cla.Array,
    cid_dv_sgn: cla.Array,
    cid_dd_idx: cla.Array,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: cla.Array,
    v_im: cla.Array,
    *,
    use_fp16_storage: bool,
    transform: str,
    allocator: Any,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Launch separable 1D-factored E2E (FP64, FP32, or FP16-mixed)."""
    n_tgt, n_exp = int(v_re.shape[0]), int(v_re.shape[1])
    if use_fp16_storage:
        for ev in wait_for:
            ev.wait()
        wr_b, wr_s = _quantize_fp16_box_rows(queue, w_re, allocator)
        wi_b, wi_s = _quantize_fp16_box_rows(queue, w_im, allocator)
        evt = launch_2d(
            taylor_e2e_sep_fp16_csr_schedule,
            queue,
            transform,
            n_exp,
            n_tgt,
            (),
            {
                "w_re_bits": wr_b,
                "w_im_bits": wi_b,
                "w_re_scales": wr_s,
                "w_im_scales": wi_s,
                "dec_pow": dec_pow,
                "u_re_pow": u_re_pow,
                "u_im_pow": u_im_pow,
                "v_re_pow": v_re_pow,
                "v_im_pow": v_im_pow,
                "cid_du_abs": cid_du_abs,
                "cid_du_sgn": cid_du_sgn,
                "cid_dv_abs": cid_dv_abs,
                "cid_dv_sgn": cid_dv_sgn,
                "cid_dd_idx": cid_dd_idx,
                "pair_sbox": pair_sbox_rows,
                "pair_cid": pair_cid_rows,
                "v_re": v_re,
                "v_im": v_im,
            },
            wait_for=None,
        )
        evt.wait()
        del wr_b, wr_s, wi_b, wi_s
        return evt

    dt = np.dtype(v_re.dtype)
    return launch_2d(
        taylor_e2e_sep_csr_schedule,
        queue,
        transform,
        n_exp,
        n_tgt,
        (("T_val", dt), ("T_mat", dt), ("T_out", dt)),
        {
            "w_re": w_re,
            "w_im": w_im,
            "dec_pow": dec_pow,
            "u_re_pow": u_re_pow,
            "u_im_pow": u_im_pow,
            "v_re_pow": v_re_pow,
            "v_im_pow": v_im_pow,
            "cid_du_abs": cid_du_abs,
            "cid_du_sgn": cid_du_sgn,
            "cid_dv_abs": cid_dv_abs,
            "cid_dv_sgn": cid_dv_sgn,
            "cid_dd_idx": cid_dd_idx,
            "pair_sbox": pair_sbox_rows,
            "pair_cid": pair_cid_rows,
            "v_re": v_re,
            "v_im": v_im,
        },
        wait_for=wait_for,
    )


class TaylorM2LPDEConformingEngine(BasePDEConformingEngine):
    """Wave-9d :math:`B_3` orbit-resident PDE-conforming leaf engine for
    :class:`TaylorM2LFarFieldEngine`.

    Couples Volumential's Chebyshev source encoding, oblique muted-bubble
    stripping, :math:`B_3` orbit-resident compressed List 1, and fused
    :math:`\\mathcal{H}_p` L2P directly with Cartesian Taylor multipoles and
    locals (zero :mod:`sumpy` far-field codegen).
    """

    def __init__(
        self, wrangler: TaylorM2LFarFieldEngine, config: PDEConformingConfig
    ) -> None:
        """Bind *wrangler* and PDE-conforming *config*."""
        super().__init__(wrangler, config)
        self._cached_src_w0_dev: Any = None
        self._p2m_by_lev: dict[int, Any] = {}
        self._p2m_box_cache: dict[
            int, tuple[cla.Array, cla.Array, cla.Array | None]
        ] = {}
        self._p2m_box_host_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray | None]
        ] = {}
        self._l2p_box_cache: dict[
            int, tuple[cla.Array, cla.Array, cla.Array | None]
        ] = {}
        self._l2p_box_host_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray | None]
        ] = {}

    def clear_transient_state(self) -> None:
        """Drop per-pass cached arrays and release pool VRAM."""
        super().clear_transient_state()
        self._cached_src_w0_dev = None

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for a
        :class:`TaylorM2LFarFieldEngine`."""
        tree = wrangler.tree
        dim = int(tree.dimensions)
        if dim not in (2, 3):
            return (
                False,
                (
                    f"TaylorM2LPDEConformingEngine requires dim in (2, 3), got "
                    f"{tree.dimensions}"
                ),
            )
        if not getattr(wrangler, "near_field_table", None):
            return False, "no near_field_table supplied"
        if getattr(wrangler, "is_complex", False):
            # Complex Helmholtz uses standard List-1 path cleanly when real-split
            # far-field is active unless dtype is complex; fall back cleanly.
            return (
                False,
                "complex Helmholtz far-field uses direct List-1 table coupling",
            )
        counts = to_host(wrangler.queue, tree.box_target_counts_nonchild)
        box_levels = to_host(wrangler.queue, tree.box_levels)

        def _taylor_filter(pk: _ParsedPDEKernel) -> str | None:
            if pk.pde_kind not in ("laplace", "yukawa", "biharmonic", "stokeslet"):
                return f"unsupported pde_kind={pk.pde_kind!r}"
            if pk.tgt_deriv_order != 0 or pk.src_deriv_order != 0:
                return (
                    "derivatives are not supported in TaylorM2L "
                    "PDE-conforming coupling"
                )
            return None

        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler,
            device_tree=tree,
            root_extent=float(tree.root_extent),
            dim=dim,
            counts=np.asarray(counts),
            box_levels=np.asarray(box_levels),
            target_filter=_taylor_filter,
        )
        return ok, reason

    def _ensure_setup(self) -> None:
        """Build shared List-1 orbit tables, Chebyshev P2M, and fused L2P."""
        if self._setup_done:
            return

        w: TaylorM2LFarFieldEngine = self.wrangler
        cfg = self.config
        queue = w.queue
        tree = w.tree
        trav = w.traversal
        dtype = np.dtype(w.dtype)
        far_dt = np.dtype(w.work_dtype)
        kkw = w.kernel_extra_kwargs or {}

        trav_tboxes_host, trav_nstarts_host, trav_nlists_host, nlists_dev = (
            _resolve_list1_traversal_arrays(trav, tree, queue, cfg.traversal_mode)
        )

        def _probe_basis(
            loc_h: Any,
            base_knl: Any,
            pts_c_unit: np.ndarray,
            _deg_h: int,
            _n_tgt_h: int,
            b_l: float | None,
            lv: int | None,
        ) -> np.ndarray:
            ext = 1.0 if (lv is None or b_l is None) else float(b_l)
            pts_scaled = ext * pts_c_unit
            mat = _eval_conforming_taylor_basis_numpy(
                loc_h,
                base_knl,
                pts_scaled,
                ext,
                kernel_extra_kwargs=kkw,
                out_dtype=np.dtype(np.float64),
            )
            if mat is None:
                raise RuntimeError(
                    "analytic NumPy conforming Taylor probe failed for TaylorM2L"
                )
            if np.iscomplexobj(mat):
                mat_re = np.real(mat)
                mat_im = np.imag(mat)
                if (
                    float(np.max(np.abs(mat_re))) == 0.0
                    and float(np.max(np.abs(mat_im))) > 0.0
                ):
                    mat = mat_im
                else:
                    mat = mat_re
            return np.ascontiguousarray(mat, dtype=np.float64)

        dim = int(tree.dimensions)
        common = self._setup_common(
            device_tree=tree,
            root_extent=float(tree.root_extent),
            nsources=int(tree.nsources),
            dim=dim,
            dtype=dtype,
            inv_scale_factor=1.0,
            raw_counts=to_host(queue, tree.box_target_counts_nonchild),
            box_centers_host=np.asarray(to_host(queue, tree.box_centers)),
            box_levels_host=np.asarray(to_host(queue, tree.box_levels)),
            box_starts_tgt_host=np.asarray(to_host(queue, tree.box_target_starts)),
            box_starts_src_host=np.asarray(to_host(queue, tree.box_source_starts)),
            trav_tboxes_host=trav_tboxes_host,
            trav_nstarts_host=trav_nstarts_host,
            trav_nlists_host=trav_nlists_host,
            nlists_dev=nlists_dev,
            probe_conforming_basis=_probe_basis,
            engine_name="TaylorM2LPDEConformingEngine",
        )

        pts_c_unit = common["pts_c_unit"]
        w_c_unit = common["w_c_unit"]
        v_src = common["V_src"]
        h_par = common["tgt_par"]
        p_h_unit = common["P_H_base_unit"]
        v_h_unit = common["V_H_base_unit"]
        p_h_by_lev = common["P_H_base_by_lev"]
        v_h_by_lev = common["V_H_base_by_lev"]

        pts_tuple = tuple(pts_c_unit[ax] for ax in range(dim))
        reuse_unit = self.is_homogeneous and not w._has_varying_orders

        if reuse_unit:
            bas_u = w.basis_for_level(0)
            b_mat_u = eval_taylor_basis(bas_u, *pts_tuple)
            p2m_unit = np.ascontiguousarray(
                (b_mat_u.T * w_c_unit[None, :]) @ v_src, dtype=far_dt
            )
            pmat_u = _pack_parity_matrix(queue, p2m_unit)
            for lv in self._active_src_levels:
                b_l = float(tree.root_extent) * (0.5**lv)
                self._p2m_by_lev[lv] = (pmat_u, float(b_l**dim))
        else:
            for lv in self._active_src_levels:
                b_l = float(tree.root_extent) * (0.5**lv)
                bas_lv = w.basis_for_level(lv)
                b_mat_lv = eval_taylor_basis(bas_lv, *pts_tuple)
                p2m_lv = np.ascontiguousarray(
                    ((b_l**dim) * (b_mat_lv.T * w_c_unit[None, :])) @ v_src,
                    dtype=far_dt,
                )
                self._p2m_by_lev[lv] = (_pack_parity_matrix(queue, p2m_lv), 1.0)

        st0 = self._target_states[0]
        l2p_by_lev: dict[int, dict[str, Any]] = {}
        unit_l2p_entry: dict[str, Any] | None = None
        for lv in self._active_tgt_levels:
            if reuse_unit and unit_l2p_entry is not None:
                l2p_by_lev[lv] = unit_l2p_entry
                continue

            bas_lv = w.basis_for_level(lv)
            t_pars = bas_lv.parities.tolist()
            v_loc = eval_taylor_basis(bas_lv, *pts_tuple)
            p_h = p_h_unit if self.is_homogeneous else p_h_by_lev[lv]
            v_h = v_h_unit if self.is_homogeneous else v_h_by_lev[lv]
            assert p_h is not None and v_h is not None

            d_mat = _sparsify_projected_matrix(
                _mask_cross_parity(p_h @ v_loc, h_par, t_pars), v_h, w_c_unit
            )
            d_pmat = _pack_parity_matrix(
                queue, d_mat.astype(self.dtype, copy=False), tol=0.0
            )
            tail_oct_dev = None
            if not cfg.truncate_l2p:
                m_rem = v_loc - v_h @ d_mat
                max_v = max(float(np.max(np.abs(v_loc))), 1.0)
                if float(np.max(np.abs(m_rem))) > 1e-13 * max_v:
                    tail_oct_dev = self._fold_and_pack_octant(
                        m_rem,
                        t_pars,
                        self.dtype,
                        verify_tol=_residual_fold_tol(m_rem, v_loc, v_h, d_mat),
                    )
            entry = {"D_pmat": d_pmat, "tail_oct_pmat": tail_oct_dev}
            if reuse_unit:
                unit_l2p_entry = entry
            l2p_by_lev[lv] = entry

        st0.l2p_by_lev = l2p_by_lev
        self._setup_done = True

    def form_multipoles(
        self,
        level_start_source_box_nrs: Any,
        source_boxes: Any,
        src_weights: Any,
    ) -> tuple[list[Any], Any]:
        """Form Cartesian Taylor multipoles from Chebyshev-encoded sources."""
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        if w._use_native_c:
            from volumential.fmm.pde_conforming._native_c import (
                run_parity_matvec_native_c,
            )

            t_s = time.perf_counter()
            mpoles = w._stage_level_zeros("mpole")
            hold = w._solver_calls.hold
            src_w0_h = hold("leaf weights", to_host(w.queue, src_weights[0]))
            src_raw_h, src_act_h = self._encode_src_modes_native_c(
                src_w0_h, is_weighted=True
            )
            self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = (
                None
            )
            if self.config.reuse_encoded_src and getattr(
                w, "_pde_driver_pass_active", False
            ):
                self._cached_src_raw = src_raw_h
                self._cached_src_act = src_act_h
                self._cached_src_w0_dev = src_w0_h
            far_dt = np.dtype(w.work_dtype)
            src_act_far = (
                src_act_h
                if np.dtype(src_act_h.dtype) == far_dt
                else hold("leaf modes far", src_act_h, far_dt)
            )
            lstarts = (
                w.traversal._structural_host["level_start_source_box_nrs"]
                if level_start_source_box_nrs
                is w.traversal.level_start_source_box_nrs
                else np.asarray(
                    to_host(w.queue, level_start_source_box_nrs), dtype=np.int64
                )
            )
            sboxes = (
                w.traversal._structural_host["source_boxes"]
                if source_boxes is w.traversal.source_boxes
                else np.asarray(to_host(w.queue, source_boxes), dtype=np.int32)
            )
            for lev in range(w.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                lev_start_ibox = int(w._level_start_box_nrs[lev])
                if lev not in self._p2m_box_host_cache:
                    lev_boxes = sboxes[s0:s1]
                    act_ids = np.ascontiguousarray(
                        self._box_to_active[lev_boxes], dtype=np.int32
                    )
                    dst_ids = np.ascontiguousarray(
                        lev_boxes - lev_start_ibox, dtype=np.int32
                    )
                    _, vol_scale_init = self._p2m_by_lev[lev]
                    box_sc_h = (
                        np.full(int(dst_ids.size), vol_scale_init, dtype=far_dt)
                        if vol_scale_init != 1.0
                        else None
                    )
                    self._p2m_box_host_cache[lev] = (act_ids, dst_ids, box_sc_h)
                act_ids_h, dst_ids_h, box_sc_h = self._p2m_box_host_cache[lev]
                pmat, _ = self._p2m_by_lev[lev]
                run_parity_matvec_native_c(
                    src_act_far,
                    pmat,
                    mpoles[lev],
                    src_idx=act_ids_h,
                    dst_idx=dst_ids_h,
                    box_scale=box_sc_h,
                    accumulate=False,
                    queue=w.queue,
                )
            return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

        queue = w.queue
        t0 = cl.enqueue_marker(queue)
        mpoles = w.multipole_expansion_zeros()

        src_w0 = src_weights[0].with_queue(queue)
        src_raw_dev, src_act_dev, evt = self._encode_src_modes(
            src_w0, is_weighted=True
        )
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        if self.config.reuse_encoded_src and getattr(
            w, "_pde_driver_pass_active", False
        ):
            src_raw_dev.add_event(evt)
            src_act_dev.add_event(evt)
            self._cached_src_raw = src_raw_dev
            self._cached_src_act = src_act_dev
            self._cached_src_w0_dev = src_w0

        far_dt = np.dtype(w.work_dtype)
        if np.dtype(src_act_dev.dtype) != far_dt:
            evt.wait()
            src_act_far = src_act_dev.with_queue(queue).astype(far_dt, queue=queue)
            evt = cl.enqueue_marker(
                queue, wait_for=list(getattr(src_act_far, "events", ())) or None
            )
        else:
            src_act_far = src_act_dev

        lstarts = np.asarray(
            to_host(queue, level_start_source_box_nrs), dtype=np.int64
        )
        sboxes = np.asarray(to_host(queue, source_boxes), dtype=np.int32)

        for lev in range(w.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_start_ibox = int(w._level_start_box_nrs[lev])
            mp_view = mpoles[lev]
            if lev not in self._p2m_box_cache:
                lev_boxes = sboxes[s0:s1]
                act_ids = self._box_to_active[lev_boxes].astype(np.int32)
                dst_ids = (lev_boxes - lev_start_ibox).astype(np.int32)
                _, vol_scale_init = self._p2m_by_lev[lev]
                box_sc_cached = (
                    cla.to_device(
                        queue,
                        np.full(int(dst_ids.size), vol_scale_init, dtype=far_dt),
                    )
                    if vol_scale_init != 1.0
                    else None
                )
                self._p2m_box_cache[lev] = (
                    cla.to_device(queue, np.ascontiguousarray(act_ids)),
                    cla.to_device(queue, np.ascontiguousarray(dst_ids)),
                    box_sc_cached,
                )
            act_ids_dev, dst_ids_dev, box_sc_dev = self._p2m_box_cache[lev]
            pmat, _ = self._p2m_by_lev[lev]
            n_lv = int(dst_ids_dev.size)
            evt = self._run_parity_matvec(
                src_act_far,
                pmat,
                mp_view,
                n_boxes=n_lv,
                src_idx_dev=act_ids_dev,
                dst_idx_dev=dst_ids_dev,
                box_scale_dev=box_sc_dev,
                accumulate=False,
                wait_for=[evt],
            )
            mp_view.add_event(evt)

        return mpoles, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )

    def eval_direct(
        self, mode_coefs: Any, *, defer_decode: bool = False
    ) -> tuple[Any, Any]:
        """Evaluate near-field List 1 via Wave-9d :math:`B_3` orbit-resident
        engine."""
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        if w._use_native_c:
            from volumential.fmm.pde_conforming._native_c import (
                run_verify_canonical_weights_native_c,
            )

            t_s = time.perf_counter()
            self._ensure_native_c_host_state()
            can_reuse = (
                self.config.reuse_encoded_src
                and getattr(w, "_pde_driver_pass_active", False)
                and self._cached_src_act is not None
                and self._cached_src_raw is not None
                and self._cached_src_w0_dev is not None
            )
            f_h = w._solver_calls.hold(
                "leaf values", to_host(w.queue, mode_coefs), w.dtype
            )
            if (
                can_reuse
                and self.config.verify_reuse_encoded_src
                and not getattr(w, "_pde_canonical_src_weights", False)
            ):
                diff_max, ref_max = run_verify_canonical_weights_native_c(
                    np.asarray(self._cached_src_w0_dev),
                    f_h,
                    self._box_gidx_c_host,
                    self._nc_inv_w_unit_f64_host,
                    self._act_inv_vol_host,
                )
                is_narrow = np.dtype(f_h.dtype) == np.dtype(np.float32)
                can_reuse = diff_max <= (
                    (1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0)
                    + (1e-6 if is_narrow else 1e-13)
                )
            cached_raw, cached_act = self._cached_src_raw, self._cached_src_act
            self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = (
                None
            )
            if can_reuse:
                assert cached_raw is not None and cached_act is not None
                src_raw_h, src_act_h = cached_raw, cached_act
            else:
                src_raw_h, src_act_h = self._encode_src_modes_native_c(
                    f_h, is_weighted=False
                )
            pot_h = w._solver_calls.zeros(
                "pot list1", (int(w.tree.ntargets),), self.dtype
            )
            u_h = self._eval_direct_target_native_c(
                0, src_raw_h, src_act_h, pot_h, defer_decode=defer_decode
            )
            self._pending_h_accum = (
                [u_h] if (defer_decode and u_h is not None) else None
            )
            return obj_array_1d([pot_h]), _HostTimingFuture(
                time.perf_counter() - t_s
            )

        queue = w.queue
        t0 = cl.enqueue_marker(queue)

        can_reuse = (
            self.config.reuse_encoded_src
            and getattr(w, "_pde_driver_pass_active", False)
            and self._cached_src_act is not None
            and self._cached_src_raw is not None
            and self._cached_src_w0_dev is not None
        )
        f_dev = (
            mode_coefs.with_queue(queue)
            if isinstance(mode_coefs, cla.Array)
            else cla.to_device(
                queue, np.ascontiguousarray(mode_coefs, dtype=w.dtype)
            )
        )
        if (
            can_reuse
            and self.config.verify_reuse_encoded_src
            and not getattr(w, "_pde_canonical_src_weights", False)
        ):
            assert self._cached_src_w0_dev is not None
            diff_max, ref_max = run_verify_canonical_weights(
                queue,
                self._cached_src_w0_dev,
                f_dev,
                self._box_gidx_c_dev,
                self._inv_w_unit_f64_dev,
                self._act_inv_vol_f64_dev,
                transform=self.config.transform,
                allocator=self._mem_pool,
            )
            is_narrow = np.dtype(f_dev.dtype) == np.dtype(np.float32)
            can_reuse = diff_max <= (
                (1e-5 if is_narrow else 1e-12) * max(ref_max, 1.0)
                + (1e-6 if is_narrow else 1e-13)
            )

        cached_raw, cached_act = self._cached_src_raw, self._cached_src_act
        self._cached_src_raw = self._cached_src_act = self._cached_src_w0_dev = None
        if can_reuse:
            assert cached_raw is not None and cached_act is not None
            src_raw_dev, src_act_dev = cached_raw, cached_act
            reuse_evts = collect_events(None, src_raw_dev, src_act_dev)
            evt = cl.enqueue_marker(queue, wait_for=reuse_evts or None)
        else:
            src_raw_dev, src_act_dev, evt = self._encode_src_modes(
                f_dev, is_weighted=False
            )

        pot_arr = cla.zeros(
            queue,
            (int(w.tree.ntargets),),
            dtype=self.dtype,
            allocator=self._mem_pool,
        )
        st0 = self._target_states[0]
        u_h, evt = self._eval_direct_target(
            st0,
            src_raw_dev,
            src_act_dev,
            pot_arr,
            defer_decode=defer_decode,
            evt=evt,
        )
        pot_arr.add_event(evt)
        self._pending_h_accum = [u_h] if (defer_decode and u_h is not None) else None
        if src_raw_dev is not src_act_dev:
            del src_raw_dev
        del src_act_dev
        self._mem_pool.free_held()
        out = obj_array_1d([pot_arr])
        return out, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )

    def eval_direct_batch(
        self,
        mode_coefs_batch: Any,
        *,
        defer_decode: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate near-field List 1 across ``K`` simultaneous RHS densities.

        Parameters
        ----------
        mode_coefs_batch:
            Tree-ordered unweighted densities of shape ``(n_pts, K)``.
        defer_decode:
            If ``True``, return the accumulated harmonic expansion tensor
            ``u_H`` of shape ``(n_tboxes, n_tgt_H, K)`` for deferred fused L2P
            decoding.

        Returns
        -------
        tuple[numpy.ndarray, numpy.ndarray | None]
            ``(pot_batch, u_h_batch)`` where ``pot_batch`` has shape
            ``(n_targets, K)`` and ``u_h_batch`` is returned when
            ``defer_decode=True``.
        """
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        if not w._use_native_c:
            arr_in = np.asarray(to_host(w.queue, mode_coefs_batch), dtype=self.dtype)
            n_pts, n_rhs = int(arr_in.shape[0]), int(arr_in.shape[1])
            pot_out = np.empty((n_pts, n_rhs), dtype=self.dtype)
            for k_i in range(n_rhs):
                p_k, _ = self.eval_direct(
                    np.ascontiguousarray(arr_in[:, k_i]), defer_decode=False
                )
                p_val = (
                    p_k[0]
                    if isinstance(p_k, np.ndarray) and p_k.dtype == object
                    else p_k
                )
                pot_out[:, k_i] = np.asarray(
                    to_host(w.queue, p_val), dtype=self.dtype
                )
            return pot_out, None
        from volumential.fmm.taylor_m2l._batch_native_c import (
            encode_pde_src_modes_batch_native_c,
            eval_pde_direct_batch_native_c,
        )

        f_h = np.ascontiguousarray(
            to_host(w.queue, mode_coefs_batch), dtype=self.dtype
        )
        src_raw_b, src_act_b = encode_pde_src_modes_batch_native_c(
            self, f_h, is_weighted=False
        )
        pot_b = np.zeros((int(w.tree.ntargets), int(f_h.shape[1])), dtype=self.dtype)
        u_h_b = eval_pde_direct_batch_native_c(
            self, src_raw_b, src_act_b, pot_b, defer_decode=defer_decode
        )
        return pot_b, u_h_b

    def eval_locals(
        self,
        level_start_target_box_nrs: Any,
        target_boxes: Any,
        local_exps: list[Any],
        *,
        out_pot: Any = None,
    ) -> tuple[Any, Any]:
        """Fuse Cartesian Taylor local expansions into :math:`\\mathcal{H}_p` and
        decode once.
        """
        self._ensure_setup()
        w: TaylorM2LFarFieldEngine = self.wrangler
        if w._use_native_c:
            from volumential.fmm.pde_conforming._native_c import (
                run_parity_matvec_native_c,
            )

            t_s = time.perf_counter()
            self._ensure_native_c_host_state()
            plan = self.plan
            lstarts = (
                w.traversal._structural_host["level_start_target_box_nrs"]
                if level_start_target_box_nrs
                is w.traversal.level_start_target_box_nrs
                else np.asarray(
                    to_host(w.queue, level_start_target_box_nrs), dtype=np.int64
                )
            )
            tboxes_host = (
                w.traversal._structural_host["target_boxes"]
                if target_boxes is w.traversal.target_boxes
                else np.asarray(to_host(w.queue, target_boxes), dtype=np.int32)
            )
            pending_in = self._pending_h_accum
            self._pending_h_accum = None
            accumulate_pot = out_pot is not None
            if accumulate_pot:
                pot = out_pot
                pot_h = (
                    pot[0]
                    if (isinstance(pot, np.ndarray) and pot.dtype == object)
                    else pot
                )
            else:
                pot_h = w._solver_calls.zeros(
                    "pot leaf far", (int(w.tree.ntargets),), self.dtype
                )
                pot = obj_array_1d([pot_h])

            st0 = self._target_states[0]
            u_h = (
                pending_in[0]
                if pending_in is not None
                else w._solver_calls.zeros(
                    "leaf far modes", (plan.n_tboxes, self.n_tgt_H), self.dtype
                )
            )
            extra_tail_by_lev_h: dict[int, Any] = {}
            for lev in range(w.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                loc_view = local_exps[lev]
                lev_start_ibox = int(w._level_start_box_nrs[lev])
                if lev not in self._l2p_box_host_cache:
                    tboxes_lv = tboxes_host[s0:s1].astype(np.int32)
                    tgt_pos = self._box_to_tgt_pos[tboxes_lv].astype(np.int32)
                    valid = tgt_pos >= 0
                    tboxes_lv, tgt_pos = tboxes_lv[valid], tgt_pos[valid]
                    loc_ids = np.ascontiguousarray(
                        tboxes_lv - lev_start_ibox, dtype=np.int32
                    )
                    tgt_gidx_lv = (
                        None
                        if self.is_homogeneous
                        else np.ascontiguousarray(
                            self._tgt_gidx_c_host[tgt_pos], dtype=np.int32
                        )
                    )
                    self._l2p_box_host_cache[lev] = (
                        np.ascontiguousarray(tgt_pos, dtype=np.int32),
                        loc_ids,
                        tgt_gidx_lv,
                    )
                tgt_pos_h, loc_ids_h, tgt_gidx_lv_h = self._l2p_box_host_cache[lev]
                if int(tgt_pos_h.size) == 0:
                    continue
                loc_in = (
                    loc_view
                    if np.dtype(loc_view.dtype) == self.dtype
                    else w._solver_calls.hold(
                        f"leaf local {lev}", loc_view, self.dtype
                    )
                )
                info = st0.l2p_by_lev[lev]
                run_parity_matvec_native_c(
                    loc_in,
                    info["D_pmat"],
                    u_h,
                    src_idx=loc_ids_h,
                    dst_idx=tgt_pos_h,
                    accumulate=True,
                    queue=w.queue,
                )
                if info["tail_oct_pmat"] is not None:
                    loc_lv_h = w._solver_calls.hold(
                        f"leaf tail {lev}", loc_in[loc_ids_h]
                    )
                    extra_tail_by_lev_h[lev] = (
                        loc_lv_h,
                        info["tail_oct_pmat"],
                        tgt_pos_h,
                        tgt_gidx_lv_h,
                    )
            self._decode_u_H_to_pot_native_c(
                u_h,
                pot_h,
                accumulate=accumulate_pot,
                extra_tail_by_lev=extra_tail_by_lev_h or None,
            )
            return pot, _HostTimingFuture(time.perf_counter() - t_s)

        queue = w.queue
        alloc = self._mem_pool
        plan = self.plan
        t0 = cl.enqueue_marker(queue)

        lstarts = np.asarray(
            to_host(queue, level_start_target_box_nrs), dtype=np.int64
        )
        tboxes_host = np.asarray(to_host(queue, target_boxes), dtype=np.int32)

        pending_in = self._pending_h_accum
        self._pending_h_accum = None
        accumulate_pot = out_pot is not None
        if accumulate_pot:
            pot = out_pot
            pot_arr = (
                pot[0]
                if (isinstance(pot, np.ndarray) and pot.dtype == object)
                else pot
            )
        else:
            pot_arr = cla.zeros(
                queue, (int(w.tree.ntargets),), dtype=self.dtype, allocator=alloc
            )
            pot = obj_array_1d([pot_arr])

        st0 = self._target_states[0]
        u_h = (
            pending_in[0]
            if pending_in is not None
            else cla.zeros(
                queue,
                (plan.n_tboxes, self.n_tgt_H),
                dtype=self.dtype,
                allocator=alloc,
            )
        )
        evt = cl.enqueue_marker(queue, wait_for=collect_events(None, u_h) or None)
        extra_tail_by_lev: dict[int, Any] = {}
        keep_alive: list[cla.Array] = []

        for lev in range(w.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            loc_view = local_exps[lev]
            lev_start_ibox = int(w._level_start_box_nrs[lev])
            if lev not in self._l2p_box_cache:
                self._l2p_box_cache[lev] = self._build_l2p_level_box_cache(
                    tboxes_host[s0:s1], lev_start_ibox, loc_ids_on_device=True
                )
            tgt_pos_dev, loc_ids_dev, tgt_gidx_lv_dev = self._l2p_box_cache[lev]
            n_lv = int(tgt_pos_dev.size)
            if n_lv == 0:
                continue
            loc_in = (
                loc_view
                if np.dtype(loc_view.dtype) == self.dtype
                else loc_view.astype(self.dtype, queue=queue)
            )
            if loc_in is not loc_view:
                keep_alive.append(loc_in)
            info = st0.l2p_by_lev[lev]
            evt = self._run_parity_matvec(
                loc_in,
                info["D_pmat"],
                u_h,
                n_boxes=n_lv,
                src_idx_dev=loc_ids_dev,
                dst_idx_dev=tgt_pos_dev,
                accumulate=True,
                wait_for=collect_events([evt], loc_in),
            )
            if info["tail_oct_pmat"] is not None:
                loc_lv_h = loc_in.get(queue=queue)[loc_ids_dev.get(queue=queue)]
                loc_lv_dev = cla.to_device(queue, np.ascontiguousarray(loc_lv_h))
                keep_alive.append(loc_lv_dev)
                extra_tail_by_lev[lev] = (
                    loc_lv_dev,
                    info["tail_oct_pmat"],
                    tgt_pos_dev,
                    tgt_gidx_lv_dev,
                )

        decode_wait = collect_events([evt], *([pot_arr] if accumulate_pot else ()))
        assert isinstance(pot_arr, cla.Array)
        evt = self._decode_u_H_to_pot(
            u_h,
            pot_arr,
            accumulate=accumulate_pot,
            extra_tail_by_lev=extra_tail_by_lev or None,
            wait_for=decode_wait,
        )
        del u_h
        extra_tail_by_lev.clear()
        keep_alive.clear()
        pot_arr.add_event(evt)
        self._mem_pool.free_held()
        return pot, SumpyTimingFuture(
            queue, [], markers=(t0, cl.enqueue_marker(queue, wait_for=[evt]))
        )


class TaylorM2LFarFieldEngine(_FPNDWranglerBase):
    """Wave-11 Symbolic Cartesian Taylor 6-Cone Volume FMM Engine.

    Combines universal PDE-compressed Cartesian Taylor expansions (Laplace,
    Yukawa, Helmholtz, Biharmonic, Stokeslet, Elasticity, and arbitrary
    symbolic :mod:`sumpy` kernels) with:

    1. 8x-reduced :math:`B_3` Walsh--Hadamard octant butterfly ``M2M``/``L2L``,
    2. Exact degree-block Cartesian axis swaps (:math:`\\pm z \\leftrightarrow \\pm
       y, \\pm x`),
    3. Two pluggable :math:`O(p^2)` 6-cone M2L engines sharing one checked Loopty
       runtime: flagship register-resident ``m2l_mode="monomial_exp"`` (zero
       special functions, separable 5-scalar shifts, symbolic Biharmonic
       :math:`-\\partial_\\lambda` lifting) and universal ``m2l_mode="svd"``
       (cached 32-quadrant parity-blocked SVD for every symbolic kernel).
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
        *,
        quad_order: int,
        near_field_table: Any = None,
        config: TaylorM2LConfig | None = None,
        dtype: Any = np.float64,
        kernel: Any = None,
        kernel_extra_kwargs: dict | None = None,
        list1_extra_kwargs: dict | None = None,
    ) -> None:
        """Initialize the Wave-11 Cartesian Taylor 6-cone FMM engine on *queue*."""
        self.queue = _resolve_queue(queue, tree_or_plan, None)
        self.config = TaylorM2LConfig() if config is None else config
        self.backend: CPUBackend = self.config.effective_backend
        self._use_native_c: bool = self.backend == "loopty-c"
        self.quad_order = int(quad_order)
        self.potential_kind = 1
        self.source_extra_kwargs: dict[str, Any] = {}
        self._mem_pool = cl_tools.MemoryPool(cl_tools.ImmediateAllocator(self.queue))
        # Arrays and bound calls that stay from one native-C solve to the next.
        self._solver_calls = SolverCalls(enabled=self._use_native_c)
        self._nc_scratch: HostScratchPool = self._solver_calls.scratch

        # Build or reuse Wave-9c NativeFMMPlan first so spatial dim is known
        if isinstance(tree_or_plan, NativeFMMPlan):
            self.native_plan: NativeFMMPlan = tree_or_plan
        else:
            self.native_plan = build_native_fmm_plan(
                tree_or_plan,
                traversal_mode=cast(Any, self.config.traversal_mode),
                queue=self.queue,
                transform=self.config.transform,
            )
        self.traversal: NativeTraversalAdapter = self.native_plan.traversal
        self.tree: Any = self.traversal.tree
        self.geometry: NativeTreeGeometry = self.native_plan.geometry
        self.dim: int = int(self.geometry.dim)
        if self.dim not in (1, 2, 3):
            raise ValueError(
                f"TaylorM2LFarFieldEngine supports dim in (1, 2, 3), got "
                f"dim={self.dim}"
            )
        self.n_orth: int = 1 << self.dim
        if not getattr(self.tree, "sources_are_targets", False):
            raise ValueError(
                "TaylorM2LFarFieldEngine requires tree.sources_are_targets=True"
            )
        self.nlevels: int = int(self.traversal.nlevels)
        self.nboxes: int = int(self.geometry.n_boxes)
        self._level_start_box_nrs: np.ndarray = np.asarray(
            to_host(self.queue, self.tree.level_start_box_nrs), dtype=np.int64
        )
        self._root_extent: float = float(self.tree.root_extent)

        self.parsed_kernel: ParsedTaylorKernel = parse_taylor_kernel(
            kernel=kernel,
            kernel_type=self.config.kernel_type,
            kappa=self.config.kappa,
            helmholtz_k=self.config.helmholtz_k,
            kernel_extra_kwargs=kernel_extra_kwargs,
            dim=self.dim,
        )
        self.kernel = self.parsed_kernel.kernel
        self.kernel_extra_kwargs = dict(self.parsed_kernel.kernel_extra_kwargs)
        self.is_complex: bool = self.parsed_kernel.is_complex
        self.dtype = np.dtype(
            np.complex128
            if (self.is_complex and np.dtype(dtype).kind != "c")
            else dtype
        )
        self.real_dtype = np.dtype(
            np.float32
            if (self.dtype.itemsize <= 8 and self.is_complex)
            or (not self.is_complex and self.dtype.itemsize <= 4)
            else np.float64
        )
        self.tree_indep = _TaylorTreeIndepProxy([self.kernel])

        # Resolve symbolic plane-wave differential-operator lifting (Wave-12a)
        from volumential.fmm.taylor_m2l._lifting import resolve_lifting_spec

        self._lifting_spec = resolve_lifting_spec(self.parsed_kernel)

        # Optional custom constant-coefficient linear PDE specification
        self._custom_pde_terms_phys: (
            dict[tuple[int, ...], float | complex] | None
        ) = None
        self._custom_pde_terms_adj_phys: (
            dict[tuple[int, ...], float | complex] | None
        ) = None
        self._custom_pde_terms_key: (
            tuple[tuple[tuple[int, ...], complex], ...] | None
        ) = None
        if self.config.pde_terms is not None:
            self._custom_pde_terms_phys = normalize_pde_terms(
                self.config.pde_terms, dim=self.dim, box_extent=1.0
            )
        elif self.config.pde_expr is not None:
            self._custom_pde_terms_phys = parse_symbolic_pde(
                self.config.pde_expr,
                self.config.pde_diff_vars,
                box_extent=1.0,
                params=self.config.pde_params,
            )
            if self._custom_pde_terms_phys:
                pde_dim = len(next(iter(self._custom_pde_terms_phys)))
                if pde_dim != self.dim:
                    raise ValueError(
                        f"pde_expr dimension {pde_dim} does not match "
                        f"tree dim={self.dim}"
                    )
        if self._custom_pde_terms_phys is not None:
            if any(
                abs(complex(c).imag) > 0.0
                for c in self._custom_pde_terms_phys.values()
            ):
                raise NotImplementedError(
                    "Complex-coefficient custom pde_terms/pde_expr are supported "
                    "by build_legendre_pde_basis and build_legendre_m2l_matrices, "
                    "not yet by TaylorM2LFarFieldEngine real P2M/L2P kernels."
                )
            self._custom_pde_terms_key = _quantize_pde_terms(
                self._custom_pde_terms_phys, self.dim
            )
            if not is_self_adjoint_pde(self._custom_pde_terms_phys):
                self._custom_pde_terms_adj_phys = adjoint_pde_terms(
                    self._custom_pde_terms_phys
                )
        self._effective_pde_order: int = (
            pde_order_from_terms(self._custom_pde_terms_phys)
            if self._custom_pde_terms_phys is not None
            else self.parsed_kernel.pde_order
        )

        # Resolve M2L mode
        ref_lev = min(2, max(0, self.nlevels - 1))
        max_param_b = self.parsed_kernel.param_at_extent(
            self._root_extent * (0.5**ref_lev)
        )
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            HELMHOLTZ_MONOMIAL_EXP_MAX_KB,
            helmholtz_supports_monomial_exp,
        )

        mono_supported_kinds = {
            1: ("yukawa",),
            2: ("laplace", "yukawa"),
            3: ("laplace", "yukawa", "biharmonic"),
        }[self.dim]
        helmholtz_mono_ok = (
            self.parsed_kernel.kind == "helmholtz"
            and helmholtz_supports_monomial_exp(self.dim, max_param_b)
        )
        supports_monomial = self._custom_pde_terms_phys is None and (
            self.parsed_kernel.kind in mono_supported_kinds
            or self._lifting_spec is not None
            or helmholtz_mono_ok
        )
        if self.config.m2l_mode == "auto":
            self.m2l_mode: Literal["monomial_exp", "svd"] = (
                "monomial_exp" if supports_monomial else "svd"
            )
        else:
            if self.config.m2l_mode == "monomial_exp" and not supports_monomial:
                if (
                    self._custom_pde_terms_phys is None
                    and self.parsed_kernel.kind == "helmholtz"
                    and self.dim in (2, 3)
                ):
                    raise ValueError(
                        f"m2l_mode='monomial_exp' for {self.dim}D Helmholtz "
                        f"supports box wavenumber kb <= "
                        f"{HELMHOLTZ_MONOMIAL_EXP_MAX_KB:g}, got "
                        f"kb={max_param_b:.3g}; use m2l_mode='svd' or 'auto' "
                        f"for higher frequencies"
                    )
                raise ValueError(
                    f"m2l_mode='monomial_exp' in {self.dim}D supports "
                    f"{mono_supported_kinds}, symbolically lifted kernels, and "
                    f"2D/3D Helmholtz for kb <= {HELMHOLTZ_MONOMIAL_EXP_MAX_KB:g} "
                    f"(without custom pde_terms); "
                    f"use m2l_mode='svd' or 'auto' for {self.parsed_kernel.kind!r}"
                )
            self.m2l_mode = cast(
                Literal["monomial_exp", "svd"], self.config.m2l_mode
            )

        # Resolve precision tier (fp64 / fp32 / fp16_mixed)
        policy = (
            DEFAULT_PRECISION_POLICY
            if self.config.precision_policy is None
            else self.config.precision_policy
        )
        # 3D Biharmonic monomial_exp subtracts C_const ~ 150 from r ~ 2 (~2.5
        # digits of cancellation), so auto-precision tightens its tol by 1e-2.
        eff_prec_tol = (
            float(self.config.tol) * 1e-2
            if (
                self.m2l_mode == "monomial_exp"
                and self.dim == 3
                and (
                    self.parsed_kernel.kind == "biharmonic"
                    or (
                        self._lifting_spec is not None
                        and self._lifting_spec.base_kind == "biharmonic"
                    )
                )
                and self.config.precision == "auto"
            )
            else float(self.config.tol)
        )
        supports_fp16_e2e = (
            not self.is_complex
            and self.m2l_mode == "monomial_exp"
            and self._lifting_spec is None
            and not (self.dim == 3 and self.parsed_kernel.kind == "biharmonic")
        )
        self.precision_report: PrecisionReport = resolve_precision(
            self.config.precision,
            eps=eff_prec_tol,
            has_fp16=supports_fp16_e2e,
            dtype=self.real_dtype,
            is_complex=self.is_complex,
            policy=policy,
        )
        self._use_fp16_e2e: bool = supports_fp16_e2e and (
            self.precision_report.resolved in ("fp16", "mixed")
            or self.config.precision in ("fp16_mixed", "fp16", "mixed")
        )
        if self.precision_report.resolved == "fp64" and not self._use_fp16_e2e:
            self.precision_mode: str = "fp64"
            self.work_dtype: np.dtype[Any] = np.dtype(np.float64)
        elif self._use_fp16_e2e:
            self.precision_mode = "fp16_mixed"
            self.work_dtype = np.dtype(np.float32)
        else:
            self.precision_mode = "fp32"
            self.work_dtype = np.dtype(np.float32)

        # Expansion order p (uniform or per-level adaptive) and basis kind
        if self.config.order is None:
            base_order = select_taylor_m2l_order(
                self.config.tol,
                kind=self.parsed_kernel.kind,
                param_b=max_param_b,
                dim=self.dim,
            )
            if self._lifting_spec is not None and self._lifting_spec.deriv_order > 0:
                if self.dim == 3:
                    d_ord = self._lifting_spec.deriv_order
                    if d_ord == 1:
                        bump = 2
                    elif self._lifting_spec.base_kind == "laplace":
                        bump = 6
                    else:
                        bump = 4
                else:
                    bump = min(3, self._lifting_spec.deriv_order)
                base_order = min(24, base_order + bump)
        else:
            base_order = int(self.config.order)
        obl = self.config.order_by_level
        if obl == "auto":
            self._order_by_level: tuple[int, ...] = select_adaptive_orders_by_level(
                self.nlevels,
                self._root_extent,
                tol=self.config.tol,
                kind=self.parsed_kernel.kind,
                param=self.parsed_kernel.param,
                dim=self.dim,
            )
        elif isinstance(obl, dict):
            self._order_by_level = tuple(
                int(obl.get(lv, base_order)) for lv in range(self.nlevels)
            )
        elif obl is not None:
            seq = tuple(int(x) for x in obl)
            if len(seq) != self.nlevels:
                raise ValueError(
                    f"order_by_level sequence length {len(seq)} does not match "
                    f"nlevels={self.nlevels}"
                )
            self._order_by_level = seq
        else:
            self._order_by_level = tuple(base_order for _ in range(self.nlevels))

        self._has_varying_orders: bool = len(set(self._order_by_level)) > 1
        self.order: int = self._order_by_level[ref_lev]
        max_active_order = max(
            self._order_by_level[lv]
            for lv in range(min(2, self.nlevels - 1), self.nlevels)
        )
        if self._has_varying_orders and self.config.basis == "monomial":
            raise ValueError(
                "order_by_level with varying orders across levels requires "
                "basis='legendre' or basis='auto'"
            )
        if (
            self._custom_pde_terms_phys is not None
            and self.config.basis == "monomial"
        ):
            raise ValueError(
                "custom pde_terms/pde_expr requires basis='legendre' or basis='auto'"
            )
        # Build PDE symmetry descriptor for Wave-14d auto/recurrence dispatch
        pde_for_sym: Any = None
        pde_sym_kwargs: dict[str, Any] = {}
        if self.dim in (2, 3) and self._lifting_spec is None:
            if self._custom_pde_terms_phys is not None:
                pde_for_sym = self._custom_pde_terms_phys
            elif self.parsed_kernel.kind == "laplace":
                pde_for_sym = "laplace"
            elif self.parsed_kernel.kind == "yukawa":
                pde_for_sym = "yukawa"
                pde_sym_kwargs = {"kappa": float(self.parsed_kernel.param)}
            elif self.parsed_kernel.kind == "helmholtz":
                pde_for_sym = "helmholtz"
                pde_sym_kwargs = {"k": float(self.parsed_kernel.param)}
            elif self.parsed_kernel.kind == "biharmonic":
                pde_for_sym = "biharmonic"
            elif self.parsed_kernel.kind == "modified_biharmonic":
                pde_for_sym = "screened_biharmonic"
                pde_sym_kwargs = {"kappa": float(self.parsed_kernel.param)}

        self.pde_symmetry: PDESymmetryResult | None = (
            detect_pde_symmetry(pde_for_sym, dim=self.dim, **pde_sym_kwargs)
            if pde_for_sym is not None
            else None
        )
        self.basis_kind: Literal["monomial", "legendre", "recurrence"] = cast(
            Literal["monomial", "legendre", "recurrence"],
            resolve_basis_kind(
                self.config.basis,
                max_order=max_active_order,
                max_param_b=max_param_b,
                tol=self.config.tol,
                has_adaptive_orders=self._has_varying_orders,
                has_custom_pde=self._custom_pde_terms_phys is not None,
                pde=pde_for_sym,
                dim=self.dim,
                pde_kwargs=pde_sym_kwargs,
            ),
        )
        if self.basis_kind == "recurrence" and (
            self.dim not in (2, 3)
            or self.pde_symmetry is None
            or not self.pde_symmetry.has_recurrence
        ):
            reason = (
                self.pde_symmetry.reason
                if self.pde_symmetry is not None
                else (
                    f"unsupported dim={self.dim} or "
                    f"kernel={self.parsed_kernel.kind!r}"
                )
            )
            raise ValueError(
                f"basis='recurrence' requires a symmetric 2D/3D PDE: {reason}"
            )
        # Legendre/Recurrence Spherical-Bessel exponential M2L supports
        # Laplace/Yukawa/Biharmonic.  For Helmholtz Weyl or symbolically lifted
        # monomial_exp, honor explicit m2l_mode='monomial_exp' when basis='auto'
        # (keeping basis='monomial'), and route explicit basis='legendre'/
        # 'recurrence' to SVD.
        if (
            self.basis_kind in ("legendre", "recurrence")
            and self.m2l_mode == "monomial_exp"
            and (
                self.parsed_kernel.kind not in mono_supported_kinds
                or self._lifting_spec is not None
            )
        ):
            if (
                self.config.basis == "auto"
                and (
                    self.config.m2l_mode == "monomial_exp"
                    or (
                        self.config.m2l_mode == "auto"
                        and self.parsed_kernel.kind == "helmholtz"
                        and max_active_order < AUTO_LEGENDRE_ORDER_THRESHOLD
                        and max_param_b < AUTO_LEGENDRE_KB_THRESHOLD
                        and float(self.config.tol) >= 1e-10
                    )
                )
                and not self._has_varying_orders
                and self._custom_pde_terms_phys is None
            ):
                self.basis_kind = "monomial"
            else:
                self.m2l_mode = "svd"
        is_opencl_gpu = not self._use_native_c and bool(
            self.queue.device.type & cl.device_type.GPU
        )
        gpu_local_mem = (
            int(getattr(self.queue.device, "local_mem_size", 0))
            if is_opencl_gpu
            else None
        )
        max_rsr_param_child = max(
            (
                abs(
                    self.parsed_kernel.param_at_extent(
                        self._root_extent * (0.5**child_lv)
                    )
                )
                for child_lv in range(3, self.nlevels)
            ),
            default=0.0,
        )
        self.m2m_mode: Literal["dense_wh", "rotate_shift_rotate"] = cast(
            Literal["dense_wh", "rotate_shift_rotate"],
            resolve_m2m_mode(
                self.config.m2m_mode,
                basis_kind=self.basis_kind,
                dim=self.dim,
                kernel_kind=self.parsed_kernel.kind,
                max_order=max_active_order,
                has_custom_pde=self._custom_pde_terms_phys is not None,
                device_kind="gpu" if is_opencl_gpu else "cpu",
                local_mem_size=gpu_local_mem,
                work_dtype=self.work_dtype,
                param_child=max_rsr_param_child,
            ),
        )
        self._use_so3_basis: bool = self.m2m_mode == "rotate_shift_rotate" or (
            self.basis_kind == "recurrence"
            and self.dim == 3
            and self._custom_pde_terms_phys is None
            and self.parsed_kernel.kind in RSR_SUPPORTED_KINDS
        )

        def _exact_mode_count(ord_p: int) -> int:
            po = self._effective_pde_order
            if po <= 0 or ord_p < po:
                return math.comb(ord_p + self.dim, self.dim)
            return math.comb(ord_p + self.dim, self.dim) - math.comb(
                ord_p - po + self.dim, self.dim
            )

        self._ref_basis: (
            TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec
        ) = self.basis_for_level(ref_lev)
        expected_ref_modes = _exact_mode_count(self._order_by_level[ref_lev])
        if (
            self.basis_kind == "recurrence"
            and self._ref_basis.n_modes != expected_ref_modes
        ):
            if self.config.basis == "auto":
                self.basis_kind = "legendre"
                self._use_so3_basis = False
                self._ref_basis = self.basis_for_level(ref_lev)
            else:
                raise ValueError(
                    f"Recurrence basis produced {self._ref_basis.n_modes} modes at "
                    f"order={self._order_by_level[ref_lev]}, disagreeing with the "
                    f"PDE-conforming mode count {expected_ref_modes}; "
                    "use basis='legendre' or basis='auto'."
                )

        self._n_modes_by_level: tuple[int, ...] = tuple(
            _exact_mode_count(self._order_by_level[lv]) for lv in range(self.nlevels)
        )
        self.n_modes: int = self._ref_basis.n_modes

        # Shared static device tables for B_d orthant Walsh-Hadamard M2M/L2L
        wh_h = np.ascontiguousarray(walsh_hadamard(self.dim), dtype=self.work_dtype)
        self._wh_signs_host: np.ndarray = wh_h
        self._wh_signs_dev = cla.to_device(self.queue, wh_h)
        par_xor = np.ascontiguousarray(
            np.bitwise_xor(
                self._ref_basis.parities[:, None], self._ref_basis.parities[None, :]
            ),
            dtype=np.int32,
        )
        self._par_xor_host: np.ndarray = par_xor
        self._par_xor_dev = cla.to_device(self.queue, par_xor)
        self._user_source_ids_host: np.ndarray | None = None
        self._sorted_target_ids_host: np.ndarray | None = None

        # Caches
        self._mono_ops_cache: dict[tuple[Any, ...], MonomialLevelDeviceOps] = {}
        self._bessel_ops_cache: dict[tuple[Any, ...], BesselLevelDeviceOps] = {}
        self._svd_ops_cache: dict[tuple[Any, ...], SVDLevelDeviceOps] = {}
        self._all_list2_pairs: tuple[np.ndarray, np.ndarray] | None = None
        self._m2l_plans: dict[int, LevelM2LPlan] = {}
        self._hier_plans: dict[int, LevelHierarchyPlan] = {}
        self._leaf_gidx_cache: dict[int, tuple[cla.Array, cla.Array, cla.Array]] = {}
        self._leaf_gidx_host_cache: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._p2m_mat_cache: dict[int, cla.Array] = {}
        self._p2m_mat_host_cache: dict[int, np.ndarray] = {}
        self._l2p_mat_cache: dict[int, cla.Array] = {}
        self._l2p_mat_host_cache: dict[int, np.ndarray] = {}
        self._leaf_mat_t_cache: dict[
            tuple[str, int], tuple[np.ndarray, np.ndarray]
        ] = {}
        self._list3_plan_cache: dict[int, List34LevelPlan] = {}
        self._list4_plan_cache: dict[
            tuple[int, int, int], List4DevicePlan | None
        ] = {}
        self._unequal_lists = UnequalLists(
            self, self.config.unequal_lists, backend=self.backend
        )
        self._nc_l3_inputs_cache: tuple[list[np.ndarray], list[Any]] | None = None
        self._nc_l3_inputs_built: bool = False
        self._nc_l4_inputs_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._nc_l4_inputs_built: bool = False
        self._pde_accumulate_pot: Any = None
        self._driver_skip_empty_stage_alloc = False
        self._last_stage_zero = False

        # Pre-warm reference M2L operators at ref_lev for telemetry & fast first call
        ref_b = self._root_extent * (0.5**ref_lev)
        self._ref_mono_ops: MonomialLevelDeviceOps | None = None
        self._ref_bessel_ops: BesselLevelDeviceOps | None = None
        self._ref_svd_ops: SVDLevelDeviceOps | None = None
        if self.m2l_mode == "monomial_exp":
            if self.basis_kind in ("legendre", "recurrence"):
                self._ref_bessel_ops = upload_bessel_level_ops(
                    self.queue,
                    self.order,
                    self.parsed_kernel.kind,
                    ref_b,
                    self.parsed_kernel.param,
                    self.config.tol,
                    self.work_dtype,
                    self._bessel_ops_cache,
                    dim=self.dim,
                    use_so3=self._use_so3_basis,
                    use_recurrence=(
                        self.basis_kind == "recurrence" and not self._use_so3_basis
                    ),
                )
            else:
                mono_kind = (
                    self._lifting_spec.base_kind
                    if self._lifting_spec is not None
                    else self.parsed_kernel.kind
                )
                mono_kap = (
                    self._lifting_spec.kappa
                    if self._lifting_spec is not None
                    else self.parsed_kernel.param
                )
                mono_tol = (
                    float(self.config.tol) * self._lifting_spec.effective_tol_factor
                    if self._lifting_spec is not None
                    else float(self.config.tol)
                )
                self._ref_mono_ops = upload_monomial_level_ops(
                    self.queue,
                    self.order,
                    mono_kind,
                    ref_b,
                    mono_kap,
                    mono_tol,
                    self.work_dtype,
                    self._mono_ops_cache,
                    dim=self.dim,
                    lifting_spec=self._lifting_spec,
                )
        else:
            self._ref_svd_ops = upload_svd_level_ops(
                self.queue,
                self.order,
                self.parsed_kernel,
                ref_b,
                self.config.tol,
                self.work_dtype,
                self._svd_ops_cache,
                basis_kind=self.basis_kind,
                pde_terms_phys=self._custom_pde_terms_key,
                use_so3=self._use_so3_basis,
            )

        # Optional List 1 near-field table & Wave-9d PDE-conforming leaf engine
        self._has_near_field = near_field_table is not None
        self._pde_conforming_engine: TaylorM2LPDEConformingEngine | None = None
        self._pde_conforming_arg: Any = self.config.pde_conforming
        self._pde_conforming_auto: bool = self.config.pde_conforming == "auto"
        self._pde_defer_list1_decode = False
        self._pde_driver_pass_active = False
        self._pde_canonical_src_weights = False

        if self._has_near_field:
            self._init_nearfield_and_list4(
                near_field_table=near_field_table,
                tree=self.tree,
                traversal=self.traversal,
                queue=self.queue,
                source_extra_kwargs=None,
                kernel_extra_kwargs=self.kernel_extra_kwargs,
                list1_extra_kwargs=list1_extra_kwargs,
                list4_upsampling=self.config.list4_upsampling,
                assemble_mixed_screened=False,
            )
            pde_arg = self.config.pde_conforming
            if pde_arg == "auto" or pde_arg is True:
                pde_cfg: Any = PDEConformingConfig(
                    precision=self.precision_mode,
                    precision_tol=self.config.tol,
                    precision_policy=self.config.precision_policy,
                    transform=self.config.transform,
                    traversal_mode=cast(Any, self.config.traversal_mode),
                    orbit_resident_tables="auto",
                    backend=self.backend,
                )
            elif isinstance(pde_arg, dict):
                merged = dict(pde_arg)
                merged.setdefault("precision", self.precision_mode)
                merged.setdefault("precision_tol", self.config.tol)
                merged.setdefault("transform", self.config.transform)
                merged.setdefault("traversal_mode", self.config.traversal_mode)
                merged.setdefault("backend", self.backend)
                pde_cfg = PDEConformingConfig(**merged)
            elif isinstance(pde_arg, PDEConformingConfig):
                pde_cfg = (
                    dataclass_replace(pde_arg, backend="loopty-c")
                    if (
                        self._use_native_c
                        and pde_arg.effective_backend != "loopty-c"
                    )
                    else pde_arg
                )
            else:
                pde_cfg = pde_arg

            self._init_pde_conforming(
                pde_cfg, TaylorM2LPDEConformingEngine, backend_label="TaylorM2L"
            )
        else:
            self._init_list4_upsampling(self.config.list4_upsampling, self.dim)
            self._init_nearfield_caches(list1_extra_kwargs)

    def order_for_level(self, level: int) -> int:
        """Return the expansion order :math:`p(L)` assigned to tree *level*."""
        return int(self._order_by_level[int(level)])

    def n_modes_for_level(self, level: int) -> int:
        """Return the compressed PDE-conforming mode count at tree *level*."""
        return int(self._n_modes_by_level[int(level)])

    def basis_for_level(
        self, level: int
    ) -> TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec:
        """Return canonical monomial, orthonormal Legendre, :math:`SO(3)`, or
        Wave-14d recurrence target basis for *level*."""
        lv = int(level)
        b_l = self._root_extent * (0.5**lv)
        ord_lv = self._order_by_level[lv]
        if self._use_so3_basis:
            return build_so3_basis(
                ord_lv,
                kind=self.parsed_kernel.kind,
                param_b=self.parsed_kernel.param_at_extent(b_l),
            )
        if self.basis_kind == "recurrence":
            if self._custom_pde_terms_phys is not None:
                return build_recurrence_basis(
                    ord_lv,
                    pde_terms=self._custom_pde_terms_phys,
                    box_extent=b_l,
                    dim=self.dim,
                )
            return build_recurrence_basis(
                ord_lv,
                pde_kind=self.parsed_kernel.kind,
                param_b=self.parsed_kernel.param_at_extent(b_l),
                box_extent=b_l,
                dim=self.dim,
            )
        if self.basis_kind == "legendre":
            if self._custom_pde_terms_phys is not None:
                return build_legendre_basis(
                    ord_lv,
                    pde_terms=self._custom_pde_terms_phys,
                    box_extent=b_l,
                    dim=self.dim,
                )
            return build_legendre_basis(
                ord_lv,
                pde_order=self.parsed_kernel.pde_order,
                sigma_b=self.parsed_kernel.sigma_at_extent(b_l),
                dim=self.dim,
            )
        return build_taylor_basis(
            ord_lv,
            pde_order=self.parsed_kernel.pde_order,
            sigma_b=self.parsed_kernel.sigma_at_extent(b_l),
            dim=self.dim,
        )

    def source_basis_for_level(
        self, level: int
    ) -> TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec:
        """Return multipole/source basis for *level* (formal adjoint
        :math:`\\ker(\\mathcal{L}^*)` for non-self-adjoint PDEs, otherwise
        identical to :meth:`basis_for_level`)."""
        if self._custom_pde_terms_adj_phys is not None:
            lv = int(level)
            b_l = self._root_extent * (0.5**lv)
            ord_lv = self._order_by_level[lv]
            if self.basis_kind == "recurrence":
                return build_recurrence_basis(
                    ord_lv,
                    pde_terms=self._custom_pde_terms_adj_phys,
                    box_extent=b_l,
                    dim=self.dim,
                )
            return build_legendre_basis(
                ord_lv,
                pde_terms=self._custom_pde_terms_adj_phys,
                box_extent=b_l,
                dim=self.dim,
            )
        return self.basis_for_level(level)

    def memory_metrics(self) -> dict[str, Any]:
        """Return exact table-bytes-per-box and FLOP-to-byte telemetry."""
        avg_c = {1: 3.0, 2: 27.0, 3: 189.0}[self.dim]
        if self.m2l_mode == "monomial_exp" and self._ref_bessel_ops is not None:
            bops = self._ref_bessel_ops.ops
            dt_b = int(self.work_dtype.itemsize)
            mc_axes = bops.rule.mode_counts_by_axis
            avg_se = bops.rule.avg_mode_count
            sep_shift_bytes = int(sum(mc_axes) * 18 * dt_b)
            total_table_bytes = (
                round(bops.table_bytes_f64 * (float(dt_b) / 8.0)) + sep_shift_bytes
            )
            e2e_stream_bytes = float(avg_c * avg_se * 2 * dt_b + sep_shift_bytes)
            e2e_flops = float(avg_c * avg_se * 12.0)
            return {
                "m2l_mode": "bessel_exp",
                "m2m_mode": self.m2m_mode,
                "basis": self.basis_kind,
                "use_lz_decoupling": bool(bops.use_lz_decoupling),
                "dim": int(bops.dim),
                "order": int(self.order),
                "order_by_level": list(self._order_by_level),
                "n_modes": int(self.n_modes),
                "mode_counts_by_axis": mc_axes,
                "avg_mode_count": round(avg_se, 2),
                "table_bytes_total": total_table_bytes,
                "separable_shift_table_bytes": sep_shift_bytes,
                "e2e_flops_per_box": round(e2e_flops, 1),
                "e2e_stream_bytes_per_box": round(e2e_stream_bytes, 1),
                "e2e_flop_per_byte": round(
                    e2e_flops / max(e2e_stream_bytes, 1.0), 3
                ),
            }
        lift_bytes = (
            self._ref_mono_ops.lifting_ops.table_bytes_f64
            if (
                self._ref_mono_ops is not None
                and self._ref_mono_ops.lifting_ops is not None
            )
            else 0
        )
        res = compute_m2l_memory_metrics(
            m2l_mode=self.m2l_mode,
            order=self.order,
            n_modes=self.n_modes,
            avg_cousins=avg_c,
            dtype_bytes=int(self.work_dtype.itemsize),
            monomial_ops=(
                self._ref_mono_ops.ops if self._ref_mono_ops is not None else None
            ),
            svd_ops=(
                self._ref_svd_ops.ops if self._ref_svd_ops is not None else None
            ),
            is_complex=self.is_complex,
            lifting_extra_bytes=lift_bytes,
        )
        res["basis"] = self.basis_kind
        res["m2m_mode"] = self.m2m_mode
        res["order_by_level"] = list(self._order_by_level)
        return res

    # --- WranglerProtocol allocation & reordering ---

    def multipole_expansion_zeros(self) -> _LevelExpansionList:
        """Allocate per-level zeroed PDE-compressed multipole arrays."""
        out = _LevelExpansionList()
        if self._use_native_c:
            for lev in range(self.nlevels):
                n_lev = int(
                    self._level_start_box_nrs[lev + 1]
                    - self._level_start_box_nrs[lev]
                )
                nm_lv = self.n_modes_for_level(lev)
                if self.is_complex:
                    out.append(
                        _SplitComplexLevel(
                            cast(
                                Any,
                                np.zeros((n_lev, nm_lv), dtype=self.work_dtype),
                            ),
                            cast(
                                Any,
                                np.zeros((n_lev, nm_lv), dtype=self.work_dtype),
                            ),
                        )
                    )
                else:
                    out.append(np.zeros((n_lev, nm_lv), dtype=self.work_dtype))
            return out
        for lev in range(self.nlevels):
            n_lev = int(
                self._level_start_box_nrs[lev + 1] - self._level_start_box_nrs[lev]
            )
            nm_lv = self.n_modes_for_level(lev)
            if self.is_complex:
                out.append(
                    _SplitComplexLevel(
                        cla.zeros(
                            self.queue,
                            (n_lev, nm_lv),
                            dtype=self.work_dtype,
                            allocator=self._mem_pool,
                        ),
                        cla.zeros(
                            self.queue,
                            (n_lev, nm_lv),
                            dtype=self.work_dtype,
                            allocator=self._mem_pool,
                        ),
                    )
                )
            else:
                out.append(
                    cla.zeros(
                        self.queue,
                        (n_lev, nm_lv),
                        dtype=self.work_dtype,
                        allocator=self._mem_pool,
                    )
                )
        return out

    def local_expansion_zeros(self) -> _LevelExpansionList:
        """Allocate per-level zeroed Cartesian Taylor local arrays."""
        return self.multipole_expansion_zeros()

    def _stage_level_zeros(self, name: str) -> _LevelExpansionList:
        """Return zeroed level arrays for a native-C stage.

        In :meth:`solve` they are the kept ones of this *name*.
        """

        def level_zeros(part: str, lev: int) -> Any:
            starts = self._level_start_box_nrs
            shape = (int(starts[lev + 1] - starts[lev]), self.n_modes_for_level(lev))
            return self._solver_calls.zeros(
                f"{name} {part} {lev}", shape, self.work_dtype
            )

        levels = range(self.nlevels)
        if self.is_complex:
            return _LevelExpansionList(
                _SplitComplexLevel(level_zeros("re", lev), level_zeros("im", lev))
                for lev in levels
            )
        return _LevelExpansionList(level_zeros("re", lev) for lev in levels)

    def _run_native_c_stage(
        self, name: str, level: int, driver: Any, *args: Any, **kwargs: Any
    ) -> None:
        """Run a native-C stage driver, with bound calls on the kept arrays."""
        self._solver_calls.run((name, level), driver, *args, **kwargs)

    def _pot_zeros(self, name: str) -> np.ndarray:
        """Return a zeroed potential for a native-C stage, kept in a solve."""
        n = int(self.tree.ntargets)
        return self._solver_calls.zeros(f"pot {name}", (n,), self.work_dtype)

    def output_zeros(self) -> Any:
        """Allocate zeroed potential output array in tree target order."""
        if self._use_native_c:
            return obj_array_1d(
                [np.zeros((int(self.tree.ntargets),), dtype=self.dtype)]
            )
        return obj_array_1d(
            [
                cla.zeros(
                    self.queue,
                    (int(self.tree.ntargets),),
                    dtype=self.dtype,
                    allocator=self._mem_pool,
                )
            ]
        )

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Reorder *source_array* from user order to tree source order."""
        if self._use_native_c:
            if self._user_source_ids_host is None:
                self._user_source_ids_host = np.ascontiguousarray(
                    to_host(self.queue, self.tree.user_source_ids)
                )
            arr_h = np.ascontiguousarray(
                to_host(self.queue, source_array), dtype=self.dtype
            )
            return np.ascontiguousarray(arr_h[self._user_source_ids_host])
        dev = (
            source_array.with_queue(self.queue)
            if isinstance(source_array, cla.Array)
            else cla.to_device(
                self.queue, np.ascontiguousarray(source_array, dtype=self.dtype)
            )
        )
        return dev[self.tree.user_source_ids]

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Reorder *potentials* from tree target order to user target order."""
        if self._use_native_c:
            if self._sorted_target_ids_host is None:
                self._sorted_target_ids_host = np.ascontiguousarray(
                    to_host(self.queue, self.tree.sorted_target_ids)
                )
            if isinstance(potentials, np.ndarray) and potentials.dtype == object:
                return obj_array_1d(
                    [
                        np.ascontiguousarray(
                            to_host(self.queue, p)[self._sorted_target_ids_host]
                        )
                        for p in potentials
                    ]
                )
            return np.ascontiguousarray(
                to_host(self.queue, potentials)[self._sorted_target_ids_host]
            )
        sids = self.tree.sorted_target_ids.with_queue(self.queue)
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            return obj_array_1d([p.with_queue(self.queue)[sids] for p in potentials])
        assert isinstance(potentials, cla.Array)
        return potentials.with_queue(self.queue)[sids]

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Cast reordered potentials to ``self.dtype``."""
        if self._use_native_c:
            if isinstance(potentials, np.ndarray) and potentials.dtype == object:
                res_h = [
                    np.ascontiguousarray(to_host(self.queue, p), dtype=self.dtype)
                    for p in potentials
                ]
                return obj_array_1d(res_h) if len(res_h) > 1 else res_h[0]
            return np.ascontiguousarray(
                to_host(self.queue, potentials), dtype=self.dtype
            )
        if isinstance(potentials, np.ndarray) and potentials.dtype == object:
            res = []
            for p in potentials:
                p_dev = p.with_queue(self.queue)
                if np.dtype(p_dev.dtype) != self.dtype:
                    p_dev = p_dev.astype(self.dtype, queue=self.queue)
                res.append(p_dev)
            return obj_array_1d(res) if len(res) > 1 else res[0]
        assert isinstance(potentials, cla.Array)
        p_dev = potentials.with_queue(self.queue)
        if np.dtype(p_dev.dtype) != self.dtype:
            p_dev = p_dev.astype(self.dtype, queue=self.queue)
        return p_dev

    def prepare_driver_inputs(
        self,
        traversal: Any,
        src_weights: FMMArray,
        src_func: FMMArray,
        queue: Any,
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Ensure source arrays reside on ``self.queue`` (or host for Native-C)."""
        q = self.queue
        if self._use_native_c:
            sw_h = obj_array_1d(
                [
                    np.ascontiguousarray(to_host(q, s), dtype=self.dtype)
                    for s in src_weights
                ]
            )
            sf_h = obj_array_1d(
                [
                    np.ascontiguousarray(to_host(q, s), dtype=self.dtype)
                    for s in src_func
                ]
            )
            return traversal, sw_h, sf_h, q
        sw_dev = obj_array_1d(
            [
                s.with_queue(q)
                if isinstance(s, cla.Array)
                else cla.to_device(q, np.ascontiguousarray(s, dtype=self.dtype))
                for s in src_weights
            ]
        )
        sf_dev = obj_array_1d(
            [
                s.with_queue(q)
                if isinstance(s, cla.Array)
                else cla.to_device(q, np.ascontiguousarray(s, dtype=self.dtype))
                for s in src_func
            ]
        )
        return traversal, sw_dev, sf_dev, q

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool = False
    ) -> None:
        """Validate scalar source-field count."""
        if not list1_only and int(n_fields) != 1:
            raise ValueError(
                f"TaylorM2LFarFieldEngine supports a single scalar source "
                f"field, got {n_fields}"
            )

    # --- Leaf geometry, hierarchy, and M2L plan builders ---

    def _get_leaf_box_gather_and_mats(
        self, lev: int, lev_boxes_host: np.ndarray
    ) -> tuple[cla.Array, cla.Array, cla.Array, cla.Array]:
        """Build cached ``(box_gidx, dst_local_ids, p2m_mat, l2p_mat)`` for *lev*."""
        d = self.dim
        q = self.quad_order
        n_q = q**d
        if lev not in self._leaf_gidx_cache:
            box_starts = np.asarray(
                to_host(self.queue, self.tree.box_source_starts), dtype=np.int64
            )
            box_centers = np.asarray(
                to_host(self.queue, self.tree.box_centers), dtype=np.float64
            )
            sources = np.asarray(
                [to_host(self.queue, c) for c in self.tree.sources], dtype=np.float64
            )
            b_l = self._root_extent * (0.5**lev)
            xi_1d, _ = leggauss(q)
            xi_u = 0.5 * xi_1d
            strides = np.array(
                [q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64
            )

            n_lv = int(lev_boxes_host.size)
            gidx = np.empty((n_lv, n_q), dtype=np.int32)
            for idx_b, bid in enumerate(lev_boxes_host.tolist()):
                s0 = int(box_starts[bid])
                pts_rel = (
                    sources[:, s0 : s0 + n_q] - box_centers[:, bid : bid + 1]
                ) / b_l
                c_pos = sum(
                    np.argmin(np.abs(pts_rel[ax, :, None] - xi_u[None, :]), axis=1)
                    * strides[ax]
                    for ax in range(d)
                )
                inv_p = np.empty(n_q, dtype=np.int32)
                inv_p[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int32)
                gidx[idx_b] = inv_p

            lev_start = int(self._level_start_box_nrs[lev])
            dst_ids = (lev_boxes_host - lev_start).astype(np.int32)
            gidx_c = np.ascontiguousarray(gidx)
            dst_c = np.ascontiguousarray(dst_ids)
            boxes_c = np.ascontiguousarray(lev_boxes_host, dtype=np.int32)
            self._leaf_gidx_host_cache[lev] = (gidx_c, dst_c, boxes_c)
            self._leaf_gidx_cache[lev] = (
                cla.to_device(self.queue, gidx_c),
                cla.to_device(self.queue, dst_c),
                cla.to_device(self.queue, boxes_c),
            )

        if lev not in self._p2m_mat_cache:
            xi_1d, _ = leggauss(q)
            xi_u = 0.5 * xi_1d
            grid = np.stack(
                [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")],
                axis=0,
            )
            bas_tgt = self.basis_for_level(lev)
            bas_src = self.source_basis_for_level(lev)
            b_tgt = eval_taylor_basis(
                bas_tgt, *(grid[ax] for ax in range(d))
            )  # (n_q, n_modes)
            b_src = (
                b_tgt
                if bas_src is bas_tgt
                else eval_taylor_basis(bas_src, *(grid[ax] for ax in range(d)))
            )
            p2m_h = np.ascontiguousarray(b_src, dtype=self.work_dtype)
            l2p_h = np.ascontiguousarray(b_tgt.T, dtype=self.work_dtype)
            self._p2m_mat_host_cache[lev] = p2m_h
            self._l2p_mat_host_cache[lev] = l2p_h
            self._p2m_mat_cache[lev] = cla.to_device(self.queue, p2m_h)
            self._l2p_mat_cache[lev] = cla.to_device(self.queue, l2p_h)

        gidx_dev, dst_dev, _ = self._leaf_gidx_cache[lev]
        return gidx_dev, dst_dev, self._p2m_mat_cache[lev], self._l2p_mat_cache[lev]

    def _leaf_mat_transposed(
        self, name: str, lev: int, mat: np.ndarray
    ) -> np.ndarray:
        """Return the transpose of a leaf matrix of level *lev*, made once."""
        held, mat_t = self._leaf_mat_t_cache.get((name, lev), (None, None))
        if held is not mat or mat_t is None:
            mat_t = np.ascontiguousarray(mat.T)
            self._leaf_mat_t_cache[name, lev] = mat, mat_t
        return mat_t

    def _get_leaf_box_gather_and_mats_host(
        self, lev: int, lev_boxes_host: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cached host ``(box_gidx, dst_ids, p2m_mat, l2p_mat)`` for *lev*."""
        if (
            lev not in self._leaf_gidx_host_cache
            or lev not in self._p2m_mat_host_cache
        ):
            self._get_leaf_box_gather_and_mats(lev, lev_boxes_host)
        gidx_h, dst_h, _ = self._leaf_gidx_host_cache[lev]
        return (
            gidx_h,
            dst_h,
            self._p2m_mat_host_cache[lev],
            self._l2p_mat_host_cache[lev],
        )

    def _get_hierarchy_plan(self, parent_level: int) -> LevelHierarchyPlan | None:
        """Build or retrieve cached :math:`2^d` orthant-butterfly M2M/L2L plan."""
        if parent_level in self._hier_plans:
            return self._hier_plans[parent_level]

        child_level = parent_level + 1
        if child_level >= self.nlevels:
            return None
        p_start = int(self._level_start_box_nrs[parent_level])
        p_stop = int(self._level_start_box_nrs[parent_level + 1])
        c_start = int(self._level_start_box_nrs[child_level])
        c_stop = int(self._level_start_box_nrs[child_level + 1])
        if p_stop <= p_start or c_stop <= c_start:
            return None

        self.geometry.ensure_hierarchy()
        assert self.geometry.parent_box_ids is not None
        d = self.dim
        n_orth = self.n_orth
        child_boxes = np.arange(c_start, c_stop, dtype=np.int32)
        child_parents = self.geometry.parent_box_ids[child_boxes]
        child_coords = self.geometry.box_coords[child_boxes]
        child_octs = np.zeros(int(child_boxes.size), dtype=np.int32)
        for ax in range(d):
            child_octs |= (1 - (child_coords[:, ax] & 1)) << ax

        uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
        n_par = int(uniq_parents.size)
        if n_par == 0:
            return None

        c_ids = np.zeros((n_par, n_orth), dtype=np.int32)
        c_val = np.zeros((n_par, n_orth), dtype=self.work_dtype)
        c_local = (child_boxes - c_start).astype(np.int32)
        c_ids[inv_p, child_octs] = c_local
        c_val[inv_p, child_octs] = self.work_dtype.type(1.0)
        p_local = (uniq_parents - p_start).astype(np.int32)

        b_child = self._root_extent * (0.5**child_level)
        p_par = self.order_for_level(parent_level)
        p_ch = self.order_for_level(child_level)
        bas_par = self.basis_for_level(parent_level)
        bas_ch = self.basis_for_level(child_level)
        src_bas_par = self.source_basis_for_level(parent_level)
        src_bas_ch = self.source_basis_for_level(child_level)
        n_ch_m = bas_ch.n_modes
        use_general_m2m = (
            isinstance(bas_par, (LegendreBasisSpec, RecurrenceBasisSpec))
            and isinstance(bas_ch, (LegendreBasisSpec, RecurrenceBasisSpec))
            and (
                not bas_par.has_full_orthant_parity
                or not bas_ch.has_full_orthant_parity
                or self._custom_pde_terms_adj_phys is not None
            )
        )
        t_m2m_by_oct_h: np.ndarray | None = None
        t_l2l_by_oct_h: np.ndarray | None = None
        oct_p_locs: tuple[np.ndarray, ...] | None = None
        oct_c_locs: tuple[np.ndarray, ...] | None = None
        if self.m2m_mode == "rotate_shift_rotate":
            rsr_ops = build_rsr_m2m_operators(
                p_par,
                order_child=p_ch,
                kind=self.parsed_kernel.kind,
                param_child=self.parsed_kernel.param_at_extent(b_child),
            )
            dummy_f = cla.to_device(
                self.queue, np.zeros((1, 1), dtype=self.work_dtype)
            )
            dummy_l = cla.to_device(
                self.queue, np.zeros((n_orth, 1, 1), dtype=self.work_dtype)
            )
            dummy_r = cla.to_device(
                self.queue, np.zeros((n_orth, 1, 1), dtype=np.int32)
            )
            hplan = LevelHierarchyPlan(
                parent_level=parent_level,
                child_level=child_level,
                n_parents=n_par,
                n_active_children=int(child_boxes.size),
                child_ids_dev=cla.to_device(self.queue, c_ids),
                child_valid_dev=cla.to_device(self.queue, c_val),
                parent_local_ids_dev=cla.to_device(self.queue, p_local),
                active_child_parent_dev=cla.to_device(
                    self.queue, np.ascontiguousarray(inv_p, dtype=np.int32)
                ),
                active_child_oct_dev=cla.to_device(
                    self.queue, np.ascontiguousarray(child_octs, dtype=np.int32)
                ),
                active_child_dst_dev=cla.to_device(
                    self.queue, np.ascontiguousarray(c_local, dtype=np.int32)
                ),
                t_m2m_dev=dummy_f,
                t_l2l_val_dev=dummy_l,
                t_l2l_row_dev=dummy_r,
                par_xor_dev=None,
                use_rsr_m2m=True,
                rsr_ops=rsr_ops,
            )
            self._hier_plans[parent_level] = hplan
            return hplan
        if use_general_m2m:
            if isinstance(bas_par, RecurrenceBasisSpec) and isinstance(
                bas_ch, RecurrenceBasisSpec
            ):
                assert isinstance(src_bas_par, RecurrenceBasisSpec) and isinstance(
                    src_bas_ch, RecurrenceBasisSpec
                )
                t_m2m_by_oct_h = np.ascontiguousarray(
                    build_recurrence_all_orthant_m2m(src_bas_par, src_bas_ch),
                    dtype=self.work_dtype,
                )
                if self._custom_pde_terms_adj_phys is not None:
                    t_l2l_by_oct_h = np.ascontiguousarray(
                        build_recurrence_all_orthant_m2m(bas_par, bas_ch),
                        dtype=self.work_dtype,
                    )
            else:
                assert isinstance(bas_par, LegendreBasisSpec) and isinstance(
                    bas_ch, LegendreBasisSpec
                )
                assert isinstance(src_bas_par, LegendreBasisSpec) and isinstance(
                    src_bas_ch, LegendreBasisSpec
                )
                t_m2m_by_oct_h = np.ascontiguousarray(
                    build_legendre_all_orthant_m2m(src_bas_par, src_bas_ch),
                    dtype=self.work_dtype,
                )
                if self._custom_pde_terms_adj_phys is not None:
                    t_l2l_by_oct_h = np.ascontiguousarray(
                        build_legendre_all_orthant_m2m(bas_par, bas_ch),
                        dtype=self.work_dtype,
                    )
            t_m2m_h = t_m2m_by_oct_h[0]
            p_locs_list: list[np.ndarray] = []
            c_locs_list: list[np.ndarray] = []
            for oct_id in range(n_orth):
                mask = child_octs == oct_id
                p_locs_list.append(
                    np.ascontiguousarray(p_local[inv_p[mask]], dtype=np.int32)
                )
                c_locs_list.append(
                    np.ascontiguousarray(c_local[mask], dtype=np.int32)
                )
            oct_p_locs = tuple(p_locs_list)
            oct_c_locs = tuple(c_locs_list)
        elif self._use_so3_basis:
            rsr_dense_ops = build_rsr_m2m_operators(
                p_par,
                order_child=p_ch,
                kind=self.parsed_kernel.kind,
                param_child=self.parsed_kernel.param_at_extent(b_child),
            )
            t_m2m_h = build_rsr_dense_octant_m2m(rsr_dense_ops)
        elif self.basis_kind == "recurrence":
            assert isinstance(bas_par, RecurrenceBasisSpec) and isinstance(
                bas_ch, RecurrenceBasisSpec
            )
            t_m2m_h = build_recurrence_octant_m2m(bas_par, bas_ch)
        elif self.basis_kind == "legendre":
            t_m2m_h = build_legendre_octant_m2m(
                p_par,
                order_child=p_ch,
                pde_order=self.parsed_kernel.pde_order,
                sigma_child=self.parsed_kernel.sigma_at_extent(b_child),
                pde_terms_phys=self._custom_pde_terms_phys,
                box_extent_child=b_child,
                dim=d,
            )
        else:
            t_m2m_h = build_taylor_octant_m2m(
                p_par,
                pde_order=self.parsed_kernel.pde_order,
                sigma_child=self.parsed_kernel.sigma_at_extent(b_child),
                dim=d,
            )
        t_m2m_dev = cla.to_device(
            self.queue, np.ascontiguousarray(t_m2m_h.T, dtype=self.work_dtype)
        )
        pars_par = bas_par.parities
        pars_ch = bas_ch.parities
        par_groups = [
            np.flatnonzero(pars_par == kp).astype(np.int32) for kp in range(n_orth)
        ]
        k_par_max = max((int(g.size) for g in par_groups), default=1)
        k_par_max = max(1, k_par_max)
        t_l2l_val_h = np.zeros((n_orth, k_par_max, n_ch_m), dtype=self.work_dtype)
        t_l2l_row_h = np.zeros((n_orth, k_par_max, n_ch_m), dtype=np.int32)
        for mu in range(n_ch_m):
            p_mu = int(pars_ch[mu])
            for k in range(n_orth):
                rows = par_groups[k ^ p_mu]
                nr = int(rows.size)
                if nr > 0:
                    t_l2l_val_h[k, :nr, mu] = t_m2m_h[rows, mu].astype(
                        self.work_dtype, copy=False
                    )
                    t_l2l_row_h[k, :nr, mu] = rows

        par_xor_lv_dev: cla.Array | None = None
        if self._has_varying_orders or p_par != p_ch:
            par_xor_lv = np.ascontiguousarray(
                np.bitwise_xor(pars_ch[:, None], pars_par[None, :]), dtype=np.int32
            )
            par_xor_lv_dev = cla.to_device(self.queue, par_xor_lv)

        hplan = LevelHierarchyPlan(
            parent_level=parent_level,
            child_level=child_level,
            n_parents=n_par,
            n_active_children=int(child_boxes.size),
            child_ids_dev=cla.to_device(self.queue, c_ids),
            child_valid_dev=cla.to_device(self.queue, c_val),
            parent_local_ids_dev=cla.to_device(self.queue, p_local),
            active_child_parent_dev=cla.to_device(
                self.queue, np.ascontiguousarray(inv_p, dtype=np.int32)
            ),
            active_child_oct_dev=cla.to_device(
                self.queue, np.ascontiguousarray(child_octs, dtype=np.int32)
            ),
            active_child_dst_dev=cla.to_device(
                self.queue, np.ascontiguousarray(c_local, dtype=np.int32)
            ),
            t_m2m_dev=t_m2m_dev,
            t_l2l_val_dev=cla.to_device(
                self.queue, np.ascontiguousarray(t_l2l_val_h)
            ),
            t_l2l_row_dev=cla.to_device(
                self.queue, np.ascontiguousarray(t_l2l_row_h)
            ),
            par_xor_dev=par_xor_lv_dev,
            use_general_m2m=use_general_m2m,
            t_m2m_by_oct_host=t_m2m_by_oct_h,
            t_l2l_by_oct_host=t_l2l_by_oct_h,
            oct_parent_locs_host=oct_p_locs,
            oct_child_locs_host=oct_c_locs,
        )
        self._hier_plans[parent_level] = hplan
        return hplan

    def _get_m2l_level_plan(self, level: int) -> LevelM2LPlan:
        """Build or retrieve cached :math:`2d`-cone M2L plan for *level*."""
        plan_lv = self._m2l_plans.get(level)
        if plan_lv is not None:
            return plan_lv
        b_l = self._root_extent * (0.5**level)
        ord_lv = self.order_for_level(level)
        mono_ops: MonomialLevelDeviceOps | None = None
        bessel_ops: BesselLevelDeviceOps | None = None
        svd_ops: SVDLevelDeviceOps | None = None
        if self.m2l_mode == "monomial_exp":
            if self.basis_kind in ("legendre", "recurrence"):
                bessel_ops = upload_bessel_level_ops(
                    self.queue,
                    ord_lv,
                    self.parsed_kernel.kind,
                    b_l,
                    self.parsed_kernel.param,
                    self.config.tol,
                    self.work_dtype,
                    self._bessel_ops_cache,
                    dim=self.dim,
                    use_so3=self._use_so3_basis,
                    use_recurrence=(
                        self.basis_kind == "recurrence" and not self._use_so3_basis
                    ),
                )
            else:
                mono_kind = (
                    self._lifting_spec.base_kind
                    if self._lifting_spec is not None
                    else self.parsed_kernel.kind
                )
                mono_kap = (
                    self._lifting_spec.kappa
                    if self._lifting_spec is not None
                    else self.parsed_kernel.param
                )
                mono_tol = (
                    float(self.config.tol) * self._lifting_spec.effective_tol_factor
                    if self._lifting_spec is not None
                    else float(self.config.tol)
                )
                mono_ops = upload_monomial_level_ops(
                    self.queue,
                    ord_lv,
                    mono_kind,
                    b_l,
                    mono_kap,
                    mono_tol,
                    self.work_dtype,
                    self._mono_ops_cache,
                    dim=self.dim,
                    lifting_spec=self._lifting_spec,
                )
        else:
            svd_ops = upload_svd_level_ops(
                self.queue,
                ord_lv,
                self.parsed_kernel,
                b_l,
                self.config.tol,
                self.work_dtype,
                self._svd_ops_cache,
                basis_kind=self.basis_kind,
                pde_terms_phys=self._custom_pde_terms_key,
                use_so3=self._use_so3_basis,
            )

        lstarts_totp = self.traversal._structural_host[
            "level_start_target_or_target_parent_box_nrs"
        ]
        totp_all = self.traversal._structural_host["target_or_target_parent_boxes"]
        totp_lev = totp_all[int(lstarts_totp[level]) : int(lstarts_totp[level + 1])]
        if self._all_list2_pairs is None:
            self._all_list2_pairs = (
                self.native_plan.traversal_plan.query_list2_pairs(queue=None)
            )
        need_mono_const = (
            mono_ops is not None and abs(mono_ops.ops.monopole_const) > 0.0
        ) or (bessel_ops is not None and abs(bessel_ops.ops.monopole_const) > 0.0)
        plan_lv = build_level_m2l_plan(
            self.queue,
            level,
            self.geometry,
            self.native_plan.traversal_plan,
            self._level_start_box_nrs,
            totp_lev,
            monomial_ops=mono_ops,
            bessel_ops=bessel_ops,
            svd_ops=svd_ops,
            work_dtype=self.work_dtype,
            use_merge_shift=bool(self.config.use_merge_shift),
            need_all_cousins_csr=need_mono_const,
            all_list2_pairs=self._all_list2_pairs,
        )
        self._m2l_plans[level] = plan_lv
        return plan_lv

    # --- Upward Pass: P2M + M2M ---

    def _split_real_imag_dev(
        self, arr: cla.Array
    ) -> tuple[cla.Array, cla.Array | None]:
        """Return ``(re_dev, im_dev)`` cast to ``self.work_dtype``."""
        if not self.is_complex:
            if np.dtype(arr.dtype) != self.work_dtype:
                arr = arr.astype(self.work_dtype, queue=self.queue)
            return arr, None
        h = np.asarray(to_host(self.queue, arr))
        re_d = cla.to_device(
            self.queue,
            np.ascontiguousarray(np.real(h), dtype=self.work_dtype),
            allocator=self._mem_pool,
        )
        im_d = cla.to_device(
            self.queue,
            np.ascontiguousarray(np.imag(h), dtype=self.work_dtype),
            allocator=self._mem_pool,
        )
        return re_d, im_d

    def _split_real_imag_host(
        self, arr: Any
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return host ``(re, im)`` arrays cast to ``self.work_dtype``.

        In a solve they are kept arrays, so there is one *arr* at a time.
        """
        h = np.asarray(to_host(self.queue, arr))
        hold = self._solver_calls.hold
        if not self.is_complex:
            return hold("weights re", h, self.work_dtype), None
        return (
            hold("weights re", np.real(h), self.work_dtype),
            hold("weights im", np.imag(h), self.work_dtype),
        )

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M: form PDE-compressed Cartesian Taylor multipoles at all source
        leaves."""
        self.validate_source_fields(len(src_weights), list1_only=False)
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and level_start_source_box_nrs
            is self.traversal.level_start_source_box_nrs
            and source_boxes is self.traversal.source_boxes
        ):
            return self._pde_conforming_engine.form_multipoles(
                level_start_source_box_nrs, source_boxes, src_weights
            )

        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import run_taylor_p2m_native_c

            t_s = time.perf_counter()
            mpoles = self._stage_level_zeros("mpole")
            lstarts = (
                self.traversal._structural_host["level_start_source_box_nrs"]
                if level_start_source_box_nrs
                is self.traversal.level_start_source_box_nrs
                else np.asarray(
                    to_host(self.queue, level_start_source_box_nrs), dtype=np.int64
                )
            )
            sboxes = (
                self.traversal._structural_host["source_boxes"]
                if source_boxes is self.traversal.source_boxes
                else np.asarray(to_host(self.queue, source_boxes), dtype=np.int32)
            )
            sw_re, sw_im = self._split_real_imag_host(src_weights[0])
            for lev in range(self.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                lev_boxes = sboxes[s0:s1]
                gidx_h, dst_h, p2m_h, _ = self._get_leaf_box_gather_and_mats_host(
                    lev, lev_boxes
                )
                p2m_t = self._leaf_mat_transposed("p2m", lev, p2m_h)
                if self.is_complex:
                    assert sw_im is not None
                    mp_ch: _SplitComplexLevel = mpoles[lev]
                    run_taylor_p2m_native_c(
                        sw_re,
                        gidx_h,
                        p2m_h,
                        dst_h,
                        cast(np.ndarray, mp_ch.re),
                        p2m_mat_t=p2m_t,
                        scratch_pool=self._nc_scratch,
                    )
                    run_taylor_p2m_native_c(
                        sw_im,
                        gidx_h,
                        p2m_h,
                        dst_h,
                        cast(np.ndarray, mp_ch.im),
                        p2m_mat_t=p2m_t,
                        scratch_pool=self._nc_scratch,
                    )
                else:
                    run_taylor_p2m_native_c(
                        sw_re,
                        gidx_h,
                        p2m_h,
                        dst_h,
                        mpoles[lev],
                        p2m_mat_t=p2m_t,
                        scratch_pool=self._nc_scratch,
                    )
            return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

        t0 = cl.enqueue_marker(self.queue)
        mpoles = self.multipole_expansion_zeros()
        lstarts = np.asarray(
            to_host(self.queue, level_start_source_box_nrs), dtype=np.int64
        )
        sboxes = np.asarray(to_host(self.queue, source_boxes), dtype=np.int32)
        sw_re, sw_im = self._split_real_imag_dev(
            src_weights[0].with_queue(self.queue)
        )
        spec_3 = (
            ("T_val", self.work_dtype),
            ("T_mat", self.work_dtype),
            ("T_out", self.work_dtype),
        )

        evt = t0
        for lev in range(self.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = sboxes[s0:s1]
            gidx_dev, dst_dev, p2m_mat_dev, _ = self._get_leaf_box_gather_and_mats(
                lev, lev_boxes
            )
            nm_lv = self.n_modes_for_level(lev)
            if self.is_complex:
                assert sw_im is not None
                mp_c: _SplitComplexLevel = mpoles[lev]
                evt = launch_2d(
                    taylor_p2m_volume_schedule,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    int(lev_boxes.size),
                    spec_3,
                    {
                        "src_weights": sw_re,
                        "box_gidx": gidx_dev,
                        "p2m_mat": p2m_mat_dev,
                        "dst_idx": dst_dev,
                        "mpole": mp_c.re,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    taylor_p2m_volume_schedule,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    int(lev_boxes.size),
                    spec_3,
                    {
                        "src_weights": sw_im,
                        "box_gidx": gidx_dev,
                        "p2m_mat": p2m_mat_dev,
                        "dst_idx": dst_dev,
                        "mpole": mp_c.im,
                    },
                    wait_for=[evt],
                )
                mp_c.re.add_event(evt)
                mp_c.im.add_event(evt)
            else:
                evt = launch_2d(
                    taylor_p2m_volume_schedule,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    int(lev_boxes.size),
                    spec_3,
                    {
                        "src_weights": sw_re,
                        "box_gidx": gidx_dev,
                        "p2m_mat": p2m_mat_dev,
                        "dst_idx": dst_dev,
                        "mpole": mpoles[lev],
                    },
                    wait_for=[evt],
                )
                mpoles[lev].add_event(evt)

        return mpoles, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    def _run_m2m_general_host(
        self,
        hplan: LevelHierarchyPlan,
        mp_child: np.ndarray,
        mp_parent: np.ndarray,
    ) -> None:
        """Apply exact per-orthant general M2M on host arrays when mixed
        derivatives or convection break :math:`B_d` orthant parity."""
        assert (
            hplan.t_m2m_by_oct_host is not None
            and hplan.oct_parent_locs_host is not None
            and hplan.oct_child_locs_host is not None
        )
        for oct_id in range(self.n_orth):
            p_locs = hplan.oct_parent_locs_host[oct_id]
            if p_locs.size == 0:
                continue
            c_locs = hplan.oct_child_locs_host[oct_id]
            t_oct = hplan.t_m2m_by_oct_host[oct_id]
            # p_locs has unique parent indices within a single orthant
            mp_parent[p_locs] += mp_child[c_locs] @ t_oct.T

    def _run_m2m_real_array(
        self,
        hplan: LevelHierarchyPlan,
        mp_child: cla.Array,
        mp_parent: cla.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Apply 8x octant Walsh--Hadamard (or general per-orthant / RSR) M2M to
        one real array pair."""
        if hplan.use_rsr_m2m:
            from volumential.fmm.taylor_m2l._rsr_gpu import (
                can_run_rsr_cyclic_opencl,
                run_rsr_cyclic_m2m_opencl,
            )

            if can_run_rsr_cyclic_opencl(hplan.rsr_ops):
                return run_rsr_cyclic_m2m_opencl(
                    self.queue, hplan, mp_child, mp_parent, wait_for=list(wait_for)
                )
            cl.wait_for_events(list(wait_for))
            mc_h = np.asarray(to_host(self.queue, mp_child), dtype=self.work_dtype)
            mp_h = np.asarray(
                to_host(self.queue, mp_parent), dtype=self.work_dtype
            ).copy()
            if native_c_available():
                from volumential.fmm.taylor_m2l._native_c import (
                    run_taylor_rsr_m2m_native_c,
                )

                run_taylor_rsr_m2m_native_c(
                    self.queue, hplan, mc_h, mp_h, self._nc_scratch
                )
            else:
                apply_rsr_m2m_numpy(
                    hplan.rsr_ops,
                    mc_h,
                    np.asarray(to_host(self.queue, hplan.child_ids_dev)),
                    np.asarray(to_host(self.queue, hplan.child_valid_dev)),
                    np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                    mp_h,
                )
            mp_parent.set(np.ascontiguousarray(mp_h), queue=self.queue)
            return cl.enqueue_marker(self.queue)
        if hplan.use_general_m2m:
            cl.wait_for_events(list(wait_for))
            mc_h = np.asarray(to_host(self.queue, mp_child), dtype=self.work_dtype)
            mp_h = np.asarray(
                to_host(self.queue, mp_parent), dtype=self.work_dtype
            ).copy()
            self._run_m2m_general_host(hplan, mc_h, mp_h)
            mp_parent.set(np.ascontiguousarray(mp_h), queue=self.queue)
            return cl.enqueue_marker(self.queue)
        dt = self.work_dtype
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        n_ch_m = int(mp_child.shape[1])
        n_par_m = int(mp_parent.shape[1])
        par_xor_dev = (
            hplan.par_xor_dev if hplan.par_xor_dev is not None else self._par_xor_dev
        )
        wh_buf = cla.empty(
            self.queue,
            (hplan.n_parents, self.n_orth, n_ch_m),
            dtype=dt,
            allocator=self._mem_pool,
        )
        evt = launch_2d(
            taylor_octant_wh_forward_schedule,
            self.queue,
            self.config.transform,
            n_ch_m,
            hplan.n_parents,
            spec_3,
            {
                "mpole_child": mp_child,
                "child_ids": hplan.child_ids_dev,
                "child_valid": hplan.child_valid_dev,
                "wh_signs": self._wh_signs_dev,
                "wh_buf": wh_buf,
            },
            wait_for=wait_for,
        )
        evt = launch_2d(
            _m2m_acc_sched,
            self.queue,
            self.config.transform,
            n_par_m,
            hplan.n_parents,
            spec_3,
            {
                "wh_buf": wh_buf,
                "t_m2m": hplan.t_m2m_dev,
                "par_xor": par_xor_dev,
                "dst_parent": hplan.parent_local_ids_dev,
                "mpole_parent": mp_parent,
            },
            wait_for=[evt],
        )
        mp_parent.add_event(evt)
        del wh_buf
        return evt

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: Any,
    ) -> StageResult:
        """M2M: translate child multipoles upward via 8x octant Walsh--Hadamard
        butterfly.
        """
        _ = (level_start_source_parent_box_nrs, source_parent_boxes)
        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_m2m_native_c,
                run_taylor_rsr_m2m_native_c,
            )

            t_s = time.perf_counter()
            for parent_lev in range(self.nlevels - 2, 1, -1):
                hplan = self._get_hierarchy_plan(parent_lev)
                if hplan is None:
                    continue
                if hplan.use_rsr_m2m:
                    if self.is_complex:
                        run_taylor_rsr_m2m_native_c(
                            self.queue,
                            hplan,
                            cast(np.ndarray, mpoles[hplan.child_level].re),
                            cast(np.ndarray, mpoles[parent_lev].re),
                            self._nc_scratch,
                        )
                        run_taylor_rsr_m2m_native_c(
                            self.queue,
                            hplan,
                            cast(np.ndarray, mpoles[hplan.child_level].im),
                            cast(np.ndarray, mpoles[parent_lev].im),
                            self._nc_scratch,
                        )
                    else:
                        self._run_native_c_stage(
                            "m2m",
                            parent_lev,
                            run_taylor_rsr_m2m_native_c,
                            self.queue,
                            hplan,
                            mpoles[hplan.child_level],
                            mpoles[parent_lev],
                            self._nc_scratch,
                        )
                elif hplan.use_general_m2m:
                    if self.is_complex:
                        self._run_m2m_general_host(
                            hplan,
                            cast(np.ndarray, mpoles[hplan.child_level].re),
                            cast(np.ndarray, mpoles[parent_lev].re),
                        )
                        self._run_m2m_general_host(
                            hplan,
                            cast(np.ndarray, mpoles[hplan.child_level].im),
                            cast(np.ndarray, mpoles[parent_lev].im),
                        )
                    else:
                        self._run_m2m_general_host(
                            hplan, mpoles[hplan.child_level], mpoles[parent_lev]
                        )
                elif self.is_complex:
                    run_taylor_m2m_native_c(
                        self.queue,
                        hplan,
                        self._wh_signs_host,
                        self._par_xor_host,
                        cast(np.ndarray, mpoles[hplan.child_level].re),
                        cast(np.ndarray, mpoles[parent_lev].re),
                        self._nc_scratch,
                    )
                    run_taylor_m2m_native_c(
                        self.queue,
                        hplan,
                        self._wh_signs_host,
                        self._par_xor_host,
                        cast(np.ndarray, mpoles[hplan.child_level].im),
                        cast(np.ndarray, mpoles[parent_lev].im),
                        self._nc_scratch,
                    )
                else:
                    self._run_native_c_stage(
                        "m2m",
                        parent_lev,
                        run_taylor_m2m_native_c,
                        self.queue,
                        hplan,
                        self._wh_signs_host,
                        self._par_xor_host,
                        mpoles[hplan.child_level],
                        mpoles[parent_lev],
                        self._nc_scratch,
                    )
            return mpoles, _HostTimingFuture(time.perf_counter() - t_s)

        t0 = cl.enqueue_marker(self.queue)
        evt = t0
        for parent_lev in range(self.nlevels - 2, 1, -1):
            hplan = self._get_hierarchy_plan(parent_lev)
            if hplan is None:
                continue
            if self.is_complex:
                evt = self._run_m2m_real_array(
                    hplan, mpoles[hplan.child_level].re, mpoles[parent_lev].re, [evt]
                )
                evt = self._run_m2m_real_array(
                    hplan, mpoles[hplan.child_level].im, mpoles[parent_lev].im, [evt]
                )
            else:
                evt = self._run_m2m_real_array(
                    hplan, mpoles[hplan.child_level], mpoles[parent_lev], [evt]
                )
        self._mem_pool.free_held()
        return mpoles, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    # --- Near Field: List 1 ---

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_sources_starts: BoxIndexArray,
        neighbor_sources_lists: BoxIndexArray,
        *args: Any,
    ) -> StageResult:
        """List 1: evaluate near-field via Wave-9d PDE-conforming or table
        backend."""
        src_func = args[0]
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and target_boxes is self.traversal.target_boxes
        ):
            return self._pde_conforming_engine.eval_direct(
                src_func, defer_decode=bool(self._pde_defer_list1_decode)
            )
        if not self._has_near_field:
            warn_missing_near_field(type(self).__name__)
            return self.output_zeros(), None

        knl_repr = repr(self.kernel)
        tables = self.near_field_table[knl_repr]
        table_root_extent = tables[0].source_box_extent
        table_starting_level = int(
            np.round(np.log(self.tree.root_extent / table_root_extent) / np.log(2))
        )
        t_host_start = time.perf_counter() if self._use_native_c else 0.0
        pot_arr = cla.zeros(self.queue, (int(self.tree.ntargets),), dtype=self.dtype)
        t0 = cl.enqueue_marker(self.queue)
        src_func_dev = (
            src_func.with_queue(self.queue)
            if isinstance(src_func, cla.Array)
            else cla.to_device(
                self.queue, np.ascontiguousarray(src_func, dtype=self.dtype)
            )
        )
        pot_arr, evt = apply_list1_tables(
            self,
            queue=self.queue,
            tree=self.tree,
            out_pot=pot_arr,
            out_kernel=self.kernel,
            near_field_tables=tables,
            list1_extra_kwargs=self.list1_extra_kwargs,
            table_root_extent=table_root_extent,
            table_starting_level=table_starting_level,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_sources_starts,
            neighbor_source_boxes_lists=neighbor_sources_lists,
            mode_coefs=src_func_dev,
        )
        if self._use_native_c:
            evt.wait()
            pot_host = pot_arr.get(queue=self.queue)
            return obj_array_1d([pot_host]), _HostTimingFuture(
                time.perf_counter() - t_host_start
            )
        return obj_array_1d([pot_arr]), SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    # --- Far Field: Pluggable 6-Cone M2L (monomial_exp & svd) ---

    def _run_level_monomial_exp_m2l(
        self,
        plan_lv: LevelM2LPlan,
        mp_lev: cla.Array,
        loc_lev: cla.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute flagship register-resident ``monomial_exp`` 6-cone M2L."""
        assert plan_lv.monomial_ops is not None
        mdev = plan_lv.monomial_ops
        ops = mdev.ops
        queue = self.queue
        alloc = self._mem_pool
        tf = self.config.transform
        dt = self.work_dtype
        n_b = plan_lv.n_src_lev
        n_modes = int(mp_lev.shape[1])
        n_gamma = ops.n_gamma
        n_m = ops.n_m
        n_ch_p = 2 * n_m
        n_rad = ops.n_rad_slots
        n_lam = ops.rule.n_lam
        n_f = n_gamma * n_rad * n_ch_p
        is_bih = ops.n_gamma == 4
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        one = dt.type(1.0)
        lifting_ops = mdev.lifting_ops
        g_scale = dt.type(
            lifting_ops.global_scale if lifting_ops is not None else ops.global_scale
        )

        evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)

        rot_tmp = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        loc_rot = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        f_buf = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=alloc)
        f_loc = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=alloc)
        f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
        f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))

        c_pos0 = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
        c_neg0 = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
        c_pos0_4d = c_pos0.reshape((n_b, n_lam, 2, n_m))
        c_neg0_4d = c_neg0.reshape((n_b, n_lam, 2, n_m))
        if is_bih:
            c_pos1 = cla.empty(
                queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc
            )
            c_neg1 = cla.empty(
                queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc
            )
            c_pos1_4d = c_pos1.reshape((n_b, n_lam, 2, n_m))
            c_neg1_4d = c_neg1.reshape((n_b, n_lam, 2, n_m))
        else:
            c_pos1 = c_neg1 = None
            c_pos1_4d = c_neg1_4d = None

        n_jm = n_lam * n_m

        for ax in range(self.dim):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            # Step 1a: Exact Cartesian axis swap (±z -> ±y / ±x; no-op for ±z)
            if ax == 0:
                mp_frame = mp_lev
            else:
                sw_v = mdev.swap_z2y_val_dev if ax == 1 else mdev.swap_z2x_val_dev
                sw_c = mdev.swap_z2y_col_dev if ax == 1 else mdev.swap_z2x_col_dev
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": mp_lev,
                        "w_val": sw_v,
                        "w_col": sw_c,
                        "scale": one,
                        "out": rot_tmp,
                    },
                    wait_for=[evt],
                )
                mp_frame = rot_tmp

            # Step 1b: Pure-algebraic monomial -> Fourier degree-block transform
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                tf,
                n_f,
                n_b,
                spec_3,
                {
                    "inp": mp_frame,
                    "w_val": mdev.c2f_val_dev,
                    "w_col": mdev.c2f_col_dev,
                    "scale": one,
                    "out": f_buf,
                },
                wait_for=[evt],
            )

            # Step 1c: Register-resident Horner radial contraction (+d and -d)
            if not is_bih:
                evt = launch_2d(
                    taylor_t2e_radial_horner_schedule,
                    queue,
                    tf,
                    n_ch_p,
                    n_b,
                    spec_3,
                    {
                        "f_buf": f_buf_4d,
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                        "c_pos": c_pos0,
                        "c_neg": c_neg0,
                    },
                    wait_for=[evt],
                )
            else:
                assert c_pos1 is not None and c_neg1 is not None
                evt = launch_2d(
                    taylor_t2e_biharmonic_radial_horner_schedule,
                    queue,
                    tf,
                    n_ch_p,
                    n_b,
                    spec_3,
                    {
                        "f_buf": f_buf_4d,
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                        "c_pos0": c_pos0,
                        "c_neg0": c_neg0,
                        "c_pos1": c_pos1,
                        "c_neg1": c_neg1,
                    },
                    wait_for=[evt],
                )

            n_exp_ax = ops.rule.mode_counts_by_axis[ax]
            w0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            w0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            if is_bih:
                w1_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                w1_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                v1_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                v1_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            else:
                w1_re = w1_im = v1_re = v1_im = None

            d_pos0 = cla.empty(
                queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
            )
            d_neg0 = cla.empty(
                queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
            )
            if is_bih:
                d_pos1: cla.Array | None = cla.empty(
                    queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                )
                d_neg1: cla.Array | None = cla.empty(
                    queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                )
            else:
                d_pos1 = d_neg1 = None

            cone_tuples = (
                (cone_pos, c_pos0_4d, c_pos1_4d, d_pos0, d_pos1, has_pos),
                (cone_neg, c_neg0_4d, c_neg1_4d, d_neg0, d_neg1, has_neg),
            )
            for cone_id, cr0, cr1, dr0, dr1, is_active in cone_tuples:
                if not is_active:
                    fill_arrs: list[cla.Array] = [dr0]
                    dr0.fill(0, queue=queue)
                    if is_bih and dr1 is not None:
                        dr1.fill(0, queue=queue)
                        fill_arrs.append(dr1)
                    evt = cl.enqueue_marker(
                        queue,
                        wait_for=collect_events([evt], *fill_arrs),
                    )
                    continue

                # Step 1d: Zero-trig-loop Goertzel-Clenshaw azimuthal synthesis
                evt = launch_2d(
                    taylor_t2e_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "c_ring": cr0,
                        "ring_of_mode": mdev.ring_of_mode_dev[ax],
                        "cos_phi": mdev.cos_phi_dev[ax],
                        "sin_phi": mdev.sin_phi_dev[ax],
                        "c2_mode": mdev.c2_mode_dev[ax],
                        "s2_mode": mdev.s2_mode_dev[ax],
                        "sgn2_mode": mdev.sgn2_mode_dev[ax],
                        "coef2_mode": mdev.coef2_mode_dev[ax],
                        "even_m_rev": mdev.even_m_rev_dev,
                        "odd_m_rev": mdev.odd_m_rev_dev,
                        "zero_m": mdev.zero_m_dev,
                        "w_re": w0_re,
                        "w_im": w0_im,
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        cr1 is not None and w1_re is not None and w1_im is not None
                    )
                    evt = launch_2d(
                        taylor_t2e_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        n_b,
                        spec_3,
                        {
                            "c_ring": cr1,
                            "ring_of_mode": mdev.ring_of_mode_dev[ax],
                            "cos_phi": mdev.cos_phi_dev[ax],
                            "sin_phi": mdev.sin_phi_dev[ax],
                            "c2_mode": mdev.c2_mode_dev[ax],
                            "s2_mode": mdev.s2_mode_dev[ax],
                            "sgn2_mode": mdev.sgn2_mode_dev[ax],
                            "coef2_mode": mdev.coef2_mode_dev[ax],
                            "even_m_rev": mdev.even_m_rev_dev,
                            "odd_m_rev": mdev.odd_m_rev_dev,
                            "zero_m": mdev.zero_m_dev,
                            "w_re": w1_re,
                            "w_im": w1_im,
                        },
                        wait_for=[evt],
                    )

                # Step 2: Separable register-resident E2E (with CGR99 merge-shift for
                # 2nd-order)
                if is_bih:
                    assert (
                        w1_re is not None
                        and w1_im is not None
                        and v1_re is not None
                        and v1_im is not None
                    )
                    csr_c = plan_lv.direct_cones[cone_id]
                    assert (
                        csr_c.pair_sbox_rows is not None
                        and csr_c.pair_cid_rows is not None
                    )
                    evt = launch_2d(
                        taylor_e2e_biharmonic_sep_csr_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        n_b,
                        spec_3,
                        {
                            "w0_re": w0_re,
                            "w0_im": w0_im,
                            "w1_re": w1_re,
                            "w1_im": w1_im,
                            "f_dd_pow": mdev.f_dd_pow_dev[ax],
                            "dec_pow": mdev.dec_pow_dev[ax],
                            "u_re_pow": mdev.u_re_pow_dev[ax],
                            "u_im_pow": mdev.u_im_pow_dev[ax],
                            "v_re_pow": mdev.v_re_pow_dev[ax],
                            "v_im_pow": mdev.v_im_pow_dev[ax],
                            "cid_du_abs": mdev.cid_du_abs_dev[cone_id],
                            "cid_du_sgn": mdev.cid_du_sgn_dev[cone_id],
                            "cid_dv_abs": mdev.cid_dv_abs_dev[cone_id],
                            "cid_dv_sgn": mdev.cid_dv_sgn_dev[cone_id],
                            "cid_dd_idx": mdev.cid_dd3_dev[cone_id],
                            "pair_sbox": csr_c.pair_sbox_rows,
                            "pair_cid": csr_c.pair_cid_rows,
                            "v0_re": v0_re,
                            "v0_im": v0_im,
                            "v1_re": v1_re,
                            "v1_im": v1_im,
                        },
                        wait_for=[evt],
                    )
                else:
                    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                    ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
                    if ms_z is not None:
                        u_re = cla.empty(
                            queue,
                            (ms_z.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        u_im = cla.empty(
                            queue,
                            (ms_z.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_re = cla.empty(
                            queue,
                            (ms_z.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_im = cla.empty(
                            queue,
                            (ms_z.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        evt = launch_2d(
                            taylor_e2e_merge_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            ms_z.n_src_slabs,
                            spec_3,
                            {
                                "w_re": w0_re,
                                "w_im": w0_im,
                                "slab_children": ms_z.src_children_dev,
                                "slab_valid": ms_z.src_valid_dev,
                                "sh_re": ms_z.merge_re_dev,
                                "sh_im": ms_z.merge_im_dev,
                                "u_re": u_re,
                                "u_im": u_im,
                            },
                            wait_for=[evt],
                        )
                        evt = _run_sep_e2e_csr(
                            queue,
                            u_re,
                            u_im,
                            mdev.dec_pow_dev[ax],
                            mdev.u_re_pow_dev[ax],
                            mdev.u_im_pow_dev[ax],
                            mdev.v_re_pow_dev[ax],
                            mdev.v_im_pow_dev[ax],
                            ms_z.slab_du_abs_dev,
                            ms_z.slab_du_sgn_dev,
                            ms_z.slab_dv_abs_dev,
                            ms_z.slab_dv_sgn_dev,
                            ms_z.slab_dd3_dev,
                            ms_z.slab_sbox_rows,
                            ms_z.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=self._use_fp16_e2e,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )
                        evt = launch_2d(
                            taylor_e2e_split_z_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "q_re": q_re,
                                "q_im": q_im,
                                "tgt_slab0": ms_z.tgt_slab0_dev,
                                "tgt_slab1": ms_z.tgt_slab1_dev,
                                "tgt_has1": ms_z.tgt_has1_dev,
                                "tgt_use_decay0": ms_z.tgt_use_decay0_dev,
                                "tgt_xy_id": ms_z.tgt_xy_id_dev,
                                "decay_one": ms_z.decay_one_dev,
                                "xy_re": ms_z.split_xy_re_dev,
                                "xy_im": ms_z.split_xy_im_dev,
                                "v_re": v0_re,
                                "v_im": v0_im,
                            },
                            wait_for=[evt],
                        )
                        del u_re, u_im, q_re, q_im
                    elif ms_y is not None:
                        u_re = cla.empty(
                            queue,
                            (ms_y.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        u_im = cla.empty(
                            queue,
                            (ms_y.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_re = cla.empty(
                            queue,
                            (ms_y.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_im = cla.empty(
                            queue,
                            (ms_y.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        evt = launch_2d(
                            taylor_e2e_merge_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            ms_y.n_src_slabs,
                            spec_3,
                            {
                                "w_re": w0_re,
                                "w_im": w0_im,
                                "slab_children": ms_y.src_children_dev,
                                "slab_valid": ms_y.src_valid_dev,
                                "sh_re": ms_y.merge_re_dev,
                                "sh_im": ms_y.merge_im_dev,
                                "u_re": u_re,
                                "u_im": u_im,
                            },
                            wait_for=[evt],
                        )
                        evt = _run_sep_e2e_csr(
                            queue,
                            u_re,
                            u_im,
                            mdev.dec_pow_dev[ax],
                            mdev.u_re_pow_dev[ax],
                            mdev.u_im_pow_dev[ax],
                            mdev.v_re_pow_dev[ax],
                            mdev.v_im_pow_dev[ax],
                            ms_y.slab_du_abs_dev,
                            ms_y.slab_du_sgn_dev,
                            ms_y.slab_dv_abs_dev,
                            ms_y.slab_dv_sgn_dev,
                            ms_y.slab_dd3_dev,
                            ms_y.slab_sbox_rows,
                            ms_y.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=self._use_fp16_e2e,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )
                        evt = launch_2d(
                            taylor_e2e_split_y_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "q_re": q_re,
                                "q_im": q_im,
                                "tgt_slab": ms_y.tgt_slab_dev,
                                "tgt_x_id": ms_y.tgt_x_id_dev,
                                "x_re": ms_y.split_x_re_dev,
                                "x_im": ms_y.split_x_im_dev,
                                "v_re": v0_re,
                                "v_im": v0_im,
                            },
                            wait_for=[evt],
                        )
                        del u_re, u_im, q_re, q_im
                    else:
                        csr_c = plan_lv.direct_cones[cone_id]
                        assert (
                            csr_c.pair_sbox_rows is not None
                            and csr_c.pair_cid_rows is not None
                        )
                        evt = _run_sep_e2e_csr(
                            queue,
                            w0_re,
                            w0_im,
                            mdev.dec_pow_dev[ax],
                            mdev.u_re_pow_dev[ax],
                            mdev.u_im_pow_dev[ax],
                            mdev.v_re_pow_dev[ax],
                            mdev.v_im_pow_dev[ax],
                            mdev.cid_du_abs_dev[cone_id],
                            mdev.cid_du_sgn_dev[cone_id],
                            mdev.cid_dv_abs_dev[cone_id],
                            mdev.cid_dv_sgn_dev[cone_id],
                            mdev.cid_dd3_dev[cone_id],
                            csr_c.pair_sbox_rows,
                            csr_c.pair_cid_rows,
                            v0_re,
                            v0_im,
                            use_fp16_storage=self._use_fp16_e2e,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )

                # Step 2b: Optional symbolic plane-wave differential lifting
                if lifting_ops is not None:
                    from volumential.fmm.taylor_m2l._lifting import (
                        apply_cone_lifting_opencl,
                    )

                    evt = apply_cone_lifting_opencl(
                        queue,
                        lifting_ops,
                        cone_id,
                        tf,
                        dt,
                        v0_re,
                        v0_im,
                        w0_re,
                        w0_im,
                        v1_re=v1_re,
                        v1_im=v1_im,
                        out1_re=w1_re,
                        out1_im=w1_im,
                        wait_for=[evt],
                    )
                    e2t_v0_re, e2t_v0_im = w0_re, w0_im
                    e2t_v1_re, e2t_v1_im = w1_re, w1_im
                else:
                    e2t_v0_re, e2t_v0_im = v0_re, v0_im
                    e2t_v1_re, e2t_v1_im = v1_re, v1_im

                # Step 3a: Single-launch Reinsch Goertzel-Clenshaw adjoint E2T
                evt = launch_2d(
                    taylor_e2t_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_jm,
                    n_b,
                    spec_3,
                    {
                        "v_re": e2t_v0_re,
                        "v_im": e2t_v0_im,
                        "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                        "ring_valid": mdev.ring_valid_dev[ax],
                        "jm_ring": mdev.jm_ring_dev,
                        "jm_is_odd": mdev.jm_is_odd_dev,
                        "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[ax],
                        "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[ax],
                        "cos_out_scale": mdev.e2t_cos_out_scale_dev[ax],
                        "sin_out_scale": mdev.e2t_sin_out_scale_dev[ax],
                        "d_out": dr0.reshape((n_b, 2, n_jm)),
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        e2t_v1_re is not None
                        and e2t_v1_im is not None
                        and dr1 is not None
                    )
                    evt = launch_2d(
                        taylor_e2t_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_jm,
                        n_b,
                        spec_3,
                        {
                            "v_re": e2t_v1_re,
                            "v_im": e2t_v1_im,
                            "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                            "ring_valid": mdev.ring_valid_dev[ax],
                            "jm_ring": mdev.jm_ring_dev,
                            "jm_is_odd": mdev.jm_is_odd_dev,
                            "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[ax],
                            "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[ax],
                            "cos_out_scale": mdev.e2t_cos_out_scale_dev[ax],
                            "sin_out_scale": mdev.e2t_sin_out_scale_dev[ax],
                            "d_out": dr1.reshape((n_b, 2, n_jm)),
                        },
                        wait_for=[evt],
                    )

            del w0_re, w0_im, v0_re, v0_im
            if is_bih:
                del w1_re, w1_im, v1_re, v1_im

            # Step 3b: Single-launch paired register-power radial E2T (+d and -d)
            if not is_bih:
                evt = launch_2d(
                    taylor_e2t_radial_horner_schedule,
                    queue,
                    tf,
                    n_m,
                    n_b,
                    spec_3,
                    {
                        "d_pos": d_pos0,
                        "d_neg": d_neg0,
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "m_bits_lsb": mdev.m_bits_lsb_dev,
                        "r_valid_m": mdev.r_valid_m_dev,
                        "f_loc": f_loc_5d,
                    },
                    wait_for=[evt],
                )
            else:
                assert d_pos1 is not None and d_neg1 is not None
                evt = launch_2d(
                    taylor_e2t_biharmonic_radial_horner_schedule,
                    queue,
                    tf,
                    n_m,
                    n_b,
                    spec_3,
                    {
                        "d_pos0": d_pos0,
                        "d_neg0": d_neg0,
                        "d_pos1": d_pos1,
                        "d_neg1": d_neg1,
                        "lam_pows": mdev.lam_pows_dev,
                        "s_rho": mdev.s_rho_dev,
                        "m_bits_lsb": mdev.m_bits_lsb_dev,
                        "r_valid_m": mdev.r_valid_m_dev,
                        "f_loc": f_loc_5d,
                    },
                    wait_for=[evt],
                )

            del d_pos0, d_neg0
            if is_bih:
                del d_pos1, d_neg1

            # Step 3c: Adjoint Fourier -> Cartesian + inverse axis swap
            if ax == 0:
                evt = launch_2d(
                    _sparse_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": f_loc,
                        "w_val": mdev.f2c_val_dev,
                        "w_col": mdev.f2c_col_dev,
                        "scale": g_scale,
                        "out": loc_lev,
                    },
                    wait_for=[evt],
                )
            else:
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": f_loc,
                        "w_val": mdev.f2c_val_dev,
                        "w_col": mdev.f2c_col_dev,
                        "scale": g_scale,
                        "out": loc_rot,
                    },
                    wait_for=[evt],
                )
                sw_tv = (
                    mdev.swap_y2z_t_val_dev if ax == 1 else mdev.swap_x2z_t_val_dev
                )
                sw_tc = (
                    mdev.swap_y2z_t_col_dev if ax == 1 else mdev.swap_x2z_t_col_dev
                )
                evt = launch_2d(
                    _sparse_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": loc_rot,
                        "w_val": sw_tv,
                        "w_col": sw_tc,
                        "scale": one,
                        "out": loc_lev,
                    },
                    wait_for=[evt],
                )

        # Analytic monopole C_const * M_0 correction across List-2 cousins
        if lifting_ops is not None:
            from volumential.fmm.taylor_m2l._lifting import (
                apply_cone_monopole_opencl,
            )

            evt = apply_cone_monopole_opencl(
                queue,
                lifting_ops,
                plan_lv,
                mdev,
                mp_lev,
                loc_lev,
                transform=tf,
                dt=dt,
                wait_for=[evt],
            )
        elif (
            abs(ops.monopole_const) > 0.0
            and plan_lv.all_cousins_sbox_rows is not None
        ):
            const_sc = dt.type(
                ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
            )
            evt = launch_1d(
                taylor_biharmonic_monopole_csr_schedule,
                queue,
                tf,
                spec_3,
                {
                    "mpole": mp_lev,
                    "pair_sbox": plan_lv.all_cousins_sbox_rows,
                    "zero_mode": mdev.zero_mode_dev,
                    "const_scale": const_sc,
                    "loc": loc_lev,
                },
                wait_for=[evt],
            )

        del rot_tmp, loc_rot, f_buf, f_loc, c_pos0, c_neg0
        if is_bih:
            del c_pos1, c_neg1
        loc_lev.add_event(evt)
        return evt

    def _run_level_bessel_exp_m2l(
        self,
        plan_lv: LevelM2LPlan,
        mp_lev: cla.Array,
        loc_lev: cla.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute orthonormal Legendre Spherical Bessel :math:`2d`-cone M2L."""
        assert plan_lv.bessel_ops is not None
        bdev = plan_lv.bessel_ops
        ops = bdev.ops
        queue = self.queue
        alloc = self._mem_pool
        tf = self.config.transform
        dt = self.work_dtype
        n_b = plan_lv.n_src_lev
        n_modes = int(mp_lev.shape[1])
        n_gamma = ops.n_gamma
        n_m = ops.n_m
        n_ch_p = 2 * n_m
        n_lam = ops.rule.n_lam
        is_bih = n_gamma == 4
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        one = dt.type(1.0)
        g_scale = dt.type(ops.global_scale)

        evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)

        rot_tmp = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        loc_rot = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        c_pos0 = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
        c_neg0 = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
        c_pos0_4d = c_pos0.reshape((n_b, n_lam, 2, n_m))
        c_neg0_4d = c_neg0.reshape((n_b, n_lam, 2, n_m))
        if is_bih:
            c_pos1 = cla.empty(
                queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc
            )
            c_neg1 = cla.empty(
                queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc
            )
            c_pos1_4d = c_pos1.reshape((n_b, n_lam, 2, n_m))
            c_neg1_4d = c_neg1.reshape((n_b, n_lam, 2, n_m))
        else:
            c_pos1 = c_neg1 = None
            c_pos1_4d = c_neg1_4d = None

        n_jm = n_lam * n_m

        for ax in range(self.dim):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            # Step 1a: Orthogonal axis swap (fused with L_z decoupling when active)
            pre_v = bdev.pre_val_dev_by_axis[ax]
            pre_c = bdev.pre_col_dev_by_axis[ax]
            if pre_v is None or pre_c is None:
                mp_frame = mp_lev
            else:
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": mp_lev,
                        "w_val": pre_v,
                        "w_col": pre_c,
                        "scale": one,
                        "out": rot_tmp,
                    },
                    wait_for=[evt],
                )
                mp_frame = rot_tmp

            # Step 1b: Spherical Bessel / 1D-FFT-Bessel radial T2E (+d and -d)
            evt = launch_2d(
                taylor_t2e_bessel_radial_schedule,
                queue,
                tf,
                n_ch_p,
                n_b,
                spec_3,
                {
                    "mp_frame": mp_frame,
                    "w_ev": bdev.w_ev0_dev,
                    "idx_ev": bdev.idx_ev_dev,
                    "w_od": bdev.w_od0_dev,
                    "idx_od": bdev.idx_od_dev,
                    "c_pos": c_pos0,
                    "c_neg": c_neg0,
                },
                wait_for=[evt],
            )
            if is_bih:
                assert (
                    bdev.w_ev1_dev is not None
                    and bdev.w_od1_dev is not None
                    and c_pos1 is not None
                    and c_neg1 is not None
                )
                evt = launch_2d(
                    taylor_t2e_bessel_radial_schedule,
                    queue,
                    tf,
                    n_ch_p,
                    n_b,
                    spec_3,
                    {
                        "mp_frame": mp_frame,
                        "w_ev": bdev.w_ev1_dev,
                        "idx_ev": bdev.idx_ev_dev,
                        "w_od": bdev.w_od1_dev,
                        "idx_od": bdev.idx_od_dev,
                        "c_pos": c_pos1,
                        "c_neg": c_neg1,
                    },
                    wait_for=[evt],
                )

            n_exp_ax = ops.rule.mode_counts_by_axis[ax]
            w0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            w0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            if is_bih:
                w1_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                w1_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                v1_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                v1_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            else:
                w1_re = w1_im = v1_re = v1_im = None

            d_pos0 = cla.empty(
                queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
            )
            d_neg0 = cla.empty(
                queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
            )
            if is_bih:
                d_pos1: cla.Array | None = cla.empty(
                    queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                )
                d_neg1: cla.Array | None = cla.empty(
                    queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                )
            else:
                d_pos1 = d_neg1 = None

            cone_tuples = (
                (cone_pos, c_pos0_4d, c_pos1_4d, d_pos0, d_pos1, has_pos),
                (cone_neg, c_neg0_4d, c_neg1_4d, d_neg0, d_neg1, has_neg),
            )
            for cone_id, cr0, cr1, dr0, dr1, is_active in cone_tuples:
                if not is_active:
                    fill_arrs: list[cla.Array] = [dr0]
                    dr0.fill(0, queue=queue)
                    if is_bih and dr1 is not None:
                        dr1.fill(0, queue=queue)
                        fill_arrs.append(dr1)
                    evt = cl.enqueue_marker(
                        queue, wait_for=collect_events([evt], *fill_arrs)
                    )
                    continue

                # Step 1c: Zero-trig-loop Goertzel-Clenshaw azimuthal synthesis
                evt = launch_2d(
                    taylor_t2e_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_exp_ax,
                    n_b,
                    spec_3,
                    {
                        "c_ring": cr0,
                        "ring_of_mode": bdev.ring_of_mode_dev[ax],
                        "cos_phi": bdev.cos_phi_dev[ax],
                        "sin_phi": bdev.sin_phi_dev[ax],
                        "c2_mode": bdev.c2_mode_dev[ax],
                        "s2_mode": bdev.s2_mode_dev[ax],
                        "sgn2_mode": bdev.sgn2_mode_dev[ax],
                        "coef2_mode": bdev.coef2_mode_dev[ax],
                        "even_m_rev": bdev.even_m_rev_dev,
                        "odd_m_rev": bdev.odd_m_rev_dev,
                        "zero_m": bdev.zero_m_dev,
                        "w_re": w0_re,
                        "w_im": w0_im,
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        cr1 is not None and w1_re is not None and w1_im is not None
                    )
                    evt = launch_2d(
                        taylor_t2e_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        n_b,
                        spec_3,
                        {
                            "c_ring": cr1,
                            "ring_of_mode": bdev.ring_of_mode_dev[ax],
                            "cos_phi": bdev.cos_phi_dev[ax],
                            "sin_phi": bdev.sin_phi_dev[ax],
                            "c2_mode": bdev.c2_mode_dev[ax],
                            "s2_mode": bdev.s2_mode_dev[ax],
                            "sgn2_mode": bdev.sgn2_mode_dev[ax],
                            "coef2_mode": bdev.coef2_mode_dev[ax],
                            "even_m_rev": bdev.even_m_rev_dev,
                            "odd_m_rev": bdev.odd_m_rev_dev,
                            "zero_m": bdev.zero_m_dev,
                            "w_re": w1_re,
                            "w_im": w1_im,
                        },
                        wait_for=[evt],
                    )

                # Step 2: Separable E2E (with CGR99 merge-shift for 2nd-order)
                if is_bih:
                    assert (
                        w1_re is not None
                        and w1_im is not None
                        and v1_re is not None
                        and v1_im is not None
                    )
                    csr_c = plan_lv.direct_cones[cone_id]
                    assert (
                        csr_c.pair_sbox_rows is not None
                        and csr_c.pair_cid_rows is not None
                    )
                    evt = launch_2d(
                        taylor_e2e_biharmonic_sep_csr_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        n_b,
                        spec_3,
                        {
                            "w0_re": w0_re,
                            "w0_im": w0_im,
                            "w1_re": w1_re,
                            "w1_im": w1_im,
                            "f_dd_pow": bdev.f_dd_pow_dev[ax],
                            "dec_pow": bdev.dec_pow_dev[ax],
                            "u_re_pow": bdev.u_re_pow_dev[ax],
                            "u_im_pow": bdev.u_im_pow_dev[ax],
                            "v_re_pow": bdev.v_re_pow_dev[ax],
                            "v_im_pow": bdev.v_im_pow_dev[ax],
                            "cid_du_abs": bdev.cid_du_abs_dev[cone_id],
                            "cid_du_sgn": bdev.cid_du_sgn_dev[cone_id],
                            "cid_dv_abs": bdev.cid_dv_abs_dev[cone_id],
                            "cid_dv_sgn": bdev.cid_dv_sgn_dev[cone_id],
                            "cid_dd_idx": bdev.cid_dd3_dev[cone_id],
                            "pair_sbox": csr_c.pair_sbox_rows,
                            "pair_cid": csr_c.pair_cid_rows,
                            "v0_re": v0_re,
                            "v0_im": v0_im,
                            "v1_re": v1_re,
                            "v1_im": v1_im,
                        },
                        wait_for=[evt],
                    )
                else:
                    ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                    ms_y = plan_lv.merge_y[cone_id - 2] if 2 <= cone_id < 4 else None
                    if ms_z is not None:
                        u_re = cla.empty(
                            queue,
                            (ms_z.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        u_im = cla.empty(
                            queue,
                            (ms_z.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_re = cla.empty(
                            queue,
                            (ms_z.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_im = cla.empty(
                            queue,
                            (ms_z.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        evt = launch_2d(
                            taylor_e2e_merge_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            ms_z.n_src_slabs,
                            spec_3,
                            {
                                "w_re": w0_re,
                                "w_im": w0_im,
                                "slab_children": ms_z.src_children_dev,
                                "slab_valid": ms_z.src_valid_dev,
                                "sh_re": ms_z.merge_re_dev,
                                "sh_im": ms_z.merge_im_dev,
                                "u_re": u_re,
                                "u_im": u_im,
                            },
                            wait_for=[evt],
                        )
                        evt = _run_sep_e2e_csr(
                            queue,
                            u_re,
                            u_im,
                            bdev.dec_pow_dev[ax],
                            bdev.u_re_pow_dev[ax],
                            bdev.u_im_pow_dev[ax],
                            bdev.v_re_pow_dev[ax],
                            bdev.v_im_pow_dev[ax],
                            ms_z.slab_du_abs_dev,
                            ms_z.slab_du_sgn_dev,
                            ms_z.slab_dv_abs_dev,
                            ms_z.slab_dv_sgn_dev,
                            ms_z.slab_dd3_dev,
                            ms_z.slab_sbox_rows,
                            ms_z.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=self._use_fp16_e2e,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )
                        evt = launch_2d(
                            taylor_e2e_split_z_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "q_re": q_re,
                                "q_im": q_im,
                                "tgt_slab0": ms_z.tgt_slab0_dev,
                                "tgt_slab1": ms_z.tgt_slab1_dev,
                                "tgt_has1": ms_z.tgt_has1_dev,
                                "tgt_use_decay0": ms_z.tgt_use_decay0_dev,
                                "tgt_xy_id": ms_z.tgt_xy_id_dev,
                                "decay_one": ms_z.decay_one_dev,
                                "xy_re": ms_z.split_xy_re_dev,
                                "xy_im": ms_z.split_xy_im_dev,
                                "v_re": v0_re,
                                "v_im": v0_im,
                            },
                            wait_for=[evt],
                        )
                        del u_re, u_im, q_re, q_im
                    elif ms_y is not None:
                        u_re = cla.empty(
                            queue,
                            (ms_y.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        u_im = cla.empty(
                            queue,
                            (ms_y.n_src_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_re = cla.empty(
                            queue,
                            (ms_y.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        q_im = cla.empty(
                            queue,
                            (ms_y.n_tgt_slabs, n_exp_ax),
                            dtype=dt,
                            allocator=alloc,
                        )
                        evt = launch_2d(
                            taylor_e2e_merge_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            ms_y.n_src_slabs,
                            spec_3,
                            {
                                "w_re": w0_re,
                                "w_im": w0_im,
                                "slab_children": ms_y.src_children_dev,
                                "slab_valid": ms_y.src_valid_dev,
                                "sh_re": ms_y.merge_re_dev,
                                "sh_im": ms_y.merge_im_dev,
                                "u_re": u_re,
                                "u_im": u_im,
                            },
                            wait_for=[evt],
                        )
                        evt = _run_sep_e2e_csr(
                            queue,
                            u_re,
                            u_im,
                            bdev.dec_pow_dev[ax],
                            bdev.u_re_pow_dev[ax],
                            bdev.u_im_pow_dev[ax],
                            bdev.v_re_pow_dev[ax],
                            bdev.v_im_pow_dev[ax],
                            ms_y.slab_du_abs_dev,
                            ms_y.slab_du_sgn_dev,
                            ms_y.slab_dv_abs_dev,
                            ms_y.slab_dv_sgn_dev,
                            ms_y.slab_dd3_dev,
                            ms_y.slab_sbox_rows,
                            ms_y.slab_cid_rows,
                            q_re,
                            q_im,
                            use_fp16_storage=self._use_fp16_e2e,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )
                        evt = launch_2d(
                            taylor_e2e_split_y_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "q_re": q_re,
                                "q_im": q_im,
                                "tgt_slab": ms_y.tgt_slab_dev,
                                "tgt_x_id": ms_y.tgt_x_id_dev,
                                "x_re": ms_y.split_x_re_dev,
                                "x_im": ms_y.split_x_im_dev,
                                "v_re": v0_re,
                                "v_im": v0_im,
                            },
                            wait_for=[evt],
                        )
                        del u_re, u_im, q_re, q_im
                    else:
                        csr_c = plan_lv.direct_cones[cone_id]
                        assert (
                            csr_c.pair_sbox_rows is not None
                            and csr_c.pair_cid_rows is not None
                        )
                        evt = _run_sep_e2e_csr(
                            queue,
                            w0_re,
                            w0_im,
                            bdev.dec_pow_dev[ax],
                            bdev.u_re_pow_dev[ax],
                            bdev.u_im_pow_dev[ax],
                            bdev.v_re_pow_dev[ax],
                            bdev.v_im_pow_dev[ax],
                            bdev.cid_du_abs_dev[cone_id],
                            bdev.cid_du_sgn_dev[cone_id],
                            bdev.cid_dv_abs_dev[cone_id],
                            bdev.cid_dv_sgn_dev[cone_id],
                            bdev.cid_dd3_dev[cone_id],
                            csr_c.pair_sbox_rows,
                            csr_c.pair_cid_rows,
                            v0_re,
                            v0_im,
                            use_fp16_storage=self._use_fp16_e2e,
                            transform=tf,
                            allocator=alloc,
                            wait_for=[evt],
                        )

                # Step 3a: Single-launch Reinsch Goertzel-Clenshaw adjoint E2T
                evt = launch_2d(
                    taylor_e2t_azimuthal_rec_schedule,
                    queue,
                    tf,
                    n_jm,
                    n_b,
                    spec_3,
                    {
                        "v_re": v0_re,
                        "v_im": v0_im,
                        "ring_mode_rev_idx": bdev.ring_mode_rev_idx_dev[ax],
                        "ring_valid": bdev.ring_valid_dev[ax],
                        "jm_ring": bdev.jm_ring_dev,
                        "jm_is_odd": bdev.jm_is_odd_dev,
                        "reinsch_coeff": bdev.e2t_reinsch_coeff_dev[ax],
                        "reinsch_sgn": bdev.e2t_reinsch_sgn_dev[ax],
                        "cos_out_scale": bdev.e2t_cos_out_scale_dev[ax],
                        "sin_out_scale": bdev.e2t_sin_out_scale_dev[ax],
                        "d_out": dr0.reshape((n_b, 2, n_jm)),
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        v1_re is not None and v1_im is not None and dr1 is not None
                    )
                    evt = launch_2d(
                        taylor_e2t_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_jm,
                        n_b,
                        spec_3,
                        {
                            "v_re": v1_re,
                            "v_im": v1_im,
                            "ring_mode_rev_idx": bdev.ring_mode_rev_idx_dev[ax],
                            "ring_valid": bdev.ring_valid_dev[ax],
                            "jm_ring": bdev.jm_ring_dev,
                            "jm_is_odd": bdev.jm_is_odd_dev,
                            "reinsch_coeff": bdev.e2t_reinsch_coeff_dev[ax],
                            "reinsch_sgn": bdev.e2t_reinsch_sgn_dev[ax],
                            "cos_out_scale": bdev.e2t_cos_out_scale_dev[ax],
                            "sin_out_scale": bdev.e2t_sin_out_scale_dev[ax],
                            "d_out": dr1.reshape((n_b, 2, n_jm)),
                        },
                        wait_for=[evt],
                    )

            del w0_re, w0_im, v0_re, v0_im
            if is_bih:
                del w1_re, w1_im, v1_re, v1_im

            # Step 3b: Spherical Bessel radial E2T + orthogonal inverse swap
            post_v = bdev.post_val_dev_by_axis[ax]
            post_c = bdev.post_col_dev_by_axis[ax]
            if post_v is None or post_c is None:
                evt = launch_2d(
                    _e2t_bessel_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "d_pos": d_pos0,
                        "d_neg": d_neg0,
                        "w_e2t": bdev.e2t_w0_dev,
                        "ch_cs": bdev.e2t_cs_dev,
                        "ch_m": bdev.e2t_m_dev,
                        "pz_sgn": bdev.e2t_pz_sgn_dev,
                        "scale": g_scale,
                        "loc_out": loc_lev,
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        bdev.e2t_w1_dev is not None
                        and d_pos1 is not None
                        and d_neg1 is not None
                    )
                    evt = launch_2d(
                        _e2t_bessel_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "d_pos": d_pos1,
                            "d_neg": d_neg1,
                            "w_e2t": bdev.e2t_w1_dev,
                            "ch_cs": bdev.e2t_cs_dev,
                            "ch_m": bdev.e2t_m_dev,
                            "pz_sgn": bdev.e2t_pz_sgn_dev,
                            "scale": g_scale,
                            "loc_out": loc_lev,
                        },
                        wait_for=[evt],
                    )
            else:
                evt = launch_2d(
                    _e2t_bessel_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "d_pos": d_pos0,
                        "d_neg": d_neg0,
                        "w_e2t": bdev.e2t_w0_dev,
                        "ch_cs": bdev.e2t_cs_dev,
                        "ch_m": bdev.e2t_m_dev,
                        "pz_sgn": bdev.e2t_pz_sgn_dev,
                        "scale": g_scale,
                        "loc_out": loc_rot,
                    },
                    wait_for=[evt],
                )
                if is_bih:
                    assert (
                        bdev.e2t_w1_dev is not None
                        and d_pos1 is not None
                        and d_neg1 is not None
                    )
                    evt = launch_2d(
                        _e2t_bessel_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "d_pos": d_pos1,
                            "d_neg": d_neg1,
                            "w_e2t": bdev.e2t_w1_dev,
                            "ch_cs": bdev.e2t_cs_dev,
                            "ch_m": bdev.e2t_m_dev,
                            "pz_sgn": bdev.e2t_pz_sgn_dev,
                            "scale": g_scale,
                            "loc_out": loc_rot,
                        },
                        wait_for=[evt],
                    )
                evt = launch_2d(
                    _sparse_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": loc_rot,
                        "w_val": post_v,
                        "w_col": post_c,
                        "scale": one,
                        "out": loc_lev,
                    },
                    wait_for=[evt],
                )

            del d_pos0, d_neg0
            if is_bih:
                del d_pos1, d_neg1

        if (
            abs(ops.monopole_const) > 0.0
            and plan_lv.all_cousins_sbox_rows is not None
        ):
            const_sc = dt.type(
                ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
            )
            evt = launch_1d(
                taylor_biharmonic_monopole_csr_schedule,
                queue,
                tf,
                spec_3,
                {
                    "mpole": mp_lev,
                    "pair_sbox": plan_lv.all_cousins_sbox_rows,
                    "zero_mode": bdev.zero_mode_dev,
                    "const_scale": const_sc,
                    "loc": loc_lev,
                },
                wait_for=[evt],
            )

        del rot_tmp, loc_rot, c_pos0, c_neg0
        if is_bih:
            del c_pos1, c_neg1
        loc_lev.add_event(evt)
        return evt

    def _run_level_svd_m2l(
        self,
        plan_lv: LevelM2LPlan,
        mp_lev: Any,
        loc_lev: Any,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Execute universal 6-cone SVD M2L (real or split-complex Helmholtz)."""
        assert plan_lv.svd_ops is not None
        sdev = plan_lv.svd_ops
        queue = self.queue
        alloc = self._mem_pool
        tf = self.config.transform
        dt = self.work_dtype
        n_b = plan_lv.n_src_lev
        n_modes = (
            int(mp_lev.re.shape[1]) if self.is_complex else int(mp_lev.shape[1])
        )
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        one = dt.type(1.0)
        ext_sc = dt.type(sdev.extent_scale)
        is_cplx = self.is_complex

        evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
        rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        loc_rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        if is_cplx:
            rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
            loc_rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        else:
            rot_im = loc_rot_im = None

        mp_re = mp_lev.re if is_cplx else mp_lev
        mp_im = mp_lev.im if is_cplx else None
        lo_re = loc_lev.re if is_cplx else loc_lev
        lo_im = loc_lev.im if is_cplx else None

        for ax in range(self.dim):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            # Step 1a: Exact Cartesian axis swap into axis-pair frame
            if ax == 0:
                mf_re, mf_im = mp_re, mp_im
            else:
                sw_v = sdev.swap_z2y_val_dev if ax == 1 else sdev.swap_z2x_val_dev
                sw_c = sdev.swap_z2y_col_dev if ax == 1 else sdev.swap_z2x_col_dev
                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": mp_re,
                        "w_val": sw_v,
                        "w_col": sw_c,
                        "scale": one,
                        "out": rot_re,
                    },
                    wait_for=[evt],
                )
                if is_cplx:
                    assert mp_im is not None and rot_im is not None
                    evt = launch_2d(
                        _sparse_ow_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": mp_im,
                            "w_val": sw_v,
                            "w_col": sw_c,
                            "scale": one,
                            "out": rot_im,
                        },
                        wait_for=[evt],
                    )
                mf_re, mf_im = rot_re, rot_im

            cp_dev = sdev.cone_pair_dev[ax]
            rank = cp_dev.rank
            w_re = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
            v_re = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
            if is_cplx:
                w_im = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
                v_im = cla.empty(queue, (n_b, rank), dtype=dt, allocator=alloc)
            else:
                w_im = v_im = None

            if ax > 0:
                loc_rot_re.fill(0, queue=queue)
                if is_cplx and loc_rot_im is not None:
                    loc_rot_im.fill(0, queue=queue)
                evt = cl.enqueue_marker(
                    queue,
                    wait_for=collect_events(
                        [evt],
                        loc_rot_re,
                        *([loc_rot_im] if loc_rot_im is not None else ()),
                    ),
                )

            dst_re = lo_re if ax == 0 else loc_rot_re
            dst_im = lo_im if ax == 0 else loc_rot_im

            for cone_id, is_pos, is_active in (
                (cone_pos, True, has_pos),
                (cone_neg, False, has_neg),
            ):
                if not is_active:
                    continue
                csr_c = plan_lv.direct_cones[cone_id]
                assert (
                    csr_c.pair_sbox_rows is not None
                    and csr_c.pair_cid_rows is not None
                )
                vh_re = cp_dev.v_h_pos_re if is_pos else cp_dev.v_h_neg_re
                ut_re = cp_dev.u_t_pos_re if is_pos else cp_dev.u_t_neg_re

                if not is_cplx:
                    # Project: W = V^H @ M
                    evt = launch_2d(
                        _dense_ow_sched,
                        queue,
                        tf,
                        rank,
                        n_b,
                        spec_3,
                        {"inp": mf_re, "mat_t": vh_re, "scale": one, "out": w_re},
                        wait_for=[evt],
                    )
                    # M2L in compressed rank-r space (32 quadrant cores + parity
                    # signs)
                    evt = launch_2d(
                        taylor_svd_m2l_csr_schedule,
                        queue,
                        tf,
                        rank,
                        n_b,
                        spec_3,
                        {
                            "w_src": w_re,
                            "c_quad_t": cp_dev.c_quad_t_re,
                            "u_sx": cp_dev.u_sx_dev,
                            "u_sy": cp_dev.u_sy_dev,
                            "v_sx": cp_dev.v_sx_dev,
                            "v_sy": cp_dev.v_sy_dev,
                            "cid_qid": sdev.cid_qid_dev[cone_id],
                            "cid_fx": sdev.cid_fx_dev[cone_id],
                            "cid_fy": sdev.cid_fy_dev[cone_id],
                            "pair_sbox": csr_c.pair_sbox_rows,
                            "pair_cid": csr_c.pair_cid_rows,
                            "v_out": v_re,
                        },
                        wait_for=[evt],
                    )
                    # Lift: L += ext_scale * U @ V
                    evt = launch_2d(
                        _dense_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": v_re,
                            "mat_t": ut_re,
                            "scale": ext_sc,
                            "out": dst_re,
                        },
                        wait_for=[evt],
                    )
                else:
                    vh_im = cp_dev.v_h_pos_im if is_pos else cp_dev.v_h_neg_im
                    ut_im = cp_dev.u_t_pos_im if is_pos else cp_dev.u_t_neg_im
                    assert (
                        mf_im is not None
                        and w_im is not None
                        and v_im is not None
                        and dst_im is not None
                        and vh_im is not None
                        and ut_im is not None
                        and cp_dev.c_quad_t_im is not None
                    )
                    evt = launch_2d(
                        _dense_cplx_ow_sched,
                        queue,
                        tf,
                        rank,
                        n_b,
                        spec_3,
                        {
                            "inp_re": mf_re,
                            "inp_im": mf_im,
                            "mat_re_t": vh_re,
                            "mat_im_t": vh_im,
                            "scale": one,
                            "out_re": w_re,
                            "out_im": w_im,
                        },
                        wait_for=[evt],
                    )
                    evt = launch_2d(
                        taylor_svd_m2l_complex_csr_schedule,
                        queue,
                        tf,
                        rank,
                        n_b,
                        spec_3,
                        {
                            "w_re": w_re,
                            "w_im": w_im,
                            "c_re_t": cp_dev.c_quad_t_re,
                            "c_im_t": cp_dev.c_quad_t_im,
                            "u_sx": cp_dev.u_sx_dev,
                            "u_sy": cp_dev.u_sy_dev,
                            "v_sx": cp_dev.v_sx_dev,
                            "v_sy": cp_dev.v_sy_dev,
                            "cid_qid": sdev.cid_qid_dev[cone_id],
                            "cid_fx": sdev.cid_fx_dev[cone_id],
                            "cid_fy": sdev.cid_fy_dev[cone_id],
                            "pair_sbox": csr_c.pair_sbox_rows,
                            "pair_cid": csr_c.pair_cid_rows,
                            "v_re": v_re,
                            "v_im": v_im,
                        },
                        wait_for=[evt],
                    )
                    evt = launch_2d(
                        _dense_cplx_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp_re": v_re,
                            "inp_im": v_im,
                            "mat_re_t": ut_re,
                            "mat_im_t": ut_im,
                            "scale": ext_sc,
                            "out_re": dst_re,
                            "out_im": dst_im,
                        },
                        wait_for=[evt],
                    )

            del w_re, v_re
            if is_cplx:
                del w_im, v_im

            if ax > 0:
                sw_tv = (
                    sdev.swap_y2z_t_val_dev if ax == 1 else sdev.swap_x2z_t_val_dev
                )
                sw_tc = (
                    sdev.swap_y2z_t_col_dev if ax == 1 else sdev.swap_x2z_t_col_dev
                )
                evt = launch_2d(
                    _sparse_acc_sched,
                    queue,
                    tf,
                    n_modes,
                    n_b,
                    spec_3,
                    {
                        "inp": loc_rot_re,
                        "w_val": sw_tv,
                        "w_col": sw_tc,
                        "scale": one,
                        "out": lo_re,
                    },
                    wait_for=[evt],
                )
                if is_cplx:
                    assert loc_rot_im is not None and lo_im is not None
                    evt = launch_2d(
                        _sparse_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": loc_rot_im,
                            "w_val": sw_tv,
                            "w_col": sw_tc,
                            "scale": one,
                            "out": lo_im,
                        },
                        wait_for=[evt],
                    )

        del rot_re, loc_rot_re
        if is_cplx:
            del rot_im, loc_rot_im
            assert lo_im is not None
            lo_re.add_event(evt)
            lo_im.add_event(evt)
        else:
            lo_re.add_event(evt)
        return evt

    def multipole_to_local(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: Any,
    ) -> StageResult:
        """List 2 M2L: 6-cone ``monomial_exp`` or ``svd`` across all active
        levels."""
        _ = (target_or_target_parent_boxes, starts, lists)
        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_level_bessel_exp_m2l_native_c,
                run_taylor_level_monomial_exp_m2l_native_c,
                run_taylor_level_svd_m2l_native_c,
            )

            t_s = time.perf_counter()
            local_exps = self._stage_level_zeros("local")
            lstarts = (
                self.traversal._structural_host[
                    "level_start_target_or_target_parent_box_nrs"
                ]
                if level_start_target_or_target_parent_box_nrs
                is self.traversal.level_start_target_or_target_parent_box_nrs
                else np.asarray(
                    to_host(self.queue, level_start_target_or_target_parent_box_nrs),
                    dtype=np.int64,
                )
            )
            for lev in range(2, self.nlevels):
                if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                    continue
                plan_lv = self._get_m2l_level_plan(lev)
                if not plan_lv.has_work:
                    continue
                nm_lv = self.n_modes_for_level(lev)
                if plan_lv.bessel_ops is not None:
                    self._run_native_c_stage(
                        "m2l",
                        lev,
                        run_taylor_level_bessel_exp_m2l_native_c,
                        self.queue,
                        plan_lv,
                        mpole_exps[lev],
                        local_exps[lev],
                        dim=self.dim,
                        n_modes=nm_lv,
                        use_fp16_e2e=self._use_fp16_e2e,
                        scratch_pool=self._nc_scratch,
                    )
                elif self.m2l_mode == "monomial_exp":
                    if self.is_complex:
                        from volumential.fmm.taylor_m2l._helmholtz_exp import (
                            run_helmholtz_prop_m2l_native_c,
                        )

                        mp_c = mpole_exps[lev]
                        lo_c = local_exps[lev]
                        run_taylor_level_monomial_exp_m2l_native_c(
                            self.queue,
                            plan_lv,
                            mp_c.re,
                            lo_c.re,
                            dim=self.dim,
                            n_modes=nm_lv,
                            use_fp16_e2e=self._use_fp16_e2e,
                            scratch_pool=self._nc_scratch,
                        )
                        run_taylor_level_monomial_exp_m2l_native_c(
                            self.queue,
                            plan_lv,
                            mp_c.im,
                            lo_c.im,
                            dim=self.dim,
                            n_modes=nm_lv,
                            use_fp16_e2e=self._use_fp16_e2e,
                            scratch_pool=self._nc_scratch,
                        )
                        run_helmholtz_prop_m2l_native_c(
                            self.queue,
                            plan_lv,
                            mp_c.re,
                            mp_c.im,
                            lo_c.re,
                            lo_c.im,
                            dim=self.dim,
                            n_modes=nm_lv,
                            scratch_pool=self._nc_scratch,
                        )
                    else:
                        run_taylor_level_monomial_exp_m2l_native_c(
                            self.queue,
                            plan_lv,
                            mpole_exps[lev],
                            local_exps[lev],
                            dim=self.dim,
                            n_modes=nm_lv,
                            use_fp16_e2e=self._use_fp16_e2e,
                            scratch_pool=self._nc_scratch,
                        )
                else:
                    run_taylor_level_svd_m2l_native_c(
                        self.queue,
                        plan_lv,
                        mpole_exps[lev],
                        local_exps[lev],
                        dim=self.dim,
                        n_modes=nm_lv,
                        is_complex=self.is_complex,
                        scratch_pool=self._nc_scratch,
                    )
            return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

        t0 = cl.enqueue_marker(self.queue)
        local_exps = self.local_expansion_zeros()
        lstarts = np.asarray(
            to_host(self.queue, level_start_target_or_target_parent_box_nrs),
            dtype=np.int64,
        )

        evt = t0
        for lev in range(2, self.nlevels):
            if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                continue
            plan_lv = self._get_m2l_level_plan(lev)
            if not plan_lv.has_work:
                continue
            if plan_lv.bessel_ops is not None:
                evt = self._run_level_bessel_exp_m2l(
                    plan_lv, mpole_exps[lev], local_exps[lev], [evt]
                )
            elif self.m2l_mode == "monomial_exp":
                if self.is_complex:
                    from volumential.fmm.taylor_m2l._helmholtz_exp import (
                        run_helmholtz_prop_m2l_opencl,
                    )

                    mp_c = mpole_exps[lev]
                    lo_c = local_exps[lev]
                    evt = self._run_level_monomial_exp_m2l(
                        plan_lv, mp_c.re, lo_c.re, [evt]
                    )
                    evt = self._run_level_monomial_exp_m2l(
                        plan_lv, mp_c.im, lo_c.im, [evt]
                    )
                    evt = run_helmholtz_prop_m2l_opencl(
                        self.queue,
                        plan_lv,
                        mp_c.re,
                        mp_c.im,
                        lo_c.re,
                        lo_c.im,
                        dim=self.dim,
                        n_modes=self.n_modes_for_level(lev),
                        work_dtype=self.work_dtype,
                        transform=self.config.transform,
                        allocator=self._mem_pool,
                        wait_for=[evt],
                    )
                else:
                    evt = self._run_level_monomial_exp_m2l(
                        plan_lv, mpole_exps[lev], local_exps[lev], [evt]
                    )
            else:
                evt = self._run_level_svd_m2l(
                    plan_lv, mpole_exps[lev], local_exps[lev], [evt]
                )

        self._mem_pool.free_held()
        return local_exps, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    # --- Adaptive 2:1 List 3 (M2P) & List 4 (P2L) ---

    def unequal_lists_report(self) -> UnequalListsReport:
        """Return the route of List 3 and List 4 and the memory it holds."""
        return self._unequal_lists.report()

    def _unequal_level_modes(self, kind: int, level: int) -> LevelModes:
        """Describe the expansions of *level* to :class:`UnequalLists`."""
        pk = self.parsed_kernel
        b_l = self._root_extent * (0.5**level)
        # A homogeneous kernel has the matrices of the unit box on every level.
        extent = 1.0 if pk.is_homogeneous else b_l
        shared = pk.is_homogeneous and not self._has_varying_orders
        lev_b = 0 if shared else level
        if kind == 3:
            shared = shared and self._custom_pde_terms_adj_phys is None
            bas = self.source_basis_for_level(lev_b if shared else level)

            def modes(pts: np.ndarray) -> np.ndarray:
                return self._eval_taylor_m2p_kernel_mat(bas, pts, extent)
        else:
            bas = self.basis_for_level(lev_b)

            def modes(pts: np.ndarray) -> np.ndarray:
                return self._eval_taylor_p2l_kernel_mat(bas, pts, extent).T

        return LevelModes(
            key=0 if shared else level,
            scale=float(pk.extent_scale(b_l)) if pk.is_homogeneous else 1.0,
            n_modes=int(bas.n_modes),
            modes=modes,
        )

    def _unequal_node_index(self, kind: int, boxes: np.ndarray) -> np.ndarray:
        """Return the tree-order indices ``(box, node)`` of the leaves *boxes*."""
        return self._build_canonical_box_gidx(boxes, is_source=kind == 4)

    def _stored_unequal_lists_bytes(self) -> dict[str, Any]:
        """Return the sizes of the stored route for :class:`UnequalListsReport`."""
        l3 = list(self._list3_plan_cache.values())
        l4 = [p for p in self._list4_plan_cache.values() if p is not None]
        plans = [*l3, *(lp for p in l4 for _, lp in p.level_plans)]
        mats: dict[int, int] = {}
        idx = 0
        for p in plans:
            host = getattr(p, "_native_c_host", None)
            arrays = [p.case_mats_t_re_dev, p.case_mats_t_im_dev]
            index = [p.dst_idx_dev, p.box_gidx_dev]
            rows = [p.pair_sbox_rows, p.pair_case_rows, p.pair_scale_rows]
            if host is not None:
                arrays += [host.case_mats_t_re, host.case_mats_t_im]
                index += [host.dst_idx, host.box_gidx]
                rows += [host.pair_sbox_rows, host.pair_case_rows]
                rows += [host.pair_scale_rows]
            mats.update({id(a): int(a.nbytes) for a in arrays if a is not None})
            idx += sum(int(a.nbytes) for a in index if a is not None)
            idx += sum(int(r.values.nbytes) for r in rows)
        idx += sum(int(p.src_gidx_dev.nbytes) for p in l4)
        return {
            "n_pairs": (
                sum(int(p.n_pairs) for p in l3),
                sum(int(lp.n_pairs) for p in l4 for _, lp in p.level_plans),
            ),
            "n_matrices": (
                sum(int(p.case_mats_t_re_dev.shape[0]) for p in l3),
                sum(int(p.n_cases) for p in l4),
            ),
            "matrix_bytes": sum(mats.values()),
            "index_bytes": idx,
            "work_bytes": 0,
        }

    def _eval_taylor_m2p_kernel_mat(
        self,
        basis: (
            TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec
        ),
        w_pts: np.ndarray,
        box_extent: float,
    ) -> np.ndarray:
        """Build exact M2P matrix ``(N_pts, n_modes)`` from *basis* multipoles to
        *w_pts*.
        """
        if isinstance(basis, SO3BasisSpec):
            return eval_so3_m2p_kernel_mat(
                self.parsed_kernel, basis, w_pts, box_extent
            )
        if isinstance(basis, RecurrenceBasisSpec):
            return eval_recurrence_m2p_kernel_mat(
                self.parsed_kernel, basis, w_pts, box_extent
            )
        if isinstance(basis, LegendreBasisSpec):
            return eval_legendre_m2p_kernel_mat(
                self.parsed_kernel, basis, w_pts, box_extent
            )
        d = basis.dim
        f_arr = eval_kernel_taylor_derivatives(
            self.parsed_kernel, w_pts, basis.order, box_extent=box_extent
        )
        ci = np.asarray(basis.comp_ids, dtype=np.int32)
        degs = basis.degrees
        facts = np.array(
            [math.factorial(k) for k in range(basis.order + 1)], dtype=np.float64
        )
        fact_prod = facts[ci[:, 0]]
        for ax in range(1, d):
            fact_prod = fact_prod * facts[ci[:, ax]]
        mult = ((-1.0) ** degs) * (basis.rho**degs) * fact_prod * basis.b_norms
        idx_axes = tuple(ci[:, ax] for ax in range(d))
        return np.ascontiguousarray(
            f_arr[(*idx_axes, slice(None))].T * mult[None, :]
        )

    def _eval_taylor_p2l_kernel_mat(
        self,
        basis: (
            TaylorBasisSpec | LegendreBasisSpec | SO3BasisSpec | RecurrenceBasisSpec
        ),
        w_pts: np.ndarray,
        box_extent: float,
    ) -> np.ndarray:
        """Build exact P2L matrix ``(n_modes, N_pts)`` from *w_pts* sources to
        *basis* local.
        """
        if isinstance(basis, SO3BasisSpec):
            return eval_so3_p2l_kernel_mat(
                self.parsed_kernel, basis, w_pts, box_extent
            )
        if isinstance(basis, RecurrenceBasisSpec):
            return eval_recurrence_p2l_kernel_mat(
                self.parsed_kernel, basis, w_pts, box_extent
            )
        if isinstance(basis, LegendreBasisSpec):
            return eval_legendre_p2l_kernel_mat(
                self.parsed_kernel, basis, w_pts, box_extent
            )
        d = basis.dim
        f_arr = eval_kernel_taylor_derivatives(
            self.parsed_kernel, -w_pts, basis.order, box_extent=box_extent
        )
        ci = np.asarray(basis.comp_ids, dtype=np.int32)
        degs = basis.degrees
        facts = np.array(
            [math.factorial(k) for k in range(basis.order + 1)], dtype=np.float64
        )
        fact_prod = facts[ci[:, 0]]
        for ax in range(1, d):
            fact_prod = fact_prod * facts[ci[:, ax]]
        mult = (basis.rho**degs) * fact_prod * basis.b_norms
        idx_axes = tuple(ci[:, ax] for ax in range(d))
        return np.ascontiguousarray(f_arr[(*idx_axes, slice(None))] * mult[:, None])

    def _build_canonical_box_gidx(
        self, box_ids_host: np.ndarray, *, is_source: bool
    ) -> np.ndarray:
        """Build canonical ``(n_boxes, q^d)`` GL gather/scatter index table."""
        d = self.dim
        q = self.quad_order
        n_q = q**d
        box_starts_h = np.asarray(
            to_host(
                self.queue,
                self.tree.box_source_starts
                if is_source
                else self.tree.box_target_starts,
            ),
            dtype=np.int64,
        )
        box_centers_h = np.asarray(
            to_host(self.queue, self.tree.box_centers), dtype=np.float64
        )
        pts_h = np.asarray(
            [
                to_host(self.queue, c)
                for c in (self.tree.sources if is_source else self.tree.targets)
            ],
            dtype=np.float64,
        )
        levels_h = self.geometry.box_levels
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        strides = np.array([q ** (d - 1 - ax) for ax in range(d)], dtype=np.int64)

        n_b = int(box_ids_host.size)
        gidx = np.empty((n_b, n_q), dtype=np.int32)
        for idx_b, bid in enumerate(box_ids_host.tolist()):
            s0 = int(box_starts_h[bid])
            b_ext = self._root_extent * (0.5 ** int(levels_h[bid]))
            pts_rel = (
                pts_h[:, s0 : s0 + n_q] - box_centers_h[:, bid : bid + 1]
            ) / b_ext
            c_pos = sum(
                np.argmin(np.abs(pts_rel[ax, :, None] - xi_u[None, :]), axis=1)
                * strides[ax]
                for ax in range(d)
            )
            inv_p = np.empty(n_q, dtype=np.int32)
            inv_p[c_pos] = np.arange(s0, s0 + n_q, dtype=np.int32)
            gidx[idx_b] = inv_p
        return gidx

    def _build_list3_level_plan(
        self, src_lev: int, tboxes_lv: np.ndarray, info_lv: Any
    ) -> List34LevelPlan | None:
        """Build cached 2:1 adaptive List-3 M2P canonical-offset CSR plan."""
        if src_lev in self._list3_plan_cache:
            return self._list3_plan_cache[src_lev]
        if int(info_lv.count) == 0 or tboxes_lv.size == 0:
            return None

        d = self.dim
        starts_h = np.asarray(to_host(self.queue, info_lv.starts), dtype=np.int64)
        lists_h = np.asarray(to_host(self.queue, info_lv.lists), dtype=np.int32)
        coords = self.geometry.box_coords
        levels = self.geometry.box_levels
        src_lev_start = int(self._level_start_box_nrs[src_lev])
        b_s = self._root_extent * (0.5**src_lev)
        bas_s = self.source_basis_for_level(src_lev)

        q = self.quad_order
        xi_1d, _ = leggauss(q)
        xi_u = 0.5 * xi_1d
        grid_t = np.stack(
            [g.ravel() for g in np.meshgrid(*([xi_u] * d), indexing="ij")],
            axis=-1,
        )  # (n_q, d)

        case_map: dict[tuple[int, ...], int] = {}
        case_mats_list: list[np.ndarray] = []
        p_starts = np.zeros(int(tboxes_lv.size) + 1, dtype=np.int32)
        p_sbox: list[int] = []
        p_case: list[int] = []
        p_scale: list[float] = []

        for idx_t, tb in enumerate(tboxes_lv.tolist()):
            s0, s1 = int(starts_h[idx_t]), int(starts_h[idx_t + 1])
            lt = int(levels[tb])
            ct = coords[tb]
            for j in range(s0, s1):
                sb = int(lists_h[j])
                ls = int(levels[sb])
                delta = ls - lt
                cs = coords[sb]
                if delta >= 0:
                    scale_rel = float(1 << delta)
                    off_num = tuple(
                        int(
                            (2 * int(ct[a]) + 1) * (1 << delta)
                            - (2 * int(cs[a]) + 1)
                        )
                        for a in range(d)
                    )
                    center_rel = np.array(off_num, dtype=np.float64) * 0.5
                else:
                    scale_rel = 0.5 ** (-delta)
                    off_num = tuple(
                        int(
                            2 * int(ct[a])
                            + 1
                            - (1 << (-delta)) * (2 * int(cs[a]) + 1)
                        )
                        for a in range(d)
                    )
                    center_rel = np.array(off_num, dtype=np.float64) * (
                        0.5 * scale_rel
                    )
                ckey = (delta, *off_num)
                cid = case_map.get(ckey)
                if cid is None:
                    cid = len(case_mats_list)
                    case_map[ckey] = cid
                    w_pts = center_rel[None, :] + scale_rel * grid_t
                    m_mat = self._eval_taylor_m2p_kernel_mat(bas_s, w_pts, b_s)
                    case_mats_list.append(m_mat.T)
                p_sbox.append(sb - src_lev_start)
                p_case.append(cid)
                p_scale.append(1.0)
            p_starts[idx_t + 1] = len(p_sbox)

        if not p_sbox:
            return None

        mats_np = np.stack(case_mats_list, axis=0)
        tgt_gidx = self._build_canonical_box_gidx(tboxes_lv, is_source=False)
        dt = self.work_dtype
        starts_dev = cla.to_device(self.queue, p_starts)
        plan = List34LevelPlan(
            n_tgt_boxes=int(tboxes_lv.size),
            n_pairs=len(p_sbox),
            case_mats_t_re_dev=cla.to_device(
                self.queue, np.ascontiguousarray(np.real(mats_np), dtype=dt)
            ),
            case_mats_t_im_dev=(
                cla.to_device(
                    self.queue, np.ascontiguousarray(np.imag(mats_np), dtype=dt)
                )
                if self.is_complex
                else None
            ),
            pair_sbox_rows=Rows(
                cla.to_device(
                    self.queue, np.ascontiguousarray(p_sbox, dtype=np.int32)
                ),
                offsets=starts_dev,
            ),
            pair_case_rows=Rows(
                cla.to_device(
                    self.queue, np.ascontiguousarray(p_case, dtype=np.int32)
                ),
                offsets=starts_dev,
            ),
            pair_scale_rows=Rows(
                cla.to_device(self.queue, np.ascontiguousarray(p_scale, dtype=dt)),
                offsets=starts_dev,
            ),
            dst_idx_dev=cla.to_device(
                self.queue, np.arange(int(tboxes_lv.size), dtype=np.int32)
            ),
            box_gidx_dev=cla.to_device(self.queue, np.ascontiguousarray(tgt_gidx)),
        )
        self._list3_plan_cache[src_lev] = plan
        return plan

    def eval_multipoles(
        self,
        target_boxes_by_source_level: Any,
        from_sep_smaller_by_crit: Any,
        mpole_exps: Any,
    ) -> StageResult:
        """List 3 M2P: evaluate coarse multipoles at fine target leaves on
        device."""
        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_list3_level_native_c,
            )

            t_s = time.perf_counter()
            pot_re = self._pot_zeros("list3 re")
            pot_im = self._pot_zeros("list3 im") if self.is_complex else None
            n_q = self.quad_order**self.dim
            any_work = False
            sep_list = (
                from_sep_smaller_by_crit[0]
                if isinstance(from_sep_smaller_by_crit, (list, tuple))
                and from_sep_smaller_by_crit
                and isinstance(from_sep_smaller_by_crit[0], (list, tuple))
                else from_sep_smaller_by_crit
            )
            if self._unequal_lists.active and _any_pairs(sep_list):
                any_work = True
                self._unequal_lists.list3(
                    target_boxes_by_source_level,
                    sep_list,
                    _real_levels(mpole_exps, self.is_complex),
                    [pot_re] if pot_im is None else [pot_re, pot_im],
                )
                sep_list = []
            for src_lev in range(len(sep_list)):
                info_lv = sep_list[src_lev]
                if info_lv is None or int(getattr(info_lv, "count", 0)) == 0:
                    continue
                plan_l3 = self._list3_plan_cache.get(src_lev)
                if plan_l3 is None:
                    tboxes_lv = np.asarray(
                        to_host(self.queue, target_boxes_by_source_level[src_lev]),
                        dtype=np.int32,
                    )
                    plan_l3 = self._build_list3_level_plan(
                        src_lev, tboxes_lv, info_lv
                    )
                if plan_l3 is None:
                    continue
                any_work = True
                run_taylor_list3_level_native_c(
                    self.queue,
                    plan_l3,
                    mpole_exps[src_lev],
                    pot_re,
                    pot_im,
                    n_q=n_q,
                    is_complex=self.is_complex,
                    scratch_pool=self._nc_scratch,
                )
            self._last_stage_zero = not any_work
            if not any_work:
                return self.output_zeros(), None
            if self.is_complex:
                assert pot_im is not None
                out_h = np.ascontiguousarray(
                    pot_re.astype(np.float64) + 1j * pot_im.astype(np.float64),
                    dtype=self.dtype,
                )
            else:
                out_h = (
                    pot_re
                    if np.dtype(pot_re.dtype) == self.dtype
                    else np.ascontiguousarray(pot_re, dtype=self.dtype)
                )
            return obj_array_1d([out_h]), _HostTimingFuture(
                time.perf_counter() - t_s
            )

        t0 = cl.enqueue_marker(self.queue)
        pot_re = cla.zeros(
            self.queue,
            (int(self.tree.ntargets),),
            dtype=self.work_dtype,
            allocator=self._mem_pool,
        )
        pot_im = (
            cla.zeros(
                self.queue,
                (int(self.tree.ntargets),),
                dtype=self.work_dtype,
                allocator=self._mem_pool,
            )
            if self.is_complex
            else None
        )
        dt = self.work_dtype
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        spec_2 = (("T_val", dt), ("T_out", dt))
        n_q = self.quad_order**self.dim
        any_work = False
        evt = t0

        sep_list = (
            from_sep_smaller_by_crit[0]
            if isinstance(from_sep_smaller_by_crit, (list, tuple))
            and from_sep_smaller_by_crit
            and isinstance(from_sep_smaller_by_crit[0], (list, tuple))
            else from_sep_smaller_by_crit
        )

        if self._unequal_lists.active and _any_pairs(sep_list):
            any_work = True
            evt = self._unequal_lists.list3(
                target_boxes_by_source_level,
                sep_list,
                _real_levels(mpole_exps, self.is_complex),
                [pot_re] if pot_im is None else [pot_re, pot_im],
                wait_for=[t0],
            )
            sep_list = []

        for src_lev in range(len(sep_list)):
            info_lv = sep_list[src_lev]
            if info_lv is None or int(getattr(info_lv, "count", 0)) == 0:
                continue
            plan_l3 = self._list3_plan_cache.get(src_lev)
            if plan_l3 is None:
                tboxes_lv = np.asarray(
                    to_host(self.queue, target_boxes_by_source_level[src_lev]),
                    dtype=np.int32,
                )
                plan_l3 = self._build_list3_level_plan(src_lev, tboxes_lv, info_lv)
            if plan_l3 is None:
                continue
            assert plan_l3.box_gidx_dev is not None
            any_work = True
            y_re = cla.empty(
                self.queue,
                (plan_l3.n_tgt_boxes, n_q),
                dtype=dt,
                allocator=self._mem_pool,
            )
            if not self.is_complex:
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": mpole_exps[src_lev],
                        "case_mats_t": plan_l3.case_mats_t_re_dev,
                        "pair_sbox": plan_l3.pair_sbox_rows,
                        "pair_case": plan_l3.pair_case_rows,
                        "pair_scale": plan_l3.pair_scale_rows,
                        "dst_idx": plan_l3.dst_idx_dev,
                        "y_out": y_re,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    taylor_scatter_box_pot_schedule,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_2,
                    {
                        "y_box": y_re,
                        "box_gidx": plan_l3.box_gidx_dev,
                        "pot": pot_re,
                    },
                    wait_for=[evt],
                )
                del y_re
            else:
                assert pot_im is not None and plan_l3.case_mats_t_im_dev is not None
                y_im = cla.empty(
                    self.queue,
                    (plan_l3.n_tgt_boxes, n_q),
                    dtype=dt,
                    allocator=self._mem_pool,
                )
                tmp_re = cla.empty(
                    self.queue,
                    (plan_l3.n_tgt_boxes, n_q),
                    dtype=dt,
                    allocator=self._mem_pool,
                )
                mp_c: _SplitComplexLevel = mpole_exps[src_lev]
                # Real part: M_re * x_re - M_im * x_im
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": mp_c.re,
                        "case_mats_t": plan_l3.case_mats_t_re_dev,
                        "pair_sbox": plan_l3.pair_sbox_rows,
                        "pair_case": plan_l3.pair_case_rows,
                        "pair_scale": plan_l3.pair_scale_rows,
                        "dst_idx": plan_l3.dst_idx_dev,
                        "y_out": y_re,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": mp_c.im,
                        "case_mats_t": plan_l3.case_mats_t_im_dev,
                        "pair_sbox": plan_l3.pair_sbox_rows,
                        "pair_case": plan_l3.pair_case_rows,
                        "pair_scale": plan_l3.pair_scale_rows,
                        "dst_idx": plan_l3.dst_idx_dev,
                        "y_out": tmp_re,
                    },
                    wait_for=[evt],
                )
                y_re.add_event(evt)
                tmp_re.add_event(evt)
                y_re -= tmp_re
                evt = cl.enqueue_marker(
                    self.queue, wait_for=collect_events([evt], y_re)
                )
                # Imag part: M_re * x_im + M_im * x_re
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": mp_c.im,
                        "case_mats_t": plan_l3.case_mats_t_re_dev,
                        "pair_sbox": plan_l3.pair_sbox_rows,
                        "pair_case": plan_l3.pair_case_rows,
                        "pair_scale": plan_l3.pair_scale_rows,
                        "dst_idx": plan_l3.dst_idx_dev,
                        "y_out": y_im,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    _list34_acc_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": mp_c.re,
                        "case_mats_t": plan_l3.case_mats_t_im_dev,
                        "pair_sbox": plan_l3.pair_sbox_rows,
                        "pair_case": plan_l3.pair_case_rows,
                        "pair_scale": plan_l3.pair_scale_rows,
                        "dst_idx": plan_l3.dst_idx_dev,
                        "y_out": y_im,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    taylor_scatter_box_pot_schedule,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_2,
                    {
                        "y_box": y_re,
                        "box_gidx": plan_l3.box_gidx_dev,
                        "pot": pot_re,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    taylor_scatter_box_pot_schedule,
                    self.queue,
                    self.config.transform,
                    n_q,
                    plan_l3.n_tgt_boxes,
                    spec_2,
                    {
                        "y_box": y_im,
                        "box_gidx": plan_l3.box_gidx_dev,
                        "pot": pot_im,
                    },
                    wait_for=[evt],
                )
                del y_re, y_im, tmp_re

        self._last_stage_zero = not any_work
        if not any_work:
            return self.output_zeros(), None
        if self.is_complex:
            assert pot_im is not None
            evt.wait()
            comb = np.asarray(
                to_host(self.queue, pot_re), dtype=np.float64
            ) + 1j * np.asarray(to_host(self.queue, pot_im), dtype=np.float64)
            out_arr = cla.to_device(
                self.queue, np.ascontiguousarray(comb, dtype=self.dtype)
            )
        else:
            pot_re.add_event(evt)
            out_arr = (
                pot_re
                if np.dtype(pot_re.dtype) == self.dtype
                else pot_re.astype(self.dtype, queue=self.queue)
            )
        self._mem_pool.free_held()
        return obj_array_1d([out_arr]), SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    def _build_list4_device_plan(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
    ) -> List4DevicePlan | None:
        """Build cached device-CSR plan for 2:1 adaptive List-4 P2L."""
        starts_h = np.asarray(to_host(self.queue, starts), dtype=np.int64)
        if starts_h.size == 0 or int(starts_h[-1]) == 0:
            return None
        lists_h = np.asarray(to_host(self.queue, lists), dtype=np.int32)
        if lists_h.size == 0:
            return None

        totp_h = np.asarray(
            to_host(self.queue, target_or_target_parent_boxes), dtype=np.int32
        )
        lstarts_h = np.asarray(
            to_host(self.queue, level_start_target_or_target_parent_box_nrs),
            dtype=np.int64,
        )
        coords = self.geometry.box_coords
        levels = self.geometry.box_levels

        d = self.dim
        q = self.quad_order
        up_factor = (
            float(self.list4_upsampling)
            if self.list4_upsampling is not None
            else 1.0
        )
        q_up = list4_upsampled_q_order(q, up_factor)
        ref_nodes_up, u_nd = list4_upsampling_matrix(q, q_up, d)
        grid_up = np.ascontiguousarray(0.5 * ref_nodes_up.T, dtype=np.float64)

        uniq_sboxes, inv_s = np.unique(lists_h, return_inverse=True)
        src_gidx = self._build_canonical_box_gidx(uniq_sboxes, is_source=True)
        src_gidx_dev = cla.to_device(self.queue, np.ascontiguousarray(src_gidx))

        is_homogeneous = (
            self.parsed_kernel.is_homogeneous and not self._has_varying_orders
        )
        bas_unit = self.basis_for_level(0) if is_homogeneous else None

        case_map_shared: dict[tuple[int, ...], int] = {}
        case_mats_shared: list[np.ndarray] = []
        raw_levels: list[
            tuple[
                int,
                np.ndarray,
                np.ndarray,
                list[int],
                list[int],
                list[float],
                list[np.ndarray] | None,
            ]
        ] = []

        for lev in range(self.nlevels):
            t0_i, t1_i = int(lstarts_h[lev]), int(lstarts_h[lev + 1])
            if t0_i == t1_i:
                continue
            b_t = self._root_extent * (0.5**lev)
            eff_ext = 1.0 if self.parsed_kernel.is_homogeneous else b_t
            bas_eff = bas_unit if bas_unit is not None else self.basis_for_level(lev)
            lev_scale = (
                float(self.parsed_kernel.extent_scale(b_t))
                if self.parsed_kernel.is_homogeneous
                else 1.0
            )
            lev_key_id = 0 if is_homogeneous else lev
            lev_start = int(self._level_start_box_nrs[lev])

            case_map = {} if self._has_varying_orders else case_map_shared
            case_mats_list: list[np.ndarray] = (
                [] if self._has_varying_orders else case_mats_shared
            )

            dst_list: list[int] = []
            p_starts_list: list[int] = [0]
            p_sbox: list[int] = []
            p_case: list[int] = []
            p_scale: list[float] = []

            for idx_totp in range(t0_i, t1_i):
                p0, p1 = int(starts_h[idx_totp]), int(starts_h[idx_totp + 1])
                if p0 == p1:
                    continue
                tb = int(totp_h[idx_totp])
                ct = coords[tb]
                dst_list.append(tb - lev_start)
                for j in range(p0, p1):
                    sb = int(lists_h[j])
                    ls = int(levels[sb])
                    delta = lev - ls
                    cs = coords[sb]
                    if delta >= 0:
                        scale_rel = float(1 << delta)
                        off_num = tuple(
                            int(
                                (2 * int(cs[a]) + 1) * (1 << delta)
                                - (2 * int(ct[a]) + 1)
                            )
                            for a in range(d)
                        )
                        center_rel = np.array(off_num, dtype=np.float64) * 0.5
                    else:
                        scale_rel = 0.5 ** (-delta)
                        off_num = tuple(
                            int(
                                2 * int(cs[a])
                                + 1
                                - (1 << (-delta)) * (2 * int(ct[a]) + 1)
                            )
                            for a in range(d)
                        )
                        center_rel = np.array(off_num, dtype=np.float64) * (
                            0.5 * scale_rel
                        )
                    ckey = (delta, *off_num, lev_key_id)
                    cid = case_map.get(ckey)
                    if cid is None:
                        cid = len(case_mats_list)
                        case_map[ckey] = cid
                        w_pts = center_rel[None, :] + scale_rel * grid_up
                        p2l_up = self._eval_taylor_p2l_kernel_mat(
                            bas_eff, w_pts, eff_ext
                        )
                        case_mats_list.append((p2l_up @ u_nd).T)
                    p_sbox.append(int(inv_s[j]))
                    p_case.append(cid)
                    p_scale.append(lev_scale)
                p_starts_list.append(len(p_sbox))

            if p_sbox:
                raw_levels.append(
                    (
                        lev,
                        np.asarray(dst_list, dtype=np.int32),
                        np.asarray(p_starts_list, dtype=np.int32),
                        p_sbox,
                        p_case,
                        p_scale,
                        case_mats_list if self._has_varying_orders else None,
                    )
                )

        if not raw_levels:
            return None

        dt = self.work_dtype
        shared_re_dev: cla.Array | None = None
        shared_im_dev: cla.Array | None = None
        total_cases = 0
        if not self._has_varying_orders:
            mats_np = np.stack(case_mats_shared, axis=0)
            total_cases = len(case_mats_shared)
            shared_re_dev = cla.to_device(
                self.queue, np.ascontiguousarray(np.real(mats_np), dtype=dt)
            )
            shared_im_dev = (
                cla.to_device(
                    self.queue, np.ascontiguousarray(np.imag(mats_np), dtype=dt)
                )
                if self.is_complex
                else None
            )

        lev_plans: list[tuple[int, List34LevelPlan]] = []
        first_re_dev: cla.Array | None = shared_re_dev
        first_im_dev: cla.Array | None = shared_im_dev
        for (
            lev,
            dst_arr,
            st_arr,
            sb_list,
            cid_list,
            sc_list,
            lv_mats,
        ) in raw_levels:
            if lv_mats is not None:
                mats_lv = np.stack(lv_mats, axis=0)
                total_cases += len(lv_mats)
                c_re_dev = cla.to_device(
                    self.queue, np.ascontiguousarray(np.real(mats_lv), dtype=dt)
                )
                c_im_dev = (
                    cla.to_device(
                        self.queue, np.ascontiguousarray(np.imag(mats_lv), dtype=dt)
                    )
                    if self.is_complex
                    else None
                )
                if first_re_dev is None:
                    first_re_dev = c_re_dev
                    first_im_dev = c_im_dev
            else:
                assert shared_re_dev is not None
                c_re_dev = shared_re_dev
                c_im_dev = shared_im_dev
            st_dev = cla.to_device(self.queue, st_arr)
            lev_plans.append(
                (
                    lev,
                    List34LevelPlan(
                        n_tgt_boxes=int(dst_arr.size),
                        n_pairs=len(sb_list),
                        case_mats_t_re_dev=c_re_dev,
                        case_mats_t_im_dev=c_im_dev,
                        pair_sbox_rows=Rows(
                            cla.to_device(
                                self.queue,
                                np.ascontiguousarray(sb_list, dtype=np.int32),
                            ),
                            offsets=st_dev,
                        ),
                        pair_case_rows=Rows(
                            cla.to_device(
                                self.queue,
                                np.ascontiguousarray(cid_list, dtype=np.int32),
                            ),
                            offsets=st_dev,
                        ),
                        pair_scale_rows=Rows(
                            cla.to_device(
                                self.queue, np.ascontiguousarray(sc_list, dtype=dt)
                            ),
                            offsets=st_dev,
                        ),
                        dst_idx_dev=cla.to_device(self.queue, dst_arr),
                    ),
                )
            )

        assert first_re_dev is not None
        return List4DevicePlan(
            n_src_boxes=int(uniq_sboxes.size),
            n_cases=total_cases,
            src_gidx_dev=src_gidx_dev,
            case_mats_t_re_dev=first_re_dev,
            case_mats_t_im_dev=first_im_dev,
            level_plans=tuple(lev_plans),
        )

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """List 4 P2L: form coarse local expansions via cached device-CSR plan."""
        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_list4_native_c,
            )

            t_s = time.perf_counter()
            local_exps = self._stage_level_zeros("list4")
            n_lists = int(lists.size)
            if n_lists == 0:
                self._last_stage_zero = True
                return local_exps, None
            if self._unequal_lists.active:
                sw_re, sw_im = self._split_real_imag_host(src_weights[0])
                self._unequal_lists.list4(
                    target_or_target_parent_boxes,
                    starts,
                    lists,
                    [sw_re, sw_im] if self.is_complex else [sw_re],
                    _real_levels(local_exps, self.is_complex),
                )
                self._last_stage_zero = False
                return local_exps, _HostTimingFuture(time.perf_counter() - t_s)
            cache_key = (
                n_lists,
                int(starts.size),
                int(target_or_target_parent_boxes.size),
            )
            if cache_key not in self._list4_plan_cache:
                self._list4_plan_cache[cache_key] = self._build_list4_device_plan(
                    level_start_target_or_target_parent_box_nrs,
                    target_or_target_parent_boxes,
                    starts,
                    lists,
                )
            plan_l4 = self._list4_plan_cache[cache_key]
            if plan_l4 is None:
                self._last_stage_zero = True
                return local_exps, None
            sw_re, sw_im = self._split_real_imag_host(src_weights[0])
            run_taylor_list4_native_c(
                self.queue,
                plan_l4,
                sw_re,
                sw_im,
                local_exps,
                n_q=self.quad_order**self.dim,
                is_complex=self.is_complex,
                scratch_pool=self._nc_scratch,
            )
            self._last_stage_zero = False
            return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

        t0 = cl.enqueue_marker(self.queue)
        local_exps = self.local_expansion_zeros()
        n_lists = int(lists.size)
        if n_lists == 0:
            self._last_stage_zero = True
            return local_exps, None

        if self._unequal_lists.active:
            sw_re, sw_im = self._split_real_imag_dev(
                src_weights[0].with_queue(self.queue)
            )
            evt = self._unequal_lists.list4(
                target_or_target_parent_boxes,
                starts,
                lists,
                [sw_re, sw_im] if self.is_complex else [sw_re],
                _real_levels(local_exps, self.is_complex),
                wait_for=[t0, *sw_re.events],
            )
            self._last_stage_zero = False
            return local_exps, SumpyTimingFuture(
                self.queue,
                [],
                markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
            )

        cache_key = (
            n_lists,
            int(starts.size),
            int(target_or_target_parent_boxes.size),
        )
        if cache_key not in self._list4_plan_cache:
            self._list4_plan_cache[cache_key] = self._build_list4_device_plan(
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                starts,
                lists,
            )
        plan_l4 = self._list4_plan_cache[cache_key]
        if plan_l4 is None:
            self._last_stage_zero = True
            return local_exps, None

        dt = self.work_dtype
        n_q = self.quad_order**self.dim
        spec_2 = (("T_val", dt), ("T_out", dt))
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))

        sw_re, sw_im = self._split_real_imag_dev(
            src_weights[0].with_queue(self.queue)
        )
        x_src_re = cla.empty(
            self.queue,
            (plan_l4.n_src_boxes, n_q),
            dtype=dt,
            allocator=self._mem_pool,
        )
        evt = launch_2d(
            taylor_gather_box_weights_schedule,
            self.queue,
            self.config.transform,
            n_q,
            plan_l4.n_src_boxes,
            spec_2,
            {
                "src_weights": sw_re,
                "box_gidx": plan_l4.src_gidx_dev,
                "x_src": x_src_re,
            },
            wait_for=[t0],
        )
        if self.is_complex:
            assert sw_im is not None and plan_l4.case_mats_t_im_dev is not None
            x_src_im = cla.empty(
                self.queue,
                (plan_l4.n_src_boxes, n_q),
                dtype=dt,
                allocator=self._mem_pool,
            )
            evt = launch_2d(
                taylor_gather_box_weights_schedule,
                self.queue,
                self.config.transform,
                n_q,
                plan_l4.n_src_boxes,
                spec_2,
                {
                    "src_weights": sw_im,
                    "box_gidx": plan_l4.src_gidx_dev,
                    "x_src": x_src_im,
                },
                wait_for=[evt],
            )
        else:
            x_src_im = None

        for lev, plan_lv in plan_l4.level_plans:
            nm_lv = self.n_modes_for_level(lev)
            if not self.is_complex:
                evt = launch_2d(
                    _list34_acc_sched,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    plan_lv.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": x_src_re,
                        "case_mats_t": plan_lv.case_mats_t_re_dev,
                        "pair_sbox": plan_lv.pair_sbox_rows,
                        "pair_case": plan_lv.pair_case_rows,
                        "pair_scale": plan_lv.pair_scale_rows,
                        "dst_idx": plan_lv.dst_idx_dev,
                        "y_out": local_exps[lev],
                    },
                    wait_for=[evt],
                )
                local_exps[lev].add_event(evt)
            else:
                assert (
                    x_src_im is not None and plan_lv.case_mats_t_im_dev is not None
                )
                lo_c: _SplitComplexLevel = local_exps[lev]
                tmp_re = cla.zeros(
                    self.queue,
                    lo_c.re.shape,
                    dtype=dt,
                    allocator=self._mem_pool,
                )
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    plan_lv.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": x_src_re,
                        "case_mats_t": plan_lv.case_mats_t_re_dev,
                        "pair_sbox": plan_lv.pair_sbox_rows,
                        "pair_case": plan_lv.pair_case_rows,
                        "pair_scale": plan_lv.pair_scale_rows,
                        "dst_idx": plan_lv.dst_idx_dev,
                        "y_out": lo_c.re,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    plan_lv.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": x_src_im,
                        "case_mats_t": plan_lv.case_mats_t_im_dev,
                        "pair_sbox": plan_lv.pair_sbox_rows,
                        "pair_case": plan_lv.pair_case_rows,
                        "pair_scale": plan_lv.pair_scale_rows,
                        "dst_idx": plan_lv.dst_idx_dev,
                        "y_out": tmp_re,
                    },
                    wait_for=[evt],
                )
                lo_c.re.add_event(evt)
                tmp_re.add_event(evt)
                lo_c.re -= tmp_re
                evt = cl.enqueue_marker(
                    self.queue, wait_for=collect_events([evt], lo_c.re)
                )
                del tmp_re
                evt = launch_2d(
                    _list34_ow_sched,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    plan_lv.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": x_src_im,
                        "case_mats_t": plan_lv.case_mats_t_re_dev,
                        "pair_sbox": plan_lv.pair_sbox_rows,
                        "pair_case": plan_lv.pair_case_rows,
                        "pair_scale": plan_lv.pair_scale_rows,
                        "dst_idx": plan_lv.dst_idx_dev,
                        "y_out": lo_c.im,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    _list34_acc_sched,
                    self.queue,
                    self.config.transform,
                    nm_lv,
                    plan_lv.n_tgt_boxes,
                    spec_3,
                    {
                        "x_src": x_src_re,
                        "case_mats_t": plan_lv.case_mats_t_im_dev,
                        "pair_sbox": plan_lv.pair_sbox_rows,
                        "pair_case": plan_lv.pair_case_rows,
                        "pair_scale": plan_lv.pair_scale_rows,
                        "dst_idx": plan_lv.dst_idx_dev,
                        "y_out": lo_c.im,
                    },
                    wait_for=[evt],
                )
                lo_c.re.add_event(evt)
                lo_c.im.add_event(evt)

        del x_src_re
        if x_src_im is not None:
            del x_src_im
        self._mem_pool.free_held()
        self._last_stage_zero = False
        return local_exps, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    # --- Downward Pass: L2L + L2P ---

    def _run_l2l_general_host(
        self,
        hplan: LevelHierarchyPlan,
        loc_parent: np.ndarray,
        loc_child: np.ndarray,
    ) -> None:
        """Apply exact per-orthant general L2L on host arrays when mixed
        derivatives or convection break :math:`B_d` orthant parity."""
        t_by_oct = (
            hplan.t_l2l_by_oct_host
            if hplan.t_l2l_by_oct_host is not None
            else hplan.t_m2m_by_oct_host
        )
        assert (
            t_by_oct is not None
            and hplan.oct_parent_locs_host is not None
            and hplan.oct_child_locs_host is not None
        )
        for oct_id in range(self.n_orth):
            c_locs = hplan.oct_child_locs_host[oct_id]
            if c_locs.size == 0:
                continue
            p_locs = hplan.oct_parent_locs_host[oct_id]
            t_oct = t_by_oct[oct_id]
            loc_child[c_locs] += loc_parent[p_locs] @ t_oct

    def _run_l2l_real_array(
        self,
        hplan: LevelHierarchyPlan,
        loc_parent: cla.Array,
        loc_child: cla.Array,
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Apply 8x octant Walsh--Hadamard (or general per-orthant / RSR) L2L to
        one real array pair."""
        if hplan.use_rsr_m2m:
            from volumential.fmm.taylor_m2l._rsr_gpu import (
                can_run_rsr_cyclic_opencl,
                run_rsr_cyclic_l2l_opencl,
            )

            if can_run_rsr_cyclic_opencl(hplan.rsr_ops):
                return run_rsr_cyclic_l2l_opencl(
                    self.queue, hplan, loc_parent, loc_child, wait_for=list(wait_for)
                )
            cl.wait_for_events(list(wait_for))
            lp_h = np.asarray(to_host(self.queue, loc_parent), dtype=self.work_dtype)
            lc_h = np.asarray(
                to_host(self.queue, loc_child), dtype=self.work_dtype
            ).copy()
            if native_c_available():
                from volumential.fmm.taylor_m2l._native_c import (
                    run_taylor_rsr_l2l_native_c,
                )

                run_taylor_rsr_l2l_native_c(
                    self.queue, hplan, lp_h, lc_h, self._nc_scratch
                )
            else:
                apply_rsr_l2l_numpy(
                    hplan.rsr_ops,
                    lp_h,
                    np.asarray(to_host(self.queue, hplan.parent_local_ids_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_parent_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_oct_dev)),
                    np.asarray(to_host(self.queue, hplan.active_child_dst_dev)),
                    lc_h,
                )
            loc_child.set(np.ascontiguousarray(lc_h), queue=self.queue)
            return cl.enqueue_marker(self.queue)
        if hplan.use_general_m2m:
            cl.wait_for_events(list(wait_for))
            lp_h = np.asarray(to_host(self.queue, loc_parent), dtype=self.work_dtype)
            lc_h = np.asarray(
                to_host(self.queue, loc_child), dtype=self.work_dtype
            ).copy()
            self._run_l2l_general_host(hplan, lp_h, lc_h)
            loc_child.set(np.ascontiguousarray(lc_h), queue=self.queue)
            return cl.enqueue_marker(self.queue)
        dt = self.work_dtype
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        n_ch_m = int(loc_child.shape[1])
        wh_loc = cla.empty(
            self.queue,
            (hplan.n_parents, self.n_orth, n_ch_m),
            dtype=dt,
            allocator=self._mem_pool,
        )
        evt = launch_2d(
            taylor_l2l_apply_wh_schedule,
            self.queue,
            self.config.transform,
            n_ch_m,
            hplan.n_parents,
            spec_3,
            {
                "loc_parent": loc_parent,
                "src_parent": hplan.parent_local_ids_dev,
                "t_l2l_val": hplan.t_l2l_val_dev,
                "t_l2l_row": hplan.t_l2l_row_dev,
                "wh_loc": wh_loc,
            },
            wait_for=wait_for,
        )
        evt = launch_2d(
            taylor_octant_wh_backward_schedule,
            self.queue,
            self.config.transform,
            n_ch_m,
            hplan.n_active_children,
            spec_3,
            {
                "wh_loc": wh_loc,
                "wh_signs": self._wh_signs_dev,
                "child_parent_idx": hplan.active_child_parent_dev,
                "child_oct": hplan.active_child_oct_dev,
                "child_dst": hplan.active_child_dst_dev,
                "loc_child": loc_child,
            },
            wait_for=[evt],
        )
        loc_child.add_event(evt)
        del wh_loc
        return evt

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: Any,
    ) -> StageResult:
        """L2L: propagate parent local expansions downward via 8x Walsh--Hadamard
        butterfly.
        """
        _ = (
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
        )
        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import (
                run_taylor_l2l_native_c,
                run_taylor_rsr_l2l_native_c,
            )

            t_s = time.perf_counter()
            for parent_lev in range(2, self.nlevels - 1):
                hplan = self._get_hierarchy_plan(parent_lev)
                if hplan is None:
                    continue
                if hplan.use_rsr_m2m:
                    if self.is_complex:
                        run_taylor_rsr_l2l_native_c(
                            self.queue,
                            hplan,
                            cast(np.ndarray, local_exps[parent_lev].re),
                            cast(np.ndarray, local_exps[hplan.child_level].re),
                            self._nc_scratch,
                        )
                        run_taylor_rsr_l2l_native_c(
                            self.queue,
                            hplan,
                            cast(np.ndarray, local_exps[parent_lev].im),
                            cast(np.ndarray, local_exps[hplan.child_level].im),
                            self._nc_scratch,
                        )
                    else:
                        self._run_native_c_stage(
                            "l2l",
                            parent_lev,
                            run_taylor_rsr_l2l_native_c,
                            self.queue,
                            hplan,
                            local_exps[parent_lev],
                            local_exps[hplan.child_level],
                            self._nc_scratch,
                        )
                elif hplan.use_general_m2m:
                    if self.is_complex:
                        self._run_l2l_general_host(
                            hplan,
                            cast(np.ndarray, local_exps[parent_lev].re),
                            cast(np.ndarray, local_exps[hplan.child_level].re),
                        )
                        self._run_l2l_general_host(
                            hplan,
                            cast(np.ndarray, local_exps[parent_lev].im),
                            cast(np.ndarray, local_exps[hplan.child_level].im),
                        )
                    else:
                        self._run_l2l_general_host(
                            hplan,
                            local_exps[parent_lev],
                            local_exps[hplan.child_level],
                        )
                elif self.is_complex:
                    run_taylor_l2l_native_c(
                        self.queue,
                        hplan,
                        self._wh_signs_host,
                        cast(np.ndarray, local_exps[parent_lev].re),
                        cast(np.ndarray, local_exps[hplan.child_level].re),
                        self._nc_scratch,
                    )
                    run_taylor_l2l_native_c(
                        self.queue,
                        hplan,
                        self._wh_signs_host,
                        cast(np.ndarray, local_exps[parent_lev].im),
                        cast(np.ndarray, local_exps[hplan.child_level].im),
                        self._nc_scratch,
                    )
                else:
                    self._run_native_c_stage(
                        "l2l",
                        parent_lev,
                        run_taylor_l2l_native_c,
                        self.queue,
                        hplan,
                        self._wh_signs_host,
                        local_exps[parent_lev],
                        local_exps[hplan.child_level],
                        self._nc_scratch,
                    )
            return local_exps, _HostTimingFuture(time.perf_counter() - t_s)

        t0 = cl.enqueue_marker(self.queue)
        evt = t0
        for parent_lev in range(2, self.nlevels - 1):
            hplan = self._get_hierarchy_plan(parent_lev)
            if hplan is None:
                continue
            if self.is_complex:
                evt = self._run_l2l_real_array(
                    hplan,
                    local_exps[parent_lev].re,
                    local_exps[hplan.child_level].re,
                    [evt],
                )
                evt = self._run_l2l_real_array(
                    hplan,
                    local_exps[parent_lev].im,
                    local_exps[hplan.child_level].im,
                    [evt],
                )
            else:
                evt = self._run_l2l_real_array(
                    hplan,
                    local_exps[parent_lev],
                    local_exps[hplan.child_level],
                    [evt],
                )
        self._mem_pool.free_held()
        return local_exps, SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: Any,
    ) -> StageResult:
        """L2P: evaluate Cartesian Taylor local expansions at all target leaves."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and level_start_target_box_nrs
            is self.traversal.level_start_target_box_nrs
            and target_boxes is self.traversal.target_boxes
        ):
            return self._pde_conforming_engine.eval_locals(
                level_start_target_box_nrs,
                target_boxes,
                local_exps,
                out_pot=self._pde_accumulate_pot,
            )

        if self._use_native_c:
            from volumential.fmm.taylor_m2l._native_c import run_taylor_l2p_native_c

            t_s = time.perf_counter()
            pot_re = self._pot_zeros("far re")
            pot_im = self._pot_zeros("far im") if self.is_complex else None
            lstarts = (
                self.traversal._structural_host["level_start_target_box_nrs"]
                if level_start_target_box_nrs
                is self.traversal.level_start_target_box_nrs
                else np.asarray(
                    to_host(self.queue, level_start_target_box_nrs), dtype=np.int64
                )
            )
            tboxes = (
                self.traversal._structural_host["target_boxes"]
                if target_boxes is self.traversal.target_boxes
                else np.asarray(to_host(self.queue, target_boxes), dtype=np.int32)
            )
            for lev in range(self.nlevels):
                s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
                if s0 == s1:
                    continue
                lev_boxes = tboxes[s0:s1]
                gidx_h, dst_h, _, l2p_h = self._get_leaf_box_gather_and_mats_host(
                    lev, lev_boxes
                )
                l2p_t = self._leaf_mat_transposed("l2p", lev, l2p_h)
                if self.is_complex:
                    assert pot_im is not None
                    lo_ch: _SplitComplexLevel = local_exps[lev]
                    run_taylor_l2p_native_c(
                        cast(np.ndarray, lo_ch.re),
                        dst_h,
                        l2p_h,
                        gidx_h,
                        pot_re,
                        accumulate=False,
                        l2p_mat_t=l2p_t,
                        scratch_pool=self._nc_scratch,
                    )
                    run_taylor_l2p_native_c(
                        cast(np.ndarray, lo_ch.im),
                        dst_h,
                        l2p_h,
                        gidx_h,
                        pot_im,
                        accumulate=False,
                        l2p_mat_t=l2p_t,
                        scratch_pool=self._nc_scratch,
                    )
                else:
                    run_taylor_l2p_native_c(
                        local_exps[lev],
                        dst_h,
                        l2p_h,
                        gidx_h,
                        pot_re,
                        accumulate=False,
                        l2p_mat_t=l2p_t,
                        scratch_pool=self._nc_scratch,
                    )
            if self.is_complex:
                assert pot_im is not None
                out_h = np.ascontiguousarray(
                    pot_re.astype(np.float64) + 1j * pot_im.astype(np.float64),
                    dtype=self.dtype,
                )
                return obj_array_1d([out_h]), _HostTimingFuture(
                    time.perf_counter() - t_s
                )
            return obj_array_1d([pot_re]), _HostTimingFuture(
                time.perf_counter() - t_s
            )

        t0 = cl.enqueue_marker(self.queue)
        n_q = self.quad_order**self.dim
        dt = self.work_dtype
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        pot_re = cla.zeros(
            self.queue,
            (int(self.tree.ntargets),),
            dtype=dt,
            allocator=self._mem_pool,
        )
        pot_im = (
            cla.zeros(
                self.queue,
                (int(self.tree.ntargets),),
                dtype=dt,
                allocator=self._mem_pool,
            )
            if self.is_complex
            else None
        )

        lstarts = np.asarray(
            to_host(self.queue, level_start_target_box_nrs), dtype=np.int64
        )
        tboxes = np.asarray(to_host(self.queue, target_boxes), dtype=np.int32)
        evt = t0

        for lev in range(self.nlevels):
            s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
            if s0 == s1:
                continue
            lev_boxes = tboxes[s0:s1]
            gidx_dev, dst_dev, _, l2p_mat_dev = self._get_leaf_box_gather_and_mats(
                lev, lev_boxes
            )
            if self.is_complex:
                assert pot_im is not None
                lo_c: _SplitComplexLevel = local_exps[lev]
                evt = launch_2d(
                    _l2p_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    int(lev_boxes.size),
                    spec_3,
                    {
                        "loc": lo_c.re,
                        "src_idx": dst_dev,
                        "l2p_mat": l2p_mat_dev,
                        "box_gidx": gidx_dev,
                        "pot": pot_re,
                    },
                    wait_for=[evt],
                )
                evt = launch_2d(
                    _l2p_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    int(lev_boxes.size),
                    spec_3,
                    {
                        "loc": lo_c.im,
                        "src_idx": dst_dev,
                        "l2p_mat": l2p_mat_dev,
                        "box_gidx": gidx_dev,
                        "pot": pot_im,
                    },
                    wait_for=[evt],
                )
            else:
                evt = launch_2d(
                    _l2p_ow_sched,
                    self.queue,
                    self.config.transform,
                    n_q,
                    int(lev_boxes.size),
                    spec_3,
                    {
                        "loc": local_exps[lev],
                        "src_idx": dst_dev,
                        "l2p_mat": l2p_mat_dev,
                        "box_gidx": gidx_dev,
                        "pot": pot_re,
                    },
                    wait_for=[evt],
                )

        if self.is_complex:
            assert pot_im is not None
            evt.wait()
            comb = np.asarray(
                to_host(self.queue, pot_re), dtype=np.float64
            ) + 1j * np.asarray(to_host(self.queue, pot_im), dtype=np.float64)
            pot_out = cla.to_device(
                self.queue, np.ascontiguousarray(comb, dtype=self.dtype)
            )
            del pot_re, pot_im
            return obj_array_1d([pot_out]), SumpyTimingFuture(
                self.queue, [], markers=(t0, cl.enqueue_marker(self.queue))
            )

        pot_re.add_event(evt)
        return obj_array_1d([pot_re]), SumpyTimingFuture(
            self.queue,
            [],
            markers=(t0, cl.enqueue_marker(self.queue, wait_for=[evt])),
        )

    # --- High-level end-to-end solve ---

    def solve(
        self,
        src_weights: FMMArray,
        src_func: FMMArray,
        *,
        timing_data: dict[str, Any] | None = None,
        memory_stats: dict[str, Any] | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        check_finite: bool = False,
        canonical_src_weights: bool = False,
    ) -> FMMArray:
        """Evaluate the 3D volume potential via Wave-9c native traversal + Wave-11
        Taylor M2L.
        """
        global_scale = 1.0
        if self.work_dtype == np.dtype(np.float32):
            from volumential._runtime.precision import compute_linear_rescale_factor

            def _as_host_list(val: Any) -> list[np.ndarray]:
                if isinstance(val, np.ndarray) and val.dtype == object:
                    return [np.asarray(to_host(self.queue, x)) for x in val]
                if isinstance(val, (list, tuple)):
                    return [np.asarray(to_host(self.queue, x)) for x in val]
                return [np.asarray(to_host(self.queue, val))]

            def _scale_field(val: Any, factor: float) -> Any:
                if isinstance(val, np.ndarray) and val.dtype == object:
                    return obj_array_1d([_scale_field(x, factor) for x in val])
                if isinstance(val, (list, tuple)):
                    return type(val)(_scale_field(x, factor) for x in val)
                if isinstance(val, cla.Array):
                    return cla.to_device(
                        self.queue,
                        np.ascontiguousarray(
                            np.asarray(to_host(self.queue, val), dtype=self.dtype)
                            * factor
                        ),
                    )
                return np.ascontiguousarray(
                    np.asarray(val, dtype=self.dtype) * factor
                )

            host_inputs = _as_host_list(src_weights)
            if src_func is not src_weights:
                host_inputs.extend(_as_host_list(src_func))
            if any(np.dtype(a.dtype).itemsize > 4 for a in host_inputs):
                global_scale = compute_linear_rescale_factor(host_inputs)
            if global_scale != 1.0:
                inv_scale = 1.0 / global_scale
                same_obj = src_func is src_weights
                src_weights = _scale_field(src_weights, inv_scale)
                src_func = (
                    src_weights if same_obj else _scale_field(src_func, inv_scale)
                )

        if list1_only or self.native_plan.out_of_core:
            # Nothing is kept here, but a second thread has to wait.
            with self._solver_calls.solving(keep=False):
                out = drive_native_fmm(
                    self.native_plan,
                    self,
                    src_weights,
                    src_func,
                    traversal_mode=self.native_plan.requested_mode,
                    out_of_core=self.native_plan.out_of_core,
                    timing_data=timing_data,
                    memory_stats=memory_stats,
                    reorder_sources=reorder_sources,
                    reorder_potentials=reorder_potentials,
                    list1_only=list1_only,
                    exclude_list1=exclude_list1,
                    check_finite=check_finite,
                    canonical_src_weights=canonical_src_weights,
                    transform=self.config.transform,
                )
            if global_scale != 1.0:
                out = _scale_field(out, global_scale)
            return out

        with self._solver_calls.solving():
            result = self._solve_in_memory(
                src_weights,
                src_func,
                timing_data=timing_data,
                memory_stats=memory_stats,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                exclude_list1=exclude_list1,
                check_finite=check_finite,
                canonical_src_weights=canonical_src_weights,
            )
            out = self._solver_calls.release(result)
            if global_scale != 1.0:
                out = _scale_field(out, global_scale)
            return out

    def _solve_in_memory(
        self,
        src_weights: FMMArray,
        src_func: FMMArray,
        *,
        timing_data: dict[str, Any] | None,
        memory_stats: dict[str, Any] | None,
        reorder_sources: bool,
        reorder_potentials: bool,
        exclude_list1: bool,
        check_finite: bool,
        canonical_src_weights: bool,
    ) -> FMMArray:
        """Run the stages of :meth:`solve` in one pass."""
        from volumential.fmm import driver as _fmm_driver
        from volumential.fmm.driver import (
            _add_obj_arrays,
            _consume_stage_zero,
            _normalize_source_fields,
        )
        from volumential.fmm.native_driver import (
            _execute_native_list1,
            _execute_native_list3,
            _execute_native_list4,
            _populate_memory_stats,
        )

        adapter = self.traversal
        recorder = _fmm_driver.TimingRecorder()
        sw = _normalize_source_fields(
            src_weights,
            self.dtype,
            expected_length=int(self.tree.nsources),
            field_name="src_weights",
        )
        sf = _normalize_source_fields(
            src_func,
            self.dtype,
            expected_length=int(self.tree.nsources),
            field_name="src_func",
        )
        self.validate_source_fields(len(sw), list1_only=False)
        _, sw, sf, _ = self.prepare_driver_inputs(adapter, sw, sf, self.queue)
        if reorder_sources:
            for i in range(len(sw)):
                sw[i] = self.reorder_sources(sw[i])
                sf[i] = self.reorder_sources(sf[i])

        env_cf = os.environ.get("VOLUMENTIAL_CHECK_FINITE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        eff_check_finite = bool(check_finite) or env_cf

        with self.fmm_pass_context(
            direct_evaluation=False,
            list1_only=False,
            n_fields=len(sw),
            check_finite=eff_check_finite,
            canonical_src_weights=canonical_src_weights,
        ):
            mpole_exps, fut = self.form_multipoles(
                adapter.level_start_source_box_nrs, adapter.source_boxes, sw
            )
            recorder.add("form_multipoles", fut)

            mpole_exps, fut = self.coarsen_multipoles(
                adapter.level_start_source_parent_box_nrs,
                adapter.source_parent_boxes,
                mpole_exps,
            )
            recorder.add("coarsen_multipoles", fut)

            potentials, fut, _, ooc_stats = _execute_native_list1(
                self.native_plan,
                self,
                sf,
                actx=None,
                queue=self.queue,
                boxtree_style=False,
                check_finite=eff_check_finite,
                exclude_list1=exclude_list1,
                list1_only=False,
            )
            self.native_plan.last_ooc_stats = ooc_stats
            if fut is not None:
                recorder.add("eval_direct", fut)

            local_exps, fut = self.multipole_to_local(
                adapter.level_start_target_or_target_parent_box_nrs,
                adapter.target_or_target_parent_boxes,
                None,
                None,
                mpole_exps,
            )
            recorder.add("multipole_to_local", fut)

            if self._use_native_c:
                if not self._nc_l3_inputs_built:
                    from volumential.fmm.native_driver import (
                        _build_list3_by_level_host,
                    )

                    l3_t, l3_s = self.native_plan.traversal_plan.query_list3_pairs(
                        queue=None
                    )
                    if l3_t.size > 0:
                        self._nc_l3_inputs_cache = _build_list3_by_level_host(
                            l3_t,
                            l3_s,
                            adapter._structural_host["target_boxes"],
                            self.geometry.box_levels,
                            self.geometry.n_boxes,
                            adapter.nlevels,
                        )
                    else:
                        self._nc_l3_inputs_cache = None
                    self._nc_l3_inputs_built = True
                if self._nc_l3_inputs_cache is not None:
                    tb_h, inf_h = self._nc_l3_inputs_cache
                    mpole_res, fut = self.eval_multipoles(tb_h, inf_h, mpole_exps)
                else:
                    mpole_res, fut = None, None
                    self._last_stage_zero = True
            else:
                mpole_res, fut, _ = _execute_native_list3(
                    self.native_plan,
                    self,
                    mpole_exps,
                    actx=None,
                    boxtree_style=False,
                )
            del mpole_exps
            if fut is not None:
                recorder.add("eval_multipoles", fut)
            if not _consume_stage_zero(self) and mpole_res is not None:
                potentials = _add_obj_arrays(
                    potentials,
                    mpole_res,
                    inplace=True,
                    empty=self._solver_calls.empty,
                )
            del mpole_res

            if self._use_native_c:
                if not self._nc_l4_inputs_built:
                    from volumential._runtime.traversal import _pairs_to_csr

                    l4_t, l4_s = self.native_plan.traversal_plan.query_list4_pairs(
                        queue=None
                    )
                    if l4_t.size > 0:
                        totp_h = adapter._structural_host[
                            "target_or_target_parent_boxes"
                        ]
                        _, st_h, ls_h = _pairs_to_csr(totp_h, l4_t, l4_s)
                        self._nc_l4_inputs_cache = (st_h, ls_h)
                    else:
                        self._nc_l4_inputs_cache = None
                    self._nc_l4_inputs_built = True
                if self._nc_l4_inputs_cache is not None:
                    st_h, ls_h = self._nc_l4_inputs_cache
                    local_res, fut = self.form_locals(
                        adapter.level_start_target_or_target_parent_box_nrs,
                        adapter.target_or_target_parent_boxes,
                        st_h,
                        ls_h,
                        sw,
                    )
                else:
                    local_res, fut = None, None
                    self._last_stage_zero = True
            else:
                local_res, fut, _ = _execute_native_list4(
                    self.native_plan, self, sw, actx=None, boxtree_style=False
                )
            if fut is not None:
                recorder.add("form_locals", fut)
            if not _consume_stage_zero(self) and local_res is not None:
                for lev in range(self.nlevels):
                    local_exps[lev] += local_res[lev]
            del local_res

            local_exps, fut = self.refine_locals(
                adapter.level_start_target_or_target_parent_box_nrs,
                adapter.target_or_target_parent_boxes,
                local_exps,
            )
            recorder.add("refine_locals", fut)

            acc_inplace = bool(self._pde_driver_pass_active)
            if acc_inplace:
                self._pde_accumulate_pot = potentials
            try:
                local_pot, fut = self.eval_locals(
                    adapter.level_start_target_box_nrs,
                    adapter.target_boxes,
                    local_exps,
                )
            finally:
                if acc_inplace:
                    self._pde_accumulate_pot = None
            del local_exps
            recorder.add("eval_locals", fut)
            if local_pot is not potentials:
                potentials = _add_obj_arrays(
                    potentials,
                    local_pot,
                    inplace=True,
                    empty=self._solver_calls.empty,
                )
            del local_pot

        result = (
            self.reorder_potentials(potentials) if reorder_potentials else potentials
        )
        result = self.finalize_potentials(result)
        if timing_data is not None:
            timing_data.update(recorder.summarize())
        if memory_stats is not None:
            _populate_memory_stats(memory_stats, self.native_plan)
            memory_stats["taylor_m2l"] = self.memory_metrics()
            memory_stats["precision"] = self.precision_report.to_dict()
        return result

    def solve_batch(
        self,
        src_weights_batch: Any,
        src_func_batch: Any,
        *,
        rhs_axis: int = 0,
        timing_data: dict[str, Any] | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        max_k_chunk: int | None = None,
    ) -> np.ndarray:
        """Evaluate ``K`` simultaneous RHS densities reusing M2L & List-1 tables.

        On ``backend="loopty-c"``, executes the dedicated batched AVX-512
        Native-C pipeline with trailing unit-stride batch axis ``(..., K)``
        and zero OpenCL launches. On ``backend="opencl"``, falls back cleanly
        to per-RHS :meth:`solve` calls.

        Parameters
        ----------
        src_weights_batch:
            Weighted source densities of shape ``(K, n_pts)`` (``rhs_axis=0``)
            or ``(n_pts, K)`` (``rhs_axis=-1``).
        src_func_batch:
            Unweighted source densities matching *src_weights_batch*.
        rhs_axis:
            Batch axis (``0`` for ``(K, n_pts)`` or ``-1`` for ``(n_pts, K)``).
        timing_data:
            Optional dictionary populated with stage timings in seconds.
        reorder_sources:
            Whether inputs are in user source order.
        reorder_potentials:
            Whether to reorder output potentials back to user target order.
        list1_only:
            If ``True``, evaluate only the List-1 near-field interaction.
        exclude_list1:
            If ``True``, evaluate only the far-field interaction.
        max_k_chunk:
            Optional cap on simultaneous RHS columns per Native-C pass.

        Returns
        -------
        numpy.ndarray
            Potentials matching the input batch shape and ``self.dtype``.
        """
        if self._use_native_c and not self.native_plan.out_of_core:
            from volumential.fmm.taylor_m2l._batch_native_c import (
                run_taylor_solve_batch_native_c,
            )

            with self._solver_calls.solving():
                return run_taylor_solve_batch_native_c(
                    self,
                    src_weights_batch,
                    src_func_batch,
                    rhs_axis=rhs_axis,
                    timing_data=timing_data,
                    reorder_sources=reorder_sources,
                    reorder_potentials=reorder_potentials,
                    list1_only=list1_only,
                    exclude_list1=exclude_list1,
                    max_k_chunk=max_k_chunk,
                )

        sw_h = np.asarray(to_host(self.queue, src_weights_batch))
        sf_h = np.asarray(to_host(self.queue, src_func_batch))
        if sw_h.ndim != 2 or sf_h.ndim != 2 or sw_h.shape != sf_h.shape:
            raise ValueError(
                "solve_batch expects 2D src_weights_batch and src_func_batch "
                f"of matching shape, got {sw_h.shape} and {sf_h.shape}"
            )
        if rhs_axis not in (0, -1, 1):
            raise ValueError(f"rhs_axis must be 0 or -1, got {rhs_axis!r}")
        trailing = rhs_axis != 0
        n_rhs = int(sw_h.shape[1] if trailing else sw_h.shape[0])
        n_pts = int(sw_h.shape[0] if trailing else sw_h.shape[1])
        out = np.empty(
            (n_pts, n_rhs) if trailing else (n_rhs, n_pts), dtype=self.dtype
        )
        stage_totals: dict[str, float] | None = (
            {} if timing_data is not None else None
        )
        for k_i in range(n_rhs):
            sw_k = np.ascontiguousarray(sw_h[:, k_i] if trailing else sw_h[k_i])
            sf_k = np.ascontiguousarray(sf_h[:, k_i] if trailing else sf_h[k_i])
            td_k: dict[str, Any] | None = {} if stage_totals is not None else None
            res_k = self.solve(
                sw_k,
                sf_k,
                timing_data=td_k,
                reorder_sources=reorder_sources,
                reorder_potentials=reorder_potentials,
                list1_only=list1_only,
                exclude_list1=exclude_list1,
            )
            val_k = (
                res_k[0]
                if isinstance(res_k, np.ndarray) and res_k.dtype == object
                else res_k
            )
            arr_k = np.asarray(to_host(self.queue, val_k), dtype=self.dtype)
            if trailing:
                out[:, k_i] = arr_k
            else:
                out[k_i, :] = arr_k
            if stage_totals is not None and td_k is not None:
                for st_name, st_val in td_k.items():
                    if isinstance(st_val, dict) and "wall_elapsed" in st_val:
                        v = float(st_val["wall_elapsed"])
                    elif isinstance(st_val, (int, float)):
                        v = float(st_val)
                    else:
                        continue
                    stage_totals[st_name] = stage_totals.get(st_name, 0.0) + v
        if timing_data is not None and stage_totals is not None:
            timing_data.update(stage_totals)
        return out

    def eval_batch(
        self,
        src_weights_batch: Any,
        src_func_batch: Any,
        *,
        rhs_axis: int = 0,
        timing_data: dict[str, Any] | None = None,
        reorder_sources: bool = True,
        reorder_potentials: bool = True,
        list1_only: bool = False,
        exclude_list1: bool = False,
        max_k_chunk: int | None = None,
    ) -> np.ndarray:
        """Alias for :meth:`solve_batch`."""
        return self.solve_batch(
            src_weights_batch,
            src_func_batch,
            rhs_axis=rhs_axis,
            timing_data=timing_data,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=list1_only,
            exclude_list1=exclude_list1,
            max_k_chunk=max_k_chunk,
        )


def make_taylor_m2l_solver(
    queue: cl.CommandQueue,
    tree_or_plan: NativeFMMPlan | NativeTraversalAdapter | Any,
    *,
    quad_order: int,
    near_field_table: Any = None,
    tol: float = 1e-9,
    order: int | None = None,
    m2l_mode: str = "auto",
    precision: str = "auto",
    precision_policy: PrecisionPolicy | None = None,
    transform: str = "auto",
    use_merge_shift: bool = True,
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto",
    traversal_mode: str = "auto",
    list4_upsampling: float | None = None,
    kernel: Any = None,
    kernel_type: str = "laplace",
    kappa: float = 0.0,
    helmholtz_k: float = 0.0,
    dtype: Any = np.float64,
    kernel_extra_kwargs: dict | None = None,
    list1_extra_kwargs: dict | None = None,
    backend: str = "opencl",
    use_native_c: bool = False,
    basis: str = "auto",
    order_by_level: dict | Sequence[int] | Literal["auto"] | None = None,
    pde_terms: dict | None = None,
    pde_expr: Any = None,
    pde_diff_vars: Sequence[Any] | None = None,
    pde_params: dict | None = None,
    m2m_mode: str = "auto",
    unequal_lists: str = "auto",
) -> TaylorM2LFarFieldEngine:
    """Factory creating a ready-to-solve :class:`TaylorM2LFarFieldEngine`.

    Without a *near_field_table* the solver has no List 1 part, whatever
    *pde_conforming* says, and a solve that does not pass ``exclude_list1=True``
    warns with ``MissingNearFieldWarning``, a :class:`RuntimeWarning`.
    """
    cfg = TaylorM2LConfig(
        tol=tol,
        order=order,
        m2l_mode=m2l_mode,
        precision=precision,
        precision_policy=precision_policy,
        transform=transform,
        use_merge_shift=use_merge_shift,
        pde_conforming=pde_conforming,
        traversal_mode=traversal_mode,
        list4_upsampling=list4_upsampling,
        kernel_type=kernel_type,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        backend=cast(CPUBackend, backend),
        use_native_c=use_native_c,
        basis=basis,
        order_by_level=order_by_level,
        pde_terms=pde_terms,
        pde_expr=pde_expr,
        pde_diff_vars=pde_diff_vars,
        pde_params=pde_params,
        m2m_mode=m2m_mode,
        unequal_lists=unequal_lists,
    )
    return TaylorM2LFarFieldEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        near_field_table=near_field_table,
        config=cfg,
        dtype=dtype,
        kernel=kernel,
        kernel_extra_kwargs=kernel_extra_kwargs,
        list1_extra_kwargs=list1_extra_kwargs,
    )


__all__ = [
    "TaylorM2LConfig",
    "TaylorM2LFarFieldEngine",
    "TaylorM2LPDEConformingEngine",
    "make_taylor_m2l_solver",
]
