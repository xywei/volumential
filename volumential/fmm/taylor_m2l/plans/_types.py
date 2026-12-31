# SPDX-License-Identifier: MIT
"""Dataclass plans, device-operator containers, and separable offset LUT encoding."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla

    type _CLArr = cla.Array
else:
    try:
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cla = None


@dataclass
class DirectConeCSR:
    """Direct per-cone CSR List-2 cousin interaction list for one level."""

    n_pairs: int
    pair_sbox_rows: Rows | None
    pair_cid_rows: Rows | None


class MergeShiftZPlan(SimpleNamespace):
    """CGR99 2D parent-level merge-and-shift plan for ``+z`` or ``-z``."""


class MergeShiftYPlan(SimpleNamespace):
    """CGR99 1D parent-level merge-and-shift plan for ``+y`` or ``-y``."""


class MonomialLevelDeviceOps(SimpleNamespace):
    """Device-resident compact ``monomial_exp`` tables for one tree level."""


class BesselLevelDeviceOps(SimpleNamespace):
    """Device-resident Spherical Bessel ``legendre`` M2L tables for one level."""


class SVDConePairDeviceOps(SimpleNamespace):
    """Device-resident SVD operators for one axis pair (real or split-complex)."""


class SVDLevelDeviceOps(SimpleNamespace):
    """Device-resident :math:`2d`-cone SVD operators for one tree level."""


@dataclass
class LevelM2LPlan:
    """Complete per-level :math:`2d`-cone M2L plan."""

    level: int
    n_src_lev: int
    n_tgt_lev: int
    has_work: bool
    monomial_ops: MonomialLevelDeviceOps | None
    svd_ops: SVDLevelDeviceOps | None
    direct_cones: tuple[DirectConeCSR, ...]
    all_cousins_sbox_rows: Rows | None
    merge_z: tuple[MergeShiftZPlan | None, MergeShiftZPlan | None]
    merge_y: tuple[MergeShiftYPlan | None, MergeShiftYPlan | None]
    bessel_ops: BesselLevelDeviceOps | None = None


@dataclass
class LevelHierarchyPlan:
    """Cached :math:`2^d` Walsh--Hadamard octant butterfly M2M/L2L plan."""

    parent_level: int
    child_level: int
    n_parents: int
    n_active_children: int
    child_ids_dev: _CLArr
    child_valid_dev: _CLArr
    parent_local_ids_dev: _CLArr
    active_child_parent_dev: _CLArr
    active_child_oct_dev: _CLArr
    active_child_dst_dev: _CLArr
    t_m2m_dev: _CLArr
    t_l2l_val_dev: _CLArr
    t_l2l_row_dev: _CLArr
    par_xor_dev: _CLArr | None = None
    use_general_m2m: bool = False
    t_m2m_by_oct_host: np.ndarray | None = None
    t_l2l_by_oct_host: np.ndarray | None = None
    oct_parent_locs_host: tuple[np.ndarray, ...] | None = None
    oct_child_locs_host: tuple[np.ndarray, ...] | None = None
    use_rsr_m2m: bool = False
    rsr_ops: Any = None


@dataclass
class List34LevelPlan:
    """Canonical 2:1 adaptive List-3 M2P or List-4 P2L CSR plan for one level."""

    n_tgt_boxes: int
    n_pairs: int
    case_mats_t_re_dev: _CLArr
    case_mats_t_im_dev: _CLArr | None
    pair_sbox_rows: Rows
    pair_case_rows: Rows
    pair_scale_rows: Rows
    dst_idx_dev: _CLArr
    box_gidx_dev: _CLArr | None = None


@dataclass
class List4DevicePlan:
    """Cached device-CSR plan for 2:1 adaptive List-4 P2L across target levels."""

    n_src_boxes: int
    n_cases: int
    src_gidx_dev: _CLArr
    case_mats_t_re_dev: _CLArr
    case_mats_t_im_dev: _CLArr | None
    level_plans: tuple[tuple[int, List34LevelPlan], ...]


def _encode_sep_offset_luts(
    queue: cl.CommandQueue, offs: np.ndarray, dt: np.dtype[Any]
) -> tuple[_CLArr, _CLArr, _CLArr, _CLArr, _CLArr]:
    """Encode 1D/2D/3D local cone integer offsets into separable step-power LUTs."""
    n_c, d = int(offs.shape[0]), int(offs.shape[1])
    z_i, o_f = np.zeros(n_c, dtype=np.int32), np.ones(n_c, dtype=dt)
    arrs = (
        np.abs(offs[:, 0]).astype(np.int32) if d >= 2 else z_i,
        np.where(offs[:, 0] < 0, -1.0, 1.0).astype(dt) if d >= 2 else o_f,
        np.abs(offs[:, 1]).astype(np.int32) if d == 3 else z_i,
        np.where(offs[:, 1] < 0, -1.0, 1.0).astype(dt) if d == 3 else o_f,
        (offs[:, d - 1] == 3).astype(np.int32),
    )
    a0, a1, a2, a3, a4 = (
        cla.to_device(queue, np.ascontiguousarray(a)) for a in arrs
    )
    return a0, a1, a2, a3, a4
