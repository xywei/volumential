# SPDX-License-Identifier: MIT
"""Unified Loopty ``StageBundle`` facade preserving all Fast BBQ helper APIs."""

from __future__ import annotations

from typing import Any

from volumential.fmm._bbq_aot_helpers._octree_facade import (
    _OctreeFacadeMixin,
)
from volumential.fmm._bbq_aot_helpers._quad_facade import _QuadFacadeMixin
from volumential.fmm._bbq_aot_helpers._sh_facade import _SHFacadeMixin
from volumential.fmm._bbq_aot_helpers._sh_primitives import build_sh_tables


class BBQAOTHelpers(_SHFacadeMixin, _OctreeFacadeMixin, _QuadFacadeMixin):
    """Unified Loopty ``StageBundle`` facade preserving all BBQ helper APIs."""

    def __init__(self, bundle: Any, *, openmp: bool) -> None:
        self.bundle = bundle
        self.sh = bundle
        self.quad = bundle
        self.openmp = bool(openmp)
        self._sh_fac, self._sh_f1, self._sh_c1, self._sh_c2 = build_sh_tables()
        self._dispatch: dict[str, Any] = {
            "bbq_init_tables": self.bbq_init_tables,
            "bbq_eval_reg_basis_balls_f64": self.bbq_eval_reg_basis_balls_f64,
            "bbq_eval_outgoing_pts_f64": self.bbq_eval_outgoing_pts_f64,
            "bbq_eval_outgoing_pts_c128": self.bbq_eval_outgoing_pts_c128,
            "bbq_p2l_surface_f64": self.bbq_p2l_surface_f64,
            "bbq_p2l_surface_c128": self.bbq_p2l_surface_c128,
            "octree_p2m_sh_f64": self.octree_p2m_sh_f64,
            "octree_p2m_sh_c128": self.octree_p2m_sh_c128,
            "octree_m2l_target_grouped_f64": self.octree_m2l_target_grouped_f64,
            "octree_m2l_target_grouped_c128": (
                self.octree_m2l_target_grouped_c128
            ),
            "octree_m2l_build_mats_f64": self.octree_m2l_build_mats_f64,
            "octree_m2l_build_mats_c128": self.octree_m2l_build_mats_c128,
            "octree_l2l_to_ball_f64": self.octree_l2l_to_ball_f64,
            "octree_l2l_to_ball_c128": self.octree_l2l_to_ball_c128,
            "octree_leaf_l2p_pts_f64": self.octree_leaf_l2p_pts_f64,
            "octree_leaf_l2p_pts_c128": self.octree_leaf_l2p_pts_c128,
            "bbq_build_p2l_transfers_f64": self.bbq_build_p2l_transfers_f64,
            "bbq_build_p2l_transfers_c128": self.bbq_build_p2l_transfers_c128,
            "qbx_near_p2l_eval_f64": self.qbx_near_p2l_eval_f64,
            "qbx_near_p2l_eval_c128": self.qbx_near_p2l_eval_c128,
            "bbq_target_specific_addthm_f64": (
                self.bbq_target_specific_addthm_f64
            ),
            "bbq_target_specific_addthm_c128": (
                self.bbq_target_specific_addthm_c128
            ),
            "bbq_closest_point_pairs_c": self.bbq_closest_point_pairs_c,
            "bbq_self_apply_f64": self.bbq_self_apply_f64,
            "bbq_self_apply_c128": self.bbq_self_apply_c128,
            "bbq_build_self_blocks_f64": self.bbq_build_self_blocks_f64,
            "bbq_build_self_blocks_c128": self.bbq_build_self_blocks_c128,
            "bbq_touching_sinh_apply_f64": self.bbq_touching_sinh_apply_f64,
            "bbq_touching_sinh_apply_c128": self.bbq_touching_sinh_apply_c128,
            "bbq_build_pair_blocks_f64": self.bbq_build_pair_blocks_f64,
            "bbq_build_pair_blocks_c128": self.bbq_build_pair_blocks_c128,
            "bbq_rrqr_compress_blocks_f64": self.bbq_rrqr_compress_blocks_f64,
            "bbq_rrqr_compress_blocks_c128": self.bbq_rrqr_compress_blocks_c128,
        }

    def __getitem__(self, name: str) -> Any:
        return self._dispatch[name]

    @property
    def external_function_names(self) -> tuple[str, ...]:
        """Return all exported helper function names in the facade."""
        return tuple(self._dispatch)
