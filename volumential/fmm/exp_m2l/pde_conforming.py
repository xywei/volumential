# SPDX-License-Identifier: MIT
"""B3 orbit-resident PDE-conforming List-1 engine paired with ExpM2L."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential.fmm.exp_m2l import harmonics as _h
from volumential.fmm.pde_conforming.config import _ParsedPDEKernel
from volumential.fmm.pde_conforming.engine import BasePDEConformingEngine
from volumential.fmm.taylor_m2l.engine._pde_engine import (
    TaylorM2LPDEConformingEngine,
)


class ExpM2LPDEConformingEngine(TaylorM2LPDEConformingEngine):
    """Wave-9d :math:`B_3` orbit-resident PDE-conforming leaf engine for ExpM2L."""

    @staticmethod
    def _engine_name() -> str:
        return "ExpM2LPDEConformingEngine"

    @staticmethod
    def check_compatibility(wrangler: Any) -> tuple[bool, str]:
        """Return ``(is_compatible, reason)`` for :class:`ExpM2LFarFieldEngine`."""
        tree = wrangler.tree
        if int(tree.dimensions) != 3:
            return False, (
                f"ExpM2LPDEConformingEngine requires dim=3, got {tree.dimensions}"
            )
        if not getattr(wrangler, "near_field_table", None):
            return False, "no near_field_table supplied"

        def _filt(pk: _ParsedPDEKernel) -> str | None:
            if pk.pde_kind not in ("laplace", "yukawa"):
                return f"unsupported pde_kind={pk.pde_kind!r}"
            if pk.tgt_deriv_order != 0 or pk.src_deriv_order != 0:
                return (
                    "derivatives are not supported in ExpM2L PDE-conforming coupling"
                )
            return None

        counts = np.asarray(to_host(wrangler.queue, tree.box_target_counts_nonchild))
        ok, reason, _ = BasePDEConformingEngine._check_common_compatibility(
            wrangler, device_tree=tree, root_extent=float(tree.root_extent), dim=3,
            counts=counts,
            box_levels=np.asarray(to_host(wrangler.queue, tree.box_levels)),
            target_filter=_filt,
        )
        return ok, reason

    def _eval_far_basis_and_parities(
        self, lv: int, pts_c_unit: np.ndarray, _dim: int
    ) -> tuple[np.ndarray, list[int]]:
        w: Any = self.wrangler
        p, b_l = int(w.order), float(w.tree.root_extent) * (0.5**lv)
        g = 0.0 if self.is_homogeneous else float(w.kappa) * b_l
        return (
            _h.eval_regular_solid_harmonics(
                p, pts_c_unit[0], pts_c_unit[1], pts_c_unit[2], kappa_b=g
            ),
            _h._sh_mode_parities(p).tolist(),
        )
