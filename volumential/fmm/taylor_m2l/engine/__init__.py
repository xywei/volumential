# SPDX-License-Identifier: MIT
"""Wave-11 Symbolic Cartesian Taylor 6-Cone Volume FMM Engine and PDE-Conforming
Bridge.
"""

from __future__ import annotations

from collections.abc import Sequence as Sequence
from typing import Any as Any, Literal as Literal

import numpy as np  # noqa: F401

from volumential._runtime.device import to_host as to_host
from volumential._runtime.native_c_backend import CPUBackend as CPUBackend
from volumential._runtime.precision import PrecisionPolicy as PrecisionPolicy
from volumential.fmm.pde_conforming.config import (
    PDEConformingConfig as PDEConformingConfig,
)
from volumential.fmm.taylor_m2l.engine._config import TaylorM2LConfig
from volumential.fmm.taylor_m2l.engine._far_engine import (
    TaylorM2LFarFieldEngine,
    make_taylor_m2l_solver,
)
from volumential.fmm.taylor_m2l.engine._pde_engine import (
    TaylorM2LPDEConformingEngine,
)
from volumential.fmm.taylor_m2l.engine._schedules import (
    _any_pairs as _any_pairs,
    _dense_acc_sched as _dense_acc_sched,
    _dense_cplx_acc_sched as _dense_cplx_acc_sched,
    _dense_cplx_ow_sched as _dense_cplx_ow_sched,
    _dense_ow_sched as _dense_ow_sched,
    _e2t_bessel_acc_sched as _e2t_bessel_acc_sched,
    _e2t_bessel_ow_sched as _e2t_bessel_ow_sched,
    _HostTimingFuture as _HostTimingFuture,
    _l2p_ow_sched as _l2p_ow_sched,
    _LevelExpansionList as _LevelExpansionList,
    _list34_acc_sched as _list34_acc_sched,
    _list34_ow_sched as _list34_ow_sched,
    _m2m_acc_sched as _m2m_acc_sched,
    _quantize_fp16_box_rows as _quantize_fp16_box_rows,
    _real_levels as _real_levels,
    _run_sep_e2e_csr as _run_sep_e2e_csr,
    _sparse_acc_sched as _sparse_acc_sched,
    _sparse_ow_sched as _sparse_ow_sched,
    _SplitComplexLevel as _SplitComplexLevel,
    _TaylorTreeIndepProxy as _TaylorTreeIndepProxy,
    logger as logger,
)


__all__ = [
    "TaylorM2LConfig",
    "TaylorM2LFarFieldEngine",
    "TaylorM2LPDEConformingEngine",
    "make_taylor_m2l_solver",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if (
        _export_obj is not None
        and getattr(_export_obj, "__module__", "").startswith(f"{__name__}.")
    ):
        _export_obj.__module__ = __name__
del _export_name, _export_obj
