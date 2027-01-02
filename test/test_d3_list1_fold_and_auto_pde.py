# SPDX-License-Identifier: MIT
"""Unit tests for Wave-D3 ``list1_fold`` validation, ``pde_conforming='auto'``
warning/stand-down hygiene, equal-traversal matching, and ``list1_fold_plan``
properties on :class:`TaylorM2LFarFieldEngine`.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from volumential.fmm._base import ProjectedNearFieldTableWarning
from volumential.fmm.list1_fold import List1FoldUnsupportedError
from volumential.fmm.taylor_m2l.engine._far_engine import TaylorM2LFarFieldEngine
from volumential.fmm.taylor_m2l.engine._far_setup import (
    _init_engine_nearfield_and_pde,
    _normalize_list1_extra_kwargs,
)
from volumential.fmm.taylor_m2l.engine._far_upward import _matches_trav_arr


class _DummyEngine:
    """Minimal harness exercising ``_init_engine_nearfield_and_pde``."""

    def __init__(self, pde_conforming: Any, dim: int = 3) -> None:
        self.config = SimpleNamespace(
            pde_conforming=pde_conforming,
            list4_upsampling=None,
            transform="auto",
            traversal_mode="auto",
            tol=1e-6,
            precision_policy=None,
        )
        self.precision_mode = "fp64"
        self.backend = "loopty-c"
        self._use_native_c = True
        self.tree = SimpleNamespace(dimensions=dim)
        self.traversal = SimpleNamespace()
        self.queue = None
        self.kernel_extra_kwargs: dict[str, Any] = {}
        self.list1_extra_kwargs: dict[str, Any] = {}
        self.potential_kind = 1
        self.near_field_table: Any = None
        self.init_pde_calls: list[tuple[Any, bool]] = []

    def _init_list4_upsampling(self, *_a: Any) -> None:
        pass

    def _init_nearfield_caches(self, l1_kw: dict[str, Any] | None) -> None:
        self.list1_extra_kwargs = dict(l1_kw or {})

    def _init_nearfield_and_list4(self, **kw: Any) -> None:
        self.near_field_table = kw["near_field_table"]
        self.list1_extra_kwargs = dict(kw["list1_extra_kwargs"] or {})

    def _init_pde_conforming(
        self, pcfg: Any, _cls: Any, *, backend_label: str, was_auto: bool
    ) -> None:
        _ = backend_label
        self.init_pde_calls.append((pcfg, was_auto))
        if pcfg is not False and was_auto:
            warnings.warn(
                "projected near_field_table",
                ProjectedNearFieldTableWarning,
                stacklevel=2,
            )


def test_normalize_list1_extra_kwargs_rejects_typos_and_bad_values() -> None:
    """Misspelt fold keys raise ValueError; invalid list1_fold values fail."""
    assert _normalize_list1_extra_kwargs(None) is None
    assert _normalize_list1_extra_kwargs({"list1_fold": "auto"}) == {
        "list1_fold": "auto"
    }
    assert _normalize_list1_extra_kwargs({"list1_fold": True}) == {
        "list1_fold": True
    }
    with pytest.raises(ValueError, match="Unknown list1_extra_kwargs fold key"):
        _normalize_list1_extra_kwargs({"list1_folds": True})
    with pytest.raises(ValueError, match="Unknown list1_extra_kwargs fold key"):
        _normalize_list1_extra_kwargs({"fold_list1": True})
    with pytest.raises(ValueError, match="list1_fold"):
        _normalize_list1_extra_kwargs({"list1_fold": "bogus"})


def test_auto_pde_stands_down_for_explicit_list1_backend_or_fold() -> None:
    """``pde_conforming='auto'`` stands down without warning on plain overrides."""
    # Explicit list1_backend != 'auto' stands down without warning.
    eng_b = _DummyEngine("auto", dim=3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _init_engine_nearfield_and_pde(
            eng_b, near_field_table={"k": []},
            list1_extra_kwargs={"list1_backend": "gemm"},
            pde_engine_cls=object, backend_label="TaylorM2L", dim=3,
        )
    assert eng_b.init_pde_calls == [(False, True)]
    assert not [
        w for w in rec if issubclass(w.category, ProjectedNearFieldTableWarning)
    ]

    # Explicit list1_fold=True in 3D stands down (preserves plain fold).
    eng_f = _DummyEngine("auto", dim=3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _init_engine_nearfield_and_pde(
            eng_f, near_field_table={"k": []},
            list1_extra_kwargs={"list1_fold": True},
            pde_engine_cls=object, backend_label="TaylorM2L", dim=3,
        )
    assert eng_f.init_pde_calls == [(False, True)]
    assert not [
        w for w in rec if issubclass(w.category, ProjectedNearFieldTableWarning)
    ]

    # Unsupported explicit list1_fold=True in 2D raises List1FoldUnsupportedError.
    eng_2d = _DummyEngine("auto", dim=2)
    with pytest.raises(List1FoldUnsupportedError):
        _init_engine_nearfield_and_pde(
            eng_2d, near_field_table={"k": []},
            list1_extra_kwargs={"list1_fold": True},
            pde_engine_cls=object, backend_label="TaylorM2L", dim=2,
        )


def test_matches_trav_arr_supports_equal_copies() -> None:
    """Equal-value caller traversal copies match stored traversal arrays."""
    ref = np.array([0, 2, 5], dtype=np.int32)
    eng = SimpleNamespace(
        queue=None,
        traversal=SimpleNamespace(
            target_boxes=ref, _structural_host={"target_boxes": ref}
        ),
    )
    assert _matches_trav_arr(eng, ref, "target_boxes")
    assert _matches_trav_arr(eng, ref.copy(), "target_boxes")
    assert not _matches_trav_arr(eng, np.array([0, 2, 6], np.int32), "target_boxes")
    assert not _matches_trav_arr(eng, np.array([0, 2], np.int32), "target_boxes")


def test_list1_fold_plan_properties() -> None:
    """Public ``list1_fold_plan`` and ``list1_fold_plans`` report active plans."""
    stub = object.__new__(TaylorM2LFarFieldEngine)
    stub._pde_conforming_engine = None
    stub._list1_canon_executors = {}
    assert stub.list1_fold_plans == ()
    assert stub.list1_fold_plan is None

    orbit_plan = object()
    graded_plan = object()
    stub._pde_conforming_engine = SimpleNamespace(
        _target_states=[SimpleNamespace(orbit_plan=SimpleNamespace(
            _list1_fold=orbit_plan
        ))]
    )
    stub._list1_canon_executors = {("list1_graded_fold", 0): graded_plan}
    assert stub.list1_fold_plans == (orbit_plan, graded_plan)
    assert stub.list1_fold_plan is orbit_plan
