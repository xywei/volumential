# SPDX-License-Identifier: MIT
"""Unit tests for deterministic far-field engine selection and registry."""

from __future__ import annotations

import importlib
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from sumpy.kernel import (
    AxisTargetDerivative,
    BiharmonicKernel,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

from volumential._runtime.native_c_backend import native_c_available
from volumential.dmk import (
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
)
from volumential.fmm._base import ProjectedNearFieldTableWarning, _FPNDWranglerBase
from volumential.fmm.engine_selection import (
    ENGINE_REGISTRY,
    EngineChoice,
    EngineSpec,
    classify_frequency_regime,
    format_engine_table,
    list_engines,
    normalize_kernel_family,
    select_far_field_engine,
)
from volumential.fmm.list1_fold import List1FoldUnsupportedError
from volumential.fmm.pde_conforming.config import PDEConformingConfig


def test_registry_invariants_and_importable_entry_points() -> None:
    """Every registry entry is self-consistent and points to an existing symbol."""
    expected = {
        "exp_m2l", "taylor_m2l", "orthonormal_pde_m2l", "box_dmk", "dmk",
        "wideband_helmholtz_2d", "wideband_helmholtz_3d",
        "pyfmmlib", "sumpy", "flatiron_fmm",
    }
    assert expected.issubset(ENGINE_REGISTRY.keys())
    for key, spec in ENGINE_REGISTRY.items():
        assert isinstance(spec, EngineSpec) and spec.name == key
        assert spec.status in ("production", "experimental", "legacy")
        assert spec.supported_dims and set(spec.supported_dims) <= {1, 2, 3}
        assert spec.supported_kernels and spec.supported_targets
        assert spec.summary.strip()
        if spec.default_fallback is not None:
            assert spec.default_fallback in ENGINE_REGISTRY
            assert spec.default_fallback != key
        assert hasattr(importlib.import_module(spec.module), spec.entry_point)


@pytest.mark.parametrize(("raw", "expected"), [
    ("laplace", "laplace"), ("Laplacian", "laplace"), ("poisson", "laplace"),
    ("yukawa", "yukawa"), ("screened-laplace", "yukawa"),
    ("modified helmholtz", "yukawa"), ("helmholtz", "helmholtz"),
    ("biharmonic", "biharmonic"), ("stokeslet", "stokes"), ("stresslet", "stokes"),
    ("elasticity", "navier"), ("elastodynamics", "navier"), ("maxwell", "maxwell"),
    ("polyharmonic", "polyharmonic"),
    ("convection-diffusion", "convection_diffusion"),
    ("anisotropic", "anisotropic_elliptic"), ("custom", "custom"),
    (LaplaceKernel(3), "laplace"),
    (AxisTargetDerivative(0, LaplaceKernel(3)), "laplace"),
    (YukawaKernel(3), "yukawa"), (HelmholtzKernel(3), "helmholtz"),
    (BiharmonicKernel(2), "biharmonic"), (LaplaceDMKKernel(3), "laplace"),
    (YukawaDMKKernel(3, lam=2.0), "yukawa"),
    (HelmholtzDMKKernel(3, k=2.0), "helmholtz"),
    (StokesDMKKernel(3), "stokes"), (MaxwellDMKKernel(k=2.0), "maxwell"),
])
def test_normalize_kernel_family(raw: object, expected: str) -> None:
    """String aliases, sumpy kernels, and DMK kernels normalize cleanly."""
    assert normalize_kernel_family(raw) == expected


def test_normalize_kernel_family_rejects_unknown() -> None:
    """Unknown kernel strings and objects raise ValueError."""
    with pytest.raises(ValueError, match="Unknown kernel family"):
        normalize_kernel_family("not_a_real_kernel")
    with pytest.raises(ValueError, match="Unsupported kernel object"):
        normalize_kernel_family(12345)


@pytest.mark.parametrize(("family", "kh", "expected"), [
    ("laplace", 0.0, "static"), ("biharmonic", 0.0, "static"),
    ("stokes", 0.0, "static"), ("navier", 0.0, "static"), ("navier", 0.5, "low"),
    ("navier", 2.0, "intermediate"), ("navier", 6.0, "wideband"),
    ("navier", 20.0, "high"), ("yukawa", 0.0, "low"), ("yukawa", 0.99, "low"),
    ("yukawa", 1.0, "screened_moderate"), ("yukawa", 7.99, "screened_moderate"),
    ("yukawa", 8.0, "screened_strong"), ("helmholtz", 0.0, "low"),
    ("helmholtz", 0.5, "low"), ("helmholtz", 1.0, "intermediate"),
    ("helmholtz", 3.9, "intermediate"), ("helmholtz", 4.0, "wideband"),
    ("helmholtz", 15.9, "wideband"), ("helmholtz", 16.0, "high"),
    ("maxwell", 2.5, "intermediate"), ("maxwell", 8.0, "wideband"),
])
def test_classify_frequency_regime(family: str, kh: float, expected: str) -> None:
    """Frequency and screening thresholds classify deterministically."""
    assert classify_frequency_regime(family, kh) == expected  # type: ignore[arg-type]


def test_classify_frequency_regime_validation() -> None:
    """Invalid kh values and positive kh on static kernels raise ValueError."""
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="kh must be finite"):
            classify_frequency_regime("helmholtz", bad)
    with pytest.raises(ValueError, match=r"requires kh == 0\.0"):
        classify_frequency_regime("laplace", 2.0)


_P, _EM, _TM, _OP = "production", "exp_m2l", "taylor_m2l", "orthonormal_pde_m2l"


@pytest.mark.parametrize(("kwargs", "expected_engine", "expected_status"), [
    ({"kernel": "laplace", "dim": 3, "tol": 1e-6}, _EM, _P),
    ({"kernel": "laplace", "dim": 3, "tol": 1e-12}, _EM, _P),
    ({"kernel": "laplace", "dim": 2, "tol": 1e-6}, _TM, _P),
    ({"kernel": "laplace", "dim": 2, "tol": 1e-12}, _OP, _P),
    ({"kernel": "laplace", "dim": 1, "tol": 1e-6}, _TM, _P),
    ({"kernel": "laplace", "dim": 1, "tol": 1e-12}, _OP, _P),
    ({"kernel": "laplace", "dim": 3, "tol": 1e-9, "table_free": True},
     "box_dmk", _P),
    ({"kernel": "yukawa", "dim": 2, "tol": 1e-6, "kh": 1.0, "table_free": True},
     "box_dmk", _P),
    ({"kernel": "yukawa", "dim": 3, "tol": 1e-6, "kh": 0.5}, _EM, _P),
    ({"kernel": "yukawa", "dim": 3, "tol": 1e-9, "kh": 2.0}, _EM, _P),
    ({"kernel": "yukawa", "dim": 3, "tol": 1e-12, "kh": 2.0}, _OP, _P),
    ({"kernel": "yukawa", "dim": 3, "tol": 1e-6, "kh": 10.0,
      "adaptive": False, "target": "cpu"}, _OP, _P),
    ({"kernel": "yukawa", "dim": 3, "tol": 1e-6, "kh": 10.0,
      "adaptive": True, "target": "cpu"}, _OP, _P),
    ({"kernel": "yukawa", "dim": 3, "tol": 1e-6, "kh": 10.0,
      "adaptive": False, "target": "gpu"}, _OP, _P),
    ({"kernel": "yukawa", "dim": 2, "tol": 1e-6, "kh": 0.5}, _TM, _P),
    ({"kernel": "helmholtz", "dim": 3, "tol": 1e-6, "kh": 0.4}, _TM, _P),
    ({"kernel": "helmholtz", "dim": 3, "tol": 1e-9, "kh": 2.5}, _OP, _P),
    ({"kernel": "helmholtz", "dim": 2, "tol": 1e-6, "kh": 6.0},
     "wideband_helmholtz_2d", _P),
    ({"kernel": "helmholtz", "dim": 3, "tol": 1e-6, "kh": 6.0},
     "wideband_helmholtz_3d", _P),
    ({"kernel": "helmholtz", "dim": 3, "tol": 1e-6, "kh": 24.0, "target": "gpu"},
     _OP, _P),
    ({"kernel": "helmholtz", "dim": 3, "tol": 1e-6, "kh": 12.0,
      "target": "cpu", "allow_experimental": False}, "wideband_helmholtz_3d", _P),
    ({"kernel": "helmholtz", "dim": 3, "tol": 1e-6, "kh": 6.0,
      "target": "gpu", "allow_experimental": False}, _OP, _P),
    ({"kernel": "maxwell", "dim": 3, "tol": 1e-6, "kh": 1.5}, "dmk", _P),
    ({"kernel": "maxwell", "dim": 3, "tol": 1e-6, "kh": 8.0}, "dmk", _P),
    ({"kernel": "maxwell", "dim": 3, "tol": 1e-6, "kh": 8.0,
      "allow_experimental": False}, "dmk", _P),
    ({"kernel": "navier", "dim": 3, "tol": 1e-6, "kh": 0.0}, _TM, _P),
    ({"kernel": "navier", "dim": 3, "tol": 1e-6, "kh": 6.0}, _OP, _P),
    ({"kernel": "biharmonic", "dim": 3, "tol": 1e-6}, _TM, _P),
    ({"kernel": "biharmonic", "dim": 3, "tol": 1e-12}, _OP, _P),
    ({"kernel": "stokes", "dim": 3, "tol": 1e-6}, _TM, _P),
    ({"kernel": "polyharmonic", "dim": 3, "tol": 1e-6}, _OP, _P),
    ({"kernel": "convection_diffusion", "dim": 3, "tol": 1e-6}, _OP, _P),
    ({"kernel": "anisotropic_elliptic", "dim": 2, "tol": 1e-6}, _OP, _P),
    ({"kernel": "custom", "dim": 3, "tol": 1e-6}, _TM, _P),
    ({"kernel": "custom", "dim": 3, "tol": 1e-12}, _OP, _P),
])
def test_select_far_field_engine_matrix(
    kwargs: dict[str, object], expected_engine: str, expected_status: str,
) -> None:
    """Canonical decision rule picks one well-formed engine for every regime."""
    choice = select_far_field_engine(**kwargs)  # type: ignore[arg-type]
    assert isinstance(choice, EngineChoice)
    assert (choice.engine, choice.status) == (expected_engine, expected_status)
    spec = ENGINE_REGISTRY[choice.engine]
    assert choice.dim in spec.supported_dims
    assert choice.target in spec.supported_targets
    assert choice.kernel_family in spec.supported_kernels
    assert choice.rationale.strip()
    assert not choice.adaptive or spec.supports_adaptive
    assert choice.engine not in choice.fallback_chain
    assert len(set(choice.fallback_chain)) == len(choice.fallback_chain)
    if choice.fallback_chain:
        assert choice.fallback == choice.fallback_chain[0]
        assert all(fb in ENGINE_REGISTRY for fb in choice.fallback_chain)
    else:
        assert choice.fallback is None


def test_allow_experimental_false_excludes_all_experimental_engines() -> None:
    """allow_experimental=False never returns or falls back to experimental."""
    for kernel in ("laplace", "yukawa", "helmholtz", "maxwell", "navier", "stokes"):
        for dim in (2, 3):
            if kernel == "maxwell" and dim != 3:
                continue
            khs = (
                (0.0,) if kernel in ("laplace", "stokes") else (0.5, 2.5, 6.0, 20.0)
            )
            for kh in khs:
                for target in ("cpu", "gpu"):
                    choice = select_far_field_engine(
                        kernel, dim, tol=1e-6, kh=kh, target=target,
                        allow_experimental=False,
                    )
                    assert choice.status != "experimental"
                    assert all(
                        ENGINE_REGISTRY[fb].status != "experimental"
                        for fb in choice.fallback_chain
                    )


def test_deterministic_and_backend_hints() -> None:
    """Repeated calls return equal choices with device-appropriate backend hints."""
    c_cpu = select_far_field_engine("laplace", 3, tol=1e-9, target="cpu")
    c_lap = select_far_field_engine(LaplaceKernel(3), 3, tol=1e-9, target="cpu")
    assert c_cpu == c_lap
    assert c_cpu.config_hints["backend"] == "loopty-c"
    assert c_cpu.config_hints["precision"] == "fp64"
    assert c_cpu.config_hints["traversal_mode"] == "implicit_morton"
    assert c_cpu.config_hints["list1_strategy"] == "pde_conforming_or_factored"

    c_gpu = select_far_field_engine("laplace", 3, tol=1e-6, target="gpu")
    assert (
        c_gpu.config_hints["backend"], c_gpu.config_hints["precision"],
        c_gpu.config_hints["traversal_mode"],
    ) == ("opencl", "fp32", "auto")

    for dim, eng, ep in (
        (2, "wideband_helmholtz_2d", "WidebandHelmholtz2DFMM"),
        (3, "wideband_helmholtz_3d", "WidebandHelmholtz3DFMM"),
    ):
        c = select_far_field_engine("helmholtz", dim, tol=1e-6, kh=8.0, target="cpu")
        assert (c.engine, c.entry_point, c.status) == (eng, ep, "production")
        assert c.config_hints["use_native_c"] is True


def test_select_far_field_engine_validation_errors() -> None:
    """Out-of-range dimensions, tolerances, targets, and invalid combos fail fast."""
    cases = (
        (("laplace", 4), {}, "dim must be 1, 2, or 3"),
        (("laplace", True), {}, "dim must be 1, 2, or 3"),
        (("laplace", 3), {"tol": 0.0}, "tol must be strictly between 0 and 1"),
        (("laplace", 3), {"tol": 1.5}, "tol must be strictly between 0 and 1"),
        (("laplace", 3), {"target": "tpu"}, "Unsupported target"),
        (("maxwell", 2), {}, "Maxwell kernels are supported only in dim=3"),
        (("stokes", 1), {}, "Vector PDE family"),
        (("helmholtz", 3), {"table_free": True}, "table_free=True is supported"),
        (("laplace", 1), {"table_free": True}, "table_free=True is supported"),
    )
    for args, kw, pat in cases:
        with pytest.raises(ValueError, match=pat):
            select_far_field_engine(*args, **kw)  # type: ignore[arg-type]


def test_list_engines_and_format_table() -> None:
    """Registry filtering and Markdown table rendering work cleanly."""
    assert {e.name for e in list_engines(status="production")} == {
        "exp_m2l", "taylor_m2l", "orthonormal_pde_m2l", "box_dmk", "dmk",
        "wideband_helmholtz_2d", "wideband_helmholtz_3d",
    }
    cpu_names = {
        e.name for e in list_engines(dim=3, kernel="helmholtz", target="cpu")
    }
    assert {"wideband_helmholtz_3d", "orthonormal_pde_m2l"}.issubset(cpu_names)
    gpu_names = {
        e.name for e in list_engines(dim=3, kernel="helmholtz", target="gpu")
    }
    assert "orthonormal_pde_m2l" in gpu_names
    assert "wideband_helmholtz_3d" not in gpu_names and "pyfmmlib" not in gpu_names

    table_md = format_engine_table()
    assert "| Engine | Status |" in table_md
    assert all(f"`{name}`" in table_md for name in ENGINE_REGISTRY)


def test_base_list1_fold_validation_and_plan_accessor() -> None:
    """_base validates list1_fold, suppresses bogus warnings, and exposes plans."""

    class _DummyEngine:
        def __init__(self, wrangler: object, cfg: object) -> None:
            self.wrangler, self.config = wrangler, cfg
            self._target_states = [
                SimpleNamespace(orbit_plan=SimpleNamespace(_list1_fold="orbit_plan"))
            ]

        @staticmethod
        def check_compatibility(_wrangler: object) -> tuple[bool, str | None]:
            return True, None

        def ensure_ready(self) -> bool:
            return True

    class _DummyWrangler(_FPNDWranglerBase):
        def __init__(
            self, *, dim: int = 3, q: int = 4, pde_conforming: object = "auto",
            was_auto: bool | None = None, list1_extra_kwargs: dict | None = None,
            potential_kind: int = 1,
        ) -> None:
            self.tree = SimpleNamespace(dimensions=dim)
            self.quad_order, self.potential_kind = q, potential_kind
            self.near_field_table = {"k": [object()]}
            self._init_nearfield_caches(list1_extra_kwargs)
            self._init_pde_conforming(
                pde_conforming, _DummyEngine, backend_label="Dummy",
                was_auto=was_auto,
            )

    for bad in (
        {"fold": True}, {"list1_folded": True},
        {"list1_fold": "yes"}, {"list1_fold": 1},
    ):
        with pytest.raises(ValueError, match="fold"):
            _DummyWrangler(list1_extra_kwargs=bad)

    for kw in (
        {"dim": 2, "pde_conforming": False,
         "list1_extra_kwargs": {"list1_fold": True}},
        {"pde_conforming": False,
         "list1_extra_kwargs": {"list1_fold": True, "list1_backend": "loopy"}},
        {"pde_conforming": False,
         "list1_extra_kwargs": {"list1_fold": True, "list1_transform": "gpu"}},
        {"pde_conforming": False, "potential_kind": 2,
         "list1_extra_kwargs": {"list1_fold": True}},
    ):
        with pytest.raises(List1FoldUnsupportedError):
            _DummyWrangler(**kw)  # type: ignore[arg-type]

    def _no_proj_warn(l1_kw: dict[str, object]) -> _DummyWrangler:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            wr = _DummyWrangler(
                pde_conforming=PDEConformingConfig(), was_auto=True,
                list1_extra_kwargs=l1_kw,
            )
        assert wr._pde_conforming_engine is None
        assert not [
            w for w in rec if issubclass(w.category, ProjectedNearFieldTableWarning)
        ]
        return wr

    if native_c_available():
        w_fold = _no_proj_warn({"list1_fold": True})
        w_fold._list1_canon_executors = {("list1_graded_fold", "k"): "dense_plan"}
        assert w_fold.list1_fold_plan == "dense_plan"
        assert w_fold.list1_fold_plans == ("dense_plan",)

    assert _no_proj_warn({"list1_backend": "loopy"}).list1_fold_plan is None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProjectedNearFieldTableWarning)
        w_pde = _DummyWrangler(pde_conforming="auto")
    assert w_pde.list1_fold_plan == "orbit_plan"
    a = np.array([1, 2, 3], dtype=np.int32)
    assert w_pde._pde_matches_traversal((a, a.copy()))
    assert not w_pde._pde_matches_traversal((a, np.array([1, 2, 4], dtype=np.int32)))
