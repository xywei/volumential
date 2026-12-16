# SPDX-License-Identifier: MIT
"""Tests for the modernized 2D Helmholtz branched-flow example driver."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "branched_flow_helmholtz2d.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "branched_flow_helmholtz2d", _EXAMPLE_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_EXAMPLE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _EXAMPLE
_SPEC.loader.exec_module(_EXAMPLE)

_axis_window = _EXAMPLE._axis_window
_box_window = _EXAMPLE._box_window
_config_from_arguments = _EXAMPLE._config_from_arguments
_default_config = _EXAMPLE._default_config
_fmm_level_order = _EXAMPLE._fmm_level_order
_parse_arguments = _EXAMPLE._parse_arguments
_random_refractive_perturbation = _EXAMPLE._random_refractive_perturbation
_validate_config = _EXAMPLE._validate_config


def test_smooth_box_window_has_exact_compact_support():
    config = _default_config(smoke=True)
    axis = np.linspace(-config.root_half_extent, config.root_half_extent, 257)
    x, y = np.meshgrid(axis, axis)
    x, y = x.ravel(), y.ravel()

    window = _box_window(x, y, config)
    outer = (
        (x <= config.core_x_min - config.transition_width)
        | (x >= config.core_x_max + config.transition_width)
        | (y <= config.core_y_min - config.transition_width)
        | (y >= config.core_y_max + config.transition_width)
    )
    core = (
        (x >= config.core_x_min)
        & (x <= config.core_x_max)
        & (y >= config.core_y_min)
        & (y <= config.core_y_max)
    )

    assert np.all(window[outer] == 0.0)
    assert np.all(window[core] == 1.0)
    assert np.all((window >= 0.0) & (window <= 1.0))


def test_axis_window_is_monotone_through_each_transition():
    config = _default_config(smoke=True)
    left_axis = np.linspace(
        config.core_x_min - config.transition_width, config.core_x_min, 101
    )
    right_axis = np.linspace(
        config.core_x_max, config.core_x_max + config.transition_width, 101
    )

    left = _axis_window(
        left_axis, config.core_x_min, config.core_x_max, config.transition_width
    )
    right = _axis_window(
        right_axis, config.core_x_min, config.core_x_max, config.transition_width
    )

    assert left[0] == 0.0
    assert left[-1] == 1.0
    assert np.all(np.diff(left) >= 0.0)
    assert right[0] == 1.0
    assert right[-1] == 0.0
    assert np.all(np.diff(right) <= 0.0)


def test_random_medium_has_requested_core_rms_and_compact_support():
    config = _default_config(smoke=True)
    axis = np.linspace(-config.root_half_extent, config.root_half_extent, 129)
    x, y = np.meshgrid(axis, axis)
    x, y = x.ravel(), y.ravel()
    weights = np.ones_like(x)
    window = _box_window(x, y, config)

    perturbation = _random_refractive_perturbation(x, y, weights, window, config)
    core = (
        (x >= config.core_x_min)
        & (x <= config.core_x_max)
        & (y >= config.core_y_min)
        & (y <= config.core_y_max)
    )

    np.testing.assert_allclose(
        np.sqrt(np.mean(perturbation[core] ** 2)),
        config.refractive_rms,
        rtol=1.0e-13,
    )
    assert np.all(perturbation[window == 0.0] == 0.0)


def test_publication_default_resolves_declared_local_parameter():
    config = _default_config(smoke=False)
    _validate_config(config)
    leaf_side_length = 2.0 * config.root_half_extent / 2 ** (config.nlevels - 1)
    assert config.wave_number * leaf_side_length == 0.75
    assert config.fmm_backend == "fmmlib"
    assert config.fmm_order == 40
    assert config.fmm_order_mode == "helmholtz"
    assert config.fmm_order_padding == 20
    assert config.refractive_rms == 0.05
    assert config.gaussian_bumps == 2048


def test_helmholtz_fmm_order_increases_on_coarse_levels():
    config = _default_config(smoke=False)
    calibration_tree = type("Tree", (), {"root_extent": 8.0})()
    assert [
        _fmm_level_order(config, calibration_tree, level) for level in range(8)
    ] == [88, 54, 40, 40, 40, 40, 40, 40]

    default_tree = type("Tree", (), {"root_extent": 16.0})()
    assert [
        _fmm_level_order(config, default_tree, level) for level in range(9)
    ] == [156, 88, 54, 40, 40, 40, 40, 40, 40]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"q_order": 0}, "q_order"),
        ({"nlevels": 0}, "nlevels"),
        ({"root_half_extent": 0.0}, "root_half_extent"),
        ({"wave_number": 0.0}, "wave_number"),
        ({"core_x_min": 0.25}, "core_x_min"),
        ({"core_y_min": 0.5}, "core_y_min"),
        ({"transition_width": 0.0}, "transition_width"),
        ({"gmres_tolerance": 0.0}, "gmres_tolerance"),
        ({"gmres_maxiter": 0}, "gmres_maxiter"),
        ({"fmm_backend": "bogus"}, "fmm_backend"),
    ],
)
def test_solver_configuration_validation(changes, message):
    with pytest.raises(ValueError, match=message):
        _validate_config(replace(_default_config(smoke=True), **changes))


def test_cli_overrides(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "branched-flow",
            "--smoke",
            "--incident-angle-degrees",
            "17.5",
            "--fmm-backend",
            "fmmlib",
        ],
    )
    config = _config_from_arguments(_parse_arguments())
    assert config.smoke is True
    assert config.incident_angle_degrees == 17.5
    assert config.fmm_backend == "fmmlib"


def test_smoke_run_end_to_end(tmp_path, fp64_queue):
    """Run the modernized smoke solve end-to-end and check written artifacts."""
    config = _default_config(smoke=True)
    metadata = _EXAMPLE.run(config, tmp_path, queue=fp64_queue)
    assert metadata["gmres"]["success"] is True
    assert metadata["gmres"]["relative_true_residual"] < 5.0e-5
    assert (tmp_path / "fields.npz").is_file()
    assert (tmp_path / "metadata.json").is_file()
    assert (tmp_path / "gmres_residuals.csv").is_file()
