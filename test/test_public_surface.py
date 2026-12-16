# SPDX-License-Identifier: MIT
"""Guard the top-level public surface of :mod:`volumential`.

These checks are import-level only: they pin the names that
``volumential/__init__.py`` and ``volumential/version.py`` promise, so that
reorganizing the package cannot silently drop one.
"""

import pytest

import volumential
import volumential.version
from volumential._runtime.device import create_fp64_context
from volumential.fmm.driver import drive_volume_fmm
from volumential.mesh import (
    MeshGen1D,
    MeshGen2D,
    MeshGen3D,
    build_geometry_info,
    interpolate_volume_potential,
)
from volumential.source import V, VolumePotentialSource, create_array_context
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig, NearFieldInteractionTable


EXPECTED_TOP_LEVEL_NAMES = (
    "CACHING_ENABLED",
    "CacheMode",
    "DuffyBuildConfig",
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "OPT_ENABLED",
    "V",
    "VERSION",
    "VERSION_TEXT",
    "VolumePotentialSource",
    "build_geometry_info",
    "code_cache",
    "create_array_context",
    "create_fp64_context",
    "drive_volume_fmm",
    "extensions",
    "fmm",
    "interpolate_volume_potential",
    "kernels",
    "mesh",
    "set_caching_enabled",
    "set_optimization_enabled",
    "source",
    "tables",
    "volumential_version",
)


def test_all_is_declared_and_complete():
    assert set(EXPECTED_TOP_LEVEL_NAMES) <= set(volumential.__all__)


@pytest.mark.parametrize("name", EXPECTED_TOP_LEVEL_NAMES)
def test_exported_name_resolves(name):
    assert hasattr(volumential, name)


def test_reexports_match_their_defining_modules():
    assert volumential.NearFieldInteractionTable is NearFieldInteractionTable
    assert (
        volumential.NearFieldInteractionTableManager
        is NearFieldInteractionTableManager
    )
    assert volumential.DuffyBuildConfig is DuffyBuildConfig
    assert volumential.MeshGen1D is MeshGen1D
    assert volumential.MeshGen2D is MeshGen2D
    assert volumential.MeshGen3D is MeshGen3D
    assert volumential.build_geometry_info is build_geometry_info
    assert volumential.interpolate_volume_potential is interpolate_volume_potential
    assert volumential.drive_volume_fmm is drive_volume_fmm
    assert volumential.VolumePotentialSource is VolumePotentialSource
    assert volumential.V is V
    assert volumential.create_array_context is create_array_context
    assert volumential.create_fp64_context is create_fp64_context


def test_version_metadata():
    version = volumential.version

    assert version.VERSION_TEXT.startswith(
        ".".join(str(part) for part in version.VERSION)
    )
    assert volumential.volumential_version == version.VERSION_TEXT
    assert version.KERNEL_VERSION[0] == version.VERSION
    assert set(version.__all__) == {
        "KERNEL_VERSION",
        "LOOPY_LANG_VERSION",
        "VERSION",
        "VERSION_STATUS",
        "VERSION_TEXT",
    }


def test_caching_switches_round_trip():
    original = volumential.CACHING_ENABLED
    try:
        volumential.set_caching_enabled(not original)
        assert volumential.CACHING_ENABLED is (not original)

        with volumential.CacheMode(original):
            assert volumential.CACHING_ENABLED is original
        assert volumential.CACHING_ENABLED is (not original)
    finally:
        volumential.set_caching_enabled(original)

    assert volumential.CACHING_ENABLED is original


def test_optimization_switch_round_trip():
    original = volumential.OPT_ENABLED
    try:
        volumential.set_optimization_enabled(not original)
        assert volumential.OPT_ENABLED is (not original)
    finally:
        volumential.set_optimization_enabled(original)

    assert volumential.OPT_ENABLED is original
