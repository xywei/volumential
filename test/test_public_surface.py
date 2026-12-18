# SPDX-License-Identifier: MIT
"""Guard the top-level public surface of :mod:`volumential`.

These checks are import-level only: they pin the names that
``volumential/__init__.py`` and ``volumential/version.py`` promise, so that
reorganizing the package cannot silently drop one.
"""

import pytest

import volumential
from volumential import dmk, version as volumential_version_mod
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
    "DuffyBuildConfig",
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "V",
    "VERSION",
    "VERSION_TEXT",
    "VolumePotentialSource",
    "build_geometry_info",
    "create_array_context",
    "create_fp64_context",
    "dmk",
    "drive_volume_fmm",
    "extensions",
    "fmm",
    "interpolate_volume_potential",
    "kernels",
    "mesh",
    "source",
    "tables",
    "volumential_version",
)

REMOVED_LEGACY_CACHE_NAMES = (
    "CACHING_ENABLED",
    "CacheMode",
    "OPT_ENABLED",
    "code_cache",
    "set_caching_enabled",
    "set_optimization_enabled",
)


def test_all_is_declared_and_complete():
    assert set(EXPECTED_TOP_LEVEL_NAMES) <= set(volumential.__all__)


@pytest.mark.parametrize("name", EXPECTED_TOP_LEVEL_NAMES)
def test_exported_name_resolves(name):
    assert hasattr(volumential, name)


@pytest.mark.parametrize("name", REMOVED_LEGACY_CACHE_NAMES)
def test_removed_legacy_cache_names_absent(name):
    assert not hasattr(volumential, name)
    assert name not in volumential.__all__


def test_reexports_match_their_defining_modules():
    assert volumential.dmk is dmk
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
    version = volumential_version_mod

    assert version.VERSION_TEXT.startswith(
        ".".join(str(part) for part in version.VERSION)
    )
    assert volumential.volumential_version == version.VERSION_TEXT
    assert set(version.__all__) == {
        "VERSION",
        "VERSION_STATUS",
        "VERSION_TEXT",
    }
    for removed in (
        "KERNEL_VERSION",
        "LOOPY_LANG_VERSION",
        "_fallback_kernel_revision",
    ):
        assert not hasattr(version, removed)
