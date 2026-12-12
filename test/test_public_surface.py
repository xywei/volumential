# SPDX-License-Identifier: MIT
"""Guard the top-level public surface of :mod:`volumential`.

These checks are import-level only: they pin the names that
``volumential/__init__.py`` and ``volumential/version.py`` promise, so that
reorganizing the package cannot silently drop one.
"""

import pytest

import volumential
import volumential.version
from volumential.nearfield_potential_table import NearFieldInteractionTable
from volumential.singular_integral_2d import box_quad
from volumential.table_manager import NearFieldInteractionTableManager


EXPECTED_TOP_LEVEL_NAMES = (
    "CACHING_ENABLED",
    "CacheMode",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "OPT_ENABLED",
    "box_quad",
    "code_cache",
    "nearfield_potential_table",
    "set_caching_enabled",
    "set_optimization_enabled",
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
    assert volumential.box_quad is box_quad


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
