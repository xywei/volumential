# SPDX-License-Identifier: MIT
"""Compatibility facade for :mod:`volumential.tables.orbits`."""

from volumential.tables import orbits as _orbits


def __getattr__(name: str):
    return getattr(_orbits, name)
