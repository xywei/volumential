# SPDX-License-Identifier: MIT
"""Version metadata for :mod:`volumential`.

This module owns the package version tuple and its text form.
"""


def _resolve_git_revision() -> str | None:
    """Return the Git revision of the source tree, or ``None`` outside Git."""
    # Generated `_git_rev.py` files can linger in local trees and become stale.
    # Always prefer a live git query.
    try:
        from pytools import find_module_git_revision
    except ImportError:
        return None

    try:
        return find_module_git_revision(__file__, n_levels_up=1)
    except OSError:
        return None


# The source revision, for diagnostics.
_git_rev = _resolve_git_revision()

__all__ = [
    "VERSION",
    "VERSION_STATUS",
    "VERSION_TEXT",
]

#: The package version as a tuple of integers.
VERSION = (2026, 1)

#: Pre-release suffix appended to :data:`VERSION_TEXT`.
VERSION_STATUS = ""

#: The package version as a string.
VERSION_TEXT = ".".join(str(i) for i in VERSION) + VERSION_STATUS

# vim: ft=pyopencl
