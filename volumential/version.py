"""Version and kernel-revision metadata for :mod:`volumential`.

This module owns the package version tuple and its text form, plus the
revision token that is mixed into generated-kernel cache keys so that cached
:mod:`loopy` binaries are not reused across source changes.
"""

__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

# {{{ find install- or run-time git revision

import os
from hashlib import blake2b
from pathlib import Path


def _fallback_kernel_revision() -> str:
    """Return a fingerprint of the modules that define generated kernels.

    This is the revision in :data:`KERNEL_VERSION`. It hashes the content of
    the kernel-defining modules, so it moves exactly when one of them
    changes: a commit that touches none of them keeps the cached kernels, and
    an uncommitted edit to one of them invalidates them. The name and the
    ``nogit-`` prefix are historical; the token used to be only the fallback
    for installs outside a Git checkout.
    """
    source_root = Path(__file__).resolve().parent
    fingerprint = blake2b(digest_size=12)

    rel_paths = [
        "version.py",
        "volume_fmm.py",
        "list1.py",
        "nearfield_potential_table.py",
        # Two re-export shims, kept for the installed layouts that still ship
        # them.  Neither defines generated-kernel code any more, so on its own
        # neither moves the token when that code changes; the implementation
        # modules each shim now fronts are listed with it.
        "expansion_wrangler_fpnd.py",
        "tools.py",
        "kernel_cache.py",
        "expression_eval.py",
        "box_operators.py",
    ]
    # Sorted so the digest does not depend on directory iteration order.
    rel_paths += sorted(
        f"wranglers/{module_path.name}"
        for module_path in (source_root / "wranglers").glob("*.py")
    )

    for rel_path in rel_paths:
        try:
            payload = (source_root / rel_path).read_bytes()
        except OSError:
            continue

        fingerprint.update(rel_path.encode("utf-8"))
        fingerprint.update(b"\0")
        fingerprint.update(payload)

    return f"nogit-{fingerprint.hexdigest()}"


def _resolve_git_revision() -> str | None:
    """Return the Git revision of the source tree.

    Outside a Git checkout, return ``_fallback_kernel_revision()`` instead.
    Kept for diagnostics only: :data:`KERNEL_VERSION` does not use it, since a
    commit that touches no kernel code must not invalidate the kernel cache.
    """
    if os.environ.get("AKPYTHON_EXEC_FROM_WITHIN_WITHIN_SETUP_PY") is not None:
        # We're just being exec'd by setup.py. We can't import anything.
        return None

    # Generated `_git_rev.py` files can linger in local trees and become stale.
    # Always prefer a live git query; if unavailable, derive a content hash.
    from pytools import find_module_git_revision

    runtime_git_rev = find_module_git_revision(__file__, n_levels_up=1)
    if runtime_git_rev is not None:
        return runtime_git_rev

    return _fallback_kernel_revision()


# The source revision, for diagnostics; not part of KERNEL_VERSION.
_git_rev = _resolve_git_revision()

# }}}

__all__ = [
    "KERNEL_VERSION",
    "LOOPY_LANG_VERSION",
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

#: Revision token mixed into generated-kernel cache keys, so that cached
#: :mod:`loopy` kernels are not reused across changes to the code that
#: generates them. Its middle entry is a fingerprint of the content of the
#: kernel-defining modules (``nogit-<hex>``), not the Git revision, so a
#: commit that touches none of those modules keeps the cache.
KERNEL_VERSION = (VERSION, _fallback_kernel_revision(), 0)

#: The :mod:`loopy` language version the generated kernels are written in.
LOOPY_LANG_VERSION = (2018, 2)

# vim: ft=pyopencl
