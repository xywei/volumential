# SPDX-License-Identifier: MIT
"""Memory of the NumPy arrays that an object holds."""

from __future__ import annotations

from typing import Any

import numpy as np


def retained_bytes(*objects: Any, seen: set[int] | None = None) -> int:
    """Return the bytes of all arrays that can be reached from *objects*.

    This follows dictionaries, lists, tuples and the attributes of objects whose
    class is defined in this package. A view counts as the whole array that it
    keeps alive, and each such array counts once.

    :arg seen: Ids of what is counted already. It is updated, so that a second
        call with the same set does not count shared arrays again. The objects
        of the first call must be alive until then.
    """
    seen = set() if seen is None else seen
    total = 0
    stack = list(objects)
    while stack:
        obj = stack.pop()
        if isinstance(obj, np.ndarray):
            while isinstance(obj.base, np.ndarray):
                obj = obj.base
            if id(obj) not in seen:
                seen.add(id(obj))
                total += int(obj.nbytes)
            continue
        if isinstance(obj, dict):
            parts = obj.values()
        elif isinstance(obj, (list, tuple)):
            parts = obj
        elif type(obj).__module__.startswith("volumential."):
            parts = getattr(obj, "__dict__", {}).values()
        else:
            continue
        if id(obj) not in seen:
            seen.add(id(obj))
            stack.extend(parts)
    return total


__all__ = ["retained_bytes"]
