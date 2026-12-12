# SPDX-License-Identifier: MIT
"""Miscellaneous host-side utilities and re-exports."""

import logging
from pathlib import Path
from types import ModuleType

from volumential.expression_eval import ScalarFieldExpressionEvaluation
from volumential.kernel_cache import KernelCacheWrapper

logger = logging.getLogger(__name__)


def clean_file(filename, new_name=None) -> None:
    """Remove or rename *filename* if it exists, ignoring missing files."""
    path = Path(filename)
    try:
        if new_name is None:
            path.unlink()
        else:
            path.rename(new_name)
    except OSError:
        logger.debug("clean_file: could not remove/rename %s", path)


def import_code(code, name, add_to_sys_modules=True) -> ModuleType:
    """Dynamically construct and execute a module from *code*."""
    module = ModuleType(name)
    if add_to_sys_modules:
        import sys

        sys.modules[name] = module
    exec(code, module.__dict__)
    return module


def generate_leading_order_filtering(dim, n_dofs):
    """Return a 1D mask marking tensor-product modes at the highest degree along any axis."""
    import numpy as np

    if dim not in (1, 2, 3):
        raise NotImplementedError(f"unsupported dimension: {dim}")
    indices = np.indices((n_dofs,) * dim)
    return np.any(indices == n_dofs - 1, axis=0).astype(np.float64).ravel()


__all__ = [
    "KernelCacheWrapper",
    "ScalarFieldExpressionEvaluation",
    "clean_file",
    "generate_leading_order_filtering",
    "import_code",
]
