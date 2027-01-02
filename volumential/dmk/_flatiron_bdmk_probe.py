# SPDX-License-Identifier: MIT
"""POSIX ``dlopen``/``dlsym`` shared-library symbol probe for Flatiron ``BoxDMK``."""

from __future__ import annotations

import functools
import os
import sys
from typing import TYPE_CHECKING

import numpy as np


if TYPE_CHECKING:
    import loopty.backends.foreign_ffi

_PROBE_DLOPEN_C_SOURCE: str = """
static void _vol_boxdmk_write_err(
    const char *msg, int64_t err_cap, uint32_t *err_bytes
) {
    if (err_cap <= 0 || err_bytes == NULL) return;
    int64_t i = 0;
    if (msg != NULL)
        for (; i + 1 < err_cap && msg[i] != '\\0'; ++i)
            err_bytes[i] = (uint32_t)(unsigned char)msg[i];
    err_bytes[i] = 0u;
}
int32_t vol_boxdmk_probe_symbol(
    int64_t path_len, const uint32_t *path_bytes,
    int64_t sym_len, const uint32_t *sym_bytes,
    int64_t err_cap, uint32_t *err_bytes
) {
    char pbuf[4096], sbuf[256];
    if (path_len <= 0 || path_len >= (int64_t)sizeof(pbuf)) {
        _vol_boxdmk_write_err("library path empty or too long", err_cap, err_bytes);
        return 1;
    }
    if (sym_len <= 0 || sym_len >= (int64_t)sizeof(sbuf)) {
        _vol_boxdmk_write_err("symbol name empty or too long", err_cap, err_bytes);
        return 2;
    }
    for (int64_t i = 0; i < path_len; ++i) pbuf[i] = (char)(path_bytes[i] & 0xffu);
    pbuf[path_len] = '\\0';
    for (int64_t i = 0; i < sym_len; ++i) sbuf[i] = (char)(sym_bytes[i] & 0xffu);
    sbuf[sym_len] = '\\0';
    dlerror();
    void *h = dlopen(pbuf, RTLD_LAZY | RTLD_LOCAL);
    if (h == NULL) {
        const char *m = dlerror();
        _vol_boxdmk_write_err(m ? m : "dlopen failed", err_cap, err_bytes);
        return 1;
    }
    dlerror();
    void *s = dlsym(h, sbuf);
    const char *se = dlerror();
    if (s == NULL || se != NULL) {
        _vol_boxdmk_write_err(se ? se : "symbol not found", err_cap, err_bytes);
        dlclose(h);
        return 2;
    }
    dlclose(h);
    _vol_boxdmk_write_err("", err_cap, err_bytes);
    return 0;
}
"""


@functools.lru_cache(maxsize=1)
def _get_symbol_probe_compiled() -> loopty.backends.foreign_ffi.CompiledForeignFunc:
    """Compile and cache the ``@loopty.foreign`` ``dlopen``/``dlsym`` probe."""
    from loopty import Arr, Fin, Int, dims, foreign
    from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule
    from loopty.backends.foreign_ffi import compile_foreign_func
    from loopty.ir.lir import I32, U32

    mod = AOTExternalCModule(
        name="vol_boxdmk_dlopen_probe",
        c_source=_PROBE_DLOPEN_C_SOURCE,
        functions=(AOTExternalCFunc(
            name="vol_boxdmk_probe_symbol",
            arg_names=("path_len", "path_bytes", "sym_len", "sym_bytes",
                       "err_cap", "err_bytes"),
            arg_dtypes=("i64", "u32*", "i64", "u32*", "i64", "u32*"),
            restype="i32", readonly=(False, True, False, True, False, False),
            description="POSIX dlopen/dlsym probe without aborting on missing libs.",
        ),),
        includes=("<dlfcn.h>", "<stddef.h>", "<stdint.h>"),
        link_libs=("dl",) if sys.platform.startswith("linux") else (),
    )
    pl, sl, ec = dims("p_len s_len e_cap")

    @foreign(
        symbol="vol_boxdmk_probe_symbol", library=mod, abi="c",
        reads=("path_bytes", "sym_bytes"), writes=("err_bytes",),
        thread_safe=False, pure=False,
    )
    def _probe(
        path_len: Int, path_bytes: Arr[Fin[pl], U32],  # type: ignore[valid-type]
        sym_len: Int, sym_bytes: Arr[Fin[sl], U32],  # type: ignore[valid-type]
        err_cap: Int, err_bytes: Arr[Fin[ec], U32],  # type: ignore[valid-type]
    ) -> I32: ...  # type: ignore[valid-type]

    return compile_foreign_func(_probe, cache=True)


def _probe_shared_library_symbol(candidate: str, symbol: str) -> tuple[int, str]:
    """Return ``(status, message)`` where status is 0=ok, 1=dlopen, 2=dlsym."""
    if (os.sep in candidate or "/" in candidate) and not os.path.exists(candidate):
        return (1, "No such file or directory")
    pr, sr = os.fsencode(candidate), symbol.encode("utf-8")
    if not pr:
        return (1, "Empty library path")
    if not sr:
        return (2, "Empty symbol name")
    pa = np.ascontiguousarray(np.frombuffer(pr, np.uint8).astype(np.uint32))
    sa = np.ascontiguousarray(np.frombuffer(sr, np.uint8).astype(np.uint32))
    ea = np.zeros(512, dtype=np.uint32)
    rc = int(_get_symbol_probe_compiled()(
        int(pa.size), pa, int(sa.size), sa, int(ea.size), ea
    ))
    zs = np.flatnonzero(ea == 0)
    end = int(zs[0]) if zs.size else int(ea.size)
    return (rc, bytes((ea[:end] & 0xFF).astype(np.uint8)).decode("utf-8", "replace"))
