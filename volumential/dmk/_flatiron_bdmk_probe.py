# SPDX-License-Identifier: MIT
"""POSIX ``dlopen``/``dlsym`` shared-library symbol probe for Flatiron ``BoxDMK``.

Compiles a tiny ``@loopty.foreign`` C probe that checks whether a shared library
can be opened and exports the expected ``boxdmk_bdmk`` / ``bdmk_`` symbol
without aborting on missing libraries or introducing raw ``ctypes.CDLL`` glue.
"""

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
    if (msg != NULL) {
        for (; i + 1 < err_cap && msg[i] != '\\0'; ++i) {
            err_bytes[i] = (uint32_t)(unsigned char)msg[i];
        }
    }
    err_bytes[i] = 0u;
}

int32_t vol_boxdmk_probe_symbol(
    int64_t path_len,
    const uint32_t *path_bytes,
    int64_t sym_len,
    const uint32_t *sym_bytes,
    int64_t err_cap,
    uint32_t *err_bytes
) {
    char path_buf[4096];
    char sym_buf[256];
    if (path_len <= 0 || path_len >= (int64_t)sizeof(path_buf)) {
        _vol_boxdmk_write_err(
            "library path empty or too long", err_cap, err_bytes
        );
        return 1;
    }
    if (sym_len <= 0 || sym_len >= (int64_t)sizeof(sym_buf)) {
        _vol_boxdmk_write_err(
            "symbol name empty or too long", err_cap, err_bytes
        );
        return 2;
    }
    for (int64_t i = 0; i < path_len; ++i) {
        path_buf[i] = (char)(path_bytes[i] & 0xffu);
    }
    path_buf[path_len] = '\\0';
    for (int64_t i = 0; i < sym_len; ++i) {
        sym_buf[i] = (char)(sym_bytes[i] & 0xffu);
    }
    sym_buf[sym_len] = '\\0';

    dlerror();
    void *handle = dlopen(path_buf, RTLD_LAZY | RTLD_LOCAL);
    if (handle == NULL) {
        const char *msg = dlerror();
        _vol_boxdmk_write_err(
            msg != NULL ? msg : "dlopen failed", err_cap, err_bytes
        );
        return 1;
    }
    dlerror();
    void *sym = dlsym(handle, sym_buf);
    const char *sym_err = dlerror();
    if (sym == NULL || sym_err != NULL) {
        _vol_boxdmk_write_err(
            sym_err != NULL ? sym_err : "symbol not found", err_cap, err_bytes
        );
        dlclose(handle);
        return 2;
    }
    dlclose(handle);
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

    probe_mod = AOTExternalCModule(
        name="vol_boxdmk_dlopen_probe",
        c_source=_PROBE_DLOPEN_C_SOURCE,
        functions=(
            AOTExternalCFunc(
                name="vol_boxdmk_probe_symbol",
                arg_names=(
                    "path_len",
                    "path_bytes",
                    "sym_len",
                    "sym_bytes",
                    "err_cap",
                    "err_bytes",
                ),
                arg_dtypes=("i64", "u32*", "i64", "u32*", "i64", "u32*"),
                restype="i32",
                readonly=(False, True, False, True, False, False),
                description=(
                    "Probe shared library loadability and symbol export via "
                    "POSIX dlopen/dlsym without aborting on missing libraries."
                ),
            ),
        ),
        includes=("<dlfcn.h>", "<stddef.h>", "<stdint.h>"),
        link_libs=("dl",) if sys.platform.startswith("linux") else (),
    )

    p_len, s_len, e_cap = dims("p_len s_len e_cap")

    @foreign(
        symbol="vol_boxdmk_probe_symbol",
        library=probe_mod,
        abi="c",
        reads=("path_bytes", "sym_bytes"),
        writes=("err_bytes",),
        thread_safe=False,
        pure=False,
    )
    def _vol_boxdmk_probe(
        path_len: Int,
        path_bytes: Arr[Fin[p_len], U32],  # type: ignore[valid-type]
        sym_len: Int,
        sym_bytes: Arr[Fin[s_len], U32],  # type: ignore[valid-type]
        err_cap: Int,
        err_bytes: Arr[Fin[e_cap], U32],  # type: ignore[valid-type]
    ) -> I32: ...  # type: ignore[valid-type]

    return compile_foreign_func(_vol_boxdmk_probe, cache=True)


def _probe_shared_library_symbol(
    candidate: str, symbol: str
) -> tuple[int, str]:
    """Return ``(status, message)`` where status is 0=ok, 1=dlopen, 2=dlsym."""
    if (os.sep in candidate or "/" in candidate) and not os.path.exists(candidate):
        return (1, "No such file or directory")

    path_raw = os.fsencode(candidate)
    sym_raw = symbol.encode("utf-8")
    if not path_raw:
        return (1, "Empty library path")
    if not sym_raw:
        return (2, "Empty symbol name")

    path_arr = np.ascontiguousarray(
        np.frombuffer(path_raw, dtype=np.uint8).astype(np.uint32)
    )
    sym_arr = np.ascontiguousarray(
        np.frombuffer(sym_raw, dtype=np.uint8).astype(np.uint32)
    )
    err_arr = np.zeros(512, dtype=np.uint32)
    probe_fn = _get_symbol_probe_compiled()
    rc = int(
        probe_fn(
            int(path_arr.size),
            path_arr,
            int(sym_arr.size),
            sym_arr,
            int(err_arr.size),
            err_arr,
        )
    )
    zero_locs = np.flatnonzero(err_arr == 0)
    end = int(zero_locs[0]) if zero_locs.size else int(err_arr.size)
    msg = bytes((err_arr[:end] & 0xFF).astype(np.uint8)).decode(
        "utf-8", errors="replace"
    )
    return (rc, msg)
