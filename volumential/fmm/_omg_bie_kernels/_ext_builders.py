# SPDX-License-Identifier: MIT
"""Bounded SHA-256 verified ``AOTExternalCModule`` for irreducible OMG builders.

Retains ONLY the 2 genuinely irreducible algorithmic data-structure builders
that require dynamic heap-resized struct arrays or global stamp/FIFO BFS:

1. ``mg_extract_leaf_curl_csr_f64``: 2-phase heapsort-merge CSR extraction
   over 3-component sparse surface-curl triplets with bit-packed ``uint64_t``
   keys and duplicate-key coalescing.
2. ``mg_batched_leaf_topo_bfs_i32``: global entity stamp-table + FIFO queue
   BFS connected-component sheet partitioning and boundary detection.

All 20 numerical, linear-algebra, CSR sweep, quadrature, and OpenMP thread
control helpers formerly in ``_omg_bie_kernels.py`` have been retired onto
checked Loopty ``v0.20.0`` kernels, ``loopty.linalg``, ``StageBundle``, and
``loopty.runtime.set_num_threads``.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from pathlib import Path
from typing import Any

from volumential._native.builder import (
    build_external_c_aot_library,
    default_aot_output_dir,
)
from volumential._runtime.native_compile import load_verified_aot_library


_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

EXTERNAL_C_HELPER_RATIONALE: dict[str, str] = {
    "mg_extract_leaf_curl_csr_f64": (
        "Two-phase heapsort-merge CSR builder with dynamically resized "
        "thread-private struct buffers (uint64_t bit-packed (row, col) key + "
        "3 doubles) and streaming duplicate-key coalescing across variable leaves."
    ),
    "mg_batched_leaf_topo_bfs_i32": (
        "Dynamic graph BFS connected-component partitioning and boundary "
        "detection over global entity adjacency CSR using a monotonic stamp "
        "table and variable-length FIFO queue."
    ),
}

_OMG_EXT_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    uint64_t key;
    double v0;
    double v1;
    double v2;
} mg_curl_entry_t;

static void mg_heapsort_curl_entries(mg_curl_entry_t *arr, int64_t n) {
    for (int64_t start = (n - 2) / 2; start >= 0; --start) {
        int64_t root = start;
        while (2 * root + 1 < n) {
            int64_t child = 2 * root + 1;
            int64_t sw = root;
            if (arr[sw].key < arr[child].key) sw = child;
            if (child + 1 < n && arr[sw].key < arr[child + 1].key) {
                sw = child + 1;
            }
            if (sw == root) break;
            mg_curl_entry_t tmp = arr[root];
            arr[root] = arr[sw];
            arr[sw] = tmp;
            root = sw;
        }
    }
    for (int64_t end = n - 1; end > 0; --end) {
        mg_curl_entry_t tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        int64_t root = 0;
        while (2 * root + 1 < end) {
            int64_t child = 2 * root + 1;
            int64_t sw = root;
            if (arr[sw].key < arr[child].key) sw = child;
            if (child + 1 < end && arr[sw].key < arr[child + 1].key) {
                sw = child + 1;
            }
            if (sw == root) break;
            mg_curl_entry_t t2 = arr[root];
            arr[root] = arr[sw];
            arr[sw] = t2;
            root = sw;
        }
    }
}

void mg_extract_leaf_curl_csr_f64(
    int32_t phase,
    int32_t same_pattern,
    int32_t n_leaves,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *perm,
    const int32_t *c0_ip,
    const int32_t *c0_ix,
    const double *c0_dt,
    const int32_t *c1_ip,
    const int32_t *c1_ix,
    const double *c1_dt,
    const int32_t *c2_ip,
    const int32_t *c2_ix,
    const double *c2_dt,
    int64_t *aq_starts,
    int64_t *aq_ends,
    int64_t *nnz_starts,
    int64_t *nnz_ends,
    int64_t *out_aq_idx,
    int64_t *out_row_counts,
    int32_t *out_col_idx,
    double *out_v0,
    double *out_v1,
    double *out_v2,
    int32_t n_threads
) {
    (void)n_threads;
    #pragma omp parallel
    {
        size_t cap = 0;
        mg_curl_entry_t *buf = NULL;
        #pragma omp for schedule(dynamic, 8)
        for (int b = 0; b < n_leaves; ++b) {
            int64_t s0 = leaf_starts[b];
            int64_t s1 = leaf_ends[b];
            int64_t nb = s1 - s0;
            int64_t raw_cnt = 0;
            for (int64_t j = 0; j < nb; ++j) {
                int64_t gc = perm[s0 + j];
                raw_cnt += (int64_t)(c0_ip[gc + 1] - c0_ip[gc]);
                if (!same_pattern) {
                    raw_cnt += (int64_t)(c1_ip[gc + 1] - c1_ip[gc]);
                    raw_cnt += (int64_t)(c2_ip[gc + 1] - c2_ip[gc]);
                }
            }
            if (raw_cnt == 0) {
                if (phase == 0) {
                    aq_starts[b] = 0;
                    nnz_starts[b] = 0;
                }
                continue;
            }
            if ((size_t)raw_cnt > cap) {
                mg_curl_entry_t *nbuf = (mg_curl_entry_t *)realloc(
                    buf, (size_t)raw_cnt * sizeof(mg_curl_entry_t)
                );
                if (!nbuf) continue;
                buf = nbuf;
                cap = (size_t)raw_cnt;
            }
            int64_t pos = 0;
            if (same_pattern) {
                for (int64_t j = 0; j < nb; ++j) {
                    int64_t gc = perm[s0 + j];
                    int32_t p0 = c0_ip[gc];
                    int32_t p1 = c0_ip[gc + 1];
                    uint64_t ju = (uint64_t)(uint32_t)j;
                    for (int32_t p = p0; p < p1; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c0_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = c0_dt[p];
                        buf[pos].v1 = c1_dt[p];
                        buf[pos].v2 = c2_dt[p];
                        ++pos;
                    }
                }
            } else {
                for (int64_t j = 0; j < nb; ++j) {
                    int64_t gc = perm[s0 + j];
                    uint64_t ju = (uint64_t)(uint32_t)j;
                    for (int32_t p = c0_ip[gc]; p < c0_ip[gc + 1]; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c0_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = c0_dt[p];
                        buf[pos].v1 = 0.0;
                        buf[pos].v2 = 0.0;
                        ++pos;
                    }
                    for (int32_t p = c1_ip[gc]; p < c1_ip[gc + 1]; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c1_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = 0.0;
                        buf[pos].v1 = c1_dt[p];
                        buf[pos].v2 = 0.0;
                        ++pos;
                    }
                    for (int32_t p = c2_ip[gc]; p < c2_ip[gc + 1]; ++p) {
                        uint64_t ru = (uint64_t)(uint32_t)c2_ix[p];
                        buf[pos].key = (ru << 32) | ju;
                        buf[pos].v0 = 0.0;
                        buf[pos].v1 = 0.0;
                        buf[pos].v2 = c2_dt[p];
                        ++pos;
                    }
                }
            }
            mg_heapsort_curl_entries(buf, pos);
            int64_t n_u = 0;
            int64_t n_rows = 0;
            int64_t prev_r = -1;
            int64_t q_base = (phase == 1) ? aq_starts[b] : 0;
            int64_t z_base = (phase == 1) ? nnz_starts[b] : 0;
            int64_t i = 0;
            while (i < pos) {
                uint64_t k = buf[i].key;
                double a0 = buf[i].v0;
                double a1 = buf[i].v1;
                double a2 = buf[i].v2;
                ++i;
                while (i < pos && buf[i].key == k) {
                    a0 += buf[i].v0;
                    a1 += buf[i].v1;
                    a2 += buf[i].v2;
                    ++i;
                }
                if (a0 == 0.0 && a1 == 0.0 && a2 == 0.0) continue;
                int64_t r_id = (int64_t)(k >> 32);
                int32_t c_id = (int32_t)(k & 0xFFFFFFFFULL);
                if (r_id != prev_r) {
                    if (phase == 1) {
                        out_aq_idx[q_base + n_rows] = r_id;
                        out_row_counts[q_base + n_rows] = 0;
                    }
                    prev_r = r_id;
                    ++n_rows;
                }
                if (phase == 1) {
                    out_row_counts[q_base + n_rows - 1] += 1;
                    out_col_idx[z_base + n_u] = c_id;
                    out_v0[z_base + n_u] = a0;
                    out_v1[z_base + n_u] = a1;
                    out_v2[z_base + n_u] = a2;
                }
                ++n_u;
            }
            if (phase == 0) {
                aq_starts[b] = n_rows;
                nnz_starts[b] = n_u;
            } else {
                (void)aq_ends;
                (void)nnz_ends;
            }
        }
        free(buf);
    }
}

void mg_batched_leaf_topo_bfs_i32(
    int32_t n_leaves,
    int32_t n_entities,
    int32_t has_node_elem,
    int32_t has_comp_ids,
    int32_t has_straddling,
    const int64_t *leaf_starts,
    const int64_t *leaf_ends,
    const int64_t *perm,
    const int32_t *nbr_indptr,
    const int32_t *nbr_indices,
    const int64_t *node_elem,
    const int64_t *comp_ids,
    const int32_t *straddling_flags,
    int32_t *out_sheet_id,
    int32_t *out_leaf_n_sheets,
    int32_t *out_is_boundary
) {
    int32_t *stamp = (int32_t *)calloc((size_t)n_entities, sizeof(int32_t));
    int32_t *ent_label = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    int32_t *ent_comp = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    int32_t *queue = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    int32_t *loc_ents = (int32_t *)malloc((size_t)n_entities * sizeof(int32_t));
    if (!stamp || !ent_label || !ent_comp || !queue || !loc_ents) {
        free(stamp); free(ent_label); free(ent_comp);
        free(queue); free(loc_ents);
        return;
    }
    for (int b = 0; b < n_leaves; ++b) {
        int64_t s0 = leaf_starts[b];
        int64_t s1 = leaf_ends[b];
        int64_t m = s1 - s0;
        int32_t st = b + 1;
        int32_t n_loc_e = 0;
        for (int64_t p = 0; p < m; ++p) {
            int64_t gi = perm[s0 + p];
            int32_t ent = (has_node_elem != 0)
                ? (int32_t)node_elem[gi]
                : (int32_t)gi;
            if (stamp[ent] != st) {
                stamp[ent] = st;
                ent_label[ent] = -1;
                ent_comp[ent] = (has_comp_ids != 0) ? (int32_t)comp_ids[gi] : -1;
                loc_ents[n_loc_e++] = ent;
            }
        }
        int32_t cur_sh = 0;
        for (int32_t idx = 0; idx < n_loc_e; ++idx) {
            int32_t e0 = loc_ents[idx];
            if (ent_label[e0] != -1) continue;
            ent_label[e0] = cur_sh;
            int32_t c0 = ent_comp[e0];
            int32_t qh = 0, qt = 0;
            queue[qt++] = e0;
            while (qh < qt) {
                int32_t ec = queue[qh++];
                int32_t p0 = nbr_indptr[ec];
                int32_t p1 = nbr_indptr[ec + 1];
                for (int32_t p = p0; p < p1; ++p) {
                    int32_t en = nbr_indices[p];
                    if (stamp[en] != st || ent_label[en] != -1) continue;
                    if (has_comp_ids != 0 && ent_comp[en] != c0) continue;
                    ent_label[en] = cur_sh;
                    queue[qt++] = en;
                }
            }
            ++cur_sh;
        }
        out_leaf_n_sheets[b] = cur_sh;
        for (int64_t p = 0; p < m; ++p) {
            int64_t gi = perm[s0 + p];
            int32_t ent = (has_node_elem != 0)
                ? (int32_t)node_elem[gi]
                : (int32_t)gi;
            int32_t lbl = ent_label[ent];
            out_sheet_id[s0 + p] = lbl;
            int32_t is_b = (has_straddling != 0 && straddling_flags[ent])
                ? 1
                : 0;
            if (!is_b) {
                int32_t p0 = nbr_indptr[ent];
                int32_t p1 = nbr_indptr[ent + 1];
                for (int32_t q = p0; q < p1; ++q) {
                    int32_t en = nbr_indices[q];
                    if (stamp[en] != st || ent_label[en] != lbl) {
                        is_b = 1;
                        break;
                    }
                }
            }
            out_is_boundary[s0 + p] = is_b;
        }
    }
    free(stamp);
    free(ent_label);
    free(ent_comp);
    free(queue);
    free(loc_ents);
}
"""


def _omg_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return ``AOTExternalCFunc`` descriptors for the 2 irreducible builders."""
    return (
        {
            "name": "mg_extract_leaf_curl_csr_f64",
            "arg_names": (
                "phase",
                "same_pattern",
                "n_leaves",
                "leaf_starts",
                "leaf_ends",
                "perm",
                "c0_ip",
                "c0_ix",
                "c0_dt",
                "c1_ip",
                "c1_ix",
                "c1_dt",
                "c2_ip",
                "c2_ix",
                "c2_dt",
                "aq_starts",
                "aq_ends",
                "nnz_starts",
                "nnz_ends",
                "out_aq_idx",
                "out_row_counts",
                "out_col_idx",
                "out_v0",
                "out_v1",
                "out_v2",
                "n_threads",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "const int32 *",
                "const float64 *",
                "const int32 *",
                "const int32 *",
                "const float64 *",
                "const int32 *",
                "const int32 *",
                "const float64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int64 *",
                "int32 *",
                "float64 *",
                "float64 *",
                "float64 *",
                "int32",
            ),
        },
        {
            "name": "mg_batched_leaf_topo_bfs_i32",
            "arg_names": (
                "n_leaves",
                "n_entities",
                "has_node_elem",
                "has_comp_ids",
                "has_straddling",
                "leaf_starts",
                "leaf_ends",
                "perm",
                "nbr_indptr",
                "nbr_indices",
                "node_elem",
                "comp_ids",
                "straddling_flags",
                "out_sheet_id",
                "out_leaf_n_sheets",
                "out_is_boundary",
            ),
            "arg_dtypes": (
                "int32",
                "int32",
                "int32",
                "int32",
                "int32",
                "const int64 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "const int32 *",
                "const int64 *",
                "const int64 *",
                "const int32 *",
                "int32 *",
                "int32 *",
                "int32 *",
            ),
        },
    )


_EXT_LIB_LOCK = threading.Lock()
_EXT_LIB_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_EXT_EXTRA_CFLAGS_OMG: tuple[str, ...] = (
    "-funroll-loops",
    "-fno-math-errno",
    "-fno-trapping-math",
)


def _load_omg_ext_c_lib() -> Any | None:
    """Compile (once, SHA-256 disk-cached) and load the 2 external C builders."""
    if _EXT_LIB_STATE["initialized"]:
        return _EXT_LIB_STATE["handle"]
    with _EXT_LIB_LOCK:
        if _EXT_LIB_STATE["initialized"]:
            return _EXT_LIB_STATE["handle"]
        key_bytes = (
            _OMG_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS_OMG)
        ).encode("utf-8")
        digest = hashlib.sha256(key_bytes).hexdigest()[:16]
        lib_name = f"volumential_omg_ext_{digest}"
        out_dir = default_aot_output_dir(f"omg_ext_{digest}", target="native")
        so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
        manifest_path = out_dir / "manifest.json"
        handle: Any | None = None
        if so_path.is_file() and manifest_path.is_file():
            try:
                handle = load_verified_aot_library(
                    so_path, manifest_path=manifest_path, verify_sha256=True
                )
            except Exception:
                handle = None
        if handle is None:
            for omp, march in ((True, True), (False, True), (False, False)):
                try:
                    art = build_external_c_aot_library(
                        lib_name,
                        _OMG_EXT_C_SOURCE,
                        _omg_ext_func_specs(),
                        output_dir=out_dir,
                        target="native",
                        extra_cflags=_EXT_EXTRA_CFLAGS_OMG,
                        link_libs=("m",),
                        openmp=omp,
                        opt_level=3,
                        march_native=march,
                        description=(
                            "Octree BIE multigrid irreducible data-structure "
                            "builders (heapsort-merge curl CSR extraction, "
                            "graph BFS sheet partitioning)"
                        ),
                    )
                    handle = load_verified_aot_library(
                        Path(art.shared_lib_path),
                        manifest_path=Path(art.manifest_path),
                        verify_sha256=True,
                    )
                    break
                except Exception:
                    continue
        _EXT_LIB_STATE["handle"] = handle
        _EXT_LIB_STATE["initialized"] = True
        return _EXT_LIB_STATE["handle"]
