# SPDX-License-Identifier: MIT
"""Embedded C99 source for the dynamic-arena adaptive tree builder."""

from __future__ import annotations


_ADAPTIVE_TREE_C_SOURCE: str = r"""
#if !defined(__wasm__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <time.h>
#endif
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline double adaptive_tree_now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#elif !defined(__wasm__)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
#else
    return 0.0;
#endif
}

typedef struct {
    size_t used;
    size_t peak;
    size_t limit;
    int32_t oom_code;
} AdaptiveArenaTracker;

static void *adaptive_arena_alloc(AdaptiveArenaTracker *a, size_t nbytes) {
    if (nbytes == 0) nbytes = 1;
    if (a->used + nbytes > a->limit) {
        a->oom_code = -2;
        return NULL;
    }
    void *p = malloc(nbytes);
    if (!p) {
        a->oom_code = -1;
        return NULL;
    }
    a->used += nbytes;
    if (a->used > a->peak) a->peak = a->used;
    return p;
}

static void *adaptive_arena_calloc(
    AdaptiveArenaTracker *a, size_t count, size_t elem
) {
    size_t nbytes = count * elem;
    if (nbytes == 0) nbytes = 1;
    if (a->used + nbytes > a->limit) {
        a->oom_code = -2;
        return NULL;
    }
    void *p = calloc(count ? count : 1, elem ? elem : 1);
    if (!p) {
        a->oom_code = -1;
        return NULL;
    }
    a->used += nbytes;
    if (a->used > a->peak) a->peak = a->used;
    return p;
}

static void *adaptive_arena_realloc(
    AdaptiveArenaTracker *a, void *ptr, size_t old_bytes, size_t new_bytes
) {
    if (new_bytes == 0) new_bytes = 1;
    size_t next_used = (a->used >= old_bytes) ? (a->used - old_bytes) : 0;
    if (next_used + new_bytes > a->limit) {
        a->oom_code = -2;
        return NULL;
    }
    void *p = realloc(ptr, new_bytes);
    if (!p) {
        a->oom_code = -1;
        return NULL;
    }
    a->used = next_used + new_bytes;
    if (a->used > a->peak) a->peak = a->used;
    return p;
}

static void adaptive_arena_free(
    AdaptiveArenaTracker *a, void *ptr, size_t nbytes
) {
    if (ptr) {
        free(ptr);
        if (a->used >= nbytes) a->used -= nbytes;
        else a->used = 0;
    }
}

typedef struct {
    int32_t dim;
    int32_t same_src_tgt;
    int32_t n_src;
    int32_t n_tgt;
    int32_t n_boxes;
    int32_t n_leaves;
    int32_t max_depth;
    int32_t n_ch;

    int32_t *parent;
    int32_t *level;
    int32_t *children;
    uint8_t *is_leaf;
    int32_t *ix;
    int32_t *iy;
    int32_t *iz;
    double *cx;
    double *cy;
    double *cz;
    int32_t *level_box_starts;
    int32_t *leaf_boxes;
    int32_t *src_start;
    int32_t *src_end;
    int32_t *tgt_start;
    int32_t *tgt_end;
    int32_t *src_perm;
    int32_t *src_inv_perm;
    int32_t *tgt_perm;
    int32_t *tgt_inv_perm;
    double *sx_soa;
    double *sy_soa;
    double *sz_soa;
    double *tx_soa;
    double *ty_soa;
    double *tz_soa;

    int32_t *l1_offs;
    int32_t *l1_boxes;
    int32_t nnz_l1;
    int32_t *l2_offs;
    int32_t *l2_boxes;
    int32_t nnz_l2;
    int32_t *l3_offs;
    int32_t *l3_boxes;
    int32_t nnz_l3;
    int32_t *l4_offs;
    int32_t *l4_boxes;
    int32_t nnz_l4;

    double tree_build_s;
    double list_build_s;
    int64_t arena_bytes;
} AdaptiveTreeHandle;

static void adaptive_free_tree_handle(AdaptiveTreeHandle *h) {
    if (!h) return;
    free(h->parent);
    free(h->level);
    free(h->children);
    free(h->is_leaf);
    free(h->ix);
    free(h->iy);
    free(h->iz);
    free(h->cx);
    free(h->cy);
    free(h->cz);
    free(h->level_box_starts);
    free(h->leaf_boxes);
    free(h->src_start);
    free(h->src_end);
    free(h->tgt_start);
    free(h->tgt_end);
    free(h->src_perm);
    free(h->src_inv_perm);
    if (!h->same_src_tgt) {
        free(h->tgt_perm);
        free(h->tgt_inv_perm);
        free(h->tx_soa);
        free(h->ty_soa);
        free(h->tz_soa);
    }
    free(h->sx_soa);
    free(h->sy_soa);
    free(h->sz_soa);
    free(h->l1_offs);
    free(h->l1_boxes);
    free(h->l2_offs);
    free(h->l2_boxes);
    free(h->l3_offs);
    free(h->l3_boxes);
    free(h->l4_offs);
    free(h->l4_boxes);
    free(h);
}

static inline int32_t adaptive_boxes_adjacent(
    int32_t dim,
    int32_t la, int32_t ixa, int32_t iya, int32_t iza,
    int32_t lb, int32_t ixb, int32_t iyb, int32_t izb
) {
    if (la == lb) {
        int32_t dx = ixa - ixb;
        int32_t dy = iya - iyb;
        if (dx < -1 || dx > 1 || dy < -1 || dy > 1) return 0;
        if (dim == 3) {
            int32_t dz = iza - izb;
            if (dz < -1 || dz > 1) return 0;
        }
        return 1;
    }
    if (la < lb) {
        int32_t t;
        t = la; la = lb; lb = t;
        t = ixa; ixa = ixb; ixb = t;
        t = iya; iya = iyb; iyb = t;
        t = iza; iza = izb; izb = t;
    }
    int32_t sh = la - lb;
    int64_t bx0 = ((int64_t)ixb) << sh;
    int64_t bx1 = ((int64_t)(ixb + 1)) << sh;
    if ((int64_t)ixa < bx0 - 1 || (int64_t)ixa > bx1) return 0;
    int64_t by0 = ((int64_t)iyb) << sh;
    int64_t by1 = ((int64_t)(iyb + 1)) << sh;
    if ((int64_t)iya < by0 - 1 || (int64_t)iya > by1) return 0;
    if (dim == 3) {
        int64_t bz0 = ((int64_t)izb) << sh;
        int64_t bz1 = ((int64_t)(izb + 1)) << sh;
        if ((int64_t)iza < bz0 - 1 || (int64_t)iza > bz1) return 0;
    }
    return 1;
}

static int32_t adaptive_grow_box_arrays(
    AdaptiveArenaTracker *a,
    AdaptiveTreeHandle *h,
    int32_t *cap_ptr,
    int32_t needed
) {
    int32_t old_cap = *cap_ptr;
    if (needed <= old_cap) return 0;
    int32_t new_cap = old_cap > 0 ? old_cap : 64;
    while (new_cap < needed) {
        if (new_cap > 100000000) return -2;
        new_cap *= 2;
    }
    int32_t n_ch = h->n_ch;
    #define ADAPTIVE_GROW_FIELD(fld, type, mult) do { \
        type *tmp = (type *)adaptive_arena_realloc( \
            a, h->fld, (size_t)old_cap * (size_t)(mult) * sizeof(type), \
            (size_t)new_cap * (size_t)(mult) * sizeof(type) \
        ); \
        if (!tmp) return a->oom_code ? a->oom_code : -1; \
        h->fld = tmp; \
    } while (0)
    ADAPTIVE_GROW_FIELD(parent, int32_t, 1);
    ADAPTIVE_GROW_FIELD(level, int32_t, 1);
    ADAPTIVE_GROW_FIELD(children, int32_t, n_ch);
    ADAPTIVE_GROW_FIELD(is_leaf, uint8_t, 1);
    ADAPTIVE_GROW_FIELD(ix, int32_t, 1);
    ADAPTIVE_GROW_FIELD(iy, int32_t, 1);
    ADAPTIVE_GROW_FIELD(iz, int32_t, 1);
    ADAPTIVE_GROW_FIELD(cx, double, 1);
    ADAPTIVE_GROW_FIELD(cy, double, 1);
    ADAPTIVE_GROW_FIELD(cz, double, 1);
    ADAPTIVE_GROW_FIELD(src_start, int32_t, 1);
    ADAPTIVE_GROW_FIELD(src_end, int32_t, 1);
    ADAPTIVE_GROW_FIELD(tgt_start, int32_t, 1);
    ADAPTIVE_GROW_FIELD(tgt_end, int32_t, 1);
    #undef ADAPTIVE_GROW_FIELD
    *cap_ptr = new_cap;
    return 0;
}

int32_t adaptive_tree_build_handle(
    int32_t dim,
    int32_t n_src,
    int32_t n_tgt,
    int32_t same_src_tgt,
    const double *sx,
    const double *sy,
    const double *sz,
    const double *tx,
    const double *ty,
    const double *tz,
    double root_cx,
    double root_cy,
    double root_cz,
    double root_extent,
    int32_t max_leaf_size,
    int32_t max_level,
    int64_t max_memory_bytes,
    int64_t *handle_out
) {
    handle_out[0] = 0;
    double t0 = adaptive_tree_now_sec();

    AdaptiveArenaTracker arena;
    arena.used = 0;
    arena.peak = 0;
    arena.limit = (max_memory_bytes > 0) ? (size_t)max_memory_bytes
        : ((size_t)2 << 30);
    arena.oom_code = 0;

    AdaptiveTreeHandle *h = (AdaptiveTreeHandle *)calloc(
        1, sizeof(AdaptiveTreeHandle)
    );
    if (!h) return -1;
    h->dim = dim;
    h->same_src_tgt = same_src_tgt;
    h->n_src = n_src;
    h->n_tgt = same_src_tgt ? n_src : n_tgt;
    h->n_ch = (dim == 2) ? 4 : 8;

    int32_t cap = 256;
    if (n_src / (max_leaf_size > 0 ? max_leaf_size : 64) * 3 > cap) {
        cap = (n_src / (max_leaf_size > 0 ? max_leaf_size : 64)) * 3 + 64;
    }
    int32_t cur_cap = 0;
    if (adaptive_grow_box_arrays(&arena, h, &cur_cap, cap) != 0) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }

    h->src_perm = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(int32_t)
    );
    h->src_inv_perm = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(int32_t)
    );
    int32_t *tmp_src = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(int32_t)
    );
    int32_t *tmp_tgt = NULL;
    if (!h->src_perm || !h->src_inv_perm || !tmp_src) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(tmp_src);
        adaptive_free_tree_handle(h);
        return rc;
    }
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_src; ++i) h->src_perm[i] = i;

    if (same_src_tgt) {
        h->tgt_perm = h->src_perm;
        h->tgt_inv_perm = h->src_inv_perm;
    } else {
        h->tgt_perm = (int32_t *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(int32_t)
        );
        h->tgt_inv_perm = (int32_t *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(int32_t)
        );
        tmp_tgt = (int32_t *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(int32_t)
        );
        if (!h->tgt_perm || !h->tgt_inv_perm || !tmp_tgt) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            free(tmp_src);
            free(tmp_tgt);
            adaptive_free_tree_handle(h);
            return rc;
        }
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < n_tgt; ++i) h->tgt_perm[i] = i;
    }

    h->parent[0] = -1;
    h->level[0] = 0;
    for (int32_t q = 0; q < h->n_ch; ++q) h->children[q] = -1;
    h->is_leaf[0] = 0;
    h->ix[0] = 0; h->iy[0] = 0; h->iz[0] = 0;
    h->cx[0] = root_cx; h->cy[0] = root_cy; h->cz[0] = root_cz;
    h->src_start[0] = 0; h->src_end[0] = n_src;
    h->tgt_start[0] = 0; h->tgt_end[0] = h->n_tgt;
    h->n_boxes = 1;

    int32_t lvl_starts_buf[32];
    lvl_starts_buf[0] = 0;
    lvl_starts_buf[1] = 1;
    int32_t actual_max_depth = 0;

    for (int32_t lv = 0; lv <= max_level; ++lv) {
        int32_t b0 = lvl_starts_buf[lv];
        int32_t b1 = lvl_starts_buf[lv + 1];
        int32_t n_lv = b1 - b0;
        if (n_lv == 0) break;
        actual_max_depth = lv;

        if (lv == max_level) {
            for (int32_t b = b0; b < b1; ++b) h->is_leaf[b] = 1;
            lvl_starts_buf[lv + 2] = b1;
            break;
        }

        const int32_t n_ch = h->n_ch;
        int32_t *ch_s0 = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *ch_ns = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *ch_t0 = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *ch_nt = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv * (size_t)n_ch, sizeof(int32_t)
        );
        int32_t *n_act = (int32_t *)adaptive_arena_calloc(
            &arena, (size_t)n_lv, sizeof(int32_t)
        );
        if (!ch_s0 || !ch_ns || !ch_t0 || !ch_nt || !n_act) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            free(ch_s0); free(ch_ns); free(ch_t0); free(ch_nt); free(n_act);
            free(tmp_src); free(tmp_tgt);
            adaptive_free_tree_handle(h);
            return rc;
        }

        #pragma omp parallel for schedule(dynamic, 4)
        for (int32_t li = 0; li < n_lv; ++li) {
            int32_t b = b0 + li;
            int32_t s0 = h->src_start[b], s1 = h->src_end[b];
            int32_t t0_b = h->tgt_start[b], t1_b = h->tgt_end[b];
            int32_t ns = s1 - s0;
            int32_t nt = t1_b - t0_b;
            if (ns <= max_leaf_size && nt <= max_leaf_size) {
                h->is_leaf[b] = 1;
                n_act[li] = 0;
                continue;
            }
            h->is_leaf[b] = 0;
            double cbx = h->cx[b], cby = h->cy[b], cbz = h->cz[b];
            int32_t scnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t tcnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            int32_t soff[8], toff[8];

            for (int32_t i = s0; i < s1; ++i) {
                int32_t pid = h->src_perm[i];
                int32_t q = (sx[pid] >= cbx ? 1 : 0) | (sy[pid] >= cby ? 2 : 0);
                if (dim == 3 && sz[pid] >= cbz) q |= 4;
                scnt[q]++;
            }
            int32_t acc = s0;
            for (int32_t q = 0; q < n_ch; ++q) {
                soff[q] = acc;
                ch_s0[li * n_ch + q] = acc;
                ch_ns[li * n_ch + q] = scnt[q];
                acc += scnt[q];
            }
            for (int32_t i = s0; i < s1; ++i) {
                int32_t pid = h->src_perm[i];
                int32_t q = (sx[pid] >= cbx ? 1 : 0) | (sy[pid] >= cby ? 2 : 0);
                if (dim == 3 && sz[pid] >= cbz) q |= 4;
                tmp_src[soff[q]++] = pid;
            }
            memcpy(h->src_perm + s0, tmp_src + s0, (size_t)ns * sizeof(int32_t));

            if (same_src_tgt) {
                for (int32_t q = 0; q < n_ch; ++q) {
                    ch_t0[li * n_ch + q] = ch_s0[li * n_ch + q];
                    ch_nt[li * n_ch + q] = ch_ns[li * n_ch + q];
                    tcnt[q] = scnt[q];
                }
            } else {
                for (int32_t i = t0_b; i < t1_b; ++i) {
                    int32_t pid = h->tgt_perm[i];
                    int32_t q = (tx[pid] >= cbx ? 1 : 0) | (ty[pid] >= cby ? 2 : 0);
                    if (dim == 3 && tz[pid] >= cbz) q |= 4;
                    tcnt[q]++;
                }
                int32_t tacc = t0_b;
                for (int32_t q = 0; q < n_ch; ++q) {
                    toff[q] = tacc;
                    ch_t0[li * n_ch + q] = tacc;
                    ch_nt[li * n_ch + q] = tcnt[q];
                    tacc += tcnt[q];
                }
                for (int32_t i = t0_b; i < t1_b; ++i) {
                    int32_t pid = h->tgt_perm[i];
                    int32_t q = (tx[pid] >= cbx ? 1 : 0) | (ty[pid] >= cby ? 2 : 0);
                    if (dim == 3 && tz[pid] >= cbz) q |= 4;
                    tmp_tgt[toff[q]++] = pid;
                }
                memcpy(h->tgt_perm + t0_b, tmp_tgt + t0_b, (size_t)nt
                    * sizeof(int32_t));
            }

            int32_t act = 0;
            for (int32_t q = 0; q < n_ch; ++q) {
                if (scnt[q] > 0 || tcnt[q] > 0) act++;
            }
            n_act[li] = act;
        }

        int32_t next_cnt = 0;
        for (int32_t li = 0; li < n_lv; ++li) next_cnt += n_act[li];

        if (next_cnt == 0) {
            adaptive_arena_free(
                &arena, ch_s0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(
                &arena, ch_ns, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(
                &arena, ch_t0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(
                &arena, ch_nt, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
            );
            adaptive_arena_free(&arena, n_act, (size_t)n_lv * sizeof(int32_t));
            lvl_starts_buf[lv + 2] = b1;
            break;
        }

        if (adaptive_grow_box_arrays(&arena, h, &cur_cap, b1 + next_cnt) != 0) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            free(ch_s0); free(ch_ns); free(ch_t0); free(ch_nt); free(n_act);
            free(tmp_src); free(tmp_tgt);
            adaptive_free_tree_handle(h);
            return rc;
        }

        double h_child = root_extent / (double)(1LL << (lv + 1));
        double half_c = 0.5 * h_child;
        int32_t cur_id = b1;
        for (int32_t li = 0; li < n_lv; ++li) {
            int32_t b = b0 + li;
            if (n_act[li] == 0) continue;
            for (int32_t q = 0; q < n_ch; ++q) {
                int32_t ns_q = ch_ns[li * n_ch + q];
                int32_t nt_q = ch_nt[li * n_ch + q];
                if (ns_q == 0 && nt_q == 0) continue;
                int32_t c = cur_id++;
                h->children[b * n_ch + q] = c;
                h->parent[c] = b;
                h->level[c] = lv + 1;
                h->is_leaf[c] = 0;
                for (int32_t k = 0; k < n_ch; ++k) h->children[c * n_ch + k] = -1;
                int32_t qx = q & 1;
                int32_t qy = (q >> 1) & 1;
                int32_t qz = (dim == 3) ? ((q >> 2) & 1) : 0;
                h->ix[c] = (h->ix[b] << 1) | qx;
                h->iy[c] = (h->iy[b] << 1) | qy;
                h->iz[c] = (dim == 3) ? ((h->iz[b] << 1) | qz) : 0;
                h->cx[c] = h->cx[b] + (qx ? half_c : -half_c);
                h->cy[c] = h->cy[b] + (qy ? half_c : -half_c);
                h->cz[c] = (dim == 3) ? (h->cz[b] + (qz ? half_c : -half_c)) : 0.0;
                h->src_start[c] = ch_s0[li * n_ch + q];
                h->src_end[c] = h->src_start[c] + ns_q;
                h->tgt_start[c] = ch_t0[li * n_ch + q];
                h->tgt_end[c] = h->tgt_start[c] + nt_q;
            }
        }
        h->n_boxes = cur_id;
        lvl_starts_buf[lv + 2] = cur_id;

        adaptive_arena_free(
            &arena, ch_s0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(
            &arena, ch_ns, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(
            &arena, ch_t0, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(
            &arena, ch_nt, (size_t)n_lv * (size_t)n_ch * sizeof(int32_t)
        );
        adaptive_arena_free(&arena, n_act, (size_t)n_lv * sizeof(int32_t));
    }

    adaptive_arena_free(&arena, tmp_src, (size_t)n_src * sizeof(int32_t));
    if (!same_src_tgt) {
        adaptive_arena_free(&arena, tmp_tgt, (size_t)n_tgt * sizeof(int32_t));
    }

    h->max_depth = actual_max_depth;
    h->level_box_starts = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(actual_max_depth + 2) * sizeof(int32_t)
    );
    if (!h->level_box_starts) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }
    for (int32_t lv = 0; lv <= actual_max_depth + 1; ++lv) {
        h->level_box_starts[lv] = lvl_starts_buf[lv];
    }

    int32_t n_leaves = 0;
    for (int32_t b = 0; b < h->n_boxes; ++b) {
        if (h->is_leaf[b]) n_leaves++;
    }
    h->n_leaves = n_leaves;
    h->leaf_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)n_leaves * sizeof(int32_t)
    );
    if (!h->leaf_boxes) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }
    int32_t lf_k = 0;
    for (int32_t b = 0; b < h->n_boxes; ++b) {
        if (h->is_leaf[b]) h->leaf_boxes[lf_k++] = b;
    }

    h->sx_soa = (double *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(double)
    );
    h->sy_soa = (double *)adaptive_arena_alloc(
        &arena, (size_t)n_src * sizeof(double)
    );
    h->sz_soa = (dim == 3)
        ? (double *)adaptive_arena_alloc(&arena, (size_t)n_src * sizeof(double))
        : NULL;
    if (!h->sx_soa || !h->sy_soa || (dim == 3 && !h->sz_soa)) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        adaptive_free_tree_handle(h);
        return rc;
    }
    #pragma omp parallel for schedule(static)
    for (int32_t i = 0; i < n_src; ++i) {
        int32_t orig = h->src_perm[i];
        h->src_inv_perm[orig] = i;
        h->sx_soa[i] = sx[orig];
        h->sy_soa[i] = sy[orig];
        if (dim == 3) h->sz_soa[i] = sz[orig];
    }
    if (same_src_tgt) {
        h->tx_soa = h->sx_soa;
        h->ty_soa = h->sy_soa;
        h->tz_soa = h->sz_soa;
    } else {
        h->tx_soa = (double *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(double)
        );
        h->ty_soa = (double *)adaptive_arena_alloc(
            &arena, (size_t)n_tgt * sizeof(double)
        );
        h->tz_soa = (dim == 3)
            ? (double *)adaptive_arena_alloc(
                &arena, (size_t)n_tgt * sizeof(double)
            )
            : NULL;
        if (!h->tx_soa || !h->ty_soa || (dim == 3 && !h->tz_soa)) {
            int32_t rc = arena.oom_code ? arena.oom_code : -1;
            adaptive_free_tree_handle(h);
            return rc;
        }
        #pragma omp parallel for schedule(static)
        for (int32_t i = 0; i < n_tgt; ++i) {
            int32_t orig = h->tgt_perm[i];
            h->tgt_inv_perm[orig] = i;
            h->tx_soa[i] = tx[orig];
            h->ty_soa[i] = ty[orig];
            if (dim == 3) h->tz_soa[i] = tz[orig];
        }
    }

    double t1 = adaptive_tree_now_sec();
    h->tree_build_s = t1 - t0;

    const int32_t nb = h->n_boxes;
    const int32_t max_col_per_box = (dim == 2) ? 9 : 27;
    int32_t *col_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    int32_t *col_cnt = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *col_ids = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)nb * (size_t)max_col_per_box * sizeof(int32_t)
    );
    if (!col_offs || !col_cnt || !col_ids) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(col_offs); free(col_cnt); free(col_ids);
        adaptive_free_tree_handle(h);
        return rc;
    }
    col_offs[0] = 0;
    col_offs[1] = 1;
    col_cnt[0] = 1;
    col_ids[0] = 0;
    int32_t col_cursor = 1;

    for (int32_t lv = 1; lv <= actual_max_depth; ++lv) {
        int32_t b0 = h->level_box_starts[lv];
        int32_t b1 = h->level_box_starts[lv + 1];
        const int32_t n_ch = h->n_ch;

        #pragma omp parallel for schedule(static)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t p = h->parent[b];
            int32_t cs = col_offs[p], ce = col_offs[p + 1];
            int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
            int32_t cnt = 0;
            for (int32_t ci = cs; ci < ce; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    if (dx < -1 || dx > 1 || dy < -1 || dy > 1) continue;
                    if (dim == 3) {
                        int32_t dz = h->iz[c] - biz;
                        if (dz < -1 || dz > 1) continue;
                    }
                    cnt++;
                }
            }
            col_cnt[b] = cnt;
        }
        for (int32_t b = b0; b < b1; ++b) {
            col_offs[b] = col_cursor;
            col_cursor += col_cnt[b];
        }
        col_offs[b1] = col_cursor;

        #pragma omp parallel for schedule(static)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t p = h->parent[b];
            int32_t cs = col_offs[p], ce = col_offs[p + 1];
            int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
            int32_t dst = col_offs[b];
            for (int32_t ci = cs; ci < ce; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    if (dx < -1 || dx > 1 || dy < -1 || dy > 1) continue;
                    if (dim == 3) {
                        int32_t dz = h->iz[c] - biz;
                        if (dz < -1 || dz > 1) continue;
                    }
                    col_ids[dst++] = c;
                }
            }
        }
    }

    h->l1_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    h->l2_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    h->l3_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    h->l4_offs = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)(nb + 1), sizeof(int32_t)
    );
    int32_t *c1 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *c2 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *c3 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    int32_t *c4 = (int32_t *)adaptive_arena_calloc(
        &arena, (size_t)nb, sizeof(int32_t)
    );
    if (!h->l1_offs || !h->l2_offs || !h->l3_offs || !h->l4_offs ||
        !c1 || !c2 || !c3 || !c4) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(col_offs); free(col_cnt); free(col_ids);
        free(c1); free(c2); free(c3); free(c4);
        adaptive_free_tree_handle(h);
        return rc;
    }

    const int32_t n_ch = h->n_ch;

    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t b = 0; b < nb; ++b) {
        if (h->tgt_end[b] <= h->tgt_start[b]) continue;
        int32_t lv = h->level[b];
        int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
        int32_t n1 = 0, n2 = 0, n3 = 0, n4 = 0;

        if (lv >= 2) {
            int32_t p = h->parent[b];
            for (int32_t ci = col_offs[p]; ci < col_offs[p + 1]; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0 || h->src_end[c] <= h->src_start[c]) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    int32_t dz = (dim == 3) ? (h->iz[c] - biz) : 0;
                    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 &&
                        dz >= -1 && dz <= 1) continue;
                    n2++;
                }
            }
        }

        if (lv >= 1) {
            int32_t par = h->parent[b];
            int32_t plv = h->level[par];
            int32_t pix = h->ix[par], piy = h->iy[par], piz = h->iz[par];
            int32_t anc = par;
            while (anc >= 0) {
                for (int32_t ci = col_offs[anc]; ci < col_offs[anc + 1]; ++ci) {
                    int32_t u = col_ids[ci];
                    if (!h->is_leaf[u] || h->src_end[u] <= h->src_start[u]) continue;
                    int32_t adj_par = adaptive_boxes_adjacent(
                        dim, plv, pix, piy, piz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_par) continue;
                    int32_t adj_b = adaptive_boxes_adjacent(
                        dim, lv, bix, biy, biz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_b) n4++;
                    else if (h->is_leaf[b]) n1++;
                }
                anc = h->parent[anc];
            }
        }

        if (h->is_leaf[b]) {
            int32_t stack[512];
            for (int32_t ci = col_offs[b]; ci < col_offs[b + 1]; ++ci) {
                int32_t c = col_ids[ci];
                if (h->src_end[c] <= h->src_start[c]) continue;
                if (h->is_leaf[c]) {
                    n1++;
                } else {
                    int32_t sp = 0;
                    for (int32_t ch = 0; ch < n_ch; ++ch) {
                        int32_t d = h->children[c * n_ch + ch];
                        if (d >= 0 && h->src_end[d] > h->src_start[d]) {
                            stack[sp++] = d;
                        }
                    }
                    while (sp > 0) {
                        int32_t d = stack[--sp];
                        int32_t adj = adaptive_boxes_adjacent(
                            dim, lv, bix, biy, biz,
                            h->level[d], h->ix[d], h->iy[d], h->iz[d]
                        );
                        if (!adj) n3++;
                        else if (h->is_leaf[d]) n1++;
                        else {
                            for (int32_t ch = 0; ch < n_ch; ++ch) {
                                int32_t g = h->children[d * n_ch + ch];
                                if (g >= 0 && h->src_end[g] > h->src_start[g]) {
                                    stack[sp++] = g;
                                }
                            }
                        }
                    }
                }
            }
        }

        c1[b] = n1; c2[b] = n2; c3[b] = n3; c4[b] = n4;
    }

    for (int32_t b = 0; b < nb; ++b) {
        h->l1_offs[b + 1] = h->l1_offs[b] + c1[b];
        h->l2_offs[b + 1] = h->l2_offs[b] + c2[b];
        h->l3_offs[b + 1] = h->l3_offs[b] + c3[b];
        h->l4_offs[b + 1] = h->l4_offs[b] + c4[b];
    }
    h->nnz_l1 = h->l1_offs[nb];
    h->nnz_l2 = h->l2_offs[nb];
    h->nnz_l3 = h->l3_offs[nb];
    h->nnz_l4 = h->l4_offs[nb];

    adaptive_arena_free(&arena, c1, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(&arena, c2, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(&arena, c3, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(&arena, c4, (size_t)nb * sizeof(int32_t));

    h->l1_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l1 > 0 ? h->nnz_l1 : 1) * sizeof(int32_t)
    );
    h->l2_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l2 > 0 ? h->nnz_l2 : 1) * sizeof(int32_t)
    );
    h->l3_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l3 > 0 ? h->nnz_l3 : 1) * sizeof(int32_t)
    );
    h->l4_boxes = (int32_t *)adaptive_arena_alloc(
        &arena, (size_t)(h->nnz_l4 > 0 ? h->nnz_l4 : 1) * sizeof(int32_t)
    );
    if (!h->l1_boxes || !h->l2_boxes || !h->l3_boxes || !h->l4_boxes) {
        int32_t rc = arena.oom_code ? arena.oom_code : -1;
        free(col_offs); free(col_cnt); free(col_ids);
        adaptive_free_tree_handle(h);
        return rc;
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int32_t b = 0; b < nb; ++b) {
        if (h->tgt_end[b] <= h->tgt_start[b]) continue;
        int32_t lv = h->level[b];
        int32_t bix = h->ix[b], biy = h->iy[b], biz = h->iz[b];
        int32_t p1 = h->l1_offs[b];
        int32_t p2 = h->l2_offs[b];
        int32_t p3 = h->l3_offs[b];
        int32_t p4 = h->l4_offs[b];

        if (lv >= 2) {
            int32_t p = h->parent[b];
            for (int32_t ci = col_offs[p]; ci < col_offs[p + 1]; ++ci) {
                int32_t q = col_ids[ci];
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    int32_t c = h->children[q * n_ch + ch];
                    if (c < 0 || h->src_end[c] <= h->src_start[c]) continue;
                    int32_t dx = h->ix[c] - bix;
                    int32_t dy = h->iy[c] - biy;
                    int32_t dz = (dim == 3) ? (h->iz[c] - biz) : 0;
                    if (dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1 &&
                        dz >= -1 && dz <= 1) continue;
                    h->l2_boxes[p2++] = c;
                }
            }
        }

        if (lv >= 1) {
            int32_t par = h->parent[b];
            int32_t plv = h->level[par];
            int32_t pix = h->ix[par], piy = h->iy[par], piz = h->iz[par];
            int32_t anc = par;
            while (anc >= 0) {
                for (int32_t ci = col_offs[anc]; ci < col_offs[anc + 1]; ++ci) {
                    int32_t u = col_ids[ci];
                    if (!h->is_leaf[u] || h->src_end[u] <= h->src_start[u]) continue;
                    int32_t adj_par = adaptive_boxes_adjacent(
                        dim, plv, pix, piy, piz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_par) continue;
                    int32_t adj_b = adaptive_boxes_adjacent(
                        dim, lv, bix, biy, biz,
                        h->level[u], h->ix[u], h->iy[u], h->iz[u]
                    );
                    if (!adj_b) h->l4_boxes[p4++] = u;
                    else if (h->is_leaf[b]) h->l1_boxes[p1++] = u;
                }
                anc = h->parent[anc];
            }
        }

        if (h->is_leaf[b]) {
            int32_t stack[512];
            for (int32_t ci = col_offs[b]; ci < col_offs[b + 1]; ++ci) {
                int32_t c = col_ids[ci];
                if (h->src_end[c] <= h->src_start[c]) continue;
                if (h->is_leaf[c]) {
                    h->l1_boxes[p1++] = c;
                } else {
                    int32_t sp = 0;
                    for (int32_t ch = 0; ch < n_ch; ++ch) {
                        int32_t d = h->children[c * n_ch + ch];
                        if (d >= 0 && h->src_end[d] > h->src_start[d]) {
                            stack[sp++] = d;
                        }
                    }
                    while (sp > 0) {
                        int32_t d = stack[--sp];
                        int32_t adj = adaptive_boxes_adjacent(
                            dim, lv, bix, biy, biz,
                            h->level[d], h->ix[d], h->iy[d], h->iz[d]
                        );
                        if (!adj) h->l3_boxes[p3++] = d;
                        else if (h->is_leaf[d]) h->l1_boxes[p1++] = d;
                        else {
                            for (int32_t ch = 0; ch < n_ch; ++ch) {
                                int32_t g = h->children[d * n_ch + ch];
                                if (g >= 0 && h->src_end[g] > h->src_start[g]) {
                                    stack[sp++] = g;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    adaptive_arena_free(&arena, col_offs, (size_t)(nb + 1) * sizeof(int32_t));
    adaptive_arena_free(&arena, col_cnt, (size_t)nb * sizeof(int32_t));
    adaptive_arena_free(
        &arena, col_ids, (size_t)nb * (size_t)max_col_per_box * sizeof(int32_t)
    );

    double t2 = adaptive_tree_now_sec();
    h->list_build_s = t2 - t1;
    h->arena_bytes = (int64_t)arena.peak;
    handle_out[0] = (int64_t)(uintptr_t)h;
    return 0;
}

void adaptive_tree_get_sizes(
    int64_t handle,
    int32_t *out_i32,
    double *out_f64,
    int64_t *out_arena_bytes
) {
    const AdaptiveTreeHandle *h = (const AdaptiveTreeHandle *)(uintptr_t)handle;
    out_i32[0] = h->n_boxes;
    out_i32[1] = h->n_leaves;
    out_i32[2] = h->max_depth;
    out_i32[3] = h->nnz_l1;
    out_i32[4] = h->nnz_l2;
    out_i32[5] = h->nnz_l3;
    out_i32[6] = h->nnz_l4;
    out_f64[0] = h->tree_build_s;
    out_f64[1] = h->list_build_s;
    out_arena_bytes[0] = h->arena_bytes;
}

void adaptive_tree_export_and_free(
    int64_t handle,
    int32_t *parent,
    int32_t *level,
    int32_t *children,
    int32_t *is_leaf,
    int32_t *coords_int,
    double *centers,
    int32_t *level_box_starts,
    int32_t *leaf_boxes,
    int32_t *src_start,
    int32_t *src_end,
    int32_t *tgt_start,
    int32_t *tgt_end,
    int32_t *src_perm,
    int32_t *src_inv_perm,
    int32_t *tgt_perm,
    int32_t *tgt_inv_perm,
    double *src_soa,
    double *tgt_soa,
    int32_t *l1_offs, int32_t *l1_boxes,
    int32_t *l2_offs, int32_t *l2_boxes,
    int32_t *l3_offs, int32_t *l3_boxes,
    int32_t *l4_offs, int32_t *l4_boxes
) {
    AdaptiveTreeHandle *h = (AdaptiveTreeHandle *)(uintptr_t)handle;
    const int32_t nb = h->n_boxes;
    const int32_t dim = h->dim;
    memcpy(parent, h->parent, (size_t)nb * sizeof(int32_t));
    memcpy(level, h->level, (size_t)nb * sizeof(int32_t));
    memcpy(children, h->children, (size_t)nb * (size_t)h->n_ch * sizeof(int32_t));
    for (int32_t b = 0; b < nb; ++b) {
        is_leaf[b] = (int32_t)h->is_leaf[b];
    }
    for (int32_t b = 0; b < nb; ++b) {
        coords_int[b * dim + 0] = h->ix[b];
        coords_int[b * dim + 1] = h->iy[b];
        centers[b * dim + 0] = h->cx[b];
        centers[b * dim + 1] = h->cy[b];
        if (dim == 3) {
            coords_int[b * dim + 2] = h->iz[b];
            centers[b * dim + 2] = h->cz[b];
        }
    }
    memcpy(
        level_box_starts,
        h->level_box_starts,
        (size_t)(h->max_depth + 2) * sizeof(int32_t)
    );
    memcpy(leaf_boxes, h->leaf_boxes, (size_t)h->n_leaves * sizeof(int32_t));
    memcpy(src_start, h->src_start, (size_t)nb * sizeof(int32_t));
    memcpy(src_end, h->src_end, (size_t)nb * sizeof(int32_t));
    memcpy(tgt_start, h->tgt_start, (size_t)nb * sizeof(int32_t));
    memcpy(tgt_end, h->tgt_end, (size_t)nb * sizeof(int32_t));
    memcpy(src_perm, h->src_perm, (size_t)h->n_src * sizeof(int32_t));
    memcpy(src_inv_perm, h->src_inv_perm, (size_t)h->n_src * sizeof(int32_t));
    memcpy(src_soa, h->sx_soa, (size_t)h->n_src * sizeof(double));
    memcpy(src_soa + h->n_src, h->sy_soa, (size_t)h->n_src * sizeof(double));
    if (dim == 3) {
        memcpy(
            src_soa + 2 * (size_t)h->n_src,
            h->sz_soa,
            (size_t)h->n_src * sizeof(double)
        );
    }
    if (!h->same_src_tgt) {
        memcpy(tgt_perm, h->tgt_perm, (size_t)h->n_tgt * sizeof(int32_t));
        memcpy(tgt_inv_perm, h->tgt_inv_perm, (size_t)h->n_tgt * sizeof(int32_t));
        memcpy(tgt_soa, h->tx_soa, (size_t)h->n_tgt * sizeof(double));
        memcpy(tgt_soa + h->n_tgt, h->ty_soa, (size_t)h->n_tgt * sizeof(double));
        if (dim == 3) {
            memcpy(
                tgt_soa + 2 * (size_t)h->n_tgt,
                h->tz_soa,
                (size_t)h->n_tgt * sizeof(double)
            );
        }
    }
    memcpy(l1_offs, h->l1_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l1 > 0) {
        memcpy(l1_boxes, h->l1_boxes, (size_t)h->nnz_l1 * sizeof(int32_t));
    }
    memcpy(l2_offs, h->l2_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l2 > 0) {
        memcpy(l2_boxes, h->l2_boxes, (size_t)h->nnz_l2 * sizeof(int32_t));
    }
    memcpy(l3_offs, h->l3_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l3 > 0) {
        memcpy(l3_boxes, h->l3_boxes, (size_t)h->nnz_l3 * sizeof(int32_t));
    }
    memcpy(l4_offs, h->l4_offs, (size_t)(nb + 1) * sizeof(int32_t));
    if (h->nnz_l4 > 0) {
        memcpy(l4_boxes, h->l4_boxes, (size_t)h->nnz_l4 * sizeof(int32_t));
    }
    adaptive_free_tree_handle(h);
}
"""
