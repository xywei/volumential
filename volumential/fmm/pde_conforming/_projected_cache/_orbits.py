# SPDX-License-Identifier: MIT
"""Parallel orbit projection and orbit-resident SVD/FP16 table builders."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential.fmm.pde_conforming._projected_cache._config import (
    _resolve_workers,
)


def parallel_unpack_orbits(
    orbit_keys: Sequence[tuple[int, int]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    *,
    max_workers: int | None = None,
) -> dict[tuple[int, int], np.ndarray]:
    """Unpack canonical orbit matrices concurrently using a thread pool."""
    keys = list(orbit_keys)
    if not keys:
        return {}
    workers = _resolve_workers(len(keys), max_workers)
    if workers <= 1:
        return {k: unpack_orbit_matrix(k[0], k[1]) for k in keys}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(lambda k: (k, unpack_orbit_matrix(k[0], k[1])), keys))


def project_orbits_to_cases_parallel(
    *,
    keys_by_orbit: Mapping[tuple[int, int], Sequence[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any,
    c_to_tbl: np.ndarray,
    v_src: np.ndarray,
    p_h_base_unit: np.ndarray | None,
    p_h_base_by_lev: Mapping[int, np.ndarray],
    is_homogeneous: bool,
    self_cids: set[int],
    tables: Sequence[Any],
    s_up_unit_by_alpha: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev_by_alpha: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any,
    d_sgn: float,
    up_pow: int,
    inv_scale_factor: float,
    out_dtype: Any,
    n_comp_cases: int,
    n_tgt_h: int,
    max_workers: int | None = None,
) -> np.ndarray:
    """Project canonical orbit matrices into ``T_cases_T_host`` in parallel."""
    n_q, n_src = int(v_src.shape[0]), int(v_src.shape[1])
    out_dt = np.dtype(out_dtype)
    t_cases_t_host = np.empty((int(n_comp_cases), n_src, int(n_tgt_h)), dtype=out_dt)
    ar_nq = np.arange(n_q, dtype=np.int64)

    self_proj_by_lev: dict[int, np.ndarray] = {}
    if self_cids:
        for orbit_items in keys_by_orbit.values():
            for _idx_k, tgt_lv, cid in orbit_items:
                if cid in self_cids and tgt_lv not in self_proj_by_lev:
                    p_h_use = (
                        p_h_base_unit if is_homogeneous else p_h_base_by_lev[tgt_lv]
                    )
                    assert p_h_use is not None
                    s_act = (
                        s_up_unit_by_alpha[d_alpha][0]
                        if is_homogeneous
                        else s_up_lev_by_alpha[(tgt_lv, d_alpha)][0]
                    )
                    self_proj_by_lev[tgt_lv] = np.ascontiguousarray(
                        (p_h_use @ s_act).T
                    )

    orbit_list = list(keys_by_orbit.items())
    if not orbit_list:
        return t_cases_t_host

    def _project_one_orbit(
        item: tuple[tuple[int, int], Sequence[tuple[int, int, int]]],
    ) -> None:
        (tlev, oid), orbit_items = item
        mc = unpack_orbit_matrix(tlev, oid)
        for idx_k, tgt_lv, cid in orbit_items:
            inv_perm = np.empty(n_q, dtype=np.int64)
            inv_perm[orbit_meta.case_fwd_perm[cid][c_to_tbl]] = ar_nq
            p_h_use = p_h_base_unit if is_homogeneous else p_h_base_by_lev[tgt_lv]
            assert p_h_use is not None
            v_perm, p_perm_t = v_src[inv_perm, :], p_h_use[:, inv_perm].T
            r_t = (
                (v_perm.T @ (mc @ p_perm_t))
                if n_tgt_h <= n_src
                else ((v_perm.T @ mc) @ p_perm_t)
            )
            if cid in self_cids:
                r_t = (
                    r_t
                    - (
                        float(orbit_meta.case_sign[cid])
                        * d_sgn
                        * (float(tables[tlev].source_box_extent) ** up_pow)
                    )
                    * self_proj_by_lev[tgt_lv]
                )
            t_cases_t_host[idx_k] = (inv_scale_factor * r_t).astype(
                out_dt, copy=False
            )

    workers = _resolve_workers(len(orbit_list), max_workers)
    if workers <= 1:
        for item in orbit_list:
            _project_one_orbit(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_project_one_orbit, orbit_list))

    return t_cases_t_host


def _permute_refl_mask_out(refl_in: int, pi: Sequence[int]) -> int:
    """Convert pre-permutation reflection bits *refl_in* to post-permutation bits."""
    out = 0
    for a, src_a in enumerate(pi):
        if (refl_in >> int(src_a)) & 1:
            out |= 1 << a
    return out


def is_orbit_svd_profitable(
    n_src: int,
    n_tgt: int,
    rank: int,
    *,
    rank_ratio: float = 0.65,
) -> bool:
    """Return ``True`` when factored SVD matmul beats dense FLOPs.

    Checks the strict FLOP-profitability inequality
    ``rank * (n_src + n_tgt) < rank_ratio * (n_src * n_tgt)`` so high-rank
    orbits remain dense instead of paying two-stage matmul and launch overhead.

    :arg n_src: Number of active source Chebyshev modes.
    :arg n_tgt: Number of target harmonic/conforming modes.
    :arg rank: Truncated singular-value rank ``r``.
    :arg rank_ratio: Maximum ratio of factored to dense FLOPs (default ``0.65``).
    :returns: ``True`` if factored SVD application is FLOP-profitable.
    """
    ns, nt, r = int(n_src), int(n_tgt), int(rank)
    if ns <= 0 or nt <= 0 or r < 0:
        return False
    return float(r * (ns + nt)) < float(rank_ratio) * float(ns * nt)


def _svd_compress_orbit_matrix(
    t_orb: np.ndarray,
    *,
    svd_tol: float,
    svd_rank_ratio: float,
    out_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(U_orb, V_orb)`` if *t_orb* compresses below *svd_rank_ratio*."""
    n_src, n_tgt = int(t_orb.shape[0]), int(t_orb.shape[1])
    if n_src <= 0 or n_tgt <= 0 or t_orb.size == 0:
        return None
    if not is_orbit_svd_profitable(n_src, n_tgt, 1, rank_ratio=svd_rank_ratio):
        return None
    out_dt = np.dtype(out_dtype)
    if np.iscomplexobj(t_orb) and (
        out_dt.kind != "c" or float(np.max(np.abs(np.imag(t_orb)))) == 0.0
    ):
        max_im = float(np.max(np.abs(np.imag(t_orb))))
        scale = max(float(np.max(np.abs(np.real(t_orb)))), 1.0)
        if out_dt.kind != "c" and max_im > 1e-12 * scale:
            raise ValueError(
                f"orbit matrix has non-negligible imaginary part ({max_im:.2e}) "
                f"for real dtype {out_dt}"
            )
        t_orb = np.ascontiguousarray(np.real(t_orb), dtype=np.float64)
    work_dt = np.complex128 if np.iscomplexobj(t_orb) else np.float64
    u_m, s_v, vh_m = np.linalg.svd(
        np.asarray(t_orb, dtype=work_dt), full_matrices=False
    )
    if s_v.size == 0 or float(s_v[0]) == 0.0:
        return (
            np.zeros((n_src, 0), dtype=out_dtype),
            np.zeros((0, n_tgt), dtype=out_dtype),
        )
    r_val = int(np.sum(s_v > float(svd_tol) * float(s_v[0])))
    if not is_orbit_svd_profitable(n_src, n_tgt, r_val, rank_ratio=svd_rank_ratio):
        return None
    u_orb = np.ascontiguousarray(
        (u_m[:, :r_val] * s_v[None, :r_val]).astype(out_dtype, copy=False)
    )
    v_orb = np.ascontiguousarray(vh_m[:r_val, :].astype(out_dtype, copy=False))
    return u_orb, v_orb


@dataclass(frozen=True)
class OrbitResidentProjectedTables:
    """Compact canonical-orbit projected List 1 tables avoiding 139-case expansion.

    Stores only the canonical orbit matrices ``T_orbits`` of shape
    ``(n_orbits_total, n_src, n_tgt)`` (or sparse/dict orbit-level SVD factors
    and/or FP16 packed orbits) together with 1-byte per-case 6-bit :math:`B_d`
    group codes ``case_b_code_u8`` and tiny parity/permutation tables.
    """

    dim: int
    n_src: int
    n_tgt: int
    n_comp_cases: int
    n_orbits_total: int
    symmetry_mode: str
    dtype: np.dtype[Any]
    T_orbits_host: dict[int, np.ndarray] | None
    T_orbits_dev: dict[int, Any] | None
    case_orbit_id: np.ndarray
    case_b_code_u8: np.ndarray
    case_tgt_transform_id: np.ndarray
    src_mode_parity: np.ndarray
    tgt_mode_parity: np.ndarray
    src_perm_gather: np.ndarray
    tgt_perm_mats: tuple[np.ndarray | None, ...]
    T_orbits_packed_dev: Any = None
    T_orbits_fp16_bits_host: dict[int, np.ndarray] | None = None
    T_orbits_fp16_scales_host: dict[int, np.ndarray] | None = None
    T_orbits_fp16_bits_dev: dict[int, Any] | None = None
    T_orbits_fp16_scales_dev: dict[int, Any] | None = None
    svd_orbits_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
    svd_orbits_dev: dict[int, tuple[Any, Any]] | None = None
    svd_orbit_ranks: dict[int, int] = field(default_factory=dict)
    src_mode_parity_dev: Any = None
    tgt_mode_parity_dev: Any = None
    src_perm_gather_dev: Any = None
    src_perm_rows_dev: tuple[Any, ...] = ()
    tgt_perm_mats_dev: tuple[Any, ...] = ()
    dense_expanded_bytes: int = 0
    orbit_table_bytes: int = 0
    orbit_device_bytes: int = 0

    @property
    def vram_reduction_ratio(self) -> float:
        """Ratio of expanded all-case table bytes to compact orbit-resident bytes."""
        denom = (
            self.orbit_device_bytes
            if self.orbit_device_bytes > 0
            else self.orbit_table_bytes
        )
        return float(self.dense_expanded_bytes) / float(max(denom, 1))

    @property
    def uses_fp16(self) -> bool:
        """Whether dense canonical orbits use per-column rescaled binary16."""
        return (
            self.T_orbits_fp16_bits_dev is not None
            or self.T_orbits_fp16_bits_host is not None
        )

    @property
    def uses_svd(self) -> bool:
        """Whether at least one canonical orbit is stored in low-rank SVD form."""
        return bool(self.svd_orbit_ranks)

    def to_device(
        self, queue: Any, *, keep_host: bool = False
    ) -> OrbitResidentProjectedTables:
        """Upload canonical orbit matrices and compact metadata to OpenCL *queue*."""
        import pyopencl.array as cla

        dev_bytes = 0
        t_orbs_packed_dev: Any = self.T_orbits_packed_dev
        t_orbs_dev: dict[int, Any] | None = None
        if self.T_orbits_dev is not None:
            t_orbs_dev = self.T_orbits_dev
            if t_orbs_packed_dev is not None:
                dev_bytes += int(t_orbs_packed_dev.nbytes)
            else:
                dev_bytes += sum(int(a.nbytes) for a in t_orbs_dev.values())
        elif self.T_orbits_host is not None:
            if (
                len(self.T_orbits_host) == self.n_orbits_total
                and self.n_orbits_total > 0
                and not self.uses_svd
                and not self.uses_fp16
            ):
                stacked = np.ascontiguousarray(
                    np.stack(
                        [self.T_orbits_host[i] for i in range(self.n_orbits_total)],
                        axis=0,
                    )
                )
                t_orbs_packed_dev = cla.to_device(queue, stacked)
                t_orbs_dev = {
                    oid: t_orbs_packed_dev[oid]
                    for oid in range(self.n_orbits_total)
                }
                dev_bytes += int(t_orbs_packed_dev.nbytes)
            else:
                t_orbs_dev = {
                    oid: cla.to_device(queue, np.ascontiguousarray(arr))
                    for oid, arr in self.T_orbits_host.items()
                }
                dev_bytes += sum(int(a.nbytes) for a in t_orbs_dev.values())

        fp16_bits_dev: dict[int, Any] | None = None
        fp16_scales_dev: dict[int, Any] | None = None
        if (
            self.T_orbits_fp16_bits_dev is not None
            and self.T_orbits_fp16_scales_dev is not None
        ):
            fp16_bits_dev = self.T_orbits_fp16_bits_dev
            fp16_scales_dev = self.T_orbits_fp16_scales_dev
            dev_bytes += sum(int(a.nbytes) for a in fp16_bits_dev.values())
            dev_bytes += sum(int(a.nbytes) for a in fp16_scales_dev.values())
        elif (
            self.T_orbits_fp16_bits_host is not None
            and self.T_orbits_fp16_scales_host is not None
        ):
            fp16_bits_dev = {
                oid: cla.to_device(queue, np.ascontiguousarray(arr))
                for oid, arr in self.T_orbits_fp16_bits_host.items()
            }
            fp16_scales_dev = {
                oid: cla.to_device(queue, np.ascontiguousarray(arr))
                for oid, arr in self.T_orbits_fp16_scales_host.items()
            }
            dev_bytes += sum(int(a.nbytes) for a in fp16_bits_dev.values())
            dev_bytes += sum(int(a.nbytes) for a in fp16_scales_dev.values())

        svd_dev: dict[int, tuple[Any, Any]] | None = None
        if self.svd_orbits_dev is not None:
            svd_dev = self.svd_orbits_dev
            dev_bytes += sum(int(u.nbytes + v.nbytes) for u, v in svd_dev.values())
        elif self.svd_orbits_host is not None:
            svd_dev = {
                oid: (
                    cla.to_device(queue, np.ascontiguousarray(u)),
                    cla.to_device(queue, np.ascontiguousarray(v)),
                )
                for oid, (u, v) in self.svd_orbits_host.items()
            }
            dev_bytes += sum(int(u.nbytes + v.nbytes) for u, v in svd_dev.values())

        src_par_dev = (
            self.src_mode_parity_dev
            if self.src_mode_parity_dev is not None
            else cla.to_device(
                queue, np.ascontiguousarray(self.src_mode_parity, dtype=np.uint8)
            )
        )
        tgt_par_dev = (
            self.tgt_mode_parity_dev
            if self.tgt_mode_parity_dev is not None
            else cla.to_device(
                queue, np.ascontiguousarray(self.tgt_mode_parity, dtype=np.uint8)
            )
        )
        src_gather_dev = (
            self.src_perm_gather_dev
            if self.src_perm_gather_dev is not None
            else cla.to_device(
                queue, np.ascontiguousarray(self.src_perm_gather, dtype=np.int32)
            )
        )
        src_perm_rows_dev = (
            self.src_perm_rows_dev
            if self.src_perm_rows_dev
            else tuple(
                src_gather_dev[p_i] for p_i in range(int(src_gather_dev.shape[0]))
            )
        )
        dev_bytes += int(
            src_par_dev.nbytes + tgt_par_dev.nbytes + src_gather_dev.nbytes
        )

        if self.tgt_perm_mats_dev:
            tgt_mats_dev = self.tgt_perm_mats_dev
        else:
            from volumential.fmm.pde_conforming.basis import _pack_parity_matrix

            tgt_mats_dev = tuple(
                None
                if mat is None
                else _pack_parity_matrix(
                    queue, np.ascontiguousarray(mat, dtype=self.dtype)
                )
                for mat in self.tgt_perm_mats
            )
        for pmat in tgt_mats_dev:
            if pmat is not None:
                dev_bytes += int(
                    pmat.mat_vals_dev.nbytes
                    + pmat.row_starts_dev.nbytes
                    + pmat.col_idx_dev.nbytes
                )

        fp16_b_keep = self.T_orbits_fp16_bits_host if keep_host else None
        fp16_s_keep = self.T_orbits_fp16_scales_host if keep_host else None
        return OrbitResidentProjectedTables(
            dim=self.dim,
            n_src=self.n_src,
            n_tgt=self.n_tgt,
            n_comp_cases=self.n_comp_cases,
            n_orbits_total=self.n_orbits_total,
            symmetry_mode=self.symmetry_mode,
            dtype=self.dtype,
            T_orbits_host=self.T_orbits_host if keep_host else None,
            T_orbits_dev=t_orbs_dev,
            case_orbit_id=self.case_orbit_id,
            case_b_code_u8=self.case_b_code_u8,
            case_tgt_transform_id=self.case_tgt_transform_id,
            src_mode_parity=self.src_mode_parity,
            tgt_mode_parity=self.tgt_mode_parity,
            src_perm_gather=self.src_perm_gather,
            tgt_perm_mats=self.tgt_perm_mats,
            T_orbits_packed_dev=t_orbs_packed_dev,
            T_orbits_fp16_bits_host=fp16_b_keep,
            T_orbits_fp16_scales_host=fp16_s_keep,
            T_orbits_fp16_bits_dev=fp16_bits_dev,
            T_orbits_fp16_scales_dev=fp16_scales_dev,
            svd_orbits_host=self.svd_orbits_host if keep_host else None,
            svd_orbits_dev=svd_dev,
            svd_orbit_ranks=self.svd_orbit_ranks,
            src_mode_parity_dev=src_par_dev,
            tgt_mode_parity_dev=tgt_par_dev,
            src_perm_gather_dev=src_gather_dev,
            src_perm_rows_dev=src_perm_rows_dev,
            tgt_perm_mats_dev=tgt_mats_dev,
            dense_expanded_bytes=self.dense_expanded_bytes,
            orbit_table_bytes=self.orbit_table_bytes,
            orbit_device_bytes=dev_bytes,
        )


def build_orbit_resident_projected_tables(
    *,
    dim: int,
    q: int,
    keys_by_orbit: Mapping[tuple[int, int], Sequence[tuple[int, int, int]]],
    unpack_orbit_matrix: Callable[[int, int], np.ndarray],
    orbit_meta: Any,
    c_to_tbl: np.ndarray,
    v_src: np.ndarray,
    modes_src_act: Sequence[tuple[int, ...]],
    p_tgt_unit: np.ndarray | None,
    p_tgt_by_lev: Mapping[int, np.ndarray],
    tgt_parities: Sequence[int],
    tgt_perm_mats_unit: Sequence[np.ndarray | None] | None,
    tgt_perm_mats_by_lev: Mapping[int, Sequence[np.ndarray | None]],
    is_homogeneous: bool,
    self_cids: set[int],
    tables: Sequence[Any],
    s_up_unit_by_alpha: Mapping[Any, tuple[np.ndarray, np.ndarray]],
    s_up_lev_by_alpha: Mapping[tuple[int, Any], tuple[np.ndarray, np.ndarray]],
    d_alpha: Any,
    d_sgn: float,
    up_pow: int,
    inv_scale_factor: float,
    out_dtype: Any,
    n_comp_cases: int,
    allow_sd: bool = True,
    svd_tol: float | None = None,
    svd_rank_ratio: float = 0.65,
    use_fp16_storage: bool = False,
    queue: Any = None,
    keep_host: bool = False,
) -> OrbitResidentProjectedTables:
    """Build compact :class:`OrbitResidentProjectedTables` without expanding cases.

    Projects each canonical orbit matrix once into
    ``T_orb = V_src^T M_c^{(c)} P_tgt^T`` (in full :math:`B_d` mode when both
    source and target bases are :math:`S_d`-equivariant, falling back seamlessly
    to :math:`\\mathbb{Z}_2^d` reflection orbits otherwise). Optionally applies
    orbit-level low-rank SVD compression and/or per-column rescaled FP16
    packing, and uploads to *queue* when supplied.
    """
    from volumential._runtime.precision import per_box_rescale
    from volumential.fmm.pde_conforming.basis import (
        _BD_PERMS,
        bd_grid_node_perm,
        build_bd_source_mode_maps,
        encode_bd_code,
        infer_bd_code_from_node_perm,
    )

    dim_i, q_i = int(dim), int(q)
    n_q, n_src = int(v_src.shape[0]), int(v_src.shape[1])
    out_dt = np.dtype(out_dtype)
    if p_tgt_unit is not None:
        n_tgt = int(p_tgt_unit.shape[0])
    elif p_tgt_by_lev:
        n_tgt = int(next(iter(p_tgt_by_lev.values())).shape[0])
    else:
        n_tgt = len(tgt_parities)

    c_to_tbl_i = np.asarray(c_to_tbl, dtype=np.int64)
    tbl_to_c = np.empty(n_q, dtype=np.int64)
    tbl_to_c[c_to_tbl_i] = np.arange(n_q, dtype=np.int64)

    src_par_i32, src_perm_gather, is_sd_src = build_bd_source_mode_maps(
        modes_src_act, dim_i
    )
    src_par_u8 = np.ascontiguousarray(src_par_i32, dtype=np.uint8)
    tgt_par_u8 = np.ascontiguousarray(tgt_parities, dtype=np.uint8)

    perms = _BD_PERMS[dim_i]
    n_perms = len(perms)

    def _p_tgt_for(tgt_lv: int) -> np.ndarray:
        p_use = p_tgt_unit if is_homogeneous else p_tgt_by_lev[tgt_lv]
        assert p_use is not None
        return p_use

    def _tgt_perm_mats_for(tgt_lv: int) -> Sequence[np.ndarray | None] | None:
        if is_homogeneous:
            return tgt_perm_mats_unit
        return tgt_perm_mats_by_lev.get(tgt_lv)

    active_lvs = {
        tgt_lv for items in keys_by_orbit.values() for _, tgt_lv, _ in items
    }
    all_sd_tgt = bool(allow_sd) and is_sd_src and bool(active_lvs)
    if all_sd_tgt:
        for lv in active_lvs:
            mats_lv = _tgt_perm_mats_for(lv)
            if mats_lv is None or len(mats_lv) != n_perms or any(
                mats_lv[p_i] is None for p_i in range(1, n_perms)
            ):
                all_sd_tgt = False
                break

    symmetry_mode = "bd" if all_sd_tgt else "z2"
    id_perm = tuple(range(dim_i))

    # Map each unique (tgt_lv, perm_idx) to a compact post-transform id (0 = id)
    tgt_perm_mats_list: list[np.ndarray | None] = [None]
    tgt_tf_lookup: dict[tuple[int, int], int] = {}

    def _get_tgt_tf_id(tgt_lv: int, perm_idx: int) -> int:
        if perm_idx == 0 or symmetry_mode != "bd":
            return 0
        key_tf = (0 if is_homogeneous else int(tgt_lv), int(perm_idx))
        existing = tgt_tf_lookup.get(key_tf)
        if existing is not None:
            return existing
        mats_lv = _tgt_perm_mats_for(tgt_lv)
        assert mats_lv is not None
        mat_p = mats_lv[perm_idx]
        if mat_p is None:
            tgt_tf_lookup[key_tf] = 0
            return 0
        tf_id = len(tgt_perm_mats_list)
        tgt_perm_mats_list.append(np.ascontiguousarray(mat_p, dtype=out_dt))
        tgt_tf_lookup[key_tf] = tf_id
        return tf_id

    n_cases_i = int(n_comp_cases)
    case_orbit_id = np.zeros(n_cases_i, dtype=np.int32)
    case_b_code_u8 = np.zeros(n_cases_i, dtype=np.uint8)
    case_tgt_tf_id = np.zeros(n_cases_i, dtype=np.int32)

    t_orbits_host: dict[int, np.ndarray] = {}
    svd_orbits_host: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    svd_orbit_ranks: dict[int, int] = {}
    fp16_bits_host: dict[int, np.ndarray] = {}
    fp16_scales_host: dict[int, np.ndarray] = {}
    self_proj_by_lev: dict[int, np.ndarray] = {}

    next_slot = 0
    for (tlev, oid), orbit_items in keys_by_orbit.items():
        if not orbit_items:
            continue
        mc_tbl = unpack_orbit_matrix(tlev, oid)
        if out_dt.kind != "c" and np.iscomplexobj(mc_tbl):
            max_im = float(np.max(np.abs(np.imag(mc_tbl)))) if mc_tbl.size else 0.0
            max_re = float(np.max(np.abs(np.real(mc_tbl)))) if mc_tbl.size else 1.0
            scale = max(max_re, 1.0)
            if max_im > 1e-12 * scale:
                raise ValueError(
                    f"orbit matrix (tlev={tlev}, oid={oid}) has non-negligible "
                    f"imaginary part ({max_im:.2e}) for real dtype {out_dt}"
                )
            mc_tbl = np.ascontiguousarray(np.real(mc_tbl), dtype=np.float64)
        mc_canon = np.ascontiguousarray(mc_tbl[np.ix_(c_to_tbl_i, c_to_tbl_i)])

        decoded_items: list[
            tuple[int, int, int, int, int, int, np.ndarray]
        ] = []
        for idx_k, tgt_lv, cid in orbit_items:
            fwd_c = tbl_to_c[orbit_meta.case_fwd_perm[cid][c_to_tbl_i]]
            b_code = infer_bd_code_from_node_perm(fwd_c, q_i, dim_i)
            perm_idx = b_code >> 3
            refl_in = b_code & 7
            decoded_items.append(
                (idx_k, tgt_lv, cid, b_code, perm_idx, refl_in, fwd_c)
            )

        # Group by (tgt_lv) in B_d mode or (tgt_lv, perm_idx) in Z_2^d mode.
        # Self cases always take their own canonical slot (b_code = 0).
        groups: dict[
            tuple[int, int, bool],
            list[tuple[int, int, int, int, int, int, np.ndarray]],
        ] = {}
        for rec in decoded_items:
            idx_k, tgt_lv, cid, b_code, perm_idx, refl_in, fwd_c = rec
            is_self = cid in self_cids
            lv_key = 0 if is_homogeneous else int(tgt_lv)
            sub_k = (
                cid
                if is_self
                else (0 if symmetry_mode == "bd" else perm_idx)
            )
            groups.setdefault((lv_key, sub_k, is_self), []).append(rec)

        for (_lv_k, grp_sub, is_self), grp_recs in groups.items():
            slot = next_slot
            next_slot += 1
            rep_tgt_lv = grp_recs[0][1]
            p_tgt_use = _p_tgt_for(rep_tgt_lv)

            if is_self:
                _idx_k0, tgt_lv0, cid0, _bc0, _pi0, _ri0, fwd_c0 = grp_recs[0]
                inv_c0 = np.argsort(fwd_c0)
                v_p = v_src[inv_c0, :]
                p_pt = p_tgt_use[:, inv_c0].T
                r_t = (
                    (v_p.T @ (mc_canon @ p_pt))
                    if n_tgt <= n_src
                    else ((v_p.T @ mc_canon) @ p_pt)
                )
                self_proj = self_proj_by_lev.get(tgt_lv0)
                if self_proj is None:
                    s_act = (
                        s_up_unit_by_alpha[d_alpha][0]
                        if is_homogeneous
                        else s_up_lev_by_alpha[(tgt_lv0, d_alpha)][0]
                    )
                    self_proj = np.ascontiguousarray((p_tgt_use @ s_act).T)
                    self_proj_by_lev[tgt_lv0] = self_proj
                r_t = r_t - (
                    float(orbit_meta.case_sign[cid0])
                    * float(d_sgn)
                    * (float(tables[tlev].source_box_extent) ** up_pow)
                ) * self_proj
                t_orb = np.ascontiguousarray(
                    (inv_scale_factor * r_t).astype(out_dt, copy=False)
                )
                for idx_k, _tlv, _cid, _bc, _pi, _ri, _fc in grp_recs:
                    case_orbit_id[idx_k] = slot
                    case_b_code_u8[idx_k] = 0
                    case_tgt_tf_id[idx_k] = 0
            elif symmetry_mode == "bd":
                r_t = (
                    (v_src.T @ (mc_canon @ p_tgt_use.T))
                    if n_tgt <= n_src
                    else ((v_src.T @ mc_canon) @ p_tgt_use.T)
                )
                t_orb = np.ascontiguousarray(
                    (inv_scale_factor * r_t).astype(out_dt, copy=False)
                )
                for idx_k, tgt_lv, _cid, b_code, perm_idx, _ri, _fc in grp_recs:
                    case_orbit_id[idx_k] = slot
                    case_b_code_u8[idx_k] = np.uint8(b_code)
                    case_tgt_tf_id[idx_k] = _get_tgt_tf_id(tgt_lv, perm_idx)
            else:
                # Z_2^d fallback: bake pure axis permutation pi into canonical slot
                pi_tup = perms[grp_sub]
                fwd_pi = bd_grid_node_perm(q_i, dim_i, pi_tup, 0)
                inv_pi = np.argsort(fwd_pi)
                v_p = v_src[inv_pi, :]
                p_pt = p_tgt_use[:, inv_pi].T
                r_t = (
                    (v_p.T @ (mc_canon @ p_pt))
                    if n_tgt <= n_src
                    else ((v_p.T @ mc_canon) @ p_pt)
                )
                t_orb = np.ascontiguousarray(
                    (inv_scale_factor * r_t).astype(out_dt, copy=False)
                )
                for idx_k, _tlv, _cid, _bc, _pi_i, refl_in, _fc in grp_recs:
                    refl_out = _permute_refl_mask_out(refl_in, pi_tup)
                    case_orbit_id[idx_k] = slot
                    case_b_code_u8[idx_k] = np.uint8(
                        encode_bd_code(id_perm, refl_out)
                    )
                    case_tgt_tf_id[idx_k] = 0

            compressed_svd = None
            if svd_tol is not None and not is_self:
                compressed_svd = _svd_compress_orbit_matrix(
                    t_orb,
                    svd_tol=float(svd_tol),
                    svd_rank_ratio=float(svd_rank_ratio),
                    out_dtype=out_dt,
                )
            if compressed_svd is not None:
                u_o, v_o = compressed_svd
                svd_orbits_host[slot] = (u_o, v_o)
                svd_orbit_ranks[slot] = int(u_o.shape[1])
            elif use_fp16_storage and out_dt == np.dtype(np.float32):
                f16_t, sc_col = per_box_rescale(
                    np.ascontiguousarray(t_orb.T, dtype=np.float32)
                )
                fp16_bits_host[slot] = np.ascontiguousarray(f16_t.T.view(np.uint16))
                fp16_scales_host[slot] = np.ascontiguousarray(
                    sc_col, dtype=np.float32
                )
            else:
                t_orbits_host[slot] = t_orb

    if symmetry_mode != "bd":
        src_perm_gather = np.broadcast_to(
            np.arange(n_src, dtype=np.int32)[None, :], (n_perms, n_src)
        ).copy()

    dense_expanded_bytes = n_cases_i * n_src * n_tgt * int(out_dt.itemsize)
    post_mat_bytes = 0
    for mat_p in tgt_perm_mats_list:
        if mat_p is not None:
            n_out = int(mat_p.shape[0])
            if mat_p.size:
                abs_m = np.abs(mat_p)
                row_max = np.max(abs_m, axis=1, keepdims=True)
                col_max = np.max(abs_m, axis=0, keepdims=True)
                nnz = int(
                    np.count_nonzero(abs_m > (1e-14 * np.minimum(row_max, col_max)))
                )
            else:
                nnz = 0
            post_mat_bytes += nnz * (int(out_dt.itemsize) + 4) + (n_out + 1) * 4
    orbit_table_bytes = (
        sum(int(a.nbytes) for a in t_orbits_host.values())
        + sum(int(u.nbytes + v.nbytes) for u, v in svd_orbits_host.values())
        + sum(int(a.nbytes) for a in fp16_bits_host.values())
        + sum(int(a.nbytes) for a in fp16_scales_host.values())
        + int(src_par_u8.nbytes + tgt_par_u8.nbytes + src_perm_gather.nbytes)
        + post_mat_bytes
    )

    result = OrbitResidentProjectedTables(
        dim=dim_i,
        n_src=n_src,
        n_tgt=n_tgt,
        n_comp_cases=n_cases_i,
        n_orbits_total=next_slot,
        symmetry_mode=symmetry_mode,
        dtype=out_dt,
        T_orbits_host=t_orbits_host if t_orbits_host else None,
        T_orbits_dev=None,
        case_orbit_id=case_orbit_id,
        case_b_code_u8=case_b_code_u8,
        case_tgt_transform_id=case_tgt_tf_id,
        src_mode_parity=src_par_u8,
        tgt_mode_parity=tgt_par_u8,
        src_perm_gather=src_perm_gather,
        tgt_perm_mats=tuple(tgt_perm_mats_list),
        T_orbits_fp16_bits_host=fp16_bits_host if fp16_bits_host else None,
        T_orbits_fp16_scales_host=fp16_scales_host if fp16_scales_host else None,
        svd_orbits_host=svd_orbits_host if svd_orbits_host else None,
        svd_orbit_ranks=svd_orbit_ranks,
        dense_expanded_bytes=dense_expanded_bytes,
        orbit_table_bytes=orbit_table_bytes,
        orbit_device_bytes=0,
    )
    if queue is not None:
        return result.to_device(queue, keep_host=keep_host)
    return result
