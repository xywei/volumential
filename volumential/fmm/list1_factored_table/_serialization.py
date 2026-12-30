# SPDX-License-Identifier: MIT
"""Cache payload serialization for :class:`List1FactoredTable`."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.list1_factored_table._symmetry import (
    _decode_orbit_b_code,
    _WeylCompressedSelf,
)
from volumential.fmm.list1_factored_table._types import (
    ALL_NONSELF_OFFSETS_3D,
    List1FactoredConfig,
    _CanonicalOrbitFactor,
    _ParityBlockDiagSelf,
)
from volumential.tables.orbits import b_code_node_permutation


def _pack_projected_payload(table: Any) -> Any:
    """Pack *table* into a cached ``ProjectedTablePayload``."""
    from volumential.fmm.pde_conforming._projected_cache import (
        ProjectedTablePayload,
    )

    extra: dict[str, np.ndarray] = {
        "v_cheb_1d": table.v_cheb_1d,
        "c_gl_to_cheb_1d": table.c_gl_to_cheb_1d,
        "act_col_indices": table.act_col_indices,
        "src_par": table.src_par,
        "src_perm_gather": table.src_perm_gather,
        "tgt_par": table.tgt_par,
        "oct_node_idx": table._oct_node_idx,
        "oct_par_signs": table._oct_par_signs,
    }
    for p, (a_rows, m_cols, blk) in enumerate(table._p_act_mut_blocks):
        extra[f"pmut_a_{p}"] = a_rows
        extra[f"pmut_m_{p}"] = m_cols
        extra[f"pmut_b_{p}"] = blk

    orbit_meta: list[dict[str, Any]] = []
    for oid, orb in enumerate(table.orbit_factors):
        orbit_meta.append(
            {
                "orbit_id": int(orb.orbit_id),
                "name": str(orb.name),
                "canonical_offset": list(orb.canonical_offset),
                "is_svd": bool(orb.is_svd),
                "rank": int(orb.rank),
            }
        )
        if orb.is_svd:
            assert orb.u_left is not None and orb.v_right is not None
            extra[f"orb_{oid}_u"] = orb.u_left
            extra[f"orb_{oid}_v"] = orb.v_right
        else:
            assert orb.core is not None
            extra[f"orb_{oid}_c"] = orb.core

    meta: dict[str, Any] = {
        "dtype": table.dtype.str,
        "n_src_active": int(table.n_src_active),
        "n_muted_removed": int(table.n_muted_removed),
        "n_tgt_modes": int(table.n_tgt_modes),
        "orbits": orbit_meta,
        "has_u_oct": table._u_oct_by_par is not None,
        "has_s_raw_oct": table._s_raw_oct_by_par is not None,
        "has_self_res": table._self_residual_core is not None,
        "has_self_weyl": table._self_weyl is not None,
    }
    if table._u_oct_by_par is not None:
        for p, blk in enumerate(table._u_oct_by_par):
            extra[f"u_oct_{p}"] = blk
    if table._s_raw_oct_by_par is not None:
        for p, blk in enumerate(table._s_raw_oct_by_par):
            extra[f"s_oct_{p}"] = blk
    if table._self_residual_core is not None:
        sc = table._self_residual_core
        meta["self_res_shape"] = [int(sc.n_tgt), int(sc.n_src)]
        for p in range(8):
            extra[f"sres_s_{p}"] = sc.src_blocks[p]
            extra[f"sres_t_{p}"] = sc.tgt_blocks[p]
            extra[f"sres_m_{p}"] = sc.mat_blocks[p]
    if table._self_weyl is not None:
        sw = table._self_weyl
        extra["weyl_rep_rows"] = sw.rep_rows
        extra["weyl_row_to_rep"] = sw.row_to_rep
        extra["weyl_row_to_stab"] = sw.row_to_stab
        extra["weyl_stab_perms"] = np.stack(sw.stab_perms, axis=0)
        extra["weyl_rep_mat"] = sw.rep_mat

    perm_counts: list[int] = []
    for p_idx, p_blks in enumerate(table._a_perm_blocks):
        if p_blks is None:
            perm_counts.append(-1)
        else:
            perm_counts.append(len(p_blks))
            for b_idx, (r_out, c_in, blk_t) in enumerate(p_blks):
                extra[f"aperm_{p_idx}_{b_idx}_r"] = r_out
                extra[f"aperm_{p_idx}_{b_idx}_c"] = c_in
                extra[f"aperm_{p_idx}_{b_idx}_m"] = blk_t
    meta["a_perm_counts"] = perm_counts
    cs_meta: list[dict[str, Any]] = []
    for cs_idx, (cs_key, orb_cs) in enumerate(
        getattr(table, "cross_size_factors", {}).items()
    ):
        cs_meta.append(
            {
                "key": [int(cs_key[0]), int(cs_key[1]), int(cs_key[2])],
                "orbit_id": int(orb_cs.orbit_id),
                "name": str(orb_cs.name),
                "canonical_offset": list(orb_cs.canonical_offset),
                "is_svd": bool(orb_cs.is_svd),
                "rank": int(orb_cs.rank),
            }
        )
        if orb_cs.is_svd:
            assert orb_cs.u_left is not None and orb_cs.v_right is not None
            extra[f"cs_{cs_idx}_u"] = orb_cs.u_left
            extra[f"cs_{cs_idx}_v"] = orb_cs.v_right
        else:
            assert orb_cs.core is not None
            extra[f"cs_{cs_idx}_c"] = orb_cs.core
    meta["cross_size_orbits"] = cs_meta

    return ProjectedTablePayload(
        T_cases=np.zeros((1,), dtype=table.dtype),
        extra_arrays=extra,
        metadata=meta,
        from_cache=False,
    )


def _unpack_projected_payload(
    cls: type[Any], config: List1FactoredConfig, payload: Any
) -> Any:
    """Reconstruct a factored table instance of *cls* from a cached payload."""
    extra: dict[str, np.ndarray] = payload.extra_arrays
    meta: dict[str, Any] = payload.metadata

    obj = object.__new__(cls)
    obj.config = config
    obj.dtype = np.dtype(meta["dtype"])
    obj.quad_order = int(config.quad_order)
    obj.n_q = obj.quad_order**3
    obj.v_cheb_1d = extra["v_cheb_1d"]
    obj.c_gl_to_cheb_1d = extra["c_gl_to_cheb_1d"]
    obj.act_col_indices = extra["act_col_indices"]
    obj.n_src_active = int(meta["n_src_active"])
    obj.n_muted_removed = int(meta["n_muted_removed"])
    obj.n_tgt_modes = int(meta["n_tgt_modes"])
    obj.src_par = extra["src_par"]
    obj.src_perm_gather = extra["src_perm_gather"]
    obj.tgt_par = extra["tgt_par"]
    obj._oct_node_idx = extra["oct_node_idx"]
    obj._oct_par_signs = extra["oct_par_signs"]
    obj._grid_folds = {}

    orbits: list[_CanonicalOrbitFactor] = []
    for oid, om in enumerate(meta["orbits"]):
        is_svd = bool(om["is_svd"])
        co = om["canonical_offset"]
        orbits.append(
            _CanonicalOrbitFactor(
                orbit_id=int(om["orbit_id"]),
                name=str(om["name"]),
                canonical_offset=(int(co[0]), int(co[1]), int(co[2])),
                is_svd=is_svd,
                rank=int(om["rank"]),
                core=None if is_svd else extra[f"orb_{oid}_c"],
                u_left=extra[f"orb_{oid}_u"] if is_svd else None,
                v_right=extra[f"orb_{oid}_v"] if is_svd else None,
            )
        )
    obj.orbit_factors = (orbits[0], orbits[1], orbits[2])

    obj._u_oct_by_par = (
        tuple(extra[f"u_oct_{p}"] for p in range(8))
        if meta["has_u_oct"]
        else None
    )
    obj._s_raw_oct_by_par = (
        tuple(extra[f"s_oct_{p}"] for p in range(8))
        if meta["has_s_raw_oct"]
        else None
    )
    if meta["has_self_res"]:
        n_t, n_s = meta["self_res_shape"]
        obj._self_residual_core = _ParityBlockDiagSelf(
            n_tgt=int(n_t),
            n_src=int(n_s),
            src_blocks=tuple(extra[f"sres_s_{p}"] for p in range(8)),
            tgt_blocks=tuple(extra[f"sres_t_{p}"] for p in range(8)),
            mat_blocks=tuple(extra[f"sres_m_{p}"] for p in range(8)),
        )
    else:
        obj._self_residual_core = None

    if meta["has_self_weyl"]:
        stab_2d = extra["weyl_stab_perms"]
        obj._self_weyl = _WeylCompressedSelf(
            rep_rows=extra["weyl_rep_rows"],
            row_to_rep=extra["weyl_row_to_rep"],
            row_to_stab=extra["weyl_row_to_stab"],
            stab_perms=tuple(
                np.ascontiguousarray(stab_2d[i]) for i in range(stab_2d.shape[0])
            ),
            rep_mat=extra["weyl_rep_mat"],
        )
    else:
        obj._self_weyl = None

    from volumential.fmm.pde_conforming.basis import (
        _mode_parity,
        select_chebyshev_mode_indices,
    )

    all_modes = select_chebyshev_mode_indices(3, obj.quad_order, "max")
    cheb_par = np.asarray([_mode_parity(m) for m in all_modes], dtype=np.int32)
    obj._cheb_par_indices = tuple(
        np.flatnonzero(cheb_par == p).astype(np.int32) for p in range(8)
    )
    act_mask = np.zeros(obj.n_q, dtype=bool)
    act_mask[obj.act_col_indices] = True
    obj._mut_col_indices = np.flatnonzero(~act_mask).astype(np.int32)
    obj._p_act_mut_blocks = tuple(
        (extra[f"pmut_a_{p}"], extra[f"pmut_m_{p}"], extra[f"pmut_b_{p}"])
        for p in range(8)
    )

    masks = np.arange(8, dtype=np.int32)[:, None]
    src_bits = masks & obj.src_par[None, :]
    src_pop = (src_bits & 1) + ((src_bits >> 1) & 1) + ((src_bits >> 2) & 1)
    obj._src_refl_signs = np.ascontiguousarray(
        np.where((src_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
    )
    if obj.tgt_par.size > 0:
        tgt_bits = masks & obj.tgt_par[None, :]
        tgt_pop = (
            (tgt_bits & 1) + ((tgt_bits >> 1) & 1) + ((tgt_bits >> 2) & 1)
        )
        obj._tgt_refl_signs = np.ascontiguousarray(
            np.where((tgt_pop & 1) == 0, 1.0, -1.0), dtype=np.float64
        )
        obj._tgt_par_indices = tuple(
            np.flatnonzero(obj.tgt_par == p).astype(np.int32) for p in range(8)
        )
        perm_blocks: list[
            tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...] | None
        ] = []
        for p_idx, cnt in enumerate(meta["a_perm_counts"]):
            if cnt < 0:
                perm_blocks.append(None)
            else:
                perm_blocks.append(
                    tuple(
                        (
                            extra[f"aperm_{p_idx}_{b_idx}_r"],
                            extra[f"aperm_{p_idx}_{b_idx}_c"],
                            extra[f"aperm_{p_idx}_{b_idx}_m"],
                        )
                        for b_idx in range(int(cnt))
                    )
                )
        obj._a_perm_blocks = tuple(perm_blocks)
    else:
        obj._tgt_refl_signs = np.zeros((8, 0), dtype=np.float64)
        obj._tgt_par_indices = ()
        obj._a_perm_blocks = ()

    obj._offset_meta = {
        d: _decode_orbit_b_code(d) for d in ALL_NONSELF_OFFSETS_3D
    }
    obj._offsets_by_orbit = tuple(
        tuple(
            d for d in ALL_NONSELF_OFFSETS_3D if obj._offset_meta[d][0] == oid
        )
        for oid in range(3)
    )
    obj._offset_node_perm = {}
    if config.factoring_mode in ("exact_orbit", "dense_orbit"):
        for d, (_, b_code, _, _, _) in obj._offset_meta.items():
            obj._offset_node_perm[d] = b_code_node_permutation(
                b_code, obj.quad_order, 3
            )
    obj.cross_size_factors = {}
    obj._cross_size_meta = {}
    for cs_idx, om in enumerate(meta.get("cross_size_orbits", ())):
        is_svd = bool(om["is_svd"])
        key_l = om["key"]
        co = om["canonical_offset"]
        key_t = (int(key_l[0]), int(key_l[1]), int(key_l[2]))
        obj.cross_size_factors[key_t] = _CanonicalOrbitFactor(
            orbit_id=int(om["orbit_id"]),
            name=str(om["name"]),
            canonical_offset=(int(co[0]), int(co[1]), int(co[2])),
            is_svd=is_svd,
            rank=int(om["rank"]),
            core=None if is_svd else extra[f"cs_{cs_idx}_c"],
            u_left=extra[f"cs_{cs_idx}_u"] if is_svd else None,
            v_right=extra[f"cs_{cs_idx}_v"] if is_svd else None,
        )
    return obj
