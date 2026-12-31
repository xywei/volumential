# SPDX-License-Identifier: MIT
"""Cache payload serialization for :class:`List1FactoredTable`."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _types as _tp
from ._symmetry import _WeylCompressedSelf


_DIRECT_ARRAYS = (
    ("v_cheb_1d", "v_cheb_1d"), ("c_gl_to_cheb_1d", "c_gl_to_cheb_1d"),
    ("act_col_indices", "act_col_indices"), ("src_par", "src_par"),
    ("src_perm_gather", "src_perm_gather"), ("tgt_par", "tgt_par"),
    ("_oct_node_idx", "oct_node_idx"), ("_oct_par_signs", "oct_par_signs"),
)
_INT_META = ("n_src_active", "n_muted_removed", "n_tgt_modes")


def _pack_orbit(
    orb: _tp._CanonicalOrbitFactor, pfx: str, extra: dict[str, np.ndarray],
    *, key: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Serialize one :class:`_CanonicalOrbitFactor` into metadata and *extra*."""
    entry: dict[str, Any] = {
        "orbit_id": int(orb.orbit_id), "name": str(orb.name),
        "canonical_offset": list(orb.canonical_offset),
        "is_svd": bool(orb.is_svd), "rank": int(orb.rank),
        **({"key": [int(c) for c in key]} if key is not None else {}),
    }
    if orb.is_svd:
        assert orb.u_left is not None and orb.v_right is not None
        extra[f"{pfx}_u"], extra[f"{pfx}_v"] = orb.u_left, orb.v_right
    else:
        assert orb.core is not None
        extra[f"{pfx}_c"] = orb.core
    return entry


def _unpack_orbit(
    om: dict[str, Any], pfx: str, extra: dict[str, np.ndarray]
) -> _tp._CanonicalOrbitFactor:
    """Reconstruct one :class:`_CanonicalOrbitFactor` from metadata and *extra*."""
    sv, co = bool(om["is_svd"]), om["canonical_offset"]
    return _tp._CanonicalOrbitFactor(
        int(om["orbit_id"]), str(om["name"]), (int(co[0]), int(co[1]), int(co[2])),
        sv, int(om["rank"]), None if sv else extra[f"{pfx}_c"],
        extra[f"{pfx}_u"] if sv else None, extra[f"{pfx}_v"] if sv else None,
    )


def _get8(extra: dict[str, np.ndarray], pfx: str) -> tuple[np.ndarray, ...]:
    """Fetch 8 parity-indexed arrays ``{pfx}_{0..7}`` from *extra*."""
    return tuple(extra[f"{pfx}_{p}"] for p in range(8))


def _pack_projected_payload(table: Any) -> Any:
    """Pack *table* into a cached ``ProjectedTablePayload``."""
    from volumential.fmm.pde_conforming._projected_cache import (
        ProjectedTablePayload,
    )

    extra = {k: getattr(table, a) for a, k in _DIRECT_ARRAYS}
    for p, (a_r, m_c, blk) in enumerate(table._p_act_mut_blocks):
        extra[f"pmut_a_{p}"], extra[f"pmut_m_{p}"], extra[f"pmut_b_{p}"] = (
            a_r, m_c, blk,
        )
    meta: dict[str, Any] = {
        "dtype": table.dtype.str,
        **{k: int(getattr(table, k)) for k in _INT_META},
        "orbits": [
            _pack_orbit(o, f"orb_{i}", extra)
            for i, o in enumerate(table.orbit_factors)
        ],
        "has_u_oct": table._u_oct_by_par is not None,
        "has_s_raw_oct": table._s_raw_oct_by_par is not None,
        "has_self_res": table._self_residual_core is not None,
        "has_self_weyl": table._self_weyl is not None,
    }
    for pfx, seq in (
        ("u_oct", table._u_oct_by_par), ("s_oct", table._s_raw_oct_by_par)
    ):
        if seq is not None:
            extra.update({f"{pfx}_{p}": b for p, b in enumerate(seq)})
    if (sc := table._self_residual_core) is not None:
        meta["self_res_shape"] = [int(sc.n_tgt), int(sc.n_src)]
        for p in range(8):
            extra[f"sres_s_{p}"] = sc.src_blocks[p]
            extra[f"sres_t_{p}"] = sc.tgt_blocks[p]
            extra[f"sres_m_{p}"] = sc.mat_blocks[p]
    if (sw := table._self_weyl) is not None:
        extra.update({
            "weyl_rep_rows": sw.rep_rows, "weyl_row_to_rep": sw.row_to_rep,
            "weyl_row_to_stab": sw.row_to_stab, "weyl_rep_mat": sw.rep_mat,
            "weyl_stab_perms": np.stack(sw.stab_perms, axis=0),
        })
    p_cnts: list[int] = []
    for pi, pblks in enumerate(table._a_perm_blocks):
        p_cnts.append(-1 if pblks is None else len(pblks))
        if pblks is not None:
            for bi, (ro, ci, bt) in enumerate(pblks):
                extra[f"aperm_{pi}_{bi}_r"] = ro
                extra[f"aperm_{pi}_{bi}_c"] = ci
                extra[f"aperm_{pi}_{bi}_m"] = bt
    meta["a_perm_counts"] = p_cnts
    meta["cross_size_orbits"] = [
        _pack_orbit(o, f"cs_{i}", extra, key=k)
        for i, (k, o) in enumerate(getattr(table, "cross_size_factors", {}).items())
    ]
    return ProjectedTablePayload(
        T_cases=np.zeros((1,), dtype=table.dtype),
        extra_arrays=extra, metadata=meta, from_cache=False,
    )


def _unpack_projected_payload(
    cls: type[Any], config: _tp.List1FactoredConfig, payload: Any
) -> Any:
    """Reconstruct a factored table instance of *cls* from a cached payload."""
    extra, meta = payload.extra_arrays, payload.metadata
    obj = object.__new__(cls)
    obj.config, obj.dtype = config, np.dtype(meta["dtype"])
    obj.quad_order, obj.n_q = int(config.quad_order), int(config.quad_order) ** 3
    for attr, key in _DIRECT_ARRAYS:
        setattr(obj, attr, extra[key])
    for key in _INT_META:
        setattr(obj, key, int(meta[key]))
    obj._grid_folds, obj._cross_size_meta = {}, {}
    orbs = [
        _unpack_orbit(o, f"orb_{i}", extra) for i, o in enumerate(meta["orbits"])
    ]
    obj.orbit_factors = (orbs[0], orbs[1], orbs[2])
    obj._u_oct_by_par = _get8(extra, "u_oct") if meta["has_u_oct"] else None
    obj._s_raw_oct_by_par = _get8(extra, "s_oct") if meta["has_s_raw_oct"] else None
    obj._self_residual_core = (
        _tp._ParityBlockDiagSelf(
            int(meta["self_res_shape"][0]), int(meta["self_res_shape"][1]),
            _get8(extra, "sres_s"), _get8(extra, "sres_t"), _get8(extra, "sres_m"),
        )
        if meta["has_self_res"] else None
    )
    if meta["has_self_weyl"]:
        s2d = extra["weyl_stab_perms"]
        obj._self_weyl = _WeylCompressedSelf(
            extra["weyl_rep_rows"], extra["weyl_row_to_rep"],
            extra["weyl_row_to_stab"],
            tuple(np.ascontiguousarray(s2d[i]) for i in range(s2d.shape[0])),
            extra["weyl_rep_mat"],
        )
    else:
        obj._self_weyl = None
    obj._p_act_mut_blocks = tuple(
        (extra[f"pmut_a_{p}"], extra[f"pmut_m_{p}"], extra[f"pmut_b_{p}"])
        for p in range(8)
    )
    a_perm = (
        tuple(
            None if cnt < 0 else tuple(
                (
                    extra[f"aperm_{pi}_{bi}_r"], extra[f"aperm_{pi}_{bi}_c"],
                    extra[f"aperm_{pi}_{bi}_m"],
                )
                for bi in range(int(cnt))
            )
            for pi, cnt in enumerate(meta["a_perm_counts"])
        )
        if obj.tgt_par.size > 0 else ()
    )
    obj.cross_size_factors = {
        (int(o["key"][0]), int(o["key"][1]), int(o["key"][2])): _unpack_orbit(
            o, f"cs_{i}", extra
        )
        for i, o in enumerate(meta.get("cross_size_orbits", ()))
    }
    obj._init_derived_tables(a_perm_blocks=a_perm)
    return obj
