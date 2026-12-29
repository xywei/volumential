# SPDX-License-Identifier: MIT
"""Orbit symmetry cache and reconstruction implementations for tables."""

from __future__ import annotations

from itertools import permutations, product

import numpy as np

import volumential.tables.orbits as gallery
from volumential.tables.orbits import (
    build_arithmetic_case_metadata,
    enumerate_orbit_representatives,
    enumerate_scalar_arithmetic_representatives,
    unfold_reduced_entries,
)
from volumential.tables.table._helpers import (
    _ARITHMETIC_INVARIANT_CACHE,
    _ONLINE_SYMMETRY_MAPS_CACHE,
    _ORBIT_CANONICAL_CACHE,
    _ORBIT_RECONSTRUCTION_MAPS_CACHE,
    SymmetryReductionDiagnostics,
    _kernel_requires_identity_online_symmetry_maps,
    _kernel_symmetry_meta,
    _orbit_cache_key_vecs,
)


def _get_scalar_arithmetic_entry_ids_impl(self):
    if self.dim not in (2, 3) or _kernel_requires_identity_online_symmetry_maps(
        self.integral_knl
    ):
        return None
    key = ("scalar-arithmetic-ids", self._orbit_cache_key())
    if key in self._orbit_info_cache:
        return self._orbit_info_cache[key]
    cached = _ARITHMETIC_INVARIANT_CACHE.get(key)
    if cached is not None:
        self._orbit_info_cache[key] = cached
        return cached
    metadata = build_arithmetic_case_metadata(self)
    if metadata is None:
        return None
    entry_ids = np.ascontiguousarray(
        enumerate_scalar_arithmetic_representatives(self, metadata), dtype=np.int64
    )
    res = (entry_ids, metadata)
    _ARITHMETIC_INVARIANT_CACHE[key] = res
    self._orbit_info_cache[key] = res
    return res


def _get_scalar_arithmetic_invariant_entry_info_impl(self):
    key = ("scalar-arithmetic", self._orbit_cache_key())
    if key in self._orbit_info_cache:
        return self._orbit_info_cache[key]
    cached = _ARITHMETIC_INVARIANT_CACHE.get(key)
    if cached is not None:
        self._orbit_info_cache[key] = cached
        return cached
    scalar = self._get_scalar_arithmetic_entry_ids()
    if scalar is None:
        return None
    entry_ids, meta = scalar
    res = {
        "kind": "scalar-arithmetic-orbit",
        "entry_ids": entry_ids,
        **self._entry_index_arrays(entry_ids),
        "arithmetic_metadata": {
            k: v for k, v in meta.items() if k != "case_value_offsets_i64"
        },
    }
    _ARITHMETIC_INVARIANT_CACHE[key] = res
    self._orbit_info_cache[key] = res
    return res


def _get_signed_arithmetic_entry_ids_impl(self):
    structure = self._get_orbit_structure()
    if structure is None:
        return None
    # keyed by the symmetry group: kernels that share it share the array
    group = (
        int(self.dim),
        int(self.quad_order),
        _orbit_cache_key_vecs(self.interaction_case_vecs),
        structure.engine,
        structure.transform_signs.tobytes(),
        structure.transform_perms.tobytes(),
        structure.transform_characters.tobytes(),
    )
    return self._cached_orbit(
        _ARITHMETIC_INVARIANT_CACHE,
        ("signed-arithmetic-ids", group),
        lambda: np.ascontiguousarray(
            enumerate_orbit_representatives(structure), dtype=np.int64
        ),
    )


def reconstruct_full_table_from_symmetry_impl(self, canonical_data=None):
    """Reconstruct full table data from orbit-canonical representatives."""
    structure = self._get_orbit_structure()
    orbit_info = None if structure is not None else self._get_orbit_canonical_info()
    entry_ids = (
        np.asarray(orbit_info["entry_ids"], dtype=np.int64)
        if orbit_info is not None
        else np.sort(self._get_invariant_entry_ids())
    )
    if canonical_data is None:
        rep_vals = self.get_entry_data_for_full_indices(entry_ids)
    else:
        cdata = np.asarray(canonical_data, dtype=self.dtype)
        if cdata.shape[0] == self._full_entry_count():
            rep_vals = cdata[entry_ids]
        elif cdata.shape[0] == len(entry_ids):
            rep_vals = cdata
        else:
            raise ValueError(
                "canonical_data must be indexed by full table entry ids or "
                "by orbit representatives; expected length "
                f"{self._full_entry_count()} "
                f"or {len(entry_ids)}, got {cdata.shape[0]}"
            )

    if orbit_info is None:
        assert structure is not None
        return unfold_reduced_entries(
            structure, entry_ids, np.asarray(rep_vals, dtype=self.dtype)
        )

    c_ids = np.asarray(orbit_info["canonical_entry_ids"], dtype=np.int64)
    c_scales = np.asarray(orbit_info["canonical_scales"], dtype=self.dtype)
    pos = np.searchsorted(entry_ids, c_ids)
    if np.any(pos >= len(entry_ids)) or not np.array_equal(entry_ids[pos], c_ids):
        raise RuntimeError("orbit canonical IDs are not present in representatives")
    return c_scales * rep_vals[pos]


def get_symmetry_reduction_diagnostics_impl(self, reference_data=None):
    """Return paper-facing symmetry-reduction counts and reconstruction errors."""
    info = self._get_orbit_canonical_info()
    entry_ids = np.asarray(info["entry_ids"], dtype=np.int64)
    c_ids = np.asarray(info["canonical_entry_ids"], dtype=np.int64)
    c_scales = np.asarray(info["canonical_scales"], dtype=self.dtype)
    signs = np.real(c_scales).astype(np.float64)

    full_cnt, rep_cnt = len(c_ids), len(entry_ids)
    _, orbit_sizes = np.unique(c_ids, return_counts=True)
    sz_vals, sz_cnts = np.unique(orbit_sizes, return_counts=True)

    if reference_data is None and not self.table_data_is_symmetry_reduced:
        reference_data = self.data
    max_err = l2_err = None
    if reference_data is not None:
        ref = np.asarray(reference_data, dtype=self.dtype)
        if ref.shape[0] != full_cnt:
            raise ValueError(
                f"reference_data must be indexed by full table entry ids; "
                f"expected length {full_cnt}, got {ref.shape[0]}"
            )
        if np.all(np.isfinite(ref[c_ids])) and np.all(np.isfinite(ref)):
            errs = np.abs(self.reconstruct_full_table_from_symmetry(ref) - ref)
            max_err = float(np.max(errs))
            l2_err = float(np.linalg.norm(errs))

    itemsize = np.dtype(self.dtype).itemsize
    return SymmetryReductionDiagnostics(
        full_entry_count=full_cnt,
        representative_count=rep_cnt,
        compression_ratio=float(full_cnt / rep_cnt),
        orbit_size_histogram=tuple(
            (int(s), int(c))
            for s, c in zip(sz_vals.tolist(), sz_cnts.tolist(), strict=True)
        ),
        sign_metadata_count=int(np.count_nonzero(~np.isclose(signs, 1.0))),
        negative_scale_count=int(np.count_nonzero(signs < 0)),
        unreduced_payload_bytes=int(full_cnt * itemsize),
        reconstructed_payload_bytes=int(rep_cnt * itemsize),
        metadata_payload_bytes=int(c_ids.nbytes + c_scales.nbytes),
        max_reconstruction_error=max_err,
        l2_reconstruction_error=l2_err,
    )


def _get_orbit_reconstruction_maps_cached_impl(self, direction_key):
    runtime_dir = None
    if direction_key is not None:
        runtime_dir = np.asarray(direction_key, dtype=np.float64)
        if runtime_dir.shape != (int(self.dim),):
            raise ValueError(
                "symmetry_source_direction has incompatible shape "
                f"{runtime_dir.shape}; "
                f"expected ({int(self.dim)},)"
            )
    self._attach_directional_symmetry_metadata(self.integral_knl, runtime_dir)

    enc_base = getattr(self.case_encode, "_base", None)
    enc_shift = getattr(self.case_encode, "_shift", None)
    use_global = enc_base is not None and enc_shift is not None
    gkey = (
        ("recon-maps", self._orbit_cache_key(direction_key), enc_base, enc_shift)
        if use_global
        else None
    )
    ikey = ("recon-maps-local", direction_key)
    if ikey in self._orbit_info_cache:
        return self._orbit_info_cache[ikey]
    if gkey is not None:
        cached = _ORBIT_RECONSTRUCTION_MAPS_CACHE.get(gkey)
        if cached is not None:
            self._orbit_info_cache[ikey] = cached
            return cached

    all_axes = self._get_all_mode_axes()
    axes_flip = (self.quad_order - 1) - all_axes
    weights = np.array(
        [self.quad_order ** (self.dim - 1 - i) for i in range(self.dim)],
        dtype=np.int64,
    )
    case_vecs = np.asarray(self.interaction_case_vecs, dtype=np.int32)
    constraint, sign_eval = _kernel_symmetry_meta(self.integral_knl)

    mode_maps, case_maps, t_signs, t_sigs = [], [], [], []
    for st in product((-1, 1), repeat=self.dim):
        sgn = np.asarray(st, dtype=np.int32)
        for pt in permutations(range(self.dim)):
            if not constraint(st, pt):
                continue
            perm = np.asarray(pt, dtype=np.int32)
            s_p = sgn[perm]
            mapped = np.where(
                (s_p < 0)[None, :], axes_flip[:, perm], all_axes[:, perm]
            )
            mode_maps.append((mapped @ weights).astype(np.int32))
            mapped_cvecs = (case_vecs * sgn)[:, perm]
            encoded = gallery._encode_case_vecs(self, mapped_cvecs)
            case_maps.append(self.case_indices[encoded].astype(np.int32))
            ts = int(sign_eval(st, pt))
            if ts not in (-1, 1):
                raise RuntimeError(
                    f"kernel symmetry transform sign must be +/-1, got {ts}"
                )
            t_signs.append(ts)
            t_sigs.append((tuple(int(v) for v in st), tuple(int(v) for v in pt)))

    if not mode_maps:
        mode_maps = [np.arange(self.n_q_points, dtype=np.int32)]
        case_maps = [np.arange(self.n_cases, dtype=np.int32)]
        t_signs = [1]
        t_sigs = [((1,) * self.dim, tuple(range(self.dim)))]

    res = {
        "transform_qpoint_map": np.ascontiguousarray(
            np.vstack(mode_maps), dtype=np.int32
        ),
        "transform_case_map": np.ascontiguousarray(
            np.vstack(case_maps), dtype=np.int32
        ),
        "transform_signs": np.asarray(t_signs, dtype=np.int8),
        "transform_signatures": tuple(t_sigs),
    }
    if gkey is not None:
        _ORBIT_RECONSTRUCTION_MAPS_CACHE[gkey] = res
    self._orbit_info_cache[ikey] = res
    return res


def _get_online_symmetry_maps_cached_impl(self, direction_key):
    rmaps = self._get_orbit_reconstruction_maps_cached(direction_key)
    enc_base = getattr(self.case_encode, "_base", None)
    enc_shift = getattr(self.case_encode, "_shift", None)
    gkey = (
        ("online-maps", self._orbit_cache_key(direction_key), enc_base, enc_shift)
        if enc_base is not None and enc_shift is not None
        else None
    )
    ikey = ("online-maps-local", direction_key)
    if ikey in self._orbit_info_cache:
        return self._orbit_info_cache[ikey]
    if gkey is not None:
        cached = _ONLINE_SYMMETRY_MAPS_CACHE.get(gkey)
        if cached is not None:
            self._orbit_info_cache[ikey] = cached
            return cached

    t_qmap, t_cmap = rmaps["transform_qpoint_map"], rmaps["transform_case_map"]
    t_signs, t_sigs = rmaps["transform_signs"], rmaps["transform_signatures"]
    if len(t_signs) == 0:
        raise RuntimeError("failed to select online symmetry transform")
    tie = [
        (
            0 if int(t_signs[i]) > 0 else 1,
            t_sigs[i][1],
            tuple(0 if v > 0 else 1 for v in t_sigs[i][0]),
        )
        for i in range(len(t_signs))
    ]
    best_idx = np.array(
        [
            min(range(len(t_signs)), key=lambda i: (int(t_qmap[i, sm]), tie[i]))
            for sm in range(self.n_q_points)
        ],
        dtype=np.intp,
    )
    res = {
        "mode_qpoint_map": np.ascontiguousarray(t_qmap[best_idx], dtype=np.int32),
        "mode_case_map": np.ascontiguousarray(t_cmap[best_idx], dtype=np.int32),
        "mode_case_scale": np.broadcast_to(
            t_signs[best_idx, None], (self.n_q_points, self.n_cases)
        ).astype(np.int8, copy=True),
    }
    if gkey is not None:
        _ONLINE_SYMMETRY_MAPS_CACHE[gkey] = res
    self._orbit_info_cache[ikey] = res
    return res


def _get_orbit_canonical_info_impl(self):
    """Canonicalize (source_mode, target_mode, case) under full group action."""
    key = self._orbit_cache_key()
    if key in self._orbit_info_cache:
        return self._orbit_info_cache[key]
    cached = _ORBIT_CANONICAL_CACHE.get(key)
    if cached is not None:
        self._orbit_info_cache[key] = cached
        return cached

    n_entries = self.n_cases * self.n_pairs
    n_q_i64, n_pairs_i64 = np.int64(self.n_q_points), np.int64(self.n_pairs)
    rmaps = self._get_orbit_reconstruction_maps()
    mode_maps = rmaps["transform_qpoint_map"]
    case_maps = np.asarray(rmaps["transform_case_map"], dtype=np.int64)
    t_signs = [np.int8(s) for s in rmaps["transform_signs"]]

    mapped_pairs = [
        (
            mode_maps[g].astype(np.int64)[:, None] * n_q_i64
            + mode_maps[g].astype(np.int64)[None, :]
        ).ravel()
        for g in range(len(mode_maps))
    ]
    id_pairs = np.arange(n_pairs_i64, dtype=np.int64)
    closed = gallery._transform_maps_are_closed(
        mode_maps, case_maps, signatures=rmaps["transform_signatures"]
    )

    canon_ids = np.empty(n_entries, dtype=np.int64)
    best_signs = np.empty(n_entries, dtype=np.int8)
    canon_chunks: list[np.ndarray] = []
    for cid in range(self.n_cases):
        c_imgs = case_maps[:, cid]
        c_min = min(cid, int(np.min(c_imgs)))
        best_pair = (
            np.full(int(n_pairs_i64), n_pairs_i64, dtype=np.int64)
            if c_min < cid
            else id_pairs.copy()
        )
        best_sgn = np.ones(int(n_pairs_i64), dtype=np.int8)
        matching = np.flatnonzero(c_imgs == c_min)
        if c_min < cid and matching.size == 1:
            g0 = int(matching[0])
            best_pair = mapped_pairs[g0]
            best_sgn.fill(t_signs[g0])
        else:
            for g_raw in matching.tolist():
                mp = mapped_pairs[g_raw]
                better = mp < best_pair
                if np.any(better):
                    best_pair = np.where(better, mp, best_pair)
                    best_sgn = np.where(better, t_signs[g_raw], best_sgn)
        base = cid * int(n_pairs_i64)
        chunk = np.int64(c_min) * n_pairs_i64 + best_pair
        canon_ids[base : base + int(n_pairs_i64)] = chunk
        best_signs[base : base + int(n_pairs_i64)] = best_sgn
        if closed and c_min == cid:
            canon_chunks.append(np.unique(chunk))

    inv_ids = (
        (
            np.concatenate(canon_chunks)
            if canon_chunks
            else np.empty(0, dtype=np.int64)
        )
        if closed
        else np.unique(canon_ids)
    )
    res = {
        "entry_ids": inv_ids,
        "canonical_entry_ids": canon_ids,
        "canonical_scales": best_signs.astype(self.dtype),
        **self._entry_index_arrays(inv_ids),
    }
    _ORBIT_CANONICAL_CACHE[key] = res
    self._orbit_info_cache[key] = res
    return res


def _attach_directional_symmetry_metadata_impl(kernel, source_direction):
    seen, stack = set(), [kernel]
    while stack:
        knl = stack.pop()
        if knl is None or id(knl) in seen:
            continue
        seen.add(id(knl))
        if knl.__class__.__name__ == "DirectionalSourceDerivative":
            try:
                if source_direction is None:
                    if hasattr(knl, "_volumential_source_direction"):
                        delattr(knl, "_volumential_source_direction")
                else:
                    knl._volumential_source_direction = source_direction
            except Exception:
                pass
        for attr in ("inner_kernel", "kernel", "_kernel", "__wrapped__"):
            child = getattr(knl, attr, None)
            if child is not None:
                stack.append(child)
