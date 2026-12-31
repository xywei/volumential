# SPDX-License-Identifier: MIT
"""Orbit symmetry mixin and reconstruction methods for near-field tables."""

from __future__ import annotations

from itertools import permutations, product
from typing import Any

import numpy as np

import volumential.tables.orbits as gallery
from volumential.tables.orbits import (
    build_arithmetic_case_metadata,
    enumerate_orbit_representatives,
    enumerate_scalar_arithmetic_representatives,
    unfold_reduced_entries,
)
from volumential.tables.table import _helpers as _h


class _SymmetryMixin:
    """Mixin implementing hyperoctahedral orbit symmetry and reconstruction."""

    def _global_map_key(self: Any, tag: str, dkey):
        """Return cross-table map cache key if ``case_encode`` exposes bounds."""
        b, sh = (
            getattr(self.case_encode, "_base", None),
            getattr(self.case_encode, "_shift", None),
        )
        if b is None or sh is None:
            return None
        return (tag, self._orbit_cache_key(dkey), b, sh)

    def _get_scalar_arithmetic_entry_ids(self: Any):
        """Return ``(entry_ids, metadata)`` for scalar arithmetic orbits, or None."""
        id_only = _h._kernel_requires_identity_online_symmetry_maps
        if self.dim not in (2, 3) or id_only(self.integral_knl):
            return None

        def _build():
            if (meta := build_arithmetic_case_metadata(self)) is None:
                return None
            ids = np.ascontiguousarray(
                enumerate_scalar_arithmetic_representatives(self, meta), np.int64
            )
            return (ids, meta)

        return self._cached_orbit(
            _h._ARITHMETIC_INVARIANT_CACHE,
            ("scalar-arithmetic-ids", self._orbit_cache_key()),
            _build, cache_none=False,
        )

    def _get_scalar_arithmetic_invariant_entry_info(self: Any):
        """Return invariant entry info dict for scalar arithmetic orbits, or None."""
        def _build():
            if (scalar := self._get_scalar_arithmetic_entry_ids()) is None:
                return None
            eids, meta = scalar
            return {
                "kind": "scalar-arithmetic-orbit", "entry_ids": eids,
                **self._entry_index_arrays(eids),
                "arithmetic_metadata": {
                    k: v for k, v in meta.items() if k != "case_value_offsets_i64"
                },
            }

        return self._cached_orbit(
            _h._ARITHMETIC_INVARIANT_CACHE,
            ("scalar-arithmetic", self._orbit_cache_key()),
            _build, cache_none=False,
        )

    def _get_signed_arithmetic_entry_ids(self: Any):
        """Return canonical representative entry IDs for signed arithmetic orbits."""
        if (st := self._get_orbit_structure()) is None:
            return None
        grp = (
            int(self.dim), int(self.quad_order),
            _h._orbit_cache_key_vecs(self.interaction_case_vecs), st.engine,
            st.transform_signs.tobytes(), st.transform_perms.tobytes(),
            st.transform_characters.tobytes(),
        )
        return self._cached_orbit(
            _h._ARITHMETIC_INVARIANT_CACHE,
            ("signed-arithmetic-ids", grp),
            lambda: np.ascontiguousarray(
                enumerate_orbit_representatives(st), np.int64
            ),
        )

    def reconstruct_full_table_from_symmetry(self: Any, canonical_data=None):
        """Reconstruct full table data from orbit-canonical representatives."""
        st = self._get_orbit_structure()
        info = None if st is not None else self._get_orbit_canonical_info()
        eids = (
            np.asarray(info["entry_ids"], np.int64)
            if info is not None else np.sort(self._get_invariant_entry_ids())
        )
        if canonical_data is None:
            rep = self.get_entry_data_for_full_indices(eids)
        else:
            cdata = np.asarray(canonical_data, dtype=self.dtype)
            if cdata.shape[0] == self._full_entry_count():
                rep = cdata[eids]
            elif cdata.shape[0] == len(eids):
                rep = cdata
            else:
                raise ValueError(
                    f"canonical_data expected {self._full_entry_count()} "
                    f"or {len(eids)}, got {cdata.shape[0]}"
                )
        if info is None:
            assert st is not None
            return unfold_reduced_entries(st, eids, np.asarray(rep, self.dtype))
        c_ids = np.asarray(info["canonical_entry_ids"], np.int64)
        c_sc = np.asarray(info["canonical_scales"], dtype=self.dtype)
        pos = np.searchsorted(eids, c_ids)
        if np.any(pos >= len(eids)) or not np.array_equal(eids[pos], c_ids):
            raise RuntimeError("orbit canonical IDs missing from representatives")
        return c_sc * rep[pos]

    def get_symmetry_reduction_diagnostics(self: Any, reference_data=None):
        """Return symmetry-reduction counts and reconstruction errors."""
        info = self._get_orbit_canonical_info()
        eids = np.asarray(info["entry_ids"], np.int64)
        c_ids = np.asarray(info["canonical_entry_ids"], np.int64)
        c_sc = np.asarray(info["canonical_scales"], dtype=self.dtype)
        signs = np.real(c_sc).astype(np.float64)
        full_cnt, rep_cnt = len(c_ids), len(eids)
        _, osz = np.unique(c_ids, return_counts=True)
        sz_v, sz_c = np.unique(osz, return_counts=True)
        if reference_data is None and not self.table_data_is_symmetry_reduced:
            reference_data = self.data
        max_err = l2_err = None
        if reference_data is not None:
            ref = np.asarray(reference_data, dtype=self.dtype)
            if ref.shape[0] != full_cnt:
                raise ValueError(
                    f"reference_data expected {full_cnt}, got {ref.shape[0]}"
                )
            if np.all(np.isfinite(ref[c_ids])) and np.all(np.isfinite(ref)):
                errs = np.abs(self.reconstruct_full_table_from_symmetry(ref) - ref)
                max_err, l2_err = float(np.max(errs)), float(np.linalg.norm(errs))
        isz = np.dtype(self.dtype).itemsize
        return _h.SymmetryReductionDiagnostics(
            full_entry_count=full_cnt, representative_count=rep_cnt,
            compression_ratio=float(full_cnt / rep_cnt),
            orbit_size_histogram=tuple(
                (int(s), int(c))
                for s, c in zip(sz_v.tolist(), sz_c.tolist(), strict=True)
            ),
            sign_metadata_count=int(np.count_nonzero(~np.isclose(signs, 1.0))),
            negative_scale_count=int(np.count_nonzero(signs < 0)),
            unreduced_payload_bytes=int(full_cnt * isz),
            reconstructed_payload_bytes=int(rep_cnt * isz),
            metadata_payload_bytes=int(c_ids.nbytes + c_sc.nbytes),
            max_reconstruction_error=max_err, l2_reconstruction_error=l2_err,
        )

    def _get_orbit_reconstruction_maps_cached(self: Any, direction_key):
        """Build or fetch cached ``B_d`` mode/case maps for *direction_key*."""
        rdir = None if direction_key is None else np.asarray(direction_key, float)
        if rdir is not None and rdir.shape != (int(self.dim),):
            raise ValueError(
                f"symmetry_source_direction shape {rdir.shape}; "
                f"expected ({int(self.dim)},)"
            )
        self._attach_directional_symmetry_metadata(self.integral_knl, rdir)

        def _build():
            all_ax = self._get_all_mode_axes()
            ax_flip = (self.quad_order - 1) - all_ax
            q, d = self.quad_order, self.dim
            wts = np.array([q ** (d - 1 - i) for i in range(d)], np.int64)
            cvecs = np.asarray(self.interaction_case_vecs, dtype=np.int32)
            ok, sign_eval = _h._kernel_symmetry_meta(self.integral_knl)
            m_maps, c_maps, t_signs, t_sigs = [], [], [], []
            for st in product((-1, 1), repeat=d):
                sgn = np.asarray(st, dtype=np.int32)
                for pt in permutations(range(d)):
                    if not ok(st, pt):
                        continue
                    perm = np.asarray(pt, dtype=np.int32)
                    mp = np.where(
                        (sgn[perm] < 0)[None, :], ax_flip[:, perm], all_ax[:, perm]
                    )
                    m_maps.append((mp @ wts).astype(np.int32))
                    enc = gallery._encode_case_vecs(self, (cvecs * sgn)[:, perm])
                    c_maps.append(self.case_indices[enc].astype(np.int32))
                    if (ts := int(sign_eval(st, pt))) not in (-1, 1):
                        raise RuntimeError(f"symmetry sign must be +/-1, got {ts}")
                    t_signs.append(ts)
                    t_sigs.append((tuple(map(int, st)), tuple(map(int, pt))))
            if not m_maps:
                m_maps = [np.arange(self.n_q_points, dtype=np.int32)]
                c_maps = [np.arange(self.n_cases, dtype=np.int32)]
                t_signs, t_sigs = [1], [((1,) * d, tuple(range(d)))]
            return {
                "transform_qpoint_map": np.ascontiguousarray(
                    np.vstack(m_maps), np.int32
                ),
                "transform_case_map": np.ascontiguousarray(
                    np.vstack(c_maps), np.int32
                ),
                "transform_signs": np.asarray(t_signs, dtype=np.int8),
                "transform_signatures": tuple(t_sigs),
            }

        return self._cached_orbit(
            _h._ORBIT_RECONSTRUCTION_MAPS_CACHE, ("recon-maps-local", direction_key),
            _build, global_key=self._global_map_key("recon-maps", direction_key),
        )

    def _get_online_symmetry_maps_cached(self: Any, direction_key):
        """Build or fetch online per-source-mode symmetry maps."""
        rmaps = self._get_orbit_reconstruction_maps_cached(direction_key)

        def _build():
            qmap, cmap = rmaps["transform_qpoint_map"], rmaps["transform_case_map"]
            ts, sigs = rmaps["transform_signs"], rmaps["transform_signatures"]
            if len(ts) == 0:
                raise RuntimeError("failed to select online symmetry transform")
            tie = [
                (int(ts[i] <= 0), sigs[i][1], tuple(int(v <= 0) for v in sigs[i][0]))
                for i in range(len(ts))
            ]
            best = np.array(
                [
                    min(range(len(ts)), key=lambda i: (int(qmap[i, sm]), tie[i]))
                    for sm in range(self.n_q_points)
                ],
                dtype=np.intp,
            )
            return {
                "mode_qpoint_map": np.ascontiguousarray(qmap[best], np.int32),
                "mode_case_map": np.ascontiguousarray(cmap[best], np.int32),
                "mode_case_scale": np.broadcast_to(
                    ts[best, None], (self.n_q_points, self.n_cases)
                ).astype(np.int8, copy=True),
            }

        return self._cached_orbit(
            _h._ONLINE_SYMMETRY_MAPS_CACHE, ("online-maps-local", direction_key),
            _build, global_key=self._global_map_key("online-maps", direction_key),
        )

    def _get_orbit_canonical_info(self: Any):
        """Canonicalize ``(source_mode, target_mode, case)`` under group action."""
        def _build():
            n_ent, np_i = self.n_cases * self.n_pairs, int(self.n_pairs)
            nq64, np64 = np.int64(self.n_q_points), np.int64(self.n_pairs)
            rmaps = self._get_orbit_reconstruction_maps()
            m_maps, c_maps = (
                rmaps["transform_qpoint_map"],
                np.asarray(rmaps["transform_case_map"], np.int64),
            )
            t_signs = [np.int8(s) for s in rmaps["transform_signs"]]
            mpairs = [
                (m64[:, None] * nq64 + m64[None, :]).ravel()
                for m64 in (m.astype(np.int64) for m in m_maps)
            ]
            id_p = np.arange(np64, dtype=np.int64)
            closed = gallery._transform_maps_are_closed(
                m_maps, c_maps, signatures=rmaps["transform_signatures"]
            )
            cids, bsgns = np.empty(n_ent, np.int64), np.empty(n_ent, np.int8)
            chunks: list[np.ndarray] = []
            for cid in range(self.n_cases):
                c_imgs = c_maps[:, cid]
                c_min = min(cid, int(np.min(c_imgs)))
                best_p = (
                    np.full(np_i, np64, np.int64) if c_min < cid else id_p.copy()
                )
                best_s = np.ones(np_i, dtype=np.int8)
                matching = np.flatnonzero(c_imgs == c_min)
                if c_min < cid and matching.size == 1:
                    g0 = int(matching[0])
                    best_p, best_s = mpairs[g0], np.full(np_i, t_signs[g0], np.int8)
                else:
                    for g in matching.tolist():
                        mp = mpairs[g]
                        if np.any(better := mp < best_p):
                            best_p = np.where(better, mp, best_p)
                            best_s = np.where(better, t_signs[g], best_s)
                base, chunk = cid * np_i, np.int64(c_min) * np64 + best_p
                cids[base : base + np_i], bsgns[base : base + np_i] = chunk, best_s
                if closed and c_min == cid:
                    chunks.append(np.unique(chunk))
            inv = (
                (np.concatenate(chunks) if chunks else np.empty(0, np.int64))
                if closed else np.unique(cids)
            )
            return {
                "entry_ids": inv, "canonical_entry_ids": cids,
                "canonical_scales": bsgns.astype(self.dtype),
                **self._entry_index_arrays(inv),
            }

        return self._cached_orbit(
            _h._ORBIT_CANONICAL_CACHE, self._orbit_cache_key(), _build
        )

    @staticmethod
    def _attach_directional_symmetry_metadata(kernel, source_direction):
        """Attach or clear ``_volumential_source_direction`` on wrapped kernels."""
        seen: list[object] = []
        stack = [kernel]
        while stack:
            if (knl := stack.pop()) is None or any(knl is prev for prev in seen):
                continue
            seen.append(knl)
            if knl.__class__.__name__ == "DirectionalSourceDerivative":
                try:
                    if source_direction is None:
                        if hasattr(knl, "_volumential_source_direction"):
                            delattr(knl, "_volumential_source_direction")
                    else:
                        knl._volumential_source_direction = source_direction
                except (AttributeError, TypeError):
                    pass
            for attr in ("inner_kernel", "kernel", "_kernel", "__wrapped__"):
                if (child := getattr(knl, attr, None)) is not None:
                    stack.append(child)
