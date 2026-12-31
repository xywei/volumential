# SPDX-License-Identifier: MIT
"""``NearFieldInteractionTable`` class for near-field quadrature tables."""

from __future__ import annotations

from typing import Any

import numpy as np

from pytools import memoize_method

import volumential.tables.orbits as gallery
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.tables.orbits import (
    OrbitStructure,
    build_orbit_structure,
    canonicalize_entries,
)
from volumential.tables.table import _helpers as _h
from volumential.tables.table._duffy_build import _DuffyBuildMixin
from volumential.tables.table._symmetry import _SymmetryMixin


_SENTINEL = object()


class NearFieldInteractionTable(_SymmetryMixin, _DuffyBuildMixin):
    """Near-field singular quadrature table with hyperoctahedral orbit symmetry."""

    source_box_level: Any
    window_theta: Any
    channel_index: Any
    _table_cache_request_kernel_type: Any
    _table_kernel_parameters: Any

    def __init__(
        self, quad_order, method="gauss-legendre", dim=2, kernel_func=None,
        kernel_type=None, sumpy_kernel=None, build_method=_h._TABLE_BUILD_METHOD,
        source_box_extent: float = 1, dtype: Any = np.float64,
        derive_kernel_func=True, progress_bar=True, **kwargs,
    ):
        """Initialize table geometry, basis nodes, and List 1 interaction gallery."""
        if dim not in (1, 2, 3):
            raise NotImplementedError
        assert source_box_extent > 0
        self.quad_order, self.dim = quad_order, dim
        self.dtype, self.source_box_extent = np.dtype(dtype).type, source_box_extent
        self.center = np.full(dim, 0.5 * source_box_extent)
        bm = _h._TABLE_BUILD_METHOD if build_method is None else build_method
        if bm != _h._TABLE_BUILD_METHOD:
            raise NotImplementedError(f"Unsupported build_method={bm!r}.")
        self.build_method, self._orbit_info_cache = _h._TABLE_BUILD_METHOD, {}
        sd = kwargs.pop("symmetry_source_direction", None)
        self.symmetry_source_direction = (
            None if sd is None else np.asarray(sd, float)
        )
        if kernel_func is None and sumpy_kernel is not None and derive_kernel_func:
            if not _h._is_sumpy_kernel_like(sumpy_kernel):
                raise TypeError("Unsupported sumpy_kernel object.")
            kernel_func = _h._knl_to_lambda()(sumpy_kernel, fallback_dim=dim)
        self.kernel_func, self.kernel_type, self.integral_knl = (
            kernel_func, kernel_type, sumpy_kernel,
        )
        self.n_q_points = quad_order**dim
        self.n_pairs = self.n_q_points**2
        self.mode_normalizers = np.zeros(self.n_q_points, dtype=self.dtype)
        self.kernel_exterior_normalizers = np.zeros(
            self.n_q_points, dtype=self.dtype
        )
        pre_gal = kwargs.pop("_precomputed_gallery", None)
        self.interaction_case_vecs, self.case_encode, self.case_indices = (
            pre_gal if pre_gal is not None else gallery.generate_list1_gallery(dim)
        )
        self.n_cases = len(self.interaction_case_vecs)
        if (pre_q := kwargs.pop("precomputed_q_points", None)) is not None:
            pts = np.asarray(pre_q)
            if np.iscomplexobj(pts):
                if np.any(pts.imag):
                    raise ValueError("quadrature points must be real")
                pts = pts.real
            q_pts = np.asarray(pts, dtype=self._get_geom_dtype())
            if q_pts.shape != (self.n_q_points, dim):
                raise ValueError(
                    f"precomputed_q_points shape {q_pts.shape} != "
                    f"{(self.n_q_points, dim)}"
                )
            self.q_points = q_pts
        elif method == "gauss-legendre":
            p1 = 0.5 * source_box_extent * (
                np.polynomial.legendre.leggauss(quad_order)[0] + 1.0
            )
            grids = np.meshgrid(*([p1] * dim), indexing="ij")
            self.q_points = np.stack([g.ravel() for g in grids], axis=-1).astype(
                self._get_geom_dtype(), copy=False
            )
        else:
            raise NotImplementedError
        if progress_bar:
            from pytools import ProgressBar

            n_ev = _h._DUFFY_PROGRESS_STAGES + (self.n_q_points if dim == 2 else 0)
            self.pb = ProgressBar("Building table:", n_ev)
        else:
            self.pb = None
        self.reduced_entry_ids = self._data = self._auto_build_queue = None
        self.is_built = self.table_data_is_symmetry_reduced = False
        self.last_duffy_order_selection = self.last_duffy_build_timings = None
        self.last_duffy_row_sum_error = self.duffy_build_config = None
        self.build_routing = self.build_fallback_reason = None
        self.builder_revision = None

    @property
    def data(self):
        """Table entries, lazily allocated full of NaN on first access."""
        if self._data is None:
            self._data = np.full(self._full_entry_count(), np.nan, dtype=self.dtype)
        return self._data

    @data.setter
    def data(self, value):
        """Replace table entries with a dense array, disabling reduced storage."""
        self._data = np.asarray(value, dtype=self.dtype)
        self.reduced_entry_ids = None
        self.table_data_is_symmetry_reduced = False

    def _raw_data(self):
        """Return ``_data`` or raise if unbuilt."""
        if self._data is None:
            raise RuntimeError("table data has not been built")
        return self._data

    def _get_geom_dtype(self):
        """Return real geometry dtype matching this table's precision."""
        dt = np.dtype(self.dtype)
        return np.float64 if np.issubdtype(dt, np.complexfloating) else dt.type

    def _get_batched_accumulation_dtype(self):
        """Return accumulation dtype for batched Duffy quadrature."""
        dt = np.dtype(self.dtype)
        if np.issubdtype(dt, np.complexfloating):
            return dt.type
        return (
            np.complex128
            if getattr(self.integral_knl, "is_complex_valued", False)
            else dt.type
        )

    def _canonicalize_single(self, full_id: int) -> tuple[int, object]:
        """Return ``(canonical_entry_id, scale)`` for one reduced table entry."""
        if (st := self._get_orbit_structure()) is not None:
            rep, sgn = canonicalize_entries(st, np.array([int(full_id)], np.int64))
            return int(rep[0]), self.dtype(sgn[0])
        info = self._get_orbit_canonical_info()
        return (
            int(info["canonical_entry_ids"][full_id]),
            self.dtype(info["canonical_scales"][full_id]),
        )

    def get_entry_index(self, source_mode_index, target_point_index, case_id):
        """Return full (or orbit-representative if reduced) table entry ID."""
        assert 0 <= source_mode_index < self.n_q_points
        assert 0 <= target_point_index < self.n_q_points
        fid = int(
            case_id * self.n_pairs
            + source_mode_index * self.n_q_points
            + target_point_index
        )
        return (
            self._canonicalize_single(fid)[0]
            if self.table_data_is_symmetry_reduced else fid
        )

    def decode_index(self, entry_id):
        """Inverse of :meth:`get_entry_index` for unreduced full-table IDs."""
        cid, pid = divmod(entry_id, self.n_pairs)
        sm, tp = divmod(pid, self.n_q_points)
        return {"case_index": cid, "source_mode_index": sm, "target_point_index": tp}

    def unwrap_mode_index(self, mode_index):
        """Split a flat row-major basis-mode index into one index per axis."""
        return self._get_all_mode_axes()[int(mode_index)].tolist()

    def _build_mode_callable(self, mode_index, *, template):
        """Build a Lagrange basis-mode callable on template or source box."""
        assert 0 <= mode_index < self.n_q_points
        idx = self.unwrap_mode_index(mode_index)
        dim, dt, ext = self.dim, self.dtype, self.source_box_extent
        xi = (
            None
            if self.quad_order == 1
            else np.array([p[dim - 1] for p in self.q_points[: self.quad_order]])
            / (ext if template else 1.0)
        )
        bw = None if xi is None else barycentric_lagrange_weights(xi)

        def _mode(*coords):
            assert len(coords) == dim
            arrs = [np.asarray(c) for c in coords]
            is_s = all(a.ndim == 0 for a in arrs)
            if xi is None:
                fv = np.ones(np.broadcast_arrays(*arrs)[0].shape, dtype=dt)
            else:
                fv = np.ones(arrs[0].shape, dtype=dt)
                for d, a in enumerate(arrs):
                    c = (
                        a if template
                        else np.where((a < 0) | (a > ext), 0.5 * (a + ext), a)
                    )
                    fv = np.multiply(
                        fv, evaluate_lagrange_basis_1d(xi, idx[d], c, weights=bw)
                    )
            return fv.item() if is_s and fv.size == 1 else fv

        return _mode

    def get_template_mode(self, mode_index):
        """Return the *mode_index*-th template-box basis mode as a callable."""
        return self._build_mode_callable(mode_index, template=True)

    def get_mode(self, mode_index):
        """Return the *mode_index*-th basis mode defined on the source box."""
        return self._build_mode_callable(mode_index, template=False)

    def find_target_point(self, target_point_index, case_index):
        """Return target point coordinates in the source-box frame."""
        assert 0 <= target_point_index < self.n_q_points
        pts = self._get_case_target_points()
        return pts[:, int(case_index), int(target_point_index)].copy()

    def _full_entry_count(self):
        """Return total number of entries in an unreduced table."""
        return int(self.n_cases * self.n_pairs)

    def _uses_dense_entry_indexing(self):
        """Return whether ``_data`` is indexed by full table entry IDs."""
        return self._data is not None and len(self._data) == self._full_entry_count()

    def _eval_full_ids(self, full_ids) -> np.ndarray:
        """Evaluate stored or symmetry-reconstructed values at *full_ids*."""
        fids = np.asarray(full_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            return np.asarray(self.data[fids], dtype=self.dtype)
        if (st := self._get_orbit_structure()) is not None:
            reps, sgns = canonicalize_entries(st, fids)
            return sgns.astype(self.dtype, copy=False) * (
                self.get_entry_data_for_full_indices(reps)
            )
        info = self._get_orbit_canonical_info()
        m_ids = np.asarray(info["canonical_entry_ids"][fids], np.int64)
        m_sc = np.asarray(info["canonical_scales"][fids], dtype=self.dtype)
        return m_sc * np.asarray(
            self.get_entry_data_for_full_indices(m_ids), dtype=self.dtype
        )

    def get_entry_data(self, entry_id):
        """Return the requested entry value from full or orbit-reduced storage."""
        if not self.table_data_is_symmetry_reduced:
            return self._raw_data()[entry_id]
        cid, scale = self._canonicalize_single(int(entry_id))
        return scale * self.get_entry_data_for_full_indices([cid])[0]

    def get_reduced_entry_ids(self):
        """Return full entry IDs stored by the current reduced representation."""
        if not self.table_data_is_symmetry_reduced:
            return (
                np.empty(0, np.int64) if self._data is None
                else np.arange(len(self._data), dtype=np.int64)
            )
        if self.reduced_entry_ids is not None:
            return np.asarray(self.reduced_entry_ids, dtype=np.int64)
        if self._uses_dense_entry_indexing():
            assert self._data is not None
            return np.flatnonzero(np.isfinite(self._data)).astype(np.int64)
        raise RuntimeError("compact reduced table is missing reduced_entry_ids")

    def get_reduced_table_data(self):
        """Return ``(full_entry_ids, values)`` for stored table entries."""
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                return np.empty(0, np.int64), np.empty(0, self.dtype)
            d = np.asarray(self._data)
            return np.arange(len(d), dtype=np.int64), d
        ids, d = self.get_reduced_entry_ids(), np.asarray(self._data)
        return ids, (d[ids] if self._uses_dense_entry_indexing() else d)

    def set_reduced_table_data(self, entry_ids, values):
        """Store reduced table values compactly by sorted unique full entry ID."""
        ids, vals = np.asarray(entry_ids, np.int64), np.asarray(values, self.dtype)
        if ids.ndim != 1 or vals.ndim != 1 or ids.shape != vals.shape:
            raise ValueError("entry_ids and values must be 1D with equal shapes")
        if ids.size and not np.all(ids[:-1] <= ids[1:]):
            o = np.argsort(ids, kind="stable")
            ids, vals = ids[o], vals[o]
        if ids.size:
            if ids[0] < 0 or ids[-1] >= self._full_entry_count():
                raise ValueError("entry_ids must be valid full table entry IDs")
            if np.any(ids[:-1] == ids[1:]):
                raise ValueError("entry_ids must be unique")
        self.reduced_entry_ids = np.ascontiguousarray(ids, np.int64)
        self._data = np.ascontiguousarray(vals, self.dtype)
        self.table_data_is_symmetry_reduced = True

    def get_entry_data_for_full_indices(self, entry_ids):
        """Return stored values addressed by full table entry IDs."""
        ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            return np.asarray(self._raw_data())[ids]
        if self._uses_dense_entry_indexing():
            vals = np.asarray(self._data)[ids]
            if not np.all(np.isfinite(vals)):
                raise RuntimeError("missing canonical entry data in reduced table")
            return vals
        stored = self.get_reduced_entry_ids()
        pos = np.searchsorted(stored, ids)
        if np.any(pos >= len(stored)) or not np.array_equal(stored[pos], ids):
            raise RuntimeError("missing canonical entry data in compact table")
        return np.asarray(self._data)[pos]

    def has_entry_data_for_full_indices(self, entry_ids):
        """Return whether all full entry IDs have stored finite values."""
        ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            return self._data is not None and bool(
                np.all(np.isfinite(np.asarray(self._data)[ids]))
            )
        try:
            vals = self.get_entry_data_for_full_indices(ids)
            return bool(np.all(np.isfinite(vals)))
        except RuntimeError:
            return False

    def _get_barycentric_data(self):
        """Return 1D quadrature nodes and barycentric Lagrange weights."""
        dt = self._get_geom_dtype()
        xi = np.asarray(
            [p[self.dim - 1] for p in self.q_points[: self.quad_order]], dt
        )
        return xi, barycentric_lagrange_weights(xi).astype(dt)

    def _orbit_cache_key(self, direction_key=None):
        """Return a hashable cache key describing table geometry and symmetry."""
        sd = self.symmetry_source_direction
        dkey = (
            direction_key if direction_key is not None
            else (None if sd is None else tuple(np.asarray(sd, float).tolist()))
        )
        return (
            int(self.dim), int(self.quad_order),
            _h._orbit_cache_key_vecs(self.interaction_case_vecs),
            _h._kernel_repr_cached(self.integral_knl), dkey,
        )

    def _cached_orbit(
        self, store, key, factory, *, global_key=_SENTINEL, cache_none: bool = True
    ):
        """Look up *key* in instance and shared caches, populating via *factory*."""
        if key in self._orbit_info_cache:
            return self._orbit_info_cache[key]
        gkey = key if global_key is _SENTINEL else global_key
        if gkey is not None and gkey in store:
            store.move_to_end(gkey)
            self._orbit_info_cache[key] = store[gkey]
            return store[gkey]
        val = factory()
        if val is not None or cache_none:
            if gkey is not None:
                store[gkey] = val
            self._orbit_info_cache[key] = val
        return val

    def _entry_index_arrays(self, entry_ids):
        """Decode flat entry IDs into case, target, source-mode, and axis arrays."""
        n_q, n_p = np.int64(self.n_q_points), np.int64(self.n_pairs)
        sm = ((entry_ids % n_p) // n_q).astype(np.int32)
        return {
            "case_indices": (entry_ids // n_p).astype(np.int32),
            "target_point_indices": (entry_ids % n_q).astype(np.int32),
            "source_mode_indices": sm,
            "mode_axes": np.ascontiguousarray(
                self._get_all_mode_axes()[sm], np.int32
            ),
        }

    def reconstruct_full_table_from_symmetry(self, canonical_data=None):
        """Reconstruct full table data from orbit-canonical representatives."""
        return super().reconstruct_full_table_from_symmetry(canonical_data)

    def _get_orbit_structure(self) -> OrbitStructure | None:
        """Return cached :class:`OrbitStructure` for this table, if supported."""
        return self._cached_orbit(
            _h._ORBIT_STRUCTURE_CACHE, ("orbit-structure", self._orbit_cache_key()),
            lambda: build_orbit_structure(self),
        )

    def _get_invariant_entry_ids(self):
        """Return canonical representative full entry IDs for this table."""
        if (scalar := self._get_scalar_arithmetic_entry_ids()) is not None:
            return scalar[0]
        if (signed := self._get_signed_arithmetic_entry_ids()) is not None:
            return signed
        return np.asarray(self._get_orbit_canonical_info()["entry_ids"], np.int64)

    def _get_invariant_entry_info(self):
        """Return representative entry IDs and decoded index arrays."""
        if (fast := self._get_scalar_arithmetic_invariant_entry_info()) is not None:
            return fast
        if (signed := self._get_signed_arithmetic_entry_ids()) is None:
            return self._get_orbit_canonical_info()
        return self._cached_orbit(
            _h._ARITHMETIC_INVARIANT_CACHE,
            ("signed-arithmetic", self._orbit_cache_key()),
            lambda: {
                "kind": "signed-arithmetic-orbit", "entry_ids": signed,
                **self._entry_index_arrays(signed),
            },
        )

    @memoize_method
    def _get_case_target_points(self):
        """Return ``(dim, n_cases, n_q_points)`` target points in source frame."""
        dt = self._get_geom_dtype()
        q_off = (np.asarray(self.q_points, dt) - np.asarray(self.center, dt)).T
        cvecs = np.asarray(self.interaction_case_vecs, dtype=dt)
        sizes = np.where(
            np.max(np.abs(cvecs), axis=1) == 0, dt(1),
            np.max(np.abs(cvecs) - 2.0, axis=1) / 2.0,
        ).astype(dt)
        cntrs = 0.5 * self.source_box_extent + cvecs * (self.source_box_extent / 4.0)
        return (
            cntrs.T[:, :, None] + sizes[None, :, None] * q_off[:, None, :]
        ).astype(dt)

    def _get_all_mode_axes(self):
        """Return ``(n_q_points, dim)`` tensor-product axis indices for all modes."""
        return gallery._decode_mode_axes_cached(
            self.n_q_points, self.quad_order, self.dim
        )

    def _symmetry_source_direction_key(self, symmetry_source_direction=None):
        """Validate and normalize *symmetry_source_direction* as a float tuple."""
        d = (
            self.symmetry_source_direction if symmetry_source_direction is None
            else symmetry_source_direction
        )
        if d is None:
            return None
        arr = np.asarray(d, dtype=np.float64).ravel()
        if arr.size != int(self.dim):
            raise ValueError(
                f"symmetry_source_direction shape {arr.shape} != ({int(self.dim)},)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("symmetry_source_direction must be finite")
        return tuple(float(v) for v in arr.tolist())

    def _get_online_symmetry_maps(self, symmetry_source_direction=None):
        """Return per-source-mode online symmetry maps."""
        return self._get_online_symmetry_maps_cached(
            self._symmetry_source_direction_key(symmetry_source_direction)
        )

    def _get_orbit_reconstruction_maps(self, symmetry_source_direction=None):
        """Return ``B_d`` mode and case orbit reconstruction maps."""
        return self._get_orbit_reconstruction_maps_cached(
            self._symmetry_source_direction_key(symmetry_source_direction)
        )
