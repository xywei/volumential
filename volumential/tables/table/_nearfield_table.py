# SPDX-License-Identifier: MIT
"""``NearFieldInteractionTable`` class for near-field quadrature tables."""

from __future__ import annotations

from dataclasses import replace as dataclass_replace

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
from volumential.tables.table._duffy_build import (
    _batched_duffy_values_for_local_indices_impl,
    _build_table_via_duffy_radial_scalar_impl,
    _check_duffy_row_sum_consistency_impl,
    _extract_integral_kernel_runtime_kwargs_impl,
    _get_duffy_radial_node_data_impl,
    build_kernel_exterior_normalizer_table_impl,
    build_normalizer_table_impl,
    build_table_via_duffy_radial_batched_impl,
    build_table_via_duffy_radial_impl,
    compute_table_entry_duffy_radial_impl,
)
from volumential.tables.table._duffy_kernels import duffy_quad_accum_schedule
from volumential.tables.table._helpers import (
    _ARITHMETIC_INVARIANT_CACHE,
    _DUFFY_PROGRESS_STAGES,
    _ORBIT_STRUCTURE_CACHE,
    _TABLE_BUILD_METHOD,
    DUFFY_BUILD_ROUTINGS,
    DUFFY_BUILDER_REVISION,
    _is_sumpy_kernel_like,
    _kernel_repr_cached,
    _orbit_cache_key_vecs,
    _real_points,
    _resolve_table_attr,
    logger,
    sumpy_kernel_to_lambda,
)
from volumential.tables.table._symmetry import (
    _attach_directional_symmetry_metadata_impl,
    _get_online_symmetry_maps_cached_impl,
    _get_orbit_canonical_info_impl,
    _get_orbit_reconstruction_maps_cached_impl,
    _get_scalar_arithmetic_entry_ids_impl,
    _get_scalar_arithmetic_invariant_entry_info_impl,
    _get_signed_arithmetic_entry_ids_impl,
    get_symmetry_reduction_diagnostics_impl,
    reconstruct_full_table_from_symmetry_impl,
)


class NearFieldInteractionTable:
    """Class for a near-field interaction table.

    Stores precomputed singular integrals on template boxes ``[0, extent]^dim``
    and supports hyperoctahedral orbit symmetry reduction and rescaling.
    """

    def __init__(
        self,
        quad_order,
        method="gauss-legendre",
        dim=2,
        kernel_func=None,
        kernel_type=None,
        sumpy_kernel=None,
        build_method=_TABLE_BUILD_METHOD,
        source_box_extent=1,
        dtype=np.float64,
        derive_kernel_func=True,
        progress_bar=True,
        **kwargs,
    ):
        self.quad_order = quad_order
        self.dim = dim
        self.dtype = np.dtype(dtype).type
        assert source_box_extent > 0
        self.source_box_extent = source_box_extent
        self.center = np.full(self.dim, 0.5 * self.source_box_extent)

        if build_method is None:
            build_method = _TABLE_BUILD_METHOD
        if build_method != _TABLE_BUILD_METHOD:
            raise NotImplementedError(
                f"Unsupported build_method={build_method!r}; "
                f"use {_TABLE_BUILD_METHOD}."
            )
        self.build_method = _TABLE_BUILD_METHOD
        self._auto_build_queue = None
        self._orbit_info_cache = {}

        sym_dir = kwargs.pop("symmetry_source_direction", None)
        self.symmetry_source_direction = (
            None if sym_dir is None else np.asarray(sym_dir, dtype=np.float64)
        )

        if kernel_func is None and sumpy_kernel is not None and derive_kernel_func:
            if not _is_sumpy_kernel_like(sumpy_kernel):
                raise TypeError(
                    "Unsupported sumpy_kernel object. Provide a sumpy-like kernel "
                    "with get_expression/get_global_scaling_const, pass kernel_func "
                    "explicitly, or set derive_kernel_func=False."
                )
            kernel_func = _resolve_table_attr(
                "sumpy_kernel_to_lambda", sumpy_kernel_to_lambda
            )(sumpy_kernel, fallback_dim=dim)

        if dim not in (1, 2, 3):
            raise NotImplementedError
        self.kernel_func = kernel_func
        self.kernel_type = kernel_type
        self.integral_knl = sumpy_kernel

        self.n_q_points = self.quad_order**dim
        self.mode_normalizers = np.zeros(self.n_q_points, dtype=self.dtype)
        self.kernel_exterior_normalizers = np.zeros(
            self.n_q_points, dtype=self.dtype
        )
        self.n_pairs = self.n_q_points**2

        precomputed_gallery = kwargs.pop("_precomputed_gallery", None)
        if precomputed_gallery is not None:
            self.interaction_case_vecs, self.case_encode, self.case_indices = (
                precomputed_gallery
            )
        else:
            self.interaction_case_vecs, self.case_encode, self.case_indices = (
                gallery.generate_list1_gallery(self.dim)
            )
        self.n_cases = len(self.interaction_case_vecs)

        precomputed_q_points = kwargs.pop("precomputed_q_points", None)
        if precomputed_q_points is not None:
            q_points = _real_points(precomputed_q_points, self._get_geom_dtype())
            expected_shape = (self.n_q_points, self.dim)
            if q_points.shape != expected_shape:
                raise ValueError(
                    f"precomputed_q_points has shape {q_points.shape}, "
                    f"expected {expected_shape}"
                )
            self.q_points = q_points
        elif method == "gauss-legendre":
            nodes_1d, _ = np.polynomial.legendre.leggauss(self.quad_order)
            pts_1d = 0.5 * self.source_box_extent * (nodes_1d + 1.0)
            grids = np.meshgrid(*([pts_1d] * self.dim), indexing="ij")
            self.q_points = np.stack([g.ravel() for g in grids], axis=-1).astype(
                self._get_geom_dtype(), copy=False
            )
        else:
            raise NotImplementedError

        self.reduced_entry_ids = None
        self._data = None
        if progress_bar:
            from pytools import ProgressBar

            total_evals = (
                self.n_q_points + _DUFFY_PROGRESS_STAGES
                if self.dim == 2
                else _DUFFY_PROGRESS_STAGES
            )
            self.pb = ProgressBar("Building table:", total_evals)
        else:
            self.pb = None

        self.is_built = False
        self.last_duffy_order_selection = None
        self.last_duffy_build_timings = None
        self.last_duffy_row_sum_error = None
        self.duffy_build_config = None
        self.table_data_is_symmetry_reduced = False
        self.build_routing = None
        self.build_fallback_reason = None
        self.builder_revision = None

    @property
    def data(self):
        """The table entries, allocated full of NaN on first access."""
        if self._data is None:
            self._data = np.full(self._full_entry_count(), np.nan, dtype=self.dtype)
        return self._data

    @data.setter
    def data(self, value):
        """Replace table entries with a dense array, disabling reduced storage."""
        self._data = np.asarray(value, dtype=self.dtype)
        self.reduced_entry_ids = None
        self.table_data_is_symmetry_reduced = False

    def _get_geom_dtype(self):
        dt = np.dtype(self.dtype)
        return np.float64 if np.issubdtype(dt, np.complexfloating) else dt.type

    def _get_batched_accumulation_dtype(self):
        dt = np.dtype(self.dtype)
        if np.issubdtype(dt, np.complexfloating):
            return dt.type
        if self.integral_knl is not None and bool(
            getattr(self.integral_knl, "is_complex_valued", False)
        ):
            return np.complex128
        return dt.type

    def get_entry_index(self, source_mode_index, target_point_index, case_id):
        """Full table entry id of one (source mode, target, case) interaction.

        On a symmetry-reduced table this resolves to the entry's orbit
        representative id.
        """
        assert 0 <= source_mode_index < self.n_q_points
        assert 0 <= target_point_index < self.n_q_points
        full_id = int(
            case_id * self.n_pairs
            + source_mode_index * self.n_q_points
            + target_point_index
        )
        if not self.table_data_is_symmetry_reduced:
            return full_id
        structure = self._get_orbit_structure()
        if structure is not None:
            rep, _ = canonicalize_entries(
                structure, np.array([full_id], dtype=np.int64)
            )
            return int(rep[0])
        return int(self._get_orbit_canonical_info()["canonical_entry_ids"][full_id])

    def decode_index(self, entry_id):
        """Inverse of :meth:`get_entry_index` for unreduced full-table ids."""
        case_id, pair_id = divmod(entry_id, self.n_pairs)
        source_mode_index, target_point_index = divmod(pair_id, self.n_q_points)
        return {
            "case_index": case_id,
            "source_mode_index": source_mode_index,
            "target_point_index": target_point_index,
        }

    def unwrap_mode_index(self, mode_index):
        """Split a flat row-major basis-mode index into one index per axis."""
        return self._get_all_mode_axes()[int(mode_index)].tolist()

    def _build_mode_callable(self, mode_index, *, template):
        assert 0 <= mode_index < self.n_q_points
        idx, dim, dtype = self.unwrap_mode_index(mode_index), self.dim, self.dtype
        if self.quad_order == 1:

            def _const_mode(*coords):
                assert len(coords) == dim
                bc = np.broadcast_arrays(*(np.asarray(c) for c in coords))
                fv = np.ones(bc[0].shape, dtype=dtype)
                return (
                    fv.item()
                    if all(c.ndim == 0 for c in bc) and fv.size == 1
                    else fv
                )

            return _const_mode

        xi = np.array([p[dim - 1] for p in self.q_points[: self.quad_order]])
        if template:
            xi = xi / self.source_box_extent
        bary_w = barycentric_lagrange_weights(xi)
        extent = self.source_box_extent

        def _remap(c):
            arr = np.asarray(c)
            return (
                arr
                if template
                else np.where((arr < 0) | (arr > extent), 0.5 * (arr + extent), arr)
            )

        def _mode(*coords):
            assert len(coords) == dim
            is_scalar = all(np.asarray(c).ndim == 0 for c in coords)
            fv = np.ones(_remap(coords[0]).shape, dtype=dtype)
            for d, coord in enumerate(coords):
                fv = np.multiply(
                    fv,
                    evaluate_lagrange_basis_1d(
                        xi, idx[d], _remap(coord), weights=bary_w
                    ),
                )
            return fv.item() if is_scalar and fv.size == 1 else fv

        return _mode

    def get_template_mode(self, mode_index):
        """Return the *mode_index*-th template-box basis mode as a callable."""
        return self._build_mode_callable(mode_index, template=True)

    def get_mode(self, mode_index):
        """Return the *mode_index*-th basis mode defined on the source box."""
        return self._build_mode_callable(mode_index, template=False)

    def find_target_point(self, target_point_index, case_index):
        """Return the target point coordinates in the source-box frame."""
        assert 0 <= target_point_index < self.n_q_points
        return self._get_case_target_points()[
            :, int(case_index), int(target_point_index)
        ].copy()

    def _full_entry_count(self):
        return int(self.n_cases * self.n_pairs)

    def _uses_dense_entry_indexing(self):
        return self._data is not None and len(self._data) == self._full_entry_count()

    def get_entry_data(self, entry_id):
        """Return the requested entry value from full or orbit-reduced storage."""
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                raise RuntimeError("table data has not been built")
            return self._data[entry_id]
        structure = self._get_orbit_structure()
        if structure is not None:
            rep, sign = canonicalize_entries(
                structure, np.array([int(entry_id)], dtype=np.int64)
            )
            return (
                self.dtype(sign[0])
                * self.get_entry_data_for_full_indices([int(rep[0])])[0]
            )
        info = self._get_orbit_canonical_info()
        cid = int(info["canonical_entry_ids"][entry_id])
        return (
            self.dtype(info["canonical_scales"][entry_id])
            * self.get_entry_data_for_full_indices([cid])[0]
        )

    def get_reduced_entry_ids(self):
        """Return full entry IDs stored by the current reduced representation."""
        if not self.table_data_is_symmetry_reduced:
            return (
                np.empty(0, dtype=np.int64)
                if self._data is None
                else np.arange(len(self._data), dtype=np.int64)
            )
        if self.reduced_entry_ids is not None:
            return np.asarray(self.reduced_entry_ids, dtype=np.int64)
        if self._uses_dense_entry_indexing():
            return np.flatnonzero(np.isfinite(self._data)).astype(np.int64)
        raise RuntimeError("compact reduced table is missing reduced_entry_ids")

    def get_reduced_table_data(self):
        """Return ``(full_entry_ids, values)`` for stored table entries."""
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=self.dtype)
            data = np.asarray(self._data)
            return np.arange(len(data), dtype=np.int64), data
        entry_ids = self.get_reduced_entry_ids()
        data = np.asarray(self._data)
        return (
            entry_ids,
            data[entry_ids] if self._uses_dense_entry_indexing() else data,
        )

    def set_reduced_table_data(self, entry_ids, values):
        """Store reduced table values compactly by full entry ID."""
        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        values = np.asarray(values, dtype=self.dtype)
        if entry_ids.ndim != 1 or values.ndim != 1:
            raise ValueError("entry_ids and values must be one-dimensional")
        if entry_ids.shape != values.shape:
            raise ValueError(
                "entry_ids and values must have the same shape for reduced storage"
            )
        if entry_ids.size and not np.all(entry_ids[:-1] <= entry_ids[1:]):
            order = np.argsort(entry_ids, kind="stable")
            entry_ids, values = entry_ids[order], values[order]
        if entry_ids.size:
            if entry_ids[0] < 0 or entry_ids[-1] >= self._full_entry_count():
                raise ValueError("entry_ids must be valid full table entry IDs")
            if np.any(entry_ids[:-1] == entry_ids[1:]):
                raise ValueError("entry_ids must be unique")
        self.reduced_entry_ids = np.ascontiguousarray(entry_ids, dtype=np.int64)
        self._data = np.ascontiguousarray(values, dtype=self.dtype)
        self.table_data_is_symmetry_reduced = True

    def get_entry_data_for_full_indices(self, entry_ids):
        """Return stored values addressed by full table entry IDs."""
        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            if self._data is None:
                raise RuntimeError("table data has not been built")
            return np.asarray(self._data)[entry_ids]
        if self._uses_dense_entry_indexing():
            vals = np.asarray(self._data)[entry_ids]
            if not np.all(np.isfinite(vals)):
                raise RuntimeError(
                    "missing canonical table entry data for orbit-reduced table"
                )
            return vals
        stored = self.get_reduced_entry_ids()
        pos = np.searchsorted(stored, entry_ids)
        if np.any(pos >= len(stored)) or not np.array_equal(stored[pos], entry_ids):
            raise RuntimeError(
                "missing canonical table entry data for compact orbit-reduced table"
            )
        return np.asarray(self._data)[pos]

    def has_entry_data_for_full_indices(self, entry_ids):
        """Return whether all full entry IDs have stored finite values."""
        entry_ids = np.asarray(entry_ids, dtype=np.int64)
        if not self.table_data_is_symmetry_reduced:
            return self._data is not None and bool(
                np.all(np.isfinite(np.asarray(self._data)[entry_ids]))
            )
        try:
            vals = self.get_entry_data_for_full_indices(entry_ids)
        except RuntimeError:
            return False
        return bool(np.all(np.isfinite(vals)))

    def _get_barycentric_data(self):
        dt = self._get_geom_dtype()
        xi = np.asarray(
            [p[self.dim - 1] for p in self.q_points[: self.quad_order]], dtype=dt
        )
        return xi, barycentric_lagrange_weights(xi).astype(dt)

    def _orbit_cache_key(self, direction_key=None):
        dkey = (
            direction_key
            if direction_key is not None
            else (
                None
                if self.symmetry_source_direction is None
                else tuple(
                    np.asarray(self.symmetry_source_direction, dtype=float).tolist()
                )
            )
        )
        return (
            int(self.dim),
            int(self.quad_order),
            _orbit_cache_key_vecs(self.interaction_case_vecs),
            _kernel_repr_cached(self.integral_knl),
            dkey,
        )

    def _cached_orbit(self, store, key, factory):
        if key in self._orbit_info_cache:
            return self._orbit_info_cache[key]
        if key in store:
            val = store[key]
            store.move_to_end(key)
        else:
            val = factory()
            store[key] = val
        self._orbit_info_cache[key] = val
        return val

    def _entry_index_arrays(self, entry_ids):
        n_q, n_pairs = np.int64(self.n_q_points), np.int64(self.n_pairs)
        smodes = ((entry_ids % n_pairs) // n_q).astype(np.int32)
        return {
            "case_indices": (entry_ids // n_pairs).astype(np.int32),
            "target_point_indices": (entry_ids % n_q).astype(np.int32),
            "source_mode_indices": smodes,
            "mode_axes": np.ascontiguousarray(
                self._get_all_mode_axes()[smodes], dtype=np.int32
            ),
        }

    def _get_scalar_arithmetic_entry_ids(self):
        return _get_scalar_arithmetic_entry_ids_impl(self)

    def _get_scalar_arithmetic_invariant_entry_info(self):
        return _get_scalar_arithmetic_invariant_entry_info_impl(self)

    def _get_orbit_structure(self) -> OrbitStructure | None:
        return self._cached_orbit(
            _ORBIT_STRUCTURE_CACHE,
            ("orbit-structure", self._orbit_cache_key()),
            lambda: build_orbit_structure(self),
        )

    def _get_signed_arithmetic_entry_ids(self):
        return _get_signed_arithmetic_entry_ids_impl(self)

    def _get_invariant_entry_ids(self):
        scalar = self._get_scalar_arithmetic_entry_ids()
        if scalar is not None:
            return scalar[0]
        signed = self._get_signed_arithmetic_entry_ids()
        if signed is not None:
            return signed
        return np.asarray(
            self._get_orbit_canonical_info()["entry_ids"], dtype=np.int64
        )

    def _get_invariant_entry_info(self):
        fast = self._get_scalar_arithmetic_invariant_entry_info()
        if fast is not None:
            return fast
        signed = self._get_signed_arithmetic_entry_ids()
        if signed is None:
            return self._get_orbit_canonical_info()
        return self._cached_orbit(
            _ARITHMETIC_INVARIANT_CACHE,
            ("signed-arithmetic", self._orbit_cache_key()),
            lambda: {
                "kind": "signed-arithmetic-orbit",
                "entry_ids": signed,
                **self._entry_index_arrays(signed),
            },
        )

    def reconstruct_full_table_from_symmetry(self, canonical_data=None):
        """Reconstruct full table data from orbit-canonical representatives."""
        return reconstruct_full_table_from_symmetry_impl(self, canonical_data)

    def get_symmetry_reduction_diagnostics(self, reference_data=None):
        """Return symmetry-reduction counts and reconstruction errors."""
        return get_symmetry_reduction_diagnostics_impl(self, reference_data)

    @memoize_method
    def _get_case_target_points(self):
        dt = self._get_geom_dtype()
        q_offsets = (
            np.asarray(self.q_points, dtype=dt) - np.asarray(self.center, dtype=dt)
        ).T
        cvecs = np.asarray(self.interaction_case_vecs, dtype=dt)  # (n_cases, dim)
        max_abs = np.max(np.abs(cvecs), axis=1)
        sizes = np.where(
            max_abs == 0, dt(1), np.max(np.abs(cvecs) - 2.0, axis=1) / 2.0
        ).astype(dt)
        cntrs = 0.5 * self.source_box_extent + cvecs * (
            self.source_box_extent / 4.0
        )  # (n_cases, dim)
        return (
            cntrs.T[:, :, None] + sizes[None, :, None] * q_offsets[:, None, :]
        ).astype(dt)

    def _get_all_mode_axes(self):
        return gallery._decode_mode_axes_cached(
            self.n_q_points, self.quad_order, self.dim
        )

    def _symmetry_source_direction_key(self, symmetry_source_direction=None):
        direction = (
            self.symmetry_source_direction
            if symmetry_source_direction is None
            else symmetry_source_direction
        )
        if direction is None:
            return None
        arr = np.asarray(direction, dtype=np.float64).ravel()
        if arr.size != int(self.dim):
            raise ValueError(
                f"symmetry_source_direction has incompatible shape {arr.shape}; "
                f"expected ({int(self.dim)},)"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                "symmetry_source_direction must contain only finite values"
            )
        return tuple(float(v) for v in arr.tolist())

    def _get_online_symmetry_maps(self, symmetry_source_direction=None):
        return self._get_online_symmetry_maps_cached(
            self._symmetry_source_direction_key(symmetry_source_direction)
        )

    def _get_orbit_reconstruction_maps(self, symmetry_source_direction=None):
        return self._get_orbit_reconstruction_maps_cached(
            self._symmetry_source_direction_key(symmetry_source_direction)
        )

    def _get_orbit_reconstruction_maps_cached(self, direction_key):
        return _get_orbit_reconstruction_maps_cached_impl(self, direction_key)

    def _get_online_symmetry_maps_cached(self, direction_key):
        return _get_online_symmetry_maps_cached_impl(self, direction_key)

    def _get_orbit_canonical_info(self):
        """Canonicalize (source_mode, target_mode, case) under full group action."""
        return _get_orbit_canonical_info_impl(self)

    @staticmethod
    def _attach_directional_symmetry_metadata(kernel, source_direction):
        return _attach_directional_symmetry_metadata_impl(kernel, source_direction)

    def compute_table_entry_duffy_radial(
        self,
        entry_id,
        radial_rule="tanh-sinh-fast",
        deg_theta=20,
        radial_quad_order=61,
        mp_dps=50,
    ):
        """Compute one near-field table entry via scalar Duffy-radial quadrature."""
        return compute_table_entry_duffy_radial_impl(
            self, entry_id, radial_rule, deg_theta, radial_quad_order, mp_dps
        )

    def _record_build_routing(self, routing, reason=None):
        routing = str(routing)
        if routing not in DUFFY_BUILD_ROUTINGS:
            raise ValueError(
                f"unknown DuffyRadial build routing {routing!r}; expected one "
                f"of {', '.join(DUFFY_BUILD_ROUTINGS)}"
            )
        self.build_routing = routing
        self.build_fallback_reason = None if reason is None else str(reason)
        self.builder_revision = DUFFY_BUILDER_REVISION

    def _supports_batched_duffy_builder(self):
        return self.integral_knl is not None

    def _scalar_duffy_fallback_is_safe(self):
        if self.integral_knl is None:
            return True
        get_base = getattr(self.integral_knl, "get_base_kernel", None)
        if get_base is None:
            return True
        try:
            return get_base() is self.integral_knl
        except Exception:
            return False

    def _iter_kernel_wrapper_chain(self):
        knl = self.integral_knl
        while knl is not None:
            yield knl
            knl = getattr(knl, "inner_kernel", None)

    def _directional_source_names(self):
        names, seen = [], set()
        for knl in self._iter_kernel_wrapper_chain():
            if knl.__class__.__name__ == "DirectionalSourceDerivative":
                nm = str(getattr(knl, "dir_vec_name", ""))
                if nm and nm not in seen:
                    names.append(nm)
                    seen.add(nm)
        return tuple(names)

    def _has_directional_source_wrapper(self):
        return bool(self._directional_source_names())

    def _directional_source_component_names(self):
        return tuple(
            f"{nm}{ax}"
            for nm in self._directional_source_names()
            for ax in range(self.dim)
        )

    def _extract_integral_kernel_runtime_kwargs(self, kwargs):
        return _extract_integral_kernel_runtime_kwargs_impl(self, kwargs)

    def _get_fused_invariant_duffy_table_program(self, queue, n_entries, n_nodes):
        del queue, n_entries, n_nodes
        return self._get_fused_invariant_duffy_table_program_cached()

    @memoize_method
    def _get_fused_invariant_duffy_table_program_cached(self, target: str = "c"):
        return duffy_quad_accum_schedule(
            self.dim,
            self.quad_order,
            np.dtype(self._get_geom_dtype()).str,
            np.dtype(self._get_batched_accumulation_dtype()).str,
            target=target,
        )

    @memoize_method
    def _get_duffy_radial_node_data(
        self, radial_rule, regular_quad_order, radial_quad_order, mp_dps
    ):
        return _get_duffy_radial_node_data_impl(
            self, radial_rule, regular_quad_order, radial_quad_order, mp_dps
        )

    def _batched_duffy_values_for_local_indices(
        self,
        queue,
        invariant_info,
        local_entry_indices,
        radial_rule,
        regular_quad_order,
        radial_quad_order,
        mp_dps,
        kernel_kwargs=None,
    ):
        return _batched_duffy_values_for_local_indices_impl(
            self,
            queue,
            invariant_info,
            local_entry_indices,
            radial_rule,
            regular_quad_order,
            radial_quad_order,
            mp_dps,
            kernel_kwargs,
        )

    def _entry_values_in_table_dtype(self, values, producer):
        vals = np.asarray(values)
        if np.issubdtype(np.dtype(self.dtype), np.floating) and np.iscomplexobj(
            vals
        ):
            imag_max = float(np.max(np.abs(np.imag(vals)))) if vals.size else 0.0
            real_scale = (
                max(1.0, float(np.max(np.abs(np.real(vals))))) if vals.size else 1.0
            )
            tol = 256.0 * np.finfo(np.float64).eps * real_scale
            if imag_max > tol:
                raise RuntimeError(
                    f"{producer} produced non-negligible imaginary component "
                    "for real table dtype "
                    f"(max imag {imag_max:.3e}, tol {tol:.3e})"
                )
            vals = np.real(vals)
        return np.ascontiguousarray(vals, dtype=self.dtype)

    def build_table_via_duffy_radial_batched(
        self,
        queue,
        radial_rule="tanh-sinh-fast",
        deg_theta=20,
        radial_quad_order=61,
        mp_dps=50,
        kernel_kwargs=None,
    ):
        """Populate this table via the target-grouped batched Duffy-radial kernel."""
        return build_table_via_duffy_radial_batched_impl(
            self,
            queue,
            radial_rule,
            deg_theta,
            radial_quad_order,
            mp_dps,
            kernel_kwargs,
        )

    def build_normalizer_table(self, pb=None):
        """Build mode integrals on ``[0, source_box_extent]**2`` for 2D log."""
        return build_normalizer_table_impl(self, pb)

    def _progress_step(self, nsteps=1):
        if self.pb is not None and nsteps > 0:
            self.pb.progress(nsteps)

    def _resolve_duffy_build_config(self, build_config, queue, kernel_kwargs=None):
        del queue, kernel_kwargs
        resolved = build_config.resolve(self.dim, self.quad_order)
        reg = int(resolved.regular_quad_order)
        rad = int(resolved.radial_quad_order)
        self.last_duffy_order_selection = {
            "selected_regular_quad_order": reg,
            "selected_radial_quad_order": rad,
        }
        self.duffy_build_config = resolved
        return dataclass_replace(
            build_config, regular_quad_order=reg, radial_quad_order=rad
        )

    def _check_duffy_row_sum_consistency(
        self,
        radial_rule,
        regular_quad_order,
        radial_quad_order,
        mp_dps,
        kernel_kwargs=None,
    ):
        return _check_duffy_row_sum_consistency_impl(
            self,
            radial_rule,
            regular_quad_order,
            radial_quad_order,
            mp_dps,
            kernel_kwargs=kernel_kwargs,
        )

    def _build_table_via_duffy_radial_scalar(
        self,
        radial_rule,
        deg_theta,
        radial_quad_order,
        mp_dps,
        kernel_kwargs=None,
    ):
        return _build_table_via_duffy_radial_scalar_impl(
            self, radial_rule, deg_theta, radial_quad_order, mp_dps, kernel_kwargs
        )

    def build_table_via_duffy_radial(
        self,
        radial_rule="tanh-sinh-fast",
        regular_quad_order=None,
        radial_quad_order=None,
        mp_dps=50,
        queue=None,
        cl_ctx=None,
        build_config=None,
        kernel_extra_kwargs=None,
        **kwargs,
    ):
        """Populate this table via batched or scalar Duffy-radial quadrature."""
        return build_table_via_duffy_radial_impl(
            self,
            radial_rule,
            regular_quad_order,
            radial_quad_order,
            mp_dps,
            queue,
            cl_ctx,
            build_config,
            kernel_extra_kwargs,
            **kwargs,
        )

    def build_table(
        self,
        cl_ctx=None,
        queue=None,
        build_config=None,
        kernel_extra_kwargs=None,
        **kwargs,
    ):
        """Fill in this table via the Duffy radial builder."""
        logger.info("[duffy] build_table invoked")
        self.build_table_via_duffy_radial(
            queue=queue,
            cl_ctx=cl_ctx,
            build_config=build_config,
            kernel_extra_kwargs=kernel_extra_kwargs,
            **kwargs,
        )

    def build_kernel_exterior_normalizer_table(
        self, cl_ctx=None, queue=None, *, config=None, **kwargs
    ):
        """Populate the exterior correction at this table's quadrature nodes."""
        return build_kernel_exterior_normalizer_table_impl(
            self, cl_ctx, queue, config=config, **kwargs
        )
