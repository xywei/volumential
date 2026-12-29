# SPDX-License-Identifier: MIT
"""List 1 interaction gallery enumeration and arithmetic ORBIT addressing.

Combines the geometric List 1 interaction gallery, closed-form arithmetic ORBIT
index/sign helpers, and the reduced-table arithmetic orbit reconstruction
builders consumed by near-field table marshalling and List 1 evaluators.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable as Callable, Sequence as Sequence
from typing import Any as Any

import numpy as np

from volumential.tables.orbits._arithmetic import (
    _ARITHMETIC_RECONSTRUCTION_KINDS as _ARITHMETIC_RECONSTRUCTION_KINDS,
    ORBIT_BLOCK_WINDOW_ENTRIES as _ORBIT_BLOCK_WINDOW_ENTRIES,
    _build_arithmetic_orbit_reconstruction as _build_arithmetic_orbit_reconstruction,
    _build_fast_scalar_arithmetic_orbit_reconstruction as _build_fast_scalar_arithmetic_orbit_reconstruction,  # noqa: E501
    _build_scalar_arithmetic_orbit_reconstruction as _build_scalar_arithmetic_orbit_reconstruction,  # noqa: E501
    _canonical_case_from_axis_descriptors as _canonical_case_from_axis_descriptors,
    _canonicalize_arithmetic_entry_axes as _canonicalize_arithmetic_entry_axes,
    _case_arithmetic_axis_descriptors as _case_arithmetic_axis_descriptors,
    _compact_arithmetic_case_value_count as _compact_arithmetic_case_value_count,
    _distinct_count as _distinct_count,
    _entry_has_odd_reconstruction_stabilizer as _entry_has_odd_reconstruction_stabilizer,  # noqa: E501
    _evaluate_arithmetic_orbit_entry as _evaluate_arithmetic_orbit_entry,
    _evaluate_compact_arithmetic_orbit_entry as _evaluate_compact_arithmetic_orbit_entry,  # noqa: E501
    _kernel_axis_preserving_arithmetic_symmetry as _kernel_axis_preserving_arithmetic_symmetry,  # noqa: E501
    _odd_stabilizer_mask as _odd_stabilizer_mask,
    _pack_arithmetic_reconstruction_dict as _pack_arithmetic_reconstruction_dict,
    _rank_multiset as _rank_multiset,
    _representative_reader as _representative_reader,
    _window_rows as _window_rows,
    build_arithmetic_case_metadata,
    enumerate_scalar_arithmetic_representatives,
    evaluate_case_compact_arithmetic_entries,
)
from volumential.tables.orbits._bd_group import (
    _BD_INVALID_CODE as _BD_INVALID_CODE,
    _BD_PERM_TO_IDX as _BD_PERM_TO_IDX,
    _BD_PERMS as _BD_PERMS,
    B2_ORDER as _B2_ORDER,
    B3_ORDER as _B3_ORDER,
    BD_IDENTITY_CODE as _BD_IDENTITY_CODE,
    CANONICAL_ORBIT_VECS_2D as _CANONICAL_ORBIT_VECS_2D,
    CANONICAL_ORBIT_VECS_3D as _CANONICAL_ORBIT_VECS_3D,
    CovariantDerivativeOrbitSpec,
    _all_b_codes_cached as _all_b_codes_cached,
    _bd_tables as _bd_tables,
    _canonical_covariant_component_and_perm as _canonical_covariant_component_and_perm,  # noqa: E501
    _canonical_orbit_indices_from_vecs as _canonical_orbit_indices_from_vecs,
    _extract_single_case_matrix as _extract_single_case_matrix,
    _offset_vecs_to_canonical_orbits_batch as _offset_vecs_to_canonical_orbits_batch,
    _validate_b_code_array as _validate_b_code_array,
    _validate_bd_dim as _validate_bd_dim,
    all_b_codes,
    b_code_apply_node_index,
    b_code_apply_vector,
    b_code_compose,
    b_code_covariant_component_action,
    b_code_invert,
    b_code_node_permutation,
    box_pair_to_canonical_orbit,
    box_pairs_to_canonical_orbits_batch,
    canonical_orbit_index_from_vec,
    decode_b_code,
    encode_b_code,
    grid_coords_to_morton_code,
    morton_box_pair_to_canonical_orbit,
    morton_box_pairs_to_canonical_orbits_batch,
    morton_code_to_grid_coords,
    offset_vec_to_canonical_orbit,
    reconstruct_derivative_case,
)
from volumential.tables.orbits._gallery import (
    List1Gallery,
    TreeBox,
    _cached_list1_gallery as _cached_list1_gallery,
    _comb as _comb,
    _comb_array as _comb_array,
    _decode_mode_axes as _decode_mode_axes,
    _decode_mode_axes_cached as _decode_mode_axes_cached,
    _encode_case_vecs as _encode_case_vecs,
    _encode_mode_axes as _encode_mode_axes,
    _grouped_case_entry_ids as _grouped_case_entry_ids,
    _lex_multiset_rank as _lex_multiset_rank,
    _make_case_encoder as _make_case_encoder,
    _multisets as _multisets,
    build_tree,
    decode_mode_axes_all,
    generate_boxes,
    generate_boxes_on_level,
    generate_interactions,
    generate_list1_gallery,
    linf_dist,
    postprocess_interactions,
)
from volumential.tables.orbits._signed_orbits import (
    ORBIT_CHUNK_ENTRIES as _ORBIT_CHUNK_ENTRIES,
    OrbitStructure,
    ReducedEntryMap,
    _case_code_groups as _case_code_groups,
    _compact_case_offsets as _compact_case_offsets,
    _coset_case_representatives as _coset_case_representatives,
    _digit_weights as _digit_weights,
    _fold_case_rows as _fold_case_rows,
    _fold_coset_case as _fold_coset_case,
    _fold_product as _fold_product,
    _lookup_stored_positions as _lookup_stored_positions,
    _product_case_representatives as _product_case_representatives,
    _product_group_axes as _product_group_axes,
    _signed_perm_composition_indices as _signed_perm_composition_indices,
    _split_entries as _split_entries,
    _transform_maps_are_closed as _transform_maps_are_closed,
    build_orbit_structure,
    canonicalize_entries,
    enumerate_orbit_representatives,
    orbit_compact_ranks,
    reduced_entry_map,
    unfold_reduced_entries,
)


#: Table entries a List 1 payload visits at once while it lays out, packs and
#: unpacks a symmetry-reduced table: a window of whole source-mode rows of
#: one case (at least one row).
ORBIT_BLOCK_WINDOW_ENTRIES: int = _ORBIT_BLOCK_WINDOW_ENTRIES

#: Entries processed at once by the chunked fold and unfold.
ORBIT_CHUNK_ENTRIES: int = _ORBIT_CHUNK_ENTRIES

#: Order of the 2D hyperoctahedral group :math:`B_2` (signed permutations).
B2_ORDER: int = _B2_ORDER

#: Order of the 3D hyperoctahedral group :math:`B_3` (octahedral symmetry group).
B3_ORDER: int = _B3_ORDER

#: 1-byte ``uint8`` code of the identity element in :math:`B_2` and :math:`B_3`.
BD_IDENTITY_CODE: np.uint8 = _BD_IDENTITY_CODE

#: Canonical non-positive List 1 offset vectors in 2D (7 orbits for 33 cases).
CANONICAL_ORBIT_VECS_2D: tuple[tuple[int, int], ...] = _CANONICAL_ORBIT_VECS_2D

#: Canonical non-positive List 1 offset vectors in 3D (10 orbits for 139 cases).
CANONICAL_ORBIT_VECS_3D: tuple[tuple[int, int, int], ...] = (
    _CANONICAL_ORBIT_VECS_3D
)


__all__ = [
    "B2_ORDER",
    "B3_ORDER",
    "BD_IDENTITY_CODE",
    "CANONICAL_ORBIT_VECS_2D",
    "CANONICAL_ORBIT_VECS_3D",
    "ORBIT_BLOCK_WINDOW_ENTRIES",
    "ORBIT_CHUNK_ENTRIES",
    "CovariantDerivativeOrbitSpec",
    "List1Gallery",
    "OrbitStructure",
    "ReducedEntryMap",
    "TreeBox",
    "all_b_codes",
    "b_code_apply_node_index",
    "b_code_apply_vector",
    "b_code_compose",
    "b_code_covariant_component_action",
    "b_code_invert",
    "b_code_node_permutation",
    "box_pair_to_canonical_orbit",
    "box_pairs_to_canonical_orbits_batch",
    "build_arithmetic_case_metadata",
    "build_orbit_structure",
    "build_tree",
    "canonical_orbit_index_from_vec",
    "canonicalize_entries",
    "decode_b_code",
    "decode_mode_axes_all",
    "encode_b_code",
    "enumerate_orbit_representatives",
    "enumerate_scalar_arithmetic_representatives",
    "evaluate_case_compact_arithmetic_entries",
    "generate_boxes",
    "generate_boxes_on_level",
    "generate_interactions",
    "generate_list1_gallery",
    "grid_coords_to_morton_code",
    "linf_dist",
    "morton_box_pair_to_canonical_orbit",
    "morton_box_pairs_to_canonical_orbits_batch",
    "morton_code_to_grid_coords",
    "offset_vec_to_canonical_orbit",
    "orbit_compact_ranks",
    "postprocess_interactions",
    "reconstruct_derivative_case",
    "reduced_entry_map",
    "unfold_reduced_entries",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(
        _export_obj, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
