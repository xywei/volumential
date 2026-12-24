# SPDX-License-Identifier: MIT
"""Level-dependent parabolic cone hierarchy and interaction lists (2D and 3D).

Implements the Engquist--Ying two-regime multilevel hierarchy:

* **Low-frequency levels** (:math:`k H_\\ell < k H_{\\mathrm{switch}}`):
  standard isotropic List-2 well-separatedness
  (:math:`\\|\\mathbf{m}\\|_\\infty \\ge 2`)
  with a single isotropic expansion per box.
* **High-frequency levels** (:math:`k H_\\ell \\ge k H_{\\mathrm{switch}}`):
  directional cones partitioning :math:`S^{d-1}` into angular sectors of width
  :math:`\\theta_\\ell \\sim \\Theta(1 / (k H_\\ell))`:

  - In 2D: :math:`N_{\\mathrm{cones}}(\\ell) = 4 \\cdot 2^{\\ell_{\\mathrm{hf}}}`
    uniform angular sectors on :math:`S^1` with exact 1-to-2 refinement and
    exact :math:`C_4` rotational equivalence (4x canonical reduction).
  - In 3D: :math:`N_{\\mathrm{cones}}(\\ell) = 6 \\cdot 4^{\\ell_{\\mathrm{hf}}}`
    cubed-sphere patches on :math:`S^2` with exact 1-to-4 refinement and exact
    chiral octahedral :math:`O` rotational equivalence (24x canonical reduction).

  Box pairs interact at level :math:`\\ell` if they satisfy the parabolic
  separation criterion :math:`\\|\\mathbf{m}\\|_\\infty \\ge 2` and
  :math:`r \\ge c_{\\mathrm{par}} k H_\\ell^2` (and their parents did not);
  pairs in the intermediate zone descend recursively to finer children where
  :math:`k (H_\\ell / 2)^2` shrinks by 4x, guaranteeing an **exact partition
  of unity** across List-1, low-frequency List-2, and high-frequency directional
  parabolic List-2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


# 6 proper cube rotations mapping the canonical +z face (face 0) to each of the
# 6 cubed-sphere faces (+z, -z, +x, -x, +y, -y). Every matrix has det == +1.
_FACE_ROTATIONS_3D: tuple[np.ndarray, ...] = (
    np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),  # 0: +z
    np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.int32),  # 1: -z
    np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.int32),  # 2: +x
    np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.int32),  # 3: -x
    np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.int32),  # 4: +y
    np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.int32),  # 5: -y
)

# 4 proper z-axis rotations in 3D (0, 90, 180, 270 degrees).
_Z_ROTATIONS_3D: tuple[np.ndarray, ...] = (
    np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
)

# 4 proper 2D rotations (0, 90, 180, 270 degrees).
_C4_ROTATIONS_2D: tuple[np.ndarray, ...] = (
    np.array([[1, 0], [0, 1]], dtype=np.int32),
    np.array([[0, -1], [1, 0]], dtype=np.int32),
    np.array([[-1, 0], [0, -1]], dtype=np.int32),
    np.array([[0, 1], [-1, 0]], dtype=np.int32),
)


def _canonical_frame_3d(u_hat: np.ndarray) -> np.ndarray:
    """Build right-handed ``SO(3)`` frame ``R`` with last column *u_hat*."""
    u = np.asarray(u_hat, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(ref, u))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, u)) * u
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    e2 /= np.linalg.norm(e2)
    # Check det == +1: (e1 x e2) . u = +1 because e2 = u x e1 => e1 x (u x e1) = u.
    return np.column_stack([e1, e2, u])


@dataclass(frozen=True)
class ConeLevelSpec:
    """Directional cone partition of :math:`S^{d-1}` at refinement ``ell_hf``.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar ell_hf: Non-negative high-frequency cone refinement index.
        Produces ``4 * 2**ell_hf`` sectors in 2D and ``6 * 4**ell_hf``
        cubed-sphere patches in 3D.
    :ivar n_cones: Total number of directional cones at this level.
    :ivar n_per_face: Grid subdivision count :math:`M = 2^{\\ell_{\\mathrm{hf}}}`
        per quadrant (2D) or per cube face axis (3D).
    :ivar axes: Unit cone center vectors of shape ``(n_cones, dim)``.
    :ivar frames: Equivariant right-handed rotation matrices ``R_c`` of shape
        ``(n_cones, dim, dim)`` with last column ``axes[c]``.
    :ivar max_half_angle: Upper bound on angular half-width of any cone (radians).
    :ivar canon_cone_ids: Unique canonical cone indices under :math:`C_4` (2D)
        or chiral octahedral :math:`O` (3D).
    :ivar cone_to_canon_idx: Maps each cone ``c`` to its index in
        ``canon_cone_ids`` (shape ``(n_cones,)``).
    :ivar cone_rotations: Exact integer lattice rotation matrices ``g_c`` of
        shape ``(n_cones, dim, dim)`` satisfying
        ``g_c @ axes[canon_c] == axes[c]`` and
        ``g_c @ frames[canon_c] == frames[c]``.
    :ivar coarsen_map: Maps each cone at ``ell_hf`` to its unique enclosing
        coarser cone at ``ell_hf - 1`` (or ``None`` when ``ell_hf == 0``).
    """

    dim: int
    ell_hf: int
    n_cones: int
    n_per_face: int
    axes: np.ndarray
    frames: np.ndarray
    max_half_angle: float
    canon_cone_ids: tuple[int, ...]
    cone_to_canon_idx: np.ndarray
    cone_rotations: np.ndarray
    coarsen_map: np.ndarray | None


@lru_cache(maxsize=64)
def build_cone_level_spec(dim: int, ell_hf: int) -> ConeLevelSpec:
    """Build the equivariant directional cone partition at refinement *ell_hf*.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg ell_hf: Non-negative cone refinement level (``0, 1, 2, ...``).
    :returns: Cached :class:`ConeLevelSpec`.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if ell_hf < 0:
        raise ValueError(f"ell_hf must be >= 0, got {ell_hf}")

    m = 1 << ell_hf

    if dim == 2:
        n_cones = 4 * m
        dtheta = 2.0 * math.pi / n_cones
        thetas = (np.arange(n_cones, dtype=np.float64) + 0.5) * dtheta
        axes = np.column_stack([np.cos(thetas), np.sin(thetas)])
        frames = np.zeros((n_cones, 2, 2), dtype=np.float64)
        frames[:, 0, 0] = np.sin(thetas)
        frames[:, 1, 0] = -np.cos(thetas)
        frames[:, 0, 1] = np.cos(thetas)
        frames[:, 1, 1] = np.sin(thetas)

        canon_ids = tuple(range(m))
        cone_to_canon = np.arange(n_cones, dtype=np.int32) % m
        cone_rots = np.zeros((n_cones, 2, 2), dtype=np.int32)
        for c in range(n_cones):
            q = c // m
            cone_rots[c] = _C4_ROTATIONS_2D[q]

        coarsen = (np.arange(n_cones, dtype=np.int32) // 2) if ell_hf > 0 else None
        max_half_angle = 0.5 * dtheta
    else:
        n_cones = 6 * m * m
        # Build canonical +z-face first-quadrant cones first.
        half = m // 2
        if m == 1:
            canon_ij = [(0, 0)]
        else:
            canon_ij = [(i, j) for i in range(half, m) for j in range(half, m)]
        canon_ids = tuple(i * m + j for i, j in canon_ij)
        canon_ij_to_idx = {ij: idx for idx, ij in enumerate(canon_ij)}

        # Compute canonical frames on +z face first-quadrant patches.
        canon_axes: list[np.ndarray] = []
        canon_frames: list[np.ndarray] = []
        for i, j in canon_ij:
            u = -1.0 + (2.0 * i + 1.0) / m
            v = -1.0 + (2.0 * j + 1.0) / m
            ax_vec = np.array([u, v, 1.0], dtype=np.float64)
            ax_vec /= np.linalg.norm(ax_vec)
            canon_axes.append(ax_vec)
            canon_frames.append(_canonical_frame_3d(ax_vec))

        axes = np.zeros((n_cones, 3), dtype=np.float64)
        frames = np.zeros((n_cones, 3, 3), dtype=np.float64)
        cone_to_canon = np.zeros(n_cones, dtype=np.int32)
        cone_rots = np.zeros((n_cones, 3, 3), dtype=np.int32)

        for face in range(6):
            g_face = _FACE_ROTATIONS_3D[face]
            for i in range(m):
                for j in range(m):
                    cid = face * (m * m) + i * m + j
                    if m == 1:
                        q_rot = 0
                        i0, j0 = 0, 0
                    elif i >= half and j >= half:
                        q_rot, i0, j0 = 0, i, j
                    elif i < half and j >= half:
                        q_rot, i0, j0 = 1, j, m - 1 - i
                    elif i < half and j < half:
                        q_rot, i0, j0 = 2, m - 1 - i, m - 1 - j
                    else:
                        q_rot, i0, j0 = 3, m - 1 - j, i
                    c_idx = canon_ij_to_idx[(i0, j0)]
                    g_tot = g_face @ _Z_ROTATIONS_3D[q_rot]
                    cone_to_canon[cid] = c_idx
                    cone_rots[cid] = g_tot
                    axes[cid] = g_tot @ canon_axes[c_idx]
                    frames[cid] = g_tot @ canon_frames[c_idx]

        # Upper bound on half-angle from center of a patch to its corner
        du = 1.0 / m
        corner = np.array([du, du, 1.0], dtype=np.float64)
        corner /= np.linalg.norm(corner)
        max_half_angle = float(math.acos(min(1.0, float(corner[2]))))

        if ell_hf > 0:
            m_coarse = m // 2
            coarsen_arr = np.zeros(n_cones, dtype=np.int32)
            for face in range(6):
                for i in range(m):
                    for j in range(m):
                        cid = face * (m * m) + i * m + j
                        coarsen_arr[cid] = (
                            face * (m_coarse * m_coarse)
                            + (i // 2) * m_coarse
                            + (j // 2)
                        )
            coarsen = coarsen_arr
        else:
            coarsen = None

    for arr in (axes, frames, cone_to_canon, cone_rots):
        arr.setflags(write=False)
    if coarsen is not None:
        coarsen.setflags(write=False)

    return ConeLevelSpec(
        dim=dim,
        ell_hf=ell_hf,
        n_cones=n_cones,
        n_per_face=m,
        axes=axes,
        frames=frames,
        max_half_angle=max_half_angle,
        canon_cone_ids=canon_ids,
        cone_to_canon_idx=cone_to_canon,
        cone_rotations=cone_rots,
        coarsen_map=coarsen,
    )


def assign_vectors_to_cones(spec: ConeLevelSpec, vecs: np.ndarray) -> np.ndarray:
    """Assign nonzero displacement vectors *vecs* to unique directional cone IDs.

    :arg spec: :class:`ConeLevelSpec` defining the partition of :math:`S^{d-1}`.
    :arg vecs: Array of shape ``(n_vecs, dim)`` containing displacement vectors
        :math:`\\mathbf{c}_t - \\mathbf{c}_s`.
    :returns: ``int32`` array of shape ``(n_vecs,)`` with cone IDs in
        ``[0, spec.n_cones)``.
    """
    v = np.asarray(vecs, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != spec.dim:
        raise ValueError(f"vecs must have shape (n, {spec.dim}), got {v.shape}")
    n = v.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    if spec.dim == 2:
        angles = np.mod(np.arctan2(v[:, 1], v[:, 0]), 2.0 * math.pi)
        dtheta = 2.0 * math.pi / spec.n_cones
        cids = np.floor(angles / dtheta).astype(np.int32) % spec.n_cones
        return cids

    m = spec.n_per_face
    abs_v = np.abs(v)
    dom_ax = np.argmax(abs_v, axis=1)  # 0=x, 1=y, 2=z
    # Map (dom_ax, sign) -> face index matching _FACE_ROTATIONS_3D:
    # 0:+z, 1:-z, 2:+x, 3:-x, 4:+y, 5:-y
    faces = np.empty(n, dtype=np.int32)
    u_coord = np.empty(n, dtype=np.float64)
    v_coord = np.empty(n, dtype=np.float64)

    # Apply G_face^T to obtain (u, v, w) with w > 0 dominant:
    # Face 0 (+z): (x, y, z) -> u=x/z, v=y/z
    m0 = (dom_ax == 2) & (v[:, 2] >= 0.0)
    faces[m0] = 0
    u_coord[m0] = v[m0, 0] / v[m0, 2]
    v_coord[m0] = v[m0, 1] / v[m0, 2]

    # Face 1 (-z): G_1^T = diag(1, -1, -1) -> (x, -y, -z) -> u=x/(-z), v=y/z
    m1 = (dom_ax == 2) & (v[:, 2] < 0.0)
    faces[m1] = 1
    u_coord[m1] = v[m1, 0] / (-v[m1, 2])
    v_coord[m1] = (-v[m1, 1]) / (-v[m1, 2])

    # Face 2 (+x): G_2^T = [[0,0,-1],[0,1,0],[1,0,0]] -> (-z, y, x)
    m2 = (dom_ax == 0) & (v[:, 0] >= 0.0)
    faces[m2] = 2
    u_coord[m2] = (-v[m2, 2]) / v[m2, 0]
    v_coord[m2] = v[m2, 1] / v[m2, 0]

    # Face 3 (-x): G_3^T = [[0,0,1],[0,1,0],[-1,0,0]] -> (z, y, -x)
    m3 = (dom_ax == 0) & (v[:, 0] < 0.0)
    faces[m3] = 3
    u_coord[m3] = v[m3, 2] / (-v[m3, 0])
    v_coord[m3] = v[m3, 1] / (-v[m3, 0])

    # Face 4 (+y): G_4^T = [[1,0,0],[0,0,-1],[0,1,0]] -> (x, -z, y)
    m4 = (dom_ax == 1) & (v[:, 1] >= 0.0)
    faces[m4] = 4
    u_coord[m4] = v[m4, 0] / v[m4, 1]
    v_coord[m4] = (-v[m4, 2]) / v[m4, 1]

    # Face 5 (-y): G_5^T = [[1,0,0],[0,0,1],[0,-1,0]] -> (x, z, -y)
    m5 = (dom_ax == 1) & (v[:, 1] < 0.0)
    faces[m5] = 5
    u_coord[m5] = v[m5, 0] / (-v[m5, 1])
    v_coord[m5] = v[m5, 2] / (-v[m5, 1])

    ii = np.clip(np.floor(0.5 * (u_coord + 1.0) * m).astype(np.int32), 0, m - 1)
    jj = np.clip(np.floor(0.5 * (v_coord + 1.0) * m).astype(np.int32), 0, m - 1)
    return faces * (m * m) + ii * m + jj


@dataclass(frozen=True)
class LevelInteractionList:
    """CSR-encoded M2L interaction list at one tree level.

    For high-frequency levels, target indices are flattened ``(box, cone)``
    slots ``slot = box * n_cones + cone`` and source indices are flattened
    ``src_slot = src_box * n_cones + cone`` (so every M2L pair connects the
    same directional cone ``cone`` from ``src_box`` to ``tgt_box``).
    For low-frequency isotropic levels, ``n_cones == 1`` and slots equal box IDs.

    :ivar level: Tree level index :math:`\\ell`.
    :ivar is_high_freq: ``True`` for parabolic directional levels, ``False`` for
        isotropic low-frequency levels.
    :ivar n_boxes: Number of boxes at this level.
    :ivar n_cones: Number of directional cones (``1`` for isotropic levels).
    :ivar n_pairs: Total number of M2L box pairs at this level.
    :ivar n_canon_ops: Number of unique canonical relative-offset M2L operators.
    :ivar tgt_ptr: CSR row pointer of length ``n_boxes * n_cones + 1`` (``int32``).
    :ivar src_slot: CSR source slot indices of length ``n_pairs`` (``int32``).
    :ivar op_id: CSR canonical operator index of length ``n_pairs`` (``int32``).
    :ivar canon_keys: Tuple of canonical keys
        ``(canon_cone_idx, canon_offset_tuple)`` of length ``n_canon_ops``.
    """

    level: int
    is_high_freq: bool
    n_boxes: int
    n_cones: int
    n_pairs: int
    n_canon_ops: int
    tgt_ptr: np.ndarray
    src_slot: np.ndarray
    op_id: np.ndarray
    canon_keys: tuple[tuple[int, tuple[int, ...]], ...]


@dataclass(frozen=True)
class ParabolicConeTree:
    """Multilevel uniform box tree with parabolic directional cone lists.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar n_levels: Finest (leaf) tree level :math:`L_{\\max} \\ge 0`.
    :ivar domain_size: Root domain side length :math:`D`.
    :ivar domain_min: Lower corner of the domain, shape ``(dim,)``.
    :ivar wavenumber: Effective positive frequency/decay parameter
        :math:`k_{\\mathrm{eff}} = |a|` (:math:`k` for Helmholtz,
        :math:`\\kappa` for Yukawa).
    :ivar kh_switch: Threshold :math:`k H_{\\mathrm{switch}}` separating
        low-frequency isotropic levels from high-frequency directional levels.
    :ivar c_par: Parabolic separation constant :math:`c_{\\mathrm{par}}` in
        :math:`r \\ge \\max(2 H_\\ell, c_{\\mathrm{par}} k H_\\ell^2)`.
    :ivar cone_refinement_shift: Optional non-negative shift added to
        :math:`\\ell_{\\mathrm{hf}}` for finer angular resolution.
    :ivar level_box_sizes: Box side lengths :math:`H_\\ell = D / 2^\\ell` for
        :math:`\\ell = 0, \\dots, L_{\\max}`.
    :ivar level_is_high_freq: Boolean tuple marking high-frequency levels.
    :ivar switch_level: Finest high-frequency level :math:`L_{\\mathrm{switch}}`
        (``-1`` if every level is low-frequency).
    :ivar cone_specs: Tuple of :class:`ConeLevelSpec` (or ``None`` for
        low-frequency levels) indexed by level.
    :ivar level_lists: Tuple of :class:`LevelInteractionList` indexed by level.
    :ivar list1_tgt_ptr: Leaf List-1 CSR row pointer of length ``n_leaves + 1``.
    :ivar list1_src_box: Leaf List-1 CSR source leaf indices.
    """

    dim: int
    n_levels: int
    domain_size: float
    domain_min: np.ndarray
    wavenumber: float
    kh_switch: float
    c_par: float
    cone_refinement_shift: int
    level_box_sizes: tuple[float, ...]
    level_is_high_freq: tuple[bool, ...]
    switch_level: int
    cone_specs: tuple[ConeLevelSpec | None, ...]
    level_lists: tuple[LevelInteractionList, ...]
    list1_tgt_ptr: np.ndarray
    list1_src_box: np.ndarray

    def n_boxes_at_level(self, level: int) -> int:
        """Return total number of boxes at *level*."""
        return (1 << level) ** self.dim

    def grid_coords(
        self, level: int, box_ids: np.ndarray | None = None
    ) -> np.ndarray:
        """Return integer grid coordinates ``(n, dim)`` for boxes at *level*."""
        n1d = 1 << level
        if box_ids is None:
            ids = np.arange(n1d**self.dim, dtype=np.int32)
        else:
            ids = np.asarray(box_ids, dtype=np.int32)
        if self.dim == 2:
            gx = ids // n1d
            gy = ids % n1d
            return np.column_stack([gx, gy]).astype(np.int32)
        n2d = n1d * n1d
        gx = ids // n2d
        rem = ids % n2d
        gy = rem // n1d
        gz = rem % n1d
        return np.column_stack([gx, gy, gz]).astype(np.int32)

    def box_centers(
        self, level: int, box_ids: np.ndarray | None = None
    ) -> np.ndarray:
        """Return physical box centers ``(n, dim)`` at *level*."""
        coords = self.grid_coords(level, box_ids).astype(np.float64)
        h = self.level_box_sizes[level]
        return self.domain_min[None, :] + (coords + 0.5) * h

    def parent_boxes(self, level: int) -> np.ndarray:
        """Return parent box ID at ``level - 1`` for every box at *level*."""
        if level <= 0:
            raise ValueError("Root level 0 has no parent")
        coords = self.grid_coords(level)
        p_coords = coords >> 1
        n1d_p = 1 << (level - 1)
        if self.dim == 2:
            return (p_coords[:, 0] * n1d_p + p_coords[:, 1]).astype(np.int32)
        return (
            (p_coords[:, 0] * n1d_p + p_coords[:, 1]) * n1d_p + p_coords[:, 2]
        ).astype(np.int32)

    def child_octants(self, level: int) -> np.ndarray:
        """Return child orthant index ``in [0, 2**dim)`` for every box at *level*."""
        if level <= 0:
            raise ValueError("Root level 0 has no child octant")
        coords = self.grid_coords(level) & 1
        if self.dim == 2:
            return (coords[:, 0] * 2 + coords[:, 1]).astype(np.int32)
        return (coords[:, 0] * 4 + coords[:, 1] * 2 + coords[:, 2]).astype(np.int32)

    def children_of_boxes(self, level: int) -> np.ndarray:
        """Return ``(n_boxes_parent, 2**dim)`` child box IDs at ``level + 1``."""
        if level >= self.n_levels:
            raise ValueError("Leaf level has no children")
        n_p = self.n_boxes_at_level(level)
        p_coords = self.grid_coords(level)  # (n_p, dim)
        n1d_c = 1 << (level + 1)
        n_ch = 1 << self.dim
        out = np.empty((n_p, n_ch), dtype=np.int32)
        for oc in range(n_ch):
            if self.dim == 2:
                dx, dy = (oc >> 1) & 1, oc & 1
                cx = 2 * p_coords[:, 0] + dx
                cy = 2 * p_coords[:, 1] + dy
                out[:, oc] = cx * n1d_c + cy
            else:
                dx, dy, dz = (oc >> 2) & 1, (oc >> 1) & 1, oc & 1
                cx = 2 * p_coords[:, 0] + dx
                cy = 2 * p_coords[:, 1] + dy
                cz = 2 * p_coords[:, 2] + dz
                out[:, oc] = (cx * n1d_c + cy) * n1d_c + cz
        return out

    def assign_points_to_leaves(self, pts: np.ndarray) -> np.ndarray:
        """Map points ``(n_pts, dim)`` inside the domain to leaf box IDs."""
        pts_arr = np.asarray(pts, dtype=np.float64)
        n1d = 1 << self.n_levels
        h_leaf = self.level_box_sizes[self.n_levels]
        rel = (pts_arr - self.domain_min[None, :]) / h_leaf
        idx = np.clip(np.floor(rel).astype(np.int32), 0, n1d - 1)
        if self.dim == 2:
            return (idx[:, 0] * n1d + idx[:, 1]).astype(np.int32)
        return ((idx[:, 0] * n1d + idx[:, 1]) * n1d + idx[:, 2]).astype(np.int32)

    def verify_partition_of_unity(self) -> tuple[bool, dict[str, int]]:
        """Explicitly verify that every leaf box pair is covered exactly once.

        Sums coverage counts across leaf List-1, all low-frequency isotropic
        List-2 levels, and all high-frequency parabolic directional List-2 levels.

        :returns: ``(ok, stats)`` where ``ok`` is ``True`` iff every leaf pair
            has count ``== 1``, and ``stats`` reports counts per category.
        """
        n_leaf = self.n_boxes_at_level(self.n_levels)
        counts = np.zeros((n_leaf, n_leaf), dtype=np.int32)

        # Leaf coordinates for fast ancestor mapping
        leaf_coords = self.grid_coords(self.n_levels)

        # 1. List-1 leaf pairs
        list1_total = 0
        for t in range(n_leaf):
            s0 = int(self.list1_tgt_ptr[t])
            s1 = int(self.list1_tgt_ptr[t + 1])
            srcs = self.list1_src_box[s0:s1]
            np.add.at(counts[t], srcs, 1)
            list1_total += len(srcs)

        # 2. Far-field pairs at each level (isotropic & directional)
        iso_leaf_pairs = 0
        dir_leaf_pairs = 0
        for ell in range(self.n_levels + 1):
            lst = self.level_lists[ell]
            if lst.n_pairs == 0:
                continue
            shift = self.n_levels - ell
            n1d_ell = 1 << ell
            ancestor_coords = leaf_coords >> shift
            if self.dim == 2:
                leaf_ancestor = (
                    ancestor_coords[:, 0] * n1d_ell + ancestor_coords[:, 1]
                )
            else:
                leaf_ancestor = (
                    ancestor_coords[:, 0] * n1d_ell + ancestor_coords[:, 1]
                ) * n1d_ell + ancestor_coords[:, 2]
            # Group leaf IDs by ancestor box ID
            n_ell = self.n_boxes_at_level(ell)
            leaves_of_box: list[np.ndarray] = [
                np.flatnonzero(leaf_ancestor == b) for b in range(n_ell)
            ]
            n_cones = lst.n_cones
            for slot in range(n_ell * n_cones):
                p0 = int(lst.tgt_ptr[slot])
                p1 = int(lst.tgt_ptr[slot + 1])
                if p0 == p1:
                    continue
                t_box = slot // n_cones
                t_leaves = leaves_of_box[t_box]
                s_boxes = lst.src_slot[p0:p1] // n_cones
                for s_box in s_boxes:
                    s_leaves = leaves_of_box[int(s_box)]
                    counts[np.ix_(t_leaves, s_leaves)] += 1
                    n_add = len(t_leaves) * len(s_leaves)
                    if lst.is_high_freq:
                        dir_leaf_pairs += n_add
                    else:
                        iso_leaf_pairs += n_add

        min_c = int(counts.min())
        max_c = int(counts.max())
        ok = min_c == 1 and max_c == 1
        stats = {
            "n_leaves": n_leaf,
            "total_leaf_pairs": n_leaf * n_leaf,
            "list1_leaf_pairs": list1_total,
            "iso_list2_leaf_pairs": iso_leaf_pairs,
            "dir_parabolic_leaf_pairs": dir_leaf_pairs,
            "min_coverage": min_c,
            "max_coverage": max_c,
        }
        return ok, stats


def _pack_csr_pairs(
    n_rows: int,
    tgt_slots: np.ndarray,
    src_slots: np.ndarray,
    op_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Pack unsorted ``(tgt_slots, src_slots[, op_ids])`` into CSR arrays."""
    n_pairs = len(tgt_slots)
    if n_pairs == 0:
        ptr = np.zeros(n_rows + 1, dtype=np.int32)
        empty = np.zeros(0, dtype=np.int32)
        return ptr, empty, (empty if op_ids is not None else None)
    order = np.argsort(tgt_slots, kind="mergesort")
    t_sorted = tgt_slots[order]
    s_sorted = np.ascontiguousarray(src_slots[order], dtype=np.int32)
    counts = np.bincount(t_sorted, minlength=n_rows)
    ptr = np.zeros(n_rows + 1, dtype=np.int32)
    np.cumsum(counts, out=ptr[1:])
    o_sorted = (
        np.ascontiguousarray(op_ids[order], dtype=np.int32)
        if op_ids is not None
        else None
    )
    return ptr, s_sorted, o_sorted


def _canonicalize_level_pairs(
    dim: int,
    is_high_freq: bool,
    spec: ConeLevelSpec | None,
    src_boxes: np.ndarray,
    tgt_boxes: np.ndarray,
    offsets: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, tuple[int, ...]], ...]
]:
    """Assign cones and canonical operator IDs for admissible pairs at one level."""
    n_pairs = len(src_boxes)
    if n_pairs == 0:
        empty = np.zeros(0, dtype=np.int32)
        return empty, empty, empty, ()

    if not is_high_freq or spec is None:
        # Low-frequency isotropic level: 1 cone per box, key is exact offset tuple
        # Deduplicate offsets cleanly via structured view.
        uniq_off, inv = np.unique(offsets, axis=0, return_inverse=True)
        canon_keys = tuple((0, tuple(int(v) for v in row)) for row in uniq_off)
        return (
            tgt_boxes.astype(np.int32, copy=False),
            src_boxes.astype(np.int32, copy=False),
            inv.astype(np.int32, copy=False),
            canon_keys,
        )

    # High-frequency directional level: assign each pair to a directional cone
    cones = assign_vectors_to_cones(spec, offsets.astype(np.float64))
    n_cones = spec.n_cones
    tgt_slots = (tgt_boxes * n_cones + cones).astype(np.int32)
    src_slots = (src_boxes * n_cones + cones).astype(np.int32)

    # Map (cone, offset) -> exact canonical (canon_cone_idx, g_c^T @ offset)
    canon_cidx = spec.cone_to_canon_idx[cones]  # (n_pairs,)
    rots = spec.cone_rotations[cones]  # (n_pairs, dim, dim)
    # g_c^T @ m = einsum("nji,nj->ni", rots, offsets)
    canon_off = np.einsum("nji,nj->ni", rots, offsets).astype(np.int32)

    combined = np.column_stack([canon_cidx, canon_off])
    uniq_comb, inv = np.unique(combined, axis=0, return_inverse=True)
    canon_keys = tuple(
        (int(row[0]), tuple(int(v) for v in row[1:])) for row in uniq_comb
    )
    return tgt_slots, src_slots, inv.astype(np.int32, copy=False), canon_keys


def build_parabolic_cone_tree(
    dim: int,
    n_levels: int,
    *,
    domain_size: float = 1.0,
    domain_min: np.ndarray | tuple[float, ...] | None = None,
    wavenumber: float = 1.0,
    kh_switch: float = math.pi,
    c_par: float = 1.0 / math.pi,
    cone_refinement_shift: int = 0,
    chunk_parent_pairs: int = 65536,
) -> ParabolicConeTree:
    """Build a 2D or 3D uniform box tree with exact parabolic directional cone lists.

    :arg dim: Spatial dimension (``2`` or ``3``).
    :arg n_levels: Finest leaf level :math:`L_{\\max} \\ge 0`.
    :arg domain_size: Root box side length :math:`D > 0`.
    :arg domain_min: Lower corner coordinates of the domain (defaults to
        ``(-D/2, ..., -D/2)``).
    :arg wavenumber: Effective positive frequency/decay scale
        :math:`k_{\\mathrm{eff}}` (:math:`k` for Helmholtz or :math:`\\kappa`
        for Yukawa).
    :arg kh_switch: High-frequency crossover threshold
        :math:`k H_{\\mathrm{switch}}`.
        Levels with :math:`k H_\\ell \\ge k H_{\\mathrm{switch}}` use directional
        parabolic cones; finer levels use isotropic List-2.
    :arg c_par: Parabolic separation constant in
        :math:`r \\ge \\max(2 H_\\ell, c_{\\mathrm{par}} k H_\\ell^2)`.
    :arg cone_refinement_shift: Optional extra angular refinement added to
        :math:`\\ell_{\\mathrm{hf}}` (default ``0``).
    :arg chunk_parent_pairs: Chunk size for expanding parent non-admissible pairs
        to keep peak memory low on large trees.
    :returns: :class:`ParabolicConeTree` with exact partition-of-unity lists.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if n_levels < 0:
        raise ValueError(f"n_levels must be >= 0, got {n_levels}")
    if domain_size <= 0.0:
        raise ValueError(f"domain_size must be > 0, got {domain_size}")
    if wavenumber <= 0.0:
        raise ValueError(f"wavenumber must be > 0, got {wavenumber}")
    if kh_switch <= 0.0:
        raise ValueError(f"kh_switch must be > 0, got {kh_switch}")
    if c_par <= 0.0:
        raise ValueError(f"c_par must be > 0, got {c_par}")
    if cone_refinement_shift < 0:
        raise ValueError(
            f"cone_refinement_shift must be >= 0, got {cone_refinement_shift}"
        )
    if chunk_parent_pairs <= 0:
        raise ValueError(
            f"chunk_parent_pairs must be > 0, got {chunk_parent_pairs}"
        )

    if domain_min is None:
        dom_min = np.full(dim, -0.5 * domain_size, dtype=np.float64)
    else:
        dom_min = np.array(domain_min, dtype=np.float64, copy=True)
        if dom_min.shape != (dim,):
            raise ValueError(
                f"domain_min must have shape ({dim},), got {dom_min.shape}"
            )
    dom_min = np.ascontiguousarray(dom_min)
    dom_min.setflags(write=False)

    level_box_sizes = tuple(domain_size / (1 << ell) for ell in range(n_levels + 1))
    level_is_hf = tuple((wavenumber * h >= kh_switch) for h in level_box_sizes)
    hf_levels = [ell for ell, flag in enumerate(level_is_hf) if flag]
    switch_level = max(hf_levels) if hf_levels else -1

    cone_specs: list[ConeLevelSpec | None] = []
    # Base refinement at switch_level guarantees theta * kH = O(1) even when
    # the finest leaf box is wider than 2 * kh_switch / k.
    base_hf_shift = (
        max(
            0,
            math.floor(
                math.log2(wavenumber * level_box_sizes[switch_level] / kh_switch)
            ),
        )
        if switch_level >= 0
        else 0
    )
    for ell in range(n_levels + 1):
        if level_is_hf[ell]:
            ell_hf = (switch_level - ell) + base_hf_shift + cone_refinement_shift
            cone_specs.append(build_cone_level_spec(dim, ell_hf))
        else:
            cone_specs.append(None)

    # Recursive top-down pair partition guaranteeing exact partition of unity.
    # Start at root level 0 with single non-admissible pair (0, 0).
    non_adm_src = np.array([0], dtype=np.int32)
    non_adm_tgt = np.array([0], dtype=np.int32)

    level_lists: list[LevelInteractionList] = [
        LevelInteractionList(
            level=0,
            is_high_freq=level_is_hf[0],
            n_boxes=1,
            n_cones=cone_specs[0].n_cones if cone_specs[0] is not None else 1,
            n_pairs=0,
            n_canon_ops=0,
            tgt_ptr=np.zeros(
                (cone_specs[0].n_cones if cone_specs[0] is not None else 1) + 1,
                dtype=np.int32,
            ),
            src_slot=np.zeros(0, dtype=np.int32),
            op_id=np.zeros(0, dtype=np.int32),
            canon_keys=(),
        )
    ]

    n_ch = 1 << dim
    # Precompute child local offsets (0/1)^dim
    if dim == 2:
        ch_off = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)
    else:
        ch_off = np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            dtype=np.int32,
        )

    for ell in range(1, n_levels + 1):
        n1d_p = 1 << (ell - 1)
        n1d_c = 1 << ell
        n_boxes_c = n1d_c**dim
        h_ell = level_box_sizes[ell]
        is_hf = level_is_hf[ell]
        spec = cone_specs[ell]
        r_par_grid_sq = (c_par * wavenumber * h_ell) ** 2 if is_hf else 0.0

        adm_src_chunks: list[np.ndarray] = []
        adm_tgt_chunks: list[np.ndarray] = []
        adm_off_chunks: list[np.ndarray] = []
        next_na_src_chunks: list[np.ndarray] = []
        next_na_tgt_chunks: list[np.ndarray] = []

        n_parent_pairs = len(non_adm_src)
        for start in range(0, n_parent_pairs, chunk_parent_pairs):
            end = min(start + chunk_parent_pairs, n_parent_pairs)
            ps = non_adm_src[start:end]
            pt = non_adm_tgt[start:end]
            k_chunk = end - start

            # Decode parent grid coords
            if dim == 2:
                ps_g = np.column_stack([ps // n1d_p, ps % n1d_p])
                pt_g = np.column_stack([pt // n1d_p, pt % n1d_p])
            else:
                n2d_p = n1d_p * n1d_p
                ps_g = np.column_stack(
                    [ps // n2d_p, (ps % n2d_p) // n1d_p, ps % n1d_p]
                )
                pt_g = np.column_stack(
                    [pt // n2d_p, (pt % n2d_p) // n1d_p, pt % n1d_p]
                )

            # Expand to all n_ch x n_ch child pairs: shape (k_chunk, n_ch, n_ch, dim)
            cs_g = 2 * ps_g[:, None, :] + ch_off[None, :, :]  # (k_chunk, n_ch, dim)
            ct_g = 2 * pt_g[:, None, :] + ch_off[None, :, :]  # (k_chunk, n_ch, dim)

            # Flatten (k_chunk, n_ch_s, n_ch_t)
            cs_exp = np.broadcast_to(
                cs_g[:, :, None, :], (k_chunk, n_ch, n_ch, dim)
            ).reshape(-1, dim)
            ct_exp = np.broadcast_to(
                ct_g[:, None, :, :], (k_chunk, n_ch, n_ch, dim)
            ).reshape(-1, dim)

            off_exp = ct_exp - cs_exp  # integer offset m = g_t - g_s
            linf = np.max(np.abs(off_exp), axis=1)
            if is_hf:
                l2_sq = np.sum(off_exp.astype(np.float64) ** 2, axis=1)
                adm_mask = (linf >= 2) & (l2_sq >= r_par_grid_sq - 1e-12)
            else:
                adm_mask = linf >= 2

            if dim == 2:
                cs_id = (cs_exp[:, 0] * n1d_c + cs_exp[:, 1]).astype(np.int32)
                ct_id = (ct_exp[:, 0] * n1d_c + ct_exp[:, 1]).astype(np.int32)
            else:
                cs_id = (
                    (cs_exp[:, 0] * n1d_c + cs_exp[:, 1]) * n1d_c + cs_exp[:, 2]
                ).astype(np.int32)
                ct_id = (
                    (ct_exp[:, 0] * n1d_c + ct_exp[:, 1]) * n1d_c + ct_exp[:, 2]
                ).astype(np.int32)

            if np.any(adm_mask):
                adm_src_chunks.append(cs_id[adm_mask])
                adm_tgt_chunks.append(ct_id[adm_mask])
                adm_off_chunks.append(off_exp[adm_mask].astype(np.int32))
            na_mask = ~adm_mask
            if np.any(na_mask):
                next_na_src_chunks.append(cs_id[na_mask])
                next_na_tgt_chunks.append(ct_id[na_mask])

        if adm_src_chunks:
            adm_src = np.concatenate(adm_src_chunks)
            adm_tgt = np.concatenate(adm_tgt_chunks)
            adm_off = np.concatenate(adm_off_chunks, axis=0)
        else:
            adm_src = np.zeros(0, dtype=np.int32)
            adm_tgt = np.zeros(0, dtype=np.int32)
            adm_off = np.zeros((0, dim), dtype=np.int32)

        non_adm_src = (
            np.concatenate(next_na_src_chunks)
            if next_na_src_chunks
            else np.zeros(0, dtype=np.int32)
        )
        non_adm_tgt = (
            np.concatenate(next_na_tgt_chunks)
            if next_na_tgt_chunks
            else np.zeros(0, dtype=np.int32)
        )

        tgt_slots, src_slots, op_ids, canon_keys = _canonicalize_level_pairs(
            dim, is_hf, spec, adm_src, adm_tgt, adm_off
        )
        n_cones = spec.n_cones if spec is not None else 1
        ptr, s_csr, o_csr = _pack_csr_pairs(
            n_boxes_c * n_cones, tgt_slots, src_slots, op_ids
        )
        assert o_csr is not None
        level_lists.append(
            LevelInteractionList(
                level=ell,
                is_high_freq=is_hf,
                n_boxes=n_boxes_c,
                n_cones=n_cones,
                n_pairs=len(s_csr),
                n_canon_ops=len(canon_keys),
                tgt_ptr=ptr,
                src_slot=s_csr,
                op_id=o_csr,
                canon_keys=canon_keys,
            )
        )

    # Remaining non-admissible leaf pairs form List-1!
    n_leaves = (1 << n_levels) ** dim
    list1_ptr, list1_src, _ = _pack_csr_pairs(n_leaves, non_adm_tgt, non_adm_src)

    return ParabolicConeTree(
        dim=dim,
        n_levels=n_levels,
        domain_size=float(domain_size),
        domain_min=dom_min,
        wavenumber=float(wavenumber),
        kh_switch=float(kh_switch),
        c_par=float(c_par),
        cone_refinement_shift=cone_refinement_shift,
        level_box_sizes=level_box_sizes,
        level_is_high_freq=level_is_hf,
        switch_level=switch_level,
        cone_specs=tuple(cone_specs),
        level_lists=tuple(level_lists),
        list1_tgt_ptr=list1_ptr,
        list1_src_box=list1_src,
    )
