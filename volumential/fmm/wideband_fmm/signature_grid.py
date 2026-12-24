# SPDX-License-Identifier: MIT
"""Spherical (:math:`S^2`) / circular (:math:`S^1`) grids and 15-radius tables.

Implements the geometric and spectral foundations of the Wave-14c symbolic
wideband FMM:

1. **Octant-symmetric quadrature grids** (:class:`SignatureGrid`):

   - **3D** (:math:`S^2`): Gauss--Legendre nodes in
     :math:`\\cos\\theta \\in [-1, 1]` (even :math:`N_\\theta = 2 P` for exact
     equatorial symmetry
     :math:`\\cos\\theta_{N_\\theta - 1 - i} = -\\cos\\theta_i`) crossed with
     midpoint-equispaced azimuth
     :math:`\\phi_m = 2\\pi (m + \\tfrac{1}{2}) / N_\\phi`
     (:math:`N_\\phi = 4 Q` divisible by 8 so all 8 octants of :math:`S^2` share
     identical :math:`(|s_x|, |s_y|, |s_z|)` magnitudes and exact antipodal
     meridian pairing :math:`\\phi \\leftrightarrow \\phi + \\pi`).
   - **2D** (:math:`S^1`): midpoint-equispaced circle nodes
     :math:`\\phi_m = 2\\pi (m + \\tfrac{1}{2}) / N_\\phi` (:math:`N_\\phi`
     divisible by 4 for exact 4-quadrant symmetry).

2. **Canonical List-2 cousin radius compression** (:class:`CanonicalList2Table`):

   - In 3D, all uniform List-2 cousin offsets
     :math:`\\mathbf{d} \\in \\{-3, \\dots, 3\\}^3 \\setminus \\{-1, 0, 1\\}^3`
     (189 per child; 316 distinct offsets across all 8 child positions) collapse
     onto **exactly 15 unique squared radii**
     :math:`r^2 / H^2 \\in \\{4,5,6,8,9,10,11,12,13,14,17,18,19,22,27\\}`.
   - In 2D, all uniform List-2 cousin offsets (27 per child; 40 distinct across
     all 4 child positions) collapse onto **exactly 7 unique squared radii**
     :math:`r^2 / H^2 \\in \\{4, 5, 8, 9, 10, 13, 18\\}`.

3. **L1-resident Hankel coefficient tables** (:class:`RokhlinCoefficientTable`):

   - Stores only :math:`c_\\ell(r_q) = i^\\ell (2\\ell + 1) h_\\ell^{(1)}(k r_q)`
     in 3D (shape ``(15, L + 1)``, ``24.2 KB`` at ``L = 100`` vs ``60.5 MB``
     for a 189-cousin dense :math:`T_L` table) and
     :math:`c_n(r_q) = (2 - \\delta_{n0}) i^n H_n^{(1)}(k r_q)` in 2D
     (shape ``(7, L + 1)``), along with exact Clenshaw recurrence arrays
     ``(a_rev, d_rev)`` for unified 3D Legendre and 2D Chebyshev synthesis.

4. **Conditioning-aware Rokhlin bandwidth selection**
   (:func:`select_rokhlin_bandwidth`): guarantees backward-stable Clenshaw
   evaluation with optional strict sub-turning-point enforcement
   (:math:`L < 2 k H`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special


#: Exact 15 unique squared radii ``r^2 / H^2`` for 3D List-2 cousin offsets.
CANONICAL_3D_LIST2_R2: tuple[int, ...] = (
    4,
    5,
    6,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    17,
    18,
    19,
    22,
    27,
)

#: Exact 7 unique squared radii ``r^2 / H^2`` for 2D List-2 cousin offsets.
CANONICAL_2D_LIST2_R2: tuple[int, ...] = (
    4,
    5,
    8,
    9,
    10,
    13,
    18,
)

#: Standard single-child List-2 cousin count per dimension (27 in 2D, 189 in 3D).
CLASSICAL_LIST2_COUSIN_COUNT: dict[int, int] = {
    2: 27,
    3: 189,
}

#: SIMD lane block size matching ``_native_c`` AVX-512 strip-mined kernels.
SIMD_BLOCK_LANES: int = 64


@dataclass(frozen=True)
class SignatureGrid:
    """Octant-symmetric spherical (:math:`S^2`) or circular (:math:`S^1`) grid.

    All direction arrays are stored in flattened ``(n_dir,)`` order with
    ``n_dir = n_theta * n_phi`` in 3D (row-major ``(n_theta, n_phi)``) and
    ``n_dir = n_phi`` in 2D.  The padded lane count ``n_dir_padded`` is the
    smallest multiple of :data:`SIMD_BLOCK_LANES` (64) at least ``n_dir`` so
    SIMD-blocked kernels execute zero scalar tails.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar bandwidth: Rokhlin truncation order :math:`L`.
    :ivar oversample_theta: Polar oversampling factor :math:`\\beta \\ge 1`.
    :ivar n_theta: Number of polar nodes (:math:`1` in 2D; even :math:`2 P` in 3D).
    :ivar n_phi: Number of azimuthal nodes (divisible by 4 in 2D, by 8 in 3D).
    :ivar n_dir: Active number of quadrature nodes on :math:`S^{d-1}`.
    :ivar n_dir_padded: Padded node count (multiple of :data:`SIMD_BLOCK_LANES`).
    :ivar n_blk: Number of 64-lane SIMD blocks (``n_dir_padded // 64``).
    :ivar cos_theta: Polar cosines ``(n_theta,)`` in descending order ``(1 -> -1)``.
    :ivar sin_theta: Polar sines ``(n_theta,)`` (positive on ``(0, pi)``).
    :ivar theta: Polar angles ``(n_theta,)`` in ascending order ``(0 -> pi)``.
    :ivar w_theta: Polar Gauss--Legendre weights ``(n_theta,)`` (``[1.0]`` in 2D).
    :ivar phi: Midpoint-equispaced azimuths ``(n_phi,)`` in ``(0, 2*pi)``.
    :ivar w_phi: Uniform azimuthal weight :math:`2\\pi / N_\\phi`.
    :ivar sx: Unit-sphere :math:`x`-coordinates ``(n_dir,)``.
    :ivar sy: Unit-sphere :math:`y`-coordinates ``(n_dir,)``.
    :ivar sz: Unit-sphere :math:`z`-coordinates ``(n_dir,)`` (zeros in 2D).
    :ivar weights: Quadrature weights ``(n_dir,)`` summing to :math:`4\\pi` (3D)
        or :math:`2\\pi` (2D).
    :ivar sx_pad: Padded ``(n_blk, 64)`` array of :math:`s_x`.
    :ivar sy_pad: Padded ``(n_blk, 64)`` array of :math:`s_y`.
    :ivar sz_pad: Padded ``(n_blk, 64)`` array of :math:`s_z`.
    :ivar e_theta: Orthonormal polar tangent vectors ``(n_dir, 3)`` (3D only;
        zeros in 2D).
    :ivar e_phi: Orthonormal azimuthal tangent vectors ``(n_dir, 3)`` (3D) or
        ``(n_dir, 2)`` padded to 3D with ``z = 0``.
    """

    dim: int
    bandwidth: int
    oversample_theta: float
    n_theta: int
    n_phi: int
    n_dir: int
    n_dir_padded: int
    n_blk: int
    cos_theta: np.ndarray
    sin_theta: np.ndarray
    theta: np.ndarray
    w_theta: np.ndarray
    phi: np.ndarray
    w_phi: float
    sx: np.ndarray
    sy: np.ndarray
    sz: np.ndarray
    weights: np.ndarray
    sx_pad: np.ndarray
    sy_pad: np.ndarray
    sz_pad: np.ndarray
    e_theta: np.ndarray
    e_phi: np.ndarray


@dataclass(frozen=True)
class CanonicalList2Table:
    """Canonical List-2 cousin offset classification and unique-radius map.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar offsets: Integer cousin offsets ``(n_offsets, dim)`` in
        :math:`\\{-3, \\dots, 3\\}^d \\setminus \\{-1, 0, 1\\}^d`.
    :ivar unique_r2: Sorted unique squared integer radii ``(n_radii,)``
        (15 entries in 3D, 7 in 2D).
    :ivar offset_to_radius_id: Mapping ``(n_offsets,)`` from each cousin offset
        to its index in ``unique_r2``.
    :ivar unit_dirs: Unit offset directions ``(n_offsets, 3)`` (``z = 0`` in 2D).
    :ivar offset_lookup: Dict mapping integer offset tuple to cousin index.
    """

    dim: int
    offsets: np.ndarray
    unique_r2: np.ndarray
    offset_to_radius_id: np.ndarray
    unit_dirs: np.ndarray
    offset_lookup: dict[tuple[int, ...], int]


@dataclass(frozen=True)
class RokhlinCoefficientTable:
    """L1-resident unique-radius Hankel & Clenshaw coefficient table.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar wavenumber: Positive wavenumber :math:`k`.
    :ivar box_size: Box side length :math:`H`.
    :ivar bandwidth: Truncation order :math:`L` (``n_ell = L + 1`` terms).
    :ivar unique_r2: Unique integer squared radii ``(n_radii,)``.
    :ivar radii: Physical radii :math:`r_q = H \\sqrt{r_q^2}` of shape
        ``(n_radii,)``.
    :ivar c_ell: Hankel coefficients ``(n_radii, L + 1)`` (``complex128``),
        ascending in :math:`\\ell = 0, \\dots, L`.
    :ivar c_rev_re: Reversed real parts ``(n_radii, L + 1)`` (``float64``)
        ordered :math:`\\ell = L, L - 1, \\dots, 0` for forward Clenshaw loops.
    :ivar c_rev_im: Reversed imaginary parts ``(n_radii, L + 1)`` (``float64``).
    :ivar a_rev: Clenshaw :math:`\\mu`-multiplier coefficients ``(L + 1,)``
        ordered :math:`\\ell = L, \\dots, 0`.
    :ivar d_rev: Clenshaw :math:`b_{k+2}`-subtractor coefficients ``(L + 1,)``
        ordered :math:`\\ell = L, \\dots, 0`.
    :ivar max_hankel_ratio: Maximum :math:`|h_\\ell^{(1)}(2 k H)| / |h_0^{(1)}(2 k
        H)|`
        (3D) or :math:`|H_n^{(1)}(2 k H)| / |H_0^{(1)}(2 k H)|` (2D) across
        :math:`0 \\le \\ell \\le L`, measuring Clenshaw conditioning.
    :ivar table_bytes: Byte footprint of the L1-resident ``c_ell`` table
        (``n_radii * (L + 1) * 16``).
    """

    dim: int
    wavenumber: float
    box_size: float
    bandwidth: int
    unique_r2: np.ndarray
    radii: np.ndarray
    c_ell: np.ndarray
    c_rev_re: np.ndarray
    c_rev_im: np.ndarray
    a_rev: np.ndarray
    d_rev: np.ndarray
    max_hankel_ratio: float
    table_bytes: int


def spherical_hankel1(ell: np.ndarray | int, z: float | np.ndarray) -> np.ndarray:
    """Evaluate spherical Hankel function of the first kind :math:`h_\\ell^{(1)}(z)`.

    Computes :math:`h_\\ell^{(1)}(z) = j_\\ell(z) + i y_\\ell(z)` using
    :func:`scipy.special.spherical_jn` and :func:`scipy.special.spherical_yn`.
    """
    return np.asarray(
        special.spherical_jn(ell, z) + 1j * special.spherical_yn(ell, z),
        dtype=np.complex128,
    )


def select_rokhlin_bandwidth(
    k_h: float,
    tol: float = 1e-6,
    *,
    dim: int = 3,
    strict_below_turning_point: bool = False,
    max_hankel_growth: float = 1e3,
    extra_pad: int = 0,
) -> int:
    """Select Rokhlin diagonal truncation order :math:`L` for electrical size
    :math:`k H`.

    Combines the Chew / Cheng--Greengard--Rokhlin excess-bandwidth formula
    :math:`L = \\lceil k D_{\\mathrm{box}} + 1.8 d_0^{2/3} (k
    D_{\\mathrm{box}})^{1/3} \\rceil`
    (with :math:`D_{\\mathrm{box}} = \\sqrt{d} H` and :math:`d_0 =
    -\\log_{10}(\\mathrm{tol})`)
    with an explicit spherical/cylindrical Hankel conditioning guard at the
    minimum List-2 separation :math:`k r_{\\min} = 2 k H`.

    When ``strict_below_turning_point=True``, enforces :math:`L < 2 k H`
    strictly so every Hankel term sits below its turning point
    :math:`\\ell < k r` with :math:`\\kappa = O(1)`.

    :param k_h: Electrical box size :math:`k H > 0`.
    :param tol: Target relative accuracy tolerance in ``(1e-14, 1e-1)``.
    :param dim: Spatial dimension (``2`` or ``3``).
    :param strict_below_turning_point: If ``True``, strictly enforce
        :math:`L \\le \\lfloor 2 k H \\rfloor - 1` (requiring :math:`2 k H > 2`).
    :param max_hankel_growth: Maximum allowed ratio
        :math:`|h_L^{(1)}(2 k H)| / |h_0^{(1)}(2 k H)|` in fp64 Clenshaw
        synthesis (default ``1e5``, retaining at least 11 digits of stability).
    :param extra_pad: Optional non-negative extra modes (e.g., ``+1`` or ``+2``
        for tangential or derivative lifts).
    :returns: Selected integer truncation order :math:`L \\ge 2`.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if k_h <= 0.0:
        raise ValueError(f"k_h must be positive, got {k_h}")
    if not (0.0 < tol < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol}")

    d0 = max(1.0, -math.log10(tol))
    kd = math.sqrt(float(dim)) * float(k_h)
    ell_chew = math.ceil(kd + 1.8 * (d0 ** (2.0 / 3.0)) * (kd ** (1.0 / 3.0)))
    ell = max(2, ell_chew + max(0, extra_pad))

    z_min = 2.0 * float(k_h)
    if strict_below_turning_point:
        ell_tp = max(2, math.floor(z_min) - 1)
        ell = min(ell, ell_tp)

    # Conditioning guard against low-frequency Hankel blow-up at r_min = 2*H.
    if dim == 3:
        h0 = abs(complex(spherical_hankel1(0, z_min)))
        while ell > 2:
            hl = abs(complex(spherical_hankel1(ell, z_min)))
            if math.isfinite(hl) and (hl / max(h0, 1e-300)) <= max_hankel_growth:
                break
            ell -= 1
    else:
        h0 = abs(complex(special.hankel1(0, z_min)))
        while ell > 2:
            hl = abs(complex(special.hankel1(ell, z_min)))
            if math.isfinite(hl) and (hl / max(h0, 1e-300)) <= max_hankel_growth:
                break
            ell -= 1

    return int(ell)


def build_signature_grid(
    bandwidth: int,
    *,
    dim: int = 3,
    oversample_theta: float = 1.3,
    n_theta: int | None = None,
    n_phi: int | None = None,
) -> SignatureGrid:
    """Construct an octant-symmetric :math:`S^2` (3D) or :math:`S^1` (2D) grid.

    :param bandwidth: Rokhlin truncation order :math:`L \\ge 1`.
    :param dim: Spatial dimension (``2`` or ``3``).
    :param oversample_theta: Polar oversampling factor :math:`\\beta \\ge 1.0`
        used when ``n_theta`` is not supplied (default ``1.3``).
    :param n_theta: Optional explicit polar node count (rounded up to even in 3D).
    :param n_phi: Optional explicit azimuthal node count (rounded up to a
        multiple of 8 in 3D or 4 in 2D).
    :returns: Frozen :class:`SignatureGrid` instance.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if bandwidth < 1:
        raise ValueError(f"bandwidth must be >= 1, got {bandwidth}")
    if oversample_theta < 1.0:
        raise ValueError(f"oversample_theta must be >= 1.0, got {oversample_theta}")

    if dim == 2:
        nth = 1
        if n_phi is None:
            nph = max(8, math.ceil(2.0 * oversample_theta * (bandwidth + 1)))
        else:
            nph = max(4, int(n_phi))
        if nph % 4 != 0:
            nph += 4 - (nph % 4)

        phi = (np.arange(nph, dtype=np.float64) + 0.5) * (2.0 * math.pi / nph)
        w_phi = 2.0 * math.pi / nph
        cos_th = np.array([0.0], dtype=np.float64)
        sin_th = np.array([1.0], dtype=np.float64)
        theta = np.array([0.5 * math.pi], dtype=np.float64)
        w_th = np.array([1.0], dtype=np.float64)
        sx = np.cos(phi)
        sy = np.sin(phi)
        sz = np.zeros_like(phi)
        weights = np.full(nph, w_phi, dtype=np.float64)
        e_theta = np.zeros((nph, 3), dtype=np.float64)
        e_phi = np.column_stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)])
    else:
        if n_theta is None:
            nth = max(4, math.ceil(oversample_theta * (bandwidth + 1)))
        else:
            nth = max(2, int(n_theta))
        if nth % 2 != 0:
            nth += 1

        nph = max(8, 2 * nth) if n_phi is None else max(8, int(n_phi))
        if nph % 8 != 0:
            nph += 8 - (nph % 8)

        x_gl, w_gl = np.polynomial.legendre.leggauss(nth)
        # Ascending theta in (0, pi) corresponds to descending cos(theta) in (1, -1).
        cos_th = np.ascontiguousarray(x_gl[::-1], dtype=np.float64)
        w_th = np.ascontiguousarray(w_gl[::-1], dtype=np.float64)
        sin_th = np.sqrt(np.maximum(0.0, 1.0 - cos_th * cos_th))
        theta = np.arccos(np.clip(cos_th, -1.0, 1.0))

        phi = (np.arange(nph, dtype=np.float64) + 0.5) * (2.0 * math.pi / nph)
        w_phi = 2.0 * math.pi / nph
        cos_ph = np.cos(phi)
        sin_ph = np.sin(phi)

        sx = np.ascontiguousarray((sin_th[:, None] * cos_ph[None, :]).ravel())
        sy = np.ascontiguousarray((sin_th[:, None] * sin_ph[None, :]).ravel())
        sz = np.ascontiguousarray(
            np.broadcast_to(cos_th[:, None], (nth, nph)).ravel()
        )
        weights = np.ascontiguousarray(
            np.broadcast_to((w_th * w_phi)[:, None], (nth, nph)).ravel()
        )

        etx = (cos_th[:, None] * cos_ph[None, :]).ravel()
        ety = (cos_th[:, None] * sin_ph[None, :]).ravel()
        etz = np.broadcast_to((-sin_th)[:, None], (nth, nph)).ravel()
        epx = np.broadcast_to((-sin_ph)[None, :], (nth, nph)).ravel()
        epy = np.broadcast_to(cos_ph[None, :], (nth, nph)).ravel()
        epz = np.zeros_like(epx)
        e_theta = np.ascontiguousarray(np.column_stack([etx, ety, etz]))
        e_phi = np.ascontiguousarray(np.column_stack([epx, epy, epz]))

    n_dir = int(sx.shape[0])
    n_blk = (n_dir + SIMD_BLOCK_LANES - 1) // SIMD_BLOCK_LANES
    n_dir_padded = n_blk * SIMD_BLOCK_LANES

    sx_pad = np.zeros((n_blk, SIMD_BLOCK_LANES), dtype=np.float64)
    sy_pad = np.zeros((n_blk, SIMD_BLOCK_LANES), dtype=np.float64)
    sz_pad = np.zeros((n_blk, SIMD_BLOCK_LANES), dtype=np.float64)
    sx_pad.ravel()[:n_dir] = sx
    sy_pad.ravel()[:n_dir] = sy
    sz_pad.ravel()[:n_dir] = sz

    return SignatureGrid(
        dim=dim,
        bandwidth=int(bandwidth),
        oversample_theta=float(oversample_theta),
        n_theta=nth,
        n_phi=nph,
        n_dir=n_dir,
        n_dir_padded=n_dir_padded,
        n_blk=n_blk,
        cos_theta=cos_th,
        sin_theta=sin_th,
        theta=theta,
        w_theta=w_th,
        phi=phi,
        w_phi=w_phi,
        sx=sx,
        sy=sy,
        sz=sz,
        weights=weights,
        sx_pad=sx_pad,
        sy_pad=sy_pad,
        sz_pad=sz_pad,
        e_theta=e_theta,
        e_phi=e_phi,
    )


def build_canonical_list2_table(dim: int = 3) -> CanonicalList2Table:
    """Enumerate all List-2 integer cousin offsets and map them to unique radii.

    In 3D, enumerates all 316 distinct cousin vectors in
    :math:`\\{-3, \\dots, 3\\}^3 \\setminus \\{-1, 0, 1\\}^3` (covering every
    child's 189 List-2 cousins) and maps them to the exact **15** unique
    squared radii :data:`CANONICAL_3D_LIST2_R2`.

    In 2D, enumerates all 40 distinct cousin vectors in
    :math:`\\{-3, \\dots, 3\\}^2 \\setminus \\{-1, 0, 1\\}^2` (covering every
    child's 27 List-2 cousins) and maps them to the exact **7** unique
    squared radii :data:`CANONICAL_2D_LIST2_R2`.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")

    offsets_list: list[tuple[int, ...]] = []
    if dim == 2:
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if max(abs(dx), abs(dy)) >= 2:
                    offsets_list.append((dx, dy))
        expected_r2 = CANONICAL_2D_LIST2_R2
    else:
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                for dz in range(-3, 4):
                    if max(abs(dx), abs(dy), abs(dz)) >= 2:
                        offsets_list.append((dx, dy, dz))
        expected_r2 = CANONICAL_3D_LIST2_R2

    offsets = np.asarray(offsets_list, dtype=np.int32)
    r2_vals = np.sum(offsets * offsets, axis=1)
    unique_r2 = np.unique(r2_vals)
    assert tuple(int(v) for v in unique_r2) == expected_r2

    r2_to_id = {int(v): idx for idx, v in enumerate(unique_r2)}
    offset_to_radius_id = np.asarray(
        [r2_to_id[int(v)] for v in r2_vals], dtype=np.int32
    )

    norms = np.sqrt(r2_vals.astype(np.float64))
    unit_dirs = np.zeros((offsets.shape[0], 3), dtype=np.float64)
    unit_dirs[:, :dim] = offsets.astype(np.float64) / norms[:, None]

    offset_lookup = {
        tuple(int(x) for x in row): idx for idx, row in enumerate(offsets)
    }

    return CanonicalList2Table(
        dim=dim,
        offsets=offsets,
        unique_r2=unique_r2.astype(np.int32),
        offset_to_radius_id=offset_to_radius_id,
        unit_dirs=unit_dirs,
        offset_lookup=offset_lookup,
    )


def build_rokhlin_coefficient_table(
    wavenumber: float,
    box_size: float,
    bandwidth: int,
    *,
    dim: int = 3,
    unique_r2: np.ndarray | None = None,
) -> RokhlinCoefficientTable:
    """Build the L1-resident unique-radius Hankel & Clenshaw coefficient table.

    * **3D**: :math:`c_\\ell(r) = i^\\ell (2\\ell + 1) h_\\ell^{(1)}(k r)` with
      Legendre Clenshaw recurrence
      :math:`b_k = c_k + \\frac{2k + 1}{k + 1} \\mu b_{k+1} - \\frac{k + 1}{k + 2}
      b_{k+2}`.
    * **2D**: :math:`c_0(r) = H_0^{(1)}(k r)` and
      :math:`c_n(r) = 2 i^n H_n^{(1)}(k r)` (:math:`n \\ge 1`) with Chebyshev
      Clenshaw recurrence
      :math:`b_k = c_k + a_k \\mu b_{k+1} - b_{k+2}` where :math:`a_k = 2` for
      :math:`k \\ge 1` and :math:`a_0 = 1`.

    :param wavenumber: Positive wavenumber :math:`k`.
    :param box_size: Box side length :math:`H`.
    :param bandwidth: Truncation order :math:`L \\ge 1`.
    :param dim: Spatial dimension (``2`` or ``3``).
    :param unique_r2: Optional custom sorted array of squared integer radii;
        defaults to the canonical 15 (3D) or 7 (2D) List-2 squared radii.
    :returns: Frozen :class:`RokhlinCoefficientTable`.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if wavenumber <= 0.0:
        raise ValueError(f"wavenumber must be positive, got {wavenumber}")
    if box_size <= 0.0:
        raise ValueError(f"box_size must be positive, got {box_size}")
    if bandwidth < 1:
        raise ValueError(f"bandwidth must be >= 1, got {bandwidth}")

    if unique_r2 is None:
        r2_arr = np.asarray(
            CANONICAL_3D_LIST2_R2 if dim == 3 else CANONICAL_2D_LIST2_R2,
            dtype=np.int32,
        )
    else:
        r2_arr = np.asarray(unique_r2, dtype=np.int32)

    radii = box_size * np.sqrt(r2_arr.astype(np.float64))
    n_rad = int(r2_arr.shape[0])
    n_ell = int(bandwidth) + 1
    ells = np.arange(n_ell, dtype=np.int64)
    i_pow = np.asarray(1j ** (ells % 4), dtype=np.complex128)

    c_ell = np.empty((n_rad, n_ell), dtype=np.complex128)
    if dim == 3:
        weights = (2 * ells + 1).astype(np.float64) * i_pow
        for q, r_val in enumerate(radii):
            c_ell[q, :] = weights * spherical_hankel1(ells, wavenumber * r_val)
        # Legendre Clenshaw coefficients for k = 0..L
        k_f = ells.astype(np.float64)
        a_k = (2.0 * k_f + 1.0) / (k_f + 1.0)
        d_k = (k_f + 1.0) / (k_f + 2.0)
        # Conditioning ratio at minimum radius r_min = 2*H
        h_min = np.abs(spherical_hankel1(ells, wavenumber * 2.0 * box_size))
        max_ratio = float(np.max(h_min) / max(float(h_min[0]), 1e-300))
    else:
        weights = np.where(ells == 0, 1.0, 2.0) * i_pow
        for q, r_val in enumerate(radii):
            c_ell[q, :] = weights * special.hankel1(ells, wavenumber * r_val)
        # Chebyshev Clenshaw coefficients: a_0 = 1, a_k = 2 (k >= 1); d_k = 1
        a_k = np.where(ells == 0, 1.0, 2.0)
        d_k = np.ones(n_ell, dtype=np.float64)
        h_min = np.abs(special.hankel1(ells, wavenumber * 2.0 * box_size))
        max_ratio = float(np.max(h_min) / max(float(h_min[0]), 1e-300))

    c_rev = c_ell[:, ::-1]
    c_rev_re = np.ascontiguousarray(np.real(c_rev), dtype=np.float64)
    c_rev_im = np.ascontiguousarray(np.imag(c_rev), dtype=np.float64)
    a_rev = np.ascontiguousarray(a_k[::-1], dtype=np.float64)
    d_rev = np.ascontiguousarray(d_k[::-1], dtype=np.float64)
    table_bytes = int(c_ell.size * 16)

    return RokhlinCoefficientTable(
        dim=dim,
        wavenumber=float(wavenumber),
        box_size=float(box_size),
        bandwidth=int(bandwidth),
        unique_r2=r2_arr,
        radii=radii,
        c_ell=c_ell,
        c_rev_re=c_rev_re,
        c_rev_im=c_rev_im,
        a_rev=a_rev,
        d_rev=d_rev,
        max_hankel_ratio=max_ratio,
        table_bytes=table_bytes,
    )


def table_compression_metrics(
    grid: SignatureGrid,
    coeff_table: RokhlinCoefficientTable,
    *,
    n_active_cousins: int | None = None,
) -> dict[str, float | int]:
    """Compute exact L1-resident vs classical dense :math:`T_L` memory metrics.

    Reports both the classical single-child List-2 footprint (189 cousins in 3D,
    27 in 2D) and the full active-cousin footprint (up to 316 in 3D, 40 in 2D).
    """
    n_classical = CLASSICAL_LIST2_COUSIN_COUNT[grid.dim]
    n_active = (
        n_classical if n_active_cousins is None else max(1, int(n_active_cousins))
    )
    clenshaw_bytes = int(coeff_table.table_bytes)
    dense_classical_bytes = int(n_classical * grid.n_dir * 16)
    dense_active_bytes = int(n_active * grid.n_dir * 16)
    return {
        "dim": grid.dim,
        "bandwidth": grid.bandwidth,
        "n_dir": grid.n_dir,
        "n_radii": int(coeff_table.unique_r2.shape[0]),
        "n_classical_cousins": n_classical,
        "n_active_cousins": n_active,
        "clenshaw_table_bytes": clenshaw_bytes,
        "dense_classical_table_bytes": dense_classical_bytes,
        "dense_active_table_bytes": dense_active_bytes,
        "compression_ratio_classical": float(dense_classical_bytes / clenshaw_bytes),
        "compression_ratio_active": float(dense_active_bytes / clenshaw_bytes),
        "max_hankel_ratio": coeff_table.max_hankel_ratio,
    }


__all__ = [
    "CANONICAL_2D_LIST2_R2",
    "CANONICAL_3D_LIST2_R2",
    "CLASSICAL_LIST2_COUSIN_COUNT",
    "SIMD_BLOCK_LANES",
    "CanonicalList2Table",
    "RokhlinCoefficientTable",
    "SignatureGrid",
    "build_canonical_list2_table",
    "build_rokhlin_coefficient_table",
    "build_signature_grid",
    "select_rokhlin_bandwidth",
    "spherical_hankel1",
    "table_compression_metrics",
]
