# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP 3D wideband Helmholtz FMM (low- to high-frequency).

Provides a self-contained, pure-host 3D Helmholtz fast multipole method
(:class:`WidebandHelmholtz3DFMM` and :func:`wideband_helmholtz_3d_fmm`)
spanning seamlessly from deep sub-wavelength clusters (:math:`k D \\ll 1`)
to high-frequency multi-wavelength regimes (:math:`k D \\ge 128+`):

1. **Adaptive 3D Octree & Exact Four-List Decomposition**:
   Builds a sparse pointerless adaptive 3D octree and exact
   Carrier--Greengard--Rokhlin interaction lists (List 1 near-field P2P,
   List 2 same-level M2L, List 3 finer-to-coarser M2P, and List 4
   coarser-to-finer P2L) directly in compiled C99 for both uniform and
   adaptive 3D point clouds (``sources == targets`` and
   ``sources != targets``), with leaf-contiguous Structure-of-Arrays (SoA)
   particle buffers.
2. **Low- and Mid-Frequency Regime (:math:`k h < k h_{\\mathrm{cross}}`)**:
   Uses double-factorial scaled spherical harmonics
   :math:`\\widetilde{M}_n^m, \\widetilde{L}_n^m` (completely immune to
   underflow/overflow down to :math:`k h \\to 0^+`), singularity-free
   Cartesian modal derivative operators for dipoles and gradients
   (``pg = 1, 2``), Wigner point-and-shoot coaxial M2M/L2L, and a
   streaming 6-cone propagating-plus-evanescent Sommerfeld plane-wave
   diagonal M2L operator that processes one axis pair (:math:`\\pm z`,
   :math:`\\pm y`, :math:`\\pm x`) at a time to keep peak memory small.
3. **High-Frequency Regime (:math:`k h \\ge k h_{\\mathrm{cross}}`)**:
   Uses Rokhlin's diagonalized 3D spherical far-field signature
   representation sampled on Gauss--Legendre polar (:math:`N_\\theta`)
   :math:`\\times` 5-smooth equispaced azimuthal (:math:`N_\\phi`) grids
   with compiled C99+OpenMP mixed-radix 2/3/4/5 Stockham azimuthal FFTs
   and equatorial-symmetric exact Legendre polar interpolation/anterpolation
   for M2M/L2L, plus zero-table L1-resident Clenshaw :math:`T_L` diagonal
   M2L from a 15-radius spherical Hankel table.
4. **Seamless Exact Low-to-High Crossover & Level-by-Level Streaming**:
   Connects low-frequency scaled spherical harmonics and high-frequency
   spherical signatures via the exact spherical harmonic transform at the
   crossover level, freeing each level's multipoles immediately after
   List-2 M2L, List-3 M2P, and upward M2M so peak RSS remains strictly
   bounded even at :math:`N = 262{,}144`, :math:`k D = 128`.
5. **Fast Compiled Near-Field & Reference Direct Evaluator**:
   Includes a compiled C99+OpenMP direct summation kernel
   (:func:`direct_helmholtz_3d`) supporting real :math:`k > 0` and complex
   damped wavenumbers (:math:`\\operatorname{Im} k \\ge 0`), charges,
   dipoles, and ``pg = 1, 2``, with a complete pure-NumPy/SciPy fallback.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from scipy.special import jv, roots_legendre

from volumential.kernels.special_functions import (
    eval_scaled_sph_bessel_j_scalar as _scaled_jn_hat,
    eval_schmidt_pnm as _schmidt_pnm,
    eval_sph_hankel1_scalar as _sph_hankel1_vec,
)
from volumential.tree.adaptive import (
    adaptive_tree_to_pair_dict,
    build_adaptive_tree_numpy,
)
from volumential.tree.geometry import normalize_points


#: Supported 3D Helmholtz kernel normalizations.
Helmholtz3DNormalization = Literal["green", "raw"]

#: Explicit layout selector for 3D point coordinate arrays.
PointsLayout3D = Literal["auto", "3xN", "Nx3"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Precomputed Generalized Gaussian Quadrature Nodes for Evanescent Modes
# ---------------------------------------------------------------------------

# Compact positive-weight evanescent radial nodes (lam_j, w_j) for the
# half-space integral int_0^infty exp(-lam z) J_0(rho sqrt(lam^2 + k^2)) dlam
# on z in [1, 4], rho in [0, 4*sqrt(2)], indexed by accuracy digits 2..12.
_EVANESCENT_GGQ_TABLE: dict[int, tuple[tuple[float, ...], tuple[float, ...]]] = {
    2: (
        (
            0.10505766760948228,
            0.50619746193226633,
            1.1195210190848397,
            1.8708190431347602,
            2.7127124524697042,
            3.615544235266539,
            4.5429972241158421,
        ),
        (
            0.26244902037230017,
            0.522642787506304,
            0.692786141116291,
            0.80466474052439496,
            0.88676759304515618,
            0.97134898332093622,
            1.0366388891863505,
        ),
    ),
    3: (
        (
            0.081359240066847471,
            0.4023956730193935,
            0.91175286976311565,
            1.5578704405959871,
            2.3057645903385264,
            3.1312291141781508,
            4.0176876245209074,
            4.9537918400433183,
            5.929515577672154,
            6.9156973917953204,
        ),
        (
            0.20517683396533015,
            0.42548163759074481,
            0.58475219246539767,
            0.70182849912007494,
            0.79007043572884217,
            0.85867148567287022,
            0.91524772470669358,
            0.96888292849567559,
            1.0372564877776764,
            1.0909800366412599,
        ),
    ),
    4: (
        (
            0.063042065641047723,
            0.088368522776477679,
            0.33714120770539791,
            0.77806880930496702,
            1.3520128422239628,
            2.0287947471442642,
            2.785989695725974,
            3.6069939839103253,
            4.4797607553991625,
            5.3958264202774657,
            6.3496800465115717,
            7.3386691027101643,
            8.3644430576653974,
            9.441242695479227,
        ),
        (
            0.13838443415696758,
            0.032232364701250633,
            0.36182240060554821,
            0.51325069475884655,
            0.62966624857780928,
            0.72019113531127454,
            0.7914473575723755,
            0.84856979530236076,
            0.89561489721687337,
            0.93590213417249957,
            0.97272746400858956,
            1.011565335446704,
            1.0733109426673675,
            1.3830247446296,
        ),
    ),
    5: (
        (
            0.05050116842726779,
            0.15353492734220317,
            0.29064747461206814,
            0.63876881930212115,
            0.99715936104705938,
            1.3028473673837468,
            1.8405679647575783,
            2.5077731334615989,
            3.2505512283666618,
            4.0515887480253667,
            4.900832012769663,
            5.7914097925746777,
            6.7185590663713093,
            7.6792000253267281,
            8.6718491932772324,
            9.6970391683141965,
            10.75989124666417,
            11.88354005932884,
        ),
        (
            0.12428900708114747,
            0.041437995388142884,
            0.28014112747713055,
            0.39275439917618804,
            0.28019774445984347,
            0.42181936225588629,
            0.61877362231765565,
            0.70897132007957198,
            0.77394828784082759,
            0.82649675552320989,
            0.87086230619941463,
            0.90952173534110647,
            0.94432874745664608,
            0.97694242636367834,
            1.0093472912879187,
            1.0456296362587991,
            1.10588711478055,
            1.4896629981050731,
        ),
    ),
    6: (
        (
            0.021198899826440978,
            0.1176798594208934,
            0.2926048213190815,
            0.53724577515845806,
            0.856341748949493,
            1.2489233531762749,
            1.7050749439578008,
            2.2212280052876312,
            2.7982524100880264,
            3.4325759813300887,
            4.1161559323740446,
            4.8405232308594632,
            5.5989579050047329,
            6.3866355868470048,
            7.1996392309499777,
            8.0334179870403446,
            8.8810683346776109,
            9.7319000341340658,
            10.572868052753465,
            11.398902998456789,
            12.219978663904934,
            13.022798623699101,
            13.759698565120564,
        ),
        (
            0.05558234178346292,
            0.13754325020128882,
            0.21011785889429116,
            0.28063716586073567,
            0.35736150657657967,
            0.42578410417105789,
            0.48600692703559517,
            0.54664416969641461,
            0.60678130723102019,
            0.6604440853111514,
            0.70527041126686363,
            0.74234398822439773,
            0.77373913577705944,
            0.80099018885449935,
            0.82428809551764692,
            0.84214702007900855,
            0.85136474363032999,
            0.84792523205329462,
            0.83274598300864211,
            0.82117807605195514,
            0.81833521651172536,
            0.7745025928136291,
            1.4082843190633894,
        ),
    ),
    7: (
        (
            0.017469707081464978,
            0.10324051187183567,
            0.26595608071180871,
            0.49012192350112183,
            0.77360134002335967,
            1.1276288499788019,
            1.5502433693106665,
            2.0311889899411146,
            2.5612609038723337,
            3.1359473377103635,
            3.757197359027352,
            4.42954382572802,
            5.1539181470609847,
            5.926677541898286,
            6.7422415870940116,
            7.5951436016789016,
            8.4807508391387731,
            9.3953002555463083,
            10.335679012408816,
            11.299015217753437,
            12.281715508381076,
            13.275939525171461,
            14.248903501273178,
            15.025840522981904,
            15.683972737789942,
            16.639535363224223,
        ),
        (
            0.046928037545198573,
            0.12594964302789391,
            0.19606015188769746,
            0.25191135500768425,
            0.31764033050142509,
            0.38982278008606697,
            0.45355339860847477,
            0.50675773990254569,
            0.55258419646765078,
            0.5971882509022981,
            0.64619834973346846,
            0.69865536824509433,
            0.74943013085975829,
            0.79512435480134414,
            0.83508269742532737,
            0.86994968238537818,
            0.90064166905590526,
            0.92794508189701619,
            0.95234711869225852,
            0.97376169940648882,
            0.99047433746469138,
            0.99366037162111776,
            0.9258429991369963,
            0.60128087155813903,
            0.85509204521545989,
            1.5470620807616555,
        ),
    ),
    8: (
        (
            0.016804568560130333,
            0.089079800745526877,
            0.21889916211244076,
            0.40493519735625605,
            0.64712622502322503,
            0.94406518558650698,
            1.2936075894422154,
            1.6946959112479218,
            2.1456183116701903,
            2.6434451432157586,
            3.1854633467640507,
            3.7695025571634981,
            4.3930443170149402,
            5.0527672123876428,
            5.7449146611110473,
            6.4658168311493887,
            7.2120797475291614,
            7.9804154813994206,
            8.7673094509381606,
            9.5687483215419729,
            10.38020474216648,
            11.197050825585032,
            12.015348096136391,
            12.832181912593235,
            13.644191218597845,
            14.445487193647272,
            15.230534283032551,
            15.99950630358253,
            16.746970275673867,
            17.46267022046715,
            18.164078803702616,
            19.437977516600725,
        ),
        (
            0.043235386597941121,
            0.1013149822357598,
            0.15801620111047968,
            0.21413936988788421,
            0.26998005214477744,
            0.32349179707482778,
            0.37546859249684728,
            0.42643153591872052,
            0.47488975702056446,
            0.52030751189919355,
            0.56338754221009979,
            0.6042792082498043,
            0.64224238329271377,
            0.6765674284018216,
            0.70711274848948524,
            0.73412930412944799,
            0.75785463584993518,
            0.77823605054337297,
            0.79488371298156402,
            0.8072327414640208,
            0.81489380698379565,
            0.81813181082334041,
            0.81800236562882955,
            0.81515727978521735,
            0.80783934658690804,
            0.79366028859481175,
            0.7766807166543257,
            0.7606106195902399,
            0.73107349536624455,
            0.70538875466786077,
            0.99047488297713215,
            2.0491253995830037,
        ),
    ),
    9: (
        (
            0.015698698118048204,
            0.082557060750640093,
            0.2025093417738317,
            0.37519087400103518,
            0.5997736610905835,
            0.87530936174315177,
            1.2007501848738669,
            1.5746631769282236,
            1.9954160375912295,
            2.4613216811098164,
            2.9704733552150921,
            3.5206767655490161,
            4.1095695411820863,
            4.7347038412454472,
            5.3935137025635553,
            6.0832588006808077,
            6.8010202926713914,
            7.5437438124019094,
            8.3082903410920768,
            9.0914669660596772,
            9.8900302883129854,
            10.700668983956421,
            11.519981968765931,
            12.344480055471053,
            13.170641963163197,
            13.995015434125737,
            14.814254793937851,
            15.624969356432187,
            16.423587910509784,
            17.206708698491575,
            17.971334526037761,
            18.714045968810169,
            19.431638157757231,
            20.121515120963014,
            20.780383023517285,
        ),
        (
            0.040263964170253408,
            0.09343638854946465,
            0.14641750921025171,
            0.19879626021165525,
            0.25021175026227677,
            0.30069310345129502,
            0.34994396179546366,
            0.39760690957199274,
            0.44362201276151048,
            0.48787269882724987,
            0.53006215016577418,
            0.56994941121211529,
            0.60742903035097984,
            0.64241304562626889,
            0.6747499850234816,
            0.70425290759781767,
            0.73076009946413067,
            0.75416324464892359,
            0.7743976209731791,
            0.79141539071122058,
            0.80515979818683092,
            0.81555080881106889,
            0.82249271107074329,
            0.82591463335042681,
            0.82583271557046734,
            0.82235952956027447,
            0.81555822289252677,
            0.80526890137952167,
            0.79139143040992532,
            0.77437293943391561,
            0.75429554156159651,
            0.73053619588581453,
            0.70425417624833353,
            0.67456777583311656,
            1.9093543718559669,
        ),
    ),
}


def _get_evanescent_ggq(digits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return evanescent radial nodes and weights ``(lam, w)`` for ``digits``.

    Uses precomputed generalized Gaussian quadrature for ``2 <= digits <= 9``
    and high-order composite Gauss--Legendre panels for ``digits >= 10`` so
    accuracy holds all the way to :math:`10^{-13}`.
    """
    d = max(2, min(13, int(digits)))
    if d <= 9:
        lam, w = _EVANESCENT_GGQ_TABLE[d]
        return np.asarray(lam, dtype=np.float64), np.asarray(w, dtype=np.float64)
    # High-accuracy composite Gauss-Legendre on [0, lam_max] for tol <= 1e-9.
    lam_max = max(22.0, d * math.log(10.0) + 4.5)
    # Panel width <= 3.5 so J_0(5.66 * lam) is resolved to 1e-14 with 14 nodes/panel.
    n_panels = max(6, math.ceil(lam_max / 3.2))
    n_per = 12 if d <= 10 else 16
    edges = np.linspace(0.0, lam_max, n_panels + 1)
    tg, wg = roots_legendre(n_per)
    lams = []
    ws = []
    for a, b in itertools.pairwise(edges):
        lams.append(0.5 * (b - a) * tg + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * wg)
    return np.concatenate(lams), np.concatenate(ws)


# ---------------------------------------------------------------------------
# 2. Loopty @kernel + Verified AOT Helper Loader
# ---------------------------------------------------------------------------

_DUMMY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
_DUMMY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
_DUMMY_F64.setflags(write=False)
_DUMMY_I32.setflags(write=False)
ROKHLIN_TILE_WIDTH: int = 64


def _rows(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Lazily construct a :class:`loopty.Rows` wrapper without top-level import."""
    from loopty import Rows

    return Rows(values, offsets=offsets)


def native_c_wideband_3d_kernel(
    kind: str,
    dtype_str: str = "<c16",
    *,
    parallel: bool = True,
    is_real_k: bool = True,
) -> Any:
    """Lazily load and compile one Native-C 3D wideband Loopty kernel."""
    from volumential.fmm._wideband_3d_kernels import (
        native_c_wideband_3d_kernel as _get_knl,
    )

    return _get_knl(kind, dtype_str, parallel=parallel, is_real_k=is_real_k)


def _load_c_lib() -> Any | None:
    """Compile (if needed) and load the SHA-256 verified 3D wideband AOT helpers."""
    try:
        from volumential.fmm._wideband_3d_kernels import (
            load_wideband_3d_aot_helpers,
        )
    except ImportError:
        return None
    return load_wideband_3d_aot_helpers()


def wideband_helmholtz_3d_c_available() -> bool:
    """Return ``True`` if the compiled Loopty/AOT 3D wideband backend works."""
    try:
        from volumential.fmm._wideband_3d_kernels import (
            wideband_3d_aot_helpers_available,
        )
    except ImportError:
        return False
    return wideband_3d_aot_helpers_available()

# ---------------------------------------------------------------------------
# 4. Mathematical Operators, Quadratures & Order/Crossover Selectors
# ---------------------------------------------------------------------------

#: Canonical 15 unique squared radii ``r^2 / H^2`` for 3D List-2 cousin offsets.
_CANONICAL_3D_R2: tuple[int, ...] = (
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
_R2_TO_RAD_ID: dict[int, int] = {r2: i for i, r2 in enumerate(_CANONICAL_3D_R2)}


def _next_5smooth_even(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= max(2, n)``."""
    target = max(2, int(n))
    if target % 2 == 1:
        target += 1
    while True:
        v = target
        while (v % 2) == 0:
            v //= 2
        while (v % 3) == 0:
            v //= 3
        while (v % 5) == 0:
            v //= 5
        if v == 1:
            return target
        target += 2


def _select_crossover_kh(tol: float, manual_kh: float | None) -> float:
    """Select the low-to-high frequency crossover ``k_r * H`` for ``tol``."""
    if manual_kh is not None:
        return float(manual_kh)
    digits = -math.log10(max(min(tol, 1e-1), 1e-14))
    if digits <= 6.2:
        return 10.0
    if digits <= 9.2:
        return 16.0
    return 24.0


def _select_low_order(kh_abs: float, tol: float) -> int:
    """Select spherical harmonic truncation order ``p`` for a low-frequency box."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    p_base = math.ceil(2.45 * digits + 1.0)
    if kh_abs > 1e-8:
        p_wave = math.ceil(
                1.02 * kh_abs
                + 0.44 * (digits**0.75) * (max(kh_abs, 0.25) ** (1.0 / 3.0))
            )
        return max(4, p_base + p_wave)
    return max(4, p_base)


def _select_rokhlin_bandwidth(k: complex, box_size: float, tol: float) -> int:
    """Select Rokhlin truncation order ``L`` for a high-frequency 3D box."""
    kh = abs(k) * box_size
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    x = math.sqrt(3.0) * kh
    l_raw = math.ceil(x + 1.25 * (digits**0.75) * (max(x, 1.0) ** (1.0 / 3.0)) + 2.0)
    # Cap L so |h_L^(1)(2 * k * H)| stays safely below 2e3 to avoid FP64 loss.
    h_vals = _sph_hankel1_vec(l_raw + 4, 2.0 * k * box_size)
    l_safe = l_raw
    while l_safe > math.ceil(x) + 4 and abs(h_vals[l_safe]) > 2.5e3:
        l_safe -= 1
    return max(4, l_safe)


def _select_default_ncrit(n_src: int, n_tgt: int, tol: float, kd: float) -> int:
    """Choose a balanced default leaf capacity ``ncrit`` for 3D Helmholtz."""
    digits = max(2.0, -math.log10(max(min(tol, 1e-1), 1e-14)))
    base = round(40.0 + 11.0 * digits)
    if kd >= 32.0:
        base = round(base * 0.90)
    n_tot = max(n_src, n_tgt)
    if n_tot < 2000:
        base = min(base, max(16, n_tot // 16))
    return max(16, min(base, 256))


def _build_rotation_blocks(
    p: int, rot_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build block-diagonal ``conj(D^(n)(R))`` for ``n = 0..p`` via S2 projection.

    Returns ``(dr_flat, di_flat, d_off)`` where ``dr_flat + 1j*di_flat`` stores
    ``conj(D^(n)(R))`` sequentially for ``n = 0..p`` so both ``M_tilde`` and
    ``L_tilde`` transform via ``v' = conj(D) @ v``.
    """
    n_th = p + 1
    n_ph = 2 * p + 1
    u, wu = roots_legendre(n_th)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u * u))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_phi = 2.0 * math.pi / n_ph

    sx = (s_th[:, None] * np.cos(phi)[None, :]).ravel()
    sy = (s_th[:, None] * np.sin(phi)[None, :]).ravel()
    sz = np.broadcast_to(u[:, None], (n_th, n_ph)).ravel()
    np.broadcast_to(wu[:, None] * w_phi, (n_th, n_ph)).ravel()

    rx = rot_mat[0, 0] * sx + rot_mat[0, 1] * sy + rot_mat[0, 2] * sz
    ry = rot_mat[1, 0] * sx + rot_mat[1, 1] * sy + rot_mat[1, 2] * sz
    rz = np.clip(
        rot_mat[2, 0] * sx + rot_mat[2, 1] * sy + rot_mat[2, 2] * sz, -1.0, 1.0
    )
    rphi = np.arctan2(ry, rx)

    # Exploit tensor-product structure for original grid (only n_th unique u values!)
    p_orig_1d = _schmidt_pnm(p, u)  # (p+1, p+1, n_th)
    p_rot = _schmidt_pnm(p, rz)  # (p+1, p+1, n_th*n_ph)

    ms_all = np.arange(-p, p + 1, dtype=np.float64)
    e_orig_1d = np.exp(-1j * ms_all[:, None] * phi[None, :])  # conj(e^{i m phi})
    e_rot = np.exp(1j * ms_all[:, None] * rphi[None, :])

    d_off = np.zeros(p + 1, dtype=np.int32)
    total = 0
    for n in range(p + 1):
        d_off[n] = total
        total += (2 * n + 1) * (2 * n + 1)

    dr_flat = np.empty(total, dtype=np.float64)
    di_flat = np.empty(total, dtype=np.float64)

    for n in range(p + 1):
        sz_n = 2 * n + 1
        am = np.abs(np.arange(-n, n + 1))
        # (sz_n, n_th, n_ph) weighted by wt = wu * w_phi
        y_orig_w_conj = (
            (p_orig_1d[n, am, :] * (wu[None, :] * w_phi))[:, :, None]
            * e_orig_1d[p - n : p + n + 1, None, :]
        ).reshape(sz_n, n_th * n_ph)
        y_rot = p_rot[n, am, :] * e_rot[p - n : p + n + 1, :]
        d_n = ((2 * n + 1) / (4.0 * math.pi)) * (y_rot @ y_orig_w_conj.T)
        dc = np.conj(d_n).ravel()
        off = int(d_off[n])
        dr_flat[off : off + sz_n * sz_n] = dc.real
        di_flat[off : off + sz_n * sz_n] = dc.imag

    return dr_flat, di_flat, d_off


@lru_cache(maxsize=16)
def _build_octant_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached Wigner ``d`` tables for octant shifts and ``cos/sin`` angles."""
    c_th = 1.0 / math.sqrt(3.0)
    s_th = math.sqrt(2.0 / 3.0)
    # R_y(-theta_0) aligns (s_th, 0, c_th) onto (0, 0, 1)
    r_pos = np.array(
        [[c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, c_th]], dtype=np.float64
    )
    # R_y(-(pi - theta_0)) aligns (s_th, 0, -c_th) onto (0, 0, 1)
    r_neg = np.array(
        [[-c_th, 0.0, -s_th], [0.0, 1.0, 0.0], [s_th, 0.0, -c_th]], dtype=np.float64
    )
    d_pos, _, d_off = _build_rotation_blocks(p_max, r_pos)
    d_neg, _, _ = _build_rotation_blocks(p_max, r_neg)

    # 4 xy octant azimuths: q_xy = (ox | (oy << 1))
    # q=0: (-,-)->-3pi/4; q=1: (+,-)->-pi/4; q=2: (-,+)->+3pi/4; q=3: (+,+)->+pi/4
    phis = np.array(
        [-0.75 * math.pi, -0.25 * math.pi, 0.75 * math.pi, 0.25 * math.pi],
        dtype=np.float64,
    )
    ms = np.arange(p_max + 1, dtype=np.float64)
    c_phi_tab = np.ascontiguousarray(
        np.cos(phis[:, None] * ms[None, :]), dtype=np.float64
    )
    s_phi_tab = np.ascontiguousarray(
        np.sin(phis[:, None] * ms[None, :]), dtype=np.float64
    )
    return (
        np.ascontiguousarray(d_pos, dtype=np.float64),
        np.ascontiguousarray(d_neg, dtype=np.float64),
        np.ascontiguousarray(d_off, dtype=np.int32),
        c_phi_tab,
        s_phi_tab,
    )


@lru_cache(maxsize=16)
def _build_axis_wigner_tables(
    p_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build cached cyclic axis rotation tables
    ``(rot_y_r, rot_y_i, rot_x_r, rot_x_i, off)``.
    """
    r_y2z = np.array(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    ry_r, ry_i, r_off = _build_rotation_blocks(p_max, r_y2z)
    # R_x2z = R_y2z^T = R_y2z^{-1} => conj(D(R_x2z)) = conj(D(R_y2z))^H!
    rx_r = np.empty_like(ry_r)
    rx_i = np.empty_like(ry_i)
    for n in range(p_max + 1):
        sz = 2 * n + 1
        off = int(r_off[n])
        br = ry_r[off : off + sz * sz].reshape(sz, sz)
        bi = ry_i[off : off + sz * sz].reshape(sz, sz)
        rx_r[off : off + sz * sz] = br.T.ravel()
        rx_i[off : off + sz * sz] = (-bi.T).ravel()
    return (
        np.ascontiguousarray(ry_r, dtype=np.float64),
        np.ascontiguousarray(ry_i, dtype=np.float64),
        np.ascontiguousarray(rx_r, dtype=np.float64),
        np.ascontiguousarray(rx_i, dtype=np.float64),
        np.ascontiguousarray(r_off, dtype=np.int32),
    )


def _build_coaxial_m2m_l2l(
    p_p: int, p_c: int, k: complex, s_p: float, s_c: float, delta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build coaxial ``+z`` M2M and L2L shift matrices for ``m <= min(p_p, p_c)``."""
    p_max = max(p_p, p_c)
    p_min = min(p_p, p_c)
    ell_max = p_p + p_c
    u, wu = roots_legendre(ell_max + 2)
    p_mat = _schmidt_pnm(p_max, u)  # (p_max+1, p_max+1, nq)
    pl_mat = _schmidt_pnm(ell_max, u)[:, 0, :]  # (ell_max+1, nq)
    jh = _scaled_jn_hat(ell_max, k * delta)

    ldf = np.zeros(ell_max + 3, dtype=np.float64)
    for n in range(1, ell_max + 3):
        ldf[n] = ldf[n - 1] + math.log(2 * n - 1)

    m2m = np.zeros((p_min + 1, p_p + 1, p_c + 1), dtype=np.complex128)
    l2l = np.zeros((p_min + 1, p_c + 1, p_p + 1), dtype=np.complex128)

    # Precompute vectorized ell-weighted Legendre kernels for each diff d = nc - np_
    # For fixed (np_, nc), ell runs over |np_-nc| .. np_+nc in steps of 2:
    # M2M term(ell) = 0.5 * (2*np_+1) * i^{(np_-nc-ell)%4}
    #                 * exp(ldf[np_] - ldf[nc] - ldf[ell])
    #                 * (s_c^{nc} / s_p^{np_}) * delta^ell
    #                 * k^{ell+nc-np_} * jh[ell] * P_ell(u).
    # Dependence on ell separates via delta^ell * k^ell * jh[ell] * (-i)^ell
    # / (2*ell-1)!! .
    ells = np.arange(ell_max + 1, dtype=np.int32)
    neg_i = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ells & 3]
    pos_i = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ells & 3]
    inv_df_ell = np.exp(-ldf[: ell_max + 1])
    # For k == 0 or tiny k, avoid dividing by k^{np_-nc}; split by (np_, nc).
    # Instead, notice (k delta)^ell / k^{np_ - nc} = delta^ell * k^{ell + nc - np_}!
    # Group by r = ell + nc - np_ >= 0 (even): g_mat[ell] = 0.5 * pl_mat[ell] * wu.
    pl_w = 0.5 * (pl_mat * wu[None, :])  # (ell_max+1, nq)
    delta_pow = np.array(
        [delta**ell for ell in range(ell_max + 1)], dtype=np.float64
    )
    sc_pow = np.array([s_c**n for n in range(p_c + 1)], dtype=np.float64)
    sp_inv = np.array([s_p ** (-n) for n in range(p_p + 1)], dtype=np.float64)
    k_pows = np.array([k**e for e in range(2 * p_max + 2)], dtype=np.complex128)
    phases = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j], dtype=np.complex128)
    ell_base = inv_df_ell * delta_pow * jh  # (ell_max+1,)

    # Compute the 1D weight vector over u once per (np_, nc) (independent of m):
    # W_m2m[np_, nc, :] and W_l2l[nc, np_, :]; then each m-step is one matmul.
    nq = u.size
    w_m2m_u = np.zeros((p_p + 1, p_c + 1, nq), dtype=np.complex128)
    w_l2l_u = np.zeros((p_p + 1, p_c + 1, nq), dtype=np.complex128)
    for np_ in range(p_p + 1):
        for nc in range(p_c + 1):
            ell_lo = abs(np_ - nc)
            ell_hi = np_ + nc
            es = np.arange(ell_lo, ell_hi + 1, 2, dtype=np.int32)
            kp = k_pows[es + (nc - np_)] * ell_base[es]
            base_s = sc_pow[nc] * sp_inv[np_]
            ph_m = phases[(np_ - nc) & 3] * neg_i[es]
            cm = (
                ph_m * ((2 * np_ + 1) * math.exp(ldf[np_] - ldf[nc]) * base_s)
            ) * kp
            w_m2m_u[np_, nc] = cm @ pl_w[es]

            ph_l = phases[(nc - np_) & 3] * pos_i[es]
            cl = (ph_l * (math.exp(ldf[np_ + 1] - ldf[nc]) * base_s)) * kp
            w_l2l_u[np_, nc] = cl @ pl_w[es]

    for m in range(p_min + 1):
        # P_np: (p_p+1-m, nq), P_nc: (p_c+1-m, nq)
        # m2m[m, np_, nc] = sum_q P[np_, m, q] * P[nc, m, q] * w_m2m_u[np_, nc, q]
        p_p_m = p_mat[m : p_p + 1, m, :]  # (np_cnt, nq)
        p_c_m = p_mat[m : p_c + 1, m, :]  # (nc_cnt, nq)
        prod_m = p_p_m[:, None, :] * p_c_m[None, :, :]  # (np_cnt, nc_cnt, nq)
        m2m[m, m : p_p + 1, m : p_c + 1] = np.einsum(
            "ijq,ijq->ij", prod_m, w_m2m_u[m : p_p + 1, m : p_c + 1, :]
        )
        l2l[m, m : p_c + 1, m : p_p + 1] = np.einsum(
            "ijq,ijq->ji", prod_m, w_l2l_u[m : p_p + 1, m : p_c + 1, :]
        )

    return (
        np.ascontiguousarray(m2m.real, dtype=np.float64),
        np.ascontiguousarray(m2m.imag, dtype=np.float64),
        np.ascontiguousarray(l2l.real, dtype=np.float64),
        np.ascontiguousarray(l2l.imag, dtype=np.float64),
    )


def _eval_q_tilde_rad(
    p: int, gam: np.ndarray, xi: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Compute scaled M2E/E2L matrix ``Q_tilde[m, j, n]`` without dividing by k."""
    n_rad = gam.size
    out = np.zeros((p + 1, n_rad, p + 1), dtype=np.complex128)
    ig_s = 1j * gam * rscale
    xi_s = xi * rscale
    ks2 = (k * rscale) ** 2

    out[0, :, 0] = 1.0
    for m in range(1, p + 1):
        out[m, :, m] = (xi_s / math.sqrt(2 * m * (2 * m - 1))) * out[m - 1, :, m - 1]
    for m in range(p):
        out[m, :, m + 1] = (ig_s / math.sqrt(2 * m + 1)) * out[m, :, m]
        for n in range(m + 2, p + 1):
            denom = math.sqrt(n * n - m * m)
            c2 = math.sqrt((n - 1) ** 2 - m * m) / ((2 * n - 1) * (2 * n - 3))
            out[m, :, n] = (
                ig_s * out[m, :, n - 1] - (c2 * ks2) * out[m, :, n - 2]
            ) / denom
    return out


@dataclass
class _PWAxisPlan:
    """Precomputed plane-wave tables for one axis pair (``±z``, ``±y``, ``±x``)."""

    n_rad: int
    n_dir: int
    ring_off: np.ndarray
    ring_m: np.ndarray
    cos_phi: np.ndarray
    sin_phi: np.ndarray
    qm2e_r: np.ndarray
    qm2e_i: np.ndarray
    qe2l_r: np.ndarray
    qe2l_i: np.ndarray
    t_uv_r: np.ndarray
    t_uv_i: np.ndarray
    t_w_r: np.ndarray
    t_w_i: np.ndarray


def _build_pw_level_plans(
    k: complex, box_size: float, p: int, rscale: float, tol: float
) -> tuple[_PWAxisPlan, _PWAxisPlan, _PWAxisPlan]:
    """Build compact Sommerfeld plane-wave M2L plans for ``±z``, ``±y``, ``±x``."""
    kc = complex(k)
    digits = max(2, min(12, math.ceil(-math.log10(max(min(tol, 1e-1), 1e-13)))))
    kr_h = kc.real * box_size
    ki_h = kc.imag * box_size
    # Account for exponential decay exp(-ki*H) when choosing evanescent digits.
    digits_ev = min(13, digits + math.ceil(ki_h / math.log(10.0)))
    if ki_h > 0.35:
        digits_ev = min(13, digits_ev + 1)

    gamma_list: list[complex] = []
    xi_list: list[complex] = []
    w_list: list[complex] = []

    if ki_h <= 0.35:
        # Use GGQ[digits - 1] only at digits == 6 (1e-6) where worst-corner GGQ[5]
        # still gives ~2e-7 on boxes; keep full digits for tol <= 1e-7.
        d_ggq = 5 if (digits_ev == 6 and ki_h == 0.0) else digits_ev
        lam_u, w_u = _get_evanescent_ggq(d_ggq)
        kh_abs = abs(kc) * box_size
        if kh_abs > 1e-12:
            # Propagating integral on u in [0, 1]
            n_prop = max(
                2,
                math.ceil(
                        2.25 * kh_abs
                        + digits * 0.90 * (kh_abs / (kh_abs + 0.35))
                        + 1.0
                    ),
            )
            ug, wg = roots_legendre(n_prop)
            u = 0.5 * (ug + 1.0)
            wu = 0.5 * wg
            for ui, wui in zip(u, wu, strict=True):
                gamma_list.append(-1j * kc * float(ui))
                xi_list.append(kc * math.sqrt(max(0.0, 1.0 - float(ui) * float(ui))))
                w_list.append(1j * kc * float(wui))
        for li, wi in zip(lam_u, w_u, strict=True):
            l_phys = float(li) / box_size
            gamma_list.append(complex(l_phys, 0.0))
            xi_list.append(complex(np.sqrt(l_phys * l_phys + kc * kc)))
            w_list.append(complex(float(wi) / box_size, 0.0))
    else:
        if kr_h > 1e-10:
            n_a = max(10, math.ceil(3.2 * kr_h + digits * 1.8))
            tg, wg = roots_legendre(n_a)
            s = 0.5 * (tg + 1.0)
            ws_s = 0.5 * wg
            u = s * s
            du_ds = 2.0 * s
            for ui, dui, wsi in zip(u, du_ds, ws_s, strict=True):
                xi_v = kc.real * math.sqrt(max(0.0, 1.0 - float(ui) * float(ui)))
                g = complex(np.sqrt(xi_v * xi_v - kc * kc))
                if g.real < 0.0:
                    g = -g
                gamma_list.append(g)
                xi_list.append(complex(xi_v, 0.0))
                w_list.append((kc.real * kc.real * float(ui) / g) * float(dui * wsi))
        # Damped real-xi evanescent panels with graded sub-panel near lam = 0
        lam_max = max(8.0, (digits_ev + 1) * math.log(10.0) + 3.0)
        edges = [0.0, 0.35, 1.2, 3.0]
        cur_e = 3.0
        while cur_e < lam_max:
            cur_e = min(lam_max, cur_e + 3.0)
            edges.append(cur_e)
        n_per = max(8, digits + 4)
        tg, wg = roots_legendre(n_per)
        for a, b in itertools.pairwise(edges):
            lams = (0.5 * (b - a) * tg + 0.5 * (a + b)) / box_size
            wls = (0.5 * (b - a) * wg) / box_size
            for l_phys, wl in zip(lams, wls, strict=True):
                xi_v = math.sqrt(kc.real * kc.real + float(l_phys) * float(l_phys))
                g = complex(np.sqrt(xi_v * xi_v - kc * kc))
                if g.real < 0.0:
                    g = -g
                gamma_list.append(g)
                xi_list.append(complex(xi_v, 0.0))
                w_list.append((float(l_phys) / g) * float(wl))

    gamma = np.asarray(gamma_list, dtype=np.complex128)
    xi = np.asarray(xi_list, dtype=np.complex128)
    w_rad = np.asarray(w_list, dtype=np.complex128)
    n_rad = int(gamma.size)

    # Base Q_tilde[m, j, n] shared by all 3 axes!
    q_base = _eval_q_tilde_rad(p, gamma, xi, kc, rscale)
    ns = np.arange(p + 1, dtype=np.int32)
    rot_m2e = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ns & 3]
    rot_e2l = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]
    qm2e = q_base * rot_m2e[None, None, :]
    qm2e_r = np.ascontiguousarray(qm2e.real, dtype=np.float64)
    qm2e_i = np.ascontiguousarray(qm2e.imag, dtype=np.float64)

    def _make_axis_plan(rho_max_factor: float) -> _PWAxisPlan:
        rho_max = rho_max_factor * box_size
        ring_m = np.empty(n_rad, dtype=np.int32)
        for j in range(n_rad):
            amp = (
                abs(w_rad[j])
                * box_size
                * math.exp(-min(50.0, gamma[j].real * box_size))
            )
            if amp < tol * 1e-3:
                ring_m[j] = 1
                continue
            bw = abs(xi[j]) * rho_max
            im_fac = math.exp(min(40.0, abs(xi[j].imag) * rho_max))
            target = tol * 0.30 / max(amp * im_fac, 1e-30)
            if target >= 1.0:
                ring_m[j] = 1
                continue
            # Fast bracketed search using Debye/Airy initial guess
            d_eff = max(0.5, -math.log10(max(target, 1e-15)))
            m_lo = max(2, math.ceil(bw) + 1)
            m_guess = max(
                m_lo,
                math.ceil(
                        bw
                        + 1.15 * (d_eff**0.7) * (max(bw, 1.0) ** (1.0 / 3.0))
                        + 1.0
                    ),
            )
            m_val = min(256, m_guess)
            while m_val > m_lo and 2.0 * abs(float(jv(m_val - 1, bw))) < target:
                m_val -= 1
            while m_val < 256 and 2.0 * abs(float(jv(m_val, bw))) >= target:
                m_val += 1
            ring_m[j] = m_val

        ring_off = np.zeros(n_rad + 1, dtype=np.int32)
        np.cumsum(ring_m, out=ring_off[1:])
        n_dir = int(ring_off[-1])

        cos_phi = np.empty(n_dir, dtype=np.float64)
        sin_phi = np.empty(n_dir, dtype=np.float64)
        gamma_d = np.empty(n_dir, dtype=np.complex128)
        xi_d = np.empty(n_dir, dtype=np.complex128)
        for j in range(n_rad):
            m_val = int(ring_m[j])
            d0 = int(ring_off[j])
            ang = (2.0 * math.pi / m_val) * np.arange(m_val, dtype=np.float64)
            cos_phi[d0 : d0 + m_val] = np.cos(ang)
            sin_phi[d0 : d0 + m_val] = np.sin(ang)
            gamma_d[d0 : d0 + m_val] = gamma[j]
            xi_d[d0 : d0 + m_val] = xi[j]

        # qe2l[m, j, n] = i^n * Q_tilde[m, j, n] * (w_rad[j] / M_j)
        w_scale = w_rad / ring_m.astype(np.float64)
        qe2l = q_base * (w_scale[None, :, None] * rot_e2l[None, None, :])

        # Precompute 49 transverse shifts:
        # T_uv[(du+3)*7 + (dv+3), d] = exp(i xi H (du cos + dv sin))
        t_uv = np.empty((49, n_dir), dtype=np.complex128)
        for du in range(-3, 4):
            for dv in range(-3, 4):
                idx = (du + 3) * 7 + (dv + 3)
                t_uv[idx] = np.exp(
                    1j * xi_d * (box_size * (du * cos_phi + dv * sin_phi))
                )
        # Axial shifts T_w[0] for |dw|=2, T_w[1] for |dw|=3
        t_w = np.empty((2, n_dir), dtype=np.complex128)
        t_w[0] = np.exp(-gamma_d * (2.0 * box_size))
        t_w[1] = np.exp(-gamma_d * (3.0 * box_size))

        return _PWAxisPlan(
            n_rad=n_rad,
            n_dir=n_dir,
            ring_off=ring_off,
            ring_m=ring_m,
            cos_phi=np.ascontiguousarray(cos_phi, dtype=np.float64),
            sin_phi=np.ascontiguousarray(sin_phi, dtype=np.float64),
            qm2e_r=qm2e_r,
            qm2e_i=qm2e_i,
            qe2l_r=np.ascontiguousarray(qe2l.real, dtype=np.float64),
            qe2l_i=np.ascontiguousarray(qe2l.imag, dtype=np.float64),
            t_uv_r=np.ascontiguousarray(t_uv.real, dtype=np.float64),
            t_uv_i=np.ascontiguousarray(t_uv.imag, dtype=np.float64),
            t_w_r=np.ascontiguousarray(t_w.real, dtype=np.float64),
            t_w_i=np.ascontiguousarray(t_w.imag, dtype=np.float64),
        )

    plan_z = _make_axis_plan(4.0 * math.sqrt(2.0))
    plan_y = _make_axis_plan(math.sqrt(20.0))
    plan_x = _make_axis_plan(2.0 * math.sqrt(2.0))
    return plan_z, plan_y, plan_x


@dataclass
class _RokhlinGrid3D:
    """Gauss--Legendre polar x 5-smooth azimuthal spherical signature grid."""

    L: int
    n_th: int
    n_ph: int
    n_dir: int
    u_th: np.ndarray
    w_th: np.ndarray
    dir_x: np.ndarray
    dir_y: np.ndarray
    dir_z: np.ndarray
    weights: np.ndarray
    c_rev_r: np.ndarray
    c_rev_i: np.ndarray
    a_rev: np.ndarray
    b_rev: np.ndarray


def _build_rokhlin_grid(k: complex, box_size: float, l_bw: int) -> _RokhlinGrid3D:
    """Construct spherical quadrature grid and 15-radius Clenshaw table."""
    n_th = l_bw + 1
    if (n_th % 2) == 1:
        n_th += 1
    n_ph = _next_5smooth_even(2 * l_bw + 2)
    u_th, w_th = roots_legendre(n_th)
    # Reverse to descending cos(theta) (1 -> -1) with exact anti-symmetry
    u_th = np.ascontiguousarray(u_th[::-1], dtype=np.float64)
    w_th = np.ascontiguousarray(w_th[::-1], dtype=np.float64)
    s_th = np.sqrt(np.maximum(0.0, 1.0 - u_th * u_th))
    phi = (2.0 * math.pi / n_ph) * np.arange(n_ph, dtype=np.float64)
    w_phi = 2.0 * math.pi / n_ph

    dir_x = np.ascontiguousarray(
        (s_th[:, None] * np.cos(phi)[None, :]).ravel(), dtype=np.float64
    )
    dir_y = np.ascontiguousarray(
        (s_th[:, None] * np.sin(phi)[None, :]).ravel(), dtype=np.float64
    )
    dir_z = np.ascontiguousarray(
        np.broadcast_to(u_th[:, None], (n_th, n_ph)).ravel(), dtype=np.float64
    )
    weights = np.ascontiguousarray(
        np.broadcast_to(w_th[:, None] * w_phi, (n_th, n_ph)).ravel(),
        dtype=np.float64,
    )

    # 15-radius Hankel table c_ell(r_q) = (ik/(4*pi)) * i^ell * (2*ell+1) * h_ell
    n_ell = l_bw + 1
    ells = np.arange(n_ell, dtype=np.int32)
    i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ells & 3]
    pref = (1j * k * _INV_4PI) * i_pows * (2 * ells + 1)

    c_rev = np.empty((len(_CANONICAL_3D_R2), n_ell), dtype=np.complex128)
    for rid, r2 in enumerate(_CANONICAL_3D_R2):
        r_phys = box_size * math.sqrt(float(r2))
        hv = _sph_hankel1_vec(l_bw, k * r_phys)
        c_rev[rid] = (pref * hv)[::-1]

    ell_rev = np.arange(l_bw, -1, -1, dtype=np.float64)
    a_rev = np.ascontiguousarray(
        (2.0 * ell_rev + 1.0) / (ell_rev + 1.0), dtype=np.float64
    )
    b_rev = np.ascontiguousarray((ell_rev + 1.0) / (ell_rev + 2.0), dtype=np.float64)

    return _RokhlinGrid3D(
        L=l_bw,
        n_th=n_th,
        n_ph=n_ph,
        n_dir=n_th * n_ph,
        u_th=u_th,
        w_th=w_th,
        dir_x=dir_x,
        dir_y=dir_y,
        dir_z=dir_z,
        weights=weights,
        c_rev_r=np.ascontiguousarray(c_rev.real, dtype=np.float64),
        c_rev_i=np.ascontiguousarray(c_rev.imag, dtype=np.float64),
        a_rev=a_rev,
        b_rev=b_rev,
    )


def _build_rokhlin_polar_transfer(
    grid_c: _RokhlinGrid3D, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact equatorial-symmetric Legendre polar interp & anterp matrices."""
    l_c = grid_c.L
    half_c = grid_c.n_th // 2
    half_p = grid_p.n_th // 2
    uc = grid_c.u_th[:half_c]
    wc = grid_c.w_th[:half_c]
    up = grid_p.u_th[:half_p]
    wp = grid_p.w_th[:half_p]

    pc = _schmidt_pnm(l_c, uc)
    pp = _schmidt_pnm(l_c, up)

    i_even = np.zeros((l_c + 1, half_p, half_c), dtype=np.float64)
    i_odd = np.zeros((l_c + 1, half_p, half_c), dtype=np.float64)
    an_even = np.zeros((l_c + 1, half_c, half_p), dtype=np.float64)
    an_odd = np.zeros((l_c + 1, half_c, half_p), dtype=np.float64)

    # Since u is symmetric on [-1, 1], full-grid sum = 2 * half-grid sum.
    # for matching parity (even*even or odd*odd):
    # I_even[i, j] = (2 * wc[j]) * sum_{n=m, step 2} ((2n+1)/2) P_p[n, i] P_c[n, j]
    #              = wc[j] * sum_{n=m, step 2} (2n+1) * P_p[n, i] * P_c[n, j]
    # Exact adjoint anterpolation matrix (including parent weight wp[i] / n_ph_p):
    # an_even[j, i] = (wp[i] / n_ph_p) * sum_{n=m, step 2} (2n+1) P_c[n, j] P_p[n, i]
    inv_nph_p = 1.0 / float(grid_p.n_ph)
    for m in range(l_c + 1):
        ns_ev = np.arange(m, l_c + 1, 2)
        if ns_ev.size > 0:
            w_n = 2.0 * ns_ev + 1.0
            # (half_p, k) @ (k, half_c)
            core = (pp[ns_ev, m, :].T * w_n[None, :]) @ pc[ns_ev, m, :]
            i_even[m] = core * wc[None, :]
            an_even[m] = core.T * (wp[None, :] * inv_nph_p)
        ns_od = np.arange(m + 1, l_c + 1, 2)
        if ns_od.size > 0:
            w_n = 2.0 * ns_od + 1.0
            core = (pp[ns_od, m, :].T * w_n[None, :]) @ pc[ns_od, m, :]
            i_odd[m] = core * wc[None, :]
            an_odd[m] = core.T * (wp[None, :] * inv_nph_p)

    return (
        np.ascontiguousarray(i_even, dtype=np.float64),
        np.ascontiguousarray(i_odd, dtype=np.float64),
        np.ascontiguousarray(an_even, dtype=np.float64),
        np.ascontiguousarray(an_odd, dtype=np.float64),
    )


def _build_crossover_bridge_mats(
    p_c: int, k: complex, s_c: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact low-to-high (B) and high-to-low (A) crossover SHT matrices."""
    half_p = grid_p.n_th // 2
    up = grid_p.u_th[:half_p]
    wp = grid_p.w_th[:half_p]
    pp = _schmidt_pnm(p_c, up)

    ks = k * s_c
    # sc[n] = (k * s_c)^n / (2n-1)!!
    sc = np.ones(p_c + 1, dtype=np.complex128)
    for n in range(1, p_c + 1):
        sc[n] = sc[n - 1] * ks / float(2 * n - 1)

    ns = np.arange(p_c + 1, dtype=np.int32)
    neg_i = np.array([1.0, -1.0j, -1.0, 1.0j], dtype=np.complex128)[ns & 3]
    pos_i = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]

    b_mat = np.zeros((p_c + 1, half_p, p_c + 1), dtype=np.complex128)
    a_mat = np.zeros((p_c + 1, p_c + 1, half_p), dtype=np.complex128)
    w_phi_p = 2.0 * math.pi / float(grid_p.n_ph)

    for m in range(p_c + 1):
        for n in range(m, p_c + 1):
            b_mat[m, :, n] = (neg_i[n] * sc[n]) * pp[n, m, :]
            a_mat[m, n, :] = (pos_i[n] * sc[n] * w_phi_p) * (wp * pp[n, m, :])

    return (
        np.ascontiguousarray(b_mat.real, dtype=np.float64),
        np.ascontiguousarray(b_mat.imag, dtype=np.float64),
        np.ascontiguousarray(a_mat.real, dtype=np.float64),
        np.ascontiguousarray(a_mat.imag, dtype=np.float64),
    )


def _build_octant_phase_shifts(
    k: complex, parent_size: float, grid_p: _RokhlinGrid3D
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 8-child phase shifts ``exp(-/+ i k s . delta_c)`` on ``grid_p``."""
    hq = 0.25 * parent_size
    sh_up = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    sh_dn = np.empty((8, grid_p.n_dir), dtype=np.complex128)
    for oct_id in range(8):
        dx = hq if (oct_id & 1) else -hq
        dy = hq if (oct_id & 2) else -hq
        dz = hq if (oct_id & 4) else -hq
        dot = grid_p.dir_x * dx + grid_p.dir_y * dy + grid_p.dir_z * dz
        sh_up[oct_id] = np.exp(-1j * k * dot)
        sh_dn[oct_id] = np.exp(1j * k * dot)
    return (
        np.ascontiguousarray(sh_up.real, dtype=np.float64),
        np.ascontiguousarray(sh_up.imag, dtype=np.float64),
        np.ascontiguousarray(sh_dn.real, dtype=np.float64),
        np.ascontiguousarray(sh_dn.imag, dtype=np.float64),
    )


def _normalize_points_3d(
    pts: np.ndarray, layout: PointsLayout3D, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and unpack 3D coordinates into contiguous ``(x, y, z)`` arrays."""
    coords, _ = normalize_points(pts, dim=3, layout=layout, name=name)
    return (
        np.ascontiguousarray(coords[0], dtype=np.float64),
        np.ascontiguousarray(coords[1], dtype=np.float64),
        np.ascontiguousarray(coords[2], dtype=np.float64),
    )


def _normalize_dipoles_3d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout3D,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    | None
):
    """Normalize optional 3D dipole inputs into contiguous
    ``(pxr, pxi, pyr, pyi, pzr, pzi)``.
    """
    if dipoles is not None:
        if dipstr is not None or dipvec is not None:
            raise ValueError(
                "Provide either 'dipoles' or ('dipstr', 'dipvec'), not both."
            )
        arr = np.asarray(dipoles, dtype=np.complex128)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be 2D, got shape {arr.shape}")
        if layout == "3xN" or (layout == "auto" and arr.shape == (3, n_src)):
            if arr.shape != (3, n_src):
                raise ValueError(
                    f"dipoles expected shape (3, {n_src}), got {arr.shape}"
                )
            vec = arr
        elif layout == "Nx3" or (layout == "auto" and arr.shape == (n_src, 3)):
            if arr.shape != (n_src, 3):
                raise ValueError(
                    f"dipoles expected shape ({n_src}, 3), got {arr.shape}"
                )
            vec = arr.T
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        return (
            np.ascontiguousarray(vec[0].real, dtype=np.float64),
            np.ascontiguousarray(vec[0].imag, dtype=np.float64),
            np.ascontiguousarray(vec[1].real, dtype=np.float64),
            np.ascontiguousarray(vec[1].imag, dtype=np.float64),
            np.ascontiguousarray(vec[2].real, dtype=np.float64),
            np.ascontiguousarray(vec[2].imag, dtype=np.float64),
        )
    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=np.complex128).ravel()
    if ds.size != n_src:
        raise ValueError(f"dipstr length {ds.size} != n_src {n_src}")
    vx, vy, vz = _normalize_points_3d(dipvec, layout, "dipvec")
    if vx.size != n_src:
        raise ValueError(f"dipvec length {vx.size} != n_src {n_src}")
    px = ds * vx
    py = ds * vy
    pz = ds * vz
    return (
        np.ascontiguousarray(px.real, dtype=np.float64),
        np.ascontiguousarray(px.imag, dtype=np.float64),
        np.ascontiguousarray(py.real, dtype=np.float64),
        np.ascontiguousarray(py.imag, dtype=np.float64),
        np.ascontiguousarray(pz.real, dtype=np.float64),
        np.ascontiguousarray(pz.imag, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Fallback Helpers (Tree, Lists, Operators)
# ---------------------------------------------------------------------------


def _build_octree_and_lists_numpy(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    same_src_tgt: bool,
    root_cx: float,
    root_cy: float,
    root_cz: float,
    root_size: float,
    ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy adaptive 3D octree and exact Lists 1--4 builder."""
    src = np.vstack((sx, sy, sz))
    tgt = None if same_src_tgt else np.vstack((tx, ty, tz))
    tree = build_adaptive_tree_numpy(
        3,
        src,
        tgt,
        np.array([root_cx, root_cy, root_cz], dtype=np.float64),
        float(root_size),
        int(ncrit),
        int(max_level),
    )
    return adaptive_tree_to_pair_dict(tree, key_style="wh3d")


def _eval_psi_tilde_batch_np(
    p: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Vectorized NumPy evaluation of ``Psi_tilde_n^m`` -> shape ``(N, (p+1)^2)``."""
    n_pts = dx.size
    nmodes = (p + 1) * (p + 1)
    out = np.zeros((n_pts, nmodes), dtype=np.complex128)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    u = np.where(r > 0.0, dz / np.where(r > 0.0, r, 1.0), 1.0)
    phi = np.arctan2(dy, dx)
    p_mat = _schmidt_pnm(p, u)  # (p+1, p+1, N)

    jh = np.empty((p + 1, n_pts), dtype=np.complex128)
    for i in range(n_pts):
        jh[:, i] = _scaled_jn_hat(p, k * float(r[i]))

    rp = np.ones(n_pts, dtype=np.float64)
    rs = r / rscale
    for n in range(p + 1):
        fac = rp * jh[n]
        base = n * n + n
        out[:, base] = fac * p_mat[n, 0]
        for m in range(1, n + 1):
            em = np.exp(1j * m * phi)
            a = fac * p_mat[n, m]
            out[:, base + m] = a * em
            out[:, base - m] = a * np.conj(em)
        rp = rp * rs
    return out


def _eval_phi_tilde_batch_np(
    p: int, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, k: complex, rscale: float
) -> np.ndarray:
    """Vectorized NumPy evaluation of ``Phi_tilde_n^m`` -> shape ``(N, (p+1)^2)``."""
    n_pts = dx.size
    nmodes = (p + 1) * (p + 1)
    out = np.zeros((n_pts, nmodes), dtype=np.complex128)
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    u = dz / r
    phi = np.arctan2(dy, dx)
    p_mat = _schmidt_pnm(p, u)

    h = np.empty((p + 1, n_pts), dtype=np.complex128)
    h[0] = np.exp(1j * k * r) / r
    if p >= 1:
        h[1] = (rscale / r) * (1.0 - 1j * k * r) * h[0]
    ks2 = (k * rscale) ** 2
    sr = rscale / r
    for n in range(2, p + 1):
        h[n] = sr * h[n - 1] - (ks2 / ((2 * n - 1) * (2 * n - 3))) * h[n - 2]

    for n in range(p + 1):
        base = n * n + n
        out[:, base] = h[n] * p_mat[n, 0]
        for m in range(1, n + 1):
            em = np.exp(1j * m * phi)
            a = h[n] * p_mat[n, m]
            out[:, base + m] = a * em
            out[:, base - m] = a * np.conj(em)
    return out


def _modal_deriv_np(
    p: int, kind: int, k: complex, rscale: float, arr: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy modal derivative of ``arr``: ``((p+2)^2,)`` -> ``((p+1)^2,)``."""
    nmodes = (p + 1) * (p + 1)
    dx = np.zeros(nmodes, dtype=np.complex128)
    dy = np.zeros(nmodes, dtype=np.complex128)
    dz = np.zeros(nmodes, dtype=np.complex128)
    inv_s = 1.0 / rscale
    ks2 = (k * rscale) ** 2

    for n in range(p + 1):
        if kind == 0:
            cdn: complex = inv_s
            cup: complex = ks2 * inv_s / float((2 * n + 1) * (2 * n + 3))
        else:
            cdn = (ks2 * inv_s / float((2 * n - 1) * (2 * n + 1))) if n >= 1 else 0.0
            cup = inv_s
        for m in range(-n, n + 1):
            idx = n * n + n + m
            z_val = 0.0j
            if n >= 1 and abs(m) <= n - 1:
                z_val += (
                    math.sqrt(n * n - m * m)
                    * cdn
                    * arr[(n - 1) * (n - 1) + (n - 1) + m]
                )
            z_val -= (
                math.sqrt((n + 1) ** 2 - m * m)
                * cup
                * arr[(n + 1) * (n + 1) + (n + 1) + m]
            )
            dz[idx] = z_val

            if m >= 0:
                v = (n - m - 1) * (n - m)
                a_dn = -math.sqrt(v) if v > 0 else 0.0
                a_up = math.sqrt((n + m + 1) * (n + m + 2))
            else:
                mm = -m
                a_dn = math.sqrt((n + mm - 1) * (n + mm))
                a_up = -math.sqrt((n - mm + 1) * (n - mm + 2))
            dp = 0.0j
            if n >= 1 and abs(m + 1) <= n - 1 and a_dn != 0.0:
                dp += a_dn * cdn * arr[(n - 1) * (n - 1) + (n - 1) + (m + 1)]
            dp -= a_up * cup * arr[(n + 1) * (n + 1) + (n + 1) + (m + 1)]

            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                b_dn = -math.sqrt(v) if v > 0 else 0.0
                b_up = math.sqrt((n + mm + 1) * (n + mm + 2))
            else:
                b_dn = math.sqrt((n + m - 1) * (n + m))
                b_up = -math.sqrt((n - m + 1) * (n - m + 2))
            dm = 0.0j
            if n >= 1 and abs(m - 1) <= n - 1 and b_dn != 0.0:
                dm += b_dn * cdn * arr[(n - 1) * (n - 1) + (n - 1) + (m - 1)]
            dm -= b_up * cup * arr[(n + 1) * (n + 1) + (n + 1) + (m - 1)]

            dx[idx] = 0.5 * (dp + dm)
            dy[idx] = -0.5j * (dp - dm)
    return dx, dy, dz


def _modal_deriv_transpose_np(
    p: int, kind: int, k: complex, rscale: float, coeff: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact transpose of :func:`_modal_deriv_np` for gradient evaluation."""
    nmodes1 = (p + 2) * (p + 2)
    cx = np.zeros(nmodes1, dtype=np.complex128)
    cy = np.zeros(nmodes1, dtype=np.complex128)
    cz = np.zeros(nmodes1, dtype=np.complex128)
    inv_s = 1.0 / rscale
    ks2 = (k * rscale) ** 2

    for n in range(p + 1):
        if kind == 0:
            cdn: complex = inv_s
            cup: complex = ks2 * inv_s / float((2 * n + 1) * (2 * n + 3))
        else:
            cdn = (ks2 * inv_s / float((2 * n - 1) * (2 * n + 1))) if n >= 1 else 0.0
            cup = inv_s
        for m in range(-n, n + 1):
            val = coeff[n * n + n + m]
            if val == 0.0j:
                continue
            dn_v = cdn * val
            up_v = cup * val
            if n >= 1 and abs(m) <= n - 1:
                cz[(n - 1) * (n - 1) + (n - 1) + m] += (
                    math.sqrt(n * n - m * m) * dn_v
                )
            cz[(n + 1) * (n + 1) + (n + 1) + m] -= (
                math.sqrt((n + 1) ** 2 - m * m) * up_v
            )

            if m >= 0:
                v = (n - m - 1) * (n - m)
                a_dn = -math.sqrt(v) if v > 0 else 0.0
                a_up = math.sqrt((n + m + 1) * (n + m + 2))
            else:
                mm = -m
                a_dn = math.sqrt((n + mm - 1) * (n + mm))
                a_up = -math.sqrt((n - mm + 1) * (n - mm + 2))
            if n >= 1 and abs(m + 1) <= n - 1 and a_dn != 0.0:
                t = 0.5 * a_dn * dn_v
                id_ = (n - 1) * (n - 1) + (n - 1) + (m + 1)
                cx[id_] += t
                cy[id_] += -1j * t
            t = -0.5 * a_up * up_v
            id_ = (n + 1) * (n + 1) + (n + 1) + (m + 1)
            cx[id_] += t
            cy[id_] += -1j * t

            if m <= 0:
                mm = -m
                v = (n - mm - 1) * (n - mm)
                b_dn = -math.sqrt(v) if v > 0 else 0.0
                b_up = math.sqrt((n + mm + 1) * (n + mm + 2))
            else:
                b_dn = math.sqrt((n + m - 1) * (n + m))
                b_up = -math.sqrt((n - m + 1) * (n - m + 2))
            if n >= 1 and abs(m - 1) <= n - 1 and b_dn != 0.0:
                t = 0.5 * b_dn * dn_v
                id_ = (n - 1) * (n - 1) + (n - 1) + (m - 1)
                cx[id_] += t
                cy[id_] += 1j * t
            t = -0.5 * b_up * up_v
            id_ = (n + 1) * (n + 1) + (n + 1) + (m - 1)
            cx[id_] += t
            cy[id_] += 1j * t
    return cx, cy, cz


def _apply_block_wigner_np(
    p: int,
    d_flat: np.ndarray,
    d_off: np.ndarray,
    vec: np.ndarray,
    adjoint: bool = False,
) -> np.ndarray:
    """Apply block-diagonal Wigner matrix ``D`` (or ``D^H``) to ``vec``
    of shape ``(..., (p+1)^2)``.
    """
    out = np.empty_like(vec)
    for n in range(p + 1):
        sz = 2 * n + 1
        base = n * n
        off = int(d_off[n])
        dn = d_flat[off : off + sz * sz].reshape(sz, sz)
        mat = np.conj(dn).T if adjoint else dn
        out[..., base : base + sz] = vec[..., base : base + sz] @ mat.T
    return out


# ---------------------------------------------------------------------------
# 6. Public Configuration, Result, and Reusable Wideband 3D FMM Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidebandHelmholtz3DConfig:
    """Configuration for :class:`WidebandHelmholtz3DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance (``1e-13 <= tol < 1``).
    ncrit:
        Optional maximum leaf capacity. When ``None``, automatically selected
        from ``(n_src, n_tgt, tol, k * D)``.
    max_level:
        Maximum octree depth (``1 <= max_level <= 20``).
    normalization:
        ``"green"`` (:math:`e^{ikr} / (4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr} / r`).
    crossover_kh:
        Optional manual low-to-high frequency crossover ``Re(k) * H``.
        When ``None``, automatically selected for FP64 stability at ``tol``.
    use_native_c:
        Prefer the compiled C99+OpenMP backend when a C compiler is available.
    num_threads:
        Optional OpenMP thread count (defaults to runtime OpenMP max threads).
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).
    """

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 20
    normalization: Helmholtz3DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout3D = "auto"

    def __post_init__(self) -> None:
        kc = complex(self.k)
        if abs(kc) == 0.0:
            raise ValueError("k must be nonzero")
        if kc.imag < 0.0:
            raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
        if not (0.0 < self.tol < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {self.tol!r}")
        if self.ncrit is not None and self.ncrit < 1:
            raise ValueError(f"ncrit must be >= 1, got {self.ncrit!r}")
        if not (1 <= self.max_level <= 20):
            raise ValueError(
                f"max_level must lie in [1, 20], got {self.max_level!r}"
            )
        if self.normalization not in ("green", "raw"):
            raise ValueError(f"Unsupported normalization {self.normalization!r}")
        if self.crossover_kh is not None and self.crossover_kh <= 0.0:
            raise ValueError(
                f"crossover_kh must be positive, got {self.crossover_kh!r}"
            )
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads!r}")


@dataclass(frozen=True)
class WidebandHelmholtz3DResult:
    """Output container returned by :meth:`WidebandHelmholtz3DFMM.evaluate`.

    Parameters
    ----------
    potential:
        Complex potential array of shape ``(n_tgt,)``.
    grad:
        Complex gradient array of shape ``(3, n_tgt)`` when ``pg == 2``,
        otherwise ``None``.
    timings:
        Dictionary of stage wall-clock times in seconds (``tree_s``,
        ``setup_s``, ``near_s``, ``far_s``, ``p2m_s``, ``upward_s``,
        ``m2l_s``, ``downward_s``, ``l2p_s``, ``list3_s``, ``list4_s``,
        ``eval_s``, ``total_s``).
    stats:
        Dictionary of tree, regime, and peak far-field memory diagnostics.
    """

    potential: np.ndarray
    grad: np.ndarray | None
    timings: dict[str, float]
    stats: dict[str, Any]


@dataclass
class _LevelOp3D:
    """Precomputed per-level operators and interaction plans for level ``ell``."""

    level: int
    box_size: float
    is_high: bool
    p: int  # Low-freq spherical harmonic order (or 0 if high)
    rscale: float
    grid: _RokhlinGrid3D | None
    # Low-freq operators
    pw_z: _PWAxisPlan | None = None
    pw_y: _PWAxisPlan | None = None
    pw_x: _PWAxisPlan | None = None
    m2l_cones: (
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None
    ) = None
    # High-freq operators
    rokhlin_cousins: (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None
    ) = None
    # Parent-to-child transfers (stored on parent level ell for child ell+1)
    coax_m2m_r: np.ndarray | None = None
    coax_m2m_i: np.ndarray | None = None
    coax_l2l_r: np.ndarray | None = None
    coax_l2l_i: np.ndarray | None = None
    i_even: np.ndarray | None = None
    i_odd: np.ndarray | None = None
    an_even: np.ndarray | None = None
    an_odd: np.ndarray | None = None
    bridge_b_r: np.ndarray | None = None
    bridge_b_i: np.ndarray | None = None
    bridge_a_r: np.ndarray | None = None
    bridge_a_i: np.ndarray | None = None
    sh_up_r: np.ndarray | None = None
    sh_up_i: np.ndarray | None = None
    sh_dn_r: np.ndarray | None = None
    sh_dn_i: np.ndarray | None = None
    l_eff_list34: int = 0
    # Precomputed Loopty high-frequency descriptors
    rokhlin_n_dir_pad: int = 0
    rokhlin_sx_t: np.ndarray | None = None
    rokhlin_sy_t: np.ndarray | None = None
    rokhlin_sz_t: np.ndarray | None = None
    rokhlin_p_src_rows: Any | None = None
    rokhlin_p_tgt_rows: Any | None = None
    p2m_leaf_cx: np.ndarray | None = None
    p2m_leaf_cy: np.ndarray | None = None
    p2m_leaf_cz: np.ndarray | None = None
    p2m_leaf_src_rows: Any | None = None
    l2p_tgt_idx: np.ndarray | None = None
    l2p_tgt_loc: np.ndarray | None = None
    l2p_rx: np.ndarray | None = None
    l2p_ry: np.ndarray | None = None
    l2p_rz: np.ndarray | None = None


class WidebandHelmholtz3DFMM:
    """Reusable compiled C99+OpenMP 3D wideband Helmholtz FMM evaluator.

    Builds the adaptive 3D octree, exact List-1/2/3/4 interaction graphs, and
    frequency-adaptive level operators once in ``__init__``. Subsequent calls
    to :meth:`evaluate` are thread-safe and stream multipole/local buffers
    level-by-level to keep peak memory strictly bounded.

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    config:
        Optional :class:`WidebandHelmholtz3DConfig`.
    """

    def __init__(
        self,
        sources: np.ndarray,
        *,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz3DConfig | None = None,
    ) -> None:
        self._cfg = config if config is not None else WidebandHelmholtz3DConfig()
        self._k = complex(self._cfg.k)
        self._tol = float(self._cfg.tol)
        self._alpha = _INV_4PI if self._cfg.normalization == "green" else 1.0
        self._lib = _load_c_lib() if self._cfg.use_native_c else None
        self._backend = "c99_openmp" if self._lib is not None else "numpy"
        self._num_threads = (
            int(self._cfg.num_threads) if self._cfg.num_threads is not None else 0
        )

        sx, sy, sz = _normalize_points_3d(
            sources, self._cfg.points_layout, "sources"
        )
        self._n_src = int(sx.size)
        if targets is None:
            self._same_src_tgt = True
            tx, ty, tz = sx, sy, sz
            self._n_tgt = self._n_src
        else:
            self._same_src_tgt = False
            tx, ty, tz = _normalize_points_3d(
                targets, self._cfg.points_layout, "targets"
            )
            self._n_tgt = int(tx.size)

        # Bounding cube
        t_tree0 = time.perf_counter()
        if self._n_src == 0 and self._n_tgt == 0:
            root_cx, root_cy, root_cz, root_size = 0.0, 0.0, 0.0, 1.0
        else:
            all_x = sx if self._same_src_tgt else np.concatenate([sx, tx])
            all_y = sy if self._same_src_tgt else np.concatenate([sy, ty])
            all_z = sz if self._same_src_tgt else np.concatenate([sz, tz])
            xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            zmin, zmax = float(np.min(all_z)), float(np.max(all_z))
            root_cx = 0.5 * (xmin + xmax)
            root_cy = 0.5 * (ymin + ymax)
            root_cz = 0.5 * (zmin + zmax)
            span = max(xmax - xmin, ymax - ymin, zmax - zmin, 1e-12)
            root_size = span * (1.0 + 1e-7)

        self._root_size = root_size
        kd_est = abs(self._k) * root_size
        self._ncrit = (
            int(self._cfg.ncrit)
            if self._cfg.ncrit is not None
            else _select_default_ncrit(self._n_src, self._n_tgt, self._tol, kd_est)
        )

        # Build octree & Lists 1-4
        if self._lib is not None and (self._n_src > 0 or self._n_tgt > 0):
            src_perm = np.empty(max(self._n_src, 1), dtype=np.int32)
            tgt_perm = np.empty(max(self._n_tgt, 1), dtype=np.int32)
            nb_arr = np.zeros(1, dtype=np.int32)
            nl_arr = np.zeros(1, dtype=np.int32)
            ml_arr = np.zeros(1, dtype=np.int32)
            tree_h = np.zeros(1, dtype=np.int64)
            rc = int(
                self._lib.build_octree_3d_c(
                    self._n_src,
                    sx,
                    sy,
                    sz,
                    self._n_tgt,
                    tx,
                    ty,
                    tz,
                    1 if self._same_src_tgt else 0,
                    root_cx,
                    root_cy,
                    root_cz,
                    root_size,
                    self._ncrit,
                    self._cfg.max_level,
                    src_perm,
                    tgt_perm,
                    nb_arr,
                    nl_arr,
                    ml_arr,
                    tree_h,
                )
            )
            if rc != 0:
                raise MemoryError("3D octree allocation failed")
            tree_handle = int(tree_h[0])
            n_boxes = int(nb_arr[0])
            self._n_boxes = n_boxes
            self._n_leaves = int(nl_arr[0])
            self._max_level = int(ml_arr[0])
            self._parent = np.empty(n_boxes, dtype=np.int32)
            self._level = np.empty(n_boxes, dtype=np.int32)
            self._ix = np.empty(n_boxes, dtype=np.int32)
            self._iy = np.empty(n_boxes, dtype=np.int32)
            self._iz = np.empty(n_boxes, dtype=np.int32)
            self._children = np.empty((n_boxes, 8), dtype=np.int32)
            self._is_leaf = np.empty(n_boxes, dtype=np.int32)
            self._src_start = np.empty(n_boxes, dtype=np.int32)
            self._src_end = np.empty(n_boxes, dtype=np.int32)
            self._tgt_start = np.empty(n_boxes, dtype=np.int32)
            self._tgt_end = np.empty(n_boxes, dtype=np.int32)
            self._cx = np.empty(n_boxes, dtype=np.float64)
            self._cy = np.empty(n_boxes, dtype=np.float64)
            self._cz = np.empty(n_boxes, dtype=np.float64)
            self._size = np.empty(n_boxes, dtype=np.float64)
            try:
                self._lib.export_octree_3d_c(
                    tree_handle,
                    self._parent,
                    self._level,
                    self._ix,
                    self._iy,
                    self._iz,
                    self._children.ravel(),
                    self._is_leaf,
                    self._src_start,
                    self._src_end,
                    self._tgt_start,
                    self._tgt_end,
                    self._cx,
                    self._cy,
                    self._cz,
                    self._size,
                )
                lists_h = np.zeros(1, dtype=np.int64)
                rc_l = int(self._lib.build_lists_3d_c(tree_handle, lists_h))
                lists_handle = int(lists_h[0])
                if rc_l != 0 or lists_handle == 0:
                    raise MemoryError("3D interaction list allocation failed")
                try:
                    n1_arr = np.zeros(1, dtype=np.int32)
                    n2_arr = np.zeros(1, dtype=np.int32)
                    n3_arr = np.zeros(1, dtype=np.int32)
                    n4_arr = np.zeros(1, dtype=np.int32)
                    self._lib.get_list_counts_3d_c(
                        lists_handle,
                        n1_arr,
                        n2_arr,
                        n3_arr,
                        n4_arr,
                    )
                    n1, n2, n3, n4 = (
                        int(n1_arr[0]),
                        int(n2_arr[0]),
                        int(n3_arr[0]),
                        int(n4_arr[0]),
                    )
                    l1_t = np.empty(max(n1, 1), dtype=np.int32)
                    l1_s = np.empty(max(n1, 1), dtype=np.int32)
                    l2_t = np.empty(max(n2, 1), dtype=np.int32)
                    l2_s = np.empty(max(n2, 1), dtype=np.int32)
                    l3_t = np.empty(max(n3, 1), dtype=np.int32)
                    l3_s = np.empty(max(n3, 1), dtype=np.int32)
                    l4_t = np.empty(max(n4, 1), dtype=np.int32)
                    l4_s = np.empty(max(n4, 1), dtype=np.int32)
                    self._lib.export_lists_3d_c(
                        lists_handle,
                        l1_t,
                        l1_s,
                        l2_t,
                        l2_s,
                        l3_t,
                        l3_s,
                        l4_t,
                        l4_s,
                    )
                    l1_t, l1_s = l1_t[:n1], l1_s[:n1]
                    l2_t, l2_s = l2_t[:n2], l2_s[:n2]
                    l3_t, l3_s = l3_t[:n3], l3_s[:n3]
                    l4_t, l4_s = l4_t[:n4], l4_s[:n4]
                finally:
                    self._lib.free_lists_3d_c(lists_handle)
            finally:
                self._lib.free_octree_3d_c(tree_handle)
            self._src_perm = src_perm[: self._n_src]
            self._tgt_perm = tgt_perm[: self._n_tgt]
        else:
            td = _build_octree_and_lists_numpy(
                sx,
                sy,
                sz,
                tx,
                ty,
                tz,
                self._same_src_tgt,
                root_cx,
                root_cy,
                root_cz,
                root_size,
                self._ncrit,
                self._cfg.max_level,
            )
            self._n_boxes = td["n_boxes"]
            self._n_leaves = td["n_leaves"]
            self._max_level = td["max_level"]
            self._parent = td["parent"]
            self._level = td["level"]
            self._ix = td["ix"]
            self._iy = td["iy"]
            self._iz = td["iz"]
            self._children = td["children"]
            self._is_leaf = td["is_leaf"]
            self._src_start = td["src_start"]
            self._src_end = td["src_end"]
            self._tgt_start = td["tgt_start"]
            self._tgt_end = td["tgt_end"]
            self._cx = td["cx"]
            self._cy = td["cy"]
            self._cz = td["cz"]
            self._size = td["size"]
            self._src_perm = td["src_perm"]
            self._tgt_perm = td["tgt_perm"]
            l1_t, l1_s = td["l1_tgt"], td["l1_src"]
            l2_t, l2_s = td["l2_tgt"], td["l2_src"]
            l3_t, l3_s = td["l3_tgt"], td["l3_src"]
            l4_t, l4_s = td["l4_tgt"], td["l4_src"]

        # Leaf-contiguous SoA coordinates
        self._sx_ord = np.ascontiguousarray(sx[self._src_perm], dtype=np.float64)
        self._sy_ord = np.ascontiguousarray(sy[self._src_perm], dtype=np.float64)
        self._sz_ord = np.ascontiguousarray(sz[self._src_perm], dtype=np.float64)
        if self._same_src_tgt:
            self._tx_ord = self._sx_ord
            self._ty_ord = self._sy_ord
            self._tz_ord = self._sz_ord
        else:
            self._tx_ord = np.ascontiguousarray(tx[self._tgt_perm], dtype=np.float64)
            self._ty_ord = np.ascontiguousarray(ty[self._tgt_perm], dtype=np.float64)
            self._tz_ord = np.ascontiguousarray(tz[self._tgt_perm], dtype=np.float64)

        self._tree_s = time.perf_counter() - t_tree0

        # Setup stage: build CSR interaction lists and adaptive level operators.
        t_setup0 = time.perf_counter()
        self._build_csr_and_level_ops(l1_t, l1_s, l2_t, l2_s, l3_t, l3_s, l4_t, l4_s)
        self._setup_s = time.perf_counter() - t_setup0

    def _build_csr_and_level_ops(
        self,
        l1_t: np.ndarray,
        l1_s: np.ndarray,
        l2_t: np.ndarray,
        l2_s: np.ndarray,
        l3_t: np.ndarray,
        l3_s: np.ndarray,
        l4_t: np.ndarray,
        l4_s: np.ndarray,
    ) -> None:
        """Organize Lists 1--4 into CSR buffers and precompute level operators."""
        # 1. Promote small List-3 / leaf-target List-4 pairs directly into List-1 P2P
        # (cheaper and exact when source or target count is below harmonic cost).
        p2p_thresh = 48
        extra_l1_t: list[np.ndarray] = []
        extra_l1_s: list[np.ndarray] = []
        if l3_s.size > 0:
            ns_l3 = self._src_end[l3_s] - self._src_start[l3_s]
            small_l3 = ns_l3 <= p2p_thresh
            if np.any(small_l3):
                extra_l1_t.append(l3_t[small_l3])
                extra_l1_s.append(l3_s[small_l3])
                l3_t = l3_t[~small_l3]
                l3_s = l3_s[~small_l3]
        if l4_t.size > 0:
            nt_l4 = self._tgt_end[l4_t] - self._tgt_start[l4_t]
            small_l4 = (self._is_leaf[l4_t] == 1) & (nt_l4 <= p2p_thresh)
            if np.any(small_l4):
                extra_l1_t.append(l4_t[small_l4])
                extra_l1_s.append(l4_s[small_l4])
                l4_t = l4_t[~small_l4]
                l4_s = l4_s[~small_l4]
        if extra_l1_t:
            l1_t = np.concatenate([l1_t, *extra_l1_t])
            l1_s = np.concatenate([l1_s, *extra_l1_s])

        # List 1 CSR grouped by target leaf (sorted by tgt_start so leaves
        # partition [0, n_tgt) contiguously for zero-copy Loopty Rows views).
        tgt_leaves = np.flatnonzero(
            (self._is_leaf == 1) & (self._tgt_end > self._tgt_start)
        ).astype(np.int32)
        if tgt_leaves.size > 0:
            tgt_leaves = tgt_leaves[np.argsort(self._tgt_start[tgt_leaves])]
        self._l1_tgt_leaves = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
        leaf_to_l1 = np.full(self._n_boxes, -1, dtype=np.int32)
        leaf_to_l1[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
        if l1_t.size > 0:
            order = np.argsort(leaf_to_l1[l1_t], kind="stable")
            l1_t_s = l1_t[order]
            l1_s_s = l1_s[order]
            counts = np.bincount(leaf_to_l1[l1_t_s], minlength=tgt_leaves.size)
            ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
            np.cumsum(counts, out=ptr[1:])
            self._l1_ptr = ptr
            self._l1_src_boxes = np.ascontiguousarray(l1_s_s, dtype=np.int32)
        else:
            self._l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)
            self._l1_src_boxes = np.empty(0, dtype=np.int32)

        # 2. Level-local indexing for levels 2..max_level
        self._level_boxes: dict[int, np.ndarray] = {}
        self._box_to_loc = np.full(self._n_boxes, -1, dtype=np.int32)
        self._level_src_leaves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_tgt_leaves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for ell in range(2, self._max_level + 1):
            b_ids = np.flatnonzero(self._level == ell).astype(np.int32)
            self._level_boxes[ell] = b_ids
            self._box_to_loc[b_ids] = np.arange(b_ids.size, dtype=np.int32)

            sl_mask = (self._is_leaf[b_ids] == 1) & (
                self._src_end[b_ids] > self._src_start[b_ids]
            )
            sl_loc = np.flatnonzero(sl_mask).astype(np.int32)
            self._level_src_leaves[ell] = (
                np.ascontiguousarray(b_ids[sl_loc], dtype=np.int32),
                np.ascontiguousarray(sl_loc, dtype=np.int32),
            )

            tl_mask = (self._is_leaf[b_ids] == 1) & (
                self._tgt_end[b_ids] > self._tgt_start[b_ids]
            )
            tl_loc = np.flatnonzero(tl_mask).astype(np.int32)
            self._level_tgt_leaves[ell] = (
                np.ascontiguousarray(b_ids[tl_loc], dtype=np.int32),
                np.ascontiguousarray(tl_loc, dtype=np.int32),
            )

        for ell in range(2, self._max_level):
            p_ids = self._level_boxes[ell]
            c_ids = self._level_boxes[ell + 1]
            ch_raw = self._children[p_ids]  # (n_p, 8)
            pc_loc = np.where(
                ch_raw >= 0, self._box_to_loc[np.maximum(ch_raw, 0)], -1
            ).astype(np.int32)
            self._parent_children_loc[ell] = np.ascontiguousarray(
                pc_loc, dtype=np.int32
            )

            par_of_c = self._parent[c_ids]
            par_loc = self._box_to_loc[par_of_c].astype(np.int32)
            oct_c = (
                (self._ix[c_ids] & 1)
                | ((self._iy[c_ids] & 1) << 1)
                | ((self._iz[c_ids] & 1) << 2)
            ).astype(np.int32)
            self._child_parent_loc[ell + 1] = (
                np.ascontiguousarray(par_loc, dtype=np.int32),
                np.ascontiguousarray(oct_c, dtype=np.int32),
            )

        # 3. Group List 3 by source box level, List 4 by target box level
        self._l3_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l3_s.size > 0:
            s_lvls = self._level[l3_s]
            for ell in range(2, self._max_level + 1):
                m = s_lvls == ell
                if not np.any(m):
                    continue
                lt = l3_t[m]
                ls = l3_s[m]
                uniq_t, inv = np.unique(lt, return_inverse=True)
                ord_ = np.argsort(inv, kind="stable")
                ls_o = ls[ord_]
                cnt = np.bincount(inv[ord_], minlength=uniq_t.size)
                ptr = np.zeros(uniq_t.size + 1, dtype=np.int32)
                np.cumsum(cnt, out=ptr[1:])
                self._l3_by_level[ell] = (
                    np.ascontiguousarray(uniq_t, dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(ls_o, dtype=np.int32),
                    np.ascontiguousarray(self._box_to_loc[ls_o], dtype=np.int32),
                )

        self._l4_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l4_t.size > 0:
            t_lvls = self._level[l4_t]
            for ell in range(2, self._max_level + 1):
                m = t_lvls == ell
                if not np.any(m):
                    continue
                lt = l4_t[m]
                ls = l4_s[m]
                uniq_t, inv = np.unique(lt, return_inverse=True)
                ord_ = np.argsort(inv, kind="stable")
                ls_o = ls[ord_]
                cnt = np.bincount(inv[ord_], minlength=uniq_t.size)
                ptr = np.zeros(uniq_t.size + 1, dtype=np.int32)
                np.cumsum(cnt, out=ptr[1:])
                self._l4_by_level[ell] = (
                    np.ascontiguousarray(uniq_t, dtype=np.int32),
                    np.ascontiguousarray(self._box_to_loc[uniq_t], dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(ls_o, dtype=np.int32),
                )

        # 4. Select low- vs high-frequency regime per level & build operators
        kh_cross = _select_crossover_kh(self._tol, self._cfg.crossover_kh)
        self._level_ops: dict[int, _LevelOp3D] = {}
        max_low_p = 0

        for ell in range(2, self._max_level + 1):
            b_ids = self._level_boxes[ell]
            h_ell = self._root_size / float(1 << ell)
            kr_h = self._k.real * h_ell
            ki_h = self._k.imag * h_ell
            # High-frequency Rokhlin regime needs kr*H >= kh_cross and mild damping.
            # (ki*H <= 2.5 keeps exp(0.866 * ki * H) <= 9 on S^2, zero FP64 loss).
            is_high = (kr_h >= kh_cross) and (ki_h <= 2.5)
            rscale = 0.5 * math.sqrt(3.0) * h_ell
            if is_high:
                l_bw = _select_rokhlin_bandwidth(self._k, h_ell, self._tol)
                grid = _build_rokhlin_grid(self._k, h_ell, l_bw)
                # List 3/4 truncation for a point + one box (radius sqrt(3)/2 H).
                digits = max(2.0, -math.log10(max(min(self._tol, 1e-1), 1e-14)))
                x_half = 0.5 * math.sqrt(3.0) * abs(self._k) * h_ell
                l_eff = min(
                    l_bw,
                    max(
                        4,
                        math.ceil(
                                x_half
                                + 1.25
                                * (digits**0.75)
                                * (max(x_half, 1.0) ** (1.0 / 3.0))
                                + 2.0
                            ),
                    ),
                )
                self._level_ops[ell] = _LevelOp3D(
                    level=ell,
                    box_size=h_ell,
                    is_high=True,
                    p=0,
                    rscale=rscale,
                    grid=grid,
                    l_eff_list34=l_eff,
                )
            else:
                p_ord = _select_low_order(abs(self._k) * h_ell, self._tol)
                max_low_p = max(max_low_p, p_ord)
                self._level_ops[ell] = _LevelOp3D(
                    level=ell,
                    box_size=h_ell,
                    is_high=False,
                    p=p_ord,
                    rscale=rscale,
                    grid=None,
                )

        # Shared cached Wigner rotation tables for all low-frequency levels
        self._max_low_p = max_low_p
        if max_low_p > 0:
            (
                self._d_pos,
                self._d_neg,
                self._d_off,
                self._c_phi_tab,
                self._s_phi_tab,
            ) = _build_octant_wigner_tables(max_low_p)
            (
                self._rot_y_r,
                self._rot_y_i,
                self._rot_x_r,
                self._rot_x_i,
                self._rot_off,
            ) = _build_axis_wigner_tables(max_low_p)
        else:
            self._d_pos = self._d_neg = self._c_phi_tab = self._s_phi_tab = np.empty(
                0, dtype=np.float64
            )
            self._d_off = self._rot_off = np.empty(0, dtype=np.int32)
            self._rot_y_r = self._rot_y_i = self._rot_x_r = self._rot_x_i = np.empty(
                0, dtype=np.float64
            )

        # Group List-2 pairs by level and build M2L plans
        l2_by_lvl: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = self._level[l2_t]
            for ell in range(2, self._max_level + 1):
                m = l2_lvls == ell
                if np.any(m):
                    l2_by_lvl[ell] = (l2_t[m], l2_s[m])

        for ell, op in self._level_ops.items():
            n_lvl = self._level_boxes[ell].size
            if ell not in l2_by_lvl:
                continue
            lt_g, ls_g = l2_by_lvl[ell]
            lt_loc = self._box_to_loc[lt_g]
            ls_loc = self._box_to_loc[ls_g]
            dx = self._ix[lt_g] - self._ix[ls_g]
            dy = self._iy[lt_g] - self._iy[ls_g]
            dz = self._iz[lt_g] - self._iz[ls_g]

            if not op.is_high:
                op.pw_z, op.pw_y, op.pw_x = _build_pw_level_plans(
                    self._k, op.box_size, op.p, op.rscale, self._tol
                )
                # Partition List-2 pairs into 6 mutually exclusive cones:
                # ±z: |dz|>=2; ±y: |dz|<=1,|dy|>=2; ±x: |dz|<=1,|dy|<=1,|dx|>=2
                m_zp = dz >= 2
                m_zn = dz <= -2
                m_rem_z = (~m_zp) & (~m_zn)
                m_yp = m_rem_z & (dy >= 2)
                m_yn = m_rem_z & (dy <= -2)
                m_rem_y = m_rem_z & (~m_yp) & (~m_yn)
                m_xp = m_rem_y & (dx >= 2)
                m_xn = m_rem_y & (dx <= -2)

                def _build_cone_csr(
                    mask: np.ndarray,
                    du: np.ndarray,
                    dv: np.ndarray,
                    dw_abs: np.ndarray,
                    n_lvl_cur: int = n_lvl,
                    lt_cur: np.ndarray = lt_loc,
                    ls_cur: np.ndarray = ls_loc,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                    if not np.any(mask):
                        return (
                            np.zeros(n_lvl_cur + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        )
                    t_c = lt_cur[mask]
                    s_c = ls_cur[mask]
                    uv_c = ((du[mask] + 3) * 7 + (dv[mask] + 3)).astype(np.int32)
                    dw_c = dw_abs[mask].astype(np.int32)
                    ord_ = np.argsort(t_c, kind="stable")
                    t_c = t_c[ord_]
                    cnt = np.bincount(t_c, minlength=n_lvl_cur)
                    ptr = np.zeros(n_lvl_cur + 1, dtype=np.int32)
                    np.cumsum(cnt, out=ptr[1:])
                    return (
                        ptr,
                        np.ascontiguousarray(s_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(uv_c[ord_], dtype=np.int32),
                        np.ascontiguousarray(dw_c[ord_], dtype=np.int32),
                    )

                # Rotated frame offsets:
                # ±z: (u, v, w) = (dx, dy, dz)
                # ±y via R_y2z (x'=z, y'=x, z'=y): (u, v, w) = (dz, dx, dy)
                # ±x via R_x2z (x'=y, y'=z, z'=x): (u, v, w) = (dy, dz, dx)
                op.m2l_cones = {
                    "+z": _build_cone_csr(m_zp, dx, dy, dz),
                    "-z": _build_cone_csr(m_zn, dx, dy, -dz),
                    "+y": _build_cone_csr(m_yp, dz, dx, dy),
                    "-y": _build_cone_csr(m_yn, dz, dx, -dy),
                    "+x": _build_cone_csr(m_xp, dy, dz, dx),
                    "-x": _build_cone_csr(m_xn, dy, dz, -dx),
                }
            else:
                # Group List-2 pairs by canonical cousin offset (dx, dy, dz)
                code = ((dx + 3) * 49 + (dy + 3) * 7 + (dz + 3)).astype(np.int32)
                ord_ = np.argsort(code, kind="stable")
                code_s = code[ord_]
                src_s = ls_loc[ord_]
                tgt_s = lt_loc[ord_]
                uniq_codes, _starts, counts = np.unique(
                    code_s, return_index=True, return_counts=True
                )
                n_c = int(uniq_codes.size)
                c_ptr = np.zeros(n_c + 1, dtype=np.int32)
                np.cumsum(counts, out=c_ptr[1:])
                c_rad = np.empty(n_c, dtype=np.int32)
                c_dx = np.empty(n_c, dtype=np.float64)
                c_dy = np.empty(n_c, dtype=np.float64)
                c_dz = np.empty(n_c, dtype=np.float64)
                for idx_c, cc in enumerate(uniq_codes):
                    cc_i = int(cc)
                    ddx = (cc_i // 49) - 3
                    ddy = ((cc_i % 49) // 7) - 3
                    ddz = (cc_i % 7) - 3
                    r2 = ddx * ddx + ddy * ddy + ddz * ddz
                    c_rad[idx_c] = _R2_TO_RAD_ID[r2]
                    inv_r = 1.0 / math.sqrt(float(r2))
                    c_dx[idx_c] = ddx * inv_r
                    c_dy[idx_c] = ddy * inv_r
                    c_dz[idx_c] = ddz * inv_r
                op.rokhlin_cousins = (
                    c_rad,
                    c_dx,
                    c_dy,
                    c_dz,
                    c_ptr,
                    np.ascontiguousarray(src_s, dtype=np.int32),
                    np.ascontiguousarray(tgt_s, dtype=np.int32),
                )
                assert op.grid is not None
                n_dir = op.grid.n_dir
                n_dir_pad = (
                    (n_dir + ROKHLIN_TILE_WIDTH - 1) // ROKHLIN_TILE_WIDTH
                ) * ROKHLIN_TILE_WIDTH
                n_tiles = n_dir_pad // ROKHLIN_TILE_WIDTH
                op.rokhlin_n_dir_pad = n_dir_pad
                sx_pad = np.zeros(n_dir_pad, dtype=np.float64)
                sy_pad = np.zeros(n_dir_pad, dtype=np.float64)
                sz_pad = np.zeros(n_dir_pad, dtype=np.float64)
                sx_pad[:n_dir] = op.grid.dir_x
                sy_pad[:n_dir] = op.grid.dir_y
                sz_pad[:n_dir] = op.grid.dir_z
                op.rokhlin_sx_t = sx_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                op.rokhlin_sy_t = sy_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                op.rokhlin_sz_t = sz_pad.reshape(n_tiles, ROKHLIN_TILE_WIDTH)
                if self._lib is not None:
                    op.rokhlin_p_src_rows = _rows(
                        np.ascontiguousarray(src_s, dtype=np.int32), offsets=c_ptr
                    )
                    op.rokhlin_p_tgt_rows = _rows(
                        np.ascontiguousarray(tgt_s, dtype=np.int32), offsets=c_ptr
                    )

        # 4b. Precompute Loopty high-frequency leaf P2M & L2P descriptors
        for ell, op in self._level_ops.items():
            if not op.is_high:
                continue
            sl_ids, _sl_locs = self._level_src_leaves[ell]
            if sl_ids.size > 0:
                op.p2m_leaf_cx = np.ascontiguousarray(
                    self._cx[sl_ids], dtype=np.float64
                )
                op.p2m_leaf_cy = np.ascontiguousarray(
                    self._cy[sl_ids], dtype=np.float64
                )
                op.p2m_leaf_cz = np.ascontiguousarray(
                    self._cz[sl_ids], dtype=np.float64
                )
                sl_cnts = (self._src_end[sl_ids] - self._src_start[sl_ids]).astype(
                    np.int32
                )
                sl_ptr = np.zeros(sl_ids.size + 1, dtype=np.int32)
                np.cumsum(sl_cnts, out=sl_ptr[1:])
                sl_vals = np.concatenate(
                    [
                        np.arange(
                            int(self._src_start[b_id]),
                            int(self._src_end[b_id]),
                            dtype=np.int32,
                        )
                        for b_id in sl_ids
                    ]
                )
                if self._lib is not None:
                    op.p2m_leaf_src_rows = _rows(sl_vals, offsets=sl_ptr)

            tl_ids, tl_locs = self._level_tgt_leaves[ell]
            if tl_ids.size > 0:
                tl_cnts = (self._tgt_end[tl_ids] - self._tgt_start[tl_ids]).astype(
                    np.int32
                )
                tgt_idx = np.concatenate(
                    [
                        np.arange(
                            int(self._tgt_start[b_id]),
                            int(self._tgt_end[b_id]),
                            dtype=np.int32,
                        )
                        for b_id in tl_ids
                    ]
                )
                tgt_loc = np.repeat(tl_locs, tl_cnts).astype(np.int32)
                tgt_box = np.repeat(tl_ids, tl_cnts)
                op.l2p_tgt_idx = np.ascontiguousarray(tgt_idx, dtype=np.int32)
                op.l2p_tgt_loc = np.ascontiguousarray(tgt_loc, dtype=np.int32)
                op.l2p_rx = np.ascontiguousarray(
                    self._tx_ord[tgt_idx] - self._cx[tgt_box], dtype=np.float64
                )
                op.l2p_ry = np.ascontiguousarray(
                    self._ty_ord[tgt_idx] - self._cy[tgt_box], dtype=np.float64
                )
                op.l2p_rz = np.ascontiguousarray(
                    self._tz_ord[tgt_idx] - self._cz[tgt_box], dtype=np.float64
                )

        # 5. Build inter-level M2M/L2L transfer operators (stored on parent ell).
        for ell in range(2, self._max_level):
            op_p = self._level_ops[ell]
            op_c = self._level_ops[ell + 1]
            if not op_p.is_high and not op_c.is_high:
                delta = 0.25 * math.sqrt(3.0) * op_p.box_size
                (
                    op_p.coax_m2m_r,
                    op_p.coax_m2m_i,
                    op_p.coax_l2l_r,
                    op_p.coax_l2l_i,
                ) = _build_coaxial_m2m_l2l(
                    op_p.p, op_c.p, self._k, op_p.rscale, op_c.rscale, delta
                )
            elif op_p.is_high and op_c.is_high:
                assert op_p.grid is not None and op_c.grid is not None
                (
                    op_p.i_even,
                    op_p.i_odd,
                    op_p.an_even,
                    op_p.an_odd,
                ) = _build_rokhlin_polar_transfer(op_c.grid, op_p.grid)
                (
                    op_p.sh_up_r,
                    op_p.sh_up_i,
                    op_p.sh_dn_r,
                    op_p.sh_dn_i,
                ) = _build_octant_phase_shifts(self._k, op_p.box_size, op_p.grid)
            elif op_p.is_high and not op_c.is_high:
                # Exact crossover bridge (low-freq child -> high-freq parent)
                assert op_p.grid is not None
                (
                    op_p.bridge_b_r,
                    op_p.bridge_b_i,
                    op_p.bridge_a_r,
                    op_p.bridge_a_i,
                ) = _build_crossover_bridge_mats(
                    op_c.p, self._k, op_c.rscale, op_p.grid
                )
                (
                    op_p.sh_up_r,
                    op_p.sh_up_i,
                    op_p.sh_dn_r,
                    op_p.sh_dn_i,
                ) = _build_octant_phase_shifts(self._k, op_p.box_size, op_p.grid)

    def _p2p_list1_numpy(
        self,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List-1 near-field evaluator."""
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None
        kc = self._k

        for li, tb in enumerate(self._l1_tgt_leaves):
            ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
            p0, p1 = int(self._l1_ptr[li]), int(self._l1_ptr[li + 1])
            if ts >= te or p0 >= p1:
                continue
            tx = self._tx_ord[ts:te, None]
            ty = self._ty_ord[ts:te, None]
            tz = self._tz_ord[ts:te, None]
            for e in range(p0, p1):
                sb = int(self._l1_src_boxes[e])
                ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                dx = tx - self._sx_ord[None, ss:se]
                dy = ty - self._sy_ord[None, ss:se]
                dz = tz - self._sz_ord[None, ss:se]
                r2 = dx * dx + dy * dy + dz * dz
                mask = r2 > 0.0
                if self._same_src_tgt and sb == int(tb):
                    np.fill_diagonal(mask, False)
                safe_r2 = np.where(mask, r2, 1.0)
                r = np.sqrt(safe_r2)
                inv_r = np.where(mask, 1.0 / r, 0.0)
                inv_r2 = np.where(mask, 1.0 / safe_r2, 0.0)
                ekr = np.where(mask, np.exp(1j * kc * r) * inv_r, 0.0)

                if has_chg and q_c is not None:
                    qs = q_c[ss:se]
                    pot[ts:te] += ekr @ qs
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        f = ekr * (1j * kc * r - 1.0) * inv_r2
                        fq = f * qs[None, :]
                        gx[ts:te] += np.sum(fq * dx, axis=1)
                        gy[ts:te] += np.sum(fq * dy, axis=1)
                        gz[ts:te] += np.sum(fq * dz, axis=1)
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    pxs, pys, pzs = px_c[ss:se], py_c[ss:se], pz_c[ss:se]
                    rdp = dx * pxs[None, :] + dy * pys[None, :] + dz * pzs[None, :]
                    f = ekr * (1.0 - 1j * kc * r) * inv_r2
                    pot[ts:te] += np.sum(f * rdp, axis=1)
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        fp_r = (
                            ekr
                            * ((kc * kc) * safe_r2 - 3.0 * (1.0 - 1j * kc * r))
                            * (inv_r2 * inv_r2)
                        )
                        c_term = fp_r * rdp
                        gx[ts:te] += np.sum(f * pxs[None, :] + c_term * dx, axis=1)
                        gy[ts:te] += np.sum(f * pys[None, :] + c_term * dy, axis=1)
                        gz[ts:te] += np.sum(f * pzs[None, :] + c_term * dz, axis=1)

    def _p2m_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        m_arr: np.ndarray,
    ) -> None:
        """Pure-NumPy P2M at level ``ell``."""
        leaf_ids, leaf_locs = self._level_src_leaves[ell]
        if leaf_ids.size == 0:
            return
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None

        if not op.is_high:
            p = op.p
            p1 = (p + 1) if has_dip else p
            flip_idx = np.array(
                [n * n + n - m for n in range(p + 1) for m in range(-n, n + 1)],
                dtype=np.int32,
            )
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ss, se = int(self._src_start[b]), int(self._src_end[b])
                dx = self._sx_ord[ss:se] - self._cx[b]
                dy = self._sy_ord[ss:se] - self._cy[b]
                dz = self._sz_ord[ss:se] - self._cz[b]
                psi = _eval_psi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                if has_chg and q_c is not None:
                    acc = q_c[ss:se] @ psi[:, : (p + 1) * (p + 1)]
                    m_arr[loc] += acc[flip_idx]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    ax = px_c[ss:se] @ psi
                    ay = py_c[ss:se] @ psi
                    az = pz_c[ss:se] @ psi
                    dxm, _, _ = _modal_deriv_np(p, 0, self._k, op.rscale, ax)
                    _, dym, _ = _modal_deriv_np(p, 0, self._k, op.rscale, ay)
                    _, _, dzm = _modal_deriv_np(p, 0, self._k, op.rscale, az)
                    m_arr[loc] += (dxm + dym + dzm)[flip_idx]
        else:
            assert op.grid is not None
            g = op.grid
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ss, se = int(self._src_start[b]), int(self._src_end[b])
                dx = self._sx_ord[ss:se] - self._cx[b]
                dy = self._sy_ord[ss:se] - self._cy[b]
                dz = self._sz_ord[ss:se] - self._cz[b]
                dot = (
                    g.dir_x[:, None] * dx[None, :]
                    + g.dir_y[:, None] * dy[None, :]
                    + g.dir_z[:, None] * dz[None, :]
                )
                ex = np.exp(-1j * self._k * dot)
                if has_chg and q_c is not None:
                    m_arr[loc] += ex @ q_c[ss:se]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    sdp = (
                        g.dir_x[:, None] * px_c[None, ss:se]
                        + g.dir_y[:, None] * py_c[None, ss:se]
                        + g.dir_z[:, None] * pz_c[None, ss:se]
                    )
                    m_arr[loc] += np.sum((-1j * self._k) * sdp * ex, axis=1)

    def _l2p_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        l_arr: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy L2P at level ``ell``."""
        leaf_ids, leaf_locs = self._level_tgt_leaves[ell]
        if leaf_ids.size == 0:
            return
        if not op.is_high:
            p = op.p
            p1 = (p + 1) if pg == 2 else p
            nmodes = (p + 1) * (p + 1)
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ts, te = int(self._tgt_start[b]), int(self._tgt_end[b])
                dx = self._tx_ord[ts:te] - self._cx[b]
                dy = self._ty_ord[ts:te] - self._cy[b]
                dz = self._tz_ord[ts:te] - self._cz[b]
                psi = _eval_psi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                pot[ts:te] += psi[:, :nmodes] @ l_arr[loc]
                if pg == 2 and gx is not None and gy is not None and gz is not None:
                    lx, ly, lz = _modal_deriv_transpose_np(
                        p, 0, self._k, op.rscale, l_arr[loc]
                    )
                    gx[ts:te] += psi @ lx
                    gy[ts:te] += psi @ ly
                    gz[ts:te] += psi @ lz
        else:
            assert op.grid is not None
            g = op.grid
            for b, loc in zip(leaf_ids, leaf_locs, strict=True):
                ts, te = int(self._tgt_start[b]), int(self._tgt_end[b])
                dx = self._tx_ord[ts:te] - self._cx[b]
                dy = self._ty_ord[ts:te] - self._cy[b]
                dz = self._tz_ord[ts:te] - self._cz[b]
                dot = (
                    dx[:, None] * g.dir_x[None, :]
                    + dy[:, None] * g.dir_y[None, :]
                    + dz[:, None] * g.dir_z[None, :]
                )
                wg = g.weights * l_arr[loc]
                ex = np.exp(1j * self._k * dot)
                pot[ts:te] += ex @ wg
                if pg == 2 and gx is not None and gy is not None and gz is not None:
                    ik_wg = (1j * self._k) * wg
                    gx[ts:te] += ex @ (ik_wg * g.dir_x)
                    gy[ts:te] += ex @ (ik_wg * g.dir_y)
                    gz[ts:te] += ex @ (ik_wg * g.dir_z)

    def _m2l_pw_level_numpy(
        self, op: _LevelOp3D, m_arr: np.ndarray, l_arr: np.ndarray
    ) -> None:
        """Pure-NumPy 6-cone plane-wave M2L at low-frequency level ``op.level``."""
        if op.m2l_cones is None:
            return
        p = op.p
        n_boxes = m_arr.shape[0]
        rot_y = self._rot_y_r + 1j * self._rot_y_i
        rot_x = self._rot_x_r + 1j * self._rot_x_i

        axis_specs = [
            ("z", op.pw_z, None, op.m2l_cones["+z"], op.m2l_cones["-z"]),
            ("y", op.pw_y, rot_y, op.m2l_cones["+y"], op.m2l_cones["-y"]),
            ("x", op.pw_x, rot_x, op.m2l_cones["+x"], op.m2l_cones["-x"]),
        ]
        for _, plan, rot_mat, pos_csr, neg_csr in axis_specs:
            if plan is None:
                continue
            m_use = (
                _apply_block_wigner_np(
                    p, rot_mat, self._rot_off, m_arr, adjoint=False
                )
                if rot_mat is not None
                else m_arr
            )
            qm2e = plan.qm2e_r + 1j * plan.qm2e_i
            qe2l = plan.qe2l_r + 1j * plan.qe2l_i
            t_uv = plan.t_uv_r + 1j * plan.t_uv_i
            t_w = plan.t_w_r + 1j * plan.t_w_i

            wp = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)
            wn = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)

            # M2E
            for j in range(plan.n_rad):
                m_cnt = int(plan.ring_m[j])
                d0 = int(plan.ring_off[j])
                fp = np.zeros((n_boxes, m_cnt), dtype=np.complex128)
                fn = np.zeros((n_boxes, m_cnt), dtype=np.complex128)
                for m in range(-p, p + 1):
                    am = abs(m)
                    ns_ev = np.arange(am, p + 1, 2)
                    ns_od = np.arange(am + 1, p + 1, 2)
                    ev = (
                        m_use[:, ns_ev * ns_ev + ns_ev + m] @ qm2e[am, j, ns_ev]
                        if ns_ev.size
                        else 0.0
                    )
                    od = (
                        m_use[:, ns_od * ns_od + ns_od + m] @ qm2e[am, j, ns_od]
                        if ns_od.size
                        else 0.0
                    )
                    k_bin = m % m_cnt
                    fp[:, k_bin] += ev + od
                    fn[:, k_bin] += ev - od
                ang = (2.0 * math.pi / m_cnt) * np.outer(
                    np.arange(m_cnt), np.arange(m_cnt)
                )
                epos = np.exp(1j * ang)  # (k, q)
                wp[:, d0 : d0 + m_cnt] = fp @ epos
                wn[:, d0 : d0 + m_cnt] = fn @ epos

            # E2E + E2L
            l_rot = np.zeros_like(m_use)
            pos_ptr, pos_src, pos_uv, pos_dw = pos_csr
            neg_ptr, neg_src, neg_uv, neg_dw = neg_csr
            vp = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)
            vn = np.zeros((n_boxes, plan.n_dir), dtype=np.complex128)

            for t in range(n_boxes):
                p0, p1 = int(pos_ptr[t]), int(pos_ptr[t + 1])
                if p0 < p1:
                    s_ids = pos_src[p0:p1]
                    uv_ids = pos_uv[p0:p1]
                    dws = pos_dw[p0:p1]
                    m2 = dws == 2
                    m3 = ~m2
                    if np.any(m2):
                        vp[t] += t_w[0] * np.sum(
                            t_uv[uv_ids[m2]] * wp[s_ids[m2]], axis=0
                        )
                    if np.any(m3):
                        vp[t] += t_w[1] * np.sum(
                            t_uv[uv_ids[m3]] * wp[s_ids[m3]], axis=0
                        )
                n0, n1 = int(neg_ptr[t]), int(neg_ptr[t + 1])
                if n0 < n1:
                    s_ids = neg_src[n0:n1]
                    uv_ids = neg_uv[n0:n1]
                    dws = neg_dw[n0:n1]
                    m2 = dws == 2
                    m3 = ~m2
                    if np.any(m2):
                        vn[t] += t_w[0] * np.sum(
                            t_uv[uv_ids[m2]] * wn[s_ids[m2]], axis=0
                        )
                    if np.any(m3):
                        vn[t] += t_w[1] * np.sum(
                            t_uv[uv_ids[m3]] * wn[s_ids[m3]], axis=0
                        )

            for j in range(plan.n_rad):
                m_cnt = int(plan.ring_m[j])
                d0 = int(plan.ring_off[j])
                ang = (2.0 * math.pi / m_cnt) * np.outer(
                    np.arange(m_cnt), np.arange(m_cnt)
                )
                eneg = np.exp(-1j * ang)  # (q, k)
                hp = vp[:, d0 : d0 + m_cnt] @ eneg
                hn = vn[:, d0 : d0 + m_cnt] @ eneg
                for m in range(-p, p + 1):
                    am = abs(m)
                    k_bin = m % m_cnt
                    ev = hp[:, k_bin] + hn[:, k_bin]
                    od = hp[:, k_bin] - hn[:, k_bin]
                    ns_ev = np.arange(am, p + 1, 2)
                    ns_od = np.arange(am + 1, p + 1, 2)
                    if ns_ev.size:
                        l_rot[:, ns_ev * ns_ev + ns_ev + m] += (
                            ev[:, None] * qe2l[am, j, ns_ev][None, :]
                        )
                    if ns_od.size:
                        l_rot[:, ns_od * ns_od + ns_od + m] += (
                            od[:, None] * qe2l[am, j, ns_od][None, :]
                        )

            if rot_mat is not None:
                l_arr += _apply_block_wigner_np(
                    p, rot_mat, self._rot_off, l_rot, adjoint=True
                )
            else:
                l_arr += l_rot

    def _m2l_rokhlin_level_numpy(
        self, op: _LevelOp3D, f_arr: np.ndarray, g_arr: np.ndarray
    ) -> None:
        """Pure-NumPy Clenshaw Rokhlin M2L at high-frequency level ``op.level``."""
        if op.rokhlin_cousins is None or op.grid is None:
            return
        grid = op.grid
        c_rad, c_dx, c_dy, c_dz, c_ptr, p_src, p_tgt = op.rokhlin_cousins
        c_rev = grid.c_rev_r + 1j * grid.c_rev_i
        n_ell = grid.L + 1
        for c in range(c_rad.size):
            p0, p1 = int(c_ptr[c]), int(c_ptr[c + 1])
            if p0 >= p1:
                continue
            mu = grid.dir_x * c_dx[c] + grid.dir_y * c_dy[c] + grid.dir_z * c_dz[c]
            cr = c_rev[int(c_rad[c])]
            b1 = np.zeros(grid.n_dir, dtype=np.complex128)
            b2 = np.zeros(grid.n_dir, dtype=np.complex128)
            for idx in range(n_ell):
                b0 = cr[idx] + (grid.a_rev[idx] * mu) * b1 - grid.b_rev[idx] * b2
                b2, b1 = b1, b0
            t_vec = b1
            for e in range(p0, p1):
                g_arr[int(p_tgt[e])] += t_vec * f_arr[int(p_src[e])]

    def _m2m_numpy(
        self,
        ell_p: int,
        op_p: _LevelOp3D,
        op_c: _LevelOp3D,
        mc: np.ndarray,
        mp: np.ndarray,
    ) -> None:
        """Pure-NumPy upward M2M (low-low, low-high bridge, or high-high)."""
        pc_loc = self._parent_children_loc[ell_p]
        n_p = pc_loc.shape[0]
        if not op_p.is_high and not op_c.is_high:
            assert op_p.coax_m2m_r is not None and op_p.coax_m2m_i is not None
            coax = op_p.coax_m2m_r + 1j * op_p.coax_m2m_i
            p_p, p_c = op_p.p, op_c.p
            p_min = min(p_p, p_c)
            e_phi = self._c_phi_tab + 1j * self._s_phi_tab
            for oct_id in range(8):
                ch_col = pc_loc[:, oct_id]
                valid = ch_col >= 0
                if not np.any(valid):
                    continue
                p_ids = np.flatnonzero(valid)
                c_ids = ch_col[valid]
                q_xy = oct_id & 3
                oz = (oct_id >> 2) & 1
                d_use = self._d_pos if oz else self._d_neg
                tw_c = np.array(
                    [
                        e_phi[q_xy, abs(m)]
                        if m >= 0
                        else np.conj(e_phi[q_xy, abs(m)])
                        for n in range(p_c + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                tw_p = np.array(
                    [
                        np.conj(e_phi[q_xy, abs(m)])
                        if m >= 0
                        else e_phi[q_xy, abs(m)]
                        for n in range(p_p + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                t1 = mc[c_ids] * tw_c[None, :]
                t2 = _apply_block_wigner_np(
                    p_c, d_use, self._d_off, t1, adjoint=False
                )
                t3 = np.zeros(
                    (p_ids.size, (p_p + 1) * (p_p + 1)), dtype=np.complex128
                )
                for m in range(-p_min, p_min + 1):
                    am = abs(m)
                    ns_c = np.arange(am, p_c + 1)
                    ns_p = np.arange(am, p_p + 1)
                    mat = coax[am, am : p_p + 1, am : p_c + 1]
                    t3[:, ns_p * ns_p + ns_p + m] = (
                        t2[:, ns_c * ns_c + ns_c + m] @ mat.T
                    )
                t4 = _apply_block_wigner_np(
                    p_p, d_use, self._d_off, t3, adjoint=True
                )
                mp[p_ids] += t4 * tw_p[None, :]
        elif op_p.is_high and op_c.is_high:
            assert (
                op_p.grid is not None
                and op_c.grid is not None
                and op_p.i_even is not None
                and op_p.i_odd is not None
                and op_p.sh_up_r is not None
                and op_p.sh_up_i is not None
            )
            gc, gp = op_c.grid, op_p.grid
            half_c, half_p = gc.n_th // 2, gp.n_th // 2
            sh_up = op_p.sh_up_r + 1j * op_p.sh_up_i
            for pi in range(n_p):
                for oct_id in range(8):
                    cloc = int(pc_loc[pi, oct_id])
                    if cloc < 0:
                        continue
                    fc = mc[cloc].reshape(gc.n_th, gc.n_ph)
                    sc = np.fft.fft(fc, axis=1) / float(gc.n_ph)
                    sp = np.zeros((gp.n_th, gp.n_ph), dtype=np.complex128)
                    for m in range(-gc.L, gc.L + 1):
                        am = abs(m)
                        bc = m % gc.n_ph
                        bp = m % gp.n_ph
                        col = sc[:, bc]
                        ev = 0.5 * (col[:half_c] + col[: half_c - 1 : -1])
                        od = 0.5 * (col[:half_c] - col[: half_c - 1 : -1])
                        ye = op_p.i_even[am] @ ev
                        yo = op_p.i_odd[am] @ od
                        sp[:half_p, bp] = ye + yo
                        sp[: half_p - 1 : -1, bp] = ye - yo
                    fp_c = (np.fft.ifft(sp, axis=1) * float(gp.n_ph)).ravel()
                    mp[pi] += fp_c * sh_up[oct_id]
        elif op_p.is_high and not op_c.is_high:
            assert (
                op_p.grid is not None
                and op_p.bridge_b_r is not None
                and op_p.bridge_b_i is not None
                and op_p.sh_up_r is not None
                and op_p.sh_up_i is not None
            )
            gp = op_p.grid
            half_p = gp.n_th // 2
            b_mat = op_p.bridge_b_r + 1j * op_p.bridge_b_i
            sh_up = op_p.sh_up_r + 1j * op_p.sh_up_i
            p_c = op_c.p
            for pi in range(n_p):
                for oct_id in range(8):
                    cloc = int(pc_loc[pi, oct_id])
                    if cloc < 0:
                        continue
                    m_vec = mc[cloc]
                    sp = np.zeros((gp.n_th, gp.n_ph), dtype=np.complex128)
                    for m in range(-p_c, p_c + 1):
                        am = abs(m)
                        bp = m % gp.n_ph
                        ns_ev = np.arange(am, p_c + 1, 2)
                        ns_od = np.arange(am + 1, p_c + 1, 2)
                        ev = (
                            b_mat[am][:, ns_ev] @ m_vec[ns_ev * ns_ev + ns_ev + m]
                            if ns_ev.size
                            else 0.0
                        )
                        od = (
                            b_mat[am][:, ns_od] @ m_vec[ns_od * ns_od + ns_od + m]
                            if ns_od.size
                            else 0.0
                        )
                        sp[:half_p, bp] += ev + od
                        sp[: half_p - 1 : -1, bp] += ev - od
                    fp_c = (np.fft.ifft(sp, axis=1) * float(gp.n_ph)).ravel()
                    mp[pi] += fp_c * sh_up[oct_id]

    def _l2l_numpy(
        self,
        ell_p: int,
        op_p: _LevelOp3D,
        op_c: _LevelOp3D,
        lp: np.ndarray,
        lc: np.ndarray,
    ) -> None:
        """Pure-NumPy downward L2L (low-low, high-low bridge, or high-high)."""
        par_loc, oct_c = self._child_parent_loc[ell_p + 1]
        n_c = par_loc.size
        if not op_p.is_high and not op_c.is_high:
            assert op_p.coax_l2l_r is not None and op_p.coax_l2l_i is not None
            coax = op_p.coax_l2l_r + 1j * op_p.coax_l2l_i
            p_p, p_c = op_p.p, op_c.p
            p_min = min(p_p, p_c)
            e_phi = self._c_phi_tab + 1j * self._s_phi_tab
            for oct_id in range(8):
                mask = (par_loc >= 0) & (oct_c == oct_id)
                if not np.any(mask):
                    continue
                c_ids = np.flatnonzero(mask)
                p_ids = par_loc[mask]
                q_xy = oct_id & 3
                oz = (oct_id >> 2) & 1
                d_use = self._d_pos if oz else self._d_neg
                tw_p = np.array(
                    [
                        e_phi[q_xy, abs(m)]
                        if m >= 0
                        else np.conj(e_phi[q_xy, abs(m)])
                        for n in range(p_p + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                tw_c = np.array(
                    [
                        np.conj(e_phi[q_xy, abs(m)])
                        if m >= 0
                        else e_phi[q_xy, abs(m)]
                        for n in range(p_c + 1)
                        for m in range(-n, n + 1)
                    ],
                    dtype=np.complex128,
                )
                t1 = lp[p_ids] * tw_p[None, :]
                t2 = _apply_block_wigner_np(
                    p_p, d_use, self._d_off, t1, adjoint=False
                )
                t3 = np.zeros(
                    (c_ids.size, (p_c + 1) * (p_c + 1)), dtype=np.complex128
                )
                for m in range(-p_min, p_min + 1):
                    am = abs(m)
                    ns_p = np.arange(am, p_p + 1)
                    ns_c = np.arange(am, p_c + 1)
                    mat = coax[am, am : p_c + 1, am : p_p + 1]
                    t3[:, ns_c * ns_c + ns_c + m] = (
                        t2[:, ns_p * ns_p + ns_p + m] @ mat.T
                    )
                t4 = _apply_block_wigner_np(
                    p_c, d_use, self._d_off, t3, adjoint=True
                )
                lc[c_ids] += t4 * tw_c[None, :]
        elif op_p.is_high and op_c.is_high:
            assert (
                op_p.grid is not None
                and op_c.grid is not None
                and op_p.an_even is not None
                and op_p.an_odd is not None
                and op_p.sh_dn_r is not None
                and op_p.sh_dn_i is not None
            )
            gc, gp = op_c.grid, op_p.grid
            half_c, half_p = gc.n_th // 2, gp.n_th // 2
            sh_dn = op_p.sh_dn_r + 1j * op_p.sh_dn_i
            for ci in range(n_c):
                ploc = int(par_loc[ci])
                if ploc < 0:
                    continue
                oct_id = int(oct_c[ci])
                shifted = (lp[ploc] * sh_dn[oct_id]).reshape(gp.n_th, gp.n_ph)
                sp = np.fft.ifft(shifted, axis=1) * float(gp.n_ph)
                sc = np.zeros((gc.n_th, gc.n_ph), dtype=np.complex128)
                for m in range(-gc.L, gc.L + 1):
                    am = abs(m)
                    bp = m % gp.n_ph
                    bc = m % gc.n_ph
                    col = sp[:, bp]
                    ev = 0.5 * (col[:half_p] + col[: half_p - 1 : -1])
                    od = 0.5 * (col[:half_p] - col[: half_p - 1 : -1])
                    ye = op_p.an_even[am] @ ev
                    yo = op_p.an_odd[am] @ od
                    sc[:half_c, bc] = ye + yo
                    sc[: half_c - 1 : -1, bc] = ye - yo
                lc[ci] += np.fft.fft(sc, axis=1).ravel()
        elif op_p.is_high and not op_c.is_high:
            assert (
                op_p.grid is not None
                and op_p.bridge_a_r is not None
                and op_p.bridge_a_i is not None
                and op_p.sh_dn_r is not None
                and op_p.sh_dn_i is not None
            )
            gp = op_p.grid
            half_p = gp.n_th // 2
            a_mat = op_p.bridge_a_r + 1j * op_p.bridge_a_i
            sh_dn = op_p.sh_dn_r + 1j * op_p.sh_dn_i
            p_c = op_c.p
            for ci in range(n_c):
                ploc = int(par_loc[ci])
                if ploc < 0:
                    continue
                oct_id = int(oct_c[ci])
                shifted = (lp[ploc] * sh_dn[oct_id]).reshape(gp.n_th, gp.n_ph)
                sp = np.fft.fft(shifted, axis=1)
                for m in range(-p_c, p_c + 1):
                    am = abs(m)
                    bp = m % gp.n_ph
                    col = sp[:, bp]
                    ev = col[:half_p] + col[: half_p - 1 : -1]
                    od = col[:half_p] - col[: half_p - 1 : -1]
                    ns_ev = np.arange(am, p_c + 1, 2)
                    ns_od = np.arange(am + 1, p_c + 1, 2)
                    if ns_ev.size:
                        lc[ci, ns_ev * ns_ev + ns_ev + m] += a_mat[am, ns_ev, :] @ ev
                    if ns_od.size:
                        lc[ci, ns_od * ns_od + ns_od + m] += a_mat[am, ns_od, :] @ od

    def _list3_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        m_arr: np.ndarray,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List 3 M2P for source boxes at level ``ell``."""
        if ell not in self._l3_by_level:
            return
        tgt_leaves, ptr, src_boxes, src_locs = self._l3_by_level[ell]
        if not op.is_high:
            p = op.p
            p1 = (p + 1) if pg == 2 else p
            nmodes = (p + 1) * (p + 1)
            for ti, tb in enumerate(tgt_leaves):
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    sloc = int(src_locs[e])
                    dx = self._tx_ord[ts:te] - self._cx[sb]
                    dy = self._ty_ord[ts:te] - self._cy[sb]
                    dz = self._tz_ord[ts:te] - self._cz[sb]
                    phi = _eval_phi_tilde_batch_np(
                        p1, dx, dy, dz, self._k, op.rscale
                    )
                    pot[ts:te] += phi[:, :nmodes] @ m_arr[sloc]
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and gz is not None
                    ):
                        mx, my, mz = _modal_deriv_transpose_np(
                            p, 1, self._k, op.rscale, m_arr[sloc]
                        )
                        gx[ts:te] += phi @ mx
                        gy[ts:te] += phi @ my
                        gz[ts:te] += phi @ mz
        else:
            # High-freq List 3 via Clenshaw or exact P2P fallback
            assert op.grid is not None
            g = op.grid
            l_eff = op.l_eff_list34
            n_ell = l_eff + 1
            ells = np.arange(n_ell, dtype=np.int32)
            i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                ells & 3
            ]
            pref = (1j * self._k * _INV_4PI) * i_pows * (2 * ells + 1)
            ell_rev = np.arange(l_eff, -1, -1, dtype=np.float64)
            a_rev = (2.0 * ell_rev + 1.0) / (ell_rev + 1.0)
            b_rev = (ell_rev + 1.0) / (ell_rev + 2.0)
            q_c = (cr + 1j * ci) if has_chg else None
            px_c = (pxr + 1j * pxi) if has_dip else None
            py_c = (pyr + 1j * pyi) if has_dip else None
            pz_c = (pzr + 1j * pzi) if has_dip else None

            for ti, tb in enumerate(tgt_leaves):
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    sloc = int(src_locs[e])
                    fs = m_arr[sloc]
                    for i in range(ts, te):
                        dx = float(self._tx_ord[i] - self._cx[sb])
                        dy = float(self._ty_ord[i] - self._cy[sb])
                        dz = float(self._tz_ord[i] - self._cz[sb])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        hv = _sph_hankel1_vec(l_eff, self._k * dist)
                        if abs(hv[l_eff]) > 1e4 or not np.isfinite(hv[l_eff]):
                            ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                            rx = self._tx_ord[i] - self._sx_ord[ss:se]
                            ry = self._ty_ord[i] - self._sy_ord[ss:se]
                            rz = self._tz_ord[i] - self._sz_ord[ss:se]
                            r2 = rx * rx + ry * ry + rz * rz
                            r = np.sqrt(r2)
                            ekr = np.exp(1j * self._k * r) / r
                            if has_chg and q_c is not None:
                                qs = q_c[ss:se]
                                pot[i] += np.dot(ekr, qs)
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    f = ekr * (1j * self._k * r - 1.0) / r2 * qs
                                    gx[i] += np.dot(f, rx)
                                    gy[i] += np.dot(f, ry)
                                    gz[i] += np.dot(f, rz)
                            if (
                                has_dip
                                and px_c is not None
                                and py_c is not None
                                and pz_c is not None
                            ):
                                pxs, pys, pzs = px_c[ss:se], py_c[ss:se], pz_c[ss:se]
                                rdp = rx * pxs + ry * pys + rz * pzs
                                f = ekr * (1.0 - 1j * self._k * r) / r2
                                pot[i] += np.dot(f, rdp)
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    fp = (
                                        ekr
                                        * (
                                            (self._k**2) * r2
                                            - 3.0 * (1.0 - 1j * self._k * r)
                                        )
                                        / (r2 * r2)
                                        * rdp
                                    )
                                    gx[i] += np.dot(f, pxs) + np.dot(fp, rx)
                                    gy[i] += np.dot(f, pys) + np.dot(fp, ry)
                                    gz[i] += np.dot(f, pzs) + np.dot(fp, rz)
                            continue
                        c_rev = (pref * hv)[::-1]
                        mu = (g.dir_x * dx + g.dir_y * dy + g.dir_z * dz) / dist
                        b1 = np.zeros(g.n_dir, dtype=np.complex128)
                        b2 = np.zeros(g.n_dir, dtype=np.complex128)
                        for idx in range(n_ell):
                            b0 = (
                                c_rev[idx] + (a_rev[idx] * mu) * b1 - b_rev[idx] * b2
                            )
                            b2, b1 = b1, b0
                        v = g.weights * b1 * fs
                        pot[i] += np.sum(v)
                        if (
                            pg == 2
                            and gx is not None
                            and gy is not None
                            and gz is not None
                        ):
                            ikv = (1j * self._k) * v
                            gx[i] += np.dot(ikv, g.dir_x)
                            gy[i] += np.dot(ikv, g.dir_y)
                            gz[i] += np.dot(ikv, g.dir_z)

    def _list4_level_numpy(
        self,
        ell: int,
        op: _LevelOp3D,
        l_arr: np.ndarray,
        has_chg: bool,
        cr: np.ndarray,
        ci: np.ndarray,
        has_dip: bool,
        pxr: np.ndarray,
        pxi: np.ndarray,
        pyr: np.ndarray,
        pyi: np.ndarray,
        pzr: np.ndarray,
        pzi: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
        gz: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List 4 P2L into target boxes at level ``ell``."""
        if ell not in self._l4_by_level:
            return
        tgt_boxes, tgt_locs, ptr, src_boxes = self._l4_by_level[ell]
        q_c = (cr + 1j * ci) if has_chg else None
        px_c = (pxr + 1j * pxi) if has_dip else None
        py_c = (pyr + 1j * pyi) if has_dip else None
        pz_c = (pzr + 1j * pzi) if has_dip else None

        if not op.is_high:
            p = op.p
            p1 = (p + 1) if has_dip else p
            flip_idx = np.array(
                [n * n + n - m for n in range(p + 1) for m in range(-n, n + 1)],
                dtype=np.int32,
            )
            for ti, tb in enumerate(tgt_boxes):
                tloc = int(tgt_locs[ti])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                s_idx_list = [
                    np.arange(
                        int(self._src_start[sb]),
                        int(self._src_end[sb]),
                        dtype=np.int32,
                    )
                    for sb in src_boxes[p0:p1_]
                ]
                if not s_idx_list:
                    continue
                s_idx = np.concatenate(s_idx_list)
                dx = self._sx_ord[s_idx] - self._cx[tb]
                dy = self._sy_ord[s_idx] - self._cy[tb]
                dz = self._sz_ord[s_idx] - self._cz[tb]
                phi = _eval_phi_tilde_batch_np(p1, dx, dy, dz, self._k, op.rscale)
                if has_chg and q_c is not None:
                    acc = q_c[s_idx] @ phi[:, : (p + 1) * (p + 1)]
                    l_arr[tloc] += acc[flip_idx]
                if (
                    has_dip
                    and px_c is not None
                    and py_c is not None
                    and pz_c is not None
                ):
                    ax = px_c[s_idx] @ phi
                    ay = py_c[s_idx] @ phi
                    az = pz_c[s_idx] @ phi
                    dxm, _, _ = _modal_deriv_np(p, 1, self._k, op.rscale, ax)
                    _, dym, _ = _modal_deriv_np(p, 1, self._k, op.rscale, ay)
                    _, _, dzm = _modal_deriv_np(p, 1, self._k, op.rscale, az)
                    l_arr[tloc] += (dxm + dym + dzm)[flip_idx]
        else:
            assert op.grid is not None
            g = op.grid
            l_eff = op.l_eff_list34
            n_ell = l_eff + 1
            ells = np.arange(n_ell, dtype=np.int32)
            i_pows = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                ells & 3
            ]
            pref = (1j * self._k * _INV_4PI) * i_pows * (2 * ells + 1)
            ell_rev = np.arange(l_eff, -1, -1, dtype=np.float64)
            a_rev = (2.0 * ell_rev + 1.0) / (ell_rev + 1.0)
            b_rev = (ell_rev + 1.0) / (ell_rev + 2.0)

            for ti, tb in enumerate(tgt_boxes):
                tloc = int(tgt_locs[ti])
                p0, p1_ = int(ptr[ti]), int(ptr[ti + 1])
                ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
                for e in range(p0, p1_):
                    sb = int(src_boxes[e])
                    ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                    for j in range(ss, se):
                        dx = float(self._cx[tb] - self._sx_ord[j])
                        dy = float(self._cy[tb] - self._sy_ord[j])
                        dz = float(self._cz[tb] - self._sz_ord[j])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        hv = _sph_hankel1_vec(l_eff, self._k * dist)
                        if abs(hv[l_eff]) > 1e4 or not np.isfinite(hv[l_eff]):
                            rx = self._tx_ord[ts:te] - self._sx_ord[j]
                            ry = self._ty_ord[ts:te] - self._sy_ord[j]
                            rz = self._tz_ord[ts:te] - self._sz_ord[j]
                            r2 = rx * rx + ry * ry + rz * rz
                            r = np.sqrt(r2)
                            ekr = np.exp(1j * self._k * r) / r
                            if has_chg and q_c is not None:
                                pot[ts:te] += ekr * q_c[j]
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    f = ekr * (1j * self._k * r - 1.0) / r2 * q_c[j]
                                    gx[ts:te] += f * rx
                                    gy[ts:te] += f * ry
                                    gz[ts:te] += f * rz
                            if (
                                has_dip
                                and px_c is not None
                                and py_c is not None
                                and pz_c is not None
                            ):
                                rdp = rx * px_c[j] + ry * py_c[j] + rz * pz_c[j]
                                f = ekr * (1.0 - 1j * self._k * r) / r2
                                pot[ts:te] += f * rdp
                                if (
                                    pg == 2
                                    and gx is not None
                                    and gy is not None
                                    and gz is not None
                                ):
                                    fp = (
                                        ekr
                                        * (
                                            (self._k**2) * r2
                                            - 3.0 * (1.0 - 1j * self._k * r)
                                        )
                                        / (r2 * r2)
                                        * rdp
                                    )
                                    gx[ts:te] += f * px_c[j] + fp * rx
                                    gy[ts:te] += f * py_c[j] + fp * ry
                                    gz[ts:te] += f * pz_c[j] + fp * rz
                            continue
                        c_rev = (pref * hv)[::-1]
                        mu = (g.dir_x * dx + g.dir_y * dy + g.dir_z * dz) / dist
                        b1 = np.zeros(g.n_dir, dtype=np.complex128)
                        b2 = np.zeros(g.n_dir, dtype=np.complex128)
                        for idx in range(n_ell):
                            b0 = (
                                c_rev[idx] + (a_rev[idx] * mu) * b1 - b_rev[idx] * b2
                            )
                            b2, b1 = b1, b0
                        w_vec = np.zeros(g.n_dir, dtype=np.complex128)
                        if has_chg and q_c is not None:
                            w_vec += q_c[j]
                        if (
                            has_dip
                            and px_c is not None
                            and py_c is not None
                            and pz_c is not None
                        ):
                            w_vec += (-1j * self._k) * (
                                g.dir_x * px_c[j]
                                + g.dir_y * py_c[j]
                                + g.dir_z * pz_c[j]
                            )
                        l_arr[tloc] += w_vec * b1

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz3DResult:
        """Evaluate the 3D Helmholtz potential (and optional gradient).

        Parameters
        ----------
        charges:
            Optional complex charge strengths of shape ``(n_src,)``.
        dipstr:
            Optional complex dipole strengths of shape ``(n_src,)``.
        dipvec:
            Optional real 3D dipole orientation vectors.
        dipoles:
            Optional complex 3D dipole vectors ``dipstr * dipvec``.
        pg:
            Output flag: ``1`` for potential only, ``2`` for potential and
            3D gradient ``(3, n_tgt)``.

        Returns
        -------
        WidebandHelmholtz3DResult
            Evaluated potentials, optional gradients, stage timings, and
            memory/tree diagnostics.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")

        has_chg = charges is not None
        dip_norm = _normalize_dipoles_3d(
            self._n_src, dipstr, dipvec, dipoles, self._cfg.points_layout
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        t_eval0 = time.perf_counter()
        n_tgt = self._n_tgt
        if n_tgt == 0 or self._n_src == 0:
            return WidebandHelmholtz3DResult(
                potential=np.zeros(n_tgt, dtype=np.complex128),
                grad=np.zeros((3, n_tgt), dtype=np.complex128) if pg == 2 else None,
                timings={
                    "tree_s": self._tree_s,
                    "setup_s": self._setup_s,
                    "near_s": 0.0,
                    "far_s": 0.0,
                    "p2m_s": 0.0,
                    "upward_s": 0.0,
                    "m2l_s": 0.0,
                    "downward_s": 0.0,
                    "l2p_s": 0.0,
                    "list3_s": 0.0,
                    "list4_s": 0.0,
                    "eval_s": time.perf_counter() - t_eval0,
                    "total_s": self._tree_s + self._setup_s,
                },
                stats={
                    "n_src": self._n_src,
                    "n_tgt": n_tgt,
                    "n_boxes": self._n_boxes,
                    "n_leaves": self._n_leaves,
                    "max_level": self._max_level,
                    "ncrit": self._ncrit,
                    "n_low_levels": 0,
                    "n_high_levels": 0,
                    "crossover_level": None,
                    "backend": self._backend,
                    "num_threads": self._num_threads,
                    "level_orders": {},
                    "level_sig_sizes": {},
                    "peak_far_bytes": 0,
                },
            )

        if has_chg:
            chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
            if chg_arr.size != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.size} != n_src {self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr = np.ascontiguousarray(chg_ord.real, dtype=np.float64)
            ci = np.ascontiguousarray(chg_ord.imag, dtype=np.float64)
        else:
            cr = ci = np.empty(1, dtype=np.float64)

        if has_dip and dip_norm is not None:
            pxr0, pxi0, pyr0, pyi0, pzr0, pzi0 = dip_norm
            pxr = np.ascontiguousarray(pxr0[self._src_perm], dtype=np.float64)
            pxi = np.ascontiguousarray(pxi0[self._src_perm], dtype=np.float64)
            pyr = np.ascontiguousarray(pyr0[self._src_perm], dtype=np.float64)
            pyi = np.ascontiguousarray(pyi0[self._src_perm], dtype=np.float64)
            pzr = np.ascontiguousarray(pzr0[self._src_perm], dtype=np.float64)
            pzi = np.ascontiguousarray(pzi0[self._src_perm], dtype=np.float64)
        else:
            pxr = pxi = pyr = pyi = pzr = pzi = np.empty(1, dtype=np.float64)

        pot_r = np.zeros(n_tgt, dtype=np.float64)
        pot_i = np.zeros(n_tgt, dtype=np.float64)
        gx_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )

        lib = self._lib
        nt = self._num_threads
        if lib is not None and nt > 0:
            lib.set_omp_threads_3d_c(nt)
        use_par = nt != 1
        kr, ki = self._k.real, self._k.imag
        is_real_k = ki == 0.0

        # ---- 1. Near-Field List 1 P2P ----
        t_near0 = time.perf_counter()
        if self._l1_src_boxes.size > 0:
            if lib is not None:
                # Verified AOT List-1 P2P uses branchless AVX2 polynomial
                # sincos for maximum CPU throughput on near-field clusters.
                lib.eval_p2p_list1_3d_c(
                    self._l1_tgt_leaves.size,
                    self._l1_tgt_leaves,
                    self._l1_ptr,
                    self._l1_src_boxes,
                    self._src_start,
                    self._src_end,
                    self._tgt_start,
                    self._tgt_end,
                    self._sx_ord,
                    self._sy_ord,
                    self._sz_ord,
                    self._tx_ord,
                    self._ty_ord,
                    self._tz_ord,
                    1 if has_chg else 0,
                    cr,
                    ci,
                    1 if has_dip else 0,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    kr,
                    ki,
                    1 if self._same_src_tgt else 0,
                    pg,
                    nt,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                    gz_r,
                    gz_i,
                )
            else:
                pot_c = np.zeros(n_tgt, dtype=np.complex128)
                gx_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                gy_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                gz_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                self._p2p_list1_numpy(
                    has_chg,
                    cr,
                    ci,
                    has_dip,
                    pxr,
                    pxi,
                    pyr,
                    pyi,
                    pzr,
                    pzi,
                    pg,
                    pot_c,
                    gx_c,
                    gy_c,
                    gz_c,
                )
                pot_r += pot_c.real
                pot_i += pot_c.imag
                if (
                    pg == 2
                    and gx_c is not None
                    and gy_c is not None
                    and gz_c is not None
                ):
                    gx_r += gx_c.real
                    gx_i += gx_c.imag
                    gy_r += gy_c.real
                    gy_i += gy_c.imag
                    gz_r += gz_c.real
                    gz_i += gz_c.imag
        near_s = time.perf_counter() - t_near0

        # ---- 2. Streaming Level-by-Level Far-Field ----
        p2m_s = upward_s = m2l_s = downward_s = l2p_s = list3_s = list4_s = 0.0
        live_far_bytes = 0
        peak_far_bytes = 0

        def _track_add(nbytes: int) -> None:
            nonlocal live_far_bytes, peak_far_bytes
            live_far_bytes += nbytes
            peak_far_bytes = max(peak_far_bytes, live_far_bytes)

        def _track_sub(nbytes: int) -> None:
            nonlocal live_far_bytes
            live_far_bytes = max(0, live_far_bytes - nbytes)

        t_far0 = time.perf_counter()
        if self._max_level >= 2:
            l_bufs_r: dict[int, np.ndarray] = {}
            l_bufs_i: dict[int, np.ndarray] = {}
            l_bufs_c: dict[int, np.ndarray] = {}
            prev_mr: np.ndarray | None = None
            prev_mi: np.ndarray | None = None
            prev_mc: np.ndarray | None = None
            prev_bytes = 0

            # (A) Streaming Upward Pass:
            # P2M -> M2M(child->ell) -> free child -> List 3 -> List 2 M2L.
            for ell in range(self._max_level, 1, -1):
                op = self._level_ops[ell]
                n_lvl = self._level_boxes[ell].size
                width = (
                    op.grid.n_dir
                    if (op.is_high and op.grid is not None)
                    else ((op.p + 1) * (op.p + 1))
                )
                m_bytes = n_lvl * width * 16

                if lib is not None:
                    mr = np.zeros((n_lvl, width), dtype=np.float64)
                    mi = np.zeros((n_lvl, width), dtype=np.float64)
                    mc_arr: np.ndarray | None = None
                else:
                    mr = mi = np.empty(0, dtype=np.float64)
                    mc_arr = np.zeros((n_lvl, width), dtype=np.complex128)
                _track_add(m_bytes)

                # (i) P2M for source leaves at level ell
                tp0 = time.perf_counter()
                sl_ids, sl_locs = self._level_src_leaves[ell]
                if sl_ids.size > 0:
                    if lib is not None:
                        if not op.is_high:
                            rc = int(
                                lib.eval_p2m_low_3d_c(
                                    sl_ids.size,
                                    sl_ids,
                                    sl_locs,
                                    self._src_start,
                                    self._src_end,
                                    self._cx,
                                    self._cy,
                                    self._cz,
                                    self._sx_ord,
                                    self._sy_ord,
                                    self._sz_ord,
                                    1 if has_chg else 0,
                                    cr,
                                    ci,
                                    1 if has_dip else 0,
                                    pxr,
                                    pxi,
                                    pyr,
                                    pyi,
                                    pzr,
                                    pzi,
                                    kr,
                                    ki,
                                    op.p,
                                    op.rscale,
                                    nt,
                                    mr.ravel(),
                                    mi.ravel(),
                                )
                            )
                            if rc != 0:
                                raise MemoryError("Low-freq P2M failed")
                        else:
                            assert (
                                op.grid is not None
                                and op.p2m_leaf_cx is not None
                                and op.p2m_leaf_cy is not None
                                and op.p2m_leaf_cz is not None
                                and op.p2m_leaf_src_rows is not None
                            )
                            if not has_dip:
                                p2m_knl = native_c_wideband_3d_kernel(
                                    "p2m_high",
                                    dtype_str="<f8",
                                    parallel=use_par,
                                    is_real_k=is_real_k,
                                )
                                p2m_knl(
                                    sl_locs,
                                    op.p2m_leaf_src_rows,
                                    op.p2m_leaf_cx,
                                    op.p2m_leaf_cy,
                                    op.p2m_leaf_cz,
                                    self._sx_ord,
                                    self._sy_ord,
                                    self._sz_ord,
                                    cr,
                                    ci,
                                    kr,
                                    ki,
                                    op.grid.dir_x,
                                    op.grid.dir_y,
                                    op.grid.dir_z,
                                    mr,
                                    mi,
                                )
                            else:
                                cr_use = (
                                    cr
                                    if has_chg
                                    else np.zeros(self._n_src, dtype=np.float64)
                                )
                                ci_use = (
                                    ci
                                    if has_chg
                                    else np.zeros(self._n_src, dtype=np.float64)
                                )
                                p2m_dip_knl = native_c_wideband_3d_kernel(
                                    "p2m_high_dip",
                                    dtype_str="<f8",
                                    parallel=use_par,
                                    is_real_k=is_real_k,
                                )
                                p2m_dip_knl(
                                    sl_locs,
                                    op.p2m_leaf_src_rows,
                                    op.p2m_leaf_cx,
                                    op.p2m_leaf_cy,
                                    op.p2m_leaf_cz,
                                    self._sx_ord,
                                    self._sy_ord,
                                    self._sz_ord,
                                    cr_use,
                                    ci_use,
                                    pxr,
                                    pxi,
                                    pyr,
                                    pyi,
                                    pzr,
                                    pzi,
                                    1.0 if has_chg else 0.0,
                                    kr,
                                    ki,
                                    op.grid.dir_x,
                                    op.grid.dir_y,
                                    op.grid.dir_z,
                                    mr,
                                    mi,
                                )
                    else:
                        assert mc_arr is not None
                        self._p2m_level_numpy(
                            ell,
                            op,
                            has_chg,
                            cr,
                            ci,
                            has_dip,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            mc_arr,
                        )
                p2m_s += time.perf_counter() - tp0

                # (ii) Upward M2M from child level ell+1 -> ell, then free child M.
                if ell < self._max_level:
                    tu0 = time.perf_counter()
                    op_c = self._level_ops[ell + 1]
                    pc_loc = self._parent_children_loc[ell]
                    if lib is not None:
                        assert prev_mr is not None and prev_mi is not None
                        if not op.is_high and not op_c.is_high:
                            assert (
                                op.coax_m2m_r is not None
                                and op.coax_m2m_i is not None
                            )
                            rc = int(
                                lib.eval_m2m_low_3d_c(
                                    n_lvl,
                                    pc_loc.ravel(),
                                    op.p,
                                    op_c.p,
                                    self._max_low_p + 1,
                                    self._d_pos,
                                    self._d_neg,
                                    self._d_off,
                                    self._c_phi_tab.ravel(),
                                    self._s_phi_tab.ravel(),
                                    op.coax_m2m_r.ravel(),
                                    op.coax_m2m_i.ravel(),
                                    prev_mr.ravel(),
                                    prev_mi.ravel(),
                                    mr.ravel(),
                                    mi.ravel(),
                                    nt,
                                )
                            )
                        elif op.is_high and op_c.is_high:
                            assert (
                                op.grid is not None
                                and op_c.grid is not None
                                and op.i_even is not None
                                and op.i_odd is not None
                                and op.sh_up_r is not None
                                and op.sh_up_i is not None
                            )
                            rc = int(
                                lib.eval_m2m_high_3d_c(
                                    n_lvl,
                                    pc_loc.ravel(),
                                    op_c.grid.L,
                                    op_c.grid.n_th,
                                    op_c.grid.n_ph,
                                    op.grid.n_th,
                                    op.grid.n_ph,
                                    op.i_even.ravel(),
                                    op.i_odd.ravel(),
                                    op.sh_up_r.ravel(),
                                    op.sh_up_i.ravel(),
                                    prev_mr.ravel(),
                                    prev_mi.ravel(),
                                    mr.ravel(),
                                    mi.ravel(),
                                    nt,
                                )
                            )
                        else:
                            assert (
                                op.grid is not None
                                and op.bridge_b_r is not None
                                and op.bridge_b_i is not None
                                and op.sh_up_r is not None
                                and op.sh_up_i is not None
                            )
                            rc = int(
                                lib.eval_low_to_high_m2m_3d_c(
                                    n_lvl,
                                    pc_loc.ravel(),
                                    op_c.p,
                                    op.grid.n_th,
                                    op.grid.n_ph,
                                    op.bridge_b_r.ravel(),
                                    op.bridge_b_i.ravel(),
                                    op.sh_up_r.ravel(),
                                    op.sh_up_i.ravel(),
                                    prev_mr.ravel(),
                                    prev_mi.ravel(),
                                    mr.ravel(),
                                    mi.ravel(),
                                    nt,
                                )
                            )
                        if rc != 0:
                            raise MemoryError("Upward M2M failed")
                    else:
                        assert prev_mc is not None and mc_arr is not None
                        self._m2m_numpy(ell, op, op_c, prev_mc, mc_arr)
                    upward_s += time.perf_counter() - tu0
                    prev_mr = prev_mi = prev_mc = None
                    _track_sub(prev_bytes)
                    prev_bytes = 0

                # (iii) List 3 M2P from level ell source boxes
                if ell in self._l3_by_level:
                    tl3 = time.perf_counter()
                    if lib is not None:
                        t_leaves, l3_ptr, s_boxes, s_locs = self._l3_by_level[ell]
                        if not op.is_high:
                            rc = int(
                                lib.eval_list3_low_3d_c(
                                    t_leaves.size,
                                    t_leaves,
                                    l3_ptr,
                                    s_boxes,
                                    s_locs,
                                    self._tgt_start,
                                    self._tgt_end,
                                    self._cx,
                                    self._cy,
                                    self._cz,
                                    self._tx_ord,
                                    self._ty_ord,
                                    self._tz_ord,
                                    kr,
                                    ki,
                                    op.p,
                                    op.rscale,
                                    pg,
                                    nt,
                                    mr.ravel(),
                                    mi.ravel(),
                                    pot_r,
                                    pot_i,
                                    gx_r,
                                    gx_i,
                                    gy_r,
                                    gy_i,
                                    gz_r,
                                    gz_i,
                                )
                            )
                        else:
                            assert op.grid is not None
                            rc = int(
                                lib.eval_list3_high_3d_c(
                                    t_leaves.size,
                                    t_leaves,
                                    l3_ptr,
                                    s_boxes,
                                    s_locs,
                                    self._src_start,
                                    self._src_end,
                                    self._tgt_start,
                                    self._tgt_end,
                                    self._cx,
                                    self._cy,
                                    self._cz,
                                    self._sx_ord,
                                    self._sy_ord,
                                    self._sz_ord,
                                    self._tx_ord,
                                    self._ty_ord,
                                    self._tz_ord,
                                    1 if has_chg else 0,
                                    cr,
                                    ci,
                                    1 if has_dip else 0,
                                    pxr,
                                    pxi,
                                    pyr,
                                    pyi,
                                    pzr,
                                    pzi,
                                    kr,
                                    ki,
                                    op.l_eff_list34,
                                    op.grid.n_dir,
                                    op.grid.dir_x,
                                    op.grid.dir_y,
                                    op.grid.dir_z,
                                    op.grid.weights,
                                    pg,
                                    nt,
                                    mr.ravel(),
                                    mi.ravel(),
                                    pot_r,
                                    pot_i,
                                    gx_r,
                                    gx_i,
                                    gy_r,
                                    gy_i,
                                    gz_r,
                                    gz_i,
                                )
                            )
                        if rc != 0:
                            raise MemoryError("List 3 M2P failed")
                    else:
                        assert mc_arr is not None
                        pot_c = np.zeros(n_tgt, dtype=np.complex128)
                        gx_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gy_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gz_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        self._list3_level_numpy(
                            ell,
                            op,
                            mc_arr,
                            has_chg,
                            cr,
                            ci,
                            has_dip,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            pg,
                            pot_c,
                            gx_c,
                            gy_c,
                            gz_c,
                        )
                        pot_r += pot_c.real
                        pot_i += pot_c.imag
                        if (
                            pg == 2
                            and gx_c is not None
                            and gy_c is not None
                            and gz_c is not None
                        ):
                            gx_r += gx_c.real
                            gx_i += gx_c.imag
                            gy_r += gy_c.real
                            gy_i += gy_c.imag
                            gz_r += gz_c.real
                            gz_i += gz_c.imag
                    list3_s += time.perf_counter() - tl3

                # (iv) Allocate L[ell] and execute List 2 M2L immediately
                tm0 = time.perf_counter()
                if lib is not None:
                    lr = np.zeros((n_lvl, width), dtype=np.float64)
                    li = np.zeros((n_lvl, width), dtype=np.float64)
                    l_bufs_r[ell] = lr
                    l_bufs_i[ell] = li
                else:
                    lc_arr = np.zeros((n_lvl, width), dtype=np.complex128)
                    l_bufs_c[ell] = lc_arr
                _track_add(m_bytes)

                if not op.is_high and op.m2l_cones is not None:
                    if lib is not None:
                        axis_calls = [
                            (
                                op.pw_z,
                                0,
                                _DUMMY_F64,
                                _DUMMY_F64,
                                _DUMMY_I32,
                                op.m2l_cones["+z"],
                                op.m2l_cones["-z"],
                            ),
                            (
                                op.pw_y,
                                1,
                                self._rot_y_r,
                                self._rot_y_i,
                                self._rot_off,
                                op.m2l_cones["+y"],
                                op.m2l_cones["-y"],
                            ),
                            (
                                op.pw_x,
                                1,
                                self._rot_x_r,
                                self._rot_x_i,
                                self._rot_off,
                                op.m2l_cones["+x"],
                                op.m2l_cones["-x"],
                            ),
                        ]
                        for (
                            plan,
                            use_r,
                            rr_p,
                            ri_p,
                            ro_p,
                            pos_c,
                            neg_c,
                        ) in axis_calls:
                            if plan is None:
                                continue
                            if pos_c[1].size == 0 and neg_c[1].size == 0:
                                continue
                            pw_bytes = 2 * n_lvl * plan.n_dir * 16
                            _track_add(pw_bytes)
                            rc = int(
                                lib.eval_m2l_pw_axis_3d_c(
                                    n_lvl,
                                    op.p,
                                    use_r,
                                    rr_p,
                                    ri_p,
                                    ro_p,
                                    plan.n_rad,
                                    plan.n_dir,
                                    plan.ring_off,
                                    plan.ring_m,
                                    plan.cos_phi,
                                    plan.sin_phi,
                                    plan.qm2e_r.ravel(),
                                    plan.qm2e_i.ravel(),
                                    plan.qe2l_r.ravel(),
                                    plan.qe2l_i.ravel(),
                                    plan.t_uv_r.ravel(),
                                    plan.t_uv_i.ravel(),
                                    plan.t_w_r.ravel(),
                                    plan.t_w_i.ravel(),
                                    pos_c[0],
                                    pos_c[1],
                                    pos_c[2],
                                    pos_c[3],
                                    neg_c[0],
                                    neg_c[1],
                                    neg_c[2],
                                    neg_c[3],
                                    mr.ravel(),
                                    mi.ravel(),
                                    lr.ravel(),
                                    li.ravel(),
                                    nt,
                                )
                            )
                            _track_sub(pw_bytes)
                            if rc != 0:
                                raise MemoryError("Plane-wave M2L failed")
                    else:
                        assert mc_arr is not None
                        self._m2l_pw_level_numpy(op, mc_arr, l_bufs_c[ell])
                elif (
                    op.is_high
                    and op.rokhlin_cousins is not None
                    and op.grid is not None
                ):
                    if lib is not None:
                        c_rad, c_dx, c_dy, c_dz, _c_ptr, _p_src, _p_tgt = (
                            op.rokhlin_cousins
                        )
                        assert (
                            op.rokhlin_sx_t is not None
                            and op.rokhlin_sy_t is not None
                            and op.rokhlin_sz_t is not None
                            and op.rokhlin_p_src_rows is not None
                            and op.rokhlin_p_tgt_rows is not None
                        )
                        n_dir = op.grid.n_dir
                        n_dir_pad = op.rokhlin_n_dir_pad
                        n_tiles = n_dir_pad // ROKHLIN_TILE_WIDTH
                        rok_knl = native_c_wideband_3d_kernel(
                            "m2l_rokhlin",
                            dtype_str="<c16",
                            parallel=use_par,
                        )
                        if n_dir == n_dir_pad:
                            rok_knl(
                                c_rad,
                                c_dx,
                                c_dy,
                                c_dz,
                                op.rokhlin_p_src_rows,
                                op.rokhlin_p_tgt_rows,
                                op.rokhlin_sx_t,
                                op.rokhlin_sy_t,
                                op.rokhlin_sz_t,
                                op.grid.c_rev_r,
                                op.grid.c_rev_i,
                                op.grid.a_rev,
                                op.grid.b_rev,
                                mr.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                mi.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                lr.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                li.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                            )
                        else:
                            fr_pad = np.zeros((n_lvl, n_dir_pad), dtype=np.float64)
                            fi_pad = np.zeros((n_lvl, n_dir_pad), dtype=np.float64)
                            fr_pad[:, :n_dir] = mr
                            fi_pad[:, :n_dir] = mi
                            gr_pad = np.zeros(
                                (n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                dtype=np.float64,
                            )
                            gi_pad = np.zeros(
                                (n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                dtype=np.float64,
                            )
                            rok_knl(
                                c_rad,
                                c_dx,
                                c_dy,
                                c_dz,
                                op.rokhlin_p_src_rows,
                                op.rokhlin_p_tgt_rows,
                                op.rokhlin_sx_t,
                                op.rokhlin_sy_t,
                                op.rokhlin_sz_t,
                                op.grid.c_rev_r,
                                op.grid.c_rev_i,
                                op.grid.a_rev,
                                op.grid.b_rev,
                                fr_pad.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                fi_pad.reshape(n_lvl, n_tiles, ROKHLIN_TILE_WIDTH),
                                gr_pad,
                                gi_pad,
                            )
                            lr += gr_pad.reshape(n_lvl, n_dir_pad)[:, :n_dir]
                            li += gi_pad.reshape(n_lvl, n_dir_pad)[:, :n_dir]
                    else:
                        assert mc_arr is not None
                        self._m2l_rokhlin_level_numpy(op, mc_arr, l_bufs_c[ell])
                m2l_s += time.perf_counter() - tm0

                # Retain M[ell] only for parent M2M (or free at ell == 2).
                if ell > 2:
                    prev_mr, prev_mi, prev_mc, prev_bytes = mr, mi, mc_arr, m_bytes
                else:
                    _track_sub(m_bytes)

            # (B) Streaming Downward Pass: List 4 -> L2P -> L2L -> free L[ell].
            for ell in range(2, self._max_level + 1):
                op = self._level_ops[ell]
                n_lvl = self._level_boxes[ell].size
                width = (
                    op.grid.n_dir
                    if (op.is_high and op.grid is not None)
                    else ((op.p + 1) * (op.p + 1))
                )
                l_bytes = n_lvl * width * 16

                # (i) List 4 P2L into level ell
                if ell in self._l4_by_level:
                    tl4 = time.perf_counter()
                    if lib is not None:
                        t_boxes, t_locs, l4_ptr, s_boxes = self._l4_by_level[ell]
                        lr, li = l_bufs_r[ell], l_bufs_i[ell]
                        if not op.is_high:
                            rc = int(
                                lib.eval_list4_low_3d_c(
                                    t_boxes.size,
                                    t_boxes,
                                    t_locs,
                                    l4_ptr,
                                    s_boxes,
                                    self._src_start,
                                    self._src_end,
                                    self._cx,
                                    self._cy,
                                    self._cz,
                                    self._sx_ord,
                                    self._sy_ord,
                                    self._sz_ord,
                                    1 if has_chg else 0,
                                    cr,
                                    ci,
                                    1 if has_dip else 0,
                                    pxr,
                                    pxi,
                                    pyr,
                                    pyi,
                                    pzr,
                                    pzi,
                                    kr,
                                    ki,
                                    op.p,
                                    op.rscale,
                                    nt,
                                    lr.ravel(),
                                    li.ravel(),
                                )
                            )
                        else:
                            assert op.grid is not None
                            rc = int(
                                lib.eval_list4_high_3d_c(
                                    t_boxes.size,
                                    t_boxes,
                                    t_locs,
                                    l4_ptr,
                                    s_boxes,
                                    self._src_start,
                                    self._src_end,
                                    self._tgt_start,
                                    self._tgt_end,
                                    self._cx,
                                    self._cy,
                                    self._cz,
                                    self._sx_ord,
                                    self._sy_ord,
                                    self._sz_ord,
                                    self._tx_ord,
                                    self._ty_ord,
                                    self._tz_ord,
                                    1 if has_chg else 0,
                                    cr,
                                    ci,
                                    1 if has_dip else 0,
                                    pxr,
                                    pxi,
                                    pyr,
                                    pyi,
                                    pzr,
                                    pzi,
                                    kr,
                                    ki,
                                    op.l_eff_list34,
                                    op.grid.n_dir,
                                    op.grid.dir_x,
                                    op.grid.dir_y,
                                    op.grid.dir_z,
                                    pg,
                                    nt,
                                    lr.ravel(),
                                    li.ravel(),
                                    pot_r,
                                    pot_i,
                                    gx_r,
                                    gx_i,
                                    gy_r,
                                    gy_i,
                                    gz_r,
                                    gz_i,
                                )
                            )
                        if rc != 0:
                            raise MemoryError("List 4 P2L failed")
                    else:
                        pot_c = np.zeros(n_tgt, dtype=np.complex128)
                        gx_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gy_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gz_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        self._list4_level_numpy(
                            ell,
                            op,
                            l_bufs_c[ell],
                            has_chg,
                            cr,
                            ci,
                            has_dip,
                            pxr,
                            pxi,
                            pyr,
                            pyi,
                            pzr,
                            pzi,
                            pg,
                            pot_c,
                            gx_c,
                            gy_c,
                            gz_c,
                        )
                        pot_r += pot_c.real
                        pot_i += pot_c.imag
                        if (
                            pg == 2
                            and gx_c is not None
                            and gy_c is not None
                            and gz_c is not None
                        ):
                            gx_r += gx_c.real
                            gx_i += gx_c.imag
                            gy_r += gy_c.real
                            gy_i += gy_c.imag
                            gz_r += gz_c.real
                            gz_i += gz_c.imag
                    list4_s += time.perf_counter() - tl4

                # (ii) L2P for target leaves at level ell
                tl_ids, tl_locs = self._level_tgt_leaves[ell]
                if tl_ids.size > 0:
                    tlp = time.perf_counter()
                    if lib is not None:
                        lr, li = l_bufs_r[ell], l_bufs_i[ell]
                        if not op.is_high:
                            rc = int(
                                lib.eval_l2p_low_3d_c(
                                    tl_ids.size,
                                    tl_ids,
                                    tl_locs,
                                    self._tgt_start,
                                    self._tgt_end,
                                    self._cx,
                                    self._cy,
                                    self._cz,
                                    self._tx_ord,
                                    self._ty_ord,
                                    self._tz_ord,
                                    kr,
                                    ki,
                                    op.p,
                                    op.rscale,
                                    pg,
                                    nt,
                                    lr.ravel(),
                                    li.ravel(),
                                    pot_r,
                                    pot_i,
                                    gx_r,
                                    gx_i,
                                    gy_r,
                                    gy_i,
                                    gz_r,
                                    gz_i,
                                )
                            )
                            if rc != 0:
                                raise MemoryError("Low-freq L2P failed")
                        else:
                            assert (
                                op.grid is not None
                                and op.l2p_tgt_idx is not None
                                and op.l2p_tgt_loc is not None
                                and op.l2p_rx is not None
                                and op.l2p_ry is not None
                                and op.l2p_rz is not None
                            )
                            if pg == 1:
                                l2p_knl = native_c_wideband_3d_kernel(
                                    "l2p_high",
                                    dtype_str="<f8",
                                    parallel=use_par,
                                    is_real_k=is_real_k,
                                )
                                l2p_knl(
                                    op.l2p_tgt_idx,
                                    op.l2p_tgt_loc,
                                    op.l2p_rx,
                                    op.l2p_ry,
                                    op.l2p_rz,
                                    kr,
                                    ki,
                                    op.grid.dir_x,
                                    op.grid.dir_y,
                                    op.grid.dir_z,
                                    op.grid.weights,
                                    lr,
                                    li,
                                    pot_r,
                                    pot_i,
                                )
                            else:
                                l2p_g_knl = native_c_wideband_3d_kernel(
                                    "l2p_high_grad",
                                    dtype_str="<f8",
                                    parallel=use_par,
                                    is_real_k=is_real_k,
                                )
                                l2p_g_knl(
                                    op.l2p_tgt_idx,
                                    op.l2p_tgt_loc,
                                    op.l2p_rx,
                                    op.l2p_ry,
                                    op.l2p_rz,
                                    kr,
                                    ki,
                                    op.grid.dir_x,
                                    op.grid.dir_y,
                                    op.grid.dir_z,
                                    op.grid.weights,
                                    lr,
                                    li,
                                    pot_r,
                                    pot_i,
                                    gx_r,
                                    gx_i,
                                    gy_r,
                                    gy_i,
                                    gz_r,
                                    gz_i,
                                )
                    else:
                        pot_c = np.zeros(n_tgt, dtype=np.complex128)
                        gx_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gy_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        gz_c = (
                            np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
                        )
                        self._l2p_level_numpy(
                            ell, op, l_bufs_c[ell], pg, pot_c, gx_c, gy_c, gz_c
                        )
                        pot_r += pot_c.real
                        pot_i += pot_c.imag
                        if (
                            pg == 2
                            and gx_c is not None
                            and gy_c is not None
                            and gz_c is not None
                        ):
                            gx_r += gx_c.real
                            gx_i += gx_c.imag
                            gy_r += gy_c.real
                            gy_i += gy_c.imag
                            gz_r += gz_c.real
                            gz_i += gz_c.imag
                    l2p_s += time.perf_counter() - tlp

                # (iii) Downward L2L to level ell+1
                if ell < self._max_level:
                    td0 = time.perf_counter()
                    op_c = self._level_ops[ell + 1]
                    par_loc, oct_c = self._child_parent_loc[ell + 1]
                    if lib is not None:
                        lr, li = l_bufs_r[ell], l_bufs_i[ell]
                        lcr, lci = l_bufs_r[ell + 1], l_bufs_i[ell + 1]
                        if not op.is_high and not op_c.is_high:
                            assert (
                                op.coax_l2l_r is not None
                                and op.coax_l2l_i is not None
                            )
                            rc = int(
                                lib.eval_l2l_low_3d_c(
                                    par_loc.size,
                                    par_loc,
                                    oct_c,
                                    op.p,
                                    op_c.p,
                                    self._max_low_p + 1,
                                    self._d_pos,
                                    self._d_neg,
                                    self._d_off,
                                    self._c_phi_tab.ravel(),
                                    self._s_phi_tab.ravel(),
                                    op.coax_l2l_r.ravel(),
                                    op.coax_l2l_i.ravel(),
                                    lr.ravel(),
                                    li.ravel(),
                                    lcr.ravel(),
                                    lci.ravel(),
                                    nt,
                                )
                            )
                        elif op.is_high and op_c.is_high:
                            assert (
                                op.grid is not None
                                and op_c.grid is not None
                                and op.an_even is not None
                                and op.an_odd is not None
                                and op.sh_dn_r is not None
                                and op.sh_dn_i is not None
                            )
                            rc = int(
                                lib.eval_l2l_high_3d_c(
                                    par_loc.size,
                                    par_loc,
                                    oct_c,
                                    op_c.grid.L,
                                    op_c.grid.n_th,
                                    op_c.grid.n_ph,
                                    op.grid.n_th,
                                    op.grid.n_ph,
                                    op.an_even.ravel(),
                                    op.an_odd.ravel(),
                                    op.sh_dn_r.ravel(),
                                    op.sh_dn_i.ravel(),
                                    lr.ravel(),
                                    li.ravel(),
                                    lcr.ravel(),
                                    lci.ravel(),
                                    nt,
                                )
                            )
                        else:
                            assert (
                                op.grid is not None
                                and op.bridge_a_r is not None
                                and op.bridge_a_i is not None
                                and op.sh_dn_r is not None
                                and op.sh_dn_i is not None
                            )
                            rc = int(
                                lib.eval_high_to_low_l2l_3d_c(
                                    par_loc.size,
                                    par_loc,
                                    oct_c,
                                    op_c.p,
                                    op.grid.n_th,
                                    op.grid.n_ph,
                                    op.bridge_a_r.ravel(),
                                    op.bridge_a_i.ravel(),
                                    op.sh_dn_r.ravel(),
                                    op.sh_dn_i.ravel(),
                                    lr.ravel(),
                                    li.ravel(),
                                    lcr.ravel(),
                                    lci.ravel(),
                                    nt,
                                )
                            )
                        if rc != 0:
                            raise MemoryError("Downward L2L failed")
                    else:
                        self._l2l_numpy(
                            ell, op, op_c, l_bufs_c[ell], l_bufs_c[ell + 1]
                        )
                    downward_s += time.perf_counter() - td0

                # Free L[ell] immediately
                if lib is not None:
                    del l_bufs_r[ell], l_bufs_i[ell]
                else:
                    del l_bufs_c[ell]
                _track_sub(l_bytes)

        far_s = time.perf_counter() - t_far0

        # ---- 3. Normalization & Scatter Back to Original Target Order ----
        pot_out = np.empty(n_tgt, dtype=np.complex128)
        pot_out[self._tgt_perm] = (pot_r + 1j * pot_i) * self._alpha

        grad_out: np.ndarray | None = None
        if pg == 2:
            grad_out = np.empty((3, n_tgt), dtype=np.complex128)
            grad_out[0, self._tgt_perm] = (gx_r + 1j * gx_i) * self._alpha
            grad_out[1, self._tgt_perm] = (gy_r + 1j * gy_i) * self._alpha
            grad_out[2, self._tgt_perm] = (gz_r + 1j * gz_i) * self._alpha

        eval_s = time.perf_counter() - t_eval0
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        crossover_lvl = max(high_lvls) if high_lvls else None

        return WidebandHelmholtz3DResult(
            potential=pot_out,
            grad=grad_out,
            timings={
                "tree_s": self._tree_s,
                "setup_s": self._setup_s,
                "near_s": near_s,
                "far_s": far_s,
                "p2m_s": p2m_s,
                "upward_s": upward_s,
                "m2l_s": m2l_s,
                "downward_s": downward_s,
                "l2p_s": l2p_s,
                "list3_s": list3_s,
                "list4_s": list4_s,
                "eval_s": eval_s,
                "total_s": self._tree_s + self._setup_s + eval_s,
            },
            stats={
                "n_src": self._n_src,
                "n_tgt": self._n_tgt,
                "n_boxes": self._n_boxes,
                "n_leaves": self._n_leaves,
                "max_level": self._max_level,
                "ncrit": self._ncrit,
                "n_low_levels": len(low_lvls),
                "n_high_levels": len(high_lvls),
                "crossover_level": crossover_lvl,
                "backend": self._backend,
                "num_threads": self._num_threads,
                "level_orders": {
                    ell: (
                        op.grid.L if (op.is_high and op.grid is not None) else op.p
                    )
                    for ell, op in self._level_ops.items()
                },
                "level_sig_sizes": {
                    ell: op.grid.n_dir
                    for ell, op in self._level_ops.items()
                    if op.is_high and op.grid is not None
                },
                "peak_far_bytes": peak_far_bytes,
            },
        )


# ---------------------------------------------------------------------------
# 7. Convenience Top-Level FMM & Compiled C99+OpenMP Direct Reference
# ---------------------------------------------------------------------------


def wideband_helmholtz_3d_fmm(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    tol: float = 1e-6,
    pg: int = 1,
    ncrit: int | None = None,
    max_level: int = 20,
    normalization: Helmholtz3DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
) -> WidebandHelmholtz3DResult:
    """One-shot 3D wideband Helmholtz FMM evaluation.

    Constructs a :class:`WidebandHelmholtz3DFMM` instance and immediately
    evaluates the requested charge/dipole potential (and optional gradient).

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 3D dipole orientation vectors.
    dipoles:
        Optional complex 3D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance.
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    ncrit:
        Optional maximum leaf point capacity.
    max_level:
        Maximum octree depth.
    normalization:
        ``"green"`` (:math:`e^{ikr}/(4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr}/r`).
    crossover_kh:
        Optional manual low-to-high frequency crossover threshold.
    use_native_c:
        Use the compiled C99+OpenMP backend when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).

    Returns
    -------
    WidebandHelmholtz3DResult
        Evaluated potentials, optional gradients, timings, and diagnostics.
    """
    cfg = WidebandHelmholtz3DConfig(
        k=k,
        tol=tol,
        ncrit=ncrit,
        max_level=max_level,
        normalization=normalization,
        crossover_kh=crossover_kh,
        use_native_c=use_native_c,
        num_threads=num_threads,
        points_layout=points_layout,
    )
    solver = WidebandHelmholtz3DFMM(sources, targets=targets, config=cfg)
    return solver.evaluate(
        charges=charges,
        dipstr=dipstr,
        dipvec=dipvec,
        dipoles=dipoles,
        pg=pg,
    )


def direct_helmholtz_3d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz3DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
    target_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 3D Helmholtz direct sum via compiled C99+OpenMP or NumPy.

    Parameters
    ----------
    sources:
        3D source coordinates of shape ``(3, n_src)`` or ``(n_src, 3)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 3D target coordinates. When ``None``, evaluates at
        ``sources`` excluding self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 3D dipole orientation vectors.
    dipoles:
        Optional complex 3D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    normalization:
        ``"green"`` (:math:`e^{ikr}/(4\\pi r)`) or ``"raw"``
        (:math:`e^{ikr}/r`).
    use_native_c:
        Use the compiled C99+OpenMP direct summation kernel when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"3xN"``, ``"Nx3"``).
    target_indices:
        Optional 1D integer array of target indices to evaluate (useful for
        fast accuracy verification on large point clouds).

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        ``(potential, grad)`` evaluated at all targets (or the subset
        selected by ``target_indices``).
    """
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kc = complex(k)
    if abs(kc) == 0.0:
        raise ValueError("k must be nonzero")
    if kc.imag < 0.0:
        raise ValueError(f"Im(k) must be non-negative, got {kc.imag!r}")
    if normalization not in ("green", "raw"):
        raise ValueError(f"Unsupported normalization {normalization!r}")
    alpha = _INV_4PI if normalization == "green" else 1.0

    sx, sy, sz = _normalize_points_3d(sources, points_layout, "sources")
    n_src = int(sx.size)
    if targets is None:
        same_src_tgt = True
        tx_full, ty_full, tz_full = sx, sy, sz
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        tx_full, ty_full, tz_full = _normalize_points_3d(
            targets, points_layout, "targets"
        )
        n_tgt_full = int(tx_full.size)

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        tx = np.ascontiguousarray(tx_full[tidx], dtype=np.float64)
        ty = np.ascontiguousarray(ty_full[tidx], dtype=np.float64)
        tz = np.ascontiguousarray(tz_full[tidx], dtype=np.float64)
        self_skip = tidx if same_src_tgt else None
    else:
        tx, ty, tz = tx_full, ty_full, tz_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(tx.size)

    has_chg = charges is not None
    dip_norm = _normalize_dipoles_3d(n_src, dipstr, dipvec, dipoles, points_layout)
    has_dip = dip_norm is not None
    if not has_chg and not has_dip:
        raise ValueError("At least one of 'charges' or dipoles must be provided.")

    if has_chg:
        chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
        cr = np.ascontiguousarray(chg_arr.real, dtype=np.float64)
        ci = np.ascontiguousarray(chg_arr.imag, dtype=np.float64)
    else:
        chg_arr = None
        cr = ci = np.empty(1, dtype=np.float64)

    if has_dip and dip_norm is not None:
        pxr, pxi, pyr, pyi, pzr, pzi = dip_norm
    else:
        pxr = pxi = pyr = pyi = pzr = pzi = np.empty(1, dtype=np.float64)

    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=np.complex128),
            np.zeros((3, n_eval), dtype=np.complex128) if pg == 2 else None,
        )

    lib = _load_c_lib() if use_native_c else None
    if lib is not None:
        pot_r = np.zeros(n_eval, dtype=np.float64)
        pot_i = np.zeros(n_eval, dtype=np.float64)
        gx_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gz_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        nt = int(num_threads) if num_threads is not None else 0
        if nt > 0:
            lib.set_omp_threads_3d_c(nt)
        if has_chg and not has_dip:
            if pg == 1:
                dir_knl = native_c_wideband_3d_kernel(
                    "direct_helmholtz",
                    dtype_str="<f8",
                    parallel=(nt != 1),
                    is_real_k=(kc.imag == 0.0),
                )
                dir_knl(
                    sx,
                    sy,
                    sz,
                    tx,
                    ty,
                    tz,
                    cr,
                    ci,
                    kc.real,
                    kc.imag,
                    pot_r,
                    pot_i,
                )
            else:
                dir_g_knl = native_c_wideband_3d_kernel(
                    "direct_helmholtz_grad",
                    dtype_str="<f8",
                    parallel=(nt != 1),
                    is_real_k=(kc.imag == 0.0),
                )
                dir_g_knl(
                    sx,
                    sy,
                    sz,
                    tx,
                    ty,
                    tz,
                    cr,
                    ci,
                    kc.real,
                    kc.imag,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                    gz_r,
                    gz_i,
                )
        else:
            has_skip = 1 if self_skip is not None else 0
            skip_arr = self_skip if self_skip is not None else _DUMMY_I32
            lib.eval_direct_3d_c(
                n_src,
                sx,
                sy,
                sz,
                n_eval,
                tx,
                ty,
                tz,
                has_skip,
                skip_arr,
                1 if has_chg else 0,
                cr,
                ci,
                1 if has_dip else 0,
                pxr,
                pxi,
                pyr,
                pyi,
                pzr,
                pzi,
                kc.real,
                kc.imag,
                pg,
                nt,
                pot_r,
                pot_i,
                gx_r,
                gx_i,
                gy_r,
                gy_i,
                gz_r,
                gz_i,
            )
        pot = (pot_r + 1j * pot_i) * alpha
        if pg == 2:
            grad = np.empty((3, n_eval), dtype=np.complex128)
            grad[0] = (gx_r + 1j * gx_i) * alpha
            grad[1] = (gy_r + 1j * gy_i) * alpha
            grad[2] = (gz_r + 1j * gz_i) * alpha
            return pot, grad
        return pot, None

    # Pure-NumPy chunked direct reference
    pot = np.zeros(n_eval, dtype=np.complex128)
    grad = np.zeros((3, n_eval), dtype=np.complex128) if pg == 2 else None
    px_c = (pxr + 1j * pxi) if has_dip else None
    py_c = (pyr + 1j * pyi) if has_dip else None
    pz_c = (pzr + 1j * pzi) if has_dip else None
    chunk = max(1, min(n_eval, 256))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        dx = tx[s0:s1, None] - sx[None, :]
        dy = ty[s0:s1, None] - sy[None, :]
        dz = tz[s0:s1, None] - sz[None, :]
        r2 = dx * dx + dy * dy + dz * dz
        mask = r2 > 0.0
        if self_skip is not None:
            rows = np.arange(s1 - s0)
            cols = self_skip[s0:s1]
            valid_skip = (cols >= 0) & (cols < n_src)
            mask[rows[valid_skip], cols[valid_skip]] = False
        safe_r2 = np.where(mask, r2, 1.0)
        r = np.sqrt(safe_r2)
        inv_r = np.where(mask, 1.0 / r, 0.0)
        inv_r2 = np.where(mask, 1.0 / safe_r2, 0.0)
        ekr = np.where(mask, np.exp(1j * kc * r) * inv_r, 0.0)

        if has_chg and chg_arr is not None:
            pot[s0:s1] += ekr @ chg_arr
            if pg == 2 and grad is not None:
                fq = ekr * (1j * kc * r - 1.0) * inv_r2 * chg_arr[None, :]
                grad[0, s0:s1] += np.sum(fq * dx, axis=1)
                grad[1, s0:s1] += np.sum(fq * dy, axis=1)
                grad[2, s0:s1] += np.sum(fq * dz, axis=1)
        if has_dip and px_c is not None and py_c is not None and pz_c is not None:
            rdp = dx * px_c[None, :] + dy * py_c[None, :] + dz * pz_c[None, :]
            f = ekr * (1.0 - 1j * kc * r) * inv_r2
            pot[s0:s1] += np.sum(f * rdp, axis=1)
            if pg == 2 and grad is not None:
                fp = (
                    ekr
                    * ((kc * kc) * safe_r2 - 3.0 * (1.0 - 1j * kc * r))
                    * (inv_r2 * inv_r2)
                    * rdp
                )
                grad[0, s0:s1] += np.sum(f * px_c[None, :] + fp * dx, axis=1)
                grad[1, s0:s1] += np.sum(f * py_c[None, :] + fp * dy, axis=1)
                grad[2, s0:s1] += np.sum(f * pz_c[None, :] + fp * dz, axis=1)
    pot *= alpha
    if grad is not None:
        grad *= alpha
    return pot, grad


__all__ = [
    "Helmholtz3DNormalization",
    "PointsLayout3D",
    "WidebandHelmholtz3DConfig",
    "WidebandHelmholtz3DFMM",
    "WidebandHelmholtz3DResult",
    "direct_helmholtz_3d",
    "wideband_helmholtz_3d_c_available",
    "wideband_helmholtz_3d_fmm",
]
