# SPDX-License-Identifier: MIT
"""Pluggable O(p^2) 6-cone M2L operators: symbolic ``monomial_exp`` and universal
``svd``.

Implements the two pluggable 6-cone M2L compressors sharing one Loopty runtime:

1. **Flagship ``m2l_mode="monomial_exp"`` (Zero Special Functions,
   Register-Resident)**:

   - Uses pure-algebraic degree-block Cartesian-to-Fourier transforms (exact
     trigonometric polynomial expansion of :math:`(\\cos\\phi)^\\alpha
     (\\sin\\phi)^\\beta`, zero Legendre/Bessel calls).
   - Evaluates radial polynomials via register-resident Horner in
     :math:`(\\rho\\lambda_k)^2` and MSB binary exponentiation directly from
     1D ``lam_rho`` (zero ``lam_pow_deg`` tables).
   - Evaluates azimuthal synthesis and adjoint projections via zero-trig-loop
     Goertzel--Clenshaw and Reinsch-stabilized recurrences in scalar shift
     registers (zero dense ``az`` tables, zero inner-loop trig calls).
   - Computes all 98 List-2 exponential translation shifts from tiny 1D factor
     tables (no dense ``98 x n_exp`` shift tables).
   - Lifts **3D Biharmonic** (:math:`r` via exact :math:`-\\partial_\\lambda`
     ``(1 + lam*z) exp(-lam*z)``) directly in exponential space.

2. **Universal ``m2l_mode="svd"`` (Works for EVERY Symbolic Kernel)**:

   - Symbolically/recursively builds the exact PDE-compressed M2L matrices on
     the 32 canonical :math:`+z`-cone quadrant offsets (``0 <= dx, dy <= 3``,
     ``dz in {2, 3}``).
   - Compresses them via 3D-parity-preserving SVD to rank
     :math:`r(\\varepsilon) \\ll n_{\\text{modes}}` verified to ``< tol`` across
     all 316 List-2 offsets.
   - Maps to all 6 cones via exact Cartesian axis swaps (with per-axis-pair
     compression for anisotropic tensor components such as
     Stokeslet/Elasticity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    TaylorBasisSpec,
    build_taylor_axis_swaps,
    build_taylor_basis,
    build_taylor_m2l_matrices,
    pack_sparse_block_matrix,
)


#: Canonical names of the 6 half-space directional cones in 3D.
CONE_NAMES: tuple[str, ...] = ("+z", "-z", "+y", "-y", "+x", "-x")

# Axis-pair index for each 3D cone: 0 -> ±z, 1 -> ±y, 2 -> ±x.
CONE_AXIS: tuple[int, ...] = (0, 0, 1, 1, 2, 2)

# Sign (+1 or -1) of the primary axis displacement for each 3D cone.
CONE_SIGN: tuple[int, ...] = (1, -1, 1, -1, 1, -1)

#: Euler--Mascheroni constant used in the exact 2D Laplace exponential integral.
_EULER_GAMMA: float = 0.5772156649015328606


def cone_names_for_dim(dim: int) -> tuple[str, ...]:
    """Return canonical :math:`2d` half-space cone names for ``dim in (1, 2, 3)``."""
    d = int(dim)
    if d == 1:
        return ("+x", "-x")
    if d == 2:
        return ("+y", "-y", "+x", "-x")
    if d == 3:
        return CONE_NAMES
    raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")


# Precomputed optimal generalized Gaussian radial quadrature (lam, w) and
# half-circle azimuthal ring counts (Hz, Hy, Hx) for 3D Laplace (tol = 10^-k,
# k=2..12).
_PRECOMPUTED_LAPLACE_GGQ: dict[
    int,
    tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
    ],
] = {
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
        (2, 4, 6, 9, 11, 13, 15),
        (2, 4, 5, 7, 9, 11, 12),
        (2, 3, 4, 5, 6, 7, 8),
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
        (2, 4, 6, 9, 11, 13, 16, 18, 20, 22),
        (2, 4, 6, 7, 9, 11, 13, 15, 16, 18),
        (2, 3, 4, 6, 7, 8, 9, 10, 11, 11),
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
        (3, 3, 5, 7, 9, 11, 13, 16, 18, 20, 23, 25, 27, 29),
        (2, 2, 4, 6, 8, 9, 11, 13, 15, 17, 18, 20, 22, 23),
        (2, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13, 13, 14, 15),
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
        (3, 4, 5, 7, 8, 9, 11, 13, 16, 18, 20, 23, 25, 27, 30, 32, 34, 36),
        (3, 3, 4, 6, 7, 8, 10, 11, 13, 15, 17, 19, 21, 22, 24, 26, 27, 29),
        (2, 3, 4, 5, 6, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19),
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
        (
            2,
            4,
            5,
            7,
            8,
            10,
            11,
            13,
            15,
            17,
            19,
            21,
            23,
            26,
            28,
            30,
            32,
            34,
            35,
            37,
            39,
            40,
            42,
        ),
        (
            2,
            4,
            5,
            6,
            7,
            9,
            10,
            11,
            13,
            15,
            16,
            18,
            20,
            21,
            23,
            24,
            26,
            27,
            29,
            30,
            31,
            32,
            33,
        ),
        (
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            18,
            19,
            20,
            20,
            21,
            22,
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
        (
            3,
            4,
            5,
            7,
            8,
            10,
            12,
            13,
            15,
            17,
            19,
            21,
            23,
            26,
            28,
            30,
            32,
            35,
            37,
            39,
            41,
            43,
            45,
            46,
            47,
            50,
        ),
        (
            3,
            4,
            5,
            6,
            7,
            9,
            10,
            12,
            13,
            15,
            16,
            18,
            20,
            21,
            23,
            25,
            27,
            28,
            30,
            32,
            33,
            35,
            36,
            37,
            38,
            39,
        ),
        (
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            24,
            24,
            25,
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
        (
            3,
            4,
            5,
            7,
            8,
            10,
            11,
            13,
            15,
            16,
            18,
            20,
            22,
            24,
            26,
            28,
            30,
            32,
            34,
            36,
            38,
            40,
            42,
            44,
            46,
            47,
            49,
            50,
            52,
            53,
            54,
            57,
        ),
        (
            3,
            4,
            5,
            6,
            7,
            9,
            10,
            11,
            13,
            14,
            16,
            17,
            19,
            20,
            22,
            24,
            25,
            27,
            28,
            30,
            31,
            33,
            34,
            36,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
            45,
        ),
        (
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            23,
            24,
            25,
            25,
            26,
            26,
            27,
            27,
            28,
            29,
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
        (
            3,
            4,
            6,
            7,
            8,
            10,
            11,
            13,
            15,
            17,
            18,
            20,
            22,
            24,
            26,
            28,
            30,
            32,
            34,
            36,
            39,
            41,
            43,
            45,
            47,
            48,
            50,
            52,
            54,
            55,
            57,
            58,
            59,
            60,
            62,
        ),
        (
            3,
            4,
            5,
            6,
            8,
            9,
            10,
            12,
            13,
            14,
            16,
            17,
            19,
            21,
            22,
            24,
            25,
            27,
            29,
            30,
            32,
            33,
            35,
            37,
            38,
            39,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            48,
            50,
        ),
        (
            3,
            4,
            5,
            6,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            27,
            28,
            29,
            29,
            30,
            30,
            30,
            30,
            32,
        ),
    ),
    10: (
        (
            0.014622383322809093,
            0.076851988532709622,
            0.18848111199615036,
            0.3493379367433278,
            0.55873308712218717,
            0.8158076844681974,
            1.1198204665978539,
            1.4696894155157103,
            1.8640035975084663,
            2.3013721910777041,
            2.7803600593695572,
            3.2992597231020877,
            3.8561139426263531,
            4.4488751534713895,
            5.0754641908204166,
            5.7337111328540473,
            6.4212884959153449,
            7.1357048057958714,
            7.8743480975593343,
            8.6345385450780494,
            9.4135606770274958,
            10.208666783019815,
            11.017058353574235,
            11.835861258227645,
            12.662115728688422,
            13.492801949485829,
            14.324905656976076,
            15.155485552250566,
            15.981661712903307,
            16.800496846132919,
            17.608939706965483,
            18.404044122850127,
            19.183146189132831,
            19.943487180269344,
            20.682199096223385,
            21.396695512626625,
            22.084484022396783,
            22.741857535368688,
            23.961854663397222,
        ),
        (
            0.037495934257773672,
            0.086941494138813413,
            0.13630531695261308,
            0.18528218285863365,
            0.23335776025030169,
            0.28068106484267796,
            0.32716261139353886,
            0.37233162264974706,
            0.41606731962328658,
            0.45843577197093777,
            0.49925443372199235,
            0.5382153170367312,
            0.57515091968340271,
            0.6100263042253562,
            0.64279139889707726,
            0.67331462648940998,
            0.70142401427007972,
            0.72697232839355552,
            0.74986706403752124,
            0.77006121464949062,
            0.78752544521101109,
            0.80222081385609623,
            0.81408352786041616,
            0.82302858289836789,
            0.82897587677100404,
            0.83189283108146683,
            0.83182439205379577,
            0.82885776500531883,
            0.82300661389464647,
            0.81415015108404365,
            0.80223704306794574,
            0.78752995547658022,
            0.77019747306979025,
            0.74993295902037604,
            0.72711664877966209,
            0.70210833058789268,
            0.67439554880153252,
            0.94969369111731727,
            1.9699438886979574,
        ),
        (
            3,
            5,
            6,
            7,
            9,
            10,
            12,
            13,
            15,
            17,
            18,
            20,
            22,
            24,
            26,
            28,
            30,
            32,
            34,
            37,
            39,
            41,
            43,
            45,
            47,
            49,
            51,
            53,
            55,
            56,
            58,
            60,
            61,
            63,
            64,
            65,
            66,
            67,
            70,
        ),
        (
            4,
            5,
            7,
            8,
            9,
            10,
            11,
            13,
            14,
            16,
            17,
            19,
            20,
            22,
            23,
            25,
            27,
            28,
            30,
            31,
            33,
            35,
            36,
            38,
            40,
            41,
            43,
            44,
            45,
            47,
            48,
            49,
            50,
            51,
            52,
            53,
            53,
            54,
            56,
        ),
        (
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            9,
            10,
            11,
            12,
            13,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            28,
            29,
            30,
            31,
            31,
            32,
            32,
            33,
            33,
            33,
            34,
            34,
            35,
        ),
    ),
}


def classify_list2_offset(*offset: int) -> int:
    """Classify canonical List-2 offset into a :math:`2d`-cone index ``0..2d-1``.

    - ``dim=1`` (``(dx,)``): 2 cones ``("+x", "-x")`` partitioning all 4
      offsets with sizes ``(2, 2)``.
    - ``dim=2`` (``(dx, dy)``): 4 cones ``("+y", "-y", "+x", "-x")``
      partitioning all 40 offsets with sizes ``(14, 14, 6, 6)``.
    - ``dim=3`` (``(dx, dy, dz)``): 6 cones ``("+z", "-z", "+y", "-y", "+x",
      "-x")`` partitioning all 316 offsets with sizes
      ``(98, 98, 42, 42, 18, 18)``.
    """
    d = len(offset)
    if d == 1:
        dx = int(offset[0])
        if abs(dx) < 2 or abs(dx) > 3:
            raise ValueError(f"({dx},) is not a valid 1D List-2 offset")
        return 0 if dx > 0 else 1
    if d == 2:
        dx, dy = int(offset[0]), int(offset[1])
        adx, ady = abs(dx), abs(dy)
        if max(adx, ady) < 2 or max(adx, ady) > 3:
            raise ValueError(f"({dx}, {dy}) is not a valid 2D List-2 offset")
        if ady >= 2:
            return 0 if dy > 0 else 1
        return 2 if dx > 0 else 3
    if d == 3:
        dx, dy, dz = int(offset[0]), int(offset[1]), int(offset[2])
        adx, ady, adz = abs(dx), abs(dy), abs(dz)
        if max(adx, ady, adz) < 2 or max(adx, ady, adz) > 3:
            raise ValueError(f"({dx}, {dy}, {dz}) is not a valid 3D List-2 offset")
        if adz >= 2:
            return 0 if dz > 0 else 1
        if ady >= 2:
            return 2 if dy > 0 else 3
        return 4 if dx > 0 else 5
    raise ValueError(f"expected 1D, 2D, or 3D offset, got length {d}")


def offset_to_local_frame(cone_id: int, *offset: int) -> tuple[int, ...]:
    """Map global offset into local cone coordinates with primary axis last."""
    d = len(offset)
    if d == 1:
        dx = int(offset[0])
        if cone_id == 0:
            return (dx,)
        if cone_id == 1:
            return (-dx,)
        raise ValueError(f"invalid 1D cone_id={cone_id}")
    if d == 2:
        dx, dy = int(offset[0]), int(offset[1])
        if cone_id == 0:
            return (dx, dy)
        if cone_id == 1:
            return (dx, -dy)
        if cone_id == 2:
            return (dy, dx)
        if cone_id == 3:
            return (dy, -dx)
        raise ValueError(f"invalid 2D cone_id={cone_id}")
    if d == 3:
        dx, dy, dz = int(offset[0]), int(offset[1]), int(offset[2])
        if cone_id == 0:
            return (dx, dy, dz)
        if cone_id == 1:
            return (dx, dy, -dz)
        if cone_id == 2:
            return (dz, dx, dy)
        if cone_id == 3:
            return (dz, dx, -dy)
        if cone_id == 4:
            return (dy, dz, dx)
        if cone_id == 5:
            return (dy, dz, -dx)
        raise ValueError(f"invalid 3D cone_id={cone_id}")
    raise ValueError(f"expected 1D, 2D, or 3D offset, got length {d}")


@lru_cache(maxsize=4)
def canonical_list2_cone_tables(
    dim: int = 3,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Return ``(cone_local_offsets, cone_lut, cid_lut)`` for all List-2 offsets
    in dimension ``dim in (1, 2, 3)``.
    """
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    n_cones = 2 * d
    cone_lists: list[list[tuple[int, ...]]] = [[] for _ in range(n_cones)]
    lut_size = 7**d
    cone_lut = np.full(lut_size, -1, dtype=np.int32)
    cid_lut = np.full(lut_size, -1, dtype=np.int32)

    if d == 1:
        for dx in range(-3, 4):
            if abs(dx) < 2:
                continue
            c = classify_list2_offset(dx)
            loc = offset_to_local_frame(c, dx)
            cid = len(cone_lists[c])
            cone_lists[c].append(loc)
            key = dx + 3
            cone_lut[key] = c
            cid_lut[key] = cid
    elif d == 2:
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                if max(abs(dx), abs(dy)) < 2:
                    continue
                c = classify_list2_offset(dx, dy)
                loc = offset_to_local_frame(c, dx, dy)
                cid = len(cone_lists[c])
                cone_lists[c].append(loc)
                key = (dx + 3) * 7 + (dy + 3)
                cone_lut[key] = c
                cid_lut[key] = cid
    else:
        for dz in range(-3, 4):
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if max(abs(dx), abs(dy), abs(dz)) < 2:
                        continue
                    c = classify_list2_offset(dx, dy, dz)
                    loc = offset_to_local_frame(c, dx, dy, dz)
                    cid = len(cone_lists[c])
                    cone_lists[c].append(loc)
                    key = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                    cone_lut[key] = c
                    cid_lut[key] = cid

    cone_offs = tuple(
        np.ascontiguousarray(lst, dtype=np.int32) for lst in cone_lists
    )
    for arr in (*cone_offs, cone_lut, cid_lut):
        arr.setflags(write=False)
    return cone_offs, cone_lut, cid_lut


def select_taylor_m2l_order(
    tol: float,
    *,
    kind: str = "laplace",
    param_b: float = 0.0,
    dim: int = 3,
) -> int:
    """Select PDE-compressed Cartesian Taylor expansion order :math:`p` for target
    *tol* in dimension ``dim in (1, 2, 3)``.
    """
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    tol_f = max(float(tol), 1e-13)
    k = max(2, min(12, math.ceil(-math.log10(tol_f))))
    if d == 1 and kind in ("laplace", "biharmonic"):
        return 4
    # Standard FMM convergence rate ~ (sqrt(d)/4)^p for volume integrals:
    # k=2 -> p=6, k=3 -> p=8, k=5 -> p=11, k=6 -> p=13, k=9 -> p=18, k=10 -> p=20
    p_base = {
        2: 6,
        3: 8,
        4: 10,
        5: 11,
        6: 13,
        7: 15,
        8: 17,
        9: 18,
        10: 20,
        11: 22,
        12: 24,
    }.get(k, max(6, math.ceil(2.0 * k)))
    if kind == "helmholtz" and param_b > 0.0:
        # Excess bandwidth for oscillatory Helmholtz waves
        p_base += math.ceil(1.8 * float(param_b))
    elif kind == "yukawa" and param_b > 0.5:
        p_base += min(4, math.ceil(0.35 * float(param_b)))
    return min(p_base, 24)


@dataclass(frozen=True)
class TaylorQuadratureRule:
    """Directional exponential quadrature rule for 1D, 2D, or 3D kernels.

    Stores radial nodes ``lam``, axial decay rates ``s_decay``, radial weights
    ``rad_weights``, analytic monopole constant ``bih_const_c``, per-axis
    half-circle azimuthal ring counts and CSR offsets, 1D azimuthal angles, and
    separable 1D exponential step factors for all ``dim`` coordinate axis pairs.
    """

    kind: str
    tol: float
    kappa_b: float
    lam: np.ndarray
    s_decay: np.ndarray
    rad_weights: np.ndarray
    bih_const_c: float
    ring_counts_by_axis: tuple[np.ndarray, ...]
    ring_of_mode_by_axis: tuple[np.ndarray, ...]
    ring_starts_by_axis: tuple[np.ndarray, ...]
    phi_mode_by_axis: tuple[np.ndarray, ...]
    cos_phi_by_axis: tuple[np.ndarray, ...]
    sin_phi_by_axis: tuple[np.ndarray, ...]
    d1_step_by_axis: tuple[np.ndarray, ...]
    cu_step_by_axis: tuple[np.ndarray, ...]
    su_step_by_axis: tuple[np.ndarray, ...]
    cv_step_by_axis: tuple[np.ndarray, ...]
    sv_step_by_axis: tuple[np.ndarray, ...]
    s_mode_by_axis: tuple[np.ndarray, ...]
    lam_mode_by_axis: tuple[np.ndarray, ...]
    k_u_by_axis: tuple[np.ndarray, ...]
    k_v_by_axis: tuple[np.ndarray, ...]
    weight_mode_by_axis: tuple[np.ndarray, ...]
    mode_counts_by_axis: tuple[int, ...]
    dim: int = 3

    @property
    def n_lam(self) -> int:
        """Number of radial quadrature nodes."""
        return int(self.lam.size)

    @property
    def avg_mode_count(self) -> float:
        """Average directional mode count across the :math:`2d` cones."""
        return float(sum(self.mode_counts_by_axis)) / float(
            max(len(self.mode_counts_by_axis), 1)
        )


def _build_laplace_2d_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct verified 1D radial nodes ``(lam, s, w, C_const)`` for 2D Laplace.

    Uses the exact identity
    :math:`-\\ln r = \\gamma_E + \\ln \\Lambda + \\int_0^\\Lambda
    \\frac{e^{-\\lambda y}\\cos(\\lambda x) - 1}{\\lambda}\\,d\\lambda
    + O(e^{-\\Lambda y} / (\\Lambda y))`
    with composite Gauss--Legendre quadrature on ``[0, Lambda]``.
    """
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    l_max = max(8.0, -math.log(max(tol, 1e-13)) + 3.5)
    edges = [0.0, 0.5, 2.0, 5.5]
    while edges[-1] < l_max:
        edges.append(min(l_max, edges[-1] + 5.5))
    edges = [e for e in edges if e < l_max] + [l_max]
    n_per = max(5, min(16, n_digits + 3))
    t_gl, w_gl = leggauss(n_per)
    lams, ws = [], []
    for a, b in pairwise(edges):
        lams.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    lam = np.concatenate(lams)
    w_raw = np.concatenate(ws)
    w_eff = w_raw / lam
    c_const = _EULER_GAMMA + math.log(l_max) - float(np.sum(w_eff))
    return lam, lam.copy(), w_eff, c_const


def _build_yukawa_2d_radial_nodes(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct verified 1D radial nodes ``(lam, s, w)`` for 2D Yukawa
    :math:`K_0(\\kappa_b r) = \\operatorname{Re}\\int_0^\\infty
    \\frac{e^{-s(\\lambda)y + i\\lambda x}}{s(\\lambda)}\\,d\\lambda`.

    Uses the analytic hyperbolic-sine substitution :math:`\\lambda =
    \\kappa_b \\sinh u`, :math:`s(\\lambda) = \\kappa_b \\cosh u`, so
    :math:`d\\lambda / s(\\lambda) = du` removes the :math:`\\kappa_b \\to 0`
    near-origin singularity uniformly across all :math:`\\kappa_b > 0`.
    """
    kb = float(kappa_b)
    s_max = kb + max(3.0, -math.log(max(tol, 1e-13)) + 4.5)
    u_max = math.acosh(max(s_max / kb, 1.0 + 1e-15))
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    edges = [0.0]
    u = 0.0
    while u < u_max - 1e-12:
        u_step_u = u + 1.5
        u_step_lam = math.asinh(math.sinh(u) + 2.5 / kb)
        nxt = min(u_max, u_step_u, u_step_lam)
        edges.append(nxt)
        u = nxt
    n_per = max(6, min(18, n_digits + 4))
    t_gl, w_gl = leggauss(n_per)
    us, ws = [], []
    for a, b in pairwise(edges):
        us.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    u_arr = np.concatenate(us)
    w_eff = np.concatenate(ws)
    lam = kb * np.sinh(u_arr)
    s_dec = kb * np.cosh(u_arr)
    return lam, s_dec, w_eff


def _build_yukawa_radial_nodes(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct verified radial nodes ``(lam, s, w)`` for 3D Yukawa."""
    s_max = max(float(kappa_b) + 2.0, -math.log(max(tol, 1e-13)) + 2.5)
    lam_max = math.sqrt(max(s_max * s_max - kappa_b * kappa_b, 1.0))
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    # Composite Gauss-Legendre in lam with fine panel near 0 for smooth s(lam)
    edges = [0.0]
    cur = 0.0
    step = min(1.5, lam_max / 3.0)
    while cur < lam_max - 1e-12:
        nxt = min(lam_max, cur + step)
        edges.append(nxt)
        cur = nxt
        step = min(step * 1.6, 5.0)
    n_per = max(5, min(14, n_digits + 2))
    lams, ws = [], []
    t_gl, w_gl = leggauss(n_per)
    for a, b in pairwise(edges):
        lams.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    lam = np.concatenate(lams)
    w_raw = np.concatenate(ws)
    s_dec = np.sqrt(lam * lam + kappa_b * kappa_b)
    # 3D Yukawa Sommerfeld weight: (lam / s) * dlam
    w_eff = w_raw * (lam / s_dec)
    return lam, s_dec, w_eff


def _build_biharmonic_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct verified radial nodes ``(lam, s, w_bih, C_const)`` for 3D
    Biharmonic.
    """
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    l_max = max(10.0, -math.log(max(tol, 1e-13)) + 4.0)
    edges = [0.0, 1.5, 4.5, 10.0]
    while edges[-1] < l_max:
        edges.append(min(l_max, edges[-1] + 6.5))
    edges = [e for e in edges if e < l_max] + [l_max]
    n_per = max(6, min(16, n_digits + 4))
    lams, ws = [], []
    t_gl, w_gl = leggauss(n_per)
    for a, b in pairwise(edges):
        lams.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    lam = np.concatenate(lams)
    w_raw = np.concatenate(ws)
    w_over_l2 = w_raw / (lam * lam)
    c_const = (1.0 / l_max) + float(np.sum(w_over_l2))
    # Integral is: r = C_const - sum (w_k/lam_k^2) * Re[(1+lam*z) e^{-lam*z +
    # i*lam*(x c + y s)}]
    return lam, lam.copy(), -w_over_l2, c_const


def _pick_azimuthal_ring_counts(
    lam: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose half-circle azimuthal ring counts ``(Hz, Hy, Hx)`` guaranteeing ``<
    tol``.
    """
    # Maximum transverse radius rho_max in each cone (worst-case corner in [-1,
    # 1]^2):
    #   z-cone: |du|, |dv| <= 3 -> |u|, |v| <= 4 -> rho_max = sqrt(32) = 5.657
    #   y-cone: |du| <= 1 (|u|<=2), |dv| <= 3 (|v|<=4) -> rho_max = sqrt(20) = 4.472
    #   x-cone: |du|, |dv| <= 1 -> |u|, |v| <= 2 -> rho_max = sqrt(8) = 2.828
    # Trapezoidal rule on [0, pi) with H nodes aliases J_{2H}(lam * rho_max);
    # J_M(x) < tol safely when M >= e/2 * x + C(tol) (verified with margin).
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    margin = 1.6 + 0.45 * n_digits
    counts: list[np.ndarray] = []
    for rho_max in (math.sqrt(32.0), math.sqrt(20.0), math.sqrt(8.0)):
        # 2*H >= 1.38 * lam * rho_max + 2 * margin
        h = np.maximum(2, np.ceil(0.69 * lam * rho_max + margin).astype(np.int32))
        counts.append(h)
    return counts[0], counts[1], counts[2]


@lru_cache(maxsize=64)
def _build_taylor_quadrature_cached(
    kind: str, tol_key: float, kappa_b_key: float, dim: int = 3
) -> TaylorQuadratureRule:
    """Build and cache a dimension-generic :class:`TaylorQuadratureRule`."""
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    tol = float(tol_key)
    kappa_b = float(kappa_b_key)
    bih_const_c = 0.0

    if d == 1:
        if kind != "yukawa":
            raise ValueError(
                f"1D exponential quadrature supports yukawa only, got kind={kind!r}"
            )
        lam = np.array([0.0], dtype=np.float64)
        s_dec = np.array([kappa_b], dtype=np.float64)
        w_rad = np.array([1.0], dtype=np.float64)
        h_axes: tuple[np.ndarray, ...] = (np.ones(1, dtype=np.int32),)
    elif d == 2:
        if kind in ("laplace", "laplace_2ch"):
            lam, s_dec, w_rad, bih_const_c = _build_laplace_2d_radial_nodes(tol)
        elif kind == "yukawa":
            lam, s_dec, w_rad = _build_yukawa_2d_radial_nodes(tol, kappa_b)
        elif kind == "helmholtz":
            from volumential.fmm.taylor_m2l._helmholtz_exp import (
                build_helmholtz_evanescent_radial_nodes,
            )

            lam, s_dec, w_rad = build_helmholtz_evanescent_radial_nodes(
                tol, kappa_b, dim=2
            )
        else:
            raise ValueError(
                f"2D exponential quadrature supports "
                f"laplace/laplace_2ch/yukawa/helmholtz, "
                f"got {kind!r}"
            )
        ones_h = np.ones(int(lam.size), dtype=np.int32)
        h_axes = (ones_h, ones_h.copy())
    elif kind == "laplace":
        k_int = max(2, min(10, math.ceil(-math.log10(max(tol, 1e-12)))))
        lam_t, w_t, hz_t, hy_t, hx_t = _PRECOMPUTED_LAPLACE_GGQ[k_int]
        lam = np.asarray(lam_t, dtype=np.float64)
        s_dec = lam.copy()
        w_rad = np.asarray(w_t, dtype=np.float64)
        h_axes = (
            np.asarray(hz_t, dtype=np.int32),
            np.asarray(hy_t, dtype=np.int32),
            np.asarray(hx_t, dtype=np.int32),
        )
    elif kind == "yukawa":
        lam, s_dec, w_rad = _build_yukawa_radial_nodes(tol, kappa_b)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_evanescent_radial_nodes,
        )

        lam, s_dec, w_rad = build_helmholtz_evanescent_radial_nodes(
            tol, kappa_b, dim=3
        )
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "biharmonic":
        lam, s_dec, w_rad, bih_const_c = _build_biharmonic_radial_nodes(tol)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "biharmonic_smooth":
        from volumential.fmm.taylor_m2l._lifting import (
            build_biharmonic_smooth_radial_nodes,
        )

        lam, s_dec, w_rad, h_axes = build_biharmonic_smooth_radial_nodes(tol)
    else:
        raise ValueError(
            f"exponential quadrature not supported for kind={kind!r}"
        )

    n_lam = int(lam.size)
    ring_of_list: list[np.ndarray] = []
    ring_starts_list: list[np.ndarray] = []
    phi_list: list[np.ndarray] = []
    cos_phi_list: list[np.ndarray] = []
    sin_phi_list: list[np.ndarray] = []
    d1_list: list[np.ndarray] = []
    cu_list: list[np.ndarray] = []
    su_list: list[np.ndarray] = []
    cv_list: list[np.ndarray] = []
    sv_list: list[np.ndarray] = []
    s_mode_list: list[np.ndarray] = []
    lam_mode_list: list[np.ndarray] = []
    ku_list: list[np.ndarray] = []
    kv_list: list[np.ndarray] = []
    wm_list: list[np.ndarray] = []
    mode_counts: list[int] = []

    for h_arr in h_axes:
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(h_arr, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)

        if d < 3:
            # In 1D and 2D there is no azimuthal angle (phi = 0, cos=1, sin=0).
            ring_of = np.arange(n_lam, dtype=np.int32)
            phi_m = np.zeros(n_lam, dtype=np.float64)
            cos_p = np.ones(n_lam, dtype=np.float64)
            sin_p = np.zeros(n_lam, dtype=np.float64)
            s_m = s_dec.copy()
            lam_m = lam.copy()
            ku_m = lam.copy() if d == 2 else np.zeros(n_lam, dtype=np.float64)
            kv_m = np.zeros(n_lam, dtype=np.float64)
            w_m = w_rad.copy()
        else:
            ring_of = np.empty(n_exp, dtype=np.int32)
            phi_m = np.empty(n_exp, dtype=np.float64)
            cos_p = np.empty(n_exp, dtype=np.float64)
            sin_p = np.empty(n_exp, dtype=np.float64)
            s_m = np.empty(n_exp, dtype=np.float64)
            lam_m = np.empty(n_exp, dtype=np.float64)
            ku_m = np.empty(n_exp, dtype=np.float64)
            kv_m = np.empty(n_exp, dtype=np.float64)
            w_m = np.empty(n_exp, dtype=np.float64)

            for k in range(n_lam):
                hk = int(h_arr[k])
                i0, i1 = int(starts[k]), int(starts[k + 1])
                alphas = (np.arange(hk, dtype=np.float64) + 0.5) * (
                    math.pi / float(hk)
                )
                c_a = np.cos(alphas)
                s_a = np.sin(alphas)
                ring_of[i0:i1] = k
                phi_m[i0:i1] = alphas
                cos_p[i0:i1] = c_a
                sin_p[i0:i1] = s_a
                s_m[i0:i1] = s_dec[k]
                lam_m[i0:i1] = lam[k]
                ku_m[i0:i1] = lam[k] * c_a
                kv_m[i0:i1] = lam[k] * s_a
                w_m[i0:i1] = w_rad[k] / float(hk)

        ring_of_list.append(ring_of)
        ring_starts_list.append(starts)
        phi_list.append(phi_m)
        cos_phi_list.append(cos_p)
        sin_phi_list.append(sin_p)
        d1_list.append(np.exp(-s_m))
        cu_list.append(np.cos(ku_m))
        su_list.append(np.sin(ku_m))
        cv_list.append(np.cos(kv_m))
        sv_list.append(np.sin(kv_m))
        s_mode_list.append(s_m)
        lam_mode_list.append(lam_m)
        ku_list.append(ku_m)
        kv_list.append(kv_m)
        wm_list.append(w_m)

    for grp in (
        h_axes,
        ring_of_list,
        ring_starts_list,
        phi_list,
        cos_phi_list,
        sin_phi_list,
        d1_list,
        cu_list,
        su_list,
        cv_list,
        sv_list,
        s_mode_list,
        lam_mode_list,
        ku_list,
        kv_list,
        wm_list,
    ):
        for arr in grp:
            arr.setflags(write=False)
    for arr in (lam, s_dec, w_rad):
        arr.setflags(write=False)

    return TaylorQuadratureRule(
        kind=kind,
        tol=tol,
        kappa_b=kappa_b,
        lam=lam,
        s_decay=s_dec,
        rad_weights=w_rad,
        bih_const_c=bih_const_c,
        ring_counts_by_axis=tuple(h_axes),
        ring_of_mode_by_axis=tuple(ring_of_list),
        ring_starts_by_axis=tuple(ring_starts_list),
        phi_mode_by_axis=tuple(phi_list),
        cos_phi_by_axis=tuple(cos_phi_list),
        sin_phi_by_axis=tuple(sin_phi_list),
        d1_step_by_axis=tuple(d1_list),
        cu_step_by_axis=tuple(cu_list),
        su_step_by_axis=tuple(su_list),
        cv_step_by_axis=tuple(cv_list),
        sv_step_by_axis=tuple(sv_list),
        s_mode_by_axis=tuple(s_mode_list),
        lam_mode_by_axis=tuple(lam_mode_list),
        k_u_by_axis=tuple(ku_list),
        k_v_by_axis=tuple(kv_list),
        weight_mode_by_axis=tuple(wm_list),
        mode_counts_by_axis=tuple(mode_counts),
        dim=d,
    )


def build_taylor_quadrature(
    tol: float,
    *,
    kind: str = "laplace",
    kappa_b: float = 0.0,
    dim: int = 3,
) -> TaylorQuadratureRule:
    """Return the cached :class:`TaylorQuadratureRule` for ``(kind, tol,
    kappa_b, dim)``."""
    tol_key = float(f"{float(tol):.6g}")
    kb_f = float(kappa_b)
    if kind == "helmholtz":
        # Preserve full FP64 wavenumber precision and tiny positive kb > 0.
        kb_key = kb_f
    else:
        kb_key = 0.0 if abs(kb_f) < 1e-14 else float(f"{kb_f:.10g}")
    return _build_taylor_quadrature_cached(kind, tol_key, kb_key, int(dim))


@lru_cache(maxsize=64)
def _monomial_trig_fourier_coeffs(alpha: int, beta: int) -> dict[int, float]:
    """Expand ``(-i)^(alpha+beta) (cos phi)^alpha (sin phi)^beta`` into real Fourier
    channels.

    Channel indexing:
    - ``0`` -> ``1``
    - ``2*m - 1`` -> ``cos(m*phi)`` (``m >= 1``)
    - ``2*m`` -> ``sin(m*phi)`` (``m >= 1``)

    For even ``d = alpha + beta`` the result is the real part; for odd ``d``
    the result is the imaginary part (i.e. divided by ``i``).
    Zero special functions: computed purely by 1D Laurent polynomial convolution.
    """
    d = alpha + beta
    # Polynomial in z = e^{i phi} represented as dict: exponent m -> complex coeff
    poly: dict[int, complex] = {0: 1.0 + 0.0j}
    for _ in range(alpha):
        nxt: dict[int, complex] = {}
        for m, v in poly.items():
            nxt[m + 1] = nxt.get(m + 1, 0.0j) + 0.5 * v
            nxt[m - 1] = nxt.get(m - 1, 0.0j) + 0.5 * v
        poly = nxt
    for _ in range(beta):
        nxt = {}
        for m, v in poly.items():
            nxt[m + 1] = nxt.get(m + 1, 0.0j) - 0.5j * v
            nxt[m - 1] = nxt.get(m - 1, 0.0j) + 0.5j * v
        poly = nxt

    # Multiply by (-i)^d, and if d is odd divide by i to extract imaginary coeff
    prefac = ((-1j) ** d) * (-1j if (d & 1) else 1.0)
    out: dict[int, float] = {}
    for m in range(d + 1):
        c_pos = poly.get(m, 0.0j) * prefac
        c_neg = poly.get(-m, 0.0j) * prefac
        if m == 0:
            val = float(c_pos.real)
            if abs(val) > 1e-15:
                out[0] = val
        else:
            # c_pos e^{im phi} + c_neg e^{-im phi} = (c_pos + c_neg) cos(m phi) +
            # i*(c_pos - c_neg) sin(m phi)
            a_m = float((c_pos + c_neg).real)
            b_m = float((1j * (c_pos - c_neg)).real)
            if abs(a_m) > 1e-15:
                out[2 * m - 1] = a_m
            if abs(b_m) > 1e-15:
                out[2 * m] = b_m
    return out


@dataclass(frozen=True)
class MonomialExpOperators:
    """Compact register-resident ``monomial_exp`` operator tables for one level.

    Notice that NO dense ``(N_lam, k_rad, n_ch)`` radial tables, NO dense
    ``(n_ch, n_exp)`` azimuthal tables, and NO ``98 x n_exp`` shift tables are
    stored — all radial Horner powers, azimuthal angle-addition recurrences,
    and 3D separable E2E shifts are evaluated in registers!
    """

    basis: TaylorBasisSpec
    rule: TaylorQuadratureRule
    n_gamma: int
    n_ch: int
    n_m: int
    n_rad_slots: int
    # Packed sparse Cartesian-to-Fourier transform: (k_c2f, n_f_slots),
    # n_f_slots = n_gamma * n_rad_slots * 2 * n_m (planar cos/sin, descending r)
    c2f_val: np.ndarray
    c2f_col: np.ndarray
    # Packed sparse Fourier-to-Cartesian adjoint: (k_f2c, n_modes)
    f2c_val: np.ndarray
    f2c_col: np.ndarray
    # Tiny 1D radial arrays for register Horner evaluation: (N_lam,)
    lam_rho: np.ndarray
    s_rho: np.ndarray
    rad_weights: np.ndarray
    # Per-channel harmonic degree m = (c + 1) // 2 and odd/imag flag: (n_ch,)
    ch_m: np.ndarray
    ch_is_imag: np.ndarray
    # E2T azimuthal uniform-ring step scalars per axis: (N_lam, n_ch) each
    az_step_by_axis: tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...
    ]
    # Packed sparse Cartesian axis swaps (W_z2y/W_y2x, W_z2x, W_z2y.T/W_y2x.T,
    # W_z2x.T)
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    # Global physical prefactor (e.g. 1/(4*pi*b) in 3D, 1/(2*pi) in 2D)
    global_scale: float
    # Index-0 monopole b_norm (for 3D Biharmonic or 2D Laplace C_const)
    monopole_b_norm: float
    # Dimensionless constant C_const added to monopole (0,...,0) mode
    monopole_const: float = 0.0
    dim: int = 3
    # Optional Helmholtz propagating-band Weyl quadrature rule (2D/3D)
    helmholtz_prop_rule: Any | None = None

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all operator tables stored in FP64."""
        total = (
            self.c2f_val.nbytes
            + self.c2f_col.nbytes
            + self.f2c_val.nbytes
            + self.f2c_col.nbytes
            + self.lam_rho.nbytes
            + self.s_rho.nbytes
            + self.rad_weights.nbytes
            + self.ch_m.nbytes
            + self.ch_is_imag.nbytes
            + self.swap_z2y_val.nbytes
            + self.swap_z2y_col.nbytes
            + self.swap_z2x_val.nbytes
            + self.swap_z2x_col.nbytes
            + self.swap_y2z_t_val.nbytes
            + self.swap_y2z_t_col.nbytes
            + self.swap_x2z_t_val.nbytes
            + self.swap_x2z_t_col.nbytes
        )
        for ax in range(self.dim):
            total += (
                self.rule.phi_mode_by_axis[ax].nbytes
                + self.rule.d1_step_by_axis[ax].nbytes
                + self.rule.cu_step_by_axis[ax].nbytes
                + self.rule.su_step_by_axis[ax].nbytes
                + self.rule.cv_step_by_axis[ax].nbytes
                + self.rule.sv_step_by_axis[ax].nbytes
            )
        if self.helmholtz_prop_rule is not None:
            total += int(self.helmholtz_prop_rule.table_bytes_f64)
        return int(total)


@lru_cache(maxsize=64)
def _build_monomial_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
    dim: int = 3,
) -> MonomialExpOperators:
    """Build and cache dimension-generic :class:`MonomialExpOperators`."""
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    p = int(order)
    pde_order = (
        4 if kind in ("biharmonic", "biharmonic_smooth", "laplace_2ch") else 2
    )
    n_gamma = pde_order
    kb = param_key * box_extent_key if kind in ("yukawa", "helmholtz") else 0.0
    if kind == "yukawa":
        sigma_b = kb * kb
    elif kind == "helmholtz":
        sigma_b = -(kb * kb)
    else:
        sigma_b = 0.0

    basis = build_taylor_basis(p, pde_order=pde_order, sigma_b=sigma_b, dim=d)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=d)
    prop_rule: Any | None = None
    if kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_prop_quadrature,
        )

        prop_rule = build_helmholtz_prop_quadrature(tol_key, kb, dim=d)

    if d == 3:
        n_ch = 2 * p + 1
        n_m = p + 1
        n_rad_slots = (p // 2) + 1
        n_f_slots = n_gamma * n_rad_slots * 2 * n_m

        c2f_dense = np.zeros((n_f_slots, basis.n_modes), dtype=np.float64)
        for mu, (a, b, g) in enumerate(basis.comp_ids):
            deg_xy = a + b
            trig = _monomial_trig_fourier_coeffs(a, b)
            bn = float(basis.b_norms[mu])
            for ch, val in trig.items():
                if ch == 0:
                    m = 0
                    cs = 0
                elif ch & 1:
                    m = (ch + 1) // 2
                    cs = 0
                else:
                    m = ch // 2
                    cs = 1
                r = (deg_xy - m) // 2
                r_rev = n_rad_slots - 1 - r
                slot = (((g * n_rad_slots + r_rev) * 2) + cs) * n_m + m
                c2f_dense[slot, mu] += bn * val
        ch_m = np.asarray([(c + 1) // 2 for c in range(n_ch)], dtype=np.int32)
        ch_is_imag = (ch_m & 1).astype(np.int32)
    elif d == 2:
        # Pure 1D radial Horner in 2D: m=0 (even a=2r, real), m=1 (odd a=2r+1,
        # imag), m=2 (zero padding slot for Goertzel-Clenshaw compatibility).
        n_m = 3
        n_ch = 2 * n_m
        n_rad_slots = (p // 2) + 1
        n_f_slots = n_gamma * n_rad_slots * 2 * n_m

        c2f_dense = np.zeros((n_f_slots, basis.n_modes), dtype=np.float64)
        for mu, (a, g) in enumerate(basis.comp_ids):
            r = a // 2
            m = a & 1
            val = (1.0 if (r & 1) == 0 else -1.0) * (-1.0 if m == 1 else 1.0)
            r_rev = n_rad_slots - 1 - r
            slot = (((g * n_rad_slots + r_rev) * 2) + 0) * n_m + m
            c2f_dense[slot, mu] = float(basis.b_norms[mu]) * val
        ch_m = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
        ch_is_imag = (ch_m & 1).astype(np.int32)
    else:
        # 1D exact 1-node exponential M2L for Yukawa (lam=0, s=kb).
        n_m = 3
        n_ch = 2 * n_m
        n_rad_slots = 1
        n_f_slots = n_gamma * n_rad_slots * 2 * n_m

        c2f_dense = np.zeros((n_f_slots, basis.n_modes), dtype=np.float64)
        for mu, (g,) in enumerate(basis.comp_ids):
            slot = (((g * n_rad_slots + 0) * 2) + 0) * n_m + 0
            c2f_dense[slot, mu] = float(basis.b_norms[mu])
        ch_m = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
        ch_is_imag = (ch_m & 1).astype(np.int32)

    c2f_val, c2f_col = pack_sparse_block_matrix(c2f_dense, tol=1e-14)
    f2c_val, f2c_col = pack_sparse_block_matrix(c2f_dense.T, tol=1e-14)

    lam_rho = np.ascontiguousarray(basis.rho * rule.lam, dtype=np.float64)
    s_rho = np.ascontiguousarray(basis.rho * rule.s_decay, dtype=np.float64)

    az_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for ax in range(d):
        h_arr = rule.ring_counts_by_axis[ax]
        n_lam = rule.n_lam
        c0 = np.empty((n_lam, n_ch), dtype=np.float64)
        s0 = np.empty((n_lam, n_ch), dtype=np.float64)
        cd = np.empty((n_lam, n_ch), dtype=np.float64)
        sd = np.empty((n_lam, n_ch), dtype=np.float64)
        if d < 3:
            c0.fill(1.0)
            s0.fill(0.0)
            cd.fill(1.0)
            sd.fill(0.0)
        else:
            m_f = ch_m.astype(np.float64)
            for k in range(n_lam):
                dphi = math.pi / float(h_arr[k])
                phi0 = 0.5 * dphi
                c0[k] = np.cos(m_f * phi0)
                s0[k] = np.sin(m_f * phi0)
                cd[k] = np.cos(m_f * dphi)
                sd[k] = np.sin(m_f * dphi)
        for arr in (c0, s0, cd, sd):
            arr.setflags(write=False)
        az_steps.append((c0, s0, cd, sd))

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    if d == 3:
        w_z2y, w_z2x, _, _ = build_taylor_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=3
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_matrix(w_z2y, tol=1e-14)
        sw_z2x_v, sw_z2x_c = pack_sparse_block_matrix(w_z2x, tol=1e-14)
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_matrix(w_z2y.T, tol=1e-14)
        sw_x2z_tv, sw_x2z_tc = pack_sparse_block_matrix(w_z2x.T, tol=1e-14)
    elif d == 2:
        w_y2x, _ = build_taylor_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=2
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_matrix(w_y2x, tol=1e-14)
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_matrix(w_y2x.T, tol=1e-14)
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()
    else:
        sw_z2y_v, sw_z2y_c = dummy_v.copy(), dummy_c.copy()
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_y2z_tv, sw_y2z_tc = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()

    if d == 1:
        global_scale = 0.5 / float(param_key)
        monopole_const = 0.0
    elif d == 2:
        global_scale = 1.0 / (2.0 * math.pi)
        monopole_const = (
            rule.bih_const_c - math.log(float(box_extent_key))
            if kind == "laplace"
            else 0.0
        )
    elif kind in ("laplace", "yukawa", "helmholtz"):
        global_scale = 1.0 / (4.0 * math.pi * box_extent_key)
        monopole_const = 0.0
    else:
        global_scale = -box_extent_key / (8.0 * math.pi)
        monopole_const = rule.bih_const_c

    for arr in (
        c2f_val,
        c2f_col,
        f2c_val,
        f2c_col,
        lam_rho,
        s_rho,
        ch_m,
        ch_is_imag,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return MonomialExpOperators(
        basis=basis,
        rule=rule,
        n_gamma=n_gamma,
        n_ch=n_ch,
        n_m=n_m,
        n_rad_slots=n_rad_slots,
        c2f_val=c2f_val,
        c2f_col=c2f_col,
        f2c_val=f2c_val,
        f2c_col=f2c_col,
        lam_rho=lam_rho,
        s_rho=s_rho,
        rad_weights=rule.rad_weights,
        ch_m=ch_m,
        ch_is_imag=ch_is_imag,
        az_step_by_axis=tuple(az_steps),
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        global_scale=global_scale,
        monopole_b_norm=float(basis.b_norms[0]),
        monopole_const=float(monopole_const),
        dim=d,
        helmholtz_prop_rule=prop_rule,
    )


def build_monomial_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    kappa: float = 0.0,
    dim: int = 3,
) -> MonomialExpOperators:
    """Return cached :class:`MonomialExpOperators` for ``(order, kind, tol,
    box_extent, kappa, dim)``.
    """
    kappa_f = float(kappa)
    kappa_key = (
        kappa_f
        if kind == "helmholtz"
        else (0.0 if abs(kappa_f) < 1e-14 else float(f"{kappa_f:.10g}"))
    )
    return _build_monomial_exp_ops_cached(
        int(order),
        kind,
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        kappa_key,
        int(dim),
    )


# ---------------------------------------------------------------------------
# Universal One-Time Cached +z-Cone SVD/ID Compressor (m2l_mode="svd")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SVDConePairOps:
    """Compressed SVD operators for one axis pair (``±z``, ``±y``, or ``±x``).

    Every List-2 operator :math:`T(\\mathbf{d})` in the cone satisfies
    :math:`T(\\mathbf{d}) \\approx U\\, C_{\\mathbf{d}}\\, V^H` to relative
    error ``< tol``, with exact :math:`(x, y)`-parity-definite bases ``U``, ``V``
    so only the **32** canonical quadrant offsets (``0 <= dx, dy <= 3``,
    ``dz in {2, 3}``) are stored!
    """

    rank: int
    # Basis matrices: (n_modes, rank)
    u_mat: np.ndarray
    v_mat: np.ndarray
    # Compressed core matrices for the 32 quadrant offsets: (32, rank, rank)
    c_quad: np.ndarray
    # Exact parity sign masks for x, y, z reflections on U and V: (rank,) in {+1, -1}
    u_sgn_x: np.ndarray
    u_sgn_y: np.ndarray
    u_sgn_z: np.ndarray
    v_sgn_x: np.ndarray
    v_sgn_y: np.ndarray
    v_sgn_z: np.ndarray
    max_rel_err: float


@dataclass(frozen=True)
class SVDOperators:
    """Complete :math:`2d`-cone SVD-compressed M2L operator bundle for any
    symbolic kernel in 1D, 2D, or 3D."""

    basis: TaylorBasisSpec
    parsed: ParsedTaylorKernel
    tol: float
    is_complex: bool
    # One SVDConePairOps per axis pair (dim entries); identical object for
    # isotropic kernels.
    cone_pair_ops: tuple[SVDConePairOps, ...]
    # Packed sparse Cartesian axis swaps
    swap_z2y_val: np.ndarray
    swap_z2y_col: np.ndarray
    swap_z2x_val: np.ndarray
    swap_z2x_col: np.ndarray
    swap_y2z_t_val: np.ndarray
    swap_y2z_t_col: np.ndarray
    swap_x2z_t_val: np.ndarray
    swap_x2z_t_col: np.ndarray
    # Canonical primary-orthant offsets: (2,1) in 1D, (8,2) in 2D, (32,3) in 3D
    quad_offsets: np.ndarray
    dim: int = 3

    @property
    def rank(self) -> int:
        """Primary-cone compressed rank :math:`r(\\varepsilon)`."""
        return self.cone_pair_ops[0].rank

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of stored SVD tables (unique cone pairs + axis swaps)."""
        seen: set[int] = set()
        total = (
            self.swap_z2y_val.nbytes
            + self.swap_z2y_col.nbytes
            + self.swap_z2x_val.nbytes
            + self.swap_z2x_col.nbytes
            + self.swap_y2z_t_val.nbytes
            + self.swap_y2z_t_col.nbytes
            + self.swap_x2z_t_val.nbytes
            + self.swap_x2z_t_col.nbytes
        )
        for cp in self.cone_pair_ops:
            if id(cp) not in seen:
                seen.add(id(cp))
                total += cp.u_mat.nbytes + cp.v_mat.nbytes + cp.c_quad.nbytes
        return int(total)


def _canonical_quadrant_offsets(dim: int = 3) -> np.ndarray:
    """Return canonical primary-cone nonnegative-transverse offsets.

    - ``dim=1``: 2 offsets ``[[2], [3]]``.
    - ``dim=2``: 8 offsets ``(du, dd)`` with ``0 <= du <= 3, dd in {2, 3}``.
    - ``dim=3``: 32 offsets ``(du, dv, dd)`` with ``0 <= du, dv <= 3, dd in
      {2, 3}``.
    """
    d = int(dim)
    if d == 1:
        return np.ascontiguousarray([[2], [3]], dtype=np.int32)
    if d == 2:
        return np.ascontiguousarray(
            [[du, dd] for dd in (2, 3) for du in range(4)], dtype=np.int32
        )
    return np.ascontiguousarray(
        [[du, dv, dd] for dd in (2, 3) for du in range(4) for dv in range(4)],
        dtype=np.int32,
    )


def _compress_cone_pair_svd(
    t_quad: np.ndarray,
    basis: TaylorBasisSpec,
    tol: float,
) -> SVDConePairOps:
    """Compress ``t_quad (n_quad, n_modes, n_modes)`` via exact
    :math:`B_d`-parity-blocked SVD.

    Every singular vector belongs to a single orthant parity sector
    ``p in 0..(2^dim - 1)``, so axis reflections act as exact diagonal ``±1``
    sign flips.
    """
    _, n_modes, _ = t_quad.shape
    d = basis.dim
    n_par = 1 << d
    is_cplx = np.iscomplexobj(t_quad)
    dt = np.complex128 if is_cplx else np.float64

    pars = basis.parities
    par_groups = [np.flatnonzero(pars == p) for p in range(n_par)]

    s_global = float(np.sqrt(np.sum(np.abs(t_quad) ** 2)))
    if s_global < 1e-300:
        s_global = 1.0

    u_cols: list[np.ndarray] = []
    u_pars: list[int] = []
    v_cols: list[np.ndarray] = []
    v_pars: list[int] = []

    s_u_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    s_v_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    u_smax = 0.0
    v_smax = 0.0

    for p in range(n_par):
        idx_p = par_groups[p]
        if idx_p.size == 0:
            continue
        m_left = t_quad[:, idx_p, :].transpose(1, 0, 2).reshape(idx_p.size, -1)
        r_left = np.asarray(np.linalg.qr(m_left.conj().T, mode="r"))
        u_p, su_p, _ = np.linalg.svd(r_left.conj().T, full_matrices=False)
        s_u_all.append((p, u_p, su_p))
        if su_p.size:
            u_smax = max(u_smax, float(su_p[0]))
        m_right = (
            t_quad[:, :, idx_p].transpose(2, 0, 1).reshape(idx_p.size, -1).conj()
        )
        r_right = np.asarray(np.linalg.qr(m_right.conj().T, mode="r"))
        v_p, sv_p, _ = np.linalg.svd(r_right.conj().T, full_matrices=False)
        s_v_all.append((p, v_p, sv_p))
        if sv_p.size:
            v_smax = max(v_smax, float(sv_p[0]))

    thresh_u = 0.025 * float(tol) * max(u_smax, 1e-300)
    thresh_v = 0.025 * float(tol) * max(v_smax, 1e-300)

    for p, u_p, su_p in s_u_all:
        r_p = int(np.sum(su_p > thresh_u))
        if r_p == 0 and p == 0 and su_p.size > 0:
            r_p = 1
        if r_p > 0:
            blk = np.zeros((n_modes, r_p), dtype=dt)
            blk[par_groups[p], :] = u_p[:, :r_p]
            u_cols.append(blk)
            u_pars.extend([p] * r_p)

    for p, v_p, sv_p in s_v_all:
        r_p = int(np.sum(sv_p > thresh_v))
        if r_p == 0 and p == 0 and sv_p.size > 0:
            r_p = 1
        if r_p > 0:
            blk = np.zeros((n_modes, r_p), dtype=dt)
            blk[par_groups[p], :] = v_p[:, :r_p]
            v_cols.append(blk)
            v_pars.extend([p] * r_p)

    u_mat = np.ascontiguousarray(np.hstack(u_cols), dtype=dt)
    v_mat = np.ascontiguousarray(np.hstack(v_cols), dtype=dt)
    r_u, r_v = int(u_mat.shape[1]), int(v_mat.shape[1])
    rank = max(r_u, r_v)
    if r_u < rank:
        u_mat = np.ascontiguousarray(
            np.hstack([u_mat, np.zeros((n_modes, rank - r_u), dtype=dt)])
        )
        u_pars.extend([0] * (rank - r_u))
    if r_v < rank:
        v_mat = np.ascontiguousarray(
            np.hstack([v_mat, np.zeros((n_modes, rank - r_v), dtype=dt)])
        )
        v_pars.extend([0] * (rank - r_v))

    u_h = u_mat.conj().T
    c_quad = np.ascontiguousarray(
        u_h[None, :, :] @ t_quad @ v_mat[None, :, :], dtype=dt
    )

    t_rec = u_mat[None, :, :] @ c_quad @ v_mat.conj().T[None, :, :]
    max_rel_err = float(
        np.max(
            np.linalg.norm(t_quad - t_rec, axis=(1, 2))
            / np.maximum(np.linalg.norm(t_quad, axis=(1, 2)), 1e-300)
        )
    )

    up = np.asarray(u_pars, dtype=np.int32)
    vp = np.asarray(v_pars, dtype=np.int32)
    ones_r = np.ones(rank, dtype=np.float64)
    if d == 3:
        u_sx = np.where((up & 1) != 0, -1.0, 1.0).astype(np.float64)
        u_sy = np.where((up & 2) != 0, -1.0, 1.0).astype(np.float64)
        u_sz = np.where((up & 4) != 0, -1.0, 1.0).astype(np.float64)
        v_sx = np.where((vp & 1) != 0, -1.0, 1.0).astype(np.float64)
        v_sy = np.where((vp & 2) != 0, -1.0, 1.0).astype(np.float64)
        v_sz = np.where((vp & 4) != 0, -1.0, 1.0).astype(np.float64)
    elif d == 2:
        u_sx = np.where((up & 1) != 0, -1.0, 1.0).astype(np.float64)
        u_sy = ones_r.copy()
        u_sz = np.where((up & 2) != 0, -1.0, 1.0).astype(np.float64)
        v_sx = np.where((vp & 1) != 0, -1.0, 1.0).astype(np.float64)
        v_sy = ones_r.copy()
        v_sz = np.where((vp & 2) != 0, -1.0, 1.0).astype(np.float64)
    else:
        u_sx = ones_r.copy()
        u_sy = ones_r.copy()
        u_sz = np.where((up & 1) != 0, -1.0, 1.0).astype(np.float64)
        v_sx = ones_r.copy()
        v_sy = ones_r.copy()
        v_sz = np.where((vp & 1) != 0, -1.0, 1.0).astype(np.float64)

    for arr in (u_mat, v_mat, c_quad, u_sx, u_sy, u_sz, v_sx, v_sy, v_sz):
        arr.setflags(write=False)

    return SVDConePairOps(
        rank=rank,
        u_mat=u_mat,
        v_mat=v_mat,
        c_quad=c_quad,
        u_sgn_x=u_sx,
        u_sgn_y=u_sy,
        u_sgn_z=u_sz,
        v_sgn_x=v_sx,
        v_sgn_y=v_sy,
        v_sgn_z=v_sz,
        max_rel_err=max_rel_err,
    )


@dataclass(frozen=True)
class _PermutedSymbolicKernel:
    """Hashable wrapper permuting displacement coordinates of a symbolic kernel."""

    base: Any
    perm: tuple[int, ...]

    @property
    def dim(self) -> int:
        """Spatial dimension matching *base*."""
        return int(self.base.dim)

    @property
    def is_complex_valued(self) -> bool:
        """Whether the wrapped kernel is complex-valued."""
        return bool(getattr(self.base, "is_complex_valued", False))

    def get_expression(self, dist_vec: Any) -> Any:
        """Evaluate *base* at permuted displacement vector *dist_vec*."""
        p_vec = np.asarray([dist_vec[i] for i in self.perm], dtype=object)
        return self.base.get_expression(p_vec)

    def get_global_scaling_const(self) -> Any:
        """Forward global scaling constant of *base*."""
        return self.base.get_global_scaling_const()

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        """Forward target postprocessing at permuted displacement vector."""
        p_vec = np.asarray([dist_vec[i] for i in self.perm], dtype=object)
        return self.base.postprocess_at_target(expr, p_vec)


def symbolic_kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel,
) -> tuple[float, ...]:
    """Return global axis-reflection parities ``(+1.0 / -1.0)`` for a 2D/3D
    symbolic kernel, raising :class:`ValueError` if any axis lacks definite
    even or odd reflection symmetry.
    """
    from volumential.fmm.taylor_m2l.basis import eval_kernel_direct

    d = parsed.dim
    if d == 2:
        pts = np.asarray(
            [[1.37, 2.51], [2.19, 1.13], [0.83, 3.07]], dtype=np.float64
        )
    else:
        pts = np.asarray(
            [[1.37, 2.51, 1.89], [2.19, 1.13, 2.73], [0.83, 3.07, 1.41]],
            dtype=np.float64,
        )
    v_pos = np.asarray(eval_kernel_direct(parsed, pts))
    scale = max(float(np.max(np.abs(v_pos))), 1e-300)
    signs: list[float] = []
    for axis in range(d):
        pts_flip = pts.copy()
        pts_flip[:, axis] *= -1.0
        v_neg = np.asarray(eval_kernel_direct(parsed, pts_flip))
        err_even = float(np.max(np.abs(v_neg - v_pos))) / scale
        err_odd = float(np.max(np.abs(v_neg + v_pos))) / scale
        if err_even <= 1e-10:
            signs.append(1.0)
        elif err_odd <= 1e-10:
            signs.append(-1.0)
        else:
            raise ValueError(
                f"Symbolic {d}D kernel lacks definite even/odd reflection "
                f"symmetry along axis {axis} (even_err={err_even:.2e}, "
                f"odd_err={err_odd:.2e}); parity-blocked SVD M2L requires "
                "axis-reflection symmetry in 2D/3D."
            )
    return tuple(signs)


def _rotate_parsed_kernel_for_axis(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> ParsedTaylorKernel:
    """Return the effective kernel in local cone frame of *axis_pair*."""
    if axis_pair == 0 or parsed.is_isotropic:
        return parsed
    if parsed.dim == 2:
        g2l: tuple[int, ...] = (1, 0)
    else:
        # 3D Axis 1 (±y): (u,v,d)=(z,x,y); Axis 2 (±x): (u,v,d)=(y,z,x)
        g2l = (1, 2, 0) if axis_pair == 1 else (2, 0, 1)
    if parsed.tensor_comps:
        new_comps = tuple(g2l[c] for c in parsed.tensor_comps)
        return ParsedTaylorKernel(
            kernel=parsed.kernel,
            kind=parsed.kind,
            pde_order=parsed.pde_order,
            is_complex=parsed.is_complex,
            is_homogeneous=parsed.is_homogeneous,
            homogeneity_power=parsed.homogeneity_power,
            is_isotropic=parsed.is_isotropic,
            param=parsed.param,
            mu=parsed.mu,
            nu=parsed.nu,
            tensor_comps=new_comps,
            kernel_extra_kwargs=parsed.kernel_extra_kwargs,
            dim=parsed.dim,
        )
    if parsed.kind == "symbolic" and parsed.dim in (2, 3):
        return ParsedTaylorKernel(
            kernel=_PermutedSymbolicKernel(parsed.kernel, g2l),
            kind=parsed.kind,
            pde_order=parsed.pde_order,
            is_complex=parsed.is_complex,
            is_homogeneous=parsed.is_homogeneous,
            homogeneity_power=parsed.homogeneity_power,
            is_isotropic=parsed.is_isotropic,
            param=parsed.param,
            mu=parsed.mu,
            nu=parsed.nu,
            tensor_comps=(),
            kernel_extra_kwargs=parsed.kernel_extra_kwargs,
            dim=parsed.dim,
        )
    return parsed


@lru_cache(maxsize=64)
def _build_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
) -> SVDOperators:
    """Build and cache :class:`SVDOperators` for any symbolic 1D/2D/3D kernel."""
    d = parsed.dim
    p = int(order)
    sigma_b = parsed.sigma_at_extent(box_extent_key)
    basis = build_taylor_basis(
        p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d
    )
    q_offs = _canonical_quadrant_offsets(d)

    if d == 1 and not parsed.is_isotropic:
        q_offs = np.ascontiguousarray([[2], [3], [-2], [-3]], dtype=np.int32)
        t_quad = build_taylor_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)
        cone_pairs: tuple[SVDConePairOps, ...] = (cp0,)
    elif parsed.is_isotropic:
        t_quad = build_taylor_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cps: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            t_quad_ax = build_taylor_m2l_matrices(
                pk_ax, basis, q_offs.astype(np.float64), box_extent=box_extent_key
            )
            cps.append(_compress_cone_pair_svd(t_quad_ax, basis, tol_key))
        cone_pairs = tuple(cps)

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    if d == 3:
        w_z2y, w_z2x, _, _ = build_taylor_axis_swaps(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=3
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_matrix(w_z2y, tol=1e-14)
        sw_z2x_v, sw_z2x_c = pack_sparse_block_matrix(w_z2x, tol=1e-14)
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_matrix(w_z2y.T, tol=1e-14)
        sw_x2z_tv, sw_x2z_tc = pack_sparse_block_matrix(w_z2x.T, tol=1e-14)
    elif d == 2:
        w_y2x, _ = build_taylor_axis_swaps(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=2
        )
        sw_z2y_v, sw_z2y_c = pack_sparse_block_matrix(w_y2x, tol=1e-14)
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_matrix(w_y2x.T, tol=1e-14)
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()
    else:
        sw_z2y_v, sw_z2y_c = dummy_v.copy(), dummy_c.copy()
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_y2z_tv, sw_y2z_tc = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()

    for arr in (
        q_offs,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        quad_offsets=q_offs,
        dim=d,
    )


def build_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached :class:`SVDOperators` compressing all 316 List-2 matrices to ``<
    tol``.
    """
    # Homogeneous kernels scale exactly as b^homogeneity_power, so cache at unit
    # extent!
    eff_ext = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    return _build_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext
    )


def compute_m2l_memory_metrics(
    *,
    m2l_mode: str,
    order: int,
    n_modes: int,
    avg_cousins: float = 189.0,
    dtype_bytes: int = 8,
    monomial_ops: MonomialExpOperators | None = None,
    svd_ops: SVDOperators | None = None,
    is_complex: bool = False,
    lifting_extra_bytes: int = 0,
) -> dict[str, Any]:
    """Compute exact M2L table-bytes-per-box and FLOP-to-byte arithmetic intensity
    metrics.
    """
    # Reference sumpy FFT grid (2p+1)^3 complex modes
    fft_modes = (2 * order + 1) ** 3
    sumpy_fft_table_bytes = int(189 * fft_modes * 2 * dtype_bytes)
    scale_dt = float(dtype_bytes) / 8.0

    if m2l_mode == "monomial_exp" and monomial_ops is not None:
        d_op = monomial_ops.dim
        mc_axes = monomial_ops.rule.mode_counts_by_axis
        avg_se = monomial_ops.rule.avg_mode_count
        fft_modes_d = (2 * order + 1) ** d_op
        n_cousins_d = {1: 3, 2: 27, 3: 189}.get(d_op, 189)
        sumpy_fft_table_bytes = int(n_cousins_d * fft_modes_d * 2 * dtype_bytes)
        # Separable 1D factor shift tables (evanescent + optional Helmholtz prop)
        sep_shift_bytes = int(sum(mc_axes) * 18 * dtype_bytes)
        prop_rule = monomial_ops.helmholtz_prop_rule
        prop_mc_axes: tuple[int, ...] = ()
        if prop_rule is not None:
            prop_mc_axes = prop_rule.mode_counts_by_axis
            sep_shift_bytes += int(sum(prop_mc_axes) * 20 * dtype_bytes)
        cone_offs_d, _, _ = canonical_list2_cone_tables(d_op)
        dense_shift_bytes = int(
            sum(
                int(cone_offs_d[2 * ax].shape[0])
                * (mc_axes[ax] + (prop_mc_axes[ax] if prop_mc_axes else 0))
                for ax in range(d_op)
            )
            * 2
            * dtype_bytes
        )
        total_table_bytes = (
            round(
                (monomial_ops.table_bytes_f64 + int(lifting_extra_bytes))
                * scale_dt
            )
            + sep_shift_bytes
        )
        total_modes_sum = sum(mc_axes) + sum(prop_mc_axes)
        exp_bytes_per_box = int(2 * total_modes_sum * 2 * dtype_bytes)
        avg_se_total = avg_se + (
            float(sum(prop_mc_axes)) / float(max(len(prop_mc_axes), 1))
            if prop_mc_axes
            else 0.0
        )
        e2e_stream_bytes_per_box = float(
            avg_cousins * avg_se_total * 2 * dtype_bytes + sep_shift_bytes
        )
        e2e_flops_per_box = float(avg_cousins * avg_se_total * 12.0)
        res_dict: dict[str, Any] = {
            "m2l_mode": "monomial_exp",
            "dim": int(d_op),
            "order": int(order),
            "n_modes": int(n_modes),
            "mode_counts_by_axis": mc_axes,
            "avg_mode_count": round(avg_se_total, 2),
            "table_bytes_total": total_table_bytes,
            "separable_shift_table_bytes": sep_shift_bytes,
            "dense_shift_table_bytes_baseline": dense_shift_bytes,
            "shift_table_compression_ratio": round(
                float(dense_shift_bytes) / max(float(sep_shift_bytes), 1.0), 2
            ),
            "sumpy_fft_table_bytes_baseline": sumpy_fft_table_bytes,
            "table_compression_vs_sumpy_fft": round(
                float(sumpy_fft_table_bytes) / max(float(total_table_bytes), 1.0), 2
            ),
            "exp_bytes_per_box": exp_bytes_per_box,
            "e2e_flops_per_box": round(e2e_flops_per_box, 1),
            "e2e_stream_bytes_per_box": round(e2e_stream_bytes_per_box, 1),
            "e2e_flop_per_byte": round(
                e2e_flops_per_box / max(e2e_stream_bytes_per_box, 1.0), 3
            ),
        }
        if prop_mc_axes:
            res_dict["prop_mode_counts_by_axis"] = prop_mc_axes
        return res_dict

    if m2l_mode == "svd" and svd_ops is not None:
        d_op = svd_ops.dim
        r = svd_ops.rank
        cplx_fac = 2 if is_complex else 1
        fft_modes_d = (2 * order + 1) ** d_op
        n_cousins_d = {1: 3, 2: 27, 3: 189}.get(d_op, 189)
        sumpy_fft_table_bytes = int(n_cousins_d * fft_modes_d * 2 * dtype_bytes)
        total_table_bytes = round(svd_ops.table_bytes_f64 * scale_dt)
        m2l_flops = float(avg_cousins * 2 * r * r * (4 if is_complex else 1))
        n_quad_d = int(svd_ops.quad_offsets.shape[0])
        stream_bytes = float(
            avg_cousins * r * cplx_fac * dtype_bytes
            + n_quad_d * r * r * cplx_fac * dtype_bytes / 64.0
        )
        return {
            "m2l_mode": "svd",
            "dim": int(d_op),
            "order": int(order),
            "n_modes": int(n_modes),
            "svd_rank": int(r),
            "mode_compression_ratio": round(float(n_modes) / max(float(r), 1.0), 2),
            "table_bytes_total": total_table_bytes,
            "sumpy_fft_table_bytes_baseline": sumpy_fft_table_bytes,
            "table_compression_vs_sumpy_fft": round(
                float(sumpy_fft_table_bytes) / max(float(total_table_bytes), 1.0), 2
            ),
            "m2l_flops_per_box": round(m2l_flops, 1),
            "m2l_stream_bytes_per_box": round(stream_bytes, 1),
            "m2l_flop_per_byte": round(m2l_flops / max(stream_bytes, 1.0), 3),
        }

    return {"m2l_mode": m2l_mode, "order": int(order), "n_modes": int(n_modes)}


__all__ = [
    "CONE_AXIS",
    "CONE_NAMES",
    "CONE_SIGN",
    "MonomialExpOperators",
    "SVDConePairOps",
    "SVDOperators",
    "TaylorQuadratureRule",
    "build_monomial_exp_operators",
    "build_svd_operators",
    "build_taylor_quadrature",
    "canonical_list2_cone_tables",
    "classify_list2_offset",
    "compute_m2l_memory_metrics",
    "cone_names_for_dim",
    "offset_to_local_frame",
    "select_taylor_m2l_order",
]
