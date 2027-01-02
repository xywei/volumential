# SPDX-License-Identifier: MIT
"""Generalized Gaussian quadrature (GGQ) tables for 3D evanescent plane waves."""

from __future__ import annotations

import base64
import struct
import zlib

import numpy as np


_GGQ_B85 = (
    "c-jqCX*d-K6n*wxMfUAkvhNYH+}kS65Xq7?B~meuiJ6krq$0~?NlFV!Je5@TMzS>0V~UWaJmT"
    "%1_sCW%<JbLnzI(oN&pk(wAV&CfKi7N>tq~jzBt>3XkHOP~t<)^m42UlBW~tLZAmyZDe#tWt4"
    "6bTAQ8Fcs16MyKh?&YEhxFm=0_7bTW_=4zY8ZoZZo~(76FRgfsqA>y%z{S2sF;WYQ;<}jp0Hb"
    "i2O{#^a=Cmy2oWR+S5iFF=igUD$t1gD=;aU$`qTuhH{-&zlX{i}cL@lNx2tX91aawj=1_~Y1k"
    "z#;RjbRb#pRl@|0>_f;{fgSbZ?y!#+p9QeMnZr`kV<dr)_WGfpn3NlH&-B&_8b8UHcjACk{!5"
    "#nWL^Qz&K2E*8WR@7!@Z#Q_Vi2L&~5Tv+21`$|!O2ZvSNw%#b<L*J1*iDf5dK$sv)$lAX#;G%"
    "97XcPBRyzbOOU$IABeQrO*tjE9kG$!0!?y(yzo(CpeZd%$*z+y$K#cDTE98!xRYmG=FGt@0|C"
    "ubch^CK^KUsXWH-p3c^B2>`Gp+&AMKm)6WDXs;LMBEW9a)mvvgX7^zukvbJpfmAORqNRzP+%U"
    "?Q!)Gil$gBwjN@ZaWUAfopg#%DKZ{)dlVZR=ZuyZkZx(F#pnpg-;K12q4|2xJr@(sLQ=B!+1%"
    "r2u{#S`SNH$g03ANzEpq97tF4Gwp{=A$yN?ZUDf*ip~{iew75i<M^pS;A&+MsUg(x=7iz0eSy"
    ">p>w+LXAdlb0d=nr%oFsCJfF&j0GorG42O!lk^PYtP#e$@wW-u0+MJMyR-7W&037o6R-LGhCJ"
    "Q~(cKqmtc0hX$g|y4Ra_h=ZaQ11iKqGNZh!aF#`N(}ug~GS$Qm>HW9@|v$d>vL6xwcp=_e{uB"
    "72%4Z&@HB$gULr9<-9_=k|cd^*R3uoguK!w7bwc-2)%?N8eRk8HTQ-Jl~&P6Cf91b!YN19kh4"
    "rY_w=+g181_FFB44nOn1pR7W}R&@0WmTa^p$i&PHZZW@GpquSKB@!+UUguk0UAKnMr>CqecFx"
    "t(3T>E4O7F*3n%lj8Wl%PZqp8BX@Tyqs%ylx)bPJ98WtjrvV#$GTMca_n!8V4=Hi?{lb9H8Ip"
    "k-4_~1$ttYE55rf!=*rHOZis<D2T&`y$3}x^mW8xcDxim(|(XQldu-O"
    "T`jeq2Fc^*>U?{j!-}"
    "ZM657a4S3!xo6^EEEbv!}MF;ZVg#LEj84ym<iqlPl~`tt-`B(G>Lcx>2!j9=1(oV)bVHcwNkm"
    "}H2IpwX=lrHrvqWYBgo#RO^8Lrk~$hcImW?1*q-3$*kT1N3Nb;MJLc{Q3DF;A+t+g46*J%D%T"
    "Gg(DEvx2NkLRVwT(onon-83$FHuHu(RCt!pZSrVv21I8`}=4R93`J1n1yIL3!eCcHFpRG)|aM"
    "sGKwwMK1L$5_=A7BH^zQ$v8mJJ1e1?~)U;eapmuCk2|2b}7I7{jG(FnxZ*Mah*7v1Nk3-4<*Z"
    "E!$6Sc+G^Nj9^`#)CCYDs1o*<`dQ~qWP^UOddO0ABSb6NmK_)A0qH<3f5Q+eO#9Ci__Z)$X8v"
    "+UyW}inB)<GX>0W{s-w>fOAmB"
    "A;pTLA9Vf>s)$vUPefjydLNlmh{c(B{tcerjH8fLE4-MqCPE"
    "w5<Lv#XU*V`GDv?2;<BrHOh+hiRfa`hC?~AmXxLIwky#4%Q_XXpTP6!<O@JE+}8u$9w6cLe5t"
    "VQ6xuv)-}@@CCUq3Ny(<z?<BXhS;id8yz3uYg;?NnB{#qRt|e;jkt+QnS`PeYRC7(Omp~S^X-"
    "!t{gc$zYZcnXu5bZdmX1}iw?De@WBeR3h*MGKOSnLzjNq!dyvKs@r%JVX>D#yXTla^|%J^>le"
    "0*uNZO@iOXhO-9)=|E}jr|ny2z~ayI#pSUq*jyX5f2E!c!Tty8iUv49_QF%Ly;I<RH1c!96E2"
    "+6HK-^$ISsqgi+_<d;(@HlsMF#T9wgaJ_pj~ZflIq*^0^`|v{#OYJ#n4@l~Ti>tRM~?kXAQof"
    "4KzW1R}vPDeIh_Z8pe0;>q&5YoY3*^|lG&F4*o8<rU8!f&-@tWw+K$0zJ^w>b31OELs>+Z#|u"
    "ZjDouOlN!rF&7GZgFc!cz8N2L%H;CZP3NhQhL<w9|%9`UF$l|-cTehciR<#nXEEM0g9?9B|nQ"
    "y)+qSA1P;>t%Aj3e@5Oor4^F3Lt?mZOEkVU*V&Q?+q1VEmi4t}eQC7+Y7g>Y=UtrNN1CeGHu{"
    "tsW6G#O=L@o8>EvP%4=e^WMz_zYv;fij$_8pD>j#o?wpMYk%F{ykda~s^nOQW=r&Ha>$BJu)-"
    "Uom(~dwTjQL0#4lQ;jTl<S8<^F(55l^?`gQOcz<rspM0IF~Ftg2$oFf!)v@D4VaP5JBL}$KY^"
    "{Tcnf{r~B8-&+rnOwGe1T^RA0tMlta8v3xe&GGp+)XLivqS7Nu$xNuZ}FV~RShXRWKIID)AJw"
    "FeHt{Xny@R1=<xQDc+>YJ21IC{5B5hUsD859y@$bsDy^x-$G@>aTwkqqsE-A;6~1OS<=L>eHm"
    "Xg>oDG*tWqy@6V}pI0eSNzE8>)`Hr1uQ5ptNOfYsFy}oEff6$sT5cjH$4~lrIxz(b{D$oB@M>"
    "h?CND=<xE<KVeI&H{wi787T}Wpaeme@MTW4%S-+Wl=yzT8?RFX9Td^i?>U_yL_2(yC^QJ_LB~"
    "`5tyZ}>?CnSuoPw_w$KLPQ^abMQW`ugJzJmMYe6Ry|1@<0eAM30V!mS>?sh8TsF!k><dH%-Is"
    "JDi+Voh3$kY{A$%a_A#1{quCa};n|J(aS>M;ST2<75{bH7tCXWkxa8#58X=$H7}f6n?GL+Gnn"
    "V%yXU6PdjwcsPA8e7ZDq9)%Eg@k_K4yqM$0Y$`CpB`UgY&jIqL`fgJb41SRw}1n5O(*xd4Jc^"
    "NEl==SIq(s4_i?n(T}wz0yu|LKR3m#i>o{P#Latu;>UC>%(R*@&^{Vs5Ev*&qaEn0Iv8V5-X9x"
    "Kp?8K}f3n$v93OO#8f5eB0Ct`5B6IgSbwpnNZ*Gr_ei)uncy~a(NH7VgrGRhX+9Kju(c<4FS<"
    "a|EhcVN7&Yq66N7Qg&F!++V+Jpc>UEfL)7^*xPM6&SVNkC6D5zkOS2|nh1%zud5s37k&bZZG&"
    "+pL$_N}f$bjsEFLSCoOeks<x$voD^<OUMh3s7I41O046Gz)vkmmH4;7?^XIItLwAHCS{aFTR!"
    "GMWt&Gse&DS7%yM(R8~f8=#++C8NRy8T}-;wssc0g`b-1S8-1C+qaTeakun(Mq27JA!y-wY~}"
    "$5IFF3W;OZWhBw?d9`82RkJ84pv@e}?BOj!3?"
)


def _decode_ggq_table() -> dict[int, tuple[tuple[float, ...], tuple[float, ...]]]:
    """Decode bit-exact FP64 evanescent GGQ nodes and weights."""
    raw = zlib.decompress(base64.b85decode(_GGQ_B85))
    pos, out = 0, {}
    while pos < len(raw):
        d, n = struct.unpack_from("<HH", raw, pos)
        pos += 4
        lam = struct.unpack_from(f"<{n}d", raw, pos)
        pos += 8 * n
        w = struct.unpack_from(f"<{n}d", raw, pos)
        pos += 8 * n
        out[d] = (lam, w)
    return out


_EVANESCENT_GGQ_TABLE: dict[
    int, tuple[tuple[float, ...], tuple[float, ...]]
] = _decode_ggq_table()


def _get_evanescent_ggq(digits: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lam, w)`` GGQ nodes and weights for ``digits`` accuracy."""
    d = max(2, min(int(digits), 14))
    if d in _EVANESCENT_GGQ_TABLE:
        lam, w = _EVANESCENT_GGQ_TABLE[d]
    else:
        avail = sorted(_EVANESCENT_GGQ_TABLE)
        d_sel = next((a for a in avail if a >= d), avail[-1])
        lam, w = _EVANESCENT_GGQ_TABLE[d_sel]
    return np.asarray(lam, dtype=np.float64), np.asarray(w, dtype=np.float64)
