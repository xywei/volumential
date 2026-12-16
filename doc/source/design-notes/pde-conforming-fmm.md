# PDE-conforming boxcode and muted-mode compression

*Implemented in `volumential.fmm.pde_conforming`
({mod}`~volumential.fmm.pde_conforming.config`,
{mod}`~volumential.fmm.pde_conforming.basis`,
{mod}`~volumential.fmm.pde_conforming.kernels`, and
{mod}`~volumential.fmm.pde_conforming.engine`). Enabled by default
(`pde_conforming="auto"`) for `quad_order >= 3` on both
{class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` and
{class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`.*

## Why PDE-conforming compression works

Standard table-based List 1 evaluation maps $q^d$ nodal source values in each
source box to $q^d$ nodal target values in each target box, costing $O(q^{2d})$
operations per interacting box pair ($O(q^6)$ in 3D). For linear constant-coefficient
PDEs, almost all of those degrees of freedom are redundant for off-self and
far-field interactions.

### 1. Local particular solution + homogeneous conforming target space

On any leaf box $B$ of width $b$, Volumential expands the source density $f|_B$
into tensor-product Chebyshev modes $T_{\mathbf{m}}(2\hat{\mathbf{x}})$ via $d$
separable 1D contractions ($O(d\,q^{d+1})$) and computes an exact
$O_h$-symmetric local polynomial particular solution $u_p$ on $B$ solving
$\mathcal{L} u_p = f$:

- **Second-order scalar PDEs** (Laplace, Helmholtz, Yukawa):
  $(-\Delta_{\text{unit}} + \hat{\sigma}) \hat{u}_p = f$, solved via
  parity-blocked minimum-norm pseudoinverses $S_{\text{lap}}$ on homogeneous
  monomial layers (and convergent Neumann series
  $\sum_{j \ge 0} (-\hat{\sigma} S_{\text{lap}})^j S_{\text{lap}}$ when
  $\hat{\sigma} = b^2 \sigma \ne 0$, guarded by $|\sigma| b_{\max}^2 \le 25$).
- **Fourth-order and tensor PDEs**: Biharmonic ($\hat{u}_p = S_{\text{lap}}^2 f$),
  Stokeslet, Stresslet, Elasticity (Navier–Cauchy), and Brinkmanlet, built from
  exact axis-derivative combinations of $S_{\text{lap}}$, $S_{\text{lap}}^2$,
  and $S_{\text{neu}}(\hat{\sigma})$, plus analytical target/source axis
  derivatives.

Once $u_p$ is subtracted on the self-box, the remaining potential $u - u_p$ on
$B$ — combining the self-box harmonic residual, **all** off-self List 1
neighbors, and the far-field local expansion (L2P) — satisfies the homogeneous
PDE $\mathcal{L}(u - u_p) = 0$ on $B$. It therefore lies inside Sumpy's
`LinearPDEConformingVolumeTaylorLocalExpansion` target space $\mathcal{H}_p$ of
dimension $n_{\text{tgt}} = O(p^{d-1})$ rather than $q^d$ (for example,
$(p+1)^2$ harmonic modes in 3D instead of $q^3$ nodes).

The column-equilibrated weighted least-squares projector $P_{\mathcal{H}}$
(built once per unit box or active level in
{mod}`volumential.fmm.pde_conforming.basis`) compresses every active List 1
interaction case matrix onto $\mathcal{H}_p$:

$$
T^{\text{comp}}_{c} = P_{\mathcal{H}} \bigl(M_c V_{\text{src}} - \delta_{c,\text{self}}\, S_{\text{act}}\bigr),
$$

so both off-self and self-residual List 1 interactions accumulate directly into
a compact modal vector $u_{\mathcal{H}} \in \mathbb{K}^{n_{\text{tgt}}}$ per
target box.

### 2. Muted bubble stripping ($O(q^6) \to O(q^4)$ in 3D)

On the source side, interior bubble functions vanishing to sufficient order on
$\partial B$ generate **identically zero** potential outside $B$. With the box
boundary factor $\Phi(\hat{\mathbf{x}}) = \prod_{a=1}^d (1 - 4\hat{x}_a^2)$:

- **Second-order PDEs** ($q \ge 5$, i.e. $\max_a m_a \ge 4$): source modes
  $f_{\text{mut}} = (-\Delta + \hat{\sigma})(\Phi^2 w)$ produce exterior
  potential $0$ outside $B$ and exact local potential $\Phi^2 w$ inside $B$.
- **Fourth-order PDEs** ($q \ge 9$, i.e. $\max_a m_a \ge 8$): source modes
  $f_{\text{mut}} = (-\Delta)(-\Delta + \hat{\sigma})(\Phi^4 w)$ vanish
  identically outside $B$.

`_strip_muted_bubbles_basis` in {mod}`volumential.fmm.pde_conforming.basis`
constructs a parity-preserving oblique active/muted decomposition

$$
R_{\text{act}} P_{\text{act}} + M_{\text{mut}} P_{\text{mut}} = I
$$

by selecting high-degree pivots independently within each of the $2^d$ parity
sectors. All off-self List 1 interactions and far-field P2M operate solely on
the stripped active modes `src_act` $= P_{\text{act}}\,\text{src\_raw}$ of
dimension $n_{\text{src}} = q^d - (q - 4)^d = O(q^{d-1})$ (for second-order
PDEs at $q \ge 5$ with `source_truncation="max"`). Paired with the
$O(q^{d-1})$ target space $\mathcal{H}_p$, compressed 3D List 1 drops from
$O(q^6)$ to $O(q^4)$ work per pair. Meanwhile, the self-box particular operator
$S_{\text{raw}} = S_{\text{act}} P_{\text{act}} + U_{\text{mut}} P_{\text{mut}}$
acts on the full unstripped source modes `src_raw` so muted bubbles are
evaluated analytically inside their own box with no approximation error.

*(For parameterized inhomogeneous PDEs with $\sigma \ne 0$, muted-bubble
stripping is enabled automatically on uniform single-level leaf distributions
and skipped on multi-level adaptive trees where $\hat{\sigma} = b_\ell^2 \sigma$
varies across levels.)*

### 3. $2^d$-way parity blocking and positive-octant butterfly

Every Chebyshev mode, monomial layer, and Cartesian Taylor mode in
$\mathcal{H}_p$ has a definite axis-reflection parity bitmask
$p \in \{0, \dots, 2^d - 1\}$. Evaluating nodal outputs only on the positive
octant ($n_{\text{oct}} = \lceil q/2 \rceil^d$ nodes) and separating columns by
parity turns dense $(q^d, n_{\text{in}})$ maps (P2M, $S_{\text{up}}$,
$V_{\mathcal{H}}$, and L2P tails) into structurally sparse CSR matrices with
$2^d$ disjoint blocks — $4\times$ fewer nonzeros in 2D and $8\times$ fewer in
3D. For FMMLib's complex spherical/cylindrical expansions, an exact $2^d$
Walsh–Hadamard reflection fold achieves the same octant factorization without
requiring Cartesian column parity.

Once the positive-octant parity values $y_{\text{oct}}[b, p, \text{oi}]$ are
computed, a single butterfly sum over the $2^d$ parities reconstructs all $q^d$
Gauss–Legendre nodal values and scatters them into global tree order.

## Executable Loopty 0.8 kernels

All ten leaf-stage kernels live in {mod}`volumential.fmm.pde_conforming.kernels`
and discharge cleanly on both CPU and GPU OpenCL schedules. Four core kernels
carry the bulk of the work:

### Parity-blocked CSR matvec (`pde_parity_matvec`)

Applies a $2^d$-way parity-blocked operator ($P_{\text{act}}$, P2M,
$S_{\text{up}}$, $V_{\mathcal{H}}$, or an L2P tail) across indexed boxes using
count-free `Ragged["nnz"]` CSR rows and `Distinct[Fin[n_out_boxes]]` race-free
writes (variants `pde_parity_matvec_box_scale` and `pde_parity_matvec_out_scale`
fuse per-box or per-output-row scaling):

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels.py
:language: python
:pyobject: pde_parity_matvec
:caption: volumential/fmm/pde_conforming/kernels.py — pde_parity_matvec
```

### Positive-octant butterfly scatter (`pde_octant_butterfly_scatter`)

Reconstructs every Gauss–Legendre node $t \in \{0, \dots, q^d-1\}$ from its
mirrored positive-octant index `node_oct_idx[t]` and parity sign table
`node_par_signs[t, p]`, scattering directly into tree-order `pot` without
atomics:

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels.py
:language: python
:pyobject: pde_octant_butterfly_scatter
:caption: volumential/fmm/pde_conforming/kernels.py — pde_octant_butterfly_scatter
```

### Compressed List 1 CSR and fused L2P (`pde_compressed_list1_csr`, `pde_direct_add_l2p`)

`pde_compressed_list1_csr` accumulates every compressed List 1 source pair
directly into the conforming modal accumulator `u_H` (with
`pde_box_disp_mass` + `pde_compressed_list1_add_disp` adding the rank-1
2D Laplace $\ln(h)$ displacement into the constant mode `u_H[:, 0]` when
present):

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels.py
:language: python
:pyobject: pde_compressed_list1_csr
:caption: volumential/fmm/pde_conforming/kernels.py — pde_compressed_list1_csr
```

For undifferentiated Sumpy targets, the far-field local expansion shares the
same `LinearPDEConformingVolumeTaylor` basis as $\mathcal{H}_p$. Instead of
running a separate L2P evaluation at all $q^d$ nodes, `pde_direct_add_l2p`
adds the `rscale`-scaled prefix of `local_exps` straight into `u_H` using
zero-copy strided views, so a single octant-folded decode + butterfly scatter
evaluates both List 1 and L2P together:

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels.py
:language: python
:pyobject: pde_direct_add_l2p
:caption: volumential/fmm/pde_conforming/kernels.py — pde_direct_add_l2p
```

When `truncate_l2p=False` (the default) and the FMM expansion order exceeds
`harm_deg`, `pde_gather_scale_slice` gathers the remaining local-expansion
coefficients and accumulates them into the same positive-octant buffer via
`pde_parity_matvec(..., accumulate=True)` before the butterfly scatter,
preserving machine-exact L2P parity.

## Configuration and opt-in knobs

Both {class}`~volumential.source.VolumePotentialSource` (whose default
`pde_conforming=None` resolves to `"auto"`) and the low-level wranglers
({class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`,
{class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`) accept
`pde_conforming="auto" | True | False | PDEConformingConfig | dict`.

| {class}`~volumential.fmm.pde_conforming.config.PDEConformingConfig` field | Default | Effect |
| --- | --- | --- |
| `enabled` | `True` | Master toggle when constructing a config object. |
| `source_truncation` | `"max"` | Chebyshev source modal set inside $q^d$: `"max"` (full tensor product, source-exact), `"euclidean"` ($\ell_2$-ball, opt-in for extra List 1 speedup and smaller tables on smooth isotropic fields), or `"total"`. |
| `strip_muted` | `True` | Eliminate interior double-vanishing (2nd-order) or quadruple-vanishing (4th-order) muted bubbles via parity-preserving oblique pivots. |
| `harm_deg` | `None` | Degree $p$ of $\mathcal{H}_p$. Defaults to `2*q - 1` (`q >= 6`) or `2*q - 3` (`q in (4, 5)`) in 2D, `q + 1` (`q >= 4`) in 3D, `3` for `q == 3`, `1` for `q == 2` for 2nd-order PDEs (and `2*q - 5` in 2D / `min(2*q - 5, q + 2)` in 3D for `q >= 5`, `max(q - 1, 1)` otherwise for 4th-order PDEs). |
| `truncate_l2p` | `False` | `False` evaluates local-expansion modes above $\mathcal{H}_p$ via octant-folded parity matvec for machine-exact L2P; `True` fuses only the $\mathcal{H}_p$ prefix. |
| `reuse_encoded_src` | `True` | Reuses Chebyshev modes computed during `form_multipoles` in `eval_direct` within a single FMM pass. |
| `transform` | `"auto"` | Loopty OpenCL schedule target: `"auto"`, `"cpu"`, or `"gpu"`. |

```python
import volumential
from volumential.fmm.pde_conforming.config import PDEConformingConfig

# Default ("auto"): enabled automatically whenever quad_order >= 3 on supported PDEs
vol_src = volumential.VolumePotentialSource.from_box(
    actx, q_order=6, nlevels=4, bbox=((-0.5, 0.5), (-0.5, 0.5))
)

# Opt-in l2-ball modal truncation on smooth isotropic densities
vol_src_l2 = vol_src.copy(
    pde_conforming=PDEConformingConfig(
        source_truncation="euclidean",
        strip_muted=True,
        truncate_l2p=False,
    )
)

# Disable PDE-conforming acceleration explicitly
vol_src_plain = vol_src.copy(pde_conforming=False)
```

Unsupported kernels (such as `DirectionalSourceDerivative` or non-PDE kernels),
partially populated boxes, and coarse high-frequency boxes exceeding
$|\sigma| b_{\max}^2 > 25$ automatically fall back to the standard
canonical-orbit List 1 path ({doc}`orbit-canonicalization`).
