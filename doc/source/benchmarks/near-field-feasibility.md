# Two near-field compression experiments

## Fitting the potential around the source box

For a constant density on the source box $[-1,1]^d$, evaluate the free-space
Laplace potential on $[-5,5]^d$ by signed corner sums of the rectangular
logarithmic (2D) and Newton (3D) potential primitives. Compare one tensor
Chebyshev interpolant with a grid of subboxes split along each source face.
Fit the piecewise interpolant at $n$ first-kind nodes per axis per subbox
and the global one at $3n$ nodes per axis. Both store $(3n)^d$ coefficients.

The validation set contains 2,048 uniform points and 128 extra points per
axis with that coordinate set to $\pm1\pm10^{-8}$ and the others uniform on
$[-1.5,1.5]$. The NumPy generator seed is 1729. Errors below are maximum
absolute errors divided by the peak reference magnitude in the validation set.

| Dimension | Nodes per subbox axis | Coefficients | Global | Piecewise | Piecewise, near faces |
|---|---:|---:|---:|---:|---:|
| 2 | 3 | 81 | .0413 | .0253 | .0253 |
| 2 | 5 | 225 | .0221 | .00190 | .00154 |
| 2 | 8 | 576 | .00958 | .000222 | .000193 |
| 3 | 3 | 729 | .0635 | .0566 | .0566 |
| 3 | 5 | 3375 | .0398 | .00466 | .00466 |
| 3 | 8 | 13824 | .0166 | .000537 | .000537 |

![Maximum normalized errors decrease as the number of coefficients increases. All six piecewise cases exceed the accuracy target.](shell-fit-errors.png)

Splitting at the interfaces improved the best maximum error by factors of
43 and 31 respectively. Even the constant-density case missed $10^{-6}$
in both dimensions. These figures describe one density. Additional source
modes would require additional fits. To test hierarchical refinement, start with eight nodes per axis on the same
face-split grid. Bisect every axis when the maximum error at the tensor grid
of seven Chebyshev extrema per axis exceeds $10^{-6}$ of the reference peak.
Score on the original independent validation set. The analytic corner sum
also agreed with direct adaptive volume integration within $3 \times 10^{-16}$
at an exterior target in each dimension.

| Dimension | Extra refinement levels | Leaves | Coefficients | Maximum error | Mean error |
|---|---:|---:|---:|---:|---:|
| 2 | 1 | 36 | 2304 | 4.92e-5 | 1.39e-6 |
| 2 | 2 | 84 | 5376 | 1.23e-5 | 1.48e-7 |
| 3 | 1 | 216 | 110592 | 1.33e-4 | 3.19e-6 |
| 3 | 2 | 664 | 339968 | 2.46e-5 | 4.11e-7 |

In all four fits the maximum occurred in the near-interface subset. At the
largest budgets the single constant mode still misses the target and costs
more coefficients than the order-four 2D and order-three 3D ORBIT payloads
for all modes listed below. Stop this tensor refinement path for the tested
budgets. A basis adapted to the edge singularity would need an independent
feasibility result before considering derivative or oscillatory potentials.

## Factoring individual interaction blocks

For every symmetry-distinct level-zero Laplace case, expand its ORBIT
representatives and form the source-mode by target-node matrix. Compute the
smallest rank whose discarded singular values have Euclidean norm at most
the tolerance times the Frobenius norm of the original block. As a second
check, use full-pivot adaptive cross approximation (ACA), stopping at the
same relative residual. Count $2q^d r$ scalar values for rank $r$, including
singular values absorbed in a factor. Allow a dense fallback per block.
Counts omit maps, indices and padding and therefore favor factorization.
The {download}`per-case rank measurements <near-field-ranks.csv>` contain all
196 combinations, including the achieved SVD residual at each tolerance.

| Kernel | Dimension, order | Blocks | Median SVD / ACA rank at $10^{-6}$ | Dense or factored values at $10^{-4}$ | At $10^{-6}$ | Existing ORBIT values |
|---|---|---:|---:|---:|---:|---:|
| Laplace | 2D, 4 | 7 | 11 / 11 | 1664 | 1792 | 1084 |
| Laplace | 3D, 3 | 10 | 22.5 / 24 | 7182 | 7290 | 2510 |
| Laplace target $x$ derivative | 3D, 3 | 16 | 24 / 25 | 11664 | 11664 | 6816 |

At tolerances $10^{-6}$, $10^{-8}$ and $10^{-10}$, each block chose dense
storage for every Laplace family tested. For a Helmholtz check, build four
complex blocks per configuration using Duffy radial quadrature (regular order
16, radial order 45), taking the first interaction vector of each
infinity-norm class 0, 3, 4 and 6 in the table case enumeration. For
$kh=1,12$, both the 2D order-three and 3D order-two samples chose dense
storage at every tolerance from $10^{-4}$ through $10^{-10}$. These ranks
describe the discretized matrices at those quadrature orders.

At these orders an independent low-rank block representation costs more
than the existing ORBIT scalar payload, even before indexing. The experiment
provides no memory-based reason to build a List-1 backend for these cases.
For a square block with side $N=q^d$, applying factors requires approximately $4Nr$ real floating-point operations per column, compared with $2N^2$ for a real dense matrix-vector product. The same rank threshold $r<N/2$ controls both scalar storage and this arithmetic comparison. A fused implementation would also need to account for intermediate traffic and launch overhead. Higher orders and shared bases across blocks remain separate questions.
