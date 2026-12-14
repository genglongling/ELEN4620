# ELEN4620: Constrained Least-Squares Problem on Linear and Non-Linear Dataset

### The trajectory optimization problem

Let the clean positions be $S_0^{\star},\ldots,S_H^{\star}$ with $S_t^{\star}\in\mathbb{R}^{d_s}$.
The start $S_0^{\star}$ is fixed.
The unknown stacks the later positions,

$$
z = \begin{bmatrix} S_1 \\ \vdots \\ S_H \end{bmatrix} \in \mathbb{R}^{n}, \qquad n = H d_s . \tag{1}
$$

In the main experiment $H=20$, $d_s=2$, and $n=40$.
We assume each of the unconstrained positions is observed with independent Gaussian noise with standard deviation $\sigma = 0.035$.

$$
S_t^{\mathrm{obs}} = S_t^{\star} + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0,\sigma^2 I), \quad t=1,\ldots,H . \tag{2}
$$

Write $s^{\mathrm{obs}}\in\mathbb{R}^{n}$ for the stack of these vectors.
The Gaussian model only explains how the observations are generated.
Every solver below treats $s^{\mathrm{obs}}$ as a fixed vector.

The cost encourages the state vector $z$ to be close to the measurements and to change smoothly.
Let $D$ be the $n \times n$ block difference matrix with $(Dz)_1 = S_1$ and $(Dz)_t = S_t - S_{t-1}$ for $t \ge 2$, with $b_{\mathrm{diff}} = (S_0^{\star}, 0, ..., 0)$.
$Dz - b_{\mathrm{diff}}$ is then the series of steps beginning with the initial step.
With weight $\gamma>0$,

$$
J(z) = \|z - s^{\mathrm{obs}}\|_2^2 + \gamma \|Dz - b_{\mathrm{diff}}\|_2^2 = \|Az - b\|_2^2, \tag{3}
$$

where

$$
A = \begin{bmatrix} I_n \\ \sqrt{\gamma}\, D \end{bmatrix}, \qquad b = \begin{bmatrix} s^{\mathrm{obs}} \\ \sqrt{\gamma}\, b_{\mathrm{diff}} \end{bmatrix}. \tag{4}
$$

The identity block in $A$ shows that the Hessian of $A$ is positive definite. $A$ has full column rank for all $\gamma \ge 0$.

$$
H_{\mathrm{n}} = 2A^{\mathsf T}A \tag{5}
$$

is symmetric positive definite.
The experiments use $\gamma=1$.

The equalities restore a subset of the clean steps.
Let $\Delta^{\star}$ stack $S_1^{\star}-S_0^{\star},\ldots,S_H^{\star}-S_{H-1}^{\star}$.
With stride $k=2$ the constrained indices are $\mathcal{T}=\{0,2,\ldots,H-2\}$.
If $E$ has $d_s$ rows with indices in $\mathcal{T}$, then the constraint on $E$ is

$$
Cz = d, \qquad C = ED, \qquad d = E(b_{\mathrm{diff}} + \Delta^{\star}). \tag{6}
$$

For the reported size this is $p=20$ equalities.
$D$ is in block triangular form, with identity matrices on the diagonal. Thus, block rows of $D$ are linearly independent.
Thus $C$ has full row rank.
Because $z_{true}$ satisfies the equations, the set of feasible solutions is an affine subspace of dimension $n-p$.

> Proposition 1: Given the assumptions above, there exists a unique solution to (3)–(6).

### Data and setup

Figure 1 shows the four sources.
Each benchmark window uses the two position coordinates only.
None of the series was sampled from a generative model.

Paraboline consists of 21 samples from $t = 0$ to $t = 0.667\,\mathrm{s}$ on a ballistic trajectory starting from $S_0^{\star}=(0.0043,0.0087)$.
The remaining 20 trials differ from this only in measurement noise.
PointMaze uses the first 21 steps of the first 20 completed paths in pointmaze-medium-stitch-terminal-v0-val.npz [Fu et al., 2020].
PushT uses the first 21 steps of the first 20 paths in aliberts/pusht [Chi et al., 2023].
Its coordinates are of order $10^{2}$.
Wall is the function family, for $t\in\{0,1/H,\ldots,1\}$ and window $i$, $x=2t$, $y=(0.85+0.12\sin(0.7 i))\sin(\pi t)+0.15 t$, such that the curve passes the gap at $x=1$.

### Results
Table 1 shows relative solution errors $\|z-z^{\star}\|_2/\|z^{\star}\|_2$ (mean of 20 trials). A1 is the reference method, so its error is 0.

| Group | Solver | Paraboline | PointMaze | PushT | Wall |
| :--- | :--- | ---: | ---: | ---: | ---: |
| A | A1 KKT | 0 | 0 | 0 | 0 |
| A | A2 QR null space | 6.3e-16 | 5.7e-16 | 5.7e-16 | 6.0e-16 |
| A | A3 SVD null space | 6.3e-16 | 5.8e-16 | 5.7e-16 | 5.9e-16 |
| A | A4 Elimination | 7.8e-16 | 7.0e-16 | 8.1e-16 | 7.7e-16 |
| A | A5 Range space | 2.3e-16 | 2.3e-16 | 2.3e-16 | 2.2e-16 |
| A | A6 Generalized QR | 2.6e-16 | 2.7e-16 | 3.0e-16 | 3.6e-16 |
| B | B1 SLSQP | 2.4e-8 | 3.6e-9 | 1.4e-10 | 5.6e-8 |
| B | B2 OSQP | 4.4e-14 | 1.2e-12 | 4.8e-12 | 3.0e-14 |
| C | C1 ALM | 9.4e-8 | 1.4e-8 | 2.3e-8 | 1.4e-7 |
| C | C2 ADMM | 5.3e-8 | 1.5e-8 | 3.4e-10 | 9.2e-8 |
| C | C3 FISTA | 2.6e-9 | 8.0e-10 | 7.2e-12 | 2.7e-9 |

Table 2: Average runtime (ms) of 20 trials with H=20. Methods in Group A use a single iteration. SLSQP uses 14–18 iterations, OSQP uses 75 iterations except on PushT (109), and methods in Group C use 121–225 iterations.

| Group | Solver | Para. | Maze | PushT | Wall |
| :--- | :--- | ---: | ---: | ---: | ---: |
| A | A1 KKT | 1.32 | 2.52 | 1.43 | 1.21 |
| A | A2 QR | 0.62 | 1.15 | 1.25 | 0.82 |
| A | A3 SVD | 0.87 | 1.32 | 0.95 | 0.90 |
| A | A4 Elim. | 0.77 | 3.30 | 1.06 | 1.05 |
| A | A5 Range | 0.56 | 2.16 | 0.70 | 1.13 |
| A | A6 GQR | 0.50 | 1.29 | 0.64 | 1.09 |
| B | B1 SLSQP | 3.23 | 6.79 | 4.54 | 8.51 |
| B | B2 OSQP | 1.47 | 3.43 | 2.16 | 3.02 |
| C | C1 ALM | 14.7 | 55.6 | 35.5 | 40.6 |
| C | C2 ADMM | 15.8 | 37.7 | 48.3 | 32.6 |
| C | C3 FISTA | 7.8 | 19.3 | 23.9 | 18.6 |

### How to run:

```bash
python3 solver-nonlinear.py
```
