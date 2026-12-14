# ELEN4620: Constrained Least-Squares Problem on Linear and Non-Linear Dataset

### The trajectory optimization problem

Let the clean positions be $`S_0^{\star},\ldots,S_H^{\star}`$ with $`S_t^{\star}\in\mathbb{R}^{d_s}`$.
The start $`S_0^{\star}`$ is fixed.
The unknown stacks the later positions,

```math
z \(= \begin{bmatrix} S_1 \\ \vdots \\ S_H \end{bmatrix} \in \mathbb{R}^{n}, \qquad n = H d_s . \tag{1} \%\%\)MAGIT_PARSER_PROTECT%%```

In the main experiment $`H=20`$, $`d_s=2`$, and $`n=40`$.
Each of the unconstrained positions is observed with independent Gaussian noise with standard deviation $`\sigma=0.035`$.

```math
\(S_t^{\mathrm{obs}} = S_t^{\star} + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0,\sigma^2 I), \quad t=1,\ldots,H . \tag{2} \%\%\)MAGIT_PARSER_PROTECT%%```

Write $`s^{\mathrm{obs}}\in\mathbb{R}^{n}`$ for the stack of these vectors.
The Gaussian model only explains how the observations are generated.
Every solver below treats $`s^{\mathrm{obs}}`$ as a fixed vector.

The cost encourages $`z`$ to be close to the observations and to take small steps.
Let $`D\in\mathbb{R}^{n\times n}`$ be the block first-difference matrix with $`(Dz)_1=S_1`$ and $`(Dz)_t=S_t-S_{t-1}`$ for $`t\ge 2`$, and $`b_{\mathrm{diff}}=(S_0^{\star},0,\ldots,0)`$.
Then $`Dz-b_{\mathrm{diff}}`$ is a collection of steps starting from the given initial step.
With weight $`\gamma>0`$,

```math
J(z) = \|z\(-s^{\mathrm{obs}}\Vert{}_2^2 + \gamma\Vert{}Dz-b_{\mathrm{diff}}\Vert{}_2^2 = \Vert{}Az-b\Vert{}_2^2, \tag{3} \%\%\)MAGIT_PARSER_PROTECT%%```

where

```math
A \(= \begin{bmatrix} I_n \\ \sqrt{\gamma}\, D \end{bmatrix}, \qquad b = \begin{bmatrix} s^{\mathrm{obs}} \\ \sqrt{\gamma}\, b_{\mathrm{diff}} \end{bmatrix}. \tag{4} \%\%\)MAGIT_PARSER_PROTECT%%```

The identity block in $`A`$ is used to establish that the Hessian of $`A`$ is positive definite. $`A`$ is of full column rank for all $`\gamma\ge 0`$.

```math
\(H_{\mathrm{n}} = 2A^{\mathsf T}A \tag{5} \%\%\)MAGIT_PARSER_PROTECT%%```

is symmetric positive definite.
The experiments use $`\gamma=1`$.

The equalities restore a subset of the clean steps.
Let $`\Delta^{\star}`$ stack $`S_1^{\star}-S_0^{\star},\ldots,S_H^{\star}-S_{H-1}^{\star}`$.
With stride $`k=2`$ the constrained indices are $`\mathcal{T}=\{0,2,\ldots,H-2\}`$.
If $`E`$ has $`d_s`$ rows with indices in $`\mathcal{T}`$, then the condition on $`E`$ is

```math
Cz=d\(, \qquad C=ED, \qquad d=E(b_{\mathrm{diff}}+\Delta^{\star}). \tag{6} \%\%\)MAGIT_PARSER_PROTECT%%```

For the reported size this is $`p=20`$ equalities.
$`D`$ has block triangular form with the identity matrices on the diagonal. Thus, any set of block rows of $`D`$ is linearly independent.
Thus $`C`$ has full row rank.
Since $`z_{\mathrm{true}}`$ is a solution to the equations, the feasible set is a nonempty affine subspace of dimension $`n-p`$.

> **Proposition 1.** Under the assumptions above, (3)–(6) has a unique minimizer.

### Data and setup

Figure 1 shows the four sources.
Each benchmark window uses the two position coordinates only.
None of the series was sampled from a generative model.

**Paraboline** consists of 21 samples taken during $`t=0`$ to $`t=0.667\,\mathrm{s}`$ along a ballistic path starting from $`S_0^{\star}=(0.0043,0.0087)`$.
The other 20 trials only vary by observation noise in measuring this path.
**PointMaze** uses the first 21 steps of the first 20 completed paths in `pointmaze-medium-stitch-terminal-v0-val.npz` [Fu et al., 2020].
**PushT** uses the first 21 steps of the first 20 paths in `aliberts/pusht` [Chi et al., 2023].
Its coordinates are of order $`10^{2}`$.
**Wall** is the explicit family, for $`t\in\{0,1/H,\ldots,1\}`$ and window index $`i`$, $`x=2t`$, $`y=(0.85+0.12\sin(0.7 i))\sin(\pi t)+0.15 t`$, drawn so that the curve passes the gap at $`x=1`$.

**Table 1: Relative solution error** $`\|z-z^{\star}\|_2/\|z^{\star}\|_2`$, mean of $`20`$ trials. A1 is the reference, so its entry is $`0`$.

| Group | Solver | Paraboline | PointMaze | PushT | Wall |
| :--- | :--- | ---: | ---: | ---: | ---: |
| A | A1 KKT | $`0`$ | $`0`$ | $`0`$ | $`0`$ |
| A | A2 QR null space | $`6.3\times 10^{-16}`$ | $`5.7\times 10^{-16}`$ | $`5.7\times 10^{-16}`$ | $`6.0\times 10^{-16}`$ |
| A | A3 SVD null space | $`6.3\times 10^{-16}`$ | $`5.8\times 10^{-16}`$ | $`5.7\times 10^{-16}`$ | $`5.9\times 10^{-16}`$ |
| A | A4 Elimination | $`7.8\times 10^{-16}`$ | $`7.0\times 10^{-16}`$ | $`8.1\times 10^{-16}`$ | $`7.7\times 10^{-16}`$ |
| A | A5 Range space | $`2.3\times 10^{-16}`$ | $`2.3\times 10^{-16}`$ | $`2.3\times 10^{-16}`$ | $`2.2\times 10^{-16}`$ |
| A | A6 Generalized QR | $`2.6\times 10^{-16}`$ | $`2.7\times 10^{-16}`$ | $`3.0\times 10^{-16}`$ | $`3.6\times 10^{-16}`$ |
| B | B1 SLSQP | $`2.4\times 10^{-8}`$ | $`3.6\times 10^{-9}`$ | $`1.4\times 10^{-10}`$ | $`5.6\times 10^{-8}`$ |
| B | B2 OSQP | $`4.4\times 10^{-14}`$ | $`1.2\times 10^{-12}`$ | $`4.8\times 10^{-12}`$ | $`3.0\times 10^{-14}`$ |
| C | C1 ALM | $`9.4\times 10^{-8}`$ | $`1.4\times 10^{-8}`$ | $`2.3\times 10^{-8}`$ | $`1.4\times 10^{-7}`$ |
| C | C2 ADMM | $`5.3\times 10^{-8}`$ | $`1.5\times 10^{-8}`$ | $`3.4\times 10^{-10}`$ | $`9.2\times 10^{-8}`$ |
| C | C3 FISTA | $`2.6\times 10^{-9}`$ | $`8.0\times 10^{-10}`$ | $`7.2\times 10^{-12}`$ | $`2.7\times 10^{-9}`$ |

**Table 2: Mean runtime (ms)** over $`20`$ trials at $`H=20`$. Direct methods use one iteration. SLSQP uses 14–18, OSQP uses 75 except on PushT (109), and Group C uses 121–225.

| Group | Solver | Para. | Maze | PushT | Wall |
| :--- | :--- | ---: | ---: | ---: | ---: |
| A | A1 KKT | $`1.32`$ | $`2.52`$ | $`1.43`$ | $`1.21`$ |
| A | A2 QR | $`0.62`$ | $`1.15`$ | $`1.25`$ | $`0.82`$ |
| A | A3 SVD | $`0.87`$ | $`1.32`$ | $`0.95`$ | $`0.90`$ |
| A | A4 Elim. | $`0.77`$ | $`3.30`$ | $`1.06`$ | $`1.05`$ |
| A | A5 Range | $`0.56`$ | $`2.16`$ | $`0.70`$ | $`1.13`$ |
| A | A6 GQR | $`0.50`$ | $`1.29`$ | $`0.64`$ | $`1.09`$ |
| B | B1 SLSQP | $`3.23`$ | $`6.79`$ | $`4.54`$ | $`8.51`$ |
| B | B2 OSQP | $`1.47`$ | $`3.43`$ | $`2.16`$ | $`3.02`$ |
| C | C1 ALM | $`14.7`$ | $`55.6`$ | $`35.5`$ | $`40.6`$ |
| C | C2 ADMM | $`15.8`$ | $`37.7`$ | $`48.3`$ | $`32.6`$ |
| C | C3 FISTA | $`7.8`$ | $`19.3`$ | $`23.9`$ | $`18.6`$ |

How to run:

```bash
python3 solver-nonlinear.py
```

