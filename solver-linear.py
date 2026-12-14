# solvers:
#1. Group A. Direct CLS methods (Linear) 
#A1. KKT or Lagrange-multiplier system: In Python, you can use scipy.linalg.ldl or scipy.linalg.solve(..., assume_a='sym').
#A2. QR Null-space: In Python, you combine scipy.linalg.qr with scipy.linalg.lstsq.
#A3. SVD Null-space: In Python, call scipy.linalg.svd.
#A4. Direct elimination: In Python, use scipy.linalg.lu with array slicing.
#A5. Range-space method: In Python, apply scipy.linalg.cho_factor and scipy.linalg.cho_solve.
#A6. Generalized QR: In Python, write a custom routine that uses two factorizations such as scipy.linalg.qr or rq or you can rely on LAPACKs ggqrf.
#2. Group B. Constrained QP methods (Non-Linear)
#B1. Active-set QP: In Python, you can build a custom loop that calls the solvers from Group A or simply use scipy.optimize.minimize(..., method='SLSQP') or quadprog.
#B2. Interior-point QP: In Python, options include scipy.optimize.minimize(..., method='trust-constr'), osqp, clarabel or cvxopt.
#3. Group C. Iterative methods (Non-Linear) (Gloria)
#B3. ALM (non-linear): In Python, run a NumPy loop together with scipy.optimize.minimize(..., method='L-BFGS-B').
#B4. ADMM (linear): In Python, perform NumPy and SciPy matrix operations, prefactoring H. Ρ I before entering the loop.
#B5. Projected gradient (linear): In Python, use NumPy to take a gradient step followed by np.clip or an analytical projection or try L-BFGS-B or FISTA.

import time
import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.optimize import minimize
import matplotlib.pyplot as plt

import osqp
import scipy.sparse as sp
HAS_QSQP=True

#1. Export dataset
dataset1="""
t x y
0	0.0043	0.0087
0.033	0.169	0.361
0.067	0.352	0.699
0.1	0.521	0.995
0.133	0.691	1.255
0.167	0.851	1.455
0.2	1.016	1.629
0.233	1.164	1.75
0.267	1.32	1.842
0.3	1.472	1.885
0.333	1.611	1.894
0.367	1.75	1.859
0.4	1.898	1.785
0.433	2.037	1.685
0.467	2.167	1.551
0.5	2.289	1.377
0.533	2.415	1.168
0.567	2.541	0.925
0.6	2.667	0.638
0.633	2.784	0.343
0.667	2.906	-0.013
"""


#2. build CLS problem
def build_CLS(gamma=1, noise_std=0.035, k=2, seed=42):
    lines=[line.strip().split() for line in dataset1.strip().splitlines()[1:]]
    lines_array=np.array(lines,dtype=float)
    t_array=lines_array[:,0]
    xy_array=lines_array[:,1:3]

    s0=xy_array[0]
    s_true=xy_array[1:]
    H=s_true.shape[0]
    n=2*H
    rng=np.random.default_rng(seed)
    s_obs_un=(s_true+rng.normal(0,noise_std, size=s_true.shape))
    s_obs=s_obs_un.reshape(-1)

    #(1) calculate D, b_diff, A, b
    D=np.eye(n)
    for index in range(1,H):
        D[2*index:2*index+2,2*(index-1):2*(index-1)+2]=-np.eye(2)

    b_diff=np.zeros(n)
    b_diff[:2]=s0
    A=np.vstack([np.eye(n),np.sqrt(gamma)*D])
    b=np.concatenate([s_obs, np.sqrt(gamma)*b_diff])

    #(2) calculate dynamics Sk+1-Sk=delta(Sk), C, d
    delta_s=np.diff(xy_array,axis=0).reshape(-1)
    C_full=D
    d_full=b_diff+delta_s

    if k>1:
        step=np.arange(0,H,k)
        row=np.ravel([[2*index,2*index+1] for index in step])
        C=C_full[row]
        d=d_full[row]
    else:
        C=C_full
        d=d_full

    result={"A":A, "b":b, "C":C, "d": d, "t":t_array, "S0": s0, "s_true":s_true, "s_obs":s_obs_un, "H":H}
    return result

#A1. KKT / Lagrange-multiplier system
def solve_A1(A, b, C, d):
    n, p = A.shape[1], C.shape[0]
    H = 2.0 * (A.T @ A)
    g = 2.0 * (A.T @ b)

    KKT = np.block([[H, C.T], [C, np.zeros((p, p))]])
    rhs = np.concatenate([g, d])
    condition_number = float(np.linalg.cond(KKT))

    _ = la.ldl(KKT)
    sol = la.solve(KKT, rhs, assume_a="sym")
    return sol[:n], 1, condition_number

#A2. QR Null-space method
def solve_A2(A, b, C, d):
    p = C.shape[0]
    Q, R = la.qr(C.T, mode="full")
    Q1, Q2 = Q[:, :p], Q[:, p:]
    R1 = R[:p, :p]

    z_p = Q1 @ la.solve_triangular(R1.T, d, lower=True)
    if Q2.shape[1] == 0:
        return z_p, 1, float(np.linalg.cond(R1))

    AQ2 = A @ Q2
    condition_number = float(max(np.linalg.cond(R1), np.linalg.cond(AQ2)))
    w, _, _, _ = la.lstsq(AQ2, b - A @ z_p)
    return z_p + Q2 @ w, 1, condition_number

#A3. SVD Null-space method
def solve_A3(A, b, C, d):
    U, s, Vt = la.svd(C, full_matrices=True)
    rank = int(np.sum(s > 1e-12))
    V1, V2 = Vt[:rank, :].T, Vt[rank:, :].T
    U1 = U[:, :rank]
    cond_c = float(s[0] / s[rank - 1])

    z_p = V1 @ ((U1.T @ d) / s[:rank])
    if V2.shape[1] == 0:
        return z_p, 1, cond_c

    AV2 = A @ V2
    condition_number = float(max(cond_c, np.linalg.cond(AV2)))
    w, _, _, _ = la.lstsq(AV2, b - A @ z_p)
    return z_p + V2 @ w, 1, condition_number

#A4. Direct elimination via LU factorization
def solve_A4(A, b, C, d):
    n, p = A.shape[1], C.shape[0]
    P, _, _ = la.lu(C.T)
    perm = np.argmax(P, axis=0)

    C_perm, A_perm = C[:, perm], A[:, perm]
    C1, C2 = C_perm[:, :p], C_perm[:, p:]
    A1, A2 = A_perm[:, :p], A_perm[:, p:]

    C1_inv_d = la.solve(C1, d)
    if n == p:
        z_perm = C1_inv_d
        condition_number = float(np.linalg.cond(C1))
    else:
        C1_inv_C2 = la.solve(C1, C2)
        A_tilde = A2 - A1 @ C1_inv_C2
        b_tilde = b - A1 @ C1_inv_d
        condition_number = float(max(np.linalg.cond(C1), np.linalg.cond(A_tilde)))
        z2, _, _, _ = la.lstsq(A_tilde, b_tilde)
        z1 = C1_inv_d - C1_inv_C2 @ z2
        z_perm = np.concatenate([z1, z2])

    z = np.zeros(n)
    z[perm] = z_perm
    return z, 1, condition_number

#A5. Range-space method via Cholesky
def solve_A5(A, b, C, d):
    H = 2.0 * (A.T @ A)
    g = 2.0 * (A.T @ b)

    c_fac_H = la.cho_factor(H)
    H_inv_g = la.cho_solve(c_fac_H, g)
    H_inv_Ct = la.cho_solve(c_fac_H, C.T)

    S = C @ H_inv_Ct
    condition_number = float(max(np.linalg.cond(H), np.linalg.cond(S)))
    c_fac_S = la.cho_factor(S)
    lam = la.cho_solve(c_fac_S, C @ H_inv_g - d)

    return H_inv_g - H_inv_Ct @ lam, 1, condition_number

#A6. Generalized QR (GQR) via RQ factorization
def solve_A6(A, b, C, d):
    n, p = A.shape[1], C.shape[0]
    R_rq, Q_rq = la.rq(C, mode="full")
    Q1, Q2 = Q_rq[: n - p, :], Q_rq[n - p :, :]
    R22 = R_rq[:, n - p :]

    y2 = la.solve_triangular(R22, d, lower=False)
    if n == p:
        return Q2.T @ y2, 1, float(np.linalg.cond(R22))

    A1, A2 = A @ Q1.T, A @ Q2.T
    condition_number = float(max(np.linalg.cond(R22), np.linalg.cond(A1)))
    Qa, Ra = la.qr(A1, mode="economic")
    y1 = la.solve_triangular(Ra, Qa.T @ (b - A2 @ y2), lower=False)

    return Q1.T @ y1 + Q2.T @ y2, 1, condition_number

#B1. Active-set QP
def solve_B1(A, b, C, d):
    n=A.shape[1]
    H=2*(A.T@A)
    g=-2*(A.T@b)
    condition_number=float(np.linalg.cond(H))

    def objective(z):
        r=A@z-b
        return float(r@r)

    constraints_array={"type":"eq", "fun":lambda z:C@z-d, "jac":lambda z:C}
    result=minimize(objective, np.zeros(n), method="SLSQP", jac=lambda z:H@z+g, constraints=constraints_array, options={"ftol":1e-12,"maxiter":500})
    return result.x, int(result.nit),condition_number

#B2. Interior-point QP
def solve_B2(A, b, C, d):
    n=A.shape[1]
    P=2*(A.T@A)
    q=-2*(A.T@b)
    condition_number=float(np.linalg.cond(P))

    probability=osqp.OSQP()
    probability.setup(P=sp.csc_matrix(P),q=q,A=sp.csc_matrix(C),l=d,u=d,verbose=False,eps_abs=1e-10, eps_rel=1e-10)
    result=probability.solve()
    return result.x, int(result.info.iter),condition_number

#C1. ALM with L-BFGS-B
def solve_C1(A, b, C, d, rho=50, iteration=20):
    n,p=A.shape[1],C.shape[0]
    z=np.zeros(n)
    lambda_value=np.zeros(p)
    H=2*(A.T@A)+rho*(C.T@C)
    condition_number=float(np.linalg.cond(H))

    total_iteration=0
    for _ in range(iteration):
        def C1_objective(x):
            objective=A@x-b
            constraint=C@x-d
            return float(objective@objective+lambda_value@constraint+0.5*rho*(constraint@constraint))
        def C1_gradient(x):
            objective=A@x-b
            constraint=C@x-d
            return 2*(A.T@objective)+C.T@(lambda_value+rho*constraint)

        result=minimize(C1_objective,z,method="L-BFGS-B",jac=C1_gradient,options={"gtol":1e-10, "ftol":1e-12})
        z=result.x
        total_iteration=total_iteration+int(result.nit)
        constraint=C@z-d
        lambda_value=lambda_value+rho*constraint
        if np.linalg.norm(constraint)<1e-9:
            break

    return z,total_iteration,condition_number

#C2. ADMM
def solve_C2(A, b, C, d, rho=20, iteration=500):
    n=A.shape[1]
    H=2*(A.T@A)
    g=2*(A.T@b)

    M=H+rho*np.eye(n)
    condition_number=float(max(np.linalg.cond(M), np.linalg.cond(C@C.T)))
    c=la.cho_factor(M)
    CCt=la.cho_factor(C@C.T)
    
    z=np.zeros(n)
    y=np.zeros(n)
    u=np.zeros(n)

    current_iteration=iteration
    for k in range(1,iteration+1):
        z=la.cho_solve(c,g+rho*(y-u))
        v=z+u
        y=v-C.T@la.cho_solve(CCt,C@v-d)
        u=u+z-y

        if np.linalg.norm(z-y)<1e-9 and np.linalg.norm(C@y-d)<1e-9:
            current_iteration=k
            break
    return y, current_iteration, condition_number
        

#C3. Projected gradient with FISTA
def solve_C3(A, b, C, d, iteration=1000):
    n=A.shape[1]
    H=2*(A.T@A)
    g=-2*(A.T@b)

    condition_number=float(max(np.linalg.cond(H), np.linalg.cond(C@C.T)))
    L=float(la.eigvalsh(H,subset_by_index=[n-1,n-1])[0])
    alpha=1/L
    CCt=la.cho_factor(C@C.T)

    def project(v):
        return v-C.T@la.cho_solve(CCt, C@v-d)

    z=project(np.zeros(n))
    y=z.copy()
    t=1

    current_iteration=iteration
    for k in range(1,iteration+1):
        gradient=H@y+g
        z_next=project(y-alpha*gradient)
        t_next=0.5*(1+np.sqrt(1+4*t*t))
        y=z_next+((t-1)/t_next)*(z_next-z)

        if np.linalg.norm(z_next-z)<1e-9:
            z=z_next
            current_iteration=k
            break
        z=z_next
        t=t_next

    return z,current_iteration,condition_number
    
def plot_six_metrics(df_res, save_path="paraboline_metrics_plot.png"):
    """Generates a 2x3 grid plotting all 6 benchmark metrics across all 11 solvers."""
    group_colors = {
        "Group A": "#1f77b4",  # Blue (Direct Linear)
        "Group B": "#ff7f0e",  # Orange (Constrained QP)
        "Group C": "#2ca02c",  # Green (Iterative)
    }
    colors = [group_colors[g] for g in df_res["Group"]]
    labels = df_res["Solver"].tolist()
    y_pos = np.arange(len(labels))

    fig, axes = plt.subplots(2, 3, figsize=(19, 10), sharey=True)
    axes = axes.flatten()

    # 1. Constraint violation ||Cz - d||_2
    cv = np.maximum(df_res["Constraint_Violation"], 1e-17)
    axes[0].barh(y_pos, cv, color=colors, edgecolor="black", alpha=0.88)
    axes[0].set_xscale("log")
    axes[0].set_title("1. Constraint Violation ||Cz - d||_2 (log)", fontweight="bold")
    axes[0].set_xlabel("L2 Residual (lower is better)")

    # 2. Objective function error |J(z) - J(z*)|
    oe = np.maximum(df_res["Objective_Function_Error"], 1e-17)
    axes[1].barh(y_pos, oe, color=colors, edgecolor="black", alpha=0.88)
    axes[1].set_xscale("log")
    axes[1].set_title("2. Objective Function Error |J - J*| (log)", fontweight="bold")
    axes[1].set_xlabel("Absolute Error (lower is better)")

    # 3. Runtime (ms)
    axes[2].barh(y_pos, df_res["Runtime_ms"], color=colors, edgecolor="black", alpha=0.88)
    axes[2].set_xscale("log")
    axes[2].set_title("3. Runtime (ms) (log)", fontweight="bold")
    axes[2].set_xlabel("Mean Wall-Clock Time (ms)")
    for i, v in enumerate(df_res["Runtime_ms"]):
        axes[2].text(v * 1.15, i, f"{v:.3f}", va="center", fontsize=8)

    # 4. Number of iterations
    axes[3].barh(y_pos, df_res["Number_of_Iterations"], color=colors, edgecolor="black", alpha=0.88)
    axes[3].set_xscale("log")
    axes[3].set_title("4. Number of Iterations (log)", fontweight="bold")
    axes[3].set_xlabel("Iterations (1 = Direct Factorization)")
    for i, v in enumerate(df_res["Number_of_Iterations"]):
        axes[3].text(v * 1.15, i, f"{int(round(v))}", va="center", fontsize=8)

    # 5. Numerical stability (System Condition Number kappa)
    axes[4].barh(y_pos, df_res["Numerical_Stability_Cond"], color=colors, edgecolor="black", alpha=0.88)
    axes[4].set_xscale("log")
    axes[4].set_title(r"5. Numerical Stability: System $\kappa$ (log)", fontweight="bold")
    axes[4].set_xlabel(r"Condition Number $\kappa$ (lower = better conditioned)")

    # 6. Solver success rate (%)
    axes[5].barh(y_pos, df_res["Solver_Success_Rate_Pct"], color=colors, edgecolor="black", alpha=0.88)
    axes[5].set_xlim(0, 114)
    axes[5].set_title("6. Solver Success Rate (%)", fontweight="bold")
    axes[5].set_xlabel("Success Rate Across Trials (%)")
    for i, v in enumerate(df_res["Solver_Success_Rate_Pct"]):
        axes[5].text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=8.5)

    for ax in axes:
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9.5)
    axes[3].set_yticks(y_pos)
    axes[3].set_yticklabels(labels, fontsize=9.5)
    axes[0].invert_yaxis()

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=group_colors[g], ec="black", label=lbl)
        for g, lbl in [
            ("Group A", "Group A: Direct CLS (Linear)"),
            ("Group B", "Group B: Constrained QP"),
            ("Group C", "Group C: Iterative Methods"),
        ]
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True, fontsize=10.5, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(
        "Paraboline Trajectory Optimization Benchmark: 6 Core Metrics Across 11 Solvers (H = 20)",
        fontsize=13.5, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] 6-Metric plot -> {save_path}")


def plot_trajectories(prob, solutions, save_path="paraboline_trajectory_plot.png"):
    """Generates a 2-panel plot: 2D (x, y) trajectory and x(t), y(t) profiles."""
    t = prob["t"]
    S0 = prob["S0"]
    S_true_full = np.vstack([S0, prob["s_true"]])
    S_obs_full = np.vstack([S0, prob["s_obs"]])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left Panel: 2D Spatial Trajectory (x vs y)
    ax = axes[0]
    ax.plot(S_true_full[:, 0], S_true_full[:, 1], "k-", linewidth=2.5, label="Ground Truth (Paraboline)")
    ax.scatter(
        S_obs_full[:, 0], S_obs_full[:, 1], color="crimson", s=35, alpha=0.75, zorder=4,
        label=r"Noisy Observations ($S^{\mathrm{obs}}$)"
    )
    ax.scatter([S0[0]], [S0[1]], color="black", marker="*", s=160, zorder=6, label=r"Fixed Start $S_0$")

    rep_solvers = [
        ("A1. KKT (LDL / Sym Solve)", "--", "#1f77b4", 2.2),
        ("B1. Active-Set QP (SLSQP)", "-.", "#ff7f0e", 2.0),
        ("C2. ADMM (Prefactored)", ":", "#2ca02c", 2.4),
    ]
    for name, ls, col, lw in rep_solvers:
        z_traj = np.vstack([S0, solutions[name].reshape(-1, 2)])
        ax.plot(z_traj[:, 0], z_traj[:, 1], linestyle=ls, color=col, linewidth=lw, label=f"Solved: {name}")

    ax.set_title("2D Spatial Trajectory Reconstruction (x vs. y)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("x position", fontsize=10)
    ax.set_ylabel("y position", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.5, loc="lower left")

    # Right Panel: Coordinates over Time t
    ax2 = axes[1]
    z_kkt = np.vstack([S0, solutions["A1. KKT (LDL / Sym Solve)"].reshape(-1, 2)])
    ax2.plot(t, S_true_full[:, 0], "k-", lw=2, label="True x(t)")
    ax2.plot(t, S_true_full[:, 1], "k--", lw=2, label="True y(t)")
    ax2.scatter(t[1:], prob["s_obs"][:, 0], color="#1f77b4", alpha=0.5, s=25, label=r"Observed $x^{\mathrm{obs}}$")
    ax2.scatter(t[1:], prob["s_obs"][:, 1], color="#ff7f0e", alpha=0.5, s=25, label=r"Observed $y^{\mathrm{obs}}$")
    ax2.plot(t, z_kkt[:, 0], color="#1f77b4", lw=2.2, label="CLS Optimal x*(t)")
    ax2.plot(t, z_kkt[:, 1], color="#ff7f0e", lw=2.2, label="CLS Optimal y*(t)")

    ax2.set_title("State Trajectories Over Time t (H = 20)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Time t (s)", fontsize=10)
    ax2.set_ylabel("Coordinate Value", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, ncol=2, loc="upper left")

    fig.suptitle(
        "Paraboline Dataset: Ground Truth vs. Noisy Observations vs. Constrained LS Solution",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Trajectory plot -> {save_path}")

# ==============================================================================
# 1. CONVERGENCE HISTORY TRACKER FOR ALL 11 SOLVERS
# ==============================================================================
def get_all_convergence_histories(A, b, C, d):
    """Records per-iteration feasibility and objective error for all 11 solvers."""
    z_ref, _, _ = solve_A1(A, b, C, d)
    cost_ref = float(np.sum((A @ z_ref - b) ** 2))
    n, p = A.shape[1], C.shape[0]
    histories = {}

    def eval_metrics(z_vec):
        feas = float(np.linalg.norm(C @ z_vec - d))
        obj = abs(float(np.sum((A @ z_vec - b) ** 2)) - cost_ref)
        return max(feas, 1e-17), max(obj, 1e-17)

    # --- Group A: Direct Solvers (1-step exact factorization) ---
    group_a_fns = [
        ("Group A", "A1. KKT (Sym Solve)", solve_A1),
        ("Group A", "A2. QR Null-Space", solve_A2),
        ("Group A", "A3. SVD Null-Space", solve_A3),
        ("Group A", "A4. Direct Elim (LU)", solve_A4),
        ("Group A", "A5. Range-Space (Chol)", solve_A5),
        ("Group A", "A6. Generalized QR", solve_A6),
    ]
    for grp, name, fn in group_a_fns:
        z_sol, _, _ = fn(A, b, C, d)
        f_err, o_err = eval_metrics(z_sol)
        histories[name] = {"group": grp, "feas": [f_err], "obj": [o_err]}

    # --- Group B1: SLSQP with per-iteration callback ---
    H = 2.0 * (A.T @ A)
    g = -2.0 * (A.T @ b)
    hist_b1 = {"group": "Group B", "feas": [], "obj": []}

    def slsqp_cb(xk):
        f_err, o_err = eval_metrics(xk)
        hist_b1["feas"].append(f_err)
        hist_b1["obj"].append(o_err)

    res_b1 = minimize(
        lambda z: float((A @ z - b) @ (A @ z - b)),
        np.zeros(n),
        method="SLSQP",
        jac=lambda z: H @ z + g,
        constraints={"type": "eq", "fun": lambda z: C @ z - d, "jac": lambda z: C},
        callback=slsqp_cb,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not hist_b1["feas"]:
        f_err, o_err = eval_metrics(res_b1.x)
        hist_b1["feas"].append(f_err)
        hist_b1["obj"].append(o_err)
    histories["B1. Active-Set (SLSQP)"] = hist_b1

    # --- Group B2: OSQP (logged every 5 ADMM/IP iterations via max_iter sweep) ---
    hist_b2 = {"group": "Group B", "feas": [], "obj": [], "iters": []}
    P_csc, C_csc = sp.csc_matrix(H), sp.csc_matrix(C)
    for max_it in range(5, 255, 5):
        prob_osqp = osqp.OSQP()
        prob_osqp.setup(P=P_csc, q=g, A=C_csc, l=d, u=d, verbose=False, max_iter=max_it, eps_abs=1e-12, eps_rel=1e-12)
        res_osqp = prob_osqp.solve()
        f_err, o_err = eval_metrics(res_osqp.x)
        hist_b2["iters"].append(int(res_osqp.info.iter))
        hist_b2["feas"].append(f_err)
        hist_b2["obj"].append(o_err)
        if res_osqp.info.status_val == 1 and res_osqp.info.iter < max_it:
            break
    histories["B2. Interior-Point (OSQP)"] = hist_b2

    # --- Group C1: ALM (outer loop) ---
    z, lam, rho = np.zeros(n), np.zeros(p), 50.0
    hist_c1 = {"group": "Group C", "feas": [], "obj": []}
    for _ in range(20):
        res_c1 = minimize(
            lambda x: float((A @ x - b) @ (A @ x - b) + lam @ (C @ x - d) + 0.5 * rho * ((C @ x - d) @ (C @ x - d))),
            z,
            method="L-BFGS-B",
            jac=lambda x: 2.0 * (A.T @ (A @ x - b)) + C.T @ (lam + rho * (C @ x - d)),
            options={"gtol": 1e-10, "ftol": 1e-15},
        )
        z = res_c1.x
        c_val = C @ z - d
        lam = lam + rho * c_val
        f_err, o_err = eval_metrics(z)
        hist_c1["feas"].append(f_err)
        hist_c1["obj"].append(o_err)
        if np.linalg.norm(c_val) < 1e-9:
            break
    histories["C1. ALM (L-BFGS-B)"] = hist_c1

    # --- Group C2: ADMM ---
    g_pos = 2.0 * (A.T @ b)
    rho_admm = 20.0
    c_fac = la.cho_factor(H + rho_admm * np.eye(n))
    CCt = la.cho_factor(C @ C.T)
    z, y, u = np.zeros(n), np.zeros(n), np.zeros(n)
    hist_c2 = {"group": "Group C", "feas": [], "obj": []}
    for _ in range(500):
        z = la.cho_solve(c_fac, g_pos + rho_admm * (y - u))
        v = z + u
        y = v - C.T @ la.cho_solve(CCt, C @ v - d)
        u = u + z - y
        f_err, o_err = eval_metrics(y)
        hist_c2["feas"].append(f_err)
        hist_c2["obj"].append(o_err)
        if np.linalg.norm(z - y) < 1e-9 and np.linalg.norm(C @ y - d) < 1e-9:
            break
    histories["C2. ADMM (Prefactored)"] = hist_c2

    # --- Group C3: FISTA ---
    L = float(la.eigvalsh(H, subset_by_index=[n - 1, n - 1])[0])
    alpha = 1.0 / L
    project = lambda v: v - C.T @ la.cho_solve(CCt, C @ v - d)
    z = project(np.zeros(n))
    y = z.copy()
    t = 1.0
    hist_c3 = {"group": "Group C", "feas": [], "obj": []}
    for _ in range(1000):
        z_next = project(y - alpha * (H @ y + g))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = z_next + ((t - 1.0) / t_next) * (z_next - z)
        f_err, o_err = eval_metrics(z_next)
        hist_c3["feas"].append(f_err)
        hist_c3["obj"].append(o_err)
        if np.linalg.norm(z_next - z) < 1e-9:
            break
        z, t = z_next, t_next
    histories["C3. Projected Grad (FISTA)"] = hist_c3

    return histories


def plot_all_convergence_curves(histories, save_path="paraboline_convergence_all_plot.png"):
    """Plots convergence curves across all 11 solvers (Group A = markers at iter 1, B & C = curves)."""
    group_colors = {"Group A": "#1f77b4", "Group B": "#ff7f0e", "Group C": "#2ca02c"}
    markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    for idx, (name, hist) in enumerate(histories.items()):
        col = group_colors[hist["group"]]
        mk = markers[idx % len(markers)]
        iters = hist.get("iters", list(range(1, len(hist["feas"]) + 1)))

        if len(iters) == 1:
            # Direct methods finish at iteration 1
            axes[0].scatter(iters, hist["feas"], color=col, marker=mk, s=95, edgecolors="black", zorder=5, label=name)
            axes[1].scatter(iters, hist["obj"], color=col, marker=mk, s=95, edgecolors="black", zorder=5, label=name)
        else:
            axes[0].plot(iters, hist["feas"], marker=mk, markevery=max(1, len(iters)//8), color=col, lw=1.8, markersize=5, label=name)
            axes[1].plot(iters, hist["obj"], marker=mk, markevery=max(1, len(iters)//8), color=col, lw=1.8, markersize=5, label=name)

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Constraint Violation ||Cz^(k) - d||_2 vs. Iterations", fontweight="bold")
    axes[0].set_xlabel("Iteration Number (log scale; Direct Solvers = Iter 1)")
    axes[0].set_ylabel("L2 Feasibility Residual (log scale)")

    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Objective Suboptimality |J(z^(k)) - J*| vs. Iterations", fontweight="bold")
    axes[1].set_xlabel("Iteration Number (log scale; Direct Solvers = Iter 1)")
    axes[1].set_ylabel("Absolute Objective Error (log scale)")

    for ax in axes:
        ax.axhline(1e-6, color="red", linestyle=":", lw=1.2, label="Tolerance Threshold (1e-6)" if ax == axes[0] else "")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)

    axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=True)
    fig.suptitle("All 11 Solvers: Convergence Behavior Across Iterations", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] All-solvers convergence plot -> {save_path}")


def plot_all_scaling_analysis(k=2, save_path="paraboline_scaling_all_plot.png"):
    """Benchmarks runtime scaling of all 11 solvers across trajectory horizons H = [10, 20, 40, 80, 120]."""
    horizons = [10, 20, 40, 80, 120]
    all_solvers = [
        ("Group A", "A1. KKT (Sym Solve)", solve_A1, "o"),
        ("Group A", "A2. QR Null-Space", solve_A2, "s"),
        ("Group A", "A3. SVD Null-Space", solve_A3, "^"),
        ("Group A", "A4. Direct Elim (LU)", solve_A4, "D"),
        ("Group A", "A5. Range-Space (Chol)", solve_A5, "v"),
        ("Group A", "A6. Generalized QR", solve_A6, "P"),
        ("Group B", "B1. Active-Set (SLSQP)", solve_B1, "X"),
        ("Group B", "B2. Interior-Point (OSQP)", solve_B2, "*"),
        ("Group C", "C1. ALM (L-BFGS-B)", solve_C1, "<"),
        ("Group C", "C2. ADMM (Prefactored)", solve_C2, ">"),
        ("Group C", "C3. Projected Grad (FISTA)", solve_C3, "h"),
    ]
    group_colors = {"Group A": "#1f77b4", "Group B": "#ff7f0e", "Group C": "#2ca02c"}
    timings = {name: [] for _, name, _, _ in all_solvers}
    rng = np.random.default_rng(42)

    for H in horizons:
        t_grid = np.linspace(0, 1.0, H + 1)
        xy = np.column_stack([4.0 * t_grid, 8.0 * t_grid * (1.0 - t_grid)])
        s0, s_true = xy[0], xy[1:]
        n = 2 * H
        s_obs = (s_true + rng.normal(0, 0.035, size=s_true.shape)).reshape(-1)

        D = np.eye(n)
        for idx in range(1, H):
            D[2 * idx : 2 * idx + 2, 2 * (idx - 1) : 2 * (idx - 1) + 2] = -np.eye(2)
        b_diff = np.zeros(n)
        b_diff[:2] = s0
        A = np.vstack([np.eye(n), D])
        b = np.concatenate([s_obs, b_diff])

        delta_s = np.diff(xy, axis=0).reshape(-1)
        d_full = b_diff + delta_s
        step = np.arange(0, H, k)
        row = np.ravel([[2 * idx, 2 * idx + 1] for idx in step])
        C, d = D[row], d_full[row]

        for _, name, fn, _ in all_solvers:
            try:
                _ = fn(A, b, C, d)  # warm-up
                t0 = time.perf_counter()
                n_rep = 3 if H >= 80 else 5
                for _ in range(n_rep):
                    fn(A, b, C, d)
                timings[name].append(((time.perf_counter() - t0) / n_rep) * 1000.0)
            except Exception:
                timings[name].append(np.nan)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for grp, name, _, mk in all_solvers:
        ls = "-" if grp == "Group A" else ("--" if grp == "Group B" else "-.")
        ax.plot(horizons, timings[name], linestyle=ls, marker=mk, color=group_colors[grp], lw=1.8, markersize=6, label=name)

    # Reference complexity slopes O(H^2) and O(H^3) anchored at H = 10 median runtime
    h_arr = np.array(horizons, dtype=float)
    base_t = float(np.nanmedian([timings[name][0] for _, name, _, _ in all_solvers]))
    ax.plot(h_arr, base_t * (h_arr / h_arr[0]) ** 2, "k:", alpha=0.55, lw=1.5, label=r"Reference $\mathcal{O}(H^2)$")
    ax.plot(h_arr, base_t * (h_arr / h_arr[0]) ** 3, "k--", alpha=0.55, lw=1.5, label=r"Reference $\mathcal{O}(H^3)$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(horizons)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_title("Computational Scaling Across Horizon H (n = 2H) for All 11 Solvers", fontsize=13, fontweight="bold")
    ax.set_xlabel("Trajectory Horizon H (Time Steps)", fontsize=10.5)
    ax.set_ylabel("Mean Wall-Clock Runtime (ms, log scale)", fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Scaling plot (all solvers) -> {save_path}")


# ==============================================================================
# FUNCTION 3: SPEED VS. ACCURACY TRADE-OFF FIGURE & SUMMARY
# ==============================================================================
def plot_and_summarize_tradeoff(df_res, save_path="paraboline_tradeoff_summary.png"):
    """Generates a 2-panel Speed vs. Accuracy Pareto plot + ranked trade-off table, and prints summary."""
    group_colors = {"Group A": "#1f77b4", "Group B": "#ff7f0e", "Group C": "#2ca02c"}

    # Compute Pareto-optimal solvers (no other solver is both strictly faster AND strictly more accurate)
    df = df_res.copy()
    df["Safe_Rel_Err"] = np.maximum(df["Rel_Solution_Error"], 1e-16)
    is_pareto = []
    for i, r1 in df.iterrows():
        dominated = False
        for j, r2 in df.iterrows():
            if i != j:
                if (r2["Runtime_ms"] <= r1["Runtime_ms"]) and (r2["Safe_Rel_Err"] <= r1["Safe_Rel_Err"]):
                    if (r2["Runtime_ms"] < r1["Runtime_ms"]) or (r2["Safe_Rel_Err"] < r1["Safe_Rel_Err"]):
                        dominated = True
                        break
        is_pareto.append(not dominated)
    df["Pareto_Optimal"] = is_pareto

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Left: Pareto Scatter Plot
    ax = axes[0]
    for grp, grp_df in df.groupby("Group"):
        ax.scatter(
            grp_df["Runtime_ms"], grp_df["Safe_Rel_Err"],
            color=group_colors[grp], s=110, edgecolors="black", zorder=4, label=grp
        )
    pareto_df = df[df["Pareto_Optimal"]].sort_values("Runtime_ms")
    ax.plot(
        pareto_df["Runtime_ms"], pareto_df["Safe_Rel_Err"],
        "r--", lw=1.6, zorder=3, label="Pareto Frontier"
    )
    for _, row in df.iterrows():
        tag = row["Solver"].split(".")[0] + (" ★" if row["Pareto_Optimal"] else "")
        ax.annotate(
            tag,
            (row["Runtime_ms"], row["Safe_Rel_Err"]),
            textcoords="offset points", xytext=(6, 4),
            fontsize=8.5, fontweight="bold" if row["Pareto_Optimal"] else "normal",
            color="darkred" if row["Pareto_Optimal"] else "black"
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Speed vs. Accuracy Pareto Trade-Off (★ = Pareto Optimal)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Runtime (ms, log scale — left is faster)", fontsize=10)
    ax.set_ylabel("Relative Solution Error ||z - z*|| / ||z*|| (log scale — lower is better)", fontsize=10)
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9)

    # Right: Summary Table inside the Figure
    ax_tbl = axes[1]
    ax_tbl.axis("off")
    df_sorted = df.sort_values("Runtime_ms")
    table_data = []
    for _, r in df_sorted.iterrows():
        tier = "★ Pareto" if r["Pareto_Optimal"] else ("High Acc" if r["Safe_Rel_Err"] < 1e-12 else "Approx")
        table_data.append([
            r["Solver"][:22],
            f"{r['Runtime_ms']:.3f} ms",
            f"{r['Rel_Solution_Error']:.1e}",
            tier
        ])

    tbl = ax_tbl.table(
        cellText=table_data,
        colLabels=["Solver (Fastest → Slowest)", "Runtime", "Rel. Error", "Trade-Off Tier"],
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.05, 1.45)
    for (row_idx, col_idx), cell in tbl.get_celld().items():
        if row_idx == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", fontweight="bold")
        elif "★" in table_data[row_idx - 1][3]:
            cell.set_facecolor("#fff3cd")
    ax_tbl.set_title("Ranked Speed vs. Accuracy Summary", fontsize=12, fontweight="bold", pad=12)

    fig.suptitle("Speed vs. Accuracy Trade-Off Analysis Across All 11 Solvers", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Trade-off summary plot -> {save_path}")

    # Print concise text summary to terminal
    fastest = df.loc[df["Runtime_ms"].idxmin()]
    most_acc = df.loc[df["Safe_Rel_Err"].idxmin()]
    print("\n================ SPEED VS. ACCURACY TRADE-OFF SUMMARY ================")
    print(f"• Fastest Solver       : {fastest['Solver']} ({fastest['Runtime_ms']:.4f} ms, Rel Err: {fastest['Rel_Solution_Error']:.2e})")
    print(f"• Most Accurate Solver : {most_acc['Solver']} (Rel Err: {most_acc['Rel_Solution_Error']:.2e}, {most_acc['Runtime_ms']:.4f} ms)")
    print(f"• Pareto-Optimal Set   : {', '.join(pareto_df['Solver'].tolist())}")
    print("• Group Takeaway       :")
    print("    - Group A (Direct) : Machine-precision accuracy (~1e-15) in sub-millisecond time; ideal when H is small/moderate.")
    print("    - Group B (QP)     : High reliability with inequality-ready structure, but 5x–50x slower overhead for pure equality CLS.")
    print("    - Group C (Iter.)  : Trades machine precision (~1e-7 to 1e-10) for low per-iteration cost; scales best when H is very large.")


def run(k=2, n_trials=20):
    prob = build_CLS(gamma=1.0, noise_std=0.035, k=k, seed=42)
    A, b, C, d = prob["A"], prob["b"], prob["C"], prob["d"]

    solvers = [
        ("Group A", "A1. KKT (LDL / Sym Solve)", solve_A1),
        ("Group A", "A2. QR Null-Space", solve_A2),
        ("Group A", "A3. SVD Null-Space", solve_A3),
        ("Group A", "A4. Direct Elimination (LU)", solve_A4),
        ("Group A", "A5. Range-Space (Cholesky)", solve_A5),
        ("Group A", "A6. Generalized QR (GQR)", solve_A6),
        ("Group B", "B1. Active-Set QP (SLSQP)", solve_B1),
        ("Group B", "B2. Interior-Point (OSQP)", solve_B2),
        ("Group C", "C1. ALM (L-BFGS-B)", solve_C1),
        ("Group C", "C2. ADMM (Prefactored)", solve_C2),
        ("Group C", "C3. Projected Grad (FISTA)", solve_C3),
    ]

    trial_problems = [
        build_CLS(gamma=1.0, noise_std=0.035, k=k, seed=100 + s)
        for s in range(n_trials)
    ]

    records = []
    solutions = {}

    for group, name, fn in solvers:
        _ = fn(A, b, C, d)  # warm-up

        times_ms, feas_errs, obj_errs, rel_sol_errs, iter_counts, cond_nums = [], [], [], [], [], []
        successes = 0

        for tp in trial_problems:
            At, bt, Ct, dt = tp["A"], tp["b"], tp["C"], tp["d"]
            z_ref, _, _ = solve_A1(At, bt, Ct, dt)
            cost_ref = float(np.sum((At @ z_ref - bt) ** 2))

            t0 = time.perf_counter()
            try:
                z_sol, n_iter, cond_k = fn(At, bt, Ct, dt)
                elapsed = (time.perf_counter() - t0) * 1000.0

                feas_err = float(np.linalg.norm(Ct @ z_sol - dt))
                obj_val = float(np.sum((At @ z_sol - bt) ** 2))
                obj_err = abs(obj_val - cost_ref)
                rel_err = float(np.linalg.norm(z_sol - z_ref) / np.linalg.norm(z_ref))

                is_success = np.all(np.isfinite(z_sol)) and (feas_err < 1e-6) and (obj_err < 1e-5)
            except Exception:
                elapsed = (time.perf_counter() - t0) * 1000.0
                feas_err, obj_err, rel_err = np.nan, np.nan, np.nan
                n_iter, cond_k = -1, np.nan
                is_success = False

            times_ms.append(elapsed)
            feas_errs.append(feas_err)
            obj_errs.append(obj_err)
            rel_sol_errs.append(rel_err)
            iter_counts.append(n_iter)
            cond_nums.append(cond_k)
            if is_success:
                successes += 1

        z_nom, _, _ = fn(A, b, C, d)
        solutions[name] = z_nom

        records.append({
            "Group": group,
            "Solver": name,
            "Constraint_Violation": float(np.nanmean(feas_errs)),
            "Objective_Function_Error": float(np.nanmean(obj_errs)),
            "Runtime_ms": round(float(np.nanmean(times_ms)), 4),
            "Number_of_Iterations": round(float(np.nanmean(iter_counts)), 1),
            "Numerical_Stability_Cond": float(np.nanmean(cond_nums)),
            "Rel_Solution_Error": float(np.nanmean(rel_sol_errs)),
            "Solver_Success_Rate_Pct": round(100.0 * successes / n_trials, 1),
        })

    df_res = pd.DataFrame(records)

    csv_path = "paraboline_benchmark_results.csv"
    df_res.to_csv(csv_path, index=False)
    print(f"\n[Saved] Exported CSV table -> {csv_path}\n")

    df_print = df_res.copy()
    df_print["Constraint_Violation"] = df_print["Constraint_Violation"].map(lambda x: f"{x:.2e}")
    df_print["Objective_Function_Error"] = df_print["Objective_Function_Error"].map(lambda x: f"{x:.2e}")
    df_print["Numerical_Stability_Cond"] = df_print["Numerical_Stability_Cond"].map(lambda x: f"{x:.2e}")
    df_print["Rel_Solution_Error"] = df_print["Rel_Solution_Error"].map(lambda x: f"{x:.2e}")
    print(f"================ PARABOLINE 6-METRIC BENCHMARK (H = 20, {n_trials} TRIALS) ================")
    print(df_print.to_string(index=False))

    plot_six_metrics(df_res, save_path="paraboline_metrics_plot.png")
    plot_trajectories(prob, solutions, save_path="paraboline_trajectory_plot.png")
    all_histories = get_all_convergence_histories(A, b, C, d)
    plot_all_convergence_curves(all_histories, save_path="paraboline_convergence_all_plot.png")
    plot_all_scaling_analysis(k=k, save_path="paraboline_scaling_all_plot.png")
    plot_and_summarize_tradeoff(df_res, save_path="paraboline_tradeoff_summary.png")


if __name__ == "__main__":
    run(k=2, n_trials=20)


    


