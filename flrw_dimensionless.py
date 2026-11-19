"""Illustrative dimensionless FLRW and growth calculations."""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import eigvalsh
from scipy.optimize import root

RATIO_BOUND = 2.10632
HN_BOUND = 0.01


def default_flrw_params(**overrides):
    params = {
        "h": 0.08,
        "g": 0.05,
        "m_N": 1.2,
        "alpha_theta": 1.0,
        "V_theta0": 0.0,
        "V_theta_slope": 0.0,
        "Omega_m0": 0.315,
        "Omega_r0": 9.2e-5,
        "Omega_N0_target": 0.02,
        "N0_target": 0.0,
        "sigma8_0": 0.811,
        "eps_theta": 1e-12,
        "ratio_bound": RATIO_BOUND,
        "hN_bound": HN_BOUND,
    }
    params.update(overrides)
    return params


def regularized_clock_time_derivatives(dN, dTheta, eps=1e-12):
    sign = 1.0 if dTheta >= 0.0 else -1.0
    dTheta_reg = sign * np.hypot(dTheta, eps)
    ratio = dN / dTheta_reg
    return dTheta_reg, ratio


def kinetic_hessian_2x2(N, dN, Theta, dTheta, params):
    h, g, alpha = params["h"], params["g"], params["alpha_theta"]
    dTheta_reg, ratio = regularized_clock_time_derivatives(
        dN, dTheta, params.get("eps_theta", 1e-12)
    )
    Z_N = 1.0 + g * (N ** 2)
    Z_T = alpha * (1.0 + (h * N) ** 2)
    gamma = h * g * N * ratio
    K = np.array([[Z_N, gamma], [gamma, Z_T]], dtype=float)
    return K, dTheta_reg, ratio


def spatial_gradient_matrix_2x2(y, params):
    N, dN, Theta, dTheta = y
    _, ratio = regularized_clock_time_derivatives(
        dN, dTheta, params.get("eps_theta", 1e-12)
    )
    gamma = params["h"] * params["g"] * N * ratio
    return np.array([[1.0, gamma], [gamma, params["alpha_theta"]]], dtype=float)


def propagation_speeds_sq(y, params):
    """Eigenvalues of the illustrative two-field kinetic/gradient ansatz."""
    N, dN, Theta, dTheta = y
    K, _, _ = kinetic_hessian_2x2(N, dN, Theta, dTheta, params)
    G = spatial_gradient_matrix_2x2(y, params)
    return eigvalsh(G, K)


def potential_terms(N, Theta, params):
    m_N = params["m_N"]
    V_N = 0.5 * (m_N ** 2) * (N ** 2)
    dV_dN = (m_N ** 2) * N
    dV_dT = params.get("V_theta_slope", 0.0)
    V_T = params.get("V_theta0", 0.0) + dV_dT * Theta
    return V_N, dV_dN, V_T, dV_dT


def background_energies(ne, y, params):
    N, dN, Theta, dTheta = y
    K, dTheta_reg, _ = kinetic_hessian_2x2(N, dN, Theta, dTheta, params)
    V_N, _, V_T, _ = potential_terms(N, Theta, params)

    rho_N = 0.5 * K[0, 0] * (dN ** 2) + K[0, 1] * dN * dTheta_reg + V_N
    rho_T = 0.5 * K[1, 1] * (dTheta_reg ** 2) + V_T

    Omega_m0 = params["Omega_m0"]
    Omega_r0 = params["Omega_r0"]
    Omega_L0 = 1.0 - Omega_m0 - Omega_r0 - params["Omega_N0_target"]

    rho_m = Omega_m0 * np.exp(-3.0 * ne)
    rho_r = Omega_r0 * np.exp(-4.0 * ne)
    E2 = max(rho_m + rho_r + Omega_L0 + rho_N + rho_T, 1e-30)
    return E2, rho_N, rho_T


def scalar_density_parameter(ne, y, params):
    E2, rho_N, _ = background_energies(ne, y, params)
    return rho_N / E2


def rhs_homogeneous_safe(ne, y, params):
    N, dN, Theta, dTheta = y
    h, g, alpha = params["h"], params["g"], params["alpha_theta"]
    K, dTheta_reg, ratio = kinetic_hessian_2x2(N, dN, Theta, dTheta, params)
    _, dV_dN, _, dV_dT = potential_terms(N, Theta, params)
    E2, _, _ = background_energies(ne, y, params)
    H = np.sqrt(E2)

    dZ_N_dN = 2.0 * g * N
    dZ_T_dN = 2.0 * alpha * (h ** 2) * N
    dgamma_dN = h * g * ratio

    S_N = (
        -3.0 * H * (K[0, 0] * dN + K[0, 1] * dTheta_reg)
        - 0.5 * dZ_N_dN * (dN ** 2)
        + 0.5 * dZ_T_dN * (dTheta_reg ** 2)
        - dV_dN
    )
    S_T = (
        -3.0 * H * (K[1, 0] * dN + K[1, 1] * dTheta_reg)
        - dgamma_dN * (dN ** 2)
        - dV_dT
    )

    ddN, ddTheta = np.linalg.solve(K, np.array([S_N, S_T], dtype=float))
    return np.array([dN / H, ddN / H, dTheta_reg / H, ddTheta / H], dtype=float)


def integrate_flrw_trajectory(
    y0, params, ne_span=(-np.log(1101.0), 0.0), dense_output=True
):
    ratio_bound = params.get("ratio_bound", RATIO_BOUND)
    hN_bound = params.get("hN_bound", HN_BOUND)
    h = abs(params["h"])
    eps = params.get("eps_theta", 1e-12)

    def branch_guard(ne, y, _params):
        N, dN, Theta, dTheta = y
        _, ratio = regularized_clock_time_derivatives(dN, dTheta, eps)
        K, _, _ = kinetic_hessian_2x2(N, dN, Theta, dTheta, params)
        det_k = K[0, 0] * K[1, 1] - K[0, 1] ** 2
        E2, _, _ = background_energies(ne, y, params)
        return min(ratio_bound - abs(ratio), hN_bound - h * abs(N), det_k, E2 - 1e-4)

    branch_guard.terminal = True
    branch_guard.direction = -1

    return solve_ivp(
        rhs_homogeneous_safe,
        ne_span,
        np.asarray(y0, dtype=float),
        args=(params,),
        method="Radau",
        events=branch_guard,
        dense_output=dense_output,
        rtol=1e-10,
        atol=1e-12,
    )


def default_z0_target(y_end, params):
    Omega_N0 = scalar_density_parameter(0.0, y_end, params)
    om_t = params["Omega_N0_target"]
    n_t = params.get("N0_target", 0.0)
    return np.array(
        [
            (Omega_N0 - om_t) / max(abs(om_t), 1e-12),
            (y_end[0] - n_t) / max(abs(n_t), 1e-6),
        ],
        dtype=float,
    )


def reshoot_flrw_ic(
    ic_guess,
    theta_ini,
    params,
    target_fn=default_z0_target,
    ne_span=(-np.log(1101.0), 0.0),
    tol=1e-8,
    shoot_mass=True,
):
    theta_ini = np.asarray(theta_ini, dtype=float)
    hN_bound = params.get("hN_bound", HN_BOUND)

    def build_state_and_params(x):
        p = dict(params)
        if shoot_mass:
            p["m_N"] = abs(float(x[1]))
            y0 = np.array([x[0], 0.0, theta_ini[0], theta_ini[1]], dtype=float)
        else:
            y0 = np.array([x[0], x[1], theta_ini[0], theta_ini[1]], dtype=float)
        return y0, p

    def residual(x):
        if abs(params["h"] * x[0]) >= hN_bound:
            return np.array([1e3, 1e3], dtype=float)
        y0, p = build_state_and_params(x)
        sol = integrate_flrw_trajectory(y0, p, ne_span=ne_span, dense_output=False)
        if not sol.success or sol.t[-1] < ne_span[1] - 1e-6:
            penalty = 1e3 * (1.0 + abs(ne_span[1] - sol.t[-1]))
            return np.array([penalty, penalty], dtype=float)
        return target_fn(sol.y[:, -1], p)

    opt = root(
        residual,
        np.asarray(ic_guess, dtype=float),
        method="hybr",
        tol=tol,
        options={"maxfev": 120, "eps": 1e-6},
    )

    y0_opt, p_opt = build_state_and_params(opt.x)
    sol_opt = integrate_flrw_trajectory(y0_opt, p_opt, ne_span=ne_span, dense_output=True)

    _, ratios = np.vectorize(regularized_clock_time_derivatives)(
        sol_opt.y[1], sol_opt.y[3], p_opt.get("eps_theta", 1e-12)
    )
    return {
        "success": bool(opt.success and sol_opt.t[-1] >= ne_span[1] - 1e-6),
        "ic_opt": opt.x,
        "params_opt": p_opt,
        "y0": y0_opt,
        "sol": sol_opt,
        "residuals": opt.fun,
        "max_ratio": float(np.max(np.abs(ratios))),
        "max_hN": float(np.max(np.abs(p_opt["h"] * sol_opt.y[0]))),
    }


def effective_newton_ratio(y, params):
    """Phenomenological quasi-static G_eff/G_N ansatz, not a full perturbation result."""
    N, dN, Theta, dTheta = y
    K, _, _ = kinetic_hessian_2x2(N, dN, Theta, dTheta, params)
    beta_N = params["h"] * N
    K_inv_00 = K[1, 1] / (K[0, 0] * K[1, 1] - K[0, 1] ** 2)
    return 1.0 + 2.0 * (beta_N ** 2) * K_inv_00


def compute_linear_growth_fsigma8(sol, params, z_eval=None):
    """Integra delta_m(N_e) sobre el fondo on-shell utilizando un arranque adiabático suave y devuelve f(z) y f*sigma8(z)."""
    if z_eval is None:
        z_eval = np.linspace(0.0, 2.0, 21)
    z_eval = np.asarray(z_eval, dtype=float)
    ne_eval = -np.log(1.0 + z_eval)

    ne_min, ne_max = float(sol.t[0]), float(sol.t[-1])
    ne_bg = np.linspace(ne_min, ne_max, 400)
    y_bg = sol.sol(ne_bg)
    E2_bg = np.array(
        [background_energies(ne, y_bg[:, i], params)[0] for i, ne in enumerate(ne_bg)]
    )
    lnH_spline = CubicSpline(ne_bg, 0.5 * np.log(E2_bg))

    def growth_rhs(ne, state):
        delta, ddelta = state
        y = sol.sol(ne)
        E2, _, _ = background_energies(ne, y, params)
        Omega_m = (params["Omega_m0"] * np.exp(-3.0 * ne)) / E2
        dlnH = float(lnH_spline(ne, 1))
        g_eff = effective_newton_ratio(y, params)
        d2delta = -(2.0 + dlnH) * ddelta + 1.5 * Omega_m * g_eff * delta
        return [ddelta, d2delta]

    delta_ini = 1e-5
    ddelta_ini = 1e-5

    sol_g = solve_ivp(
        growth_rhs,
        (ne_min, ne_max),
        [delta_ini, ddelta_ini],
        method="RK45",
        dense_output=True,
        rtol=1e-9,
        atol=1e-11,
    )

    delta_0 = float(sol_g.sol(0.0)[0])
    delta_ev, ddelta_ev = sol_g.sol(ne_eval)
    f_ev = ddelta_ev / delta_ev
    sigma8_0 = params.get("sigma8_0", 0.811)
    fsigma8_ev = f_ev * sigma8_0 * (delta_ev / delta_0)
    g_eff_ev = np.array([effective_newton_ratio(sol.sol(ne), params) for ne in ne_eval])

    return {
        "z": z_eval,
        "ne": ne_eval,
        "f": f_ev,
        "fsigma8": fsigma8_ev,
        "G_eff_ratio": g_eff_ev,
    }


if __name__ == "__main__":
    print("Calculando fondo cosmológico y crecimiento lineal con arranque suavizado...")
    params = default_flrw_params()
    y0_test = [params["N0_target"], 0.0, 1.0, 1.0]
    sol_test = integrate_flrw_trajectory(y0_test, params)

    if sol_test.success:
        result = compute_linear_growth_fsigma8(sol_test, params)
        print("\n--- Resultados de f*sigma8(z) ---")
        for z_val, fs8_val in zip(result["z"], result["fsigma8"]):
            print(f"z = {z_val:.2f} | f*sigma8 = {fs8_val:.4f}")
    else:
        print("La integración del fondo se detuvo por una condición de guarda.")