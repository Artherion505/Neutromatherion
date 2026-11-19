"""Empirical radial response and spherical scalar-field utilities."""

import sys

import numpy as np
import flrw_dimensionless as fc

from spherical_legacy import (
    DEFAULT_G_GEV_INV,
    DEFAULT_H_GEV_INV,
    EARTH_MASS_KG,
    EARTH_RADIUS_M,
    SAMPLE_TIMES,
    _transition_mu_and_derivative,
    dbi_static_characteristics,
    dimensionless_energy_balance,
    homogeneous_safe_clock_inertia,
    homogeneous_safe_clock_kinetic_lagrangian,
    homogeneous_safe_clock_principal,
    kinetic_scale_for_transition,
    kinetic_screening_factor,
    kinetic_transition_acceleration,
    main,
    preferred_clock_characteristics,
    preferred_clock_kinetic_lagrangian,
    regularized_clock_homogeneous_principal,
    regularized_clock_homogeneous_threshold,
    regularized_clock_kinetic_lagrangian,
    regularized_clock_time_derivatives,
    retarded_uniform_sphere,
    solve_transition_flux,
    subluminal_quartic_static_characteristics,
    uniform_body_diagnostic,
)


def get_cosmological_boundary(return_background=False):
    """Return the present boundary of the dimensionless illustrative FLRW model."""
    params = fc.default_flrw_params(
        h=0.08,
        g=0.05,
        m_N=0.1,
        alpha_theta=1e-7,
        V_theta_slope=0.0,
        Omega_N0_target=1.0e-7,
        N0_target=0.004,
        sigma8_0=0.811,
    )
    res = fc.reshoot_flrw_ic(
        ic_guess=np.array([0.00402, 0.112]),
        theta_ini=np.array([0.0, 1.0e7]),
        params=params,
        tol=1e-8,
    )
    if not res["success"]:
        raise RuntimeError(f"Re-shooting FLRW falló: {res['residuals']}")

    p = res["params_opt"]
    y0 = res["sol"].y[:, -1]
    dTheta_reg, ratio_0 = fc.regularized_clock_time_derivatives(
        y0[1], y0[3], p.get("eps_theta", 1e-12)
    )
    boundary = {
        "N_inf": float(y0[0]),
        "dN_inf": float(y0[1]),
        "Theta_inf": float(y0[2]),
        "dTheta_inf": float(dTheta_reg),
        "ratio_inf": float(ratio_0),
        "h": float(p["h"]),
        "g": float(p["g"]),
        "alpha_theta": float(p["alpha_theta"]),
        "m_N": float(p["m_N"]),
        "G_eff_ratio_0": float(fc.effective_newton_ratio(y0, p)),
    }
    return (boundary, res) if return_background else boundary


def asymptotic_clock_inertia(bc):
    """Return the formal Schur complement of the illustrative kinetic ansatz."""
    N_inf = bc["N_inf"]
    h, g, alpha = bc["h"], bc["g"], bc["alpha_theta"]
    Z_N = 1.0 + g * (N_inf ** 2)
    Z_T = alpha * (1.0 + (h * N_inf) ** 2)
    gamma = h * g * N_inf * bc["ratio_inf"]
    z_t_inf = Z_N - (gamma ** 2) / Z_T
    if z_t_inf <= 0.0:
        raise ValueError(f"Inercia temporal asintótica no positiva: Z_t,inf={z_t_inf}")
    return float(z_t_inf)


def solve_clock_coupled_flux(y, eps0=1e-4, beta=0.06, bc=None, tol=1e-12, max_iter=60):
    """Evaluate the empirical radial interpolation and its static response slope.

    No action is specified for this interpolation, so the scalar-clock kinetic
    matrix and propagation speeds are not established by this calculation.
    """
    if bc is None:
        bc = get_cosmological_boundary()
    asymptotic_clock_inertia(bc)

    y_arr = np.asarray(y, dtype=float)
    if (
        np.any(~np.isfinite(y_arr))
        or not np.isfinite(eps0) or eps0 <= 0.0
        or not np.isfinite(beta) or beta < 0.0
    ):
        raise ValueError("The source must be finite, eps0 positive, and beta nonnegative.")
    scalar_input = y_arr.ndim == 0
    y_1d = np.atleast_1d(y_arr)
    y_abs = np.abs(y_1d)
    x = np.sqrt(y_abs)
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        log_y = np.log(y_abs)
        log_beta = np.log(beta) if beta > 0.0 else -np.inf
        log_denominator = np.logaddexp(
            x + np.log(-np.expm1(-x)),
            np.logaddexp(np.log(eps0), log_beta + 2.0 * log_y),
        )
        u_signed = np.sign(y_1d) * np.exp(log_y - log_denominator)
        mu = np.exp(log_denominator)
        slope_numerator = (
            -np.expm1(-x) - 0.5 * x + np.exp(np.log(eps0) - x)
            - np.exp(log_beta + 2.0 * log_y - x)
        )
        du_dy = np.sign(slope_numerator) * np.exp(
            np.log(np.abs(slope_numerator)) + x - 2.0 * log_denominator
        )
    static_slope_positive = slope_numerator > 0.0
    unknown_speed = np.full_like(y_1d, np.nan)

    return {
        "u": float(u_signed[0]) if scalar_input else u_signed,
        "mu": float(mu[0]) if scalar_input else mu,
        "du_dy": float(du_dy[0]) if scalar_input else du_dy,
        "static_slope_positive": bool(static_slope_positive[0]) if scalar_input else static_slope_positive,
        "log_abs_u_over_y": float(-log_denominator[0]) if scalar_input else -log_denominator,
        "cs2_radial": float(unknown_speed[0]) if scalar_input else unknown_speed,
        "z_temporal": float(unknown_speed[0]) if scalar_input else unknown_speed,
        "ghost_free": None,
        "subluminal": None,
    }
def evaluate_sparc_profile(r_kpc, v_bar_kms, bc=None, a0=1.2e-10, eps0=1e-4, beta=0.06):
    """Calcula curva de rotación V_tot(r) y velocidades radiales c_s^2 para perfiles SPARC."""
    if bc is None:
        bc = get_cosmological_boundary()
    z_t_inf = asymptotic_clock_inertia(bc)
    coupling = (1.0 + bc["h"] * bc["N_inf"]) / z_t_inf

    r_m = np.asarray(r_kpc, dtype=float) * 3.085677581491367e19
    v_bar_ms = np.asarray(v_bar_kms, dtype=float) * 1.0e3
    g_bar = (v_bar_ms ** 2) / np.maximum(r_m, 1e-30)

    flux = solve_clock_coupled_flux(g_bar / a0, eps0=eps0, beta=beta, bc=bc)
    g_scalar = coupling * a0 * flux["u"]
    v_tot_kms = np.sqrt(np.maximum(v_bar_ms ** 2 + r_m * g_scalar, 0.0)) / 1.0e3

    return {
        "r_kpc": np.asarray(r_kpc, dtype=float),
        "v_bar_kms": np.asarray(v_bar_kms, dtype=float),
        "v_tot_kms": v_tot_kms,
        "g_bar": g_bar,
        "g_scalar": g_scalar,
        "static_slope_positive": flux["static_slope_positive"],
        "cs2_radial": flux["cs2_radial"],
        "z_temporal": flux["z_temporal"],
        "ghost_free": flux["ghost_free"],
        "subluminal": flux["subluminal"],
    }


def evaluate_solar_system_limit(bc=None, r_au=1.0, mass_solar=1.0, a0=1.2e-10, eps0=1e-4, beta=0.06):
    """Evaluate a local force proxy; a Cassini time-delay calculation is not included."""
    if bc is None:
        bc = get_cosmological_boundary()
    if not all(np.isfinite(value) and value > 0.0 for value in (r_au, mass_solar, a0)):
        raise ValueError("Radius, source mass, and acceleration scale must be finite and positive.")
    z_t_inf = asymptotic_clock_inertia(bc)
    coupling = (1.0 + bc["h"] * bc["N_inf"]) / z_t_inf

    gm_sun = 1.3271244e20
    au_m = 1.495978707e11
    g_bar = (mass_solar * gm_sun) / ((r_au * au_m) ** 2)
    y = g_bar / a0

    flux = solve_clock_coupled_flux(y, eps0=eps0, beta=beta, bc=bc)
    log_abs_ratio = np.log(abs(coupling)) + flux["log_abs_u_over_y"] if coupling != 0.0 else -np.inf
    delta_g_over_g = float(np.sign(coupling) * np.exp(log_abs_ratio))
    log10_abs_ratio = float(log_abs_ratio / np.log(10.0))
    return {
        "r_au": float(r_au),
        "y_solar": float(y),
        "u_solar": float(flux["u"]),
        "delta_g_over_g": float(delta_g_over_g),
        "log10_abs_delta_g_over_g": log10_abs_ratio,
        "force_proxy_below_reference": bool(log10_abs_ratio < np.log10(2.3e-5)),
        "static_slope_positive": flux["static_slope_positive"],
        "cs2_radial": None,
        "passes_cassini": None,
        "ghost_free": flux["ghost_free"],
        "subluminal": flux["subluminal"],
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        bc = get_cosmological_boundary()
        r_test = np.array([1.0, 3.0, 8.0, 15.0, 25.0, 35.0])
        v_bar_test = np.array([65.0, 115.0, 130.0, 118.0, 102.0, 90.0])

        sparc = evaluate_sparc_profile(r_test, v_bar_test, bc=bc)
        solar = evaluate_solar_system_limit(bc=bc)

        print("SPARC (interpolacion radial empirica):")
        for r, vb, vt, increasing in zip(sparc["r_kpc"], sparc["v_bar_kms"], sparc["v_tot_kms"], sparc["static_slope_positive"]):
            print(f"  r={r:4.1f} kpc | V_bar={vb:6.1f} km/s | V_tot={vt:6.1f} km/s | du/dy>0: {increasing}")

        print("\nLímite Sistema Solar (1 UA):")
        for k, v in solar.items():
            print(f"  {k}: {v}")