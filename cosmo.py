"""Approximate RSD growth on a background with matter and a cosmological constant."""

import numpy as np
from scipy.integrate import solve_ivp
import flrw_dimensionless as fc

# Compilación diagonal RSD: (z, f*sigma8, sigma_fs8, encuesta)
RSD_DATA = [
    (0.067, 0.423, 0.055, "6dFGS"),
    (0.150, 0.490, 0.145, "SDSS-MGS"),
    (0.380, 0.497, 0.045, "BOSS-DR12"),
    (0.510, 0.458, 0.038, "BOSS-DR12"),
    (0.700, 0.473, 0.041, "eBOSS-LRG"),
    (0.850, 0.315, 0.095, "eBOSS-ELG"),
    (1.317, 0.415, 0.038, "DESI-DR1"),
    (1.480, 0.462, 0.045, "eBOSS-QSO"),
]


def lcdm_fsigma8(z_eval, params):
    """Referencia plana LCDM (h=0, G_eff=G_N) con los mismos Omega_m0, Omega_r0 y sigma8_0."""
    Om0, Or0 = params["Omega_m0"], params["Omega_r0"]
    OL0 = 1.0 - Om0 - Or0
    ne_min = -np.log(1101.0)

    def rhs(ne, s):
        d, dd = s
        E2 = Om0 * np.exp(-3.0 * ne) + Or0 * np.exp(-4.0 * ne) + OL0
        dlnH = (-1.5 * Om0 * np.exp(-3.0 * ne) - 2.0 * Or0 * np.exp(-4.0 * ne)) / E2
        Om = (Om0 * np.exp(-3.0 * ne)) / E2
        return [dd, -(2.0 + dlnH) * dd + 1.5 * Om * d]

    a_ini = np.exp(ne_min)
    sol = solve_ivp(rhs, (ne_min, 0.0), [a_ini, a_ini], dense_output=True, rtol=1e-10, atol=1e-12)
    d0 = float(sol.sol(0.0)[0])
    ne_ev = -np.log(1.0 + np.asarray(z_eval, dtype=float))
    d_ev, dd_ev = sol.sol(ne_ev)
    return (dd_ev / d_ev) * params["sigma8_0"] * (d_ev / d0)


def extract_spherical_boundary(res):
    """Condiciones de frontera asintóticas en z=0 para spherical_scalar_response.py."""
    p = res["params_opt"]
    y0 = res["sol"].y[:, -1]
    dTheta_reg, ratio_0 = fc.regularized_clock_time_derivatives(
        y0[1], y0[3], p.get("eps_theta", 1e-12)
    )
    return {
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


def run_rsd_and_boundary_bridge():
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
    assert res["success"], f"Re-shooting falló: {res['residuals']}"

    z_obs = np.array([row[0] for row in RSD_DATA])
    fs8_obs = np.array([row[1] for row in RSD_DATA])
    err_obs = np.array([row[2] for row in RSD_DATA])

    growth = fc.compute_linear_growth_fsigma8(res["sol"], res["params_opt"], z_eval=z_obs)
    fs8_mod = growth["fsigma8"]
    fs8_lcdm = lcdm_fsigma8(z_obs, res["params_opt"])

    chi2_mod = float(np.sum(((fs8_mod - fs8_obs) / err_obs) ** 2))
    chi2_lcdm = float(np.sum(((fs8_lcdm - fs8_obs) / err_obs) ** 2))
    bc = extract_spherical_boundary(res)

    print(f"Supuestos: Omega_m0={params['Omega_m0']:.3f}, Omega_Lambda={1.0 - params['Omega_m0'] - params['Omega_r0'] - params['Omega_N0_target']:.3f}; errores RSD diagonales.")
    print("El crecimiento y G_eff son aproximados; no constituyen una prueba sin CDM.")
    print(f"chi2_coupled = {chi2_mod:.4f} | chi2_LCDM = {chi2_lcdm:.4f} | dchi2 = {chi2_mod - chi2_lcdm:+.4e}")
    for (z, obs, err, tag), m, l in zip(RSD_DATA, fs8_mod, fs8_lcdm):
        print(f"  z={z:5.3f} ({tag:9s}): obs={obs:.3f}+-{err:.3f} | coupled={m:.4f} | LCDM={l:.4f}")
    print("\nFrontera z=0 para spherical_scalar_response.py:")
    for k, v in bc.items():
        print(f"  {k}: {v:.6e}")


if __name__ == "__main__":
    run_rsd_and_boundary_bridge()