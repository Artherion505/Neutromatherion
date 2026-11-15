"""Explore the g=0 scalar-clock background with baryons and no CDM."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar

from background_data_fit import (
    H0_PIVOT_KM_S_MPC,
    MPL_GEV,
    BackgroundLikelihood,
    _h0_in_gev,
    _neutrino_parameters,
    _present_densities,
    load_background_data,
    scalar_clock_expansion,
)
from clock_instability_scan import MASS_RATIO, evaluate_present_mode
from neutromatherion_cmb import OMEGA_B_H2_REFERENCE


G_GEV_INV = 0.0
H_GEV_INV = 1e-40
OMEGA_THETA0 = 2.128436344e-22
Z_THETA = 1.0
REFERENCE_BAO_SCALE = 299792.458 / 9971.79
LCDM_SAVED_CHI2 = 1416.183


def baryon_only_matter_budget(h0_km_s_mpc=H0_PIVOT_KM_S_MPC):
    """Return Omega_m = Omega_b + Omega_nu,massive with no CDM component."""
    if not np.isfinite(h0_km_s_mpc) or h0_km_s_mpc <= 0.0:
        raise ValueError("H0 must be positive and finite.")
    parameters = _neutrino_parameters(g_GeV_inv=0.0, h_GeV_inv=1e-40)
    present = _present_densities(h0_km_s_mpc, parameters)
    omega_baryon = OMEGA_B_H2_REFERENCE / (h0_km_s_mpc / 100.0) ** 2
    omega_massive_neutrino = (
        present["neutrinos"]["rho_massive_GeV4"] / present["rho_critical_GeV4"]
    )
    return {
        "Omega_b": float(omega_baryon),
        "Omega_nu_massive": float(omega_massive_neutrino),
        "Omega_cdm": 0.0,
        "Omega_m": float(omega_baryon + omega_massive_neutrino),
    }


def profile_distances(
    likelihood, omega_m, mass_ratio, bao_data_whitened, *, return_residuals=False
):
    """Profile distances and optionally return residuals in their original units."""
    sn_residual, bao_reference, intercept, field_initial = likelihood.residual_parts(
        "neutromatherion", (omega_m, np.log10(mass_ratio), REFERENCE_BAO_SCALE)
    )
    bao_template = (bao_reference + bao_data_whitened) / REFERENCE_BAO_SCALE
    template_norm = float(np.dot(bao_template, bao_template))
    if not np.isfinite(template_norm) or template_norm <= 0.0:
        raise ValueError("The BAO template must have a positive finite norm.")
    bao_scale = float(np.dot(bao_template, bao_data_whitened) / template_norm)
    bao_residual = bao_scale * bao_template - bao_data_whitened
    chi2_sn = float(np.dot(sn_residual, sn_residual))
    chi2_bao = float(np.dot(bao_residual, bao_residual))
    result = {
        "m_phi_over_H0": float(mass_ratio),
        "chi2_sn": chi2_sn,
        "chi2_bao": chi2_bao,
        "chi2_total": chi2_sn + chi2_bao,
        "profiled_sn_intercept": float(intercept),
        "profiled_c_over_H0_rd": bao_scale,
        "initial_N_GeV": float(field_initial),
    }
    if return_residuals:
        result["sn_residual_mag"] = likelihood.data.sn_cholesky @ sn_residual
        result["bao_residual"] = likelihood.data.bao_cholesky @ bao_residual
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass-grid", type=int, default=17)
    parser.add_argument("--mass-min", type=float, default=0.01)
    parser.add_argument("--mass-max", type=float, default=2.0)
    parser.add_argument("--grid-size", type=int, default=1201)
    parser.add_argument(
        "--quartic-strength", type=float, default=0.0,
        help="Dimensionless lambda_N * (Mpl/H0)^2; default is the quadratic potential.",
    )
    parser.add_argument("--output-prefix", default="baryon_only_sn_bao")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (
        args.mass_grid < 5 or args.grid_size < 101
        or not np.isfinite(args.mass_min) or not np.isfinite(args.mass_max)
        or args.mass_min <= 0.0 or args.mass_max <= args.mass_min
        or not np.isfinite(args.quartic_strength) or args.quartic_strength < 0.0
    ):
        parser.error("Require a positive increasing mass interval, nonnegative quartic strength, at least five mass samples and 101 redshift points.")
    csv_path = Path(f"{args.output_prefix}_scan.csv")
    summary_path = Path(f"{args.output_prefix}_summary.json")
    if not args.overwrite and (csv_path.exists() or summary_path.exists()):
        raise FileExistsError("Output files already exist; choose a different --output-prefix.")

    budget = baryon_only_matter_budget()
    data = load_background_data()
    lambda_N = args.quartic_strength * (_h0_in_gev(H0_PIVOT_KM_S_MPC) / MPL_GEV) ** 2
    likelihood = BackgroundLikelihood(
        data, h0_pivot_km_s_mpc=H0_PIVOT_KM_S_MPC, grid_size=args.grid_size,
        g_GeV_inv=G_GEV_INV, h_GeV_inv=H_GEV_INV,
        omega_theta0=OMEGA_THETA0, Z_theta=Z_THETA, lambda_N=lambda_N,
    )
    bao_data = solve_triangular(
        data.bao_cholesky, data.bao_values, lower=True, check_finite=False
    )
    cache = {}

    def evaluate(log_mass):
        log_mass = float(log_mass)
        if log_mass not in cache:
            cache[log_mass] = profile_distances(
                likelihood, budget["Omega_m"], 10.0**log_mass, bao_data
            )
        return cache[log_mass]["chi2_total"]

    log_masses = np.linspace(np.log10(args.mass_min), np.log10(args.mass_max), args.mass_grid)
    grid_chi2 = []
    for index, log_mass in enumerate(log_masses):
        value = evaluate(log_mass)
        grid_chi2.append(value)
        print(
            f"mass {index + 1}/{args.mass_grid}: m/H0={10.0**log_mass:.6g}, "
            f"chi2={value:.6f}", flush=True,
        )
    reference_log_mass = float(np.log10(MASS_RATIO))
    reference = profile_distances(likelihood, budget["Omega_m"], MASS_RATIO, bao_data)
    if args.mass_min <= MASS_RATIO <= args.mass_max:
        cache[reference_log_mass] = reference
    for index in range(1, args.mass_grid - 1):
        if grid_chi2[index] <= grid_chi2[index - 1] and grid_chi2[index] <= grid_chi2[index + 1]:
            optimized = minimize_scalar(
                evaluate, bounds=(log_masses[index - 1], log_masses[index + 1]),
                method="bounded", options={"xatol": 1e-3, "maxiter": 50},
            )
            if not optimized.success:
                raise RuntimeError(f"Mass profile optimization failed: {optimized.message}")
    best_log_mass = min(cache, key=lambda value: cache[value]["chi2_total"])
    best = cache[best_log_mass]
    best["at_search_boundary"] = bool(
        np.isclose(best["m_phi_over_H0"], args.mass_min, rtol=1e-10)
        or np.isclose(best["m_phi_over_H0"], args.mass_max, rtol=1e-10)
    )
    local = evaluate_present_mode(
        g_GeV_inv=G_GEV_INV, h_GeV_inv=H_GEV_INV,
        omega_theta0=OMEGA_THETA0, Z_theta=Z_THETA,
        omega_m=budget["Omega_m"], mass_ratio=best["m_phi_over_H0"],
        lambda_N=lambda_N,
    )
    best["R_Theta_today"] = local["critical_Omega_Theta0"] / OMEGA_THETA0
    best["clock_dust_speed_squared_today"] = local["clock_speed_squared"]
    diagnostic_redshifts = np.array([0.0, 0.001, 0.002])
    expansion, _initial, history = scalar_clock_expansion(
        diagnostic_redshifts, H0_PIVOT_KM_S_MPC, budget["Omega_m"],
        best["m_phi_over_H0"], g_GeV_inv=G_GEV_INV, h_GeV_inv=H_GEV_INV,
        omega_theta0=OMEGA_THETA0, Z_theta=Z_THETA, lambda_N=lambda_N,
        return_history=True,
    )
    best["q0"] = float(
        -1.0 + np.gradient(expansion, diagnostic_redshifts, edge_order=2)[0] / expansion[0]
    )
    best["w_N_today"] = float(history["w_N"][-1])
    rows = [cache[value] for value in sorted(cache)]
    fields = (
        "m_phi_over_H0", "chi2_sn", "chi2_bao", "chi2_total",
        "profiled_sn_intercept", "profiled_c_over_H0_rd", "initial_N_GeV",
    )
    output_mode = "w" if args.overwrite else "x"
    with csv_path.open(output_mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mode": "exploratory SN+BAO background fit; no CDM; fixed baryon and neutrino densities",
        "budget": budget,
        "H0_km_s_Mpc_assumed": H0_PIVOT_KM_S_MPC,
        "Omega_b_h2_reference": OMEGA_B_H2_REFERENCE,
        "g_GeV_inv": G_GEV_INV,
        "h_GeV_inv": H_GEV_INV,
        "Omega_Theta0": OMEGA_THETA0,
        "Z_Theta": Z_THETA,
        "quartic_strength_lambda_Mpl2_over_H02": args.quartic_strength,
        "lambda_N": lambda_N,
        "neutrino_masses_eV": [0.06, 0.0, 0.0],
        "neff": 3.046,
        "SN_points": len(data.sn_z_hd),
        "BAO_points": len(data.bao_values),
        "redshift_grid_size": args.grid_size,
        "mass_ratio_interval": [args.mass_min, args.mass_max],
        "mass_grid_points": args.mass_grid,
        "best": best,
        "reference_mass": reference,
        "lcdm_saved_chi2_same_data": LCDM_SAVED_CHI2,
        "limitations": [
            "Exploratory fit to SN and BAO data already used in the project; not an independent test.",
            "Omega_b h^2 is an external standard-cosmology reference and H0=70 is assumed.",
            "The BAO scale c/(H0*r_d) is profiled freely; r_d is not predicted by this fit.",
            "The quartic strength is fixed within this mass profile; it is not fitted by this scan.",
            "The present R_Theta is a local clock-dust diagnostic, not global stability.",
            "No CMB spectra, perturbation growth, or galaxy dynamics are fitted here.",
        ],
    }
    with summary_path.open(output_mode, encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Budget: {budget}")
    print(f"Best: {best}")
    print(f"Previous LCDM chi2 on the same SN+BAO data: {LCDM_SAVED_CHI2:.3f}")
    print(f"Results: {csv_path}; {summary_path}")


if __name__ == "__main__":
    main()