"""One-at-a-time present-day clock/dust principal-mode parameter scans."""

import argparse
import csv
from pathlib import Path

import numpy as np

from background_data_fit import (
    COUPLING_G_GEV_INV,
    COUPLING_H_GEV_INV,
    H0_PIVOT_KM_S_MPC,
    OMEGA_THETA_DIAGNOSTIC,
    _neutrino_parameters,
    _present_densities,
    scalar_clock_history,
)
from flrw_perturbations import clock_dust_local_characteristics


OMEGA_M = 0.302962
MASS_RATIO = 0.858489

SCAN_VALUES = {
    "g_GeV_inv": np.asarray((-2.0, -1.0, 0.0, 0.5, 1.0, 2.0))
    * COUPLING_G_GEV_INV,
    "h_GeV_inv": np.asarray((0.0, 0.5, 1.0, 1.5, 2.0))
    * COUPLING_H_GEV_INV,
    "Z_theta": np.asarray((1e-2, 1e-1, 1.0, 10.0, 100.0)),
    "omega_theta0": np.asarray((1e-30, 1e-24, 1e-22, 1.7e-22, 3e-22, 1e-20)),
    "mass_ratio": np.asarray((0.2, 0.5, MASS_RATIO, 1.2, 2.0)),
}

SCAN_LABELS = {
    "g_GeV_inv": ("g", "GeV^-1"),
    "h_GeV_inv": ("h", "GeV^-1"),
    "Z_theta": ("Z_theta", "dimensionless"),
    "omega_theta0": ("Omega_Theta0", "dimensionless"),
    "mass_ratio": ("m_phi/H0", "dimensionless"),
}


def evaluate_present_mode(**overrides):
    """Re-shoot one background and evaluate its local clock/dust symbol.

    H0, Omega_m and all parameters not overridden are held at the stored
    expansion-fit reference. This does not refit the SN+BAO likelihood.
    Omega_Theta0 is held fixed during a Z_theta scan, so changing Z_theta
    only re-normalizes Theta_dot while preserving the clock energy density.
    """
    g = overrides.get("g_GeV_inv", COUPLING_G_GEV_INV)
    h = overrides.get("h_GeV_inv", COUPLING_H_GEV_INV)
    z_theta = overrides.get("Z_theta", 1.0)
    omega_theta0 = overrides.get("omega_theta0", OMEGA_THETA_DIAGNOSTIC)
    mass_ratio = overrides.get("mass_ratio", MASS_RATIO)
    omega_m = overrides.get("omega_m", OMEGA_M)
    lambda_N = overrides.get("lambda_N", 0.0)

    parameters = _neutrino_parameters(
        g_GeV_inv=g,
        h_GeV_inv=h,
        Z_theta=z_theta,
        lambda_N=lambda_N,
    )
    present = _present_densities(H0_PIVOT_KM_S_MPC, parameters)
    parameters = _neutrino_parameters(
        m_phi_GeV=mass_ratio * present["H0_GeV"],
        g_GeV_inv=g,
        h_GeV_inv=h,
        Z_theta=z_theta,
        lambda_N=lambda_N,
    )
    present = _present_densities(H0_PIVOT_KM_S_MPC, parameters)
    history = scalar_clock_history(
        np.asarray((1e-8, 1.0)),
        H0_PIVOT_KM_S_MPC,
        omega_m,
        mass_ratio,
        g_GeV_inv=g,
        h_GeV_inv=h,
        omega_theta0=omega_theta0,
        Z_theta=z_theta,
        lambda_N=lambda_N,
    )

    critical_density = present["rho_critical_GeV4"]
    bare_matter_today = (
        omega_m * critical_density
        - present["neutrinos"]["rho_massive_GeV4"]
    ) / (1.0 + parameters.eta_GeV_inv * history["N_initial_GeV"])
    theta_dot_today = np.sqrt(
        2.0 * omega_theta0 * critical_density / z_theta
    )
    characteristics = clock_dust_local_characteristics(
        history["N_GeV"][-1],
        bare_matter_today,
        theta_dot_today,
        parameters,
    )
    return {
        "N_today_GeV": float(history["N_GeV"][-1]),
        "H_over_H0_today": float(history["H_over_H0"][-1]),
        "clock_speed_squared": characteristics["clock_speed_squared"],
        "growth_per_k_tau": characteristics["growth_rate_per_k"],
        "critical_Omega_Theta0": (
            characteristics["critical_clock_energy_density_GeV4"]
            / critical_density
        ),
        "clock_gradient_stable": characteristics["clock_gradient_stable"],
    }


def parameter_scan_rows():
    """Return the one-factor scan rows and their local stability diagnostics."""
    rows = []
    defaults = {
        "g_GeV_inv": COUPLING_G_GEV_INV,
        "h_GeV_inv": COUPLING_H_GEV_INV,
        "Z_theta": 1.0,
        "omega_theta0": OMEGA_THETA_DIAGNOSTIC,
        "mass_ratio": MASS_RATIO,
    }
    for parameter, values in SCAN_VALUES.items():
        label, units = SCAN_LABELS[parameter]
        for value in values:
            settings = dict(defaults)
            settings[parameter] = float(value)
            result = evaluate_present_mode(**settings)
            if not np.isclose(result["H_over_H0_today"], 1.0, rtol=0.0, atol=2e-6):
                raise RuntimeError(
                    f"H0 shooting failed for {parameter}={value}: "
                    f"H/H0={result['H_over_H0_today']}"
                )
            rows.append(
                {
                    "parameter": label,
                    "value": float(value),
                    "units": units,
                    **result,
                }
            )
    return rows


def write_csv(rows, output_path):
    fields = (
        "parameter",
        "value",
        "units",
        "N_today_GeV",
        "H_over_H0_today",
        "clock_speed_squared",
        "growth_per_k_tau",
        "critical_Omega_Theta0",
        "clock_gradient_stable",
    )
    with Path(output_path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default="clock_instability_sweep.csv",
        help="Output path for all scan points.",
    )
    args = parser.parse_args()
    rows = parameter_scan_rows()
    write_csv(rows, args.csv)
    print("One-factor present-day clock/dust principal-mode scan")
    print("H0=70, Omega_m=0.302962; re-shot backgrounds; no SN+BAO refit")
    print("parameter,value,clock_speed_squared,growth_per_k_tau,critical_Omega_Theta0")
    for row in rows:
        print(
            f"{row['parameter']},{row['value']:.8g},"
            f"{row['clock_speed_squared']:.9g},{row['growth_per_k_tau']:.9g},"
            f"{row['critical_Omega_Theta0']:.9g}"
        )
    print(f"Full scan written to {args.csv}")


if __name__ == "__main__":
    main()