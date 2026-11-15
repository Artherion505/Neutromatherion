"""Integrate stable-clock scalar modes with baryons and Thomson coupling.

Each R_Theta target uses a re-shot background and a standard CAMB opacity as an
external ionization history. Baryons are pressureless; recombination uses the
standard CAMB microphysics rather than a self-consistent finite-h calculation.
Massive-neutrino adiabatic initial multipoles use the ultrarelativistic leading
expansion, with masses restored in evolution.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import camb
import matplotlib.pyplot as plt
import numpy as np

from background_data_fit import (
    H0_PIVOT_KM_S_MPC,
    OMEGA_THETA_DIAGNOSTIC,
    _neutrino_parameters,
    _present_densities,
    scalar_clock_history,
)
from clock_instability_scan import MASS_RATIO, OMEGA_M, evaluate_present_mode
from flrw_coupled import (
    FLRWInitialConditions,
    background_quantities,
    photon_speed_ratio,
)
from flrw_fiducial import BOLTZMANN_GEV_K, TCMB_K
from neutromatherion_cmb import (
    MASSIVE_NEUTRINO_EV,
    N_EFF_THERMAL_MASSIVE_STATES,
    N_EFF_TOTAL,
    OMEGA_B_H2_REFERENCE,
    OPTICAL_DEPTH_REFERENCE,
    peebles_opacity_callback,
    standard_recombination_history_from_camb,
)
from flrw_perturbations import (
    clock_dust_local_characteristics,
    clock_kinetic_local_characteristics,
    coupled_radiation_adiabatic_initial_conditions,
    solve_coupled_scalar_mode,
)


R_TARGETS = (0.95, 0.80, 0.50)
G_FIXED = 0.0
G_LEGACY = 1e-40
H_FIXED = 1e-40
Z_THETA = 1.0
SCALE_FACTOR_INITIAL = 1e-7
K_OVER_H0 = 10.0
CURVATURE_AMPLITUDE = 1e-5
MOMENTUM_NODES = 24
MAXIMUM_ELL = 2
HISTORY_SAMPLES = 13
MAXIMUM_NONRADIATION_FRACTION = 1e-3
HISTORY_PREFIX = "stable_clock_theta_n_baryon_thomson_neutrino_histories"
ENERGY_DENSITY_PREFIX = "stable_clock_g0_baryon_thomson_neutrino_histories"


def build_standard_thomson_opacity(sample_count, scenario):
    """Build standard CAMB opacity on a matching H0/Omega_m/w_N background.

    CAMB's standard ionization/recombination remains an external microphysics
    history; this matches only its homogeneous expansion to the selected
    scalar-clock background. It is not finite-h recombination.
    """
    h0_reduced = H0_PIVOT_KM_S_MPC / 100.0
    present = _present_densities(H0_PIVOT_KM_S_MPC, scenario["parameters"])
    omega_massive_neutrino = (
        present["neutrinos"]["rho_massive_GeV4"]
        / present["rho_critical_GeV4"]
    )
    omega_cb = OMEGA_M - omega_massive_neutrino
    omega_c_h2 = omega_cb * h0_reduced**2 - OMEGA_B_H2_REFERENCE
    if omega_c_h2 <= 0.0:
        raise ValueError("The reference baryon density exceeds the pressureless matter budget.")
    camb_parameters = camb.CAMBparams()
    camb_parameters.set_cosmology(
        H0=H0_PIVOT_KM_S_MPC,
        ombh2=OMEGA_B_H2_REFERENCE,
        omch2=omega_c_h2,
        mnu=MASSIVE_NEUTRINO_EV,
        nnu=N_EFF_TOTAL,
        standard_neutrino_neff=N_EFF_THERMAL_MASSIVE_STATES,
        num_massive_neutrinos=1,
        TCMB=TCMB_K,
        tau=OPTICAL_DEPTH_REFERENCE,
    )
    camb_parameters.set_dark_energy_w_a(
        scenario["history"]["scale_factor"],
        scenario["history"]["w_N"],
        dark_energy_model="fluid",
    )
    camb_parameters.DarkEnergy.cs2 = 1.0
    camb_background = camb.get_background(camb_parameters)
    opacity_scales_descending = np.geomspace(
        1.0, SCALE_FACTOR_INITIAL, max(501, 12 * sample_count)
    )
    opacity_redshifts = 1.0 / opacity_scales_descending - 1.0
    recombination = standard_recombination_history_from_camb(
        camb_background, opacity_redshifts
    )
    history_redshifts = 1.0 / scenario["history"]["scale_factor"] - 1.0
    hubble_camb = np.asarray(
        camb_background.hubble_parameter(history_redshifts), dtype=float
    )
    hubble_model = H0_PIVOT_KM_S_MPC * scenario["history"]["H_over_H0"]
    max_hubble_mismatch = float(
        np.max(np.abs(hubble_camb / hubble_model - 1.0))
    )
    opacity_history = {
        "scale_factor": recombination["scale_factor"][::-1],
        "opacity_standard_GeV": recombination["opacity_GeV"][::-1],
    }
    opacity_callback = peebles_opacity_callback(opacity_history)
    omega_baryon = OMEGA_B_H2_REFERENCE / h0_reduced**2
    baryon_fraction = omega_baryon / omega_cb
    if not 0.0 < baryon_fraction < 1.0:
        raise ValueError("The CAMB baryon fraction is inconsistent with Omega_m.")
    return opacity_callback, baryon_fraction, max_hubble_mismatch


def _phase_space_templates(parameters, field_initial, momentum_nodes, maximum_ell):
    """Create Planck/Fermi-Dirac quadratures with matched particle weights."""
    legendre_nodes, legendre_weights = np.polynomial.legendre.leggauss(momentum_nodes)
    q_over_temperature = 20.0 * (legendre_nodes + 1.0)
    quadrature_over_temperature = 20.0 * legendre_weights
    temperature_gamma = BOLTZMANN_GEV_K * TCMB_K
    temperature_neutrino = parameters.T_nu0_GeV
    photon_distribution = 1.0 / np.expm1(q_over_temperature)
    neutrino_fd = 1.0 / (np.exp(q_over_temperature) + 1.0)
    multipole_shape = (momentum_nodes, maximum_ell + 1)

    photon_state = {
        "comoving_momenta_GeV": q_over_temperature * temperature_gamma,
        "comoving_quadrature_weights_GeV": quadrature_over_temperature
        * temperature_gamma,
        "background_distribution": photon_distribution,
        "distribution_radial_gradient": (
            -photon_distribution * (1.0 + photon_distribution) / temperature_gamma
        ),
        "intensity_multipoles": np.zeros(multipole_shape, dtype=complex),
        "polarization_multipoles": np.zeros(multipole_shape, dtype=complex),
        "degeneracy": 2.0,
    }
    neutrino_template = {
        "comoving_momenta_GeV": q_over_temperature * temperature_neutrino,
        "comoving_quadrature_weights_GeV": quadrature_over_temperature
        * temperature_neutrino,
        "background_distribution": 2.0 * neutrino_fd,
        "distribution_radial_gradient": (
            -2.0 * neutrino_fd * (1.0 - neutrino_fd) / temperature_neutrino
        ),
        "distribution_multipoles": np.zeros(multipole_shape, dtype=complex),
    }
    neutrino_states = [
        dict(neutrino_template, degeneracy=1.0)
        for _ in parameters.neutrino_masses_GeV
    ]
    extra_massless_weight = parameters.N_eff - len(parameters.neutrino_masses_GeV)
    if extra_massless_weight > 0.0:
        neutrino_states.append(
            dict(neutrino_template, degeneracy=extra_massless_weight)
        )
    return photon_state, neutrino_states


def _state_block(solution, layout, name):
    start, stop, shape = layout[name]
    return solution.y[start:stop].reshape((*shape, solution.t.size))


def _standard_camb_opacity(sample_count):
    camb_parameters, _ = build_camb_parameters(
        lmax=100, history_points=max(301, 8 * sample_count)
    )
    camb_background = camb.get_background(camb_parameters)
    scales_descending = np.geomspace(1.0, SCALE_FACTOR_INITIAL, max(501, 12 * sample_count))
    redshifts_ascending = 1.0 / scales_descending - 1.0
    recombination = standard_recombination_history_from_camb(
        camb_background, redshifts_ascending
    )
    opacity_history = {
        "scale_factor": recombination["scale_factor"][::-1],
        "opacity_standard_GeV": recombination["opacity_GeV"][::-1],
    }
    hubble_parameter = H0_PIVOT_KM_S_MPC / 100.0
    omega_baryon = camb_parameters.ombh2 / hubble_parameter**2
    provisional = _neutrino_parameters(g_GeV_inv=G_FIXED, h_GeV_inv=H_FIXED)
    present = _present_densities(H0_PIVOT_KM_S_MPC, provisional)
    omega_massive_neutrino = (
        present["neutrinos"]["rho_massive_GeV4"]
        / present["rho_critical_GeV4"]
    )
    omega_cold_plus_baryon = OMEGA_M - omega_massive_neutrino
    baryon_fraction = omega_baryon / omega_cold_plus_baryon
    if not 0.0 < baryon_fraction < 1.0:
        raise ValueError("CAMB baryon fraction is inconsistent with the fitted matter density.")
    return peebles_opacity_callback(opacity_history), baryon_fraction


def _integrated_brightness(momenta, weights, distribution, monopoles, scale, mass, degeneracy):
    momenta = np.asarray(momenta, dtype=float)
    weights = np.asarray(weights, dtype=float)
    distribution = np.asarray(distribution, dtype=float)
    monopoles = np.asarray(monopoles, dtype=complex)
    if (
        momenta.ndim != 1
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or monopoles.shape != momenta.shape
    ):
        raise ValueError("Brightness projection arrays must match the momentum grid.")
    physical_momentum = momenta / scale
    energy = np.hypot(physical_momentum, mass)
    measure = degeneracy / (2.0 * np.pi**2) * weights * momenta**2 / scale**3
    background_density = np.sum(measure * energy * distribution)
    perturbation_density = np.sum(measure * energy * monopoles)
    return background_density, perturbation_density


def _scenario_inputs(
    r_target, sample_count, maximum_ell, *,
    g_GeV_inv=G_FIXED, h_GeV_inv=H_FIXED,
):
    provisional = _neutrino_parameters(g_GeV_inv=g_GeV_inv, h_GeV_inv=h_GeV_inv)
    present = _present_densities(H0_PIVOT_KM_S_MPC, provisional)
    h0_gev = present["H0_GeV"]
    parameters = _neutrino_parameters(
        m_phi_GeV=MASS_RATIO * h0_gev,
        g_GeV_inv=g_GeV_inv,
        h_GeV_inv=h_GeV_inv,
    )
    present = _present_densities(H0_PIVOT_KM_S_MPC, parameters)
    critical_density = present["rho_critical_GeV4"]
    critical_clock_fraction = evaluate_present_mode(
        g_GeV_inv=g_GeV_inv,
        h_GeV_inv=h_GeV_inv,
        omega_theta0=OMEGA_THETA_DIAGNOSTIC,
        Z_theta=Z_THETA,
        omega_m=OMEGA_M,
        mass_ratio=MASS_RATIO,
    )["critical_Omega_Theta0"]
    omega_theta0 = critical_clock_fraction / r_target
    scale_factors = np.geomspace(SCALE_FACTOR_INITIAL, 1.0, sample_count)
    history = scalar_clock_history(
        scale_factors.copy(),
        H0_PIVOT_KM_S_MPC,
        OMEGA_M,
        MASS_RATIO,
        g_GeV_inv=g_GeV_inv,
        h_GeV_inv=h_GeV_inv,
        omega_theta0=omega_theta0,
        Z_theta=Z_THETA,
    )
    field_initial = float(history["N_GeV"][0])
    field_initial_rate = float(history["Ndot_GeV2"][0])
    field_today_initial = float(history["N_initial_GeV"])
    omega_cb = OMEGA_M * critical_density - present["neutrinos"]["rho_massive_GeV4"]
    matter_density_initial = omega_cb / (
        SCALE_FACTOR_INITIAL**3
        * (1.0 + parameters.eta_GeV_inv * field_today_initial)
    )
    gamma_speed_initial = photon_speed_ratio(field_initial, parameters)
    gamma_speed_today = photon_speed_ratio(field_today_initial, parameters)
    photon_density_initial = (
        present["rho_gamma_GeV4"]
        * gamma_speed_initial
        / gamma_speed_today
        / SCALE_FACTOR_INITIAL**4
    )
    theta_dot_initial = (
        np.sqrt(2.0 * omega_theta0 * critical_density / parameters.Z_theta)
        / SCALE_FACTOR_INITIAL**3
    )
    initial = FLRWInitialConditions(
        N_GeV=field_initial,
        Ndot_GeV2=field_initial_rate,
        rho_m_bare_i_GeV4=matter_density_initial,
        rho_gamma_i_GeV4=photon_density_initial,
        Theta_dot_i_GeV2=theta_dot_initial,
        Theta_i_GeV=0.0,
        scale_factor_i=SCALE_FACTOR_INITIAL,
    )
    massless_initial_parameters = replace(
        parameters, neutrino_masses_GeV=(0.0, 0.0, 0.0)
    )
    photon_state, neutrino_states = _phase_space_templates(
        parameters, field_initial, MOMENTUM_NODES, maximum_ell
    )
    return {
        "parameters": parameters,
        "massless_initial_parameters": massless_initial_parameters,
        "Mpl_GeV": parameters.Mpl_GeV,
        "present": present,
        "critical_density": critical_density,
        "omega_theta0": omega_theta0,
        "history": history,
        "initial": initial,
        "photon_state": photon_state,
        "neutrino_states": neutrino_states,
    }


def integrate_scenario(
    r_target, *, sample_count=HISTORY_SAMPLES, maximum_ell=MAXIMUM_ELL,
    k_over_h0=K_OVER_H0, opacity_history=None, baryon_fraction=0.0,
    scenario_inputs=None, opacity_hubble_mismatch=0.0,
    rtol=2e-5, atol=1e-7, max_step=0.3,
):
    scenario = (
        _scenario_inputs(r_target, sample_count, maximum_ell)
        if scenario_inputs is None else scenario_inputs
    )
    parameters = scenario["parameters"]
    initial = scenario["initial"]
    history = scenario["history"]
    photon_state = scenario["photon_state"]
    neutrino_states = scenario["neutrino_states"]
    massless_background = background_quantities(
        0.0,
        [initial.N_GeV, initial.Ndot_GeV2, initial.Theta_i_GeV, initial.t_i_GeVinv],
        scenario["massless_initial_parameters"],
        initial,
    )
    massive_background = background_quantities(
        0.0,
        [initial.N_GeV, initial.Ndot_GeV2, initial.Theta_i_GeV, initial.t_i_GeVinv],
        parameters,
        initial,
    )
    initial_hubble_mismatch = (
        massive_background["H_GeV"] / massless_background["H_GeV"] - 1.0
    )
    radiation_density = (
        massless_background["rho_gamma_GeV4"]
        + massless_background["rho_neutrino_GeV4"]
    )
    nonradiation_fraction = (
        massless_background["rho_total_GeV4"] - radiation_density
    ) / radiation_density
    wavenumber = float(k_over_h0 * scenario["present"]["H0_GeV"])
    initial_data = coupled_radiation_adiabatic_initial_conditions(
        wavenumber,
        scenario["massless_initial_parameters"],
        initial,
        photon_state,
        neutrino_phase_space=neutrino_states,
        curvature_perturbation=CURVATURE_AMPLITUDE,
        photon_tight_coupling=baryon_fraction > 0.0,
        opacity_per_conformal_time=opacity_history,
        maximum_nonradiation_fraction=MAXIMUM_NONRADIATION_FRACTION,
    )
    if not np.isclose(initial_data["k_over_conformal_hubble"], wavenumber / (SCALE_FACTOR_INITIAL * massless_background["H_GeV"]), rtol=1e-9):
        raise RuntimeError("The regular initial mode and the integrated mode use different Hc.")

    final_log_a = float(np.log(1.0 / SCALE_FACTOR_INITIAL))
    t_eval = np.linspace(0.0, final_log_a, sample_count)
    result = solve_coupled_scalar_mode(
        wavenumber,
        parameters,
        initial,
        (0.0, final_log_a),
        initial_data["initial_perturbations"],
        initial_data["photon_phase_space"],
        neutrino_phase_space=initial_data["neutrino_phase_space"],
        method="BDF" if baryon_fraction > 0.0 else "DOP853",
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        t_eval=t_eval,
        baryon_fraction=baryon_fraction,
        opacity_per_conformal_time=opacity_history,
        normalize_state=True,
        perturbation_amplitude_scale=abs(CURVATURE_AMPLITUDE),
        return_metric_history=True,
    )
    solution = result["solution"]
    if not solution.success:
        raise RuntimeError(f"R_Theta={r_target:g} integration failed: {solution.message}")

    layout = result["state_layout"]
    background_state = _state_block(solution, layout, "background")
    delta_m = _state_block(solution, layout, "delta_m").reshape(-1)
    delta_n = _state_block(solution, layout, "delta_N_GeV").reshape(-1)
    delta_theta = _state_block(solution, layout, "delta_Theta_GeV").reshape(-1)
    photon_multipoles = _state_block(solution, layout, "photon_intensity_multipoles")
    neutrino_multipoles = [
        _state_block(solution, layout, f"neutrino_{index}_multipoles")
        for index in range(len(initial_data["neutrino_phase_space"]))
    ]
    baryon_delta = _state_block(
        solution, layout, "baryon_density_contrast"
    ).reshape(-1) if baryon_fraction > 0.0 else np.zeros_like(delta_m)
    baryon_velocity = _state_block(
        solution, layout, "baryon_velocity_projection"
    ).reshape(-1) if baryon_fraction > 0.0 else np.zeros_like(delta_m)
    scale_factors = result["scale_factor"]
    mode_diagnostic_indices = set(
        np.linspace(
            0, sample_count - 1, min(5, sample_count), dtype=int
        ).tolist()
    )
    rows = []
    for index, (log_scale, scale_factor) in enumerate(zip(solution.t, scale_factors)):
        state = np.real(background_state[:, index])
        background = background_quantities(
            float(log_scale), state, parameters, initial
        )
        photon_density, photon_perturbation = _integrated_brightness(
            photon_state["comoving_momenta_GeV"],
            photon_state["comoving_quadrature_weights_GeV"],
            photon_state["background_distribution"],
            photon_multipoles[:, 0, index],
            scale_factor,
            0.0,
            photon_state.get("degeneracy", 2.0),
        )
        neutrino_density = 0.0
        neutrino_perturbation = 0.0j
        for neutrino_mass, state_template, multipoles in zip(
            parameters.neutrino_masses_GeV + (0.0,),
            initial_data["neutrino_phase_space"],
            neutrino_multipoles,
        ):
            density, perturbation = _integrated_brightness(
                state_template["comoving_momenta_GeV"],
                state_template["comoving_quadrature_weights_GeV"],
                state_template["background_distribution"],
                multipoles[:, 0, index],
                scale_factor,
                neutrino_mass,
                state_template.get("degeneracy", 1.0),
            )
            neutrino_density += density
            neutrino_perturbation += perturbation
        theta_dot = background["Theta_dot_GeV2"]
        theta_energy = background["rho_theta_GeV4"]
        bare_matter = background["rho_m_bare_GeV4"]
        field_value = float(state[0])
        a_m = 1.0 + parameters.eta_GeV_inv * field_value
        rho_m_effective = background["rho_m_GeV4"]
        rho_baryon_bare = baryon_fraction * bare_matter
        rho_cdm_bare = (1.0 - baryon_fraction) * bare_matter
        delta_rho_baryons = (
            a_m * rho_baryon_bare * baryon_delta[index]
            + parameters.eta_GeV_inv * rho_baryon_bare * delta_n[index]
        )
        delta_rho_cdm = (
            a_m * rho_cdm_bare * delta_m[index]
            + parameters.eta_GeV_inv * rho_cdm_bare * delta_n[index]
        )
        opacity = (
            float(opacity_history(solution.t[index], background))
            if opacity_history is not None else 0.0
        )
        local = clock_dust_local_characteristics(
            field_value, bare_matter, theta_dot, parameters
        )
        kinetic_growth_per_k = np.nan
        kinetic_growth_over_h = np.nan
        kinetic_matrix_dimension = 0
        if index in mode_diagnostic_indices:
            kinetic_mode = clock_kinetic_local_characteristics(
                field_value,
                bare_matter,
                theta_dot,
                parameters,
                photon_phase_space=initial_data["photon_phase_space"],
                neutrino_phase_space=initial_data["neutrino_phase_space"],
                scale_factor=scale_factor,
                maximum_ell=maximum_ell,
            )
            kinetic_growth_per_k = kinetic_mode["growth_rate_per_k"]
            kinetic_growth_over_h = (
                wavenumber
                / (scale_factor * background["H_GeV"])
                * kinetic_growth_per_k
            )
            kinetic_matrix_dimension = kinetic_mode["generator_per_k"].shape[0]
        rows.append(
            {
                "R_target": r_target,
                "g_GeV_inv": parameters.g_GeV_inv,
                "h_GeV_inv": parameters.h_GeV_inv,
                "Omega_Theta0": scenario["omega_theta0"],
                "curvature_perturbation": CURVATURE_AMPLITUDE,
                "perturbation_amplitude_scale": abs(CURVATURE_AMPLITUDE),
                "solver_rtol": rtol,
                "solver_atol_normalized": atol,
                "solver_max_step_log_a": max_step,
                "maximum_ell": maximum_ell,
                "momentum_nodes": MOMENTUM_NODES,
                "scale_factor": scale_factor,
                "redshift": 1.0 / scale_factor - 1.0,
                "H_over_H0": background["H_GeV"] / scenario["present"]["H0_GeV"],
                "N_GeV": field_value,
                "Theta_GeV": state[2],
                "Theta_dot_GeV2": theta_dot,
                "rho_N_fraction": background["rho_N_GeV4"] / background["rho_total_GeV4"],
                "rho_Theta_fraction": theta_energy / background["rho_total_GeV4"],
                "rho_dust_fraction": rho_m_effective / background["rho_total_GeV4"],
                "baryon_fraction_of_pressureless_matter": baryon_fraction,
                "rho_baryon_fraction": a_m * rho_baryon_bare / background["rho_total_GeV4"],
                "rho_cdm_fraction": a_m * rho_cdm_bare / background["rho_total_GeV4"],
                "rho_photon_fraction": background["rho_gamma_GeV4"] / background["rho_total_GeV4"],
                "rho_neutrino_fraction": background["rho_neutrino_GeV4"] / background["rho_total_GeV4"],
                "scalar_source_matter_GeV3": background["scalar_source_matter_GeV3"],
                "scalar_source_photon_GeV3": background["scalar_source_photon_GeV3"],
                "scalar_source_neutrino_GeV3": background["scalar_source_neutrino_GeV3"],
                "scalar_source_total_GeV3": background["scalar_source_total_GeV3"],
                "delta_N_GeV": delta_n[index],
                "delta_Theta_GeV": delta_theta[index],
                "delta_m_number_contrast": delta_m[index],
                "delta_cdm_number_contrast": delta_m[index],
                "delta_baryon_number_contrast": baryon_delta[index],
                "baryon_velocity_projection": baryon_velocity[index],
                "delta_rho_dust_fractional": (
                    delta_rho_cdm + delta_rho_baryons
                ) / rho_m_effective,
                "delta_rho_cdm_fractional": delta_rho_cdm / (
                    a_m * rho_cdm_bare
                ) if rho_cdm_bare > 0.0 else 0.0j,
                "delta_rho_baryon_fractional": delta_rho_baryons / (
                    a_m * rho_baryon_bare
                ) if rho_baryon_bare > 0.0 else 0.0j,
                "photon_brightness_monopole_fractional": photon_perturbation / photon_density,
                "neutrino_brightness_monopole_fractional": neutrino_perturbation / neutrino_density,
                "Phi": result["metric_history"]["phi"][index],
                "Psi": result["metric_history"]["psi"][index],
                "R_Theta_clock_dust": local["critical_density_ratio"],
                "clock_dust_speed_squared": local["clock_speed_squared"],
                "local_kinetic_growth_per_k_tau": kinetic_growth_per_k,
                "local_kinetic_growth_over_H": kinetic_growth_over_h,
                "local_kinetic_matrix_dimension": kinetic_matrix_dimension,
                "local_kinetic_diagnostic_scope": (
                    "high_k_collisionless_principal_symbol_sampled"
                ),
                "thomson_opacity_per_conformal_time_GeV": opacity,
                "thomson_opacity_over_Hc": opacity / (
                    scale_factor * background["H_GeV"]
                ),
                "external_CAMB_opacity_H_fractional_mismatch": opacity_hubble_mismatch,
                "initial_nonradiation_fraction": nonradiation_fraction,
                "initial_nonradiation_fraction_limit": MAXIMUM_NONRADIATION_FRACTION,
                "initial_massless_to_massive_H_mismatch": initial_hubble_mismatch,
                "k_over_H0": k_over_h0,
                "photon_transport": (
                    "Thomson_coupled_finite_h_standard_external_CAMB_opacity"
                    if baryon_fraction > 0.0 else "collisionless_free_streaming"
                ),
                "photon_collision_model": (
                    "CAMB_standard_opacity_fixed_xe_finite_h_kernel"
                    if baryon_fraction > 0.0 else "collisionless_free_streaming"
                ),
                "neutrino_initial_condition": "massless_relativistic_leading_adiabatic",
            }
        )
    return {
        "R_target": r_target,
        "omega_theta0": scenario["omega_theta0"],
        "k_over_h0": k_over_h0,
        "Mpl_GeV": parameters.Mpl_GeV,
        "present": scenario["present"],
        "initial_nonradiation_fraction": nonradiation_fraction,
        "initial_massless_to_massive_H_mismatch": initial_hubble_mismatch,
        "initial_data": initial_data,
        "baryon_fraction": baryon_fraction,
        "external_CAMB_opacity_H_fractional_mismatch": opacity_hubble_mismatch,
        "result": result,
        "rows": rows,
    }


def run_all_scenarios(
    *, sample_count=HISTORY_SAMPLES, maximum_ell=MAXIMUM_ELL,
    rtol=2e-5, atol=1e-7, max_step=0.3,
    g_GeV_inv=G_FIXED, h_GeV_inv=H_FIXED, output_prefix=None,
):
    if output_prefix is None:
        if g_GeV_inv == G_FIXED and h_GeV_inv == H_FIXED:
            output_prefix = ENERGY_DENSITY_PREFIX
        elif g_GeV_inv == G_LEGACY and h_GeV_inv == H_FIXED:
            output_prefix = HISTORY_PREFIX
        else:
            raise ValueError("An output prefix is required for custom couplings.")
    scenarios = []
    for target in R_TARGETS:
        print(f"Integrating R_Theta target={target:.2f}...", flush=True)
        background_inputs = _scenario_inputs(
            target, sample_count, maximum_ell,
            g_GeV_inv=g_GeV_inv, h_GeV_inv=h_GeV_inv,
        )
        opacity_callback, baryon_fraction, opacity_hubble_mismatch = (
            build_standard_thomson_opacity(sample_count, background_inputs)
        )
        scenarios.append(
            integrate_scenario(
                target,
                sample_count=sample_count,
                maximum_ell=maximum_ell,
                opacity_history=opacity_callback,
                baryon_fraction=baryon_fraction,
                scenario_inputs=background_inputs,
                opacity_hubble_mismatch=opacity_hubble_mismatch,
                rtol=rtol,
                atol=atol,
                max_step=max_step,
            )
        )
    output_rows = [row for scenario in scenarios for row in scenario["rows"]]
    output_path = Path(f"{output_prefix}.csv")
    fields = tuple(output_rows[0])
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in output_rows:
            writer.writerow({key: value.item() if isinstance(value, np.generic) else value for key, value in row.items()})

    figure, axes = plt.subplots(
        4, 3, figsize=(15, 14), sharex=True, constrained_layout=False
    )
    figure.subplots_adjust(left=0.07, right=0.99, bottom=0.07, top=0.92,
                           hspace=0.34, wspace=0.27)
    field_colors = {"N": "#1768ac", "Theta": "#d1495b"}
    density_colors = {
        "dust": "#1768ac", "baryons": "#4e79a7", "CDM": "#1f4e79",
        "photons": "#f28e2b", "neutrinos": "#2a9d8f",
        "N": "#d1495b", "Theta": "#7b2cbf",
    }
    perturbation_colors = {
        "CDM": "#1768ac", "baryons": "#4e79a7", "photons": "#f28e2b",
        "neutrinos": "#2a9d8f",
        "N": "#d1495b", "Theta": "#7b2cbf",
    }
    density_styles = {
        "dust": "-", "baryons": "--", "CDM": "-.", "photons": ":",
        "neutrinos": (0, (5, 1, 1, 1)), "N": "-.",
        "Theta": (0, (3, 1, 1, 1)),
    }
    for row_index, scenario in enumerate(scenarios):
        target = scenario["R_target"]
        rows = scenario["rows"]
        a = np.asarray([row["scale_factor"] for row in rows])
        axes[row_index, 0].set_title(f"R_Theta(today) = {target:.2f}", loc="left")
        axes[row_index, 0].plot(
            a, np.real([row["N_GeV"] for row in rows]) / scenario["Mpl_GeV"],
            color=field_colors["N"], label="N/Mpl",
        )
        axes[row_index, 0].plot(
            a, np.real([row["Theta_GeV"] for row in rows]) / scenario["Mpl_GeV"],
            color=field_colors["Theta"], linestyle="--", label="Theta/Mpl",
        )
        for key, label in (
            ("rho_dust_fraction", "dust"),
            ("rho_baryon_fraction", "baryons"),
            ("rho_cdm_fraction", "CDM"),
            ("rho_photon_fraction", "photons"),
            ("rho_neutrino_fraction", "neutrinos"),
            ("rho_N_fraction", "N"),
            ("rho_Theta_fraction", "Theta"),
        ):
            values = np.real([row[key] for row in rows])
            axes[row_index, 1].plot(
                a, np.maximum(values, 1e-30), color=density_colors[label],
                linestyle=density_styles[label], label=label,
            )
        perturbations = (
            ("delta_rho_cdm_fractional", "CDM"),
            ("delta_rho_baryon_fractional", "baryons"),
            ("photon_brightness_monopole_fractional", "photons"),
            ("neutrino_brightness_monopole_fractional", "neutrinos"),
            ("delta_N_GeV", "N"),
            ("delta_Theta_GeV", "Theta"),
        )
        for key, label in perturbations:
            values = np.real([row[key] for row in rows])
            if key == "delta_N_GeV":
                values = values / scenario["Mpl_GeV"]
            elif key == "delta_Theta_GeV":
                values = values / scenario["Mpl_GeV"]
            axes[row_index, 2].plot(
                a, values, color=perturbation_colors[label],
                linestyle=density_styles[label], label=label,
            )
        axes[3, 0].plot(
            a,
            np.real([row["local_kinetic_growth_over_H"] for row in rows]),
            marker="o",
            label=f"R={target:.2f}",
        )
        axes[3, 1].plot(
            a,
            np.real([row["clock_dust_speed_squared"] for row in rows]),
            label=f"R={target:.2f}",
        )
        axes[3, 2].plot(
            a,
            np.maximum([row["thomson_opacity_over_Hc"] for row in rows], 1e-30),
            label=f"R={target:.2f}",
        )
        for axis in axes[row_index]:
            axis.set_xscale("log")
            axis.grid(True, which="both", alpha=0.2)
        axes[row_index, 1].set_yscale("log")
    for row_index in range(3):
        axes[row_index, 0].set_ylabel("Background fields / Mpl")
        axes[row_index, 1].set_ylabel("Density fractions")
        axes[row_index, 2].set_ylabel("Perturbations (dimensionless)")
    axes[3, 0].set_ylabel("Sampled local kinetic Gamma/H")
    axes[3, 1].set_ylabel("Clock-dust c^2")
    axes[3, 2].set_ylabel("Thomson opacity/Hc")
    for axis in axes[-1]:
        axis.set_xlabel("Scale factor a")
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[0, 1].legend(fontsize=7, ncol=2)
    axes[0, 2].legend(fontsize=7, ncol=2)
    axes[3, 0].legend()
    axes[3, 1].legend()
    axes[3, 2].legend()
    axes[3, 0].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[3, 1].axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axes[3, 1].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes[3, 2].set_yscale("log")
    figure.suptitle(
        "Coupled N, Theta, baryons, CDM, photons and neutrinos\n"
        f"g={g_GeV_inv:g}, h={h_GeV_inv:g} GeV^-1; k/H0=10; "
        "Thomson evolution and sampled high-k modes"
    )
    figure_path = Path(f"{output_prefix}.png")
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    for scenario in scenarios:
        print(
            f"Rtarget={scenario['R_target']:.2f}: Omega_Theta0={scenario['omega_theta0']:.6g}, "
            f"initial non-radiation/radiation={scenario['initial_nonradiation_fraction']:.6g}, "
            f"initial massive-neutrino H mismatch={scenario['initial_massless_to_massive_H_mismatch']:.6g}, "
            f"integrator success={scenario['result']['solution'].success}"
        )
    print(f"Histories: {output_path}")
    print(f"Figure: {figure_path}")
    print(f"Couplings: g={g_GeV_inv:g}, h={h_GeV_inv:g} GeV^-1")
    print(f"Baryon fraction of pressureless matter: {baryon_fraction:.6g}")
    print(f"Solver tolerances: rtol={rtol:g}, atol={atol:g}, max_step={max_step:g} in ln(a).")
    print("Thomson opacity: target-specific standard CAMB ionization history; finite-h recombination is not self-consistent.")
    print("Eigenvalues are sampled high-k collisionless kinetic principal symbols; they omit Thomson damping, gravity, expansion and lower-order terms.")
    print("Recombination and reionization are not self-consistently recalculated in these three backgrounds.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=HISTORY_SAMPLES)
    parser.add_argument("--maximum-ell", type=int, default=MAXIMUM_ELL)
    parser.add_argument("--rtol", type=float, default=2e-5)
    parser.add_argument("--atol", type=float, default=1e-7)
    parser.add_argument("--max-step", type=float, default=0.3)
    parser.add_argument("--g-gev-inv", type=float, default=G_FIXED)
    parser.add_argument("--h-gev-inv", type=float, default=H_FIXED)
    parser.add_argument("--output-prefix", default=None)
    args = parser.parse_args()
    run_all_scenarios(
        sample_count=args.samples,
        maximum_ell=args.maximum_ell,
        rtol=args.rtol,
        atol=args.atol,
        max_step=args.max_step,
        g_GeV_inv=args.g_gev_inv,
        h_GeV_inv=args.h_gev_inv,
        output_prefix=args.output_prefix,
    )


if __name__ == "__main__":
    main()
