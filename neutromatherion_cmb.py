"""Conditional CMB predictions for the decoupled canonical-scalar limit.

The scalar background is taken from the Pantheon+/DESI best-fit branch, with
g=h=0 for this calculation. CAMB evolves its linear perturbations as a fluid
with the exact tabulated w(a) and rest-frame sound speed squared equal to one.
This does not include the finite photon-clock interaction or its perturbations.
"""

from collections.abc import Mapping
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from background_data_fit import (
    _neutrino_parameters,
    _present_densities,
    scalar_clock_history,
)
from flrw_perturbations import (
    ELECTRON_MASS_GEV,
    THOMSON_CROSS_SECTION_GEV_INV2,
    finite_h_thomson_opacity_per_conformal_time,
    standard_thomson_opacity_per_conformal_time,
)
from planck_tt_check import load_planck_tt


H0_KM_S_MPC = 67.4
OMEGA_M_BEST_FIT = 0.302962
SCALAR_MASS_RATIO_BEST_FIT = 0.858489
OMEGA_B_H2_REFERENCE = 0.02237
AMPLITUDE_SCALAR_REFERENCE = 2.1e-9
SCALAR_SPECTRAL_INDEX_REFERENCE = 0.9649
OPTICAL_DEPTH_REFERENCE = 0.054
N_EFF_TOTAL = 3.046
N_EFF_THERMAL_MASSIVE_STATES = 3.0
MASSIVE_NEUTRINO_EV = 0.06
MAX_BACKGROUND_RELATIVE_ERROR = 1e-5
_MPC_IN_METERS = 3.0856775814913673e22
_GEV_INVERSE_IN_METERS = 1.973269804e-16
_MPC_INVERSE_TO_GEV = _GEV_INVERSE_IN_METERS / _MPC_IN_METERS


def _camb_module():
    try:
        import camb
    except ImportError as error:
        raise RuntimeError(
            "Install the optional CAMB dependency with "
            "'python -m pip install -r requirements-cmb.txt'."
        ) from error
    return camb


def build_camb_parameters(lmax=3000, history_points=1201):
    """Build CAMB inputs and the matching exact scalar background history."""
    if lmax < 100 or history_points < 101:
        raise ValueError("Require lmax >= 100 and at least 101 history points.")

    camb = _camb_module()
    scale_factors = np.geomspace(1e-8, 1.0, history_points)
    history = scalar_clock_history(
        scale_factors,
        H0_KM_S_MPC,
        OMEGA_M_BEST_FIT,
        SCALAR_MASS_RATIO_BEST_FIT,
        g_GeV_inv=0.0,
        h_GeV_inv=0.0,
    )

    hubble_parameter = H0_KM_S_MPC / 100.0
    neutrino_parameters = _neutrino_parameters()
    present = _present_densities(H0_KM_S_MPC, neutrino_parameters)
    omega_nu_massive = (
        present["neutrinos"]["rho_massive_GeV4"]
        / present["rho_critical_GeV4"]
    )
    omega_cb = OMEGA_M_BEST_FIT - omega_nu_massive
    omega_c_h2 = omega_cb * hubble_parameter**2 - OMEGA_B_H2_REFERENCE
    if omega_c_h2 <= 0.0:
        raise ValueError("The selected baryon density exceeds the fitted matter density.")

    parameters = camb.CAMBparams()
    parameters.set_cosmology(
        H0=H0_KM_S_MPC,
        ombh2=OMEGA_B_H2_REFERENCE,
        omch2=omega_c_h2,
        mnu=MASSIVE_NEUTRINO_EV,
        nnu=N_EFF_TOTAL,
        standard_neutrino_neff=N_EFF_THERMAL_MASSIVE_STATES,
        num_massive_neutrinos=1,
        TCMB=2.7255,
        tau=OPTICAL_DEPTH_REFERENCE,
    )
    if not np.isclose(parameters.num_nu_massless, 2.046, rtol=0.0, atol=1e-12):
        raise RuntimeError("CAMB did not preserve the model's massless N_eff weight.")
    if not np.isclose(parameters.nu_mass_degeneracies[0], 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("CAMB did not preserve unit weight for the massive neutrino.")

    parameters.set_dark_energy_w_a(
        history["scale_factor"], history["w_N"], dark_energy_model="fluid"
    )
    parameters.DarkEnergy.cs2 = 1.0
    parameters.InitPower.set_params(
        As=AMPLITUDE_SCALAR_REFERENCE,
        ns=SCALAR_SPECTRAL_INDEX_REFERENCE,
    )
    parameters.WantTensors = False
    parameters.Want_CMB_lensing = True
    parameters.DoLensing = True
    parameters.set_for_lmax(
        lmax,
        lens_potential_accuracy=1,
        nonlinear=False,
    )
    return parameters, history


def max_background_relative_error(results, history):
    """Compare CAMB H(a) with the model's exact background solution."""
    redshifts = 1.0 / history["scale_factor"] - 1.0
    hubble_camb = np.asarray(results.hubble_parameter(redshifts), dtype=float)
    hubble_model = H0_KM_S_MPC * history["H_over_H0"]
    if hubble_camb.shape != hubble_model.shape or np.any(~np.isfinite(hubble_camb)):
        raise ValueError("CAMB returned an invalid H(a) history.")
    return float(np.max(np.abs(hubble_camb / hubble_model - 1.0)))


def standard_recombination_history_from_camb(camb_results, redshifts):
    """Return CAMB's standard ionization and opacity history.

    CAMB's x_e convention is free electrons per hydrogen nucleus and opacity
    is returned in Mpc^-1. The returned opacity_GeV is converted for use by
    the GeV-based perturbation helpers. This is a standard-recombination
    reference, not a finite-h recombination calculation.
    """
    redshifts = np.asarray(redshifts, dtype=float)
    if (
        redshifts.ndim != 1
        or redshifts.size == 0
        or np.any(~np.isfinite(redshifts))
        or np.any(redshifts < 0.0)
    ):
        raise ValueError("Redshifts must be a nonempty finite nonnegative vector.")

    try:
        evolution = camb_results.get_background_redshift_evolution(
            redshifts,
            vars=["x_e", "opacity"],
            format="dict",
        )
        ionization_fraction = np.asarray(evolution["x_e"], dtype=float)
        opacity_per_mpc = np.asarray(evolution["opacity"], dtype=float)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "CAMB results must provide x_e and opacity background histories."
        ) from error
    if (
        ionization_fraction.shape != redshifts.shape
        or opacity_per_mpc.shape != redshifts.shape
        or np.any(~np.isfinite(ionization_fraction))
        or np.any(ionization_fraction < 0.0)
        or np.any(~np.isfinite(opacity_per_mpc))
        or np.any(opacity_per_mpc < 0.0)
    ):
        raise ValueError("CAMB returned invalid recombination history values.")

    return {
        "redshift": redshifts,
        "scale_factor": 1.0 / (1.0 + redshifts),
        "ionization_fraction_per_hydrogen": ionization_fraction,
        "opacity_Mpc_inv": opacity_per_mpc,
        "opacity_GeV": opacity_per_mpc * _MPC_INVERSE_TO_GEV,
    }


def finite_h_opacity_history_with_fixed_xe(
    standard_recombination_history,
    N_background_GeV,
    parameters,
):
    """Apply the finite-h Thomson rate factor while keeping CAMB x_e fixed.

    This is a frozen-ionization comparison path, not a self-consistent
    finite-h recombination calculation. The returned opacity is already
    modified and must not be passed through the finite-h factor again.
    """
    required_keys = (
        "redshift",
        "scale_factor",
        "ionization_fraction_per_hydrogen",
        "opacity_GeV",
    )
    if not isinstance(standard_recombination_history, Mapping):
        raise ValueError("Recombination history must be a mapping.")
    missing_keys = [
        key for key in required_keys if key not in standard_recombination_history
    ]
    if missing_keys:
        raise ValueError(
            "Recombination history is missing: " + ", ".join(missing_keys)
        )

    redshifts = np.asarray(standard_recombination_history["redshift"], dtype=float)
    scale_factors = np.asarray(
        standard_recombination_history["scale_factor"], dtype=float
    )
    ionization_fraction = np.asarray(
        standard_recombination_history["ionization_fraction_per_hydrogen"],
        dtype=float,
    )
    standard_opacity = np.asarray(
        standard_recombination_history["opacity_GeV"], dtype=float
    )
    if (
        redshifts.ndim != 1
        or redshifts.size == 0
        or scale_factors.shape != redshifts.shape
        or ionization_fraction.shape != redshifts.shape
        or standard_opacity.shape != redshifts.shape
        or np.any(~np.isfinite(redshifts))
        or np.any(redshifts < 0.0)
        or np.any(~np.isfinite(scale_factors))
        or np.any(scale_factors <= 0.0)
        or np.any(~np.isfinite(ionization_fraction))
        or np.any(ionization_fraction < 0.0)
        or np.any(~np.isfinite(standard_opacity))
        or np.any(standard_opacity < 0.0)
    ):
        raise ValueError("Recombination history values must be finite and physical.")
    try:
        field = np.broadcast_to(
            np.asarray(N_background_GeV, dtype=float), redshifts.shape
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "The scalar-field history must match the recombination grid."
        ) from error

    effective_opacity = finite_h_thomson_opacity_per_conformal_time(
        standard_opacity, field, parameters
    )
    return {
        "redshift": redshifts,
        "scale_factor": scale_factors,
        "ionization_fraction_per_hydrogen": ionization_fraction,
        "opacity_standard_GeV": standard_opacity,
        "opacity_finite_h_fixed_xe_GeV": effective_opacity,
    }


def standard_hydrogen_peebles_rates(matter_temperature_GeV, photon_temperature_GeV):
    """Return standard effective hydrogen rates, without finite-g/h scaling.

    Uses the Pequignot, Petitjean & Boisson (1991, A&A 251, 680) case-B fit
    used by RECFAST, without its fudge
    factor: alpha=1e-19*4.309*t^-0.6166/(1+0.6703*t^0.5300) m^3/s,
    t=T_m/1e4 K. Beta uses the same fit at T_gamma and detailed balance.
    This hydrogen-only three-level approximation omits multilevel corrections,
    helium evolution, reionization, and the matter-temperature equation.
    """
    temperatures = np.asarray(
        (matter_temperature_GeV, photon_temperature_GeV), dtype=float
    )
    if temperatures.shape != (2,) or np.any(~np.isfinite(temperatures)) or np.any(
        temperatures <= 0.0
    ):
        raise ValueError("Atomic temperatures must be positive finite scalars.")
    temperature_units = temperatures / (8.617333262e-14 * 1.0e4)
    alpha_si = (
        1.0e-19 * 4.309 * temperature_units**-0.6166
        / (1.0 + 0.6703 * temperature_units**0.5300)
    )
    alpha = alpha_si / (299792458.0 * _GEV_INVERSE_IN_METERS**2)
    binding_energy = 13.598434599702e-9
    excited_binding_energy = binding_energy / 4.0
    lyman_alpha_energy = binding_energy - excited_binding_energy
    beta = (
        alpha[1]
        * (ELECTRON_MASS_GEV * temperatures[1] / (2.0 * np.pi)) ** 1.5
        * np.exp(-excited_binding_energy / temperatures[1])
    )
    return {
        "alpha_case_b_GeV_inv2": float(alpha[0]),
        "beta_photoionization_GeV": float(beta),
        "two_photon_decay_GeV": 8.22458 * 6.582119569e-25,
        "lyman_alpha_energy_GeV": lyman_alpha_energy,
        "lyman_alpha_wavelength_GeVinv": 2.0 * np.pi / lyman_alpha_energy,
    }


def _effective_qed_local_units(N_GeV, parameters, field_dot_GeV2):
    values = np.asarray((N_GeV, field_dot_GeV2), dtype=float)
    if values.shape != (2,) or np.any(~np.isfinite(values)):
        raise ValueError("The effective-QED field and derivative must be finite scalars.")
    if max(abs(parameters.g_GeV_inv * N_GeV), abs(parameters.h_GeV_inv * N_GeV)) > 0.01:
        raise ValueError("The effective-QED closure requires |gN|,|hN|<=0.01.")
    mass_ratio = 1.0 + parameters.g_GeV_inv * N_GeV
    speed_ratio = 1.0 - parameters.h_GeV_inv * N_GeV
    unit_variation = max(abs(parameters.g_GeV_inv / mass_ratio),
                         abs(parameters.h_GeV_inv / speed_ratio)) * abs(field_dot_GeV2)
    if unit_variation > 1e-4 * mass_ratio * speed_ratio * (0.75 * 13.598434599702e-9):
        raise ValueError("Atomic units must vary slowly compared with atomic frequencies.")
    return mass_ratio, speed_ratio


def effective_qed_hydrogen_peebles_rates(
    matter_temperature_GeV, photon_temperature_GeV, N_GeV, parameters, *,
    hubble_GeV, field_dot_GeV2=0.0,
):
    """Return a conditional first-order local effective-QED atomic closure.

    Assumes minimally coupled charged Dirac species with unchanged charge,
    a locally homogeneous slowly varying N, and the same isotropic cone as
    Maxwell at first order. For constant N, t_star=c_N*t, M=1+gN,
    c_N=1-hN. The photon action normalization (1+hN)*c_N is one to first
    order, so the dimensionless fine structure constant is unchanged at
    this order. Atomic energy and length units scale as M*c_N and 1/M.
    Alpha_B has dimensions volume/time: multiply by c_N/M^2 and evaluate
    the standard fit at T_m/(M*c_N). Beta, two-photon decay, and energies
    scale by M*c_N; wavelength scales by 1/M. Detailed balance then uses
    electron inertial mass m_e*M/c_N. This is not a unique consequence of
    classical worldlines and not an independently validated multilevel
    atomic calculation. Unit-map products do not establish second-order
    accuracy. Caller must explicitly select this closure in the integrator.

    Photon frequency redshifts as c_N/a and atomic frequency as M*c_N;
    their relative Lyman-alpha drift is H+dln(M)/dt. It is NOT substituted
    for H in dx_H/dln(a). Nonpositive line drift and fast atomic-unit
    variation are outside this escape/adiabatic approximation.
    """
    values = np.asarray((N_GeV, hubble_GeV, field_dot_GeV2), dtype=float)
    if values.shape != (3,) or np.any(~np.isfinite(values)) or hubble_GeV <= 0.0:
        raise ValueError("Atomic field, derivative and positive H must be finite scalars.")
    mass_ratio, speed_ratio = _effective_qed_local_units(N_GeV, parameters, field_dot_GeV2)
    energy_ratio = mass_ratio * speed_ratio
    length_ratio = 1.0 / mass_ratio
    standard = standard_hydrogen_peebles_rates(
        matter_temperature_GeV / energy_ratio, photon_temperature_GeV / energy_ratio
    )
    line_drift = hubble_GeV + parameters.g_GeV_inv * field_dot_GeV2 / mass_ratio
    if line_drift <= 0.0:
        raise ValueError("The effective Lyman-alpha redshift rate must be positive.")
    return {
        "alpha_case_b_GeV_inv2": standard["alpha_case_b_GeV_inv2"] * energy_ratio * length_ratio**3,
        "beta_photoionization_GeV": standard["beta_photoionization_GeV"] * energy_ratio,
        "two_photon_decay_GeV": standard["two_photon_decay_GeV"] * energy_ratio,
        "lyman_alpha_energy_GeV": standard["lyman_alpha_energy_GeV"] * energy_ratio,
        "lyman_alpha_wavelength_GeVinv": standard["lyman_alpha_wavelength_GeVinv"] * length_ratio,
        "lyman_alpha_redshift_rate_GeV": line_drift,
        "atomic_energy_ratio": energy_ratio, "atomic_length_ratio": length_ratio,
        "atomic_closure": "conditional first-order local effective QED",
    }


def hydrogen_saha_fraction(photon_temperature_GeV, hydrogen_density_GeV3,
                          helium_electrons_per_hydrogen=0.0):
    """Return standard hydrogen Saha equilibrium with fixed helium electrons."""
    values = np.asarray((photon_temperature_GeV, hydrogen_density_GeV3,
                         helium_electrons_per_hydrogen), dtype=float)
    if values.shape != (3,) or np.any(~np.isfinite(values)) or (
        values[0] <= 0.0 or values[1] <= 0.0 or values[2] < 0.0
    ):
        raise ValueError("Saha inputs must be positive with nonnegative helium.")
    temperature, hydrogen_density, helium_electrons = values
    log_ratio = (
        1.5 * np.log(ELECTRON_MASS_GEV * temperature / (2.0 * np.pi))
        - 13.598434599702e-9 / temperature - np.log(hydrogen_density)
    )
    if log_ratio > 40.0:
        return 1.0
    ratio = np.exp(log_ratio)
    linear_term = ratio + helium_electrons
    denominator = np.hypot(linear_term, 2.0 * np.sqrt(ratio)) + linear_term
    return float(2.0 * ratio / denominator) if denominator > 0.0 else 0.0


def hydrogen_peebles_rhs_log_a(hydrogen_ionization_fraction, hubble_GeV,
                              hydrogen_density_GeV3, photon_temperature_GeV,
                              helium_electrons_per_hydrogen, atomic_rates):
    """Return dx_H/d ln(a) with a supplied, locally constant rate model.

    Electron density is n_H*(x_H+x_e,He). K=lambda_Lya^3/(8*pi*H_line) and
    C=(1+K*Lambda*n_1)/(1+K*(Lambda+beta)*n_1). Rates are physical-time
    rates, not conformal opacities. H_line defaults to H; supplied rates may
    specify lyman_alpha_redshift_rate_GeV. The evolution denominator remains
    H. No Thomson-rate factor is applied to recombination.
    """
    values = np.asarray((hydrogen_ionization_fraction, hubble_GeV,
                         hydrogen_density_GeV3, photon_temperature_GeV,
                         helium_electrons_per_hydrogen), dtype=float)
    if values.shape != (5,) or np.any(~np.isfinite(values)) or (
        values[1] <= 0.0 or values[2] <= 0.0 or values[3] <= 0.0 or values[4] < 0.0
    ):
        raise ValueError("Peebles background values must be finite and physical.")
    rate_keys = (
        "alpha_case_b_GeV_inv2", "beta_photoionization_GeV",
        "two_photon_decay_GeV", "lyman_alpha_energy_GeV",
        "lyman_alpha_wavelength_GeVinv",
    )
    if not isinstance(atomic_rates, Mapping) or any(
        key not in atomic_rates for key in rate_keys
    ):
        raise ValueError("Provide all five hydrogen atomic rates/energies.")
    rates = np.asarray([atomic_rates[key] for key in rate_keys], dtype=float)
    if rates.shape != (5,) or np.any(~np.isfinite(rates)) or np.any(rates < 0.0) or (
        rates[3] <= 0.0 or rates[4] <= 0.0
    ):
        raise ValueError("Hydrogen atomic rates must be finite and physical.")
    fraction, hubble, density, temperature, helium_electrons = values
    alpha, beta, decay, energy, wavelength = rates
    line_drift = atomic_rates.get("lyman_alpha_redshift_rate_GeV", hubble)
    if np.ndim(line_drift) != 0 or not np.isfinite(line_drift) or line_drift <= 0.0:
        raise ValueError("The Lyman-alpha redshift rate must be positive and finite.")
    neutral_density = density * max(1.0 - fraction, 0.0)
    escape_factor = wavelength**3 / (8.0 * np.pi * line_drift)
    peebles_factor = (1.0 + escape_factor * decay * neutral_density) / (
        1.0 + escape_factor * (decay + beta) * neutral_density
    )
    return float(peebles_factor / hubble * (
        beta * (1.0 - fraction) * np.exp(-energy / temperature)
        - alpha * density * fraction * (fraction + helium_electrons)
    ))


def baryon_temperature_rhs_log_a(
    matter_temperature_GeV, photon_temperature_GeV, hubble_GeV,
    electron_fraction_per_hydrogen, helium_nuclei_per_hydrogen=0.0, *,
    thomson_cross_section_GeV_inv2=THOMSON_CROSS_SECTION_GEV_INV2,
    photon_cone_speed=1.0, electron_rest_energy_GeV=ELECTRON_MASS_GEV,
    inertial_mass_log_derivative_GeV=0.0,
):
    """Return the nonrelativistic gas-temperature balance dT_m/dln(a).

    rho_gamma=pi^2*T_gamma^4/(15*c_gamma^3),
    Gamma_C=8*sigma_T*c_gamma*rho_gamma/(3*E_e,rest)
    *x_e/(1+f_He+x_e). T_m'=-[2+dln(m_inert)/dln(a)]T_m
    +Gamma_C/H*(T_gamma-T_m). The gas contains H/He nuclei and free
    electrons with a common temperature; f_He counts nuclei, not electrons.
    Binding-energy heating, multilevel cooling, reionization and changes
    of gas thermal stress in the FLRW background are omitted, as in the
    approximate three-level thermal treatment. Modified coefficients must
    be supplied by an explicitly chosen microscopic closure.
    """
    values = np.asarray((matter_temperature_GeV, photon_temperature_GeV,
                         hubble_GeV, electron_fraction_per_hydrogen,
                         helium_nuclei_per_hydrogen, thomson_cross_section_GeV_inv2,
                         photon_cone_speed, electron_rest_energy_GeV,
                         inertial_mass_log_derivative_GeV), dtype=float)
    if values.shape != (9,) or np.any(~np.isfinite(values)) or (
        np.any(values[[0, 3, 4, 5]] < 0.0) or np.any(values[[1, 2, 6, 7]] <= 0.0)
        or values[3] > 1.0 + 2.0 * values[4] + 1e-12
    ):
        raise ValueError("Thermal inputs must be finite and physical for H/He gas.")
    matter_temperature, photon_temperature, hubble, electrons, helium, cross_section, speed, rest_energy, mass_rate = values
    radiation_density = np.pi**2 * photon_temperature**4 / (15.0 * speed**3)
    compton_rate = 8.0 * cross_section * speed * radiation_density / (3.0 * rest_energy) * (
        electrons / (1.0 + helium + electrons)
    )
    derivative = -(2.0 + mass_rate / hubble) * matter_temperature + (
        compton_rate / hubble * (photon_temperature - matter_temperature)
    )
    if not np.isfinite(derivative):
        raise ValueError("The thermal derivative must remain finite.")
    return float(derivative)


def effective_qed_baryon_temperature_rhs_log_a(
    matter_temperature_GeV, photon_temperature_GeV, hubble_GeV,
    electron_fraction_per_hydrogen, helium_nuclei_per_hydrogen, N_GeV, parameters, *,
    field_dot_GeV2=0.0,
):
    """Return thermal balance under the optional local effective-QED closure.

    M=1+gN and c_N=1-hN imply sigma_T=sigma_T0/M^2,
    E_e,rest=m_e*M*c_N, rho_gamma=pi^2*T_gamma^4/(15*c_N^3).
    Thus Gamma_C=M*c_N*Gamma_C0(T_gamma/(M*c_N)) at fixed ionization.
    Conserved free comoving momentum gives T_m proportional to
    1/(a^2*m_inert), with m_inert=m*M/c_N. Its logarithmic time rate
    (g/M+h/c_N)*Ndot supplies the additional cooling/work term.
    This shares the assumptions and first-order limitations of the atomic
    provider; it is not selected automatically by the Peebles integrator.
    """
    mass_ratio, speed_ratio = _effective_qed_local_units(N_GeV, parameters, field_dot_GeV2)
    return baryon_temperature_rhs_log_a(
        matter_temperature_GeV, photon_temperature_GeV, hubble_GeV,
        electron_fraction_per_hydrogen, helium_nuclei_per_hydrogen,
        thomson_cross_section_GeV_inv2=THOMSON_CROSS_SECTION_GEV_INV2 / mass_ratio**2,
        photon_cone_speed=speed_ratio, electron_rest_energy_GeV=ELECTRON_MASS_GEV * mass_ratio * speed_ratio,
        inertial_mass_log_derivative_GeV=(parameters.g_GeV_inv / mass_ratio
                                         + parameters.h_GeV_inv / speed_ratio) * field_dot_GeV2,
    )


def solve_hydrogen_peebles_history(
    scale_factors, background_at_scale_factor, helium_electrons_at_scale_factor,
    parameters, *, atomic_rates_at_scale_factor=None,
    initial_hydrogen_fraction=None, evolve_matter_temperature=False,
    initial_matter_temperature_GeV=None, helium_nuclei_per_hydrogen=0.0,
    temperature_rhs_at_scale_factor=None, rtol=1.0e-7, atol=1.0e-10,
):
    """Evolve hydrogen with optional self-consistent gas thermal feedback.

    Background and helium are callbacks of a. The background mapping supplies
    H_GeV, hydrogen_density_GeV3, photon_temperature_GeV, N_GeV, and T_m
    if prescribed. With evolve_matter_temperature=True the second state is
    ln(T_m/GeV); T_m defaults initially to the supplied T_m or T_gamma and
    is then passed to the atomic-rate callback from the evolved state.
    Returned matter_temperature_GeV is physical, not its logarithm.
    Helium electrons/H stay external; helium_nuclei_per_hydrogen sets gas
    heat capacity. Optional atomic_rates(a, background) must
    supply the Peebles rate mapping. Nonzero g/h requires this callback and an
    explicit initial x_H; standard rates/Saha cannot silently serve as finite-h
    microphysics. Thermal evolution with nonzero couplings also requires
    temperature_rhs(a, background, x_e), returning dT_m/dln(a). Its background
    mapping includes the evolved T_m. The standard thermal RHS is available
    only for g=h=0. Neither gas pressure feedback to FLRW nor reionization is
    evolved. Start near recombination, not in the stiff fully ionized era.
    """
    scales = np.asarray(scale_factors, dtype=float)
    if scales.ndim != 1 or scales.size < 2 or np.any(~np.isfinite(scales)) or (
        np.any(scales <= 0.0) or np.any(np.diff(scales) <= 0.0)
    ):
        raise ValueError("Supply at least two increasing positive scale factors.")
    if not callable(background_at_scale_factor) or not callable(
        helium_electrons_at_scale_factor
    ):
        raise ValueError("Background and fixed helium history must be callbacks.")
    coupled = parameters.g_GeV_inv != 0.0 or parameters.h_GeV_inv != 0.0
    if coupled and (atomic_rates_at_scale_factor is None or initial_hydrogen_fraction is None):
        raise ValueError("Finite-g/h Peebles evolution requires atomic rates and initial x_H.")
    if atomic_rates_at_scale_factor is not None and (
        not callable(atomic_rates_at_scale_factor) or initial_hydrogen_fraction is None
    ):
        raise ValueError("A custom atomic-rate callback requires an explicit initial x_H.")
    if evolve_matter_temperature:
        if np.ndim(helium_nuclei_per_hydrogen) != 0 or not np.isfinite(helium_nuclei_per_hydrogen) or helium_nuclei_per_hydrogen < 0.0:
            raise ValueError("The gas helium abundance must be finite and nonnegative.")
        if coupled and temperature_rhs_at_scale_factor is None:
            raise ValueError("Finite-g/h thermal evolution requires an explicit thermal RHS.")
    if temperature_rhs_at_scale_factor is not None and (
        not evolve_matter_temperature or not callable(temperature_rhs_at_scale_factor)
    ):
        raise ValueError("A thermal RHS callback requires thermal evolution enabled.")
    if initial_matter_temperature_GeV is not None and (
        not evolve_matter_temperature or np.ndim(initial_matter_temperature_GeV) != 0
        or not np.isfinite(initial_matter_temperature_GeV) or initial_matter_temperature_GeV <= 0.0
    ):
        raise ValueError("An initial thermal temperature requires enabled evolution and a positive value.")

    def local_values(scale, matter_temperature=None):
        background = background_at_scale_factor(float(scale))
        helium = helium_electrons_at_scale_factor(float(scale))
        if evolve_matter_temperature:
            if np.ndim(helium) != 0 or not np.isfinite(helium) or helium < 0.0 or helium > 2.0 * helium_nuclei_per_hydrogen + 1e-12:
                raise ValueError("External helium electrons must match the gas helium abundance.")
            background = dict(background)
            background["matter_temperature_GeV"] = (
                matter_temperature if matter_temperature is not None else
                initial_matter_temperature_GeV if initial_matter_temperature_GeV is not None else
                background.get("matter_temperature_GeV", background["photon_temperature_GeV"])
            )
        rates = (
            standard_hydrogen_peebles_rates(
                background["matter_temperature_GeV"],
                background["photon_temperature_GeV"],
            ) if atomic_rates_at_scale_factor is None
            else atomic_rates_at_scale_factor(float(scale), background)
        )
        return background, helium, rates

    first_background, first_helium, first_rates = local_values(scales[0])
    if initial_hydrogen_fraction is None:
        initial_hydrogen_fraction = hydrogen_saha_fraction(
            first_background["photon_temperature_GeV"],
            first_background["hydrogen_density_GeV3"], first_helium,
        )
    if not np.isfinite(initial_hydrogen_fraction) or not 0.0 <= initial_hydrogen_fraction <= 1.0:
        raise ValueError("Initial hydrogen fraction must lie in [0, 1].")
    initial_state = [initial_hydrogen_fraction]
    if evolve_matter_temperature:
        initial_temperature = first_background["matter_temperature_GeV"]
        if np.ndim(initial_temperature) != 0 or not np.isfinite(initial_temperature) or initial_temperature <= 0.0:
            raise ValueError("The initial gas temperature must be positive and finite.")
        initial_state.append(np.log(initial_temperature))

    def rhs(log_scale, state):
        scale = np.exp(log_scale)
        temperature = np.exp(state[1]) if evolve_matter_temperature else None
        background, helium, rates = local_values(scale, temperature)
        derivative = [hydrogen_peebles_rhs_log_a(
            state[0], background["H_GeV"], background["hydrogen_density_GeV3"],
            background["photon_temperature_GeV"], helium, rates,
        )]
        if evolve_matter_temperature:
            electrons = np.clip(state[0], 0.0, 1.0) + helium
            temperature_prime = (
                baryon_temperature_rhs_log_a(
                    temperature, background["photon_temperature_GeV"], background["H_GeV"],
                    electrons, helium_nuclei_per_hydrogen,
                ) if temperature_rhs_at_scale_factor is None else
                temperature_rhs_at_scale_factor(float(scale), background, float(electrons))
            )
            if np.ndim(temperature_prime) != 0 or not np.isfinite(temperature_prime):
                raise ValueError("The thermal RHS must return a finite scalar dT_m/dln(a).")
            derivative.append(temperature_prime / temperature)
        return derivative

    solution = solve_ivp(
        rhs, (np.log(scales[0]), np.log(scales[-1])),
        initial_state, t_eval=np.log(scales), method="Radau",
        rtol=rtol, atol=atol,
    )
    if not solution.success:
        raise RuntimeError("Peebles integration failed: " + solution.message)
    hydrogen_fraction = solution.y[0]
    if np.any(~np.isfinite(hydrogen_fraction)) or np.any(hydrogen_fraction < 0.0) or np.any(
        hydrogen_fraction > 1.0
    ):
        raise RuntimeError("Peebles integration left the physical ionization domain.")
    electron_fraction = np.empty_like(scales)
    density = np.empty_like(scales)
    field = np.empty_like(scales)
    matter_temperature = np.exp(solution.y[1]) if evolve_matter_temperature else np.empty_like(scales)
    photon_temperature = np.empty_like(scales)
    if evolve_matter_temperature and (np.any(~np.isfinite(matter_temperature)) or np.any(matter_temperature <= 0.0)):
        raise RuntimeError("Thermal evolution left the positive finite temperature domain.")
    for index, scale in enumerate(scales):
        background, helium, _ = local_values(
            scale, matter_temperature[index] if evolve_matter_temperature else None
        )
        electron_fraction[index] = hydrogen_fraction[index] + helium
        density[index] = background["hydrogen_density_GeV3"]
        field[index] = background["N_GeV"]
        matter_temperature[index] = background["matter_temperature_GeV"]
        photon_temperature[index] = background["photon_temperature_GeV"]
    standard_opacity = standard_thomson_opacity_per_conformal_time(
        scales, density * electron_fraction
    )
    return {
        "solution": solution, "scale_factor": scales,
        "atomic_closure": first_rates.get(
            "atomic_closure", "standard hydrogen Peebles" if atomic_rates_at_scale_factor is None
            else "caller-supplied atomic model",
        ),
        "redshift": 1.0 / scales - 1.0,
        "hydrogen_ionization_fraction": hydrogen_fraction,
        "ionization_fraction_per_hydrogen": electron_fraction,
        "matter_temperature_GeV": matter_temperature,
        "photon_temperature_GeV": photon_temperature,
        "temperature_evolved": bool(evolve_matter_temperature),
        "thermal_closure": (
            "prescribed" if not evolve_matter_temperature else
            "standard Compton gas" if temperature_rhs_at_scale_factor is None else
            "caller-supplied thermal RHS"
        ),
        "opacity_standard_GeV": standard_opacity,
        "opacity_effective_GeV": finite_h_thomson_opacity_per_conformal_time(
            standard_opacity, field, parameters
        ),
    }


def peebles_opacity_callback(history):
    """Adapt standard opacity to solve_coupled_scalar_mode's (x, bg) API.

    Interpolates in ln(a), rejects extrapolation, and deliberately ignores the
    effective opacity: the mode collision kernel applies finite-h once.
    The caller must supply the same background used to compute the history.
    """
    if not isinstance(history, Mapping) or any(
        key not in history for key in ("scale_factor", "opacity_standard_GeV")
    ):
        raise ValueError("Provide the scale-factor grid and standard opacity.")
    scales = np.array(history["scale_factor"], dtype=float, copy=True)
    opacity = np.array(history["opacity_standard_GeV"], dtype=float, copy=True)
    if scales.ndim != 1 or scales.size < 2 or opacity.shape != scales.shape or (
        np.any(~np.isfinite(scales)) or np.any(scales <= 0.0)
        or np.any(np.diff(scales) <= 0.0) or np.any(~np.isfinite(opacity))
        or np.any(opacity < 0.0)
    ):
        raise ValueError("Opacity history must be finite on an increasing positive grid.")
    log_scales = np.log(scales)

    def opacity_at_background(log_scale_factor, background):
        scale = background["scale_factor"]
        if np.ndim(scale) != 0 or not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Background scale factor must be positive and finite.")
        if scale < scales[0] * (1.0 - 1e-12) or scale > scales[-1] * (1.0 + 1e-12):
            raise ValueError("Mode evolution is outside the supplied opacity history.")
        return float(np.interp(np.log(scale), log_scales, opacity))

    return opacity_at_background


def run_cmb_check(output_dir=None, lmax=3000, history_points=1201):
    """Calculate conditional scalar CMB spectra and CMB lensing from CAMB."""
    camb = _camb_module()
    planck_tt = load_planck_tt()
    lmax = max(lmax, int(np.ceil(np.max(planck_tt[:, 0]))) + 25)
    parameters, history = build_camb_parameters(lmax, history_points)
    results = camb.get_results(parameters)
    background_error = max_background_relative_error(results, history)
    if background_error > MAX_BACKGROUND_RELATIVE_ERROR:
        raise RuntimeError(
            "CAMB background does not reproduce the scalar solution: "
            f"max relative error={background_error:.3e}."
        )

    spectra = results.get_cmb_power_spectra(
        parameters,
        lmax=lmax,
        CMB_unit="muK",
        raw_cl=False,
    )
    lensed = spectra["lensed_scalar"]
    unlensed = spectra["unlensed_scalar"]
    lensing = results.get_lens_potential_cls(
        lmax=lmax,
        CMB_unit="muK",
        raw_cl=True,
    )
    if (
        lensed.shape[0] <= int(np.max(planck_tt[:, 0]))
        or np.any(~np.isfinite(lensed))
        or np.any(~np.isfinite(unlensed))
        or np.any(~np.isfinite(lensing))
    ):
        raise ValueError("CAMB returned incomplete or non-finite spectra.")

    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "cmb_model_output"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ell = np.arange(lensed.shape[0])
    spectra_path = output_dir / "neutromatherion_canonical_scalar_cls.csv"
    with spectra_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "ell",
                "Dl_TT_lensed_uK2",
                "Dl_EE_lensed_uK2",
                "Dl_BB_lensed_uK2",
                "Dl_TE_lensed_uK2",
                "Dl_TT_unlensed_uK2",
            )
        )
        writer.writerows(
            zip(
                ell,
                lensed[:, 0],
                lensed[:, 1],
                lensed[:, 2],
                lensed[:, 3],
                unlensed[:, 0],
                strict=True,
            )
        )

    lensing_path = output_dir / "neutromatherion_canonical_scalar_lensing.csv"
    with lensing_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("L", "C_L_phiphi", "C_L_phiT_uK", "C_L_phiE_uK"))
        writer.writerows(
            zip(
                np.arange(lensing.shape[0]),
                lensing[:, 0],
                lensing[:, 1],
                lensing[:, 2],
                strict=True,
            )
        )

    planck_ell, planck_dl, err_low, err_high, planck_best_fit = planck_tt.T
    model_at_bins = np.interp(planck_ell, ell, lensed[:, 0])
    errors = np.where(model_at_bins >= planck_dl, err_high, err_low)
    pulls = (model_at_bins - planck_dl) / errors
    diagnostic_path = output_dir / "planck_tt_conditional_diagnostic.csv"
    with diagnostic_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "ell",
                "Dl_TT_model_uK2",
                "Dl_TT_data_uK2",
                "Dl_TT_planck_bestfit_uK2",
                "error_low_uK2",
                "error_high_uK2",
                "diagonal_pull",
            )
        )
        writer.writerows(
            zip(
                planck_ell,
                model_at_bins,
                planck_dl,
                planck_best_fit,
                err_low,
                err_high,
                pulls,
                strict=True,
            )
        )

    diagonal_chi2 = float(np.dot(pulls, pulls))
    print("Conditional Neutromatherion canonical-scalar CMB calculation")
    print("Branch: rho_Lambda=0, lambda_N=0, g=h=0; CAMB fluid cs2=1.")
    print(
        f"Fixed inputs: H0={H0_KM_S_MPC:.1f}, Omega_m={OMEGA_M_BEST_FIT:.6f}, "
        f"m_phi/H0={SCALAR_MASS_RATIO_BEST_FIT:.6f}, "
        f"omega_b h^2={OMEGA_B_H2_REFERENCE:.5f}."
    )
    print(f"Max relative background H(a) difference: {background_error:.3e}")
    print(
        f"Planck TT diagonal diagnostic: chi2/bin="
        f"{diagonal_chi2 / len(planck_ell):.6f}; not a likelihood "
        "(bandpower covariance and window functions are not included)."
    )
    print("No finite h photon-clock perturbation is included in this spectrum.")
    print(f"Saved {spectra_path}")
    print(f"Saved {lensing_path}")
    print(f"Saved {diagnostic_path}")
    return {
        "lmax": int(lmax),
        "planck_tt_bins": int(len(planck_ell)),
        "background_max_relative_error": background_error,
        "planck_tt_diagonal_chi2_per_bin": diagonal_chi2 / len(planck_ell),
        "spectra_path": spectra_path,
        "lensing_path": lensing_path,
        "diagnostic_path": diagnostic_path,
    }


if __name__ == "__main__":
    run_cmb_check()