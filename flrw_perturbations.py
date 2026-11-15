"""Leading-order matter-sector blocks for FLRW perturbations.

Use signature (-,+,+,+), a Maxwell action, and collisionless neutrino
worldlines coupled through the uncoupled stress tensor in the trial action.
For photons, the interaction gives the local-frame Lagrangian
    L_gamma = ((1 + h N) E^2 - (1 - h N) B^2) / 2,
so c_gamma^2 = (1 - h N) / (1 + h N). Equivalently, with
e^mu = u^alpha F_alpha^mu, the excitation tensor is
    P^mu_nu = (1 - h N) F^mu_nu - 2 h N (u^mu e^nu - u^nu e^mu),
and Maxwell's equations are nabla_mu P^mu nu = 0 and dF = 0.

For a massive collisionless particle, the explicit worldline action is
    S = -m integral d tau [1 + g N - h N (u.U)^2].
Its local-frame Hamiltonian at fixed uncoupled momentum is expanded only to
first order in g N and h N. The module also provides a time-evolving, single-k
scalar-mode system with a Bessel hierarchy closure. It requires a supplied
Thomson-opacity history and does not evolve recombination. Mode-grid helpers
project final-state multipoles to unlensed scalar TT, TE, and EE spectra; lensing
and a complete, validated CMB Einstein-Boltzmann pipeline remain out of scope.
"""

from collections.abc import Mapping

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from scipy.special import lpmv, roots_legendre

from flrw_coupled import (
    background_quantities,
    photon_speed_log_derivative,
    photon_speed_ratio,
    potential_derivative,
    rhs_log_scale_factor,
)


def _neutrino_hierarchy_species(parameters):
    """Expand explicit thermal eigenstates with one weighted Delta-N_eff state."""
    explicit_masses = tuple(parameters.neutrino_masses_GeV)
    if not explicit_masses:
        return (), ()
    extra_massless_weight = parameters.N_eff - len(explicit_masses)
    if extra_massless_weight < 0.0:
        raise ValueError("N_eff cannot be smaller than the explicit neutrino count.")
    if extra_massless_weight == 0.0:
        return explicit_masses, (1.0,) * len(explicit_masses)
    return (
        explicit_masses + (0.0,),
        (1.0,) * len(explicit_masses) + (extra_massless_weight,),
    )


def _uncoupled_particle_energy(momentum_GeV, mass_GeV):
    if (
        not np.isfinite(momentum_GeV)
        or not np.isfinite(mass_GeV)
        or momentum_GeV < 0.0
        or mass_GeV < 0.0
    ):
        raise ValueError("Momentum and mass must be finite and nonnegative.")
    return float(np.hypot(momentum_GeV, mass_GeV))


def neutrino_scalar_source_per_particle(
    momentum_GeV, mass_GeV, parameters
):
    """Return dE_nu/dN at fixed local momentum, to first order in gN,hN."""
    energy = _uncoupled_particle_energy(momentum_GeV, mass_GeV)
    if energy == 0.0:
        return 0.0
    return (
        parameters.g_GeV_inv * mass_GeV**2 / energy
        - parameters.h_GeV_inv * energy
    )


def neutrino_scalar_source_from_distribution_multipoles(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=1.0,
):
    """Return the delta-f part of delta S_N at fixed local momentum.

    Metric-induced momentum/measure variations and clock-frame terms are not
    included in this distribution-only contribution.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or moments.ndim != 2
        or moments.shape[0] != momenta.size
        or moments.shape[1] == 0
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(moments))
        or not np.isfinite(mass_GeV)
        or mass_GeV < 0.0
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Neutrino source inputs must be finite and physical.")

    particle_sources = np.asarray(
        [
            neutrino_scalar_source_per_particle(momentum, mass_GeV, parameters)
            for momentum in momenta
        ]
    )
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2
    )
    return np.sum(phase_space_weights * particle_sources * moments[:, 0])


def neutrino_scalar_source_spatial_metric_measure_response(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    curvature_perturbation,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return the neutrino delta-S_N response to local p and measure shifts.

    At fixed comoving momentum, p -> p/(1 - Phi) and the local phase-space
    measure scales as (1 - Phi)^(-3). The source integrand is therefore
    varied as Phi * (3 s_N + p d s_N/dp), with s_N = dE_nu/dN.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(mass_GeV) != 0
        or not np.isreal(mass_GeV)
        or not np.isfinite(mass_GeV)
        or mass_GeV < 0.0
        or np.ndim(curvature_perturbation) != 0
        or not np.isfinite(curvature_perturbation)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Neutrino source metric inputs must be physical.")

    energies = np.hypot(momenta, mass_GeV)
    particle_sources = np.divide(
        parameters.g_GeV_inv * mass_GeV**2,
        energies,
        out=np.zeros_like(momenta),
        where=energies > 0.0,
    ) - parameters.h_GeV_inv * energies
    particle_source_derivatives = -np.divide(
        parameters.g_GeV_inv * mass_GeV**2 * momenta,
        energies**3,
        out=np.zeros_like(momenta),
        where=energies > 0.0,
    ) - parameters.h_GeV_inv * np.divide(
        momenta,
        energies,
        out=np.zeros_like(momenta),
        where=energies > 0.0,
    )
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    return curvature_perturbation * np.sum(
        phase_space_weights
        * (3.0 * particle_sources + momenta * particle_source_derivatives)
    )


def neutrino_scalar_source_perturbation(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    distribution_multipoles,
    background_distribution,
    curvature_perturbation,
    parameters,
    degeneracy=1.0,
):
    """Compose the linear neutrino scalar source in the local normal frame.

    Includes the delta-f monopole and spatial metric measure response. The
    first-order worldline source has no explicit delta-N response, and its
    clock-relative-velocity dependence starts at quadratic order.
    """
    return neutrino_scalar_source_from_distribution_multipoles(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        mass_GeV,
        distribution_multipoles,
        parameters,
        degeneracy,
    ) + neutrino_scalar_source_spatial_metric_measure_response(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        mass_GeV,
        curvature_perturbation,
        background_distribution,
        parameters,
        degeneracy,
    )


def coupled_pressureless_matter_scalar_source_perturbation(
    bare_energy_density_GeV4,
    density_contrast,
    parameters,
):
    """Return delta-S_N for clock-aligned coupled pressureless matter.

    The worldline source per unit bare rest energy is eta = g - h. Its
    relative-clock-velocity correction is quadratic about aligned backgrounds.
    """
    if (
        np.ndim(bare_energy_density_GeV4) != 0
        or not np.isreal(bare_energy_density_GeV4)
        or not np.isfinite(bare_energy_density_GeV4)
        or bare_energy_density_GeV4 < 0.0
        or np.ndim(density_contrast) != 0
        or not np.isfinite(density_contrast)
    ):
        raise ValueError("Coupled dust source inputs must be finite and physical.")
    return (
        parameters.eta_GeV_inv
        * bare_energy_density_GeV4
        * density_contrast
    )


def photon_scalar_source_from_distribution_multipoles(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=2.0,
):
    """Return the fixed-local-momentum delta-f part of the photon source."""
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or moments.ndim != 2
        or moments.shape[0] != momenta.size
        or moments.shape[1] == 0
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(moments))
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon source inputs must be finite and physical.")

    speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    particle_source = (
        -parameters.h_GeV_inv * speed * momenta / (1.0 - xi**2)
    )
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2
    )
    return np.sum(phase_space_weights * particle_source * moments[:, 0])


def photon_scalar_source_background_response(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    delta_N_GeV,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the fixed-local-momentum f0*delta-N photon source response."""
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or not np.isfinite(N_background_GeV)
        or np.ndim(delta_N_GeV) != 0
        or not np.isfinite(delta_N_GeV)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon source-response inputs must be physical.")

    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    source_response = (
        parameters.h_GeV_inv**2
        * photon_speed
        * momenta
        * (1.0 - 2.0 * xi)
        / (1.0 - xi**2) ** 2
    )
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    return delta_N_GeV * np.sum(phase_space_weights * source_response)


def photon_scalar_source_spatial_metric_measure_response(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    curvature_perturbation,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the f0 photon source response to spatial momentum and measure.

    The fixed-N photon source per mode is linear in momentum, so the combined
    p -> p/(1 - Phi) and d^3p -> d^3p/(1 - Phi)^3 response is 4 Phi times
    its isotropic background integral.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(N_background_GeV) != 0
        or not np.isfinite(N_background_GeV)
        or np.ndim(curvature_perturbation) != 0
        or not np.isfinite(curvature_perturbation)
        or np.ndim(degeneracy) != 0
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon source metric inputs must be physical.")

    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    source_per_mode = (
        -parameters.h_GeV_inv * photon_speed * momenta / (1.0 - xi**2)
    )
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    return 4.0 * curvature_perturbation * np.sum(
        phase_space_weights * source_per_mode
    )


def photon_scalar_source_perturbation(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    scale_factor,
    N_background_GeV,
    delta_N_GeV,
    curvature_perturbation,
    distribution_multipoles,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Compose the linear photon contribution to delta-S_N.

    This combines the fixed-local-momentum delta-f, f0*delta-N, and
    f0 spatial-momentum/measure responses. The scalar source has no separate
    first-order clock-velocity term for an isotropic background.
    """
    if (
        np.ndim(scale_factor) != 0
        or not np.isreal(scale_factor)
        or not np.isfinite(scale_factor)
        or scale_factor <= 0.0
    ):
        raise ValueError("The photon source scale factor must be positive.")
    physical_momenta = np.asarray(comoving_momenta_GeV, dtype=float) / scale_factor
    physical_weights = (
        np.asarray(comoving_quadrature_weights_GeV, dtype=float) / scale_factor
    )
    return sum_scalar_source_perturbations(
        photon_scalar_source_from_distribution_multipoles(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            distribution_multipoles,
            parameters,
            degeneracy,
        ),
        photon_scalar_source_background_response(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            delta_N_GeV,
            background_distribution,
            parameters,
            degeneracy,
        ),
        photon_scalar_source_spatial_metric_measure_response(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            curvature_perturbation,
            background_distribution,
            parameters,
            degeneracy,
        ),
    )


def scalar_field_perturbation_rhs(
    delta_N_GeV,
    delta_N_prime_GeV2,
    wavenumber_GeV,
    conformal_hubble_GeV,
    scale_factor,
    potential_second_derivative_GeV2,
    N_background_prime_GeV2,
    N_background_second_prime_GeV3,
    psi,
    psi_prime_GeV,
    phi_prime_GeV,
    scalar_source_perturbation_GeV3,
):
    """Return (delta N', delta N'') for the sourced linear N equation.

    The caller supplies the already-composed covariant delta S_N. This helper
    applies the Klein-Gordon gradient, potential, and metric-perturbation
    terms; species-specific source responses are assembled separately.
    """
    values = (
        delta_N_GeV,
        delta_N_prime_GeV2,
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        potential_second_derivative_GeV2,
        N_background_prime_GeV2,
        N_background_second_prime_GeV3,
        psi,
        psi_prime_GeV,
        phi_prime_GeV,
        scalar_source_perturbation_GeV3,
    )
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in values):
        raise ValueError("Scalar-field perturbation inputs must be finite scalars.")
    if wavenumber_GeV < 0.0 or scale_factor <= 0.0:
        raise ValueError("Wavenumber must be nonnegative and scale factor positive.")

    delta_N_second_prime = (
        N_background_prime_GeV2 * (psi_prime_GeV + 3.0 * phi_prime_GeV)
        + 2.0
        * psi
        * (
            N_background_second_prime_GeV3
            + 2.0 * conformal_hubble_GeV * N_background_prime_GeV2
        )
        - scale_factor**2 * scalar_source_perturbation_GeV3
        - 2.0 * conformal_hubble_GeV * delta_N_prime_GeV2
        - (
            wavenumber_GeV**2
            + scale_factor**2 * potential_second_derivative_GeV2
        )
        * delta_N_GeV
    )
    return delta_N_prime_GeV2, delta_N_second_prime


def clock_field_perturbation_rhs(
    delta_Theta_GeV,
    delta_Theta_prime_GeV2,
    wavenumber_GeV,
    conformal_hubble_GeV,
    scale_factor,
    Theta_background_prime_GeV2,
    Theta_background_second_prime_GeV3,
    Z_theta,
    psi,
    psi_prime_GeV,
    phi_prime_GeV,
    clock_current_divergence_perturbation_GeV3,
):
    """Return (delta Theta', delta Theta'') for the sourced clock equation.

    The full covariant perturbation of the interaction-current divergence is
    supplied by the caller; this helper does not compute its matter terms.
    """
    values = (
        delta_Theta_GeV,
        delta_Theta_prime_GeV2,
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        Theta_background_prime_GeV2,
        Theta_background_second_prime_GeV3,
        Z_theta,
        psi,
        psi_prime_GeV,
        phi_prime_GeV,
        clock_current_divergence_perturbation_GeV3,
    )
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in values):
        raise ValueError("Clock perturbation inputs must be finite scalars.")
    if wavenumber_GeV < 0.0 or scale_factor <= 0.0 or Z_theta <= 0.0:
        raise ValueError(
            "Wavenumber must be nonnegative; scale factor and Z_theta positive."
        )

    delta_Theta_second_prime = (
        Theta_background_prime_GeV2 * (psi_prime_GeV + 3.0 * phi_prime_GeV)
        + 2.0
        * psi
        * (
            Theta_background_second_prime_GeV3
            + 2.0 * conformal_hubble_GeV * Theta_background_prime_GeV2
        )
        + 2.0
        * scale_factor**2
        * clock_current_divergence_perturbation_GeV3
        / Z_theta
        - 2.0 * conformal_hubble_GeV * delta_Theta_prime_GeV2
        - wavenumber_GeV**2 * delta_Theta_GeV
    )
    return delta_Theta_prime_GeV2, delta_Theta_second_prime


def clock_interaction_current_divergence_perturbation(
    wavenumber_GeV,
    h_GeV_inv,
    N_background_GeV,
    Theta_background_prime_GeV2,
    uncoupled_rho_plus_pressure_GeV4,
    uncoupled_energy_flux_projection_GeV4,
    clock_velocity_projection,
):
    """Return delta(div J) from the total linear energy flux and clock speed.

    Q is k_hat_i delta T^(hat 0 hat i) in the orthonormal frame normal to
    constant-time slices. The background stress is assumed isotropic; callers
    must supply complete moments of T^(0), not only distribution terms.
    """
    values = (
        wavenumber_GeV,
        h_GeV_inv,
        N_background_GeV,
        Theta_background_prime_GeV2,
        uncoupled_rho_plus_pressure_GeV4,
        uncoupled_energy_flux_projection_GeV4,
        clock_velocity_projection,
    )
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in values):
        raise ValueError("Clock-current inputs must be finite scalars.")
    if wavenumber_GeV < 0.0 or Theta_background_prime_GeV2 <= 0.0:
        raise ValueError("Wavenumber must be nonnegative and clock prime positive.")

    relative_flux = (
        -uncoupled_energy_flux_projection_GeV4
        + uncoupled_rho_plus_pressure_GeV4 * clock_velocity_projection
    )
    return (
        1j
        * wavenumber_GeV
        * h_GeV_inv
        * N_background_GeV
        / Theta_background_prime_GeV2
        * relative_flux
    )


def clock_dust_local_characteristics(
    N_background_GeV, bare_dust_density_GeV4, Theta_dot_GeV2, parameters,
):
    """Return coupled clock/dust high-k characteristics at a fixed epoch.

    The wave-time coordinate is k*tau; variables are
    (k*deltaTheta/Theta', deltaTheta'/Theta', V_d). Ignore H/k,
    metric forces and the lower-derivative N source to isolate this
    principal sector, not the full expanding cosmological stability problem.
    With xi=hN, A=1+(g-h)N, B=1+(g+h)N and
    R=2*xi*rho_d/(Z*Theta_dot^2), the coupled clock speed squared is
    1-R*A/B. Holding V_d fixed instead would give 1-R. Dust also has
    a zero-speed mode. Eigenvalues are growth exponents per k*tau;
    positive real parts signal growth in the local equations.
    Radiation, collisions and applicable EFT scales are not included here.
    """
    values = (N_background_GeV, bare_dust_density_GeV4, Theta_dot_GeV2)
    if any(np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
           for value in values) or bare_dust_density_GeV4 < 0.0 or Theta_dot_GeV2 <= 0.0:
        raise ValueError("Local clock/dust backgrounds must be finite and physical.")
    xi = parameters.h_GeV_inv * N_background_GeV
    rest_factor = 1.0 + parameters.eta_GeV_inv * N_background_GeV
    inertia = 1.0 + (parameters.g_GeV_inv + parameters.h_GeV_inv) * N_background_GeV
    if rest_factor <= 0.0 or inertia <= 0.0:
        raise ValueError("Local dust rest energy and inertia must be positive.")
    response = 2.0 * xi * bare_dust_density_GeV4 / (parameters.Z_theta * Theta_dot_GeV2**2)
    generator = np.array([
        [0.0, 1.0, 0.0],
        [-(1.0 - response), 0.0, -1j * response],
        [0.0, -2j * xi / inertia, 0.0],
    ], dtype=complex)
    if np.any(~np.isfinite(generator)):
        raise ValueError("Local characteristic coefficients must be finite.")
    eigenvalues = np.linalg.eigvals(generator)
    speed_squared = 1.0 - response * rest_factor / inertia
    clock_energy_density = 0.5 * parameters.Z_theta * Theta_dot_GeV2**2
    critical_clock_energy_density = (
        xi * bare_dust_density_GeV4 * rest_factor / inertia
    )
    critical_density_ratio = (
        critical_clock_energy_density / clock_energy_density
    )
    return {
        "variables": ("clock_phase", "clock_rate", "dust_velocity"),
        "generator_per_k": generator, "eigenvalues_per_k": eigenvalues,
        "clock_speed_squared": speed_squared,
        "frozen_dust_speed_squared": 1.0 - response,
        "clock_energy_density_GeV4": clock_energy_density,
        "critical_clock_energy_density_GeV4": critical_clock_energy_density,
        "critical_density_ratio": critical_density_ratio,
        "clock_gradient_stable": bool(speed_squared >= 0.0),
        "growth_rate_per_k": float(max(0.0, np.max(eigenvalues.real))),
    }


def clock_kinetic_local_characteristics(
    N_background_GeV, bare_dust_density_GeV4, Theta_dot_GeV2, parameters, *,
    photon_phase_space=None, neutrino_phase_space=None, scale_factor=1.0, maximum_ell=6,
):
    """Build the local high-k clock/dust/collisionless kinetic generator.

    Radiation variables are F_l/(-q*f0_q). Frozen physical backgrounds,
    k*tau wave time, no expansion, collisions, metric or lower-derivative N
    forces. Those omissions must be restored for global cosmological
    evolution; positive real eigenvalues here diagnose a local principal
    growth mode, not a complete stability certificate or its EFT validity.
    Massless q bins are compressed exactly in the coupled brightness
    sector: spectral combinations not coupled to the clock have the usual
    free-streaming roots. Massive bins keep their distinct velocities.
    Angular truncation sets F_(L+1)=0; check convergence in L and q.

    Templates supply comoving momenta/weights, f0, f0_q and optional
    degeneracy. The monotone distribution must have -q*f0_q>=0. Neutrino
    weights follow the same unit-eigenstate/Delta N_eff contract as the
    cosmological integrator. Photons use their bare-Maxwell current in J,
    including its isotropic tilt response, not the total Hilbert current.
    The massive dispersion/current convention is first order in gN,hN.
    """
    dust = clock_dust_local_characteristics(
        N_background_GeV, bare_dust_density_GeV4, Theta_dot_GeV2, parameters
    )
    if np.ndim(scale_factor) != 0 or not np.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError("Local kinetic scale factor must be positive and finite.")
    if isinstance(maximum_ell, bool) or not isinstance(maximum_ell, (int, np.integer)) or maximum_ell < 2:
        raise ValueError("The local angular hierarchy requires an integer L>=2.")
    if max(abs(parameters.g_GeV_inv * N_background_GeV),
           abs(parameters.h_GeV_inv * N_background_GeV)) > 0.01:
        raise ValueError("Local kinetic characteristics require weak gN,hN.")
    masses, species_weights = _neutrino_hierarchy_species(parameters)
    neutrino_states = [] if neutrino_phase_space is None else list(neutrino_phase_space)
    if len(neutrino_states) != len(masses):
        raise ValueError("Local neutrino templates must match expanded species.")
    xi = parameters.h_GeV_inv * N_background_GeV
    clock_strength = 2.0 * xi / (parameters.Z_theta * Theta_dot_GeV2**2)
    records = []
    layout = {"clock_phase": (0, 1, ()), "clock_rate": (1, 2, ()), "dust_velocity": (2, 3, ())}
    state_size = 3
    kinetic_enthalpy = 0.0

    def add_species(name, template, mass, expected_weight, photon):
        nonlocal state_size, kinetic_enthalpy
        if not isinstance(template, Mapping):
            raise ValueError("Local kinetic templates must be mappings.")
        required = ("comoving_momenta_GeV", "comoving_quadrature_weights_GeV",
                    "background_distribution", "distribution_radial_gradient")
        if any(key not in template for key in required):
            raise ValueError("Local kinetic template is missing phase-space inputs.")
        momenta, weights, distribution, gradient = (
            np.asarray(template[key], dtype=float) for key in required
        )
        weight = template.get("degeneracy", expected_weight)
        if momenta.ndim != 1 or momenta.size == 0 or any(
            values.shape != momenta.shape or np.any(~np.isfinite(values))
            for values in (momenta, weights, distribution, gradient)
        ) or np.any(momenta <= 0.0) or np.any(weights < 0.0) or np.any(distribution < 0.0) or np.any(gradient > 0.0):
            raise ValueError("Local phase-space inputs must be finite monotone positive grids.")
        if not np.isclose(weight, expected_weight, rtol=1e-12, atol=0.0):
            raise ValueError("Local kinetic species weights must match the model.")
        physical_momenta = momenta / scale_factor
        measure = weight / (2.0 * np.pi**2) * weights * momenta**2 / scale_factor**3
        radial_factor = -momenta * gradient
        flux_weights = measure * physical_momenta * radial_factor
        energies = np.hypot(physical_momenta, mass)
        enthalpy = np.sum(measure * distribution * (
            energies + physical_momenta**2 / (3.0 * energies)
        ))
        if photon:
            speed = photon_group_velocity_local(N_background_GeV, parameters)
            energy_ratio = speed / (1.0 - xi**2)
            flux_ratio = speed / np.sqrt(1.0 - xi**2)
            bare_tilt = (4.0 / 3.0) * xi * energy_ratio * np.sum(
                measure * physical_momenta * distribution
            )
            enthalpy = energy_ratio * enthalpy - bare_tilt
            flux_weights *= flux_ratio
            velocities = np.full(momenta.shape, speed)
            dipole_strength = 2.0 * xi / (1.0 + xi)
        else:
            velocities = neutrino_group_velocity_local(
                physical_momenta, mass, N_background_GeV, parameters
            )
            dipole_strength = 2.0 * xi
        kinetic_enthalpy += enthalpy
        if mass == 0.0:
            velocities = velocities[:1]
            flux_weights = np.array([np.sum(flux_weights)])
        for momentum_index, (velocity, flux_weight) in enumerate(zip(velocities, flux_weights)):
            label = name if mass == 0.0 else f"{name}_q{momentum_index}"
            layout[label] = (state_size, state_size + maximum_ell + 1, (maximum_ell + 1,))
            records.append((state_size, float(velocity), float(flux_weight), dipole_strength))
            state_size += maximum_ell + 1

    if photon_phase_space is not None:
        add_species("photon", photon_phase_space, 0.0, photon_phase_space.get("degeneracy", 2.0), True)
    for index, (mass, weight, template) in enumerate(zip(masses, species_weights, neutrino_states)):
        add_species(f"neutrino_{index}", template, mass, weight, False)
    generator = np.zeros((state_size, state_size), dtype=complex)
    generator[:3, :3] = dust["generator_per_k"]
    generator[1, 0] += clock_strength * kinetic_enthalpy
    for start, velocity, flux_weight, dipole_strength in records:
        generator[1, start + 1] = -1j * clock_strength * flux_weight
        generator[start, 0] = -dipole_strength / 3.0
        generator[start + 2, 0] = -2.0 * dipole_strength / 15.0
        for ell in range(maximum_ell + 1):
            if ell > 0:
                generator[start + ell, start + ell - 1] = -1j * velocity * ell / (2.0 * ell + 1.0)
            if ell < maximum_ell:
                generator[start + ell, start + ell + 1] = -1j * velocity * (ell + 1.0) / (2.0 * ell + 1.0)
    if np.any(~np.isfinite(generator)):
        raise ValueError("Local kinetic characteristic coefficients must be finite.")
    eigenvalues = np.linalg.eigvals(generator)
    return {
        "state_layout": layout, "generator_per_k": generator,
        "eigenvalues_per_k": eigenvalues,
        "growth_rate_per_k": float(max(0.0, np.max(eigenvalues.real))),
        "frozen_matter_speed_squared": 1.0 - clock_strength * (
            bare_dust_density_GeV4 + kinetic_enthalpy
        ),
        "scope": "local high-k principal sector; no expansion, gravity or collisions",
    }


def modeled_matter_clock_current_divergence_perturbation(
    wavenumber_GeV,
    N_background_GeV,
    Theta_background_prime_GeV2,
    clock_velocity_projection,
    parameters,
    background,
    total_uncoupled_stress_moments,
):
    """Compose the clock-current source from modeled background and T^(0).

    The supplied stress moments must include all modeled uncoupled matter
    fluxes in the normal orthonormal frame. This does not fill missing
    perturbative stress or baryon/electron sectors.
    """
    if not isinstance(background, Mapping):
        raise ValueError("Background quantities must be a mapping.")
    if not isinstance(total_uncoupled_stress_moments, Mapping):
        raise ValueError("Uncoupled stress moments must be a mapping.")
    enthalpy_key = "rho_plus_pressure_matter_uncoupled_GeV4"
    flux_key = "longitudinal_flux_GeV4"
    if enthalpy_key not in background or flux_key not in total_uncoupled_stress_moments:
        raise ValueError("Background enthalpy and total uncoupled flux are required.")
    return clock_interaction_current_divergence_perturbation(
        wavenumber_GeV,
        parameters.h_GeV_inv,
        N_background_GeV,
        Theta_background_prime_GeV2,
        background[enthalpy_key],
        total_uncoupled_stress_moments[flux_key],
        clock_velocity_projection,
    )


def neutrino_energy_local(momentum_GeV, mass_GeV, N_GeV, parameters):
    """Return the local neutrino energy through first order in gN and hN."""
    if not np.isfinite(N_GeV):
        raise ValueError("The scalar field value must be finite.")
    energy = _uncoupled_particle_energy(momentum_GeV, mass_GeV)
    correction = N_GeV * neutrino_scalar_source_per_particle(
        momentum_GeV, mass_GeV, parameters
    )
    modified_energy = energy + correction
    if not np.isfinite(modified_energy) or modified_energy < 0.0:
        raise ValueError("The first-order neutrino energy is not physical.")
    return modified_energy


def photon_group_velocity_local(N_GeV, parameters):
    """Return the photon group speed in the local clock frame."""
    return photon_speed_ratio(N_GeV, parameters)


def finite_h_thomson_collision_velocity_projection(
    baryon_velocity_projection,
    clock_velocity_projection,
    N_background_GeV,
    parameters,
):
    """Return the normal-frame velocity entering the Thomson dipole source.

    Transforming the photon dipole and electron velocity to the local clock
    frame gives V_collision = V_b/c_gamma + (c_gamma - 1/c_gamma) V_u.
    """
    try:
        baryon_velocity, clock_velocity, field = np.broadcast_arrays(
            np.asarray(baryon_velocity_projection, dtype=complex),
            np.asarray(clock_velocity_projection, dtype=complex),
            np.asarray(N_background_GeV, dtype=float),
        )
    except ValueError as error:
        raise ValueError(
            "Thomson collision velocities and field must be broadcast-compatible."
        ) from error
    if (
        np.any(~np.isfinite(baryon_velocity))
        or np.any(~np.isfinite(clock_velocity))
        or np.any(~np.isfinite(field))
    ):
        raise ValueError("Thomson collision velocities and field must be finite.")

    speed = photon_group_velocity_local(field, parameters)
    xi = parameters.h_GeV_inv * field
    collision_velocity = baryon_velocity / speed + (
        -2.0 * xi / np.sqrt(1.0 - xi**2)
    ) * clock_velocity
    if np.any(~np.isfinite(collision_velocity)):
        raise ValueError("The Thomson collision-frame velocity must be finite.")
    return (
        complex(collision_velocity)
        if collision_velocity.ndim == 0
        else collision_velocity
    )


FINE_STRUCTURE_CONSTANT = 1.0 / 137.035999084
ELECTRON_MASS_GEV = 5.1099895e-4
THOMSON_CROSS_SECTION_GEV_INV2 = (
    8.0
    * np.pi
    / 3.0
    * (FINE_STRUCTURE_CONSTANT / ELECTRON_MASS_GEV) ** 2
)


def standard_thomson_opacity_per_conformal_time(
    scale_factor,
    electron_number_density_GeV3,
):
    """Return a*n_e*sigma_T for physical free-electron density n_e.

    The ionization history is supplied by the caller; this helper only
    converts that physical density to the standard conformal scattering rate.
    """
    try:
        scale_factor, electron_density = np.broadcast_arrays(
            np.asarray(scale_factor, dtype=float),
            np.asarray(electron_number_density_GeV3, dtype=float),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Scale factor and electron density must be broadcast-compatible."
        ) from error
    if (
        np.any(~np.isfinite(scale_factor))
        or np.any(scale_factor <= 0.0)
        or np.any(~np.isfinite(electron_density))
        or np.any(electron_density < 0.0)
    ):
        raise ValueError("Thomson opacity inputs must be finite and physical.")

    opacity = (
        scale_factor
        * electron_density
        * THOMSON_CROSS_SECTION_GEV_INV2
    )
    if np.any(~np.isfinite(opacity)):
        raise ValueError("The standard Thomson opacity must be finite.")
    return float(opacity) if opacity.ndim == 0 else opacity


def finite_h_thomson_cross_section_ratio(N_background_GeV, parameters):
    """Return the stationary-electron Thomson cross-section ratio.

    The charged-particle worldline action with minimal charge coupling gives
    an inertial mass ratio 1 + (g + h)N at small velocity. The modified
    Maxwell outgoing Green function contributes an amplitude factor
    1/(1 - hN); equal incident and scattered impedances then give the squared
    factors below. N is treated as locally constant. This is a
    stationary-target ratio; the linear bulk-velocity dipole is handled
    separately, and recoil corrections are neglected.
    """
    field = np.asarray(N_background_GeV, dtype=float)
    photon_group_velocity_local(field, parameters)
    xi = parameters.h_GeV_inv * field
    electron_inertial_mass_ratio = 1.0 + (
        parameters.g_GeV_inv + parameters.h_GeV_inv
    ) * field
    if (
        np.any(~np.isfinite(electron_inertial_mass_ratio))
        or np.any(electron_inertial_mass_ratio <= 0.0)
    ):
        raise ValueError("The effective electron inertia must stay positive.")
    ratio = 1.0 / (
        (1.0 - xi) ** 2 * electron_inertial_mass_ratio**2
    )
    return float(ratio) if ratio.ndim == 0 else ratio


def finite_h_thomson_opacity_per_conformal_time(
    standard_opacity_per_conformal_time, N_background_GeV, parameters
):
    """Return the stationary-electron Thomson rate per conformal time.

    The cross-section ratio follows from the photon action and the charged
    worldline inertia in the Thomson limit. Multiplication by group speed
    converts it to a rate. The linear moving-electron dipole source is
    handled separately; recoil and second-order velocity terms are omitted.
    """
    try:
        standard_opacity, field = np.broadcast_arrays(
            np.asarray(standard_opacity_per_conformal_time, dtype=float),
            np.asarray(N_background_GeV, dtype=float),
        )
    except ValueError as error:
        raise ValueError(
            "Thomson opacity and field values must be broadcast-compatible."
        ) from error
    if (
        np.any(~np.isfinite(standard_opacity))
        or np.any(standard_opacity < 0.0)
        or np.any(~np.isfinite(field))
    ):
        raise ValueError("Thomson opacity inputs must be finite and physical.")

    photon_speed = photon_group_velocity_local(field, parameters)
    cross_section_ratio = finite_h_thomson_cross_section_ratio(
        field, parameters
    )
    effective_opacity = standard_opacity * photon_speed * cross_section_ratio
    if np.any(~np.isfinite(effective_opacity)):
        raise ValueError("The modified Thomson opacity must be finite.")
    return (
        float(effective_opacity)
        if effective_opacity.ndim == 0
        else effective_opacity
    )


def neutrino_group_velocity_local(
    momentum_GeV, mass_GeV, N_GeV, parameters
):
    """Return dE_nu/dp through first order in gN and hN."""
    try:
        momentum, mass, field = np.broadcast_arrays(
            np.asarray(momentum_GeV, dtype=float),
            np.asarray(mass_GeV, dtype=float),
            np.asarray(N_GeV, dtype=float),
        )
    except ValueError as error:
        raise ValueError(
            "Momentum, mass, and scalar-field values must be broadcast-compatible."
        ) from error
    if (
        np.any(~np.isfinite(momentum))
        or np.any(momentum < 0.0)
        or np.any(~np.isfinite(mass))
        or np.any(mass < 0.0)
        or np.any(~np.isfinite(field))
    ):
        raise ValueError("Momentum, mass, and scalar-field values must be physical.")

    energy = np.hypot(momentum, mass)
    momentum_fraction = np.divide(
        momentum, energy, out=np.zeros_like(energy), where=energy > 0.0
    )
    mass_fraction = np.divide(
        mass, energy, out=np.zeros_like(energy), where=energy > 0.0
    )
    velocity = momentum_fraction * (
        1.0
        - parameters.g_GeV_inv * field * mass_fraction**2
        - parameters.h_GeV_inv * field
    )
    if np.any(~np.isfinite(velocity)):
        raise ValueError("The neutrino group velocity must be finite.")
    return float(velocity) if velocity.ndim == 0 else velocity


def neutromatherion_material_geometry(metric_covariant, clock_velocity, N_GeV, parameters):
    """Construct the first-order material geometry of the current trial action.

    g_material=(1+2gN)*g+2hN*u_cov*u_cov. Expanding minimally coupled
    matter in this metric reproduces gN*T_trace+hN*T_uu to first order.
    Its inverse/determinant are computed numerically for mass-shell checks;
    their higher-order terms are NOT a derived completion of the action.
    In particular its exact photon cone differs at second order from the
    separately implemented Maxwell action linear in hN. This is an explicit
    weak-coupling geometric representation, not a new Einstein equation.
    """
    metric = np.asarray(metric_covariant, dtype=float)
    velocity = np.asarray(clock_velocity, dtype=float)
    if metric.shape != (4, 4) or velocity.shape != (4,) or (
        np.any(~np.isfinite(metric)) or np.any(~np.isfinite(velocity))
        or not np.allclose(metric, metric.T, rtol=0.0, atol=1e-12)
        or np.ndim(N_GeV) != 0 or not np.isfinite(N_GeV)
    ):
        raise ValueError("Material geometry requires finite metric, clock and field inputs.")
    signature = np.linalg.eigvalsh(metric)
    if signature[0] >= 0.0 or signature[1] <= 0.0:
        raise ValueError("The base metric must have signature (-,+,+,+).")
    if velocity[0] <= 0.0 or not np.isclose(velocity @ metric @ velocity, -1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("The material clock must be future-directed unit timelike.")
    if max(abs(parameters.g_GeV_inv * N_GeV), abs(parameters.h_GeV_inv * N_GeV)) > 0.01:
        raise ValueError("The material geometry map requires |gN|,|hN|<=0.01.")
    conformal = 1.0 + 2.0 * parameters.g_GeV_inv * N_GeV
    disformal = 2.0 * parameters.h_GeV_inv * N_GeV
    if conformal <= 0.0 or conformal - disformal <= 0.0:
        raise ValueError("The material geometry must retain a Lorentzian cone.")
    clock_covector = metric @ velocity
    material_metric = conformal * metric + disformal * np.outer(clock_covector, clock_covector)
    return {
        "metric_covariant": material_metric,
        "metric_contravariant": np.linalg.inv(material_metric),
        "conformal_factor": conformal, "disformal_factor": disformal,
        "scope": "first-order material-frame representation; higher orders unspecified",
    }


def material_geometry_hamiltonian(canonical_momentum_GeV, mass_GeV, geometry):
    """Return future-branch E=-p_0 from g_material^(mu nu)p_mu p_nu=-m^2.

    Uses the time coordinate of the supplied geometry, not an automatically
    chosen proper-time observer. Restricts to a timelike time basis and
    spacelike constant-time slices; ergoregions need a different treatment.
    """
    momentum = np.asarray(canonical_momentum_GeV, dtype=float)
    if momentum.shape != (3,) or np.any(~np.isfinite(momentum)) or (
        np.ndim(mass_GeV) != 0 or not np.isfinite(mass_GeV) or mass_GeV < 0.0
        or not isinstance(geometry, Mapping)
    ):
        raise ValueError("Mass-shell inputs must be a finite 3-momentum, nonnegative mass and geometry.")
    metric = np.asarray(geometry["metric_covariant"], dtype=float)
    inverse = np.asarray(geometry["metric_contravariant"], dtype=float)
    if metric.shape != (4, 4) or inverse.shape != (4, 4) or (
        np.any(~np.isfinite(metric)) or np.any(~np.isfinite(inverse))
        or metric[0, 0] >= 0.0 or inverse[0, 0] >= 0.0
        or not np.allclose(metric @ inverse, np.eye(4), rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("The Hamiltonian requires a consistent material time cone.")
    shift_projection = inverse[0, 1:] @ momentum
    spatial_energy = momentum @ inverse[1:, 1:] @ momentum + mass_GeV**2
    discriminant = shift_projection**2 - inverse[0, 0] * spatial_energy
    if not np.isfinite(discriminant) or discriminant <= 0.0:
        raise ValueError("The mass shell must contain a nonzero future-directed state.")
    energy = (shift_projection - np.sqrt(discriminant)) / inverse[0, 0]
    if not np.isfinite(energy) or energy <= 0.0:
        raise ValueError("The material-frame canonical energy must be positive and finite.")
    return float(energy)


def material_geometry_phase_space_flow(canonical_momentum_GeV, mass_GeV, geometry,
                                       metric_coordinate_derivative=None):
    """Return the canonical Liouville flow for the supplied material geometry.

    metric_coordinate_derivative[alpha,mu,nu]=partial_alpha g_material,mu,nu
    with coordinate order (time,x,y,z). If omitted, the geometry is locally
    constant. Hamilton's equations give dx^i/dt=p^i/p^0 and
    dp_i/dt=-partial_i H; partial_alpha H is obtained by differentiating
    the mass-shell constraint at fixed canonical spatial momentum.
    Thus Df/Dt|N=partial_t f+velocity.grad_x f+force.grad_p f. Collisions
    remain separate and require the same physical frame and time units.
    An explicitly changing background exchanges energy: dH/dt=partial_t H.
    This is a transport definition, not an equation determining g_material.
    """
    energy = material_geometry_hamiltonian(canonical_momentum_GeV, mass_GeV, geometry)
    momentum = np.asarray(canonical_momentum_GeV, dtype=float)
    derivative = np.zeros((4, 4, 4)) if metric_coordinate_derivative is None else np.asarray(
        metric_coordinate_derivative, dtype=float
    )
    if derivative.shape != (4, 4, 4) or np.any(~np.isfinite(derivative)) or not np.allclose(
        derivative, derivative.swapaxes(1, 2), rtol=0.0, atol=1e-12
    ):
        raise ValueError("Material metric derivatives must be finite symmetric coordinate tensors.")
    inverse = np.asarray(geometry["metric_contravariant"], dtype=float)
    covector = np.concatenate(([-energy], momentum))
    ray = inverse @ covector
    if ray[0] <= 0.0:
        raise ValueError("Material transport requires a future-directed mass shell.")
    inverse_derivative = -np.einsum("ij,ajk,kl->ail", inverse, derivative, inverse)
    energy_gradient = np.einsum("aij,i,j->a", inverse_derivative, covector, covector) / (2.0 * ray[0])
    return {
        "hamiltonian_GeV": energy,
        "coordinate_velocity": ray[1:] / ray[0],
        "canonical_force_GeV2": -energy_gradient[1:],
        "explicit_energy_derivative_GeV2": float(energy_gradient[0]),
    }


def photon_hamiltonian_perturbation(
    comoving_momentum_GeV,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    frame_velocity_projection,
    parameters,
):
    """Return delta H_gamma in Newtonian gauge to first order in perturbations."""
    momentum = np.asarray(comoving_momentum_GeV, dtype=float)
    values = (N_background_GeV, delta_N_GeV, psi, phi, frame_velocity_projection)
    if (
        np.any(~np.isfinite(momentum))
        or np.any(momentum < 0.0)
        or not all(np.all(np.isfinite(value)) for value in values)
    ):
        raise ValueError("Photon Hamiltonian perturbations must be finite and physical.")
    speed = photon_speed_ratio(N_background_GeV, parameters)
    speed_derivative = speed * photon_speed_log_derivative(
        N_background_GeV, parameters
    )
    xi = parameters.h_GeV_inv * np.asarray(N_background_GeV)
    return momentum * (
        speed * (psi + phi)
        + speed_derivative * delta_N_GeV
        + (2.0 * xi / (1.0 + xi)) * frame_velocity_projection
    )


def photon_hamiltonian_mode_coefficients(
    comoving_momentum_GeV,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    clock_velocity_projection,
    parameters,
):
    """Return A_gamma and B_gamma for delta_H_gamma = A_gamma + B_gamma*mu.

    clock_velocity_projection is the scalar Fourier velocity component along
    k; the angular factor mu is applied to B_gamma by the hierarchy.
    """
    try:
        momentum, field, delta_field, lapse, curvature, clock_velocity = (
            np.broadcast_arrays(
                np.asarray(comoving_momentum_GeV, dtype=float),
                np.asarray(N_background_GeV, dtype=float),
                np.asarray(delta_N_GeV, dtype=complex),
                np.asarray(psi, dtype=complex),
                np.asarray(phi, dtype=complex),
                np.asarray(clock_velocity_projection, dtype=complex),
            )
        )
    except ValueError as error:
        raise ValueError("Photon mode inputs must have compatible shapes.") from error
    if (
        np.any(~np.isfinite(momentum))
        or np.any(momentum < 0.0)
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(delta_field))
        or np.any(~np.isfinite(lapse))
        or np.any(~np.isfinite(curvature))
        or np.any(~np.isfinite(clock_velocity))
    ):
        raise ValueError("Photon mode inputs must be finite and physical.")

    speed = photon_speed_ratio(field, parameters)
    speed_derivative = speed * photon_speed_log_derivative(field, parameters)
    monopole = momentum * (
        speed * (lapse + curvature) + speed_derivative * delta_field
    )
    xi = parameters.h_GeV_inv * field
    dipole = momentum * (2.0 * xi / (1.0 + xi)) * clock_velocity
    return monopole, dipole


def neutrino_hamiltonian_perturbation(
    comoving_momentum_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    frame_velocity_projection,
    parameters,
):
    """Return delta H_nu in Newtonian gauge at first order in gN and hN."""
    values = (
        comoving_momentum_GeV,
        mass_GeV,
        scale_factor,
        N_background_GeV,
        delta_N_GeV,
        psi,
        phi,
        frame_velocity_projection,
    )
    if not all(np.all(np.isfinite(value)) for value in values):
        raise ValueError("Neutrino Hamiltonian perturbations must be finite.")
    if comoving_momentum_GeV < 0.0 or mass_GeV < 0.0 or scale_factor <= 0.0:
        raise ValueError("Momentum and mass must be nonnegative and a must be positive.")

    physical_momentum = comoving_momentum_GeV / scale_factor
    energy = neutrino_energy_local(
        physical_momentum, mass_GeV, N_background_GeV, parameters
    )
    group_velocity = neutrino_group_velocity_local(
        physical_momentum, mass_GeV, N_background_GeV, parameters
    )
    scalar_response = neutrino_scalar_source_per_particle(
        physical_momentum, mass_GeV, parameters
    )
    frame_response = (
        2.0
        * parameters.h_GeV_inv
        * N_background_GeV
        * physical_momentum
        * frame_velocity_projection
    )
    return scale_factor * (
        psi * energy
        + phi * physical_momentum * group_velocity
        + delta_N_GeV * scalar_response
        + frame_response
    )


def neutrino_hamiltonian_mode_coefficients(
    comoving_momenta_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    clock_velocity_projection,
    parameters,
):
    """Return A_nu and B_nu for delta_H_nu = A_nu + B_nu*mu."""
    try:
        momentum, mass, scale, field, delta_field, lapse, curvature, clock_velocity = (
            np.broadcast_arrays(
                np.asarray(comoving_momenta_GeV, dtype=float),
                np.asarray(mass_GeV, dtype=float),
                np.asarray(scale_factor, dtype=float),
                np.asarray(N_background_GeV, dtype=float),
                np.asarray(delta_N_GeV, dtype=complex),
                np.asarray(psi, dtype=complex),
                np.asarray(phi, dtype=complex),
                np.asarray(clock_velocity_projection, dtype=complex),
            )
        )
    except ValueError as error:
        raise ValueError("Neutrino mode inputs must have compatible shapes.") from error
    if (
        np.any(~np.isfinite(momentum))
        or np.any(momentum < 0.0)
        or np.any(~np.isfinite(mass))
        or np.any(mass < 0.0)
        or np.any(~np.isfinite(scale))
        or np.any(scale <= 0.0)
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(delta_field))
        or np.any(~np.isfinite(lapse))
        or np.any(~np.isfinite(curvature))
        or np.any(~np.isfinite(clock_velocity))
    ):
        raise ValueError("Neutrino mode inputs must be finite and physical.")

    physical_momentum = momentum / scale
    uncoupled_energy = np.hypot(physical_momentum, mass)
    scalar_response = np.divide(
        parameters.g_GeV_inv * mass**2,
        uncoupled_energy,
        out=np.zeros_like(uncoupled_energy),
        where=uncoupled_energy > 0.0,
    ) - parameters.h_GeV_inv * uncoupled_energy
    energy = uncoupled_energy + field * scalar_response
    momentum_fraction = np.divide(
        physical_momentum,
        uncoupled_energy,
        out=np.zeros_like(uncoupled_energy),
        where=uncoupled_energy > 0.0,
    )
    mass_fraction = np.divide(
        mass,
        uncoupled_energy,
        out=np.zeros_like(uncoupled_energy),
        where=uncoupled_energy > 0.0,
    )
    group_velocity = momentum_fraction * (
        1.0
        - parameters.g_GeV_inv * field * mass_fraction**2
        - parameters.h_GeV_inv * field
    )
    if (
        np.any(~np.isfinite(energy))
        or np.any(energy < 0.0)
        or np.any(~np.isfinite(group_velocity))
        or np.any(group_velocity < 0.0)
    ):
        raise ValueError("The first-order neutrino dispersion is not physical.")

    monopole = scale * (
        lapse * energy
        + curvature * physical_momentum * group_velocity
        + delta_field * scalar_response
    )
    dipole = (
        scale
        * 2.0
        * parameters.h_GeV_inv
        * field
        * physical_momentum
        * clock_velocity
    )
    return monopole, dipole


def neutrino_worldline_hilbert_clock_contact_transport_source(
    comoving_momenta_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    clock_velocity_projection,
    background_distribution,
    distribution_radial_gradient,
    wavenumber_GeV,
    parameters,
):
    """Return the number-conserving radial source implied by the Hilbert contact.

    The worldline clock-tilt contact has spectral flux
    Q_contact(q) = -2 h N V_Theta E (1 + p^2/(3 m^2)) f0. Representing its
    transfer in the collisionless hierarchy as a q-space divergence gives a
    zero number moment and energy moment -i k Q_contact. The comoving radial
    current is -2 i k h N V_Theta a^2 q E^2 (1 + p^2/(3 m^2)) f0.
    """
    try:
        momentum, distribution, radial_gradient = np.broadcast_arrays(
            np.asarray(comoving_momenta_GeV, dtype=float),
            np.asarray(background_distribution, dtype=float),
            np.asarray(distribution_radial_gradient, dtype=float),
        )
    except ValueError as error:
        raise ValueError("Neutrino contact inputs must have compatible shapes.") from error
    scalar_values = (
        mass_GeV,
        scale_factor,
        N_background_GeV,
        clock_velocity_projection,
        wavenumber_GeV,
    )
    if (
        momentum.ndim != 1
        or momentum.size == 0
        or np.any(~np.isfinite(momentum))
        or np.any(momentum <= 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.any(~np.isfinite(radial_gradient))
        or any(np.ndim(value) != 0 or not np.isfinite(value) for value in scalar_values)
        or mass_GeV <= 0.0
        or scale_factor <= 0.0
        or wavenumber_GeV < 0.0
    ):
        raise ValueError("Neutrino contact inputs must be finite and physical.")

    physical_momentum = momentum / scale_factor
    energy = np.hypot(physical_momentum, mass_GeV)
    momentum_squared = physical_momentum**2
    energy_squared = energy**2
    coupling_weight = parameters.g_GeV_inv + parameters.h_GeV_inv * (
        momentum_squared / mass_GeV**2 - 1.0
    )
    coupling_weight_prime = (
        2.0
        * parameters.h_GeV_inv
        * physical_momentum
        / (scale_factor * mass_GeV**2)
    )
    coupling_weight_second_prime = (
        2.0 * parameters.h_GeV_inv / (scale_factor**2 * mass_GeV**2)
    )
    energy_prime = physical_momentum / (scale_factor * energy)
    energy_second_prime = mass_GeV**2 / (
        scale_factor**2 * energy**3
    )
    weight_prime = energy_prime * (
        1.0 + N_background_GeV * coupling_weight
    ) + energy * N_background_GeV * coupling_weight_prime
    weight_second_prime = (
        energy_second_prime * (1.0 + N_background_GeV * coupling_weight)
        + 2.0
        * energy_prime
        * N_background_GeV
        * coupling_weight_prime
        + energy
        * N_background_GeV
        * coupling_weight_second_prime
    )
    contact_weight = energy * (
        1.0 + momentum_squared / (3.0 * mass_GeV**2)
    )
    contact_weight_prime = (
        physical_momentum
        / (scale_factor * energy)
        * (1.0 + momentum_squared / (3.0 * mass_GeV**2))
        + energy
        * 2.0
        * physical_momentum
        / (3.0 * scale_factor * mass_GeV**2)
    )
    contact_kernel = momentum**2 * contact_weight / weight_prime
    contact_kernel_prime = (
        (2.0 * momentum * contact_weight + momentum**2 * contact_weight_prime)
        / weight_prime
        - momentum**2
        * contact_weight
        * weight_second_prime
        / weight_prime**2
    )
    if (
        np.any(~np.isfinite(contact_kernel))
        or np.any(~np.isfinite(contact_kernel_prime))
        or np.any(weight_prime <= 0.0)
    ):
        raise ValueError("The neutrino Hilbert energy weight must increase with momentum.")
    radial_current_prime = (
        -2j
        * wavenumber_GeV
        * parameters.h_GeV_inv
        * N_background_GeV
        * clock_velocity_projection
        * (contact_kernel_prime * distribution + contact_kernel * radial_gradient)
    )
    return radial_current_prime / momentum**2


def neutrino_scalar_mode_rhs(
    distribution_multipoles,
    wavenumber,
    comoving_momenta_GeV,
    mass_GeV,
    scale_factor,
    distribution_radial_gradient,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    clock_velocity_projection,
    next_multipole,
    parameters,
    background_distribution=None,
):
    """Return the canonical collisionless massive/null scalar hierarchy RHS.

    Multipoles and radial gradients use comoving momentum q; the local
    dispersion and group velocity use canonical p=q/a. The on-shell
    Legendre velocity response cancels the fixed-worldline contacts, so no
    radial dilation is added. background_distribution is retained for API
    compatibility. This helper does not close the Einstein constraints.
    """
    hamiltonian_monopole, hamiltonian_dipole = (
        neutrino_hamiltonian_mode_coefficients(
            comoving_momenta_GeV,
            mass_GeV,
            scale_factor,
            N_background_GeV,
            delta_N_GeV,
            psi,
            phi,
            clock_velocity_projection,
            parameters,
        )
    )
    group_velocity = neutrino_group_velocity_local(
        np.asarray(comoving_momenta_GeV, dtype=float) / scale_factor,
        mass_GeV,
        N_background_GeV,
        parameters,
    )
    multipole_rhs = scalar_mode_multipole_rhs(
        distribution_multipoles,
        wavenumber,
        group_velocity,
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_multipole,
    )
    return multipole_rhs


def collisionless_fourier_transport_rhs(
    delta_distribution,
    wavenumber,
    direction_cosine,
    group_velocity,
    delta_hamiltonian,
    distribution_radial_gradient,
    collision_term=0.0,
):
    """Evaluate the linear Fourier-space Liouville RHS for isotropic f0."""
    wave_number = np.asarray(wavenumber, dtype=float)
    cosine = np.asarray(direction_cosine, dtype=float)
    velocity = np.asarray(group_velocity, dtype=float)
    distribution = np.asarray(delta_distribution)
    hamiltonian = np.asarray(delta_hamiltonian)
    radial_gradient = np.asarray(distribution_radial_gradient)
    collisions = np.asarray(collision_term)
    if (
        np.any(~np.isfinite(wave_number))
        or np.any(wave_number < 0.0)
        or np.any(~np.isfinite(cosine))
        or np.any(np.abs(cosine) > 1.0)
        or np.any(~np.isfinite(velocity))
        or np.any(velocity < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(~np.isfinite(hamiltonian))
        or np.any(~np.isfinite(radial_gradient))
        or np.any(~np.isfinite(collisions))
    ):
        raise ValueError("Fourier transport inputs must be finite and physical.")
    streaming = -1j * wave_number * cosine * velocity * distribution
    force = 1j * wave_number * cosine * hamiltonian * radial_gradient
    return streaming + force + collisions


def collisionless_multipole_streaming_rhs(
    multipoles,
    wavenumber,
    group_velocity,
    source_multipoles,
    next_multipole,
):
    """Stream plain Legendre or scalar E-mode moments with explicit closure.

    The convention is delta_f(mu) = sum_ell (2 ell + 1) F_ell P_ell(mu).
    Scalar E-mode moments use Q_E(mu) = (1 - mu**2) times the same series.
    """
    multipoles = np.asarray(multipoles, dtype=complex)
    sources = np.asarray(source_multipoles, dtype=complex)
    if (
        multipoles.ndim < 1
        or multipoles.shape[-1] == 0
        or sources.shape != multipoles.shape
        or np.any(~np.isfinite(multipoles))
        or np.any(~np.isfinite(sources))
    ):
        raise ValueError("Multipoles and streaming parameters must be physical.")
    try:
        leading_shape = multipoles.shape[:-1]
        wave_number = np.broadcast_to(
            np.asarray(wavenumber, dtype=float), leading_shape
        )
        velocity = np.broadcast_to(
            np.asarray(group_velocity, dtype=float), leading_shape
        )
    except ValueError as error:
        raise ValueError(
            "Wavenumber and velocity must match the leading moment shape."
        ) from error
    if (
        not np.all(np.isfinite(wave_number))
        or not np.all(np.isfinite(velocity))
        or np.any(wave_number < 0.0)
        or np.any(velocity < 0.0)
    ):
        raise ValueError("Wavenumber and velocity must be finite and nonnegative.")
    try:
        upper_multipole = np.broadcast_to(
            np.asarray(next_multipole, dtype=complex), multipoles.shape[:-1]
        )
    except ValueError as error:
        raise ValueError("next_multipole must match the leading moment shape.") from error
    if np.any(~np.isfinite(upper_multipole)):
        raise ValueError("next_multipole must be finite.")

    streaming_moments = np.zeros_like(multipoles)
    maximum_ell = multipoles.shape[-1] - 1
    for ell in range(maximum_ell + 1):
        lower = ell * multipoles[..., ell - 1] if ell > 0 else 0.0
        upper = (
            (ell + 1) * multipoles[..., ell + 1]
            if ell < maximum_ell
            else (ell + 1) * upper_multipole
        )
        streaming_moments[..., ell] = (lower + upper) / (2 * ell + 1)
    streaming_rate = (wave_number * velocity)[..., np.newaxis]
    return -1j * streaming_rate * streaming_moments + sources


def free_streaming_bessel_closure(
    multipoles,
    wavenumber_GeV,
    free_streaming_distance_GeVinv,
):
    """Estimate F_(L+1) with the late-time free-streaming Bessel recurrence.

    For x = k * chi, the plane-wave convention used here gives
    F_(L+1) = F_(L-1) - i * (2L + 1) * F_L / x. The closure is smoothly
    activated from x=L to x=2L to avoid its small-x singularity. chi is the
    caller-integrated group-velocity distance along the particle trajectory.
    """
    multipoles = np.asarray(multipoles, dtype=complex)
    if (
        multipoles.ndim < 1
        or multipoles.shape[-1] < 2
        or np.any(~np.isfinite(multipoles))
    ):
        raise ValueError("At least two finite multipoles are required.")
    try:
        leading_shape = multipoles.shape[:-1]
        wave_number = np.broadcast_to(
            np.asarray(wavenumber_GeV, dtype=float), leading_shape
        )
        distance = np.broadcast_to(
            np.asarray(free_streaming_distance_GeVinv, dtype=float), leading_shape
        )
    except ValueError as error:
        raise ValueError(
            "Wavenumber and free-streaming distance must match the leading shape."
        ) from error
    if (
        np.any(~np.isfinite(wave_number))
        or np.any(wave_number < 0.0)
        or np.any(~np.isfinite(distance))
        or np.any(distance < 0.0)
    ):
        raise ValueError("Closure parameters must be finite and nonnegative.")

    maximum_ell = multipoles.shape[-1] - 1
    phase = wave_number * distance
    if np.any(~np.isfinite(phase)):
        raise ValueError("Free-streaming phase must be finite.")
    safe_phase = np.where(phase > 0.0, phase, 1.0)
    recurrence = (
        multipoles[..., -2]
        - 1j * (2 * maximum_ell + 1) * multipoles[..., -1] / safe_phase
    )
    transition = np.clip((phase - maximum_ell) / maximum_ell, 0.0, 1.0)
    activation = transition**2 * (3.0 - 2.0 * transition)
    return activation * recurrence


def free_streaming_multipole_streaming_rhs(
    multipoles,
    wavenumber,
    group_velocity,
    source_multipoles,
    free_streaming_distance_GeVinv,
):
    """Evaluate the streaming hierarchy using the Bessel upper-moment closure."""
    next_multipole = free_streaming_bessel_closure(
        multipoles,
        wavenumber,
        free_streaming_distance_GeVinv,
    )
    return collisionless_multipole_streaming_rhs(
        multipoles,
        wavenumber,
        group_velocity,
        source_multipoles,
        next_multipole,
    )


def free_streaming_distance_history(
    log_scale_factor,
    conformal_hubble_GeV,
    group_velocity,
):
    """Accumulate chi(x) = integral v/(a H) dx on a sampled background.

    The first axis of ``group_velocity`` is the background history; trailing
    axes, such as a comoving-momentum grid, are preserved in the result.
    The trapezoidal integral returns distances in GeV^-1.
    """
    log_scale_factor = np.asarray(log_scale_factor, dtype=float)
    conformal_hubble = np.asarray(conformal_hubble_GeV, dtype=float)
    group_velocity = np.asarray(group_velocity, dtype=float)
    if (
        log_scale_factor.ndim != 1
        or log_scale_factor.size < 2
        or np.any(~np.isfinite(log_scale_factor))
        or np.any(np.diff(log_scale_factor) <= 0.0)
    ):
        raise ValueError("log_scale_factor must be a finite, increasing history.")
    if (
        conformal_hubble.shape != log_scale_factor.shape
        or np.any(~np.isfinite(conformal_hubble))
        or np.any(conformal_hubble <= 0.0)
    ):
        raise ValueError("Conformal Hubble values must be finite, positive, and match the history.")
    if (
        group_velocity.ndim < 1
        or group_velocity.shape[0] != log_scale_factor.size
        or np.any(~np.isfinite(group_velocity))
        or np.any(group_velocity < 0.0)
    ):
        raise ValueError("Group velocities must be finite, nonnegative, and time-first.")

    trailing_dimensions = (1,) * (group_velocity.ndim - 1)
    conformal_hubble = conformal_hubble.reshape(
        (log_scale_factor.size,) + trailing_dimensions
    )
    integrand = group_velocity / conformal_hubble
    step_shape = (log_scale_factor.size - 1,) + trailing_dimensions
    increments = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(
        log_scale_factor
    ).reshape(step_shape)
    distance = np.zeros_like(group_velocity, dtype=float)
    distance[1:] = np.cumsum(increments, axis=0)
    return distance


def integrate_free_streaming_multipoles(
    log_scale_factor,
    initial_multipoles,
    wavenumber_GeV,
    conformal_hubble_GeV,
    group_velocity_history,
    source_multipole_history,
    *,
    method="DOP853",
    rtol=1e-9,
    atol=1e-12,
    max_step=np.inf,
):
    """Integrate a Bessel-closed hierarchy on a caller-supplied background.

    Background velocities, conformal Hubble values, and source multipoles are
    linearly interpolated from the supplied log-scale-factor grid. Source
    multipoles are per conformal time; the returned moments are time-first.
    This does not evolve the background or compute the source multipoles.
    """
    log_scale_factor = np.asarray(log_scale_factor, dtype=float)
    initial_multipoles = np.asarray(initial_multipoles, dtype=complex)
    if (
        log_scale_factor.ndim != 1
        or log_scale_factor.size < 2
        or np.any(~np.isfinite(log_scale_factor))
        or np.any(np.diff(log_scale_factor) <= 0.0)
    ):
        raise ValueError("log_scale_factor must be a finite, increasing history.")
    if (
        initial_multipoles.ndim < 1
        or initial_multipoles.shape[-1] < 2
        or np.any(~np.isfinite(initial_multipoles))
    ):
        raise ValueError("At least two finite initial multipoles are required.")

    time_count = log_scale_factor.size
    leading_shape = initial_multipoles.shape[:-1]
    conformal_hubble = np.asarray(conformal_hubble_GeV, dtype=float)
    if (
        conformal_hubble.shape != log_scale_factor.shape
        or np.any(~np.isfinite(conformal_hubble))
        or np.any(conformal_hubble <= 0.0)
    ):
        raise ValueError("Conformal Hubble values must be finite, positive, and match the history.")

    velocities = np.asarray(group_velocity_history, dtype=float)
    if velocities.shape == log_scale_factor.shape and leading_shape:
        velocities = velocities.reshape(
            (time_count,) + (1,) * len(leading_shape)
        )
    try:
        velocities = np.broadcast_to(
            velocities, (time_count,) + leading_shape
        ).copy()
        wave_number = np.broadcast_to(
            np.asarray(wavenumber_GeV, dtype=float), leading_shape
        )
    except ValueError as error:
        raise ValueError(
            "Velocities and wavenumber must match the leading multipole shape."
        ) from error
    if (
        np.any(~np.isfinite(velocities))
        or np.any(velocities < 0.0)
        or np.any(~np.isfinite(wave_number))
        or np.any(wave_number < 0.0)
    ):
        raise ValueError("Velocities and wavenumber must be finite and nonnegative.")

    sources = np.asarray(source_multipole_history, dtype=complex)
    expected_source_shape = (time_count,) + initial_multipoles.shape
    if sources.shape == initial_multipoles.shape:
        sources = np.broadcast_to(sources, expected_source_shape).copy()
    if sources.shape != expected_source_shape or np.any(~np.isfinite(sources)):
        raise ValueError("Source history must be finite and match the time/multipole shape.")

    if (
        not np.isfinite(rtol)
        or rtol <= 0.0
        or not np.isfinite(atol)
        or atol <= 0.0
        or np.isnan(max_step)
        or max_step <= 0.0
    ):
        raise ValueError("Solver tolerances and max_step must be positive.")

    distance_history = free_streaming_distance_history(
        log_scale_factor,
        conformal_hubble,
        velocities,
    )
    interpolate_options = {
        "kind": "linear",
        "axis": 0,
        "bounds_error": True,
        "assume_sorted": True,
    }
    hubble_at = interp1d(log_scale_factor, conformal_hubble, **interpolate_options)
    velocity_at = interp1d(log_scale_factor, velocities, **interpolate_options)
    source_at = interp1d(log_scale_factor, sources, **interpolate_options)
    distance_at = interp1d(
        log_scale_factor, distance_history, **interpolate_options
    )

    state_size = initial_multipoles.size
    initial_state = np.concatenate(
        (initial_multipoles.real.ravel(), initial_multipoles.imag.ravel())
    )

    def hierarchy_rhs(log_a, packed_state):
        moments = (
            packed_state[:state_size]
            + 1j * packed_state[state_size:]
        ).reshape(initial_multipoles.shape)
        derivative_tau = free_streaming_multipole_streaming_rhs(
            moments,
            wave_number,
            velocity_at(log_a),
            source_at(log_a),
            distance_at(log_a),
        )
        derivative_log_a = derivative_tau / float(hubble_at(log_a))
        return np.concatenate(
            (derivative_log_a.real.ravel(), derivative_log_a.imag.ravel())
        )

    solution = solve_ivp(
        hierarchy_rhs,
        (log_scale_factor[0], log_scale_factor[-1]),
        initial_state,
        method=method,
        t_eval=log_scale_factor,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    integrated_state = (
        solution.y[:state_size] + 1j * solution.y[state_size:]
    )
    multipole_history = integrated_state.T.reshape(
        (solution.t.size,) + initial_multipoles.shape
    )
    return {
        "solution": solution,
        "multipoles": multipole_history,
        "free_streaming_distance_GeVinv": distance_at(solution.t),
    }


def collisionless_hamiltonian_force_multipoles(
    wavenumber,
    distribution_radial_gradient,
    isotropic_hamiltonian_perturbation,
    dipole_hamiltonian_perturbation,
    maximum_ell,
):
    """Project the scalar-mode force source for delta_H = A + B mu."""
    if (
        isinstance(maximum_ell, (bool, np.bool_))
        or not isinstance(maximum_ell, (int, np.integer))
        or maximum_ell < 0
    ):
        raise ValueError("maximum_ell must be a nonnegative integer.")
    try:
        wave_number, radial_gradient, monopole, dipole = np.broadcast_arrays(
            np.asarray(wavenumber, dtype=float),
            np.asarray(distribution_radial_gradient, dtype=float),
            np.asarray(isotropic_hamiltonian_perturbation, dtype=complex),
            np.asarray(dipole_hamiltonian_perturbation, dtype=complex),
        )
    except ValueError as error:
        raise ValueError("Force-source inputs must have compatible shapes.") from error
    if (
        np.any(~np.isfinite(wave_number))
        or np.any(wave_number < 0.0)
        or np.any(~np.isfinite(radial_gradient))
        or np.any(~np.isfinite(monopole))
        or np.any(~np.isfinite(dipole))
    ):
        raise ValueError("Force-source inputs must be finite and physical.")

    source_multipoles = np.zeros(
        wave_number.shape + (maximum_ell + 1,), dtype=complex
    )
    prefactor = 1j * wave_number * radial_gradient
    source_multipoles[..., 0] = prefactor * dipole / 3.0
    if maximum_ell >= 1:
        source_multipoles[..., 1] = prefactor * monopole / 3.0
    if maximum_ell >= 2:
        source_multipoles[..., 2] = 2.0 * prefactor * dipole / 15.0
    return source_multipoles


def scalar_mode_multipole_rhs(
    multipoles,
    wavenumber,
    group_velocity,
    distribution_radial_gradient,
    hamiltonian_monopole,
    hamiltonian_dipole,
    next_multipole,
    collision_multipoles=0.0,
):
    """Combine streaming, Hamiltonian forcing, and supplied collision moments."""
    multipoles = np.asarray(multipoles, dtype=complex)
    if multipoles.ndim < 1 or multipoles.shape[-1] == 0:
        raise ValueError("At least one Legendre multipole is required.")
    maximum_ell = multipoles.shape[-1] - 1
    force_multipoles = collisionless_hamiltonian_force_multipoles(
        wavenumber,
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        maximum_ell,
    )
    try:
        collisions = np.broadcast_to(
            np.asarray(collision_multipoles, dtype=complex), multipoles.shape
        )
    except ValueError as error:
        raise ValueError("Collision moments must match the multipole shape.") from error
    return collisionless_multipole_streaming_rhs(
        multipoles,
        wavenumber,
        group_velocity,
        force_multipoles + collisions,
        next_multipole,
    )


def photon_scalar_intensity_multipole_rhs(
    intensity_multipoles,
    wavenumber,
    comoving_momenta_GeV,
    distribution_radial_gradient,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    clock_velocity_projection,
    next_multipole,
    parameters,
    collision_multipoles=0.0,
    background_distribution=None,
):
    """Return finite-h photon intensity RHS with caller-supplied collisions.

    The Hamiltonian and streaming speed use the modified Maxwell action.
    This helper does not calculate photon-electron scattering or provide a
    finite-h Thomson collision kernel. Canonical Liouville transport needs
    no additional radial dilation: the fixed-clock-gradient Hilbert contact
    cancels the isotropic mode response in the complete photon momentum.
    """
    hamiltonian_monopole, hamiltonian_dipole = (
        photon_hamiltonian_mode_coefficients(
            comoving_momenta_GeV,
            N_background_GeV,
            delta_N_GeV,
            psi,
            phi,
            clock_velocity_projection,
            parameters,
        )
    )
    intensity_rhs = scalar_mode_multipole_rhs(
        intensity_multipoles,
        wavenumber,
        photon_group_velocity_local(N_background_GeV, parameters),
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_multipole,
        collision_multipoles,
    )
    return intensity_rhs


def photon_clock_frame_contact_transport_source(
    comoving_momenta_GeV,
    background_distribution,
    distribution_radial_gradient,
    wavenumber_GeV,
    N_background_GeV,
    clock_velocity_projection,
    parameters,
):
    """Return zero: canonical photon transport has no extra contact source.

    Retained for callers of the former radial-dilation helper. That dilation
    followed a metric variation with a fixed contravariant clock direction,
    not the fixed Theta gradient required by the action. The corrected
    Hilbert tilt contact belongs in stress, not in canonical Liouville flow.
    """
    try:
        momentum, distribution, radial_gradient, wavenumber, field, velocity = (
            np.broadcast_arrays(
                np.asarray(comoving_momenta_GeV, dtype=float),
                np.asarray(background_distribution, dtype=float),
                np.asarray(distribution_radial_gradient, dtype=float),
                np.asarray(wavenumber_GeV, dtype=float),
                np.asarray(N_background_GeV, dtype=float),
                np.asarray(clock_velocity_projection, dtype=complex),
            )
        )
    except ValueError as error:
        raise ValueError(
            "Photon contact-source inputs must have compatible shapes."
        ) from error
    if (
        np.any(~np.isfinite(momentum))
        or np.any(momentum < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.any(~np.isfinite(radial_gradient))
        or np.any(~np.isfinite(wavenumber))
        or np.any(wavenumber < 0.0)
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(velocity))
    ):
        raise ValueError("Photon contact-source inputs must be finite and physical.")
    xi = parameters.h_GeV_inv * field
    if np.any(~np.isfinite(xi)) or np.any(np.abs(xi) >= 1.0):
        raise ValueError("The photon interaction strength must satisfy |hN| < 1.")
    return np.zeros_like(momentum, dtype=complex)


def photon_scalar_mode_rhs(
    intensity_multipoles,
    polarization_multipoles,
    wavenumber,
    comoving_momenta_GeV,
    distribution_radial_gradient,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    clock_velocity_projection,
    next_intensity_multipole,
    next_polarization_multipole,
    parameters,
    intensity_collision_multipoles=0.0,
    polarization_collision_multipoles=0.0,
    background_distribution=None,
):
    """Return intensity and E-mode RHSs with finite-h photon streaming.

    Both sectors use the modified photon speed. Hamiltonian forcing acts on
    intensity; collision terms for both sectors are supplied by the caller.
    The intensity monopole also receives the number-conserving radial source
    from the Maxwell Hilbert clock contact. In that regime the background
    distribution is required. No finite-h scattering or polarization
    collision kernel is calculated.
    """
    hamiltonian_monopole, hamiltonian_dipole = (
        photon_hamiltonian_mode_coefficients(
            comoving_momenta_GeV,
            N_background_GeV,
            delta_N_GeV,
            psi,
            phi,
            clock_velocity_projection,
            parameters,
        )
    )
    intensity_rhs, polarization_rhs = _standard_thomson_photon_rhs_from_collisions(
        intensity_multipoles,
        polarization_multipoles,
        wavenumber,
        photon_group_velocity_local(N_background_GeV, parameters),
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_intensity_multipole,
        next_polarization_multipole,
        intensity_collision_multipoles,
        polarization_collision_multipoles,
    )
    return intensity_rhs, polarization_rhs


def standard_thomson_scalar_collision_multipoles(
    intensity_multipoles,
    polarization_multipoles,
    comoving_momenta_GeV,
    homogeneous_distribution_derivative,
    opacity_per_conformal_time,
    baryon_velocity_projection,
):
    """Return scalar Thomson collision terms in the standard h=0 limit.

    Intensity uses plain Legendre moments; Q_E uses (1 - mu**2) times its
    Legendre series with the same spectral normalization.
    The baryon velocity is the coefficient V_b in v_b dot qhat = mu V_b.
    The polarized quadrupole source is Pi = F_2 + P_0 + P_2.
    """
    intensity = np.asarray(intensity_multipoles, dtype=complex)
    polarization = np.asarray(polarization_multipoles, dtype=complex)
    if (
        intensity.ndim < 1
        or intensity.shape[-1] < 3
        or polarization.shape != intensity.shape
        or np.any(~np.isfinite(intensity))
        or np.any(~np.isfinite(polarization))
    ):
        raise ValueError(
            "Intensity and polarization need matching multipoles through ell=2."
        )
    try:
        leading_shape = intensity.shape[:-1]
        momentum = np.broadcast_to(
            np.asarray(comoving_momenta_GeV, dtype=float), leading_shape
        )
        distribution_derivative = np.broadcast_to(
            np.asarray(homogeneous_distribution_derivative, dtype=float),
            leading_shape,
        )
        opacity = np.broadcast_to(
            np.asarray(opacity_per_conformal_time, dtype=float), leading_shape
        )
        baryon_velocity = np.broadcast_to(
            np.asarray(baryon_velocity_projection, dtype=complex), leading_shape
        )
    except ValueError as error:
        raise ValueError(
            "Thomson parameters must match the leading momentum shape."
        ) from error
    if (
        np.any(~np.isfinite(momentum))
        or np.any(momentum < 0.0)
        or np.any(~np.isfinite(distribution_derivative))
        or np.any(~np.isfinite(opacity))
        or np.any(opacity < 0.0)
        or np.any(~np.isfinite(baryon_velocity))
    ):
        raise ValueError("Thomson inputs must be finite and physical.")

    rate = opacity[..., np.newaxis]
    intensity_collisions = -rate * intensity
    intensity_collisions[..., 0] = 0.0
    intensity_collisions[..., 1] = -opacity * (
        intensity[..., 1]
        + momentum * distribution_derivative * baryon_velocity / 3.0
    )
    quadrupole_source = (
        intensity[..., 2]
        + polarization[..., 0]
        + polarization[..., 2]
    )
    intensity_collisions[..., 2] = -opacity * (
        intensity[..., 2] - quadrupole_source / 10.0
    )

    polarization_collisions = -rate * polarization
    polarization_collisions[..., 0] = -opacity * (
        polarization[..., 0] - quadrupole_source / 2.0
    )
    polarization_collisions[..., 2] = -opacity * (
        polarization[..., 2] - quadrupole_source / 10.0
    )
    return intensity_collisions, polarization_collisions


def _standard_thomson_photon_rhs_from_collisions(
    intensity_multipoles,
    polarization_multipoles,
    wavenumber,
    group_velocity,
    distribution_radial_gradient,
    hamiltonian_monopole,
    hamiltonian_dipole,
    next_intensity_multipole,
    next_polarization_multipole,
    intensity_collisions,
    polarization_collisions,
):
    intensity_rhs = scalar_mode_multipole_rhs(
        intensity_multipoles,
        wavenumber,
        group_velocity,
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_intensity_multipole,
        intensity_collisions,
    )
    try:
        polarization_sources = np.broadcast_to(
            np.asarray(polarization_collisions, dtype=complex),
            np.shape(polarization_multipoles),
        )
    except ValueError as error:
        raise ValueError(
            "Polarization collision moments must match the multipole shape."
        ) from error
    polarization_rhs = collisionless_multipole_streaming_rhs(
        polarization_multipoles,
        wavenumber,
        group_velocity,
        polarization_sources,
        next_polarization_multipole,
    )
    return intensity_rhs, polarization_rhs


def standard_thomson_scalar_photon_mode_rhs(
    intensity_multipoles,
    polarization_multipoles,
    wavenumber,
    group_velocity,
    distribution_radial_gradient,
    hamiltonian_monopole,
    hamiltonian_dipole,
    next_intensity_multipole,
    next_polarization_multipole,
    comoving_momenta_GeV,
    homogeneous_distribution_derivative,
    opacity_per_conformal_time,
    baryon_velocity_projection,
):
    """Combine photon transport with the conventional h=0 Thomson operator.

    Hamiltonian perturbations and group velocity are supplied by the caller;
    this helper does not model coupling-dependent scattering corrections.
    """
    intensity_collisions, polarization_collisions = (
        standard_thomson_scalar_collision_multipoles(
            intensity_multipoles,
            polarization_multipoles,
            comoving_momenta_GeV,
            homogeneous_distribution_derivative,
            opacity_per_conformal_time,
            baryon_velocity_projection,
        )
    )
    return _standard_thomson_photon_rhs_from_collisions(
        intensity_multipoles,
        polarization_multipoles,
        wavenumber,
        group_velocity,
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_intensity_multipole,
        next_polarization_multipole,
        intensity_collisions,
        polarization_collisions,
    )


def standard_thomson_photon_baryon_mode_rhs(
    intensity_multipoles,
    polarization_multipoles,
    wavenumber,
    group_velocity,
    distribution_radial_gradient,
    hamiltonian_monopole,
    hamiltonian_dipole,
    next_intensity_multipole,
    next_polarization_multipole,
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    homogeneous_distribution_derivative,
    opacity_per_conformal_time,
    scale_factor,
    baryon_density_GeV4,
    baryon_density_contrast,
    baryon_velocity_projection,
    conformal_hubble,
    psi,
    phi_prime,
    photon_degeneracy=2.0,
    sound_speed_squared=0.0,
    collision_velocity_projection=None,
):
    """Return standard Thomson-coupled photon and baryon scalar-mode RHSs.

    The collision momentum transfer is shared with the baryon Euler equation
    with the opposite sign. An optional collision-frame velocity changes only
    the linear dipole source; the physical baryon velocity remains unchanged.
    """
    if collision_velocity_projection is None:
        collision_velocity_projection = baryon_velocity_projection
    intensity_collisions, polarization_collisions = (
        standard_thomson_scalar_collision_multipoles(
            intensity_multipoles,
            polarization_multipoles,
            comoving_momenta_GeV,
            homogeneous_distribution_derivative,
            opacity_per_conformal_time,
            collision_velocity_projection,
        )
    )
    intensity_rhs, polarization_rhs = _standard_thomson_photon_rhs_from_collisions(
        intensity_multipoles,
        polarization_multipoles,
        wavenumber,
        group_velocity,
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_intensity_multipole,
        next_polarization_multipole,
        intensity_collisions,
        polarization_collisions,
    )
    momentum_exchange = standard_thomson_baryon_velocity_collision_source(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        intensity_collisions,
        scale_factor,
        baryon_density_GeV4,
        photon_degeneracy,
    )
    baryon_density_rhs, baryon_velocity_rhs = standard_baryon_scalar_rhs(
        baryon_density_contrast,
        baryon_velocity_projection,
        wavenumber,
        conformal_hubble,
        psi,
        phi_prime,
        momentum_exchange["baryon_velocity_source_GeV"],
        sound_speed_squared,
    )
    return {
        "intensity_multipole_rhs": intensity_rhs,
        "polarization_multipole_rhs": polarization_rhs,
        "baryon_density_contrast_rhs": baryon_density_rhs,
        "baryon_velocity_rhs": baryon_velocity_rhs,
        "photon_momentum_transfer_GeV5": momentum_exchange[
            "photon_momentum_transfer_GeV5"
        ],
        "baryon_velocity_collision_source_GeV": momentum_exchange[
            "baryon_velocity_source_GeV"
        ],
    }


def standard_thomson_finite_h_photon_baryon_mode_rhs(
    intensity_multipoles,
    polarization_multipoles,
    wavenumber,
    distribution_radial_gradient,
    N_background_GeV,
    delta_N_GeV,
    psi,
    phi,
    clock_velocity_projection,
    next_intensity_multipole,
    next_polarization_multipole,
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    homogeneous_distribution_derivative,
    opacity_per_conformal_time,
    scale_factor,
    baryon_density_GeV4,
    baryon_density_contrast,
    baryon_velocity_projection,
    conformal_hubble,
    phi_prime,
    parameters,
    photon_degeneracy=2.0,
    sound_speed_squared=0.0,
    N_background_prime_GeV2=None,
    clock_velocity_prime_GeV=0.0,
    background_distribution=None,
):
    """Compose finite-h propagation and Thomson collisions with baryon motion.

    The local-clock velocity transformation supplies the finite-h dipole
    source. Higher intensity multipoles and E-polarization use stationary
    Thomson kernels; recoil and second-order velocity terms are omitted.
    Photon momentum uses the fixed-clock-gradient Hilbert tensor; canonical
    transport has no extra radial contact source. The coupled collision
    acceleration is normalized by baryon inertia, not its rest energy.
    Supplying N_background_prime_GeV2 selects the action-coupled pressureless
    dust Euler equation, with baryon_density_GeV4 interpreted as rest density.
    That branch requires zero sound speed; omitting it retains the standard
    baryon Euler equation.
    """
    hamiltonian_monopole, hamiltonian_dipole = (
        photon_hamiltonian_mode_coefficients(
            comoving_momenta_GeV,
            N_background_GeV,
            delta_N_GeV,
            psi,
            phi,
            clock_velocity_projection,
            parameters,
        )
    )
    finite_h_opacity = finite_h_thomson_opacity_per_conformal_time(
        opacity_per_conformal_time, N_background_GeV, parameters
    )
    collision_velocity = finite_h_thomson_collision_velocity_projection(
        baryon_velocity_projection,
        clock_velocity_projection,
        N_background_GeV,
        parameters,
    )
    result = standard_thomson_photon_baryon_mode_rhs(
        intensity_multipoles,
        polarization_multipoles,
        wavenumber,
        photon_group_velocity_local(N_background_GeV, parameters),
        distribution_radial_gradient,
        hamiltonian_monopole,
        hamiltonian_dipole,
        next_intensity_multipole,
        next_polarization_multipole,
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        homogeneous_distribution_derivative,
        finite_h_opacity,
        scale_factor,
        baryon_density_GeV4,
        baryon_density_contrast,
        baryon_velocity_projection,
        conformal_hubble,
        psi,
        phi_prime,
        photon_degeneracy=photon_degeneracy,
        sound_speed_squared=sound_speed_squared,
        collision_velocity_projection=collision_velocity,
    )
    if N_background_prime_GeV2 is None:
        return result
    if sound_speed_squared != 0.0:
        raise ValueError("Coupled pressureless baryons require zero sound speed.")

    rest_mass_factor = 1.0 + parameters.eta_GeV_inv * N_background_GeV
    inertial_mass_factor = 1.0 + (
        parameters.g_GeV_inv + parameters.h_GeV_inv
    ) * N_background_GeV
    if (
        not np.isfinite(rest_mass_factor)
        or rest_mass_factor <= 0.0
        or not np.isfinite(inertial_mass_factor)
        or inertial_mass_factor <= 0.0
    ):
        raise ValueError("Coupled baryon rest energy and inertia must be positive.")
    collision_acceleration = (
        result["baryon_velocity_collision_source_GeV"] / inertial_mass_factor
    )
    baryon_density_rhs, baryon_velocity_rhs = (
        coupled_pressureless_matter_scalar_rhs(
            baryon_density_contrast,
            baryon_velocity_projection,
            wavenumber,
            conformal_hubble,
            psi,
            phi_prime,
            N_background_GeV,
            N_background_prime_GeV2,
            delta_N_GeV,
            parameters,
            clock_velocity_projection=clock_velocity_projection,
            clock_velocity_prime_GeV=clock_velocity_prime_GeV,
            collision_velocity_source=collision_acceleration,
        )
    )
    result["baryon_density_contrast_rhs"] = baryon_density_rhs
    result["baryon_velocity_rhs"] = baryon_velocity_rhs
    result["baryon_velocity_collision_source_GeV"] = collision_acceleration
    return result


def standard_thomson_baryon_velocity_collision_source(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    intensity_collision_multipoles,
    scale_factor,
    baryon_density_GeV4,
    photon_degeneracy=2.0,
):
    """Return the equal-and-opposite baryon velocity source from Thomson drag."""
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    collisions = np.asarray(intensity_collision_multipoles, dtype=complex)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or collisions.ndim != 2
        or collisions.shape[0] != momenta.size
        or collisions.shape[1] < 2
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(collisions))
        or not np.isfinite(scale_factor)
        or scale_factor <= 0.0
        or not np.isfinite(baryon_density_GeV4)
        or baryon_density_GeV4 <= 0.0
        or not np.isfinite(photon_degeneracy)
        or photon_degeneracy <= 0.0
    ):
        raise ValueError("Thomson momentum-transfer inputs must be physical.")

    photon_momentum_transfer = (
        photon_degeneracy
        / (2.0 * np.pi**2 * scale_factor**4)
        * np.sum(weights * momenta**3 * collisions[:, 1])
    )
    return {
        "photon_momentum_transfer_GeV5": photon_momentum_transfer,
        "baryon_velocity_source_GeV": (
            -photon_momentum_transfer / baryon_density_GeV4
        ),
    }


def standard_baryon_scalar_rhs(
    density_contrast,
    velocity_projection,
    wavenumber,
    conformal_hubble,
    psi,
    phi_prime,
    collision_velocity_source=0.0,
    sound_speed_squared=0.0,
):
    """Return standard Newtonian-gauge baryon continuity and Euler RHS terms.

    V_b is the Fourier velocity component along k; coupling-dependent forces
    and non-Thomson interaction terms are not included.
    """
    values = (
        density_contrast,
        velocity_projection,
        wavenumber,
        conformal_hubble,
        psi,
        phi_prime,
        collision_velocity_source,
        sound_speed_squared,
    )
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Baryon perturbation inputs must be finite.")
    if wavenumber < 0.0 or sound_speed_squared < 0.0:
        raise ValueError("Wavenumber and baryon sound speed must be nonnegative.")

    density_rhs = -1j * wavenumber * velocity_projection + 3.0 * phi_prime
    velocity_rhs = (
        -conformal_hubble * velocity_projection
        - 1j
        * wavenumber
        * (psi + sound_speed_squared * density_contrast)
        + collision_velocity_source
    )
    return density_rhs, velocity_rhs


def coupled_pressureless_matter_scalar_rhs(
    density_contrast,
    velocity_projection,
    wavenumber_GeV,
    conformal_hubble_GeV,
    psi,
    phi_prime_GeV,
    N_background_GeV,
    N_background_prime_GeV2,
    delta_N_GeV,
    parameters,
    clock_velocity_projection=0.0,
    clock_velocity_prime_GeV=0.0,
    collision_velocity_source=0.0,
):
    """Return continuity and Euler RHSs from the coupled dust worldline action.

    density_contrast follows the conserved bare particle number; use the
    stress-moment helper for the field-dependent rest-energy perturbation.
    The action gives distinct rest-energy and inertial factors, with couplings
    g-h and g+h respectively. Relative clock-frame motion contributes through
    the canonical momentum even when the background velocities are aligned.
    collision_velocity_source is an externally computed Euler acceleration,
    already normalized by the coupled dust inertia.
    """
    background_values = (
        wavenumber_GeV,
        conformal_hubble_GeV,
        N_background_GeV,
        N_background_prime_GeV2,
    )
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in background_values
    ):
        raise ValueError("Dust background inputs must be finite scalars.")
    perturbation_values = (
        density_contrast,
        velocity_projection,
        psi,
        phi_prime_GeV,
        delta_N_GeV,
        clock_velocity_projection,
        clock_velocity_prime_GeV,
        collision_velocity_source,
    )
    if any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in perturbation_values
    ):
        raise ValueError("Dust perturbations must be finite scalars.")
    if wavenumber_GeV < 0.0 or conformal_hubble_GeV < 0.0:
        raise ValueError("Wavenumber and conformal Hubble rate must be nonnegative.")

    rest_mass_factor = (
        1.0 + parameters.eta_GeV_inv * N_background_GeV
    )
    inertial_coupling = parameters.g_GeV_inv + parameters.h_GeV_inv
    inertial_mass_factor = 1.0 + inertial_coupling * N_background_GeV
    if not np.isfinite(rest_mass_factor) or rest_mass_factor <= 0.0:
        raise ValueError("The effective dust rest energy must stay positive.")
    if not np.isfinite(inertial_mass_factor) or inertial_mass_factor <= 0.0:
        raise ValueError("The effective dust inertia must stay positive.")
    mass_variation_rate = (
        inertial_coupling
        * N_background_prime_GeV2
        / inertial_mass_factor
    )
    scalar_force_potential = (
        parameters.eta_GeV_inv * delta_N_GeV / inertial_mass_factor
    )
    clock_velocity_source = (
        2.0
        * parameters.h_GeV_inv
        / inertial_mass_factor
        * (
            N_background_GeV * clock_velocity_prime_GeV
            + (
                N_background_prime_GeV2
                + conformal_hubble_GeV * N_background_GeV
            )
            * clock_velocity_projection
        )
    )
    density_rhs = -1j * wavenumber_GeV * velocity_projection + 3.0 * phi_prime_GeV
    velocity_rhs = (
        -(conformal_hubble_GeV + mass_variation_rate) * velocity_projection
        - 1j
        * wavenumber_GeV
        * (
            rest_mass_factor / inertial_mass_factor * psi
            + scalar_force_potential
        )
        + clock_velocity_source
        + collision_velocity_source
    )
    return density_rhs, velocity_rhs


def perfect_fluid_scalar_stress_moments(
    energy_density_GeV4,
    pressure_GeV4,
    density_contrast,
    velocity_projection,
    sound_speed_squared=0.0,
):
    """Return linear scalar stress moments for an isotropic perfect fluid.

    The moments use the orthonormal frame normal to constant-time slices and
    assume a barotropic pressure perturbation with no anisotropic stress.
    """
    background_values = (
        energy_density_GeV4,
        pressure_GeV4,
        sound_speed_squared,
    )
    perturbation_values = (density_contrast, velocity_projection)
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in background_values
    ) or any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in perturbation_values
    ):
        raise ValueError("Perfect-fluid stress inputs must be finite scalars.")
    if energy_density_GeV4 < 0.0 or sound_speed_squared < 0.0:
        raise ValueError("Energy density and sound speed must be nonnegative.")

    density_perturbation = energy_density_GeV4 * density_contrast
    return {
        "delta_rho_GeV4": density_perturbation,
        "delta_pressure_GeV4": sound_speed_squared * density_perturbation,
        "longitudinal_flux_GeV4": (
            energy_density_GeV4 + pressure_GeV4
        )
        * velocity_projection,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def coupled_pressureless_matter_stress_moments(
    bare_energy_density_GeV4,
    density_contrast,
    velocity_projection,
    N_background_GeV,
    delta_N_GeV,
    parameters,
    clock_velocity_projection=0.0,
):
    """Return linear dust stress moments from the coupled worldline action.

    density_contrast describes the conserved bare particle number. The
    returned density perturbation uses the rest-energy factor 1 + (g-h)N.
    The flux instead follows the inertial momentum from the action,
    rho_bare * [(1 + (g+h)N) V_m - 2 h N V_Theta], where V_Theta is the
    clock-frame velocity projection. The supplied bare density perturbation
    must already include metric/frame effects.
    """
    background_values = (bare_energy_density_GeV4, N_background_GeV)
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in background_values
    ):
        raise ValueError("Dust stress background inputs must be finite scalars.")
    perturbation_values = (
        density_contrast,
        velocity_projection,
        delta_N_GeV,
        clock_velocity_projection,
    )
    if any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in perturbation_values
    ):
        raise ValueError("Dust stress perturbations must be finite scalars.")
    if bare_energy_density_GeV4 < 0.0:
        raise ValueError("Bare dust density must be nonnegative.")

    mass_factor = 1.0 + parameters.eta_GeV_inv * N_background_GeV
    if not np.isfinite(mass_factor) or mass_factor <= 0.0:
        raise ValueError("The effective dust rest mass must stay positive.")
    inertial_mass_factor = (
        1.0
        + (parameters.g_GeV_inv + parameters.h_GeV_inv)
        * N_background_GeV
    )
    if not np.isfinite(inertial_mass_factor) or inertial_mass_factor <= 0.0:
        raise ValueError("The effective dust inertia must stay positive.")
    bare_density_perturbation = bare_energy_density_GeV4 * density_contrast
    return {
        "delta_rho_GeV4": (
            mass_factor * bare_density_perturbation
            + parameters.eta_GeV_inv * bare_energy_density_GeV4 * delta_N_GeV
        ),
        "delta_pressure_GeV4": 0.0j,
        "longitudinal_flux_GeV4": bare_energy_density_GeV4
        * (
            inertial_mass_factor * velocity_projection
            - 2.0
            * parameters.h_GeV_inv
            * N_background_GeV
            * clock_velocity_projection
        ),
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def coupled_massive_worldline_hilbert_stress_tensor(
    bare_number_density_GeV3,
    particle_mass_GeV,
    N_GeV,
    clock_four_velocity_orthonormal,
    particle_four_velocity_orthonormal,
    parameters,
):
    """Return the action-derived Hilbert tensor for massive worldlines.

    Number density is measured on the local normal-frame slice. The vectors
    are future-directed contravariant unit velocities in that orthonormal
    frame. The decomposition retains the trace and clock-frame interaction
    tensors separately for use in phase-space integration.
    """
    scalar_values = (
        bare_number_density_GeV3,
        particle_mass_GeV,
        N_GeV,
    )
    if any(
        np.ndim(value) != 0
        or not np.isreal(value)
        or not np.isfinite(value)
        for value in scalar_values
    ):
        raise ValueError("Worldline stress inputs must be finite real scalars.")
    if bare_number_density_GeV3 < 0.0 or particle_mass_GeV <= 0.0:
        raise ValueError("Require nonnegative number density and positive mass.")

    velocities = []
    for value in (
        clock_four_velocity_orthonormal,
        particle_four_velocity_orthonormal,
    ):
        vector = np.asarray(value)
        if (
            vector.shape != (4,)
            or not np.issubdtype(vector.dtype, np.number)
            or not np.isrealobj(vector)
            or np.any(~np.isfinite(vector))
        ):
            raise ValueError("Worldline four-velocities must be finite real 4-vectors.")
        velocities.append(vector.astype(float))
    clock_velocity, particle_velocity = velocities

    def minkowski_norm(vector):
        return -vector[0] ** 2 + np.dot(vector[1:], vector[1:])

    for vector in velocities:
        if vector[0] <= 0.0 or not np.isclose(
            minkowski_norm(vector), -1.0, rtol=0.0, atol=1e-10
        ):
            raise ValueError("Worldline four-velocities must be future unit timelike.")

    relative_clock_factor = (
        -clock_velocity[0] * particle_velocity[0]
        + np.dot(clock_velocity[1:], particle_velocity[1:])
    )
    measure = (
        bare_number_density_GeV3
        * particle_mass_GeV
        / particle_velocity[0]
    )
    bare_tensor = measure * np.outer(particle_velocity, particle_velocity)
    trace_interaction = (
        parameters.g_GeV_inv * N_GeV * bare_tensor
    )
    clock_interaction = (
        measure
        * parameters.h_GeV_inv
        * N_GeV
        * relative_clock_factor**2
        * (
            np.outer(particle_velocity, particle_velocity)
            - 2.0 * np.outer(clock_velocity, clock_velocity)
        )
    )
    return {
        "bare_stress_tensor_GeV4": bare_tensor,
        "trace_interaction_stress_tensor_GeV4": trace_interaction,
        "clock_interaction_stress_tensor_GeV4": clock_interaction,
        "total_stress_tensor_GeV4": (
            bare_tensor + trace_interaction + clock_interaction
        ),
    }


def uncoupled_kinetic_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    mass_GeV,
    scale_factor,
    distribution_multipoles,
    degeneracy=1.0,
):
    """Integrate delta-f contributions to local-frame uncoupled stress moments.

    Returns the density, isotropic-pressure, longitudinal-flux, and
    longitudinal-anisotropic-stress contributions from F_0, F_1, and F_2.
    Interaction stress and explicit metric/frame variations are not included.
    """
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or moments.ndim != 2
        or moments.shape[0] != momenta.size
        or moments.shape[1] < 3
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(moments))
        or not np.isfinite(mass_GeV)
        or mass_GeV < 0.0
        or not np.isfinite(scale_factor)
        or scale_factor <= 0.0
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Kinetic stress inputs must be finite and physical.")

    physical_momenta = momenta / scale_factor
    energies = np.hypot(physical_momenta, mass_GeV)
    velocities = np.divide(
        physical_momenta,
        energies,
        out=np.zeros_like(physical_momenta),
        where=energies > 0.0,
    )
    momentum_measure = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        / scale_factor**3
    )
    density = np.sum(momentum_measure * energies * moments[:, 0])
    pressure = np.sum(
        momentum_measure * physical_momenta * velocities * moments[:, 0] / 3.0
    )
    longitudinal_flux = np.sum(
        momentum_measure * physical_momenta * moments[:, 1]
    )
    anisotropic_stress = np.sum(
        momentum_measure
        * np.divide(
            2.0 * physical_momenta**2,
            3.0 * energies,
            out=np.zeros_like(physical_momenta),
            where=energies > 0.0,
        )
        * moments[:, 2]
    )
    return {
        "delta_rho_GeV4": density,
        "delta_pressure_GeV4": pressure,
        "longitudinal_flux_GeV4": longitudinal_flux,
        "longitudinal_anisotropic_stress_GeV4": anisotropic_stress,
    }


def neutrino_kinetic_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=1.0,
):
    """Return delta-f moments weighted by the background-coupled dispersion.

    Direct f_0 responses to delta-Hamiltonian, metric/frame measure changes,
    and remaining contact terms from varying the interaction action are not
    included.
    """
    if not np.isfinite(N_background_GeV):
        raise ValueError("The scalar field value must be finite.")
    uncoupled_moments = uncoupled_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        mass_GeV,
        scale_factor,
        distribution_multipoles,
        degeneracy,
    )
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    physical_momenta = momenta / scale_factor
    energies = np.hypot(physical_momenta, mass_GeV)
    scalar_response = np.divide(
        parameters.g_GeV_inv * mass_GeV**2,
        energies,
        out=np.zeros_like(energies),
        where=energies > 0.0,
    ) - parameters.h_GeV_inv * energies
    coupled_energies = energies + N_background_GeV * scalar_response
    group_velocities = neutrino_group_velocity_local(
        physical_momenta, mass_GeV, N_background_GeV, parameters
    )
    uncoupled_velocities = np.divide(
        physical_momenta,
        energies,
        out=np.zeros_like(physical_momenta),
        where=energies > 0.0,
    )
    if np.any(~np.isfinite(coupled_energies)) or np.any(coupled_energies < 0.0):
        raise ValueError("The first-order neutrino dispersion is not physical.")

    momentum_measure = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        / scale_factor**3
    )
    velocity_correction = group_velocities - uncoupled_velocities
    return {
        "delta_rho_GeV4": (
            uncoupled_moments["delta_rho_GeV4"]
            + np.sum(
                momentum_measure
                * N_background_GeV
                * scalar_response
                * moments[:, 0]
            )
        ),
        "delta_pressure_GeV4": (
            uncoupled_moments["delta_pressure_GeV4"]
            + np.sum(
                momentum_measure
                * physical_momenta
                * velocity_correction
                * moments[:, 0]
                / 3.0
            )
        ),
        "longitudinal_flux_GeV4": uncoupled_moments[
            "longitudinal_flux_GeV4"
        ],
        "longitudinal_anisotropic_stress_GeV4": (
            uncoupled_moments["longitudinal_anisotropic_stress_GeV4"]
            + np.sum(
                momentum_measure
                * (2.0 / 3.0)
                * physical_momenta
                * velocity_correction
                * moments[:, 2]
            )
        ),
    }


def neutrino_dispersion_interaction_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=1.0,
):
    """Return the fixed-clock-frame delta-f correction from neutrino dispersion.

    This is the coupled-dispersion stress minus the uncoupled kinetic stress;
    direct metric and clock-frame variations are not included.
    """
    coupled_moments = neutrino_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        mass_GeV,
        scale_factor,
        N_background_GeV,
        distribution_multipoles,
        parameters,
        degeneracy,
    )
    uncoupled_moments = uncoupled_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        mass_GeV,
        scale_factor,
        distribution_multipoles,
        degeneracy,
    )
    return {
        "delta_rho_GeV4": (
            coupled_moments["delta_rho_GeV4"]
            - uncoupled_moments["delta_rho_GeV4"]
        ),
        "delta_pressure_GeV4": (
            coupled_moments["delta_pressure_GeV4"]
            - uncoupled_moments["delta_pressure_GeV4"]
        ),
        "longitudinal_flux_GeV4": (
            coupled_moments["longitudinal_flux_GeV4"]
            - uncoupled_moments["longitudinal_flux_GeV4"]
        ),
        "longitudinal_anisotropic_stress_GeV4": (
            coupled_moments["longitudinal_anisotropic_stress_GeV4"]
            - uncoupled_moments["longitudinal_anisotropic_stress_GeV4"]
        ),
    }


def neutrino_worldline_hilbert_contact_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=1.0,
):
    """Return the Hilbert contact correction to coupled-dispersion moments.

    Assumes the background clock is aligned with the local normal. The result
    is the direct worldline interaction tensor minus the interaction already
    represented by the coupled Hamiltonian moments. It covers delta-f only;
    delta-N, clock-frame, and metric responses remain separate.
    """
    if (
        np.ndim(mass_GeV) != 0
        or not np.isreal(mass_GeV)
        or not np.isfinite(mass_GeV)
        or mass_GeV <= 0.0
    ):
        raise ValueError("The worldline contact stress requires positive mass.")

    dispersion_moments = neutrino_dispersion_interaction_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        mass_GeV,
        scale_factor,
        N_background_GeV,
        distribution_multipoles,
        parameters,
        degeneracy,
    )
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    physical_momenta = momenta / scale_factor
    energies = np.hypot(physical_momenta, mass_GeV)
    momentum_measure = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        / scale_factor**3
    )
    direct_interaction = {
        "delta_rho_GeV4": np.sum(
            momentum_measure
            * N_background_GeV
            * (
                parameters.g_GeV_inv * energies
                + parameters.h_GeV_inv
                * energies
                * (energies**2 / mass_GeV**2 - 2.0)
            )
            * moments[:, 0]
        ),
        "delta_pressure_GeV4": np.sum(
            momentum_measure
            * N_background_GeV
            * (
                parameters.g_GeV_inv * physical_momenta**2 / energies
                + parameters.h_GeV_inv
                * energies
                * physical_momenta**2
                / mass_GeV**2
            )
            * moments[:, 0]
            / 3.0
        ),
        "longitudinal_flux_GeV4": np.sum(
            momentum_measure
            * N_background_GeV
            * physical_momenta
            * (
                parameters.g_GeV_inv
                + parameters.h_GeV_inv * energies**2 / mass_GeV**2
            )
            * moments[:, 1]
        ),
        "longitudinal_anisotropic_stress_GeV4": np.sum(
            momentum_measure
            * (2.0 / 3.0)
            * N_background_GeV
            * (
                parameters.g_GeV_inv * physical_momenta**2 / energies
                + parameters.h_GeV_inv
                * energies
                * physical_momenta**2
                / mass_GeV**2
            )
            * moments[:, 2]
        ),
    }
    return {
        key: direct_interaction[key] - dispersion_moments[key]
        for key in direct_interaction
    }


def neutrino_worldline_hilbert_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=1.0,
):
    """Return action-derived delta-f stress moments for massive neutrinos.

    Combines the coupled-Hamiltonian moments with the remaining Hilbert
    contact term. Background delta-N, metric, and clock-frame responses are
    not included. These labels hold bare-worldline velocities fixed; they
    are not the on-shell canonical momenta evolved by the hierarchy. At
    fixed coupled canonical momentum use neutrino_kinetic_stress_multipoles.
    """
    kinetic_moments = neutrino_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        mass_GeV,
        scale_factor,
        N_background_GeV,
        distribution_multipoles,
        parameters,
        degeneracy,
    )
    contact_moments = neutrino_worldline_hilbert_contact_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        mass_GeV,
        scale_factor,
        N_background_GeV,
        distribution_multipoles,
        parameters,
        degeneracy,
    )
    return {
        key: kinetic_moments[key] + contact_moments[key]
        for key in kinetic_moments
    }


def neutrino_worldline_hilbert_anisotropic_stress_prime(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    mass_GeV,
    scale_factor,
    N_background_GeV,
    N_background_prime_GeV2,
    conformal_hubble_GeV,
    distribution_multipoles,
    distribution_multipole_rhs,
    parameters,
    degeneracy=1.0,
    *,
    canonical_momentum=False,
):
    """Differentiate shear in fixed-worldline or canonical momentum labels.

    The mode assembler selects canonical_momentum=True, evaluating p*v(p,N)
    and its dilution derivative after the on-shell Legendre transformation.
    The default retains the fixed-worldline projection for direct tensor tests.
    """
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    multipoles = np.asarray(distribution_multipoles, dtype=complex)
    multipole_rhs = np.asarray(distribution_multipole_rhs, dtype=complex)
    scalar_values = (
        mass_GeV,
        scale_factor,
        N_background_GeV,
        N_background_prime_GeV2,
        conformal_hubble_GeV,
        degeneracy,
    )
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or multipoles.ndim != 2
        or multipoles.shape[0] != momenta.size
        or multipoles.shape[1] < 3
        or multipole_rhs.shape != multipoles.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(multipoles))
        or np.any(~np.isfinite(multipole_rhs))
        or any(not np.isfinite(value) for value in scalar_values)
        or mass_GeV < 0.0
        or scale_factor <= 0.0
        or conformal_hubble_GeV < 0.0
        or degeneracy <= 0.0
    ):
        raise ValueError("Neutrino shear-derivative inputs must be finite and physical.")

    physical_momenta = momenta / scale_factor
    phase_space_measure = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        / scale_factor**3
    )
    if mass_GeV == 0.0:
        photon_cone_speed = 1.0 - parameters.h_GeV_inv * N_background_GeV
        if photon_cone_speed <= 0.0:
            raise ValueError("The massless-neutrino cone speed must be positive.")
        shear_weight = (
            phase_space_measure
            * (2.0 / 3.0)
            * physical_momenta
            * photon_cone_speed
        )
        shear_weight_prime = (
            phase_space_measure
            * (2.0 / 3.0)
            * physical_momenta
            * (
                -4.0 * conformal_hubble_GeV * photon_cone_speed
                - parameters.h_GeV_inv * N_background_prime_GeV2
            )
        )
        return np.sum(
            shear_weight * multipole_rhs[:, 2]
            + shear_weight_prime * multipoles[:, 2]
        )

    energies = np.hypot(physical_momenta, mass_GeV)
    if canonical_momentum:
        velocity = neutrino_group_velocity_local(
            physical_momenta, mass_GeV, N_background_GeV, parameters
        )
        velocity_momentum_derivative = (
            mass_GeV**2 / energies**3 * (1.0 - parameters.h_GeV_inv * N_background_GeV)
            - parameters.g_GeV_inv * N_background_GeV * mass_GeV**2
            * (mass_GeV**2 - 2.0 * physical_momenta**2) / energies**5
        )
        velocity_field_derivative = -physical_momenta / energies * (
            parameters.g_GeV_inv * mass_GeV**2 / energies**2 + parameters.h_GeV_inv
        )
        shear_weight = phase_space_measure * (2.0 / 3.0) * physical_momenta * velocity
        shear_weight_prime = phase_space_measure * (2.0 / 3.0) * (
            -4.0 * conformal_hubble_GeV * physical_momenta * velocity
            - conformal_hubble_GeV * physical_momenta**2 * velocity_momentum_derivative
            + physical_momenta * velocity_field_derivative * N_background_prime_GeV2
        )
        return np.sum(
            shear_weight * multipole_rhs[:, 2] + shear_weight_prime * multipoles[:, 2]
        )
    interaction_weight = 1.0 + N_background_GeV * (
        parameters.g_GeV_inv
        + parameters.h_GeV_inv * energies**2 / mass_GeV**2
    )
    interaction_weight_prime = (
        N_background_prime_GeV2
        * (
            parameters.g_GeV_inv
            + parameters.h_GeV_inv * energies**2 / mass_GeV**2
        )
        - 2.0
        * parameters.h_GeV_inv
        * N_background_GeV
        * conformal_hubble_GeV
        * physical_momenta**2
        / mass_GeV**2
    )
    shear_weight = (
        phase_space_measure
        * (2.0 / 3.0)
        * physical_momenta**2
        / energies
        * interaction_weight
    )
    shear_weight_prime = phase_space_measure * (2.0 / 3.0) * (
        (
            -5.0
            * conformal_hubble_GeV
            * physical_momenta**2
            / energies
            + conformal_hubble_GeV
            * physical_momenta**4
            / energies**3
        )
        * interaction_weight
        + physical_momenta**2
        / energies
        * interaction_weight_prime
    )
    return np.sum(
        shear_weight * multipole_rhs[:, 2]
        + shear_weight_prime * multipoles[:, 2]
    )


def photon_kinetic_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=2.0,
):
    """Return fixed-background photon dispersion and ray-current moments.

    The ray flux H*v differs from canonical Hilbert momentum when hN is
    nonzero. Use photon_action_stress_perturbation_moments for Einstein
    stress. Responses to delta-N and metric/frame perturbations are separate.
    """
    uncoupled_moments = uncoupled_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        0.0,
        scale_factor,
        distribution_multipoles,
        degeneracy,
    )
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    physical_momenta = momenta / scale_factor
    momentum_measure = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        / scale_factor**3
    )
    speed_correction = photon_speed - 1.0
    return {
        "delta_rho_GeV4": (
            uncoupled_moments["delta_rho_GeV4"]
            + np.sum(
                momentum_measure
                * speed_correction
                * physical_momenta
                * moments[:, 0]
            )
        ),
        "delta_pressure_GeV4": (
            uncoupled_moments["delta_pressure_GeV4"]
            + np.sum(
                momentum_measure
                * speed_correction
                * physical_momenta
                * moments[:, 0]
                / 3.0
            )
        ),
        "longitudinal_flux_GeV4": (
            photon_speed**2
            * uncoupled_moments["longitudinal_flux_GeV4"]
        ),
        "longitudinal_anisotropic_stress_GeV4": (
            uncoupled_moments["longitudinal_anisotropic_stress_GeV4"]
            + np.sum(
                momentum_measure
                * (2.0 / 3.0)
                * speed_correction
                * physical_momenta
                * moments[:, 2]
            )
        ),
    }


def photon_maxwell_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=2.0,
):
    """Return delta-f moments of T^(0)_gamma on the modified photon cone.

    For a local plane-wave mode, the Maxwell energy and anisotropic-stress
    weight is E_gamma/(1 - (hN)^2), while its Poynting-flux weight is
    E_gamma/sqrt(1 - (hN)^2). Direct metric/frame responses are not included.
    """
    uncoupled_moments = uncoupled_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        0.0,
        scale_factor,
        distribution_multipoles,
        degeneracy,
    )
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    moments = np.asarray(distribution_multipoles, dtype=complex)
    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    maxwell_energy_ratio = photon_speed / (1.0 - xi**2)
    maxwell_flux_ratio = photon_speed / np.sqrt(1.0 - xi**2)
    density = (
        maxwell_energy_ratio * uncoupled_moments["delta_rho_GeV4"]
    )
    return {
        "delta_rho_GeV4": density,
        "delta_pressure_GeV4": density / 3.0,
        "longitudinal_flux_GeV4": (
            maxwell_flux_ratio
            * uncoupled_moments["longitudinal_flux_GeV4"]
        ),
        "longitudinal_anisotropic_stress_GeV4": (
            maxwell_energy_ratio
            * uncoupled_moments[
                "longitudinal_anisotropic_stress_GeV4"
            ]
        ),
    }


def photon_interaction_stress_multipoles(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    scale_factor,
    N_background_GeV,
    distribution_multipoles,
    parameters,
    degeneracy=2.0,
):
    """Return the fixed-background delta-f stress from the hN interaction."""
    uncoupled_moments = uncoupled_kinetic_stress_multipoles(
        comoving_momenta_GeV,
        comoving_quadrature_weights_GeV,
        0.0,
        scale_factor,
        distribution_multipoles,
        degeneracy,
    )
    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    interaction_energy_ratio = (
        -xi**2 * photon_speed / (1.0 - xi**2)
    )
    interaction_flux_ratio = xi / (1.0 + xi)
    density = (
        interaction_energy_ratio * uncoupled_moments["delta_rho_GeV4"]
    )
    return {
        "delta_rho_GeV4": density,
        "delta_pressure_GeV4": density / 3.0,
        "longitudinal_flux_GeV4": (
            interaction_flux_ratio
            * uncoupled_moments["longitudinal_flux_GeV4"]
        ),
        "longitudinal_anisotropic_stress_GeV4": (
            interaction_energy_ratio
            * uncoupled_moments[
                "longitudinal_anisotropic_stress_GeV4"
            ]
        ),
    }


def photon_interaction_hilbert_stress_tensor(
    field_strength,
    metric_covariant,
    clock_velocity,
    N_background_GeV,
    parameters,
):
    """Return the covariant Hilbert tensor of the photon hN interaction.

    The variation holds F_mu_nu and N fixed and varies the metric while
    holding the clock gradient partial_mu Theta fixed. The supplied unit
    velocity is u^mu=-g^(mu nu)partial_nu Theta/sqrt(-(partial Theta)^2).
    Varying a renormalized fixed contravariant direction instead would omit
    the transverse clock response and give the wrong momentum tensor.
    """
    field = np.asarray(field_strength, dtype=float)
    metric = np.asarray(metric_covariant, dtype=float)
    velocity = np.asarray(clock_velocity, dtype=float)
    if (
        field.shape != (4, 4)
        or metric.shape != (4, 4)
        or velocity.shape != (4,)
        or np.any(~np.isfinite(field))
        or np.any(~np.isfinite(metric))
        or np.any(~np.isfinite(velocity))
        or np.ndim(N_background_GeV) != 0
        or not np.isfinite(N_background_GeV)
        or not np.allclose(metric, metric.T, rtol=0.0, atol=1e-12)
        or not np.allclose(field, -field.T, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("Photon Hilbert-stress inputs must be finite tensors.")

    metric_eigenvalues = np.linalg.eigvalsh(metric)
    if metric_eigenvalues[0] >= 0.0 or metric_eigenvalues[1] <= 0.0:
        raise ValueError("The photon metric must have signature (-,+,+,+).")
    velocity_norm = velocity @ metric @ velocity
    if not np.isclose(velocity_norm, -1.0, rtol=1e-10, atol=1e-12):
        raise ValueError("The photon clock velocity must be unit-normalized.")

    inverse_metric = np.linalg.inv(metric)
    electric_field = field @ velocity
    electric_squared = electric_field @ inverse_metric @ electric_field
    field_squared = np.sum(
        field * (inverse_metric @ field @ inverse_metric)
    )
    energy_density = electric_squared + 0.25 * field_squared
    field_contraction = field @ inverse_metric @ field.T
    covariant_velocity = metric @ velocity
    clock_contraction = field_contraction @ velocity
    interaction_strength = parameters.h_GeV_inv * N_background_GeV
    if not np.isfinite(interaction_strength):
        raise ValueError("The photon interaction strength must be finite.")

    return interaction_strength * (
        metric * energy_density
        - 2.0 * np.outer(electric_field, electric_field)
        - field_contraction
        - 2.0 * (
            np.outer(clock_contraction, covariant_velocity)
            + np.outer(covariant_velocity, clock_contraction)
        )
        - 2.0
        * electric_squared
        * np.outer(covariant_velocity, covariant_velocity)
    )


def neutrino_background_dispersion_stress_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    N_background_GeV,
    delta_N_GeV,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return the fixed-local-momentum f0*delta-N neutrino stress response."""
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or not np.isfinite(mass_GeV)
        or mass_GeV < 0.0
        or not np.isfinite(N_background_GeV)
        or np.ndim(delta_N_GeV) != 0
        or not np.isfinite(delta_N_GeV)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Neutrino dispersion-response inputs must be physical.")

    uncoupled_energy = np.hypot(momenta, mass_GeV)
    energy_response = np.divide(
        parameters.g_GeV_inv * mass_GeV**2,
        uncoupled_energy,
        out=np.zeros_like(uncoupled_energy),
        where=uncoupled_energy > 0.0,
    ) - parameters.h_GeV_inv * uncoupled_energy
    coupled_energy = uncoupled_energy + N_background_GeV * energy_response
    group_velocity = neutrino_group_velocity_local(
        momenta, mass_GeV, N_background_GeV, parameters
    )
    velocity_response = -parameters.g_GeV_inv * np.divide(
        mass_GeV**2 * momenta,
        uncoupled_energy**3,
        out=np.zeros_like(uncoupled_energy),
        where=uncoupled_energy > 0.0,
    ) - parameters.h_GeV_inv * np.divide(
        momenta,
        uncoupled_energy,
        out=np.zeros_like(uncoupled_energy),
        where=uncoupled_energy > 0.0,
    )
    if np.any(~np.isfinite(coupled_energy)) or np.any(coupled_energy < 0.0):
        raise ValueError("The first-order neutrino dispersion is not physical.")

    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    return {
        "delta_rho_GeV4": delta_N_GeV
        * np.sum(phase_space_weights * energy_response),
        "delta_pressure_GeV4": delta_N_GeV
        * np.sum(phase_space_weights * momenta * velocity_response / 3.0),
        "longitudinal_flux_GeV4": 0.0j,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def neutrino_worldline_hilbert_background_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    N_background_GeV,
    delta_N_GeV,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return the fixed-local-momentum Hilbert response to f0*delta-N.

    Adds the aligned-clock worldline contact to the Hamiltonian dispersion
    response. Spatial-metric, lapse, and clock-frame responses are separate.
    """
    if (
        np.ndim(mass_GeV) != 0
        or not np.isreal(mass_GeV)
        or not np.isfinite(mass_GeV)
        or mass_GeV <= 0.0
    ):
        raise ValueError("The worldline response requires positive mass.")

    dispersion_response = neutrino_background_dispersion_stress_moments(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        mass_GeV,
        N_background_GeV,
        delta_N_GeV,
        background_distribution,
        parameters,
        degeneracy,
    )
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    energies = np.hypot(momenta, mass_GeV)
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    contact_energy_response = np.sum(
        phase_space_weights
        * momenta**2
        / energies
        * (
            parameters.g_GeV_inv
            + parameters.h_GeV_inv * energies**2 / mass_GeV**2
        )
    )
    contact_pressure_response = np.sum(
        phase_space_weights
        * momenta**2
        / energies
        * (
            parameters.g_GeV_inv * (1.0 + mass_GeV**2 / energies**2)
            + parameters.h_GeV_inv * (1.0 + energies**2 / mass_GeV**2)
        )
        / 3.0
    )
    return {
        "delta_rho_GeV4": (
            dispersion_response["delta_rho_GeV4"]
            + delta_N_GeV * contact_energy_response
        ),
        "delta_pressure_GeV4": (
            dispersion_response["delta_pressure_GeV4"]
            + delta_N_GeV * contact_pressure_response
        ),
        "longitudinal_flux_GeV4": dispersion_response[
            "longitudinal_flux_GeV4"
        ],
        "longitudinal_anisotropic_stress_GeV4": dispersion_response[
            "longitudinal_anisotropic_stress_GeV4"
        ],
    }


def neutrino_spatial_metric_measure_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    N_background_GeV,
    curvature_perturbation,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return isotropic f0 stress responses to the spatial metric measure.

    Includes only p = q/[a(1 - Phi)] and its phase-space measure change;
    lapse, clock-frame, and direct Hamiltonian responses are separate.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or not np.isfinite(mass_GeV)
        or mass_GeV < 0.0
        or not np.isfinite(N_background_GeV)
        or np.ndim(curvature_perturbation) != 0
        or not np.isfinite(curvature_perturbation)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Neutrino metric-response inputs must be physical.")

    energies = np.hypot(momenta, mass_GeV)
    energy_response = np.divide(
        parameters.g_GeV_inv * mass_GeV**2,
        energies,
        out=np.zeros_like(energies),
        where=energies > 0.0,
    ) - parameters.h_GeV_inv * energies
    coupled_energies = energies + N_background_GeV * energy_response
    group_velocities = neutrino_group_velocity_local(
        momenta, mass_GeV, N_background_GeV, parameters
    )
    velocity_derivative = np.divide(
        mass_GeV**2,
        energies**3,
        out=np.zeros_like(energies),
        where=energies > 0.0,
    )
    velocity_derivative += N_background_GeV * (
        -parameters.g_GeV_inv
        * np.divide(
            mass_GeV**2 * (mass_GeV**2 - 2.0 * momenta**2),
            energies**5,
            out=np.zeros_like(energies),
            where=energies > 0.0,
        )
        - parameters.h_GeV_inv
        * np.divide(
            mass_GeV**2,
            energies**3,
            out=np.zeros_like(energies),
            where=energies > 0.0,
        )
    )
    if (
        np.any(~np.isfinite(coupled_energies))
        or np.any(coupled_energies < 0.0)
        or np.any(~np.isfinite(velocity_derivative))
    ):
        raise ValueError("The first-order neutrino dispersion is not physical.")

    phase_space_weights = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        * distribution
    )
    density_response = 3.0 * coupled_energies + momenta * group_velocities
    pressure_response = (
        (4.0 / 3.0) * momenta * group_velocities
        + momenta**2 * velocity_derivative / 3.0
    )
    return {
        "delta_rho_GeV4": curvature_perturbation
        * np.sum(phase_space_weights * density_response),
        "delta_pressure_GeV4": curvature_perturbation
        * np.sum(phase_space_weights * pressure_response),
        "longitudinal_flux_GeV4": 0.0j,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def neutrino_worldline_hilbert_spatial_metric_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    N_background_GeV,
    curvature_perturbation,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return the aligned-clock Hilbert response to f0 spatial curvature.

    Adds the spatial-measure variation of the worldline contact to the
    coupled-Hamiltonian response. Lapse and clock-frame responses are separate.
    """
    if (
        np.ndim(mass_GeV) != 0
        or not np.isreal(mass_GeV)
        or not np.isfinite(mass_GeV)
        or mass_GeV <= 0.0
    ):
        raise ValueError("The worldline response requires positive mass.")

    dispersion_response = neutrino_spatial_metric_measure_response_moments(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        mass_GeV,
        N_background_GeV,
        curvature_perturbation,
        background_distribution,
        parameters,
        degeneracy,
    )
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    energies = np.hypot(momenta, mass_GeV)
    velocity_squared = momenta**2 / energies**2
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    contact_density_response = np.sum(
        phase_space_weights
        * momenta**2
        / energies
        * (
            parameters.g_GeV_inv * (5.0 - velocity_squared)
            + parameters.h_GeV_inv
            * energies**2
            / mass_GeV**2
            * (5.0 + velocity_squared)
        )
    )
    contact_pressure_response = np.sum(
        phase_space_weights
        * momenta**2
        / (3.0 * energies)
        * (
            parameters.g_GeV_inv
            * (
                5.0
                - velocity_squared
                + mass_GeV**2
                / energies**2
                * (5.0 - 3.0 * velocity_squared)
            )
            + parameters.h_GeV_inv
            * (
                5.0
                - velocity_squared
                + energies**2
                / mass_GeV**2
                * (5.0 + velocity_squared)
            )
        )
    )
    return {
        "delta_rho_GeV4": (
            dispersion_response["delta_rho_GeV4"]
            + curvature_perturbation
            * N_background_GeV
            * contact_density_response
        ),
        "delta_pressure_GeV4": (
            dispersion_response["delta_pressure_GeV4"]
            + curvature_perturbation
            * N_background_GeV
            * contact_pressure_response
        ),
        "longitudinal_flux_GeV4": dispersion_response[
            "longitudinal_flux_GeV4"
        ],
        "longitudinal_anisotropic_stress_GeV4": dispersion_response[
            "longitudinal_anisotropic_stress_GeV4"
        ],
    }


def neutrino_worldline_hilbert_clock_frame_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    mass_GeV,
    N_background_GeV,
    frame_velocity_projection,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return the linear f0 Hilbert response to a clock-frame tilt.

    The background clock is aligned with the local normal and the distribution
    is isotropic in that frame. At first order only the longitudinal flux is
    nonzero; the Hamiltonian depends on the relative clock velocity quadratically.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(mass_GeV) != 0
        or not np.isreal(mass_GeV)
        or not np.isfinite(mass_GeV)
        or mass_GeV <= 0.0
        or np.ndim(N_background_GeV) != 0
        or not np.isreal(N_background_GeV)
        or not np.isfinite(N_background_GeV)
        or np.ndim(frame_velocity_projection) != 0
        or not np.isfinite(frame_velocity_projection)
        or np.ndim(degeneracy) != 0
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Neutrino clock-frame inputs must be physical.")

    energies = np.hypot(momenta, mass_GeV)
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    flux_response = -2.0 * (
        parameters.h_GeV_inv
        * N_background_GeV
        * frame_velocity_projection
        * np.sum(
            phase_space_weights
            * energies
            * (1.0 + momenta**2 / (3.0 * mass_GeV**2))
        )
    )
    return {
        "delta_rho_GeV4": 0.0j,
        "delta_pressure_GeV4": 0.0j,
        "longitudinal_flux_GeV4": flux_response,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def neutrino_null_hilbert_clock_frame_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    frame_velocity_projection,
    background_distribution,
    parameters,
    degeneracy=1.0,
):
    """Return the isotropic-f0 Hilbert response to a null-clock tilt.

    Write A=1+2gN and B=hN. At fixed clock field, metric variation of the
    einbein action gives T_H^(mu nu) proportional to
    A*Xdot^mu*Xdot^nu - 2B*(u.Xdot)^2*u^mu*u^nu. In the normal frame with a
    small clock tilt w, the ray velocity is (1-B)*n + 2B*w. The 2B*w flux
    cancels the explicit u^mu*u^nu contact at first order, leaving an
    isotropic angular average of n, which vanishes. The Hamiltonian dipole
    2B*p*(n.w) still sources the Boltzmann hierarchy.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    scalar_values = (N_background_GeV, frame_velocity_projection, degeneracy)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or any(np.ndim(value) != 0 or not np.isfinite(value) for value in scalar_values)
        or degeneracy <= 0.0
    ):
        raise ValueError("Null-neutrino clock inputs must be finite and physical.")
    cone_speed = 1.0 - parameters.h_GeV_inv * N_background_GeV
    if not np.isfinite(cone_speed) or cone_speed <= 0.0:
        raise ValueError("The null-neutrino cone speed must be positive.")
    return {
        "delta_rho_GeV4": 0.0j,
        "delta_pressure_GeV4": 0.0j,
        "longitudinal_flux_GeV4": 0.0j,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def photon_background_dispersion_stress_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    delta_N_GeV,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the fixed-local-momentum f0*delta-N photon stress response."""
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or not np.isfinite(N_background_GeV)
        or np.ndim(delta_N_GeV) != 0
        or not np.isfinite(delta_N_GeV)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon dispersion-response inputs must be physical.")

    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    speed_response = -parameters.h_GeV_inv * photon_speed / (1.0 - xi**2)
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    density_response = np.sum(
        phase_space_weights * speed_response * momenta
    )
    return {
        "delta_rho_GeV4": delta_N_GeV * density_response,
        "delta_pressure_GeV4": delta_N_GeV * density_response / 3.0,
        "longitudinal_flux_GeV4": 0.0j,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def photon_maxwell_background_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    delta_N_GeV,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return fixed-local-momentum f0*delta-N moments of T^(0)_gamma."""
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or not np.isfinite(N_background_GeV)
        or np.ndim(delta_N_GeV) != 0
        or not np.isfinite(delta_N_GeV)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Maxwell stress-response inputs must be physical.")

    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    density_response = (
        parameters.h_GeV_inv
        * photon_speed
        * momenta
        * (2.0 * xi - 1.0)
        / (1.0 - xi**2) ** 2
    )
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    density = delta_N_GeV * np.sum(phase_space_weights * density_response)
    return {
        "delta_rho_GeV4": density,
        "delta_pressure_GeV4": density / 3.0,
        "longitudinal_flux_GeV4": 0.0j,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def photon_interaction_background_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    delta_N_GeV,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the fixed-local-momentum f0*delta-N interaction stress."""
    total_response = photon_background_dispersion_stress_moments(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        N_background_GeV,
        delta_N_GeV,
        background_distribution,
        parameters,
        degeneracy,
    )
    maxwell_response = photon_maxwell_background_response_moments(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        N_background_GeV,
        delta_N_GeV,
        background_distribution,
        parameters,
        degeneracy,
    )
    return {
        moment_name: total_response[moment_name] - maxwell_response[moment_name]
        for moment_name in total_response
    }


def photon_spatial_metric_measure_response_moments(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    scale_factor,
    N_background_GeV,
    curvature_perturbation,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return isotropic f0 responses to the spatial momentum measure.

    Includes only local momentum and phase-space measure changes from
    g_ij = a^2 (1 - 2 Phi) delta_ij, separately for total, Maxwell, and
    interaction photon energy weights. It excludes delta-H and frame terms.
    """
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        distribution.shape != momenta.shape
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(N_background_GeV) != 0
        or not np.isfinite(N_background_GeV)
        or np.ndim(curvature_perturbation) != 0
        or not np.isfinite(curvature_perturbation)
    ):
        raise ValueError("Photon metric-response inputs must be physical.")

    isotropic_multipoles = np.zeros((momenta.size, 3), dtype=complex)
    isotropic_multipoles[:, 0] = distribution
    uncoupled_moments = uncoupled_kinetic_stress_multipoles(
        momenta,
        weights,
        0.0,
        scale_factor,
        isotropic_multipoles,
        degeneracy,
    )
    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    maxwell_ratio = photon_speed / (1.0 - xi**2)
    base_density = uncoupled_moments["delta_rho_GeV4"]
    sector_densities = {
        "modified_action": photon_speed * base_density,
        "maxwell": maxwell_ratio * base_density,
        "interaction": -xi**2 * maxwell_ratio * base_density,
    }
    return {
        sector: {
            "delta_rho_GeV4": 4.0 * curvature_perturbation * density,
            "delta_pressure_GeV4": (
                4.0 * curvature_perturbation * density / 3.0
            ),
            "longitudinal_flux_GeV4": 0.0j,
            "longitudinal_anisotropic_stress_GeV4": 0.0j,
        }
        for sector, density in sector_densities.items()
    }


def isotropic_fluid_scalar_source(rho_GeV4, pressure_GeV4, parameters):
    """Return -g T^mu_mu - h T_uu for an isotropic fluid in the u frame."""
    if not np.isfinite(rho_GeV4) or not np.isfinite(pressure_GeV4):
        raise ValueError("Fluid density and pressure must be finite.")
    return (
        parameters.eta_GeV_inv * rho_GeV4
        - 3.0 * parameters.g_GeV_inv * pressure_GeV4
    )


def isotropic_fluid_scalar_source_perturbation(
    delta_rho_GeV4,
    delta_pressure_GeV4,
    parameters,
):
    """Contract complete clock-frame density and pressure perturbations.

    The component has an isotropic background. Any required metric and frame
    variations must already be included in the supplied moments.
    """
    values = (delta_rho_GeV4, delta_pressure_GeV4)
    if any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in values
    ):
        raise ValueError("Scalar-source perturbations must be finite scalars.")
    return (
        parameters.eta_GeV_inv * delta_rho_GeV4
        - 3.0 * parameters.g_GeV_inv * delta_pressure_GeV4
    )


def photon_clock_frame_stress_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    frame_velocity_projection,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return isotropic f0 moments of the photon ray-energy current response.

    Uses H times the group velocity for the ray-energy current in the
    nondispersive geometric-optics limit, not total Hilbert momentum. The
    action stress assembler includes the mode and explicit-clock responses
    whose isotropic canonical tilt flux cancels.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(N_background_GeV) != 0
        or not np.isfinite(N_background_GeV)
        or np.ndim(frame_velocity_projection) != 0
        or not np.isfinite(frame_velocity_projection)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon clock-frame response inputs must be physical.")

    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    phase_space_weights = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        * distribution
    )
    background_density = np.sum(
        phase_space_weights * photon_speed * momenta
    )
    return {
        "delta_rho_GeV4": 0.0j,
        "delta_pressure_GeV4": 0.0j,
        "longitudinal_flux_GeV4": (
            (4.0 / 3.0)
            * (2.0 * xi / (1.0 + xi))
            * background_density
            * frame_velocity_projection
        ),
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def photon_maxwell_clock_frame_stress_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    frame_velocity_projection,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the clock-frame flux response of the bare Maxwell stress.

    The isotropic-stress boost contributes 4 r_E rho_bare V_u / 3, while the
    induced distribution dipole contributes -4 c_gamma r_F rho_bare V_u / 3
    after integration by parts. Here r_E and r_F are the Maxwell energy and
    flux weights; the momentum-space boundary term must vanish.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(N_background_GeV) != 0
        or not np.isfinite(N_background_GeV)
        or np.ndim(frame_velocity_projection) != 0
        or not np.isfinite(frame_velocity_projection)
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon clock-frame response inputs must be physical.")
    speed = photon_group_velocity_local(N_background_GeV, parameters)
    xi = parameters.h_GeV_inv * N_background_GeV
    energy_ratio = speed / (1.0 - xi**2)
    flux_ratio = speed / np.sqrt(1.0 - xi**2)
    phase_space_weights = (
        degeneracy / (2.0 * np.pi**2) * weights * momenta**2 * distribution
    )
    bare_density = np.sum(phase_space_weights * momenta)
    frame_flux = (
        (4.0 / 3.0)
        * xi * energy_ratio
        * bare_density
        * frame_velocity_projection
    )
    return {
        "delta_rho_GeV4": 0.0j,
        "delta_pressure_GeV4": 0.0j,
        "longitudinal_flux_GeV4": frame_flux,
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def photon_interaction_hilbert_clock_frame_contact_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    frame_velocity_projection,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the explicit clock-velocity variation of photon T_int.

    This contact term varies the normalized clock vector at fixed metric and
    fixed field strength. Angular and polarization averaging gives
    Q_contact = -4/3 * xi * c_gamma/(1 - xi) * rho_bare * V_u when
    the Hilbert metric variation holds the clock gradient fixed.
    """
    momenta = np.asarray(physical_momenta_GeV, dtype=float)
    weights = np.asarray(physical_quadrature_weights_GeV, dtype=float)
    distribution = np.asarray(background_distribution, dtype=float)
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or np.ndim(N_background_GeV) != 0
        or not np.isfinite(N_background_GeV)
        or np.ndim(frame_velocity_projection) != 0
        or not np.isfinite(frame_velocity_projection)
        or np.ndim(degeneracy) != 0
        or not np.isfinite(degeneracy)
        or degeneracy <= 0.0
    ):
        raise ValueError("Photon Hilbert clock-contact inputs must be physical.")

    photon_speed = photon_group_velocity_local(N_background_GeV, parameters)
    interaction_strength = parameters.h_GeV_inv * N_background_GeV
    if not np.isfinite(interaction_strength) or abs(interaction_strength) >= 1.0:
        raise ValueError("The photon interaction strength must satisfy |hN| < 1.")
    phase_space_weights = (
        degeneracy
        / (2.0 * np.pi**2)
        * weights
        * momenta**2
        * distribution
    )
    bare_density = np.sum(phase_space_weights * momenta)
    return {
        "delta_rho_GeV4": 0.0j,
        "delta_pressure_GeV4": 0.0j,
        "longitudinal_flux_GeV4": (
            -(4.0 / 3.0)
            * interaction_strength
            * photon_speed
            / (1.0 - interaction_strength)
            * bare_density
            * frame_velocity_projection
        ),
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


def photon_interaction_clock_frame_stress_response_moments(
    physical_momenta_GeV,
    physical_quadrature_weights_GeV,
    N_background_GeV,
    frame_velocity_projection,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Return the mode response of T_int, excluding its fixed-field contact.

    Boosting the total Hilbert radiation tensor and transforming the
    distribution back to fixed normal-frame canonical momentum gives zero
    isotropic tilt flux: the boost term 4*c_gamma*rho_q*V_u/3 cancels the
    dipole moment c_gamma*V_u*integral(q^4 f0_q)/3. Therefore this response
    is minus the Maxwell response and the explicit interaction contact.
    The integration-by-parts boundary term must vanish.
    """
    contact_response = photon_interaction_hilbert_clock_frame_contact_moments(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        N_background_GeV,
        frame_velocity_projection,
        background_distribution,
        parameters,
        degeneracy,
    )
    maxwell_response = photon_maxwell_clock_frame_stress_response_moments(
        physical_momenta_GeV,
        physical_quadrature_weights_GeV,
        N_background_GeV,
        frame_velocity_projection,
        background_distribution,
        parameters,
        degeneracy,
    )
    return {
        moment_name: -contact_response[moment_name] - maxwell_response[moment_name]
        for moment_name in contact_response
    }


def photon_action_stress_perturbation_moments(
    comoving_momenta_GeV,
    comoving_quadrature_weights_GeV,
    scale_factor,
    N_background_GeV,
    delta_N_GeV,
    curvature_perturbation,
    clock_velocity_projection,
    distribution_multipoles,
    background_distribution,
    parameters,
    degeneracy=2.0,
):
    """Compose total photon stress moments and the bare-Maxwell N source.

    The returned Maxwell and interaction mappings separately combine the
    implemented fixed-background delta-f, fixed-momentum delta-N,
    spatial-metric-measure, and ray-current responses. The interaction
    mapping also includes the explicit fixed-field Hilbert clock-vector
    contact. The fixed-background interaction delta-f moments and clock
    contact are checked against angular and polarization averaging of the
    field-level Hilbert tensor; general perturbed metric variations of that
    tensor are not independently evaluated here. The N source contracts only
    the uncoupled Maxwell density and pressure.
    """
    momenta = np.asarray(comoving_momenta_GeV, dtype=float)
    weights = np.asarray(comoving_quadrature_weights_GeV, dtype=float)
    if (
        np.ndim(scale_factor) != 0
        or not np.isreal(scale_factor)
        or not np.isfinite(scale_factor)
        or scale_factor <= 0.0
    ):
        raise ValueError("The photon stress scale factor must be positive.")
    physical_momenta = momenta / scale_factor
    physical_weights = weights / scale_factor
    metric_responses = photon_spatial_metric_measure_response_moments(
        momenta,
        weights,
        scale_factor,
        N_background_GeV,
        curvature_perturbation,
        background_distribution,
        parameters,
        degeneracy,
    )
    maxwell_stress = sum_scalar_stress_moments(
        photon_maxwell_stress_multipoles(
            momenta,
            weights,
            scale_factor,
            N_background_GeV,
            distribution_multipoles,
            parameters,
            degeneracy,
        ),
        photon_maxwell_background_response_moments(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            delta_N_GeV,
            background_distribution,
            parameters,
            degeneracy,
        ),
        metric_responses["maxwell"],
        photon_maxwell_clock_frame_stress_response_moments(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            clock_velocity_projection,
            background_distribution,
            parameters,
            degeneracy,
        ),
    )
    interaction_stress = sum_scalar_stress_moments(
        photon_interaction_stress_multipoles(
            momenta,
            weights,
            scale_factor,
            N_background_GeV,
            distribution_multipoles,
            parameters,
            degeneracy,
        ),
        photon_interaction_background_response_moments(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            delta_N_GeV,
            background_distribution,
            parameters,
            degeneracy,
        ),
        metric_responses["interaction"],
        photon_interaction_clock_frame_stress_response_moments(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            clock_velocity_projection,
            background_distribution,
            parameters,
            degeneracy,
        ),
        photon_interaction_hilbert_clock_frame_contact_moments(
            physical_momenta,
            physical_weights,
            N_background_GeV,
            clock_velocity_projection,
            background_distribution,
            parameters,
            degeneracy,
        ),
    )
    total_stress = sum_scalar_stress_moments(
        maxwell_stress,
        interaction_stress,
    )
    return {
        "total_stress_moments": total_stress,
        "maxwell_stress_moments": maxwell_stress,
        "interaction_stress_moments": interaction_stress,
        "bare_delta_rho_GeV4": maxwell_stress["delta_rho_GeV4"],
        "bare_delta_pressure_GeV4": maxwell_stress["delta_pressure_GeV4"],
        "scalar_source_perturbation_GeV3": (
            isotropic_fluid_scalar_source_perturbation(
                maxwell_stress["delta_rho_GeV4"],
                maxwell_stress["delta_pressure_GeV4"],
                parameters,
            )
        ),
    }


def newtonian_gauge_metric_constraints(
    wavenumber_GeV,
    conformal_hubble_GeV,
    scale_factor,
    reduced_planck_mass_GeV,
    total_delta_rho_GeV4,
    total_longitudinal_flux_GeV4,
    total_longitudinal_anisotropic_stress_GeV4,
):
    """Solve scalar Einstein constraints for complete total stress moments.

    Uses Fourier modes exp(i k.x) and Q = k_hat_i delta T^(hat 0 hat i).
    The supplied moments must include every species and all interaction,
    metric, and frame contributions; this helper does not assemble them.
    """
    background_values = (
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        reduced_planck_mass_GeV,
    )
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in background_values
    ):
        raise ValueError("Metric-constraint background inputs must be finite scalars.")
    stress_moments = (
        total_delta_rho_GeV4,
        total_longitudinal_flux_GeV4,
        total_longitudinal_anisotropic_stress_GeV4,
    )
    if any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in stress_moments
    ):
        raise ValueError("Total stress moments must be finite scalars.")
    if (
        wavenumber_GeV <= 0.0
        or conformal_hubble_GeV < 0.0
        or scale_factor <= 0.0
        or reduced_planck_mass_GeV <= 0.0
    ):
        raise ValueError(
            "Require positive wavenumber, scale factor, and Planck mass, "
            "and nonnegative conformal Hubble rate."
        )

    constraint_scale = 2.0 * reduced_planck_mass_GeV**2
    momentum_constraint = (
        1j
        * scale_factor**2
        * total_longitudinal_flux_GeV4
        / (constraint_scale * wavenumber_GeV)
    )
    phi = (
        -scale_factor**2 * total_delta_rho_GeV4 / constraint_scale
        - 3.0 * conformal_hubble_GeV * momentum_constraint
    ) / wavenumber_GeV**2
    psi = phi + (
        3.0
        * scale_factor**2
        * total_longitudinal_anisotropic_stress_GeV4
        / (constraint_scale * wavenumber_GeV**2)
    )
    phi_prime = momentum_constraint - conformal_hubble_GeV * psi
    return {
        "phi": phi,
        "psi": psi,
        "phi_prime_GeV": phi_prime,
        "phi_prime_plus_hubble_psi_GeV": momentum_constraint,
    }


def canonical_scalar_stress_moments(
    background_field_prime_GeV2,
    field_perturbation_GeV,
    field_perturbation_prime_GeV2,
    scale_factor,
    psi,
    wavenumber_GeV,
    kinetic_normalization=1.0,
    potential_derivative_GeV3=0.0,
):
    """Return linear stress moments of a canonical scalar in the normal frame.

    The constant kinetic normalization covers N (one) and the clock field
    (Z_theta); potential_derivative_GeV3 is V_,field for the perturbed field.
    """
    real_values = (
        background_field_prime_GeV2,
        scale_factor,
        wavenumber_GeV,
        kinetic_normalization,
        potential_derivative_GeV3,
    )
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in real_values
    ):
        raise ValueError("Canonical-scalar background inputs must be finite scalars.")
    perturbation_values = (
        field_perturbation_GeV,
        field_perturbation_prime_GeV2,
        psi,
    )
    if any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in perturbation_values
    ):
        raise ValueError("Canonical-scalar perturbations must be finite scalars.")
    if (
        scale_factor <= 0.0
        or wavenumber_GeV < 0.0
        or kinetic_normalization <= 0.0
    ):
        raise ValueError(
            "Require positive scale factor and kinetic normalization, "
            "and nonnegative wavenumber."
        )

    kinetic_perturbation = (
        kinetic_normalization
        / scale_factor**2
        * (
            background_field_prime_GeV2 * field_perturbation_prime_GeV2
            - psi * background_field_prime_GeV2**2
        )
    )
    potential_perturbation = (
        potential_derivative_GeV3 * field_perturbation_GeV
    )
    return {
        "delta_rho_GeV4": kinetic_perturbation + potential_perturbation,
        "delta_pressure_GeV4": kinetic_perturbation - potential_perturbation,
        "longitudinal_flux_GeV4": (
            -1j
            * wavenumber_GeV
            * kinetic_normalization
            * background_field_prime_GeV2
            * field_perturbation_GeV
            / scale_factor**2
        ),
        "longitudinal_anisotropic_stress_GeV4": 0.0j,
    }


_SCALAR_STRESS_MOMENT_KEYS = (
    "delta_rho_GeV4",
    "delta_pressure_GeV4",
    "longitudinal_flux_GeV4",
    "longitudinal_anisotropic_stress_GeV4",
)


def sum_scalar_stress_moments(*component_moments):
    """Sum supplied sector stress moments without assuming completeness.

    Each component must provide all four scalar stress keys. The caller is
    responsible for including every physical species and interaction term.
    """
    if not component_moments:
        raise ValueError("At least one component stress mapping is required.")

    total = {key: 0.0j for key in _SCALAR_STRESS_MOMENT_KEYS}
    for component in component_moments:
        if not isinstance(component, Mapping):
            raise ValueError("Each stress component must be a mapping.")
        for key in _SCALAR_STRESS_MOMENT_KEYS:
            if key not in component:
                raise ValueError(f"Stress component is missing {key}.")
            value = np.asarray(component[key])
            if (
                value.ndim != 0
                or not np.issubdtype(value.dtype, np.number)
                or not np.isfinite(value)
            ):
                raise ValueError("Stress moments must be finite numeric scalars.")
            total[key] += value.item()
    return total


def newtonian_gauge_conservation_residuals(
    wavenumber_GeV,
    conformal_hubble_GeV,
    background_rho_plus_pressure_GeV4,
    psi,
    phi_prime_GeV,
    stress_moments,
    stress_prime_moments,
):
    """Evaluate linear covariant conservation in the local normal frame.

    For exp(i k.x), Q=k_hat_i delta T^(hat 0 hat i) and
    Pi=k_hat_i k_hat_j delta T^(hat i hat j)-delta p:
    R_E=delta rho'+3 Hc(delta rho+delta p)+ik Q-3(rho+p)Phi',
    R_Q=Q'+4 Hc Q+ik[(rho+p)Psi+delta p+Pi].
    Primes denote conformal time and include dilution of background weights,
    metric/frame responses and interaction contacts, not just delta-f'.
    These residuals must vanish for the complete conserved total stress; an
    interacting subset instead has exchange sources. No Einstein constraint
    is used here, and supplying conservation-defined derivatives would make
    the check circular. Both returned residuals have units GeV^5.
    """
    background_values = (
        wavenumber_GeV, conformal_hubble_GeV,
        background_rho_plus_pressure_GeV4,
    )
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        or value < 0.0 for value in background_values
    ):
        raise ValueError("Conservation background inputs must be finite nonnegative scalars.")
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in (psi, phi_prime_GeV)):
        raise ValueError("Conservation metric inputs must be finite scalars.")
    stress = sum_scalar_stress_moments(stress_moments)
    stress_prime = sum_scalar_stress_moments(stress_prime_moments)
    enthalpy = background_rho_plus_pressure_GeV4
    return {
        "energy_residual_GeV5": (
            stress_prime["delta_rho_GeV4"]
            + 3.0 * conformal_hubble_GeV * (
                stress["delta_rho_GeV4"] + stress["delta_pressure_GeV4"]
            )
            + 1j * wavenumber_GeV * stress["longitudinal_flux_GeV4"]
            - 3.0 * enthalpy * phi_prime_GeV
        ),
        "momentum_residual_GeV5": (
            stress_prime["longitudinal_flux_GeV4"]
            + 4.0 * conformal_hubble_GeV * stress["longitudinal_flux_GeV4"]
            + 1j * wavenumber_GeV * (
                enthalpy * psi + stress["delta_pressure_GeV4"]
                + stress["longitudinal_anisotropic_stress_GeV4"]
            )
        ),
    }


def sum_scalar_source_perturbations(*component_sources):
    """Sum scalar source terms returned as scalars or photon mappings."""
    if not component_sources:
        raise ValueError("At least one scalar-source component is required.")

    total = 0.0j
    for component in component_sources:
        if isinstance(component, Mapping):
            source_key = "scalar_source_perturbation_GeV3"
            if source_key not in component:
                raise ValueError(
                    f"Scalar-source mapping is missing {source_key}."
                )
            component = component[source_key]
        value = np.asarray(component)
        if (
            value.ndim != 0
            or not np.issubdtype(value.dtype, np.number)
            or not np.isfinite(value)
        ):
            raise ValueError("Scalar-source perturbations must be finite scalars.")
        total += value.item()
    return total


def assemble_coupled_dust_scalar_mode(
    wavenumber_GeV,
    conformal_hubble_GeV,
    scale_factor,
    parameters,
    background,
    perturbations,
):
    """Assemble the coupled dust, N, and clock scalar-mode subsystem.

    The caller supplies a consistent homogeneous background and the mode
    state. The dust source and stress follow the coupled worldline action,
    including the finite-h clock-current exchange. Photons, neutrinos,
    baryons, and collision terms are excluded. The algebraic Einstein
    constraints include the canonical scalars' lapse contribution to
    delta-rho and are solved self-consistently.
    """
    if not isinstance(background, Mapping) or not isinstance(
        perturbations, Mapping
    ):
        raise ValueError("Background and perturbations must be mappings.")

    background_keys = (
        "rho_m_bare_GeV4",
        "N_GeV",
        "N_prime_GeV2",
        "N_second_prime_GeV3",
        "Theta_prime_GeV2",
        "Theta_second_prime_GeV3",
    )
    perturbation_keys = (
        "delta_m",
        "velocity_m",
        "delta_N_GeV",
        "delta_N_prime_GeV2",
        "delta_Theta_GeV",
        "delta_Theta_prime_GeV2",
    )
    missing_background = [key for key in background_keys if key not in background]
    missing_perturbations = [
        key for key in perturbation_keys if key not in perturbations
    ]
    if missing_background or missing_perturbations:
        missing = missing_background + missing_perturbations
        raise ValueError(f"Mode assembly is missing inputs: {', '.join(missing)}.")

    real_inputs = (
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        *(background[key] for key in background_keys),
    )
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in real_inputs
    ):
        raise ValueError("Mode background inputs must be finite real scalars.")
    perturbation_values = tuple(
        perturbations[key] for key in perturbation_keys
    )
    if any(
        np.ndim(value) != 0 or not np.isfinite(value)
        for value in perturbation_values
    ):
        raise ValueError("Mode perturbations must be finite scalars.")
    if (
        wavenumber_GeV <= 0.0
        or conformal_hubble_GeV < 0.0
        or scale_factor <= 0.0
        or background["rho_m_bare_GeV4"] < 0.0
        or background["Theta_prime_GeV2"] <= 0.0
    ):
        raise ValueError(
            "Require positive wavenumber, scale factor, and clock prime; "
            "density must be nonnegative and conformal Hubble nonnegative."
        )

    bare_density = background["rho_m_bare_GeV4"]
    field = background["N_GeV"]
    field_prime = background["N_prime_GeV2"]
    theta_prime = background["Theta_prime_GeV2"]
    delta_m = perturbations["delta_m"]
    velocity_m = perturbations["velocity_m"]
    delta_field = perturbations["delta_N_GeV"]
    delta_field_prime = perturbations["delta_N_prime_GeV2"]
    delta_theta = perturbations["delta_Theta_GeV"]
    delta_theta_prime = perturbations["delta_Theta_prime_GeV2"]
    clock_velocity_projection = (
        -1j * wavenumber_GeV * delta_theta / theta_prime
    )
    clock_velocity_prime_GeV = -1j * wavenumber_GeV * (
        delta_theta_prime / theta_prime
        - delta_theta
        * background["Theta_second_prime_GeV3"]
        / theta_prime**2
    )
    potential_prime = potential_derivative(field, parameters)
    potential_second = (
        parameters.m_phi_GeV**2
        + 3.0 * parameters.lambda_N * field**2
    )

    dust_stress = coupled_pressureless_matter_stress_moments(
        bare_density,
        delta_m,
        velocity_m,
        field,
        delta_field,
        parameters,
        clock_velocity_projection=clock_velocity_projection,
    )
    field_stress_without_lapse = canonical_scalar_stress_moments(
        field_prime,
        delta_field,
        delta_field_prime,
        scale_factor,
        0.0j,
        wavenumber_GeV,
        potential_derivative_GeV3=potential_prime,
    )
    clock_stress_without_lapse = canonical_scalar_stress_moments(
        theta_prime,
        delta_theta,
        delta_theta_prime,
        scale_factor,
        0.0j,
        wavenumber_GeV,
        kinetic_normalization=parameters.Z_theta,
    )
    stress_without_lapse = sum_scalar_stress_moments(
        dust_stress,
        field_stress_without_lapse,
        clock_stress_without_lapse,
    )

    scalar_kinetic_background = (
        field_prime**2 + parameters.Z_theta * theta_prime**2
    )
    constraint_denominator = wavenumber_GeV**2 - scalar_kinetic_background / (
        2.0 * parameters.Mpl_GeV**2
    )
    if not np.isfinite(constraint_denominator) or constraint_denominator == 0.0:
        raise ValueError("The algebraic Einstein constraint is singular.")
    momentum_constraint = (
        1j
        * scale_factor**2
        * stress_without_lapse["longitudinal_flux_GeV4"]
        / (2.0 * parameters.Mpl_GeV**2 * wavenumber_GeV)
    )
    phi_from_closed_constraint = (
        -scale_factor**2
        * stress_without_lapse["delta_rho_GeV4"]
        / (2.0 * parameters.Mpl_GeV**2)
        - 3.0 * conformal_hubble_GeV * momentum_constraint
    ) / constraint_denominator

    field_stress = canonical_scalar_stress_moments(
        field_prime,
        delta_field,
        delta_field_prime,
        scale_factor,
        phi_from_closed_constraint,
        wavenumber_GeV,
        potential_derivative_GeV3=potential_prime,
    )
    clock_stress = canonical_scalar_stress_moments(
        theta_prime,
        delta_theta,
        delta_theta_prime,
        scale_factor,
        phi_from_closed_constraint,
        wavenumber_GeV,
        kinetic_normalization=parameters.Z_theta,
    )
    total_stress = sum_scalar_stress_moments(
        dust_stress, field_stress, clock_stress
    )
    metric = newtonian_gauge_metric_constraints(
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        parameters.Mpl_GeV,
        total_stress["delta_rho_GeV4"],
        total_stress["longitudinal_flux_GeV4"],
        total_stress["longitudinal_anisotropic_stress_GeV4"],
    )

    scalar_source = coupled_pressureless_matter_scalar_source_perturbation(
        bare_density, delta_m, parameters
    )
    dust_density_prime, dust_velocity_prime = coupled_pressureless_matter_scalar_rhs(
        delta_m,
        velocity_m,
        wavenumber_GeV,
        conformal_hubble_GeV,
        metric["psi"],
        metric["phi_prime_GeV"],
        field,
        field_prime,
        delta_field,
        parameters,
        clock_velocity_projection=clock_velocity_projection,
        clock_velocity_prime_GeV=clock_velocity_prime_GeV,
    )
    field_prime_rhs, field_second_prime_rhs = scalar_field_perturbation_rhs(
        delta_field,
        delta_field_prime,
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        potential_second,
        field_prime,
        background["N_second_prime_GeV3"],
        metric["psi"],
        metric["phi_prime_GeV"],
        metric["phi_prime_GeV"],
        scalar_source,
    )
    clock_current_divergence = clock_interaction_current_divergence_perturbation(
        wavenumber_GeV,
        parameters.h_GeV_inv,
        field,
        theta_prime,
        bare_density,
        bare_density * velocity_m,
        clock_velocity_projection,
    )
    theta_prime_rhs, theta_second_prime_rhs = clock_field_perturbation_rhs(
        delta_theta,
        delta_theta_prime,
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        theta_prime,
        background["Theta_second_prime_GeV3"],
        parameters.Z_theta,
        metric["psi"],
        metric["phi_prime_GeV"],
        metric["phi_prime_GeV"],
        clock_current_divergence,
    )
    return {
        "metric": metric,
        "stress_moments": total_stress,
        "component_stress_moments": {
            "dust": dust_stress,
            "N": field_stress,
            "Theta": clock_stress,
        },
        "scalar_source_perturbation_GeV3": scalar_source,
        "clock_current_divergence_perturbation_GeV3": clock_current_divergence,
        "rhs": {
            "dust": {
                "delta_m_prime_GeV": dust_density_prime,
                "velocity_m_prime_GeV": dust_velocity_prime,
            },
            "N": {
                "delta_N_prime_GeV2": field_prime_rhs,
                "delta_N_second_prime_GeV3": field_second_prime_rhs,
            },
            "Theta": {
                "delta_Theta_prime_GeV2": theta_prime_rhs,
                "delta_Theta_second_prime_GeV3": theta_second_prime_rhs,
            },
        },
    }


def assemble_coupled_dust_photon_scalar_mode(
    wavenumber_GeV,
    conformal_hubble_GeV,
    scale_factor,
    parameters,
    background,
    perturbations,
    photon_phase_space,
    neutrino_phase_space=None,
    baryon_phase_space=None,
):
    """Assemble dust, finite-h photons, optional baryons/neutrinos, N, and Theta.

    The two Einstein potentials are solved as a linear algebraic closure using
    the assembled stress moments. The photon shear derivative supplies
    Psi-prime through the differentiated shear constraint. Optional neutrino
    input must contain one state per explicit eigenstate plus one aggregate
    massless state when Delta N_eff > 0. Explicit eigenstates have unit weight;
    the aggregate state has weight Delta N_eff.
    Optional baryons use the finite-h Thomson momentum-exchange kernel and
    require a caller-supplied opacity history; recombination is not evolved.
    General interaction-metric variations beyond the implemented components
    remain outside this subsystem.
    """
    if not isinstance(background, Mapping) or not isinstance(
        perturbations, Mapping
    ) or not isinstance(photon_phase_space, Mapping):
        raise ValueError("Background, perturbations, and photons must be mappings.")
    neutrino_masses, neutrino_degeneracies = _neutrino_hierarchy_species(
        parameters
    )
    if neutrino_phase_space is None:
        if neutrino_masses:
            raise ValueError(
                "Provide one perturbation state for each configured neutrino state."
            )
        neutrino_states = ()
    else:
        if not isinstance(neutrino_phase_space, (list, tuple)):
            raise ValueError("Neutrino phase space must be a sequence of states.")
        if len(neutrino_phase_space) != len(neutrino_masses) or not neutrino_masses:
            raise ValueError(
                "Neutrino phase-space states must match explicit plus Delta N_eff states."
            )
        if any(mass < 0.0 for mass in neutrino_masses):
            raise ValueError("Neutrino masses must be nonnegative.")
        neutrino_keys = (
            "comoving_momenta_GeV",
            "comoving_quadrature_weights_GeV",
            "background_distribution",
            "distribution_radial_gradient",
            "distribution_multipoles",
            "next_multipole",
        )
        for index, state in enumerate(neutrino_phase_space):
            if not isinstance(state, Mapping):
                raise ValueError(f"Neutrino state {index} must be a mapping.")
            missing = [key for key in neutrino_keys if key not in state]
            if missing:
                raise ValueError(
                    f"Neutrino state {index} is missing: {', '.join(missing)}."
                )
            momenta = np.asarray(state["comoving_momenta_GeV"], dtype=float)
            weights = np.asarray(
                state["comoving_quadrature_weights_GeV"], dtype=float
            )
            distribution = np.asarray(state["background_distribution"], dtype=float)
            radial_gradient = np.asarray(
                state["distribution_radial_gradient"], dtype=float
            )
            multipoles = np.asarray(state["distribution_multipoles"], dtype=complex)
            next_multipole = np.asarray(state["next_multipole"], dtype=complex)
            if (
                momenta.ndim != 1
                or momenta.size == 0
                or weights.shape != momenta.shape
                or distribution.shape != momenta.shape
                or radial_gradient.shape != momenta.shape
                or multipoles.ndim != 2
                or multipoles.shape[0] != momenta.size
                or multipoles.shape[1] < 3
                or next_multipole.shape != momenta.shape
                or np.any(~np.isfinite(momenta))
                or np.any(momenta < 0.0)
                or np.any(~np.isfinite(weights))
                or np.any(weights < 0.0)
                or np.any(~np.isfinite(distribution))
                or np.any(distribution < 0.0)
                or np.any(~np.isfinite(radial_gradient))
                or np.any(~np.isfinite(multipoles))
                or np.any(~np.isfinite(next_multipole))
            ):
                raise ValueError(f"Neutrino state {index} has invalid phase space.")
            degeneracy = state.get("degeneracy", 1.0)
            if not np.isclose(
                degeneracy,
                neutrino_degeneracies[index],
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError(
                    "Neutrino state weight must match its unit eigenstate or "
                    "aggregate Delta N_eff weight."
                )
        neutrino_states = tuple(neutrino_phase_space)

    background_keys = (
        "rho_m_bare_GeV4",
        "N_GeV",
        "N_prime_GeV2",
        "N_second_prime_GeV3",
        "Theta_prime_GeV2",
        "Theta_second_prime_GeV3",
        "rho_plus_pressure_matter_uncoupled_GeV4",
    )
    perturbation_keys = (
        "delta_m",
        "velocity_m",
        "delta_N_GeV",
        "delta_N_prime_GeV2",
        "delta_Theta_GeV",
        "delta_Theta_prime_GeV2",
    )
    photon_keys = (
        "comoving_momenta_GeV",
        "comoving_quadrature_weights_GeV",
        "background_distribution",
        "distribution_radial_gradient",
        "intensity_multipoles",
        "polarization_multipoles",
        "next_intensity_multipole",
        "next_polarization_multipole",
    )
    missing_keys = (
        [key for key in background_keys if key not in background]
        + [key for key in perturbation_keys if key not in perturbations]
        + [key for key in photon_keys if key not in photon_phase_space]
    )
    if missing_keys:
        raise ValueError(f"Mode assembly is missing inputs: {', '.join(missing_keys)}.")

    real_inputs = (
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        *(background[key] for key in background_keys),
    )
    if any(
        np.ndim(value) != 0 or not np.isreal(value) or not np.isfinite(value)
        for value in real_inputs
    ):
        raise ValueError("Mode background inputs must be finite real scalars.")
    if any(
        np.ndim(perturbations[key]) != 0 or not np.isfinite(perturbations[key])
        for key in perturbation_keys
    ):
        raise ValueError("Mode perturbations must be finite scalars.")
    if (
        wavenumber_GeV <= 0.0
        or conformal_hubble_GeV < 0.0
        or scale_factor <= 0.0
        or background["rho_m_bare_GeV4"] < 0.0
        or background["Theta_prime_GeV2"] <= 0.0
    ):
        raise ValueError(
            "Require positive wavenumber, scale factor, and clock prime; "
            "density must be nonnegative and conformal Hubble nonnegative."
        )

    photon_degeneracy = photon_phase_space.get("degeneracy", 2.0)
    if np.ndim(photon_degeneracy) != 0 or not np.isfinite(photon_degeneracy):
        raise ValueError("Photon degeneracy must be a finite scalar.")
    if photon_degeneracy <= 0.0:
        raise ValueError("Photon degeneracy must be positive.")

    if baryon_phase_space is None:
        baryon_density = 0.0
        baryon_density_contrast = 0.0j
        baryon_velocity = 0.0j
    else:
        if not isinstance(baryon_phase_space, Mapping):
            raise ValueError("Baryon phase space must be a mapping.")
        baryon_keys = (
            "rho_bare_GeV4",
            "density_contrast",
            "velocity_projection",
            "homogeneous_distribution_derivative",
            "opacity_per_conformal_time",
        )
        missing_baryon = [key for key in baryon_keys if key not in baryon_phase_space]
        if missing_baryon:
            raise ValueError(
                f"Baryon state is missing: {', '.join(missing_baryon)}."
            )
        baryon_density = baryon_phase_space["rho_bare_GeV4"]
        baryon_density_contrast = baryon_phase_space["density_contrast"]
        baryon_velocity = baryon_phase_space["velocity_projection"]
        baryon_sound_speed_squared = baryon_phase_space.get(
            "sound_speed_squared", 0.0
        )
        scalar_baryon_values = (
            baryon_density,
            baryon_density_contrast,
            baryon_velocity,
            baryon_sound_speed_squared,
        )
        if any(
            np.ndim(value) != 0 or not np.isfinite(value)
            for value in scalar_baryon_values
        ) or not np.isreal(baryon_density) or not np.isreal(
            baryon_sound_speed_squared
        ):
            raise ValueError("Baryon background and perturbations must be finite scalars.")
        if baryon_density < 0.0 or baryon_sound_speed_squared != 0.0:
            raise ValueError(
                "This coupled Thomson closure requires nonnegative pressureless baryons."
            )
        for key in (
            "homogeneous_distribution_derivative",
            "opacity_per_conformal_time",
        ):
            values = np.asarray(baryon_phase_space[key])
            if values.ndim > 1 or np.any(~np.isfinite(values)):
                raise ValueError(f"Baryon Thomson input {key} must be finite.")
        opacity = np.asarray(baryon_phase_space["opacity_per_conformal_time"])
        if np.any(opacity < 0.0):
            raise ValueError("Baryon Thomson opacity must be nonnegative.")

    bare_density = background["rho_m_bare_GeV4"]
    field = background["N_GeV"]
    field_prime = background["N_prime_GeV2"]
    theta_prime = background["Theta_prime_GeV2"]
    delta_m = perturbations["delta_m"]
    velocity_m = perturbations["velocity_m"]
    delta_field = perturbations["delta_N_GeV"]
    delta_field_prime = perturbations["delta_N_prime_GeV2"]
    delta_theta = perturbations["delta_Theta_GeV"]
    delta_theta_prime = perturbations["delta_Theta_prime_GeV2"]
    clock_velocity = -1j * wavenumber_GeV * delta_theta / theta_prime
    clock_velocity_prime = -1j * wavenumber_GeV * (
        delta_theta_prime / theta_prime
        - delta_theta
        * background["Theta_second_prime_GeV3"]
        / theta_prime**2
    )
    photon_momenta = photon_phase_space["comoving_momenta_GeV"]
    photon_weights = photon_phase_space["comoving_quadrature_weights_GeV"]
    background_distribution = photon_phase_space["background_distribution"]
    intensity_multipoles = photon_phase_space["intensity_multipoles"]
    polarization_multipoles = photon_phase_space["polarization_multipoles"]
    potential_prime = potential_derivative(field, parameters)
    potential_second = parameters.m_phi_GeV**2 + 3.0 * parameters.lambda_N * field**2

    def evaluate_stress(spatial_potential, lapse_potential):
        photon_stress = photon_action_stress_perturbation_moments(
            photon_momenta,
            photon_weights,
            scale_factor,
            field,
            delta_field,
            spatial_potential,
            clock_velocity,
            intensity_multipoles,
            background_distribution,
            parameters,
            photon_degeneracy,
        )
        dust_stress = coupled_pressureless_matter_stress_moments(
            bare_density,
            delta_m,
            velocity_m,
            field,
            delta_field,
            parameters,
            clock_velocity_projection=clock_velocity,
        )
        neutrino_stresses = []
        for mass, state in zip(neutrino_masses, neutrino_states):
            neutrino_momenta = state["comoving_momenta_GeV"]
            neutrino_weights = state["comoving_quadrature_weights_GeV"]
            neutrino_distribution = state["background_distribution"]
            neutrino_multipoles = state["distribution_multipoles"]
            neutrino_degeneracy = state.get("degeneracy", 1.0)
            physical_momenta = np.asarray(neutrino_momenta) / scale_factor
            physical_weights = np.asarray(neutrino_weights) / scale_factor
            neutrino_components = (
                neutrino_kinetic_stress_multipoles(
                    neutrino_momenta, neutrino_weights, mass, scale_factor,
                    field, neutrino_multipoles, parameters, neutrino_degeneracy,
                ),
                neutrino_background_dispersion_stress_moments(
                    physical_momenta, physical_weights, mass, field, delta_field,
                    neutrino_distribution, parameters, neutrino_degeneracy,
                ),
                neutrino_spatial_metric_measure_response_moments(
                    physical_momenta, physical_weights, mass, field, spatial_potential,
                    neutrino_distribution, parameters, neutrino_degeneracy,
                ),
            )
            neutrino_stresses.append(
                sum_scalar_stress_moments(*neutrino_components)
            )
        baryon_stresses = []
        if baryon_phase_space is not None:
            baryon_stresses.append(
                coupled_pressureless_matter_stress_moments(
                    baryon_density,
                    baryon_density_contrast,
                    baryon_velocity,
                    field,
                    delta_field,
                    parameters,
                    clock_velocity_projection=clock_velocity,
                )
            )
        field_stress = canonical_scalar_stress_moments(
            field_prime,
            delta_field,
            delta_field_prime,
            scale_factor,
            lapse_potential,
            wavenumber_GeV,
            potential_derivative_GeV3=potential_prime,
        )
        clock_stress = canonical_scalar_stress_moments(
            theta_prime,
            delta_theta,
            delta_theta_prime,
            scale_factor,
            lapse_potential,
            wavenumber_GeV,
            kinetic_normalization=parameters.Z_theta,
        )
        total_stress = sum_scalar_stress_moments(
            dust_stress,
            photon_stress["total_stress_moments"],
            *neutrino_stresses,
            *baryon_stresses,
            field_stress,
            clock_stress,
        )
        metric = newtonian_gauge_metric_constraints(
            wavenumber_GeV,
            conformal_hubble_GeV,
            scale_factor,
            parameters.Mpl_GeV,
            total_stress["delta_rho_GeV4"],
            total_stress["longitudinal_flux_GeV4"],
            total_stress["longitudinal_anisotropic_stress_GeV4"],
        )
        return {
            "dust": dust_stress,
            "photon": photon_stress,
            "N": field_stress,
            "Theta": clock_stress,
            "neutrinos": neutrino_stresses,
            "baryons": baryon_stresses,
            "total": total_stress,
            "metric": metric,
        }

    zero_state = evaluate_stress(0.0j, 0.0j)
    spatial_basis_state = evaluate_stress(1.0 + 0.0j, 0.0j)
    lapse_basis_state = evaluate_stress(0.0j, 1.0 + 0.0j)

    def metric_potentials(state):
        return np.asarray(
            (state["metric"]["phi"], state["metric"]["psi"]),
            dtype=complex,
        )

    base_potentials = metric_potentials(zero_state)
    response_matrix = np.column_stack(
        (
            metric_potentials(spatial_basis_state) - base_potentials,
            metric_potentials(lapse_basis_state) - base_potentials,
        )
    )
    try:
        solved_potentials = np.linalg.solve(
            np.eye(2, dtype=complex) - response_matrix,
            base_potentials,
        )
    except np.linalg.LinAlgError as error:
        raise ValueError("The coupled Einstein-potential closure is singular.") from error
    if np.any(~np.isfinite(solved_potentials)):
        raise ValueError("The coupled Einstein-potential closure is non-finite.")

    spatial_potential, lapse_potential = solved_potentials
    assembled = evaluate_stress(spatial_potential, lapse_potential)
    metric = assembled["metric"]
    metric_residual = metric_potentials(assembled) - solved_potentials
    metric_roundoff_bound = 64.0 * np.finfo(float).eps * (
        np.abs(base_potentials) + np.abs(response_matrix) @ np.abs(solved_potentials)
    )
    if np.any(np.abs(metric_residual) > np.maximum(1e-12, metric_roundoff_bound)):
        raise ValueError("The assembled stress does not satisfy the Einstein constraints.")

    baryon_thomson_rhs = None
    if baryon_phase_space is None:
        photon_intensity_rhs, photon_polarization_rhs = photon_scalar_mode_rhs(
            intensity_multipoles,
            polarization_multipoles,
            wavenumber_GeV,
            photon_momenta,
            photon_phase_space["distribution_radial_gradient"],
            field,
            delta_field,
            metric["psi"],
            metric["phi"],
            clock_velocity,
            photon_phase_space["next_intensity_multipole"],
            photon_phase_space["next_polarization_multipole"],
            parameters,
            background_distribution=background_distribution,
        )
    else:
        baryon_thomson_rhs = standard_thomson_finite_h_photon_baryon_mode_rhs(
            intensity_multipoles,
            polarization_multipoles,
            wavenumber_GeV,
            photon_phase_space["distribution_radial_gradient"],
            field,
            delta_field,
            metric["psi"],
            metric["phi"],
            clock_velocity,
            photon_phase_space["next_intensity_multipole"],
            photon_phase_space["next_polarization_multipole"],
            photon_momenta,
            photon_weights,
            baryon_phase_space["homogeneous_distribution_derivative"],
            baryon_phase_space["opacity_per_conformal_time"],
            scale_factor,
            baryon_density,
            baryon_density_contrast,
            baryon_velocity,
            conformal_hubble_GeV,
            metric["phi_prime_GeV"],
            parameters,
            photon_degeneracy=photon_degeneracy,
            sound_speed_squared=0.0,
            N_background_prime_GeV2=field_prime,
            clock_velocity_prime_GeV=clock_velocity_prime,
            background_distribution=background_distribution,
        )
        photon_intensity_rhs = baryon_thomson_rhs["intensity_multipole_rhs"]
        photon_polarization_rhs = baryon_thomson_rhs[
            "polarization_multipole_rhs"
        ]
    neutrino_rhs_components = []
    neutrino_scalar_sources = []
    neutrino_bare_stresses = []
    neutrino_anisotropic_stress_primes = []
    for mass, state in zip(neutrino_masses, neutrino_states):
        neutrino_momenta = state["comoving_momenta_GeV"]
        neutrino_weights = state["comoving_quadrature_weights_GeV"]
        neutrino_distribution = state["background_distribution"]
        neutrino_gradient = state["distribution_radial_gradient"]
        neutrino_multipoles = state["distribution_multipoles"]
        neutrino_next = state["next_multipole"]
        neutrino_degeneracy = state.get("degeneracy", 1.0)
        neutrino_rhs = neutrino_scalar_mode_rhs(
            neutrino_multipoles,
            wavenumber_GeV,
            neutrino_momenta,
            mass,
            scale_factor,
            neutrino_gradient,
            field,
            delta_field,
            metric["psi"],
            metric["phi"],
            clock_velocity,
            neutrino_next,
            parameters,
            background_distribution=neutrino_distribution,
        )
        physical_momenta = np.asarray(neutrino_momenta) / scale_factor
        physical_weights = np.asarray(neutrino_weights) / scale_factor
        neutrino_rhs_components.append(neutrino_rhs)
        neutrino_scalar_sources.append(
            neutrino_scalar_source_perturbation(
                physical_momenta,
                physical_weights,
                mass,
                neutrino_multipoles,
                neutrino_distribution,
                metric["phi"],
                parameters,
                neutrino_degeneracy,
            )
        )
        neutrino_bare_stresses.append(
            uncoupled_kinetic_stress_multipoles(
                neutrino_momenta,
                neutrino_weights,
                mass,
                scale_factor,
                neutrino_multipoles,
                neutrino_degeneracy,
            )
        )
        neutrino_anisotropic_stress_primes.append(
            neutrino_worldline_hilbert_anisotropic_stress_prime(
                neutrino_momenta,
                neutrino_weights,
                mass,
                scale_factor,
                field,
                field_prime,
                conformal_hubble_GeV,
                neutrino_multipoles,
                neutrino_rhs,
                parameters,
                neutrino_degeneracy,
                canonical_momentum=True,
            )
        )
    uncoupled_photon_stress = uncoupled_kinetic_stress_multipoles(
        photon_momenta,
        photon_weights,
        0.0,
        scale_factor,
        intensity_multipoles,
        photon_degeneracy,
    )
    uncoupled_photon_stress_rhs = uncoupled_kinetic_stress_multipoles(
        photon_momenta,
        photon_weights,
        0.0,
        scale_factor,
        photon_intensity_rhs,
        photon_degeneracy,
    )
    photon_speed = photon_group_velocity_local(field, parameters)
    photon_anisotropic_stress_prime = photon_speed * (
        uncoupled_photon_stress_rhs["longitudinal_anisotropic_stress_GeV4"]
        + (
            photon_speed_log_derivative(field, parameters) * field_prime
            - 4.0 * conformal_hubble_GeV
        )
        * uncoupled_photon_stress["longitudinal_anisotropic_stress_GeV4"]
    )
    neutrino_anisotropic_stress_prime = sum(
        neutrino_anisotropic_stress_primes, 0.0j
    )
    metric["psi_prime_GeV"] = metric["phi_prime_GeV"] + (
        3.0
        * scale_factor**2
        / (2.0 * parameters.Mpl_GeV**2 * wavenumber_GeV**2)
        * (
            2.0
            * conformal_hubble_GeV
            * assembled["total"]["longitudinal_anisotropic_stress_GeV4"]
            + photon_anisotropic_stress_prime
            + neutrino_anisotropic_stress_prime
        )
    )

    dust_scalar_source = coupled_pressureless_matter_scalar_source_perturbation(
        bare_density,
        delta_m,
        parameters,
    )
    baryon_scalar_source = (
        coupled_pressureless_matter_scalar_source_perturbation(
            baryon_density,
            baryon_density_contrast,
            parameters,
        )
        if baryon_phase_space is not None
        else 0.0j
    )
    photon_scalar_source = assembled["photon"]
    scalar_source = sum_scalar_source_perturbations(
        dust_scalar_source,
        baryon_scalar_source,
        photon_scalar_source,
        *neutrino_scalar_sources,
    )
    uncoupled_dust_stress = perfect_fluid_scalar_stress_moments(
        bare_density,
        0.0,
        delta_m,
        velocity_m,
    )
    uncoupled_baryon_stresses = (
        [
            perfect_fluid_scalar_stress_moments(
                baryon_density,
                0.0,
                baryon_density_contrast,
                baryon_velocity,
            )
        ]
        if baryon_phase_space is not None
        else []
    )
    uncoupled_total_stress = sum_scalar_stress_moments(
        uncoupled_dust_stress,
        assembled["photon"]["maxwell_stress_moments"],
        *uncoupled_baryon_stresses,
        *neutrino_bare_stresses,
    )
    clock_background = background
    if baryon_phase_space is not None:
        clock_background = dict(background)
        enthalpy_key = "rho_plus_pressure_matter_uncoupled_GeV4"
        clock_background[enthalpy_key] = (
            background[enthalpy_key] + baryon_density
        )
    clock_current_divergence = modeled_matter_clock_current_divergence_perturbation(
        wavenumber_GeV,
        field,
        theta_prime,
        clock_velocity,
        parameters,
        clock_background,
        uncoupled_total_stress,
    )

    dust_density_rhs, dust_velocity_rhs = coupled_pressureless_matter_scalar_rhs(
        delta_m,
        velocity_m,
        wavenumber_GeV,
        conformal_hubble_GeV,
        metric["psi"],
        metric["phi_prime_GeV"],
        field,
        field_prime,
        delta_field,
        parameters,
        clock_velocity_projection=clock_velocity,
        clock_velocity_prime_GeV=clock_velocity_prime,
    )
    field_prime_rhs, field_second_prime_rhs = scalar_field_perturbation_rhs(
        delta_field,
        delta_field_prime,
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        potential_second,
        field_prime,
        background["N_second_prime_GeV3"],
        metric["psi"],
        metric["psi_prime_GeV"],
        metric["phi_prime_GeV"],
        scalar_source,
    )
    theta_prime_rhs, theta_second_prime_rhs = clock_field_perturbation_rhs(
        delta_theta,
        delta_theta_prime,
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        theta_prime,
        background["Theta_second_prime_GeV3"],
        parameters.Z_theta,
        metric["psi"],
        metric["psi_prime_GeV"],
        metric["phi_prime_GeV"],
        clock_current_divergence,
    )

    return {
        "metric": metric,
        "metric_constraint_residual": {
            "phi": metric_residual[0],
            "psi": metric_residual[1],
        },
        "metric_constraint_roundoff_bound": {
            "phi": metric_roundoff_bound[0],
            "psi": metric_roundoff_bound[1],
        },
        "stress_moments": assembled["total"],
        "component_stress_moments": {
            "dust": assembled["dust"],
            "baryons": assembled["baryons"],
            "photon": assembled["photon"]["total_stress_moments"],
            "photon_maxwell": assembled["photon"]["maxwell_stress_moments"],
            "photon_interaction": assembled["photon"]["interaction_stress_moments"],
            "neutrinos": assembled["neutrinos"],
            "N": assembled["N"],
            "Theta": assembled["Theta"],
        },
        "uncoupled_stress_moments": uncoupled_total_stress,
        "component_scalar_sources_GeV3": {
            "dust": dust_scalar_source,
            "baryons": baryon_scalar_source,
            "photon": assembled["photon"][
                "scalar_source_perturbation_GeV3"
            ],
            "neutrinos": tuple(neutrino_scalar_sources),
        },
        "scalar_source_perturbation_GeV3": scalar_source,
        "clock_current_divergence_perturbation_GeV3": clock_current_divergence,
        "rhs": {
            "dust": {
                "delta_m_prime_GeV": dust_density_rhs,
                "velocity_m_prime_GeV": dust_velocity_rhs,
            },
            "photon": {
                "intensity_multipoles_prime": photon_intensity_rhs,
                "polarization_multipoles_prime": photon_polarization_rhs,
            },
            "baryons": baryon_thomson_rhs,
            "neutrinos": tuple(neutrino_rhs_components),
            "N": {
                "delta_N_prime_GeV2": field_prime_rhs,
                "delta_N_second_prime_GeV3": field_second_prime_rhs,
            },
            "Theta": {
                "delta_Theta_prime_GeV2": theta_prime_rhs,
                "delta_Theta_second_prime_GeV3": theta_second_prime_rhs,
            },
        },
    }


def coupled_radiation_adiabatic_initial_conditions(
    wavenumber_GeV,
    parameters,
    initial,
    photon_phase_space,
    *,
    neutrino_phase_space=None,
    curvature_perturbation=1.0,
    photon_tight_coupling=True,
    opacity_per_conformal_time=None,
    maximum_nonradiation_fraction=1e-4,
):
    """Build leading adiabatic time-shift data in weakly coupled radiation.

    Normalization is uniform-density zeta=-Phi-Hc*delta rho/rho', so
    Psi=-zeta/(3/2+2 R_free/5), Phi=(1+2 R_free/5)Psi, tau=1/Hc,
    epsilon=-Psi/(2 Hc), epsilon'=Hc*epsilon and V=ik*epsilon.
    R_free includes neutrinos and photons if tight coupling is disabled.
    For f=sum_l(2l+1)F_l P_l, canonical-comoving moments are
    F0=-zeta*q*f0_q, F1=-ik*epsilon*a*E*f0_q/3 and
    F2=-k^2*epsilon*tau*q*f0_q/15 for free radiation. Clock-dipole forcing
    cancels the cone-speed correction in the leading quadrupole at first
    order. Fields follow delta X=-X'*epsilon and
    delta X'=-X''*epsilon-X'*epsilon'. N'' is taken from the coupled
    background, not set to zero when N' initially vanishes.

    Rejects massive neutrinos, |gN| or |hN|>0.01, k/Hc>0.01 and
    nonradiation fractions above maximum_nonradiation_fraction (default 1e-4).
    Raising this explicit bound admits a radiation-era leading approximation,
    not an exact regular series; the returned fraction records its size. Thermal
    quadratures must match the background and integrate q f0_q correctly.
    Tight photons require opacity/Hc>=1000 and k/opacity<=1e-3; polarization
    and photon shear are then set to their leading tight-coupling zeros.
    This is a local leading radiation expansion, not an arbitrary-background
    regular-mode series or a continuation through a clock-dominated era.
    The frozen-fluid clock gradient coefficient must be positive and its
    horizon ratio <=0.01. This necessary local check is not a full coupled
    normal-mode stability analysis.
    """
    if max(abs(parameters.g_GeV_inv * initial.N_GeV),
           abs(parameters.h_GeV_inv * initial.N_GeV)) > 0.01:
        raise ValueError("Coupled radiation initial data require |gN|,|hN|<=0.01.")
    masses, species_weights = _neutrino_hierarchy_species(parameters)
    if any(mass != 0.0 for mass in masses):
        raise ValueError("These radiation initial data require massless neutrinos.")
    if np.ndim(wavenumber_GeV) != 0 or not np.isfinite(wavenumber_GeV) or wavenumber_GeV <= 0.0:
        raise ValueError("The adiabatic wavenumber must be positive and finite.")
    if np.ndim(curvature_perturbation) != 0 or not np.isfinite(curvature_perturbation):
        raise ValueError("The curvature normalization must be a finite scalar.")
    if (
        np.ndim(maximum_nonradiation_fraction) != 0
        or not np.isfinite(maximum_nonradiation_fraction)
        or maximum_nonradiation_fraction <= 0.0
        or maximum_nonradiation_fraction > 0.01
    ):
        raise ValueError(
            "maximum_nonradiation_fraction must lie in (0, 0.01]."
        )
    background = background_quantities(
        0.0, [initial.N_GeV, initial.Ndot_GeV2, initial.Theta_i_GeV, initial.t_i_GeVinv],
        parameters, initial,
    )
    scale = initial.scale_factor_i
    conformal_hubble = scale * background["H_GeV"]
    horizon_ratio = wavenumber_GeV / conformal_hubble
    radiation_density = background["rho_gamma_GeV4"] + background["rho_neutrino_GeV4"]
    nonradiation_fraction = (
        abs(background["rho_total_GeV4"] - radiation_density) / radiation_density
        if radiation_density > 0.0 else np.inf
    )
    if horizon_ratio > 0.01 or radiation_density <= 0.0 or (
        nonradiation_fraction > maximum_nonradiation_fraction
    ):
        raise ValueError("Require k/Hc<=0.01 and a radiation-dominated background.")
    clock_gradient_coefficient = 1.0 - (
        2.0 * parameters.h_GeV_inv * initial.N_GeV
        * background["rho_plus_pressure_matter_uncoupled_GeV4"]
        / (parameters.Z_theta * background["Theta_dot_GeV2"]**2)
    )
    if not np.isfinite(clock_gradient_coefficient) or clock_gradient_coefficient <= 0.0:
        raise ValueError("The frozen-fluid clock gradient coefficient must be positive.")
    clock_horizon_ratio = horizon_ratio * np.sqrt(clock_gradient_coefficient)
    if clock_horizon_ratio > 0.01:
        raise ValueError("The initial mode must also be outside the clock gradient horizon.")
    if photon_tight_coupling:
        opacity = opacity_per_conformal_time(0.0, background) if callable(
            opacity_per_conformal_time
        ) else opacity_per_conformal_time
        if opacity is None:
            raise ValueError("Tight photon initial data require a supplied opacity.")
        opacity = np.asarray(opacity, dtype=float)
        if np.any(~np.isfinite(opacity)) or np.any(opacity / conformal_hubble < 1000.0) or (
            np.any(wavenumber_GeV / opacity > 1e-3)
        ):
            raise ValueError("The initial opacity must satisfy the tight-coupling bounds.")

    neutrino_states = list(neutrino_phase_space) if neutrino_phase_space is not None else []
    if len(neutrino_states) != len(masses):
        raise ValueError("Provide one phase-space state per expanded neutrino species.")
    free_fraction = (
        background["rho_neutrino_GeV4"]
        + (0.0 if photon_tight_coupling else background["rho_gamma_GeV4"])
    ) / radiation_density
    psi = -curvature_perturbation / (1.5 + 0.4 * free_fraction)
    phi = (1.0 + 0.4 * free_fraction) * psi
    time_shift = -psi / (2.0 * conformal_hubble)
    time_shift_prime = conformal_hubble * time_shift
    velocity = 1j * wavenumber_GeV * time_shift

    def radiation_state(template, moment_key, weight, free_streaming, energy_ratio):
        if not isinstance(template, Mapping):
            raise ValueError("Radiation phase-space states must be mappings.")
        state = dict(template)
        moments = np.asarray(state[moment_key], dtype=complex)
        momenta = np.asarray(state["comoving_momenta_GeV"], dtype=float)
        weights = np.asarray(state["comoving_quadrature_weights_GeV"], dtype=float)
        distribution = np.asarray(state["background_distribution"], dtype=float)
        gradient = np.asarray(state["distribution_radial_gradient"], dtype=float)
        if moments.ndim != 2 or moments.shape[0] != momenta.size or moments.shape[1] < 3 or (
            distribution.shape != momenta.shape or gradient.shape != momenta.shape
            or np.any(~np.isfinite(gradient)) or np.any(distribution < 0.0)
        ):
            raise ValueError("Radiation distributions/gradients must match the multipole grid.")
        homogeneous = np.zeros_like(moments)
        homogeneous[:, 0] = distribution
        density = uncoupled_kinetic_stress_multipoles(
            momenta, weights, 0.0, scale, homogeneous, weight
        )["delta_rho_GeV4"].real * energy_ratio
        homogeneous[:, 0] = momenta * gradient
        gradient_density = uncoupled_kinetic_stress_multipoles(
            momenta, weights, 0.0, scale, homogeneous, weight
        )["delta_rho_GeV4"].real * energy_ratio
        if density <= 0.0 or not np.isclose(gradient_density, -4.0 * density, rtol=1e-6, atol=0.0):
            raise ValueError("Radiation quadrature must satisfy integral(q^4 f0_q)=-4 integral(q^3 f0).")
        moments = np.zeros_like(moments)
        radial_factor = momenta * gradient
        moments[:, 0] = -curvature_perturbation * radial_factor
        moments[:, 1] = -1j * wavenumber_GeV * time_shift * energy_ratio * radial_factor / 3.0
        if free_streaming:
            moments[:, 2] = radial_factor * horizon_ratio**2 * psi / 30.0
        state[moment_key] = moments
        return state, density

    photon_state, photon_density = radiation_state(
        photon_phase_space, "intensity_multipoles", photon_phase_space.get("degeneracy", 2.0),
        not photon_tight_coupling, photon_group_velocity_local(initial.N_GeV, parameters),
    )
    photon_state["polarization_multipoles"] = np.zeros_like(photon_state["intensity_multipoles"])
    prepared_neutrinos = []
    neutrino_density = 0.0
    for template, weight in zip(neutrino_states, species_weights):
        if not np.isclose(template.get("degeneracy", 1.0), weight, rtol=1e-12, atol=0.0):
            raise ValueError("Neutrino eigenstate/Delta N_eff weights do not match the background.")
        state, density = radiation_state(
            template, "distribution_multipoles", weight, True,
            1.0 - parameters.h_GeV_inv * initial.N_GeV,
        )
        prepared_neutrinos.append(state)
        neutrino_density += density
    if not np.isclose(photon_density, background["rho_gamma_GeV4"], rtol=1e-6, atol=0.0) or (
        not np.isclose(neutrino_density, background["rho_neutrino_GeV4"], rtol=1e-6, atol=0.0)
    ):
        raise ValueError("Radiation phase-space densities must match the FLRW background.")
    theta_prime = scale * background["Theta_dot_GeV2"]
    background_rhs = rhs_log_scale_factor(
        0.0, [initial.N_GeV, initial.Ndot_GeV2, initial.Theta_i_GeV, initial.t_i_GeVinv],
        parameters, initial,
    )
    field_prime = scale * initial.Ndot_GeV2
    field_second_prime = scale**2 * background["H_GeV"] * (
        background_rhs[1] + initial.Ndot_GeV2
    )
    theta_second_prime = -2.0 * conformal_hubble * theta_prime
    perturbations = {
        "delta_m": 3.0 * conformal_hubble * time_shift, "velocity_m": velocity,
        "delta_N_GeV": -field_prime * time_shift,
        "delta_N_prime_GeV2": -field_second_prime * time_shift - field_prime * time_shift_prime,
        "delta_Theta_GeV": -theta_prime * time_shift,
        "delta_Theta_prime_GeV2": -theta_second_prime * time_shift - theta_prime * time_shift_prime,
        "baryon_density_contrast": 3.0 * conformal_hubble * time_shift,
        "baryon_velocity_projection": velocity,
    }
    return {
        "initial_perturbations": perturbations,
        "photon_phase_space": photon_state,
        "neutrino_phase_space": prepared_neutrinos,
        "curvature_perturbation": curvature_perturbation,
        "phi_leading": phi, "psi_leading": psi,
        "time_shift_GeVinv": time_shift, "time_shift_prime": time_shift_prime,
        "clock_gradient_coefficient": clock_gradient_coefficient,
        "clock_horizon_ratio": clock_horizon_ratio,
        "nonradiation_fraction": nonradiation_fraction,
        "maximum_nonradiation_fraction": float(maximum_nonradiation_fraction),
        "free_radiation_fraction": free_fraction, "k_over_conformal_hubble": horizon_ratio,
    }


def standard_radiation_adiabatic_initial_conditions(
    wavenumber_GeV, parameters, initial, photon_phase_space, *,
    neutrino_phase_space=None, curvature_perturbation=1.0,
    photon_tight_coupling=True, opacity_per_conformal_time=None,
):
    """Build the stationary-N, g=h=0 subset of radiation adiabatic data."""
    if parameters.g_GeV_inv != 0.0 or parameters.h_GeV_inv != 0.0:
        raise ValueError("Standard adiabatic data require g=h=0.")
    if initial.Ndot_GeV2 != 0.0 or potential_derivative(initial.N_GeV, parameters) != 0.0:
        raise ValueError("These radiation initial data require stationary N.")
    return coupled_radiation_adiabatic_initial_conditions(
        wavenumber_GeV, parameters, initial, photon_phase_space,
        neutrino_phase_space=neutrino_phase_space, curvature_perturbation=curvature_perturbation,
        photon_tight_coupling=photon_tight_coupling,
        opacity_per_conformal_time=opacity_per_conformal_time,
    )


def solve_coupled_scalar_mode(
    wavenumber_GeV,
    parameters,
    initial,
    log_a_span,
    initial_perturbations,
    photon_phase_space,
    *,
    neutrino_phase_space=None,
    baryon_fraction=0.0,
    opacity_per_conformal_time=None,
    method="DOP853",
    rtol=1e-8,
    atol=1e-10,
    max_step=np.inf,
    t_eval=None,
    return_metric_history=False,
    return_conservation_history=False,
    conservation_step_log_a=1e-4,
    normalize_state=False,
    perturbation_amplitude_scale=1.0,
    return_local_mode_history=False,
):
    """Integrate one coupled scalar Fourier mode over x = ln(a/a_i).

    The background and linear mode evolve in one solve_ivp state. Photon and
    neutrino upper multipoles use the existing free-streaming Bessel closure;
    their free-streaming distances are integrated alongside the mode. If
    baryons are enabled, the caller supplies a Thomson-opacity value or a
    callable ``opacity(x, background_quantities)`` supplying the standard
    a*n_e*sigma_T rate; the collision block applies finite-h once. Massive
    and massless neutrinos are supported. Recombination histories are external;
    line-of-sight projection and C_ell formation are separate operations.
    A thermal neutrino state's distributions include neutrino+antineutrino
    (2*f_FD); its eigenstate weight remains one. The extra massless state's
    weight is Delta N_eff. Phase-space background moments must agree with the
    densities used by background_quantities.

    ``state_layout`` in the returned mapping identifies each block in the
    complex solution vector as ``(start, stop, shape)``. Optional metric
    histories and algebraic constraint residuals are reconstructed at the
    returned samples only, without another integration. This is not a Bianchi
    test; the potentials satisfy the constraints by construction.
    ``return_conservation_history`` independently differentiates total stress
    and reconstructed potentials along the full state RHS, using a short
    finite-difference step in ln(a). It also tests background energy balance.
    It adds local RHS evaluations but never repeats the integration. Rates
    and other external callbacks must be deterministic and locally smooth.
    With normalize_state=True, solve_ivp evolves dimensionless blocks scaled
    by fixed initial field/Hubble/phase-space references. atol then refers
    to these normalized components; rtol remains a relative tolerance.
    perturbation_amplitude_scale additionally scales only linear perturbation
    blocks, leaving the background and streaming distances unchanged.
    Returned solution.y, layout, callbacks and metric diagnostics stay in
    their original physical units. The default preserves legacy tolerances.
    return_local_mode_history requires normalization and reconstructs the
    instantaneous linear perturbation generator at saved samples. Background
    and streaming distances are held fixed, while fields, all multipoles,
    dust and optional baryons respond through the full assembled RHS.
    This costs one RHS per dynamic column/sample and stores dense matrices.
    Eigenvalues are exponents per ln(a), not a global evolving-background
    stability certificate; ordinary slow gravitational growth is not the
    same as a fast local gradient mode. No extra integration is performed.
    """
    if not isinstance(initial_perturbations, Mapping) or not isinstance(
        photon_phase_space, Mapping
    ):
        raise ValueError("Initial perturbations and photon phase space must be mappings.")
    if (
        np.ndim(wavenumber_GeV) != 0
        or not np.isfinite(wavenumber_GeV)
        or wavenumber_GeV <= 0.0
    ):
        raise ValueError("The scalar mode requires a finite positive wavenumber.")
    if (
        np.ndim(baryon_fraction) != 0
        or not np.isfinite(baryon_fraction)
        or baryon_fraction < 0.0
        or baryon_fraction > 1.0
    ):
        raise ValueError("baryon_fraction must lie between zero and one.")
    if len(log_a_span) != 2 or any(not np.isfinite(value) for value in log_a_span):
        raise ValueError("log_a_span must contain two finite endpoints.")
    if log_a_span[0] != 0.0 or log_a_span[1] <= log_a_span[0]:
        raise ValueError("Require a forward log_a_span beginning at zero.")
    if baryon_fraction > 0.0 and opacity_per_conformal_time is None:
        raise ValueError("Baryons require a supplied Thomson opacity history.")
    if (
        np.ndim(perturbation_amplitude_scale) != 0
        or not np.isreal(perturbation_amplitude_scale)
        or not np.isfinite(perturbation_amplitude_scale)
        or np.real(perturbation_amplitude_scale) <= 0.0
    ):
        raise ValueError("The perturbation amplitude scale must be positive and finite.")
    perturbation_amplitude_scale = float(np.real(perturbation_amplitude_scale))
    if not normalize_state and perturbation_amplitude_scale != 1.0:
        raise ValueError("Perturbation amplitude scaling requires normalize_state=True.")
    if return_local_mode_history and not normalize_state:
        raise ValueError("Local mode diagnostics require normalize_state=True.")
    if return_conservation_history and (
        np.ndim(conservation_step_log_a) != 0
        or not np.isfinite(conservation_step_log_a)
        or conservation_step_log_a <= 0.0
    ):
        raise ValueError("The conservation difference step must be positive and finite.")

    mode_keys = (
        "delta_m",
        "velocity_m",
        "delta_N_GeV",
        "delta_N_prime_GeV2",
        "delta_Theta_GeV",
        "delta_Theta_prime_GeV2",
    )
    missing_mode_keys = [
        key for key in mode_keys if key not in initial_perturbations
    ]
    if baryon_fraction > 0.0:
        missing_mode_keys.extend(
            key
            for key in ("baryon_density_contrast", "baryon_velocity_projection")
            if key not in initial_perturbations
        )
    if missing_mode_keys:
        raise ValueError(
            f"Initial scalar mode is missing: {', '.join(missing_mode_keys)}."
        )

    photon_keys = (
        "comoving_momenta_GeV",
        "comoving_quadrature_weights_GeV",
        "background_distribution",
        "distribution_radial_gradient",
        "intensity_multipoles",
        "polarization_multipoles",
    )
    missing_photon_keys = [
        key for key in photon_keys if key not in photon_phase_space
    ]
    if missing_photon_keys:
        raise ValueError(
            f"Photon phase space is missing: {', '.join(missing_photon_keys)}."
        )
    photon_momenta = np.asarray(
        photon_phase_space["comoving_momenta_GeV"], dtype=float
    )
    photon_weights = np.asarray(
        photon_phase_space["comoving_quadrature_weights_GeV"], dtype=float
    )
    photon_distribution = np.asarray(
        photon_phase_space["background_distribution"], dtype=float
    )
    photon_gradient = np.asarray(
        photon_phase_space["distribution_radial_gradient"], dtype=float
    )
    photon_intensity = np.asarray(
        photon_phase_space["intensity_multipoles"], dtype=complex
    )
    photon_polarization = np.asarray(
        photon_phase_space["polarization_multipoles"], dtype=complex
    )
    if (
        photon_momenta.ndim != 1
        or photon_momenta.size == 0
        or photon_weights.shape != photon_momenta.shape
        or photon_distribution.shape != photon_momenta.shape
        or photon_gradient.shape != photon_momenta.shape
        or photon_intensity.ndim != 2
        or photon_intensity.shape[0] != photon_momenta.size
        or photon_intensity.shape[1] < 3
        or photon_polarization.shape != photon_intensity.shape
        or np.any(~np.isfinite(photon_momenta))
        or np.any(photon_momenta < 0.0)
        or np.any(~np.isfinite(photon_weights))
        or np.any(photon_weights < 0.0)
        or np.any(~np.isfinite(photon_distribution))
        or np.any(photon_distribution < 0.0)
        or np.any(~np.isfinite(photon_gradient))
        or np.any(~np.isfinite(photon_intensity))
        or np.any(~np.isfinite(photon_polarization))
    ):
        raise ValueError("Photon hierarchy inputs have incompatible shapes or values.")

    neutrino_mode_masses, _neutrino_mode_degeneracies = (
        _neutrino_hierarchy_species(parameters)
    )
    if neutrino_phase_space is None:
        neutrino_templates = ()
        if neutrino_mode_masses:
            raise ValueError("Neutrino eigenstates require initial phase-space states.")
    else:
        if not isinstance(neutrino_phase_space, (list, tuple)):
            raise ValueError("Neutrino phase space must be a sequence of states.")
        if len(neutrino_phase_space) != len(neutrino_mode_masses):
            raise ValueError("Neutrino states must match the configured mass eigenstates.")
        neutrino_templates = tuple(dict(state) for state in neutrino_phase_space)
    if baryon_fraction > 0.0 and not callable(opacity_per_conformal_time):
        opacity_values = np.asarray(opacity_per_conformal_time)
        if opacity_values.ndim > 1 or np.any(~np.isfinite(opacity_values)) or np.any(
            opacity_values < 0.0
        ):
            raise ValueError("Thomson opacity must be finite and nonnegative.")

    layout = {}
    initial_blocks = []
    state_size = 0

    def add_block(name, values):
        nonlocal state_size
        block = np.asarray(values, dtype=complex)
        if np.any(~np.isfinite(block)):
            raise ValueError(f"Initial state block {name} must be finite.")
        layout[name] = (state_size, state_size + block.size, block.shape)
        initial_blocks.append(block.reshape(-1))
        state_size += block.size

    add_block(
        "background",
        (
            initial.N_GeV,
            initial.Ndot_GeV2,
            initial.Theta_i_GeV,
            initial.t_i_GeVinv,
        ),
    )
    for key in mode_keys:
        add_block(key, initial_perturbations[key])
    if baryon_fraction > 0.0:
        add_block(
            "baryon_density_contrast",
            initial_perturbations["baryon_density_contrast"],
        )
        add_block(
            "baryon_velocity_projection",
            initial_perturbations["baryon_velocity_projection"],
        )
    add_block("photon_intensity_multipoles", photon_intensity)
    add_block("photon_polarization_multipoles", photon_polarization)
    add_block("photon_free_streaming_distance_GeVinv", np.zeros_like(photon_momenta))
    for index, state in enumerate(neutrino_templates):
        if "distribution_multipoles" not in state:
            raise ValueError(f"Neutrino state {index} is missing distribution_multipoles.")
        multipoles = np.asarray(state["distribution_multipoles"], dtype=complex)
        if (
            multipoles.ndim != 2
            or multipoles.shape[0]
            != np.shape(state.get("comoving_momenta_GeV"))[0]
            or multipoles.shape[1] < 3
            or np.any(~np.isfinite(multipoles))
        ):
            raise ValueError(f"Neutrino multipoles for state {index} are invalid.")
        add_block(f"neutrino_{index}_multipoles", multipoles)
        add_block(
            f"neutrino_{index}_free_streaming_distance_GeVinv",
            np.zeros(multipoles.shape[0]),
        )
    initial_state_vector = np.concatenate(initial_blocks)
    initial_background = background_quantities(
        0.0,
        np.real(
            initial_state_vector[
                layout["background"][0] : layout["background"][1]
            ]
        ),
        parameters,
        initial,
    )
    normalization_scales = np.ones(initial_state_vector.size)
    if normalize_state:
        hubble_reference = initial_background["H_GeV"]
        conformal_reference = initial.scale_factor_i * hubble_reference
        field_reference = max(parameters.Mpl_GeV, abs(initial.N_GeV),
                              abs(initial.Ndot_GeV2) / hubble_reference)
        clock_reference = initial.Theta_dot_i_GeV2 / hubble_reference

        def scale_block(name, values):
            start, stop, shape = layout[name]
            normalization_scales[start:stop] = np.broadcast_to(values, shape).reshape(-1)

        scale_block("background", [field_reference, field_reference * hubble_reference,
                                   clock_reference, 1.0 / hubble_reference])
        scale_block("delta_N_GeV", field_reference)
        scale_block("delta_N_prime_GeV2", field_reference * conformal_reference)
        scale_block("delta_Theta_GeV", clock_reference)
        scale_block("delta_Theta_prime_GeV2", clock_reference * conformal_reference)
        photon_reference = np.maximum.reduce((
            photon_distribution, abs(photon_momenta * photon_gradient),
            np.max(abs(photon_intensity), axis=1), np.max(abs(photon_polarization), axis=1),
            np.full(photon_momenta.shape, 1e-30),
        ))
        scale_block("photon_intensity_multipoles", photon_reference[:, None])
        scale_block("photon_polarization_multipoles", photon_reference[:, None])
        scale_block("photon_free_streaming_distance_GeVinv", 1.0 / conformal_reference)
        for index, template in enumerate(neutrino_templates):
            momenta = np.asarray(template["comoving_momenta_GeV"])
            phase_reference = np.maximum.reduce((
                np.asarray(template["background_distribution"]),
                abs(momenta * np.asarray(template["distribution_radial_gradient"])),
                np.max(abs(np.asarray(template["distribution_multipoles"])), axis=1),
                np.full(momenta.shape, 1e-30),
            ))
            scale_block(f"neutrino_{index}_multipoles", phase_reference[:, None])
            scale_block(f"neutrino_{index}_free_streaming_distance_GeVinv", 1.0 / conformal_reference)
        for name, (start, stop, _shape) in layout.items():
            if name != "background" and "free_streaming_distance" not in name:
                normalization_scales[start:stop] *= perturbation_amplitude_scale
        if np.any(~np.isfinite(normalization_scales)) or np.any(normalization_scales <= 0.0):
            raise ValueError("Mode normalization requires finite positive reference scales.")

    def extract_block(state_vector, name):
        start, stop, shape = layout[name]
        block = state_vector[start:stop].reshape(shape)
        return block.item() if shape == () else block

    def store_block(derivative, name, values):
        start, stop, shape = layout[name]
        block = np.asarray(values, dtype=complex)
        if block.shape != shape:
            if block.size != stop - start:
                raise ValueError(f"Derivative block {name} has an invalid shape.")
            block = block.reshape(shape)
        derivative[start:stop] = block.reshape(-1)

    def mode_rhs(log_scale_factor, state_vector, *, diagnostic_only=False):
        background_state = np.asarray(
            extract_block(state_vector, "background").real, dtype=float
        )
        background_rhs = rhs_log_scale_factor(
            log_scale_factor, background_state, parameters, initial
        )
        background = background_quantities(
            log_scale_factor, background_state, parameters, initial
        )
        scale_factor = background["scale_factor"]
        conformal_hubble = scale_factor * background["H_GeV"]
        if not np.isfinite(conformal_hubble) or conformal_hubble <= 0.0:
            raise ValueError("The mode integrator requires positive conformal Hubble.")
        field, field_dot = background_state[:2]
        field_prime = scale_factor * field_dot
        field_second_prime = scale_factor**2 * background["H_GeV"] * (
            background_rhs[1] + field_dot
        )
        theta_prime = scale_factor * background["Theta_dot_GeV2"]
        theta_second_prime = -2.0 * conformal_hubble * theta_prime

        baryon_density = (
            baryon_fraction * background["rho_m_bare_GeV4"]
        )
        cdm_density = background["rho_m_bare_GeV4"] - baryon_density
        mode_background = {
            "rho_m_bare_GeV4": cdm_density,
            "N_GeV": field,
            "N_prime_GeV2": field_prime,
            "N_second_prime_GeV3": field_second_prime,
            "Theta_prime_GeV2": theta_prime,
            "Theta_second_prime_GeV3": theta_second_prime,
            "rho_plus_pressure_matter_uncoupled_GeV4": (
                background["rho_plus_pressure_matter_uncoupled_GeV4"]
                - baryon_density
            ),
        }
        mode_perturbations = {
            key: extract_block(state_vector, key) for key in mode_keys
        }

        photon_state = dict(photon_phase_space)
        intensity = extract_block(state_vector, "photon_intensity_multipoles")
        polarization = extract_block(
            state_vector, "photon_polarization_multipoles"
        )
        photon_distance = np.asarray(
            extract_block(
                state_vector, "photon_free_streaming_distance_GeVinv"
            ).real,
            dtype=float,
        )
        photon_state["intensity_multipoles"] = intensity
        photon_state["polarization_multipoles"] = polarization
        photon_state["next_intensity_multipole"] = free_streaming_bessel_closure(
            intensity, wavenumber_GeV, photon_distance
        )
        photon_state["next_polarization_multipole"] = free_streaming_bessel_closure(
            polarization, wavenumber_GeV, photon_distance
        )

        neutrino_states = []
        for index, template in enumerate(neutrino_templates):
            state = dict(template)
            state["distribution_multipoles"] = extract_block(
                state_vector, f"neutrino_{index}_multipoles"
            )
            distance = np.asarray(
                extract_block(
                    state_vector,
                    f"neutrino_{index}_free_streaming_distance_GeVinv",
                ).real,
                dtype=float,
            )
            state["next_multipole"] = free_streaming_bessel_closure(
                state["distribution_multipoles"], wavenumber_GeV, distance
            )
            neutrino_states.append(state)

        baryon_state = None
        if baryon_fraction > 0.0:
            opacity = (
                opacity_per_conformal_time(log_scale_factor, background)
                if callable(opacity_per_conformal_time)
                else opacity_per_conformal_time
            )
            baryon_state = {
                "rho_bare_GeV4": baryon_density,
                "density_contrast": extract_block(
                    state_vector, "baryon_density_contrast"
                ),
                "velocity_projection": extract_block(
                    state_vector, "baryon_velocity_projection"
                ),
                "homogeneous_distribution_derivative": photon_phase_space[
                    "distribution_radial_gradient"
                ],
                "opacity_per_conformal_time": opacity,
            }

        assembled = assemble_coupled_dust_photon_scalar_mode(
            wavenumber_GeV,
            conformal_hubble,
            scale_factor,
            parameters,
            mode_background,
            mode_perturbations,
            photon_state,
            neutrino_phase_space=neutrino_states or None,
            baryon_phase_space=baryon_state,
        )
        if diagnostic_only:
            assembled["conformal_hubble_GeV"] = conformal_hubble
            assembled["background_rho_GeV4"] = background["rho_total_GeV4"]
            assembled["background_rho_plus_pressure_GeV4"] = (
                background["rho_total_GeV4"] + background["pressure_N_GeV4"]
                + background["pressure_theta_GeV4"] + background["pressure_gamma_GeV4"]
                + background["pressure_neutrino_GeV4"] + background["pressure_lambda_GeV4"]
            )
            return assembled

        derivative = np.zeros_like(state_vector, dtype=complex)
        store_block(derivative, "background", background_rhs)
        inverse_conformal_hubble = 1.0 / conformal_hubble
        scalar_rhs = assembled["rhs"]
        store_block(derivative, "delta_m", scalar_rhs["dust"]["delta_m_prime_GeV"] * inverse_conformal_hubble)
        store_block(derivative, "velocity_m", scalar_rhs["dust"]["velocity_m_prime_GeV"] * inverse_conformal_hubble)
        store_block(derivative, "delta_N_GeV", scalar_rhs["N"]["delta_N_prime_GeV2"] * inverse_conformal_hubble)
        store_block(derivative, "delta_N_prime_GeV2", scalar_rhs["N"]["delta_N_second_prime_GeV3"] * inverse_conformal_hubble)
        store_block(derivative, "delta_Theta_GeV", scalar_rhs["Theta"]["delta_Theta_prime_GeV2"] * inverse_conformal_hubble)
        store_block(derivative, "delta_Theta_prime_GeV2", scalar_rhs["Theta"]["delta_Theta_second_prime_GeV3"] * inverse_conformal_hubble)
        store_block(
            derivative,
            "photon_intensity_multipoles",
            scalar_rhs["photon"]["intensity_multipoles_prime"] * inverse_conformal_hubble,
        )
        store_block(
            derivative,
            "photon_polarization_multipoles",
            scalar_rhs["photon"]["polarization_multipoles_prime"] * inverse_conformal_hubble,
        )
        photon_speed = photon_group_velocity_local(field, parameters)
        store_block(
            derivative,
            "photon_free_streaming_distance_GeVinv",
            np.full_like(photon_momenta, photon_speed / conformal_hubble),
        )
        for index, (template, neutrino_rhs) in enumerate(
            zip(neutrino_templates, scalar_rhs["neutrinos"])
        ):
            store_block(
                derivative,
                f"neutrino_{index}_multipoles",
                neutrino_rhs * inverse_conformal_hubble,
            )
            neutrino_velocity = neutrino_group_velocity_local(
                np.asarray(template["comoving_momenta_GeV"]) / scale_factor,
                    neutrino_mode_masses[index],
                field,
                parameters,
            )
            store_block(
                derivative,
                f"neutrino_{index}_free_streaming_distance_GeVinv",
                neutrino_velocity / conformal_hubble,
            )
        if baryon_fraction > 0.0:
            baryon_rhs = scalar_rhs["baryons"]
            store_block(
                derivative,
                "baryon_density_contrast",
                baryon_rhs["baryon_density_contrast_rhs"]
                * inverse_conformal_hubble,
            )
            store_block(
                derivative,
                "baryon_velocity_projection",
                baryon_rhs["baryon_velocity_rhs"] * inverse_conformal_hubble,
            )
        return derivative

    def integration_rhs(log_scale, integration_state):
        return mode_rhs(log_scale, integration_state * normalization_scales) / normalization_scales

    solution = solve_ivp(
        integration_rhs if normalize_state else mode_rhs,
        log_a_span,
        initial_state_vector / normalization_scales,
        method=method,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        t_eval=t_eval,
    )
    if normalize_state:
        solution.y = normalization_scales[:, None] * solution.y
    result = {
        "solution": solution,
        "state_layout": layout,
        "scale_factor": initial.scale_factor_i * np.exp(solution.t),
        "wavenumber_GeV": wavenumber_GeV,
        "state_normalized": bool(normalize_state),
        "normalization_scales": normalization_scales,
    }
    if return_metric_history or return_conservation_history or return_local_mode_history:
        metric_keys = ("phi", "psi", "phi_prime_GeV", "psi_prime_GeV")
        metric_history = {key: [] for key in metric_keys}
        constraint_history = {key: [] for key in ("phi", "psi")}
        conservation_history = {}
        local_matrices, local_eigenvalues = [], []
        dynamic_indices = np.concatenate([
            np.arange(start, stop)
            for name, (start, stop, shape) in layout.items()
            if name != "background" and not name.endswith("free_streaming_distance_GeVinv")
        ])
        for log_scale, state in zip(solution.t, solution.y.T):
            assembled = mode_rhs(log_scale, state, diagnostic_only=True)
            for key in metric_keys:
                metric_history[key].append(assembled["metric"][key])
            for key in constraint_history:
                constraint_history[key].append(assembled["metric_constraint_residual"][key])
            if return_local_mode_history:
                base_state = state.copy()
                base_state[dynamic_indices] = 0.0
                base_derivative = mode_rhs(log_scale, base_state)[dynamic_indices]
                local_matrix = np.empty((dynamic_indices.size, dynamic_indices.size), dtype=complex)
                for column, state_index in enumerate(dynamic_indices):
                    trial = base_state.copy()
                    trial[state_index] += normalization_scales[state_index]
                    local_matrix[:, column] = (
                        mode_rhs(log_scale, trial)[dynamic_indices] - base_derivative
                    ) / normalization_scales[dynamic_indices]
                if np.any(~np.isfinite(local_matrix)):
                    raise ValueError("The assembled local mode generator must be finite.")
                local_matrices.append(local_matrix)
                local_eigenvalues.append(np.linalg.eigvals(local_matrix))
            if return_conservation_history:
                step = min(conservation_step_log_a, (log_a_span[1] - log_a_span[0]) / 4.0)
                if log_scale - step < log_a_span[0]:
                    offsets, coefficients = (0.0, step, 2.0 * step), (-3.0, 4.0, -1.0)
                elif log_scale + step > log_a_span[1]:
                    offsets, coefficients = (0.0, -step, -2.0 * step), (3.0, -4.0, 1.0)
                else:
                    offsets, coefficients = (-step, step), (-1.0, 1.0)
                derivative = mode_rhs(log_scale, state)
                neighbors = [
                    assembled if offset == 0.0 else mode_rhs(
                        log_scale + offset, state + offset * derivative, diagnostic_only=True
                    )
                    for offset in offsets
                ]
                hubble = assembled["conformal_hubble_GeV"]

                def directional_prime(section, key):
                    return hubble * sum(
                        coefficient * (neighbor[key] if section is None else neighbor[section][key])
                        for coefficient, neighbor in zip(coefficients, neighbors)
                    ) / (2.0 * step)

                stress = assembled["stress_moments"]
                stress_prime = {
                    key: directional_prime("stress_moments", key) for key in stress
                }
                enthalpy = assembled["background_rho_plus_pressure_GeV4"]
                metric = assembled["metric"]
                residuals = newtonian_gauge_conservation_residuals(
                    wavenumber_GeV, hubble, enthalpy, metric["psi"],
                    metric["phi_prime_GeV"], stress, stress_prime,
                )
                energy_scale = (
                    abs(stress_prime["delta_rho_GeV4"])
                    + abs(3.0 * hubble * (stress["delta_rho_GeV4"] + stress["delta_pressure_GeV4"]))
                    + abs(wavenumber_GeV * stress["longitudinal_flux_GeV4"])
                    + abs(3.0 * enthalpy * metric["phi_prime_GeV"])
                )
                momentum_scale = (
                    abs(stress_prime["longitudinal_flux_GeV4"])
                    + abs(4.0 * hubble * stress["longitudinal_flux_GeV4"])
                    + abs(wavenumber_GeV * enthalpy * metric["psi"])
                    + abs(wavenumber_GeV * stress["delta_pressure_GeV4"])
                    + abs(wavenumber_GeV * stress["longitudinal_anisotropic_stress_GeV4"])
                )
                for name, scale in (("energy", energy_scale), ("momentum", momentum_scale)):
                    residuals[name + "_relative_residual"] = abs(
                        residuals[name + "_residual_GeV5"]
                    ) / max(scale, np.finfo(float).tiny)
                for key in ("phi", "psi"):
                    actual_prime = directional_prime("metric", key)
                    constraint_prime = metric[key + "_prime_GeV"]
                    residuals[key + "_prime_residual_GeV"] = actual_prime - constraint_prime
                background_prime = directional_prime(None, "background_rho_GeV4")
                residuals["background_energy_residual_GeV5"] = background_prime + 3.0 * hubble * enthalpy
                residuals["background_energy_relative_residual"] = abs(
                    residuals["background_energy_residual_GeV5"]
                ) / max(abs(background_prime) + abs(3.0 * hubble * enthalpy), np.finfo(float).tiny)
                for key, value in residuals.items():
                    conservation_history.setdefault(key, []).append(value)
        if return_metric_history:
            result["metric_history"] = {
                key: np.asarray(values, dtype=complex)
                for key, values in metric_history.items()
            }
            result["metric_constraint_residual_history"] = {
                key: np.asarray(values, dtype=complex)
                for key, values in constraint_history.items()
            }
        if return_conservation_history:
            result["conservation_history"] = {
                key: np.asarray(values) for key, values in conservation_history.items()
            }
        if return_local_mode_history:
            result["local_mode_history"] = {
                "dynamic_state_indices": dynamic_indices,
                "generator_per_log_a": np.asarray(local_matrices),
                "eigenvalues_per_log_a": np.asarray(local_eigenvalues),
                "growth_rate_per_log_a": np.maximum(
                    0.0, np.max(np.asarray(local_eigenvalues).real, axis=1)
                ),
            }
    return result


def solve_coupled_scalar_mode_grid(
    wavenumbers_GeV,
    parameters,
    initial,
    log_a_span,
    initial_perturbations,
    photon_phase_space,
    **solver_options,
):
    """Integrate independent coupled scalar modes over a validated k grid.

    Each returned entry is the full single-k solution and carries its own
    state layout. This supplies mode histories for a later line-of-sight
    projection. ``initial_perturbations`` and ``photon_phase_space`` may be
    mappings or callables of k returning mappings. A callable neutrino state
    sequence may likewise be passed as ``neutrino_phase_space`` in
    ``solver_options``. This does not itself calculate transfer functions or
    C_ell.
    """
    wavenumbers = np.asarray(wavenumbers_GeV, dtype=float)
    if (
        wavenumbers.ndim != 1
        or wavenumbers.size == 0
        or np.any(~np.isfinite(wavenumbers))
        or np.any(wavenumbers <= 0.0)
    ):
        raise ValueError("Wavenumbers must be a nonempty finite positive vector.")
    modes = []
    for wavenumber in wavenumbers:
        mode_wavenumber = float(wavenumber)
        mode_perturbations = (
            initial_perturbations(mode_wavenumber)
            if callable(initial_perturbations)
            else initial_perturbations
        )
        mode_photons = (
            photon_phase_space(mode_wavenumber)
            if callable(photon_phase_space)
            else photon_phase_space
        )
        mode_options = dict(solver_options)
        neutrino_states = mode_options.get("neutrino_phase_space")
        if callable(neutrino_states):
            mode_options["neutrino_phase_space"] = neutrino_states(mode_wavenumber)
        modes.append(
            solve_coupled_scalar_mode(
                mode_wavenumber,
                parameters,
                initial,
                log_a_span,
                mode_perturbations,
                mode_photons,
                **mode_options,
            )
        )
    return {"wavenumbers_GeV": wavenumbers, "modes": tuple(modes)}


def scalar_temperature_transfer_from_mode_grid(
    mode_grid,
    photon_phase_space,
    ell_max,
):
    """Project final photon intensity multipoles to energy-brightness transfers.

    The mode initial conditions must represent unit primordial-curvature
    amplitude for these outputs to be physical transfer functions. The q^3
    projection reduces to delta-T/T for linear blackbody temperature
    perturbations; spectral distortions require a separate observable model.
    """
    if not isinstance(mode_grid, Mapping) or not isinstance(
        photon_phase_space, Mapping
    ):
        raise ValueError("Mode grid and photon phase space must be mappings.")
    if isinstance(ell_max, (bool, np.bool_)) or not isinstance(
        ell_max, (int, np.integer)
    ) or ell_max < 0:
        raise ValueError("ell_max must be a nonnegative integer.")
    for key in (
        "wavenumbers_GeV",
        "modes",
    ):
        if key not in mode_grid:
            raise ValueError(f"Mode grid is missing {key}.")
    for key in (
        "comoving_momenta_GeV",
        "comoving_quadrature_weights_GeV",
        "background_distribution",
    ):
        if key not in photon_phase_space:
            raise ValueError(f"Photon phase space is missing {key}.")

    momenta = np.asarray(photon_phase_space["comoving_momenta_GeV"], dtype=float)
    weights = np.asarray(
        photon_phase_space["comoving_quadrature_weights_GeV"], dtype=float
    )
    distribution = np.asarray(
        photon_phase_space["background_distribution"], dtype=float
    )
    wavenumbers = np.asarray(mode_grid["wavenumbers_GeV"], dtype=float)
    modes = tuple(mode_grid["modes"])
    if (
        momenta.ndim != 1
        or momenta.size == 0
        or weights.shape != momenta.shape
        or distribution.shape != momenta.shape
        or np.any(~np.isfinite(momenta))
        or np.any(momenta < 0.0)
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(distribution))
        or np.any(distribution < 0.0)
        or wavenumbers.ndim != 1
        or len(modes) != wavenumbers.size
        or np.any(~np.isfinite(wavenumbers))
        or np.any(wavenumbers <= 0.0)
    ):
        raise ValueError("Mode-grid and photon quadrature inputs are invalid.")
    normalization = 4.0 * np.sum(weights * momenta**3 * distribution)
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("Photon energy normalization must be positive and finite.")

    transfers = np.empty((wavenumbers.size, ell_max + 1), dtype=complex)
    for index, mode in enumerate(modes):
        if not isinstance(mode, Mapping) or "solution" not in mode or "state_layout" not in mode:
            raise ValueError(f"Mode result {index} is missing its solution layout.")
        layout = mode["state_layout"]
        if "photon_intensity_multipoles" not in layout:
            raise ValueError(f"Mode result {index} is missing photon multipoles.")
        start, stop, shape = layout["photon_intensity_multipoles"]
        if shape[0] != momenta.size or shape[1] <= ell_max:
            raise ValueError(
                f"Mode result {index} does not contain the requested photon multipoles."
            )
        final_multipoles = mode["solution"].y[start:stop, -1].reshape(shape)
        transfers[index] = np.sum(
            weights[:, None]
            * momenta[:, None] ** 3
            * final_multipoles[:, : ell_max + 1],
            axis=0,
        ) / normalization
    return {
        "wavenumbers_GeV": wavenumbers,
        "ell": np.arange(ell_max + 1),
        "temperature_transfer": transfers,
    }


def scalar_temperature_polarization_transfers_from_mode_grid(
    mode_grid,
    photon_phase_space,
    ell_max,
):
    """Project final intensity and scalar E-polarization multipoles.

    The polarization hierarchy uses Q(mu)=(1-mu^2) sum_l (2l+1) P_l P_l(mu).
    Its spin-2 projection is normalized relative to the temperature transfer
    by E_l=-0.5*sqrt((l-2)!/(l+2)!)*integral Q(mu) P_l^2(mu) dmu.
    """
    temperature_data = scalar_temperature_transfer_from_mode_grid(
        mode_grid,
        photon_phase_space,
        ell_max,
    )
    momenta = np.asarray(photon_phase_space["comoving_momenta_GeV"], dtype=float)
    weights = np.asarray(
        photon_phase_space["comoving_quadrature_weights_GeV"], dtype=float
    )
    distribution = np.asarray(
        photon_phase_space["background_distribution"], dtype=float
    )
    normalization = 4.0 * np.sum(weights * momenta**3 * distribution)
    wavenumbers = temperature_data["wavenumbers_GeV"]
    modes = tuple(mode_grid["modes"])
    e_transfers = np.zeros_like(temperature_data["temperature_transfer"])

    for index, mode in enumerate(modes):
        layout = mode["state_layout"]
        if "photon_polarization_multipoles" not in layout:
            raise ValueError(
                f"Mode result {index} is missing photon polarization multipoles."
            )
        start, stop, shape = layout["photon_polarization_multipoles"]
        if (
            len(shape) != 2
            or shape[0] != momenta.size
            or shape[1] <= ell_max
        ):
            raise ValueError(
                f"Mode result {index} does not contain the requested "
                "polarization multipoles."
            )
        polarization = np.asarray(
            mode["solution"].y[start:stop, -1].reshape(shape), dtype=complex
        )
        if np.any(~np.isfinite(polarization)):
            raise ValueError(
                f"Mode result {index} has non-finite polarization multipoles."
            )
        brightness_multipoles = np.sum(
            weights[:, None]
            * momenta[:, None] ** 3
            * polarization,
            axis=0,
        ) / normalization
        if ell_max < 2:
            continue

        hierarchy_ell_max = shape[1] - 1
        quadrature_order = max(
            32,
            (ell_max + hierarchy_ell_max + 4) // 2,
        )
        cosines, quadrature_weights = roots_legendre(quadrature_order)
        legendre_coefficients = (
            2.0 * np.arange(shape[1]) + 1.0
        ) * brightness_multipoles
        stokes_q = (1.0 - cosines**2) * np.polynomial.legendre.legval(
            cosines, legendre_coefficients
        )
        for ell in range(2, ell_max + 1):
            spin_normalization = 1.0 / np.sqrt(
                (ell - 1.0) * ell * (ell + 1.0) * (ell + 2.0)
            )
            e_transfers[index, ell] = (
                -0.5
                * spin_normalization
                * np.sum(
                    quadrature_weights
                    * stokes_q
                    * lpmv(2, ell, cosines)
                )
            )
    return {
        **temperature_data,
        "e_polarization_transfer": e_transfers,
    }


def unlensed_scalar_temperature_cls_from_mode_grid(
    mode_grid,
    photon_phase_space,
    ell_max,
    *,
    scalar_amplitude=2.1e-9,
    scalar_spectral_index=0.965,
    pivot_wavenumber_GeV=1.0e-3,
):
    """Integrate unlensed scalar TT C_ell from unit-curvature mode transfers.

    Uses C_ell = 4 pi integral d ln(k) P_R(k) |Delta_ell(k)|^2. The supplied
    modes must use consistent primordial-curvature-normalized initial data and
    cover the k range required by the desired spectrum. This direct hierarchy
    projection does not include lensing or polarization spectra.
    """
    wavenumbers = np.asarray(mode_grid.get("wavenumbers_GeV"), dtype=float)
    if (
        wavenumbers.ndim != 1
        or wavenumbers.size < 2
        or np.any(~np.isfinite(wavenumbers))
        or np.any(wavenumbers <= 0.0)
        or np.any(np.diff(wavenumbers) <= 0.0)
    ):
        raise ValueError("C_ell projection requires at least two increasing positive k values.")
    if (
        not np.isfinite(scalar_amplitude)
        or scalar_amplitude <= 0.0
        or not np.isfinite(scalar_spectral_index)
        or not np.isfinite(pivot_wavenumber_GeV)
        or pivot_wavenumber_GeV <= 0.0
    ):
        raise ValueError("Primordial-spectrum parameters must be finite and physical.")
    mode_scale_factors = []
    for index, mode in enumerate(mode_grid["modes"]):
        scale_history = np.asarray(mode.get("scale_factor"), dtype=float)
        if (
            scale_history.ndim != 1
            or scale_history.size == 0
            or np.any(~np.isfinite(scale_history))
        ):
            raise ValueError(f"Mode result {index} has no valid scale-factor history.")
        mode_scale_factors.append(scale_history[-1])
    if not np.allclose(mode_scale_factors, 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("Present-day C_ell projection requires every mode to end at a=1.")

    transfer_data = scalar_temperature_transfer_from_mode_grid(
        mode_grid,
        photon_phase_space,
        ell_max,
    )
    primordial_power = scalar_amplitude * (
        wavenumbers / pivot_wavenumber_GeV
    ) ** (scalar_spectral_index - 1.0)
    cls = 4.0 * np.pi * np.trapz(
        primordial_power[:, None]
        * np.abs(transfer_data["temperature_transfer"]) ** 2,
        x=np.log(wavenumbers),
        axis=0,
    )
    return {
        **transfer_data,
        "primordial_power": primordial_power,
        "cl_tt_unlensed": cls,
        "evaluation_scale_factor": 1.0,
    }


def unlensed_scalar_temperature_polarization_cls_from_mode_grid(
    mode_grid,
    photon_phase_space,
    ell_max,
    *,
    scalar_amplitude=2.1e-9,
    scalar_spectral_index=0.965,
    pivot_wavenumber_GeV=1.0e-3,
):
    """Integrate unlensed scalar TT, TE, and EE spectra from mode histories."""
    temperature_spectra = unlensed_scalar_temperature_cls_from_mode_grid(
        mode_grid,
        photon_phase_space,
        ell_max,
        scalar_amplitude=scalar_amplitude,
        scalar_spectral_index=scalar_spectral_index,
        pivot_wavenumber_GeV=pivot_wavenumber_GeV,
    )
    transfer_data = scalar_temperature_polarization_transfers_from_mode_grid(
        mode_grid,
        photon_phase_space,
        ell_max,
    )
    primordial_power = temperature_spectra["primordial_power"]
    log_wavenumbers = np.log(temperature_spectra["wavenumbers_GeV"])
    temperature_transfer = transfer_data["temperature_transfer"]
    e_transfer = transfer_data["e_polarization_transfer"]
    return {
        **temperature_spectra,
        "e_polarization_transfer": e_transfer,
        "cl_te_unlensed": 4.0
        * np.pi
        * np.trapz(
            primordial_power[:, None]
            * np.real(temperature_transfer * np.conjugate(e_transfer)),
            x=log_wavenumbers,
            axis=0,
        ),
        "cl_ee_unlensed": 4.0
        * np.pi
        * np.trapz(
            primordial_power[:, None] * np.abs(e_transfer) ** 2,
            x=log_wavenumbers,
            axis=0,
        ),
    }


def assemble_h_zero_dust_scalar_mode(
    wavenumber_GeV,
    conformal_hubble_GeV,
    scale_factor,
    parameters,
    background,
    perturbations,
):
    """Assemble the h=0 dust-scalar mode, preserving its restricted contract."""
    if parameters.h_GeV_inv != 0.0:
        raise ValueError("This closed perturbation slice requires h_GeV_inv=0.")
    return assemble_coupled_dust_scalar_mode(
        wavenumber_GeV,
        conformal_hubble_GeV,
        scale_factor,
        parameters,
        background,
        perturbations,
    )
