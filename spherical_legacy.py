"""Retarded linear scalar response to a uniform spherical source in flat space."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq

from flrw_fiducial import MPL_GEV
from solar_thinshell import G, M_sun, R_sun, c, m_to_GeVinv, rho_kgm3_to_GeV4


EARTH_MASS_KG = 5.9722e24
EARTH_RADIUS_M = 6.371e6
DEFAULT_G_GEV_INV = 0.0
DEFAULT_H_GEV_INV = 1e-40
SAMPLE_TIMES = (0.0, 0.5, 1.0, 2.0, 4.0)


def kinetic_transition_acceleration(coupling_GeV_inv, beta, scale_GeV):
    """Return the spherical Newtonian-acceleration scale for beta*(grad N)^4/Lambda^4."""
    values = (coupling_GeV_inv, beta, scale_GeV)
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in values):
        raise ValueError("The coupling, beta and scale must be finite scalars.")
    if coupling_GeV_inv == 0.0 or beta <= 0.0 or scale_GeV <= 0.0:
        raise ValueError("Require a nonzero coupling and positive beta and kinetic scale.")
    acceleration = (
        c**2 * m_to_GeVinv * scale_GeV**2
        / (4.0 * MPL_GEV**2 * abs(coupling_GeV_inv) * np.sqrt(beta))
    )
    if not np.isfinite(acceleration) or acceleration <= 0.0:
        raise ValueError("The transition acceleration is outside the numerical range.")
    return float(acceleration)


def kinetic_scale_for_transition(coupling_GeV_inv, beta, acceleration_m_s2):
    """Return Lambda in GeV for a chosen spherical transition acceleration."""
    values = (coupling_GeV_inv, beta, acceleration_m_s2)
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in values):
        raise ValueError("The coupling, beta and acceleration must be finite scalars.")
    if coupling_GeV_inv == 0.0 or beta <= 0.0 or acceleration_m_s2 <= 0.0:
        raise ValueError("Require a nonzero coupling and positive beta and transition acceleration.")
    scale = np.sqrt(
        4.0 * MPL_GEV**2 * abs(coupling_GeV_inv) * np.sqrt(beta)
        * acceleration_m_s2 / (c**2 * m_to_GeVinv)
    )
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("The kinetic scale is outside the numerical range.")
    return float(scale)


def kinetic_screening_factor(acceleration_m_s2, transition_acceleration_m_s2):
    """Solve y + (a_N/a_*)^2 y^3 = 1 for the static spherical branch."""
    acceleration = np.asarray(acceleration_m_s2, dtype=float)
    if (
        np.any(~np.isfinite(acceleration)) or np.any(acceleration < 0.0)
        or np.ndim(transition_acceleration_m_s2) != 0
        or not np.isfinite(transition_acceleration_m_s2)
        or transition_acceleration_m_s2 <= 0.0
    ):
        raise ValueError("Accelerations must be finite and nonnegative; the transition must be positive.")
    ratio = acceleration / transition_acceleration_m_s2
    if np.any(~np.isfinite(ratio)) or np.any(ratio > np.finfo(float).max / 3.0):
        raise ValueError("The acceleration ratio is outside the numerical range.")
    scaled_gradient = (2.0 / np.sqrt(3.0)) * np.sinh(
        np.arcsinh(1.5 * np.sqrt(3.0) * ratio) / 3.0
    )
    factor = np.divide(scaled_gradient, ratio, out=np.ones_like(ratio), where=ratio != 0.0)
    return float(factor) if factor.ndim == 0 else factor


def _transition_mu_and_derivative(gradient, beta, epsilon0, ir_amplification, smoothing, uv_power=2, uv_threshold=None):
    gradient = np.asarray(gradient, dtype=float)
    if smoothing == 0.0:
        norm = np.hypot(1.0, gradient)
        infrared = gradient / (ir_amplification * norm)
        infrared_derivative = 1.0 / (ir_amplification * norm**3)
    else:
        regularized = np.hypot(gradient, smoothing)
        norm = np.hypot(1.0, regularized)
        infrared = gradient**2 / (ir_amplification * (regularized + smoothing) * norm)
        infrared_derivative = gradient * (1.0 + smoothing * regularized) / (
            ir_amplification * regularized * norm**3
        )
    if uv_threshold is None:
        ultraviolet = beta * gradient**uv_power
        ultraviolet_derivative = beta * uv_power * gradient**(uv_power - 1)
    else:
        squared = gradient**2
        fraction = squared / (uv_threshold**4 + squared)
        ultraviolet = beta * gradient**4 * fraction
        ultraviolet_derivative = beta * gradient**3 * (6.0 * fraction - 2.0 * fraction**2)
    return epsilon0 + infrared + ultraviolet, infrared_derivative + ultraviolet_derivative


def solve_transition_flux(
    source, beta, *, epsilon0=0.0, ir_amplification=1.0, smoothing=0.0,
    uv_power=2, uv_threshold=None, rtol=1e-12, max_iterations=100,
):
    """Solve mu(u)*u=source and report static spatial characteristics separately."""
    values = np.asarray(source, dtype=float)
    if (
        np.any(~np.isfinite(values)) or np.any(values < 0.0)
        or np.ndim(beta) != 0 or not np.isfinite(beta) or beta < 0.0
        or np.ndim(epsilon0) != 0 or not np.isfinite(epsilon0) or epsilon0 < 0.0
        or np.ndim(ir_amplification) != 0 or not np.isfinite(ir_amplification) or ir_amplification <= 0.0
        or np.ndim(smoothing) != 0 or not np.isfinite(smoothing) or smoothing < 0.0
        or (smoothing > 0.0 and epsilon0 <= 0.0)
        or isinstance(uv_power, bool) or not isinstance(uv_power, (int, np.integer)) or uv_power not in (2, 4)
        or (uv_threshold is not None and (np.ndim(uv_threshold) != 0 or not np.isfinite(uv_threshold) or uv_threshold <= 0.0))
        or np.ndim(rtol) != 0 or not np.isfinite(rtol) or rtol <= 0.0
        or isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 1
    ):
        raise ValueError("Source, beta, epsilon0 and smoothing must be nonnegative; amplification and tolerance positive; uv_power must be 2 or 4.")
    flat = values.reshape(-1)
    positive = flat > 0.0
    gradient = np.zeros_like(flat)
    active_source = flat[positive]
    if active_source.size:
        with np.errstate(over="ignore", invalid="ignore"):
            scaled_source = ir_amplification * active_source
            linear_bound = 0.5 * scaled_source + 0.5 * np.hypot(scaled_source, 2.0 * np.sqrt(scaled_source))
        if smoothing > 0.0:
            linear_bound = np.full_like(active_source, np.inf)
        if beta > 0.0:
            with np.errstate(over="ignore", invalid="ignore"):
                if uv_threshold is not None:
                    low_bound = np.power(2.0 * uv_threshold**4 * active_source / beta, 1.0 / 7.0)
                    high_bound = np.power(2.0 * active_source / beta, 1.0 / 5.0)
                    nonlinear_bound = np.where(low_bound <= uv_threshold**2, low_bound, high_bound)
                else:
                    nonlinear_bound = (
                        np.cbrt(active_source / beta) if uv_power == 2
                        else np.power(active_source / beta, 1.0 / (uv_power + 1.0))
                    )
            upper = np.minimum(linear_bound, nonlinear_bound)
        else:
            upper = linear_bound
        if epsilon0 > 0.0:
            upper = np.minimum(upper, active_source / epsilon0)
        if np.any(~np.isfinite(upper)) or np.any(upper <= 0.0):
            raise ValueError("The source is outside the numerical range of the Newton solver.")
        lower = np.zeros_like(upper)
        current = 0.5 * upper
        converged = np.zeros_like(current, dtype=bool)
        for _iteration in range(max_iterations):
            with np.errstate(over="ignore", invalid="ignore"):
                mu, mu_derivative = _transition_mu_and_derivative(current, beta, epsilon0, ir_amplification, smoothing, uv_power, uv_threshold)
                residual = current * mu - active_source
                derivative = mu + current * mu_derivative
            if np.any(~np.isfinite(residual)) or np.any(~np.isfinite(derivative)):
                raise ValueError("The Newton solver exceeded the finite numerical range.")
            converged |= np.abs(residual) <= rtol * active_source
            if np.all(converged):
                break
            lower = np.where((residual < 0.0) & ~converged, current, lower)
            upper = np.where((residual >= 0.0) & ~converged, current, upper)
            proposal = current - residual / derivative
            midpoint = 0.5 * lower + 0.5 * upper
            admissible = np.isfinite(proposal) & (proposal > lower) & (proposal < upper)
            current = np.where(converged, current, np.where(admissible, proposal, midpoint))
        else:
            raise RuntimeError("The vectorized Newton solver did not converge.")
        gradient[positive] = current
    mu, mu_derivative = _transition_mu_and_derivative(gradient, beta, epsilon0, ir_amplification, smoothing, uv_power, uv_threshold)
    radial_coefficient = mu + gradient * mu_derivative
    radial_speed_squared = np.divide(
        radial_coefficient, mu, out=np.full_like(mu, np.nan), where=mu > 0.0,
    )
    inverse_response_ratio = np.divide(
        mu, radial_coefficient, out=np.full_like(mu, np.nan), where=radial_coefficient > 0.0,
    )
    shape = values.shape
    result = {
        "gradient_u": gradient.reshape(shape),
        "mu": mu.reshape(shape),
        "radial_coefficient": radial_coefficient.reshape(shape),
        "radial_speed_squared_over_metric": radial_speed_squared.reshape(shape),
        "inverse_response_ratio": inverse_response_ratio.reshape(shape),
        "characteristic_defined": (mu > 0.0).reshape(shape),
    }
    if values.ndim == 0:
        return {key: bool(value) if key == "characteristic_defined" else float(value) for key, value in result.items()}
    return result


def preferred_clock_characteristics(
    gradient_u, beta, epsilon0, *, ir_amplification=1.0, smoothing=0.0, uv_power=2, uv_threshold=None,
):
    """Return fixed-clock scalar coefficients normalized to a canonical static vacuum."""
    gradient = np.asarray(gradient_u, dtype=float)
    if (
        np.any(~np.isfinite(gradient)) or np.any(gradient < 0.0)
        or np.ndim(beta) != 0 or not np.isfinite(beta) or beta < 0.0
        or np.ndim(epsilon0) != 0 or not np.isfinite(epsilon0) or epsilon0 <= 0.0
        or np.ndim(ir_amplification) != 0 or not np.isfinite(ir_amplification) or ir_amplification <= 0.0
        or np.ndim(smoothing) != 0 or not np.isfinite(smoothing) or smoothing < 0.0
        or isinstance(uv_power, bool) or not isinstance(uv_power, (int, np.integer)) or uv_power not in (2, 4)
        or (uv_threshold is not None and (np.ndim(uv_threshold) != 0 or not np.isfinite(uv_threshold) or uv_threshold <= 0.0))
    ):
        raise ValueError("Gradient and beta must be nonnegative; epsilon0 and amplification must be positive and finite.")
    norm = np.hypot(1.0, gradient)
    ratio = gradient / norm
    mu, mu_derivative = _transition_mu_and_derivative(gradient, beta, epsilon0, ir_amplification, smoothing, uv_power, uv_threshold)
    spatial_tangential = mu / epsilon0
    spatial_radial = (mu + gradient * mu_derivative) / epsilon0
    target_radial_speed_squared = 1.0 / (1.0 + 2.0 * ratio**2)
    time_inertia = spatial_radial / target_radial_speed_squared
    if any(np.any(~np.isfinite(value)) for value in (spatial_tangential, spatial_radial, time_inertia)):
        raise ValueError("The preferred-clock kinetic coefficients are outside the numerical range.")
    result = {
        "mu": mu,
        "spatial_tangential_coefficient": spatial_tangential,
        "spatial_radial_coefficient": spatial_radial,
        "time_inertia": time_inertia,
        "relative_time_multiplier": time_inertia / spatial_tangential,
        "radial_speed_squared_over_metric": spatial_radial / time_inertia,
        "tangential_speed_squared_over_metric": spatial_tangential / time_inertia,
    }
    if gradient.ndim == 0:
        return {key: float(value) for key, value in result.items()}
    return result


def regularized_clock_time_derivatives(invariant, beta, epsilon0, ir_amplification, smoothing, *, uv_power=2, uv_threshold=None):
    """Return Z(s), dZ/ds and d2Z/ds2 for s=(X_perp+X_parallel)/E_star^2."""
    value = np.asarray(invariant, dtype=float)
    if (
        np.any(~np.isfinite(value)) or np.any(value < 0.0)
        or np.ndim(beta) != 0 or not np.isfinite(beta) or beta < 0.0
        or np.ndim(epsilon0) != 0 or not np.isfinite(epsilon0) or epsilon0 <= 0.0
        or np.ndim(ir_amplification) != 0 or not np.isfinite(ir_amplification) or ir_amplification <= 0.0
        or np.ndim(smoothing) != 0 or not np.isfinite(smoothing) or smoothing <= 0.0
        or isinstance(uv_power, bool) or not isinstance(uv_power, (int, np.integer)) or uv_power not in (2, 4)
        or (uv_threshold is not None and (np.ndim(uv_threshold) != 0 or not np.isfinite(uv_threshold) or uv_threshold <= 0.0))
    ):
        raise ValueError("The invariant and beta must be nonnegative; floor, amplification and smoothing must be positive.")
    regularized = np.sqrt(value + smoothing**2)
    denominator = 1.0 + regularized**2
    infrared = value / (ir_amplification * (regularized + smoothing) * np.sqrt(denominator))
    if uv_threshold is not None:
        denominator_uv = uv_threshold**4 + value
        fraction = value / denominator_uv
        ultraviolet = beta * value**2 * fraction
        ultraviolet_first = beta * value * fraction * (3.0 - fraction)
        ultraviolet_second = 2.0 * beta * fraction * (3.0 - 3.0 * fraction + fraction**2)
        ultraviolet_third = 6.0 * beta * (1.0 - fraction)**3 / denominator_uv
    elif uv_power == 4:
        ultraviolet = beta * value**2
        ultraviolet_first = 2.0 * beta * value
        ultraviolet_second = np.full_like(value, 2.0 * beta)
        ultraviolet_third = np.zeros_like(value)
    else:
        ultraviolet = beta * value
        ultraviolet_first = np.full_like(value, beta)
        ultraviolet_second = np.zeros_like(value)
        ultraviolet_third = np.zeros_like(value)
    mu = epsilon0 + infrared + ultraviolet
    mu_first = ultraviolet_first + (1.0 + smoothing * regularized) / (
        2.0 * ir_amplification * regularized * denominator**1.5
    )
    mu_second = ultraviolet_second + (
        -1.0 / (regularized**3 * denominator**1.5)
        - 3.0 * (1.0 + smoothing * regularized) / (regularized * denominator**2.5)
    ) / (4.0 * ir_amplification)
    mu_third = ultraviolet_third + (
        3.0 / (regularized**4 * denominator**1.5)
        + 6.0 / (regularized**2 * denominator**2.5)
        + 15.0 * (1.0 + smoothing * regularized) / denominator**3.5
    ) / (8.0 * ir_amplification * regularized)
    radial = mu + 2.0 * value * mu_first
    radial_first = 3.0 * mu_first + 2.0 * value * mu_second
    radial_second = 5.0 * mu_second + 2.0 * value * mu_third
    target_inverse = (1.0 + 3.0 * value) / (1.0 + value)
    target_first = 2.0 / (1.0 + value)**2
    target_second = -4.0 / (1.0 + value)**3
    inertia = radial * target_inverse / epsilon0
    first = (radial_first * target_inverse + radial * target_first) / epsilon0
    second = (radial_second * target_inverse + 2.0 * radial_first * target_first + radial * target_second) / epsilon0
    if any(np.any(~np.isfinite(item)) for item in (inertia, first, second)):
        raise ValueError("The regularized clock coefficients are outside the numerical range.")
    if value.ndim == 0:
        return float(inertia), float(first), float(second)
    return inertia, first, second


def regularized_clock_homogeneous_principal(
    temporal_gradient_u, beta, epsilon0, *, ir_amplification=1.0, smoothing, uv_power=2, uv_threshold=None,
):
    """Return fixed-clock scalar principal coefficients on a homogeneous evolving field."""
    temporal_gradient = np.asarray(temporal_gradient_u, dtype=float)
    if np.any(~np.isfinite(temporal_gradient)):
        raise ValueError("The homogeneous temporal gradient must be finite.")
    temporal_invariant = temporal_gradient**2
    inertia, first, second = regularized_clock_time_derivatives(
        temporal_invariant, beta, epsilon0, ir_amplification, smoothing, uv_power=uv_power, uv_threshold=uv_threshold,
    )
    time_coefficient = inertia + 5.0 * temporal_invariant * first + 2.0 * temporal_invariant**2 * second
    spatial_coefficient = 1.0 - temporal_invariant * first
    speed_squared = np.divide(
        spatial_coefficient, time_coefficient,
        out=np.full_like(temporal_invariant, np.nan), where=time_coefficient != 0.0,
    )
    result = {
        "time_coefficient": time_coefficient,
        "spatial_coefficient": spatial_coefficient,
        "speed_squared_over_metric": speed_squared,
        "fixed_clock_hyperbolic": (time_coefficient > 0.0) & (spatial_coefficient > 0.0),
    }
    if temporal_gradient.ndim == 0:
        return {key: bool(item) if key == "fixed_clock_hyperbolic" else float(item) for key, item in result.items()}
    return result


def regularized_clock_homogeneous_threshold(
    beta, epsilon0, *, ir_amplification=1.0, smoothing, max_gradient=1e4, uv_power=2, uv_threshold=None,
):
    """Find the first fixed-clock homogeneous loss of a principal coefficient."""
    if np.ndim(max_gradient) != 0 or not np.isfinite(max_gradient) or max_gradient <= 1e-12:
        raise ValueError("The maximum homogeneous gradient must be finite and greater than 1e-12.")
    gradients = np.concatenate(([0.0], np.geomspace(1e-12, max_gradient, 401)))
    principal = regularized_clock_homogeneous_principal(
        gradients, beta, epsilon0, ir_amplification=ir_amplification, smoothing=smoothing,
        uv_power=uv_power, uv_threshold=uv_threshold,
    )
    crossings = []
    for key in ("time_coefficient", "spatial_coefficient"):
        coefficients = np.asarray(principal[key])
        nonpositive = np.flatnonzero(coefficients <= 0.0)
        if nonpositive.size == 0:
            continue
        index = int(nonpositive[0])
        if index == 0:
            crossing = 0.0
        else:
            crossing = brentq(
                lambda gradient: regularized_clock_homogeneous_principal(
                    gradient, beta, epsilon0, ir_amplification=ir_amplification, smoothing=smoothing,
                    uv_power=uv_power, uv_threshold=uv_threshold,
                )[key],
                float(gradients[index - 1]), float(gradients[index]),
                xtol=1e-15, rtol=1e-10,
            )
        crossings.append((float(crossing), key))
    result = {
        "searched_max_abs_Ndot_over_Estar": float(max_gradient),
        "first_loss_abs_Ndot_over_Estar": None,
        "first_lost_coefficient": None,
        "large_gradient_limit": (
            "for beta>0 the spatial coefficient tends to negative infinity and fixed-clock c_squared tends to "
            + ("-2/15" if uv_power == 4 or uv_threshold is not None else "-1/6")
            if beta > 0.0 else "not established by the beta>0 asymptotic result"
        ),
        "scope": "fixed-clock homogeneous scalar principal part, not a cosmological trajectory or coupled stability",
    }
    if crossings:
        crossing, key = min(crossings)
        result["first_loss_abs_Ndot_over_Estar"] = crossing
        result["first_lost_coefficient"] = key
    return result


def regularized_clock_kinetic_lagrangian(
    X_perp_GeV4, X_parallel_GeV4, gradient_scale_GeV2, beta, epsilon0, *,
    ir_amplification=1.0, smoothing, uv_power=2, uv_threshold=None,
):
    """Evaluate a smooth clock-frame kinetic action for one scalar pair of invariants."""
    values = (X_perp_GeV4, X_parallel_GeV4, gradient_scale_GeV2)
    if any(np.ndim(value) != 0 or not np.isfinite(value) for value in values):
        raise ValueError("The clock-frame invariants and gradient scale must be finite scalars.")
    if X_perp_GeV4 < 0.0 or X_parallel_GeV4 < 0.0 or gradient_scale_GeV2 <= 0.0:
        raise ValueError("The clock-frame invariants must be nonnegative and the gradient scale positive.")
    scale_squared = gradient_scale_GeV2**2
    spatial = X_perp_GeV4 / scale_squared
    temporal = X_parallel_GeV4 / scale_squared
    inertia, _first, _second = regularized_clock_time_derivatives(
        spatial + temporal, beta, epsilon0, ir_amplification, smoothing, uv_power=uv_power, uv_threshold=uv_threshold,
    )

    def normalized_spatial_integrand(fraction):
        mu, _derivative = _transition_mu_and_derivative(
            np.sqrt(spatial * fraction), beta, epsilon0, ir_amplification, smoothing, uv_power, uv_threshold,
        )
        return float(mu)

    integral = quad(normalized_spatial_integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-10)[0] * spatial
    result = 0.5 * inertia * X_parallel_GeV4 - scale_squared * integral / (2.0 * epsilon0)
    if not np.isfinite(result):
        raise ValueError("The regularized clock kinetic action is outside the numerical range.")
    return float(result)


def homogeneous_safe_clock_inertia(
    spatial_invariant, temporal_invariant, beta, epsilon0, *,
    ir_amplification=1.0, smoothing, temporal_budget=0.5, uv_power=2, uv_threshold=None,
):
    """Damp the static clock inertia as the homogeneous temporal invariant grows."""
    spatial, temporal = np.broadcast_arrays(
        np.asarray(spatial_invariant, dtype=float), np.asarray(temporal_invariant, dtype=float),
    )
    if (
        np.any(~np.isfinite(spatial)) or np.any(spatial < 0.0)
        or np.any(~np.isfinite(temporal)) or np.any(temporal < 0.0)
        or np.ndim(temporal_budget) != 0 or not np.isfinite(temporal_budget)
        or not 0.0 < temporal_budget < np.e
    ):
        raise ValueError("The invariants must be finite and nonnegative; temporal_budget must lie in (0,e).")
    static_inertia = regularized_clock_time_derivatives(
        spatial, beta, epsilon0, ir_amplification, smoothing, uv_power=uv_power, uv_threshold=uv_threshold,
    )[0]
    vacuum_slope = regularized_clock_time_derivatives(
        0.0, beta, epsilon0, ir_amplification, smoothing, uv_power=uv_power, uv_threshold=uv_threshold,
    )[1]
    if not np.isfinite(vacuum_slope) or vacuum_slope <= 0.0:
        raise ValueError("The static vacuum inertia slope must be positive and finite.")
    temporal_scale = temporal_budget / vacuum_slope
    inertia = 1.0 + (static_inertia - 1.0) * np.exp(-temporal / temporal_scale)
    if np.any(~np.isfinite(inertia)) or np.any(inertia <= 0.0):
        raise ValueError("The damped clock inertia must remain positive and finite.")
    if spatial.ndim == 0:
        return float(inertia), float(temporal_scale)
    return inertia, float(temporal_scale)


def homogeneous_safe_clock_principal(
    temporal_gradient_u, beta, epsilon0, *, ir_amplification=1.0, smoothing,
    temporal_budget=0.5, uv_power=2, uv_threshold=None,
):
    """Return the exact fixed-clock principal coefficients on a homogeneous field."""
    gradient = np.asarray(temporal_gradient_u, dtype=float)
    if np.any(~np.isfinite(gradient)):
        raise ValueError("The homogeneous temporal gradient must be finite.")
    temporal = gradient**2
    _inertia, temporal_scale = homogeneous_safe_clock_inertia(
        np.zeros_like(temporal), temporal, beta, epsilon0,
        ir_amplification=ir_amplification, smoothing=smoothing, temporal_budget=temporal_budget,
        uv_power=uv_power, uv_threshold=uv_threshold,
    )
    slope = regularized_clock_time_derivatives(
        0.0, beta, epsilon0, ir_amplification, smoothing, uv_power=uv_power, uv_threshold=uv_threshold,
    )[1]
    spatial_coefficient = 1.0 - temporal * slope * np.exp(-temporal / temporal_scale)
    time_coefficient = np.ones_like(temporal)
    result = {
        "time_coefficient": time_coefficient,
        "spatial_coefficient": spatial_coefficient,
        "speed_squared_over_metric": spatial_coefficient,
        "fixed_clock_hyperbolic": spatial_coefficient > 0.0,
        "spatial_lower_bound": float(1.0 - temporal_budget / np.e),
        "temporal_scale": float(temporal_scale),
    }
    if gradient.ndim == 0:
        return {
            key: bool(value) if key == "fixed_clock_hyperbolic" else float(value)
            for key, value in result.items()
        }
    return result


def homogeneous_safe_clock_kinetic_lagrangian(
    X_perp_GeV4, X_parallel_GeV4, gradient_scale_GeV2, beta, epsilon0, *,
    ir_amplification=1.0, smoothing, temporal_budget=0.5, uv_power=2, uv_threshold=None,
):
    """Evaluate the alternative action; full clock and metric dynamics remain separate."""
    if not np.isfinite(gradient_scale_GeV2) or gradient_scale_GeV2 <= 0.0:
        raise ValueError("The gradient scale must be finite and positive.")
    scale_squared = gradient_scale_GeV2**2
    inertia, _scale = homogeneous_safe_clock_inertia(
        X_perp_GeV4 / scale_squared, X_parallel_GeV4 / scale_squared,
        beta, epsilon0, ir_amplification=ir_amplification,
        smoothing=smoothing, temporal_budget=temporal_budget, uv_power=uv_power, uv_threshold=uv_threshold,
    )
    spatial_action = regularized_clock_kinetic_lagrangian(
        X_perp_GeV4, 0.0, gradient_scale_GeV2, beta, epsilon0,
        ir_amplification=ir_amplification, smoothing=smoothing, uv_power=uv_power, uv_threshold=uv_threshold,
    )
    return float(0.5 * inertia * X_parallel_GeV4 + spatial_action)


def preferred_clock_kinetic_lagrangian(
    X_perp_GeV4, X_parallel_GeV4, gradient_scale_GeV2, beta, epsilon0, *,
    ir_amplification=1.0, uv_power=2, uv_threshold=None,
):
    """Evaluate the candidate clock-frame kinetic action; no FLRW regularity is implied."""
    perpendicular, parallel = np.broadcast_arrays(
        np.asarray(X_perp_GeV4, dtype=float), np.asarray(X_parallel_GeV4, dtype=float),
    )
    if (
        np.any(~np.isfinite(perpendicular)) or np.any(perpendicular < 0.0)
        or np.any(~np.isfinite(parallel)) or np.any(parallel < 0.0)
        or np.ndim(gradient_scale_GeV2) != 0 or not np.isfinite(gradient_scale_GeV2)
        or gradient_scale_GeV2 <= 0.0
    ):
        raise ValueError("Clock-frame invariants must be finite and nonnegative, with positive gradient scale.")
    gradient = np.sqrt(perpendicular) / gradient_scale_GeV2
    coefficients = preferred_clock_characteristics(
        gradient, beta, epsilon0, ir_amplification=ir_amplification, uv_power=uv_power, uv_threshold=uv_threshold,
    )
    small_gradient = gradient < 1e-3
    difference = gradient * np.hypot(1.0, gradient) - np.arcsinh(gradient)
    series = gradient**3 * (2.0 / 3.0 - gradient**2 / 5.0 + 3.0 * gradient**4 / 28.0)
    difference = np.where(small_gradient, series, difference)
    if uv_threshold is None:
        ultraviolet_action = gradient**(uv_power + 2) / (uv_power + 2.0)
    else:
        threshold_fourth = uv_threshold**4
        dimensionless = gradient**2 / threshold_fourth
        series_argument = np.minimum(dimensionless, 0.1)
        series_uv = np.zeros_like(dimensionless)
        for exponent in range(4, 17):
            series_uv += (-1.0)**exponent * series_argument**exponent / exponent
        direct_uv = dimensionless - dimensionless**2 / 2.0 + dimensionless**3 / 3.0 - np.log1p(dimensionless)
        ultraviolet_action = 0.5 * threshold_fourth**3 * np.where(dimensionless < 0.1, series_uv, direct_uv)
    spatial_action = gradient_scale_GeV2**2 * (
        0.5 * gradient**2 + difference / (2.0 * epsilon0 * ir_amplification)
        + beta * ultraviolet_action / epsilon0
    )
    result = 0.5 * coefficients["time_inertia"] * parallel - spatial_action
    if np.any(~np.isfinite(result)):
        raise ValueError("The preferred-clock kinetic action is outside the numerical range.")
    return float(result) if result.ndim == 0 else result


def dbi_static_characteristics(source_over_scale):
    """Return gradient amplification and radial speed on the canonical DBI branch."""
    source = np.asarray(source_over_scale, dtype=float)
    if np.any(~np.isfinite(source)) or np.any(source < 0.0) or np.any(source >= 1.0):
        raise ValueError("The static DBI branch requires 0 <= source/Lambda^2 < 1.")
    radial_speed_squared = (1.0 - source) * (1.0 + source)
    gradient_factor = 1.0 / np.sqrt(radial_speed_squared)
    if source.ndim == 0:
        return float(gradient_factor), float(radial_speed_squared)
    return gradient_factor, radial_speed_squared


def subluminal_quartic_static_characteristics(source_over_scale):
    """Return the weak-field-connected hyperbolic branch of the opposite quartic sign."""
    source = np.asarray(source_over_scale, dtype=float)
    source_limit = 2.0 / (3.0 * np.sqrt(3.0))
    if np.any(~np.isfinite(source)) or np.any(source < 0.0) or np.any(source >= source_limit):
        raise ValueError("The hyperbolic quartic branch requires 0 <= source/scale < 2/(3 sqrt(3)).")
    gradient = 2.0 / np.sqrt(3.0) * np.sin(
        np.arcsin(1.5 * np.sqrt(3.0) * source) / 3.0
    )
    gradient_factor = np.divide(gradient, source, out=np.ones_like(source), where=source != 0.0)
    radial_speed_squared = (1.0 - 3.0 * gradient**2) / (1.0 - gradient**2)
    if source.ndim == 0:
        return float(gradient_factor), float(radial_speed_squared)
    return gradient_factor, radial_speed_squared


def _source_primitive(value):
    value = np.asarray(value, dtype=float)
    return np.where(
        np.abs(value) <= 1.0,
        value**3 / 6.0,
        value / 2.0 - np.sign(value) / 3.0,
    )


def _source_first_primitive(value):
    value = np.asarray(value, dtype=float)
    return 0.5 * np.minimum(value**2, 1.0)


def retarded_uniform_sphere(radius_over_radius, time_over_light_crossing):
    """Return field, time derivative and radial derivative for a switched-on source."""
    radius, time = np.broadcast_arrays(
        np.asarray(radius_over_radius, dtype=float),
        np.asarray(time_over_light_crossing, dtype=float),
    )
    if np.any(~np.isfinite(radius)) or np.any(radius < 0.0) or np.any(~np.isfinite(time)) or np.any(time < 0.0):
        raise ValueError("Radius and time must be finite and nonnegative.")
    field = np.zeros_like(radius)
    time_derivative = np.zeros_like(radius)
    radial_derivative = np.zeros_like(radius)
    center = radius == 0.0
    field[center] = 0.5 * np.minimum(time[center]**2, 1.0)
    time_derivative[center] = np.where(time[center] < 1.0, time[center], 0.0)
    nonzero = ~center
    x = radius[nonzero]
    tau = time[nonzero]
    wave = 0.5 * (
        _source_primitive(x + tau) + _source_primitive(x - tau)
        - 2.0 * _source_primitive(x)
    )
    wave_time = 0.5 * (
        _source_first_primitive(x + tau) - _source_first_primitive(x - tau)
    )
    wave_radius = 0.5 * (
        _source_first_primitive(x + tau) + _source_first_primitive(x - tau)
        - 2.0 * _source_first_primitive(x)
    )
    field[nonzero] = wave / x
    time_derivative[nonzero] = wave_time / x
    radial_derivative[nonzero] = (x * wave_radius - wave) / x**2
    if field.ndim == 0:
        return float(field), float(time_derivative), float(radial_derivative)
    return field, time_derivative, radial_derivative


def dimensionless_energy_balance(time_over_light_crossing):
    """Return scalar energy, source work, and outward surface flux inside the sphere."""
    time = float(time_over_light_crossing)
    if not np.isfinite(time) or time < 0.0:
        raise ValueError("Time must be finite and nonnegative.")

    def integrand(radius):
        _, velocity, gradient = retarded_uniform_sphere(radius, time)
        return np.array([
            0.5 * radius**2 * (velocity**2 + gradient**2),
            radius**2 * velocity,
        ])

    corner = abs(1.0 - time)
    points = [corner] if 0.0 < corner < 1.0 else None
    integrals, _error = quad_vec(integrand, 0.0, 1.0, epsabs=1e-12, epsrel=1e-9, points=points)
    _, surface_velocity, surface_gradient = retarded_uniform_sphere(1.0, time)
    return {
        "energy": float(integrals[0]),
        "source_power": float(integrals[1]),
        "outward_surface_power": float(-surface_velocity * surface_gradient),
    }


def uniform_body_diagnostic(name, mass_kg, radius_m, coupling_g, coupling_h):
    """Evaluate a weak-field uniform sphere in the linear massless scalar limit."""
    values = (mass_kg, radius_m, coupling_g, coupling_h)
    if any(not np.isfinite(value) for value in values) or mass_kg <= 0.0 or radius_m <= 0.0:
        raise ValueError("The body mass and radius must be positive and all parameters finite.")
    density_kg_m3 = 3.0 * mass_kg / (4.0 * np.pi * radius_m**3)
    compactness = 2.0 * G * mass_kg / (radius_m * c**2)
    if compactness >= 0.01:
        raise ValueError("The weak-field spherical calculation cannot describe a compact or collapsing body.")
    effective_coupling = coupling_g - coupling_h
    radius_gev_inv = radius_m * m_to_GeVinv
    field_scale = -effective_coupling * rho_kgm3_to_GeV4(density_kg_m3) * radius_gev_inv**2
    if max(abs(coupling_g * field_scale), abs(coupling_h * field_scale)) > 0.01:
        raise ValueError("The local scalar response exceeds the weak-coupling approximation.")
    static_strength = 2.0 * MPL_GEV**2 * effective_coupling**2
    central_pressure = 3.0 * G * mass_kg**2 / (8.0 * np.pi * radius_m**4)
    crossing_time = radius_m / c
    energy_flux_scale = (field_scale / radius_gev_inv) ** 2
    samples = []
    for time_ratio in SAMPLE_TIMES:
        center, _, _ = retarded_uniform_sphere(0.0, time_ratio)
        _, midpoint_time, midpoint_gradient = retarded_uniform_sphere(0.5, time_ratio)
        energy_flux_shape = -midpoint_time * midpoint_gradient
        samples.append({
            "time_over_radius_light_crossing": time_ratio,
            "time_seconds": float(time_ratio * crossing_time),
            "central_scalar_excess_GeV": float(field_scale * center),
            "radial_scalar_energy_flux_shape_at_half_radius": float(energy_flux_shape),
            "radial_scalar_energy_flux_GeV4_at_half_radius": float(energy_flux_scale * energy_flux_shape),
        })
    return {
        "body": name,
        "mass_kg": float(mass_kg),
        "radius_m": float(radius_m),
        "uniform_density_kg_m3": float(density_kg_m3),
        "matter_compactness_2GM_over_Rc2": float(compactness),
        "light_crossing_seconds": float(crossing_time),
        "central_scalar_excess_static_GeV": float(0.5 * field_scale),
        "static_scalar_force_over_newtonian": float(static_strength),
        "central_pressure_newtonian_Pa": float(central_pressure),
        "central_pressure_scalar_correction_Pa": float(static_strength * central_pressure),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass-kg", type=float)
    parser.add_argument("--radius-m", type=float)
    parser.add_argument("--output", type=Path, default=Path("spherical_scalar_response_summary.json"))
    args = parser.parse_args()
    if (args.mass_kg is None) != (args.radius_m is None):
        parser.error("Provide both --mass-kg and --radius-m, or neither.")
    if args.output.exists():
        parser.error("Output already exists; choose a different --output.")
    bodies = (
        [("cuerpo", args.mass_kg, args.radius_m)] if args.mass_kg is not None
        else [("Tierra", EARTH_MASS_KG, EARTH_RADIUS_M), ("Sol", M_sun, R_sun)]
    )
    results = [
        uniform_body_diagnostic(name, mass, radius, DEFAULT_G_GEV_INV, DEFAULT_H_GEV_INV)
        for name, mass, radius in bodies
    ]
    summary = {
        "mode": "linear massless scalar response to an externally fixed uniform sphere",
        "g_GeV_inv": DEFAULT_G_GEV_INV,
        "h_GeV_inv": DEFAULT_H_GEV_INV,
        "bodies": results,
        "limitations": [
            "The body is an externally fixed, uniform sphere whose source is switched on instantaneously; the time scale is a toy response, not an actual formation history.",
            "The scalar is linear and effectively massless in flat space; scalar backreaction, the clock, screening and cosmological background gradients are omitted.",
            "The force ratio assumes the same weak nonrelativistic coupling for source and probe; the central pressure is a Newtonian uniform-fluid estimate.",
            "The radial flux is scalar-field energy flux, not a separately defined conserved flux of N particles or material.",
            "A static scalar gradient exerts a force but has zero scalar energy flux; it does not implement a persistent inward flow.",
            "Compact or collapsing configurations require a relativistic dynamical matter model and are explicitly excluded here.",
        ],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for result in results:
        print(
            "{body}: densidad uniforme={uniform_density_kg_m3:.4g} kg/m3, "
            "compactacion={matter_compactness_2GM_over_Rc2:.4g}".format(**result)
        )
        print(
            "  exceso central de N={central_scalar_excess_static_GeV:.4g} GeV; "
            "fuerza escalar/Newton={static_scalar_force_over_newtonian:.4g}".format(**result)
        )
        print(
            "  presion central uniforme={central_pressure_newtonian_Pa:.4g} Pa; "
            "correccion escalar={central_pressure_scalar_correction_Pa:.4g} Pa".format(**result)
        )
        print(f"  tiempo R/c idealizado={result['light_crossing_seconds']:.4g} s")
        transient_flux = result["samples"][2]["radial_scalar_energy_flux_GeV4_at_half_radius"]
        print(f"  flujo radial transitorio de energia en R/2={transient_flux:+.4g} GeV4 (positivo: hacia afuera)")
    print("El flujo calculado es energia del campo; no es una corriente material de N.")
    print("El perfil final es estatico: tiene gradiente y fuerza, pero flujo de energia cero.")
    print(f"Resumen: {args.output}")


if __name__ == "__main__":
    main()
