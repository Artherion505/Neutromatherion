"""Line-of-sight projection of photon sources interpolated in wavenumber."""

from collections.abc import Mapping

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import lpmv, roots_legendre, spherical_jn

from flrw_perturbations import (
    finite_h_thomson_opacity_per_conformal_time,
    photon_speed_ratio,
)


def _interpolate_complex_pchip(log_wavenumbers, values, target_log_wavenumbers):
    values = np.asarray(values, dtype=complex)
    real = PchipInterpolator(log_wavenumbers, values.real, axis=0)(
        target_log_wavenumbers
    )
    imaginary = PchipInterpolator(log_wavenumbers, values.imag, axis=0)(
        target_log_wavenumbers
    )
    return real + 1j * imaginary


def _temperature_kernel(ell, source_ell, phase):
    phase = np.atleast_1d(np.asarray(phase, dtype=float))
    ell_polynomial = np.zeros(ell + 1)
    ell_polynomial[-1] = 1.0
    source_polynomial = np.zeros(source_ell + 1)
    source_polynomial[-1] = 1.0
    product_coefficients = np.polynomial.legendre.legmul(
        ell_polynomial, source_polynomial
    )
    orders = np.arange(product_coefficients.size)
    return np.sum(
        product_coefficients[:, None]
        * (-1j) ** orders[:, None]
        * spherical_jn(orders[:, None], phase[None, :]),
        axis=0,
    )


def _streaming_multipole_moments(multipoles):
    result = np.empty_like(multipoles, dtype=complex)
    maximum_ell = multipoles.shape[1] - 1
    for ell in range(maximum_ell + 1):
        lower = ell * multipoles[:, ell - 1] if ell > 0 else 0.0
        upper = (
            (ell + 1) * multipoles[:, ell + 1]
            if ell < maximum_ell
            else 0.0
        )
        result[:, ell] = (lower + upper) / (2 * ell + 1)
    return result


def line_of_sight_scalar_temperature_polarization_transfers_from_mode_grid(
    mode_grid,
    photon_phase_space,
    shared_background,
    parameters,
    ell_max,
    target_wavenumbers_GeV,
    *,
    opacity_per_conformal_time=None,
    angular_quadrature_order=None,
    time_chunk_size=256,
    derivative_method="cubic",
):
    """Interpolate complete T/E source histories in ln(k), then project them.

    The requested projection wavenumbers must lie within the solved mode-grid
    range. No interpolation or extrapolation of already-projected transfers is
    performed.
    """
    if not all(
        isinstance(value, Mapping)
        for value in (mode_grid, photon_phase_space, shared_background)
    ):
        raise ValueError("LOS projection requires mode, photon and background mappings.")
    if isinstance(ell_max, (bool, np.bool_)) or not isinstance(
        ell_max, (int, np.integer)
    ) or ell_max < 0:
        raise ValueError("ell_max must be a nonnegative integer.")
    if isinstance(time_chunk_size, (bool, np.bool_)) or not isinstance(
        time_chunk_size, (int, np.integer)
    ) or time_chunk_size < 2:
        raise ValueError("time_chunk_size must be an integer of at least two.")
    if derivative_method not in ("cubic", "finite_difference"):
        raise ValueError("derivative_method must be 'cubic' or 'finite_difference'.")
    if any(
        key not in photon_phase_space
        for key in (
            "comoving_momenta_GeV",
            "comoving_quadrature_weights_GeV",
            "background_distribution",
        )
    ):
        raise ValueError("Photon phase space is incomplete for LOS projection.")
    if any(
        key not in shared_background
        for key in ("state_interpolator", "quantity_interpolators")
    ):
        raise ValueError("Shared background is incomplete for LOS projection.")

    momenta = np.asarray(photon_phase_space["comoving_momenta_GeV"], dtype=float)
    weights = np.asarray(
        photon_phase_space["comoving_quadrature_weights_GeV"], dtype=float
    )
    distribution = np.asarray(
        photon_phase_space["background_distribution"], dtype=float
    )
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
    ):
        raise ValueError("Photon quadrature is invalid for LOS projection.")
    energy_weights = weights * momenta**3
    normalization = 4.0 * np.sum(energy_weights * distribution)
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError("Photon energy normalization must be positive and finite.")

    wavenumbers = np.asarray(mode_grid.get("wavenumbers_GeV"), dtype=float)
    modes = tuple(mode_grid.get("modes", ()))
    if (
        wavenumbers.ndim != 1
        or wavenumbers.size < 2
        or len(modes) != wavenumbers.size
        or np.any(~np.isfinite(wavenumbers))
        or np.any(wavenumbers <= 0.0)
        or np.any(np.diff(wavenumbers) <= 0.0)
    ):
        raise ValueError(
            "Source interpolation requires at least two strictly increasing solved k modes."
        )
    target_wavenumbers = np.asarray(target_wavenumbers_GeV, dtype=float)
    if (
        target_wavenumbers.ndim != 1
        or target_wavenumbers.size == 0
        or np.any(~np.isfinite(target_wavenumbers))
        or np.any(target_wavenumbers <= 0.0)
        or np.any(np.diff(target_wavenumbers) <= 0.0)
    ):
        raise ValueError(
            "Projection wavenumbers must be positive and strictly increasing."
        )
    log_wavenumbers = np.log(wavenumbers)
    target_log_wavenumbers = np.log(target_wavenumbers)
    tolerance = 32.0 * np.finfo(float).eps
    if (
        target_log_wavenumbers[0] < log_wavenumbers[0] - tolerance
        or target_log_wavenumbers[-1] > log_wavenumbers[-1] + tolerance
    ):
        raise ValueError("Source interpolation cannot extrapolate beyond the solved k range.")
    target_log_wavenumbers = np.clip(
        target_log_wavenumbers, log_wavenumbers[0], log_wavenumbers[-1]
    )

    hierarchy_ell_max = None
    for mode in modes:
        if not isinstance(mode, Mapping) or "state_layout" not in mode:
            raise ValueError("Every LOS mode needs a state layout.")
        layout = mode["state_layout"]
        if (
            "photon_intensity_multipoles" not in layout
            or "photon_polarization_multipoles" not in layout
        ):
            raise ValueError(
                "Every LOS mode needs photon intensity and polarization blocks."
            )
        shape = layout["photon_intensity_multipoles"][2]
        if len(shape) != 2 or shape[0] != momenta.size or shape[1] < 3:
            raise ValueError(
                "Mode hierarchy must include at least monopole, dipole and quadrupole sources."
            )
        if hierarchy_ell_max is None:
            hierarchy_ell_max = shape[1] - 1
        elif hierarchy_ell_max != shape[1] - 1:
            raise ValueError("All LOS modes must use the same photon hierarchy size.")
    hierarchy_size = hierarchy_ell_max + 1

    mode_splines = []
    common_log_scale_parts = []
    for mode_index, mode in enumerate(modes):
        solution = mode.get("solution")
        if solution is None or not hasattr(solution, "t") or not hasattr(solution, "y"):
            raise ValueError(f"LOS mode {mode_index} is missing its solution.")
        log_scale = np.asarray(solution.t, dtype=float)
        scale_history = np.asarray(mode.get("scale_factor"), dtype=float)
        if log_scale.ndim != 1 or scale_history.shape != log_scale.shape:
            raise ValueError(f"LOS mode {mode_index} has an invalid scale history.")
        keep = np.concatenate(([True], np.diff(log_scale) > 1e-14))
        log_scale = log_scale[keep]
        scale_history = scale_history[keep]
        states = np.asarray(solution.y[:, keep], dtype=complex)
        if (
            log_scale.size < 4
            or np.any(~np.isfinite(log_scale))
            or np.any(~np.isfinite(states))
            or np.any(~np.isfinite(scale_history))
            or np.any(scale_history <= 0.0)
        ):
            raise ValueError(f"LOS mode {mode_index} has insufficient finite samples.")
        if not np.isclose(scale_history[-1], 1.0, rtol=0.0, atol=1e-8):
            raise ValueError("LOS transfer projection requires modes ending at a=1.")

        layout = mode["state_layout"]
        intensity_start, intensity_stop, intensity_shape = layout[
            "photon_intensity_multipoles"
        ]
        polarization_start, polarization_stop, polarization_shape = layout[
            "photon_polarization_multipoles"
        ]
        intensity = states[intensity_start:intensity_stop].T.reshape(
            (log_scale.size,) + intensity_shape
        )
        polarization = states[polarization_start:polarization_stop].T.reshape(
            (log_scale.size,) + polarization_shape
        )
        temperature_multipoles = np.einsum(
            "q,tql->tl", energy_weights, intensity
        ) / normalization
        polarization_multipoles = np.einsum(
            "q,tql->tl", energy_weights, polarization
        ) / normalization
        temperature_spline = CubicSpline(
            log_scale, temperature_multipoles, axis=0
        )
        polarization_spline = CubicSpline(
            log_scale, polarization_multipoles, axis=0
        )
        if derivative_method == "cubic":
            temperature_derivative_spline = temperature_spline.derivative()
            polarization_derivative_spline = polarization_spline.derivative()
        else:
            temperature_derivative_spline = CubicSpline(
                log_scale,
                np.gradient(
                    temperature_multipoles, log_scale, axis=0, edge_order=2
                ),
                axis=0,
            )
            polarization_derivative_spline = CubicSpline(
                log_scale,
                np.gradient(
                    polarization_multipoles, log_scale, axis=0, edge_order=2
                ),
                axis=0,
            )
        mode_splines.append(
            (
                temperature_spline,
                temperature_derivative_spline,
                polarization_spline,
                polarization_derivative_spline,
            )
        )
        common_log_scale_parts.append(log_scale)

    common_start = max(values[0] for values in common_log_scale_parts)
    common_end = min(values[-1] for values in common_log_scale_parts)
    if common_end <= common_start:
        raise ValueError("LOS modes do not share a common time interval.")
    log_scale = np.unique(np.concatenate(common_log_scale_parts))
    log_scale = log_scale[
        (log_scale >= common_start) & (log_scale <= common_end)
    ]
    log_scale = np.unique(np.concatenate(([common_start], log_scale, [common_end])))
    if log_scale.size < 4:
        raise ValueError("Common LOS time grid has insufficient samples.")

    target_initial_temperature = _interpolate_complex_pchip(
        log_wavenumbers,
        np.asarray([splines[0](log_scale[0]) for splines in mode_splines]),
        target_log_wavenumbers,
    )
    target_initial_polarization = _interpolate_complex_pchip(
        log_wavenumbers,
        np.asarray([splines[2](log_scale[0]) for splines in mode_splines]),
        target_log_wavenumbers,
    )

    background_state = np.asarray(
        shared_background["state_interpolator"](log_scale), dtype=float
    )
    field = background_state[0]
    hubble = np.asarray(
        shared_background["quantity_interpolators"]["H_GeV"](log_scale),
        dtype=float,
    )
    initial_scale_factor = (
        np.asarray(modes[0]["scale_factor"], dtype=float)[0]
        / np.exp(np.asarray(modes[0]["solution"].t, dtype=float)[0])
    )
    scale_factor = initial_scale_factor * np.exp(log_scale)
    conformal_hubble = scale_factor * hubble
    if np.any(~np.isfinite(conformal_hubble)) or np.any(conformal_hubble <= 0.0):
        raise ValueError("LOS projection requires positive conformal Hubble history.")
    photon_speed = np.asarray(photon_speed_ratio(field, parameters), dtype=float)
    distance = cumulative_trapezoid(
        photon_speed / conformal_hubble, log_scale, initial=0.0
    )
    if np.any(~np.isfinite(distance)) or distance[-1] <= 0.0:
        raise ValueError("LOS projection produced an invalid conformal distance.")

    source_weights = 2.0 * np.arange(hierarchy_size + 1) + 1.0
    multipole_weights = 2.0 * np.arange(hierarchy_size) + 1.0
    maximum_phase = float(target_wavenumbers[-1] * distance[-1])
    default_order = max(
        64,
        2 * ell_max + hierarchy_size + int(np.ceil(maximum_phase)) + 16,
    )
    quadrature_order = (
        default_order
        if angular_quadrature_order is None
        else int(angular_quadrature_order)
    )
    if quadrature_order < ell_max + hierarchy_size + 2:
        raise ValueError("Angular quadrature order is too small for the LOS hierarchy.")
    cosines, angular_weights = roots_legendre(quadrature_order)
    legendre_values = np.polynomial.legendre.legvander(
        cosines, hierarchy_ell_max + 1
    )
    stokes_factor = 1.0 - cosines**2
    source_time_chunk_size = max(
        8,
        min(int(time_chunk_size), 4096 // (hierarchy_size + 1)),
    )
    target_wavenumber_chunk_size = max(1, 4096 // hierarchy_size)

    initial_temperature_transfers = np.zeros(
        (target_wavenumbers.size, ell_max + 1), dtype=complex
    )
    initial_e_transfers = np.zeros_like(initial_temperature_transfers)
    integrated_temperature_transfers = np.zeros_like(initial_temperature_transfers)
    integrated_e_transfers = np.zeros_like(initial_temperature_transfers)

    def temperature_projection(ell, multipoles, phase):
        kernels = np.asarray([
            _temperature_kernel(ell, source_ell, phase)[0]
            for source_ell in range(hierarchy_size)
        ])
        return np.sum(multipole_weights * multipoles * kernels)

    for target_start in range(
        0, target_wavenumbers.size, target_wavenumber_chunk_size
    ):
        target_stop = min(
            target_start + target_wavenumber_chunk_size, target_wavenumbers.size
        )
        target_k = target_wavenumbers[target_start:target_stop]
        target_log_k = target_log_wavenumbers[target_start:target_stop]
        local_temperature = np.zeros((target_k.size, ell_max + 1), dtype=complex)
        local_polarization = np.zeros_like(local_temperature)

        for local_index, target_wavenumber in enumerate(target_k):
            initial_phase = target_wavenumber * distance[-1]
            for ell in range(ell_max + 1):
                initial_temperature_transfers[target_start + local_index, ell] = (
                    temperature_projection(
                        ell,
                        target_initial_temperature[target_start + local_index],
                        initial_phase,
                    )
                )
            if ell_max >= 2:
                q_initial = stokes_factor * np.sum(
                    multipole_weights[None, :]
                    * target_initial_polarization[
                        target_start + local_index
                    ][None, :]
                    * legendre_values[:, :hierarchy_size],
                    axis=1,
                )
                initial_wave = np.exp(-1j * initial_phase * cosines)
                for ell in range(2, ell_max + 1):
                    spin_normalization = 1.0 / np.sqrt(
                        (ell - 1.0) * ell * (ell + 1.0) * (ell + 2.0)
                    )
                    initial_e_transfers[target_start + local_index, ell] = (
                        -0.5
                        * spin_normalization
                        * np.sum(
                            angular_weights
                            * q_initial
                            * initial_wave
                            * lpmv(2, ell, cosines)
                        )
                    )

        for time_start in range(
            0, log_scale.size - 1, source_time_chunk_size
        ):
            time_stop = min(
                time_start + source_time_chunk_size, log_scale.size - 1
            )
            time_slice = slice(time_start, time_stop + 1)
            time_values = log_scale[time_slice]
            local_hubble = conformal_hubble[time_slice]
            local_distance = distance[time_slice]
            local_speed = photon_speed[time_slice]
            source_temperature = np.empty(
                (wavenumbers.size, time_values.size, hierarchy_size + 1),
                dtype=complex,
            )
            source_polarization = np.empty_like(source_temperature)
            for mode_index, (wavenumber, splines) in enumerate(
                zip(wavenumbers, mode_splines)
            ):
                temperature_values = splines[0](time_values)
                temperature_derivative = splines[1](time_values)
                polarization_values = splines[2](time_values)
                polarization_derivative = splines[3](time_values)
                temperature_streaming = _streaming_multipole_moments(
                    temperature_values
                )
                polarization_streaming = _streaming_multipole_moments(
                    polarization_values
                )
                boundary_factor = hierarchy_size / (2 * hierarchy_size + 1)
                temperature_streaming = np.column_stack((
                    temperature_streaming,
                    boundary_factor * temperature_values[:, -1],
                ))
                polarization_streaming = np.column_stack((
                    polarization_streaming,
                    boundary_factor * polarization_values[:, -1],
                ))
                source_temperature[mode_index] = (
                    local_hubble[:, None]
                    * np.column_stack((
                        temperature_derivative,
                        np.zeros(time_values.size),
                    ))
                    + 1j * wavenumber * local_speed[:, None] * temperature_streaming
                )
                source_polarization[mode_index] = (
                    local_hubble[:, None]
                    * np.column_stack((
                        polarization_derivative,
                        np.zeros(time_values.size),
                    ))
                    + 1j
                    * wavenumber
                    * local_speed[:, None]
                    * polarization_streaming
                )

            target_temperature_sources = _interpolate_complex_pchip(
                log_wavenumbers, source_temperature, target_log_k
            )
            target_polarization_sources = _interpolate_complex_pchip(
                log_wavenumbers, source_polarization, target_log_k
            )
            for local_index, target_wavenumber in enumerate(target_k):
                phase = target_wavenumber * (distance[-1] - local_distance)
                for ell in range(ell_max + 1):
                    source_integrand = np.zeros(time_values.size, dtype=complex)
                    for source_ell in range(hierarchy_size + 1):
                        source_integrand += (
                            source_weights[source_ell]
                            * target_temperature_sources[
                                local_index, :, source_ell
                            ]
                            * _temperature_kernel(ell, source_ell, phase)
                        )
                    local_temperature[local_index, ell] += trapezoid(
                        source_integrand / local_hubble, x=time_values
                    )

                q_source = stokes_factor[None, :] * np.einsum(
                    "tm,um,m->tu",
                    target_polarization_sources[local_index],
                    legendre_values,
                    source_weights,
                )
                waves = np.exp(-1j * phase[:, None] * cosines[None, :])
                for ell in range(2, ell_max + 1):
                    spin_normalization = 1.0 / np.sqrt(
                        (ell - 1.0) * ell * (ell + 1.0) * (ell + 2.0)
                    )
                    e_integrand = (
                        -0.5
                        * spin_normalization
                        * np.sum(
                            q_source
                            * waves
                            * (
                                angular_weights * lpmv(2, ell, cosines)
                            )[None, :],
                            axis=1,
                        )
                        / local_hubble
                    )
                    local_polarization[local_index, ell] += trapezoid(
                        e_integrand, x=time_values
                    )

        integrated_temperature_transfers[target_start:target_stop] = (
            local_temperature
        )
        integrated_e_transfers[target_start:target_stop] = local_polarization

    if opacity_per_conformal_time is None:
        visibility_history = None
    else:
        standard_opacity = np.asarray([
            opacity_per_conformal_time(
                float(x),
                {
                    "scale_factor": float(a),
                    "H_GeV": float(h),
                    "N_GeV": float(n),
                },
            )
            for x, a, h, n in zip(log_scale, scale_factor, hubble, field)
        ])
        effective_opacity = finite_h_thomson_opacity_per_conformal_time(
            standard_opacity, field, parameters
        )
        optical_depth_from_start = cumulative_trapezoid(
            effective_opacity / conformal_hubble, log_scale, initial=0.0
        )
        optical_depth = optical_depth_from_start[-1] - optical_depth_from_start
        visibility_history = {
            "log_scale_factor": log_scale,
            "optical_depth": optical_depth,
            "visibility_per_conformal_time": (
                effective_opacity * np.exp(-optical_depth)
            ),
        }

    temperature_transfers = (
        initial_temperature_transfers + integrated_temperature_transfers
    )
    e_transfers = initial_e_transfers + integrated_e_transfers
    return {
        "wavenumbers_GeV": target_wavenumbers,
        "ell": np.arange(ell_max + 1),
        "temperature_transfer": temperature_transfers,
        "e_polarization_transfer": e_transfers,
        "initial_temperature_transfer": initial_temperature_transfers,
        "integrated_temperature_transfer": integrated_temperature_transfers,
        "initial_e_polarization_transfer": initial_e_transfers,
        "integrated_e_polarization_transfer": integrated_e_transfers,
        "conformal_distance_GeVinv": np.full(
            target_wavenumbers.size, float(distance[-1])
        ),
        "visibility_histories": tuple(
            visibility_history for _ in range(target_wavenumbers.size)
        ),
        "projection_method": (
            "PCHIP-source-interpolation-in-ln-k-before-line-of-sight-Bessel-projection"
        ),
        "source_interpolation_wavenumbers_GeV": wavenumbers,
    }
