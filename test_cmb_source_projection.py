import unittest
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import PchipInterpolator

from flrw_coupled import FLRWParameters
from flrw_perturbations import scalar_temperature_polarization_transfers_from_mode_grid
from cmb_source_projection import (
    line_of_sight_scalar_temperature_polarization_transfers_from_mode_grid,
)


class CMBSourceProjectionTests(unittest.TestCase):
    def test_interpolates_sources_before_bessel_projection_without_extrapolation(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0,
            lambda_N=0.0,
            g_GeV_inv=0.0,
            h_GeV_inv=0.0,
        )
        log_scales = np.linspace(-1.0, 0.0, 401)
        hierarchy_size = 4
        intensity = np.zeros((log_scales.size, hierarchy_size), dtype=complex)
        intensity[:, 0] = 4.0 * (1.0 + 0.5 * (log_scales - log_scales[0]))
        state = np.zeros((2 * hierarchy_size, log_scales.size), dtype=complex)
        state[:hierarchy_size] = intensity.T
        state[hierarchy_size:] = intensity.T
        layout = {
            "photon_intensity_multipoles": (
                0,
                hierarchy_size,
                (1, hierarchy_size),
            ),
            "photon_polarization_multipoles": (
                hierarchy_size,
                2 * hierarchy_size,
                (1, hierarchy_size),
            ),
        }

        def mode(wavenumber):
            return {
                "solution": SimpleNamespace(t=log_scales, y=state),
                "state_layout": layout,
                "scale_factor": np.exp(log_scales),
                "wavenumber_GeV": wavenumber,
            }

        mode_grid = {
            "wavenumbers_GeV": np.array([0.5, 1.5]),
            "modes": (mode(0.5), mode(1.5)),
        }
        photon_phase_space = {
            "comoving_momenta_GeV": np.array([1.0]),
            "comoving_quadrature_weights_GeV": np.array([1.0]),
            "background_distribution": np.array([1.0]),
        }
        shared_background = {
            "state_interpolator": lambda x: np.zeros((4, np.size(x))),
            "quantity_interpolators": {
                "H_GeV": lambda x: np.exp(-np.asarray(x)),
            },
        }
        transfers = line_of_sight_scalar_temperature_polarization_transfers_from_mode_grid(
            mode_grid,
            photon_phase_space,
            shared_background,
            parameters,
            2,
            np.array([0.5, 1.0]),
        )
        direct_native = scalar_temperature_polarization_transfers_from_mode_grid(
            {"wavenumbers_GeV": np.array([0.5]), "modes": (mode(0.5),)},
            photon_phase_space,
            2,
        )
        np.testing.assert_allclose(
            transfers["temperature_transfer"][0],
            direct_native["temperature_transfer"][0],
            rtol=2e-5,
            atol=2e-7,
        )
        np.testing.assert_allclose(
            transfers["e_polarization_transfer"][0],
            direct_native["e_polarization_transfer"][0],
            rtol=2e-5,
            atol=2e-7,
        )

        projected_modes = scalar_temperature_polarization_transfers_from_mode_grid(
            mode_grid, photon_phase_space, 2
        )
        post_projection_midpoint = (
            PchipInterpolator(
                np.log(mode_grid["wavenumbers_GeV"]),
                projected_modes["temperature_transfer"].real,
                axis=0,
            )(np.log([1.0]))
            + 1j
            * PchipInterpolator(
                np.log(mode_grid["wavenumbers_GeV"]),
                projected_modes["temperature_transfer"].imag,
                axis=0,
            )(np.log([1.0]))
        )
        self.assertGreater(
            np.max(
                np.abs(
                    transfers["temperature_transfer"][1]
                    - post_projection_midpoint[0]
                )
            ),
            1e-3,
        )
        with self.assertRaisesRegex(ValueError, "cannot extrapolate"):
            line_of_sight_scalar_temperature_polarization_transfers_from_mode_grid(
                mode_grid,
                photon_phase_space,
                shared_background,
                parameters,
                2,
                np.array([0.4]),
            )


if __name__ == "__main__":
    unittest.main()
