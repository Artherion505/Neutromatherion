"""Focused tests for the FLRW, SPARC, and solar diagnostics."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import numpy as np

import flrw_coupled as physical
import flrw_dimensionless as dimensionless
import neutromatherion
import sparc_coupled_fit as sparc
import spherical_scalar_response as spherical


class MultiscalePipelineTests(unittest.TestCase):
    def setUp(self):
        self.boundary = {
            "N_inf": 0.004, "h": 0.08, "g": 0.05,
            "alpha_theta": 1e-7, "ratio_inf": 0.0,
        }

    def test_dimensional_potential_and_derivatives(self):
        parameters = physical.FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=1.0, h_GeV_inv=0.0,
            chameleon_scale_GeV=2.0, chameleon_power=2.0,
        )
        self.assertAlmostEqual(physical.potential(4.0, parameters), 4.0)
        self.assertAlmostEqual(physical.potential_derivative(4.0, parameters), -2.0)
        self.assertAlmostEqual(physical.potential_second_derivative(4.0, parameters), 1.5)

    def test_empirical_flux_slope(self):
        sources = np.array([0.01, 1.0, 10.0, 100.0])
        result = spherical.solve_clock_coupled_flux(sources, bc=self.boundary)
        np.testing.assert_array_equal(result["static_slope_positive"], [True, True, False, False])
        step = 1e-5 * sources
        above = spherical.solve_clock_coupled_flux(sources + step, bc=self.boundary)["u"]
        below = spherical.solve_clock_coupled_flux(sources - step, bc=self.boundary)["u"]
        np.testing.assert_allclose(result["du_dy"], (above - below) / (2.0 * step), rtol=1e-7)
        self.assertIsNone(result["ghost_free"])
        self.assertIsNone(result["subluminal"])

    def test_solar_proxy_does_not_claim_cassini(self):
        result = spherical.evaluate_solar_system_limit(bc=self.boundary)
        self.assertEqual(result["delta_g_over_g"], 0.0)
        self.assertTrue(np.isfinite(result["log10_abs_delta_g_over_g"]))
        self.assertLess(result["log10_abs_delta_g_over_g"], -1000.0)
        self.assertIsNone(result["passes_cassini"])

    def test_sparc_fit_reports_approximations(self):
        galaxy = {
            "name": "synthetic", "rad": np.array([1.0, 1.0, 10.0]),
            "vobs": np.array([10.0, 100.0, 20.0]), "errv": np.full(3, 5.0),
            "vgas": np.array([-100.0, 0.0, 0.0]),
            "vdisk": np.array([20.0, 300.0, 50.0]), "vbul": np.zeros(3),
        }
        prior = {"D": 10.0, "e_D": 1.0, "Inc": 60.0, "e_Inc": 5.0}

        def fake_minimize(loss, x0, **kwargs):
            point = np.asarray(x0)
            return SimpleNamespace(x=point, fun=loss(point), success=True, message="mock")

        with patch.object(sparc, "minimize", side_effect=fake_minimize):
            result = sparc.fit_single_galaxy(galaxy, self.boundary, prior)
        self.assertEqual(result["clipped_negative_baryonic_points"], 1)
        self.assertEqual(result["static_decreasing_points"], 1)
        self.assertIsNone(result["ghost_free"])
        self.assertAlmostEqual(result["chi2"], result["chi2_velocity"] + result["chi2_priors"])
        self.assertAlmostEqual(result["bic"], result["chi2"] + result["k_free"] * np.log(result["n_pts"] + 2))

    def test_sparc_requires_existing_priors(self):
        with self.assertRaisesRegex(ValueError, "priors"):
            sparc.require_sparc_prior({}, "NGC3198")

    def test_sparc_sector_prepares_the_dataset(self):
        with (
            patch.object(sparc, "ensure_sparc_dataset") as prepare,
            patch.object(sparc, "load_sparc_master_priors", return_value=({}, None)),
            patch.object(sparc, "find_sparc_rotmod_files", return_value=[]),
        ):
            with self.assertRaises(FileNotFoundError):
                neutromatherion.run_sparc_sector(self.boundary)
        prepare.assert_called_once_with()

    def test_rsd_uses_supplied_background(self):
        params = {"Omega_m0": 0.315, "Omega_r0": 9.2e-5, "Omega_N0_target": 1e-7, "sigma8_0": 0.811}
        trajectory = object()

        def fake_growth(solution, parameters, z_eval):
            self.assertIs(solution, trajectory)
            self.assertIs(parameters, params)
            return {"fsigma8": np.full_like(z_eval, 0.4)}

        with patch.object(dimensionless, "compute_linear_growth_fsigma8", side_effect=fake_growth):
            result = neutromatherion.run_cosmology_sector(self.boundary, {"sol": trajectory, "params_opt": params})
        self.assertEqual(result["Omega_m0"], 0.315)
        self.assertGreater(result["Omega_lambda_assumed"], 0.0)

    def test_main_compares_ngc3198_with_its_own_fit(self):
        galaxy, prior, fit = {"name": "NGC3198"}, {"D": 13.8}, {"chi2": 10.0}
        boundary = {"G_eff_ratio_0": 1.0}
        cosmology = {
            "chi2_coupled": 1.0, "chi2_lcdm": 1.0, "dchi2": 0.0,
            "growth_method": "aproximado", "Omega_m0": 0.315,
            "Omega_lambda_assumed": 0.685, "rsd_covariance": "diagonal",
        }
        catalog = {
            "fits": [{"name": "CamB"}, fit],
            "profiles": {"NGC3198": {"gal": galaxy, "prior": prior, "fit": fit}},
            "chi2_dof": 1.0, "median_chi2_red": 1.0, "all_stable": None,
            "static_decreasing_points": 2, "clipped_negative_baryonic_points": 0,
            "optimizer_failures": 0,
        }
        solar = {"log10_abs_delta_g_over_g": -3000.0}
        with (
            patch.object(spherical, "get_cosmological_boundary", return_value=(boundary, {})),
            patch.object(neutromatherion, "run_cosmology_sector", return_value=cosmology),
            patch.object(neutromatherion, "run_sparc_sector", return_value=catalog),
            patch.object(neutromatherion, "build_publication_figure", return_value=solar),
            patch.object(neutromatherion, "compare_with_lcdm_nfw") as compare,
            patch("builtins.open", mock_open()), redirect_stdout(StringIO()),
        ):
            neutromatherion.main()
        compare.assert_called_once_with(galaxy, prior, fit)


if __name__ == "__main__":
    unittest.main()