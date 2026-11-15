import importlib.util
import unittest

import numpy as np
from scipy.optimize import brentq

from flrw_perturbations import (
    finite_h_thomson_opacity_per_conformal_time,
    solve_coupled_scalar_mode,
    standard_radiation_adiabatic_initial_conditions,
    standard_thomson_opacity_per_conformal_time,
)
from flrw_coupled import FLRWInitialConditions, FLRWParameters, relic_neutrino_components
from neutromatherion_cmb import (
    baryon_temperature_rhs_log_a,
    build_camb_parameters,
    effective_qed_hydrogen_peebles_rates,
    effective_qed_baryon_temperature_rhs_log_a,
    finite_h_opacity_history_with_fixed_xe,
    hydrogen_peebles_rhs_log_a,
    hydrogen_saha_fraction,
    max_background_relative_error,
    peebles_opacity_callback,
    solve_hydrogen_peebles_history,
    standard_hydrogen_peebles_rates,
    standard_recombination_history_from_camb,
)


class StandardRecombinationHistoryTests(unittest.TestCase):
    def test_baryon_temperature_cooling_and_compton_units(self):
        photon_temperature = 3000.0 * 8.617333262e-14
        matter_temperature = 0.9 * photon_temperature
        hubble = 3e-38
        self.assertEqual(baryon_temperature_rhs_log_a(
            matter_temperature, photon_temperature, hubble, 0.0
        ), -2.0 * matter_temperature)
        actual = baryon_temperature_rhs_log_a(
            matter_temperature, photon_temperature, hubble, 0.1, 0.08
        )
        natural_rate = (actual + 2.0 * matter_temperature) * hubble / (
            photon_temperature - matter_temperature
        )
        si_rate = 8.0 * 6.6524587321e-29 * 7.5657e-16 * 3000.0**4 / (
            3.0 * 9.1093837015e-31 * 299792458.0
        ) * 0.1 / (1.0 + 0.08 + 0.1)
        self.assertAlmostEqual(natural_rate / (si_rate * 6.582119569e-25), 1.0, delta=1e-5)
        self.assertGreater(actual, 0.0)
        self.assertLess(baryon_temperature_rhs_log_a(
            1.1 * photon_temperature, photon_temperature, hubble, 0.1, 0.08
        ), 0.0)
        with self.assertRaises(ValueError):
            baryon_temperature_rhs_log_a(matter_temperature, photon_temperature, hubble, 1.2, 0.0)

    def test_effective_qed_thermal_balance_matches_unit_map_and_mass_work(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.03, h_GeV_inv=0.02
        )
        photon_temperature = 3000.0 * 8.617333262e-14
        matter_temperature = 0.9 * photon_temperature
        hubble, field = 3e-38, 0.2
        mass_ratio = 1.0 + parameters.g_GeV_inv * field
        speed_ratio = 1.0 - parameters.h_GeV_inv * field
        energy_ratio = mass_ratio * speed_ratio
        actual = effective_qed_baryon_temperature_rhs_log_a(
            matter_temperature, photon_temperature, hubble, 0.1, 0.08, field, parameters
        )
        expected = energy_ratio * baryon_temperature_rhs_log_a(
            matter_temperature / energy_ratio, photon_temperature / energy_ratio,
            hubble / energy_ratio, 0.1, 0.08,
        )
        self.assertAlmostEqual(actual / expected, 1.0, places=12)
        field_dot = 1e-39
        cooling = effective_qed_baryon_temperature_rhs_log_a(
            matter_temperature, photon_temperature, hubble, 0.0, 0.08, field, parameters,
            field_dot_GeV2=field_dot,
        )
        expected_cooling = -(2.0 + (parameters.g_GeV_inv / mass_ratio
                                   + parameters.h_GeV_inv / speed_ratio) * field_dot / hubble) * matter_temperature
        self.assertAlmostEqual(cooling / expected_cooling, 1.0, places=12)

    def test_thermal_history_free_cooling_uses_evolved_temperature(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.0, h_GeV_inv=0.0
        )
        scales = np.geomspace(0.001, 0.004, 31)
        initial_temperature = 2e-10
        rates = standard_hydrogen_peebles_rates(initial_temperature, initial_temperature)
        rates["alpha_case_b_GeV_inv2"] = rates["beta_photoionization_GeV"] = 0.0

        def background(scale):
            return {
                "H_GeV": 3e-38, "hydrogen_density_GeV3": 1e-39,
                "photon_temperature_GeV": initial_temperature * scales[0] / scale,
                "matter_temperature_GeV": 5.0 * initial_temperature, "N_GeV": 0.0,
            }

        sampled_temperatures = []

        def atomic_rates(scale, values):
            sampled_temperatures.append(values["matter_temperature_GeV"])
            return rates

        history = solve_hydrogen_peebles_history(
            scales, background, lambda scale: 0.0, parameters,
            atomic_rates_at_scale_factor=atomic_rates, initial_hydrogen_fraction=0.0,
            evolve_matter_temperature=True, initial_matter_temperature_GeV=initial_temperature,
        )
        self.assertEqual(history["solution"].y.shape, (2, scales.size))
        np.testing.assert_allclose(history["matter_temperature_GeV"],
                                   initial_temperature * (scales[0] / scales)**2, rtol=1e-7)
        self.assertTrue(history["temperature_evolved"])
        self.assertLess(min(sampled_temperatures), initial_temperature / 2.0)
        self.assertLess(max(sampled_temperatures), 2.0 * initial_temperature)

    def test_thermal_recombination_passes_from_compton_tracking_to_free_cooling(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.0, h_GeV_inv=0.0
        )
        scales = np.geomspace(1.0 / 1801.0, 1.0 / 31.0, 241)

        def background(scale):
            return {
                "H_GeV": 1.44e-42 * np.sqrt(0.3 / scale**3 + 9e-5 / scale**4),
                "hydrogen_density_GeV3": 0.19 * (1.973269804e-16)**3 / scale**3,
                "photon_temperature_GeV": 2.7255 * 8.617333262e-14 / scale,
                "N_GeV": 0.0,
            }

        history = solve_hydrogen_peebles_history(
            scales, background, lambda scale: 0.0, parameters,
            evolve_matter_temperature=True, helium_nuclei_per_hydrogen=0.08,
        )
        temperatures = history["matter_temperature_GeV"]
        photons = history["photon_temperature_GeV"]
        recombination_index = np.argmin(abs(history["redshift"] - 1100.0))
        self.assertGreater(temperatures[recombination_index] / photons[recombination_index], 0.999)
        self.assertLess(temperatures[-1] / photons[-1], 0.4)
        self.assertGreater(history["hydrogen_ionization_fraction"][0], 0.9)
        self.assertLess(history["hydrogen_ionization_fraction"][-1], 1e-3)
        late_slope = baryon_temperature_rhs_log_a(
            temperatures[-1], photons[-1], background(scales[-1])["H_GeV"],
            history["ionization_fraction_per_hydrogen"][-1], 0.08,
        ) / temperatures[-1]
        self.assertGreater(late_slope, -2.01)
        self.assertLess(late_slope, -1.5)
        self.assertEqual(history["thermal_closure"], "standard Compton gas")
        with self.assertRaisesRegex(ValueError, "External helium electrons"):
            solve_hydrogen_peebles_history(
                scales, background, lambda scale: 0.2, parameters,
                evolve_matter_temperature=True, helium_nuclei_per_hydrogen=0.01,
            )

    def test_effective_qed_rates_preserve_standard_limit_and_detailed_balance(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.03, h_GeV_inv=0.02
        )
        temperature = 3000.0 * 8.617333262e-14
        standard = standard_hydrogen_peebles_rates(temperature, temperature)
        zero = effective_qed_hydrogen_peebles_rates(
            temperature, temperature, 0.0, parameters, hubble_GeV=3e-38
        )
        for key, value in standard.items():
            self.assertEqual(zero[key], value)
        rates = effective_qed_hydrogen_peebles_rates(
            temperature, temperature, 0.2, parameters, hubble_GeV=3e-38,
            field_dot_GeV2=1e-39,
        )
        density = 2.5e8 * (1.973269804e-16)**3
        fraction = hydrogen_saha_fraction(
            temperature / rates["atomic_energy_ratio"],
            density * rates["atomic_length_ratio"]**3, 0.02,
        )
        residual = hydrogen_peebles_rhs_log_a(fraction, 3e-38, density, temperature, 0.02, rates)
        self.assertLess(abs(residual), 1e-12)
        self.assertGreater(rates["lyman_alpha_redshift_rate_GeV"], 3e-38)
        mass_ratio = 1.0 + parameters.g_GeV_inv * 0.2
        speed_ratio = 1.0 - parameters.h_GeV_inv * 0.2
        binding_level_2 = 13.598434599702e-9 * rates["atomic_energy_ratio"] / 4.0
        expected_beta = rates["alpha_case_b_GeV_inv2"] * (
            5.1099895e-4 * mass_ratio / speed_ratio * temperature / (2.0 * np.pi)
        )**1.5 * np.exp(-binding_level_2 / temperature)
        self.assertAlmostEqual(rates["beta_photoionization_GeV"] / expected_beta, 1.0, places=12)
        with self.assertRaises(ValueError):
            effective_qed_hydrogen_peebles_rates(
                temperature, temperature, 0.2, parameters, hubble_GeV=3e-38, field_dot_GeV2=-1e-35
            )

    def test_peebles_rates_units_and_saha_detailed_balance(self):
        temperature = 3000.0 * 8.617333262e-14
        density = 2.5e8 * (1.973269804e-16)**3
        rates = standard_hydrogen_peebles_rates(temperature, temperature)
        alpha_si = rates["alpha_case_b_GeV_inv2"] * 299792458.0 * (1.973269804e-16)**2
        self.assertGreater(alpha_si, 6e-19)
        self.assertLess(alpha_si, 8e-19)
        for helium in (0.0, 0.08):
            fraction = hydrogen_saha_fraction(temperature, density, helium)
            residual = hydrogen_peebles_rhs_log_a(
                fraction, 3e-38, density, temperature, helium, rates
            )
            self.assertLess(abs(residual), 1e-12)
        self.assertGreater(hydrogen_saha_fraction(2.0 * temperature, density), 0.99)
        self.assertLess(hydrogen_saha_fraction(temperature / 2.0, density), 1e-10)

    def test_peebles_history_evolves_hydrogen_and_preserves_fixed_helium(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.0, h_GeV_inv=0.0
        )
        scales = np.geomspace(1.0 / 1601.0, 1.0 / 801.0, 41)

        def background(scale):
            return {
                "H_GeV": 1.44e-42 * np.sqrt(0.3 / scale**3 + 9e-5 / scale**4),
                "hydrogen_density_GeV3": 0.19 * (1.973269804e-16)**3 / scale**3,
                "photon_temperature_GeV": 2.7255 * 8.617333262e-14 / scale,
                "matter_temperature_GeV": 2.7255 * 8.617333262e-14 / scale,
                "N_GeV": 0.0,
            }

        history = solve_hydrogen_peebles_history(
            scales, background, lambda scale: 0.01, parameters
        )
        self.assertTrue(history["solution"].success)
        self.assertGreater(history["hydrogen_ionization_fraction"][0], 0.9)
        self.assertLess(history["hydrogen_ionization_fraction"][-1], 0.05)
        np.testing.assert_allclose(
            history["ionization_fraction_per_hydrogen"]
            - history["hydrogen_ionization_fraction"], 0.01, atol=1e-16,
        )
        np.testing.assert_allclose(
            history["opacity_standard_GeV"], history["opacity_effective_GeV"]
        )
        coupled_parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.0, h_GeV_inv=0.01
        )
        with self.assertRaisesRegex(ValueError, "requires atomic rates"):
            solve_hydrogen_peebles_history(
                scales, background, lambda scale: 0.0, coupled_parameters
            )
        def coupled_background(scale):
            values = background(scale)
            values["N_GeV"] = 0.2
            values["matter_temperature_GeV"] *= 0.998
            values["photon_temperature_GeV"] *= 0.998
            return values

        def coupled_rates(scale, values):
            return effective_qed_hydrogen_peebles_rates(
                values["matter_temperature_GeV"], values["photon_temperature_GeV"],
                values["N_GeV"], coupled_parameters, hubble_GeV=values["H_GeV"],
            )

        first = coupled_background(scales[0])
        initial_rates = coupled_rates(scales[0], first)
        initial_fraction = hydrogen_saha_fraction(
            first["photon_temperature_GeV"] / initial_rates["atomic_energy_ratio"],
            first["hydrogen_density_GeV3"] * initial_rates["atomic_length_ratio"]**3, 0.01,
        )
        coupled_history = solve_hydrogen_peebles_history(
            scales, coupled_background, lambda scale: 0.01, coupled_parameters,
            atomic_rates_at_scale_factor=coupled_rates, initial_hydrogen_fraction=initial_fraction,
        )
        self.assertEqual(coupled_history["atomic_closure"], "conditional first-order local effective QED")
        self.assertGreater(np.max(np.abs(coupled_history["hydrogen_ionization_fraction"]
                                         - history["hydrogen_ionization_fraction"])), 1e-6)
        np.testing.assert_allclose(
            coupled_history["ionization_fraction_per_hydrogen"]
            - coupled_history["hydrogen_ionization_fraction"], 0.01, atol=1e-16,
        )
        np.testing.assert_allclose(
            coupled_history["opacity_effective_GeV"], finite_h_thomson_opacity_per_conformal_time(
                coupled_history["opacity_standard_GeV"], 0.2, coupled_parameters
            ),
        )
        with self.assertRaisesRegex(ValueError, "explicit thermal RHS"):
            solve_hydrogen_peebles_history(
                scales, coupled_background, lambda scale: 0.01, coupled_parameters,
                atomic_rates_at_scale_factor=coupled_rates, initial_hydrogen_fraction=initial_fraction,
                evolve_matter_temperature=True, helium_nuclei_per_hydrogen=0.08,
            )

        def thermal_rhs(scale, values, electrons):
            return effective_qed_baryon_temperature_rhs_log_a(
                values["matter_temperature_GeV"], values["photon_temperature_GeV"], values["H_GeV"],
                electrons, 0.08, values["N_GeV"], coupled_parameters,
            )

        thermal_history = solve_hydrogen_peebles_history(
            scales, coupled_background, lambda scale: 0.01, coupled_parameters,
            atomic_rates_at_scale_factor=coupled_rates, initial_hydrogen_fraction=initial_fraction,
            evolve_matter_temperature=True, helium_nuclei_per_hydrogen=0.08,
            temperature_rhs_at_scale_factor=thermal_rhs,
        )
        self.assertTrue(thermal_history["temperature_evolved"])
        self.assertEqual(thermal_history["atomic_closure"], "conditional first-order local effective QED")
        self.assertEqual(thermal_history["thermal_closure"], "caller-supplied thermal RHS")
        self.assertTrue(np.all(thermal_history["matter_temperature_GeV"] > 0.0))
        self.assertLess(np.max(abs(thermal_history["matter_temperature_GeV"]
                                  / thermal_history["photon_temperature_GeV"] - 1.0)), 0.001)

    def test_lyman_alpha_drift_changes_escape_not_cosmological_time(self):
        temperature = 3000.0 * 8.617333262e-14
        density = 2.5e8 * (1.973269804e-16)**3
        hubble = 3e-38
        rates = standard_hydrogen_peebles_rates(temperature, temperature)
        rates["lyman_alpha_redshift_rate_GeV"] = 2.0 * hubble
        fraction = 0.2
        neutral = density * (1.0 - fraction)
        escape = rates["lyman_alpha_wavelength_GeVinv"]**3 / (8.0 * np.pi * 2.0 * hubble)
        peebles_factor = (1.0 + escape * rates["two_photon_decay_GeV"] * neutral) / (
            1.0 + escape * (rates["two_photon_decay_GeV"] + rates["beta_photoionization_GeV"]) * neutral
        )
        expected = peebles_factor / hubble * (
            rates["beta_photoionization_GeV"] * (1.0 - fraction)
            * np.exp(-rates["lyman_alpha_energy_GeV"] / temperature)
            - rates["alpha_case_b_GeV_inv2"] * density * fraction**2
        )
        self.assertAlmostEqual(
            hydrogen_peebles_rhs_log_a(fraction, hubble, density, temperature, 0.0, rates)
            / expected, 1.0, places=12,
        )

    def test_peebles_inputs_and_boundary_flow(self):
        temperature = 3000.0 * 8.617333262e-14
        rates = standard_hydrogen_peebles_rates(temperature, temperature)
        args = (3e-38, 1e-39, temperature, 0.0, rates)
        self.assertGreaterEqual(hydrogen_peebles_rhs_log_a(0.0, *args), 0.0)
        self.assertLessEqual(hydrogen_peebles_rhs_log_a(1.0, *args), 0.0)
        with self.assertRaises(ValueError):
            standard_hydrogen_peebles_rates(0.0, temperature)
        with self.assertRaises(ValueError):
            hydrogen_saha_fraction(temperature, -1.0)
        with self.assertRaises(ValueError):
            hydrogen_peebles_rhs_log_a(0.5, 3e-38, 1e-39, temperature, 0.0, {})

    def test_custom_peebles_rates_reproduce_analytic_decay_and_opacity(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.03, h_GeV_inv=0.02
        )
        scales = np.geomspace(0.001, 0.002, 17)
        background = {
            "H_GeV": 1e-38, "hydrogen_density_GeV3": 1e-39,
            "matter_temperature_GeV": 3e-10, "photon_temperature_GeV": 3e-10,
            "N_GeV": 0.3,
        }
        rates = standard_hydrogen_peebles_rates(3e-10, 3e-10)
        rates["alpha_case_b_GeV_inv2"] = 5.0
        rates["beta_photoionization_GeV"] = 0.0
        history = solve_hydrogen_peebles_history(
            scales, lambda scale: background, lambda scale: 0.0, parameters,
            atomic_rates_at_scale_factor=lambda scale, bg: rates,
            initial_hydrogen_fraction=0.8,
        )
        expected_fraction = 1.0 / (1.0 / 0.8 + 0.5 * np.log(scales / scales[0]))
        np.testing.assert_allclose(
            history["hydrogen_ionization_fraction"], expected_fraction, rtol=1e-7
        )
        expected_standard = standard_thomson_opacity_per_conformal_time(
            scales, expected_fraction * 1e-39
        )
        np.testing.assert_allclose(history["opacity_standard_GeV"], expected_standard, rtol=1e-7)
        np.testing.assert_allclose(
            history["opacity_effective_GeV"],
            finite_h_thomson_opacity_per_conformal_time(expected_standard, 0.3, parameters),
            rtol=1e-7,
        )

    def test_peebles_callback_never_double_counts_finite_h_opacity(self):
        history = {
            "scale_factor": np.array([0.001, 0.004]),
            "opacity_standard_GeV": np.array([4e-40, 2e-40]),
            "opacity_effective_GeV": np.array([9e-40, 7e-40]),
        }
        callback = peebles_opacity_callback(history)
        self.assertEqual(callback(0.0, {"scale_factor": 0.001}), 4e-40)
        self.assertAlmostEqual(
            callback(1.0, {"scale_factor": 0.002}) / 3e-40, 1.0
        )
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.03, h_GeV_inv=0.02
        )
        standard = callback(0.0, {"scale_factor": 0.001})
        effective = finite_h_thomson_opacity_per_conformal_time(standard, 0.2, parameters)
        self.assertNotEqual(effective, standard)
        self.assertNotEqual(effective, history["opacity_effective_GeV"][0])
        with self.assertRaises(ValueError):
            callback(0.0, {"scale_factor": 0.0005})
        with self.assertRaises(ValueError):
            peebles_opacity_callback({"scale_factor": [0.001, 0.002]})

    def test_adapter_preserves_camb_fields_and_units(self):
        class FakeCambResults:
            def get_background_redshift_evolution(self, redshifts, vars, format):
                self.requested_redshifts = redshifts.copy()
                self.requested_vars = vars
                self.requested_format = format
                return {
                    "x_e": np.array([1.16, 0.14]),
                    "opacity": np.array([4.5e-7, 0.068]),
                }

        fake_results = FakeCambResults()
        redshifts = np.array([0.0, 1100.0])

        history = standard_recombination_history_from_camb(
            fake_results, redshifts
        )

        np.testing.assert_array_equal(fake_results.requested_redshifts, redshifts)
        self.assertEqual(fake_results.requested_vars, ["x_e", "opacity"])
        self.assertEqual(fake_results.requested_format, "dict")
        np.testing.assert_allclose(history["scale_factor"], 1.0 / (1.0 + redshifts))
        np.testing.assert_array_equal(
            history["ionization_fraction_per_hydrogen"], [1.16, 0.14]
        )
        np.testing.assert_array_equal(history["opacity_Mpc_inv"], [4.5e-7, 0.068])
        np.testing.assert_allclose(
            history["opacity_GeV"],
            np.array([4.5e-7, 0.068])
            * 1.973269804e-16
            / 3.0856775814913673e22,
            rtol=0.0,
            atol=0.0,
        )

    def test_adapter_rejects_invalid_redshift(self):
        with self.assertRaises(ValueError):
            standard_recombination_history_from_camb(object(), [-1.0])

    def test_finite_h_rate_can_use_fixed_camb_ionization_history(self):
        parameters = FLRWParameters(
            m_phi_GeV=0.0,
            lambda_N=0.0,
            g_GeV_inv=0.03,
            h_GeV_inv=0.02,
        )
        standard_history = {
            "redshift": np.array([0.0, 1000.0]),
            "scale_factor": np.array([1.0, 1.0 / 1001.0]),
            "ionization_fraction_per_hydrogen": np.array([1.16, 0.14]),
            "opacity_GeV": np.array([2e-45, 3e-40]),
        }
        field = np.array([0.0, 0.2])

        actual = finite_h_opacity_history_with_fixed_xe(
            standard_history, field, parameters
        )
        expected = finite_h_thomson_opacity_per_conformal_time(
            standard_history["opacity_GeV"], field, parameters
        )

        np.testing.assert_array_equal(
            actual["ionization_fraction_per_hydrogen"],
            standard_history["ionization_fraction_per_hydrogen"],
        )
        np.testing.assert_allclose(
            actual["opacity_finite_h_fixed_xe_GeV"], expected
        )
        with self.assertRaises(ValueError):
            finite_h_opacity_history_with_fixed_xe({}, 0.0, parameters)


@unittest.skipUnless(
    importlib.util.find_spec("camb") is not None,
    "Install the optional CAMB dependency to run this integration test.",
)
class NeutromatherionCMBTests(unittest.TestCase):
    def test_standard_superhorizon_weyl_matches_camb(self):
        """Compare Weyl from superhorizon scales through horizon entry.

        Transport speed and Thomson opacity are q-independent here. One
        representative thermal node matching integral(q^3 f0) and
        integral(q^4 f0_q) therefore closes the integrated brightness mode;
        this reduction is not valid for massive neutrinos or spectral rates.
        The photons use an approximate tight-Thomson opacity.
        """
        import camb

        camb_parameters = camb.CAMBparams()
        camb_parameters.set_cosmology(
            H0=67.4, ombh2=0.02237, omch2=0.12, mnu=0.0, nnu=3.046, tau=0.0
        )
        camb_parameters.WantCls = False
        camb_results = camb.get_background(camb_parameters)
        log_scales = np.array([0.0, 0.01, 0.02, 1.0, 3.0, 5.0, 6.25])
        scale_initial = 1.0 / (1.0 + 1e8)
        redshifts = 1.0 / (scale_initial * np.exp(log_scales)) - 1.0
        wavenumber_Mpc_inv = 0.5
        reference = camb_results.get_time_evolution(
            wavenumber_Mpc_inv, camb_results.conformal_time(redshifts), vars=["Weyl"]
        )[:, 0] / wavenumber_Mpc_inv**2
        temperature = camb_parameters.TCMB * 8.617333262e-14
        neutrino_temperature = temperature * (4.0 / 11.0)**(1.0 / 3.0)
        parameters = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.0, h_GeV_inv=0.0,
            neutrino_masses_GeV=(0.0, 0.0, 0.0), N_eff=3.046,
            T_nu0_GeV=neutrino_temperature,
        )
        def thermal_energy_moment_node(local_temperature, fermion):
            statistics_sign = 1.0 if fermion else -1.0
            node = brentq(
                lambda value: value / (1.0 + statistics_sign * np.exp(-value)) - 4.0,
                2.0, 6.0,
            )
            occupation = 1.0 / (np.exp(node) + statistics_sign)
            energy_integral = (7.0 / 120.0 if fermion else 1.0 / 15.0) * np.pi**4
            state = {
                "comoving_momenta_GeV": np.array([node * local_temperature]),
                "comoving_quadrature_weights_GeV": np.array([
                    energy_integral * local_temperature / (node**3 * occupation)
                ]),
                "background_distribution": np.array([(2.0 if fermion else 1.0) * occupation]),
                "distribution_radial_gradient": np.array([
                    -(2.0 if fermion else 1.0) * occupation
                    * (1.0 - statistics_sign * occupation) / local_temperature
                ]),
            }
            return state

        photon_state = thermal_energy_moment_node(temperature, False)
        photon_state["intensity_multipoles"] = np.zeros((1, 9), dtype=complex)
        photon_state["polarization_multipoles"] = np.zeros((1, 9), dtype=complex)
        neutrino_state = thermal_energy_moment_node(neutrino_temperature, True)
        neutrino_state["distribution_multipoles"] = np.zeros((1, 9), dtype=complex)
        photon_density = np.pi**2 / 15.0 * (temperature / scale_initial)**4
        hubble_today_GeV = camb_parameters.H0 / 3.0856775814913673e19 * 6.582119569e-25
        critical_density = 3.0 * hubble_today_GeV**2 * parameters.Mpl_GeV**2
        matter_fraction = (camb_parameters.ombh2 + camb_parameters.omch2) / (
            camb_parameters.H0 / 100.0
        )**2
        radiation_density = photon_density + relic_neutrino_components(
            scale_initial, parameters
        )["rho_GeV4"]
        initial = FLRWInitialConditions(
            N_GeV=0.0, Ndot_GeV2=0.0,
            rho_m_bare_i_GeV4=matter_fraction * critical_density / scale_initial**3,
            rho_gamma_i_GeV4=photon_density,
            Theta_dot_i_GeV2=np.sqrt(2e-12 * radiation_density),
            scale_factor_i=scale_initial,
        )
        neutrino_states = [dict(neutrino_state) for _ in range(3)]
        neutrino_states.append(dict(neutrino_state, degeneracy=parameters.N_eff - 3.0))

        def opacity(log_scale, background):
            return 1001.0 * background["scale_factor"] * background["H_GeV"]

        wavenumber = wavenumber_Mpc_inv * 1.973269804e-16 / 3.0856775814913673e22
        data = standard_radiation_adiabatic_initial_conditions(
            wavenumber, parameters, initial, photon_state,
            neutrino_phase_space=neutrino_states, opacity_per_conformal_time=opacity,
        )
        result = solve_coupled_scalar_mode(
            wavenumber, parameters, initial, (0.0, log_scales[-1]),
            data["initial_perturbations"], data["photon_phase_space"],
            neutrino_phase_space=data["neutrino_phase_space"],
            baryon_fraction=camb_parameters.ombh2 / (camb_parameters.ombh2 + camb_parameters.omch2),
            opacity_per_conformal_time=opacity, method="BDF", max_step=0.05, rtol=1e-9,
            atol=1e-12, normalize_state=True, t_eval=log_scales, return_metric_history=True,
        )
        self.assertTrue(result["solution"].success)
        weyl = (result["metric_history"]["phi"] + result["metric_history"]["psi"]) / 2.0
        weyl_errors = np.abs(weyl / reference - 1.0)
        self.assertLess(np.max(weyl_errors), 1e-3, (redshifts, weyl_errors))
        final_scale = scale_initial * np.exp(log_scales[-1])
        final_hubble = final_scale * camb_results.hubble_parameter(redshifts[-1]) / 299792.458
        self.assertGreater(wavenumber_Mpc_inv / final_hubble, 1.0)

    def test_camb_reproduces_canonical_scalar_background(self):
        import camb

        parameters, history = build_camb_parameters(lmax=300, history_points=401)
        results = camb.get_background(parameters)

        self.assertAlmostEqual(parameters.num_nu_massless, 2.046, places=12)
        self.assertAlmostEqual(parameters.nu_mass_degeneracies[0], 1.0, places=12)
        self.assertAlmostEqual(parameters.DarkEnergy.cs2, 1.0, places=12)
        self.assertLess(max_background_relative_error(results, history), 1e-5)
        recombination = standard_recombination_history_from_camb(
            results, [0.0, 1100.0, 2000.0]
        )
        self.assertEqual(
            recombination["ionization_fraction_per_hydrogen"].shape, (3,)
        )
        self.assertTrue(np.all(recombination["opacity_Mpc_inv"] >= 0.0))

        redshifts = recombination["redshift"]
        scale_factors = recombination["scale_factor"]
        hubble_GeV = (
            parameters.H0
            / 3.0856775814913673e19
            * 6.582119569e-25
        )
        critical_density_GeV4 = 3.0 * hubble_GeV**2 * (2.435e18) ** 2
        omega_b = parameters.ombh2 / (parameters.H0 / 100.0) ** 2
        baryon_density_GeV4 = (
            omega_b * critical_density_GeV4 / scale_factors**3
        )
        hydrogen_density_GeV3 = (
            (1.0 - parameters.YHe)
            * baryon_density_GeV4
            / 0.93827208816
        )
        electron_density_GeV3 = (
            recombination["ionization_fraction_per_hydrogen"]
            * hydrogen_density_GeV3
        )
        derived_opacity_GeV = standard_thomson_opacity_per_conformal_time(
            scale_factors, electron_density_GeV3
        )
        np.testing.assert_allclose(
            recombination["opacity_GeV"],
            derived_opacity_GeV,
            rtol=4e-4,
            atol=0.0,
        )

        peebles_scales = np.geomspace(1.0 / 1801.0, 1.0 / 801.0, 241)
        thermal_scales = np.geomspace(1.0 / 1801.0, 1.0 / 31.0, 601)
        background_hubble = (
            results.hubble_parameter(1.0 / thermal_scales - 1.0)
            / 3.0856775814913673e19 * 6.582119569e-25
        )
        hydrogen_today = (
            (1.0 - parameters.YHe) * omega_b * critical_density_GeV4 / 0.93827208816
        )

        def peebles_background(scale):
            temperature = parameters.TCMB * 8.617333262e-14 / scale
            return {
                "H_GeV": np.interp(np.log(scale), np.log(thermal_scales), background_hubble),
                "hydrogen_density_GeV3": hydrogen_today / scale**3,
                "photon_temperature_GeV": temperature,
                "matter_temperature_GeV": temperature,
                "N_GeV": 0.0,
            }

        uncoupled = FLRWParameters(
            m_phi_GeV=0.0, lambda_N=0.0, g_GeV_inv=0.0, h_GeV_inv=0.0
        )
        peebles = solve_hydrogen_peebles_history(
            peebles_scales, peebles_background, lambda scale: 0.0, uncoupled
        )
        comparison_redshifts = np.array([1600., 1400., 1200., 1100., 1000., 900., 800.])
        approximate_fraction = np.interp(
            np.log(1.0 / (1.0 + comparison_redshifts)), np.log(peebles_scales),
            peebles["hydrogen_ionization_fraction"],
        )
        camb_fraction = standard_recombination_history_from_camb(
            results, comparison_redshifts
        )["ionization_fraction_per_hydrogen"]
        self.assertLess(np.max(np.abs(approximate_fraction / camb_fraction - 1.0)), 0.1)
        self.assertLess(abs(approximate_fraction[3] / camb_fraction[3] - 1.0), 0.05)
        thermal_history = solve_hydrogen_peebles_history(
            thermal_scales, peebles_background, lambda scale: 0.0, uncoupled,
            evolve_matter_temperature=True,
            helium_nuclei_per_hydrogen=parameters.YHe / (4.0 * (1.0 - parameters.YHe)),
        )
        thermal_redshifts = np.array([1100.0, 800.0, 500.0, 200.0, 100.0, 50.0, 30.0])
        thermal_reference = results.get_background_redshift_evolution(
            thermal_redshifts, vars=["T_b", "x_e"], format="dict"
        )
        temperatures = np.interp(
            np.log(1.0 / (1.0 + thermal_redshifts)), np.log(thermal_scales),
            thermal_history["matter_temperature_GeV"],
        ) / 8.617333262e-14
        ionization = np.interp(
            np.log(1.0 / (1.0 + thermal_redshifts)), np.log(thermal_scales),
            thermal_history["ionization_fraction_per_hydrogen"],
        )
        temperature_errors = temperatures / thermal_reference["T_b"] - 1.0
        ionization_errors = ionization / thermal_reference["x_e"] - 1.0
        self.assertLess(np.max(abs(temperature_errors)), 0.1,
                        (thermal_redshifts, temperature_errors))
        self.assertLess(np.max(abs(ionization_errors)), 0.25,
                        (thermal_redshifts, ionization_errors))


if __name__ == "__main__":
    unittest.main()