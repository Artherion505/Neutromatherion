"""Run the combined RSD, SPARC, and solar-force diagnostics."""

import csv
import json
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

import flrw_dimensionless as fc
import spherical_scalar_response as ssr
import sparc_coupled_fit as scf
from cosmo import lcdm_fsigma8
from scipy.optimize import minimize
RSD_DATA = [
    ("6dFGS", 0.067, 0.423, 0.055),
    ("SDSS-MGS", 0.150, 0.490, 0.145),
    ("BOSS-DR12", 0.380, 0.497, 0.045),
    ("BOSS-DR12", 0.510, 0.458, 0.038),
    ("eBOSS-LRG", 0.700, 0.473, 0.041),
    ("eBOSS-ELG", 0.850, 0.315, 0.095),
    ("DESI-DR1", 1.317, 0.415, 0.038),
    ("eBOSS-QSO", 1.480, 0.462, 0.045),
]


def solve_growth_fsigma8(z_eval, geff_ratio=1.0, omega_m0=0.315, sigma8_0=0.811):
    """Integra el crecimiento lineal D(N) y devuelve f*sigma8(z)."""
    n_ini, n_fin = -5.0, 0.0

    def rhs(ne, y):
        a = np.exp(ne)
        e2 = omega_m0 * (a ** -3) + (1.0 - omega_m0)
        dln_h = -1.5 * omega_m0 * (a ** -3) / e2
        om_a = omega_m0 * (a ** -3) / e2
        d, dp = y
        dpp = -(2.0 + dln_h) * dp + 1.5 * om_a * geff_ratio * d
        return [dp, dpp]

    a_ini = np.exp(n_ini)
    sol = solve_ivp(rhs, (n_ini, n_fin), [a_ini, a_ini], dense_output=True, rtol=1e-10, atol=1e-12)
    d0 = sol.sol(0.0)[0]

    n_pts = -np.log1p(np.asarray(z_eval, dtype=float))
    d_vals, dp_vals = sol.sol(n_pts)
    f_vals = dp_vals / d_vals
    return f_vals * sigma8_0 * (d_vals / d0)


def run_cosmology_sector(bc, background=None):
    z_obs = np.array([row[1] for row in RSD_DATA])
    fs8_obs = np.array([row[2] for row in RSD_DATA])
    err_obs = np.array([row[3] for row in RSD_DATA])
    z_grid = np.linspace(0.0, 1.65, 200)
    z_all = np.concatenate((z_obs, z_grid))

    if background is None:
        params = {"Omega_m0": 0.315, "Omega_r0": 0.0, "Omega_N0_target": 0.0}
        model_all = solve_growth_fsigma8(z_all, geff_ratio=bc["G_eff_ratio_0"])
        lcdm_all = solve_growth_fsigma8(z_all, geff_ratio=1.0)
        method = "crecimiento aproximado en fondo LCDM con G_eff constante"
    else:
        params = background["params_opt"]
        growth = fc.compute_linear_growth_fsigma8(background["sol"], params, z_eval=z_all)
        model_all = growth["fsigma8"]
        lcdm_all = lcdm_fsigma8(z_all, params)
        method = "crecimiento aproximado sobre el fondo FLRW ilustrativo"

    fs8_coupled = model_all[:len(z_obs)]
    fs8_lcdm = lcdm_all[:len(z_obs)]

    chi2_coupled = float(np.sum(((fs8_coupled - fs8_obs) / err_obs) ** 2))
    chi2_lcdm = float(np.sum(((fs8_lcdm - fs8_obs) / err_obs) ** 2))

    return {
        "z_obs": z_obs,
        "fs8_obs": fs8_obs,
        "err_obs": err_obs,
        "fs8_coupled": fs8_coupled,
        "fs8_lcdm": fs8_lcdm,
        "z_grid": z_grid,
        "fs8_grid_coupled": model_all[len(z_obs):],
        "fs8_grid_lcdm": lcdm_all[len(z_obs):],
        "chi2_coupled": chi2_coupled,
        "chi2_lcdm": chi2_lcdm,
        "dchi2": chi2_coupled - chi2_lcdm,
        "growth_method": method,
        "Omega_m0": float(params["Omega_m0"]),
        "Omega_lambda_assumed": float(1.0 - params["Omega_m0"] - params["Omega_r0"] - params["Omega_N0_target"]),
        "rsd_covariance": "diagonal",
    }


def run_sparc_sector(bc, beta=0.06):
    scf.ensure_sparc_dataset()
    priors_map, table_path = scf.load_sparc_master_priors()
    files = scf.find_sparc_rotmod_files()
    if not files:
        raise FileNotFoundError("No se encontraron archivos *_rotmod.dat en el directorio.")

    fits, profiles = [], {}
    for f in files:
        gal = scf.load_rotmod_file(f)
        prior = scf.require_sparc_prior(priors_map, gal["name"])
        res = scf.fit_single_galaxy(gal, bc=bc, prior=prior, beta=beta)
        fits.append(res)

        v_bar = scf.baryonic_velocity(gal, res["ups_disk"], res["ups_bul"]) * np.sqrt(res["d_ratio"])
        r_corr = gal["rad"] * res["d_ratio"]
        prof = ssr.evaluate_sparc_profile(r_corr, v_bar, bc=bc, beta=beta)
        sin_ratio = np.sin(np.deg2rad(res["inc_opt"])) / np.sin(np.deg2rad(res["inc_0"]))

        r_m = r_corr * 3.085677581491367e19
        v_obs_deproj = (gal["vobs"] / sin_ratio) * 1.0e3
        profiles[gal["name"].upper()] = {
            "gal": gal,
            "fit": res,
            "prior": prior,
            "r_kpc": r_corr,
            "v_obs": gal["vobs"],
            "err_v": gal["errv"],
            "v_tot_proj": prof["v_tot_kms"] * sin_ratio,
            "v_bar_proj": v_bar * sin_ratio,
            "v_gas_proj": np.sqrt(np.maximum(gal["vgas"] * np.abs(gal["vgas"]) * res["d_ratio"], 0.0)) * sin_ratio,
            "v_disk_proj": np.sqrt(res["ups_disk"] * res["d_ratio"]) * np.abs(gal["vdisk"]) * sin_ratio,
            "g_bar": prof["g_bar"],
            "g_obs": (v_obs_deproj ** 2) / np.maximum(r_m, 1e-30),
            "cs2_radial": prof["cs2_radial"],
        }

    with open("sparc_coupled_results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fits[0].keys()))
        writer.writeheader()
        writer.writerows(fits)

    tot_chi2 = sum(r["chi2"] for r in fits)
    tot_dof = sum(r["dof"] for r in fits)
    return {
        "table_path": str(table_path) if table_path else "FALLBACK_PRIORS",
        "fits": fits,
        "profiles": profiles,
        "tot_chi2": tot_chi2,
        "tot_dof": tot_dof,
        "chi2_dof": tot_chi2 / tot_dof,
        "median_chi2_red": float(np.median([r["chi2_red"] for r in fits])),
        "static_decreasing_points": sum(r["static_decreasing_points"] for r in fits),
        "clipped_negative_baryonic_points": sum(r["clipped_negative_baryonic_points"] for r in fits),
        "optimizer_failures": sum(not r["optimizer_success"] for r in fits),
        "all_stable": None,
    }


def build_publication_figure(cosmo_res, sparc_res, bc, beta=0.06):
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=300)

    # Panel A: Cosmología RSD f*sigma8(z)
    ax = axes[0, 0]
    ax.errorbar(
        cosmo_res["z_obs"], cosmo_res["fs8_obs"], yerr=cosmo_res["err_obs"],
        fmt="o", color="#1f2937", ecolor="#4b5563", capsize=3, label="RSD (6dFGS - DESI DR1)"
    )
    ax.plot(cosmo_res["z_grid"], cosmo_res["fs8_grid_lcdm"], "--", color="#6b7280", lw=1.6, label=r"$\Lambda$CDM")
    ax.plot(
        cosmo_res["z_grid"], cosmo_res["fs8_grid_coupled"], "-", color="#1d4ed8", lw=2.2,
        label=rf"Crecimiento aproximado ($\Delta\chi^2={cosmo_res['dchi2']:.1e}$)"
    )
    ax.set_xlabel("Corrimiento al rojo $z$")
    ax.set_ylabel(r"$f\sigma_8(z)$")
    ax.set_title("A. Crecimiento Lineal de Estructura (RSD)")
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: Curva de rotación galáctica destacada (NGC 3198 o primera disponible)
    ax = axes[0, 1]
    key = "NGC3198" if "NGC3198" in sparc_res["profiles"] else next(iter(sparc_res["profiles"]))
    p = sparc_res["profiles"][key]
    ax.errorbar(p["r_kpc"], p["v_obs"], yerr=p["err_v"], fmt="o", ms=4, color="#111827", capsize=2, label="SPARC obs")
    ax.plot(
        p["r_kpc"], p["v_tot_proj"], "-", color="#dc2626", lw=2.3,
        label=rf"Interpolacion empirica ($\chi^2_\nu={p['fit']['chi2_red']:.2f}$)"
    )
    ax.plot(p["r_kpc"], p["v_bar_proj"], "--", color="#2563eb", lw=1.6, label=r"$V_{\rm bar}$ total")
    ax.plot(p["r_kpc"], p["v_disk_proj"], ":", color="#059669", lw=1.5, label=r"Disco ($\Upsilon_d=" + f"{p['fit']['ups_disk']:.2f}$)")
    ax.plot(p["r_kpc"], p["v_gas_proj"], "-.", color="#d97706", lw=1.3, label="Gas HI")
    ax.set_xlabel("Radio $r$ [kpc]")
    ax.set_ylabel(r"Velocidad de rotación $V$ [km s$^{-1}$]")
    ax.set_title(f"B. Curva de Rotación ({key})")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Relación de Aceleración Radial (RAR) + c_s^2
    ax = axes[1, 0]
    for prof in sparc_res["profiles"].values():
        ax.scatter(prof["g_bar"], prof["g_obs"], s=14, alpha=0.65, color="#1d4ed8", edgecolors="none")
    gbar_grid = np.logspace(-13, -8.5, 300)
    a0 = 1.2e-10
    z_t_inf = ssr.asymptotic_clock_inertia(bc)
    coupling = (1.0 + bc["h"] * bc["N_inf"]) / z_t_inf
    flux_grid = ssr.solve_clock_coupled_flux(gbar_grid / a0, beta=beta, bc=bc)
    gtot_grid = gbar_grid + coupling * a0 * flux_grid["u"]
    ax.loglog(gbar_grid, gtot_grid, "-", color="#dc2626", lw=2.2, label="Interpolacion empirica")
    ax.loglog(gbar_grid, gbar_grid, "--", color="#6b7280", lw=1.4, label="Newton (1:1)")
    ax.set_xlabel(r"$g_{\rm bar}$ [m s$^{-2}$]")
    ax.set_ylabel(r"$g_{\rm obs}$ [m s$^{-2}$]")
    ax.set_title(rf"C. Relación de Aceleración Radial ($\chi^2/\mathrm{{dof}}={sparc_res['chi2_dof']:.2f}$)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, which="both", alpha=0.2)

    ax = axes[1, 1]
    r_au_grid = np.logspace(-1, 5, 300)
    log_dg_vals = [ssr.evaluate_solar_system_limit(bc=bc, r_au=r, beta=beta)["log10_abs_delta_g_over_g"] for r in r_au_grid]
    solar_1au = ssr.evaluate_solar_system_limit(bc=bc, r_au=1.0, beta=beta)
    ax.semilogx(r_au_grid, log_dg_vals, "-", color="#047857", lw=2.2, label=r"Proxy local $|\delta g / g_{\rm bar}|$")
    ax.axhline(np.log10(2.3e-5), color="#dc2626", ls="--", lw=1.5, label="Referencia numerica, no prueba de Cassini")
    ax.plot([1.0], [solar_1au["log10_abs_delta_g_over_g"]], "o", color="#dc2626", ms=6, label=f"1 UA: log10 = {solar_1au['log10_abs_delta_g_over_g']:.1f}")
    ax.set_xlabel("Distancia heliocéntrica $r$ [UA]")
    ax.set_ylabel(r"$\log_{10}|\delta g / g|$")
    ax.set_title("D. Proxy solar de fuerza")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, which="both", alpha=0.2)

    fig.tight_layout()
    fig.savefig("neutromatherion_multiscale.png", dpi=300)
    fig.savefig("neutromatherion_multiscale.pdf")
    plt.close(fig)
    return solar_1au
def v_nfw_kms(r_kpc, v200, c):
    r200 = v200 / 0.73  # H0 = 73 km/s/Mpc
    x = np.maximum(r_kpc / np.maximum(r200, 1e-3), 1e-6)
    gc = np.log1p(c) - c / (1.0 + c)
    gx = np.log1p(c * x) - (c * x) / (1.0 + c * x)
    return v200 * np.sqrt(np.maximum(gx / (x * gc), 0.0))

def compare_with_lcdm_nfw(gal, prior, neutro_fit):
    has_bulge = bool(np.any(np.abs(gal["vbul"]) > 0.0))
    sig_d = max(prior["e_D"] / prior["D"], 1e-3)
    i0, sig_i = prior["Inc"], max(prior["e_Inc"], 0.5)
    sin_i0 = np.sin(np.deg2rad(i0))
    n_pts = len(gal["rad"])

    def loss_newton(th):
        ud, ub, dr, inc = (th[0], th[1], th[2], th[3]) if has_bulge else (th[0], 0.7, th[1], th[2])
        vb = scf.baryonic_velocity(gal, ud, ub) * np.sqrt(dr) * (np.sin(np.deg2rad(inc)) / sin_i0)
        return float(np.sum(((vb - gal["vobs"]) / gal["errv"])**2) + ((dr - 1.0)/sig_d)**2 + ((inc - i0)/sig_i)**2)

    x0_n = [0.5, 0.7, 1.0, i0] if has_bulge else [0.5, 1.0, i0]
    b_n = [(0.1, 1.5), (0.1, 2.0), (0.6, 1.4), (15.0, 89.5)] if has_bulge else [(0.1, 1.5), (0.6, 1.4), (15.0, 89.5)]
    opt_newt = minimize(loss_newton, x0_n, method="L-BFGS-B", bounds=b_n)

    def loss_nfw(th):
        ud, ub, dr, inc, v200, c = (th[0], th[1], th[2], th[3], th[4], th[5]) if has_bulge else (th[0], 0.7, th[1], th[2], th[3], th[4])
        r_c = gal["rad"] * dr
        vb2 = (scf.baryonic_velocity(gal, ud, ub) * np.sqrt(dr))**2
        vtot = np.sqrt(vb2 + v_nfw_kms(r_c, v200, c)**2) * (np.sin(np.deg2rad(inc)) / sin_i0)
        return float(np.sum(((vtot - gal["vobs"]) / gal["errv"])**2) + ((dr - 1.0)/sig_d)**2 + ((inc - i0)/sig_i)**2)

    opt_nfw = minimize(loss_nfw, x0_n + [150.0, 10.0], method="L-BFGS-B", bounds=b_n + [(20.0, 500.0), (1.0, 50.0)])

    k_base = 4 if has_bulge else 3
    models = [
        ("Newton (bariones)", opt_newt.fun, k_base),
        ("Estándar LCDM (NFW)", opt_nfw.fun, k_base + 2),
        ("Neutromatherion", neutro_fit["chi2"], k_base),
    ]
    print(f"\n=== COMPARATIVA CONTRA MODELO ESTÁNDAR ({gal['name']}) ===")
    print("Los chi2 incluyen distancia e inclinacion como restricciones gaussianas independientes; AIC/BIC son aproximados.")
    for name, c2, k in models:
        dof = max(n_pts + 2 - k, 1)
        print(f"  {name:20s} | k={k} | chi2={c2:6.2f} | chi2_red={c2/dof:5.2f} | AIC={c2+2*k:6.2f} | BIC={c2+k*np.log(n_pts+2):6.2f}")

def main():
    beta = 0.06
    bc, background = ssr.get_cosmological_boundary(return_background=True)
    cosmo_res = run_cosmology_sector(bc, background)
    sparc_res = run_sparc_sector(bc, beta=beta)
    solar_1au = build_publication_figure(cosmo_res, sparc_res, bc, beta=beta)
    target = sparc_res["profiles"].get("NGC3198")
    if target is not None:
        compare_with_lcdm_nfw(target["gal"], target["prior"], target["fit"])
    summary = {
        "cosmology": {
            "chi2_coupled": cosmo_res["chi2_coupled"],
            "chi2_lcdm": cosmo_res["chi2_lcdm"],
            "dchi2": cosmo_res["dchi2"],
            "G_eff_ratio_0": bc["G_eff_ratio_0"],
            "growth_method": cosmo_res["growth_method"],
            "Omega_m0": cosmo_res["Omega_m0"],
            "Omega_lambda_assumed": cosmo_res["Omega_lambda_assumed"],
            "rsd_covariance": cosmo_res["rsd_covariance"],
            "full_einstein_boltzmann": False,
        },
        "sparc": {
            "galaxies_fitted": len(sparc_res["fits"]),
            "chi2_dof": sparc_res["chi2_dof"],
            "median_chi2_red": sparc_res["median_chi2_red"],
            "ghost_free_and_subluminal": sparc_res["all_stable"],
            "static_decreasing_points": sparc_res["static_decreasing_points"],
            "clipped_negative_baryonic_points": sparc_res["clipped_negative_baryonic_points"],
            "optimizer_failures": sparc_res["optimizer_failures"],
            "in_sample_fit": True,
        },
        "solar_system_1au": solar_1au,
    }
    with open("neutromatherion_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)

    print("=== DIAGNOSTICOS EXPLORATORIOS NEUTROMATHERION ===")
    print(f"[RSD aproximado] chi2={cosmo_res['chi2_coupled']:.4f} | dchi2={cosmo_res['dchi2']:.2e} | Omega_m0={cosmo_res['Omega_m0']:.3f} | Omega_Lambda={cosmo_res['Omega_lambda_assumed']:.3f}")
    print(f"[SPARC ({len(sparc_res['fits'])} gal)] chi2/dof={sparc_res['chi2_dof']:.4f} | puntos du/dy<=0={sparc_res['static_decreasing_points']} | optimizadores fallidos={sparc_res['optimizer_failures']}")
    print(f"[Sistema Solar] log10|dg/g|(1 UA)={solar_1au['log10_abs_delta_g_over_g']:.2f} | Cassini y estabilidad sin calcular")
    print("Archivos generados: neutromatherion_multiscale.png, neutromatherion_multiscale.pdf, sparc_coupled_results.csv, neutromatherion_summary.json")


if __name__ == "__main__":
    main()