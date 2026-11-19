"""Fit SPARC rotation curves using a parameterized radial response."""

import csv
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import spherical_scalar_response as ssr

# Respaldo canónico (Lelli et al. 2016) si aún no está la tabla maestra en disco
FALLBACK_PRIORS = {
    "NGC3198": {"D": 13.8, "e_D": 1.4, "Inc": 73.0, "e_Inc": 3.0},
    "NGC2403": {"D": 3.16, "e_D": 0.16, "Inc": 63.0, "e_Inc": 3.0},
    "DDO154": {"D": 4.04, "e_D": 0.20, "Inc": 64.0, "e_Inc": 3.0},
    "UGC02885": {"D": 80.6, "e_D": 8.1, "Inc": 64.0, "e_Inc": 3.0},
}


def download_with_fallback(filename, dest_path):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    urls = [
        f"https://astroweb.case.edu/SPARC/{filename}",
        f"http://astroweb.cwru.edu/SPARC/{filename}",
        f"https://raw.githubusercontent.com/santiagocasas/SPARC_data/master/{filename}",
    ]
    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp, open(dest_path, "wb") as out:
                out.write(resp.read())
            print(f"Descargado exitosamente desde: {url}")
            return True
        except Exception as e:
            print(f"Fallo en {url}: {e}")
    return False


def ensure_sparc_dataset(data_dir="sparc_data"):
    """Descarga y descomprime las 175 galaxias y la tabla maestra oficial de SPARC si faltan."""
    target = Path(data_dir)
    target.mkdir(parents=True, exist_ok=True)

    mrt_file = target / "SPARC_Lelli2016c.mrt"
    if not mrt_file.exists():
        print("Descargando tabla maestra SPARC_Lelli2016c.mrt...")
        if not download_with_fallback("SPARC_Lelli2016c.mrt", mrt_file):
            raise RuntimeError("No se pudo descargar SPARC_Lelli2016c.mrt de ningún espejo.")

    if len(find_sparc_rotmod_files()) < 175:
        zip_file = target / "Rotmod_LTG.zip"
        print("Descargando curvas de rotación de las 175 galaxias (Rotmod_LTG.zip)...")
        if not download_with_fallback("Rotmod_LTG.zip", zip_file):
            raise RuntimeError("No se pudo descargar Rotmod_LTG.zip de ningún espejo.")
        with zipfile.ZipFile(zip_file, "r") as zf:
            zf.extractall(target)
        print("Descompresión de 175 galaxias completada.")


def load_sparc_master_priors():
    """Carga D, e_D, Inc y e_Inc desde SPARC_Lelli2016c.mrt o CSV equivalente."""
    priors = dict(FALLBACK_PRIORS)
    csv_candidates = [
        p for p in sorted(Path(".").rglob("*SPARC*.csv"))
        if "results" not in p.name.lower()
    ]
    candidates = (
        sorted(Path(".").rglob("*SPARC*Lelli*.mrt"))
        + sorted(Path(".").rglob("*SPARC*.mrt"))
        + csv_candidates
    )
    if not candidates:
        return priors, None

    table_path = candidates[0]
    if table_path.suffix.lower() == ".csv":
        with table_path.open("r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                name = (row.get("Galaxy") or row.get("Name") or "").strip()
                if not name:
                    continue
                priors[name.upper()] = {
                    "D": float(row["D"]),
                    "e_D": max(float(row["e_D"]), 1e-3),
                    "Inc": float(row["Inc"]),
                    "e_Inc": max(float(row["e_Inc"]), 0.5),
                }
    else:
        with table_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 7:
                    continue
                try:
                    name = parts[0].strip()
                    d_val = float(parts[2])
                    ed_val = max(float(parts[3]), 1e-3)
                    inc_val = float(parts[5])
                    einc_val = max(float(parts[6]), 0.5)
                    if 0.05 < d_val < 500.0 and 5.0 <= inc_val <= 90.0:
                        priors[name.upper()] = {
                            "D": d_val,
                            "e_D": ed_val,
                            "Inc": inc_val,
                            "e_Inc": einc_val,
                        }
                except ValueError:
                    continue
    return priors, table_path


def load_rotmod_file(filepath):
    data = np.loadtxt(filepath, comments="#")
    if data.ndim == 1:
        data = data[None, :]
    return {
        "name": filepath.stem.replace("_rotmod", ""),
        "rad": data[:, 0],
        "vobs": data[:, 1],
        "errv": np.maximum(data[:, 2], 1e-3),
        "vgas": data[:, 3],
        "vdisk": data[:, 4],
        "vbul": data[:, 5] if data.shape[1] > 5 else np.zeros_like(data[:, 0]),
    }


def baryonic_velocity_squared(gal, ups_disk, ups_bul):
    return (
        gal["vgas"] * np.abs(gal["vgas"])
        + ups_disk * gal["vdisk"] * np.abs(gal["vdisk"])
        + ups_bul * gal["vbul"] * np.abs(gal["vbul"])
    )


def baryonic_velocity(gal, ups_disk, ups_bul):
    return np.sqrt(np.maximum(baryonic_velocity_squared(gal, ups_disk, ups_bul), 0.0))


def fit_single_galaxy(gal, bc, prior, beta=0.06):
    has_bulge = bool(np.any(np.abs(gal["vbul"]) > 0.0))
    sigma_d_rel = max(prior["e_D"] / prior["D"], 1e-3)
    inc0_deg = float(np.clip(prior["Inc"], 10.0, 89.0))
    sigma_inc_deg = max(float(prior["e_Inc"]), 0.5)
    sin_inc0 = np.sin(np.deg2rad(inc0_deg))

    def unpack(theta):
        ud = theta[0]
        ub = theta[1] if has_bulge else 0.7
        idx = 2 if has_bulge else 1
        d_ratio = theta[idx]
        inc_deg = theta[idx + 1]
        return ud, ub, d_ratio, inc_deg

    def loss(theta):
        ud, ub, d_ratio, inc_deg = unpack(theta)
        v_bar = baryonic_velocity(gal, ud, ub) * np.sqrt(d_ratio)
        res = ssr.evaluate_sparc_profile(gal["rad"] * d_ratio, v_bar, bc=bc, beta=beta)
        v_proj = res["v_tot_kms"] * (np.sin(np.deg2rad(inc_deg)) / sin_inc0)

        chi2_v = np.sum(((v_proj - gal["vobs"]) / gal["errv"]) ** 2)
        chi2_d = ((d_ratio - 1.0) / sigma_d_rel) ** 2
        chi2_i = ((inc_deg - inc0_deg) / sigma_inc_deg) ** 2
        return float(chi2_v + chi2_d + chi2_i)

    # Baseline Newton puro (Y_d=0.5, Y_b=0.7, D/D0=1, i=i0) para contraste directo
    v_bar_newt = baryonic_velocity(gal, 0.5, 0.7)
    chi2_newton = float(np.sum(((v_bar_newt - gal["vobs"]) / gal["errv"]) ** 2))

    d_min = max(0.5, 1.0 - 4.0 * sigma_d_rel)
    d_max = min(1.5, 1.0 + 4.0 * sigma_d_rel)
    i_min = max(8.0, inc0_deg - 4.0 * sigma_inc_deg)
    i_max = min(89.5, inc0_deg + 4.0 * sigma_inc_deg)

    x0 = [0.5] + ([0.7] if has_bulge else []) + [1.0, inc0_deg]
    bounds = (
        [(0.1, 1.5)]
        + ([(0.1, 2.0)] if has_bulge else [])
        + [(d_min, d_max), (i_min, i_max)]
    )
    opt = minimize(loss, x0=x0, method="L-BFGS-B", bounds=bounds)

    ud_opt, ub_opt, d_opt, inc_opt = unpack(opt.x)
    v_bar_opt = baryonic_velocity(gal, ud_opt, ub_opt) * np.sqrt(d_opt)
    prof = ssr.evaluate_sparc_profile(gal["rad"] * d_opt, v_bar_opt, bc=bc, beta=beta)

    n_pts = len(gal["rad"])
    k_free = 4 if has_bulge else 3
    dof = max(n_pts - (2 if has_bulge else 1), 1)
    v_proj_opt = prof["v_tot_kms"] * (np.sin(np.deg2rad(inc_opt)) / sin_inc0)
    chi2_velocity = float(np.sum(((v_proj_opt - gal["vobs"]) / gal["errv"]) ** 2))
    chi2_priors = float(((d_opt - 1.0) / sigma_d_rel) ** 2 + ((inc_opt - inc0_deg) / sigma_inc_deg) ** 2)
    chi2_val = chi2_velocity + chi2_priors
    aic = chi2_val + 2 * k_free
    bic = chi2_val + k_free * np.log(n_pts + 2)

    return {
        "name": gal["name"],
        "n_pts": n_pts,
        "k_free": k_free,
        "chi2": chi2_val,
        "chi2_velocity": chi2_velocity,
        "chi2_priors": chi2_priors,
        "chi2_newton": chi2_newton,
        "dof": dof,
        "chi2_red": float(chi2_val / dof),
        "aic": float(aic),
        "bic": float(bic),
        "ups_disk": float(ud_opt),
        "ups_bul": float(ub_opt) if has_bulge else 0.0,
        "d_ratio": float(d_opt),
        "inc_opt": float(inc_opt),
        "inc_0": inc0_deg,
        "optimizer_success": bool(opt.success),
        "optimizer_message": str(opt.message),
        "static_decreasing_points": int(np.count_nonzero(~prof["static_slope_positive"])),
        "clipped_negative_baryonic_points": int(np.count_nonzero(baryonic_velocity_squared(gal, ud_opt, ub_opt) < 0.0)),
        "ghost_free": prof["ghost_free"],
        "subluminal": prof["subluminal"],
        "max_cs2": None,
    }


def find_sparc_rotmod_files():
    unique_files = {}
    for filepath in sorted(Path(".").rglob("*_rotmod.dat")):
        unique_files[filepath.name.upper()] = filepath
    return [unique_files[name] for name in sorted(unique_files)]


def require_sparc_prior(priors_map, galaxy_name):
    try:
        return priors_map[galaxy_name.upper()]
    except KeyError as error:
        raise ValueError(f"No se encontraron priors de distancia e inclinacion para {galaxy_name}.") from error


def run_sparc_catalog(beta=0.06, out_csv="sparc_175_coupled_results.csv"):
    ensure_sparc_dataset()
    bc = ssr.get_cosmological_boundary()
    solar = ssr.evaluate_solar_system_limit(bc=bc, beta=beta)

    priors_map, table_path = load_sparc_master_priors()
    files = find_sparc_rotmod_files()

    if not files:
        raise FileNotFoundError("No se encontraron archivos *_rotmod.dat en el directorio actual.")

    results = []
    for f in files:
        gal = load_rotmod_file(f)
        prior = require_sparc_prior(priors_map, gal["name"])
        results.append(fit_single_galaxy(gal, bc=bc, prior=prior, beta=beta))

    fieldnames = list(results[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    tot_chi2 = sum(r["chi2"] for r in results)
    tot_newt = sum(r["chi2_newton"] for r in results)
    tot_dof = sum(r["dof"] for r in results)
    tot_pts = sum(r["n_pts"] for r in results)
    tot_k = sum(r["k_free"] for r in results)
    tot_aic = tot_chi2 + 2 * tot_k
    tot_bic = sum(r["bic"] for r in results)
    med_chi2_red = float(np.median([r["chi2_red"] for r in results]))
    decreasing_points = sum(r["static_decreasing_points"] for r in results)
    failed_optimizations = sum(not r["optimizer_success"] for r in results)
    clipped_points = sum(r["clipped_negative_baryonic_points"] for r in results)

    src_label = str(table_path) if table_path else "FALLBACK_PRIORS interno"
    print(f"Tabla maestra SPARC   : {src_label}")
    print(f"Galaxias ajustadas    : {len(results)} ({tot_pts} puntos radiales)")
    print(f"chi2 Newton sin ajustar: {tot_newt:.2f} (chi2/punto = {tot_newt / tot_pts:.2f})")
    print(f"chi2 / dof acoplado   : {tot_chi2:.2f} / {tot_dof} = {tot_chi2 / tot_dof:.4f}")
    print(f"Mediana chi2_red      : {med_chi2_red:.4f}")
    print(f"AIC / BIC aproximados : {tot_aic:.2f} / {tot_bic:.2f} (k_total = {tot_k}; priors como medidas independientes)")
    print(f"Pendiente du/dy <= 0 : {decreasing_points} de {tot_pts} puntos")
    print(f"Puntos barionicos recortados: {clipped_points}")
    print(f"Optimizadores fallidos: {failed_optimizations}")
    print("Estabilidad y Cassini : no evaluadas para esta interpolacion")
    print(f"Proxy solar log10|dg/g|: {solar['log10_abs_delta_g_over_g']:.2f}")
    print(f"Resultados guardados  : {out_csv}\n")

    for r in results:
        if len(results) <= 10 or r["name"].upper() in FALLBACK_PRIORS:
            print(
                f"  {r['name']:8s} | chi2_red={r['chi2_red']:6.3f} | "
                f"Y_d={r['ups_disk']:.2f} Y_b={r['ups_bul']:.2f} | "
                f"D/D0={r['d_ratio']:.3f} i={r['inc_opt']:.1f}° (i0={r['inc_0']:.1f}°) | "
                f"puntos du/dy<=0={r['static_decreasing_points']}"
            )


if __name__ == "__main__":
    run_sparc_catalog(beta=0.06)