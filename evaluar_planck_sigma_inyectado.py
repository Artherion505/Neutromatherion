"""Evaluate official Planck likelihood on precomputed Sigma spectra."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cobaya.model import get_model

from neutromatherion_theory import NeutromatherionTheory


ROOT = Path(__file__).resolve().parent
BASELINE_CHI2 = 2449.1319881890213
CL_PATH = ROOT / "neutromatherion_cl_sigma.npz"


INFO = {
    "likelihood": {
        "planck_2018_lowl.TT": None,
        "planck_2018_lowl.EE": None,
        "planck_2018_highl_plik.TTTEEE_lite": None,
    },
    "theory": {
        "neutromatherion": {
            "external": NeutromatherionTheory,
            "cl_file": CL_PATH.name,
        }
    },
    "params": {
        "A_planck": 1.0,
        "sigma_precomputed": 1.0,
    },
    "packages_path": str(ROOT / "cobaya_packages"),
}


def run():
    if not CL_PATH.exists():
        raise FileNotFoundError(f"Missing exported Sigma spectra: {CL_PATH}")
    model = get_model(INFO)
    loglikes, derived = model.loglikes({})
    components = {
        name: float(-2.0 * value)
        for name, value in zip(model.likelihood, loglikes)
    }
    total = float(-2.0 * sum(loglikes))
    if not all(np.isfinite(value) for value in components.values()):
        raise RuntimeError(f"Planck returned non-finite chi2 values: {components}")
    result = {
        "status": "Planck likelihood evaluated on injected Sigma CAMB spectra",
        "cl_file": CL_PATH.name,
        "likelihoods": list(model.likelihood),
        "chi2_by_component": components,
        "chi2_total": total,
        "baseline_camb_cdust_chi2": BASELINE_CHI2,
        "delta_chi2_vs_camb_cdust": total - BASELINE_CHI2,
        "scope": (
            "Official Plik TTTEEE lite plus low-ell TT/EE evaluated on the "
            "precomputed lensed Sigma CAMB spectra. This tests injected C_l "
            "delivery but still uses CAMB WKB/constant-cs2 spectra, not an "
            "independent exact k-dependent Sigma perturbation solver."
        ),
    }
    output = ROOT / "planck_sigma_inyectado.json"
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
