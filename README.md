# Neutromatherion vs LambdaCDM

Independent observational-validation report for Neutromatherion by
David López Fernández.

Contact: david.polvo.estelar@gmail.com

## Publication artifact

- `Neutromatherion_vs_LCDM.pdf` — final English report for Zenodo.
- `conformal_fit_partial_EN.tex` — LaTeX source of the report.
- `diseno_sigma_fondo_oficial.json` — frozen official Sigma background.
- `sparc_175_segundo_sector_optimo.json` — full second-sector SPARC result.
- `cassini_doppler_segundo_sector.json` — solar radial and Doppler result.
- `neutromatherion_cl_sigma.npz` — exported TT/EE/BB/TE spectra.
- `planck_sigma_cobaya.json` — CAMB-CDM/dust-limit Planck evaluation.
- `planck_sigma_inyectado.json` — Planck evaluation with injected spectra.

## Scope

The Planck result with injected spectra is an official Plik TTTEEE-lite plus
low-ell TT/EE evaluation of precomputed CAMB-WKB spectra. It is not an
independent exact Sigma perturbation solution. This distinction is stated in
the manuscript and preserved in the result JSON.

The repository intentionally excludes downloaded Planck/Cobaya packages, raw
SPARC catalogs, covariance products, virtual environments, checkpoints,
credentials, and private/local configuration.

## Reproduce the injected Planck evaluation

```powershell
python -m pip install -r requirements-cmb.txt
cobaya-install planck_2018_highl_plik.TTTEEE_lite planck_2018_lowl.TT planck_2018_lowl.EE --packages-path .\cobaya_packages --no-progress-bars
python .\evaluar_planck_sigma_inyectado.py
```

The command downloads the official likelihood code/data under the user's local
`cobaya_packages` directory, which is ignored by Git. It regenerates
`planck_sigma_inyectado.json`.

Expected frozen-point comparison:

- CAMB-CDM/dust limit: `chi2 = 2449.132`
- injected Sigma spectra: `chi2 = 2376.608`
- difference: `Delta chi2 = -72.524`

## Main result files

- `neutromatherion_theory.py` provides the external Cobaya `Theory`.
- `evaluar_planck_sigma_inyectado.py` evaluates the official Planck likelihood.

## Integrity

The frozen cosmological branch is identified by SHA256:

`43ACEE3DCCB6DAE2D0CFF7A6941B008854F8BB42DB2ED7ED06683AD50C626EC9`
