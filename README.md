# Neutromatherion

Python code, tests, and the [technical report](Neutromatherion_Hipotesis_y_Alcance.pdf) for the Neutromatherion scalar-clock cosmological model.

## Contents

- `flrw_*.py`, `background_data_fit.py`, and `neutromatherion_cmb.py`: cosmological background and perturbations.
- `cmb_source_projection.py`: line-of-sight projection with source interpolation before Bessel kernels.
- `baryon_only_background.py` and `clock_instability_scan.py`: no-CDM distance profiles and local clock diagnostics.
- `baryon_only_*_scan.csv` and `baryon_only_*_summary.json`: numerical profiles and their assumptions.
- `sparc_analysis.py`, `solar_thinshell.py`, `solar_radial_validation.py`, and `plot_scan.py`: galactic and solar analyses.
- `planck_tt_check.py`: comparison with a released Planck reference spectrum, not a scalar-model CMB prediction.
- `test_*.py` and `solartest.py`: tests and test helpers.

## Setup

Use Python 3.10 or compatible:

```powershell
python -m pip install -r requirements-paper.txt
python -m unittest -q test_flrw_coupled test_neutromatherion_cmb
```

The distance fits and some tests need external data in `data/`; see [DATA_SOURCES.md](DATA_SOURCES.md). Raw datasets are not included.

## No-CDM distance profile

With the Pantheon+ and DESI inputs in place, reproduce the fixed-strength quartic mass profile with:

```powershell
python baryon_only_background.py --quartic-strength 1.57226359 --mass-min 0.3 --mass-max 3.3 --mass-grid 9 --grid-size 1201 --output-prefix quartic_reproduction
```

The dimensionless quartic strength is $\lambda_N(M_{\rm Pl}/H_0)^2$. The fit uses the same supernova and BAO data reported in the PDF, profiles the supernova intercept and BAO scale, and does not independently predict $r_d$.

## Citation and licenses

Please acknowledge **David López-Fernández** and cite the repository when using this framework. Citation metadata are in `CITATION.cff`.

Python source is available under the MIT license in `LICENSE-MIT.txt`; documentation is under CC BY 4.0. External datasets retain their own terms.