"""Cobaya Theory provider for precomputed Neutromatherion CMB spectra."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cobaya.theory import Theory


class NeutromatherionTheory(Theory):
    cl_file: str

    def initialize(self):
        path = Path(self.cl_file).resolve()
        with np.load(path, allow_pickle=False) as data:
            required = {"ell", "tt", "ee", "te"}
            if not required.issubset(data.files):
                raise ValueError(f"{path} must contain {sorted(required)}.")
            ell = np.asarray(data["ell"], dtype=np.int64)
            if (
                ell.ndim != 1
                or len(ell) == 0
                or ell[0] != 0
                or np.any(np.diff(ell) != 1)
            ):
                raise ValueError("The ell grid must start at zero and be contiguous.")
            spectra = {
                name: np.asarray(
                    data[name], dtype=float
                )
                for name in ("tt", "ee", "te", "bb")
                if name in data.files
            }
        if any(values.shape != ell.shape for values in spectra.values()):
            raise ValueError("All spectra must have the same shape as ell.")
        if any(np.any(~np.isfinite(values)) for values in spectra.values()):
            raise ValueError("All spectra must be finite.")
        if "bb" not in spectra:
            spectra["bb"] = np.zeros_like(spectra["tt"])
        self.ell = ell
        self._dl = spectra

    def get_requirements(self):
        return {"sigma_precomputed": None}

    def must_provide(self, **requirements):
        if "Cl" in requirements:
            self._requested_cl = requirements["Cl"]
        return {}

    def calculate(self, state, want_derived=True, **params_values_dict):
        if hasattr(self, "_requested_cl"):
            lmax = max(int(value) for value in self._requested_cl.values())
        else:
            lmax = int(self.ell[-1])
        if lmax > int(self.ell[-1]):
            raise ValueError(
                f"Likelihood requests lmax={lmax}, but spectra stop at {self.ell[-1]}."
            )
        state["Cl"] = {
            "ell": self.ell[: lmax + 1],
            **{
                name: values[: lmax + 1]
                for name, values in self._dl.items()
            },
        }

    def get_Cl(self, ell_factor=False, units="FIRASmuK2"):
        if units not in ("FIRASmuK2", "muK2"):
            raise ValueError("Only FIRASmuK2 and muK2 CMB temperature units are supported.")
        cls = {
            name: np.array(values, copy=True)
            for name, values in self.current_state["Cl"].items()
        }
        if not ell_factor:
            ell = cls["ell"]
            factor = ell * (ell + 1.0) / (2.0 * np.pi)
            for name in ("tt", "ee", "te", "bb"):
                cls[name][2:] /= factor[2:]
        return cls
