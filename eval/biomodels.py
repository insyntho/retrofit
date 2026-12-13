"""Dense truth curves from BioModels, simulated with libRoadRunner.

    python -m eval.biomodels        # downloads the SBML from EBI, writes data/biomodels/*.csv

One species per model, over a window long enough to show its behaviour. The dense curve is
the truth the dots are sampled from; it is never shown to argon.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "biomodels"
URL = "https://www.ebi.ac.uk/biomodels/model/download/{id}?filename={id}_url.xml"

MODELS = {  # id: (species, end time, what it shows)
    "BIOMD0000000001": ("BLL", 0.05, "Edelstein 1996 ACh receptor: one rise and decay"),
    "BIOMD0000000005": ("M", 100.0, "Tyson 1991 cell cycle: relaxation oscillations"),
    "BIOMD0000000010": ("MAPK_PP", 3000.0, "Kholodenko 2000 MAPK cascade: slow oscillations"),
    "BIOMD0000000012": ("PX", 500.0, "Elowitz 2000 repressilator: start-up + limit cycle"),
    "BIOMD0000000021": ("CC", 150.0, "Leloup 1999 circadian clock: oscillations"),
}


def simulate(sbml: str, species: str, end: float, points: int = 2001) -> np.ndarray:
    import roadrunner

    rr = roadrunner.RoadRunner(sbml)
    rr.integrator.absolute_tolerance = 1e-14
    rr.integrator.relative_tolerance = 1e-10
    r = rr.simulate(0.0, end, points, selections=["time", f"[{species}]"])
    return np.c_[r["time"], r[f"[{species}]"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for mid, (species, end, note) in MODELS.items():
        sbml = urllib.request.urlopen(URL.format(id=mid), timeout=60).read().decode()
        data = simulate(sbml, species, end)
        header = f"time,{species}"
        np.savetxt(OUT / f"{mid}_{species}.csv", data, delimiter=",", header=header, comments="")
        print(mid, species, note, f"{data[:, 1].min():.3g}..{data[:, 1].max():.3g}")


if __name__ == "__main__":
    main()
