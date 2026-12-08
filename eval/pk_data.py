"""Real clinical PK benchmark curves shared by the Modal evaluation scripts.

Each case is ``(name, t, y, expected_object)``:
- Theoph subjects 1-6 (Boeckmann, Sheiner & Beal 1994; R ``datasets::Theoph``), oral dosing
  -> absorption + elimination -> ``Pulse``.
- Indometh subjects 1-6 (Kwan et al. 1976; R ``datasets::Indometh``), IV dosing
  -> two-compartment decay -> ``BiExponential``.
"""

from collections.abc import Iterator

THEOPH_SUBJECTS: dict[str, tuple[list[float], list[float]]] = {
    "Theoph-S1": (
        [0.0, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37],
        [0.74, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28],
    ),
    "Theoph-S2": (
        [0.0, 0.27, 0.52, 1.00, 1.92, 3.50, 5.02, 7.03, 9.00, 12.00, 24.30],
        [0.00, 1.72, 7.91, 8.31, 8.33, 6.85, 6.08, 5.40, 4.55, 3.01, 0.90],
    ),
    "Theoph-S3": (
        [0.0, 0.27, 0.58, 1.02, 2.02, 3.62, 5.08, 7.07, 9.00, 12.15, 24.17],
        [0.00, 4.40, 6.90, 8.20, 7.80, 7.50, 6.20, 5.30, 4.90, 3.70, 1.05],
    ),
    "Theoph-S4": (
        [0.0, 0.35, 0.60, 1.07, 2.13, 3.50, 5.02, 7.02, 9.02, 11.98, 24.65],
        [0.00, 1.89, 4.60, 8.60, 8.38, 7.54, 6.88, 5.78, 5.33, 4.19, 1.15],
    ),
    "Theoph-S5": (
        [0.0, 0.30, 0.52, 1.00, 2.02, 3.50, 5.02, 7.02, 9.10, 12.00, 24.35],
        [0.00, 2.02, 5.63, 11.40, 9.33, 8.74, 7.56, 7.09, 5.90, 4.37, 1.57],
    ),
    "Theoph-S6": (
        [0.0, 0.27, 0.58, 1.15, 2.03, 3.57, 5.00, 7.00, 9.22, 12.10, 23.85],
        [0.00, 1.29, 3.08, 6.44, 6.32, 5.53, 4.94, 4.02, 3.46, 2.78, 0.92],
    ),
}

INDOMETH_T: list[float] = [0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
INDOMETH_SUBJECTS: dict[str, list[float]] = {
    "Indometh-S1": [1.50, 0.94, 0.78, 0.48, 0.37, 0.19, 0.12, 0.11, 0.08, 0.07, 0.05],
    "Indometh-S2": [2.03, 1.63, 0.71, 0.70, 0.64, 0.36, 0.32, 0.20, 0.25, 0.12, 0.08],
    "Indometh-S3": [2.72, 1.49, 1.16, 0.80, 0.80, 0.39, 0.22, 0.12, 0.11, 0.08, 0.08],
    "Indometh-S4": [1.85, 1.39, 1.02, 0.89, 0.59, 0.40, 0.16, 0.11, 0.10, 0.07, 0.07],
    "Indometh-S5": [2.05, 1.04, 0.81, 0.39, 0.30, 0.23, 0.13, 0.11, 0.08, 0.10, 0.06],
    "Indometh-S6": [2.31, 1.44, 1.03, 0.84, 0.64, 0.42, 0.24, 0.17, 0.13, 0.10, 0.09],
}


def pk_cases() -> Iterator[tuple[str, list[float], list[float], str]]:
    """Yield ``(name, t, y, expected_object)`` for every real PK subject."""
    for name, (t_v, y_v) in THEOPH_SUBJECTS.items():
        yield name, t_v, y_v, "Pulse"
    for name, y_v in INDOMETH_SUBJECTS.items():
        yield name, INDOMETH_T, y_v, "BiExponential"


__all__ = [
    "INDOMETH_SUBJECTS",
    "INDOMETH_T",
    "THEOPH_SUBJECTS",
    "pk_cases",
]
