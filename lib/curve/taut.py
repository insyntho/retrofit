"""The Stage-I view of a curve: the string and its ride, and nothing that remembers the dots.

Owner, 2026-12-09, verbatim:

> once you have the string, ignore the dots and whatever. you only have the wavy bendy path

``TautString`` is that rule made structural. It is built from a ``Curve`` *after* the string
exists, and it carries only things that are functions of the string itself: its geometry, its
control polygon (the string's own skeleton), and the ride on it. It holds no trace, no noise
``sigma``, no residuals, no gaps, no pin counts and no replicate corridors. Every Stage-I reader
(``read_string_shape``, the MoE features, the heat strip) takes a ``TautString``, so the dots
are not reachable from inside Stage I and cannot leak back in.

``sigma`` is allowed in exactly one place: ``build_string`` uses it to decide which pins the
string can resolve. After that it is gone.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from lib.curve.ride import Ride
from lib.types import FloatArray

if TYPE_CHECKING:
    from lib.curve.builder import Curve

# Names that would let the dots back in. The separation test asserts none of these is a field.
DOT_DERIVED_NAMES: frozenset[str] = frozenset(
    {
        "trace",
        "noise",
        "rmse",
        "residual",
        "max_residual",
        "gap",
        "max_gap",
        "sample_time",
        "sample_height",
        "sample_progress",
        "corridor_low",
        "corridor_high",
        "rounding_error",
        "dropped_count",
        "ceiling_violation",
    }
)


@dataclass(frozen=True, slots=True)
class TautString:
    """The string, its ride, and the pulled-taut coordinate. No dots."""

    banking: float
    # The string's own skeleton: the abscissae of its control polygon (normalized time). The
    # string has exactly this many degrees of freedom; it is a property of the spline, not of
    # how many dots were measured.
    control_time: FloatArray

    length: float
    distance: FloatArray
    progress: FloatArray
    time: FloatArray
    height: FloatArray
    tangent_x: FloatArray
    tangent_y: FloatArray
    slope: FloatArray
    heading: FloatArray
    bend: FloatArray
    inflections: tuple[float, ...]

    ride: Ride

    phase_area: float
    log_curve: FloatArray
    log_rate: FloatArray
    signature: dict[str, float]

    @property
    def control_count(self) -> int:
        """Degrees of freedom of the string (control points of the cubic B-spline)."""
        return int(self.control_time.size)

    def controls_in(self, tau_start: float, tau_end: float) -> int:
        """How many of the string's own control points sit inside ``[tau_start, tau_end]``."""
        lo, hi = min(tau_start, tau_end), max(tau_start, tau_end)
        mask = (self.control_time >= lo - 1e-9) & (self.control_time <= hi + 1e-9)
        return int(mask.sum())

    @classmethod
    def from_curve(cls, curve: "Curve") -> "TautString":
        """Strip a ``Curve`` down to the string. Everything dot-derived stays behind."""
        return cls(
            banking=curve.banking,
            control_time=curve.control_time,
            length=curve.length,
            distance=curve.distance,
            progress=curve.progress,
            time=curve.time,
            height=curve.height,
            tangent_x=curve.tangent_x,
            tangent_y=curve.tangent_y,
            slope=curve.slope,
            heading=curve.heading,
            bend=curve.bend,
            inflections=curve.inflections,
            ride=curve.ride,
            phase_area=curve.phase_area,
            log_curve=curve.log_curve,
            log_rate=curve.log_rate,
            signature=curve.signature,
        )


def as_taut(source: "TautString | Curve") -> TautString:
    """Stage-I entry point: accept a ``Curve`` for convenience, hand back only the string."""
    if isinstance(source, TautString):
        return source
    return TautString.from_curve(source)


__all__ = ["DOT_DERIVED_NAMES", "TautString", "as_taut"]
