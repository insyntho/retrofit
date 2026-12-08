"""Default conference catalog of pure-math Objects."""

from lib.objects.base import Object
from lib.objects.basic import BiExponential, Exponential, Linear, Log, Sqrt
from lib.objects.coupled import Pulse
from lib.objects.nonlinear import Hill, Logistic


def default_objects() -> tuple[Object, ...]:
    """Return the trimmed conference catalog of 8 pure-math Objects."""
    return (
        Linear(),
        Exponential(),
        BiExponential(),
        Logistic(),
        Hill(),
        Sqrt(),
        Log(),
        Pulse(),
    )
