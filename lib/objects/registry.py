"""Default starter catalog of pure-math Objects."""

from lib.objects.base import Object
from lib.objects.basic import BiExponential, Exponential, Linear, Log, Sqrt
from lib.objects.coupled import DampedWave, Pulse
from lib.objects.nonlinear import Hill, Logistic, MichaelisMenten


def default_objects() -> tuple[Object, ...]:
    """Return the default starter collection of 10 pure-math Objects."""
    return (
        Linear(),
        Exponential(),
        BiExponential(),
        MichaelisMenten(),
        Logistic(),
        Hill(),
        Sqrt(),
        Log(),
        Pulse(),
        DampedWave(),
    )
