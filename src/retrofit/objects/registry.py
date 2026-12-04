"""Default starter catalog of pure-math Objects."""

from retrofit.objects.base import Object
from retrofit.objects.basic import BiExponential, Exponential, Linear, Log, Sqrt
from retrofit.objects.coupled import DampedWave, Pulse
from retrofit.objects.nonlinear import Gompertz, Hill, Logistic, MichaelisMenten


def default_objects() -> tuple[Object, ...]:
    """Return the default starter collection of 11 pure-math Objects."""
    return (
        Linear(),
        Exponential(),
        BiExponential(),
        MichaelisMenten(),
        Logistic(),
        Gompertz(),
        Hill(),
        Sqrt(),
        Log(),
        Pulse(),
        DampedWave(),
    )
