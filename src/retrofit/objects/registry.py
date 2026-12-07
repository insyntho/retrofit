"""Default starter catalog of pure-math Objects."""

from retrofit.objects.base import Object
from retrofit.objects.basic import BiExponential, Exponential, Linear, Log, Sqrt
from retrofit.objects.coupled import DampedWave, Pulse
from retrofit.objects.nonlinear import Hill, Logistic, MichaelisMenten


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
