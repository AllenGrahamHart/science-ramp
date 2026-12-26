"""Forecast model: a ring of sites on a latitude circle.

The state is a NumPy array x of length n; x[i] is the value at site i, and site i's neighbours
are sites i - 1 and i + 1, taken modulo n. One call of step() advances the state by 6 hours.
"""

import numpy as np

FORCING = 8.0
DT = 0.05  # model time units per step


def tendency(x):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + FORCING


def step(x):
    """One fourth-order Runge-Kutta step of length DT."""
    k1 = tendency(x)
    k2 = tendency(x + 0.5 * DT * k1)
    k3 = tendency(x + 0.5 * DT * k2)
    k4 = tendency(x + DT * k3)
    return x + DT / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
