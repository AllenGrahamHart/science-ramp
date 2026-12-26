"""Stencil of our explicit scheme for u_t + a u_x = 0 (a > 0) on a uniform periodic grid.

One time step is

    u_new[j] = sum over k of weights(nu)[k] * u_old[j + k]

with j + k taken modulo the number of grid points and nu = a * dt / dx the Courant number.
"""


def weights(nu):
    s = nu * (0.291 + (-0.105) * nu + (-0.025) * nu**2)
    return {
        -2: -s,
        -1: nu / 2 + nu**2 / 2 + 3 * s,
        0: 1 - nu**2 - 3 * s,
        1: -nu / 2 + nu**2 / 2 + s,
    }
