"""
Ghia, Ghia & Shin (1982) lid-driven cavity benchmark data.

Ghia, U., Ghia, K.N., and Shin, C.T. (1982), "High-Re solutions for
incompressible flow using the Navier-Stokes equations and a multigrid
method", Journal of Computational Physics, 48, 387-411.

Table I:  u-velocity along the vertical line through the cavity's
          geometric center (x = 0.5), tabulated vs. y.
Table II: v-velocity along the horizontal line through the cavity's
          geometric center (y = 0.5), tabulated vs. x.

Both tables are reproduced in full for every Reynolds number the paper
reports: 100, 400, 1000, 3200, 5000, 7500, 10000. Values cross-checked
against two independently digitized transcriptions of the original
paper.

Known erratum in the original paper: the Re=400 entry at
(x, v) = (0.9063, -0.23827) breaks the otherwise-smooth v-profile and
is widely flagged as a likely misprint in Table II. It is kept here
exactly as published, since the point of this module is to reproduce
the paper, not to silently correct it.
"""

import numpy as np
import matplotlib.pyplot as plt

# y-locations of Table I (vertical centerline, x = 0.5)
Y = np.array([
    1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172,
    0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547,
    0.0000,
])

# x-locations of Table II (horizontal centerline, y = 0.5)
X = np.array([
    1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047,
    0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625,
    0.0000,
])

# Table I: u-velocity along the vertical centerline, one column per Re
_U = {
    100: np.array([
        1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332,
        -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434,
        -0.04775, -0.04192, -0.03717, 0.00000,
    ]),
    400: np.array([
        1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256,
        0.02135, -0.11477, -0.17119, -0.32726, -0.24299, -0.14612,
        -0.10338, -0.09266, -0.08186, 0.00000,
    ]),
    1000: np.array([
        1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719,
        0.05702, -0.06080, -0.10648, -0.27805, -0.38289, -0.29730,
        -0.22220, -0.20196, -0.18109, 0.00000,
    ]),
    3200: np.array([
        1.00000, 0.53236, 0.48296, 0.46547, 0.46101, 0.34682, 0.19791,
        0.07156, -0.04272, -0.86636, -0.24427, -0.34323, -0.41933,
        -0.37827, -0.35344, -0.32407, 0.00000,
    ]),
    5000: np.array([
        1.00000, 0.48223, 0.46120, 0.45992, 0.46036, 0.33556, 0.20087,
        0.08183, -0.03039, -0.07404, -0.22855, -0.33050, -0.40435,
        -0.43643, -0.42901, -0.41165, 0.00000,
    ]),
    7500: np.array([
        1.00000, 0.47244, 0.47048, 0.47323, 0.47167, 0.34228, 0.20591,
        0.08342, -0.03800, -0.07503, -0.23176, -0.32393, -0.38324,
        -0.43025, -0.43590, -0.43154, 0.00000,
    ]),
    10000: np.array([
        1.00000, 0.47221, 0.47783, 0.48070, 0.47804, 0.34635, 0.20673,
        0.08344, 0.03111, -0.07540, -0.23186, -0.32709, -0.38000,
        -0.41657, -0.42537, -0.42735, 0.00000,
    ]),
}

# Table II: v-velocity along the horizontal centerline, one column per Re
_V = {
    100: np.array([
        0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914,
        -0.22445, -0.24533, 0.05454, 0.17527, 0.17507, 0.16077,
        0.12317, 0.10890, 0.10091, 0.09233, 0.00000,
    ]),
    400: np.array([
        0.00000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827,
        -0.44993, -0.38598, 0.05186, 0.30174, 0.30203, 0.28124,
        0.22965, 0.20920, 0.19713, 0.18360, 0.00000,
    ]),
    1000: np.array([
        0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51500,
        -0.42665, -0.31966, 0.02526, 0.32235, 0.33075, 0.37095,
        0.32627, 0.30353, 0.29012, 0.27485, 0.00000,
    ]),
    3200: np.array([
        0.00000, -0.39017, -0.47425, -0.52357, -0.54053, -0.44307,
        -0.37401, -0.31184, 0.00999, 0.28188, 0.29030, 0.37119,
        0.42768, 0.41906, 0.40917, 0.39560, 0.00000,
    ]),
    5000: np.array([
        0.00000, -0.49774, -0.55069, -0.55408, -0.52876, -0.41442,
        -0.36214, -0.30018, 0.00945, 0.27280, 0.28066, 0.35368,
        0.42951, 0.43648, 0.43329, 0.42447, 0.00000,
    ]),
    7500: np.array([
        0.00000, -0.53858, -0.55216, -0.52347, -0.48590, -0.41050,
        -0.36213, -0.30448, 0.00824, 0.27348, 0.28117, 0.35060,
        0.41824, 0.43564, 0.44030, 0.43979, 0.00000,
    ]),
    10000: np.array([
        0.00000, -0.54302, -0.52987, -0.49099, -0.45863, -0.41496,
        -0.36737, -0.30719, 0.00831, 0.27224, 0.28003, 0.35070,
        0.41487, 0.43124, 0.43733, 0.43983, 0.00000,
    ]),
}


def available_reynolds_numbers():
    """Reynolds numbers this benchmark table has data for."""
    return sorted(_U)


def get_ghia_data(Re):
    """
    Return the Ghia et al. (1982) benchmark profiles for a given
    Reynolds number.

    Parameters
    ----------
    Re : int
        Reynolds number. Must be one of ``available_reynolds_numbers()``.

    Returns
    -------
    y, u, x, v : ndarray
        ``y``, ``u``: the 17 tabulated points of u-velocity along the
        vertical centerline (x = 0.5), Table I.
        ``x``, ``v``: the 17 tabulated points of v-velocity along the
        horizontal centerline (y = 0.5), Table II.
    """
    Re = int(round(Re))
    if Re not in _U:
        raise ValueError(
            f"No Ghia et al. (1982) data at Re={Re}. "
            f"Available Reynolds numbers: {available_reynolds_numbers()}"
        )
    return Y.copy(), _U[Re].copy(), X.copy(), _V[Re].copy()


def compare_and_plot(u_profile, y_coords, v_profile, x_coords, Re,
                      solver_label="This solver", savepath=None):
    """
    Plot a solver's centerline velocity profiles against Ghia et al.
    (1982) and print the L2/max error norms against the benchmark.

    Parameters
    ----------
    u_profile, y_coords : array_like
        u-velocity along the vertical centerline (x = 0.5) and the
        y-coordinates it was sampled at.
    v_profile, x_coords : array_like
        v-velocity along the horizontal centerline (y = 0.5) and the
        x-coordinates it was sampled at.
    Re : float
        Reynolds number of the run.
    solver_label : str
        Legend label for the solver's own curve.
    savepath : str or None
        If given, the figure is saved to this path.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes pair (2 panels: u vs y, v vs x).
    errors : dict or None
        ``{"u_L2", "u_max", "v_L2", "v_max"}`` if ``Re`` is in the Ghia
        table, else ``None`` (the solver's curves are still plotted;
        there's just nothing to compare against or print).
    """
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))

    ax[0].plot(u_profile, y_coords, linewidth=2, label=solver_label)
    ax[0].axvline(0.0, color="black", linewidth=0.8)
    ax[0].set(xlabel="u", ylabel="y", title="Vertical centerline: x = 0.50")
    ax[0].grid(True)

    ax[1].plot(x_coords, v_profile, linewidth=2, label=solver_label)
    ax[1].axhline(0.0, color="black", linewidth=0.8)
    ax[1].set(xlabel="x", ylabel="v", title="Horizontal centerline: y = 0.50")
    ax[1].grid(True)

    errors = None
    try:
        y_ghia, u_ghia, x_ghia, v_ghia = get_ghia_data(Re)
    except ValueError as exc:
        print(f"\n{exc}")
    else:
        marker_style = dict(
            marker="o", linestyle="none",
            markerfacecolor="none", markeredgecolor="black",
            markersize=6, label="Ghia et al. (1982)"
        )
        ax[0].plot(u_ghia, y_ghia, **marker_style)
        ax[0].legend()
        ax[1].plot(x_ghia, v_ghia, **marker_style)
        ax[1].legend()

        u_error = np.interp(y_ghia, y_coords, u_profile) - u_ghia
        v_error = np.interp(x_ghia, x_coords, v_profile) - v_ghia
        errors = {
            "u_L2": float(np.sqrt(np.mean(u_error**2))),
            "u_max": float(np.max(np.abs(u_error))),
            "v_L2": float(np.sqrt(np.mean(v_error**2))),
            "v_max": float(np.max(np.abs(v_error))),
        }
        print(f"\nComparison with Ghia et al. (1982) at Re = {Re:.0f}:")
        print(
            f"  u: L2 error = {errors['u_L2']:.4e}, "
            f"max |error| = {errors['u_max']:.4e}"
        )
        print(
            f"  v: L2 error = {errors['v_L2']:.4e}, "
            f"max |error| = {errors['v_max']:.4e}"
        )

    fig.tight_layout()
    if savepath is not None:
        fig.savefig(savepath, dpi=150)

    return fig, ax, errors
