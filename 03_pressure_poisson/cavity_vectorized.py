import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.ghia_1982 import compare_and_plot  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# -------------------------------------------------
# Problem setup
# -------------------------------------------------
L = 1.0
nx = ny = 81

dx = L / (nx - 1)
dy = L / (ny - 1)

x = np.linspace(0.0, L, nx)
y = np.linspace(0.0, L, ny)

rho = 1.0
nu = 0.01
lid_velocity = 1.0

dt = 0.20 * min(
    dx / lid_velocity,
    0.5 / (nu * (1.0 / dx**2 + 1.0 / dy**2))
)
print(f"Time step dt = {dt:.4f}")
max_steps = 10000

max_pressure_iterations = 500
pressure_tolerance = 1e-5
velocity_tolerance = 1e-6

# -------------------------------------------------
# Initial conditions
# -------------------------------------------------
u = np.zeros((nx, ny))
v = np.zeros((nx, ny))
p = np.zeros((nx, ny))

u[:, -1] = lid_velocity

# -------------------------------------------------
# Time advancement
# -------------------------------------------------
for n in range(1, max_steps + 1):

    un = u.copy()
    vn = v.copy()

    # -------------------------------------------------
    # 1. Predictor step
    # -------------------------------------------------
    us = un.copy()
    vs = vn.copy()

    us[1:-1, 1:-1] = (
        un[1:-1, 1:-1]
        - un[1:-1, 1:-1]
        * dt / dx
        * (un[1:-1, 1:-1] - un[:-2, 1:-1])
        - vn[1:-1, 1:-1]
        * dt / dy
        * (un[1:-1, 1:-1] - un[1:-1, :-2])
        + nu * dt / dx**2
        * (
            un[2:, 1:-1]
            - 2.0 * un[1:-1, 1:-1]
            + un[:-2, 1:-1]
        )
        + nu * dt / dy**2
        * (
            un[1:-1, 2:]
            - 2.0 * un[1:-1, 1:-1]
            + un[1:-1, :-2]
        )
    )

    vs[1:-1, 1:-1] = (
        vn[1:-1, 1:-1]
        - un[1:-1, 1:-1]
        * dt / dx
        * (vn[1:-1, 1:-1] - vn[:-2, 1:-1])
        - vn[1:-1, 1:-1]
        * dt / dy
        * (vn[1:-1, 1:-1] - vn[1:-1, :-2])
        + nu * dt / dx**2
        * (
            vn[2:, 1:-1]
            - 2.0 * vn[1:-1, 1:-1]
            + vn[:-2, 1:-1]
        )
        + nu * dt / dy**2
        * (
            vn[1:-1, 2:]
            - 2.0 * vn[1:-1, 1:-1]
            + vn[1:-1, :-2]
        )
    )

    # Predictor boundary conditions
    us[0, :] = 0.0
    us[-1, :] = 0.0
    us[:, 0] = 0.0
    us[:, -1] = lid_velocity

    vs[0, :] = 0.0
    vs[-1, :] = 0.0
    vs[:, 0] = 0.0
    vs[:, -1] = 0.0

    # -------------------------------------------------
    # 2. Pressure Poisson source
    #
    # Backward-difference divergence
    # -------------------------------------------------
    b = np.zeros_like(p)

    b[1:-1, 1:-1] = rho / dt * (
        (us[1:-1, 1:-1] - us[:-2, 1:-1]) / dx
        + (vs[1:-1, 1:-1] - vs[1:-1, :-2]) / dy
    )

    # -------------------------------------------------
    # 3. Pressure Poisson equation using Jacobi
    # -------------------------------------------------
    pressure_residual = np.inf

    for iteration in range(max_pressure_iterations):

        pn = p.copy()

        p[1:-1, 1:-1] = (
            (
                (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dy**2
                + (pn[1:-1, 2:] + pn[1:-1, :-2]) * dx**2
            )
            / (2.0 * (dx**2 + dy**2))
            - b[1:-1, 1:-1]
            * dx**2 * dy**2
            / (2.0 * (dx**2 + dy**2))
        )

        # Pressure boundary conditions
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, 0] = p[:, 1]
        p[:, -1] = 0.0

        # Pressure equation residual
        laplacian_p = (
            (
                p[2:, 1:-1]
                - 2.0 * p[1:-1, 1:-1]
                + p[:-2, 1:-1]
            ) / dx**2
            +
            (
                p[1:-1, 2:]
                - 2.0 * p[1:-1, 1:-1]
                + p[1:-1, :-2]
            ) / dy**2
        )

        pressure_residual = np.max(
            np.abs(laplacian_p - b[1:-1, 1:-1])
        )

        if pressure_residual < pressure_tolerance:
            break

    # -------------------------------------------------
    # 4. Velocity correction
    #
    # Forward-difference pressure gradient
    # -------------------------------------------------
    u[1:-1, 1:-1] = (
        us[1:-1, 1:-1]
        - dt / rho
        * (p[2:, 1:-1] - p[1:-1, 1:-1]) / dx
    )

    v[1:-1, 1:-1] = (
        vs[1:-1, 1:-1]
        - dt / rho
        * (p[1:-1, 2:] - p[1:-1, 1:-1]) / dy
    )

    # Corrected velocity boundary conditions
    u[0, :] = 0.0
    u[-1, :] = 0.0
    u[:, 0] = 0.0
    u[:, -1] = lid_velocity

    v[0, :] = 0.0
    v[-1, :] = 0.0
    v[:, 0] = 0.0
    v[:, -1] = 0.0

    # -------------------------------------------------
    # 5. Convergence monitoring
    # -------------------------------------------------
    velocity_residual = max(
        np.max(np.abs(u - un)),
        np.max(np.abs(v - vn))
    )

    # Consistent backward-difference divergence
    divergence = (
        (u[1:-1, 1:-1] - u[:-2, 1:-1]) / dx
        + (v[1:-1, 1:-1] - v[1:-1, :-2]) / dy
    )

    max_divergence = np.max(np.abs(divergence))

    # Exclude one additional layer near the boundaries
    core_divergence = divergence[1:-1, 1:-1]
    max_core_divergence = np.max(np.abs(core_divergence))

    if n % 100 == 0:
        print(
            f"step = {n:6d}, "
            f"time = {n * dt:8.4f}, "
            f"velocity residual = {velocity_residual:.3e}, "
            f"pressure residual = {pressure_residual:.3e}, "
            f"pressure iterations = {iteration + 1:3d}, "
            f"max divergence = {max_divergence:.3e}, "
            f"core divergence = {max_core_divergence:.3e}"
        )

    if velocity_residual < velocity_tolerance:
        print(
            f"\nSteady state reached at step {n}, "
            f"time = {n * dt:.4f}"
        )
        break

else:
    print("\nMaximum number of time steps reached.")

# -------------------------------------------------
# Final diagnostics
# -------------------------------------------------
divergence = (
    (u[1:-1, 1:-1] - u[:-2, 1:-1]) / dx
    + (v[1:-1, 1:-1] - v[1:-1, :-2]) / dy
)

core_divergence = divergence[1:-1, 1:-1]

print(f"Final maximum |div(u)| = {np.max(np.abs(divergence)):.3e}")
print(
    f"Final maximum core |div(u)| = "
    f"{np.max(np.abs(core_divergence)):.3e}"
)
print(f"Final pressure residual = {pressure_residual:.3e}")

Re = lid_velocity * L / nu
print(f"Reynolds number = {Re:.1f}")

# -------------------------------------------------
# Pressure and velocity plots
# -------------------------------------------------
X, Y = np.meshgrid(x, y, indexing="ij")
speed = np.sqrt(u**2 + v**2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

pressure_plot = ax[0].contourf(
    X,
    Y,
    p,
    levels=30,
    cmap="RdBu_r"
)
fig.colorbar(pressure_plot, ax=ax[0], label="p")
ax[0].set_title("Pressure field")

velocity_plot = ax[1].contourf(
    X,
    Y,
    speed,
    levels=30,
    cmap="viridis"
)

ax[1].streamplot(
    x,
    y,
    u.T,
    v.T,
    color="white",
    density=1.2,
    linewidth=0.7
)

fig.colorbar(
    velocity_plot,
    ax=ax[1],
    label=r"$|\mathbf{u}|$"
)

ax[1].set_title("Velocity magnitude and streamlines")

for axis in ax:
    axis.set(
        xlabel="x",
        ylabel="y",
        xlim=(0.0, L),
        ylim=(0.0, L)
    )
    axis.set_aspect("equal")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "cavity_vectorized.png", dpi=150)
plt.show()

# -------------------------------------------------
# Centerline velocity profiles, vs. Ghia et al. (1982)
# -------------------------------------------------
i_mid = nx // 2
j_mid = ny // 2

compare_and_plot(
    u[i_mid, :], y, v[:, j_mid], x, Re,
    savepath=FIGURES_DIR / "centerline_velocities_vectorized.png"
)
plt.show()