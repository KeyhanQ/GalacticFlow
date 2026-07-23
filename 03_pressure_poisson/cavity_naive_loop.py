from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

L = 2
nx, ny = 41, 41
dx, dy = L / (nx - 1), L / (ny - 1)

x = np.linspace(0, L, nx)
y = np.linspace(0, L, ny)

nu = 0.01
rho = 1.0
dt = 0.002
nt = 200
nit = 200

# initial conditions
u = np.zeros([nx, ny])
v = np.zeros([nx, ny])
p = np.zeros([nx, ny])
u[:, -1] = 1  # lid velocity

# Advance in time
for n in range(1, nt):

    # ---- 1. predictor: intermediate velocity us, vs (no pressure term) ----
    us = u.copy()
    vs = v.copy()
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            us[i,j] = (u[i,j] -
                       u[i,j] * dt / dx * (u[i,j] - u[i-1,j]) -
                       v[i,j] * dt / dy * (u[i,j] - u[i,j-1]) +
                       nu * (dt / dx**2 * (u[i+1,j] - 2 * u[i,j] + u[i-1,j]) +
                             dt / dy**2 * (u[i,j+1] - 2 * u[i,j] + u[i,j-1])))

            vs[i,j] = (v[i,j] -
                       u[i,j] * dt / dx * (v[i,j] - v[i-1,j]) -
                       v[i,j] * dt / dy * (v[i,j] - v[i,j-1]) +
                       nu * (dt / dx**2 * (v[i+1,j] - 2 * v[i,j] + v[i-1,j]) +
                             dt / dy**2 * (v[i,j+1] - 2 * v[i,j] + v[i,j-1])))

    # ---- 2. pressure equation source term, built from us, vs (not u, v) ----
    b = np.zeros([nx, ny])
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            b[i, j] = (rho/dt) * (((us[i+1,j] - us[i-1,j])/(2*dx)) +
                                   (vs[i,j+1] - vs[i,j-1])/(2*dy))

    # jacobi iteration
    for m in range(nit):
        pm = p.copy()

        p[1:-1, 1:-1] = (((pm[2:, 1:-1] + pm[:-2, 1:-1]) * dy**2 +
                          (pm[1:-1, 2:] + pm[1:-1, :-2]) * dx**2) / (2 * (dx**2 + dy**2))
                         - b[1:-1, 1:-1] * dx**2 * dy**2 / (2 * (dx**2 + dy**2)))


        for j in range(1, ny-1):
            for i in range(1, nx-1):
                p[i,j] = (((pm[i+1,j] + pm[i-1,j]) * dy**2 +
                           (pm[i,j+1] + pm[i,j-1]) * dx**2) / (2 * (dx**2 + dy**2)) -
                           b[i,j] * dx**2 * dy**2 / (2 * (dx**2 + dy**2)))
                
        # pressure BCs (must be enforced every jacobi sweep)
        p[0, :]  = p[1, :]     # dp/dx = 0 at x=0
        p[-1, :] = p[-2, :]    # dp/dx = 0 at x=L
        p[:, 0]  = p[:, 1]     # dp/dy = 0 at y=0
        p[:, -1] = 0           # p = 0 at the lid (reference)

    # ---- 3. corrector: project us, vs onto divergence-free field ----
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            u[i,j] = us[i,j] - dt / (2 * rho * dx) * (p[i+1,j] - p[i-1,j])
            v[i,j] = vs[i,j] - dt / (2 * rho * dy) * (p[i,j+1] - p[i,j-1])

# ----------------- plot -----------------
X, Y = np.meshgrid(x, y, indexing="ij")
speed = np.sqrt(u**2 + v**2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

c0 = ax[0].contourf(X, Y, p, 30, cmap="RdBu_r")
fig.colorbar(c0, ax=ax[0], label="p")
ax[0].set_title("Pressure field")

c1 = ax[1].contourf(X, Y, speed, 30, cmap="viridis")
ax[1].streamplot(x, y, u.T, v.T, color="white",
                 density=1.2, linewidth=0.7)
fig.colorbar(c1, ax=ax[1], label=r"$|\mathbf{u}|$")
ax[1].set_title("Velocity magnitude + streamlines")

for a in ax:
    a.set(xlabel="x", ylabel="y", xlim=(0, L), ylim=(0, L))
    a.set_aspect("equal")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "cavity_naive_loop.png", dpi=150)
plt.show()