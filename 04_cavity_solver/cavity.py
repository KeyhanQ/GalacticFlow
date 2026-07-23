import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.ghia_1982 import compare_and_plot  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

N = 40
L = 1.0
rho = 1.0
nu = 0.01 # Kinematic viscosity -> Re = 100.0

U_lid = 1.0 # Lid velocity
dt = 0.002 # [s] Time step
nsteps = 4000
n_poisson = 200 # Jacobi sweeps per pressure solve

h = L / N  # uniform grid spacing

# Staggered grid: u on vertical faces, v on horizontal faces, p at cell centers
# p : (N, N) , u : (N, N+1) , v : (N+1, N)

u = np.zeros((N, N+1))
v = np.zeros((N+1, N))
p = np.zeros((N, N))

def pad_u(u):
    # u sits half a cell above/below the bottom/top walls, never exactly
    # on them, so a ghost row is added at each. The ghost value is set
    # so the ghost/first-real-row AVERAGE lands exactly on the wall
    # velocity: (u0 + (-u0))/2 = 0 at the bottom, and reflecting about
    # U_lid instead of 0 gives (u_-1 + (2*U_lid - u_-1))/2 = U_lid at
    # the top. That average is what the centred y-derivatives in the
    # predictor actually see, so this is how the no-slip / moving-lid
    # boundary condition enters without ever storing a point on a wall.
    up = np.empty((N+2, N+1))
    up[1:-1, :] = u
    up[0, :] = -u[0, :]  # bottom wall: reflect to average 0
    up[-1, :] = 2*U_lid - u[-1, :] # top wall: reflect about U_lid
    return up

def pad_v(v):
    # Same idea as pad_u, rotated: v sits half a cell to the left/right
    # of the side walls, so negating the first real column makes the
    # ghost/real average land exactly on v_wall = 0 at each wall.
    vp = np.empty((N+1, N+2))
    vp[:, 1:-1] = v
    vp[:, 0] = -v[:, 0]  # left wall: reflect to average 0
    vp[:, -1] = -v[:, -1] # right wall: same, other side
    return vp

def divergence (u, v):
    return (u[:, 1:] - u[:, :-1] + v[1:, :] - v[:-1, :]) / h

def predictor(u,v):
    up = pad_u(u)
    vp = pad_v(v)

    # --- u* on interior vertical faces (i = 1..N-1) ---
    lap_u = (up[1:-1, 2:] + up [1:-1, :-2] + up[2:, 1:-1] + up[:-2, 1:-1] - 4*up[1:-1, 1:-1]) / h ** 2
    dudx = (up[1:-1, 2:] - up[1:-1 , :-2]) / (2 * h)
    dudy = (up[2:, 1:-1] - up[:-2, 1:-1]) / (2 * h)

    v_at_u = 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])
    conv_u = up[1:-1, 1:-1] * dudx + v_at_u * dudy
    u_star = u.copy()
    u_star[:, 1:-1] = u[:, 1:-1] + dt * (-conv_u + nu * lap_u)

    # --- v* on interior horizontal faces (j = 1..N-1) ---
    lap_v = (vp[2:, 1:-1] + vp[:-2, 1:-1] + vp[1:-1, 2:] + vp[1:-1, :-2] - 4*vp[1:-1, 1:-1]) / h ** 2
    dvdx = (vp[2:, 1:-1] - vp[:-2, 1:-1]) / (2 * h)
    dvdy = (vp[1:-1, 2:] - vp[1:-1, :-2]) / (2 * h)

    u_at_v = 0.25 * (u[:-1, :-1] + u[:-1, 1:] + u[1:, :-1] + u[1:, 1:])
    conv_v = u_at_v * dvdx + vp[1:-1, 1:-1] * dvdy
    v_star = v.copy()
    v_star[1:-1, :] = v[1:-1, :] + dt * (-conv_v + nu * lap_v)

    return u_star, v_star

def pressure_poisson(p, rhs) :
     """Solve lap(p) = rhs with Jacobi + Neumann (dp/dn = 0) walls.
     Mirror ghost cells implement the zero-gradient condition, matching
     the fact that wall-normal velocities are fixed (never
     corrected)."""

     for _ in range(n_poisson):
         pp = np.pad(p, 1, mode='edge')  # ghost cells for Neumann BCs
         p = 0.25 * (pp[2:, 1:-1] + pp[:-2, 1:-1] + pp[1:-1, 2:] + pp[1:-1, :-2] - h**2 * rhs)
         p = p - np.mean(p)  # remove nullspace (constant offset)

     return p

# ----------------- time loop -----------------
for step in range(nsteps):
    # --- predictor step ---
    u_star, v_star = predictor(u, v)

    # --- pressure solve ---
    rhs = rho * divergence(u_star, v_star) / dt
    p = pressure_poisson(p, rhs)

    # --- corrector step ---
    u = u_star.copy()
    v = v_star.copy()
    u[:, 1:-1] -= dt / rho * (p[:, 1:] - p[:, :-1]) / h
    v[1:-1, :] -= dt / rho * (p[1:, :] - p[:-1, :]) / h

    if step % 400 == 0 or step == nsteps - 1:
        div_before = np.abs(divergence(u_star, v_star)).max()
        div_after = np.abs(divergence(u, v)).max()
        print(f"Step {step}: max div before = {div_before:.3e}, after = {div_after:.3e}")

# ----------------- plot -----------------
# interpolate face velocities to cell centres for plotting
uc = 0.5 * (u[:, :-1] + u[:, 1:])
vc = 0.5 * (v[:-1, :] + v[1:, :])
xc = (np.arange(N) + 0.5) * h
X, Y = np.meshgrid(xc, xc)
speed = np.sqrt(uc**2 + vc**2)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
c0 = ax[0].contourf(X, Y, p, 30, cmap="RdBu_r")
fig.colorbar(c0, ax=ax[0], label="p")
ax[0].set_title("Pressure field")
c1 = ax[1].contourf(X, Y, speed, 30, cmap="viridis")
ax[1].streamplot(X, Y, uc, vc, color="w", density=1.2, linewidth=0.7)
fig.colorbar(c1, ax=ax[1], label="|u|")
ax[1].set_title("Velocity magnitude + streamlines")
for a in ax:
    a.set_aspect("equal")
    a.set_xlabel("x")
    a.set_ylabel("y")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "cavity_staggered_re100.png", dpi=150)
plt.show()

# ----------------- centerline velocity profiles vs. Ghia et al. (1982) -----------------
# N is even, so face index N//2 sits exactly at x = 0.5 (for u) and
# y = 0.5 (for v) -- no interpolation needed to land on the centerline.
Re = U_lid * L / nu
u_centerline = u[:, N // 2]   # u(y) at x = 0.5
v_centerline = v[N // 2, :]   # v(x) at y = 0.5

compare_and_plot(
    u_centerline, xc, v_centerline, xc, Re,
    savepath=FIGURES_DIR / "centerline_velocities_staggered_re100.png"
)
plt.show()