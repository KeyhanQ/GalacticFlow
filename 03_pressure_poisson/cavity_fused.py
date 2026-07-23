import numpy as np
import matplotlib.pyplot as plt

L = 2
nx, ny = 31, 31
dx, dy = L / (nx - 1), L / (ny - 1)

x = np.linspace(0, L, nx)
y = np.linspace(0, L, ny)

nu = 0.1
rho = 1.0
dt = 0.01
nt = 500
nit = 100

# initial conditions
u = np.zeros([nx, ny])
v = np.zeros([nx, ny])
p = np.zeros([nx, ny])
u[:, -1] = 1  # lid velocity

# Advance in time
for n in range(1, nt):
    # pressure equation source term
    b = np.zeros([nx, ny])
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            b[i, j] = ((rho/dt)*(((u[i+1,j] - u[i-1,j])/(2*dx)) + (v[i,j+1] - v[i, j-1])/(2*dy))
                        - rho * (((u[i+1,j] - u[i-1,j])/(2*dx))**2 +
                            2*((u[i,j+1] - u[i,j-1])/(2*dy)) * ((v[i+1,j]-v[i-1,j])/(2*dx)) +
                            ((v[i,j+1] - v[i,j-1])/(2*dy))**2))
    # jacobi iteration
    for m in range(nit):
        pm = p.copy()
        for j in range(1, ny-1):
            for i in range(1, nx-1):
                p[i,j] = (((pm[i+1,j] + pm[i-1,j]) * dy**2 +
                           (pm[i,j+1] + pm[i,j-1]) * dx**2) / (2 * (dx**2 + dy**2)) -
                           b[i,j] * dx**2 * dy**2 / (2 * (dx**2 + dy**2)))

        # pressure boundary conditions
        p[0, :] = p[1, :]      # dp/dx = 0 at x = 0
        p[-1, :] = p[-2, :]    # dp/dx = 0 at x = L
        p[:, 0] = p[:, 1]      # dp/dy = 0 at y = 0
        p[:, -1] = 0           # p = 0 at y = L (lid)
                
    un = u.copy()
    vn = v.copy()
    # update the solution points
    for j in range(1, ny-1):
        for i in range(1, nx-1):
            u[i,j] = (un[i,j] - 
                      un[i,j] * dt / dx * (un[i,j] - un[i-1,j]) -
                      vn[i,j] * dt / dy * (un[i,j] - un[i,j-1]) -
                      dt / (2 * rho * dx) * (p[i+1,j] - p[i-1,j]) +
                      nu * (dt / dx**2 * (un[i+1,j] - 2 * un[i,j] + un[i-1,j]) +
                            dt / dy**2 * (un[i,j+1] - 2 * un[i,j] + un[i,j-1])))
            
            v[i,j] = (vn[i,j] - 
                      un[i,j] * dt / dx * (vn[i,j] - vn[i-1,j]) -
                      vn[i,j] * dt / dy * (vn[i,j] - vn[i,j-1]) -
                      dt / (2 * rho * dy) * (p[i,j+1] - p[i,j-1]) +
                      nu * (dt / dx**2 * (vn[i+1,j] - 2 * vn[i,j] + vn[i-1,j]) +
                            dt / dy**2 * (vn[i,j+1] - 2 * vn[i,j] + vn[i,j-1])))
            

# ----------------- plot -----------------
X, Y = np.meshgrid(x, y, indexing='ij')

fig, ax = plt.subplots(figsize=(7, 7))
contour = ax.contourf(X, Y, p, cmap='viridis', levels=30)
fig.colorbar(contour, ax=ax, label='pressure p')
ax.quiver(X[::2, ::2], Y[::2, ::2], u[::2, ::2], v[::2, ::2], color='white')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('Pressure Field - Lid-Driven Cavity Flow')
ax.set_aspect('equal')

# velocity plot: speed as background color, streamlines to show flow pattern
speed = np.sqrt(u**2 + v**2)

fig2, ax2 = plt.subplots(figsize=(7, 7))
strm = ax2.streamplot(x, y, u.T, v.T, color=speed.T, cmap='viridis', density=1.5)
fig2.colorbar(strm.lines, ax=ax2, label='speed |u|')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_title('Velocity Field - Lid-Driven Cavity Flow')
ax2.set_aspect('equal')
ax2.set_xlim(0, L)
ax2.set_ylim(0, L)

plt.show()
