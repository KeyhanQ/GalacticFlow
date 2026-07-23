from numpy import linspace, empty, meshgrid
from matplotlib import pyplot as plt

Lx, Ly = 2, 2
nx, ny = 20, 20
dx, dy = Lx/(nx-1), Ly/(ny-1)
x = linspace(0, Lx, nx)
y = linspace(0, Ly, ny)

nt = [1, 10, 50, 100]
dt = 0.01

nu = 0.1  # Viscosity

# Initial/boundary conditions
u = empty([nx,ny]) # NOTE: Allocate an array of size N_x x N_y
v = empty([nx,ny]) # NOTE: Allocate an array of size N_x x N_y

for i in range(nx):
    for j in range(ny):
        if (0.5 <= x[i] <= 1) and (0.5 <= y[j] <= 1):
            u[i,j] = 2
            v[i,j] = 2
        else:
            u[i,j] = 1
            v[i,j] = 1

# Advance in time
snapshots = {}
for n in range(1, max(nt)+1):
    un = u.copy()
    vn = v.copy()
    # Update the solution points
    for i in range(1, nx-1):
        for j in range(1, ny-1):
            u[i,j] = un[i,j] \
                     - dt/dx*un[i,j]*(un[i,j] - un[i-1,j]) \
                     - dt/dy*vn[i,j]*(un[i,j] - un[i,j-1]) \
                     + nu*dt/dx**2*(un[i+1,j] - 2*un[i,j] + un[i-1,j]) \
                     + nu*dt/dy**2*(un[i,j+1] - 2*un[i,j] + un[i,j-1])
            v[i,j] = vn[i,j] \
                     - dt/dx*un[i,j]*(vn[i,j] - vn[i-1,j]) \
                     - dt/dy*vn[i,j]*(vn[i,j] - vn[i,j-1]) \
                     + nu*dt/dx**2*(vn[i+1,j] - 2*vn[i,j] + vn[i-1,j]) \
                     + nu*dt/dy**2*(vn[i,j+1] - 2*vn[i,j] + vn[i,j-1])

    if n in nt:
        snapshots[n] = u.copy()

X, Y = meshgrid(x, y)

fig = plt.figure(figsize=(5*len(nt), 5))
for idx, n in enumerate(nt):
    ax = fig.add_subplot(1, len(nt), idx+1, projection='3d')
    ax.plot_surface(X, Y, snapshots[n].T, cmap='viridis')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('u')
    ax.set_title(f't={n*dt:.2f}')

plt.tight_layout()
plt.show()