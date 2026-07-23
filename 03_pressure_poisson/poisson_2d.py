from numpy import linspace, zeros, meshgrid, zeros_like
from matplotlib import pyplot as plt

Lx, Ly = 1, 2
nx, ny = 31 , 31
dx, dy = Lx/(nx-1), Ly/(ny-1)
x = linspace(0, Lx, nx)
y = linspace(0, Ly, ny)

nit_values = [ 50, 1000 ]  # Different numbers of iterations to compare

def solve_poisson(nit):
    # Initial/boundary conditions
    p = zeros([nx,ny])
    b = zeros_like(p)
    i, j = int((Lx/4)/dx + 1), int((Ly/4)/dy + 1)
    b[i,j] = 100
    i, j = int((Lx*3/4)/dx + 1), int((Ly*3/4)/dy + 1)
    b[i,j] = -100

    # Jacobi iteration
    for n in range(nit):
        pn = p.copy()
        for j in range(1, ny-1):
            for i in range(1, nx-1):
                # Update the solution points
                p[i,j] = ((dy*dy)*(pn[i+1,j] + pn[i-1,j])
                        + (dx*dx)*(pn[i,j+1] + pn[i,j-1])
                        - (dx*dx)*(dy*dy)*b[i,j]) \
                        / (2*(dx*dx + dy*dy))
    return p

X, Y = meshgrid(x, y, indexing='ij')

fig = plt.figure(figsize=(15, 5))
for k, nit in enumerate(nit_values):
    p = solve_poisson(nit)
    ax = fig.add_subplot(1, len(nit_values), k+1, projection='3d')
    ax.plot_surface(X, Y, p, cmap='viridis')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('p')
    ax.set_title(f'nit = {nit}')
    ax.view_init(elev=30, azim=-120)

fig.suptitle('2D Poisson Equation - Jacobi Iteration Comparison')
plt.tight_layout()
plt.show()
