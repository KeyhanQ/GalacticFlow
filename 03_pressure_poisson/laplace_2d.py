from numpy import linspace, zeros, meshgrid
from matplotlib import pyplot as plt

Lx, Ly = 1, 2
nx, ny = 31 , 31
dx, dy = Lx/(nx-1), Ly/(ny-1)
x = linspace(0, Lx, nx)
y = linspace(0, Ly, ny)

nit = 1000

# initialize the solution grid
p = zeros([ny, nx])
p[-1,:] = y

# jacobi iteration
for n in range(nit):
    pn = p.copy()
    for i in range(1, ny-1):
        for j in range(1, nx-1):
            p[i,j] = ((dy**2*(pn[i+1,j] + pn[i-1,j]) +
                        dx**2*(pn[i,j+1] + pn[i,j-1])) \
                        / (2*(dx**2 + dy**2)))

    # update zero-gradient boundary conditions (every row/column, not just one)
    p[i, 0] = p[i, 1]   # dp/dx = 0 at x = 0
    p[i, -1] = p[i, -2] # dp/dx = 0 at x = Lx
    #p[0, :] = p[1, :]   # dp/dy = 0 at y = 0
    # top row (y = Ly) stays fixed at p = y, set once above

X, Y = meshgrid(x, y)

fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.plot_surface(X, Y, p, cmap='viridis')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('p')
ax.set_title('2D Laplace Equation')
ax.view_init(elev=30, azim=-120)
plt.show()
