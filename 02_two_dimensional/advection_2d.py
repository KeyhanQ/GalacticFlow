from numpy import linspace, empty
from matplotlib import pyplot as plt

Lx, Ly = 2, 2
nx, ny = 20, 20
dx, dy = Lx/(nx-1), Ly/(ny-1)
x = linspace(0, Lx, nx)
y = linspace(0, Ly, ny)

nt = [2, 10, 50]
dt = 0.01
c = 1 # advection velocity

# Initial/boundary conditions
u = empty([nx,ny]) # NOTE: Allocate an array of size N_x x N_y

for i in range(nx):
    for j in range(ny):
        if (0.5 <= x[i] <= 1) and (0.5 <= y[j] <= 1):
            u[i,j] = 2
        else:
            u[i,j] = 1

# Advance in time
for n in range(1, max(nt)+1):
    un = u.copy()
    # Update the solution points
    for i in range(1, nx-1):
        for j in range(1, ny-1):
            u[i,j] = un[i,j] \
                     - c*dt/dx*(un[i,j] - un[i-1,j]) \
                     - c*dt/dy*(un[i,j] - un[i,j-1])

    if n in nt:
        plt.plot(x, u[:, int(ny/2)], label=f't={n*dt:.2f}')
            
plt.xlabel('x')
plt.ylabel('u')
plt.title('Advection Equation')
plt.legend()
plt.show()