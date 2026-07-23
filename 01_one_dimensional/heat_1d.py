import numpy as np
import matplotlib.pyplot as plt

L = 2
nx = 21
dx = L / (nx - 1)
x = np.linspace(0, L, nx)

nt = [10, 25]
dt = 0.01

nu = 0.1 # diffusivity

# Define the initial conditions
u = np.ones(nx)
for i in range(nx):
    if 0.5 <= x[i] <= 1:
        u[i] = 2
    else:
        u[i] = 1

# Advance in time
for n in range(max(nt)+1):

    un = u.copy()
    for i in range(1, nx-1):
        u[i] = un[i] + nu * dt / dx**2 * (un[i+1] - 2*un[i] + un[i-1])

    if n in nt:
        plt.plot(x , u , label = f'n = {n}, t = {n*dt:.3f}')

# Plot the solution
plt.xlabel('x')
plt.ylabel('u')
plt.title('Heat Equation')
plt.legend()
plt.show()