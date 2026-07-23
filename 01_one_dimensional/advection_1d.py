import numpy as np
import matplotlib.pyplot as plt

L = 2
nx = 41
dx = L / (nx - 1)
x = np.linspace(0, L, nx)

nt = [1, 10, 25]
dt = 0.025
c = 1

def initial_conditions():
    u = np.ones(nx)
    # Convert the physical x-range into array indices and set that region to 2.
    u[int(0.5 / dx):int(1.0 / dx + 1)] = 2
    return u

u = initial_conditions()

plt.plot(x, u, 'k-', label='Initial condition')

for n in range(1, max(nt) + 1):
    un = u.copy()

    for i in range(1, nx):
        u[i] = un[i] - c * dt / dx * (un[i] - un[i - 1])

    if n in nt:
        plt.plot(x, u, label= f'n = {n}, t = {n*dt:.3f}')

plt.xlabel('x')
plt.ylabel('u')
plt.grid(True)
plt.legend(loc = 'best')
plt.show()