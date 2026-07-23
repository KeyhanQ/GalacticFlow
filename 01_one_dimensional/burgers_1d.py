import numpy as np
import matplotlib.pyplot as plt

L = 2*np.pi
nx = 40
dx = L / (nx - 1)
x = np.linspace(0, L, nx)

nt = 200
dt = 0.01

nu = 0.1 # viscosity

# Analytical solution (Cole-Hopf transform)
def analytical_u(x, t, nu):
    a = 4 * nu * (t + 1)
    e1 = np.exp(-(x - 4*t)**2 / a)
    e2 = np.exp(-(x - 4*t - 2*np.pi)**2 / a)
    phi = e1 + e2
    phi_prime = -(x - 4*t)/(2*nu*(t+1))*e1 - (x - 4*t - 2*np.pi)/(2*nu*(t+1))*e2
    return -2*nu*phi_prime/phi + 4

# Define the initial conditions (analytical solution at t=0)
u = analytical_u(x, 0, nu)

# Advance in time
for n in range(1, nt):
    un = u.copy()
    for i in range(1, nx-1):
        u[i] = (un[i] - un[i] * dt / dx * (un[i] - un[i-1]) +
                nu * dt / dx**2 * (un[i+1] - 2*un[i] + un[i-1]))
        
    # update the boundary conditions
    u[0] = un[0] - un[0]*dt/dx*(un[0]-un[-2]) + nu*dt/dx**2*(un[1]-2*un[0]+un[-2])
    u[-1] = u[0]

# Analytical solution at the final time
u_analytical = analytical_u(x, (nt - 1) * dt, nu)

# Plot the solution
plt.plot(x, u, marker='o', label='Numerical')
plt.plot(x, u_analytical, label='Analytical')
plt.xlabel('x')
plt.ylabel('u')
plt.title('1D Burgers Equation')
plt.legend()
plt.show()
