# GalacticFlow

*A practical, from-scratch introduction to computational fluid dynamics and
pressure-correction (projection) methods.*

Built up in Python, one term of the Navier–Stokes equations at a time — from
the conservation laws to a lid-driven-cavity solver validated against
published benchmark data. No CFD framework, no solver black boxes: every
script here is plain NumPy, meant to be read on its own.

![Lid-driven cavity flow: pressure field (left) and velocity magnitude with streamlines (right), from the staggered-grid solver](assets/cavity_flow_preview.png)

## Structure

The project builds up in stages, each folder a self-contained, runnable step
— read them in order for a build-up from a single 1-D term to a validated
2-D incompressible solver. Nothing here is a library to import; each script
is meant to be opened and read on its own.

| Path | Stage | What's in it |
| --- | --- | --- |
| `01_one_dimensional/` | One Term at a Time | Three 1-D solvers (advection, heat, Burgers), one term of the momentum equation at a time |
| `02_two_dimensional/` | Two Velocities, One Grid | The same three terms extended to 2-D, plus a diffusion solver |
| `03_pressure_poisson/` | Pressure–Velocity Coupling | Jacobi demos for the Laplace/Poisson equation, and the lid-driven-cavity solver's evolution from a naive nested-loop implementation to a vectorized, collocated grid |
| `04_cavity_solver/` | Hands-On: A Python Projection Solver | The final solver: Chorin's projection method on a staggered (MAC) grid |
| `benchmarks/` | Collocated vs. Staggered Grids | The Ghia, Ghia & Shin (1982) lid-driven-cavity benchmark data, used to validate the cavity solvers above |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+, numpy, and matplotlib — nothing else.

## Running a script

Every script is self-contained; run it directly from the repo root:

```bash
python3 01_one_dimensional/heat_1d.py
python3 02_two_dimensional/burgers_2d.py
python3 03_pressure_poisson/cavity_vectorized.py
python3 04_cavity_solver/cavity.py
```

Each run prints its convergence stats to the terminal and saves its plots
to `figures/` (created automatically on first run; not tracked in git).

## Validation

`04_cavity_solver/cavity.py` and `03_pressure_poisson/cavity_vectorized.py`
both finish by comparing their lid-driven-cavity solution against the Ghia,
Ghia & Shin (1982) benchmark (`benchmarks/ghia_1982.py`) — printing L2/max
error norms and plotting centerline velocity profiles against the published
values.

![Centerline velocity profiles compared against Ghia et al. (1982) at Re = 100](assets/validation_re100.png)

At Re = 100, the staggered-grid solver matches the published profiles to
within:

| Profile | L2 error | max error |
| --- | --- | --- |
| u, vertical centerline | 4.7834e-02 | 1.0233e-01 |
| v, horizontal centerline | 6.3105e-02 | 9.6927e-02 |

## Status
Actively extending beyond the cavity solver — more flow cases in progress.

## License

MIT — see [LICENSE](LICENSE).
