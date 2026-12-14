# Electrostatic Numerical Simulation

Python-based computational modelling of electrostatic potentials, electric fields and capacitance in parallel-plate capacitors using finite differences and iterative relaxation.

<p align="center">
  <img src="contour(2).png" width="550" alt="Electrostatic potential distribution">
</p>

## Overview

This project investigates electrostatic systems through numerical solutions of Laplace's equation on a three-dimensional Cartesian grid.

The simulation explores the influence of capacitor geometry, plate separation and localized electrostatic perturbations on the spatial distribution of the electric potential and the estimated capacitance.

The implementation provides an accessible numerical approach to solving partial differential equations and investigating classical electrostatic systems.

## Features

- Three-dimensional electrostatic modelling.
- Finite difference discretization.
- Iterative Jacobi relaxation.
- Configurable capacitor geometry.
- Fixed-potential boundary conditions at the capacitor plates.
- Neumann boundary conditions at the simulation domain boundaries.
- Optional localized fixed-potential perturbation.
- Numerical calculation of electric fields.
- Electrostatic energy and capacitance estimation.
- Parametric analysis of plate separation.
- Scientific visualization using Matplotlib.
- Adjustable grid resolution and iteration count.
- Numerical acceleration using Numba.

## Physical model

### Electrostatic potential

In charge-free regions, the electrostatic potential satisfies Laplace's equation:

$$
\nabla^2 V = 0
$$

The simulation discretizes the equation on a uniform three-dimensional Cartesian grid.

The potential at each interior grid point is iteratively approximated using the six nearest neighboring grid points.

### Electric field

The electric field is obtained from the negative gradient of the electrostatic potential:

$$
\mathbf{E} = -\nabla V
$$

### Electrostatic energy

The electrostatic energy density in vacuum is:

$$
u = \frac{1}{2}\varepsilon_0 |\mathbf{E}|^2
$$

The stored electrostatic energy can be estimated by numerical integration:

$$
U = \int_{\Omega} u \, d^3r
$$

For an uncharged capacitor with a prescribed potential difference, the energy-based capacitance relation is:

$$
C = \frac{2U}{(\Delta V)^2}
$$

The implementation integrates the energy over the region between the plates, providing an approximate capacitance estimate.

### Analytical reference

For ideal parallel plates with negligible fringing fields, the capacitance is:

$$
C = \frac{\varepsilon_0 A}{d}
$$

where:

- A is the surface area of each plate.
- d is the separation between the plates.
- Vacuum permittivity is represented by epsilon zero.

This expression provides a useful reference for assessing numerical results in the parallel-plate approximation.

## Example results

### Electrostatic potential distribution

<p align="center">
  <img src="contour(2).png" width="600" alt="Calculated electrostatic potential at the capacitor midplane">
</p>

### Dependence on plate separation

<p align="center">
  <img src="z(1).png" width="850" alt="Potential and capacitance as functions of plate separation">
</p>

These figures illustrate the output of the original implementation and are provided as exploratory numerical examples.

## Computational methodology

1. Construct a three-dimensional Cartesian grid.
2. Define the capacitor geometry and plate potentials.
3. Initialize the electrostatic potential distribution.
4. Apply boundary conditions.
5. Iteratively solve the discretized Laplace equation.
6. Calculate the electric field using numerical gradients.
7. Estimate the stored electrostatic energy and capacitance.
8. Repeat the calculation for different plate separations.
9. Visualize the numerical results.

## Installation

The project uses Python and scientific computing libraries including:

- NumPy
- SciPy
- Matplotlib
- Numba

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

Run the Python script:

```bash
python capacitor_simulation.py
```

Alternatively, execute the script in a Jupyter Notebook.

The simulation parameters can be adjusted directly in the source code.

## Simulation parameters

| Parameter | Description | Unit |
|---|---|---|
| V0 | Potential difference between plates | V |
| q | Nominal charge parameter | Elementary charge units |
| L | Capacitor plate side length | m |
| d | Maximum plate separation | m |
| point_density | Spatial grid resolution | Points/m |
| size_grid | Simulation domain size | m |
| da | Nominal perturbation distance from the plate | m |
| width | Plate thickness | m |
| iterations | Number of relaxation iterations | - |
| divisions | Number of sampled plate separations | - |

## Suggested numerical experiments

- Investigate capacitance as a function of plate separation.
- Compare numerical results with the ideal parallel-plate approximation.
- Explore the influence of finite plate dimensions.
- Visualize electrostatic fringing fields.
- Study the effect of grid resolution on numerical accuracy.
- Perform convergence tests by increasing the number of relaxation iterations.
- Investigate the influence of simulation domain size and boundary conditions.

## Technical skills demonstrated

- Scientific Python programming.
- Numerical solution of partial differential equations.
- Finite difference methods.
- Three-dimensional numerical modelling.
- Electrostatic field calculations.
- Parametric simulations.
- Numerical integration.
- Scientific data visualization.
- Computational performance optimization.

## Repository structure

| File | Description |
|---|---|
| `capacitor_simulation.py` | Main electrostatic simulation |
| `contour.png` | Example potential distribution |
| `z.png` | Example parametric simulation results |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Git exclusion rules |
| `README.md` | Project documentation |

## Limitations

This project is an educational and exploratory numerical implementation rather than a validated engineering simulation package.

Numerical accuracy depends on spatial resolution, convergence, boundary conditions and simulation domain size.

The capacitance estimate excludes electrostatic energy outside the selected integration volume.

The localized perturbation is represented by a small fixed-potential region. This is not equivalent to solving Poisson's equation for a prescribed physical point charge.

The original implementation also contains limitations in the coordinate conversion of the localized perturbation and in the interpretation of the sampled potential.

The example figures should therefore be interpreted as illustrative numerical results.

Despite the historical repository name, the numerical method implemented is a finite difference method rather than a finite element method.

## Acknowledgements

This project was inspired by the computational physics work of Luke Polson (Mr. P Solver).

[Original reference](https://github.com/lukepolson/youtube_channel/blob/main/Python%20Metaphysics%20Series/vid31.ipynb)

## Author

Andrés Pinar Solé, PhD

Experimental physics, computational physics, numerical modelling and scientific computing.

[GitHub profile](https://github.com/APinarSole) | [Personal website](https://andrespinarsole.wordpress.com/)
