import time

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import convolve, generate_binary_structure
from scipy.constants import e, epsilon_0
from numba import njit

"""
=====================================================================
 Three-Dimensional Electrostatic Capacitor Simulation
=====================================================================

Numerical solution of Laplace's equation using finite differences
and iterative Jacobi relaxation.

The simulation calculates:

1. Electrostatic potential distribution.
2. Electric field distribution.
3. Electrostatic energy between the capacitor plates.
4. Approximate capacitance as a function of plate separation.
5. Potential close to the grounded capacitor plate.

An optional localized fixed-potential perturbation can be included.

The perturbation follows the historical implementation and is not
a physical point-charge solution of Poisson's equation.

Numerical accuracy depends on grid resolution, domain size,
boundary conditions and convergence.

Inspired by the computational physics work of Luke Polson:
https://github.com/lukepolson/youtube_channel/blob/main/Python%20Metaphysics%20Series/vid31.ipynb
"""

# ===============================================================
# SIMULATION PARAMETERS
# ===============================================================

V0 = 1.0             # Potential difference between plates (V)
q = 1                # Legacy perturbation scaling parameter
L = 1.0              # Capacitor plate side length (m)
d = 1.4              # Maximum plate separation (m)
point_density = 100  # Grid resolution (points/m)
size_grid = 2.0      # Simulation domain size (m)
da = 0.1             # Perturbation distance from positive plate (m)
width = 0.1          # Plate thickness (m)
iterations = 30      # Jacobi relaxation iterations
divisions = 10       # Number of sampled plate separations

# Set q = 0 to simulate a capacitor without the perturbation.
# Increase iterations and grid resolution for convergence studies.

# ===============================================================
# BOUNDARY CONDITIONS
# ===============================================================

@njit
def neumann(a):
    """Apply homogeneous Neumann boundary conditions."""

    a[0, :, :] = a[1, :, :]
    a[-1, :, :] = a[-2, :, :]

    a[:, 0, :] = a[:, 1, :]
    a[:, -1, :] = a[:, -2, :]

    a[:, :, 0] = a[:, :, 1]
    a[:, :, -1] = a[:, :, -2]

    return a


# ===============================================================
# ELECTROSTATIC SOLVER
# ===============================================================

def laplace(
    d,
    V0,
    q,
    L,
    point_density,
    size_grid,
    da,
    width,
    iterations
):
    """
    Solve Laplace's equation on a three-dimensional Cartesian grid.

    Array axes correspond to x, y and z.

    Returns
    -------
    grid : ndarray
        Calculated electrostatic potential in volts.

    capacitance : float
        Approximate energy-based capacitance in picofarads.
    """

    # Validate physical and numerical parameters.

    if V0 == 0:
        raise ValueError("V0 must be non-zero.")

    if min(d, L, point_density, size_grid) <= 0:
        raise ValueError(
            "Geometry and grid resolution must be positive."
        )

    if width < 0:
        raise ValueError("Plate thickness cannot be negative.")

    if iterations < 1:
        raise ValueError(
            "At least one relaxation iteration is required."
        )

    # Convert physical dimensions to grid coordinates.

    dx = 1.0 / point_density

    N = int(round(point_density * size_grid))

    L_grid = int(round(point_density * L))
    d_grid = int(round(point_density * d))

    w_grid = max(
        1,
        int(round(point_density * width))
    )

    m = N // 2

    if N < 5:
        raise ValueError("Simulation grid is too small.")

    if L_grid < 1 or d_grid < 2:
        raise ValueError(
            "Increase the resolution to represent the capacitor."
        )

    # Define capacitor plate positions.

    lower_plate = m - d_grid // 2
    upper_plate = lower_plate + d_grid

    plate_start = m - L_grid // 2
    plate_end = plate_start + L_grid

    if plate_start < 1 or plate_end > N - 1:
        raise ValueError(
            "Capacitor plates do not fit inside the domain."
        )

    if (
        lower_plate - w_grid + 1 < 1
        or upper_plate + w_grid > N - 1
    ):
        raise ValueError(
            "Plate separation or thickness exceeds the domain."
        )

    # Define fixed-potential plate regions.

    positive_plate = (
        slice(plate_start, plate_end),
        slice(plate_start, plate_end),
        slice(lower_plate - w_grid + 1, lower_plate + 1)
    )

    grounded_plate = (
        slice(plate_start, plate_end),
        slice(plate_start, plate_end),
        slice(upper_plate, upper_plate + w_grid)
    )

    # -----------------------------------------------------------
    # Initial potential distribution
    # -----------------------------------------------------------

    z_indices = np.arange(N, dtype=float)

    initial_profile = V0 * (
        1.0 -
        (z_indices - lower_plate) / d_grid
    )

    initial_profile = np.clip(
        initial_profile,
        min(0.0, V0),
        max(0.0, V0)
    )

    grid = np.broadcast_to(
        initial_profile,
        (N, N, N)
    ).copy()

    grid = neumann(grid)

    grid[positive_plate] = V0
    grid[grounded_plate] = 0.0

    # -----------------------------------------------------------
    # Optional localized potential perturbation
    # -----------------------------------------------------------

    perturbation = None

    if q != 0:

        # Historical numerical scaling from the original script.
        # This is interpreted as a prescribed potential value,
        # not as a dimensionally valid point-charge calculation.

        Vq = q * e / (18.0 * epsilon_0)

        # Convert distance from the positive plate into pixels.

        charge_z = lower_plate + int(
            round(da * point_density)
        )

        if not (
            lower_plate + 1 < charge_z
            < upper_plate - 1
        ):
            raise ValueError(
                "The perturbation overlaps a capacitor plate."
            )

        perturbation = (
            slice(m - 1, m + 2),
            slice(m - 1, m + 2),
            slice(charge_z - 1, charge_z + 2)
        )

        grid[perturbation] = Vq

    # -----------------------------------------------------------
    # Finite difference kernel
    # -----------------------------------------------------------

    kernel = generate_binary_structure(
        3, 1
    ).astype(float)

    kernel[1, 1, 1] = 0.0
    kernel /= 6.0

    # -----------------------------------------------------------
    # Iterative Jacobi relaxation
    # -----------------------------------------------------------

    for _ in range(iterations):

        grid_updated = convolve(
            grid,
            kernel,
            mode="constant"
        )

        grid_updated = neumann(grid_updated)

        # Restore fixed-potential regions.

        grid_updated[positive_plate] = V0
        grid_updated[grounded_plate] = 0.0

        if perturbation is not None:
            grid_updated[perturbation] = Vq

        # Monitor the maximum potential change.

        error = np.max(
            np.abs(grid_updated - grid)
        )

        grid = grid_updated

    print(
        f"Final relaxation step: "
        f"{error:.3e} V"
    )

    # -----------------------------------------------------------
    # Electric field
    # -----------------------------------------------------------

    E_x, E_y, E_z = np.gradient(
        -grid,
        dx,
        axis=(0, 1, 2)
    )

    # -----------------------------------------------------------
    # Electrostatic energy density
    # -----------------------------------------------------------

    energy_density = 0.5 * epsilon_0 * (
        E_x**2 +
        E_y**2 +
        E_z**2
    )

    # Integrate the energy within the region between the plates.

    energy_region = energy_density[
        plate_start:plate_end,
        plate_start:plate_end,
        lower_plate:upper_plate
    ]

    W = np.sum(energy_region) * dx**3

    # Energy-based capacitance estimate in picofarads.
    # This excludes energy outside the integration region.
    # With q != 0 it is an apparent energy-based estimate.

    capacitance = (
        2.0 * W / V0**2
    ) * 1e12

    print(
        f"Estimated capacitance: "
        f"{capacitance:.3f} pF"
    )

    return grid, capacitance


# ===============================================================
# MAIN SIMULATION
# ===============================================================

def main():

    start_time = time.perf_counter()

    if d < 0.2:
        raise ValueError(
            "Maximum plate separation must be at least 0.2 m "
            "for the configured separation sweep."
        )

    if divisions < 2:
        raise ValueError(
            "The separation sweep requires at least two points."
        )

    separations = np.linspace(
        0.2,
        d,
        divisions
    )

    # -----------------------------------------------------------
    # Potential distribution at maximum plate separation
    # -----------------------------------------------------------

    grid, capacitance = laplace(
        separations[-1],
        V0,
        q,
        L,
        point_density,
        size_grid,
        da,
        width,
        iterations
    )

    N = grid.shape[0]
    m = N // 2

    coordinates = (
        np.arange(N) / point_density
    )

    d_grid = int(
        round(separations[-1] * point_density)
    )

    lower_plate = m - d_grid // 2
    upper_plate = lower_plate + d_grid

    # Sampling position one pixel before the grounded plate.

    sample_z = upper_plate - 1

    # -----------------------------------------------------------
    # Plot the electrostatic potential
    # -----------------------------------------------------------

    plt.figure(figsize=(8, 6))

    contours = plt.contour(
        coordinates,
        coordinates,
        grid[m, :, :],
        levels=50,
        cmap="coolwarm"
    )

    plt.clabel(
        contours,
        contours.levels,
        inline=True,
        fontsize=6
    )

    plt.plot(
        coordinates[sample_z],
        coordinates[m],
        "ko",
        label="Sampling position"
    )

    plt.xlabel("z (m)")
    plt.ylabel("y (m)")

    plt.title(
        f"Electrostatic Potential at Midplane\n"
        f"Plate separation = {separations[-1]:.2f} m"
    )

    plt.colorbar(
        contours,
        label="Potential (V)"
    )

    plt.legend()
    plt.tight_layout()
    plt.show()

    del grid

    # -----------------------------------------------------------
    # Plate separation sweep
    # -----------------------------------------------------------

    potential = []
    capacitances = []
    analytical_capacitances = []

    for separation in separations:

        grid, cap = laplace(
            separation,
            V0,
            q,
            L,
            point_density,
            size_grid,
            da,
            width,
            iterations
        )

        N = grid.shape[0]
        m = N // 2

        d_grid = int(
            round(separation * point_density)
        )

        lower_plate = m - d_grid // 2
        upper_plate = lower_plate + d_grid

        # Potential near the grounded capacitor plate.

        sample_z = upper_plate - 1

        sampled_potential = grid[
            m,
            m,
            sample_z
        ]

        potential.append(sampled_potential)
        capacitances.append(cap)

        # Ideal parallel-plate capacitance, in pF.

        ideal_capacitance = (
            epsilon_0 * L**2 / separation
        ) * 1e12

        analytical_capacitances.append(
            ideal_capacitance
        )

        print(
            f"Separation = {separation:.3f} m | "
            f"Potential = {sampled_potential:.4f} V | "
            f"Capacitance estimate = {cap:.3f} pF"
        )

        del grid

    # -----------------------------------------------------------
    # Plot parametric simulation results
    # -----------------------------------------------------------

    fig, axs = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        sharex=True
    )

    # Potential near the grounded plate.

    axs[0].plot(
        separations,
        potential,
        marker="o",
        color="tab:blue",
        label="Numerical potential"
    )

    axs[0].set_xlabel(
        "Plate Separation (m)"
    )

    axs[0].set_ylabel(
        "Potential (V)"
    )

    axs[0].set_title(
        "Potential Near Grounded Plate"
    )

    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # Numerical and analytical capacitance estimates.

    axs[1].plot(
        separations,
        capacitances,
        marker="s",
        color="tab:orange",
        label="Numerical energy estimate"
    )

    axs[1].plot(
        separations,
        analytical_capacitances,
        linestyle="--",
        color="black",
        label="Ideal parallel-plate capacitor"
    )

    axs[1].set_xlabel(
        "Plate Separation (m)"
    )

    axs[1].set_ylabel(
        "Capacitance (pF)"
    )

    axs[1].set_title(
        "Capacitance vs Plate Separation"
    )

    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print(
        f"Execution time: {elapsed_time:.2f} seconds"
    )


if __name__ == "__main__":
    main()
