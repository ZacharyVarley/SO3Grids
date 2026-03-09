"""
SO3Grids: Benchmarking SO(3) sampling methods.
"""

from .grids import (
    grid_cubochoric,
    grid_hardish,
    grid_fibonacci_reject,
    grid_fibonacci_all,
    grid_fcc_kr,
    grid_spot,
    grid_hopf,
)
from .metrics import (
    riesz_energy_E3,
    optimal_constants_S3,
    covering_radius,
    covering_radius_star_deg,
)

__all__ = [
    "grid_cubochoric",
    "grid_hardish",
    "grid_fibonacci_reject",
    "grid_fibonacci_all",
    "grid_fcc_kr",
    "grid_spot",
    "grid_hopf",
    "riesz_energy_E3",
    "optimal_constants_S3",
    "covering_radius",
    "covering_radius_star_deg",
]
