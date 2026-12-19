import numpy as np

from gal3d.util.array_operate_cy import (
    Matmul as Matmul,
    fibonacci_sampling as fibonacci_sampling,
    trans_to_Cartesian_coordinates as trans_to_Cartesian_coordinates,
    trans_to_Spherical_coordinates as trans_to_Spherical_coordinates,
    unit_vector3d as unit_vector3d,
    vector_length3d as vector_length3d,
)

def iso_profile_by_moi(points: np.ndarray, pas: np.ndarray, res_b: float, res_c: float) -> np.ndarray: ...
def iso_profile_by_pair(points: np.ndarray, pas: np.ndarray, res_b: float, res_c: float) -> np.ndarray: ...
