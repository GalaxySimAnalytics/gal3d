from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from gal3d.util.array_operate import Rotate

__all__ = ["EulerAngles"]


class EulerAngles:
    """
    Thin wrapper around scipy.spatial.transform.Rotation that adds
    Euler-angle derivative helpers.
    """

    def __init__(self, rotation: Rotation):
        self._rotation = rotation
        self._input: tuple[str, np.ndarray, bool] | None = None

    def __getattr__(self, name):
        return getattr(self._rotation, name)

    @classmethod
    def from_euler(cls, seq: str, angles: Any, degrees: bool = False) -> "EulerAngles":
        result = cls(Rotation.from_euler(seq=seq, angles=angles, degrees=degrees))
        # A matrix alone loses the input chart at gimbal lock and outside the principal range.
        result._input = (seq, np.array(angles, dtype=float), degrees)
        return result

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "EulerAngles":
        return cls(Rotation.from_matrix(matrix))

    def jacobian_euler(self, pos: np.ndarray, seq: str = "zyx") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the Jacobian of the rotated position with respect to the Euler angles.

        Given a set of positions and a sequence of Euler angles, this function computes
        the Jacobian matrix that describes how the rotated positions change with respect
        to changes in the Euler angles.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be rotated.
        seq : str, optional
            The sequence of Euler angles to use for the rotation. Default is 'zyx'.

        Returns
        -------
        tuple of numpy.ndarray
            A tuple of three Nx3 arrays representing the Jacobian matrices for the
            rotated positions with respect to each Euler angle.
        """
        d_theta1, d_theta2, d_theta3 = self.d_euler(seq)

        return (Rotate(pos, d_theta1), Rotate(pos, d_theta2), Rotate(pos, d_theta3))

    def d_euler(self, seq: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Differentiate a single rotation in input order and input units.

        A matrix or a change of sequence has no original angles in that chart.
        In those cases differentiate at SciPy's principal angles in radians.
        """
        if self._input is not None and self._input[0] == seq:
            _, angles, degrees = self._input
        else:
            angles, degrees = self.as_euler(seq), False
        if angles.shape != (3,):
            raise ValueError("Euler derivatives require one rotation with three angles")

        scale = np.pi / 180 if degrees else 1.0
        axes = np.eye(3)[["xyz".index(axis) for axis in seq.lower()]]
        factors = Rotation.from_rotvec(axes * (angles * scale)[:, None]).as_matrix()
        matrix = self.as_matrix()
        derivatives = np.empty((3, 3, 3))
        # For R = L R_i B, dR/dtheta_i = [L e_i]_cross R. Walk the
        # product from the left, tracking L while keeping input column order.
        left = np.eye(3)
        for i in range(2, -1, -1) if seq.islower() else range(3):
            derivatives[i] = scale * np.cross(left @ axes[i], matrix.T).T
            left = left @ factors[i]
        return derivatives[0], derivatives[1], derivatives[2]
