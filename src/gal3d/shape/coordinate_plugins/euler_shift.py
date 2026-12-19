from typing import Any

import numpy as np

from gal3d.shape.coordinate import CoordinateBase
from gal3d.util.array_operate import Rotate, RotateAndShift, Shift

from ._rotation_eular_util import EulerAngles

__all__ = ["EulerShift", "ShiftEuler", "ShiftOnly", "RotateOnly"]


def _shift_jacobian(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return one independent, writable derivative per translation parameter."""
    dx = np.array([-np.ones(n), np.zeros(n), np.zeros(n)])
    dy = np.array([np.zeros(n), -np.ones(n), np.zeros(n)])
    dz = np.array([np.zeros(n), np.zeros(n), -np.ones(n)])
    return dx.T, dy.T, dz.T


def _euler_shift_jacobian(
    pos: np.ndarray, center: np.ndarray, rotation: EulerAngles, seq: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    angles = rotation.jacobian_euler(pos=Shift(pos, -center), seq=seq)
    return (*_shift_jacobian(len(pos)), *angles)


class ShiftOnly(CoordinateBase):
    PN = ("x", "y", "z")
    LB = {"x": -0.2, "y": -0.2, "z": -0.2}
    UB = {"x": 0.2, "y": 0.2, "z": 0.2}

    def __init__(self, x: float, y: float, z: float, **kwargs: Any):
        super().__init__(x=x, y=y, z=z)

    def __call__(self, pos: np.ndarray) -> np.ndarray:
        return Shift(pos, self["pos"])

    @classmethod
    def default_parameters(cls):
        """
        Returns a default set of parameters for the EulerShift transformation.
        """
        return cls.create_parameters(x=0.0, y=0.0, z=0.0)

    def inverse(self, pos: np.ndarray) -> np.ndarray:
        return Shift(pos, -self["pos"])

    def jacobian(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _shift_jacobian(len(pos))

    @staticmethod
    def quick_call(x, y, z, pos):
        pc = np.asarray([x, y, z], dtype=np.float64)
        return Shift(pos, pc)

    @staticmethod
    def quick_inverse(x, y, z, pos):
        pc = np.asarray([x, y, z], dtype=np.float64)
        return Shift(pos, -pc)

    @staticmethod
    def quick_jacobian(x, y, z, pos):
        return _shift_jacobian(len(pos))

    @classmethod
    def estimate_parameters(cls, pos: np.ndarray) -> dict:
        """
        Estimate the parameters for the Shift transformation based on the provided positions.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        dict
            A dictionary containing the estimated parameters.
        """
        pos = cls.to_3d_array(pos)
        # Compute the centroid of the positions
        centroid = np.median(pos, axis=0)
        return {"x": centroid[0], "y": centroid[1], "z": centroid[2]}

    @property
    def _latex_equation(self) -> str:
        return r"\mathbf{X}'=\mathbf{X}-\mathbf{1}_n\,\mathbf{c}"

    @classmethod
    def PNlatex(cls):
        return {"x": "x_c", "y": "y_c", "z": "z_c"}

    @property
    def _latex_other(self) -> str:
        return r"\mathbf{c}=\begin{bmatrix}x_c&y_c&z_c\end{bmatrix}"


class _EulerRotation:
    """Euler convention shared by rotation-only and translated coordinates."""

    EulerSeq = "zyx"

    @classmethod
    def mat_to_angle(cls, mat: np.ndarray) -> np.ndarray:
        """
        Convert a rotation matrix to Euler angles.

        Parameters
        ----------
        mat : numpy.ndarray
            A 3x3 rotation matrix.

        Returns
        -------
        numpy.ndarray
            The corresponding Euler angles.
        """
        return EulerAngles.from_matrix(mat).as_euler(cls.EulerSeq, degrees=False)

    @classmethod
    def _estimate_angles(cls, pos: np.ndarray) -> dict[str, float]:
        """Use the principal axes, falling back to zero for an invalid rotation."""
        try:
            _, _, axes = np.linalg.svd(pos, full_matrices=False)
            angles = cls.mat_to_angle(axes)
        except ValueError:
            return {"ang1": 0.0, "ang2": 0.0, "ang3": 0.0}
        return {"ang1": angles[0], "ang2": angles[1], "ang3": angles[2]}


class RotateOnly(_EulerRotation, CoordinateBase):
    PN = ("ang1", "ang2", "ang3")
    LB = {"ang1": -np.pi, "ang2": -np.pi / 2, "ang3": -np.pi}
    UB = {"ang1": np.pi, "ang2": np.pi / 2, "ang3": np.pi}

    def __init__(self, ang1: float, ang2: float, ang3: float, **kwargs: Any):
        super().__init__(ang1=ang1, ang2=ang2, ang3=ang3)
        self._seq = kwargs.get("seq", RotateOnly.EulerSeq)
        self._rotation = EulerAngles.from_euler(seq=self._seq, angles=[ang1, ang2, ang3])

    def __call__(self, pos: np.ndarray) -> np.ndarray:
        pos = self.to_3d_array(pos)
        return Rotate(pos, self._rotation.as_matrix())

    def inverse(self, pos: np.ndarray) -> np.ndarray:
        pos = self.to_3d_array(pos)
        return Rotate(pos, self._rotation.as_matrix().T)

    @classmethod
    def default_parameters(cls):
        """
        Returns a default set of parameters for the EulerShift transformation.
        """
        return cls.create_parameters(ang1=0.0, ang2=0.0, ang3=0.0)

    def jacobian(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._rotation.jacobian_euler(pos=pos, seq=self._seq)

    @staticmethod
    def quick_call(ang1, ang2, ang3, pos):
        rot_matrix = EulerAngles.from_euler(seq=RotateOnly.EulerSeq, angles=[ang1, ang2, ang3]).as_matrix()
        return Rotate(pos, rot_matrix)

    @staticmethod
    def quick_inverse(ang1, ang2, ang3, pos):
        matrix = EulerAngles.from_euler(seq=RotateOnly.EulerSeq, angles=[ang1, ang2, ang3]).as_matrix()
        return Rotate(pos, matrix.T)

    @staticmethod
    def quick_jacobian(ang1, ang2, ang3, pos):
        rotation = EulerAngles.from_euler(seq=RotateOnly.EulerSeq, angles=[ang1, ang2, ang3])
        return rotation.jacobian_euler(pos=pos, seq=RotateOnly.EulerSeq)

    @classmethod
    def estimate_parameters(cls, pos: np.ndarray) -> dict:
        """
        Estimate the parameters for the EulerShift transformation based on the provided positions.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        dict
            A dictionary containing the estimated parameters.
        """
        return cls._estimate_angles(cls.to_3d_array(pos))

    @classmethod
    def PNlatex(cls):
        return {"ang1": r"\alpha", "ang2": r"\beta", "ang3": r"\gamma"}

    @property
    def _latex_equation(self) -> str:
        # Batch, row-vector form consistent with Rotate(pos, R) -> X @ R^T
        return r"\ \mathbf{X}'=\mathbf{X}\,R_{" + self._seq + r"}^{\mathsf T}(\alpha,\beta,\gamma)"

    @property
    def _latex_other(self) -> str:
        # Define R_seq composition explicitly, matching the seq string order
        # so angles map as (ang1, ang2, ang3) -> (axis seq[0], seq[1], seq[2])
        return (
            rf"\ R_{{{self._seq}}}(\alpha,\beta,\gamma)"
            rf"=R_{{{self._seq[0]}}}(\alpha)\,R_{{{self._seq[1]}}}(\beta)\,R_{{{self._seq[2]}}}(\gamma)"
        )


class EulerShift(_EulerRotation, CoordinateBase):
    PN = ShiftOnly.PN + RotateOnly.PN
    LB = ShiftOnly.LB | RotateOnly.LB
    UB = ShiftOnly.UB | RotateOnly.UB

    def __init__(self, x: float, y: float, z: float, ang1: float, ang2: float, ang3: float, **kwargs: Any):
        """
        Initialize the EulerShift transformation.

        Parameters
        ----------
        x, y, z : float
            Translation coordinates.
        ang1, ang2, ang3 : float
            Euler rotation angles.
        **kwargs : Any
            Additional keyword arguments. Supported key: ``seq`` for the Euler
            rotation sequence. The default is ``"zyx"``.
        """
        super().__init__(x=x, y=y, z=z, ang1=ang1, ang2=ang2, ang3=ang3)

        self._seq = kwargs.get("seq", EulerShift.EulerSeq)
        self._rotation = EulerAngles.from_euler(seq=self._seq, angles=[ang1, ang2, ang3])

    @classmethod
    def default_parameters(cls):
        """
        Returns a default set of parameters for the EulerShift transformation.
        """
        return cls.create_parameters(x=0.0, y=0.0, z=0.0, ang1=0.0, ang2=0.0, ang3=0.0)

    def jacobian(
        self, pos: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute the Jacobian of the transformed positions with respect to the translation and rotation parameters.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        tuple of numpy.ndarray
            A tuple of six arrays representing the Jacobian matrices for the transformed positions
            with respect to the translation and rotation parameters.
        """
        return _euler_shift_jacobian(pos, self["pos"], self._rotation, self._seq)

    def __call__(self, pos: np.ndarray) -> np.ndarray:
        """
        Transform the given positions using the current translation and rotation parameters.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        numpy.ndarray
            The transformed positions.
        """
        pos = self.to_3d_array(pos)
        if np.allclose(self["pos"], 0):
            return Rotate(pos, self._rotation.as_matrix())
        return Shift(Rotate(pos, self._rotation.as_matrix()), self["pos"])

    def inverse(self, pos: np.ndarray) -> np.ndarray:
        """
        Inverse transform the given positions using the current translation and rotation parameters.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be inverse transformed.

        Returns
        -------
        numpy.ndarray
            The inverse transformed positions.
        """
        pos = self.to_3d_array(pos)
        return Rotate(Shift(pos.copy(), -self["pos"]), self._rotation.as_matrix().T)

    @classmethod
    def estimate_parameters(cls, pos: np.ndarray) -> dict:
        """
        Estimate the parameters for the EulerShift transformation based on the provided positions.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        dict
            A dictionary containing the estimated parameters.
        """
        pos = cls.to_3d_array(pos)
        # Compute the centroid of the positions
        centroid = np.median(pos, axis=0)
        center = {"x": centroid[0], "y": centroid[1], "z": centroid[2]}
        return center | cls._estimate_angles(pos - centroid)

    @staticmethod
    def quick_call(x: float, y: float, z: float, ang1: float, ang2: float, ang3: float, pos: np.ndarray) -> np.ndarray:
        """
        Quickly transform the given positions using the specified translation and rotation parameters.

        Parameters
        ----------
        x, y, z : float
            The center position coordinates.
        ang1, ang2, ang3 : float
            The Euler angles for rotation, in units of pi.
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        numpy.ndarray
            The transformed positions.
        """
        pc = np.asarray([x, y, z], dtype=np.float64)

        rot_matrix = EulerAngles.from_euler(seq=EulerShift.EulerSeq, angles=[ang1, ang2, ang3]).as_matrix()
        return RotateAndShift(pos, rot_matrix, pc)

    @staticmethod
    def quick_inverse(
        x: float, y: float, z: float, ang1: float, ang2: float, ang3: float, pos: np.ndarray
    ) -> np.ndarray:
        """
        Quickly inverse transform the given positions using the specified translation and rotation parameters.

        Parameters
        ----------
        x, y, z : float
            The center position coordinates.
        ang1, ang2, ang3 : float
            The Euler angles for rotation, in units of pi.
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be inverse transformed.

        Returns
        -------
        numpy.ndarray
            The inverse transformed positions.
        """
        pc: np.ndarray = np.asarray([x, y, z], dtype=np.float64)
        matrix = EulerAngles.from_euler(seq=EulerShift.EulerSeq, angles=[ang1, ang2, ang3]).as_matrix()
        return Rotate(Shift(pos.copy(), -pc), matrix.T)

    @staticmethod
    def quick_jacobian(
        x: float, y: float, z: float, ang1: float, ang2: float, ang3: float, pos: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pc: np.ndarray = np.asarray([x, y, z], dtype=np.float64)

        rotation = EulerAngles.from_euler(seq=EulerShift.EulerSeq, angles=[ang1, ang2, ang3])
        return _euler_shift_jacobian(pos, pc, rotation, EulerShift.EulerSeq)

    @classmethod
    def PNlatex(cls):
        return ShiftOnly.PNlatex() | RotateOnly.PNlatex()

    @property
    def _latex_equation(self) -> str:
        # Rotate first, then shift (subtract c)
        return (
            r"\ \mathbf{X}'=\mathbf{X}\,R_{"
            + self._seq
            + r"}^{\mathsf T}(\alpha,\beta,\gamma)-\mathbf{1}_n\,\mathbf{c}"
        )

    @property
    def _latex_other(self) -> str:
        return (
            r"\ \mathbf{c}=\begin{bmatrix}x_c&y_c&z_c\end{bmatrix},\ "
            rf"\ R_{{{self._seq}}}(\alpha,\beta,\gamma)"
            rf"=R_{{{self._seq[0]}}}(\alpha)\,R_{{{self._seq[1]}}}(\beta)\,R_{{{self._seq[2]}}}(\gamma)"
        )


class ShiftEuler(EulerShift):
    """
    Similar to EulerShift, but applies a shift to the positions before rotation.
    may be useful for iterative optimization.
    """

    def __call__(self, pos: np.ndarray) -> np.ndarray:
        """
        Transform the given positions using the current translation and rotation parameters.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be transformed.

        Returns
        -------
        numpy.ndarray
            The transformed positions.
        """
        pos = self.to_3d_array(pos)
        if np.allclose(self["pos"], 0):
            return Rotate(pos, self._rotation.as_matrix())
        return Rotate(Shift(pos, self["pos"]), self._rotation.as_matrix())

    def inverse(self, pos: np.ndarray) -> np.ndarray:
        """
        Inverse transform the given positions using the current translation and rotation parameters.

        Parameters
        ----------
        pos : numpy.ndarray
            An Nx3 array representing the positions [x, y, z] to be inverse transformed.

        Returns
        -------
        numpy.ndarray
            The inverse transformed positions.
        """
        pos = self.to_3d_array(pos)
        return Shift(Rotate(pos, self._rotation.as_matrix().T), -self["pos"])

    @property
    def _latex_equation(self) -> str:
        # Shift first (subtract c) then rotate
        return (
            r"\mathbf{X}'=(\mathbf{X}-\mathbf{1}_n\,\mathbf{c})"
            r"\,R_{" + self._seq + r"}^{\mathsf T}(\alpha,\beta,\gamma)"
        )


@ShiftOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def pos(params):
    return np.array([params["x"], params["y"], params["z"]])


@RotateOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def angle(params):
    return np.array([params["ang1"], params["ang2"], params["ang3"]])


@RotateOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def rot_matrix(params):
    return EulerAngles.from_euler(seq=EulerShift.EulerSeq, angles=angle(params)).as_matrix()


def _axis_angle(matrix: np.ndarray, axis: int) -> float:
    """Angle between unoriented axes, folded into [0, pi/2]."""
    cosine = float(np.clip(matrix[axis, axis], -1.0, 1.0))
    theta = np.arccos(cosine)
    return min(theta, np.pi - theta)


def _axis_angle_error(params: Any, axis: int) -> float:
    """Propagate independent errors through the fold, including near pi/2."""
    angles = np.asarray(angle(params), dtype=float)
    sigma = np.array([params["ang1"].err, params["ang2"].err, params["ang3"].err], dtype=float)

    def folded(values: np.ndarray) -> float:
        matrix = EulerAngles.from_euler(seq=EulerShift.EulerSeq, angles=values).as_matrix()
        return _axis_angle(matrix, axis)

    eps = 1e-7
    gradient = np.zeros(3)
    for i, offset in enumerate(eps * np.eye(3)):
        gradient[i] = (folded(angles + offset) - folded(angles - offset)) / (2 * eps)
    variance = float(np.sum(gradient**2 * sigma**2))
    return np.sqrt(max(variance, 0.0))


@RotateOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def x_axis_angle(params):
    """Angle between rotated x-axis and original x-axis (radians)."""
    return _axis_angle(rot_matrix(params), 0)


@RotateOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def z_axis_angle(params):
    """Angle between rotated z-axis and original z-axis (radians)."""
    return _axis_angle(rot_matrix(params), 2)


@RotateOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def x_axis_angle_err(params):
    """Uncertainty of the folded x-axis angle."""
    return _axis_angle_error(params, 0)


@RotateOnly.derived
@EulerShift.derived
@ShiftEuler.derived
def z_axis_angle_err(params):
    """Uncertainty of the folded z-axis angle."""
    return _axis_angle_error(params, 2)
