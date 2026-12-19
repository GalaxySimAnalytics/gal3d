from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np

from gal3d.shape.coordinate import CoordinateBase
from gal3d.shape.with_parameter import WithParameter
from gal3d.util.array_operate import Rotate, RotateAndShift, Shift

from ._rotation_eular_util import EulerAngles

__all__ = ["EulerShift", "ShiftEuler", "ShiftOnly", "RotateOnly"]


def _shift_jacobian(n: int, matrix: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each input center component contributes a column of -I or -R."""
    basis = np.eye(3) if matrix is None else matrix
    dx, dy, dz = (-np.broadcast_to(column, (n, 3)) for column in basis.T)
    return dx, dy, dz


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


_DEFAULT_SEQ = "zyx"


def _sequence_functions(seq: str) -> dict[str, Callable]:
    return {f.__name__: partial(f, seq=seq) for f in (rot_matrix, x_axis_angle_err, z_axis_angle_err)}


class _EulerRotation(WithParameter):
    """Euler convention shared by rotation-only and translated coordinates."""

    EulerSeq = _DEFAULT_SEQ

    @classmethod
    def derived_param_funcs(cls) -> dict[str, Callable]:
        # Coordinate subclasses inherit the rotation views used by their evaluators.
        funcs: dict[str, Callable] = {}
        for base in reversed(cls.__mro__):
            if issubclass(base, WithParameter):
                funcs.update(cls._derived_registry.get(base, {}))
        if cls.EulerSeq != _DEFAULT_SEQ:
            funcs.update(_sequence_functions(cls.EulerSeq))
        return funcs

    def _set_sequence(self, seq: str) -> None:
        if seq != _DEFAULT_SEQ:
            # Validate the sequence at construction, even before the first evaluation.
            EulerAngles.from_euler(seq, angle(self.parameters))
        if seq != self.EulerSeq:
            self.parameters.add_derived(_sequence_functions(seq))
        self._seq = seq

    def _rotation_latex(self) -> str:
        factors = [
            rf"R_{{{axis.lower()}}}({theta})"
            for axis, theta in zip(self._seq, (r"\alpha", r"\beta", r"\gamma"), strict=True)
        ]
        if self._seq.islower():
            factors.reverse()
        return rf"\ R_{{{self._seq}}}(\alpha,\beta,\gamma)=" + r"\,".join(factors)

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
            # Singular vectors are unoriented. Choose a right-handed frame
            # without changing the principal axes of the ellipsoid.
            if axes.shape == (3, 3) and np.linalg.det(axes) < 0:
                axes[-1] *= -1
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
        self._set_sequence(kwargs.get("seq", self.EulerSeq))

    def __call__(self, pos: np.ndarray) -> np.ndarray:
        pos = self.to_3d_array(pos)
        return Rotate(pos, self["rot_matrix"])

    def inverse(self, pos: np.ndarray) -> np.ndarray:
        pos = self.to_3d_array(pos)
        return Rotate(pos, self["rot_matrix"].T)

    @classmethod
    def default_parameters(cls):
        """
        Returns a default set of parameters for the EulerShift transformation.
        """
        return cls.create_parameters(ang1=0.0, ang2=0.0, ang3=0.0)

    def jacobian(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rotation = EulerAngles.from_euler(self._seq, self["angle"])
        return rotation.jacobian_euler(pos, self._seq)

    @classmethod
    def quick_call(cls, ang1, ang2, ang3, pos, *, seq=None):
        rotation = EulerAngles.from_euler(cls.EulerSeq if seq is None else seq, [ang1, ang2, ang3])
        return Rotate(pos, rotation.as_matrix())

    @classmethod
    def quick_inverse(cls, ang1, ang2, ang3, pos, *, seq=None):
        rotation = EulerAngles.from_euler(cls.EulerSeq if seq is None else seq, [ang1, ang2, ang3])
        return Rotate(pos, rotation.as_matrix().T)

    @classmethod
    def quick_jacobian(cls, ang1, ang2, ang3, pos, *, seq=None):
        seq = cls.EulerSeq if seq is None else seq
        rotation = EulerAngles.from_euler(seq, [ang1, ang2, ang3])
        return rotation.jacobian_euler(pos=pos, seq=seq)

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
        return self._rotation_latex()


class EulerShift(_EulerRotation, CoordinateBase):
    """Rotate first, then subtract a translation in the rotated frame."""

    _world_center = False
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

        self._set_sequence(kwargs.get("seq", self.EulerSeq))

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
        rotation = EulerAngles.from_euler(self._seq, self["angle"])
        return self._jacobian(pos, self["pos"], rotation, self._seq)

    def __call__(self, pos: np.ndarray) -> np.ndarray:
        """Map world positions to local coordinates."""
        return self._forward(self.to_3d_array(pos), self["rot_matrix"], self["pos"])

    def inverse(self, pos: np.ndarray) -> np.ndarray:
        """Map local positions back to world coordinates."""
        return self._inverse(self.to_3d_array(pos), self["rot_matrix"], self["pos"])

    @classmethod
    def _forward(cls, pos: np.ndarray, matrix: np.ndarray, center: np.ndarray) -> np.ndarray:
        if cls._world_center:
            # Subtract first to retain small offsets from a large world origin.
            return Rotate(Shift(pos, center), matrix)
        return RotateAndShift(pos, matrix, center)

    @classmethod
    def _inverse(cls, pos: np.ndarray, matrix: np.ndarray, center: np.ndarray) -> np.ndarray:
        if cls._world_center:
            return Shift(Rotate(pos, matrix.T), -center)
        return Rotate(Shift(pos, -center), matrix.T)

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
        centroid = np.median(pos, axis=0)
        angles = cls._estimate_angles(pos - centroid)
        if not cls._world_center:
            centroid = EulerAngles.from_euler(cls.EulerSeq, angle(angles)).apply(centroid)
        center = {"x": centroid[0], "y": centroid[1], "z": centroid[2]}
        return center | angles

    @classmethod
    def quick_call(
        cls,
        x: float,
        y: float,
        z: float,
        ang1: float,
        ang2: float,
        ang3: float,
        pos: np.ndarray,
        *,
        seq: str | None = None,
    ) -> np.ndarray:
        """Apply the class's forward transform using angles in radians."""
        rotation = EulerAngles.from_euler(cls.EulerSeq if seq is None else seq, [ang1, ang2, ang3])
        return cls._forward(pos, rotation.as_matrix(), np.array([x, y, z], dtype=float))

    @classmethod
    def quick_inverse(
        cls,
        x: float,
        y: float,
        z: float,
        ang1: float,
        ang2: float,
        ang3: float,
        pos: np.ndarray,
        *,
        seq: str | None = None,
    ) -> np.ndarray:
        """Apply the class's inverse transform using angles in radians."""
        rotation = EulerAngles.from_euler(cls.EulerSeq if seq is None else seq, [ang1, ang2, ang3])
        return cls._inverse(pos, rotation.as_matrix(), np.array([x, y, z], dtype=float))

    @classmethod
    def quick_jacobian(
        cls,
        x: float,
        y: float,
        z: float,
        ang1: float,
        ang2: float,
        ang3: float,
        pos: np.ndarray,
        *,
        seq: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        seq = cls.EulerSeq if seq is None else seq
        rotation = EulerAngles.from_euler(seq, [ang1, ang2, ang3])
        return cls._jacobian(pos, np.array([x, y, z], dtype=float), rotation, seq)

    @classmethod
    def _jacobian(
        cls, pos: np.ndarray, center: np.ndarray, rotation: EulerAngles, seq: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if cls._world_center:
            pos = Shift(pos, center)
            translation = _shift_jacobian(len(pos), rotation.as_matrix())
        else:
            translation = _shift_jacobian(len(pos))
        return (*translation, *rotation.jacobian_euler(pos, seq))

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
        return r"\ \mathbf{c}=\begin{bmatrix}x_c&y_c&z_c\end{bmatrix},\ " + self._rotation_latex()


class ShiftEuler(EulerShift):
    """Subtract the world center (x, y, z), then rotate into the local frame."""

    _world_center = True

    @property
    def _latex_equation(self) -> str:
        # Shift first (subtract c) then rotate
        return (
            r"\mathbf{X}'=(\mathbf{X}-\mathbf{1}_n\,\mathbf{c})"
            r"\,R_{" + self._seq + r"}^{\mathsf T}(\alpha,\beta,\gamma)"
        )


@ShiftOnly.derived
@EulerShift.derived
def pos(params):
    return np.array([params["x"], params["y"], params["z"]])


@RotateOnly.derived
@EulerShift.derived
def angle(params):
    return np.array([params["ang1"], params["ang2"], params["ang3"]])


@RotateOnly.derived
@EulerShift.derived
def rot_matrix(params, *, seq=_DEFAULT_SEQ):
    return EulerAngles.from_euler(seq=seq, angles=angle(params)).as_matrix()


def _axis_angle(matrix: np.ndarray, axis: int) -> float:
    """Angle between unoriented axes, folded into [0, pi/2]."""
    cosine = float(np.clip(matrix[axis, axis], -1.0, 1.0))
    theta = np.arccos(cosine)
    return min(theta, np.pi - theta)


def _axis_angle_error(params: Any, axis: int, seq: str) -> float:
    """Propagate independent errors through the fold, including near pi/2."""
    angles = np.asarray(angle(params), dtype=float)
    sigma = np.array([params["ang1"].err, params["ang2"].err, params["ang3"].err], dtype=float)

    def folded(values: np.ndarray) -> float:
        matrix = EulerAngles.from_euler(seq=seq, angles=values).as_matrix()
        return _axis_angle(matrix, axis)

    eps = 1e-7
    gradient = np.zeros(3)
    for i, offset in enumerate(eps * np.eye(3)):
        gradient[i] = (folded(angles + offset) - folded(angles - offset)) / (2 * eps)
    variance = float(np.sum(gradient**2 * sigma**2))
    return np.sqrt(max(variance, 0.0))


@RotateOnly.derived
@EulerShift.derived
def x_axis_angle(params):
    """Angle between rotated x-axis and original x-axis (radians)."""
    return _axis_angle(params["rot_matrix"], 0)


@RotateOnly.derived
@EulerShift.derived
def z_axis_angle(params):
    """Angle between rotated z-axis and original z-axis (radians)."""
    return _axis_angle(params["rot_matrix"], 2)


@RotateOnly.derived
@EulerShift.derived
def x_axis_angle_err(params, *, seq=_DEFAULT_SEQ):
    """Uncertainty of the folded x-axis angle."""
    return _axis_angle_error(params, 0, seq)


@RotateOnly.derived
@EulerShift.derived
def z_axis_angle_err(params, *, seq=_DEFAULT_SEQ):
    """Uncertainty of the folded z-axis angle."""
    return _axis_angle_error(params, 2, seq)
