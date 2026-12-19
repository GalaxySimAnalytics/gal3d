from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from gal3d.optimization.optimizer import OptimizeResult
from gal3d.optimization.result import ModelResult
from gal3d.shape import StructureCore
from gal3d.shape.coordinate import Coordinate
from gal3d.shape.geometry import Geometry

ArrayF = NDArray[np.floating[Any]]


def _periodic_diff(a: float, b: float, period: float = 2 * np.pi) -> float:
    """
    Minimal absolute difference between two angles on a circle.

    Parameters
    ----------
    a, b : float
        Angles in radians.
    period : float, optional
        Period of the angles (default is 2π).

    Returns
    -------
    float
        Minimal absolute difference between a and b, accounting for periodicity.
    """
    d = (a - b + 0.5 * period) % period - 0.5 * period
    return float(np.abs(d))


def _right_handed(rotation: ArrayF) -> ArrayF:
    """Turn a reflected principal-axis frame into a proper rotation."""
    return -rotation if np.linalg.det(rotation) < 0 else rotation


class EllipsoidResultBuilder:
    """
    Shared trial ellipsoid and result conventions for iterative workflows.

    :meth:`_build_model_result` packs the converged semi-axes, rotation matrix and mean
    shell density into a :class:`~gal3d.optimization.result.ModelResult`,
    attaching per-parameter iteration uncertainties (absolute change between
    the last two iterations) to every fitted parameter.

    Parameters stored in the result
    --------------------------------
    a : float
        Length of the longest semi-axis.
    eps_ab : float
        Ellipticity :math:`1 - b/a`.
    eps_bc : float
        Ellipticity :math:`1 - c/b`.
    ang1, ang2, ang3 : float
        Euler angles of the principal-axis frame in the lab frame.
    info : float
        Mean volumetric density inside the shell,
        :math:`\\bar{\\rho} = M_\\mathrm{shell} / V_\\mathrm{shell}`.
    """

    # Retain plugin types only. Each result owns its mutable structure.
    _geometry = Geometry.get_plugin("Ellipsoid")
    _coordinate = Coordinate.get_plugin("RotateOnly")
    _min_axis_ratio = 0.001  # avoid unphysical axis ratios and numerical instability

    def _init_trial_ellipsoid(
        self, r: float, init_parameters: dict[str, Any] | None, volume_conserve: bool
    ) -> tuple[ArrayF, ArrayF]:
        """Reuse axis ratios and orientation, resetting the size to the requested radius."""
        axes = np.full(3, r, dtype=float)
        ratios = np.ones(3, dtype=float)
        rotation = np.eye(3, dtype=float)
        if init_parameters:
            ratios[1] = 1.0 - init_parameters.get("eps_ab", 0.0)
            ratios[2] = (1.0 - init_parameters.get("eps_bc", 0.0)) * ratios[1]
            angles = [float(init_parameters.get(key, 0.0)) for key in ("ang1", "ang2", "ang3")]
            rotation = Rotation.from_euler(self._coordinate.EulerSeq, angles).as_matrix()

        return self._to_new_ellipsoid(axes, ratios, volume_conservation=volume_conserve), rotation

    @staticmethod
    def _axis_ratio_error(a: ArrayF, a_prev: ArrayF) -> float:
        return float(
            np.abs(a[2] * a_prev[0] / (a[0] * a_prev[2]) - 1.0) + np.abs(a[1] * a_prev[0] / (a[0] * a_prev[1]) - 1.0)
        )

    @classmethod
    def _to_new_ellipsoid(cls, a_old: ArrayF, a_new: ArrayF, volume_conservation: bool = True) -> ArrayF:
        if volume_conservation:
            # Rescale the new axes to preserve the volume of the ellipsoid,
            # which can help stabilize the iteration when the axis ratios are far from unity.
            old_vol = np.prod(a_old)
            new_vol = np.prod(a_new)
            scale = (old_vol / new_vol) ** (1 / 3)
            return a_new * scale
        else:
            # fix major axis (a_old[0]), update b/a and c/a from a_new
            a0 = abs(float(a_old[0]))
            b_a = np.clip(float(a_new[1] / a_new[0]), cls._min_axis_ratio, 1.0)
            c_a = np.clip(float(a_new[2] / a_new[0]), cls._min_axis_ratio, 1.0)
            return np.array([a0, b_a * a0, c_a * a0], dtype=float)

    @classmethod
    def _build_model_result(
        cls,
        abc: np.ndarray,
        rot: np.ndarray,
        abc_prev: np.ndarray,
        rot_prev: np.ndarray,
        n_iter_done: int,
        err: float,
        shell_density: float,
        extra_info: dict[str, Any] | None = None,
    ) -> ModelResult:
        """
        Package ellipsoid iteration results into a ``ModelResult``.

        Parameters
        ----------
        abc : ndarray of shape (3,)
            Converged semi-axes :math:`(a \\geq b \\geq c)`.
        rot : ndarray of shape (3, 3)
            Converged rotation matrix; columns are principal axes in the
            lab frame.
        abc_prev : ndarray of shape (3,)
            Semi-axes from the **penultimate** iteration, used to estimate
            parameter uncertainties.
        rot_prev : ndarray of shape (3, 3)
            Rotation matrix from the penultimate iteration.
        n_iter_done : int
            Number of iterations actually performed.
        err : float
            Final axis-ratio convergence measure (stored as ``cost``).
        shell_density : float
            Mean volumetric density of the shell.  For the discrete
            workflow this is :math:`M_\\mathrm{shell}/V_\\mathrm{shell}`;
            for the continuous workflow it is the mean surface density
            :math:`\\oint \\rho\\,d\\Omega / \\oint d\\Omega`.
            Stored via ``params.add_info``.
        extra_info : dict, optional
            Any extra info to be added to the result parameters

        Returns
        -------
        ModelResult
        """
        # ---- axis length ----
        structure = StructureCore(cls._coordinate, cls._geometry)
        params = structure.parameters.deepcopy()
        params["a"] = abc[0]
        params.get_parameter("a").err = float(np.abs(abc[0] - abc_prev[0]))

        # ---- ellipticities ----
        params["eps_ab"] = 1.0 - abc[1] / abc[0]
        params.get_parameter("eps_ab").err = float(np.abs(abc[1] / abc[0] - abc_prev[1] / abc_prev[0]))

        params["eps_bc"] = 1.0 - abc[2] / abc[1]
        params.get_parameter("eps_bc").err = float(np.abs(abc[2] / abc[1] - abc_prev[2] / abc_prev[1]))

        # ---- orientation angles ----
        ang = cls._coordinate.mat_to_angle(rot)
        ang_prev = cls._coordinate.mat_to_angle(rot_prev)
        params["ang1"], params["ang2"], params["ang3"] = ang
        for k, (aa, bb) in enumerate(zip(ang, ang_prev, strict=False), start=1):
            # for ellipsoid, angles are periodic with period π/2 (not 2π) because of the symmetry
            params.get_parameter(f"ang{k}").err = _periodic_diff(aa, bb, period=np.pi / 2)

        # ---- pack result ----
        params.add_info(parameter=shell_density)
        if extra_info is not None:
            params.add_info(**extra_info)

        opt = OptimizeResult(
            params=params, fun=None, start_fun=None, start_params=None, n_iterations=n_iter_done, cost=err
        )
        return ModelResult(structure, opt, params)
