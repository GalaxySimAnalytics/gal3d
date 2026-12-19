"""
Ellipsoidal fitting workflow plugin for Gal3D.
This module provides a fitting workflow for ellipsoidal and generalized ellipsoidal structures.
"""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from gal3d.field import SphVector
from gal3d.model_workflow.fit_workflow import FitInput, FitWorkflowBase
from gal3d.optimization.result import ModelResult
from gal3d.shape import Structure3D
from gal3d.util.errors import InsufficientPointsError, PoorUniformityError

if TYPE_CHECKING:
    from gal3d.analyzer import Gal3DAnalyzer
    from gal3d.optimization.parameter import Parameters

logger = logging.getLogger("gal3d.fit_workflow_plugins")


@dataclass(frozen=True)
class _ShellParameters:
    """Bounds and initial values shared by all optimizer calls for one shell."""

    radius: float
    var_a: float
    var_cen: float | None
    seed: dict[str, float]
    upper_bounds: dict[str, float]
    lower_bounds: dict[str, float]
    two_stage: bool

    def apply(self, params: "Parameters") -> None:
        """Apply radial limits, then explicit overrides, then warm-start values."""
        lower = self.radius * (1 - self.var_a)
        upper = self.radius * (1 + self.var_a)
        if self.two_stage:
            params.get_parameter("a").assign_bounds(lower, upper)
        else:
            # Single-stage fits normalize non-finite limits.
            params.set_lb(a=lower)
            params.set_ub(a=upper)
        if self.var_cen is not None:
            fraction = min(max(self.var_cen, 0), 0.99)
            offset = fraction * self.radius
            for name in ("x", "y", "z"):
                if name not in params.parameter_keys():
                    continue
                # Single-stage solvers receive equal bounds at zero variation.
                if self.two_stage and fraction == 0:
                    params.fix_parameters(**{name: 0.0})
                else:
                    params.get_parameter(name).assign_bounds(-offset, offset)

        for name in self.upper_bounds.keys() & params.keys():
            params.get_parameter(name).ub = self.upper_bounds[name]
        for name in self.lower_bounds.keys() & params.keys():
            params.get_parameter(name).lb = self.lower_bounds[name]

        if self.seed:
            if self.two_stage:
                # The preliminary ellipsoid has only a subset of the final parameters.
                values = {k: self.seed[k] for k in self.seed.keys() & params.keys()}
                params.set_value(**values)
                for name in ("sa", "sb", "sc"):
                    if name in values:
                        params[name] = min(max(values[name], 0.5), 1.9)
            else:
                # Single-stage fits reject unknown parameters.
                params.set_value(**self.seed)


class EllipsoidFitWorkflow(FitWorkflowBase):
    """
    Workflow for fitting ellipsoidal or generalized ellipsoidal structures.
    """

    @staticmethod
    def condition(obj: FitInput) -> bool:
        """
        Condition for selecting the ellipsoidal fitting workflow.

        This function checks if the structure's geometry is one of the supported
        ellipsoidal types (Ellipsoid or Ellipsoid_S).

        Parameters
        ----------
        obj : FitInput
            The target instance to check.

        Returns
        -------
        bool
            True if the structure's geometry is either 'Ellipsoid' or 'Ellipsoid_S',
            False otherwise.
        """
        if not hasattr(obj, "structure"):
            return False
        geometry_name = obj.structure.geometry_name
        if geometry_name not in ("Ellipsoid", "Ellipsoid_S"):
            return False
        logger.debug("Selected ellipsoidal fitting workflow for geometry: %s", geometry_name)
        return True

    def _fit_single(self, obj: FitInput, r: float, **kwargs: Any) -> ModelResult:
        """
        Fit an ellipsoidal or generalized ellipsoidal structure at semi-major
        axis ``r``.

        Parameters
        ----------
        obj : FitInput
            The analyzer instance.
        r : float
            The semi-major axis at which the structure is fitted.
        **kwargs
            Optional arguments for the fitting process.

        Returns
        -------
        ModelResult
            The result of the fitting process.
        """
        # Fast path: check for supported geometry before generating data
        if not self.condition(obj):
            raise ValueError("Unsupported object type for ellipsoid fitting.")
        obj = cast("Gal3DAnalyzer", obj)

        data = obj.field.generate(r, for_fit=True)
        info = data.pop("info", {})
        info["data"] = data["pos"]
        n_points = len(data["pos"])
        if n_points < 12:
            raise InsufficientPointsError("Insufficient points for fitting: < 12")
        if n_points < obj.field.rays.num:
            min_uniform = kwargs.get("min_uniform", 0.9)
            if SphVector.cal_uniformity(data["pos"]) < min_uniform:
                raise PoorUniformityError(f"Poor point distribution uniformity detected: < {min_uniform}")

        var_cen = kwargs.get("var_cen", 0.1)
        seed = kwargs.get("init_parameters", {})
        # An explicit seed is shared across radii. A rejected center component
        # must remain discarded for subsequent shells in this fit.
        if var_cen is not None and all(name in seed for name in ("x", "y", "z")):
            center = np.mean(data["pos"], axis=0)
            for idx, name in enumerate(("x", "y", "z")):
                if abs(center[idx] - seed[name]) > var_cen * r:
                    del seed[name]

        setup = _ShellParameters(
            radius=r,
            var_a=min(max(kwargs.get("var_a", 0.3), 0), 0.99),
            var_cen=var_cen,
            seed=seed,
            upper_bounds=kwargs.get("upper_bounds", {}),
            lower_bounds=kwargs.get("lower_bounds", {}),
            two_stage=obj.structure.geometry_name == "Ellipsoid_S" and not kwargs.get("single_fit", False),
        )
        preliminary = self._fit_initial_ellipsoid(obj, data, setup) if setup.two_stage else None

        params = obj.structure.parameters.new()
        setup.apply(params)
        fixed = set()
        if preliminary is None:
            params.set_value(a=r)
            for name in ("eps_ab", "eps_bc"):
                params[name] = max(params[name], 0.1)
        else:
            # Only the major axis is re-seeded. Free ellipticities retain the
            # original seed, while fixed ones take the preliminary fit values.
            params["a"] = preliminary["a"]
            free = {"a"}
            if not kwargs.get("fix_eps", True):
                for name in ("eps_ab", "eps_bc"):
                    # A user constraint cannot simultaneously be varied.
                    params.get_parameter(name)
                    free.add(name)
            fixed = preliminary.keys() - free
            params.fix_parameters(**{name: preliminary[name] for name in fixed})

        params.add_info(**info)
        result = obj.optimizer.fit(obj.structure._error_method, params, func_kwargs=data)
        if preliminary is not None:
            for name in fixed:
                params.del_equal_constraints(name)
            for name, value in preliminary.items():
                params[name] = value
        for name, value in result.params.items():
            params[name] = value
        return ModelResult(obj.structure, result, params)

    @staticmethod
    def _fit_initial_ellipsoid(obj: "Gal3DAnalyzer", data: dict, setup: _ShellParameters) -> dict[str, float]:
        """Fit a standard ellipsoid with the target structure's shared bounds and constraints."""
        structure = obj.structure
        ellipsoid = Structure3D(
            structure._coordinate, "Ellipsoid", structure._error_func_name, structure._error_method_name
        )
        source = structure.parameters
        params = ellipsoid.parameters.new()
        for name in source.keys() & params.keys():
            original = source.get_parameter(name)
            params.get_parameter(name).assign_bounds(original.lb, original.ub)
        for name in source.constraint_keys() & params.keys():
            params.add_equal_constraints(**{name: source._equal_constraints[name]})

        setup.apply(params)
        params.set_value(a=setup.radius)
        return obj.optimizer.fit(ellipsoid._error_method, params, func_kwargs=data).params
