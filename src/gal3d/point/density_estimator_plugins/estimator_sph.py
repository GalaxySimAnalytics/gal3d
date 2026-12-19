import logging
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import KDTree

from gal3d.configuration import config
from gal3d.point.density_estimator import DensityEstimatorBase
from gal3d.util.func_signature import func_optional_key, update_dict_value

from .compute_pa_cy import sph_density, sph_gradient

logger = logging.getLogger("gal3d.particle.density_estimator.DensityEstimatorSPH")


__all__ = ["DensityEstimatorSPH"]


class DensityEstimatorSPH(DensityEstimatorBase):
    """SPH-like density estimator based on KD-tree neighbor queries.

    This estimator uses a :class:`scipy.spatial.KDTree` to query nearby particles
    and evaluates the target parameter and its gradient with SPH-style kernels.

    Notes
    -----
    Density and gradient evaluation require all requested neighbors. Missing
    neighbors (too few particles or too small a cutoff) raise ``ValueError``.
    ``get_hsm`` reports the KD-tree distance, including infinity for missing
    neighbors.
    """

    def __init__(
        self, pos: ArrayLike, mass: np.ndarray, k_nearest: int | None = None, r_cut: float | None = None, **kwargs: Any
    ):
        """
        Parameters
        ----------
        pos: ndarray, shape(n,3)
            The coordinates (x, y, z) of the n data points.
        mass: array, shape(n,)
            The property of the n points, such as mass.
        k_nearest: int, optional
            The number of nearest points used to estimate the target parameter.
        r_cut: float, optional
            The maximum distance to consider for neighbors. If None, no distance cutoff is applied.
        **kwargs: dict, optional
            Additional keyword arguments passed to the KDTree constructor and query methods.
        """
        super().__init__(pos, mass)

        build_options = func_optional_key(KDTree)
        query_options = func_optional_key(KDTree.query)
        build_options["leafsize"] = config.densitysph.leafsize
        query_options["workers"] = config.densitysph.workers
        query_options["k"] = k_nearest if k_nearest is not None else config.densitysph.k_neighbors
        if r_cut:
            query_options["distance_upper_bound"] = r_cut

        logger.debug("cpu nums: %d", query_options["workers"])
        build_options = update_dict_value(build_options, kwargs)
        self._tree_query_options = update_dict_value(query_options, kwargs)
        changed = {key: build_options[key] for key in ("leafsize", *kwargs) if key in build_options}
        changed["workers"] = self._tree_query_options["workers"]
        logger.debug("Build KDTree with options: %s", changed)
        self.tree = KDTree(self.pos, **build_options)

    def _query(self, target_pos: ArrayLike, options: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize targets and apply per-call overrides without changing the estimator defaults."""
        positions = np.asarray(self.pos) if target_pos is self.pos else self.to_3d_array(target_pos)
        query = update_dict_value(self._tree_query_options, options) if options else self._tree_query_options
        if np.min(query["k"]) < 1:
            raise ValueError("KDTree neighbor ranks must be positive.")
        distances, indices = self.tree.query(positions, **query)
        return positions, distances, indices

    def _validate_neighbors(self, indices: np.ndarray, k: Any) -> None:
        """Check array dimensions and offsets before passing raw pointers to sph_density.h."""
        count = self.tree.n
        if np.shape(self.mass) != (count,) or np.shape(self.pos) != (count, 3):
            raise ValueError("SPH requires one mass and one 3D position per particle in the KDTree.")
        if indices.ndim != 2 or not indices.shape[1]:
            raise ValueError("SPH requires a neighbor matrix. Use k >= 2 or a sequence of neighbor ranks.")
        # The kernels calculate flat offsets into neighbors and xyz arrays with C int.
        if max(indices.size, 3 * len(indices), 3 * count) > np.iinfo(np.intc).max:
            raise ValueError("SPH arrays exceed the native index range.")

        # KDTree pads missing neighbors with index count. For scalar k, padding
        # is always at the end. Explicit ranks can request neighbors in any order.
        check = indices[:, -1] if np.isscalar(k) else indices
        if check.max(initial=-1) >= count:
            raise ValueError("SPH query has missing neighbors. Reduce k or increase the distance cutoff.")

    def _evaluate(self, target_pos: ArrayLike, options: dict[str, Any], *, gradient: bool) -> np.ndarray:
        """Prepare the contiguous, aligned buffers read by the two native SPH kernels."""
        targets, distances, indices = self._query(target_pos, options)
        self._validate_neighbors(indices, options.get("k", self._tree_query_options["k"]))
        if len(targets) == 0:
            return np.empty((0, 3) if gradient else (0,), dtype=np.float64)
        distances = np.require(distances, dtype=np.float64, requirements=("C", "A"))
        indices = np.require(indices, dtype=np.int32, requirements=("C", "A"))
        mass = np.require(self.mass, dtype=np.float64, requirements=("C", "A"))
        hsm = np.require(self.hsm, dtype=np.float64, requirements=("C", "A"))
        if not gradient:
            return sph_density(distances, indices, mass, hsm)

        positions = np.require(self.pos, dtype=np.float64, requirements=("C", "A"))
        targets = positions if targets is self.pos else np.require(targets, dtype=np.float64, requirements=("C", "A"))
        return sph_gradient(distances, indices, mass, positions, hsm, targets)

    def get_hsm(self, target_pos: ArrayLike, **kwargs: Any) -> np.ndarray:
        """
        Estimate the half-smooth length at the target positions.

        Parameters
        ----------
        target_pos: ndarray, shape(m,3)
            The target positions (x, y, z) where the half-smooth length is to be estimated.
        **kwargs: dict, optional
            Additional keyword arguments passed to the KDTree query method.

        Returns
        -------
        results: array, shape(m,)
            The estimated half-smooth lengths at the target positions.
        """
        _, distances, _ = self._query(target_pos, kwargs)
        if distances.ndim == 1:  # KDTree squeezes the neighbor axis for scalar k=1.
            return distances
        # The cached vector must not retain the entire (n, k) distance matrix.
        return distances[:, -1].copy()

    def get_parameter(self, target_pos: ArrayLike, **kwargs: Any) -> np.ndarray:
        """
        Estimate the parameter value at the target positions.

        Parameters
        ----------
        target_pos : ndarray of shape (m, 3)
            The target positions (x, y, z) where the parameter values are to be estimated.
        **kwargs
            Additional keyword arguments passed to the KDTree query method.

        Returns
        -------
        results : ndarray of shape (m,)
            The estimated parameter values at the target positions.
        """
        return self._evaluate(target_pos, kwargs, gradient=False)

    def get_gradient(self, target_pos: ArrayLike, **kwargs: Any) -> np.ndarray:
        """
        Estimate the gradient of the parameter at the target positions.

        Parameters
        ----------
        target_pos: ndarray, shape(m,3)
            The target positions (x, y, z) where the gradient is to be estimated.
        **kwargs: dict, optional
            Additional keyword arguments passed to the KDTree query method.

        Returns
        -------
        gradient: array, shape(m, 3)
            The estimated gradients at the target positions.
        """
        return self._evaluate(target_pos, kwargs, gradient=True)
