import logging
from typing import Any

import numpy as np
from scipy import integrate
from tqdm import tqdm

from gal3d.optimization.result import Models
from gal3d.util.array_operate import Rotate
from gal3d.visualization.model_projector import ModelProjectorBase
from gal3d.visualization.show import ImageData

logger = logging.getLogger("gal3d.visualization.ModelProjector")


class ProjectorLineIntegration(ModelProjectorBase):
    def __init__(
        self, model: Models, model_cric: float | None = None, sigma_clip: float = 2, cache_len: int = 100, **kwargs: Any
    ):
        super().__init__(cache_len=cache_len)

        self.model = model
        try:
            self.model_sel = np.arange(len(self.model["parameter"]))
        except KeyError as err:
            raise KeyError("The model dictionary must contain the key 'parameter'.") from err

        sel = kwargs.get("sel", np.ones(len(self.model_sel), dtype=np.bool_))
        # cost-based filtering — only when the model has optimization results
        cost = getattr(self.model, "cost", None)
        if cost is not None:
            cost = np.asarray(cost)
            if model_cric:
                sel = sel & (cost < model_cric)
            if sigma_clip:
                me = np.mean(cost)
                std = np.std(cost)
                sel = sel & (cost < me + sigma_clip * std)
        removed_count = np.sum(~sel)
        if removed_count:
            logger.info("Projector removed %d steps with relatively large fit error", removed_count)
            self.model_sel = self.model_sel[sel]

    def _setup_grid(self, x_range, y_range, nbins):
        """Set up the projection grid and calculate bin centers."""
        deproject_array = np.ones((nbins, nbins), dtype=np.float64)
        cen_indices = np.array(deproject_array.shape) / 2 - 0.5
        indices = np.transpose(np.nonzero(deproject_array))
        pos = np.zeros((nbins * nbins, 2), dtype=np.float64)

        xs = np.linspace(x_range[0], x_range[1], nbins + 1)
        ys = np.linspace(y_range[0], y_range[1], nbins + 1)
        xs = 0.5 * (xs[:-1] + xs[1:])
        ys = 0.5 * (ys[:-1] + ys[1:])

        pos[:, 0] = (indices - cen_indices)[:, 0] * (x_range[1] - x_range[0]) / nbins
        pos[:, 1] = (indices - cen_indices)[:, 1] * (y_range[1] - y_range[0]) / nbins

        return indices, pos, xs, ys

    def _prepare_sight_lines(self, pos, z_range, rotation=None):
        """Prepare the sight lines for integration."""
        pos1 = np.zeros((len(pos), 3))
        pos2 = np.zeros((len(pos), 3))

        pos1[:, 0] = pos[:, 0]
        pos1[:, 1] = pos[:, 1]
        pos1[:, 2] = z_range[1]

        pos2[:, 0] = pos[:, 0]
        pos2[:, 1] = pos[:, 1]
        pos2[:, 2] = z_range[0]
        if rotation is not None:
            pos1 = Rotate(pos1, rotation)
            pos2 = Rotate(pos2, rotation)

        return pos1, pos2

    def _calculate_intersections(self, pos1, pos2):
        """Calculate intersections between sight lines and model components."""
        model_sel = self.model_sel
        if len(model_sel) == 0:
            raise ValueError("model_sel is empty. Ensure that the selection criteria result in a non-empty model_sel.")

        n = len(pos1)
        intersections: list[list[float]] = [[] for _ in range(n)]
        parameters: list[list[float]] = [[] for _ in range(n)]

        para = self.model["parameter"]
        quick_line_intersect = self.model[int(model_sel[-1])].quick_line_intersect

        alll = quick_line_intersect(pos1=pos1, pos2=pos2)
        ind = np.arange(n)
        ind_in = ind[(alll[:, 0] > 0.0)]
        ind_total = ind_in.copy()

        for i in tqdm(model_sel[::-1], desc="Intersecting"):
            model_i = self.model[int(i)]
            sec = model_i.quick_line_intersect(pos1=pos1[ind_in], pos2=pos2[ind_in])
            sel = sec[:, 0] > 0.0
            tar = ind_in[sel]
            sec = sec[sel]
            p = para[i]
            for idx, j in enumerate(tar):
                intersections[j].extend([sec[idx][0], sec[idx][1]])
                parameters[j].extend([p, p])
            ind_in = tar

        return intersections, parameters, ind_total

    def _integrate_profiles(self, intersections, parameters, ind_total, indices, nbins):
        """Integrate profiles along sight lines to create the final image."""
        deproject_array = np.zeros((nbins, nbins), dtype=np.float64)
        for i in tqdm(ind_total, desc="Integrating Profiles"):
            x = np.array(intersections[i])
            y = np.array(parameters[i])
            if len(x) == 0:
                continue
            xsort = np.argsort(x)
            inte = integrate.trapezoid(y[xsort], x[xsort])
            deproject_array[tuple(indices[i])] = inte
        return deproject_array

    def _image(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        nbins: int = 100,
        z_range: tuple[float, float] = (-20, 20),
        rotation: np.ndarray | None = None,
        **kwargs: Any,
    ) -> ImageData:
        """
        Generate a 2D projection image by integrating along a specified line of sight.

        Parameters
        ----------
        x_range (tuple):
            The range of x-coordinates (min, max) for the projection.
        y_range (tuple):
            The range of y-coordinates (min, max) for the projection.
        nbins (int):
            The number of bins for the x and y axes (default is 100).
        z_range (tuple):
            The range of z-coordinates (min, max) for the integration (default is (-20, 20)).
        rotation (numpy.ndarray):
            A 3x3 rotation matrix to apply to the coordinates (default is identity matrix).

        Returns
        -------
        tuple: A tuple containing:
            - deproject_array.T (numpy.ndarray): The transposed 2D array of integrated values.
            - xs (numpy.ndarray): The x-coordinates of the bin centers.
            - ys (numpy.ndarray): The y-coordinates of the bin centers.
        """
        # Set up projection grid
        indices, pos, xs, ys = self._setup_grid(x_range, y_range, nbins)

        # Prepare sight lines
        pos1, pos2 = self._prepare_sight_lines(pos, z_range, rotation)

        # Calculate intersections
        intersections, parameters, ind_total = self._calculate_intersections(pos1, pos2)

        # Integrate profiles
        deproject_array = self._integrate_profiles(intersections, parameters, ind_total, indices, nbins)

        return ImageData(value=deproject_array.T, xs=xs, ys=ys, xrange=x_range, yrange=y_range)
