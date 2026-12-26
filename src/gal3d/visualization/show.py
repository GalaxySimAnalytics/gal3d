"""
- show_image / show_contour: display helpers with consistent normalization reuse
- add_colorbar: attach colorbar to any ScalarMappable
- plot_component_profiles / plot_component_projection: inspect overlapping density fits
"""

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colorizer import ColorizingArtist
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import gaussian_filter

from .image import ImageData as ImageData

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from gal3d.decomposition import DecompositionResult


def show_image(
    imageData: np.ndarray | ImageData,
    extent: tuple[float, float, float, float] | None = None,
    axesObj: plt.Axes | None = None,
    scale: str = "linear",
    logscale: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "jet",
    clip: bool = True,
    noErase: bool = False,
) -> AxesImage:
    """
    Display a 2D image with optional scaling and color normalization.

    Parameters
    ----------
    imageData : 2D ndarray
        The image data to be displayed.
    extent : tuple, optional
        The bounding box in data coordinates as (left, right, bottom, top). Default is None.
    axesObj : matplotlib.axes.Axes, optional
        The axes object to plot the image on. If None, the current axes are used. Default is None.
    scale : str, optional
        Scaling to apply to the color normalization. Options are "linear", "log", "symlog", etc. Default is "linear".
    logscale : boolean, optional
        If True, use a log-scaled colorbar and log-spaced contours. Default is True.
    vmin : float, optional
        Minimum data value for color normalization. Default is the minimum value in imageData.
    vmax : float, optional
        Maximum data value for color normalization. Default is the maximum value in imageData.
    cmap : str, optional
        Colormap to use for the image. Default is "jet".
    noErase : bool, optional
        If True, do not clear the current figure before plotting. Default is False.

    Returns
    -------
    axesImg : matplotlib.image.AxesImage
        The image object created by imshow.
    """
    if isinstance(imageData, ImageData):
        im_arr = np.asarray(imageData.value).copy()
        extent = extent if extent is not None else imageData.extent
    else:
        im_arr = np.asarray(imageData).copy()

    if logscale:
        scale = "log"
    if scale == "linear":
        cont_color = colors.Normalize(vmin=vmin, vmax=vmax, clip=clip)
    elif scale == "log":
        vmin = vmin or np.percentile(im_arr[im_arr > 0], 1)
        vmax = vmax or np.max(im_arr[im_arr > 0])
        cont_color = colors.LogNorm(vmin=vmin, vmax=vmax, clip=clip)
    elif scale == "symlog":
        cont_color = colors.SymLogNorm(linthresh=1e-3, vmin=vmin, vmax=vmax, clip=clip)
    else:
        raise ValueError(f"Unsupported scale: {scale}")

    if axesObj is None:
        if not noErase:
            plt.clf()
        axesImg = plt.imshow(
            im_arr, interpolation="nearest", origin="lower", aspect="equal", extent=extent, norm=cont_color, cmap=cmap
        )
    else:
        axesImg = axesObj.imshow(
            im_arr, interpolation="nearest", origin="lower", aspect="equal", extent=extent, norm=cont_color, cmap=cmap
        )
    return axesImg


def show_contour(
    imageData: np.ndarray | ImageData,
    xs: np.ndarray | None = None,
    ys: np.ndarray | None = None,
    axesObj: plt.Axes | None = None,
    withfilter: bool = False,
    sigma: float | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    nlevels: int = 10,
    levels: np.ndarray | None = None,
    logscale: bool = True,
    noErase: bool = False,
    color: str = "k",
    linewidth: float = 0.5,
    linestyle: str = "-",
) -> QuadContourSet:
    """
    Contour-plot an image. Can auto-generate log- or linear-spaced levels.

    Parameters
    ----------
    imageData : 2D ndarray
        2D Numpy array
    xs : array-like
        x-coordinates of bin centres
    ys : array-like
        y-coordinates of bin centres
    axesObj : instance of matplotlib.axes.Axes, optional
        Axes instance to receive the plotting commands
    withfilter : boolean, optional
        If True, use gaussian_filter. Default is False.
    sigma: float, optional
        Used in gaussian_filter
    vmin : float, optional
        Minimum value to use for the color scale. Default is arr.min().
    vmax : float, optional
        Maximum value to use for the color scale. Default is arr.max().
    nlevels : int, optional
        Number of levels to use for contours. Default is 10.
    levels : sequence (tuple, list, or Numpy array) of float or None, optional
        contour intensity levels to be plotted (if log=True, then these should be
        log10 of the original values)
    logscale : boolean, optional
        If True, use a log-scaled colorbar and log-spaced contours. Default is True.
    noErase : bool, optional
        If True, draws the contours into an existing plot window without erasing
        existing content. Default is False.
    color : str, optional
        color for contour lines. Default is `k`.
    linewidth : float, optional
        lines width for contour lines. Default is 0.5.
    linestyle : str, optional
        line styles for contour lines. Default is `-`.

    Returns
    -------
    axesCont : QuadContourSet
    """
    if isinstance(imageData, ImageData):
        im_arr = np.asarray(imageData.value).copy()
        xs = xs if xs is not None else imageData.xs
        ys = ys if ys is not None else imageData.ys
    else:
        im_arr = np.asarray(imageData).copy()
        if xs is None or ys is None:
            raise ValueError("xs and ys must be provided when imageData is not an ImageData instance")

    if logscale:
        vmin = vmin or np.min(im_arr[im_arr > 0])
        vmax = vmax or np.max(im_arr[im_arr > 0])
        if levels is None:
            levels = np.logspace(np.log10(vmin), np.log10(vmax), nlevels)
        # cont_color = colors.LogNorm(vmin = vmin, vmax = vmax)
    else:
        vmin = vmin or np.min(im_arr)
        vmax = vmax or np.max(im_arr)
        if levels is None:
            levels = np.linspace(vmin, vmax, nlevels)
        # cont_color = colors.Normalize(vmin = vmin, vmax = vmax)
    levels = np.atleast_1d(levels)
    if withfilter:
        sigma = sigma or 1
        im_arr = gaussian_filter(im_arr, sigma=sigma)
    if axesObj is None:
        if not noErase:
            plt.clf()
        axesCont = plt.contour(xs, ys, im_arr, levels, colors=color, linewidths=linewidth, linestyles=linestyle)

    else:  # user supplied a matplotlib.axes.Axes object to receive the plotting commands
        axesCont = axesObj.contour(xs, ys, im_arr, levels, colors=color, linewidths=linewidth, linestyles=linestyle)
    return axesCont


def add_colorbar(
    mappable: ScalarMappable | ColorizingArtist,
    ax: plt.Axes | None = None,
    loc: str = "right",
    size: str = "5%",
    pad: float = 0.05,
    label_pad: float = 2,
    tick_label_size: float = 10,
) -> Colorbar:
    """
    Add a colorbar to a 'mappable' (ScalarMappable/ColorizingArtist) with flexible placement.

    Parameters
    ----------
    mappable : instance of object implementing "mappable" interface
        E.g., instance of Image, ContourSet, etc. -- basically any Artist subclass that
        inherits from the ScalarMappable mixin
        https://matplotlib.org/api/cm_api.html
    loc : str, optional
        location for colorbar -- one of "right", "left", "top", "bottom"
    size : str, optional
        relative size for colorbar as fraction of main plot, as a percentage (e.g. "2%")
    pad : float, optional
        padding between colorbar and main plot
    label_pad : str, optional
        padding between colorbar and its tick labels
    tick_label_size : float, optional
        font size for tick labels

    Returns
    -------
    cbar : instance of matplotlib.colorbar.Colorbar
        The generated colorbar

    Example
    -------
    >>> img = plt.imshow(data)
    >>> add_colorbar(img, loc="right")
    """
    if loc in ["top", "bottom"]:
        orient = "horizontal"
        if loc == "top":
            tickPos = "top"
        else:
            tickPos = "bottom"
    else:
        orient = "vertical"
        if loc == "left":
            tickPos = "left"
        else:
            tickPos = "right"
    axe = ax or cast("plt.Axes | None", getattr(mappable, "axes", None))
    if axe is None:
        raise ValueError("No axes found for colorbar. Pass ax=... or provide a mappable attached to an Axes.")
    fig = axe.figure
    divider = make_axes_locatable(axe)
    cbar_axes = divider.append_axes(loc, size=size, pad=pad)
    cbar = fig.colorbar(mappable, cax=cbar_axes, orientation=orient)

    # fiddle with tick label locations
    if loc in ["left", "right"]:
        cbar_axis = cbar_axes.yaxis
    else:
        cbar_axis = cbar_axes.xaxis
    cbar_axis.set_ticks_position(tickPos)
    cbar_axis.set_label_position(tickPos)
    cbar.ax.tick_params(labelsize=tick_label_size, pad=label_pad)
    return cbar


def plot_component_profiles(
    result: "DecompositionResult | tuple[DecompositionResult, ...]", radii: "ArrayLike"
) -> Figure:
    """Compare the surface profiles of one or more decompositions.

    Each fit occupies one column. Curves in a column refer to its own
    components, ordered as in the result. The x coordinates are positive
    physical equal-volume radii, measured separately for each family.
    Density is logarithmic. Center offsets are relative to each fit's origin.
    PA is omitted where the major axis is nearly degenerate (eps_ab < 0.05).
    The returned Matplotlib figure is left open for further customization.
    """
    fits = result if isinstance(result, tuple) else (result,)
    if not fits:
        raise ValueError("Provide at least one fitted model")
    r = np.asarray(radii, dtype=float)
    if r.ndim != 1 or r.size < 2 or np.any(np.diff(r) <= 0):
        raise ValueError("Provide at least two strictly increasing radii")
    profiles = [fit.profiles(r) for fit in fits]
    fields = (
        ("rho", r"$\rho$"),
        ("eps_ab", r"$\varepsilon_{ab}$"),
        ("eps_ac", r"$\varepsilon_{ac}$"),
        ("pa_deg", "PA (deg)"),
        ("inc_c_deg", "Tilt (deg)"),
        ("offset", r"$|\Delta C|$"),
        ("p_a", r"$p_a$"),
        ("p_b", r"$p_b$"),
        ("p_c", r"$p_c$"),
    )
    fig, panels = plt.subplots(
        len(fields),
        len(fits),
        squeeze=False,
        sharex=True,
        sharey="row",
        figsize=(max(6, 4 * len(fits)), 15),
        constrained_layout=True,
    )
    for col, (fit, profile) in enumerate(zip(fits, profiles, strict=True)):
        profile["offset"] = np.linalg.norm(profile["center"] - fit.origin, axis=-1)
        pa = profile["pa_deg"]
        pa[profile["eps_ab"] < 0.05] = np.nan
        pa[:, 1:][np.abs(np.diff(pa, axis=1)) > 90] = np.nan
        for row, (key, label) in enumerate(fields):
            ax = panels[row, col]
            if key == "rho":
                ax.set_yscale("log")
            if key.startswith("p_"):
                ax.axhline(2.0, color="0.6", linestyle=":", linewidth=1)
            for k, values in enumerate(profile[key]):
                ax.plot(r, values, linestyle=("-", "--", "-.")[k % 3], label=f"#{k + 1}")
            if col == 0:
                ax.set_ylabel(label)
            ax.grid(alpha=0.25)
        count = fit.n_components
        panels[0, col].set_title("Single component" if count == 1 else f"{count} components")
        panels[0, col].legend(ncol=count, fontsize="small")
        panels[-1, col].set_xscale("log")
        panels[-1, col].set_xlabel("Equal-volume radius")
    return fig


def plot_component_projection(
    result: "DecompositionResult",
    *,
    particles: "tuple[ArrayLike, ArrayLike] | None" = None,
    plane: str = "xy",
    half_width: float | None = None,
    half_depth: float | None = None,
    resolution: int = 96,
    cmap: str = "RdBu_r",
    vmin: float | None = None,
    vmax: float | None = None,
) -> Figure:
    """Project the components through a common box with a shared logarithmic scale.

    Parameters
    ----------
    result : DecompositionResult
        Model to integrate about its fitted origin.
    particles : tuple of array_like, optional
        Particle positions and masses in the same world coordinates as the
        model. If provided, show their mass per pixel area in the same box.
        Model values are sight-line integrals through pixel centers.
    plane : {"xy", "xz", "yz"}
        Horizontal and vertical axes in the fixed fitting frame.
    half_width, half_depth : float, optional
        Positive physical distances from the origin to the image edge and
        line-of-sight limit. The default half-width is 8.4 times the model
        scale (three stellar half-mass radii for a particle fit). The default
        half-depth equals the half-width. The entire box is integrated,
        including any part outside the original fitting aperture.
    resolution : int
        Number of pixels along each image axis.
    cmap : str
        Matplotlib color map for surface mass density.
    vmin, vmax : float, optional
        Color limits in linear surface density units, shared by all panels.
        Defaults use the total and any particle map, so a faint component's
        outskirts do not flatten the contrast of the entire figure.

    Returns
    -------
    matplotlib.figure.Figure
        Total surface density followed by each component for multi-component
        fits. The images are in units of input mass per input length squared.
    """
    plane = plane.lower()
    if plane not in ("xy", "xz", "yz"):
        raise ValueError("plane must be xy, xz or yz")
    width = 8.4 * result.scale if half_width is None else half_width
    depth = width if half_depth is None else half_depth
    if not (0 < width < np.inf and 0 < depth < np.inf):
        raise ValueError("half_width and half_depth must be finite and positive")
    if any(value is not None and not 0 < value < np.inf for value in (vmin, vmax)):
        raise ValueError("color limits must be finite and positive")
    # LOSIntegrator rotates about zero. Translate the model there first,
    # then send camera coordinates along the selected world-space axes.
    model = replace(result, origin=np.zeros(3))
    horizontal, vertical = (model.frame[:, "xyz".index(axis)] for axis in plane)
    rotation = np.column_stack((horizontal, vertical, np.cross(horizontal, vertical)))
    limits = (-width, width)
    maps, titles = [], []
    if particles is not None:
        from .hist2d import hist_2d

        pos, mass = (np.asarray(values, dtype=float) for values in particles)
        if pos.ndim != 2 or pos.shape[1] != 3 or mass.shape != (len(pos),):
            raise ValueError("Expected particle positions (N, 3) and masses (N,)")
        if not np.isfinite(pos).all() or not np.isfinite(mass).all() or np.any(mass < 0):
            raise ValueError("Positions and masses must be finite with nonnegative masses")
        x, y, z = ((pos - result.origin) @ rotation).T
        inside = np.abs(z) <= depth
        data = hist_2d(x[inside], y[inside], weights=mass[inside], nbins=resolution, x_range=limits, y_range=limits)
        maps.append(data.value)
        titles.append("Particles")
    components = []
    for k in range(model.n_components):
        projection = model.component(k).project_2d_los(
            limits, limits, resolution=resolution, rotation_matrix=rotation, z_range=(-depth, depth), nz_max=32769
        )
        components.append(projection.value)
    maps.append(np.sum(components, axis=0))
    titles.append("Total")
    norm = colors.LogNorm(vmin, vmax)
    norm.autoscale_None(np.stack(maps).ravel())
    if norm.vmin is None or norm.vmax is None or norm.vmin > norm.vmax:
        raise ValueError("the lower color limit must not exceed the upper color limit")
    if model.n_components > 1:
        maps.extend(components)
        titles.extend(f"Component #{k + 1}" for k in range(model.n_components))
    fig, panels = plt.subplots(1, len(maps), figsize=(4 * len(maps) + 1, 4), squeeze=False, constrained_layout=True)
    for ax, image, title in zip(panels[0], maps, titles, strict=True):
        artist = ax.imshow(image, origin="lower", extent=(*limits, *limits), cmap=cmap, norm=norm)
        ax.set(title=title, xlabel=plane[0], ylabel=plane[1])
    fig.colorbar(artist, ax=panels[0].tolist(), label="Surface density", shrink=0.8)
    return fig
