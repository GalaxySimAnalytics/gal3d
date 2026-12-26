"""Continuous single- and multi-component stellar density fitting.

For example, compare one through three families on the same quadrature::

    from gal3d.decomposition import build_field, fit_sequence
    from gal3d.visualization.show import plot_component_profiles, plot_component_projection

    field = build_field(pos, mass, velocities=vel)
    fits = fit_sequence(field, n_components=3)
    curves = plot_component_profiles(fits, radii)
    edge_on = plot_component_projection(fits[-1], particles=(pos, mass), plane="xz")

Use physical equal-volume radii for individual surface profiles. Use
``fits[-1].shell_profiles(edges)`` for component densities that add on
common spherical shells.
"""

from ._field import DensityField, build_field
from ._fit import FitOptions, FitStage, fit_components, fit_field, fit_sequence
from ._result import DecompositionResult

__all__ = [
    "DecompositionResult",
    "DensityField",
    "FitOptions",
    "FitStage",
    "build_field",
    "fit_components",
    "fit_field",
    "fit_sequence",
]
