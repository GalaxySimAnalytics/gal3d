"""Progressively fit overlapping stellar density families on a shared field."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._basis import Basis
from ._field import DensityField, _integer, build_field
from ._initial import initial_controls
from ._mixture import Mixture
from ._result import DecompositionResult
from ._split import STARTS, split

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


@dataclass(frozen=True)
class FitOptions:
    """Iteration budgets for the initial family and each subsequent split.

    The new family initially has ellipsoidal surfaces. Its exponents are
    released during optimization. Each start uses a reduced field during
    warmup, followed by candidate_steps on the full field. Only the best
    start receives refine_steps. The starts describe initial geometry and
    impose no restriction on the final shapes.

    By default the requested number of components is fitted. Set
    min_relative_gain to stop before a split that fails to reduce the
    training loss by this fraction. This is an in-sample heuristic.
    """

    single_steps: int = 56
    warmup_steps: int = 12
    candidate_steps: int = 11
    refine_steps: int = 15
    starts: tuple[str, ...] = STARTS
    min_relative_gain: float | None = None

    def __post_init__(self) -> None:
        """Validate budgets and split strategies before building trial models."""
        _integer(self.single_steps, "single_steps", 1)
        _integer(self.warmup_steps, "warmup_steps", 0)
        _integer(self.candidate_steps, "candidate_steps", 1)
        _integer(self.refine_steps, "refine_steps", 0)
        names = tuple(self.starts)
        if not names or any(name not in STARTS for name in names) or len(set(names)) != len(names):
            raise ValueError(f"starts must be a nonempty selection of distinct names from {STARTS}")
        object.__setattr__(self, "starts", names)
        if self.min_relative_gain is not None and not 0 <= self.min_relative_gain < 1:
            raise ValueError("min_relative_gain must be in [0, 1)")


@dataclass(frozen=True)
class FitStage:
    """Diagnostics for one component count, using the full quadrature.

    candidate_losses are measured before refinement. selected is the
    zero-based index of the winning start. loss_history includes the
    initial loss of that start and every full-field sweep through refinement.
    """

    n_components: int
    start_names: tuple[str, ...]
    candidate_losses: tuple[float, ...]
    selected: int
    loss_history: tuple[float, ...]


def _add_component(
    basis: Basis, field: DensityField, previous: DecompositionResult, options: FitOptions
) -> tuple[Mixture, FitStage]:
    small = field.subsample(10)
    parent = Mixture(basis, small.points, previous.controls)
    scores = []
    best = None
    for name in options.starts:
        trial = Mixture(basis, small.points, split(parent, name))
        trial.run(options.warmup_steps, ellipsoid_steps=min(3, options.warmup_steps))
        candidate = Mixture(basis, field.points, trial.x)
        history = candidate.run(options.candidate_steps)
        scores.append(candidate.loss)
        if best is None or candidate.loss < best.loss:
            best = candidate
            best_history = history
    if best is None:
        raise ValueError("At least one split strategy is required")
    refinement = best.run(options.refine_steps)
    stage = FitStage(best.count, options.starts, tuple(scores), int(np.argmin(scores)), best_history + refinement[1:])
    return best, stage


def _result(field: DensityField, state: Mixture, stages: list[FitStage]) -> DecompositionResult:
    mass = field.points[:, 3] @ state.values
    order = np.argsort(-mass, kind="stable")
    return DecompositionResult(
        controls=state.x[order],
        origin=field.origin,
        frame=field.frame,
        scale=field.scale,
        total_mass=field.total_mass,
        mass_fractions=mass[order] / mass.sum(),
        loss=state.loss,
        diagnostics=tuple(stages),
    )


def fit_sequence(
    field: DensityField, n_components: int = 3, *, options: FitOptions | None = None
) -> tuple[DecompositionResult, ...]:
    """Fit one through n_components families, returning each accepted stage.

    Minimize the volume-weighted squared difference between the natural log
    of the summed model and the natural log of the density field. There is
    no radial smoothing term. Each family's surfaces must remain strictly
    nested with decreasing density. Distinct families may overlap freely.

    Results are sorted by decreasing model mass within the field aperture
    independently at each stage. Their indices do not identify physical
    structures or correspond across stages.
    """
    count = _integer(n_components, "n_components", 1)
    opts = options if options is not None else FitOptions()
    basis = Basis()
    state = Mixture(basis, field.points, initial_controls(basis, field.points)[None])
    history = state.run(opts.single_steps, ellipsoid_steps=min(8, opts.single_steps // 2))
    stages = [FitStage(1, ("single",), (state.loss,), 0, history)]
    results = [_result(field, state, stages)]
    for _ in range(1, count):
        state, stage = _add_component(basis, field, results[-1], opts)
        threshold = opts.min_relative_gain
        if threshold is not None and state.loss >= (1 - threshold) * results[-1].loss:
            break
        stages.append(stage)
        results.append(_result(field, state, stages))
    return tuple(results)


def fit_field(field: DensityField, n_components: int = 2, *, options: FitOptions | None = None) -> DecompositionResult:
    """Return the final stage of :func:`fit_sequence` on a reusable density field."""
    return fit_sequence(field, n_components, options=options)[-1]


def fit_components(
    pos: ArrayLike,
    mass: ArrayLike,
    n_components: int = 2,
    *,
    center: ArrayLike | None = None,
    frame: ArrayLike | None = None,
    velocities: ArrayLike | None = None,
    neighbors: int = 64,
    power: int = 12,
    seed: int = 328,
    options: FitOptions | None = None,
) -> DecompositionResult:
    """Fit stellar particles with overlapping nested superellipsoid families.

    See :func:`build_field` for particle units, orientation, sampling and
    density estimation. Use :func:`fit_sequence` to retain intermediate
    models. The result is a callable density in the input coordinate system.
    """
    count = _integer(n_components, "n_components", 1)
    field = build_field(
        pos, mass, center=center, frame=frame, velocities=velocities, neighbors=neighbors, power=power, seed=seed
    )
    return fit_field(field, count, options=options)
