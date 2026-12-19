# Gal3D architecture

Gal3D turns simulated particles or an analytic density into radial 3D models. The same Python objects serve notebooks, scripts and plugins. The release contract includes import paths, plugin class names, ordered parameters, compiled array conventions, result selection, HDF5 and generated type overloads. See [decisions](decisions.md) and the [work log](refactoring.md).

## Processing and ownership

```mermaid
flowchart LR
    arrays[Positions and masses] --> particles[Particles + DensityEstimator]
    particles --> field[SphField + MonotonRay]
    theory[TheoreticalDensityDistribution] --> field
    field --> analyzer[Gal3DAnalyzer]
    analyzer --> fit[FitWorkflow]
    particles --> fit
    theory --> fit
    fit --> structure[StructureCore / Structure3D]
    structure --> geometry[Coordinate + Geometry]
    structure --> optimizer[Optimizer + Parameters]
    fit --> models[ModelResult]
    models --> error[ErrorWorkflow]
    models --> characterize[Bar / Disk / Segment]
    models <--> io[ModelIO / HDF5]
    models --> projection[ModelProjector]
    particles --> image[ImageData]
    theory --> image
    projection --> image
    image --> plot[Plots and residuals]
```

Arrows above describe data flow. Import direction differs where a caller chooses a plugin. Each row below is a change boundary within `src/gal3d`.

| Owner and entry points | State, dependencies and invariants |
| --- | --- |
| `configuration.Config`, `log`, `_info` | The package exposes one mutable process config and logger. Config covers general, logger, SPH, LOS, rendering, ellipsoid and plugin discovery. JSON/YAML store these sections. Resetting settings and reconfiguring handlers are explicit operations. No service, credentials or environment-based application config. |
| `plugin.PluginManagerRegistry`, `PluginManager` | Manager classes register at import. Config supplies manager modules. Managers import implementation packages lazily. Registration order selects the first matching workflow. Display order is alphabetical. Nine managers include the four listed above for fitting, error, I/O and projection plus geometry, coordinates, density estimation, optimization and characterization. |
| `analyzer.Gal3DAnalyzer` | Composes a source, field, structure and optimizer. The high-level entry points apply overrides to a supplied analysis config. Component construction, field ranges and optimizer selection belong here. |
| `density.DensitySource`, `point`, `theoretical` | A callable density accepts 3D coordinates. Particles hold positions, mass, centering and an estimator. SPH owns a SciPy KDTree, native kernel inputs and per-estimator cached samples. Analytic distributions implement the same density contract. |
| `field.spherical_field` | Field instances hold sampled rays. SphVector caches reusable samplings and Voronoi data with a size bound. Explicit points bypass reuse. Ray interpolation uses LU_Mono and C++ PCHIP. |
| `shape` | StructureCore combines coordinate and geometry plugins. Structure3D adds fitting. WithParameter registers derived functions per concrete type. Order in PN drives native calls. Ellipsoid_S owns its shape-exponent integral table keyed by resolution. |
| `optimization.parameter`, `optimizer` | Parameters own values, bounds, constraints, errors and derived evaluation. OptimizerBase prepares the problem. SciPy and optional lmfit, NLopt and optimagic adapt solver-specific objectives and results. |
| `model_workflow` | FitWorkflowBase handles radii, warm starts and recoverable FitDataError. A scalar failure returns EmptyModelResult. A sequence skips bad radii and logs summaries. Particle and continuous tensors use different sampling and convergence rules. ErrorWorkflow selects uncertainty estimation. No transport retries. |
| `optimization.result`, `model_io` | Models, FreeModel and ModelResult own radial rows and structures. ModelIO plugins translate data and metadata. HDF5 owns groups, dataset layout and legacy rows. Keep file handles scoped to reads/writes. |
| `characterization` | Bar, Disk and experimental Segment consume radial profiles. Each owns a different measurement policy. |
| `visualization`, `optimization.resultplot` | LOS integration, particle histograms, native SPH rendering and model projection produce ImageData. Each projector owns its image cache. Matplotlib draws images, residuals and profile plots. Notebook HTML belongs to result presentation. |
| `util` and native code | Array conventions, bounded caching, error classes, signature handling, timers, terminal formatting and thread benchmarking. Cython extensions call C/C++ and OpenMP. Threads and numerical limits come from config. |
| `pyproject.toml`, `uv.lock`, `setup.py`, `.tools` | Python metadata, locked development environment, native compiler options and generated stubs. Ruff, mypy, pytest and coverage run against the source tree. Documentation builds live in the separate repository linked from the README. |

## Parallel development

Choose a row and its contract tests before editing. Coordinate changes to a manager, its implementation package and the generated overloads. Keep numerical kernels and their Python wrappers in the same review. Never commit editable-install binaries. Use separate worktrees and virtual environments when rebuilding extensions. Keep optional solver imports inside their adapters. Preserve the public facade imports used in notebooks and serialized models.

Run `uv sync --locked --extra tests --extra dev --extra optimizer`, then `uv run --no-sync ruff check --no-fix src/gal3d`, `uv run --no-sync mypy src/gal3d` and `uv run --no-sync pytest --cov=gal3d`. Keep the 80% threshold. Check a changed plugin with all optional backends installed before regenerating stubs.
