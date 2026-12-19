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
| `plugin.PluginManagerRegistry`, `PluginManager` | Manager classes register at import. Config supplies manager modules. Managers import implementation packages lazily. Registration order selects the first matching workflow. Display order is alphabetical. Nine managers cover fitting, uncertainty, model I/O, projection, geometry, coordinates, density estimation, optimization and characterization. |
| `analyzer.Gal3DAnalyzer` | Composes a source, field, structure and optimizer. The high-level entry points apply overrides to a supplied analysis config. Component construction, field ranges and optimizer selection belong here. |
| `density.DensitySource`, `point`, `theoretical` | A callable density accepts 3D coordinates. Particles hold positions, mass, centering and an estimator. SPH owns a SciPy KDTree, native kernel inputs and per-estimator cached samples. Analytic distributions implement the same density contract. |
| `field.spherical_field` | Field instances hold sampled rays. SphVector caches reusable samplings and Voronoi data with a size bound. Explicit points bypass reuse. Ray interpolation uses LU_Mono and C++ PCHIP. |
| `shape` | StructureCore combines coordinate and geometry plugins. Structure3D.prepare_fit binds a geometry-specific objective to an independent working set. A selected model row retains its constraints outside the solver vector. WithParameter registers derived functions per concrete type. Order in PN drives native calls. Ellipsoid_S owns its shape-exponent integral table keyed by resolution. |
| `optimization.parameter`, `optimizer` | Parameters own values, bounds, constraints, errors and derived evaluation. Shallow copies detach keys and rules, while metadata values such as particle arrays remain shared. OptimizerBase.bind_objective prepares the problem. SciPy and optional lmfit, NLopt and optimagic adapt solver-specific objectives and results. |
| `model_workflow` | FitWorkflowBase handles radii, warm starts and recoverable FitDataError. A scalar failure returns EmptyModelResult. A sequence skips bad radii and logs summaries. Particle and continuous tensors use different sampling and convergence rules. ErrorWorkflow selects uncertainty estimation. No transport retries. |
| `optimization.result`, `model_io` | Models, FreeModel and ModelResult own radial rows and structures. ModelIO plugins translate data and metadata. HDF5 owns groups, dataset layout and legacy rows. Keep file handles scoped to reads/writes. |
| `characterization` | Bar, Disk and experimental Segment consume radial profiles. Each owns a different measurement policy. |
| `visualization`, `optimization.resultplot` | LOS integration, particle histograms, native SPH rendering and model projection produce ImageData. Each projector owns its image cache. Requests with extra options bypass reuse. ImageData stores values in (y, x) order. Matplotlib draws images, residuals and profile plots. Notebook HTML belongs to result presentation. |
| `util` and native code | Array conventions, bounded caching, error classes, signature handling, timers, terminal formatting and thread benchmarking. Cython extensions call C/C++ and OpenMP. OpenMP wrappers use _threads.pxi to read and validate the current thread setting. Python SPH checks neighbor availability and array layout before calling the kernel. |
| `pyproject.toml`, `uv.lock`, `setup.py`, `.tools` | Python metadata, locked development environment, native compiler options and generated stubs. Ruff, mypy, pytest and coverage run against the source tree. Documentation builds live in the separate repository linked from the README. |

## Parallel development

Choose a row and its contract tests before editing. Coordinate changes to a manager, its implementation package and the generated overloads. Keep numerical kernels and their Python wrappers in the same review. Never commit editable-install binaries. Use separate worktrees and virtual environments when rebuilding extensions. Keep optional solver imports inside their adapters. Preserve the public facade imports used in notebooks and serialized models.

## Import graph and checks

Run `python tests/test_architecture.py > dependencies.dot` in the repository root. The generated Graphviz graph has 90 source modules and 219 explicit internal edges here. Arrows run from importer to dependency. Dashed arrows show 26 function-local imports. Regenerate the graph after changing imports. Counts describe this revision and do not constrain new modules.

Pytest also accounts for implicit package initialization when a dependency crosses a package boundary. The scanner reads Python ASTs, direct Cython imports and the shared include. It ignores type-checking branches. It checks ordinary imports and the current Cython syntax, with dynamic plugin discovery covered separately by registry and stub tests. See [the allowed deferred calls](decisions.md#6-guard-imports-and-the-release-surface).

Run `uv sync --python 3.12 --locked --extra tests --extra dev --extra optimizer` in a new worktree. Run `make check` and `make test` before integration. On systems without Make the commands are

```sh
uv run --no-sync ruff check --no-fix
uv run --no-sync ruff format --check
uv run --no-sync python .tools/check_types.py
uv run --no-sync python .tools/generate_plugin_stubs.py --check
uv run --no-sync pytest tests/ --cov=gal3d --cov-report=term-missing
```

Keep all optional optimizers installed for stub generation. Run the generator without `--check` after changing plugin signatures, then review the generated diff. Run `uv build --python 3.12` to build an sdist and compile its wheel. The pull request job installs that wheel and reruns the native module, type marker and registry tests against it. Use the checkout for the full data suite. The TNG50 sample is tracked in Git and excluded from distributions.

## Contract tests by change

| Change | Start with these tests in `tests/` |
| --- | --- |
| Configuration, logging and plugin selection | `test_config.py`, `test_display_logging.py`, `test_plugin_registry.py`, `test_architecture.py` |
| Analyzer defaults and fitting | `test_analyzer.py`, `test_ellipsoid_fit.py`, `test_ellipsoid_iteration.py`, `test_fit_aggregation.py` |
| Axes, coordinates and constraint handling | `test_geometry_plugins.py`, `test_coordinates_plugins.py`, `test_shape_structures.py`, `test_parameters.py` |
| Solver adapters and persisted results | `test_optimizer_plugins.py`, `test_model_io.py`, `test_model_collections.py` |
| Particle and analytic density, images and caching | `test_particles.py`, `test_sph_estimator.py`, `test_theoretical.py`, `test_density_render.py`, `test_projector_cache.py` |
| End-to-end modeling, characterization and plotting | `test_common_usage.py`, `test_fixtures.py` |
| Package contents and incremental native builds | `test_native_build.py`, `test_build_cleanup.py` |
