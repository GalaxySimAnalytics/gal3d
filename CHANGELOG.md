# Changelog

## v1.0.0 (2026-07-21)

### Initial Release

Gal3D is a Python library for constructing and analyzing three-dimensional galaxy morphology models from simulated particle data.

#### Core Features

- **Superellipsoid fitting**: Fit iso-density surfaces with a superellipsoid model ($S_a, S_b, S_c$ shape indices), capturing boxy and disky isophotes beyond the ellipsoid approximation.
- **Iterative ellipsoid fitting**: Iterative shape-tensor method for ellipsoidal shell fitting, with both particle-based and density-field-based implementations.
- **Radial shape profiles**: Characterize galaxy morphology as a function of radius, including axis ratios ($\varepsilon_{ac}, \varepsilon_{ab}, \varepsilon_{bc}$) and shape indices.
- **2D projection**: Line-of-sight integration to produce projected stellar surface-density maps from the 3D model.
- **SPH density estimation**: Adaptive kernel density estimation for constructing continuous 3D density fields from particle data.

#### Optimization & Performance

- Multiple optimizer backends: `least_squares` (default), `lmfit`, `nlopt`, `optimagic`.
- Cython-accelerated core routines (density estimation, ray tracing, shape evaluation).
- OpenMP parallelism for rendering and density computation.
- Configurable thread count for multi-core performance.

#### I/O & Workflow

- HDF5 model I/O for saving and loading fitted models.
- Plugin-based architecture for extensibility (optimizers, model I/O, characterizers).
- Automatic workflow via `Gal3DAnalyzer.analyze(pos, mass)`.

#### Analysis & Visualization

- Galaxy structure characterization: disk, bar, bulge identification from radial profiles.
- 3D rendering and 2D projection visualization tools.
- Model result inspection with IPython/HTML table representations.
