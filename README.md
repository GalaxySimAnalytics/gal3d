### Introduction

Gal3D is a Python library for constructing and analyzing three-dimensional galaxy morphology models. It is designed for building 3D models from simulated particle data and for studying the intrinsic structure of galaxies in simulations.

[中文 README](README_cn.md)

### Documentation

The documentation is available at [readthedocs](https://gal3d.readthedocs.io).

> [!NOTE]
> Documentation source: [gal3d-docs](https://github.com/GalaxySimAnalytics/gal3d-docs)



### Installation

Clone the repository and install in editable (-e) mode:

```bash
git clone https://github.com/GalaxySimAnalytics/gal3d.git
cd gal3d
pip install -e .
```

**gal3d** depends on the following libraries:

<details open>
<summary>Dependencies</summary>

- **numpy** (numerical computations)
- **scipy** (scientific computing)
- **cython** (performance acceleration)
- **matplotlib** (visualization)
- **tqdm** (progress bars)
- **h5py** (HDF5 file support)

</details>

<details>
<summary>Optional optimizers</summary>

- **lmfit** (recommended)
- **nlopt**
- **optimagic**
</details>




### Quick Start

```python
from gal3d.analyzer import Gal3DAnalyzer

analyzer = Gal3DAnalyzer.analyze(pos,mass)
model = analyzer.fit()
```

See [gal3d-docs](https://gal3d.readthedocs.io) for detailed documentation and examples.


### Method Overview

![Method overview](./figure/gal3d_methodology.png)

The fiducial method is to fit isodensity surfaces with a **superellipsoid** model:

$$
f(x,y,z) = \Bigl[\Bigl(\frac{x}{a}\Bigr)^2\Bigr]^{S_a}
+\Bigl[\Bigl(\frac{y}{b}\Bigr)^2\Bigr]^{S_b}
+\Bigl[\Bigl(\frac{z}{c}\Bigr)^2\Bigr]^{S_c}.
$$

where

$$
0.2 \leq S_a, S_b, S_c \leq 2 \quad \text{and} \quad a \ge b \ge c > 0
$$

The equal-density surface is characterized by:

- **Ellipticity:**
  - $\epsilon_{ac} = 1 - \frac{c}{a}$
  - $\epsilon_{ab} = 1 - \frac{b}{a}$
  - $\epsilon_{bc} = 1 - \frac{c}{b}$
- **Shape Indices:**
  - $S_a, S_b, S_c$

Compared to the ellipsoid model:

![Ellipsoid vs Superellipsoid](./figure/Ellipsoid_vs_SuperEllipsoid_model.png)



### Development Setup

Prerequisites: [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)

then run the following commands to set up the development environment:

**Linux / macOS**
```bash
git clone https://github.com/GalaxySimAnalytics/gal3d.git
cd gal3d
make setup
```
**Windows** (PowerShell, no `make`):
```powershell
git clone https://github.com/GalaxySimAnalytics/gal3d.git
cd gal3d
uv sync --extra dev --extra tests --extra optimizer
uv run pre-commit install
```

### License

[MIT License](./LICENSE)