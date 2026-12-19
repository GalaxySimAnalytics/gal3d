# Gal3D

一个用于构建和分析星系三维形态模型的 Python 库，面向数值模拟中的粒子数据，可用于研究星系的三维形态结构。

[English README](README.md)

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
[![MIT 许可证](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![文档](https://img.shields.io/badge/Docs-Read%20the%20Docs-brightgreen)](https://gal3d.readthedocs.io)
[![论文](https://img.shields.io/badge/Paper-ApJ%201008%20223-5bc0de)](https://doi.org/10.3847/1538-4357/ae994c)

## 目录

- [介绍](#介绍)
- [引用](#引用)
- [文档](#文档)
- [安装](#安装)
- [快速开始](#快速开始)
- [方法概览](#方法概览)
- [开发环境](#开发环境)
- [许可证](#许可证)

## 介绍

Gal3D 是一个用于构建和分析星系三维形态模型的 Python 库，面向数值模拟中的粒子数据，可用于研究星系的三维形态结构。

## 引用

如果您在研究中使用 Gal3D，请引用以下论文：

> Lu, S., & Du, M. 2026, ApJ, 1008, 223. doi:[10.3847/1538-4357/ae994c](https://doi.org/10.3847/1538-4357/ae994c)

BibTeX:

```bibtex
@article{Lu_2026,
    doi = {10.3847/1538-4357/ae994c},
    url = {https://doi.org/10.3847/1538-4357/ae994c},
    year = {2026},
    month = {sep},
    publisher = {The American Astronomical Society},
    volume = {1008},
    number = {2},
    pages = {223},
    author = {Lu, Shuai and Du, Min},
    title = {Gal3D: Superellipsoid Modeling of Radial Three-dimensional Galaxy Structure in IllustrisTNG and EAGLE Simulations},
    journal = {The Astrophysical Journal},
}
```

## 文档

完整文档见： [readthedocs](https://gal3d.readthedocs.io)

> [!NOTE]
> 文档源码仓库：[gal3d-docs](https://github.com/GalaxySimAnalytics/gal3d-docs)


## 安装

克隆仓库并以可编辑模式（-e）安装：

```bash
git clone https://github.com/GalaxySimAnalytics/gal3d.git
cd gal3d
pip install -e .
```

gal3d 依赖：

<details open>
<summary>依赖库</summary>

- **numpy**（数值计算）
- **scipy**（科学计算）
- **cython**（性能加速）
- **matplotlib**（可视化）
- **tqdm**（进度条显示）
- **h5py**（HDF5 文件支持）

</details>

<details>
<summary>可选优化器</summary>

- **lmfit** (推荐)
- **nlopt**
- **optimagic**
</details>

## 快速开始

```python
from gal3d.analyzer import Gal3DAnalyzer

analyzer = Gal3DAnalyzer.analyze(pos,mass)

model = analyzer.fit()
```
更详细的说明与示例请见 [gal3d-docs](https://gal3d.readthedocs.io)。


## 方法概览

![Method overview](./figure/gal3d_methodology.png)

Gal3D 的主方法是对等密度面进行 **superellipsoid** 拟合：

$$
f(x,y,z) = \Bigl[\Bigl(\frac{x}{a}\Bigr)^2\Bigr]^{S_a}
+\Bigl[\Bigl(\frac{y}{b}\Bigr)^2\Bigr]^{S_b}
+\Bigl[\Bigl(\frac{z}{c}\Bigr)^2\Bigr]^{S_c}.
$$

其中

$$
0.2 \leq S_a, S_b, S_c \leq 2 \quad \text{and} \quad a \ge b \ge c > 0
$$

等密度面的形状主要由以下参数描述:

- **椭率:**
  - $\epsilon_{ac} = 1 - \frac{c}{a}$
  - $\epsilon_{ab} = 1 - \frac{b}{a}$
  - $\epsilon_{bc} = 1 - \frac{c}{b}$
- **形状指数:**
  - $S_a, S_b, S_c$

与普通 ellipsoid 模型相比：

![Ellipsoid vs Superellipsoid](./figure/Ellipsoid_vs_SuperEllipsoid_model.png)



## 开发环境

[架构地图](docs/architecture.md)列出了模块职责、依赖检查和各类改动对应的测试。

推荐使用 [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`) 配置开发环境。


常用开发环境初始化方式如下。


**Linux / macOS**
```bash
git clone https://github.com/GalaxySimAnalytics/gal3d.git
cd gal3d
UV_PYTHON=3.12 make setup
```
**Windows** (PowerShell, 无 `make`):
```powershell
git clone https://github.com/GalaxySimAnalytics/gal3d.git
cd gal3d
uv sync --python 3.12 --locked --extra dev --extra tests --extra optimizer
uv run --no-sync pre-commit install
```

## 许可证

[MIT License](./LICENSE)
