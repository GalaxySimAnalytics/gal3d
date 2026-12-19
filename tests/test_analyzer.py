"""High-level configuration, source selection and workflow dispatch."""

from unittest.mock import Mock

import numpy as np
import pytest

from gal3d.analyzer import FieldCfg, Gal3DAnalyzer, Gal3DAnalyzerCfg
from gal3d.point import Particles
from gal3d.theoretical import PlummerSphere


@pytest.fixture
def cfg():
    cfg = Gal3DAnalyzerCfg(field=FieldCfg(num_ray_min=16, num_ray_max=32, num_ray_scale=40, profile_num_p=30))
    cfg.optimizer.preferred_plugin = "OptimizerScipy"
    cfg.optimizer.preferred_method = "Powell"
    cfg.structure.geometry = "Ellipsoid"
    return cfg


def test_particle_overrides_and_automatic_outer_boundary(cfg):
    pos = np.random.default_rng(42).normal(size=(1000, 3))
    analyzer = Gal3DAnalyzer.analyze(pos, np.ones(len(pos)), config=cfg, recenter=False, inner=0.2, inner_mode="dist")
    assert analyzer.config is cfg
    assert cfg.particle.recenter is False
    assert (cfg.field.inner, cfg.field.inner_mode, cfg.field.outer) == (0.2, "dist", None)
    assert isinstance(analyzer.density_source, Particles)
    assert analyzer.field.density_source is analyzer.density_source
    assert analyzer.field.rays.num == 25
    np.testing.assert_allclose(analyzer.field.outer_r, np.percentile(analyzer.density_source.r, 95))
    assert analyzer.structure.geometry_name == "Ellipsoid"
    assert analyzer.optimizer.algo_name == "Powell"


def test_continuous_overrides_and_optimizer_fallback(cfg):
    class CustomAnalyzer(Gal3DAnalyzer):
        pass

    cfg.optimizer.preferred_plugin = "unavailable"
    cfg.optimizer.algo_options = {"algo_options": {"gtol": 1e-7}}
    cfg.field.inner = 0.2
    cfg.field.inner_mode = "dist"
    cfg.field.inner_frac = 0.7
    model = PlummerSphere(1e6, 2)
    analyzer = CustomAnalyzer.analyze_theoretical_model(model, config=cfg, outer=7, outer_mode="dist")
    assert type(analyzer) is CustomAnalyzer
    assert analyzer.config is cfg
    assert (cfg.field.inner, cfg.field.inner_frac, cfg.field.outer) == (0.2, 0.9, 7.0)
    assert analyzer.field.density_source is analyzer.density_source is model
    assert analyzer.field.rays.num == cfg.field.num_ray_max
    np.testing.assert_allclose(analyzer.field.iso_pro_r, np.geomspace(0.2, 7, 30))
    assert analyzer.structure.geometry_name == "Ellipsoid"
    assert analyzer.optimizer.algo_name == cfg.optimizer.default_method
    assert analyzer.optimizer.algo_options == {"gtol": 1e-7}


def test_automatic_boundary_validation(cfg):
    model = PlummerSphere(1e6, 2)
    with pytest.raises(ValueError, match="inner_frac"):
        FieldCfg(inner_frac=1)
    with pytest.raises(ValueError, match="inner_frac"):
        Gal3DAnalyzer.analyze_theoretical_model(model, config=cfg, inner_frac=1)
    # The override is applied before field construction, even on failure.
    assert cfg.field.outer == 1e4
    cfg.field.outer = None
    with pytest.raises(ValueError, match="outer must be provided"):
        Gal3DAnalyzer.analyze_theoretical_model(model, config=cfg, outer=None)


def test_explicit_radii_bypass_sampling_and_preserve_workflow_options(monkeypatch):
    field = Mock(inner_r=[1, 2, 3], outer_r=[15, 16, 17], iso_pro_r=[1, 12])
    analyzer = Gal3DAnalyzer.from_components(density_source=Mock(), field=field, structure=Mock(), optimizer=Mock())
    workflow = Mock()
    monkeypatch.setattr(analyzer, "get_workflow", lambda: workflow)
    radii = [1, 2]
    assert analyzer.fit(num_step=0, radius=radii, progress=False, warm_start=False) is workflow.return_value
    workflow.assert_called_once_with(analyzer, radii, progress=False, warm_start=False)
    with pytest.raises(ValueError, match="num_step"):
        analyzer.fit(num_step=0)
    for mode, space in (("log", np.geomspace), ("lin", np.linspace)):
        analyzer.fit(num_step=5, step_mode=mode)
        np.testing.assert_array_equal(workflow.call_args.args[1], space(6, 12, 5))
        assert workflow.call_args.kwargs == {"progress": True}
