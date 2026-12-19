"""A legacy ShiftEuler center has no reliable frame until its owner chooses one."""

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gal3d.optimization.optimizer import OptimizeResult
from gal3d.optimization.result import ModelResult
from gal3d.shape import Structure3D

TAG = "shift_euler_convention"


def _model():
    shape = Structure3D("ShiftEuler", "Ellipsoid", "sums_dev", "isodensity_curve_fcall")
    rows = []
    for sign in (1, -1):
        p = shape.parameters.new(x=0.16, y=0.16, z=0.02, ang1=sign * np.pi / 4, a=2.0, eps_ab=0.3, eps_bc=0.2)
        p["x"].err = 0.05
        p.add_info(parameter=sign)
        rows.append(ModelResult(shape, OptimizeResult(cost=0.1, jac=np.eye(3)), p))
    return rows[0] + rows[1]


@pytest.fixture
def legacy(tmp_path):
    path = tmp_path / "legacy.h5"
    _model().save_to_file(str(path), group_path="fit", result_keys=("cost", "jac"))
    with h5py.File(path, "a") as file:
        file["fit/meta"].attrs.pop(TAG, None)
    return path


def test_legacy_requires_choice_and_never_rewrites_file(legacy, tmp_path):
    original = legacy.read_bytes()
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        old = ModelResult.load_from_file(str(legacy), group_path="fit")
    assert old.shift_euler_convention is None
    np.testing.assert_array_equal(old["pos"], _model()["pos"])
    with pytest.raises(ValueError, match="source_frame"):
        old.resolve_shift_euler(source_frame="guess")

    manual = old.resolve_shift_euler(source_frame="world")
    np.testing.assert_array_equal(manual["pos"], old["pos"])
    np.testing.assert_array_equal(manual["x_err"], old["x_err"])
    with pytest.raises(ValueError, match="convention"):
        _ = manual + old[:1]

    # An unresolved subset must stay unmarked when saved to another file.
    path = tmp_path / "subset.h5"
    old[:1].save_to_file(str(path))
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        assert ModelResult.load_from_file(str(path)).shift_euler_convention is None
    assert legacy.read_bytes() == original


def test_rotated_centers_preserve_old_fast_geometry(legacy, tmp_path):
    original = legacy.read_bytes()
    template = _model().structure
    template.parameters.fix_parameters(x=0.16)
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        old = ModelResult.load_from_file(str(legacy), structure=template, group_path="fit")
    migrated = old[[0, 1, 0]].resolve_shift_euler(source_frame="rotated")
    points = np.array([[0.0, 0.0, 0.0], [1.0, -1.0, 2.0]])
    t = np.array([0.16, 0.16, 0.02])
    for i, sign in enumerate((1, -1, 1)):
        rotation = Rotation.from_euler("z", sign * np.pi / 4)
        np.testing.assert_allclose(migrated["pos"][i], rotation.inv().apply(t), atol=1e-15)
        local = rotation.apply(points) - t
        np.testing.assert_allclose(migrated[i].transform_pos(points), local, atol=1e-15)
        np.testing.assert_allclose(migrated[i].quick_call(pos=points)[1], np.linalg.norm(local, axis=1))
    np.testing.assert_array_equal(migrated["parameter"], [1, -1, 1])
    np.testing.assert_array_equal(migrated.cost, [0.1] * 3)
    assert not hasattr(migrated, "jac")
    assert np.all(np.isnan(migrated["x_err"]))
    assert migrated["x"][0] > 0.2
    np.testing.assert_array_equal(old["pos"], [t, t])
    assert legacy.read_bytes() == original

    new = tmp_path / "world.h5"
    migrated.save_to_file(str(new))
    loaded = ModelResult.load_from_file(str(new))
    assert loaded.shift_euler_convention == "world-zyx-rad-v1"
    np.testing.assert_allclose(loaded["pos"], migrated["pos"])
    with pytest.raises(ValueError, match="unmarked"):
        loaded.resolve_shift_euler(source_frame="rotated")


def test_new_models_are_tagged_and_incompatible_versions_rejected(tmp_path):
    path = str(tmp_path / "fit.h5")
    model = _model()
    model.save_to_file(path)
    assert model.shift_euler_convention == "world-zyx-rad-v1"
    assert (
        ModelResult.load_from_file(path, structure=model.structure).shift_euler_convention
        == model.shift_euler_convention
    )
    with pytest.raises(ValueError, match=TAG):
        model.save_to_file(path, overwrite=True, metadata={TAG: "invalid"})
    with h5py.File(path, "a") as file:
        assert file["meta"].attrs[TAG] == model.shift_euler_convention
        file["meta"].attrs[TAG] = "unknown-v2"
    with pytest.raises(ValueError, match="convention"):
        ModelResult.load_from_file(path)


@pytest.mark.parametrize("frame", ["world", "rotated"])
def test_missing_legacy_center_requires_supplied_constraint(legacy, frame):
    with h5py.File(legacy, "a") as file:
        params = file["fit/parameters"]
        params.attrs["param_names"] = [n for n in params.attrs["param_names"] if n != "x"]
        for suffix in ("", "_lb", "_ub", "_err"):
            del params["x" + suffix]
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        old = ModelResult.load_from_file(str(legacy), group_path="fit")
    with pytest.raises(ValueError, match="Missing legacy parameters"):
        old.resolve_shift_euler(source_frame=frame)

    template = _model().structure
    template.parameters.fix_parameters(x=0.16)
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        restored = ModelResult.load_from_file(str(legacy), structure=template, group_path="fit")
    result = restored.resolve_shift_euler(source_frame=frame)
    np.testing.assert_allclose(result[0].parameters["pos"], result["pos"][0])


def test_constraint_cannot_reinterpret_world_snapshots(legacy, tmp_path):
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        old = ModelResult.load_from_file(str(legacy), group_path="fit")
    migrated = old.resolve_shift_euler(source_frame="rotated")
    path = str(tmp_path / "resolved.h5")
    migrated.save_to_file(path)
    other = _model()
    other.structure.parameters.fix_parameters(x=0.16)
    with pytest.raises(ValueError, match="constraint"):
        ModelResult.load_from_file(path, structure=other.structure)
    with pytest.raises(ValueError, match="constraint"):
        _ = other + migrated


def test_strict_legacy_reader_without_convention_key(legacy, monkeypatch):
    from gal3d.optimization.model_io_plugins import HDF5ModelIO

    read = HDF5ModelIO._read_model

    def strict_read(cls, filename, keys, **kwargs):
        if TAG in keys:
            raise KeyError(TAG)
        return read(filename, keys, **kwargs)

    monkeypatch.setattr(HDF5ModelIO, "_read_model", classmethod(strict_read))
    with pytest.warns(UserWarning, match="resolve_shift_euler"):
        unmarked = HDF5ModelIO.load(str(legacy), group_path="fit")
    assert unmarked.shift_euler_convention is None
    np.testing.assert_array_equal(unmarked["pos"], _model()["pos"])


def test_matching_world_centers_can_be_joined_from_plain_optimizer_rows():
    from gal3d.optimization.parameter import ParameterDict

    shape = _model().structure
    other = shape.copy()
    shape.parameters.fix_parameters(x=0.0)
    constrained = ModelResult(shape, OptimizeResult(cost=1.0), shape.parameters.new())
    plain = ModelResult(other, OptimizeResult(cost=1.0), ParameterDict(other.parameters))
    assert (constrained + plain)[1].parameters["x"] == 0.0
