"""Storage contracts independent of the numerical fitting workflow."""

from inspect import signature
from unittest.mock import patch

import h5py
import numpy as np
import pytest

from gal3d.optimization.model_io import ModelIO, ModelIOBase
from gal3d.optimization.model_io_plugins import HDF5ModelIO
from gal3d.optimization.optimizer import OptimizeResult
from gal3d.optimization.parameter import Parameter
from gal3d.optimization.result import ModelResult
from gal3d.shape import Structure3D, StructureCore


def _row(structure, radius):
    params = structure.parameters.new(a=radius, eps_ab=0.25)
    params["a"] = Parameter(radius, lb=0.5, ub=10, err=radius / 10)
    params.add_info(parameter=radius * 100)
    opt = OptimizeResult(cost=1 / radius, success=radius > 1, n_fun_evals=5, n_iterations=4)
    return ModelResult(structure, opt, params)


def test_persistence_defaults_match_the_v1_contract():
    for method in (ModelResult.save_to_file, ModelResult.load_from_file):
        assert signature(method).parameters["handler"].default == "HDF5ModelIO"
    for method in (ModelResult.save_to_file, HDF5ModelIO.save, ModelIOBase.extract_data_from_model):
        params = signature(method).parameters
        assert params["info_keys"].default == ("parameter",)
        assert params["result_keys"].default == ("cost", "success", "n_fun_evals", "n_iterations")


def test_extraction_keeps_info_and_sparse_optimizer_fields_distinct():
    structure = StructureCore("RotateOnly", "Ellipsoid")
    first = structure.parameters.new(a=1)
    second = structure.parameters.new(a=2)
    # The derived minor axis and extra information can share a key.
    first.add_info(b=7, partial=9)
    second.add_info(b=8)
    model = ModelResult(structure, OptimizeResult(cost=12), first) + ModelResult(
        structure, OptimizeResult(cost=13, status=0), second
    )
    data = ModelIOBase.extract_data_from_model(
        model, info_keys=("b", "partial"), result_keys=("status", "cost", "missing")
    )
    assert data["parameters"]["info_names"] == ["b"]
    assert data["parameters"]["b"] == [7, 8]
    assert data["opt_info"] == {
        "result_names": ["status", "cost"],
        "result_count": 2,
        "cost": [12, 13],
        "status": [None, 0],
    }


@pytest.mark.parametrize("with_error", [False, True])
def test_model_round_trip(tmp_path, with_error):
    path = str(tmp_path / "models.h5")
    structure = (
        Structure3D("RotateOnly", "Ellipsoid", "sums_dev", "isodensity_fcall")
        if with_error
        else StructureCore("RotateOnly", "Ellipsoid")
    )
    model = _row(structure, 1) + _row(structure, 2)
    model.save_to_file(path, group_path="galaxy/fit")
    with patch("h5py.File", wraps=h5py.File) as open_file:
        loaded = ModelResult.load_from_file(path, group_path="/galaxy/fit/")
        assert open_file.call_count == 1

    assert type(loaded.structure) is type(structure)
    assert loaded.structure.is_equal(structure)
    assert list(loaded.keys()) == list(model.keys())
    for key in ("a", "a_lb", "a_ub", "a_err", "parameter"):
        np.testing.assert_array_equal(loaded[key], model[key])
    np.testing.assert_array_equal(loaded["b"], [0.75, 1.5])
    for name in ("cost", "success", "n_fun_evals", "n_iterations"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))


def test_nullable_text_columns_preserve_encoding_kind(tmp_path):
    path = str(tmp_path / "text.h5")
    structure = StructureCore("RotateOnly", "Ellipsoid")
    first = ModelResult(structure, OptimizeResult(message="ok", marker={1}), structure.parameters)
    second = ModelResult(structure, OptimizeResult(message=None), structure.parameters)
    (first + second).save_to_file(path, info_keys=(), result_keys=("message", "marker"))
    with h5py.File(path) as file:
        assert file["opt_info/message"].attrs["kind"] == "string"
        assert file["opt_info/marker"].attrs["kind"] == "repr"
    loaded = ModelResult.load_from_file(path)
    assert loaded.message == ["ok", None]
    assert loaded.marker == ["{1}", None]


def test_selective_read_and_explicit_structure_do_not_require_metadata(tmp_path):
    path = str(tmp_path / "models.h5")
    structure = StructureCore("RotateOnly", "Ellipsoid")
    _row(structure, 1).save_to_file(path, group_path="fit")
    with h5py.File(path, "a") as file:
        del file["fit/meta"]

    loaded = HDF5ModelIO.load(path, structure, "fit")
    assert loaded.structure is structure
    np.testing.assert_array_equal(loaded["b"], [0.75])
    with h5py.File(path, "a") as file:
        del file["fit/opt_info"]
    columns = HDF5ModelIO.load_columns(path, ["a_err", "missing", "parameter"], group_path="fit/")
    assert list(columns) == ["a_err", "parameter"]
    np.testing.assert_array_equal(columns["a_err"], [0.1])
    np.testing.assert_array_equal(columns["parameter"], [100])
    with pytest.raises(ValueError, match="Group '/absent/' not found"):
        HDF5ModelIO.load_columns(path, group_path="absent")
    with pytest.raises(ValueError, match="Group '/absent/' not found"):
        HDF5ModelIO.load(path, group_path="absent")


@pytest.mark.parametrize(
    "row_names",
    [
        [f"result_{i}" for i in range(12)],  # The legacy writer used unpadded integer indices.
        ["result_10", "result_2", "result_other"],  # Custom layouts retain lexical order.
    ],
)
def test_legacy_rows_and_generic_plugin_loader(tmp_path, monkeypatch, row_names):
    # Exercise the default ModelIOBase.load protocol with the three independent reads.
    monkeypatch.setattr(ModelIO, "_plugins", ModelIO._plugins.copy())

    class SeparateReads(ModelIOBase):
        _load_metadata_from_file = HDF5ModelIO._load_metadata_from_file
        _load_parameters_from_file = HDF5ModelIO._load_parameters_from_file
        _load_opt_from_file = HDF5ModelIO._load_opt_from_file

    radii = np.arange(1, len(row_names) + 1)
    path = str(tmp_path / "legacy.h5")
    with h5py.File(path, "w") as file:
        group = file.create_group("fit")
        meta = group.create_group("meta")
        # Old files may lack one of the two error attributes.
        meta.attrs.update(coordinate_name="RotateOnly", geometry_name="Ellipsoid", error_func_name="sums_dev")
        params = group.create_group("parameters")
        params.attrs.update(param_names=["a", "eps_ab"], info_names=[])
        for name, values in {"a": radii, "eps_ab": np.full(len(radii), 0.25)}.items():
            params[name] = values
            params[f"{name}_lb"] = np.zeros(len(radii))
            params[f"{name}_ub"] = np.full(len(radii), 20)
            params[f"{name}_err"] = np.zeros(len(radii))
        opts = group.create_group("opt_info")
        for row_name, radius in zip(row_names, radii, strict=True):
            opts.create_group(row_name).attrs["cost"] = radius * 10.0

    for handler in ("SeparateReads", "HDF5ModelIO"):
        model = ModelResult.load_from_file(path, handler=handler, group_path="fit")
        assert type(model.structure) is StructureCore
        np.testing.assert_array_equal(model["b"], radii * 0.75)
        np.testing.assert_array_equal(model.cost, model["a"] * 10)
