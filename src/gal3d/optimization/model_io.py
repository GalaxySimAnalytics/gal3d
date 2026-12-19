"""
Model I/O base class and factory for saving and loading model results.

"""

import logging
import os
import time
import warnings
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, Literal, Union

import numpy as np

from gal3d.plugin import PluginBase, PluginManager

from .optimizer import OptimizeResult
from .parameter import Parameters
from .result import _DEFAULT_INFO_KEYS, _DEFAULT_RESULT_KEYS, ModelResult

if TYPE_CHECKING:
    from gal3d.shape import Structure3D, StructureCore


logger = logging.getLogger("gal3d.optimization.model_io")

_CONVENTION = "shift_euler_convention"


class MetaDataDict(dict[str, Any]):
    """
    Dictionary subclass for storing model metadata.

    Attributes
    ----------
    coordinate_name : str
        Name of the coordinate system.
    geometry_name : str
        Name of the geometry.
    error_method_name : str | None
        Name of the error method, if any.
    error_func_name : str | None
        Name of the error function, if any.
    model_count : int
        Number of models stored.
    """

    coordinate_name: str
    geometry_name: str
    error_method_name: str | None
    error_func_name: str | None
    model_count: int


class ModelIOBase(PluginBase):
    """
    Abstract base class for model I/O operations.

    This class defines the interface for saving and loading model data.
    Subclasses must implement the following abstract methods to provide
    concrete I/O functionality (e.g., for different file formats):

    Methods to implement
    --------------------
    - _save(data, filename, overwrite=False, **kwargs):
        Save the extracted model data to a file.

    - _load_metadata_from_file(filename, **kwargs):
        Load only the metadata from a file.

    - _load_parameters_from_file(filename, **kwargs):
        Load all parameter sets from a file.

    - _load_opt_from_file(filename, **kwargs):
        Load all optimization results from a file.

    Notes
    -----
    Subclasses should ensure compatibility with the ModelResult structure
    and handle all required keys for saving and loading.

    The base class also provides utility methods for extracting data from
    ModelResult objects and for checking file paths.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Registers the subclass as a model I/O plugin.
        """
        super().__init_subclass__(**kwargs)
        ModelIO.register(cls)

    @classmethod
    def save(
        cls,
        model: ModelResult,
        filename: str,
        info_keys: tuple[str, ...] = _DEFAULT_INFO_KEYS,
        result_keys: tuple[str, ...] = _DEFAULT_RESULT_KEYS,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Save the model to a file.

        Parameters
        ----------
        model : ModelResult
            The model to save.
        filename : str
            The name of the file to save the model to.
        info_keys : tuple[str, ...], optional
            Keys of additional info to save from the model.
        result_keys : tuple[str, ...], optional
            Keys of optimization results to save.
        metadata : dict[str, Any] | None, optional
            Additional metadata to include in the saved file.
        overwrite : bool, optional
            Whether to overwrite the file if it exists.
        **kwargs : Any
            Additional keyword arguments for the save function.
        """
        start_time = time.time()
        cls.check_file_path(filename=filename)
        data = cls.extract_data_from_model(model, info_keys, result_keys)
        if metadata is not None:
            if {_CONVENTION, f"{_CONVENTION}_is_none", f"{_CONVENTION}_repr"} & metadata.keys():
                raise ValueError(f"{_CONVENTION} is reserved for the model's coordinate convention")
            if data["meta"].keys() & metadata.keys():
                logger.warning("Overwriting existing metadata keys: %s", data["meta"].keys() & metadata.keys())
            data["meta"].update(metadata)
        cls._save(data, filename, overwrite=overwrite, **kwargs)
        elapsed = time.time() - start_time
        logger.info("Model saved to %s in %.2f seconds (n: %d)", filename, elapsed, data["meta"]["model_count"])

    @classmethod
    @abstractmethod
    def _save(
        cls,
        data: dict[Literal["meta", "parameters", "opt_info"], dict[str, Any]],
        filename: str,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Abstract method to save data to a file.

        Parameters
        ----------
        data : dict
            The data to save.
        filename : str
            The name of the file to save the data to.
        overwrite : bool, optional
            Whether to overwrite the file if it exists.
        **kwargs : Any
            Additional keyword arguments.
        """

    @classmethod
    def load(
        cls, filename: str, structure: Union["Structure3D", "StructureCore", None] = None, **kwargs: Any
    ) -> ModelResult:
        """
        Load the model from a file.

        Parameters
        ----------
        filename : str
            The name of the file to load the model from.
        structure : Structure3D | StructureCore | None, optional
            Structure object to associate with the loaded model. If None, a structure
            will be created from metadata in the file.
        **kwargs : Any
            Additional keyword arguments for the load function.

        Returns
        -------
        ModelResult
            The loaded model result.
        """
        from gal3d.shape import Structure3D, StructureCore

        start_time = time.time()

        keys = ["coordinate_name", "geometry_name", "error_method_name", "error_func_name"] if structure is None else []
        if structure is None or structure.coordinate_name == "ShiftEuler":
            keys.append(_CONVENTION)
        try:
            metadata, param_sets, opt_results = cls._read_model(filename, keys, **kwargs)
        except KeyError as error:
            # Older plugins can require every requested metadata key to exist.
            if error.args != (_CONVENTION,) or _CONVENTION not in keys:
                raise
            keys.remove(_CONVENTION)
            metadata, param_sets, opt_results = cls._read_model(filename, keys, **kwargs)

        if structure is not None:
            for param_set in param_sets:
                param_set.restore_missing_constraints(structure.parameters)
        elif metadata.get("error_method_name") is None or metadata.get("error_func_name") is None:
            structure = StructureCore(coordinate=metadata["coordinate_name"], geometry=metadata["geometry_name"])
        else:
            structure = Structure3D(
                coordinate=metadata["coordinate_name"],
                geometry=metadata["geometry_name"],
                error_method=metadata["error_method_name"],
                error_func=metadata["error_func_name"],
            )

        derived_funcs = structure.derived_param_funcs()
        for param_set in param_sets:
            param_set.add_derived(derived_funcs)
        result = ModelResult._from_rows(structure, param_sets, opt_results)
        if structure.coordinate_name == "ShiftEuler":
            convention = metadata.get(_CONVENTION)
            if convention is None:
                result._shift_euler_convention = None
                warnings.warn(
                    f"Unmarked ShiftEuler model in {filename!r} (group {kwargs.get('group_path', '/')!r}). "
                    "Coordinates were loaded unchanged and will be evaluated as "
                    "world centers. Call resolve_shift_euler(source_frame='rotated') for legacy fast fits "
                    "or source_frame='world' for world centers.",
                    UserWarning,
                    stacklevel=2,
                )
            elif convention != result.shift_euler_convention:
                raise ValueError(f"Unsupported ShiftEuler convention {convention!r}")
            else:
                result._check_shift_euler_constraints(param_sets)
        elapsed = time.time() - start_time
        logger.debug("Model loaded from %s in %.2f seconds (n: %d)", filename, elapsed, len(param_sets))
        return result

    @classmethod
    def _read_model(
        cls, filename: str, metadata_keys: list[str], /, **kwargs: Any
    ) -> tuple[MetaDataDict, list[Parameters], list[OptimizeResult]]:
        """Read raw model data. Plugins can batch these reads to share one open file."""
        metadata = (
            cls._load_metadata_from_file(filename, keys=metadata_keys, **kwargs) if metadata_keys else MetaDataDict()
        )
        return metadata, cls._load_parameters_from_file(filename, **kwargs), cls._load_opt_from_file(filename, **kwargs)

    @classmethod
    def load_columns(cls, filename: str, param_keys: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        """
        Fast path: load only specific parameter columns as numpy arrays,
        skipping Parameters object construction entirely.

        Parameters
        ----------
        filename : str
            The name of the file to load from.
        param_keys : list[str] | None, optional
            Column names to load. If None, all parameter value columns and info
            columns are returned. Append ``"_lb"``, ``"_ub"``, ``"_err"`` to a
            name to request bounds/errors (e.g. ``"a_err"``).
        **kwargs : Any
            Additional keyword arguments forwarded to the underlying
            implementation (e.g. ``group_path`` for HDF5).

        Returns
        -------
        dict[str, Any]
            Mapping of column name to 1-D array of length ``n_models``.

        Examples
        --------
        >>> cols = HDF5ModelIO.load_columns("result.h5", param_keys=["a", "eps_ab"])
        >>> a = cols["a"]  # numpy array, shape (n_models,)
        >>> eps = cols["eps_ab"]
        """
        return cls._load_columns_from_file(filename, param_keys=param_keys, **kwargs)

    @classmethod
    @abstractmethod
    def _load_metadata_from_file(cls, filename: str, keys: list[str] | None = None, **kwargs: Any) -> MetaDataDict:
        """
        Abstract method to load metadata from a file.

        Parameters
        ----------
        filename : str
            The name of the file to load metadata from.
        keys : list[str] | None
            The keys to load from the metadata. If None, all keys will be loaded.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        MetaDataDict
            The loaded metadata.
        """

    @classmethod
    @abstractmethod
    def _load_parameters_from_file(cls, filename: str, **kwargs: Any) -> list[Parameters]:
        """
        Abstract method to load parameters from a file.

        Parameters
        ----------
        filename : str
            The name of the file to load parameters from.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        list[Parameters]
            The loaded parameter sets.
        """

    @classmethod
    @abstractmethod
    def _load_opt_from_file(cls, filename: str, **kwargs: Any) -> list[OptimizeResult]:
        """
        Abstract method to load optimization results from a file.

        Parameters
        ----------
        filename : str
            The name of the file to load optimization results from.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        list[OptimizeResult]
            The loaded optimization results.
        """

    @classmethod
    @abstractmethod
    def _load_columns_from_file(
        cls, filename: str, param_keys: list[str] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """
        Abstract method to load specific parameter columns as raw arrays,
        without constructing Parameters objects.

        Parameters
        ----------
        filename : str
            The name of the file to load from.
        param_keys : list[str] | None, optional
            Column names to load. If None, load all parameter and info columns.
        **kwargs : Any
            Additional keyword arguments.

        Returns
        -------
        dict[str, Any]
            Mapping of column name to array of shape ``(n_models,)``.
        """

    @classmethod
    def check_file_path(cls, filename: str) -> str:
        """
        Check and create the directory path for the file if it does not exist.

        Parameters
        ----------
        filename : str
            The file path to check.

        Returns
        -------
        str
            The directory path.
        """
        # Create directory if it doesn't exist
        directory = os.path.dirname(os.path.abspath(filename))
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info("Created directory: %s", directory)
        return directory

    @classmethod
    def _extract_metadata_from_model(cls, model: ModelResult) -> MetaDataDict:
        """
        Extract metadata from the model.

        Parameters
        ----------
        model : ModelResult
            The model to extract metadata from.

        Returns
        -------
        MetaDataDict
            The extracted metadata.
        """
        meta_data: MetaDataDict = MetaDataDict(
            coordinate_name=model.structure.coordinate_name,
            geometry_name=model.structure.geometry_name,
            error_method_name=getattr(model.structure, "error_method_name", None),
            error_func_name=getattr(model.structure, "error_func_name", None),
        )
        meta_data["model_count"] = len(model)
        if model.shift_euler_convention is not None:
            meta_data[_CONVENTION] = model.shift_euler_convention
        return meta_data

    @classmethod
    def _extract_parameters_from_model(
        cls, model: ModelResult, info_keys: tuple[str, ...] = _DEFAULT_INFO_KEYS
    ) -> dict[str, Any]:
        """
        Extract parameters from the model.

        Parameters
        ----------
        model : ModelResult
            The model to extract parameters from.
        info_keys : tuple[str, ...], optional
            Keys of additional info to extract.

        Returns
        -------
        dict[str, Any]
            The extracted parameters and info.
        """
        # Persist the same complete snapshots used by model[index]. Equality
        # rules become values with equal bounds in the existing column format.
        rows = [
            row.structure_parameters if isinstance(row, Parameters) and row.constraint_keys() else row
            for row in model._param_sets
        ]
        param_names = list(rows[0]) if rows else []
        param_data: dict[str, Any] = {}
        for name in param_names:
            column = [row[name] for row in rows]
            param_data[name] = np.asarray(column)
            for field in ("lb", "ub", "err"):
                param_data[f"{name}_{field}"] = np.asarray([getattr(value, field) for value in column])

        info_names = []
        for name in info_keys:
            try:
                info = [param_set.get_info(name) for param_set in model._param_sets]
            except (KeyError, AttributeError):
                logger.warning("Info key '%s' not found in full parameter sets.", name)
                continue
            if name in param_data or name in {"param_names", "info_names"}:
                raise ValueError(f"Info key '{name}' conflicts with an existing model column.")
            param_data[name] = info
            info_names.append(name)

        param_data["param_names"] = param_names
        param_data["info_names"] = info_names
        return param_data

    @classmethod
    def _extract_opt_from_model(
        cls, model: ModelResult, result_keys: tuple[str, ...] = _DEFAULT_RESULT_KEYS
    ) -> dict[str, Any]:
        """
        Extract optimization results from the model.

        Parameters
        ----------
        model : ModelResult
            The model to extract optimization results from.
        result_keys : tuple[str, ...], optional
            Keys of optimization results to extract.

        Returns
        -------
        dict[str, Any]
            The extracted optimization results.
        """
        result_data: dict[str, Any] = {"result_count": len(model._opt_results)}
        result_names: list[str] = []

        for key in result_keys:
            column: list[Any] = []
            for i, opt_result in enumerate(model._opt_results):
                if key not in opt_result:
                    logger.debug("Result key '%s' not found in optimization result %d.", key, i)
                    column.append(None)
                else:
                    column.append(opt_result[key])

            if any(value is not None for value in column):
                result_data[key] = column
                result_names.append(key)

        result_data["result_names"] = result_names
        return result_data

    @classmethod
    def extract_data_from_model(
        cls,
        model: ModelResult,
        info_keys: tuple[str, ...] = _DEFAULT_INFO_KEYS,
        result_keys: tuple[str, ...] = _DEFAULT_RESULT_KEYS,
    ) -> dict[Literal["meta", "parameters", "opt_info"], dict[str, Any] | MetaDataDict]:
        """
        Extract all relevant data from a ModelResult for saving or management.

        Parameters
        ----------
        model : ModelResult
            The model from which to extract data.
        info_keys : tuple[str, ...], optional
            Keys of additional info to extract.
        result_keys : tuple[str, ...], optional
            Keys of optimization results to extract.

        Returns
        -------
        dict
            Dictionary containing metadata, parameters, and optimization info.
        """
        # Combine all extracted data
        combined_data: dict[Literal["meta", "parameters", "opt_info"], dict[str, Any]] = {
            "meta": cls._extract_metadata_from_model(model),
            "parameters": cls._extract_parameters_from_model(model, info_keys),
            "opt_info": cls._extract_opt_from_model(model, result_keys),
        }
        return combined_data


class ModelIO(PluginManager[ModelIOBase]):
    """Factory class for accessing registered model I/O plugins."""

    _plugins = {}
    _plugin_module = "gal3d.optimization.model_io_plugins"
    _base_class = ModelIOBase
