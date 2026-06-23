"""
Model result classes for optimization algorithms.

"""

import copy
import logging
from abc import ABC, abstractmethod
from html import escape as _html_escape
from typing import TYPE_CHECKING, Any, Union, overload

import numpy as np

from gal3d.shape import Structure3D, StructureCore

from .optimizer import OptimizeResult

if TYPE_CHECKING:
    from .parameter import Parameter, Parameters
    from .resultplot import ResultErrorbar, ResultPlot, ResultScatter

logger = logging.getLogger("gal3d.optimization.result")


class Models(ABC):
    """
    Abstract base class for parameterized model collections.

    This defines the common interface shared by :class:`ModelResult` (optimization-
    derived) and :class:`FreeModel` (user-defined).  Any object implementing this
    interface can be passed to :class:`~gal3d.visualization.model_projector.ModelProjector`
    plugins for 2D projection.

    Subclasses must implement :meth:`structure`, :meth:`__len__`, and
    :meth:`__getitem__` (supporting ``int``, ``str``, and ``slice`` keys).
    """

    # ------------------------------------------------------------------
    # Abstract interface — subclasses must implement these
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def structure(self) -> Union["StructureCore", "Structure3D"]:
        """The underlying 3D structure (coordinate + geometry)."""
        ...

    @abstractmethod
    def __len__(self) -> int:
        """Number of parameter sets in the collection."""
        ...

    @overload
    def __getitem__(self, k: int) -> Union["StructureCore", "Structure3D"]: ...

    @overload
    def __getitem__(self, k: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, k: slice) -> "Models": ...

    @abstractmethod
    def __getitem__(self, k):  # pragma: no cover
        """
        Access parameter sets by index, name, or slice.

        Parameters
        ----------
        k : int, str, or slice
            - ``int``  → return a :class:`StructureCore` / :class:`Structure3D`
              initialised with the *k*-th parameter set.
            - ``str``  → return an ``np.ndarray`` of that parameter's values
              across all sets.
            - ``slice`` → return a new :class:`Models` instance containing the
              sliced subset.
        """
        ...

    @abstractmethod
    def keys(self):
        """Get parameter keys from the first parameter set."""
        ...

    def __call__(self, pos: np.ndarray | list | tuple, *, item: int = 0, **kwargs: Any) -> np.ndarray:
        """
        Evaluate the 3D structure at given positions using the *item*-th parameter set.

        Parameters
        ----------
        pos : array-like
            Positions at which to evaluate the model.
        item : int, optional
            Index of the parameter set to use (default: 0).
        **kwargs : dict
            Additional keyword arguments forwarded to the structure evaluator.

        Returns
        -------
        np.ndarray
            Model values at the given positions.
        """
        return self[item](pos, **kwargs)

    # ------------------------------------------------------------------
    # Display hooks — override in subclasses for customisation
    # ------------------------------------------------------------------

    _display_show_all: bool = False
    """When True, head/tail and repr show all rows without collapsing."""

    @property
    def _klass_name(self) -> str:
        """Class name shown in the repr / HTML header line."""
        return self.__class__.__name__

    def _summary_fields(self) -> dict[str, str]:
        """Collect summary fields for the repr / HTML header line."""
        coor = getattr(self.structure, "_coordinate_name", "N/A")
        shape = getattr(self.structure, "_geometry_name", "N/A")
        return {"num": str(len(self)), "coordinate": coor, "geometry": shape}

    def _extra_columns(self) -> list[str]:
        """Extra columns to insert between ``#`` and the parameter columns.

        Override in subclasses (e.g. ``["cost"]`` for :class:`ModelResult`).
        """
        return []

    def _extra_cell(self, idx: int, col: str, nd: int) -> str:
        """Return the formatted content of an extra column cell for row *idx*.

        Parameters
        ----------
        idx : int
            Row index (0-based).
        col : str
            Column name (one of the strings returned by :meth:`_extra_columns`).
        nd : int
            Number of decimal places for numeric formatting.
        """
        return ""

    def _show_param_err(self) -> bool:
        """Whether to append ``±err`` to parameter cells (``True`` for :class:`ModelResult`)."""
        return False

    # ------------------------------------------------------------------
    # Shared formatting helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _format_param_cell(val: Union[float, "Parameter"], nd: int = 3, show_err: bool = False) -> str:
        """Format a parameter value for display: ``value`` or ``value±err``.

        Parameters
        ----------
        val : float or Parameter
            The value to format.
        nd : int
            Number of decimal places.
        show_err : bool
            If True and *val* is a :class:`Parameter` with a non-zero error,
            append ``±err``.
        """
        from .parameter import Parameter  # lazy import to avoid circular dependency

        v_float = float(val)
        if np.isnan(v_float):
            base = "NaN"
        elif np.isinf(v_float):
            base = "inf" if v_float > 0 else "-inf"
        elif abs(v_float) >= 10 ** (nd + 1):
            base = f"{v_float:.{nd}e}"
        else:
            base = f"{v_float:.{nd}f}"

        if show_err and isinstance(val, Parameter):
            err = getattr(val, "err", 0.0)
            if err not in (0.0, None) and not np.isnan(err):
                if np.isinf(err):
                    err_s = "inf"
                elif abs(err) >= 10 ** (nd + 1):
                    err_s = f"{err:.{nd}e}"
                else:
                    err_s = f"{err:.{nd}f}"
                return f"{base}±{err_s}"
        return base

    def _table_records(self, nd: int = 3) -> list[dict[str, str]]:
        """Generate records for table display.  Each record is one parameter set.

        Calls :meth:`_extra_columns`, :meth:`_extra_cell`, and
        :meth:`_show_param_err` so subclasses can inject extra columns and
        control error display without duplicating the loop.
        """
        if len(self) == 0:
            return []

        param_names = list(self.keys())
        show_err = self._show_param_err()
        extra_cols = self._extra_columns()
        records: list[dict[str, str]] = []

        for idx in range(len(self)):
            row: dict[str, str] = {"#": str(idx)}
            for col in extra_cols:
                row[col] = self._extra_cell(idx, col, nd)
            for name in param_names:
                try:
                    v = self[name][idx]
                    row[name] = self._format_param_cell(v, nd=nd, show_err=show_err)
                except (KeyError, IndexError):
                    row[name] = "—"
            records.append(row)
        return records

    # ------------------------------------------------------------------
    # __repr__
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        info = self._summary_fields()
        klass = self._klass_name
        header_parts = [f"{klass} | num={info['num']}"]
        for key in ("coordinate", "geometry", "error_method"):
            if key in info:
                header_parts.append(f"{info[key]}")
        header = " | ".join(header_parts)

        if len(self) == 0:
            return header + "\n(empty)\n"

        records = self._table_records()
        extra_cols = self._extra_columns()
        cols = ["#"] + extra_cols + list(self.keys())

        total = len(records)
        edge = 5
        force_show_all = bool(getattr(self, "_display_show_all", False))
        truncated = not force_show_all and total > 2 * edge
        display_rows: list[dict[str, str] | None]
        if truncated:
            display_rows = list(records[:edge]) + [None] + list(records[-edge:])
        else:
            display_rows = list(records)

        # column widths
        col_w = {c: len(c) for c in cols}
        for row in display_rows:
            if row is not None:
                for c in cols:
                    col_w[c] = max(col_w[c], len(row.get(c, "")))

        def _r(s: str, w: int) -> str:
            return s.rjust(w)

        col_line = "  ".join(_r(c, col_w[c]) for c in cols)
        sep = "─" * len(col_line)  # ─

        lines = [header, sep, col_line, sep]
        for row in display_rows:
            if row is None:
                lines.append("  ".join("⋮".center(col_w[c]) for c in cols))  # ⋮
            else:
                lines.append("  ".join(_r(row.get(c, ""), col_w[c]) for c in cols))
        lines.append(sep)

        n_params = len(list(self.keys()))
        note = f"[{total} rows × {n_params} parameters]"  # ×
        if truncated:
            note += "  —  head(n) / tail(n) to select rows"  # —
        lines.append(note)
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------
    # _repr_html_
    # ------------------------------------------------------------------

    def _repr_html_(self):
        """Jupyter/IPython HTML rich display."""
        from .util import _model_result_style

        if len(self) == 0:
            return (
                f"<div class='mr-wrapper'><div class='mr-summary'>{self._klass_name} (empty)</div></div>"
                + _model_result_style
            )

        info = self._summary_fields()
        klass = self._klass_name

        # Build summary line
        summary_parts = [f"{klass}&nbsp;&#124;&nbsp;num={_html_escape(info['num'])}"]
        for key in ("coordinate", "geometry", "error_method"):
            if key in info:
                summary_parts.append(_html_escape(info[key]))
        summary_text = "&nbsp;&#124;&nbsp;".join(summary_parts) + "&nbsp;&#124;"

        records = self._table_records()
        extra_cols = self._extra_columns()
        param_names = list(self.keys())
        cols = ["#"] + extra_cols + param_names

        total = len(records)
        edge = 5
        force_show_all = bool(getattr(self, "_display_show_all", False))
        truncated = not force_show_all and total > 2 * edge
        display_rows: list[dict[str, str] | None]
        if truncated:
            display_rows = list(records[:edge]) + [None] + list(records[-edge:])
        else:
            display_rows = list(records)

        def _col_class(col: str) -> str:
            if col == "#":
                return "mr-col-rowid"
            safe = "".join(ch if ch.isalnum() else "-" for ch in col).strip("-")
            return f"mr-col-{safe or 'value'}"

        thead = "<tr>" + "".join(f"<th class='{_col_class(c)}'>{_html_escape(c)}</th>" for c in cols) + "</tr>"

        body_parts: list[str] = []
        for row in display_rows:
            if row is None:
                body_parts.append(f"<tr class='mr-ellipsis'><td colspan='{len(cols)}'>&#8942;</td></tr>")
            else:
                tds = "".join(f"<td class='{_col_class(c)}'>{_html_escape(row.get(c, ''))}</td>" for c in cols)
                body_parts.append(f"<tr>{tds}</tr>")
        tbody = "\n".join(body_parts)

        note_html = ""
        if truncated:
            note_html = (
                f"<div class='mr-note'>showing first {edge} and last {edge}"
                f" of {total} rows &mdash; use"
                " <code>head(n)</code>&nbsp;/&nbsp;<code>tail(n)</code>"
                " or slicing to select rows.</div>"
            )
        elif force_show_all:
            note_html = f"<div class='mr-note'>showing all {total} rows (via head&nbsp;/&nbsp;tail).</div>"

        return (
            "<div class='mr-wrapper'>"
            f"<div class='mr-summary'>{summary_text}</div>"
            "<div class='mr-body'>"
            "<table class='mr-table'>"
            f"<thead>{thead}</thead>"
            f"<tbody>{tbody}</tbody>"
            "</table>" + note_html + "</div>"
            "</div>" + _model_result_style
        )

    # ------------------------------------------------------------------
    # head / tail conveniences
    # ------------------------------------------------------------------

    def head(self, n: int = 5, show_all: bool = True) -> "Models":
        """Return the first *n* parameter sets as a new instance.

        If *show_all* is True (default), the returned object displays all rows
        without head/tail collapsing.
        """
        n = max(n, 0)
        out = self[:n]
        if show_all:
            out._display_show_all = True
        return out

    def tail(self, n: int = 5, show_all: bool = True) -> "Models":
        """Return the last *n* parameter sets as a new instance.

        If *show_all* is True (default), the returned object displays all rows
        without head/tail collapsing.
        """
        n = max(n, 0)
        out = self[-n:] if n > 0 else self[:0]
        if show_all:
            out._display_show_all = True
        return out


class ModelResult(Models):
    """
    A class to store and manage the results of a 3D galaxy morphology fitting process.

    This class stores the structure model, optimization results, and fitted parameters,
    supporting operations to access, combine, and manipulate fitting results.

    Parameters
    ----------
    structure : Structure3D
        An instance of the `Structure3D` class that defines the 3D structure model.
    optimize_result : OptimizeResult
        The result of the optimization process, containing fit details and metrics.
    parameters : Parameters
        An instance of the `Parameters` class containing the fitted parameters.
    **kwargs : dict
        Additional keyword arguments that may be passed to the class.

    Attributes
    ----------
    """

    def __init__(
        self, structure: Structure3D | StructureCore, optimize_result: OptimizeResult, parameters: "Parameters"
    ):
        """
        Initialize the ModelResult with structure, optimization results, and parameters.

        Parameters
        ----------
        structure : Structure3D or StructureCore
            The structure model used for fitting.
        optimize_result : OptimizeResult
            The result of the optimization process.
        parameters : Parameters
            The fitted parameters.
        """
        self._structure = structure
        self._opt_results = [optimize_result]
        self._param_sets = [parameters]

        # Cache OptimizeResult fields for __getattr__ and __dir__
        self._optimize_result_attrs = set(optimize_result.keys())

    # ------------------------------------------------------------------
    # Display hooks (override Models defaults)
    # ------------------------------------------------------------------

    @property
    def _klass_name(self) -> str:
        return "ModelResult"

    def _summary_fields(self) -> dict[str, str]:
        fields = super()._summary_fields()
        fields["error_method"] = getattr(self._structure, "_error_method_name", "N/A")
        return fields

    def _extra_columns(self) -> list[str]:
        return ["cost"]

    def _extra_cell(self, idx: int, col: str, nd: int) -> str:
        if col == "cost":
            try:
                c = self.cost[idx]
            except IndexError:
                return "—"
            if isinstance(c, (int, float, np.number)) and not np.isnan(c):
                if abs(c) >= 10 ** (nd + 1):
                    return f"{c:.{nd}e}"
                else:
                    return f"{c:.{nd}f}"
            return "NaN"
        return ""

    def _show_param_err(self) -> bool:
        return True

    @property
    def cost(self) -> np.ndarray:
        """Get cost values from all optimization results."""
        return np.array([r.cost for r in self._opt_results])

    def keys(self):
        """
        Get parameter keys from the first parameter set.
        """
        if not self._param_sets:
            return {}.keys()
        return self._param_sets[0].keys()

    def available_keys(self):
        """
        Get all available keys of parameters.
        """
        if not self._param_sets:
            return {}.keys()
        return self._param_sets[0].available_keys()

    @property
    def structure(self) -> Union["Structure3D", "StructureCore"]:
        """Get the 3D structure model"""
        return self._structure

    def estimate_errors(self, param_name: list[str] | str | None = None) -> dict[str, Any]:
        """
        Get the estimated errors for the model.
        """
        from gal3d.model_workflow.error_workflow import ErrorWorkflow

        if isinstance(param_name, str):
            param_name = [param_name]
        return ErrorWorkflow.estimate_error(self, param_name=param_name)

    @property
    def errorbar(self) -> "ResultErrorbar":
        """plotting error bars."""
        from .resultplot import ResultErrorbar

        return ResultErrorbar(self)

    @property
    def scatter(self) -> "ResultScatter":
        """plotting scatter plots."""
        from .resultplot import ResultScatter

        return ResultScatter(self)

    @property
    def plot(self) -> "ResultPlot":
        """plotting line plots."""
        from .resultplot import ResultPlot

        return ResultPlot(self)

    def get(self, key: str, index: int | None = None, default: Any = None) -> list[Any] | Any:
        """
        Mimic dict.get: Return the values for the given key from all parameter sets.

        Parameters
        ----------
        key : str
            The key to look up in the parameter sets.
        index : int, optional
            The index of the parameter set to return (default: None, return all).
        default : Any, optional
            Default value to return if key is not found.

        Returns
        -------
        Any
            The values for the given key from all parameter sets, or default if not found.
        """
        try:
            if index is not None:
                return self._param_sets[index][key]
            return [params[key] for params in self._param_sets]
        except KeyError:
            return default

    # Type hint overloads for __getitem__
    @overload
    def __getitem__(self, k: int) -> Structure3D | StructureCore: ...

    @overload
    def __getitem__(self, k: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, k: slice) -> "ModelResult": ...

    @overload
    def __getitem__(self, k: np.ndarray) -> "ModelResult": ...

    @overload
    def __getitem__(self, k: list[int]) -> "ModelResult": ...

    @overload
    def __getitem__(self, k: tuple[int, ...]) -> "ModelResult": ...

    def __getitem__(
        self, k: int | str | slice | np.ndarray | list[int] | tuple[int, ...]
    ) -> Union["StructureCore", "Structure3D", np.ndarray, "ModelResult"]:
        """
        Retrieves either specific parameters, a specific parameter set, or a slice of parameter sets.

        Parameters
        ----------
        k : str, int, slice, list[int], tuple[int, ...], or numpy.ndarray
            - If `k` is a string: returns the corresponding parameter value from all parameter sets.
            - If `k` is an integer: returns the `StructureCore` or `Structure3D` instance initialized with the k-th parameter set.
            - If `k` is a slice: returns a new `ModelResult` with the specified slice of parameter sets.
            - If `k` is a list or tuple of integers: returns a new `ModelResult` with parameter sets at those indices.
            - If `k` is a numpy.ndarray of integers: returns a new `ModelResult` with parameter sets at those indices.
            - If `k` is a numpy.ndarray of booleans: returns a new `ModelResult` with parameter sets where mask is True.

        Returns
        -------
        numpy.ndarray, StructureCore, Structure3D, or ModelResult
            The requested parameter values, initialized structure model, or sliced ModelResult.

        Raises
        ------
        KeyError
            If `k` is not a valid string key, integer index, slice, or numpy array.
        IndexError
            If any index in the numpy array is out of bounds.
        ValueError
            If boolean array length doesn't match number of parameter sets.
        """
        if isinstance(k, tuple):
            if all(isinstance(i, (int, np.integer)) for i in k):
                k = np.asarray(k, dtype=int)
            else:
                raise TypeError("Tuple indexing only supports integer selectors, e.g. model[1,2,3]")

        elif isinstance(k, list):
            k = np.asarray(k)

        if isinstance(k, str):
            try:
                return np.array([params[k] for params in self._param_sets])
            except KeyError:
                pass

            try:
                if k.endswith(("_lb", "_ub", "_err")):
                    name, atr = k.rsplit("_", 1)
                    return np.array([getattr(params[name], atr) for params in self._param_sets])
            except KeyError:
                pass

            raise KeyError(f"Key '{k}' not found in parameter sets")

        elif isinstance(k, int):
            # Return the Structure3D initialized with parameters at index k
            n = len(self._param_sets)
            if k < -n or k >= n:
                raise IndexError(f"Index {k} out of bounds ({-n}-{n - 1})")
            if k < 0:
                k += n
            return self._structure.clone_with_parameters(**self._param_sets[k].structure_parameters)

        elif isinstance(k, slice):
            # Create a new ModelResult with sliced parameters and results
            sliced_result = copy.copy(self)
            sliced_result._param_sets = self._param_sets[k]
            sliced_result._opt_results = self._opt_results[k]
            return sliced_result

        elif isinstance(k, np.ndarray):
            # Handle numpy array indexing
            if k.dtype == bool:
                # Boolean mask array
                if len(k) != len(self._param_sets):
                    raise ValueError(
                        f"Boolean index array length ({len(k)}) doesn't match "
                        f"number of parameter sets ({len(self._param_sets)})"
                    )

                # Create a new ModelResult with masked parameters and results
                masked_result = copy.copy(self)
                masked_result._param_sets = [p for p, mask in zip(self._param_sets, k, strict=False) if mask]
                masked_result._opt_results = [r for r, mask in zip(self._opt_results, k, strict=False) if mask]
                return masked_result

            elif np.issubdtype(k.dtype, np.integer):
                # Integer index array

                # Check if all indices are in bounds
                if np.any((k < 0) | (k >= len(self._param_sets))):
                    out_of_bounds = k[(k < 0) | (k >= len(self._param_sets))]
                    raise IndexError(f"Indices {out_of_bounds} out of bounds (0-{len(self._param_sets) - 1})")

                # Create a new ModelResult with indexed parameters and results
                indexed_result = copy.copy(self)
                indexed_result._param_sets = [self._param_sets[i] for i in k]
                indexed_result._opt_results = [self._opt_results[i] for i in k]
                return indexed_result

            else:
                raise TypeError(f"Numpy array index must be integers or booleans, got {k.dtype}")
        else:
            raise KeyError(f"Key must be a string, integer, slice, or numpy array, got {type(k).__name__}")

    def _ipython_key_completions_(self) -> list[str]:
        if not self._param_sets:
            return []
        return list(self._param_sets[0]._ipython_key_completions_())

    def __getattr__(self, name: str) -> list[Any] | np.ndarray:
        """
        Access attributes from all OptimizeResult instances.

        This provides access to optimization result attributes like 'fun', 'success',
        'message', etc. from all results as a list or array.

        Parameters
        ----------
        name : str
            Name of the OptimizeResult attribute to access

        Returns
        -------
        numpy.ndarray or list
            Array of values for numeric attributes, list for others

        Raises
        ------
        AttributeError
            If attribute doesn't exist in OptimizeResult
        """
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        if "_optimize_result_attrs" not in self.__dict__:
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        if name in self._optimize_result_attrs:
            # Get attribute from all optimization results
            values = [getattr(res, name) for res in self._opt_results]

            # Convert to numpy array if all values are numeric
            if all(isinstance(v, (int, float, bool, np.number)) or v is None for v in values):
                # Replace None with np.nan for numeric arrays
                clean_values = [np.nan if v is None else v for v in values]
                return np.array(clean_values)
            return values

        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __copy__(self):
        """
        Create a shallow copy of this ModelResult object.
        """
        new_obj = ModelResult(
            structure=self._structure, optimize_result=self._opt_results[0], parameters=self._param_sets[0]
        )
        new_obj._opt_results = self._opt_results.copy()
        new_obj._param_sets = self._param_sets.copy()
        new_obj._optimize_result_attrs = self._optimize_result_attrs.copy()
        return new_obj

    # Define __dir__ to show available attributes including OptimizeResult attributes
    def __dir__(self) -> list[str]:
        """List all attributes including those from OptimizeResult."""
        return sorted(set(super().__dir__()) | self._optimize_result_attrs)

    def __add__(self, other: "ModelResult") -> "ModelResult":
        """
        Combines two ModelResult objects if they share the same structure.

        Parameters
        ----------
        other : ModelResult
            Another ModelResult object to combine with.

        Returns
        -------
        ModelResult
            The combined ModelResult object.

        Raises
        ------
        ValueError
            If the structures of the two ModelResult objects are different.
        TypeError
            If `other` is not an instance of ModelResult.
        """
        # Handle empty results
        if isinstance(other, EmptyModelResult):
            return self
        if isinstance(self, EmptyModelResult):
            return other

        if not isinstance(other, ModelResult):
            raise TypeError(f"{other} is not a ModelResult type")

        if not self._structure.is_equal(other._structure):
            raise ValueError(f"{other} has a different structure")

        # Create a new copy of self
        combined = self.__copy__()
        # Append the other's parameters and results
        combined._param_sets.extend(other._param_sets)
        combined._opt_results.extend(other._opt_results)
        return combined

    def __len__(self) -> int:
        """
        Returns the number of parameter sets stored in the ModelResult object.

        Returns
        -------
        int
            The number of parameter sets.
        """
        return len(self._param_sets)

    def save_to_file(
        self,
        filename: str,
        handler: str = "HDF5ModelIO",
        info_keys: tuple[str, ...] = ("parameter",),
        result_keys: tuple[str, ...] = ("cost", "success", "n_fun_evals", "n_iterations"),
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Save the model result to an HDF5 file.

        Parameters
        ----------
        filename : str
            Path to the HDF5 file
        metadata : dict, optional
            Additional metadata to store with the model
        compression : str, optional
            Compression type for datasets, default is "gzip"
        overwrite : bool, optional
            Whether to overwrite existing data at the specified group path, default is False

        Raises
        ------
        IOError
            If file writing fails
        ValueError
            If the group path already exists and overwrite=False
        """
        from .model_io import ModelIO

        load = ModelIO.get_plugin(handler)
        load.save(
            self,
            filename,
            info_keys=info_keys,
            result_keys=result_keys,
            metadata=metadata,
            overwrite=overwrite,
            **kwargs,
        )

    @classmethod
    def load_from_file(
        cls,
        filename: str,
        handler: str = "HDF5ModelIO",
        structure: Structure3D | StructureCore | None = None,
        **kwargs: Any,
    ) -> "ModelResult":
        """
        Load a ModelResult from an HDF5 file.

        Parameters
        ----------
        filename : str
            Path to the HDF5 file
        structure : Structure3D or StructureCore
            Structure object to associate with the loaded model

        Returns
        -------
        ModelResult
            The loaded model result
        """
        from .model_io import ModelIO

        load = ModelIO.get_plugin(handler)
        return load.load(filename, structure, **kwargs)


class EmptyModelResult(ModelResult):
    def __init__(self):
        self._opt_results = []
        self._param_sets = []
        self._optimize_result_attrs = set()

    def __call__(self, *args, **kwargs):
        raise ValueError("EmptyModelResult: No results available.")

    def __getitem__(self, k):
        raise ValueError("EmptyModelResult: No results available.")

    def __repr__(self):
        return "<EmptyModelResult| No parameter sets |>"

    def __bool__(self):
        return False


class FreeModel(Models):
    """
    A model collection with user-defined shape profile and parameter grid.

    Unlike :class:`ModelResult`, ``FreeModel`` does not require an optimization
    step.  Users create a :class:`~gal3d.shape.Structure3D` or
    :class:`~gal3d.shape.StructureCore` and a list of parameter sets, then use
    :class:`~gal3d.visualization.model_projector.ModelProjector` plugins to
    generate 2D projections — identical to the ``ModelResult`` workflow.

    Parameters
    ----------
    structure : Structure3D or StructureCore
        The 3D structure defining the shape geometry and coordinate system.
    parameters_list : list of Parameters or list of dict
        One parameter set per entry in the collection.  Each entry may be a
        :class:`~gal3d.optimization.parameter.Parameters` instance or a plain
        ``dict`` mapping parameter names to values.

    Examples
    --------
    >>> from gal3d.shape import StructureCore
    >>> from gal3d.optimization.result import FreeModel
    >>> structure = StructureCore("RotateOnly", "Ellipsoid_S")
    >>> params = [structure.parameters.new(a=1.0, eps_ab=0.5), structure.parameters.new(a=2.0, eps_ab=0.5, sa=2, sb=2)]
    >>> params[0].add_info(parameter=2.0)
    >>> params[1].add_info(parameter=1.0)
    >>> fm = FreeModel(structure, params)
    >>> len(fm)
    2
    >>> fm["a"]
    array([1., 2.])
    >>> isinstance(fm[0], StructureCore)
    True
    """

    def __init__(self, structure: Structure3D | StructureCore, parameters_list: list["Parameters"]):
        if len(parameters_list) == 0:
            raise ValueError("parameters_list must contain at least one parameter set")
        self._structure = structure
        self._param_sets = list(parameters_list)
        self._display_show_all = False

    # ------------------------------------------------------------------
    # Models interface
    # ------------------------------------------------------------------

    @property
    def structure(self) -> Structure3D | StructureCore:
        """The underlying 3D structure."""
        return self._structure

    def __len__(self) -> int:
        """Number of parameter sets."""
        return len(self._param_sets)

    @overload
    def __getitem__(self, k: int) -> Structure3D | StructureCore: ...

    @overload
    def __getitem__(self, k: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, k: slice) -> "FreeModel": ...

    @overload
    def __getitem__(self, k: np.ndarray) -> "FreeModel": ...

    @overload
    def __getitem__(self, k: list[int]) -> "FreeModel": ...

    def __getitem__(
        self, k: int | str | slice | np.ndarray | list[int]
    ) -> Union[StructureCore, Structure3D, np.ndarray, "FreeModel"]:
        """Access parameter sets by index, name, or slice.

        Parameters
        ----------
        k : int, str, slice, list[int], or numpy.ndarray
            - ``int``  → :class:`StructureCore` / :class:`Structure3D` with the
              *k*-th parameter set applied.
            - ``str``  → ``np.ndarray`` of that parameter's values across all sets.
            - ``slice`` → new :class:`FreeModel` with the sliced subset.
            - ``list`` / ``ndarray[int]`` → new :class:`FreeModel` indexed by those
              positions.
            - ``ndarray[bool]`` → new :class:`FreeModel` where mask is ``True``.
        """
        if isinstance(k, list):
            k = np.asarray(k)

        if isinstance(k, str):
            try:
                return np.array([params[k] for params in self._param_sets])
            except KeyError:
                pass

            raise KeyError(f"Key '{k}' not found in parameter sets")

        elif isinstance(k, int):
            n = len(self._param_sets)
            if k < -n or k >= n:
                raise IndexError(f"Index {k} out of bounds ({-n}-{n - 1})")
            if k < 0:
                k += n
            return self._structure.clone_with_parameters(**self._param_sets[k])

        elif isinstance(k, slice):
            sliced = copy.copy(self)
            sliced._param_sets = self._param_sets[k]
            return sliced

        elif isinstance(k, np.ndarray):
            if k.dtype == bool:
                if len(k) != len(self._param_sets):
                    raise ValueError(
                        f"Boolean index array length ({len(k)}) doesn't match "
                        f"number of parameter sets ({len(self._param_sets)})"
                    )
                masked = copy.copy(self)
                masked._param_sets = [p for p, m in zip(self._param_sets, k, strict=False) if m]
                return masked
            elif np.issubdtype(k.dtype, np.integer):
                if np.any((k < 0) | (k >= len(self._param_sets))):
                    out_of_bounds = k[(k < 0) | (k >= len(self._param_sets))]
                    raise IndexError(f"Indices {out_of_bounds} out of bounds (0-{len(self._param_sets) - 1})")
                indexed = copy.copy(self)
                indexed._param_sets = [self._param_sets[i] for i in k]
                return indexed
            else:
                raise TypeError(f"Numpy array index must be integers or booleans, got {k.dtype}")
        else:
            raise KeyError(f"Key must be a string, integer, slice, or numpy array, got {type(k).__name__}")

    # ------------------------------------------------------------------
    # dict-like helpers
    # ------------------------------------------------------------------

    def keys(self):
        """Get parameter keys from the first parameter set."""
        if not self._param_sets:
            return {}.keys()
        first = self._param_sets[0]
        if hasattr(first, "keys"):
            return first.keys()
        return first.keys() if isinstance(first, dict) else {}.keys()

    def get(self, key: str, index: int | None = None, default: Any = None) -> list[Any] | Any:
        """Mimic dict.get: return values for *key* from all parameter sets.

        Parameters
        ----------
        key : str
            The key to look up.
        index : int, optional
            If given, return only the value from that parameter set.
        default : Any
            Value returned when *key* is not found.
        """
        try:
            if index is not None:
                return self._param_sets[index][key]
            return [params[key] for params in self._param_sets]
        except (KeyError, IndexError):
            return default

    def _ipython_key_completions_(self) -> list[str]:
        if not self._param_sets:
            return []
        try:
            return list(self.keys())
        except Exception:
            return []

    # ------------------------------------------------------------------
    # combination
    # ------------------------------------------------------------------

    def __add__(self, other: "FreeModel") -> "FreeModel":
        """Combine two FreeModel instances that share the same structure.

        Raises
        ------
        TypeError
            If *other* is not a :class:`FreeModel`.
        ValueError
            If the structures differ.
        """
        if not isinstance(other, FreeModel):
            raise TypeError(f"Can only add FreeModel to FreeModel, got {type(other).__name__}")
        if not self._structure.is_equal(other._structure):
            raise ValueError("Structures differ; cannot combine FreeModel instances")
        combined = copy.copy(self)
        combined._param_sets = self._param_sets + other._param_sets
        return combined

    def __copy__(self):
        """Shallow copy."""
        new_obj = FreeModel(self._structure, [self._param_sets[0]])
        new_obj._param_sets = self._param_sets.copy()
        return new_obj
