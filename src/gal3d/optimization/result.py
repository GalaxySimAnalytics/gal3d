"""
Model result classes for optimization algorithms.

"""

import copy
import logging
from abc import ABC, abstractmethod
from html import escape as _html_escape
from typing import TYPE_CHECKING, Any, Literal, TypeVar, Union, overload

try:
    from typing import Self  # type: ignore[attr-defined]
except ImportError:
    from typing_extensions import Self

import numpy as np

from gal3d.shape import Structure3D, StructureCore

from .optimizer import OptimizeResult

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .parameter import Parameter, Parameters
    from .resultplot import ResultErrorbar, ResultPlot, ResultScatter

logger = logging.getLogger("gal3d.optimization.result")


_Row = TypeVar("_Row")
_DISPLAY_EDGE = 5

_DEFAULT_IO_HANDLER = "HDF5ModelIO"
# Shared with ModelIOBase so direct plugin calls persist the same fields.
_DEFAULT_INFO_KEYS = ("parameter",)
_DEFAULT_RESULT_KEYS = ("cost", "success", "n_fun_evals", "n_iterations")


def _select_rows(rows: list[_Row], selector: slice | np.ndarray) -> list[_Row]:
    """Apply the same validated selector to parameter rows and optimizer rows."""
    if isinstance(selector, slice):
        return rows[selector]
    if selector.dtype == bool:
        return [row for row, keep in zip(rows, selector, strict=False) if keep]
    return [rows[i] for i in selector]


class Models(ABC):
    """
    Abstract base class for parameterized model collections.

    This defines the common interface shared by :class:`ModelResult` (optimization-
    derived) and :class:`FreeModel` (user-defined).  Any object implementing this
    interface can be passed to :class:`~gal3d.visualization.model_projector.ModelProjector`
    plugins for 2D projection.

    Subclasses supply the structure and an ordered list of parameter sets.
    The base implementation handles indexing and parameter lookup.
    """

    _param_sets: list["Parameters"]

    @property
    @abstractmethod
    def structure(self) -> Union["StructureCore", "Structure3D"]:
        """The underlying 3D structure (coordinate + geometry)."""
        ...

    def __len__(self) -> int:
        """Number of parameter sets in the collection."""
        return len(self._param_sets)

    def keys(self):
        """Get parameter keys from the first parameter set."""
        if not self._param_sets or not hasattr(self._param_sets[0], "keys"):
            return {}.keys()
        return self._param_sets[0].keys()

    def get(self, key: str, index: int | None = None, default: Any = None) -> list[Any] | Any:
        """
        Return the values for the given key from one or all parameter sets.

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

    # ------------------------------------------------------------------
    # __getitem__ hooks — override in subclasses for custom behaviour
    # ------------------------------------------------------------------

    def _resolve_string_key(self, k: str) -> np.ndarray:
        """Return an array of parameter values for string key *k* across all sets.

        Override in :class:`ModelResult` to add ``_lb`` / ``_ub`` / ``_err``
        suffix resolution on :class:`~gal3d.optimization.parameter.Parameter`
        attributes.
        """
        try:
            return np.array([params[k] for params in self._param_sets])
        except KeyError as e:
            raise KeyError(f"Key '{k}' not found in parameter sets") from e

    def _get_params_for_structure(self, idx: int) -> dict:
        """Return a ``**kwargs`` dict for :meth:`StructureCore.clone_with_parameters`
        from the *idx*-th parameter set.

        Handles both :class:`~gal3d.optimization.parameter.Parameters` (via its
        :attr:`structure_parameters` property) and plain ``dict`` entries.
        """
        params = self._param_sets[idx]
        if hasattr(params, "structure_parameters"):
            return params.structure_parameters
        return dict(params)

    def _apply_slice(self, k: slice | np.ndarray) -> None:
        """Mutate ``self`` to contain only the sliced subset of parameter sets.

        Called by :meth:`__getitem__` on a fresh shallow copy.  Override in
        :class:`ModelResult` to additionally slice ``_opt_results``.
        """
        self._param_sets = _select_rows(self._param_sets, k)

    # ------------------------------------------------------------------
    # Unified __getitem__
    # ------------------------------------------------------------------

    @overload
    def __getitem__(self, k: int) -> Union["StructureCore", "Structure3D"]: ...

    @overload
    def __getitem__(self, k: str) -> np.ndarray: ...

    @overload
    def __getitem__(self, k: slice) -> Self: ...

    @overload
    def __getitem__(self, k: np.ndarray) -> Self: ...

    @overload
    def __getitem__(self, k: list[int]) -> Self: ...

    @overload
    def __getitem__(self, k: tuple[int, ...]) -> Self: ...

    def __getitem__(self, k):
        """Access parameter sets by index, name, slice, or array.

        Parameters
        ----------
        k : int, str, slice, list[int], tuple[int, ...], or numpy.ndarray
            - ``int``  → :class:`StructureCore` / :class:`Structure3D` with the
              *k*-th parameter set applied.
            - ``str``  → ``np.ndarray`` of that parameter's values across all sets.
            - ``slice`` → new instance with the sliced subset.
            - ``list`` / ``tuple`` / ``ndarray[int]`` → new instance indexed by
              those positions.
            - ``ndarray[bool]`` → new instance where mask is ``True``.
        """
        # --- preprocess tuple / list → ndarray --------------------------
        if isinstance(k, tuple):
            if all(isinstance(i, (int, np.integer)) for i in k):
                k = np.asarray(k, dtype=int)
            else:
                raise TypeError("Tuple indexing only supports integer selectors, e.g. model[1, 2, 3]")
        elif isinstance(k, list):
            k = np.asarray(k)

        # --- dispatch ---------------------------------------------------
        if isinstance(k, str):
            return self._resolve_string_key(k)

        elif isinstance(k, int):
            n = len(self)
            if k < -n or k >= n:
                raise IndexError(f"Index {k} out of bounds ({-n}-{n - 1})")
            if k < 0:
                k += n
            return self.structure.clone_with_parameters(**self._get_params_for_structure(k))

        elif isinstance(k, np.ndarray):
            if k.dtype == bool:
                if len(k) != len(self):
                    raise ValueError(
                        f"Boolean index array length ({len(k)}) doesn't match number of parameter sets ({len(self)})"
                    )
            elif np.issubdtype(k.dtype, np.integer):
                if np.any((k < 0) | (k >= len(self))):
                    out_of_bounds = k[(k < 0) | (k >= len(self))]
                    raise IndexError(f"Indices {out_of_bounds} out of bounds (0-{len(self) - 1})")
            else:
                raise TypeError(f"Numpy array index must be integers or booleans, got {k.dtype}")
        elif not isinstance(k, slice):
            raise KeyError(f"Key must be a string, integer, slice, or numpy array, got {type(k).__name__}")

        new = copy.copy(self)
        new._apply_slice(k)
        return new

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
        coor = getattr(self.structure, "coordinate_name", "N/A")
        shape = getattr(self.structure, "geometry_name", "N/A")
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

    def _display_table(self, nd: int = 3) -> tuple[list[str], list[dict[str, str] | None]]:
        """Build only visible text and HTML rows, using None to mark an omitted range."""
        param_names = list(self.keys())
        show_err = self._show_param_err()
        extra_cols = self._extra_columns()
        records: list[dict[str, str] | None] = []

        total = len(self)
        indices: Iterable[int | None] = range(total)
        if not self._display_show_all and total > 2 * _DISPLAY_EDGE:
            indices = (*range(_DISPLAY_EDGE), None, *range(total - _DISPLAY_EDGE, total))

        for idx in indices:
            if idx is None:
                records.append(None)
                continue
            row: dict[str, str] = {"#": str(idx)}
            for col in extra_cols:
                row[col] = self._extra_cell(idx, col, nd)
            for name in param_names:
                try:
                    v = self._param_sets[idx][name]
                    row[name] = self._format_param_cell(v, nd=nd, show_err=show_err)
                except (KeyError, IndexError):
                    row[name] = "—"
            records.append(row)
        return ["#", *extra_cols, *param_names], records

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

        cols, display_rows = self._display_table()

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
        note = f"[{len(self)} rows × {n_params} parameters]"  # ×
        if None in display_rows:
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

        cols, display_rows = self._display_table()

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
        if None in display_rows:
            note_html = (
                f"<div class='mr-note'>showing first {_DISPLAY_EDGE} and last {_DISPLAY_EDGE}"
                f" of {len(self)} rows &mdash; use"
                " <code>head(n)</code>&nbsp;/&nbsp;<code>tail(n)</code>"
                " or slicing to select rows.</div>"
            )
        elif self._display_show_all:
            note_html = f"<div class='mr-note'>showing all {len(self)} rows (via head&nbsp;/&nbsp;tail).</div>"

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

    # Never infer the frame of unmarked historical parameters.
    _shift_euler_convention: str | None = None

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
        if structure.coordinate_name == "ShiftEuler":
            self._shift_euler_convention = self._world_convention()
        self._opt_results = [optimize_result]
        self._param_sets = [parameters]

        # Cache OptimizeResult fields for __getattr__ and __dir__
        self._optimize_result_attrs = set(optimize_result.keys())

    @classmethod
    def _from_rows(
        cls, structure: Structure3D | StructureCore, param_sets: list["Parameters"], opt_results: list[OptimizeResult]
    ) -> "ModelResult":
        """Take ownership of materialized rows, using the first result to define attribute access."""
        result = cls(structure=structure, optimize_result=opt_results[0], parameters=param_sets[0])
        result._param_sets = param_sets
        result._opt_results = opt_results
        return result

    # ------------------------------------------------------------------
    # Display hooks (override Models defaults)
    # ------------------------------------------------------------------

    @property
    def _klass_name(self) -> str:
        return "ModelResult"

    def _summary_fields(self) -> dict[str, str]:
        fields = super()._summary_fields()
        fields["error_method"] = getattr(self._structure, "error_method_name", "N/A")
        return fields

    def _extra_columns(self) -> list[str]:
        return ["cost"]

    def _extra_cell(self, idx: int, col: str, nd: int) -> str:
        if col == "cost":
            try:
                # Only the built-in property is a direct projection of the stored rows.
                if type(self).cost is ModelResult.cost:
                    c = getattr(self._opt_results[idx], "cost", None)
                    if c is None:
                        return "—"
                else:
                    c = self.cost[idx]
            except IndexError:
                return "—"
            if isinstance(c, np.ndarray) and c.ndim == 0:
                c = c[()]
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

    @staticmethod
    def _world_convention() -> str:
        from gal3d.shape.coordinate_plugins import ShiftEuler

        return f"world-{ShiftEuler.EulerSeq}-rad-v1"

    @property
    def shift_euler_convention(self) -> str | None:
        """Versioned ShiftEuler convention, or None for unmarked or unrelated models."""
        return self._shift_euler_convention

    def _check_shift_euler_constraints(self, rows: list["Parameters"]) -> None:
        """Prevent a template from changing stored world coordinates when a row is selected."""
        rules = self.structure.parameters.constraint_keys()
        if not rules:
            return
        for row in rows:
            values = getattr(row, "structure_parameters", row)
            selected = self.structure.clone_with_parameters(**values)
            for name in rules:
                if not np.isclose(selected.parameters[name], values[name], atol=1e-14, rtol=1e-12):
                    raise ValueError(f"Template constraint on {name!r} conflicts with a stored ShiftEuler row")

    def resolve_shift_euler(self, *, source_frame: Literal["world", "rotated"]) -> "ModelResult":
        """Resolve an unmarked ShiftEuler model without changing this result or its file.

        Choose ``world`` for centers authored in world coordinates or ``rotated``
        to preserve an old fast fitting objective. The latter returns evaluation
        snapshots with fixed centers and unknown center uncertainties. Refit to
        obtain valid bounds, covariance and solver diagnostics in the new frame.
        """
        from .parameter import Parameter, Parameters

        if self.structure.coordinate_name != "ShiftEuler" or self.shift_euler_convention is not None:
            raise ValueError("Only unmarked ShiftEuler models can be resolved")
        if source_frame not in ("world", "rotated"):
            raise ValueError("source_frame must be 'world' or 'rotated'")
        if not self._param_sets:
            raise ValueError("No ShiftEuler rows to convert")
        structure = self.structure.copy()
        structure.parameters = structure.create_parameters()
        for old in self._param_sets:
            missing = structure.parameters.keys() - set(old.all_parameter_names)
            if missing:
                raise ValueError(f"Missing legacy parameters {sorted(missing)}. Load with the original structure.")
        if source_frame == "world":
            self._check_shift_euler_constraints(self._param_sets)
            manual = copy.deepcopy(self)
            manual._shift_euler_convention = self._world_convention()
            return manual

        # Historical constraints may refer to local x/y/z, even on other axes.
        # Materialize each row independently, including repeated slice indices.
        rows = []
        for old in self._param_sets:
            row = Parameters(old.structure_parameters)
            row.add_derived(structure.derived_param_funcs())
            row.add_info(**{key: copy.deepcopy(old.get_info(key)) for key in old.info_keys()})
            center = row.get_derived("pos") @ row.get_derived("rot_matrix")
            for name, value in zip(("x", "y", "z"), center, strict=True):
                row[name] = Parameter(value, lb=value, ub=value, err=np.nan)
            rows.append(row)

        # Jacobians, covariance, start vectors and active bounds refer to the old chart.
        summaries = [
            OptimizeResult({key: result[key] for key in _DEFAULT_RESULT_KEYS if key in result})
            for result in self._opt_results
        ]
        return ModelResult._from_rows(structure, rows, summaries)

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

    # ------------------------------------------------------------------
    # __getitem__ hooks (override Models)
    # ------------------------------------------------------------------

    def _resolve_string_key(self, k: str) -> np.ndarray:
        """Add ``_lb`` / ``_ub`` / ``_err`` suffix resolution on top of base lookup."""
        try:
            return super()._resolve_string_key(k)
        except KeyError:
            pass

        # Try suffix-based access: name_lb, name_ub, name_err → Parameter attributes
        try:
            if k.endswith(("_lb", "_ub", "_err")):
                name, atr = k.rsplit("_", 1)
                return np.array([getattr(params[name], atr) for params in self._param_sets])
        except (KeyError, AttributeError):
            pass

        raise KeyError(f"Key '{k}' not found in parameter sets")

    def _apply_slice(self, k: slice | np.ndarray) -> None:
        """Slice ``_param_sets`` and ``_opt_results``."""
        super()._apply_slice(k)
        self._opt_results = _select_rows(self._opt_results, k)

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
        new_obj = ModelResult._from_rows(self._structure, self._param_sets.copy(), self._opt_results.copy())
        new_obj._shift_euler_convention = self.shift_euler_convention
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

        return self._join_with([other])

    def _join_with(self, others: list["ModelResult"]) -> "ModelResult":
        """Copy the first collection once, preserving its structure and cached attribute names."""
        combined = self
        for other in others:
            if not self._structure.is_equal(other._structure):
                raise ValueError(f"{other} has a different structure")
            if self.shift_euler_convention != other.shift_euler_convention:
                raise ValueError("Cannot combine models with different ShiftEuler conventions")
            if self.shift_euler_convention and self.structure is not other.structure:
                self._check_shift_euler_constraints(other._param_sets)
            if combined is self:
                combined = self.__copy__()
            combined._param_sets.extend(other._param_sets)
            combined._opt_results.extend(other._opt_results)
        return combined

    def save_to_file(
        self,
        filename: str,
        handler: str = _DEFAULT_IO_HANDLER,
        info_keys: tuple[str, ...] = _DEFAULT_INFO_KEYS,
        result_keys: tuple[str, ...] = _DEFAULT_RESULT_KEYS,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Save the model result to an HDF5 file.

        Constrained values are stored per row with equal lower and upper
        bounds. Python constraint functions are not serialized. Pass the
        original structure when loading to reuse its rules for further fits.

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
        handler: str = _DEFAULT_IO_HANDLER,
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


def combine_results(results: list[ModelResult]) -> ModelResult:
    """Combine fitted rows in order, preserving Python addition for plugin-defined results."""
    if not results:
        return EmptyModelResult()
    first, *others = results
    if any(type(result) is not ModelResult for result in results):
        # Respect empty-result identity and plugin overrides of __add__ or __radd__.
        return sum(others, first)
    return first._join_with(others)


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

    def get(self, key: str, index: int | None = None, default: Any = None) -> list[Any] | Any:
        """Return the default for either a missing parameter or an out-of-range row."""
        try:
            return super().get(key, index=index, default=default)
        except IndexError:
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
        combined._param_sets.extend(other._param_sets)
        return combined

    def __copy__(self):
        """Shallow copy."""
        new_obj = FreeModel(self._structure, [self._param_sets[0]])
        new_obj._param_sets = self._param_sets.copy()
        return new_obj
