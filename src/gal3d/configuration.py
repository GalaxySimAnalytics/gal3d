"""
Module: gal3d.configuration

Centralized configuration for gal3d with safe defaults, validation, and easy persistence.

Quick start
-----------
>>> from gal3d.configuration import config
>>>
>>> # Inspect core settings
>>> print(config.general.number_of_threads)
>>> print(config.general.use_cython)
>>>
>>> # Change threads and backend
>>> config.general.number_of_threads = 8
>>> config.general.use_cython = False  # True: Cython (default), Numba currently disabled
>>>
>>> # Enable your plugin package for discovery
>>> config.plugin_modules.add_module("gal3d.my_plugins")
>>>
>>> # Save and load
>>> config.save("my_config.json")
>>> config.load("my_config.json")

Plugin discovery
----------------
Add modules that define PluginManager subclasses (or import them) so they self-register:
>>> config.plugin_modules.add_module("gal3d.optimization.optimizer")
>>> # later:
>>> from gal3d.plugin import PluginManagerRegistry
>>> PluginManagerRegistry.print_plugins()

"""

import json
import os
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields
from enum import IntEnum
from pprint import pformat
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Optional

if TYPE_CHECKING:
    from logging import Logger

try:
    import psutil
except ImportError:
    cpu_count = os.cpu_count() or 1
else:
    cpu_count = psutil.cpu_count(logical=False) or os.cpu_count() or 1


DEFAULT_PLUGIN_MODULES = {
    "gal3d.point.density_estimator",
    "gal3d.shape.geometry",
    "gal3d.shape.coordinate",
    "gal3d.visualization.model_projector",
    "gal3d.optimization.optimizer",
    "gal3d.optimization.model_io",
    "gal3d.characterization.characterizer",
    "gal3d.model_workflow.fit_workflow",
    "gal3d.model_workflow.error_workflow",
}


class IterationMethod(IntEnum):
    r"""
    Root-finding iteration methods for ray-ellipsoid intersection.

    ``NEWTON``
        Newton's method, with first-order convergence near the root.

        .. math::

           x_{n+1} = x_n - \frac{f(x_n)}{f'(x_n)}

    ``HALLEY``
        Halley's method, with second-order derivative information.

        .. math::

           x_{n+1} =
           x_n - \frac{2 f(x_n) f'(x_n)}
                    {2 (f'(x_n))^2 - f(x_n) f''(x_n)}

    ``HOUSEHOLDER``
        Third-order Householder iteration.

        .. math::

           x_{n+1} =
           x_n -
           \frac{6 f(x_n) (f'(x_n))^2 - 3 f(x_n)^2 f''(x_n)}
                {6 (f'(x_n))^3 - 6 f(x_n) f'(x_n) f''(x_n) + f(x_n)^2 f'''(x_n)}
    """

    NEWTON = 1
    HALLEY = 2
    HOUSEHOLDER = 3

    @property
    def value(self) -> Literal[1, 2, 3]:
        return super().value

    def __repr__(self) -> str:
        return f"{self.name}({self.value})"


@dataclass
class BaseConfig:
    """Base configuration class with common functionality."""

    def __repr__(self) -> str:
        """Prettier representation of the config object."""
        cls_name = self.__class__.__name__
        attrs = pformat(asdict(self), indent=2)
        return f"{cls_name}:\n{attrs}"

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Validate configuration values. To be implemented by subclasses."""

    def _restore_default(self, name: str) -> None:
        """Use the declared scalar default when validation can recover."""
        value = self.__dataclass_fields__[name].default
        setattr(self, name, value)
        warnings.warn(f"Invalid {name} corrected to {value}", stacklevel=3)


@dataclass(slots=True)
class GeneralConfig(BaseConfig):
    """
    General configuration parameters.

    Parameters
    ----------
    min_batchsize : int
        Minimum batch size for processing, to prevent memory overflow.
    number_of_threads : int
        Number of threads for parallel processing; default is 1.
    use_cython : bool
        Use Cython for acceleration; if False and numba is available, use numba.
    max_instances : int
        Maximum number of cached instances.
    """

    min_batchsize: int = 200000  # Minimum batch size for processing
    number_of_threads: int = 1  # Number of threads for parallel processing
    use_cython: bool = True  # Use Cython for acceleration
    max_instances: int = 20  # Maximum number of cached instances

    def validate(self) -> None:
        """Validate and correct configuration values."""
        if self.min_batchsize <= 0:
            self._restore_default("min_batchsize")

        if self.number_of_threads <= 0:
            self.number_of_threads = cpu_count

        if self.max_instances <= 0:
            self._restore_default("max_instances")

        if not self.use_cython:
            self.use_cython = True
            warnings.warn("Numba support has been disabled. Using Cython as a fallback.", UserWarning, stacklevel=2)

    def optimize_thread_count(
        self,
        benchmark_size: int = 1024,
        min_threads: int = 1,
        max_threads: int | None = None,
        test_function: Callable | None = None,
        iterations: int = 100,
        progress_bar: bool = False,
        print_result: bool = False,
        early_stop: bool = True,
        real_world_factor: float = 0.75,
        return_mode: Literal["recommended", "fastest", "adjusted", "balanced"] = "recommended",
    ) -> int:
        """
        Find the optimal thread count for OpenMP/nogil parallel functions through benchmarking.

        This is now a wrapper around gal3d.util.thread_optimizer.optimize_thread_count

        Parameters
        ----------
        benchmark_size : int, optional
            Size of the arrays used for benchmarking, by default 1,024.
        min_threads : int, optional
            Minimum number of threads to test, by default 1.
        max_threads : int, optional
            Maximum number of threads to test, defaults to 2x physical cores if None.
        test_function : Callable, optional
            Custom function to benchmark. If None, uses RotateAndShift as default test.
        iterations : int, optional
            Number of iterations for each benchmark, by default 100.
        progress_bar : bool, optional
            Whether to show a progress bar during benchmarking, by default False.
        print_result : bool, optional
            Whether to print the result of the benchmarking, by default False.
        early_stop : bool, optional
            Whether to stop testing when performance degrades, by default True.
        real_world_factor : float, optional
            Factor to apply to raw thread count for real-world workloads, by default 0.75.
        return_mode: Literal["recommended", "fastest", "adjusted", "balanced"], optional
            The mode for returning the thread count, by default "recommended".

        Returns
        -------
        int
            Optimal thread count for the current system

        Examples
        --------
        >>> from gal3d.configuration import config
        >>> optimal_threads = config.general.optimize_thread_count()
        >>> config.general.number_of_threads = optimal_threads
        """
        from gal3d.util.thread_optimizer import optimize_thread_count as _optimize

        # Create a function to set thread count
        def set_threads(n):
            self.number_of_threads = n

        # Use the utility function
        return _optimize(
            set_threads,
            benchmark_size=benchmark_size,
            min_threads=min_threads,
            max_threads=max_threads,
            test_function=test_function,
            iterations=iterations,
            progress_bar=progress_bar,
            print_result=print_result,
            early_stop=early_stop,
            real_world_factor=real_world_factor,
            return_mode=return_mode,
        )

    def set_optimal_thread_count(self, logger: Optional["Logger"] = None) -> None:
        """
        Benchmark and set the optimal thread count automatically.

        This is a convenience method that runs optimize_thread_count()
        and automatically updates the configuration with the result.
        """
        optimal_threads = self.optimize_thread_count()
        self.number_of_threads = optimal_threads
        if logger is not None:
            logger.info("Thread count has been set to optimal value: %d", optimal_threads)


@dataclass
class LoggerConfig(BaseConfig):
    """
    Logger configuration parameters.

    Parameters
    ----------
    level : int
        Logging level (10: debug, 20: info, 30: warning, 40: error, 50: critical).
    save_file : bool
        Whether to save logs to a file.
    file_name : str
        Log file name.
    file_level : int
        Log file level.
    stream_level : int
        Console log level.
    """

    level: int = 20  # Logging level
    save_file: bool = False  # Save logs to a file
    file_name: str = "gal3d.log"  # Log file name
    file_level: int = 20  # Log file level
    stream_level: int = 20  # Console log level


@dataclass
class DensitySPHConfig(BaseConfig):
    """
    DensitySPH configuration parameters.

    Parameters
    ----------
    k_neighbors : int
        Number of neighbors to use for SPH density estimation.
    leafsize : int, optional
        Leaf size for K-D tree construction. If None, will be set to max(k_neighbors // 2, 10).
    workers : int, optional
        Number of worker threads to use. If None, will be set to the number of CPU cores.
    """

    k_neighbors: int = 32
    leafsize: int | None = None
    workers: int | None = None

    def validate(self) -> None:
        """Validate and correct configuration values."""
        if self.k_neighbors <= 0:
            self._restore_default("k_neighbors")

        if self.leafsize is None or self.leafsize <= 0:
            invalid = self.leafsize is not None
            self.leafsize = max(int(self.k_neighbors / 2), 10)
            if invalid:
                warnings.warn(f"Invalid leafsize corrected to {self.leafsize}", stacklevel=2)
        if self.workers is None or self.workers <= 0:
            self.workers = cpu_count


@dataclass
class LOSIntegratorConfig(BaseConfig):
    """
    Configuration for the adaptive Simpson line-of-sight integrator.

    Parameters
    ----------
    nz_min : int
        Minimum number of z samples (odd) for the base Simpson grid.
    nz_max : int
        Maximum number of z samples per pixel before accepting an
        unconverged result with a warning.
    rtol : float
        Relative tolerance for the adaptive integrator.
    atol : float
        Absolute tolerance for the adaptive integrator.
    """

    nz_min: int = 33
    nz_max: int = 4097
    rtol: float = 1e-4
    atol: float = 1e-8

    def validate(self) -> None:
        if self.nz_min < 3:
            raise ValueError(f"nz_min must be >= 3, got {self.nz_min}")
        if self.nz_max < self.nz_min:
            raise ValueError(f"nz_max ({self.nz_max}) must be >= nz_min ({self.nz_min})")
        if self.rtol < 0:
            raise ValueError(f"rtol must be >= 0, got {self.rtol}")
        if self.atol < 0:
            raise ValueError(f"atol must be >= 0, got {self.atol}")


@dataclass
class SPHRenderConfig(BaseConfig):
    """
    SPH rendering configuration parameters.

    Parameters
    ----------
    resolution : int
        Resolution of the rendered image.
    render_double : bool
        Whether to use double precision for rendering.
    subsample : int
        Subsampling factor. Particles subsampled by this factor.
    """

    resolution: int = 500
    render_double: bool = False  # Use double precision for rendering
    subsample: int = 1  # Subsampling factor

    def validate(self) -> None:
        """Validate and correct configuration values."""
        if self.resolution <= 0:
            self._restore_default("resolution")

        if self.subsample <= 0:
            self._restore_default("subsample")


@dataclass
class EllipsoidConfig(BaseConfig):
    """
    Ellipsoid_S configuration parameters.

    Parameters
    ----------
    DistIteration : IterationMethod
        Distance iteration method.
    LineIteration : IterationMethod
        Line iteration method.
    MaxIterationDist : int
        Maximum iterations for ray distance.
    MaxIterationLine : int
        Maximum iterations for line intersection.
    """

    DistIteration: IterationMethod = IterationMethod.HALLEY  # Distance iteration method
    LineIteration: IterationMethod = IterationMethod.HALLEY  # Line iteration method  #TODO, currently only Newton
    MaxIterationDist: int = 100  # Maximum iterations for ray distance
    MaxIterationLine: int = 100  # Maximum iterations for line intersection
    # Only this parameter is exposed for eps_ac_s
    EpsTableN: int = 81

    def __setattr__(self, name, value):
        if name in ("DistIteration", "LineIteration"):
            value = IterationMethod(value)
        super().__setattr__(name, value)

    def validate(self) -> None:
        """Validate and correct configuration values."""

        if self.MaxIterationDist <= 0:
            self._restore_default("MaxIterationDist")

        if self.MaxIterationLine <= 0:
            self._restore_default("MaxIterationLine")

        if self.EpsTableN <= 1:
            self._restore_default("EpsTableN")


def default_module():
    """Get the default set of plugin modules for discovery."""
    return DEFAULT_PLUGIN_MODULES.copy()


@dataclass
class PluginManagerConfig(BaseConfig):
    """
    Plugin Manager configuration.

    Parameters
    ----------
    modules : Set[str]
        Set of module paths to be loaded by the plugin manager.
    """

    section_name: ClassVar[str] = "plugin_manager"
    modules: set[str] = field(default_factory=default_module)

    def __setattr__(self, name, value):
        if name == "modules":
            value = set(value)
        super().__setattr__(name, value)

    def to_dict(self) -> dict[str, Any]:
        """Convert plugin manager config to dictionary."""
        return {"modules": sorted(self.modules)}

    def add_module(self, module_path: str) -> None:
        """
        Add a module to the plugin manager.

        Parameters
        ----------
        module_path : str
            Path to the module to add.
        """
        self.modules.add(module_path)

    def remove_module(self, module_path: str) -> None:
        """
        Remove a module from the plugin manager.

        Parameters
        ----------
        module_path : str
            Path to the module to remove.
        """
        self.modules.discard(module_path)


@dataclass
class Config:
    """
    Top-level configuration dataclass.

    Parameters
    ----------
    general : GeneralConfig
        General settings section.
    logger : LoggerConfig
        Logger settings section.
    densitysph : DensitySPHConfig
        Density SPH settings section.
    los_integrator : LOSIntegratorConfig
        Line-of-sight integrator settings section.
    sph_render : SPHRenderConfig
        SPH rendering settings section.
    ellipsoid_s : EllipsoidConfig
        Ellipsoid_S settings section.
    plugin_modules : PluginManagerConfig
        Plugin manager discovery settings.
    """

    general: GeneralConfig = field(default_factory=GeneralConfig, metadata={"title": "General"})
    logger: LoggerConfig = field(default_factory=LoggerConfig, metadata={"title": "Logger"})
    densitysph: DensitySPHConfig = field(default_factory=DensitySPHConfig, metadata={"title": "DensitySPH"})
    los_integrator: LOSIntegratorConfig = field(
        default_factory=LOSIntegratorConfig, metadata={"title": "LOSIntegrator"}
    )
    sph_render: SPHRenderConfig = field(default_factory=SPHRenderConfig, metadata={"title": "SPHRender"})
    ellipsoid_s: EllipsoidConfig = field(default_factory=EllipsoidConfig, metadata={"title": "Ellipsoid_S"})
    plugin_modules: PluginManagerConfig = field(
        default_factory=PluginManagerConfig, metadata={"title": "Plugin Modules"}
    )

    def __post_init__(self):
        """Validate all configuration sections."""
        self.validate()

    def validate(self):
        """Validate all configuration sections."""
        for section in fields(self):
            getattr(self, section.name).validate()

    def __repr__(self) -> str:
        sections = []
        for section in fields(self):
            value = getattr(self, section.name)
            text = pformat(value) if isinstance(value, PluginManagerConfig) else str(value)
            sections.append(f"[{section.metadata['title']}]\n{text}")
        return "\n\n".join(sections)

    def to_dict(self) -> dict[str, Any]:
        """Serialize declared sections, preserving the v1 flat plugin list and integer enums."""
        data = asdict(self)
        data["plugin_modules"] = self.plugin_modules.to_dict()["modules"]
        for name, value in data["ellipsoid_s"].items():
            if isinstance(value, IterationMethod):
                data["ellipsoid_s"][name] = value.value
        return data

    def update(self, config_dict: dict[str, Any]) -> None:
        """
        Update configuration with values from dictionary.

        Parameters
        ----------
        config_dict : Dict[str, Any]
            Dictionary with configuration values to update.
            The keys should match section names, and values should be
            dictionaries with parameter names and values.
        """
        sections = {section.name for section in fields(self)}
        for section_name, section_value in config_dict.items():
            if section_name not in sections:
                warnings.warn(f"Unknown configuration section: {section_name}", stacklevel=2)
                continue

            if section_name == "plugin_modules":
                # Accept either {"modules": [...]} or a sequence of modules
                if isinstance(section_value, dict):
                    modules = section_value.get("modules")
                    if modules is not None:
                        self.plugin_modules.modules = set(modules)
                elif isinstance(section_value, (list, set, tuple)):
                    self.plugin_modules.modules = set(section_value)
                else:
                    warnings.warn(
                        "plugin_modules must be a dict with 'modules' or a sequence of module paths.", stacklevel=2
                    )
                continue

            # For normal config sections (which are objects)
            section = getattr(self, section_name)
            if not isinstance(section_value, dict):
                warnings.warn(f"Section {section_name} value must be a dictionary", stacklevel=2)
                continue

            parameters = {item.name for item in fields(section)}
            for param_name, param_value in section_value.items():
                if param_name not in parameters:
                    warnings.warn(f"Unknown parameter {param_name} in section {section_name}", stacklevel=2)
                    continue

                setattr(section, param_name, param_value)

        # Validate after updating
        self.validate()

    def save(self, filepath: str) -> None:
        """
        Save configuration to file.

        Parameters
        ----------
        filepath : str
            Path to save configuration to. Extension determines format (.json or .yaml).
        """
        config_dict = self.to_dict()

        if filepath.lower().endswith(".json"):
            with open(filepath, "w") as f:
                json.dump(config_dict, f, indent=2)
        elif filepath.lower().endswith((".yaml", ".yml")):
            import yaml

            with open(filepath, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            raise ValueError("Unsupported file format. Use .json or .yaml/.yml")

    def load(self, filepath: str) -> None:
        """
        Load configuration from file.

        Parameters
        ----------
        filepath : str
            Path to load configuration from. Extension determines format (.json or .yaml).
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Configuration file not found: {filepath}")

        if filepath.lower().endswith(".json"):
            with open(filepath) as f:
                config_dict = json.load(f)
        elif filepath.lower().endswith((".yaml", ".yml")):
            import yaml

            with open(filepath) as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError("Unsupported file format. Use .json or .yaml/.yml")

        self.update(config_dict)

    def reset(self) -> "Config":
        """Reset all configuration to default values."""
        # Create a new instance with defaults and copy its attributes
        default_config = Config()
        for section in fields(self):
            setattr(self, section.name, getattr(default_config, section.name))
        self.validate()
        return self

    def reset_logger(self, logger_name: str = "gal3d") -> None:
        """
        Reconfigure the logger using current config.logger settings.

        Parameters
        ----------
        logger_name : str
            The name of the logger to configure (default: "gal3d").
        """
        from gal3d.log import _setup_logging

        _setup_logging(self.logger, logger_name=logger_name)


# Instantiate configuration
config: Config = Config()
