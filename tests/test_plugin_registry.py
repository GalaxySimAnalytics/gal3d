"""Contracts for lazy plugin discovery, workflow selection and generated typing stubs."""

import ast
import inspect
from pathlib import Path

import pytest

from gal3d import config
from gal3d.configuration import DEFAULT_PLUGIN_MODULES
from gal3d.model_workflow import ErrorWorkflow, FitWorkflow
from gal3d.model_workflow.error_workflow import ErrorWorkflowBase
from gal3d.model_workflow.fit_workflow import FitWorkflowBase
from gal3d.plugin import PluginBase, PluginManager, PluginManagerRegistry


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(PluginManagerRegistry, "_managers", {})
    monkeypatch.setattr(config.plugin_modules, "modules", set())

    class Example(PluginManager[PluginBase]):
        _plugins = {}
        _plugin_module = "missing_example_plugins"
        _base_class = PluginBase

    return Example


def test_manager_registration_and_lazy_import_errors(manager):
    managers = PluginManagerRegistry.all_managers()
    assert managers.pop("Example") is manager
    assert PluginManagerRegistry.get_manager("Example") is manager
    with pytest.raises(LookupError, match="unknown"):
        PluginManagerRegistry.get_manager("unknown")
    with pytest.raises(ImportError, match="missing_example_plugins") as exc:
        manager.available_plugins()
    assert isinstance(exc.value.__cause__, ModuleNotFoundError)
    with pytest.raises(ImportError, match="missing_example_plugins"):
        manager.get_plugin("unknown")


def test_plugin_registration_and_lookup(manager):
    class Z(PluginBase):
        pass

    class A(PluginBase):
        pass

    with pytest.raises(TypeError, match="must be a subclass"):
        manager.register(object)
    manager.register(Z)
    manager.register(A)
    assert manager.available_plugins() == ["A", "Z"]
    snapshot = manager.all_plugins()
    assert list(snapshot.values()) == [Z, A]
    snapshot.clear()
    assert manager.get_plugin("Z") is Z
    with pytest.raises(LookupError, match="unknown"):
        manager.get_plugin("unknown")


def test_fit_workflow_dispatch_uses_registration_order(monkeypatch):
    monkeypatch.setattr(FitWorkflow, "_plugins", {})

    class Z(FitWorkflowBase):
        @staticmethod
        def condition(obj):
            return obj is not None

    class A(Z):
        pass

    assert type(FitWorkflow.get_workflow(object())) is Z
    assert type(FitWorkflow.get_workflow("A")) is A
    with pytest.raises(LookupError, match="unknown"):
        FitWorkflow.get_workflow("unknown")
    with pytest.raises(TypeError, match="No valid workflow"):
        FitWorkflow.get_workflow(None)


def test_error_workflow_dispatch_prefers_name_then_registration_order(monkeypatch):
    monkeypatch.setattr(ErrorWorkflow, "_plugins", {})

    class Z(ErrorWorkflowBase):
        @classmethod
        def condition(cls, result):
            return True

    class A(Z):
        pass

    assert type(ErrorWorkflow.get_error_estimator(object(), name="A")) is A
    assert type(ErrorWorkflow.get_error_estimator(object(), name="unknown")) is Z
    with pytest.raises(LookupError, match="No suitable error estimator"):
        ErrorWorkflow.get_error_estimator(name="unknown")


def test_default_managers_and_installed_plugins_have_typed_lookups(monkeypatch):
    monkeypatch.setattr(config.plugin_modules, "modules", DEFAULT_PLUGIN_MODULES)
    managers = PluginManagerRegistry.all_managers()
    assert DEFAULT_PLUGIN_MODULES <= {mgr.__module__ for mgr in managers.values()}

    for mgr in managers.values():
        if mgr.__module__ not in DEFAULT_PLUGIN_MODULES:
            continue
        stub = Path(inspect.getfile(mgr)).with_suffix(".pyi")
        module = ast.parse(stub.read_text(encoding="utf-8"))
        cls = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == mgr.__name__)
        lookups = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_plugin"]
        signatures = [(ast.unparse(n.args.args[1].annotation), ast.unparse(n.returns)) for n in lookups]
        assert signatures[-1] == ("str", f"type[{mgr._base_class.__name__}]"), stub
        # The stubs also describe optional optimizers absent from minimal installations.
        for name in mgr.available_plugins():
            plugin = mgr.get_plugin(name)
            assert (f"Literal[{name!r}]", f"type[{plugin.__name__}]") in signatures, stub
