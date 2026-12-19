"""Executable import map. Run this file directly to emit Graphviz DOT."""

import ast
import re
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PACKAGE = SRC / "gal3d"


def module_name(path):
    path = path.relative_to(SRC).with_suffix("")
    return ".".join((path.parent if path.name == "__init__" else path).parts)


MODULES = {module_name(p): p for p in PACKAGE.rglob("*") if p.suffix in {".py", ".pyx"}}


def imports(node, package, deferred=False):
    """Resolve explicit imports, excluding annotations guarded by TYPE_CHECKING."""
    if isinstance(node, ast.If) and ast.unparse(node.test) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
        for child in node.orelse:
            yield from imports(child, package, deferred)
        return
    if isinstance(node, ast.Import):
        for item in node.names:
            yield item.name, deferred
    elif isinstance(node, ast.ImportFrom):
        base = resolve_name("." * node.level + (node.module or ""), package)
        for item in node.names:
            target = f"{base}.{item.name}"
            if base in {"gal3d.optimization", "gal3d.visualization"} and target not in MODULES:
                # Their lazy __getattr__ hooks load modules outside the static import graph.
                raise AssertionError(f"Import {target} from its defining module inside Gal3D")
            yield target if target in MODULES else base, deferred
    else:
        deferred = deferred or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for child in ast.iter_child_nodes(node):
            yield from imports(child, package, deferred)


def dependencies():
    for source, path in MODULES.items():
        package = source if path.name == "__init__.py" else source.rpartition(".")[0]
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".pyx":
            # Cython wrappers use top-level Python imports and a shared .pxi.
            text = re.sub(
                r'^include "([^"]+)"',
                lambda m, parent=path.parent: (parent / m[1]).read_text(encoding="utf-8"),
                text,
                flags=re.MULTILINE,
            )
            for base in re.findall(r"^(?:from|import) ([.\w]+)", text, re.MULTILINE):
                yield source, resolve_name(base, package), False
        else:
            for target, deferred in imports(ast.parse(text, filename=str(path)), package):
                yield source, target, deferred


EDGES = set(dependencies())

# These public convenience methods call higher layers only on explicit use.
# A top-level import on the same edge is never exempt.
LAZY_CALLS = {
    ("gal3d.configuration", "gal3d.log"),
    ("gal3d.configuration", "gal3d.util.thread_optimizer"),
    ("gal3d.optimization", "gal3d.optimization.model_io"),
    ("gal3d.optimization", "gal3d.optimization.result"),
    ("gal3d.visualization", "gal3d.visualization.data_model_residual"),
    ("gal3d.shape", "gal3d.optimization.result"),
    ("gal3d.optimization.result", "gal3d.optimization.model_io"),
    ("gal3d.optimization.result", "gal3d.model_workflow.error_workflow"),
}


def test_runtime_dependencies_are_acyclic():
    assert LAZY_CALLS <= {(source, target) for source, target, deferred in EDGES if deferred}
    assert LAZY_CALLS.isdisjoint((source, target) for source, target, deferred in EDGES if not deferred)
    graph = TopologicalSorter()
    for source, target, deferred in EDGES:
        if target not in MODULES or (deferred and (source, target) in LAZY_CALLS):
            continue
        graph.add(source, target)
        # An import across packages also initializes each new parent package.
        parent = target
        while "." in parent:
            parent = parent.rpartition(".")[0]
            if source != parent and not source.startswith(parent + "."):
                graph.add(source, parent)
    graph.prepare()  # CycleError includes the offending path.


def test_library_boundaries():
    for source, target, deferred in EDGES:
        if target.startswith(("matplotlib", "mpl_toolkits")):
            assert source in {
                "gal3d.visualization.show",
                "gal3d.visualization.data_model_residual",
                "gal3d.optimization.resultplot",
            }, (source, target)
        if target.split(".")[0] == "h5py":
            assert source.startswith("gal3d.optimization.model_io_plugins."), (source, target)
        if target.split(".")[0] in {"lmfit", "nlopt", "optimagic"}:
            assert source.startswith("gal3d.optimization.optimizer_plugins."), (source, target)
        if target == "gal3d.analyzer":
            raise AssertionError(f"{source} imports the composition root at runtime")
        if target.startswith("gal3d.visualization") and not source.startswith("gal3d.visualization"):
            assert deferred and source in {"gal3d.point", "gal3d.density"}, (source, target)


def test_private_state_ownership():
    owners = {
        "_plugins": PACKAGE / "plugin.py",
        "_managers": PACKAGE / "plugin.py",
        "_equal_constraints": PACKAGE / "optimization" / "parameter.py",
        **dict.fromkeys(
            ("_coordinate_name", "_geometry_name", "_error_func_name", "_error_method_name", "_error_method"),
            PACKAGE / "shape" / "__init__.py",
        ),
    }
    paths = [*PACKAGE.rglob("*.py"), *(ROOT / ".tools").glob("*.py")]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Attribute):
                name = node.attr
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in {"getattr", "setattr", "hasattr"}
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
            ):
                name = node.args[1].value
            else:
                continue
            if name in owners and path != owners[name]:
                raise AssertionError(f"{path}:{node.lineno} accesses {name} owned by {owners[name]}")


if __name__ == "__main__":
    print("digraph gal3d {")
    for name in sorted(MODULES):
        print(f'  "{name}"')
    for source, target, deferred in sorted(EDGES):
        if target in MODULES:
            style = "dashed" if deferred else "solid"
            print(f'  "{source}" -> "{target}" [style={style}]')
    print("}")
