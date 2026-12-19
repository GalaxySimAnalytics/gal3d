"""Generate or verify plugin lookup overloads in the checked-in manager stubs."""

import argparse
import ast
import inspect
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from _log_utils import logger
from mypy import stubgen

from gal3d.configuration import DEFAULT_PLUGIN_MODULES
from gal3d.plugin import PluginManager, PluginManagerRegistry

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _plugins(manager: type[PluginManager]) -> dict[str, type]:
    """Require even the adapters whose optional imports are guarded at runtime."""
    plugins = manager.all_plugins()
    package = import_module(manager._plugin_module)
    declarations = ast.parse(inspect.getsource(package))
    optional = {
        item.asname or item.name
        for block in declarations.body
        if isinstance(block, ast.Try)
        for stmt in block.body
        if isinstance(stmt, ast.ImportFrom) and stmt.level
        for item in stmt.names
    }
    missing = optional.difference(plugins)
    if missing:
        raise SystemExit(
            f"Missing optional plugins {', '.join(sorted(missing))}. "
            "Install the optimizer extra before generating stubs."
        )
    return plugins


def _restore_aliases(source: Path, stub: ast.Module, lines: list[str]) -> list[str]:
    """Restore the RHS that stubgen drops for aliases made entirely of forward references."""
    bare = {
        node.target.id: node
        for node in stub.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and ast.unparse(node.annotation) == "TypeAlias"
        and node.value is None
    }
    if not bare:
        return []

    original = ast.parse(source.read_text(encoding="utf-8"))
    for node in original.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in bare:
            target = bare.pop(node.target.id)
            lines[target.lineno - 1 : target.end_lineno] = [ast.unparse(node) + "\n"]
    if bare:
        raise ValueError(f"Unable to restore type aliases in {source}: {sorted(bare)}")

    # The alias may use names absent from the rest of the stub. Ruff removes unused imports.
    return [ast.unparse(node) for node in original.body if isinstance(node, ast.ImportFrom) and node.module == "typing"]


def _add_lookups(manager: type[PluginManager], source: Path, output: Path) -> None:
    """Add precise overloads to the class in fresh stubgen output, preserving its docstrings."""
    text = output.read_text(encoding="utf-8")
    stub = ast.parse(text)
    lines = text.splitlines(keepends=True)
    cls = next(node for node in stub.body if isinstance(node, ast.ClassDef) and node.name == manager.__name__)
    imports = _restore_aliases(source, stub, lines)
    imports.append("from typing import Literal, overload")

    signatures = []
    for name, plugin in sorted(_plugins(manager).items()):
        imports.append(f"from {plugin.__module__} import {plugin.__name__}")
        signatures.append((f"Literal[{name!r}]", plugin.__name__))
    signatures.append(("str", manager._base_class.__name__))

    # A class without a docstring or methods may have the inline body `class Manager(...): ...`.
    if cls.lineno == cls.end_lineno:
        lines[cls.lineno - 1] = lines[cls.lineno - 1].rsplit(":", 1)[0] + ":\n"
    lines[cls.end_lineno : cls.end_lineno] = ["\n"] + [
        f"    @overload\n    @classmethod\n    def get_plugin(cls, name: {argument}) -> type[{result}]: ...\n"
        for argument, result in signatures
    ]
    output.write_text("\n".join(imports) + "\n" + "".join(lines), encoding="utf-8")


def _generate(directory: Path) -> dict[Path, Path]:
    managers = PluginManagerRegistry.all_managers()
    missing = DEFAULT_PLUGIN_MODULES - {manager.__module__ for manager in managers.values()}
    if missing:
        raise SystemExit(f"Failed to discover plugin managers in {sorted(missing)}")

    modules = {name: Path(*name.split(".")).with_suffix(".pyi") for name in sorted(DEFAULT_PLUGIN_MODULES)}
    # Importing the modules keeps the declared __all__ order. The in-process
    # entry point works with both pure-Python and compiled mypy wheels.
    args = ["--include-docstrings", "-o", str(directory)]
    for module in modules:
        args.extend(["-m", module])
    stubgen.main(args)
    for name, manager in sorted(managers.items()):
        if manager.__module__ in modules:
            path = modules[manager.__module__]
            logger.step(name)
            _add_lookups(manager, SRC / path.with_suffix(".py"), directory / path)

    outputs = {SRC / path: directory / path for path in modules.values()}
    files = [str(path) for path in outputs.values()]
    # PYI020 unquotes forward references in stubs without touching Literal strings.
    for command in (["check", "--fix", "--extend-select", "PYI020"], ["format"]):
        subprocess.run([sys.executable, "-m", "ruff", *command, "--quiet", *files], cwd=ROOT, check=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail on stale stubs without modifying the source tree.")
    args = parser.parse_args()
    out = ROOT / "out"
    out.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        outputs = _generate(Path(tmp))
        changed = []
        for target, generated in sorted(outputs.items()):
            content = generated.read_text(encoding="utf-8")
            if not target.exists() or target.read_text(encoding="utf-8") != content:
                changed.append(target.relative_to(ROOT))
                if not args.check:
                    target.write_text(content, encoding="utf-8")
        if args.check and changed:
            for path in changed:
                logger.error(f"Stale stub: {path}")
            raise SystemExit("Run make stubs to update the plugin stubs.")
        logger.summary(f"Checked {len(outputs)} manager stubs, updated {len(changed)}")


if __name__ == "__main__":
    main()
