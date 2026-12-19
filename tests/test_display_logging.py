"""Console summaries must leave the host application's logging setup intact."""

import logging

import pytest

from gal3d import __version__, print_gal3d_info
from gal3d.plugin import PluginManagerRegistry


@pytest.mark.parametrize("discovery_fails", [False, True])
def test_console_summary_restores_display_loggers(discovery_fails, monkeypatch, capsys):
    loggers = [logging.getLogger(name) for name in ("gal3d.info", "gal3d.plugin.display")]
    handlers = []
    for logger in loggers:
        handler = logging.NullHandler()
        handlers.append(handler)
        monkeypatch.setattr(logger, "level", logging.ERROR)
        monkeypatch.setattr(logger, "propagate", True)
        monkeypatch.setattr(logger, "handlers", [handler])

    def discover():
        if discovery_fails:
            raise RuntimeError("Discovery failed")
        return {}

    monkeypatch.setattr(PluginManagerRegistry, "all_managers", discover)
    print_gal3d_info(show_plugins=False)
    if discovery_fails:
        with pytest.raises(RuntimeError, match="Discovery failed"):
            print_gal3d_info()
    else:
        print_gal3d_info()

    output = capsys.readouterr().out
    assert output.count(f"gal3d version: {__version__}") == 2
    assert output.count("No plugin managers registered.") == (0 if discovery_fails else 1)
    for logger, handler in zip(loggers, handlers, strict=True):
        assert logger.handlers == [handler]
        assert logger.level == logging.ERROR
        assert logger.propagate
