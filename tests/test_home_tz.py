"""Home-zone precedence at the public Hermes config boundary."""

import ast
import sys
from datetime import UTC, datetime
from types import ModuleType
from zoneinfo import ZoneInfo

import pytest
from test_tick import ROOT, tick


@pytest.mark.parametrize(
    ("env_zone", "multiplex", "config", "expected"),
    [
        (" America/New_York ", False, {"timezone": "Asia/Tokyo"}, "America/New_York"),
        ("America/New_York", True, {"timezone": "Asia/Tokyo"}, "Asia/Tokyo"),
        (None, False, {"timezone": " Europe/Paris "}, "Europe/Paris"),
        (None, False, {"timezone": "Invalid/Zone"}, None),
        (None, False, {}, None),
        (None, False, OSError, None),
        (None, False, {"timezone": ""}, None),
    ],
    ids=["env", "multiplex", "config", "invalid", "missing", "unreadable", "host"],
)
def test_home_zone_resolution(monkeypatch, env_zone, multiplex, config, expected):
    # Fake only the public Hermes imports so the offline suite needs no Hermes install.
    monkeypatch.setitem(sys.modules, "hermes_time", None)
    scope = ModuleType("agent.secret_scope")
    scope.is_multiplex_active = lambda: multiplex
    monkeypatch.setitem(sys.modules, scope.__name__, scope)
    config_module = ModuleType("hermes_cli.config")
    reads = []

    def load():
        reads.append(True)
        if config is OSError:
            raise OSError("config unreadable")
        return config

    config_module.load_config_readonly = load
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)
    if env_zone is None:
        monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
    else:
        monkeypatch.setenv("HERMES_TIMEZONE", env_zone)

    zone = tick._resolve_tz("")
    if expected:
        assert zone == ZoneInfo(expected)
    else:
        now = datetime.now(UTC)
        host = now.astimezone()
        assert now.astimezone(zone).utcoffset() == host.utcoffset()
        assert now.astimezone(zone).tzname() == host.tzname()
    assert len(reads) == (0 if env_zone and not multiplex else 1)


def test_tick_does_not_import_private_time_module():
    tree = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))
    imports = {
        name
        for node in ast.walk(tree)
        for name in (
            [alias.name for alias in node.names] if isinstance(node, ast.Import)
            else [node.module] if isinstance(node, ast.ImportFrom) else []
        )
    }
    assert "hermes_time" not in imports
