"""Use the turn's locked timestamp without doing zone I/O under the lock."""

import contextlib
import pathlib
import sys
import time
from datetime import datetime
from types import ModuleType
from zoneinfo import ZoneInfo

import pytest
from test_tick import HOUR, T0, Clock, DirState, FakeCtx, tick, turn


def _delay_lock(monkeypatch, clock, after):
    original = tick.Ledger._locked

    @contextlib.contextmanager
    def delay(ledger, key):
        clock.t = after
        with original(ledger, key):
            yield

    monkeypatch.setattr(tick.Ledger, "_locked", delay)


def _hermes_home_zone(monkeypatch, load):
    scope = ModuleType("agent.secret_scope")
    scope.is_multiplex_active = lambda: False
    config = ModuleType("hermes_cli.config")
    config.load_config_readonly = load
    monkeypatch.setitem(sys.modules, scope.__name__, scope)
    monkeypatch.setitem(sys.modules, config.__name__, config)
    monkeypatch.delenv("HERMES_TIMEZONE", raising=False)


@pytest.mark.parametrize(
    ("before", "local", "utc"),
    [
        ("2026-03-08T06:59:59+00:00", "03:00 EDT (UTC-04:00)", "2026-03-08T07:00Z"),
        ("2026-11-01T05:59:59+00:00", "01:00 EST (UTC-05:00)", "2026-11-01T06:00Z"),
    ],
    ids=["march", "november"],
)
def test_host_clock_crosses_daylight_saving_during_lock_wait(env, monkeypatch, before, local, utc):
    start = datetime.fromisoformat(before).timestamp()
    ctx, clock = env({"timezone": "", "client_timezone": False}, now=start)
    _hermes_home_zone(monkeypatch, dict)
    _delay_lock(monkeypatch, clock, start + 2)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(clock.t, tz)

    monkeypatch.setattr(tick, "datetime", FrozenDatetime)
    try:
        with monkeypatch.context() as host:
            host.setenv("TZ", "America/New_York")
            time.tzset()
            text = turn(ctx)
    finally:
        time.tzset()

    assert local in text
    assert utc in text
    assert ctx.state.get("s:s1")["last"] == start + 2


@pytest.mark.parametrize(
    ("kind", "record", "expected", "expired_source"),
    [
        ("override", {"until": T0}, "16:00 PDT", "set by you"),
        ("device", {"seen": T0 - 72 * HOUR}, "23:00 UTC", "your device"),
    ],
    ids=["override", "device"],
)
def test_turn_zone_expires_during_lock_wait(env, monkeypatch, kind, record, expected, expired_source):
    ctx, clock = env({"timezone": "UTC"}, now=T0 - 1)
    if kind == "override":
        ctx.state.set("client:device", {"tz": "America/Los_Angeles", "seen": T0 - 1})
    ctx.state.set(f"client:{kind}", {"tz": "Asia/Tokyo", **record})
    _delay_lock(monkeypatch, clock, T0 + 1)
    text = turn(ctx)
    assert expected in text.split(" | ")[0]
    assert expired_source not in text
    assert ctx.state.get("s:s1")["last"] == T0 + 1


def test_failed_turn_save_does_not_repeat_zone_io_under_or_after_lock(monkeypatch, tmp_path):
    ctx = FakeCtx()
    ctx.state = DirState(tmp_path)
    ctx.state.set("client:override", {"tz": "Asia/Tokyo", "until": T0})
    ctx.state.set("client:device", {"tz": "America/Los_Angeles", "seen": T0 - 1})
    clock = Clock(T0 - 1)
    monkeypatch.setattr(tick, "_now", clock)
    tick.register(ctx)
    events = []
    original_lock = tick.Ledger._locked
    original_open = pathlib.Path.open

    def load():
        events.append("config")
        return {"timezone": "UTC"}

    def open_file(path, *args, **kwargs):
        if path == ctx.state.path:
            events.append("client file")
        return original_open(path, *args, **kwargs)

    def lookup(key):
        events.append(key)
        return ZoneInfo(key)

    @contextlib.contextmanager
    def lock(ledger, key):
        with original_lock(ledger, key):
            events.append("lock")
            clock.t = T0 + 1
            yield

    def fail_save(files, key, record):
        events.append("save")
        raise OSError("session save failed")

    _hermes_home_zone(monkeypatch, load)
    monkeypatch.setattr(pathlib.Path, "open", open_file)
    monkeypatch.setattr("zoneinfo.ZoneInfo", lookup)
    monkeypatch.setattr(tick.Ledger, "_locked", lock)
    monkeypatch.setattr(tick.SessionFiles, "set", fail_save)

    text = turn(ctx)
    assert events == ["config", "UTC", "client file", "Asia/Tokyo", "America/Los_Angeles", "lock", "save"]
    assert "16:00 PDT" in text and "your device" in text
    assert "new session" in text
