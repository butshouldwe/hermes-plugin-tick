"""Legacy manual data stays opaque when Tick upgrades to observation-only storage."""

import json
import logging

import pytest
from test_tick import HOUR, ROOT, T0, Clock, DirState, FakeCtx, tick, tool, turn

MISSING = object()
ITEM = {"id": 1, "kind": "open", "text": "old manual text", "t": T0}


def _context(monkeypatch, tmp_path, settings):
    clock = Clock(T0)
    monkeypatch.setattr(tick, "_now", clock)
    ctx = FakeCtx({"timezone": "UTC", **settings})
    monkeypatch.setattr(ctx, "state", DirState(tmp_path))
    return ctx, clock


@pytest.mark.parametrize(
    "items",
    [
        pytest.param(MISSING, id="missing"),
        pytest.param([], id="empty"),
        pytest.param([ITEM], id="valid"),
        pytest.param(None, id="null"),
        pytest.param("unread item text", id="string"),
        pytest.param(7, id="number"),
        pytest.param([None], id="null-member"),
        pytest.param([ITEM, None], id="over-limit-null-member"),
        pytest.param([{**ITEM, "done": "no"}], id="invalid-done"),
        pytest.param([{"id": 1}], id="missing-item-fields"),
        pytest.param([{"id": 1, "done": "no"}], id="invalid-done-and-missing-fields"),
    ],
)
def test_legacy_items_do_not_affect_observation_or_reconcile(monkeypatch, tmp_path, items):
    ctx, clock = _context(monkeypatch, tmp_path, {"ledger": True, "max_items": 1})
    tick.register(ctx)
    files = tick.SessionFiles(tmp_path)
    old = {"last": T0, "touched": T0, "obs": []}
    if items is not MISSING:
        old["items"] = items
    files.set("s:s1", old)

    def assert_items_unchanged():
        record = json.loads(files.path("s:s1").read_text())["record"]
        if items is MISSING:
            assert "items" not in record
        else:
            assert record["items"] == items
        return record

    tool(ctx, "terminal", {})
    assert assert_items_unchanged()["obs"] == [{"tool": "terminal", "status": "ok", "t": T0}]
    clock.t += 2 * HOUR
    stale = turn(ctx)
    assert "reconcile: stale gap" in stale and "ago: terminal" in stale
    assert "old manual text" not in stale and "stored open items" not in stale
    assert assert_items_unchanged()["last"] == clock.t

    ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="s1")
    assert assert_items_unchanged()["compacted"] is True
    compacted = turn(ctx)
    assert "reconcile: context was compacted" in compacted and "ago: terminal" in compacted
    assert "old manual text" not in compacted and "stored open items" not in compacted
    assert assert_items_unchanged()["compacted"] is False

    clock.t += 31 * 24 * HOUR
    turn(ctx, sid="other")
    assert not files.path("s:s1").exists()


@pytest.mark.parametrize("legacy", [MISSING, True, False, None, "true", 1, [], {}],
                         ids=["unset", "true", "false", "null", "string", "number", "array", "object"])
def test_legacy_config_does_not_register_a_tool(legacy, monkeypatch, tmp_path, caplog):
    settings = {} if legacy is MISSING else {"ledger": legacy, "max_items": legacy}
    ctx, _ = _context(monkeypatch, tmp_path, settings)
    tick.register(ctx)
    assert not ctx.tools
    assert set(ctx.commands) == {"tz"}
    assert set(ctx.hooks) == {"pre_llm_call", "post_tool_call", "pre_auxiliary_call"}
    manifest = (ROOT / "plugin.yaml").read_text()
    assert "  ledger:" not in manifest and "  max_items:" not in manifest
    messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    if legacy is True:
        assert len(messages) == 1 and "0.5.0" in messages[0] and "removed" in messages[0]
    else:
        assert messages == []


def test_register_migrates_legacy_sessions_without_reading_or_writing_the_counter(monkeypatch, tmp_path):
    ctx, _ = _context(monkeypatch, tmp_path, {"ledger": True})
    old = {"last": T0, "touched": T0, "obs": [], "items": 7}
    ctx.state.set("s:old", old)
    ctx.state.set("s:other", {"last": T0, "touched": T0, "obs": []})
    counter = tmp_path / "ids.json"
    raw = b'{\n  "next": 12\n}\n'
    counter.write_bytes(raw)
    before = counter.stat()
    real_open = type(counter).open
    real_stat = tick.os.stat

    def refuse_counter_read(path, *args, **kwargs):
        if path == counter:
            pytest.fail("registration opened the obsolete counter")
        return real_open(path, *args, **kwargs)

    def refuse_counter_stat(path, *args, **kwargs):
        if path == counter:
            pytest.fail("registration checked for the obsolete counter")
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as audit:
        audit.setattr(type(counter), "open", refuse_counter_read)
        audit.setattr(tick.os, "stat", refuse_counter_stat)
        tick.register(ctx)
    after = counter.stat()
    assert (after.st_ino, after.st_mtime_ns, counter.read_bytes()) == (before.st_ino, before.st_mtime_ns, raw)
    files = tick.SessionFiles(tmp_path)
    assert files.get("s:old") == old
    assert "items" not in files.get("s:other")
    assert ctx.state.get("s:old") is None and ctx.state.get("s:other") is None
