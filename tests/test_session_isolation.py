"""Tick records belong to the session that produced them."""
from __future__ import annotations

import json
import threading

import pytest
from test_tick import (
    HOUR,
    MIN,
    T0,
    Clock,
    DirState,
    FakeCtx,
    FakeState,
    FileState,
    _dir_ctx,
    _item,
    _ledger,
    _rec,
    tick,
    tool,
    turn,
)


@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("compacted", [False, True])
@pytest.mark.parametrize("idle", [MIN, 5 * HOUR], ids=["recent", "stale"])
def test_child_starts_without_parent_history(monkeypatch, tmp_path, ledger, compacted, idle):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": ledger})
    turn(ctx, sid="parent")
    tool(ctx, "mcp_parent_observation", {}, sid="parent")
    files = _ledger(ctx).files
    record = files.get("s:parent")
    files.set("s:parent", {**record, "items": [_item(1, "open", "parent item")]})
    if compacted:
        ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="parent")
    parent_before = files.path("s:parent").read_bytes()
    clock.t += idle

    text = turn(ctx, sid="child", parent="parent")

    assert "[tick] now " in text and "new session" in text
    assert "reconcile:" not in text and "mcp_parent_observation" not in text
    assert "parent item" not in text
    child = files.get("s:child")
    assert child["obs"] == [] and "items" not in child
    assert "inherited" not in child and "inherit_from" not in child
    assert files.path("s:parent").read_bytes() == parent_before


@pytest.mark.parametrize("shape", ["scalar-items", "scalar-ancestry", "string-ancestry", "torn-file",
                                  "duplicate-ids", "non-integer-ids", "repair-between-turns"])
def test_damaged_parent_does_not_stop_child_reconcile(monkeypatch, tmp_path, shape):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": False})
    files = _ledger(ctx).files
    damage = {"scalar-items": {"items": True}, "scalar-ancestry": {"inherit_from": 7},
              "string-ancestry": {"inherit_from": "ancestor"}, "torn-file": {},
              "duplicate-ids": {"items": [_item(1, "open", "first"), _item(1, "open", "second")]},
              "non-integer-ids": {"items": [_item(True, "open", "boolean"), _item(1.0, "open", "float")]},
              "repair-between-turns": {"items": 7}}[shape]
    parent = _rec(T0, obs=[{"t": T0, "tool": "mcp_parent"}], **damage)
    raw = "{" if shape == "torn-file" else json.dumps({"key": "s:parent", "record": parent})
    files.dir.mkdir(exist_ok=True)
    files.path("s:parent").write_text(raw)
    parent_before = files.path("s:parent").read_bytes()
    turn(ctx, sid="child", parent="parent")
    if shape == "repair-between-turns":
        parent["items"] = [_item(1, "open", "closed parent item", done=True)]
        files.path("s:parent").write_text(json.dumps({"key": "s:parent", "record": parent}))
        parent_before = files.path("s:parent").read_bytes()
    tool(ctx, "mcp_child", {}, sid="child")
    clock.t += 3 * HOUR

    text = turn(ctx, sid="child", parent="parent")

    assert "reconcile: stale gap" in text and "mcp_child" in text and "mcp_parent" not in text
    child = files.get("s:child")
    assert "items" not in child
    assert "inherited" not in child and "inherit_from" not in child
    assert files.path("s:parent").read_bytes() == parent_before


@pytest.mark.parametrize("ledger", [False, True])
@pytest.mark.parametrize("retired", [False, True], ids=["record", "tombstone"])
def test_old_inheritance_fields_are_ignored_on_read_and_not_written(monkeypatch, tmp_path,
                                                                  ledger, retired):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": ledger})
    files = _ledger(ctx).files
    parent_obs = {"t": T0, "tool": "mcp_parent"}
    files.set("s:parent", _rec(T0, obs=[parent_obs], compacted=True))
    key = "s:child"
    if retired:
        doc = {"key": key, "retired": True, "inherited": True, "inherit_from": ["parent"]}
        files.path(key).write_text(json.dumps(doc))
    else:
        record = _rec(T0, last=None, inherited=True, inherit_from=["parent"])
        files.path(key).write_text(json.dumps({"key": key, "record": record}))
    text = turn(ctx, sid="child", parent="parent")
    assert "new session" in text and "reconcile:" not in text and "mcp_parent" not in text
    record = files.get(key)
    assert record["obs"] == []
    assert "inherited" not in record and "inherit_from" not in record


@pytest.mark.parametrize("adapter", ["pathless", "file"])
@pytest.mark.parametrize("operation", ["turn", "capture", "compact"])
def test_malformed_fallback_session_is_not_overwritten(monkeypatch, tmp_path, adapter, operation):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "UTC"})
    state = FileState(tmp_path / "state.json") if adapter == "file" else FakeState()
    monkeypatch.setattr(ctx, "state", state)
    state.set("s:s1", [1])
    before = state.path.read_bytes() if isinstance(state, FileState) else state.get("s:s1")
    tick.register(ctx)

    if operation == "turn":
        assert "[tick] now " in turn(ctx)
    elif operation == "capture":
        tool(ctx, "mcp_observed", {})
    else:
        ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="s1")

    after = state.path.read_bytes() if isinstance(state, FileState) else state.get("s:s1")
    assert after == before


@pytest.mark.parametrize("bad", [[1], _rec(T0, items=True)], ids=["session", "items"])
def test_legacy_session_can_migrate_with_opaque_items_or_after_repair(monkeypatch, tmp_path, bad):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"s:legacy": bad})
    files = _ledger(ctx).files
    if isinstance(bad, dict):
        assert _ledger(ctx).migration.done(files)
        tick.register(ctx)
        assert files.get("s:legacy") == bad
    else:
        repaired = _rec(T0, items=[_item(1, "open", "old")])
        ctx.state.set("s:legacy", repaired)
        tick.register(ctx)
        assert files.get("s:legacy") == repaired


def test_migration_keeps_own_history_but_drops_old_ancestry(monkeypatch, tmp_path):
    old = _rec(T0, obs=[{"t": T0, "tool": "mcp_own"}],
               inherited=True, inherit_from=["parent"])
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"s:old": old}, settings={"ledger": False})
    record = _ledger(ctx).files.get("s:old")
    assert "inherited" not in record and "inherit_from" not in record
    assert record["obs"] == old["obs"]
    assert ctx.state.get("s:old") is None  # The normalized migration copy was verified.


def test_gc_retirement_still_shields_pending_migration_without_ancestry(monkeypatch, tmp_path):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "UTC", "ledger": False})
    monkeypatch.setattr(ctx, "state", DirState(tmp_path))
    files = tick.SessionFiles(tmp_path)
    key = "s:expired"
    ctx.state.set(key, _rec(T0, note="stale source must not revive"))
    doc = {"key": key, "record": _rec(T0 - 40 * 86400, inherited=True)}
    files.dir.mkdir()
    files.path(key).write_text(json.dumps(doc))

    plugin = tick.Tick(ctx)  # Run GC before the blocked/pending migration completes.
    plugin._gc()

    assert files.document(key) == {"key": key, "retired": True}
    assert plugin.ledger.load("expired")["last"] is None
    tick.register(ctx)
    assert files.document(key) == {"key": key, "retired": True}


def test_concurrent_sessions_keep_every_observation(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)

    def work(n):
        for j in range(5):
            tool(ctx, f"mcp_observed_{n}_{j}", {}, sid=f"p{n}")

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    files = _ledger(ctx).files
    assert all(
        [o["tool"] for o in files.get(f"s:p{n}")["obs"]] == [f"mcp_observed_{n}_{j}" for j in range(5)]
        for n in range(8)
    )


def test_a_failed_migration_keeps_the_original_shared_state(monkeypatch, tmp_path):
    legacy = {
        "s:parent": _rec(T0 - HOUR, items=[{"id": 5, "kind": "open", "text": "p", "done": False, "t": T0}]),
        "ids:next": 6,
        "s:dead": None,
    }
    real_set = tick.SessionFiles.set

    def refuse_parent(self, key, record):
        if key == "s:parent":
            raise OSError("disk full")
        return real_set(self, key, record)

    monkeypatch.setattr(tick.SessionFiles, "set", refuse_parent)
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    assert json.loads((tmp_path / "plugin-data" / "state.json").read_bytes()) == legacy
    assert not _ledger(ctx).migration.done(_ledger(ctx).files)
