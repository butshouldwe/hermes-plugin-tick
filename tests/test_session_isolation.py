"""Tick records belong to the session that produced them."""
from __future__ import annotations

import json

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
    call_tool,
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
    if ledger:
        assert call_tool(ctx, sid="parent", action="add", kind="open", text="parent item")["ok"]
    if compacted:
        ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="parent")
    files = _ledger(ctx).files
    parent_before = files.path("s:parent").read_bytes()
    clock.t += idle

    text = turn(ctx, sid="child", parent="parent")

    assert "[tick] now " in text and "new session" in text
    assert "reconcile:" not in text and "mcp_parent_observation" not in text
    assert "parent item" not in text
    child = files.get("s:child")
    assert child["obs"] == [] and child["items"] == []
    assert "inherited" not in child and "inherit_from" not in child
    assert files.path("s:parent").read_bytes() == parent_before


@pytest.mark.parametrize("shape", ["scalar-items", "scalar-ancestry", "string-ancestry", "torn-file"])
def test_damaged_parent_does_not_stop_child_reconcile(monkeypatch, tmp_path, shape):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": False})
    files = _ledger(ctx).files
    damage = {"scalar-items": {"items": True}, "scalar-ancestry": {"inherit_from": 7},
              "string-ancestry": {"inherit_from": "ancestor"}, "torn-file": {}}[shape]
    parent = _rec(T0, obs=[{"t": T0, "tool": "mcp_parent"}], **damage)
    raw = "{" if shape == "torn-file" else json.dumps({"key": "s:parent", "record": parent})
    files.dir.mkdir(exist_ok=True)
    files.path("s:parent").write_text(raw)
    parent_before = files.path("s:parent").read_bytes()
    turn(ctx, sid="child", parent="parent")
    tool(ctx, "mcp_child", {}, sid="child")
    clock.t += 3 * HOUR

    text = turn(ctx, sid="child", parent="parent")

    assert "reconcile: stale gap" in text and "mcp_child" in text and "mcp_parent" not in text
    child = files.get("s:child")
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
@pytest.mark.parametrize("operation", ["turn", "capture", "compact", "list"])
def test_malformed_fallback_session_is_not_overwritten(monkeypatch, tmp_path, adapter, operation):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "UTC", "ledger": operation == "list"})
    state = FileState(tmp_path / "state.json") if adapter == "file" else FakeState()
    monkeypatch.setattr(ctx, "state", state)
    state.set("s:s1", [1])
    before = state.path.read_bytes() if isinstance(state, FileState) else state.get("s:s1")
    tick.register(ctx)

    if operation == "turn":
        assert "[tick] now " in turn(ctx)
    elif operation == "capture":
        tool(ctx, "mcp_observed", {})
    elif operation == "compact":
        ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="s1")
    else:
        assert call_tool(ctx, action="list")["ok"] is False

    after = state.path.read_bytes() if isinstance(state, FileState) else state.get("s:s1")
    assert after == before


@pytest.mark.parametrize("done", ["false", [], {"at": T0}, float("nan"), float("inf")],
                         ids=["string", "array", "object", "nan", "infinity"])
def test_invalid_done_never_allows_pruning(monkeypatch, tmp_path, done):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"ids:next": 2}, settings={"max_items": 1})
    files = _ledger(ctx).files
    files.set("s:s1", _rec(T0, items=[_item(1, "check", "keep me", done=done)]))
    before = files.path("s:s1").read_bytes()
    counter = files.root / "ids.json"
    counter_before = counter.read_bytes()

    assert call_tool(ctx, action="add", kind="open", text="another")["ok"] is False
    assert files.path("s:s1").read_bytes() == before
    assert counter.read_bytes() == counter_before


@pytest.mark.parametrize("done", [True, T0], ids=["legacy-boolean", "close-time"])
def test_valid_closed_history_can_still_be_pruned(monkeypatch, tmp_path, done):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"ids:next": 2}, settings={"max_items": 1})
    files = _ledger(ctx).files
    files.set("s:s1", _rec(T0, items=[_item(1, "check", "closed", done=done)]))
    assert call_tool(ctx, action="add", kind="open", text="another")["id"] == 2
    assert [item["id"] for item in files.get("s:s1")["items"]] == [2]


@pytest.mark.parametrize("bad", [[1], _rec(T0, items=True)], ids=["session", "items"])
def test_unknown_legacy_id_high_water_refuses_allocation(monkeypatch, tmp_path, caplog, bad):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"s:legacy": bad})
    files = _ledger(ctx).files
    ids = files.root / "ids.json"
    assert not ids.exists() and not (files.root / "ids.seeded").exists()
    assert "item adds refuse" in caplog.text
    assert call_tool(ctx, sid="other", action="add", kind="open", text="new")["ok"] is False
    assert not ids.exists()

    repaired = _rec(T0, items=[_item(1, "open", "old")])
    if isinstance(bad, dict):
        assert _ledger(ctx).migration.done(files)
        tick.register(ctx)
        assert not ids.exists()
        ids.write_text(json.dumps({"next": 2}))  # operator supplies the missing high-water mark
    else:
        ctx.state.set("s:legacy", repaired)
        tick.register(ctx)
        assert files.get("s:legacy") == repaired
    assert call_tool(ctx, sid="other", action="add", kind="open", text="new")["id"] == 2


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
