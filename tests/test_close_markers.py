"""Regression coverage for damaged close markers and resumed legacy compaction."""

import ast
import json

import pytest
from test_migration import migration
from test_tick import (
    HOUR,
    ROOT,
    T0,
    Clock,
    DirState,
    FakeCtx,
    _dir_ctx,
    _ledger,
    _rec,
    call_tool,
    tick,
    tool,
    turn,
)

BAD_MARKERS = ["false", [], {}, float("nan"), float("inf"), 10**400]
BAD_IDS = ["str", "list", "dict", "nan", "inf", "huge"]


def _seed(monkeypatch, tmp_path, items, *, ledger=True, **settings):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, {"ids:next": 3},
                          settings={"ledger": ledger, **settings})
    files = _ledger(ctx).files
    files.set("s:a", _rec(clock.t, items=items))
    return ctx, clock, files


def _check(item_id, **fields):
    return {"id": item_id, "kind": "check", "text": f"keep {item_id}",
            "t": T0, "due": T0 + 60, **fields}


@pytest.mark.parametrize("bad", BAD_MARKERS, ids=BAD_IDS)
def test_over_cap_capture_and_reconcile_keep_unknown_close_markers(monkeypatch, tmp_path, bad):
    items = [_check(1, done=bad), _check(2)]
    ctx, clock, files = _seed(monkeypatch, tmp_path, items, max_items=1)

    tool(ctx, "mcp_x", {}, sid="a")
    clock.t += 9 * HOUR
    prompt = turn(ctx, sid="a")

    assert "reconcile" in prompt and "mcp_x" in prompt
    saved = files.get("s:a")
    assert [obs["tool"] for obs in saved["obs"]] == ["mcp_x"]
    assert json.dumps(saved["items"]) == json.dumps(items)


@pytest.mark.parametrize("bad", BAD_MARKERS, ids=BAD_IDS)
def test_manual_readers_and_done_treat_unknown_close_marker_as_open(monkeypatch, tmp_path, bad):
    ctx, clock, _ = _seed(monkeypatch, tmp_path, [_check(1, done=bad)])
    clock.t += 9 * HOUR
    assert "keep 1" in turn(ctx, sid="a")
    assert [item["id"] for item in call_tool(ctx, sid="a", action="list")["items"]] == [1]
    assert call_tool(ctx, sid="a", action="done", id=1)["ok"]
    assert call_tool(ctx, sid="a", action="list")["items"] == []


@pytest.mark.parametrize("bad", BAD_MARKERS, ids=BAD_IDS)
def test_add_at_cap_does_not_evict_unknown_close_marker(monkeypatch, tmp_path, bad):
    ctx, _, files = _seed(monkeypatch, tmp_path, [_check(1, done=bad)], max_items=1)
    result = call_tool(ctx, sid="a", action="add", kind="open", text="new")
    assert result["ok"] is False
    assert [item["id"] for item in files.get("s:a")["items"]] == [1]


@pytest.mark.parametrize("good", [True, 1.0, T0])
def test_valid_close_still_allows_eviction_at_cap(monkeypatch, tmp_path, good):
    ctx, _, files = _seed(monkeypatch, tmp_path, [_check(1, done=good)], max_items=1)
    assert call_tool(ctx, sid="a", action="add", kind="open", text="new")["ok"]
    assert [item["text"] for item in files.get("s:a")["items"]] == ["new"]


@pytest.mark.parametrize(
    ("disk", "legacy", "same"),
    [
        ({"inherited": True}, {"inherited": True}, True),
        ({}, {"inherited": True}, True),
        ({"inherited": True}, {}, True),
        ({"items": [1]}, {"inherited": True}, False),
    ],
    ids=["both", "legacy-only", "file-only", "different-items"],
)
def test_verified_copy_ignores_ancestry_only(tmp_path, disk, legacy, same):
    base = {"last": 1.0, "obs": [], "items": []}
    path = tmp_path / "copy.json"
    path.write_text(json.dumps({"key": "s:a", "record": {**base, **disk}}))
    assert migration._verified_copy(path, "s:a", {**base, **legacy}) is same


@pytest.mark.parametrize("opaque", ["x", 7, None], ids=["string", "integer", "null"])
@pytest.mark.parametrize("ledger", [False, True], ids=["ledger-off", "ledger-on"])
@pytest.mark.parametrize("cap", [1, 3], ids=["over-cap", "under-cap"])
def test_hooks_preserve_non_object_items(monkeypatch, tmp_path, opaque, ledger, cap):
    items = [opaque, _check(1)]
    ctx, clock, files = _seed(monkeypatch, tmp_path, items, ledger=ledger, max_items=cap)

    tool(ctx, "mcp_x", {}, sid="a")
    assert files.get("s:a")["items"] == items
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="a")
    assert files.get("s:a")["items"] == items
    clock.t += 9 * HOUR
    prompt = turn(ctx, sid="a")
    assert "[tick] now " in prompt
    assert files.get("s:a")["items"] == items
    if not ledger:
        assert "reconcile" in prompt and "mcp_x" in prompt
        assert "stored open items: unknown" in prompt


def test_done_marker_get_is_centralized():
    path = ROOT / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    closed = next((node for node in tree.body
                   if isinstance(node, ast.FunctionDef) and node.name == "_closed"), None)
    reads = {
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "done"
    }
    permitted = reads.intersection(ast.walk(closed)) if closed is not None else set()
    outside = sorted(node.lineno for node in reads - permitted)
    assert not outside, f"done marker read outside _closed at lines {outside}"
    assert len(permitted) == 1


def test_resumed_legacy_compaction_removes_only_verified_older_copy(monkeypatch, tmp_path):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "UTC", "ledger": False})
    state = DirState(tmp_path)
    monkeypatch.setattr(ctx, "state", state)
    files = tick.SessionFiles(tmp_path)
    old = _rec(T0, inherited=True, inherit_from="s:parent")
    legacy = {"s:a": old, "s:b": old, "client:override": {"tz": "UTC", "set": T0}}
    state.path.write_text(json.dumps(legacy))
    tick._write_json(files.dir / migration.MIGRATED, {"copied": 2, "at": T0})
    exact, changed = files.path("s:a"), files.path("s:b")
    # The older writer included ancestry; the new SessionFiles.set omits it.
    exact.write_text(json.dumps({"key": "s:a", "record": old}))
    changed.write_text(json.dumps({"key": "s:b", "record": {**old, "last": T0 + 1}}))
    before = (exact.read_bytes(), changed.read_bytes())

    tick.register(ctx)

    assert state._all() == {key: value for key, value in legacy.items() if key != "s:a"}
    assert (exact.read_bytes(), changed.read_bytes()) == before
    assert (files.dir / migration.LEGACY_COMPACTED).exists()
