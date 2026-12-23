"""Regression coverage for damaged close markers and resumed legacy compaction."""

import json

import pytest
from test_migration import migration
from test_tick import (
    HOUR,
    T0,
    Clock,
    DirState,
    FakeCtx,
    _dir_ctx,
    _ledger,
    _rec,
    tick,
    tool,
    turn,
)

BAD_MARKERS = ["false", [], {}, float("nan"), float("inf"), 10**400]
BAD_IDS = ["str", "list", "dict", "nan", "inf", "huge"]


def _seed(monkeypatch, tmp_path, items, *, ledger=True):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": ledger})
    files = _ledger(ctx).files
    files.set("s:a", _rec(clock.t, items=items))
    return ctx, clock, files


def _check(item_id, **fields):
    return {"id": item_id, "kind": "check", "text": f"keep {item_id}",
            "t": T0, "due": T0 + 60, **fields}


@pytest.mark.parametrize("bad", BAD_MARKERS, ids=BAD_IDS)
def test_capture_and_reconcile_keep_unknown_close_markers(monkeypatch, tmp_path, bad):
    items = [_check(1, done=bad), _check(2)]
    ctx, clock, files = _seed(monkeypatch, tmp_path, items)

    tool(ctx, "mcp_x", {}, sid="a")
    clock.t += 9 * HOUR
    prompt = turn(ctx, sid="a")

    assert "reconcile" in prompt and "mcp_x" in prompt
    saved = files.get("s:a")
    assert [obs["tool"] for obs in saved["obs"]] == ["mcp_x"]
    assert json.dumps(saved["items"]) == json.dumps(items)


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
def test_hooks_preserve_non_object_items(monkeypatch, tmp_path, opaque, ledger):
    items = [opaque, _check(1)]
    ctx, clock, files = _seed(monkeypatch, tmp_path, items, ledger=ledger)

    tool(ctx, "mcp_x", {}, sid="a")
    assert files.get("s:a")["items"] == items
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="a")
    assert files.get("s:a")["items"] == items
    clock.t += 9 * HOUR
    prompt = turn(ctx, sid="a")
    assert "[tick] now " in prompt
    assert files.get("s:a")["items"] == items
    assert "reconcile" in prompt and "mcp_x" in prompt
    assert "stored open items:" not in prompt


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
