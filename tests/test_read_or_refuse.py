"""R1: a failed read must not overwrite a recoverable ledger or drop its retry."""
import copy
import importlib
import json
import math

import pytest
from test_tick import T0, DirState, FakeCtx, FileState, _ledger, _rec, call_tool, tick, turn

_BOM = b"\xef\xbb\xbf"
_ITEM = {"id": 1, "kind": "open", "text": "recover me", "t": T0 - 60}
_WRITES = ["list", "done", "invalid", "add", "turn", "observe", "compress"]
_TOOLS = {"list": {"action": "list"}, "done": {"action": "done", "id": 1},
          "invalid": {"action": "unknown"},
          "add": {"action": "add", "kind": "open", "text": "new"}}


def _exercise(ctx, sid, writer):
    if writer in _TOOLS:
        return call_tool(ctx, sid=sid, **_TOOLS[writer])
    if writer == "turn":
        return turn(ctx, sid=sid)
    if writer == "observe":
        return ctx.hooks["post_tool_call"](session_id=sid, tool_name="read_file")
    return ctx.hooks["pre_auxiliary_call"](session_id=sid, aux_task="compression")


def _store(key, row, fault):
    live = json.dumps({key: row}).encode()
    null = json.dumps({key: None}).encode()
    if fault == "live-null":
        return live[:-1] + b"," + null[1:]
    if fault == "null-live":
        return null[:-1] + b"," + live[1:]
    if fault == "nested-items":
        return live[:-2] + b',"items":[]}}'
    if fault == "malformed":
        return live[:-1]
    return _BOM + live


def _restart(ctx):
    restarted = FakeCtx(ctx.settings)
    restarted.state = ctx.state
    tick.register(restarted)
    return restarted


@pytest.mark.parametrize("writer", _WRITES)
@pytest.mark.parametrize("order", ["open-empty", "empty-open"])
@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
def test_session_duplicate_items_preserve_raw_bytes(env, tmp_path, writer, order, sid):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    tick.register(ctx)
    key = tick._key(sid)
    parts = [json.dumps([_ITEM]).encode(), b"[]"]
    if order == "empty-open":
        parts.reverse()
    raw = (b'{"key":' + json.dumps(key).encode() + b',"record":{"items":' +
           parts[0] + b',"items":' + parts[1] + b'}}\n')
    path = _ledger(ctx).files.path(key)
    path.write_bytes(raw)
    result = _exercise(ctx, sid, writer)
    assert path.read_bytes() == raw, "session writer rewrote ambiguous bytes"
    if writer in _TOOLS:
        assert not result["ok"] and "ledger unavailable" in result["error"]
    if writer in ("observe", "compress"):
        assert result is None
    if writer == "turn":
        assert "[tick] now" in result and _ITEM["text"] not in result
    assert json.loads((tmp_path / "ids.json").read_text()) == {"next": 1}
    path.write_bytes(_BOM + json.dumps({"key": key, "record": _rec(T0, items=[_ITEM])}).encode())
    assert call_tool(_restart(ctx), sid=sid, action="list")["items"] == [_ITEM]


@pytest.mark.parametrize("fault", ["live-null", "null-live", "nested-items", "malformed", "unreadable"])
@pytest.mark.parametrize("sid", ["legacy", "legacy/raw"], ids=["s", "h"])
def test_unavailable_legacy_session_recovers_after_restart(env, tmp_path, fault, sid):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    key = tick._key(sid)
    row = _rec(T0, items=[_ITEM])
    if fault == "unreadable":
        ctx.state.path.unlink()
        ctx.state.path.mkdir()
    else:
        ctx.state.path.write_bytes(_store(key, row, fault))
    files = tick.SessionFiles(tmp_path)
    tick.register(ctx)
    assert "[tick] now" in turn(ctx, sid=sid)
    assert not files.path(key).exists()
    if fault == "unreadable":
        ctx.state.path.rmdir()
    ctx.state.path.write_bytes(_store(key, row, "valid"))
    ctx = _restart(ctx)
    assert call_tool(ctx, sid=sid, action="list")["items"] == [_ITEM]
    assert files.get(key)["items"] == [_ITEM]



@pytest.mark.parametrize("writer", _WRITES)
@pytest.mark.parametrize("fault", ["live-null", "null-live", "nested-items", "malformed", "unreadable"])
@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
def test_rejected_legacy_first_write_does_not_create_winner(env, tmp_path, writer, fault, sid):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    key = tick._key(sid)
    row = _rec(T0, items=[_ITEM])
    raw = _store(key, row, fault)
    if fault == "unreadable":
        ctx.state.path.unlink()
        ctx.state.path.mkdir()
    else:
        ctx.state.path.write_bytes(raw)
    tick.register(ctx)
    files = _ledger(ctx).files
    assert not _ledger(ctx).migration.done(files)
    result = _exercise(ctx, sid, writer)
    assert not files.path(key).exists(), "rejected legacy input created a winning session"
    if writer in _TOOLS:
        assert not result["ok"] and "ledger unavailable" in result["error"]
    if writer in ("observe", "compress"):
        assert result is None
    if writer == "turn":
        assert "[tick] now" in result and _ITEM["text"] not in result
    if fault == "unreadable":
        assert ctx.state.path.is_dir()
        ctx.state.path.rmdir()
    else:
        assert ctx.state.path.read_bytes() == raw
    assert not (files.root / "ids.json").exists()
    ctx.state.path.write_bytes(_store(key, row, "valid"))
    assert call_tool(_restart(ctx), sid=sid, action="list")["items"] == [_ITEM]


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
def test_bom_legacy_first_write_carries_before_registration_retry(env, tmp_path, sid):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    ctx.state.path.write_text("{")  # leave the migration incomplete
    tick.register(ctx)
    key = tick._key(sid)
    ctx.state.path.write_bytes(_store(key, _rec(T0, items=[_ITEM]), "valid"))
    assert call_tool(ctx, sid=sid, action="list") == {"ok": True, "items": [_ITEM]}
    assert call_tool(_restart(ctx), sid=sid, action="list")["items"] == [_ITEM]


def test_fallback_list_does_not_rewrite_duplicate_shared_key(env, tmp_path):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = FileState(tmp_path / "state.json")
    raw = _store("s:s1", _rec(T0, items=[_ITEM]), "live-null")
    ctx.state.path.write_bytes(raw)
    result = call_tool(ctx, action="list")
    assert ctx.state.path.read_bytes() == raw, "fallback ledger save collapsed duplicate members"
    assert not result["ok"] and "ledger unavailable" in result["error"]


def test_fallback_counter_rejects_ambiguous_recheck(env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    path = ctx.state.path
    path.write_bytes(b'{"ids:next":2}')
    raw = b'{"ids:next":2,"ids:next":1}'
    migration = importlib.import_module("tick_under_test.migration")

    locked = migration._bounded

    def inject(key, *args, **kw):
        if key == str(path):
            path.write_bytes(raw)
        return locked(key, *args, **kw)

    monkeypatch.setattr(migration, "_bounded", inject)
    result = call_tool(ctx, action="add", kind="open", text="new")
    assert path.read_bytes() == raw, "fallback counter rewrote ambiguous bytes"
    assert not result["ok"] and "duplicate JSON key" in result["error"]


def test_session_retirement_cannot_hide_a_duplicate_open_ledger(env, tmp_path):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    tick.register(ctx)
    files = _ledger(ctx).files
    path = files.path("s:ambiguous")
    live = _rec(T0, items=[_ITEM])
    expired = _rec(T0 - 40 * 86400)
    raw = (b'{"key":"s:ambiguous","record":' + json.dumps(live).encode()
           + b',"record":' + json.dumps(expired).encode() + b'}')
    path.write_bytes(raw)
    turn(ctx, sid="gc-trigger")
    assert path.is_file(), "GC deleted an ambiguous ledger"
    assert path.read_bytes() == raw


@pytest.mark.parametrize("late", [False, True], ids=["snapshot", "recheck"])
def test_fallback_gc_keeps_unrelated_ambiguous_ledger(env, tmp_path, monkeypatch, late):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    path = ctx.state.path
    old = b'"s:old":{"touched":1}'
    raw = b'{"s:ambiguous":{"items":[{"id":1}]},"s:ambiguous":null,' + old + b'}'
    path.write_bytes(b'{' + old + b'}' if late else raw)
    tick_handler = ctx.hooks["pre_llm_call"].__self__
    if late:
        locked = tick._bounded

        def inject(key, *args, **kw):
            if key == "s:old":
                path.write_bytes(raw)
            return locked(key, *args, **kw)

        monkeypatch.setattr(tick, "_bounded", inject)
    tick_handler._gc()
    assert path.read_bytes() == raw, "fallback GC collapsed unrelated duplicate members"


@pytest.mark.parametrize("bad", ["directory", "dangling", "mixed-envelope", "malformed"])
def test_session_unavailable_never_falls_back_to_a_valid_legacy_row(env, tmp_path, bad):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    files = tick.SessionFiles(tmp_path)
    key = "s:s1"
    row = _rec(T0, items=[_ITEM])
    ctx.state.path.write_text(json.dumps({key: row}))
    files.dir.mkdir()
    path = files.path(key)
    if bad == "directory":
        path.mkdir()
    elif bad == "dangling":
        path.symlink_to(tmp_path / "temporarily-unavailable")
    else:
        raw = json.dumps({"key": key, "record": row, "retired": True}).encode()
        path.write_bytes(raw if bad == "mixed-envelope" else raw[:-1])
    tick.register(ctx)
    result = call_tool(ctx, action="list")
    assert not result["ok"] and "ledger unavailable" in result["error"], result
    assert key in ctx.state._all()
    if bad == "directory":
        path.rmdir()
    else:
        path.unlink()
    assert call_tool(_restart(ctx), action="list")["items"] == [_ITEM]


@pytest.mark.parametrize("session_first", [False, True], ids=["legacy-first", "session-first"])
@pytest.mark.parametrize("winner", ["session", "tombstone"])
@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
def test_mixed_existing_winner_does_not_need_shared_read(env, tmp_path, session_first, winner, sid):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    key = tick._key(sid)
    legacy = _store(key, _rec(T0, items=[_ITEM]), "live-null")
    files = tick.SessionFiles(tmp_path)
    new = dict(_ITEM, id=2, text="newer")
    for source in (["session", "legacy"] if session_first else ["legacy", "session"]):
        if source == "legacy":
            ctx.state.path.write_bytes(legacy)
        elif winner == "tombstone":
            files.dir.mkdir(exist_ok=True)
            files.path(key).write_text(json.dumps({"key": key, "retired": True, "inherited": True}))
        else:
            files.set(key, _rec(T0, items=[new]))
    tick.register(ctx)
    assert call_tool(ctx, sid=sid, action="list")["items"] == ([new] if winner == "session" else [])
    assert ctx.state.path.read_bytes() == legacy


def test_migrated_missing_session_does_not_need_shared_read(env, tmp_path):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    tick.register(ctx)
    ctx.state.path.unlink()
    ctx.state.path.mkdir()
    assert call_tool(ctx, action="list") == {"ok": True, "items": []}


def _item_row(**kw):
    row = dict(_ITEM)
    row.update(kw)
    return row


def _add_0_2_1(now, ident, kind, text, after_minutes=None):
    """The 0.2.1 (fe2f938) add item shape, including its non-finite due."""
    item = {"id": ident, "kind": kind, "text": text, "t": now}
    if kind == "check" and after_minutes not in (None, ""):
        item["due"] = now + max(0.0, float(after_minutes)) * 60
    return item


def _writer_fixtures(env):
    """Entries built by the 0.2.1 and head writers, item and observation modes."""
    items = [
        _add_0_2_1(T0 - 60, 101, "decision", "0.2.1 decided"),
        _add_0_2_1(T0 - 60, 102, "open", "0.2.1 open"),
        _add_0_2_1(T0 - 60, 103, "check", "0.2.1 due", 30),
        _add_0_2_1(T0 - 60, 104, "check", "0.2.1 never inf", float("inf")),
        _add_0_2_1(T0 - 60, 105, "check", "0.2.1 never 1e307", 1e307),
        {"id": 106, "done": True},
    ]
    assert math.isinf(items[3]["due"]) and math.isinf(items[4]["due"])
    ctx, _ = env()
    added = call_tool(ctx, sid="head", action="add", kind="open", text="head open")
    check = call_tool(ctx, sid="head", action="add", kind="check", text="head check",
                      after_minutes=30)
    dec = call_tool(ctx, sid="head", action="add", kind="decision", text="head decision")
    assert added["ok"] and check["ok"] and dec["ok"]
    closed = call_tool(ctx, sid="head", action="done", id=added["id"])
    closed_check = call_tool(ctx, sid="head", action="done", id=check["id"])
    assert closed["ok"] and closed_check["ok"]
    head_record = ctx.state.get(tick._key("head"))
    items.extend(copy.deepcopy(head_record["items"]))
    assert any(item.get("done") and isinstance(item["done"], float)
               for item in head_record["items"]), "head close-time done fixture missing"
    obs = []
    for details in (False, True):
        octx, _ = env({"observe": ["read_file", "web_fetch"],
                       "observation_details": details})
        octx.hooks["post_tool_call"](session_id="obs", tool_name="read_file",
                                     args={"path": "a"}, status="ok")
        octx.hooks["post_tool_call"](session_id="obs", tool_name="web_fetch",
                                     args={"url": "https://example.test"}, status="ok")
        obs.extend(copy.deepcopy(octx.state.get(tick._key("obs"))["obs"]))
    assert any("what" not in entry for entry in obs), "metadata-only observation mode missing"
    assert any("what" in entry for entry in obs), "detail observation mode missing"
    return items, obs


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["legacy", "legacy/raw"], ids=["s", "h"])
def test_every_writer_fixture_survives_same_session_reconcile(env, tmp_path, store_kind, sid):
    ctx, _ = env()
    items, obs = _writer_fixtures(env)
    old = _rec(T0, items=items, obs=obs, compacted=True)
    state = DirState(tmp_path) if store_kind == "files" else FileState(tmp_path / "state.json")
    ctx.state = state
    key = tick._key(sid)
    state.set(key, old)
    tick.register(ctx)

    out = turn(ctx, sid=sid)

    out.encode("utf-8")
    assert "reconcile: context was compacted" in out
    assert "0.2.1 open" in out and "read_file" in out
    assert "Due checks" not in out  # future and +Infinity checks are not due
    files = _ledger(ctx).files
    record = files.get(key) if files is not None else state.get(key)
    assert record["items"] == items and record["obs"] == obs


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["worker", "worker/raw"], ids=["s", "h"])
def test_refused_tool_call_writes_nothing(env, tmp_path, store_kind, sid):
    """Any refused tool call writes no bytes and prunes nothing."""
    ctx, _ = env({"max_items": 3})
    state = ctx.state = (DirState(tmp_path) if store_kind == "files"
                         else FileState(tmp_path / "state.json"))
    tick.register(ctx)
    ledger = _ledger(ctx)

    def put(session, record):
        if ledger.files is not None:
            ledger.files.set(tick._key(session), record)
        else:
            state.set(tick._key(session), record)

    def snapshot():
        paths = [state.path]
        if ledger.files is not None:
            paths += sorted(ledger.files.dir.glob("*.json"))
        return {str(path): path.read_bytes() for path in paths}

    history = [
        _item_row(id=1),
        _item_row(id=2, kind="decision", text="second open"),
        _item_row(id=3, kind="decision", text="old closed 1", done=T0 - 60),
        _item_row(id=4, kind="decision", text="old closed 2", done=T0 - 50),
        _item_row(id=5, kind="decision", text="old closed 3", done=T0 - 40),
    ]
    put(sid, _rec(T0, items=history))
    put("full", _rec(T0, items=[
        _item_row(id=11),
        _item_row(id=12, kind="decision", text="open two"),
        _item_row(id=13, kind="decision", text="open three"),
    ]))
    before = snapshot()

    refused = [
        ("add-nonfinite", sid, {"action": "add", "kind": "check", "text": "never",
                                "after_minutes": 1e307}, "after_minutes"),
        ("add-over-cap", "full", {"action": "add", "kind": "open", "text": "one too many"},
         "max_items"),
        ("done-not-found", sid, {"action": "done", "id": 999}, "no open item"),
        ("unknown-action", sid, {"action": "bogus"}, "action must be"),
    ]
    for name, session, args, needle in refused:
        result = call_tool(ctx, sid=session, **args)
        assert result["ok"] is False and needle in result["error"], (name, result)
    assert snapshot() == before, f"a refused call wrote to the ledger: {snapshot() != before}"

    fresh = [
        ("add-nonfinite", {"action": "add", "kind": "check", "text": "never",
                           "after_minutes": 1e307}),
        ("add-no-text", {"action": "add", "kind": "open", "text": "   "}),
        ("done-not-found", {"action": "done", "id": 999}),
        ("unknown-action", {"action": "bogus"}),
    ]
    for name, args in fresh:
        result = call_tool(ctx, sid="fresh", **args)
        assert result["ok"] is False, (name, result)
    assert snapshot() == before, "a refused call on a fresh session wrote to the ledger"


# Bool/float id aliases (t_5740ffd7). Python makes True == 1 == 1.0, so the
# merge must match valid positive non-bool int ids only. An alias row reaches
# the entry rule, which refuses it and keeps the parent pending.

def _put_child(ctx, record):
    ledger = _ledger(ctx)
    if ledger.files is not None:
        ledger.files.set("s:child", record)
    else:
        ctx.state.set("s:child", record)
