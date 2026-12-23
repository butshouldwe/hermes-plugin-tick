"""R1: a failed read must not overwrite a recoverable ledger or drop its retry."""
import copy
import importlib
import json
import logging
import math

import pytest
from test_tick import T0, DirState, FakeCtx, FileState, _ledger, _rec, tick, tool, turn

_BOM = b"\xef\xbb\xbf"
# Opaque stored data from an older release: no current code reads or writes it,
# but the upgrade must carry it byte for byte.
_ITEM = {"id": 1, "kind": "open", "text": "recover me", "t": T0 - 60}
_WRITES = ["turn", "observe", "compress"]


def _exercise(ctx, sid, writer):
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


def _stored_items(ctx, sid):
    """Read the session record without writing it."""
    return _ledger(ctx).load(sid).get("items", [])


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
    if writer in ("observe", "compress"):
        assert result is None
    if writer == "turn":
        assert "[tick] now" in result and _ITEM["text"] not in result
    path.write_bytes(_BOM + json.dumps({"key": key, "record": _rec(T0, items=[_ITEM])}).encode())
    restarted = _restart(ctx)
    assert _stored_items(restarted, sid) == [_ITEM]
    turn(restarted, sid=sid)
    assert _ledger(restarted).files.get(key)["items"] == [_ITEM]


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
    assert "[tick] now" in turn(ctx, sid=sid)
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
    if writer in ("observe", "compress"):
        assert result is None
    if writer == "turn":
        assert "[tick] now" in result and _ITEM["text"] not in result
    if fault == "unreadable":
        assert ctx.state.path.is_dir()
        ctx.state.path.rmdir()
    else:
        assert ctx.state.path.read_bytes() == raw
    ctx.state.path.write_bytes(_store(key, row, "valid"))
    restarted = _restart(ctx)
    assert _stored_items(restarted, sid) == [_ITEM]
    turn(restarted, sid=sid)
    assert files.get(key)["items"] == [_ITEM]


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
def test_bom_legacy_first_write_carries_before_registration_retry(env, tmp_path, sid):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    ctx.state.path.write_text("{")  # leave the migration incomplete
    tick.register(ctx)
    key = tick._key(sid)
    ctx.state.path.write_bytes(_store(key, _rec(T0, items=[_ITEM]), "valid"))
    assert _stored_items(ctx, sid) == [_ITEM]
    assert "[tick] now" in turn(ctx, sid=sid)
    files = _ledger(ctx).files
    assert files.get(key)["items"] == [_ITEM]
    assert _stored_items(_restart(ctx), sid) == [_ITEM]


def test_fallback_turn_does_not_rewrite_duplicate_shared_key(env, tmp_path):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = FileState(tmp_path / "state.json")
    raw = _store("s:s1", _rec(T0, items=[_ITEM]), "live-null")
    ctx.state.path.write_bytes(raw)
    result = turn(ctx)
    assert ctx.state.path.read_bytes() == raw, "fallback ledger save collapsed duplicate members"
    assert "[tick] now" in result and _ITEM["text"] not in result
    tool(ctx, "read_file", {"path": "a"})  # the capture path must refuse the same bytes
    assert ctx.state.path.read_bytes() == raw


def test_fallback_save_rejects_ambiguous_recheck(env, tmp_path, monkeypatch, caplog):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    path = ctx.state.path
    path.write_bytes(b'{"other":2}')
    raw = b'{"other":2,"other":1}'
    migration = importlib.import_module("tick_under_test.migration")

    locked = migration._bounded

    def inject(key, *args, **kw):
        if key == str(path):
            path.write_bytes(raw)  # a duplicate lands after the read, before the save
        return locked(key, *args, **kw)

    monkeypatch.setattr(migration, "_bounded", inject)
    with caplog.at_level(logging.DEBUG):
        result = turn(ctx)
    assert path.read_bytes() == raw, "fallback save rewrote ambiguous bytes"
    assert "[tick] now" in result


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
    unavailable = None if bad in ("directory", "dangling") else path.read_bytes()
    tick.register(ctx)
    with pytest.raises(Exception):  # noqa: B017 - any refusal; the legacy row must not answer
        _ledger(ctx).load("s1")
    assert "[tick] now" in turn(ctx)
    assert key in ctx.state._all()
    if unavailable is not None:
        assert path.read_bytes() == unavailable
    else:
        assert path.is_dir() if bad == "directory" else path.is_symlink()
    if bad == "directory":
        path.rmdir()
    else:
        path.unlink()
    restarted = _restart(ctx)
    assert _stored_items(restarted, "s1") == [_ITEM]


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
    assert _stored_items(ctx, sid) == ([new] if winner == "session" else [])
    assert "[tick] now" in turn(ctx, sid=sid)
    assert ctx.state.path.read_bytes() == legacy


def test_migrated_missing_session_does_not_need_shared_read(env, tmp_path):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    tick.register(ctx)
    ctx.state.path.unlink()
    ctx.state.path.mkdir()
    assert _stored_items(ctx, "s1") == []
    assert "[tick] now" in turn(ctx)


def _add_0_2_1(now, ident, kind, text, after_minutes=None):
    """The 0.2.1 (fe2f938) add item shape, including its non-finite due."""
    item = {"id": ident, "kind": kind, "text": text, "t": now}
    if kind == "check" and after_minutes not in (None, ""):
        item["due"] = now + max(0.0, float(after_minutes)) * 60
    return item


def _writer_fixtures(env):
    """Stored entries from the 0.2.1 and head writers, item and observation modes."""
    items = [
        _add_0_2_1(T0 - 60, 101, "decision", "0.2.1 decided"),
        _add_0_2_1(T0 - 60, 102, "open", "0.2.1 open"),
        _add_0_2_1(T0 - 60, 103, "check", "0.2.1 due", 30),
        _add_0_2_1(T0 - 60, 104, "check", "0.2.1 never inf", float("inf")),
        _add_0_2_1(T0 - 60, 105, "check", "0.2.1 never 1e307", 1e307),
        {"id": 106, "done": True},
    ]
    assert math.isinf(items[3]["due"]) and math.isinf(items[4]["due"])
    # Head-written manual items, kept as raw stored fixtures: open, due check,
    # decision, and closed rows with a float close time.
    items.extend([
        _add_0_2_1(T0 - 30, 1, "open", "head open") | {"done": T0 - 20.5},
        _add_0_2_1(T0 - 30, 2, "check", "head check", 30) | {"done": T0 - 10.5},
        _add_0_2_1(T0 - 30, 3, "decision", "head decision"),
    ])
    assert any(item.get("done") and isinstance(item["done"], float) for item in items), (
        "head close-time done fixture missing")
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
    assert "read_file" in out
    assert "0.2.1 open" not in out  # stored items stay opaque and are never rendered
    assert "Due checks" not in out  # future and +Infinity checks are not due
    files = _ledger(ctx).files
    record = files.get(key) if files is not None else state.get(key)
    assert record["items"] == items and record["obs"] == obs
