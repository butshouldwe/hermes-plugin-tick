"""R1: a failed read must not overwrite a recoverable ledger or drop its retry."""
import copy
import importlib
import json
import math
import time

import pytest

from test_tick import (DirState, FakeCtx, FileState, T0, _ledger, _rec, call_tool,
                       env, tick, turn)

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
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_unavailable_parent_stays_pending_until_repair(env, tmp_path, fault, sid):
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
    files.set("s:child", _rec(T0, inherited=True, inherit_from=[sid]))
    tick.register(ctx)
    turn(ctx, sid="child")
    assert files.get("s:child").get("inherit_from") == [sid], "child lost pending parent"
    assert files.get("s:child")["items"] == []
    if fault == "unreadable":
        ctx.state.path.rmdir()
    ctx.state.path.write_bytes(_store(key, row, "valid"))
    ctx = _restart(ctx)
    turn(ctx, sid="child")
    turn(ctx, sid="child")
    child = files.get("s:child")
    assert "inherit_from" not in child
    assert child["items"] == [_ITEM]


@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_genuinely_absent_parent_clears_retry(env, tmp_path, sid):
    ctx, _ = env({"observe": ["read_file"]})
    ctx.state = DirState(tmp_path)
    tick.register(ctx)
    files = _ledger(ctx).files
    files.set("s:child", _rec(T0, inherited=True, inherit_from=[sid]))
    turn(ctx, sid="child")
    assert "inherit_from" not in files.get("s:child")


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
            files.retire(key, inherited=True)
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


_PARENT_OBS = {"tool": "read_file", "t": T0 - 60}


def _broken_parent(fault):
    item = dict(_ITEM)
    obs = dict(_PARENT_OBS)
    if fault == "item-no-text":
        item.pop("text")
    elif fault == "item-no-t":
        item.pop("t")
    elif fault == "item-nan-t":
        item["t"] = float("nan")
    elif fault == "item-due-nan":
        item["kind"] = "check"
        item["due"] = float("nan")
    elif fault == "obs-no-tool":
        obs.pop("tool")
    elif fault == "obs-nan-t":
        obs["t"] = float("nan")
    return _rec(T0, items=[item], obs=[obs])


@pytest.mark.parametrize("fault", [
    "item-no-text", "item-no-t", "item-nan-t", "item-due-nan",
    "obs-no-tool", "obs-nan-t",
])
@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_unusable_parent_entry_stays_pending_until_repaired_and_inherits_on_retry(
    env, tmp_path, fault, store_kind, sid,
):
    ctx, clock = env()
    state = ctx.state = (DirState(tmp_path) if store_kind == "files"
                         else FileState(tmp_path / "state.json"))
    tick.register(ctx)
    ledger = _ledger(ctx)
    key = tick._key(sid)

    def put(record):
        if ledger.files is not None:
            ledger.files.set(key, record)
        else:
            state.set(key, record)

    def child():
        if ledger.files is not None:
            return ledger.files.get("s:child")
        return state.get("s:child")

    put(_broken_parent(fault))
    turn(ctx, sid="child", parent=sid)  # not stale or compacted: the entry is not rendered
    first = child()
    assert first is not None and first.get("inherit_from") == [sid], (
        "child dropped a parent whose entry cannot be reconciled"
    )
    assert first["items"] == [] and first["obs"] == [], "unusable parent entry was copied"

    repaired = _rec(T0, items=[_ITEM], obs=[_PARENT_OBS])
    put(repaired)
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="child")
    clock.t += 60
    out = turn(ctx, sid="child")
    out.encode("utf-8")
    after = child()
    assert after["items"] == [_ITEM] and after["obs"] == [_PARENT_OBS]
    assert "inherit_from" not in after
    assert _ITEM["text"] in out


_OBS_ROW = {"tool": "read_file", "t": T0 - 60}


def _item_row(**kw):
    row = dict(_ITEM)
    row.update(kw)
    return row


def _obs_row(**kw):
    row = dict(_OBS_ROW)
    row.update(kw)
    return row


def _parent_io(ctx, tmp_path, store_kind, sid):
    state = ctx.state = (DirState(tmp_path) if store_kind == "files"
                         else FileState(tmp_path / "state.json"))
    tick.register(ctx)
    ledger = _ledger(ctx)
    key = tick._key(sid)

    def put(record):
        if ledger.files is not None:
            ledger.files.set(key, record)
        else:
            state.set(key, record)

    def child():
        if ledger.files is not None:
            return ledger.files.get("s:child")
        return state.get("s:child")

    return put, child


def _json_equal(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# Round 5 entry rule. One pass over merged entries, no reader replay. Soundness
# runs the real readers only in the test: every entry the rule accepts must
# work in every reader at real clocks.

_MISSING = object()
_ORACLE_POOL = [
    ("missing", _MISSING),
    ("none", None),
    ("bool", True),
    ("int", 42),
    ("float", 12.5),
    ("posinf", float("inf")),
    ("neginf", float("-inf")),
    ("nan", float("nan")),
    ("str", "plain"),
    ("surrogate", "lone \ud800 half"),
    ("list", ["one", 2]),
    ("dict", {"k": "v"}),
]
_ITEM_FIELDS = ("id", "kind", "text", "t", "due", "done")
_ORACLE_ITEM_ROWS = [
    ("open-decision", {"id": 1, "kind": "decision", "text": "decided", "t": T0 - 60}),
    ("open-open", {"id": 1, "kind": "open", "text": "recover me", "t": T0 - 60}),
    ("open-check", {"id": 1, "kind": "check", "text": "due check", "t": T0 - 60,
                    "due": T0 + 30}),
    ("closed-decision", {"id": 2, "kind": "decision", "text": "decided",
                         "t": T0 - 60, "done": T0 - 30}),
    ("closed-open", {"id": 2, "kind": "open", "text": "recover me",
                     "t": T0 - 60, "done": T0 - 30}),
    ("closed-check", {"id": 2, "kind": "check", "text": "due check", "t": T0 - 60,
                      "due": T0 + 30, "done": T0 - 30}),
]
_ORACLE_OBS_FIELDS = ("tool", "t", "what", "status")


def _with_field(row, field, value):
    out = copy.deepcopy(row)
    if value is _MISSING:
        out.pop(field, None)
    else:
        out[field] = copy.deepcopy(value)
    return out


def _oracle_cases():
    cases = []
    for name, row in _ORACLE_ITEM_ROWS:
        for field in _ITEM_FIELDS:
            for value_name, value in _ORACLE_POOL:
                cases.append((f"item-{name}-{field}-{value_name}",
                              [_with_field(row, field, value)], []))
    for field in _ORACLE_OBS_FIELDS:
        for value_name, value in _ORACLE_POOL:
            cases.append((f"obs-{field}-{value_name}", [copy.deepcopy(_ITEM)],
                          [_with_field(_OBS_ROW, field, value)]))
    return cases


_ORACLE_CASES = _oracle_cases()


def _real_clocks():
    """Real clocks: the turn clock, a day either side, and ten years on."""
    return (T0, T0 - 86400.0, T0 + 86400.0, T0 + 10 * 365 * 86400.0)


def _readers_take(plugin, items, obs, clocks):
    """Run every entry reader on deep copies at ``clocks``; raise on failure."""
    parent = {"last": T0, "obs": copy.deepcopy(obs), "items": copy.deepcopy(items),
              "compacted": False}
    merged = {"last": None, "obs": [], "items": [], "compacted": False}
    tick._inherit(merged, parent)
    label = f"[{plugin.cfg.label}]"
    for moment in clocks:
        plugin._reconcile(copy.deepcopy(merged), moment, True, True, 0.0, label)
    plugin.ledger._prepare_save(copy.deepcopy(merged))
    plugin._tool({"action": "list"}, copy.deepcopy(merged))
    plugin._tool({"action": "done", "id": 0}, copy.deepcopy(merged))
    for item in merged["items"]:
        ident = item.get("id")
        if isinstance(ident, int) and not isinstance(ident, bool):
            plugin._tool({"action": "done", "id": ident}, copy.deepcopy(merged))


def test_entry_rule_is_sound_for_the_readers():
    """Every row the rule accepts works in every reader at real clocks."""
    plugin = tick.Tick(FakeCtx({"timezone": "America/New_York"}))
    clocks = _real_clocks()
    accepted = 0
    failures = []
    for name, items, obs in _ORACLE_CASES:
        if not tick._entries_usable({"items": items, "obs": obs}):
            continue
        try:
            _readers_take(plugin, items, obs, clocks)
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
        accepted += 1
    assert accepted > 0, "the entry rule accepted no case from the adversarial pool"
    assert not failures, f"{len(failures)} accepted rows broke a reader: {failures[:5]}"


_OPEN_ROW = {"id": 1, "kind": "open", "text": "work", "t": T0 - 60}
_CHECK_ROW = {"id": 1, "kind": "check", "text": "due", "t": T0 - 60, "due": T0 + 30}
_CLOSED_ROW = {"id": 2, "done": True}


def _rule_item_ok(row):
    return tick._entries_usable({"items": [row], "obs": []})


def _rule_obs_ok(row):
    return tick._entries_usable({"items": [_ITEM], "obs": [row]})


def _drop(row, field):
    out = dict(row)
    out.pop(field, None)
    return out


_ITEM_RULE_CASES = [
    ("accept-minimal-closed", {"id": 2, "done": True}, True),
    ("accept-close-time-done", {"id": 2, "done": T0 - 30}, True),
    ("accept-done-none", dict(_OPEN_ROW, done=None), True),
    ("accept-done-false", dict(_OPEN_ROW, done=False), True),
    ("accept-decision", {"id": 1, "kind": "decision", "text": "decided", "t": T0 - 60}, True),
    ("accept-open-empty-text", dict(_OPEN_ROW, text=""), True),
    ("accept-check-no-due", _drop(_CHECK_ROW, "due"), True),
    ("accept-check-due-none", dict(_CHECK_ROW, due=None), True),
    ("accept-check-due-finite", dict(_CHECK_ROW, due=T0 + 30), True),
    ("accept-check-due-int", dict(_CHECK_ROW, due=42), True),
    ("accept-check-due-posinf", dict(_CHECK_ROW, due=float("inf")), True),
    ("accept-decision-due-ignored", {"id": 1, "kind": "decision", "text": "d",
                                     "t": T0 - 60, "due": ["ignored"]}, True),
    ("accept-closed-other-fields", {"id": 2, "done": 12.5, "kind": ["x"], "text": 7,
                                    "t": "bad", "due": {"x": 1}}, True),
    ("reject-missing-id", _drop(_OPEN_ROW, "id"), False),
    ("reject-zero-id", dict(_OPEN_ROW, id=0), False),
    ("reject-negative-id", dict(_OPEN_ROW, id=-1), False),
    ("reject-bool-id", dict(_OPEN_ROW, id=True), False),
    ("reject-float-id", dict(_OPEN_ROW, id=1.0), False),
    ("reject-string-id", dict(_OPEN_ROW, id="12"), False),
    ("reject-closed-string-id", {"id": "12", "done": True}, False),
    ("reject-string-done", dict(_OPEN_ROW, done="closed"), False),
    ("reject-list-done", dict(_OPEN_ROW, done=[True]), False),
    ("reject-posinf-done", dict(_OPEN_ROW, done=float("inf")), False),
    ("reject-nan-done", dict(_OPEN_ROW, done=float("nan")), False),
    ("reject-missing-kind", _drop(_OPEN_ROW, "kind"), False),
    ("reject-unknown-kind", dict(_OPEN_ROW, kind="task"), False),
    ("reject-list-kind", dict(_OPEN_ROW, kind=["open"]), False),
    ("reject-missing-text", _drop(_OPEN_ROW, "text"), False),
    ("reject-list-text", dict(_OPEN_ROW, text=["x"]), False),
    ("reject-missing-t", _drop(_OPEN_ROW, "t"), False),
    ("reject-bool-t", dict(_OPEN_ROW, t=True), False),
    ("reject-str-t", dict(_OPEN_ROW, t="now"), False),
    ("reject-nan-t", dict(_OPEN_ROW, t=float("nan")), False),
    ("reject-posinf-t", dict(_OPEN_ROW, t=float("inf")), False),
    ("reject-neginf-t", dict(_OPEN_ROW, t=float("-inf")), False),
    ("reject-past-due-nan-t", dict(_CHECK_ROW, t=float("nan"), due=T0 - 30), False),
    ("reject-check-due-neginf", dict(_CHECK_ROW, due=float("-inf")), False),
    ("reject-check-due-nan", dict(_CHECK_ROW, due=float("nan")), False),
    ("reject-check-due-bool", dict(_CHECK_ROW, due=True), False),
    ("reject-check-due-str", dict(_CHECK_ROW, due="soon"), False),
]

_OBS_RULE_CASES = [
    ("accept-bare-obs", {"tool": "read_file", "t": T0 - 60}, True),
    ("accept-what-none", {"tool": "read_file", "t": T0 - 60, "what": None}, True),
    ("accept-what-str", {"tool": "web_fetch", "t": T0 - 60, "what": "url"}, True),
    ("accept-empty-tool", {"tool": "", "t": T0 - 60}, True),
    ("accept-status-any", {"tool": "read_file", "t": T0 - 60, "status": ["error"]}, True),
    ("reject-missing-t", {"tool": "read_file"}, False),
    ("reject-bool-t", {"tool": "read_file", "t": False}, False),
    ("reject-str-t", {"tool": "read_file", "t": "yesterday"}, False),
    ("reject-nan-t", {"tool": "read_file", "t": float("nan")}, False),
    ("reject-posinf-t", {"tool": "read_file", "t": float("inf")}, False),
    ("reject-missing-tool", {"t": T0 - 60}, False),
    ("reject-list-tool", {"tool": ["read_file"], "t": T0 - 60}, False),
    ("reject-number-what", {"tool": "read_file", "t": T0 - 60, "what": 42}, False),
    ("reject-list-what", {"tool": "read_file", "t": T0 - 60, "what": ["x"]}, False),
]


@pytest.mark.parametrize("name,row,accepted", _ITEM_RULE_CASES,
                         ids=[c[0] for c in _ITEM_RULE_CASES])
def test_entry_rule_for_items(name, row, accepted):
    assert _rule_item_ok(row) is accepted, name


@pytest.mark.parametrize("name,row,accepted", _OBS_RULE_CASES,
                         ids=[c[0] for c in _OBS_RULE_CASES])
def test_entry_rule_for_observations(name, row, accepted):
    assert _rule_obs_ok(row) is accepted, name


@pytest.mark.parametrize("bad", ["items", "obs"])
def test_entry_rule_refuses_non_dict_entries(bad):
    state = {"items": [_ITEM], "obs": [_OBS_ROW]}
    state[bad] = ["not-a-dict"]
    assert not tick._entries_usable(state)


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


def test_every_writer_fixture_satisfies_the_entry_rule(env):
    items, obs = _writer_fixtures(env)
    assert tick._entries_usable({"items": items, "obs": obs})


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_every_writer_fixture_inherits_through_a_turn(env, tmp_path, store_kind, sid):
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    items, obs = _writer_fixtures(env)
    put(_rec(T0, items=items, obs=obs))
    out = turn(ctx, sid="child", parent=sid)
    out.encode("utf-8")
    record = child()
    assert record is not None and "inherit_from" not in record, (
        "a shape written by a Tick writer was refused at inheritance"
    )
    assert _json_equal(record["items"], sorted(items, key=lambda i: i["id"]))
    assert len(record["obs"]) == len(obs)
    for row in obs:
        assert any(_json_equal(row, got) for got in record["obs"]), row


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
def test_inheriting_a_thousand_checks_stays_within_budget(env, tmp_path, store_kind):
    """A rotating ledger of 1,000 checks inherits in under 1s."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, "parent")
    items = [_item_row(id=i, kind="check", text=f"check {i}", t=T0 - 60, due=T0 + 60.0 * i)
             for i in range(1, 1001)]
    put(_rec(T0, items=items))
    started = time.monotonic()
    turn(ctx, sid="child", parent="parent")
    elapsed = time.monotonic() - started
    record = child()
    assert record is not None and "inherit_from" not in record
    assert len(record["items"]) == 1000
    assert elapsed < 1.0, f"1,000 checks took {elapsed:.2f}s to inherit"


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_extreme_finite_times_inherit_together(env, tmp_path, store_kind, sid):
    """Finite ±1e308 times do not block each other at a real clock."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    rows = [
        _item_row(id=1, kind="check", text="far future", t=T0 - 60, due=1e308),
        _item_row(id=2, kind="open", text="far past", t=-1e308),
        _item_row(id=3, kind="check", text="far past due", t=T0 - 60, due=-1e308),
    ]
    put(_rec(T0, items=rows))
    out = turn(ctx, sid="child", parent=sid)
    out.encode("utf-8")
    record = child()
    assert record is not None and "inherit_from" not in record, (
        "finite ±1e308 entries blocked each other's inheritance"
    )
    assert record["items"] == sorted(rows, key=lambda i: i["id"])


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_string_item_id_leaves_parent_pending_until_repaired(env, tmp_path, store_kind, sid):
    """An item id that cannot be sorted with the other ids stays pending."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    broken = _item_row(id="12", text="string id")
    put(_rec(T0, items=[broken]))
    turn(ctx, sid="child", parent=sid)
    first = child()
    assert first is not None and first.get("inherit_from") == [sid], (
        "an item with a string id was certified and inherited"
    )
    assert first["items"] == []
    repaired = _item_row(id=12, text="string id")
    put(_rec(T0, items=[repaired]))
    turn(ctx, sid="child", parent=sid)
    after = child()
    assert "inherit_from" not in after and after["items"] == [repaired]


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


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
@pytest.mark.parametrize("due,expected", [
    (float("inf"), True),
    (float("-inf"), False),
    (float("nan"), False),
], ids=["posinf-inherits", "neginf-refused", "nan-refused"])
def test_inherited_check_due_infinity_rules(
    env, tmp_path, store_kind, sid, due, expected,
):
    """A never-due (+Infinity) check is usable; -Infinity and NaN are not."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    row = _item_row(kind="check", text="rotate certs", due=due)
    put(_rec(T0, items=[row]))
    turn(ctx, sid="child", parent=sid)
    first = child()
    if expected:
        assert first is not None and "inherit_from" not in first, (
            f"due={due!r}: the entry rule accepts a never-due check but it stayed pending"
        )
        assert _json_equal(first["items"], [row])
    else:
        assert first is not None and first.get("inherit_from") == [sid], (
            f"due={due!r}: an unusable check due was certified"
        )
        assert first["items"] == []


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
def test_clock_only_inheritance_applies_the_same_entry_rule(env, tmp_path, store_kind):
    """With the ledger off the turn does not render, yet the same rule decides."""
    ctx, _ = env({"ledger": False})
    put, child = _parent_io(ctx, tmp_path, store_kind, "parent")
    broken = _item_row()
    broken.pop("text")
    put(_rec(T0, items=[broken]))
    turn(ctx, sid="child", parent="parent")
    assert child() is not None and child().get("inherit_from") == ["parent"], (
        "clock-only inheritance certified an entry the readers cannot process"
    )
    put(_rec(T0, items=[_item_row()]))
    turn(ctx, sid="child", parent="parent")
    repaired = child()
    assert "inherit_from" not in repaired and repaired["items"] == [_item_row()]


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_migrated_minimal_closed_row_does_not_block_open_item_inheritance(
    env, tmp_path, store_kind, sid,
):
    """A closed history row only needs what its readers read: a usable id and done."""
    ctx, clock = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    closed = {"id": 2, "done": True}
    put(_rec(T0, items=[dict(_ITEM), closed], obs=[dict(_OBS_ROW)]))
    turn(ctx, sid="child", parent=sid)
    first = child()
    assert first is not None and "inherit_from" not in first, (
        "a minimal closed history row blocked an otherwise usable parent"
    )
    assert first["items"] == [_ITEM, closed]
    assert first["obs"] == [_OBS_ROW]
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="child")
    clock.t += 60
    out = turn(ctx, sid="child")
    out.encode("utf-8")
    assert _ITEM["text"] in out


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_clock_only_inheritance_refuses_infinite_due_and_inherits_repaired_check_on_retry(
    env, tmp_path, store_kind, sid,
):
    """With the ledger off the render check cannot see due; the guard must."""
    ctx, clock = env({"ledger": False})
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    broken = _item_row(kind="check", text="rotate certs", due=float("-inf"))
    put(_rec(T0, items=[broken]))
    turn(ctx, sid="child", parent=sid)  # clock only: reconciliation never renders due
    first = child()
    assert first is not None and first.get("inherit_from") == [sid], (
        "clock-only inheritance certified an infinite due timestamp"
    )
    assert first["items"] == []

    repaired = _item_row(kind="check", text="rotate certs", due=T0 - 30)
    put(_rec(T0, items=[repaired]))
    ctx.settings["ledger"] = True
    clock.t += 60
    out = turn(ctx, sid="child")
    out.encode("utf-8")
    after = child()
    assert after["items"] == [repaired]
    assert "inherit_from" not in after
    assert repaired["text"] in out


# Bool/float id aliases (t_5740ffd7). Python makes True == 1 == 1.0, so the
# merge must match valid positive non-bool int ids only. An alias row reaches
# the entry rule, which refuses it and keeps the parent pending.

def _put_child(ctx, record):
    ledger = _ledger(ctx)
    if ledger.files is not None:
        ledger.files.set("s:child", record)
    else:
        ctx.state.set("s:child", record)


def _read_parent(ctx, sid):
    ledger = _ledger(ctx)
    key = tick._key(sid)
    if ledger.files is not None:
        return ledger.files.get(key)
    return ctx.state.get(key)


@pytest.mark.parametrize("alias", [True, 1.0], ids=["true", "float"])
@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_alias_parent_id_keeps_the_parent_pending(env, tmp_path, alias, store_kind, sid):
    """An aliased parent id is not a match and never dropped before the rule."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, sid)
    alias_row = _item_row(id=alias, text="aliased parent work")
    other = _item_row(id=2, text="parent two")
    parent_before = _rec(T0, items=[alias_row, other])
    put(parent_before)
    _put_child(ctx, _rec(T0, inherited=True, inherit_from=[sid], items=[dict(_ITEM)]))

    turn(ctx, sid="child")

    after = child()
    assert after is not None
    assert after.get("inherit_from") == [sid], (
        f"parent with id {alias!r} was certified and cleared"
    )
    assert after["items"] == [dict(_ITEM)], "a parent with an alias id must not partially inherit"
    assert _json_equal(_read_parent(ctx, sid), parent_before), "the parent record changed"


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
def test_valid_int_parent_id_is_inherited(env, tmp_path, store_kind):
    """Control: a valid positive int id is still matched and inherited."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, "parent")
    other = _item_row(id=2, text="parent two")
    put(_rec(T0, items=[other]))
    _put_child(ctx, _rec(T0, inherited=True, inherit_from=["parent"], items=[dict(_ITEM)]))

    turn(ctx, sid="child")

    after = child()
    assert after is not None and "inherit_from" not in after
    assert after["items"] == [dict(_ITEM), other]


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
def test_valid_int_same_id_is_still_deduplicated(env, tmp_path, store_kind):
    """Control: an equal valid int id is the same item and is dropped once."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, "parent")
    put(_rec(T0, items=[dict(_ITEM)]))
    _put_child(ctx, _rec(T0, inherited=True, inherit_from=["parent"], items=[dict(_ITEM)]))

    turn(ctx, sid="child")

    after = child()
    assert after is not None and "inherit_from" not in after
    assert after["items"] == [dict(_ITEM)]


@pytest.mark.parametrize("child_id,parent_id", [
    (1, True), (1, 1.0), (1.0, 1), (True, 1),
], ids=["parent-true", "parent-float", "child-float", "child-true"])
def test_alias_id_reaches_the_entry_rule_from_the_merge(env, child_id, parent_id):
    """The merge keeps both rows so _entries_usable is what refuses them."""
    env()
    child = {"items": [_item_row(id=child_id, text="child work")], "obs": []}
    parent = {"items": [_item_row(id=parent_id, text="parent work")], "obs": []}
    tick._inherit(child, parent)
    assert len(child["items"]) == 2, (
        f"the merge dropped a row for ids {child_id!r} and {parent_id!r} before the entry rule"
    )
    assert not tick._entries_usable(child)


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
def test_child_alias_id_keeps_the_parent_pending(env, tmp_path, store_kind):
    """A valid parent id is not matched against an aliased child id."""
    ctx, _ = env()
    put, child = _parent_io(ctx, tmp_path, store_kind, "parent")
    put(_rec(T0, items=[dict(_ITEM)]))
    child_row = _item_row(id=1.0, text="child float work")
    _put_child(ctx, _rec(T0, inherited=True, inherit_from=["parent"], items=[child_row]))

    turn(ctx, sid="child")

    after = child()
    assert after is not None and after.get("inherit_from") == ["parent"]
    assert after["items"] == [child_row]
