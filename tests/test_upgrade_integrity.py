"""Counter seeding, compaction and host lock checks for the 0.2.x upgrade."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import sys

import pytest

import test_migration
from test_tick import FileState, T0, _dir_ctx, _ledger, _rec, call_tool, env, tick


@pytest.mark.parametrize("bad", [7, True, 2.5])
@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
def test_seed_past_malformed_items(monkeypatch, tmp_path, bad, position):
    broken = _rec(None, items=bad)
    live = _rec(T0, items=[{"id": 12, "kind": "open", "text": "carry", "t": T0}])
    expired = _rec(T0 - 31 * 86400, items=[None, {"id": 40}, {"id": 99.5}])
    rows = [("s:live", live), (tick._key("old/key"), expired)]
    rows.insert(position, ("s:broken", broken))
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {**dict(rows), "ids:next": 8})
    ledger = _ledger(ctx)
    files = ledger.files
    assert ledger.migration.done(files)
    assert json.loads((files.root / "ids.json").read_text()) == {"next": 41}
    assert (files.root / "ids.seeded").exists()
    assert files.get("s:live") == live
    assert call_tool(ctx, sid="live", action="add", kind="open", text="new") == {"ok": True, "id": 41}
    assert not call_tool(ctx, sid="broken", action="add", kind="open", text="unsafe")["ok"]
    assert files.get("s:broken") == broken  # still available for repair after compaction


def test_first_add_seeds_during_interrupted_upgrade(monkeypatch, tmp_path):
    legacy = {"s:broken": _rec(T0, items=True), "ids:next": 50,
              "s:other": _rec(T0, items=[{"id": 15}])}

    def interrupted(self):
        raise OSError("before seeding")

    with monkeypatch.context() as mp:
        mp.setattr(test_migration.migration.Migration, "run", interrupted)
        ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    assert not (_ledger(ctx).files.root / "ids.json").exists()
    assert call_tool(ctx, action="add", kind="open", text="fresh") == {"ok": True, "id": 50}
    assert ctx.state._all() == legacy
    tick.register(ctx)
    assert call_tool(ctx, action="add", kind="open", text="next")["id"] == 51


@pytest.mark.parametrize("unsafe", [True, 7.5, "bad"])
def test_bad_items_do_not_excuse_unsafe_counter(monkeypatch, tmp_path, unsafe):
    legacy = {"s:broken": _rec(None, items=7), "ids:next": unsafe}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    result = call_tool(ctx, action="add", kind="open", text="unsafe")
    assert not result["ok"] and "ids.json" in result["error"]
    assert not (_ledger(ctx).files.root / "ids.json").exists()


@pytest.mark.parametrize("has_id", [False, True])
def test_fallback_scans_past_bad_items(env, tmp_path, has_id):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    ctx.state.set("s:broken", _rec(T0, items=7))
    if has_id:
        ctx.state.set("h:later", _rec(T0, items=[{"id": 12}]))
    result = call_tool(ctx, action="add", kind="open", text="new")
    if has_id:
        assert not result["ok"] and "ids:next is missing" in result["error"]
        assert ctx.state.get("ids:next") is None
    else:
        assert result == {"ok": True, "id": 1}
    assert ctx.state.get("s:broken") == _rec(T0, items=7)


_OPEN = {"id": 1, "kind": "open", "text": "carry me", "t": T0 - 60}
_OBS = {"tool": "read_file", "t": T0 - 60}


@pytest.mark.parametrize("case", ["live-then-null", "nested-items", "ids:next"])
def test_first_add_cannot_bypass_rejected_migration(env, tmp_path, case):
    ctx, _ = env()
    ctx.state = test_migration.DirState(tmp_path)
    live = json.dumps({"s:live": _rec(T0, items=[_OPEN])}).encode()
    raw = {
        "live-then-null": live[:-1] + b',"s:live":null}',
        "nested-items": live[:-2] + b',"items":[]}}',
        "ids:next": live[:-1] + b',"ids:next":8,"ids:next":1}',
    }[case]
    ctx.state.path.write_bytes(raw)
    tick.register(ctx)
    files = _ledger(ctx).files
    assert not _ledger(ctx).migration.done(files)
    result = call_tool(ctx, sid="other", action="add", kind="open", text="new")
    assert not result["ok"] and "duplicate JSON key" in result["error"], result
    assert ctx.state.path.read_bytes() == raw
    assert not (tmp_path / "ids.json").exists() and not (tmp_path / "ids.seeded").exists()
    assert not any(files.dir.glob("*.json"))

    # Repair only the duplicate. A legacy counter may cover IDs already pruned.
    ctx.state.path.write_bytes(live[:-1] + b',"ids:next":8}' if case == "ids:next" else live)
    tick.register(ctx)
    assert _ledger(ctx).migration.done(files)
    assert call_tool(ctx, sid="live", action="list") == {"ok": True, "items": [_OPEN]}
    expected = 8 if case == "ids:next" else 2
    assert call_tool(ctx, sid="other", action="add", kind="open", text="new") == {"ok": True, "id": expected}
    tick.register(ctx)
    assert call_tool(ctx, sid="third", action="add", kind="open", text="again")["id"] == expected + 1


def test_fallback_missing_counter_cannot_ignore_hidden_id(env, tmp_path):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    raw = b'{"s:live":{"items":[{"id":1}]},"s:live":null}'
    ctx.state.path.write_bytes(raw)
    result = call_tool(ctx, sid="other", action="add", kind="open", text="new")
    assert not result["ok"] and "duplicate JSON key" in result["error"], result
    assert ctx.state.path.read_bytes() == raw  # no counter, seed marker or session write


def test_duplicate_next_cannot_reuse_an_id(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)
    assert call_tool(ctx, sid="live", action="add", kind="open", text="first")["id"] == 1
    files = _ledger(ctx).files
    ids = files.root / "ids.json"
    raw = b'{"next":2,"next":1}'
    ids.write_bytes(raw)
    result = call_tool(ctx, sid="other", action="add", kind="open", text="new")
    assert not result["ok"] and "ids.json" in result["error"], result
    assert ids.read_bytes() == raw and not files.path("s:other").exists()
    ids.write_text('{"next":2}')
    assert call_tool(ctx, sid="other", action="add", kind="open", text="new")["id"] == 2


def _stalled(monkeypatch, tmp_path, key):
    source = _rec(T0 - 60, items=[_OPEN], obs=[_OBS])
    keep = {"client:override": None, "client:device": {"tz": "UTC", "seen": T0}}
    legacy = {key: source, "s:retry": _rec(T0), "s:dead": None, **keep}
    ctx, _, files = test_migration._partial_upgrade(monkeypatch, tmp_path, legacy)
    assert ctx.state._all() == legacy and files.get(key) == source
    assert not (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
    return ctx, files, keep


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
@pytest.mark.parametrize("interrupted", [False, True], ids=["normal", "marker-write"])
def test_retry_keeps_last_usable_source(monkeypatch, tmp_path, sid, interrupted):
    key = tick._key(sid)
    ctx, files, keep = _stalled(monkeypatch, tmp_path, key)
    keep[key] = ctx.state._all()[key]
    files.set(key, _rec(T0, items=7))
    damaged = files.path(key).read_bytes()
    marker = files.dir / test_migration.migration.LEGACY_COMPACTED
    write = test_migration.migration._write_json

    def interrupt(path, *args, **kwargs):
        if path == marker:
            raise OSError("after state replacement")
        write(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        if interrupted:
            mp.setattr(test_migration.migration, "_write_json", interrupt)
        tick.register(ctx)
    assert _ledger(ctx).migration.done(files) and marker.exists() != interrupted
    assert files.get("s:retry") == _rec(T0)
    result = call_tool(ctx, sid=sid, action="list")
    assert not result["ok"] and "ledger unavailable" in result["error"]
    assert files.path(key).read_bytes() == damaged
    assert ctx.state._all() == keep
    tick.register(ctx)
    assert marker.exists() and ctx.state._all() == keep
    assert files.path(key).read_bytes() == damaged
    files.delete(key)  # even a later absence must not reopen retained work
    tick.register(ctx)
    assert files.document(key) is None
    assert call_tool(ctx, sid=sid, action="list") == {"ok": True, "items": []}
    assert ctx.state._all() == keep


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
@pytest.mark.parametrize("replacement", [
    pytest.param({}, id="empty-object"),
    pytest.param({"obs": []}, id="missing-items"),
    pytest.param({"items": []}, id="missing-obs"),
    *[pytest.param({"items": [], "obs": [], "inherit_from": value}, id=f"parents-{case}")
      for case, value in (
          ("scalar", 7), ("null", None), ("string", "parent"), ("object", {"parent": True}),
          ("non-string", ["parent", 7]), ("empty-id", ["parent", ""]),
      )],
    *[pytest.param(_rec(T0, items=value), id=f"items-{type(value).__name__}")
      for value in (True, None, {}, "", [None], [_OPEN, {}])],
    *[pytest.param(_rec(T0, obs=value), id=f"obs-{type(value).__name__}")
      for value in (7, None, {}, "", [False], [_OBS, {}])],
    pytest.param(_rec(T0, items=[_OPEN, dict(_OPEN, text="other")]), id="duplicate-id"),
    *[pytest.param(_rec(T0, items=[dict(_OPEN, **change)]), id="item-" + next(iter(change)))
      for change in (
        {"id": True}, {"id": []}, {"id": 0}, {"kind": ""}, {"text": []}, {"text": " "},
        {"text": "\ud800"}, {"t": "later"}, {"t": float("nan")}, {"t": 10**400},
        {"done": "false"}, {"due": "later", "kind": "check"},
    )],
    *[pytest.param(_rec(T0, obs=[dict(_OBS, **change)]), id="obs-" + next(iter(change)))
      for change in (
        {"tool": []}, {"tool": ""}, {"t": None}, {"what": ["unhashable"]}, {"status": {}},
    )],
    pytest.param(_rec(T0, last="yesterday"), id="last-type"),
    pytest.param(_rec(T0, last=1e30), id="last-range"),
    pytest.param(_rec(T0, last=None, inherited="false"), id="F3-inherited-string"),
    # UTC year 1 fits the old guard but not the configured America/New_York.
    pytest.param(_rec(T0, last=-62135596800), id="F5-local-underflow"),
])
def test_retry_does_not_certify_unusable_contents(monkeypatch, tmp_path, sid, replacement):
    key = tick._key(sid)
    ctx, files, keep = _stalled(monkeypatch, tmp_path, key)
    keep[key] = ctx.state._all()[key]
    # Escaped JSON can contain a lone surrogate that Tick cannot save as UTF-8.
    files.path(key).write_text(json.dumps({"key": key, "record": replacement}))
    before = files.path(key).read_bytes()
    tick.register(ctx)
    assert (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
    assert files.path(key).read_bytes() == before
    assert ctx.state._all() == keep


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
@pytest.mark.parametrize("mode", ["empty", "no-parents", "pending", "newer", "retired"])
def test_retry_respects_session_winner(monkeypatch, tmp_path, sid, mode):
    key = tick._key(sid)
    ctx, files, keep = _stalled(monkeypatch, tmp_path, key)
    # Read precedence does not prove a copy, even after a successful tool save.
    keep[key] = ctx.state._all()[key]
    expected = []
    if mode == "retired":
        files.retire(key)
    elif mode == "empty":
        files.set(key, _rec(T0))
    elif mode in ("no-parents", "pending"):
        parents = [] if mode == "no-parents" else ["parent", "older/parent"]
        files.set(key, _rec(T0, inherit_from=parents))
    else:
        assert call_tool(ctx, sid=sid, action="done", id=1)["ok"]
        assert call_tool(ctx, sid=sid, action="add", kind="check", text="new", after_minutes=0)["ok"]
        expected = [{"id": 2, "kind": "check", "text": "new", "t": T0, "due": T0}]
    before = files.path(key).read_bytes()
    tick.register(ctx)
    assert (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
    assert ctx.state._all() == keep
    assert files.path(key).read_bytes() == before
    assert call_tool(ctx, sid=sid, action="list") == {"ok": True, "items": expected}


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
@pytest.mark.parametrize("case", [
    "F1-items", "F1-record", "F1-shadow-record", "F1-shadow-nested", "F1-shadow-key",
    "F2-retired", "extra-flag", "wrong-key", "missing", "F6-deep", "too-deep",
])
def test_only_an_unambiguous_document_proves_a_copy(monkeypatch, tmp_path, sid, case):
    key = tick._key(sid)
    ctx, files, keep = _stalled(monkeypatch, tmp_path, key)
    keep[key] = ctx.state._all()[key]
    path = files.path(key)
    record = json.dumps(keep[key]).encode()
    prefix = b'{"key":' + json.dumps(key).encode() + b',"record":'
    # Build raw JSON: a dict cannot represent duplicates and the test must not
    # recurse through the 988 nested arrays in the unknown field.
    def deep(depth):
        return prefix + record[:-1] + b',"future":' + b'[' * depth + b'0' + b']' * depth + b'}}'

    document = {
        "F6-deep": deep(988),
        "too-deep": deep(10000),
        "F1-items": prefix + record[:-1] + b',"items":[]}}',
        "F1-record": prefix + record + b',"record":{"items":[],"obs":[]}}',
        "F1-shadow-record": prefix + b'{},"record":' + record + b'}',
        "F1-shadow-nested": prefix + record.replace(b'"id":', b'"id":7,"id":') + b'}',
        "F1-shadow-key": b'{"key":"other",' + prefix[1:] + record + b'}',
        "F2-retired": prefix + record + b',"retired":true}',
        "extra-flag": prefix + record + b',"future":null}',
        "wrong-key": b'{"key":"other","record":' + record + b'}',
        "missing": None,
    }[case]
    if document is None:
        path.unlink()
    else:
        path.write_bytes(document)
    # Resume between markers. Even a missing file must not trigger reimport.
    marker = files.dir / test_migration.migration.MIGRATED
    tick._write_json(marker, {"copied": 1, "at": T0})
    keep["s:retry"] = ctx.state._all()["s:retry"]
    for _ in range(2):
        tick.register(ctx)
        assert (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
        assert (path.read_bytes() if path.exists() else None) == document
        assert ctx.state._all() == keep


@pytest.mark.parametrize("premarked", [False, True], ids=["fresh", "migrated"])
@pytest.mark.parametrize("field", [
    pytest.param(b'"s:live":null', id="F4-live-then-null"),
    pytest.param(br'"other":{"k":1,"\u006b":2}', id="nested-duplicate"),
    pytest.param(b'"s:extra":{"items":[{"id":7}],"items":[]}', id="duplicate-items"),
    pytest.param(b'"s:extra":{"n":1.00}', id="noncanonical"),
    pytest.param(b'"client:extra":1.0000000000000001', id="rounding"),
    pytest.param(b'"other":1e999', id="overflow"),
    pytest.param(b'"other":1e-999', id="underflow"),
    pytest.param(b'"other":-0', id="integer-negative-zero"),
])
def test_unsafe_shared_input_stops_before_writes(monkeypatch, tmp_path, premarked, field):
    ctx = test_migration.FakeCtx({"timezone": "America/New_York"})
    state = test_migration.DirState(tmp_path)
    setattr(ctx, "state", state)
    monkeypatch.setattr(tick, "_now", test_migration.Clock(T0))
    files = tick.SessionFiles(tmp_path)
    marker = files.dir / test_migration.migration.MIGRATED
    if premarked:
        tick._write_json(marker, {"copied": 0, "at": T0})
    live = _rec(T0, items=[_OPEN])
    valid = json.dumps({"s:live": live, "s:other": _rec(T0), "dead": None}).encode()
    raw = b'\xef\xbb\xbf' + valid[:-1] + b',' + field + b'}\n'
    state.path.write_bytes(raw)
    for _ in range(2):
        tick.register(ctx)
        assert state.path.read_bytes() == raw
        assert marker.exists() == premarked
        assert not (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
        assert not (tmp_path / "ids.json").exists() and not (tmp_path / "ids.seeded").exists()
        assert not any(files.path(k).exists() for k in ("s:other", "s:live", "s:extra"))
    state.path.write_bytes(b'\xef\xbb\xbf' + valid)  # operator repairs the source
    tick.register(ctx)
    assert marker.exists() and (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
    assert files.get("s:live") == (None if premarked else live)
    assert state._all() == ({"s:live": live, "s:other": _rec(T0)} if premarked else {})


@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
@pytest.mark.parametrize("source, replacement", [
    ("true", "1"), ("1", "1.0"), ("-0.0", "0.0"), ("0", "-0"),
    ("1.0", "1.0000000000000001"), ("Infinity", "1e999"), ("0.0", "1e-999"),
    ("[1,2]", "[2,1]"), ("[NaN,Infinity,-Infinity,0.1]", None),
])
def test_whole_record_copy_proof(monkeypatch, tmp_path, sid, source, replacement):
    key = tick._key(sid)
    ctx, files, keep = _stalled(monkeypatch, tmp_path, key)
    legacy = ctx.state._all()
    record = legacy[key]
    record["future"] = {"nested": json.loads(source)}
    ctx.state.path.write_text(json.dumps(legacy))
    # Finish copying, then interrupt before compaction. The next registration
    # must judge the altered destination in compaction, not retry the copy.
    with monkeypatch.context() as mp:
        mp.setattr(test_migration.migration.Migration, "compact", lambda self: None)
        tick.register(ctx)
    assert (files.dir / test_migration.migration.MIGRATED).exists()
    # Reordering object fields and changing indentation do not change a copy.
    doc = json.dumps({"record": record, "key": key}, sort_keys=True, separators=(",", ":"))
    if replacement is not None:
        doc = doc.replace('"nested":' + source, '"nested":' + replacement)
        keep[key] = record
    files.path(key).write_text(doc)
    tick.register(ctx)
    assert (files.dir / test_migration.migration.LEGACY_COMPACTED).exists()
    assert files.path(key).read_text() == doc
    assert json.dumps(ctx.state._all(), sort_keys=True) == json.dumps(keep, sort_keys=True)
    assert files.get("s:retry") == _rec(T0)


@pytest.fixture
def isolated_host(monkeypatch, tmp_path):
    # Exercise real discovery and imports even when the host was imported earlier.
    for name in list(sys.modules):
        if name == "hermes_cli" or name.startswith("hermes_cli."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    monkeypatch.setattr(sys, "meta_path", [importlib.machinery.PathFinder])


@pytest.mark.parametrize("installed", [False, True])
def test_host_lock_negative_cache(isolated_host, monkeypatch, tmp_path, installed):
    if installed:
        package = tmp_path / "hermes_cli"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "plugins_state.py").touch()
    monkeypatch.setitem(sys.modules, "hermes_cli", None)
    assert importlib.util.find_spec("hermes_cli") is None
    assert (importlib.machinery.PathFinder.find_spec("hermes_cli") is not None) == installed
    check = test_migration.test_the_compaction_lock_is_the_host_writers_lock
    if installed:
        with pytest.raises(ModuleNotFoundError) as caught:
            check(tmp_path)
        assert caught.value.name == "hermes_cli"
    else:
        check(tmp_path)


@pytest.mark.parametrize("missing", [None, "hermes_cli", "hermes_cli.plugins_state", "hermes_cli.helper",
                                     "hermes_cli_extra", "dependency"])
def test_host_lock_import_boundary(isolated_host, tmp_path, missing):
    check = test_migration.test_the_compaction_lock_is_the_host_writers_lock
    if missing is None:
        assert importlib.util.find_spec("hermes_cli") is None
        check(tmp_path)
        return
    package = tmp_path / "hermes_cli"
    package.mkdir()
    broken = f"raise ModuleNotFoundError(name={missing!r})\n"
    (package / "__init__.py").write_text(broken if missing == "hermes_cli" else "")
    if missing != "hermes_cli.plugins_state":
        (package / "plugins_state.py").write_text(broken)
    spec = importlib.util.find_spec("hermes_cli")
    assert spec is not None and spec.origin == str(package / "__init__.py")
    try:
        with pytest.raises(ModuleNotFoundError) as caught:
            check(tmp_path)
        assert caught.value.name == missing
    finally:
        sys.modules.pop("hermes_cli", None)
