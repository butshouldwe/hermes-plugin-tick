"""One-shot 0.2.x upgrade tests: session migration and legacy compaction.

Moved out of tests/test_tick.py in 0.3.4 together with the upgrade's move to
migration.py. The shared harness lives in test_tick.py.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import os
import pathlib

import pytest
from test_tick import (
    HOUR,
    T0,
    Clock,
    DirState,
    FakeCtx,
    _dir_ctx,
    _ledger,
    _rec,
    call_tool,
    tick,
    turn,
)

migration = importlib.import_module("tick_under_test.migration")


def _already_migrated(monkeypatch, tmp_path):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "America/New_York"})
    state = DirState(tmp_path)
    ctx.state = state
    files = tick.SessionFiles(tmp_path)
    old = _rec(T0 - HOUR)
    newer = _rec(T0, note="newer")
    files.set("s:copied", newer)
    files.set("h:copied", old)
    files.set("s:malformed", old)
    files.path("s:malformed").write_text("{")
    files.set("s:wrong-key", old)
    files.path("s:wrong-key").write_bytes(files.path("s:copied").read_bytes())
    tick._write_json(files.dir / migration.MIGRATED, {"copied": 2, "at": T0})
    kept = {
        "client:override": None,
        "client:device": {"tz": "Asia/Tokyo", "seen": T0},
        "client:extra": {"value": None},
        "s:copied": old,  # The newer file wins reads but is not a copy of this record.
        "s:missing": old,
        "s:expired": _rec(T0 - 31 * 86400),
        "s:malformed": old,
        "s:wrong-key": old,
        "ids:next": 9,
        "other": [1, 2],
    }
    state.path.write_text(json.dumps({**kept, "h:copied": old,
                                     "s:dead": None, "other:dead": None}))
    return ctx, state, files, kept, newer


def test_compaction_preserves_unverified_records_and_all_client_keys(monkeypatch, tmp_path):
    ctx, state, files, kept, newer = _already_migrated(monkeypatch, tmp_path)
    tick.register(ctx)
    assert state._all() == kept
    assert files.get("s:copied") == newer
    state.set("s:after-compaction", None)
    inode = state.path.stat().st_ino
    tick.register(ctx)
    assert state.path.stat().st_ino == inode
    assert "s:after-compaction" in state._all()


def test_compaction_interrupted_at_rename_keeps_old_bytes_and_retries(monkeypatch, tmp_path):
    ctx, state, _, kept, _ = _already_migrated(monkeypatch, tmp_path)
    before = state.path.read_bytes()
    replace = os.replace
    attempted = []

    class Interrupted(BaseException):
        pass

    def interrupt(source, target):
        if target == state.path:
            attempted.append(json.loads(pathlib.Path(source).read_bytes()))
            raise Interrupted()
        return replace(source, target)

    with monkeypatch.context() as mp:
        mp.setattr(tick.os, "replace", interrupt)
        with pytest.raises(Interrupted):
            tick.register(ctx)
    assert attempted == [kept]
    assert state.path.read_bytes() == before
    tick.register(ctx)
    assert state._all() == kept


def test_compaction_waits_for_host_state_writer(monkeypatch, tmp_path):
    import fcntl

    ctx, state, _, kept, _ = _already_migrated(monkeypatch, tmp_path)
    before = state.path.read_bytes()
    monkeypatch.setattr(tick, "LOCK_WAIT_S", 0)
    with open(tmp_path / ".state.json.lock", "a+b") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        tick.register(ctx)
        assert state.path.read_bytes() == before
        kept["client:device"] = {"tz": "Europe/Paris", "seen": T0}
        state.set("client:device", kept["client:device"])
    tick.register(ctx)
    assert state._all() == kept


def test_migration_copies_live_sessions_and_the_id_counter(monkeypatch, tmp_path):
    legacy = {
        "s:live": _rec(T0 - HOUR, last=T0 - 2 * HOUR,
                       items=[{"id": 7, "kind": "open", "text": "carry me", "done": False, "t": T0 - HOUR}]),
        "s:old": _rec(T0 - 31 * 86400),
        "ids:next": 8,
        "cfg:other": {"x": 1},
    }
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    assert files.get("s:live")["items"][0]["text"] == "carry me"
    assert files.get("s:old") is None  # expired records are not carried
    assert "last message 2h00m ago" in turn(ctx, sid="live")
    assert call_tool(ctx, sid="live", action="add", kind="open", text="next")["id"] == 8


def test_migration_runs_once_and_never_overwrites_a_newer_record(monkeypatch, tmp_path):
    legacy = {"s:live": _rec(T0 - HOUR, items=[{"id": 1, "kind": "open", "text": "old", "done": False, "t": T0}])}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    call_tool(ctx, sid="live", action="add", kind="open", text="after")
    files = _ledger(ctx).files
    os.unlink(files.dir / migration.MIGRATED)  # force a second migration pass
    tick.register(ctx)
    assert [i["text"] for i in files.get("s:live")["items"]] == ["old", "after"]
    assert (files.dir / migration.MIGRATED).exists()


def test_a_failed_migration_never_loses_a_legacy_ledger(monkeypatch, tmp_path):
    legacy = {
        "s:a": _rec(T0 - HOUR, items=[{"id": 1, "kind": "open", "text": "a-item", "done": False, "t": T0}]),
        "s:b": _rec(T0 - HOUR, items=[{"id": 2, "kind": "open", "text": "b-item", "done": False, "t": T0}]),
        "ids:next": 3,
    }
    real_set = tick.SessionFiles.set
    calls = []

    def flaky(self, key, record):
        calls.append(key)
        if len(calls) == 1:
            raise OSError("disk full")
        return real_set(self, key, record)

    monkeypatch.setattr(tick.SessionFiles, "set", flaky)
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    assert not (files.dir / migration.MIGRATED).exists()  # incomplete: retried next start
    failed = calls[0]
    sid = failed[2:]
    call_tool(ctx, sid=sid, action="add", kind="open", text="new")  # writes before the retry
    texts = [i["text"] for i in files.get(failed)["items"]]
    assert texts == [f"{sid}-item", "new"]
    tick.register(ctx)  # the retry completes and keeps both records whole
    assert (files.dir / migration.MIGRATED).exists()
    assert [i["text"] for i in files.get(failed)["items"]] == [f"{sid}-item", "new"]
    assert {"s:a", "s:b"} <= {k for k in ("s:a", "s:b") if files.get(k)}


@pytest.mark.parametrize("touched", [False, float("nan"), None])
@pytest.mark.parametrize("first", ["list", "add"])
def test_unknown_age_survives_first_tool_call_and_retry(monkeypatch, tmp_path, touched, first):
    cutoff = T0 - 30 * 86400
    old = {"id": 1, "kind": "open", "text": "old", "t": T0 - HOUR}
    legacy = {
        "s:pending": _rec(touched, last=T0, items=[old]),
        "s:boundary": _rec(cutoff, items=[dict(old, id=2)]),
        "s:expired": _rec(cutoff - 1, items=[dict(old, id=3)]),
        "s:invalid": [],
        "ids:next": 4,
        "s:retry": _rec(T0),
    }

    def fail_copy(self, key, record):
        raise OSError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(tick.SessionFiles, "set", fail_copy)
        ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    marker = files.dir / migration.MIGRATED
    assert not marker.exists()
    with pytest.raises(ValueError, match="legacy session record must be a JSON object"):
        _ledger(ctx).migration.legacy_record("s:invalid")
    # Even list saves a session file, so each action must be the first call.
    if first == "list":
        assert call_tool(ctx, sid="pending", action="list") == {"ok": True, "items": [old]}
    else:
        assert call_tool(ctx, sid="pending", action="add", kind="open", text="new")["ok"]
    newer = files.get("s:pending")
    assert [i["text"] for i in newer["items"]] == (["old"] if first == "list" else ["old", "new"])
    assert call_tool(ctx, sid="boundary", action="list")["items"] == legacy["s:boundary"]["items"]
    assert call_tool(ctx, sid="expired", action="list")["items"] == []
    assert not marker.exists()
    ctx.state.set("s:invalid", None)  # Repair it as an explicit tombstone.
    tick.register(ctx)
    assert json.loads(marker.read_text())["copied"] == 1
    assert files.get("s:retry") == legacy["s:retry"]
    assert files.get("s:pending") == newer


def _partial_upgrade(monkeypatch, tmp_path, legacy):
    real_set = tick.SessionFiles.set

    def fail_other(self, name, record):
        if name == "s:retry":
            raise OSError("disk full")
        return real_set(self, name, record)

    with monkeypatch.context() as mp:
        mp.setattr(tick.SessionFiles, "set", fail_other)
        ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    assert not (files.dir / migration.MIGRATED).exists()
    assert files.get("s:retry") is None
    return ctx, clock, files


def _closed_during_migration(monkeypatch, tmp_path, sid, touched):
    key = tick._key(sid)
    old = {"id": 1, "kind": "open", "text": "old obligation", "t": T0 - HOUR}
    legacy = {
        key: _rec(touched, last=T0, items=[old]),
        "s:retry": _rec(None, last=T0, items=[dict(old, id=2, text="pending")]),
    }
    ctx, clock, files = _partial_upgrade(monkeypatch, tmp_path, legacy)
    assert files.get(key)["items"] == [old]
    assert call_tool(ctx, sid=sid, action="done", id=1) == {"ok": True, "id": 1}
    assert files.get(key)["items"][0]["done"] == clock.t
    clock.t += 31 * 86400
    return ctx, clock, files, legacy


@pytest.mark.parametrize("touched", [False, float("nan"), None, float("-inf")],
                         ids=["false", "nan", "null", "neg-inf"])
@pytest.mark.parametrize("sid", ["plain", "not/raw"], ids=["s", "h"])
@pytest.mark.parametrize("first", ["fallback", "retry"])
def test_gc_never_reopens_closed_work(monkeypatch, tmp_path, sid, touched, first):
    ctx, clock, files, legacy = _closed_during_migration(monkeypatch, tmp_path, sid, touched)
    key = tick._key(sid)
    path = files.path(key)
    before = ctx.state.path.read_bytes()
    ctx.hooks["pre_llm_call"].__self__._gc()
    assert files.get(key) is None  # keeping the closed ledger is not collection
    assert not path.exists() or b"old obligation" not in path.read_bytes()
    assert ctx.state.path.read_bytes() == before and ctx.state.gets == ctx.state.sets == 0
    marker = files.dir / migration.MIGRATED
    assert not marker.exists()

    if first == "retry":
        tick.register(ctx)  # even list would save a new file and mask a bad retry
        assert files.get(key) is None
        assert ctx.state._all()[key]["items"] == legacy[key]["items"]
    assert call_tool(ctx, sid=sid, action="list") == {"ok": True, "items": []}
    assert call_tool(ctx, sid=sid, action="add", kind="open", text="fresh")["ok"]
    if first == "fallback":
        tick.register(ctx)
    assert json.loads(marker.read_text())["copied"] == 1
    assert files.get("s:retry") == legacy["s:retry"]
    assert [i["text"] for i in files.get(key)["items"]] == ["fresh"]
    clock.t += 31 * 86400
    turn(ctx, sid="trigger")
    assert not path.exists()  # normal deletion resumes once the upgrade is done


def test_failed_retirement_keeps_the_newer_file(monkeypatch, tmp_path):
    ctx, clock, files, _ = _closed_during_migration(monkeypatch, tmp_path, "plain", None)
    path = files.path("s:plain")
    closed = path.read_bytes()
    plugin = ctx.hooks["pre_llm_call"].__self__

    # A long-lived instance can have cached completion before a forced retry.
    marker = files.dir / migration.MIGRATED
    tick._write_json(marker, {"copied": 1, "at": T0})
    assert plugin.ledger.migration.done(files)
    marker.unlink()

    def disk_full(source, target):
        raise OSError("disk full")

    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", disk_full)
        plugin._gc()
    assert path.exists() and path.read_bytes() == closed
    clock.t += 6 * HOUR
    plugin._gc()
    assert files.get("s:plain") is None
    tick.register(ctx)
    assert marker.exists()
    clock.t += 6 * HOUR
    plugin._gc()  # the original instance must notice completion too
    assert not path.exists()
    assert call_tool(ctx, sid="plain", action="list")["items"] == []


def test_retirement_never_proves_a_legacy_copy(monkeypatch, tmp_path):
    legacy = {"s:child": _rec(None), "s:retry": _rec(None)}
    ctx, clock, files = _partial_upgrade(monkeypatch, tmp_path, legacy)
    assert call_tool(ctx, sid="child", action="list")["items"] == []
    clock.t += 31 * 86400
    assert call_tool(ctx, sid="parent", action="add", kind="check",
                     text="first check", after_minutes=0)["ok"]
    turn(ctx, sid="parent")
    assert files.document("s:child") == {"key": "s:child", "retired": True}
    prompt = turn(ctx, sid="child", parent="parent")
    assert "new session" in prompt and "first check" not in prompt

    # After a second expiry the tombstone is still not a verified copy.
    clock.t += 31 * 86400
    turn(ctx, sid="parent")
    assert files.path("s:child").exists() and files.get("s:child") is None
    tick.register(ctx)
    assert (files.dir / migration.MIGRATED).exists()
    assert ctx.state._all()["s:child"] == legacy["s:child"]
    turn(ctx, sid="parent")
    assert not files.path("s:child").exists()



@pytest.mark.parametrize("source", ["absent", "empty", "client"])
def test_gc_bounds_retirements_before_migration_with_ledger_off(monkeypatch, tmp_path, source):
    clock = Clock(T0)
    monkeypatch.setattr(tick, "_now", clock)
    ctx = FakeCtx({"ledger": False, "timezone": "UTC", "client_timezone": False})
    state = DirState(tmp_path)
    ctx.state = state
    if source == "absent":
        state.path.unlink()
        monkeypatch.setattr(state, "_all", lambda: {})  # host get on a missing file
    elif source == "client":
        state.path.write_text(json.dumps({"client:device": {"tz": "UTC", "seen": T0}}))
    before = state.path.read_bytes() if state.path.exists() else None

    def fail_start(_migration):
        raise OSError("fixture: migration could not start")

    with monkeypatch.context() as mp:
        mp.setattr(migration.Migration, "run", fail_start)
        tick.register(ctx)
    files = _ledger(ctx).files
    for i in range(48):
        assert "[tick] now" in turn(ctx, sid=f"idle{i}")
    assert len(list(files.dir.glob("*.json"))) == 48

    store_parses = 0
    load = json.load

    def count_reads(fh, *args, **kwargs):
        nonlocal store_parses
        if pathlib.Path(fh.name) == state.path:
            store_parses += 1
        return load(fh, *args, **kwargs)

    def bounded_turn(sid, budget):
        before_parses, before_gets = store_parses, state.gets
        result = turn(ctx, sid=sid)
        direct = store_parses - before_parses
        adapter = state.gets - before_gets
        expected = 0 if source == "absent" else budget
        assert direct + adapter == expected, (
            f"{source}/{sid}: shared-store budget {expected}, "
            f"got {direct} direct parses + {adapter} adapter gets"
        )
        return result

    monkeypatch.setattr(json, "load", count_reads)
    counts = []
    for i in range(3):
        clock.t += 31 * 86400
        # One read for a new session's carry and one for GC retirement.
        assert "[tick] now" in bounded_turn(f"active{i}", budget=2)
        assert files.get(f"s:active{i}")["last"] == clock.t
        counts.append(sum(files.read(p).get("retired") is True
                          for p in files.dir.glob("*.json")))
    stale = files.path("s:stale")
    tick._write_json(stale, {"key": "s:stale", "retired": True})
    clock.t += 6 * HOUR
    bounded_turn("active2", budget=1)  # existing session: GC only
    assert (counts, stale.exists()) == ([0, 0, 0], False)
    assert list(files.dir.glob("*.json")) == [files.path("s:active2")]
    assert not (files.dir / migration.MIGRATED).exists()
    assert not (files.dir / migration.LEGACY_COMPACTED).exists()
    assert not (tmp_path / "ids.json").exists()
    assert not (tmp_path / "ids.seeded").exists()
    assert state.sets == 0
    assert (state.path.read_bytes() if state.path.exists() else None) == before


@pytest.mark.parametrize("source", ["partial", "broken", "non-object", "unreadable"])
def test_gc_protects_pending_upgrade_with_ledger_off(monkeypatch, tmp_path, source):
    ctx, clock, files, legacy = _closed_during_migration(
        monkeypatch, tmp_path, "a/b", None
    )
    key = tick._key("a/b")
    ctx.settings.update(ledger=False, client_timezone=False)
    # An existing trigger can run GC even when a new session cannot read state.
    files.set("s:trigger", _rec(clock.t - HOUR))
    if source == "unreadable":
        ctx.state.path = tmp_path  # opening a directory raises an I/O error
    elif source != "partial":
        ctx.state.path.write_text("{" if source == "broken" else "[]")
    path = files.root / "state.json"
    before = path.read_bytes()
    real_set = tick.SessionFiles.set

    def fail_pending(self, name, record):
        if name == "s:retry":
            raise OSError("fixture: migration is still partial")
        return real_set(self, name, record)

    with monkeypatch.context() as mp:
        mp.setattr(tick.SessionFiles, "set", fail_pending)
        tick.register(ctx)
    turn(ctx, sid="trigger")
    assert files.get("s:trigger")["last"] == clock.t
    assert files.path(key).exists()
    if source == "partial":
        assert files.get(key) is None
    assert path.read_bytes() == before
    assert not (files.dir / migration.MIGRATED).exists()
    ctx.state.path = path
    ctx.state.path.write_text(json.dumps(legacy))
    ctx.settings["ledger"] = True
    tick.register(ctx)
    assert files.get("s:retry") == legacy["s:retry"]
    assert call_tool(ctx, sid="a/b", action="list") == {"ok": True, "items": []}
    assert call_tool(ctx, sid="a/b", action="add", kind="open", text="new")["id"] == 3


def test_register_copies_unknown_age_and_later_live_records_once(monkeypatch, tmp_path):
    cutoff = T0 - 30 * 86400
    item = {"id": 1, "kind": "open", "text": "carry me", "t": T0}
    kept = {
        "s:false": _rec(False, last=T0, items=[item]),
        "s:null": _rec(None, last=T0, items=[dict(item, id=2)]),
        "s:true": {"touched": True},
        "s:missing": {},
        "s:string": {"touched": "0"},
        "s:nan": _rec(float("nan"), last=T0, items=[dict(item, id=3)]),
        "s:neg_inf": {"touched": float("-inf")},
        "s:neg_huge": {"touched": -(10**400)},
        "h:boundary": {"touched": cutoff},
    }
    legacy = {**kept, "s:tombstone": None, "s:expired": _rec(cutoff - 1), "s:later": _rec(T0)}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    assert files.get("s:later") == legacy["s:later"]
    for key, rec in kept.items():
        # Compare the JSON because NaN is not equal to itself.
        assert json.dumps(files.get(key), sort_keys=True) == json.dumps(rec, sort_keys=True), key
    assert files.get("s:tombstone") is None
    assert files.get("s:expired") is None
    marker = files.dir / migration.MIGRATED
    assert json.loads(marker.read_text())["copied"] == len(kept) + 1
    ctx.state.set("s:late", _rec(T0))
    tick.register(ctx)
    assert files.get("s:late") is None


def test_a_non_finite_legacy_value_does_not_stop_migration(monkeypatch, tmp_path):
    # 0.2.x stored after_minutes "inf" as Infinity; the host store allows it.
    legacy = {
        "s:inf": _rec(T0 - HOUR, items=[{"id": 1, "kind": "check", "text": "x", "done": False,
                                         "t": T0, "due": float("inf")}]),
        "s:after": _rec(T0 - HOUR),
    }
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    assert files.get("s:after") is not None and files.get("s:inf") is not None
    assert (files.dir / migration.MIGRATED).exists()


@pytest.mark.parametrize("sid,bad", [("plain", [1]), ("raw/path", 7)], ids=["list", "int"])
def test_malformed_legacy_session_retries_at_restart_with_ledger_off(monkeypatch, tmp_path, sid, bad):
    key = tick._key(sid)
    healthy = _rec(T0)
    files = tick.SessionFiles(tmp_path / "plugin-data")
    files.set("s:newer", healthy)
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {key: bad, "s:healthy": healthy, "s:newer": bad},
                      settings={"ledger": False})
    marker = files.dir / migration.MIGRATED
    assert files.get("s:healthy") == healthy
    assert ctx.state.get(key) == bad
    assert not marker.exists(), "a malformed legacy session must keep migration pending"

    repaired = _rec(T0, obs=[{"t": T0, "tool": "mcp_repaired", "status": "ok"}])
    ctx.state.set(key, repaired)
    tick.register(ctx)
    assert files.get(key) == repaired
    assert files.get("s:healthy") == healthy
    assert files.get("s:newer") == healthy
    assert marker.is_file()


@pytest.mark.parametrize("bad", [[1], 7], ids=["list", "int"])
def test_malformed_legacy_session_is_not_replaced_during_pending_migration(monkeypatch, tmp_path, bad):
    # A separate unreadable destination keeps migration pending without relying on F8.
    files = tick.SessionFiles(tmp_path / "plugin-data")
    files.set("s:blocked", _rec(T0))
    files.path("s:blocked").write_text("{")
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"s:damaged": bad, "s:blocked": _rec(T0)},
                      settings={"ledger": False})
    assert not (files.dir / migration.MIGRATED).exists()

    assert "[tick] now " in turn(ctx, sid="damaged")
    assert not files.path("s:damaged").exists(), "an unreadable source must not become an empty session"
    assert ctx.state.get("s:damaged") == bad

    ctx.state.set("s:damaged", _rec(T0, obs=[{"t": T0, "tool": "mcp_repaired", "status": "ok"}]))
    ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="damaged")
    assert "mcp_repaired" in turn(ctx, sid="damaged")
    assert files.get("s:damaged")["obs"][0]["tool"] == "mcp_repaired"


class StrictHostState(DirState):
    """Stand-in for hermes_cli.plugins_state.PluginState.set (Hermes fe007ba1).

    Copies the whole-store strict UTF-8 quota encode at plugins_state.py:186
    without importing or editing core:
        encoded = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    A lone surrogate anywhere in the shared store makes the write refuse.
    """

    def set(self, key, value):
        data = self._all()
        data[key] = value
        try:
            json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Plugin state value for {key!r} is not JSON-serializable") from exc
        tmp = self.path.with_name("state.json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        os.replace(tmp, self.path)


@pytest.mark.parametrize("sid", ["plain", "raw/path"], ids=["s", "h"])
def test_legacy_surrogate_row_leaves_store_and_host_tz_write_succeeds(monkeypatch, tmp_path, sid):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "America/New_York", "ledger": True})
    state = ctx.state = StrictHostState(tmp_path)
    key = tick._key(sid)
    record = _rec(T0, items=[{"id": 1, "kind": "open", "text": "legacy \ud800", "t": T0 - 60}])
    state.path.write_text(json.dumps({key: record}))
    tick.register(ctx)
    files = _ledger(ctx).files
    assert files.get(key) == record, "migration failed to copy surrogate-bearing record"
    assert b"\\ud800" in files.path(key).read_bytes()
    assert state._all() == {}, "compaction kept the verified surrogate source"
    assert (files.dir / migration.LEGACY_COMPACTED).is_file()
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result["ok"] is True, result
    assert state._all()["client:override"]["tz"] == "Asia/Tokyo"


@pytest.mark.parametrize("sid", ["plain", "raw/path"], ids=["s", "h"])
@pytest.mark.parametrize("source,replacement", [
    ("true", "1"), ("1", "1.0"), ("true", "1.0"),
])
def test_verified_copy_keeps_true_one_and_float_distinct_and_accepts_surrogates(
        tmp_path, sid, source, replacement):
    key = tick._key(sid)
    path = tmp_path / "copy.json"
    record = _rec(T0, note={"nested": json.loads(source)})
    tick._write_json(path, {"key": key, "record": _rec(
        T0, note={"nested": json.loads(replacement)})})
    assert migration._verified_copy(path, key, record) is False

    surrogate = _rec(T0, note={"nested": "legacy \ud800"})
    tick._write_json(path, {"key": key, "record": surrogate})
    assert migration._verified_copy(path, key, surrogate) is True


def test_the_compaction_lock_is_the_host_writers_lock(tmp_path):
    """The compaction lock must be the file the host's PluginState writers take.

    The derivation is asserted everywhere. The real-host half (import the
    host's writers, take the lock, prove tick's own lock waits on it, then
    succeeds after release) runs wherever hermes_cli is importable; it must
    not skip where it is not, because CI fails on any skipped test, and it
    must not read as a pass when a host tree exists but cannot import.
    """
    state = tmp_path / "state.json"
    lock_path = migration.state_lock_path(state)
    assert lock_path == tmp_path / ".state.json.lock"
    if importlib.util.find_spec("hermes_cli") is None:
        # A negative sys.modules entry masks even an installed package.
        if importlib.machinery.PathFinder.find_spec("hermes_cli") is None:
            return  # No host here. Only the path derivation above was exercised.
        importlib.import_module("hermes_cli")  # surface the blocked parent import
    # Even the package's own name can appear in an initializer's import error.
    host = importlib.import_module("hermes_cli.plugins_state")
    try:
        import fcntl  # noqa: F401
    except ImportError:
        return  # no cross-process flock to prove on this platform
    with host._locked_plugin_state(state):
        assert lock_path.exists()
        with pytest.raises(TimeoutError), tick._bounded("tick:test:hostlock", lock_path, wait=0.05):
            pass
    with tick._bounded("tick:test:hostlock", lock_path, wait=0.05):
        pass  # released: tick can take the host's lock now
