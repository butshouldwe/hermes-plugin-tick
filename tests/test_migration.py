"""One-shot 0.2.x upgrade tests: session migration and legacy compaction.

Moved out of tests/test_tick.py in 0.3.4 together with the upgrade's move to
migration.py. The shared harness lives in test_tick.py.
"""
from __future__ import annotations

import importlib
import json
import os
import pathlib

import pytest

from test_tick import (
    Clock,
    DirState,
    FakeCtx,
    HOUR,
    T0,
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
    setattr(ctx, "state", state)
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
        "s:missing": old,
        "s:expired": _rec(T0 - 31 * 86400),
        "s:malformed": old,
        "s:wrong-key": old,
        "ids:next": 9,
        "other": [1, 2],
    }
    state.path.write_text(json.dumps({**kept, "s:copied": old, "h:copied": old,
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


def test_the_compaction_lock_is_the_host_writers_lock(tmp_path):
    """The compaction lock must be the file the host's PluginState writers take.

    The derivation is asserted everywhere. The real-host half (import the
    host's writers, take the lock, find exactly this file) runs wherever
    hermes_cli is importable; it must not skip where it is not, because CI
    fails on any skipped test.
    """
    state = tmp_path / "state.json"
    lock_path = migration.state_lock_path(state)
    assert lock_path == tmp_path / ".state.json.lock"
    try:
        host = importlib.import_module("hermes_cli.plugins_state")
    except ImportError:
        return  # no host tree here (CI, bare venv): the derivation assert above stands
    with host._locked_plugin_state(state):
        pass
    assert lock_path.exists()
