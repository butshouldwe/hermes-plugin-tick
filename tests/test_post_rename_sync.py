"""A ledger save that renamed into place stays saved and is never repeated.

A directory fsync failure after ``os.replace`` leaves the new observation on
disk. The hook fails open, so the observation is neither lost nor stored twice.
Synthetic temporary ledgers only.
"""
from __future__ import annotations

import contextlib
import errno
import json
import logging
import os
import pathlib
import stat

import pytest
from test_tick import T0, DirState, FileState, _ledger, tick, tool


def _faulter(monkeypatch, *, dir_call=None, all_dirs=False,
             file_call=None, all_files=False):
    """Raise EIO on the selected fsync calls, counted by directory vs file fd."""
    real = os.fsync
    counts = {"file": 0, "dir": 0}

    def faulty(fd):
        kind = "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        counts[kind] += 1
        if kind == "dir" and (all_dirs or counts[kind] == dir_call):
            raise OSError(errno.EIO, "synthetic directory fsync failure")
        if kind == "file" and (all_files or counts[kind] == file_call):
            raise OSError(errno.EIO, "synthetic file fsync failure")
        return real(fd)

    monkeypatch.setattr(os, "fsync", faulty)
    return counts


def _observe(ctx, sid="s1"):
    """Record one observation; the hook fails open and returns nothing."""
    tool(ctx, "terminal", {}, sid=sid)


def _doc(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def _tools(path, key="s:s1"):
    rec = _doc(path).get(key) or {}
    return [o.get("tool") for o in rec.get("obs", [])]


def _seed_existing(path, obs_count=2):
    path.write_text(json.dumps({
        "s:s1": {
            "last": T0 - 3600, "compacted": False, "touched": T0 - 3600,
            "obs": [{"tool": "read_file", "t": T0 - 3600 + i, "status": "ok"}
                    for i in range(obs_count)],
        },
    }), encoding="utf-8")


# --- the contract on the observation hook ------------------------------------------------


def test_post_rename_dir_fsync_failure_still_saves_observation_once(env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=1)  # the ledger save is the only directory sync
    _observe(ctx)
    assert _tools(ctx.state.path) == ["terminal"]


def test_post_rename_dir_fsync_failure_with_existing_session_prunes_once(
        env, tmp_path, monkeypatch):
    ctx, _ = env({"max_observations": 1})
    state = ctx.state = FileState(tmp_path / "state.json")
    _seed_existing(state.path)
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=1)
    _observe(ctx)
    rec = _doc(state.path)["s:s1"]
    assert [o["tool"] for o in rec["obs"]] == ["terminal"]  # pruning completed before the fsync
    assert rec["obs_dropped"] == 2


@pytest.mark.parametrize("seeded", [False, True], ids=["fresh", "existing"])
def test_every_directory_fsync_failing_still_saves_with_one_directory_sync(
        env, tmp_path, monkeypatch, seeded):
    ctx, _ = env({"max_observations": 1})
    state = ctx.state = FileState(tmp_path / "state.json")
    if seeded:
        _seed_existing(state.path)
    tick.register(ctx)
    counts = _faulter(monkeypatch, all_dirs=True)
    _observe(ctx)
    assert counts["dir"] == 1  # the ledger save is the only directory sync
    assert _tools(state.path) == ["terminal"]


# --- failures before the rename leave the store unchanged ---------------------------------------


def test_unsynced_publication_without_an_ok_result_is_never_a_success(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)

    def unsynced(state, key, value):
        raise tick._UnsyncedPublication("synthetic publication failure")

    monkeypatch.setattr(tick, "_set_state_key", unsynced)
    assert ctx.commands["tz"]("Asia/Tokyo") == (
        "tick: time zone unavailable (synthetic publication failure)")


def test_file_fsync_failure_before_rename_leaves_the_store_unchanged(
        env, tmp_path, monkeypatch, caplog):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    _faulter(monkeypatch, file_call=1)  # the ledger save
    with caplog.at_level(logging.DEBUG, logger=tick.logger.name):
        _observe(ctx)
    assert "synthetic file fsync failure" in caplog.text
    assert _doc(state.path) == {}, "the rename happened before a pre-rename failure"


def test_os_replace_failure_before_rename_leaves_the_store_unchanged(
        env, tmp_path, monkeypatch, caplog):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    real = os.replace
    calls = []

    def failing(src, dst):
        calls.append(pathlib.Path(dst))
        if len(calls) == 1:  # the ledger save
            raise OSError(errno.EIO, "synthetic replace failure")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", failing)
    with caplog.at_level(logging.DEBUG, logger=tick.logger.name):
        _observe(ctx)
    assert "synthetic replace failure" in caplog.text
    assert "s:s1" not in _doc(state.path)


def test_quota_failure_before_rename_leaves_the_store_unchanged(
        env, tmp_path, monkeypatch, caplog):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    monkeypatch.setattr(tick, "SHARED_STATE_QUOTA_BYTES", 20)
    with caplog.at_level(logging.DEBUG, logger=tick.logger.name):
        _observe(ctx)
    assert "quota" in caplog.text
    assert state.path.read_text(encoding="utf-8") == "{}"


def test_write_json_file_fsync_failure_is_not_an_unsynced_publication(
        tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    _faulter(monkeypatch, file_call=1)
    with pytest.raises(OSError) as excinfo:
        tick._write_json(path, {"new": True}, sync=True)
    assert not isinstance(excinfo.value, tick._UnsyncedPublication)
    assert _doc(path) == {"old": True}


def test_write_json_replace_failure_is_not_an_unsynced_publication(
        tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")

    def failing(src, dst):
        raise OSError(errno.EIO, "synthetic replace failure")

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(OSError) as excinfo:
        tick._write_json(path, {"new": True}, sync=True)
    assert not isinstance(excinfo.value, tick._UnsyncedPublication)
    assert _doc(path) == {"old": True}


def test_write_json_quota_failure_is_not_an_unsynced_publication(tmp_path):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    with pytest.raises(ValueError):
        tick._write_json(path, {"new": "x" * 100}, sync=True, quota_limit=10)
    assert _doc(path) == {"old": True}


def test_write_json_dir_open_failure_is_unsynced_publication_after_rename(
        tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    real_open = os.open

    def failing_open(target, flags, *args, **kwargs):
        if flags & os.O_DIRECTORY:
            raise OSError(errno.EIO, "synthetic directory open failure")
        return real_open(target, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", failing_open)
    with pytest.raises(tick._UnsyncedPublication):
        tick._write_json(path, {"new": True}, sync=True)
    assert _doc(path) == {"new": True}


def test_write_json_dir_fsync_failure_is_unsynced_publication_after_rename(
        tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    _faulter(monkeypatch, dir_call=1)
    with pytest.raises(tick._UnsyncedPublication):
        tick._write_json(path, {"new": True}, sync=True)
    assert _doc(path) == {"new": True}


# --- errors after the rename: lock release and staging cleanup (Lyra F1, F2) --------


def _close_failing_lock(monkeypatch, lock_dir, *, call=2):
    """Make the ``call``-th close of a writer lock under ``lock_dir`` raise EIO.

    ``_bounded`` opens the lock file and closes it in its ``finally``. The real
    handle closes first so the flock is released before the failure surfaces.
    """
    real_open = open
    lock_dir = pathlib.Path(lock_dir)
    handles = []

    class CloseFails:
        def __init__(self, real):
            self._real = real
            self._done = False

        def fileno(self):
            return self._real.fileno()

        def close(self):
            if self._done:
                return self._real.close()
            self._done = True
            self._real.close()  # release the flock, then report the failure
            raise OSError(errno.EIO, "synthetic lock close failure")

        def __getattr__(self, name):
            return getattr(self._real, name)

    def opening(file, mode="r", *args, **kwargs):
        fh = real_open(file, mode, *args, **kwargs)
        candidate = pathlib.Path(file)
        if candidate.parent == lock_dir and candidate.name.endswith(".lock"):
            handles.append(fh)
            if len(handles) == call:
                return CloseFails(fh)
        return fh

    monkeypatch.setattr(tick, "open", opening, raising=False)
    return handles


def test_lock_close_failure_after_rename_keeps_the_published_observation(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    handles = _close_failing_lock(monkeypatch, tmp_path, call=1)  # ledger writer lock
    _observe(ctx)
    assert len(handles) == 1, handles
    assert _tools(state.path) == ["terminal"]


def test_lock_close_failure_with_dir_fsync_failure_keeps_the_observation(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=1)
    _close_failing_lock(monkeypatch, tmp_path, call=1)
    _observe(ctx)
    assert _tools(state.path) == ["terminal"]


def test_files_mode_lock_close_failure_after_save_keeps_the_observation(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = DirState(tmp_path / "plugin-data")
    tick.register(ctx)
    lock_dir = pathlib.Path(ctx.state.data_dir) / "locks"
    _close_failing_lock(monkeypatch, lock_dir, call=1)  # session lock
    _observe(ctx)
    obs = _ledger(ctx).files.get("s:s1")["obs"]
    assert [o["tool"] for o in obs] == ["terminal"]


def test_lock_close_failure_does_not_replace_an_error_in_flight(tmp_path, monkeypatch):
    lock = tmp_path / ".state.json.lock"
    _close_failing_lock(monkeypatch, tmp_path, call=1)
    with pytest.raises(ValueError, match="original failure"), tick._bounded("tick:test-original-error", lock):
        raise ValueError("original failure")


@pytest.mark.parametrize("dir_fsync_fails", [False, True], ids=["synced", "unsynced"])
def test_unlink_failure_after_replace_never_loses_the_observation(
        env, tmp_path, monkeypatch, dir_fsync_fails):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    real_replace, real_unlink = os.replace, os.unlink
    replaces = []
    armed = []

    def replacing(src, dst):
        result = real_replace(src, dst)
        replaces.append(dst)
        if len(replaces) == 1:  # the ledger save
            armed.append(True)
        return result

    def unlinking(target, *args, **kwargs):
        if armed and str(target).endswith(".tmp"):
            armed.clear()
            raise PermissionError(errno.EACCES, "synthetic unlink failure", str(target))
        return real_unlink(target, *args, **kwargs)

    if dir_fsync_fails:
        _faulter(monkeypatch, dir_call=1)
    monkeypatch.setattr(os, "replace", replacing)
    monkeypatch.setattr(os, "unlink", unlinking)
    _observe(ctx)
    assert _tools(state.path) == ["terminal"]


def test_ledger_replace_failure_with_failing_cleanup_keeps_original_error(
        env, tmp_path, monkeypatch, caplog):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    real_replace, real_unlink = os.replace, os.unlink
    calls = []
    armed = []

    def replacing(src, dst):
        calls.append(dst)
        if len(calls) == 1:  # the ledger save
            armed.append(True)
            raise OSError(errno.EIO, "synthetic replace failure")
        return real_replace(src, dst)

    def unlinking(target, *args, **kwargs):
        if armed and str(target).endswith(".tmp"):
            armed.clear()
            raise PermissionError(errno.EACCES, "synthetic unlink failure", str(target))
        return real_unlink(target, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replacing)
    monkeypatch.setattr(os, "unlink", unlinking)
    with caplog.at_level(logging.DEBUG, logger=tick.logger.name):
        _observe(ctx)
    assert "synthetic replace failure" in caplog.text
    assert "synthetic unlink failure" not in caplog.text
    assert "s:s1" not in _doc(state.path)


def test_unlink_failure_before_rename_keeps_the_original_error(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    path.write_text('{"old": true}', encoding="utf-8")
    _faulter(monkeypatch, file_call=1)
    real_unlink = os.unlink

    def unlinking(target, *args, **kwargs):
        if str(target).endswith(".tmp"):
            raise PermissionError(errno.EACCES, "synthetic unlink failure", str(target))
        return real_unlink(target, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlinking)
    with pytest.raises(OSError) as excinfo:
        tick._write_json(path, {"new": True}, sync=True)
    assert "synthetic file fsync failure" in str(excinfo.value)
    assert not isinstance(excinfo.value, tick._UnsyncedPublication)
    assert _doc(path) == {"old": True}


# --- round 3: a lock-release diagnostic cannot raise ---


class _RaisingDebugHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.seen = []

    def emit(self, record):
        message = record.getMessage()
        self.seen.append(message)
        if "failed open" in message:
            return  # The hook's own fail-open line is the unsynced case's expected log.
        raise OSError(errno.EIO, "synthetic DEBUG handler failure")


@contextlib.contextmanager
def _raising_debug_logging(logger):
    handler = _RaisingDebugHandler()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous)


@pytest.mark.parametrize("dir_fsync_fails", [False, True], ids=["synced", "unsynced"])
def test_lock_close_failure_never_raises_even_when_a_debug_handler_raises(
        env, tmp_path, monkeypatch, dir_fsync_fails):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    if dir_fsync_fails:
        _faulter(monkeypatch, dir_call=1)
    _close_failing_lock(monkeypatch, tmp_path, call=1)  # ledger writer lock
    with _raising_debug_logging(tick.logger) as handler:
        _observe(ctx)
    assert [m for m in handler.seen if "failed open" not in m] == []
    assert _tools(state.path) == ["terminal"]


# --- per-session files mode ---------------------------------------------------------


def test_files_mode_saves_unsynced(env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = DirState(tmp_path / "plugin-data")
    tick.register(ctx)
    counts = _faulter(monkeypatch, all_dirs=True, all_files=True)
    _observe(ctx)
    assert counts == {"file": 0, "dir": 0}
    obs = _ledger(ctx).files.get("s:s1")["obs"]
    assert [o["tool"] for o in obs] == ["terminal"]
