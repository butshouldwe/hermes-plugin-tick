"""A ledger save that renamed into place must not answer with a retryable failure.

A directory fsync failure after ``os.replace`` leaves the new record on disk.
The tool call succeeded; a bare ``ok=false`` makes the agent repeat the add and
store the item twice. Synthetic temporary ledgers only.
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

from test_tick import DirState, FileState, T0, _ledger, _rec, call_tool, env, tick

WARNING = ("tick: ledger saved, but the directory sync failed; "
           "the latest write may not survive a crash")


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


def _caller_add(ctx, text):
    """Issue the add again only when the caller sees a failure result."""
    result = call_tool(ctx, action="add", kind="open", text=text)
    if result.get("ok") is False:
        result = call_tool(ctx, action="add", kind="open", text=text)
    return result


def _doc(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def _texts(path, key="s:s1"):
    rec = _doc(path).get(key) or {}
    return [i.get("text") for i in rec.get("items", [])]


def _seed_existing(path, obs_count=2):
    path.write_text(json.dumps({
        "s:s1": {
            "last": T0 - 3600, "compacted": False, "touched": T0 - 3600,
            "obs": [{"tool": "read_file", "t": T0 - 3600 + i, "status": "ok"}
                    for i in range(obs_count)],
            "items": [
                {"id": 1, "kind": "open", "text": "seed open", "t": T0 - 3600},
                {"id": 2, "kind": "decision", "text": "seed closed", "t": T0 - 3600,
                 "done": T0 - 60},
                {"id": 3, "kind": "open", "text": "seed open two", "t": T0 - 3600},
            ],
        },
        "ids:next": 4, "ids:seeded": True,
    }), encoding="utf-8")


# --- the contract on the tool result ------------------------------------------------


def test_post_rename_dir_fsync_failure_reports_success_with_warning(env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=2)  # #1 is the id counter write, #2 the ledger save
    result = _caller_add(ctx, "post-rename item")
    assert result == {"ok": True, "id": 1, "durability_warning": WARNING}
    assert _texts(ctx.state.path) == ["post-rename item"]
    assert _doc(ctx.state.path)["ids:next"] == 2


def test_post_rename_dir_fsync_failure_with_existing_session_prunes_once(
        env, tmp_path, monkeypatch):
    ctx, _ = env({"max_observations": 1})
    state = ctx.state = FileState(tmp_path / "state.json")
    _seed_existing(state.path)
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=2)
    result = _caller_add(ctx, "post-rename item")
    assert result == {"ok": True, "id": 4, "durability_warning": WARNING}
    rec = _doc(state.path)["s:s1"]
    assert [i["text"] for i in rec["items"]] == [
        "seed open", "seed closed", "seed open two", "post-rename item"]
    assert len(rec["obs"]) == 1  # pruning already completed before the fsync
    assert [i["text"] for i in rec["items"]].count("post-rename item") == 1


@pytest.mark.parametrize("seeded", [False, True], ids=["fresh", "existing"])
def test_every_directory_fsync_failing_fails_at_the_counter_before_saving(
        env, tmp_path, monkeypatch, seeded):
    ctx, _ = env({"max_observations": 1})
    state = ctx.state = FileState(tmp_path / "state.json")
    if seeded:
        _seed_existing(state.path)
    tick.register(ctx)
    counts = _faulter(monkeypatch, all_dirs=True)
    result = call_tool(ctx, action="add", kind="open", text="post-rename item")
    assert result["ok"] is False
    assert "durability_warning" not in result
    assert "synthetic directory fsync failure" in result["error"]
    assert counts["dir"] == 1  # the counter write fails before the ledger save
    assert _texts(state.path).count("post-rename item") == 0


@pytest.mark.parametrize("action", ["list", "done"])
def test_list_and_done_keep_their_fields_and_add_the_warning(
        env, tmp_path, monkeypatch, action):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    item = {"id": 1, "kind": "open", "text": "keep me", "t": T0 - 60}
    state.path.write_text(json.dumps({
        "s:s1": _rec(T0 - 60, items=[item]),
        "ids:next": 2, "ids:seeded": True,
    }), encoding="utf-8")
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=1)
    args = {"action": "list"} if action == "list" else {"action": "done", "id": 1}
    result = call_tool(ctx, **args)
    if action == "list":
        assert result == {"ok": True, "items": [item], "durability_warning": WARNING}
    else:
        assert result == {"ok": True, "id": 1, "durability_warning": WARNING}


# --- failures before the rename stay ok=false ---------------------------------------


def test_unsynced_publication_without_an_ok_result_is_never_a_success(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)

    def unsynced(state, key, value):
        raise tick._UnsyncedPublication("synthetic publication failure")

    monkeypatch.setattr(tick, "_set_state_key", unsynced)
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result == {"ok": False,
                      "error": "tick ledger unavailable: synthetic publication failure"}


def test_file_fsync_failure_before_rename_stays_ok_false(env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    _faulter(monkeypatch, file_call=2)  # ledger save; the counter write is #1
    result = call_tool(ctx, action="add", kind="open", text="never saved")
    assert result["ok"] is False
    assert "durability_warning" not in result
    assert "synthetic file fsync failure" in result["error"]
    doc = _doc(state.path)
    assert "s:s1" not in doc, "the rename happened before a pre-rename failure"
    assert doc["ids:next"] == 2


def test_os_replace_failure_before_rename_stays_ok_false(env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    real = os.replace
    calls = []

    def failing(src, dst):
        calls.append(pathlib.Path(dst))
        if len(calls) == 2:  # counter write first, ledger save second
            raise OSError(errno.EIO, "synthetic replace failure")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", failing)
    result = call_tool(ctx, action="add", kind="open", text="never saved")
    assert result["ok"] is False
    assert "durability_warning" not in result
    assert "synthetic replace failure" in result["error"]
    assert "s:s1" not in _doc(state.path)


def test_quota_failure_before_rename_stays_ok_false(env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    monkeypatch.setattr(tick, "SHARED_STATE_QUOTA_BYTES", 20)
    result = call_tool(ctx, action="add", kind="open", text="much too large for quota")
    assert result["ok"] is False
    assert "durability_warning" not in result
    assert "quota" in result["error"]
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


def test_lock_close_failure_after_rename_acknowledges_the_published_add(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    handles = _close_failing_lock(monkeypatch, tmp_path, call=2)  # ledger writer lock
    result = _caller_add(ctx, "lock close after rename")
    assert result == {"ok": True, "id": 1}
    assert len(handles) == 2, handles
    assert _texts(state.path).count("lock close after rename") == 1


def test_lock_close_failure_with_dir_fsync_failure_keeps_the_warning(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    _faulter(monkeypatch, dir_call=2)
    _close_failing_lock(monkeypatch, tmp_path, call=2)
    result = _caller_add(ctx, "close and sync failure")
    assert result == {"ok": True, "id": 1, "durability_warning": WARNING}
    assert _texts(state.path).count("close and sync failure") == 1


def test_files_mode_lock_close_failure_after_save_acknowledges_the_add(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = DirState(tmp_path / "plugin-data")
    tick.register(ctx)
    lock_dir = pathlib.Path(ctx.state.data_dir) / "locks"
    _close_failing_lock(monkeypatch, lock_dir, call=2)  # session lock, after ids lock
    result = _caller_add(ctx, "files lock close")
    assert result == {"ok": True, "id": 1}
    items = _ledger(ctx).files.get("s:s1")["items"]
    assert [i["text"] for i in items].count("files lock close") == 1


def test_lock_close_failure_does_not_replace_an_error_in_flight(tmp_path, monkeypatch):
    lock = tmp_path / ".state.json.lock"
    _close_failing_lock(monkeypatch, tmp_path, call=1)
    with pytest.raises(ValueError, match="original failure"):
        with tick._bounded("tick:test-original-error", lock):
            raise ValueError("original failure")


@pytest.mark.parametrize("dir_fsync_fails", [False, True], ids=["synced", "unsynced"])
def test_unlink_failure_after_replace_never_turns_success_into_failure(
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
        if len(replaces) == 2:  # ledger save; the counter write is first
            armed.append(True)
        return result

    def unlinking(target, *args, **kwargs):
        if armed and str(target).endswith(".tmp"):
            armed.clear()
            raise PermissionError(errno.EACCES, "synthetic unlink failure", str(target))
        return real_unlink(target, *args, **kwargs)

    if dir_fsync_fails:
        _faulter(monkeypatch, dir_call=2)
    monkeypatch.setattr(os, "replace", replacing)
    monkeypatch.setattr(os, "unlink", unlinking)
    result = _caller_add(ctx, "unlink after replace")
    expected = {"ok": True, "id": 1}
    if dir_fsync_fails:
        expected["durability_warning"] = WARNING
    assert result == expected
    assert _texts(state.path).count("unlink after replace") == 1


def test_ledger_replace_failure_with_failing_cleanup_keeps_original_error(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    real_replace, real_unlink = os.replace, os.unlink
    calls = []
    armed = []

    def replacing(src, dst):
        calls.append(dst)
        if len(calls) == 2:  # ledger save; the counter write is first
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
    result = call_tool(ctx, action="add", kind="open", text="replace before rename")
    assert result["ok"] is False
    assert "durability_warning" not in result
    assert "synthetic replace failure" in result["error"]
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


# --- round 3: a lock-release diagnostic cannot raise, counter sync errors propagate ---


class _RaisingDebugHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.seen = []

    def emit(self, record):
        self.seen.append(record.getMessage())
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
def test_lock_close_failure_never_logs_even_when_a_debug_handler_raises(
        env, tmp_path, monkeypatch, dir_fsync_fails):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    if dir_fsync_fails:
        _faulter(monkeypatch, dir_call=2)
    _close_failing_lock(monkeypatch, tmp_path, call=2)  # ledger writer lock
    with _raising_debug_logging(tick.logger) as handler:
        result = _caller_add(ctx, "close with raising debug handler")
    expected = {"ok": True, "id": 1}
    if dir_fsync_fails:
        expected["durability_warning"] = WARNING
    assert result == expected
    assert handler.seen == []
    assert _texts(state.path).count("close with raising debug handler") == 1


def test_counter_dir_fsync_failure_reports_failure_and_retry_stores_one_item(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    counts = _faulter(monkeypatch, dir_call=1)  # the id counter write
    first = call_tool(ctx, action="add", kind="open", text="counter sync item")
    assert first["ok"] is False
    assert "durability_warning" not in first
    assert "synthetic directory fsync failure" in first["error"]
    assert "s:s1" not in _doc(state.path)
    assert _doc(state.path)["ids:next"] == 2
    retry = call_tool(ctx, action="add", kind="open", text="counter sync item")
    assert retry == {"ok": True, "id": 2}
    assert counts["dir"] == 3  # failed counter write, then retry counter and save
    items = _doc(state.path)["s:s1"]["items"]
    assert [(i["id"], i["text"]) for i in items] == [(2, "counter sync item")]


def test_counter_dir_fsync_failure_then_state_retargeted_never_reuses_an_id(
        env, tmp_path, monkeypatch):
    ctx, _ = env()
    old_target = tmp_path / "old-state.json"
    old_target.write_text("{}", encoding="utf-8")
    new_target = tmp_path / "new-state.json"
    new_target.write_text(json.dumps({"ids:next": 1, "ids:seeded": True}),
                          encoding="utf-8")
    link = tmp_path / "state.json"
    link.symlink_to(old_target)
    ctx.state = FileState(link)
    tick.register(ctx)
    real = os.fsync
    counts = {"dir": 0}

    def faulty(fd):
        kind = "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
        if kind == "dir":
            counts["dir"] += 1
            if counts["dir"] == 1:  # the id counter write
                staged = tmp_path / ".state.retarget.tmp"
                staged.symlink_to(new_target)
                os.replace(staged, link)
                raise OSError(errno.EIO, "synthetic directory fsync failure")
        return real(fd)

    monkeypatch.setattr(os, "fsync", faulty)
    first = call_tool(ctx, action="add", kind="open", text="retargeted item")
    assert first["ok"] is False
    assert "durability_warning" not in first
    assert "synthetic directory fsync failure" in first["error"]
    assert "s:s1" not in _doc(new_target)
    second = call_tool(ctx, action="add", kind="open", text="retargeted item")
    third = call_tool(ctx, action="add", kind="open", text="second item")
    assert second == {"ok": True, "id": 1}
    assert third == {"ok": True, "id": 2}
    items = _doc(new_target)["s:s1"]["items"]
    assert [(i["id"], i["text"]) for i in items] == [
        (1, "retargeted item"), (2, "second item")]


# --- per-session files mode ---------------------------------------------------------


def test_files_mode_saves_unsynced_and_adds_no_warning(env, tmp_path, monkeypatch):
    ctx, _ = env()
    ctx.state = DirState(tmp_path / "plugin-data")
    tick.register(ctx)
    counts = _faulter(monkeypatch, all_dirs=True, all_files=True)
    result = call_tool(ctx, action="add", kind="open", text="files mode item")
    assert result == {"ok": True, "id": 1}
    assert counts == {"file": 0, "dir": 0}
    items = _ledger(ctx).files.get("s:s1")["items"]
    assert [i["text"] for i in items] == ["files mode item"]
