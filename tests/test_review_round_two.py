"""R1: shared-state writers preserve host JSON values and require a real flock."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from test_read_or_refuse import _ITEM
from test_tick import T0, DirState, FileState, _ledger, _rec, call_tool, tick, turn
from tick_under_test import migration


@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
@pytest.mark.parametrize("writer", ["session", "session-surrogate", "gc", "add", "add-seeded", "compact"])
@pytest.mark.parametrize("client_mode", ["escaped", "utf8", "duplicate"])
def test_shared_writer_preserves_client_values(env, tmp_path, sid, writer, client_mode):
    ctx, clock = env()
    state = ctx.state = (DirState(tmp_path) if writer == "compact"
                         else FileState(tmp_path / "state.json"))
    key = tick._key(sid)
    client = {"client:foreign": {"string": "café 🐈\ud800" if client_mode == "escaped" else "café 🐈",
                                 "flags": [True, 1, 1.0, -0.0, 1e-30]}}
    # The escaped fixture is already in the host's ASCII-fallback encoding.
    # The whole-store writer now emits the host fe007ba1 format: indent=2, raw
    # UTF-8 for ordinary text and an escape for each lone surrogate.
    ascii_client = client_mode == "escaped"
    session = writer.startswith("session")
    adding = writer.startswith("add")
    items = [] if adding else [_ITEM]
    if writer == "session-surrogate":
        items = [{**_ITEM, "text": "\udfff"}]
    store = {key: _rec(T0 - 40 * 86400 if writer == "gc" else T0,
                       items=items),
             **client, "client:device": None}
    if writer == "add-seeded":
        store.update({"ids:next": 4, "ids:seeded": True})
    raw = json.dumps(store, ensure_ascii=ascii_client).replace("\udfff", "\\udfff").encode()
    if client_mode == "duplicate":
        raw = raw[:-1] + b', "client:foreign": null}'
    state.path.write_bytes(raw)
    plugin = ctx.hooks["pre_llm_call"].__self__

    if writer == "compact":
        # Stage migration separately so the test reaches compaction even when
        # its locked reparse must refuse. The destination is a faithful copy.
        ledger = tick.Tick(ctx).ledger
        if client_mode == "duplicate":
            ledger.files.set(key, store[key])
            tick._write_json(ledger.files.dir / migration.MIGRATED, {"at": T0})
            with pytest.raises(ValueError, match="duplicate JSON key"):
                ledger.migration.compact()
        else:
            assert ledger.migration.run() == 1
            assert ledger.files.get(key)["items"] == [_ITEM]
            try:
                ledger.migration.compact()
            except UnicodeEncodeError:
                pytest.fail("compaction could not save a verified removal", pytrace=False)
    elif session:
        turn(ctx, sid=sid)
    elif writer == "gc":
        plugin._gc()
    else:
        result = call_tool(ctx, sid=sid, action="add", kind="open", text="new")
        if client_mode == "duplicate":
            assert not result["ok"] and "duplicate JSON key" in result["error"]
        else:
            allocated = 4 if writer == "add-seeded" else 1
            assert result == {"ok": True, "id": allocated}, (
                "fallback allocation could not save next ID and seed marker")

    stored = state.path.read_bytes()
    if client_mode == "duplicate":
        assert stored == raw, "whole-store writer rewrote an ambiguous client member"
        return
    disk = json.loads(stored)
    if session:
        assert disk[key]["items"] == items
        assert disk[key]["last"] == clock.t
    elif writer == "gc":
        assert key not in disk, "fallback GC did not retire the expired ledger"
    elif adding:
        assert disk["ids:next"] == allocated + 1 and disk["ids:seeded"] is True
        assert disk[key]["items"] == [{"id": allocated, "kind": "open", "text": "new", "t": T0}]
    else:
        assert key not in disk, "compaction did not remove the verified legacy copy"
        assert (ledger.files.dir / migration.LEGACY_COMPACTED).is_file()
    stored_text = stored.decode("utf-8")
    assert "\n  \"client:foreign\"" in stored_text, (
        "whole-store writer is not in host indent=2 format"
    )
    assert "café 🐈" in stored_text
    assert "\\u00e9" not in stored_text
    if ascii_client:
        assert "\\ud800" in stored_text
        assert not any(0xD800 <= ord(ch) <= 0xDFFF for ch in stored_text)
    assert {k: v for k, v in disk.items() if k.startswith("client:")} == {
        **client, "client:device": None}


@pytest.mark.parametrize("sid", ["plain", "raw/path"], ids=["s", "h"])
def test_compaction_removes_verified_surrogate_source(env, tmp_path, sid):
    ctx, _ = env()
    state = ctx.state = DirState(tmp_path)
    key = tick._key(sid)
    parent = _rec(T0, items=[{**_ITEM, "text": "\ud800"}])
    other = _rec(T0, items=[_ITEM])
    state.path.write_text(json.dumps({key: parent, "s:other": other}))
    tick.register(ctx)
    files = _ledger(ctx).files
    assert files.get(key) == parent, "migration failed to copy surrogate-bearing record"
    assert files.get("s:other") == other
    # ensure_ascii=True verifies the surrogate-bearing copy, so compaction
    # removes the verified source from the shared store.
    assert state._all() == {}
    assert (files.dir / migration.LEGACY_COMPACTED).is_file()


# -ISB starts without site or inherited search paths. The parent process owns
# the real lock; the missing case faults only Tick's own fcntl import.
_LOCK_CHILD = r'''
import errno
import importlib.util
import pathlib
import sys

assert sys.platform != "win32"
root, path = map(pathlib.Path, sys.argv[1:3])
mode = sys.argv[3]
if mode == "missing":
    sys.modules["fcntl"] = None
spec = importlib.util.spec_from_file_location("tick_child", root / "__init__.py",
                                              submodule_search_locations=[str(root)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
from tick_child.migration import locked_store

# The intentional in-process-only lock remains usable under the same fault.
with plugin._bounded("thread-only", None, wait=0):
    pass
if mode == "unsupported":
    import fcntl
    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "synthetic unsupported flock")
    fcntl.flock = unsupported
try:
    with locked_store(path, wait=0) as store:
        store["ids:next"] = 2
        plugin._write_json(path, store, sync=True)
except Exception as exc:
    print(type(exc).__name__ + ": " + str(exc))
else:
    print("wrote")
if mode == "missing":
    assert sys.modules.get("fcntl") is None
'''


@pytest.mark.parametrize("mode", ["missing", "unsupported", "contention"])
def test_shared_writer_lock_refuses_without_flock(tmp_path, mode):
    if os.name != "posix":
        return  # The non-POSIX refusal is outside this POSIX process probe.
    import fcntl

    path = FileState(tmp_path / "state.json").path
    # An ASCII payload isolates the lock fault from the serializer fault.
    before = b'{"client:foreign": "valid"}'
    path.write_bytes(before)
    with migration.state_lock_path(path).open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        child = subprocess.run(
            [sys.executable, "-ISB", "-c", _LOCK_CHILD,
             str(Path(tick.__file__).resolve().parent), str(path), mode],
            capture_output=True, text=True, timeout=10, check=True,
        )
        assert path.read_bytes() == before, "process without flock rewrote the shared ledger"
    if mode == "missing":
        assert child.stdout.startswith("ValueError: ") and "flock unavailable" in child.stdout
    elif mode == "contention":
        assert child.stdout.startswith("TimeoutError: ") and "busy" in child.stdout
    else:
        assert child.stdout.startswith("OSError: ") and "unsupported flock" in child.stdout
