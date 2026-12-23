"""One Tick writer for the host shared state store, bypassing PluginState.set.

Covers ruling 2026-12-19 (A): no Tick write to the shared state.json goes
through the host's strict-encoding setter, so a surrogate retained anywhere
in the store no longer blocks dashboard POST /client, /tz or tool tz.

The HostState stand-in below copies Hermes fe007ba1 hermes_cli/plugins_state.py
(PluginState.get/set, its sibling flock and its whole-store strict UTF-8 quota
encode) without importing or editing core. Evidence transcripts replay the same
scenarios against the archived real fe007ba1 module.
"""
from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import logging
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest
from test_tick import (
    T0,
    Clock,
    DirState,
    FakeCtx,
    FileState,
    _ledger,
    _rec,
    call_tool,
    tick,
    turn,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
migration = importlib.import_module("tick_under_test.migration")

SURROGATE = "\ud800"
LOW = "\udfff"
DAY = 86400
HOST_QUOTA = 10 * 1024 * 1024  # Hermes fe007ba1 plugins_state.py:150


def _api():
    pytest.importorskip("fastapi")
    spec = importlib.util.spec_from_file_location(
        "tick_plugin_api", ROOT / "dashboard" / "plugin_api.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tick_plugin_api"] = mod
    spec.loader.exec_module(mod)
    return mod


def _client(api, state):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    api._state = lambda: state
    app = fastapi.FastAPI()
    app.include_router(api.router)
    return TestClient(app, raise_server_exceptions=False)


class HostState:
    """Faithful stand-in for Hermes fe007ba1 PluginState on a file store."""

    quota_bytes = HOST_QUOTA

    def __init__(self, root):
        root = pathlib.Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.data_dir = root
        self.path = root / "state.json"
        self.sets = 0
        self.gets = 0
        self._thread_lock = threading.RLock()

    @contextlib.contextmanager
    def _locked(self):
        lock_path = self.path.with_name(f".{self.path.name}.lock")
        with self._thread_lock:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with open(lock_path, "a+b") as handle:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self):
        try:
            with open(self.path, encoding="utf-8-sig") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot parse plugin state {self.path}: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Cannot parse plugin state {self.path}: root must be an object")
        return data

    def get(self, key, default=None):
        self.gets += 1
        with self._locked():
            return self._read_unlocked().get(key, default)

    def _write_unlocked(self, data):
        payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        fd, temp = tempfile.mkstemp(prefix=f".{self.path.stem}_", suffix=".tmp",
                                    dir=str(self.path.parent))
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temp)
            raise

    def set(self, key, value):
        self.sets += 1
        with self._locked():
            data = self._read_unlocked()
            data[key] = value
            try:
                encoded = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Plugin state value for {key!r} is not JSON-serializable") from exc
            if len(encoded) > self.quota_bytes:
                raise ValueError(
                    f"Plugin state quota exceeded: {len(encoded)} bytes is greater "
                    f"than the {self.quota_bytes}-byte per-plugin quota"
                )
            self._write_unlocked(data)

    def pathless(self):
        return SimpleNamespace(path=self.path, get=self.get, set=self.set)


def _canon(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _wire(obj):
    """The bytes our writer emits: host indent=2 raw UTF-8, lone surrogates escaped."""
    return json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8", "backslashreplace")


def _seed_case(root, files, case):
    key = tick._key("parent")
    def high(text):
        return text + SURROGATE
    target = None
    if case == "expired-mixed":
        legacy = {
            key: _rec(T0 - 31 * DAY, compacted=True, items=[
                {"id": 1, "kind": "open", "text": high("old"), "t": T0 - 31 * DAY}]),
            "s:live": _rec(T0, items=[{"id": 2, "kind": "open", "text": "live", "t": T0}]),
        }
    elif case == "divergent":
        legacy = {
            key: _rec(T0, compacted=True, items=[
                {"id": 1, "kind": "open", "text": high("legacy"), "t": T0}]),
        }
        target = _rec(T0, compacted=True, items=[
            {"id": 1, "kind": "open", "text": "newer", "t": T0}])
    elif case == "foreign":
        legacy = {"client:foreign": {
            "string": "café 🐈" + SURROGATE,
            "flags": [True, 1, 1.0, -0.0, 1e-30],
        }}
    elif case == "foreign-key":
        legacy = {"client:extra": {"k" + LOW: 1}}
    elif case == "device":
        legacy = {"client:device": {"tz": "UTC", "source": "abc" + SURROGATE, "seen": T0}}
    elif case == "override":
        legacy = {"client:override": {
            "tz": "UTC", "until": None, "name" + LOW: ["x" + SURROGATE],
        }}
    elif case == "both":
        legacy = {
            "client:device": {"tz": "UTC", "source": "abc" + SURROGATE, "seen": T0},
            "client:override": {"tz": "UTC", "until": None, "name" + LOW: ["x" + SURROGATE]},
        }
    else:  # pragma: no cover
        raise AssertionError(case)
    if files and target is not None:
        tick.SessionFiles(root).set(key, target)
    return legacy, target


@pytest.mark.parametrize("files", [True, False], ids=["files", "no-files"])
@pytest.mark.parametrize("case", [
    "expired-mixed", "divergent", "foreign", "foreign-key", "device", "override", "both",
])
def test_retained_surrogates_no_longer_block_dashboard_or_tz_writes(
    monkeypatch, tmp_path, files, case,
):
    state = HostState(tmp_path / "plugin-data")
    legacy, target = _seed_case(state.data_dir, files, case)
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_bytes(json.dumps(legacy, ensure_ascii=True).encode("utf-8"))
    recorded = state if files else state.pathless()
    ctx = FakeCtx({"timezone": "UTC", "observe": ["*"], "observation_details": True, "ledger": True})
    ctx.state = recorded
    monkeypatch.setattr(tick, "_now", lambda: T0)
    assert tick.register(ctx) is None
    key = tick._key("parent")
    if files:
        ledger_files = _ledger(ctx).files
        assert ledger_files is not None
        if case == "expired-mixed":
            assert ledger_files.get("s:live") == legacy["s:live"]
            assert "s:live" not in json.loads(state.path.read_text())
            assert ledger_files.get(key) is None
        elif case == "divergent":
            assert ledger_files.get(key) == target
            assert not migration._verified_copy(ledger_files.path(key), key, legacy[key])
    before = json.loads(state.path.read_text(encoding="utf-8"))
    retained = {k: v for k, v in before.items()
                if k not in ("client:device", "client:override")}

    api = _api()
    client = _client(api, recorded)
    response = client.post("/client", json={"timezone": "UTC", "source": "desktop"})
    assert response.status_code == 200, response.text
    after_post = json.loads(state.path.read_text(encoding="utf-8"))
    assert after_post["client:device"]["source"] == "desktop"
    assert after_post["client:device"]["tz"] == "UTC"
    for k, v in retained.items():
        assert k in after_post and _canon(after_post[k]) == _canon(v), k

    out = ctx.commands["tz"]("UTC")
    out.encode("utf-8")
    assert "unavailable" not in out
    after_command = json.loads(state.path.read_text(encoding="utf-8"))
    assert after_command["client:override"]["tz"] == "UTC"
    for k, v in retained.items():
        assert k in after_command and _canon(after_command[k]) == _canon(v), k

    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result["ok"] is True, result
    after_tool = json.loads(state.path.read_text(encoding="utf-8"))
    assert after_tool["client:override"]["tz"] == "Asia/Tokyo"
    for k, v in retained.items():
        assert k in after_tool and _canon(after_tool[k]) == _canon(v), k

    cleared = ctx.commands["tz"]("home")
    cleared.encode("utf-8")
    assert "unavailable" not in cleared
    after_clear = json.loads(state.path.read_text(encoding="utf-8"))
    assert "client:override" not in after_clear
    for k, v in retained.items():
        assert k in after_clear and _canon(after_clear[k]) == _canon(v), k


def test_shared_writer_lock_uses_the_host_sibling_lock(tmp_path):
    path = tmp_path / "state.json"
    assert migration.state_lock_path(path) == tmp_path / ".state.json.lock"
    state = HostState(tmp_path)
    with state._locked():
        with pytest.raises(TimeoutError) as err:
            migration.write_shared_state(path, "client:override", {"tz": "UTC"}, wait=0)
        assert ".state.json.lock" in str(err.value) and "busy" in str(err.value)
    migration.write_shared_state(path, "client:override", {"tz": "UTC"}, wait=0)
    assert json.loads(path.read_text(encoding="utf-8"))["client:override"] == {"tz": "UTC"}


def test_host_get_reads_every_key_equal_including_surrogates(tmp_path):
    path = tmp_path / "state.json"
    seed = {
        "client:foreign": {"text": "café 🐈" + SURROGATE, "key" + LOW: [1, True, 1.0]},
        "client:device": {"tz": "UTC", "seen": T0, "source": "abc" + SURROGATE},
    }
    path.write_bytes(json.dumps(seed, ensure_ascii=True).encode("utf-8"))
    migration.write_shared_state(path, "client:override", {
        "tz": "Asia/Tokyo", "set": T0, "until": None, "label": "x" + LOW,
    })
    state = HostState(tmp_path)
    assert state.get("client:foreign") == seed["client:foreign"]
    assert state.get("client:device") == seed["client:device"]
    assert state.get("client:override") == {
        "tz": "Asia/Tokyo", "set": T0, "until": None, "label": "x" + LOW,
    }


def test_real_host_get_reads_tick_writer_output_when_importable(tmp_path, monkeypatch):
    try:
        from hermes_cli.plugins_state import PluginState
    except (ImportError, ModuleNotFoundError):
        return  # No Hermes host on this interpreter; the stand-in above pins the shape.
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    state = PluginState("tick")
    state.path.parent.mkdir(parents=True, exist_ok=True)
    seed = {"client:foreign": {"text": "a" + SURROGATE, "key" + LOW: [True, 1.0]}}
    state.path.write_bytes(json.dumps(seed, ensure_ascii=True).encode("utf-8"))
    migration.write_shared_state(state.path, "client:override", {
        "tz": "Asia/Tokyo", "set": T0, "until": None, "label": "x" + SURROGATE,
    })
    for key in ("client:foreign", "client:override"):
        assert state.get(key) == (seed | {
            "client:override": {
                "tz": "Asia/Tokyo", "set": T0, "until": None, "label": "x" + SURROGATE,
            }
        })[key]


@pytest.mark.parametrize("files", [True, False], ids=["files", "no-files"])
@pytest.mark.parametrize("payload", [
    b'{"client:foreign": 1, "client:foreign": 2}',
    b'{"client:foreign": 1.0e2}',
    b'[]',
    b'{"client:foreign": "\xff"}',
], ids=["duplicate-key", "number-spelling", "non-object", "invalid-utf8"])
def test_ambiguous_store_refuses_every_write_without_mutation(
    monkeypatch, tmp_path, files, payload,
):
    state = HostState(tmp_path / "plugin-data")
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_bytes(payload)
    recorded = state if files else state.pathless()
    ctx = FakeCtx({"timezone": "UTC"})
    ctx.state = recorded
    monkeypatch.setattr(tick, "_now", lambda: T0)
    assert tick.register(ctx) is None

    before = state.path.read_bytes()
    inode = state.path.stat().st_ino
    api = _api()
    client = _client(api, recorded)
    response = client.post("/client", json={"timezone": "UTC", "source": "desktop"})
    assert response.status_code == 500
    assert state.path.read_bytes() == before and state.path.stat().st_ino == inode
    out = ctx.commands["tz"]("UTC")
    out.encode("utf-8")
    assert "unavailable" in out
    assert state.path.read_bytes() == before and state.path.stat().st_ino == inode
    out = ctx.commands["tz"]("home")
    out.encode("utf-8")
    assert "unavailable" in out
    assert state.path.read_bytes() == before and state.path.stat().st_ino == inode
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result["ok"] is False
    assert state.path.read_bytes() == before and state.path.stat().st_ino == inode


@pytest.mark.parametrize("files", [True, False], ids=["files", "no-files"])
def test_unreadable_directory_store_refuses_writes_without_mutation(
    monkeypatch, tmp_path, files,
):
    state = HostState(tmp_path / "plugin-data")
    state.path.mkdir(parents=True, exist_ok=True)
    recorded = state if files else SimpleNamespace(
        path=state.path,
        get=lambda key, default=None: (_ for _ in ()).throw(IsADirectoryError(str(state.path))),
        set=state.set,
    )
    ctx = FakeCtx({"timezone": "UTC"})
    ctx.state = recorded
    monkeypatch.setattr(tick, "_now", lambda: T0)
    assert tick.register(ctx) is None
    inode = state.path.stat().st_ino
    api = _api()
    client = _client(api, recorded)
    assert client.post("/client", json={"timezone": "UTC", "source": "desktop"}).status_code == 500
    assert "unavailable" in ctx.commands["tz"]("UTC")
    assert call_tool(ctx, action="tz", zone="Asia/Tokyo")["ok"] is False
    assert state.path.is_dir() and state.path.stat().st_ino == inode


def test_writer_enforces_quota_and_names_each_error_cause(tmp_path):
    path = tmp_path / "state.json"
    migration.write_shared_state(path, "client:foreign", "é" * 10)
    before = path.read_bytes()
    inode = path.stat().st_ino
    expected = {"client:foreign": "é" * 10, "client:override": {"tz": "UTC"}}
    encoded = _wire(expected)
    migration.write_shared_state(path, "client:override", {"tz": "UTC"}, quota=len(encoded))
    assert path.read_bytes() == encoded
    before = path.read_bytes()
    inode = path.stat().st_ino
    with pytest.raises(ValueError, match="quota") as err:
        migration.write_shared_state(path, "client:override", {"tz": "Asia/Tokyo"}, quota=10)
    assert before == path.read_bytes() and inode == path.stat().st_ino
    assert "quota" in str(err.value)
    with pytest.raises(ValueError, match="encoding") as err:
        migration.write_shared_state(path, "client:override", {1, 2})
    assert "not JSON-serializable" not in str(err.value)
    assert before == path.read_bytes() and inode == path.stat().st_ino
    assert "encoding" in str(err.value)


def test_tool_tz_refuses_when_written_store_exceeds_host_quota(env, tmp_path):
    ctx, _ = env()
    state = ctx.state = HostState(tmp_path)
    overhead = {
        "client:foreign": {"blob": "", "retained": SURROGATE},
        "client:override": {"tz": "Asia/Tokyo", "set": T0, "until": None},
    }
    base = {"client:foreign": {"blob": "", "retained": SURROGATE}}
    added = len(_wire(overhead)) - len(_wire(base))
    base_len = len(_wire(base))
    size = HOST_QUOTA + 1 - added - base_len
    assert size > 0
    seed = {"client:foreign": {"blob": "x" * size, "retained": SURROGATE}}
    assert len(_wire(seed)) <= HOST_QUOTA
    assert len(_wire({**seed, "client:override": overhead["client:override"]})) == HOST_QUOTA + 1
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_bytes(_wire(seed))
    before = state.path.read_bytes()
    inode = state.path.stat().st_ino
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result["ok"] is False and "quota" in result["error"]
    assert state.path.read_bytes() == before and state.path.stat().st_ino == inode


def test_writer_replaces_existing_key_and_deletes_none(tmp_path):
    path = tmp_path / "state.json"
    migration.write_shared_state(path, "client:device", {"tz": "UTC"})
    migration.write_shared_state(path, "client:device", {"tz": "Asia/Tokyo"})
    migration.write_shared_state(path, "client:override", {"tz": "UTC"})
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "client:device": {"tz": "Asia/Tokyo"}, "client:override": {"tz": "UTC"}}
    migration.write_shared_state(path, "client:override", None)
    assert json.loads(path.read_text(encoding="utf-8")) == {"client:device": {"tz": "Asia/Tokyo"}}


def _dashboard_parity_case(api, path, seed, actions, **kw):
    payload = json.dumps(seed, ensure_ascii=True).encode("utf-8")
    path.write_bytes(payload)
    for key, value in actions:
        migration.write_shared_state(path, key, value, **kw)
    agent_bytes = path.read_bytes()
    path.write_bytes(payload)
    for key, value in actions:
        api._write_shared_state(path, key, value, **kw)
    return agent_bytes, path.read_bytes()


def test_dashboard_writer_is_byte_and_error_identical_to_agent_writer(tmp_path):
    api = _api()
    seed = {"client:foreign": {
        "text": "café 🐈" + SURROGATE, "key" + LOW: [True, 1, 1.0, -0.0],
    }}
    actions = [
        ("client:device", {"tz": "UTC", "seen": T0, "source": "desktop"}),
        ("client:override", {"tz": "Asia/Tokyo", "until": None, "label": "x" + LOW}),
        ("client:override", None),
        ("client:device", {"tz": "Europe/Paris", "seen": T0, "source": "café"}),
    ]
    agent_bytes, dashboard_bytes = _dashboard_parity_case(api, tmp_path / "a.json", seed, actions)
    assert agent_bytes == dashboard_bytes
    assert json.loads(agent_bytes.decode("utf-8"))["client:device"]["tz"] == "Europe/Paris"
    assert "client:override" not in json.loads(agent_bytes.decode("utf-8"))

    bad_inputs = [
        b'{"a": 1, "a": 2}',
        b'{"a": 1.0e2}',
        b'[]',
        b'{"a": "\xff"}',
    ]
    for idx, raw in enumerate(bad_inputs):
        path = tmp_path / f"bad-{idx}.json"
        for writer in (migration.write_shared_state, api._write_shared_state):
            path.write_bytes(raw)
            with pytest.raises(Exception) as err:
                writer(path, "client:override", {"tz": "UTC"})
            if writer is migration.write_shared_state:
                first = err.value
            else:
                assert type(err.value) is type(first), (idx, err.value, first)
                assert str(err.value) == str(first), (idx, err.value, first)

    for name, value, kw in [
        ("encoding", {1, 2}, {}),
        ("quota", {"tz": "UTC"}, {"quota": 5}),
    ]:
        path = tmp_path / f"{name}.json"
        path.write_bytes(b"{}")
        errors = []
        for writer in (migration.write_shared_state, api._write_shared_state):
            with pytest.raises(Exception) as err:
                writer(path, "client:override", value, **kw)
            errors.append((type(err.value), str(err.value)))
        assert errors[0] == errors[1], (name, errors)

    locked = tmp_path / "locked.json"
    locked.write_bytes(b"{}")
    lock_path = locked.with_name(f".{locked.name}.lock")
    import fcntl

    with open(lock_path, "a+b") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX)
        errors = []
        for writer in (migration.write_shared_state, api._write_shared_state):
            with pytest.raises(Exception) as err:
                writer(locked, "client:override", {"tz": "UTC"}, wait=0)
            errors.append((type(err.value), str(err.value)))
        assert errors[0] == errors[1], errors
        assert locked.read_bytes() == b"{}"


def _interleave_child(root, path, role):
    if role == "tick":
        code = r'''
import importlib.util, pathlib, sys
root, path = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
spec = importlib.util.spec_from_file_location(
    "tick_under_test", root / "__init__.py", submodule_search_locations=[str(root)])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
from tick_under_test.migration import write_shared_state
for i in range(150):
    write_shared_state(path, "client:override",
                       {"tz": "Zone%d" % i, "set": float(i), "until": None})
'''
    else:
        code = r'''
import contextlib, fcntl, json, os, pathlib, sys, tempfile
path = pathlib.Path(sys.argv[2])
lock_path = path.with_name("." + path.name + ".lock")
for i in range(150):
    with open(lock_path, "a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
            data["client:device"] = {"tz": "UTC", "seen": float(i), "source": "desktop"}
            payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            fd, temp = tempfile.mkstemp(prefix=".state_", suffix=".tmp", dir=str(path.parent))
            try:
                os.fchmod(fd, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(payload); fh.flush(); os.fsync(fh.fileno())
                os.replace(temp, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(temp)
                raise
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
'''
    return subprocess.Popen(
        [sys.executable, "-c", code, str(root), str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def test_cross_process_interleaving_with_host_set_loses_no_updates(tmp_path):
    if os.name != "posix":
        return
    path = tmp_path / "state.json"
    path.write_bytes(b"{}")
    procs = [_interleave_child(ROOT, path, "tick"), _interleave_child(ROOT, path, "host")]
    for proc in procs:
        out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, (out, err)
    final = json.loads(path.read_text(encoding="utf-8"))
    assert final["client:override"]["tz"] == "Zone149"
    assert final["client:device"]["seen"] == 149.0


def test_host_contract_pins(tmp_path):
    assert migration.SHARED_STATE_QUOTA_BYTES == HOST_QUOTA
    path = tmp_path / "state.json"
    assert migration.state_lock_path(path).name == ".state.json.lock"
    migration.write_shared_state(path, "client:device", {"tz": "UTC", "label": "x" + SURROGATE})
    raw = path.read_bytes()
    raw.decode("utf-8")
    assert b"\\ud800" in raw
    with open(path, encoding="utf-8-sig") as handle:
        parsed = json.load(handle)
    assert parsed == {"client:device": {"tz": "UTC", "label": "x" + SURROGATE}}
    if importlib.util.find_spec("hermes_cli") is not None:
        try:
            from hermes_cli.plugins_state import PluginState
        except (ImportError, ModuleNotFoundError):
            return
        assert PluginState("tick").quota_bytes == migration.SHARED_STATE_QUOTA_BYTES


def test_shared_writer_uses_host_format_and_host_get_roundtrips_surrogates(tmp_path):
    path = tmp_path / "state.json"
    seed = {"client:foreign": {
        "emoji": "😀", "text": "café 🐈" + SURROGATE, "key" + LOW: ["x" + LOW],
    }}
    path.write_bytes(json.dumps(seed, ensure_ascii=True).encode("utf-8"))
    migration.write_shared_state(path, "client:override", {"tz": "Asia/Tokyo", "label": "é"})
    expected = {**seed, "client:override": {"tz": "Asia/Tokyo", "label": "é"}}
    raw = path.read_bytes()
    assert raw == _wire(expected)
    raw.decode("utf-8")
    assert "😀".encode() in raw and "café 🐈".encode() in raw
    assert b"\\ud800" in raw and b"\\udfff" in raw
    assert b"\\u00e9" not in raw
    state = HostState(tmp_path)
    assert state.get("client:foreign") == seed["client:foreign"]
    assert state.get("client:override") == expected["client:override"]


def test_shared_writer_accepts_3_6mb_utf8_store_within_host_quota(tmp_path):
    state = HostState(tmp_path / "plugin-data")
    state.path.parent.mkdir(parents=True, exist_ok=True)
    pad = "é" * 1_800_000
    state.path.write_bytes(_wire({"client:foreign": pad}))
    assert state.path.stat().st_size < HOST_QUOTA
    migration.write_shared_state(state.path, "client:override", {"tz": "UTC", "set": T0, "until": None})
    final = state.path.read_bytes()
    assert len(final) < HOST_QUOTA
    assert state.get("client:foreign") == pad
    assert state.get("client:override")["tz"] == "UTC"


def test_shared_writers_write_through_symlink_preserving_link_mode_and_owner(tmp_path, monkeypatch):
    api = _api()
    chown_calls = []
    real_chown = os.chown

    def spy_chown(p, uid, gid):
        chown_calls.append((pathlib.Path(p), uid, gid))
        return real_chown(p, uid, gid)

    monkeypatch.setattr(os, "chown", spy_chown)
    for writer in (migration.write_shared_state, api._write_shared_state):
        root = tmp_path / writer.__module__.replace(".", "_")
        root.mkdir()
        real_dir = root / "real"
        real_dir.mkdir()
        target = real_dir / "saved.json"
        target.write_text(json.dumps({"client:prior": "é", "client:host": 7},
                                     ensure_ascii=False), encoding="utf-8")
        target.chmod(0o640)
        link = root / "state.json"
        link.symlink_to(pathlib.Path("real") / "saved.json")
        owner = (target.stat().st_uid, target.stat().st_gid)
        old_inode = target.stat().st_ino
        chown_calls.clear()
        writer(link, "client:override", {"tz": "UTC"})
        assert link.is_symlink()
        assert target.stat().st_ino != old_inode
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert (target.stat().st_uid, target.stat().st_gid) == owner
        assert chown_calls and chown_calls[-1][1:] == owner
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data == {"client:prior": "é", "client:host": 7,
                        "client:override": {"tz": "UTC"}}
        assert (root / ".state.json.lock").exists()
        assert not (real_dir / ".state.json.lock").exists()


def test_fallback_shared_ledger_write_writes_through_symlink(env, tmp_path, monkeypatch):
    ctx, _ = env()
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    target = real_dir / "saved.json"
    target.write_bytes(_wire({"client:prior": "é", "client:host": 7}))
    link = tmp_path / "state.json"
    link.symlink_to(pathlib.Path("real") / "saved.json")
    state = ctx.state = FileState(tmp_path / "holder.json")
    state.path = link
    monkeypatch.setattr(tick, "_now", lambda: T0)
    tick.register(ctx)
    result = call_tool(ctx, action="add", kind="open", text="new")
    assert result["ok"] is True
    assert link.is_symlink()
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["client:host"] == 7
    assert data["client:prior"] == "é"
    assert data["s:s1"]["items"][0]["text"] == "new"
    assert (tmp_path / ".state.json.lock").exists()
    assert not (real_dir / ".state.json.lock").exists()


@pytest.mark.parametrize("op", ["tool-set", "tool-clear", "command-set", "command-clear"])
def test_time_zone_change_publishes_state_exactly_once(env, tmp_path, monkeypatch, op):
    zone = {"tz": "Asia/Tokyo", "set": T0, "until": None}
    seed = {"client:prior": "é"}
    if op.endswith("clear"):
        seed["client:override"] = zone
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    path = state.path
    path.write_bytes(_wire(seed))
    monkeypatch.setattr(tick, "_now", lambda: T0)
    tick.register(ctx)
    replaces = []
    real_replace = os.replace

    def counting(a, b):
        if pathlib.Path(b) == path:
            replaces.append(pathlib.Path(a).stat().st_size)
        return real_replace(a, b)

    monkeypatch.setattr(os, "replace", counting)
    if op == "tool-set":
        result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
        assert result["ok"] is True
        expected = {**seed, "client:override": zone}
    elif op == "tool-clear":
        result = call_tool(ctx, action="tz", zone="home")
        assert result["ok"] is True
        expected = {k: v for k, v in seed.items() if k != "client:override"}
    elif op == "command-set":
        out = ctx.commands["tz"]("Asia/Tokyo")
        out.encode("utf-8")
        assert "unavailable" not in out
        expected = {**seed, "client:override": zone}
    else:
        out = ctx.commands["tz"]("home")
        out.encode("utf-8")
        assert "unavailable" not in out
        expected = {k: v for k, v in seed.items() if k != "client:override"}
    assert len(replaces) == 1, replaces
    assert path.read_bytes() == _wire(expected)


def _fallback_state(env, tmp_path, monkeypatch, seed, limit):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    state.path.write_bytes(_wire(seed))
    monkeypatch.setattr(migration, "SHARED_STATE_QUOTA_BYTES", limit)
    monkeypatch.setattr(tick, "SHARED_STATE_QUOTA_BYTES", limit, raising=False)
    monkeypatch.setattr(tick, "_now", lambda: T0)
    tick.register(ctx)
    return ctx, state.path


def test_tool_tz_fallback_accepts_store_exactly_at_quota_in_one_publish(env, tmp_path, monkeypatch):
    zone = {"tz": "Asia/Tokyo", "set": T0, "until": None}
    limit = 500
    seed = {"client:prior": ""}
    base = _wire({**seed, "client:override": zone})
    seed["client:prior"] = "x" * (limit - len(base))
    assert len(_wire({**seed, "client:override": zone})) == limit
    assert len(_wire(seed)) < limit
    ctx, path = _fallback_state(env, tmp_path, monkeypatch, seed, limit)
    replaces = []
    real_replace = os.replace

    def counting(a, b):
        if pathlib.Path(b) == path:
            replaces.append(pathlib.Path(a).stat().st_size)
        return real_replace(a, b)

    monkeypatch.setattr(os, "replace", counting)
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result["ok"] is True
    final = path.read_bytes()
    assert final == _wire({**seed, "client:override": zone})
    assert len(final) == limit and len(replaces) == 1
    assert "s:s1" not in json.loads(final.decode("utf-8"))


def test_tool_tz_fallback_quota_refusal_leaves_bytes_and_inode_unchanged(env, tmp_path, monkeypatch):
    zone = {"tz": "Asia/Tokyo", "set": T0, "until": None}
    limit = 500
    seed = {"client:prior": ""}
    base = _wire({**seed, "client:override": zone})
    seed["client:prior"] = "x" * (limit + 1 - len(base))
    assert len(_wire({**seed, "client:override": zone})) == limit + 1
    ctx, path = _fallback_state(env, tmp_path, monkeypatch, seed, limit)
    before = path.read_bytes()
    inode = path.stat().st_ino
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert result["ok"] is False and "quota" in result["error"]
    assert path.read_bytes() == before and path.stat().st_ino == inode


def test_fallback_ledger_rewrite_never_moves_store_from_within_to_over_quota(
    env, tmp_path, monkeypatch,
):
    seed = {"client:prior": ""}
    ids = {**seed, "ids:next": 2, "ids:seeded": True}
    child = {"last": None, "obs": [], "items": [
        {"id": 1, "kind": "open", "text": "new", "t": T0}], "compacted": False, "touched": T0}
    after_ids_len = len(_wire(ids))
    final_len = len(_wire({**ids, "s:s1": child}))
    assert final_len > after_ids_len + 50
    limit = after_ids_len + 10
    ctx, path = _fallback_state(env, tmp_path, monkeypatch, seed, limit)
    result = call_tool(ctx, action="add", kind="open", text="new")
    assert result["ok"] is False and "quota" in result["error"]
    after = path.read_bytes()
    assert len(after) <= limit
    assert after == _wire(ids)
    assert "s:s1" not in json.loads(after.decode("utf-8"))


def test_fallback_add_refuses_without_publishing_when_first_write_exceeds_quota(
    env, tmp_path, monkeypatch,
):
    seed = {"client:prior": "x" * 10}
    ids = {**seed, "ids:next": 2, "ids:seeded": True}
    limit = len(_wire(ids)) - 1
    ctx, path = _fallback_state(env, tmp_path, monkeypatch, seed, limit)
    before = path.read_bytes()
    inode = path.stat().st_ino
    assert len(before) <= limit
    result = call_tool(ctx, action="add", kind="open", text="new")
    assert result["ok"] is False and "quota" in result["error"]
    assert path.read_bytes() == before and path.stat().st_ino == inode


def test_fallback_ledger_write_keeps_working_for_already_over_quota_store(
    env, tmp_path, monkeypatch,
):
    seed = {"client:prior": "x" * 400}
    limit = 100
    ctx, path = _fallback_state(env, tmp_path, monkeypatch, seed, limit)
    assert path.stat().st_size > limit
    result = call_tool(ctx, action="add", kind="open", text="over")
    assert result["ok"] is True
    data = json.loads(path.read_bytes().decode("utf-8"))
    assert data["s:s1"]["items"][0]["text"] == "over"
    assert len(path.read_bytes()) > limit


def test_tool_tz_has_no_second_lock_acquisition_after_commit(env, tmp_path, monkeypatch):
    """A host holder that takes the lock right after the override commits cannot
    turn the tool into ok=false after the commit (the old fallback double save)."""
    import fcntl

    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    path = state.path
    path.write_bytes(_wire({"client:prior": "a"}))
    monkeypatch.setattr(tick, "_now", lambda: T0)
    tick.register(ctx)
    monkeypatch.setattr(tick, "LOCK_WAIT_S", 0.05)
    lock_path = path.with_name(".state.json.lock")
    acquired = threading.Event()
    release = threading.Event()
    holders = []

    def hold():
        with open(lock_path, "a+b") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            acquired.set()
            assert release.wait(10)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    real_set = tick._set_state_key

    def publish_then_contend(state_obj, key, value):
        real_set(state_obj, key, value)
        holder = threading.Thread(target=hold, daemon=True)
        holder.start()
        holders.append(holder)
        assert acquired.wait(3)

    monkeypatch.setattr(tick, "_set_state_key", publish_then_contend)
    try:
        result = call_tool(ctx, action="tz", zone="Asia/Tokyo")
    finally:
        release.set()
        for holder in holders:
            holder.join(timeout=3)
    assert result["ok"] is True, result
    assert json.loads(path.read_text(encoding="utf-8"))["client:override"]["tz"] == "Asia/Tokyo"


@pytest.mark.parametrize("op", ["set", "clear"])
def test_per_session_tool_tz_commits_when_session_save_fails(env, tmp_path, monkeypatch, op):
    """Per-session tool tz must not report failure after the override publishes.

    A read-only sessions directory (0500) fails the session-file save. The time
    zone change is a shared-store commit and must succeed without that save.
    """
    zone = {"tz": "Asia/Tokyo", "set": T0, "until": None}
    ctx, _ = env()
    state = ctx.state = DirState(tmp_path / "plugin-data")
    path = state.path
    seed = {"client:override": zone} if op == "clear" else {}
    path.write_text(json.dumps(seed))
    monkeypatch.setattr(tick, "_now", lambda: T0)
    tick.register(ctx)
    files = _ledger(ctx).files
    assert files is not None

    def refuse(*args, **kwargs):
        raise PermissionError("simulated read-only sessions directory (0500)")

    monkeypatch.setattr(tick.SessionFiles, "set", refuse)
    result = call_tool(ctx, action="tz", zone="Asia/Tokyo" if op == "set" else "home")
    assert result["ok"] is True, result
    stored = json.loads(path.read_text(encoding="utf-8"))
    if op == "set":
        assert stored["client:override"] == zone
    else:
        assert "client:override" not in stored
    assert not files.path("s:s1").exists(), "tool tz must not require a session file"


def test_dashboard_lock_timeout_on_post_client_returns_503_without_writing(
    tmp_path, monkeypatch,
):
    import fcntl

    state = HostState(tmp_path / "plugin-data")
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_bytes(_wire({"client:prior": "é"}))
    before = state.path.read_bytes()
    inode = state.path.stat().st_ino
    api = _api()
    monkeypatch.setattr(api, "_SHARED_STATE_LOCK_WAIT_S", 0.05)
    client = _client(api, state)
    lock_path = state.path.with_name(".state.json.lock")
    with open(lock_path, "a+b") as owner:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX)
        response = client.post("/client", json={"timezone": "UTC", "source": "desktop"})
    assert response.status_code == 503, response.text
    detail = response.json()["detail"]
    assert "unavailable" in detail and ".state.json.lock" in detail
    assert state.path.read_bytes() == before and state.path.stat().st_ino == inode


def test_gc_debug_log_escapes_surrogate_key_and_error(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"timezone": "UTC"})
    ctx.state = DirState(tmp_path / "plugin-data")
    tick.register(ctx)
    files = _ledger(ctx).files
    doc = {"key": "s:odd" + SURROGATE, "record": _rec(T0 - 40 * DAY)}
    tick._write_json(files.path("s:unrelated"), doc)
    out = turn(ctx, sid="fresh")
    with caplog.at_level(logging.DEBUG, logger="tick_under_test"):
        ctx.hooks["pre_llm_call"].__self__._gc_at = 0.0
        out = turn(ctx, sid="fresh-2")
    out.encode("utf-8")
    messages = [r.getMessage() for r in caplog.records if "tick gc kept" in r.getMessage()]
    assert messages, [r.getMessage() for r in caplog.records]
    for message in messages:
        message.encode("utf-8")
        assert SURROGATE not in message


def test_migration_warning_escapes_surrogate_oserror_text(env, tmp_path, caplog, monkeypatch):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    key = tick._key("s1")
    ctx.state.path.write_text(json.dumps({key: _rec(T0)}), encoding="utf-8")

    def boom(self, k, rec):
        raise OSError("fixture " + SURROGATE)

    monkeypatch.setattr(tick.SessionFiles, "set", boom)
    with caplog.at_level(logging.WARNING, logger="tick_under_test.migration"):
        tick.register(ctx)
    messages = [r.getMessage() for r in caplog.records if "migration kept" in r.getMessage()]
    assert messages
    for message in messages:
        message.encode("utf-8")
        assert SURROGATE not in message
