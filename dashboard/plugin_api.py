"""tick desktop backend: receives the client device's IANA time zone.

Mounted by Hermes at /api/plugins/tick/ when tick is in plugins.enabled. The
desktop half (desktop/plugin.js) posts the zone of the machine the app runs on.
The record lands in the same profile-scoped plugin state that the agent-side
hooks read (key DEVICE_KEY), so the next turn shows the user's local time.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import re
import tempfile
import time
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

DEVICE_KEY = "client:device"
router = APIRouter()

SHARED_STATE_QUOTA_BYTES = 10 * 1024 * 1024  # Hermes fe007ba1 plugins_state.py:150
_SHARED_STATE_LOCK_WAIT_S = 5.0


# The dashboard backend is loaded standalone (import_user_code), so this file
# carries its own copy of tick's shared-store writer. Tests pin byte-identical
# output and identical lock/error behaviour against tick.migration's writer.
def _load_unambiguous_json(fh: Any) -> Any:
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("tick: duplicate JSON key")
        return obj

    def checked(token, value):
        if repr(value) != token:
            raise ValueError("tick: JSON number would change on write")
        return value

    return json.load(fh, object_pairs_hook=unique,
                     parse_int=lambda s: checked(s, int(s)),
                     parse_float=lambda s: checked(s, float(s)))


def _read_json_object(path: pathlib.Path) -> Any:
    try:
        fh = path.open(encoding="utf-8-sig")
    except FileNotFoundError:
        try:
            path.lstat()
        except FileNotFoundError:
            return None
        raise
    with fh:
        document = _load_unambiguous_json(fh)
    if not isinstance(document, dict):
        raise ValueError(f"tick: {path.name} root must be an object")
    return document


def _read_store(path: pathlib.Path) -> Dict[str, Any]:
    return _read_json_object(path) or {}


@contextlib.contextmanager
def _shared_state_lock(path: pathlib.Path, *, wait=None):
    if os.name != "posix":
        raise ValueError("tick: shared state lock unavailable: POSIX flock required")
    timeout = _SHARED_STATE_LOCK_WAIT_S if wait is None else wait
    lock_path = path.with_name(f".{path.name}.lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+b")
    except OSError as exc:
        raise OSError(f"tick: shared state lock failed: {exc}") from exc
    try:
        try:
            import fcntl
        except ImportError as exc:
            raise ValueError("tick: shared state lock unavailable: POSIX flock required") from exc
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"tick: {lock_path.name} busy for {timeout:g}s"
                    ) from None
                time.sleep(0.005)
            except OSError as exc:
                raise OSError(f"tick: shared state lock failed: {exc}") from exc
        try:
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def _atomic_shared_write(path: pathlib.Path, data: Dict[str, Any], *, limit: int) -> None:
    """Stream the host-format store to a temp file, enforce quota, then publish.

    Format matches Hermes fe007ba1 utils/files.py ``_dump_json``: indent=2,
    ensure_ascii=False raw UTF-8, with each lone surrogate escaped as ``\\uXXXX``.
    A symlinked ``state.json`` writes through to its real target; owner and mode
    0600 are restored as utils/files.py ``_restore_file_metadata`` does.
    """
    path = pathlib.Path(path)
    target = pathlib.Path(os.path.realpath(path)) if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        st = path.stat()
        owner = (st.st_uid, st.st_gid)
    except OSError:
        owner = None
    stage_dir = target.parent
    try:
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp",
                                         dir=str(stage_dir))
    except PermissionError:
        if stage_dir == path.parent:
            raise
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp",
                                         dir=str(path.parent))
    temp = pathlib.Path(temp_name)
    written = 0
    too_big = False
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            encoder = json.JSONEncoder(ensure_ascii=False, indent=2)
            for chunk in encoder.iterencode(data):
                text = chunk if chunk.isascii() else _escape_surrogates(chunk)
                payload = text.encode("utf-8")
                written += len(payload)
                if written > limit:
                    too_big = True
                if not too_big:
                    fh.write(payload)
            if too_big:
                raise ValueError(
                    f"tick: shared state quota exceeded: {written} bytes exceeds "
                    f"the {limit}-byte per-plugin quota"
                )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(temp, target)
        if owner is not None:
            with contextlib.suppress(OSError):
                os.chown(target, owner[0], owner[1])
        with contextlib.suppress(OSError):
            os.chmod(target, 0o600)
        parent = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp)
        raise


def _write_shared_state(path: pathlib.Path, key: str, value: Any, *,
                        wait=None, quota=None) -> None:
    path = pathlib.Path(path)
    limit = SHARED_STATE_QUOTA_BYTES if quota is None else quota
    with _shared_state_lock(path, wait=wait):
        data = _read_store(path)
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
        try:
            _atomic_shared_write(path, data, limit=limit)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            if str(exc).startswith("tick: shared state quota exceeded"):
                raise
            raise ValueError(
                f"tick: shared state encoding failed for key {_escape_surrogates(str(key))}: {exc}"
            ) from exc

_SURROGATE_RE = re.compile("[" + chr(0xD800) + "-" + chr(0xDFFF) + "]")


def _escape_surrogates(text: str) -> str:
    """Replace each surrogate code point with its visible ``\\uXXXX`` text."""
    if _SURROGATE_RE.search(text) is None:
        return text
    return _SURROGATE_RE.sub(lambda match: "\\u%04x" % ord(match.group(0)), text)


def _escape_tree(value: Any) -> Any:
    """Return an escaped copy of a response, keys included.

    Storage keeps the exact value; only the host-facing copy is escaped so the
    host serializer never sees a lone surrogate.
    """
    def escaped(item: Any) -> Any:
        return _escape_surrogates(item) if isinstance(item, str) else item

    if isinstance(value, str):
        return _escape_surrogates(value)
    if isinstance(value, dict):
        out: Any = {}
        stack = [(value, out)]
    elif isinstance(value, list):
        out = [None] * len(value)
        stack = [(value, out)]
    else:
        return value
    while stack:
        source, target = stack.pop()
        pairs = source.items() if isinstance(source, dict) else enumerate(source)
        for key, item in pairs:
            slot = escaped(key) if isinstance(source, dict) else key
            if isinstance(item, (dict, list)):
                child: Any = {} if isinstance(item, dict) else [None] * len(item)
                target[slot] = child
                stack.append((item, child))
            else:
                target[slot] = escaped(item)
    return out


def _valid_zone(name: Any) -> bool:
    if not isinstance(name, str) or not name or len(name) > 64:
        return False
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(name)
        return True
    except Exception:
        return False


def record_device_zone(state: Any, body: Any, now: float) -> Dict[str, Any]:
    """Validate and store one device report. Never writes on bad input."""
    if not isinstance(body, dict) or not _valid_zone(body.get("timezone")):
        return {"ok": False, "error": "timezone must be an IANA zone such as America/New_York"}
    raw_source = str(body.get("source") or "desktop")
    source = raw_source[:32]
    # The source label is host-owned metadata: a surrogate is refused, not
    # stored. Check the truncated value too; a slice can split a pair.
    if _SURROGATE_RE.search(raw_source) or _SURROGATE_RE.search(source):
        return {"ok": False, "error": "source must not contain surrogate code points"}
    record = {"tz": body["timezone"], "seen": now, "source": source}
    path = getattr(state, "path", None)
    if path is None:
        state.set(DEVICE_KEY, record)
    else:
        _write_shared_state(pathlib.Path(path), DEVICE_KEY, record)
    return {"ok": True, "zone": body["timezone"]}


def _state() -> Any:
    from hermes_cli.plugins_state import PluginState

    return PluginState("tick")


@router.post("/client")
async def post_client(body: Dict[str, Any]) -> Dict[str, Any]:
    try:
        out = record_device_zone(_state(), body, time.time())
    except TimeoutError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"tick: shared state unavailable: {exc}",
        ) from exc
    if not out["ok"]:
        raise HTTPException(status_code=400, detail=out["error"])
    return out


@router.get("/client")
async def get_client() -> Dict[str, Any]:
    st = _state()
    return _escape_tree({
        "ok": True,
        "device": st.get(DEVICE_KEY),
        "override": st.get("client:override"),
    })
