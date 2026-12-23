"""The one-shot 0.2.x upgrade: copy live session records out of the shared store.

Migration owns everything that runs once per profile: the ``.migrated-0.3``
marker, reading a legacy record for a session whose first write happens
before migration completes, copying live records under the per-session locks,
seeding the item-id counter from the legacy counter, and the 0.3.1 compaction
that removes tombstones and copies with a verified destination. Steady-state
storage (``Ledger.update/load/save``) never lives here; the two have different
change axes.

The lock, atomic-write, presence and clock primitives stay in the plugin
package: this module reads them from ``__init__`` (the clock at call time, so a
patched clock applies), and ``Ledger`` defers that import to construction time,
so the package imports top-down with no cycle.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import tempfile
import time
from typing import Any, Dict

from . import (
    _bounded,
    _escape_surrogates,
    _present,
    _read_json_object,
    _session_expired,
    _without_ancestry,
    _write_json,
    _write_shared_json,
)

logger = logging.getLogger(__name__)


def _now() -> float:
    """The package clock, resolved at call time so a patched clock applies.

    The tests monkeypatch the package attribute (``tick._now``); an import-time
    binding would freeze the real clock here and skew the migration TTL cutoff.
    """
    from . import _now as package_clock

    return package_clock()

MIGRATED = ".migrated-0.3"
LEGACY_COMPACTED = ".legacy-compacted-0.3.1"


def state_lock_path(path: pathlib.Path) -> pathlib.Path:
    """The sibling lock the host's PluginState writers take for ``state.json``.

    ``hermes_cli.plugins_state._locked_plugin_state`` locks exactly
    ``path.with_name(f".{path.name}.lock")`` with ``flock(LOCK_EX)``. The suite
    cross-checks this against the real host module when it is importable.
    """
    return path.with_name(f".{path.name}.lock")


def _read_store(path: pathlib.Path) -> dict[str, Any]:
    return _read_json_object(path) or {}


SHARED_STATE_QUOTA_BYTES = 10 * 1024 * 1024  # Hermes fe007ba1 plugins_state.py:150
_SHARED_STATE_LOCK_WAIT_S = 5.0


@contextlib.contextmanager
def _shared_state_lock(path: pathlib.Path, *, wait: float | None = None):
    """Hold the host's sibling flock for one shared-store write."""
    if os.name != "posix":
        raise ValueError("tick: shared state lock unavailable: POSIX flock required")
    timeout = _SHARED_STATE_LOCK_WAIT_S if wait is None else wait
    lock_path = state_lock_path(path)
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


def write_shared_state(path: pathlib.Path, key: str, value: Any, *,
                       wait: float | None = None, quota: int | None = None) -> None:
    """Set (or delete, for None) one key in the host shared state.json.

    Reads with the strict store reader under the host's sibling flock, encodes
    in the host format (indent=2, raw UTF-8, lone surrogates escaped) so the
    quota matches the host's for any surrogate-free store, enforces the host
    quota on the exact bytes written, and replaces atomically through a symlink.
    """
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


@contextlib.contextmanager
def locked_store(path: pathlib.Path, *, wait: float | None = None):
    """Read the exact document the caller may replace while holding the writer lock."""
    if os.name != "posix":
        raise ValueError("tick: shared ledger writes require the host's POSIX file lock")
    with _bounded(str(path), state_lock_path(path), wait=wait) as flock_held:
        if not flock_held:
            raise ValueError("tick: shared ledger writes refused: POSIX flock unavailable")
        yield _read_store(path)


def _verified_copy(path: pathlib.Path, key: str, record: dict[str, Any]) -> bool:
    """Compare the entire SessionFiles.set envelope, not reader defaults."""
    def encoded(doc):
        # JSON distinguishes true, 1, and 1.0 where Python equality does not.
        # ensure_ascii=True escapes lone surrogates losslessly to \uXXXX so a
        # faithful copy that holds one still verifies.
        return json.dumps(doc, sort_keys=True, ensure_ascii=True).encode("utf-8")

    try:
        document = _read_json_object(path)
        if document is not None and isinstance(document.get("record"), dict):
            document = {**document, "record": _without_ancestry(document["record"])}
        return encoded(document) == encoded({"key": key, "record": _without_ancestry(record)})
    except (OSError, ValueError, OverflowError, RecursionError):
        return False


def _legacy_session_object(rec: Any) -> dict[str, Any]:
    if not isinstance(rec, dict):
        raise ValueError("tick: legacy session record must be a JSON object")
    return rec


class Migration:
    """One-shot upgrade from the 0.2.x shared store to the file store.

    ``done()`` answers the hot-path question (has the upgrade completed?) from
    a cached marker. ``run()`` copies live session records out of ``ctx.state``
    and seeds the id counter; ``compact()`` then removes only what it can prove
    was copied. A failed pass writes no marker, so the next start retries it.
    """

    def __init__(self, ledger: Any):
        self.ledger = ledger
        self._done = False

    def done(self, files: Any, *, refresh: bool = False) -> bool:
        if refresh or not self._done:
            self._done = _present(files.dir / MIGRATED)
        return self._done

    def needs_retirement(self, files: Any) -> bool:
        """Decide once per GC pass, without marking migration complete."""
        # A cached success may predate a forced retry.
        if self.done(files, refresh=True):
            return False
        # Clock-only registration skips migration, even on a fresh profile.
        # Disabling the ledger mid-upgrade must still protect pending sessions.
        path = getattr(self.ledger.ctx.state, "path", None)
        if self.ledger.cfg.ledger or path is None:
            return True
        return any(k.startswith(("s:", "h:")) for k in _read_store(pathlib.Path(path)))

    def shared_record(self, key: str) -> Any:
        """Use the same read-or-refuse rule for carry and file-backed fallback."""
        state = self.ledger.ctx.state
        path = getattr(state, "path", None)
        if path is None:
            return state.get(key)
        return _read_store(pathlib.Path(path)).get(key)

    def legacy_record(self, key: str) -> dict[str, Any] | None:
        """The 0.2.x record for ``key`` from the shared store, if live; a full parse,
        paid only for a session's first write while migration is incomplete."""
        rec = self.shared_record(key)
        if rec is None:
            return None
        record = _legacy_session_object(rec)
        cutoff = _now() - self.ledger.cfg.session_ttl_days * 86400
        return None if _session_expired(record, cutoff) else record

    def run(self) -> int:
        """Once per profile: copy live session records out of the shared store.

        Existing session documents win, including tombstones left when GC
        expired a newer ledger during a partial upgrade. A failed copy leaves
        the marker unwritten for the next start. Returns the number copied.
        """
        files = self.ledger.files
        if files is None or (files.dir / MIGRATED).exists():
            return 0
        with _bounded("tick:migrate", files.root / "locks" / "migrate.lock", wait=120):
            if (files.dir / MIGRATED).exists():
                return 0
            path = getattr(self.ledger.ctx.state, "path", None)
            legacy = _read_store(pathlib.Path(path)) if path is not None else {}
            with _bounded("tick:ids", files.root / "locks" / "ids.lock"):
                self.ledger.ids.seed(legacy)  # once: a lost counter is never reseeded
            cutoff = _now() - self.ledger.cfg.session_ttl_days * 86400
            copied = failed = 0
            for k, rec in legacy.items():
                if not k.startswith(("s:", "h:")) or rec is None:
                    continue
                if isinstance(rec, dict) and _session_expired(rec, cutoff):
                    continue
                try:
                    with _bounded(k, files.lock_file(k)):
                        if files.document(k) is None:
                            files.set(k, _legacy_session_object(rec))
                            copied += 1
                except Exception as exc:
                    failed += 1
                    logger.warning("tick: migration kept %s in the shared store: %s",
                                   _escape_surrogates(k), _escape_surrogates(str(exc)))
            if failed == 0:
                _write_json(files.dir / MIGRATED, {"copied": copied, "at": _now()})
                self._done = True
            return copied

    def compact(self) -> None:
        """Remove only tombstones and session copies with a verified destination."""
        files = self.ledger.files
        path = getattr(self.ledger.ctx.state, "path", None)
        # Do not rewrite on hosts where _bounded cannot share PluginState's flock.
        if files is None or path is None or os.name != "posix":
            return
        marker = files.dir / LEGACY_COMPACTED
        if _present(marker) or not _present(files.dir / MIGRATED):
            return
        path = pathlib.Path(path)
        with _bounded("tick:migrate", files.root / "locks" / "migrate.lock", wait=120):
            if _present(marker) or not _present(files.dir / MIGRATED):
                return
            # Dashboard and /tz writers use the host's sibling lock, not migrate.lock
            # (state_lock_path: the exact file and flock type hermes_cli's
            # PluginState writers take).
            with locked_store(path) as legacy:
                kept = {}
                for key, value in legacy.items():
                    if key.startswith("client:"):
                        kept[key] = value
                        continue
                    if value is None:
                        continue
                    if (isinstance(value, dict) and key.startswith(("s:", "h:"))
                            and _verified_copy(files.path(key), key, value)):
                        continue
                    kept[key] = value
                if len(kept) != len(legacy):
                    _write_shared_json(path, kept, sync=True)
                # A process interrupted before this write can repeat the filter safely.
                _write_json(marker, {"at": _now()}, sync=True)
