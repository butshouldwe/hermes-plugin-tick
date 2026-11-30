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

import json
import logging
import os
import pathlib
from typing import Any, Dict, Optional

from . import _bounded, _present, _write_json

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

    def done(self, files: Any) -> bool:
        if not self._done:
            self._done = (files.dir / MIGRATED).exists()
        return self._done

    def legacy_record(self, key: str) -> Optional[Dict[str, Any]]:
        """The 0.2.x record for ``key`` from the shared store, if live; a full parse,
        paid only for a session's first write while migration is incomplete."""
        rec = self.ledger.ctx.state.get(key)
        cutoff = _now() - self.ledger.cfg.session_ttl_days * 86400
        if isinstance(rec, dict) and rec.get("touched", _now()) >= cutoff:
            return rec
        return None

    def run(self) -> int:
        """Once per profile: copy live session records out of the shared store.

        Records already in ``SessionFiles`` win: a session that wrote first loaded
        its legacy record through ``legacy_record``, so it already carries it. A
        record that fails is skipped and the marker is not written, so the next
        start retries it. Returns the number of records copied.
        """
        files = self.ledger.files
        if files is None or (files.dir / MIGRATED).exists():
            return 0
        with _bounded("tick:migrate", files.root / "locks" / "migrate.lock", wait=120):
            if (files.dir / MIGRATED).exists():
                return 0
            legacy: Dict[str, Any] = {}
            path = getattr(self.ledger.ctx.state, "path", None)
            if path is not None and pathlib.Path(path).exists():
                with open(path, encoding="utf-8-sig") as fh:
                    legacy = json.load(fh)
            with _bounded("tick:ids", files.root / "locks" / "ids.lock"):
                self.ledger.ids.seed(legacy)  # once: a lost counter is never reseeded
            cutoff = _now() - self.ledger.cfg.session_ttl_days * 86400
            copied = failed = 0
            for k, rec in legacy.items():
                if not k.startswith(("s:", "h:")) or not isinstance(rec, dict):
                    continue
                if rec.get("touched", _now()) < cutoff:
                    continue
                try:
                    with _bounded(k, files.lock_file(k)):
                        if files.get(k) is None:
                            files.set(k, rec)
                            copied += 1
                except Exception as exc:
                    failed += 1
                    logger.warning("tick: migration kept %s in the shared store: %s", k, exc)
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
            with _bounded(str(path), state_lock_path(path)):
                try:
                    with path.open(encoding="utf-8-sig") as fh:
                        legacy = json.load(fh)
                except FileNotFoundError:
                    legacy = {}
                if not isinstance(legacy, dict):
                    raise ValueError("tick: state.json root must be an object")
                kept = {}
                for key, value in legacy.items():
                    if key.startswith("client:"):
                        kept[key] = value
                        continue
                    if value is None:
                        continue
                    if isinstance(value, dict) and key.startswith(("s:", "h:")):
                        try:
                            doc = files.read(files.path(key))
                        except (OSError, ValueError):
                            doc = None  # keep the source when the destination is unreadable
                        if doc is not None and doc["key"] == key:
                            continue
                    kept[key] = value
                if len(kept) != len(legacy):
                    _write_json(path, kept, sync=True)
                # A process interrupted before this write can repeat the filter safely.
                _write_json(marker, {"at": _now()}, sync=True)
