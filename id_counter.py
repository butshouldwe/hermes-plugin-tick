"""Profile-wide item ids: allocation, seeding, and the refusal rules.

Item ids are unique across the profile and are never reused: the counter in
``ids.json`` is the only memory of ids that gc or ``max_items`` already
removed (docs/design.md, "Id counter fault table"). A counter lost after its
first write refuses the add instead of risking a repeat. The file store
(``SessionFiles``) and the no-data_dir fallback (``ctx.state``) each keep
their own counter; both allocation paths live here.

The lock, atomic-write, presence and clock primitives stay in the plugin
package: this module reads them from ``__init__`` when it is imported, and
``Ledger`` defers that import to construction time, so the package imports
top-down with no cycle.
"""
from __future__ import annotations

import logging
import pathlib
from typing import Any

from . import _bounded, _now, _present, _read_json_object, _write_json, _write_shared_json
from .migration import _read_store, locked_store

logger = logging.getLogger(__name__)

ID_KEY = "ids:next"  # 0.2.x shared-store counter key
SEEDED_KEY = "ids:seeded"  # fallback store only: its counter has been written once
SEED_MARK = "ids.seeded"  # file store: ids.json has been written once; never removed by tick


def _valid_id(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _read_ids(root: pathlib.Path) -> tuple[bool, int | None]:
    """(exists, next) for ``ids.json``; next is None when the file is malformed.
    An I/O error other than a missing file raises."""
    try:
        doc = _read_json_object(root / "ids.json")
    except UnicodeDecodeError:
        raise  # unreadable, not a parsed counter
    except ValueError:
        return True, None
    if doc is None:
        return False, None
    nxt = doc.get("next")
    return True, (nxt if _valid_id(nxt) else None)


def _high_water(records: Any, counter: Any = None) -> int:
    """One above every item id in ``records`` and the old counter, if valid."""
    best = counter - 1 if _valid_id(counter) else 0
    for rec in records:
        # Only JSON arrays hold items. Leave malformed fields for repair and
        # keep scanning other sessions for higher ids.
        items = rec.get("items") if isinstance(rec, dict) else None
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and _valid_id(item.get("id")):
                best = max(best, item["id"])
    return best + 1


def _mark_seeded(files: Any) -> None:
    """Record that ``ids.json`` was written. From then on, its absence is a loss."""
    if not _present(files.root / SEED_MARK):
        _write_json(files.root / SEED_MARK, {"at": _now()})


class IdCounter:
    """Next profile-wide item id, on the file store or the fallback store.

    The counter is the only durable memory of ids that gc or ``max_items``
    already removed, so it is never rebuilt from the records that remain. It
    is seeded once and never reseeded: a missing, malformed or unreadable
    counter refuses the add until an operator sets it above every id in use
    (docs/design.md, "Id counter fault table").
    """

    def __init__(self, ledger: Any):
        self.ledger = ledger

    def seed(self, legacy: dict[str, Any]) -> None:
        """Write ``ids.json`` once, from the 0.2.x counter. Call under the ids lock.

        A no-op once ``ids.json`` or the seed mark exists, so a lost counter is
        never reseeded from a stale ``ids:next``. A malformed ``ids:next``
        writes nothing: adds refuse until an operator sets ``ids.json`` above
        every id in use.
        """
        files = self.ledger.files
        if _present(files.root / "ids.json") or _present(files.root / SEED_MARK):
            return
        old = legacy.get(ID_KEY)
        if old is not None and not _valid_id(old):
            logger.warning("tick: ids:next is malformed; item adds refuse until %s is set",
                           files.root / "ids.json")
            return
        records = [v for k, v in legacy.items() if k.startswith(("s:", "h:")) and v is not None]
        if old is None and any(not isinstance(rec, dict) or not isinstance(rec.get("items"), list)
                               for rec in records):
            logger.warning("tick: legacy item IDs are unknown; item adds refuse until legacy "
                           "data is repaired before migration completes or ids.json is set")
            return
        _write_json(files.root / "ids.json", {"next": _high_water(records, old)})
        _mark_seeded(files)

    def allocate(self, data: dict[str, Any]) -> int:
        """Next profile-wide item id. Ids are unique across sessions.
        Called inside the session lock; the process lock file (when present)
        also serializes other processes."""
        state = self.ledger.ctx.state
        files = self.ledger.files
        own = _high_water([data])
        if files is not None:  # a small file of its own: never a rewrite of the shared store
            with _bounded("tick:ids", files.root / "locks" / "ids.lock"):
                exists, nxt = _read_ids(files.root)
                if not exists and not self.ledger.migration.done(files):
                    self.seed(self._legacy_store())  # migration has not run yet
                    exists, nxt = _read_ids(files.root)
                if nxt is None:  # missing after its first write, or malformed
                    raise ValueError("tick: ids.json is missing or malformed; refusing to "
                                     "allocate an id (set next above every id in use)")
                nxt = max(nxt, own)
                _write_json(files.root / "ids.json", {"next": nxt + 1})
                _mark_seeded(files)  # also covers a counter an operator wrote by hand
                return nxt
        raw_path = getattr(state, "path", None)
        if raw_path is not None:
            path = pathlib.Path(raw_path)
            with locked_store(path) as store:
                seeded = store.get(SEEDED_KEY)
                records = (v for k, v in store.items() if k.startswith(("s:", "h:")))
                nxt = self._fallback_next(store.get(ID_KEY), seeded, own, records)
                store[ID_KEY] = nxt + 1
                if not seeded:
                    store[SEEDED_KEY] = True
                # A counter directory-sync failure propagates: the add fails
                # before the ledger save, and the spent id is a safe gap.
                _write_shared_json(path, store, sync=True)
                return nxt
        # Pathless adapters have only get/set and cannot enumerate other records.
        with _bounded("tick:ids", None):
            seeded = state.get(SEEDED_KEY)
            nxt = self._fallback_next(state.get(ID_KEY), seeded, own, ())
            state.set(ID_KEY, nxt + 1)
            if not seeded:
                state.set(SEEDED_KEY, True)
            return nxt

    @staticmethod
    def _fallback_next(nxt: Any, seeded: Any, own: int, records: Any) -> int:
        if nxt is None and not seeded:
            if own > 1 or _high_water(records) > 1:
                raise ValueError("tick: ids:next is missing from a store that holds item "
                                 "ids; refusing to allocate an id (set ids:next above them)")
            nxt = 1
        if not _valid_id(nxt):
            raise ValueError("tick: ids:next is missing or malformed; refusing to allocate an id")
        return max(nxt, own)

    def _legacy_store(self) -> dict[str, Any]:
        """The whole 0.2.x shared store, {} when absent. A read error raises."""
        path = getattr(self.ledger.ctx.state, "path", None)
        # First add must not seed from a document that migration would reject.
        return _read_store(pathlib.Path(path)) if path is not None else {}
