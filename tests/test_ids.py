"""Item-id counter tests: seeds once, refuses to guess, never reuses an id.

Moved out of tests/test_tick.py in 0.3.2 together with the counter's move to
id_counter.py. The behaviour table is in docs/design.md ("Id counter fault
table"); the shared harness lives in test_tick.py.
"""
from __future__ import annotations

import json
import os
import threading

import pytest

from test_tick import (
    FileState,
    HOUR,
    T0,
    _dir_ctx,
    _ledger,
    _rec,
    call_tool,
    env,
    tick,
    turn,
)


# unique across sessions and threads


def test_item_ids_are_unique_across_sessions(env):
    ctx, _ = env()
    a = call_tool(ctx, sid="a", action="add", kind="open", text="x")["id"]
    b = call_tool(ctx, sid="b", action="add", kind="open", text="y")["id"]
    assert a != b


def test_concurrent_sessions_keep_every_item_with_unique_ids(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"ids:next": 100})
    ids, lock = [], threading.Lock()

    def work(n):
        for j in range(5):
            out = call_tool(ctx, sid=f"p{n}", action="add", kind="open", text=f"{n}.{j}")
            with lock:
                ids.append(out["id"])

    ths = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(ids) == len(set(ids)) == 40 and min(ids) >= 100
    files = _ledger(ctx).files
    assert all(len(files.get(f"s:p{n}")["items"]) == 5 for n in range(8))


# refuse to guess, never reseed (file store)


def test_a_malformed_id_counter_refuses_instead_of_guessing(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"ids:next": 1})
    assert call_tool(ctx, sid="a", action="add", kind="open", text="one")["id"] == 1
    ids = _ledger(ctx).files.root / "ids.json"
    ids.write_text("{not json")
    out = call_tool(ctx, sid="b", action="add", kind="open", text="two")
    assert out["ok"] is False and "ids.json" in out["error"]
    assert ids.read_text() == "{not json"  # left for an operator, never overwritten


def test_an_unreadable_id_counter_refuses(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)
    ids = _ledger(ctx).files.root / "ids.json"
    ids.unlink()
    ids.mkdir()  # present, but no read can succeed
    out = call_tool(ctx, sid="a", action="add", kind="open", text="x")
    assert out["ok"] is False


def test_migration_seeds_the_counter_from_the_legacy_counter(monkeypatch, tmp_path):
    legacy = {"s:old": _rec(T0 - HOUR, items=[{"id": 3, "kind": "open", "text": "o", "done": False, "t": T0}]),
              "ids:next": 9}  # ids 4..8 were used and pruned under 0.2.x
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    assert json.loads((_ledger(ctx).files.root / "ids.json").read_text()) == {"next": 9}
    assert call_tool(ctx, sid="new", action="add", kind="open", text="n")["id"] == 9


def test_a_legacy_store_without_a_counter_seeds_above_its_records(monkeypatch, tmp_path):
    legacy = {"s:old": _rec(T0 - HOUR, items=[{"id": 5, "kind": "open", "text": "o", "done": False, "t": T0}])}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    assert call_tool(ctx, sid="new", action="add", kind="open", text="n")["id"] == 6


def test_a_failed_migration_still_seeds_the_counter(monkeypatch, tmp_path):
    legacy = {
        "s:parent": _rec(T0 - HOUR, items=[{"id": 5, "kind": "open", "text": "p", "done": False, "t": T0}]),
        "ids:next": 6,
        "s:dead": None,
    }
    real_set = tick.SessionFiles.set

    def refuse_parent(self, key, record):
        if key == "s:parent":
            raise OSError("disk full")
        return real_set(self, key, record)

    monkeypatch.setattr(tick.SessionFiles, "set", refuse_parent)
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    assert json.loads((tmp_path / "plugin-data" / "state.json").read_bytes()) == legacy
    assert not _ledger(ctx).migration.done(_ledger(ctx).files)
    assert call_tool(ctx, sid="other", action="add", kind="open", text="o")["id"] == 6


def test_a_malformed_legacy_counter_refuses_adds_until_set(monkeypatch, tmp_path):
    legacy = {"s:parent": _rec(T0 - HOUR, items=[{"id": 1, "kind": "open", "text": "p", "done": False, "t": T0}]),
              "ids:next": "bad"}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    ids = _ledger(ctx).files.root / "ids.json"
    assert not ids.exists()
    assert call_tool(ctx, sid="other", action="add", kind="open", text="o")["ok"] is False
    ids.write_text(json.dumps({"next": 40}))  # the operator's fix
    assert call_tool(ctx, sid="other", action="add", kind="open", text="o")["id"] == 40


@pytest.mark.parametrize("damage", ["delete", "malform"])
@pytest.mark.parametrize("retention", ["gc", "prune"])
def test_a_counter_lost_after_retention_never_reuses_an_id(monkeypatch, tmp_path, damage, retention):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path)
    files = _ledger(ctx).files
    if retention == "gc":  # the record holding the top id is gone
        call_tool(ctx, sid="old", action="add", kind="open", text="o")
        files.delete("s:old")
    else:  # max_items pruned the closed top item
        top = call_tool(ctx, sid="a", action="add", kind="open", text="t")["id"]
        call_tool(ctx, sid="a", action="done", id=top)
        rec = files.get("s:a")
        rec["items"] = []
        files.set("s:a", rec)
    ids = files.root / "ids.json"
    os.unlink(ids) if damage == "delete" else ids.write_text("[]")
    assert call_tool(ctx, sid="b", action="add", kind="open", text="n")["ok"] is False


# the fallback store (no data_dir)


def test_the_fallback_counter_refuses_when_malformed(env, tmp_path):
    ctx, _ = env()
    st = ctx.state = FileState(tmp_path / "state.json")  # a store path, no data_dir
    assert call_tool(ctx, sid="parent", action="add", kind="open", text="p")["id"] == 1
    st.set("ids:next", "bad")
    assert call_tool(ctx, sid="child", action="add", kind="open", text="c")["ok"] is False


def test_the_fallback_counter_refuses_when_removed_after_first_use(env):
    ctx, _ = env()  # FakeState: neither data_dir nor path
    assert call_tool(ctx, sid="parent", action="add", kind="open", text="p")["id"] == 1
    ctx.state.set("ids:next", None)
    assert call_tool(ctx, sid="child", action="add", kind="open", text="c")["ok"] is False


def test_the_fallback_counter_starts_at_one_on_a_new_store(env):
    ctx, _ = env()
    assert call_tool(ctx, sid="a", action="add", kind="open", text="x")["id"] == 1
    assert call_tool(ctx, sid="a", action="add", kind="open", text="y")["id"] == 2


# round 5: the counter is seeded once; a store that holds ids is never "fresh"


def _half_migrated(monkeypatch, tmp_path):
    """A 0.2.x store whose copy of s:stuck keeps failing, so migration never completes."""
    legacy = {"s:stuck": _rec(T0 - HOUR, items=[{"id": 4, "kind": "open", "text": "s", "done": False, "t": T0}]),
              "ids:next": 5}
    real_set = tick.SessionFiles.set

    def refuse_stuck(self, key, record):
        if key == "s:stuck":
            raise OSError("disk full")
        return real_set(self, key, record)

    monkeypatch.setattr(tick.SessionFiles, "set", refuse_stuck)
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy)
    assert not _ledger(ctx).migration.done(_ledger(ctx).files)
    return ctx, legacy


def test_a_lost_counter_is_not_reseeded_while_migration_is_incomplete(monkeypatch, tmp_path):
    ctx, _ = _half_migrated(monkeypatch, tmp_path)
    assert call_tool(ctx, sid="a", action="add", kind="open", text="a")["id"] == 5
    assert call_tool(ctx, sid="a", action="add", kind="open", text="b")["id"] == 6
    ids = _ledger(ctx).files.root / "ids.json"
    ids.unlink()
    assert call_tool(ctx, sid="b", action="add", kind="open", text="c")["ok"] is False
    assert not ids.exists()  # not reseeded at 5 from the stale ids:next


def test_a_restart_does_not_reseed_a_lost_counter(monkeypatch, tmp_path):
    ctx, legacy = _half_migrated(monkeypatch, tmp_path)
    assert call_tool(ctx, sid="a", action="add", kind="open", text="a")["id"] == 5
    ids = _ledger(ctx).files.root / "ids.json"
    ids.unlink()
    tick.register(ctx)  # a new process runs the upgrade again
    _ledger(ctx).migration.run()
    assert not ids.exists()
    assert call_tool(ctx, sid="b", action="add", kind="open", text="c")["ok"] is False


def test_an_operator_set_counter_is_marked_on_first_use(monkeypatch, tmp_path):
    legacy = {"s:p": _rec(T0 - HOUR, items=[{"id": 1, "kind": "open", "text": "p", "done": False, "t": T0}]),
              "ids:next": "bad"}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy)
    root = _ledger(ctx).files.root
    assert not (root / "ids.seeded").exists()
    (root / "ids.json").write_text(json.dumps({"next": 40}))
    assert call_tool(ctx, sid="o", action="add", kind="open", text="o")["id"] == 40
    assert (root / "ids.seeded").exists()
    (root / "ids.json").unlink()
    assert call_tool(ctx, sid="o", action="add", kind="open", text="o")["ok"] is False


def test_an_unreadable_seed_mark_refuses(monkeypatch, tmp_path):
    ctx, _ = _half_migrated(monkeypatch, tmp_path)
    root = _ledger(ctx).files.root
    (root / "ids.json").unlink()
    (root / "ids.seeded").unlink(missing_ok=True)  # only round 5 writes it
    real_stat = os.stat

    def deny(path, *a, **kw):
        if str(path).endswith("ids.seeded"):
            raise PermissionError("denied")
        return real_stat(path, *a, **kw)

    monkeypatch.setattr(tick.os, "stat", deny)
    assert call_tool(ctx, sid="b", action="add", kind="open", text="c")["ok"] is False
    assert not (root / "ids.json").exists()


def _fallback_file(env, tmp_path, data):
    ctx, clock = env()
    st = ctx.state = FileState(tmp_path / "state.json")  # a store path, no data_dir
    st.path.write_text(json.dumps(data))
    return ctx


def test_an_upgraded_fallback_store_without_a_counter_refuses(env, tmp_path):
    item = {"id": 4, "kind": "open", "text": "o", "done": False, "t": T0}
    ctx = _fallback_file(env, tmp_path, {"s:old": {"touched": T0, "items": [item]}})
    assert call_tool(ctx, sid="new", action="add", kind="open", text="n")["ok"] is False


def test_a_fresh_fallback_store_with_records_but_no_ids_starts_at_one(env, tmp_path):
    ctx = _fallback_file(env, tmp_path, {})
    turn(ctx, sid="a")  # writes s:a with no items
    assert call_tool(ctx, sid="a", action="add", kind="open", text="x")["id"] == 1


def test_a_pathless_fallback_refuses_when_its_own_record_holds_ids(env):
    ctx, _ = env()
    assert call_tool(ctx, sid="a", action="add", kind="open", text="x")["id"] == 1
    ctx.state.set("ids:next", None)
    ctx.state.set("ids:seeded", None)  # as a store written before the marker existed
    assert call_tool(ctx, sid="a", action="add", kind="open", text="y")["ok"] is False
