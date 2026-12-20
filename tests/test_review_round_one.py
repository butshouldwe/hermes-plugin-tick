"""R1: retain pending inheritance and refuse lossy shared-store rewrites."""
import json
import multiprocessing
import os
import pathlib

import pytest

from test_read_or_refuse import _BOM, _ITEM, _restart, _store
from test_tick import DirState, FileState, HOUR, T0, _ledger, _rec, call_tool, env, tick, turn


@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
@pytest.mark.parametrize("fault", ["items", "obs", "render", "ancestry"])
def test_unusable_parent_preserves_first_turn_retry(env, tmp_path, sid, fault):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    tick.register(ctx)
    files = _ledger(ctx).files
    key = tick._key(sid)
    parent = _rec(T0, items=[_ITEM], compacted=True)
    broken = {
        "items": {"items": True},
        "obs": {"obs": [{"t": None}, {"t": T0}]},
        "surrogate": {"items": [{**_ITEM, "text": "\ud800"}]},
        "render": {"items": [{**_ITEM, "kind": "check", "due": "tomorrow"}]},
        "ancestry": {"inherit_from": 7},
    }
    raw = _BOM + json.dumps({"key": key, "record": {**parent, **broken[fault]}}).encode()
    files.path(key).write_bytes(raw)
    turn(ctx, sid="child", parent=sid)
    child = files.get("s:child")
    assert child is not None and child.get("inherit_from") == [sid], "first turn lost pending parent"
    assert child["items"] == [] and child["obs"] == [], "failed merge leaked parent data"
    assert files.path(key).read_bytes() == raw
    files.set(key, parent)
    ctx = _restart(ctx)
    turn(ctx, sid="child")
    turn(ctx, sid="child")
    child = files.get("s:child")
    assert child["items"] == [_ITEM] and "inherit_from" not in child


@pytest.mark.parametrize("target", ["gc", "ids:next", "ids:seeded", "session"])
@pytest.mark.parametrize("order", ["live-null", "null-live"])
def test_fallback_writer_never_delegates_validated_bytes_to_reparsing_setter(
    env, tmp_path, monkeypatch, target, order
):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    initial = {"client:other": [1.0, -0.0]}
    if target == "gc":
        initial["s:old"] = _rec(T0 - 40 * 86400)
    state.path.write_text(json.dumps(initial))
    raw = (json.dumps(initial).encode()[:-1] + b"," +
           _store("s:unrelated", _rec(T0, items=[_ITEM]), order)[1:])
    setter = state.set
    calls = []

    def insert_at_reparse(key, data):
        calls.append(key)
        if key == {"gc": "s:old", "session": "s:new"}.get(target, target):
            state.path.write_bytes(raw)
            setter(key, data)
            assert state.path.read_bytes() != raw, "fixture did not exercise lossy setter"
        else:
            setter(key, data)

    monkeypatch.setattr(state, "set", insert_at_reparse)
    if target == "gc":
        ctx.hooks["pre_llm_call"].__self__._gc()
    else:
        assert call_tool(ctx, sid="new", action="list" if target == "session" else "add",
                         kind="open", text="new")["ok"]
    assert not calls, "fallback writer handed validated state to a reparsing setter"
    disk = json.loads(state.path.read_bytes())
    assert "s:unrelated" not in disk and disk["client:other"] == initial["client:other"]
    if target == "gc":
        assert "s:old" not in disk
    elif target != "session":
        assert disk["ids:next"] == 2 and disk["ids:seeded"] is True
        assert disk["s:new"]["items"][0]["id"] == 1


@pytest.mark.parametrize("target", ["gc", "counter", "session"])
def test_fallback_writer_respects_shared_lock_and_recovers_after_repair(
    env, tmp_path, monkeypatch, target
):
    if os.name != "posix":
        return  # This is a POSIX lock probe, not a Windows adapter claim.
    import fcntl

    ctx, clock = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    path = state.path
    tick_instance = ctx.hooks["pre_llm_call"].__self__
    monkeypatch.setattr(tick, "LOCK_WAIT_S", 0)
    initial = {"s:old": _rec(T0 - 40 * 86400, items=[_ITEM]), "ids:next": 2,
               "client:other": [1.0, -0.0]}
    before = json.dumps(initial).encode()
    path.write_bytes(before)

    def attempt():
        if target == "gc":
            tick_instance._gc()
            clock.t += 6 * HOUR
            return None
        return call_tool(ctx, sid="new", action="add" if target == "counter" else "list",
                         kind="open", text="new")

    with path.with_name(".state.json.lock").open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        result = attempt()
        assert path.read_bytes() == before, "fallback writer ignored the shared writer lock"
        if result is not None:
            assert not result["ok"] and "busy" in result["error"]
        bad = before[:-1] + b"," + _store("s:unrelated", _rec(T0, items=[_ITEM]), "live-null")[1:]
        path.write_bytes(bad)
    attempt()
    assert path.read_bytes() == bad, "fallback writer rewrote the rejected shared ledger"
    path.write_bytes(_BOM + before)
    result = attempt()
    disk = json.loads(path.read_bytes())
    assert disk["client:other"] == initial["client:other"]
    if target == "gc":
        assert "s:old" not in disk
    else:
        assert result["ok"] and disk["s:new"]["items"] == (
            [] if target == "session" else [{"id": 2, "kind": "open", "text": "new", "t": T0}])


@pytest.mark.parametrize("sid", ["iris", "iris/raw"], ids=["s", "h"])
@pytest.mark.parametrize("case", ["fallback-same", "fallback-other", "files-same",
                                  "files-other", "fallback-gc", "fallback-two-adds"])
def test_process_overlap_preserves_acknowledged_ledger(env, tmp_path, monkeypatch, sid, case):
    if os.name != "posix":
        return  # This probes the POSIX file-backed contract.
    ctx, _ = env()
    files_mode = case.startswith("files-")
    ctx.state = DirState(tmp_path) if files_mode else FileState(tmp_path / "state.json")
    tick.register(ctx)
    key = tick._key(sid)
    files = _ledger(ctx).files
    path = files.path(key) if files_mode else ctx.state.path
    gc = case == "fallback-gc"
    two_adds = case == "fallback-two-adds"
    client = {"client:other": [1.0, -0.0]}
    original = _rec(T0 - 40 * 86400 if gc else T0, host_number=float("nan"))
    ctx.state.path.write_text(json.dumps(client if files_mode else {**client, key: original}))
    if files_mode:
        files.set(key, original)

    peer_sid = "distinct-peer" if case.endswith("-other") else sid
    if files_mode and peer_sid != sid:
        assert files.lock_file(key) != files.lock_file(tick._key(peer_sid))
    tick_instance = ctx.hooks["pre_llm_call"].__self__
    monkeypatch.setattr(tick, "LOCK_WAIT_S", 0)

    def add(session, text):
        return call_tool(ctx, sid=session, action="add", kind="open", text=text)

    process_ctx = multiprocessing.get_context("fork")
    local, remote = process_ctx.Pipe()

    def peer():
        local.close()
        with remote:
            assert remote.poll(10) and remote.recv() == "read"
            if gc:
                tick_instance._gc()
                remote.send(key not in json.loads(path.read_bytes()))
            else:
                remote.send(add(peer_sid, "peer"))

    process = process_ctx.Process(target=peer)
    process.start()
    remote.close()
    outcomes = []
    parse = json.load

    def pause_after_read(fh, *args, **kwargs):
        data = parse(fh, *args, **kwargs)
        if pathlib.Path(fh.name) == path and not outcomes:
            local.send("read")
            assert local.poll(10), "peer did not finish while the first update was paused"
            outcomes.append(local.recv())
        return data

    def observe():
        ctx.hooks["post_tool_call"](tool_name="terminal", session_id=sid, status="ok")

    try:
        with monkeypatch.context() as pause:
            pause.setattr(json, "load", pause_after_read)
            first = add(sid, "first") if two_adds else observe()
        process.join(10)
        assert process.exitcode == 0 and len(outcomes) == 1
    finally:
        local.close()
        if process.is_alive():
            process.terminate()
            process.join(10)
        process.close()

    store = json.loads(ctx.state.path.read_bytes())
    assert {k: store[k] for k in client} == client
    if gc:
        assert outcomes == [True], "GC did not retire the expired ledger during the pause"
        assert key not in store, "stale observation resurrected a GC-retired ledger"
        return

    ack = outcomes[0]
    if case == "files-same":
        assert not ack["ok"] and "busy" in ack["error"]
        ack = add(peer_sid, "peer")
    assert ack == {"ok": True, "id": 1}
    ledger = _ledger(ctx)
    items = ledger.load(peer_sid)["items"]
    assert any(i["id"] == 1 and i["text"] == "peer" for i in items), (
        "stale session save lost acknowledged peer item")
    if two_adds:
        assert not first["ok"] and "busy" in first["error"], "stale add was acknowledged"
        retry = add(sid, "first")
        assert retry["ok"] and retry["id"] > 1
        assert [(i["id"], i["text"]) for i in ledger.load(sid)["items"]] == [
            (1, "peer"), (retry["id"], "first")]
        store = json.loads(path.read_bytes())
        assert store["ids:next"] == retry["id"] + 1 and store["ids:seeded"] is True
    else:
        if case == "fallback-same" and not ledger.load(sid)["obs"]:
            observe()  # A fail-open observation may be retried after the conflict.
        assert [o["tool"] for o in ledger.load(sid)["obs"]] == ["terminal"]
        assert [i["id"] for i in ledger.load(peer_sid)["items"]] == [1]


@pytest.mark.parametrize("before,after", [({}, {"s:iris": None}),
    ({"s:iris": {"x": True}}, {"s:iris": {"x": 1}}),
    ({"s:iris": {"x": -0.0}}, {"s:iris": {"x": 0.0}})],
    ids=["absent-null", "bool-int", "signed-zero"])
def test_fallback_update_refuses_distinct_json_snapshots(env, tmp_path, before, after):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    path = ctx.state.path
    path.write_text(json.dumps(before))
    changed = json.dumps(after).encode()
    with pytest.raises(TimeoutError, match="busy: session changed"):
        with _ledger(ctx).update("iris") as data:
            data["compacted"] = True
            path.write_bytes(changed)  # Exact on-disk value at the next locked read.
    assert path.read_bytes() == changed, "stale update replaced a distinct JSON value"
