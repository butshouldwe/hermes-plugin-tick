"""R1: refuse lossy shared-store rewrites."""
import json
import multiprocessing
import os
import pathlib

import pytest
from test_tick import HOUR, T0, DirState, FileState, _ledger, _rec, tick, tool

_BOM = b"\xef\xbb\xbf"
_OBS = {"t": T0, "tool": "terminal", "status": "ok"}


def _store(key, row, fault):
    """A duplicate-key shared store: one live member and one null member."""
    live = json.dumps({key: row}).encode()
    null = json.dumps({key: None}).encode()
    if fault == "live-null":
        return live[:-1] + b"," + null[1:]
    return null[:-1] + b"," + live[1:]


@pytest.mark.parametrize("target", ["gc", "session"])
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
           _store("s:unrelated", _rec(T0, obs=[_OBS]), order)[1:])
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
        tool(ctx, "terminal", {}, sid="new")
    assert not calls, "fallback writer handed validated state to a reparsing setter"
    disk = json.loads(state.path.read_bytes())
    assert "s:unrelated" not in disk and disk["client:other"] == initial["client:other"]
    if target == "gc":
        assert "s:old" not in disk
    else:
        assert [o["tool"] for o in disk["s:new"]["obs"]] == ["terminal"]


@pytest.mark.parametrize("target", ["gc", "session"])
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
    initial = {"s:old": _rec(T0 - 40 * 86400, obs=[_OBS]), "client:other": [1.0, -0.0]}
    before = json.dumps(initial).encode()
    path.write_bytes(before)

    def attempt():
        if target == "gc":
            tick_instance._gc()
            clock.t += 6 * HOUR
        else:
            tool(ctx, "terminal", {}, sid="new")

    with path.with_name(".state.json.lock").open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        attempt()
        assert path.read_bytes() == before, "fallback writer ignored the shared writer lock"
        bad = before[:-1] + b"," + _store("s:unrelated", _rec(T0, obs=[_OBS]), "live-null")[1:]
        path.write_bytes(bad)
    attempt()
    assert path.read_bytes() == bad, "fallback writer rewrote the rejected shared ledger"
    path.write_bytes(_BOM + before)
    attempt()
    disk = json.loads(path.read_bytes())
    assert disk["client:other"] == initial["client:other"]
    if target == "gc":
        assert "s:old" not in disk
    else:
        assert [o["tool"] for o in disk["s:new"]["obs"]] == ["terminal"]


@pytest.mark.parametrize("sid", ["iris", "iris/raw"], ids=["s", "h"])
@pytest.mark.parametrize("case", ["fallback-same", "fallback-other", "files-same",
                                  "files-other", "fallback-gc"])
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

    def observe(session, name):
        ctx.hooks["post_tool_call"](tool_name=name, session_id=session, status="ok")

    def tools(session):
        return [o["tool"] for o in _ledger(ctx).load(session)["obs"]]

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
                observe(peer_sid, "mcp_peer")
                remote.send("mcp_peer" in tools(peer_sid))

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

    try:
        with monkeypatch.context() as pause:
            pause.setattr(json, "load", pause_after_read)
            observe(sid, "terminal")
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

    landed = outcomes[0]
    if case == "files-same":
        assert not landed, "peer observation was acknowledged while the session lock was held"
        observe(peer_sid, "mcp_peer")
    else:
        assert landed, "peer observation was not saved during the paused update"
    assert "mcp_peer" in tools(peer_sid), "stale session save lost the peer observation"
    if case in ("fallback-same", "files-same") and "terminal" not in tools(sid):
        observe(sid, "terminal")  # A fail-open observation may be retried after the conflict.
    if peer_sid == sid:
        assert sorted(tools(sid)) == ["mcp_peer", "terminal"]
    else:
        assert tools(sid) == ["terminal"]
        assert tools(peer_sid) == ["mcp_peer"]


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
    with pytest.raises(TimeoutError, match="busy: session changed"), _ledger(ctx).update("iris") as data:
        data["compacted"] = True
        path.write_bytes(changed)  # Exact on-disk value at the next locked read.
    assert path.read_bytes() == changed, "stale update replaced a distinct JSON value"
