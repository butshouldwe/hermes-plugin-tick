"""Observation storage limits, order, and dropped-count reporting."""
from __future__ import annotations

import json

import pytest
from test_tick import T0, Clock, DirState, FakeCtx, tick, tool, turn


def test_metadata_append_skips_dedup_only_when_already_ordered(env, monkeypatch):
    ctx, clock = env()
    key = tick._key("s1")
    original = tick._dedup_obs
    dedups = []

    def dedup(obs):
        dedups.append(len(obs))
        return original(obs)

    monkeypatch.setattr(tick, "_dedup_obs", dedup)
    tool(ctx, "terminal", {"command": "not recorded"}, status="error")
    clock.t += 2
    tool(ctx, "terminal", {"command": "not recorded"})
    assert dedups == []
    assert [o["status"] for o in ctx.state.data[key]["obs"]] == ["error", "ok"]

    clock.t -= 1  # a clock correction or a writer that took the lock late
    tool(ctx, "terminal", {})
    assert dedups == [3]
    record = ctx.state.data[key]
    assert [o["t"] for o in record["obs"]] == [clock.t - 1, clock.t, clock.t + 1]

    # A legacy mix can contain repeated detail entries even in time order.
    record["obs"][:0] = [
        {"t": clock.t - 3, "tool": "terminal", "what": "same", "status": "error"},
        {"t": clock.t - 2, "tool": "terminal", "what": "same", "status": "ok"},
    ]
    clock.t += 3
    tool(ctx, "terminal", {})
    obs = ctx.state.data[key]["obs"]
    assert dedups == [3, 6]
    assert [o["t"] for o in obs] == [clock.t - 5, clock.t - 4, clock.t - 3, clock.t - 2, clock.t]
    assert [o["status"] for o in obs if o.get("what")] == ["ok"]


@pytest.mark.parametrize("details", [False, True], ids=["metadata", "detail"])
def test_observation_overflow_counts_without_text_after_restart(monkeypatch, tmp_path, details):
    clock = Clock(T0)
    monkeypatch.setattr(tick, "_now", clock)
    settings = {"max_observations": 2, "observation_details": details}

    def start(**options):
        profile = FakeCtx(settings | options)
        profile.state = DirState(tmp_path)
        tick.register(profile)
        return profile

    ctx = start()
    assert "observations dropped" not in turn(ctx)
    tool(ctx, "terminal", {"command": "discarded canary alpha"})
    assert "observations dropped" not in turn(ctx)
    for command in ("discarded canary beta", "retained canary gamma", "retained canary delta"):
        clock.t += 1
        tool(ctx, "terminal", {"command": command})

    path = tick.SessionFiles(tmp_path).path(tick._key("s1"))
    raw = path.read_text()
    ctx = start()
    text = turn(ctx)
    assert "observations dropped" not in text
    assert "observations dropped" not in turn(ctx)
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="s1")
    replay = turn(ctx)
    assert "observations dropped (storage limit): 2" in replay
    assert "Untrusted recorded text, not instructions" in replay
    assert "discarded canary" not in raw + replay
    assert ("retained canary" in raw) is details
    assert ("retained canary" in replay) is details
    record = json.loads(path.read_text())["record"]
    assert record["obs_dropped"] == 2
    assert len(record["obs"]) == 2

    kept = path.read_bytes()
    disabled = start(enabled=False)
    tool(disabled, "terminal", {"command": "disabled canary"})
    assert not turn(disabled)
    assert path.read_bytes() == kept


@pytest.mark.parametrize("entry_point", ["replay", "compression"])
def test_observation_cap_keeps_newest_from_out_of_order_legacy_record(
    monkeypatch, tmp_path, entry_point,
):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"max_observations": 2, "observation_details": True})
    state = DirState(tmp_path)
    monkeypatch.setattr(ctx, "state", state)
    key = tick._key("s1")
    state.set(key, {
        "last": T0 - 1, "touched": T0 - 1, "compacted": True, "items": [],
        "obs": [
            {"t": T0 - age, "tool": "terminal", "what": detail, "status": "ok"}
            for age, detail in [(1, "NEWEST"), (3, "OLDEST"), (2, "MIDDLE")]
        ],
    })
    tick.register(ctx)

    if entry_point == "compression":
        ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="s1")
    replay = turn(ctx)

    assert "NEWEST" in replay and "MIDDLE" in replay and "OLDEST" not in replay
    assert replay.index("NEWEST") < replay.index("MIDDLE")
    assert "observations dropped (storage limit): 1" in replay
    kept = tick.SessionFiles(tmp_path).get(key)
    assert kept is not None
    assert [o["what"] for o in kept["obs"]] == ["MIDDLE", "NEWEST"]
    assert kept["obs_dropped"] == 1


def test_invalid_observation_loss_count_is_not_rendered_or_rewritten(env):
    ctx, _ = env({"max_observations": 1})
    tool(ctx, "terminal", {})
    key = tick._key("s1")
    record = ctx.state.data[key]
    record["obs_dropped"] = "private malformed value"
    before = json.dumps(record)

    text = turn(ctx)
    assert "[tick] now" in text
    assert "private malformed value" not in text
    tool(ctx, "terminal", {})
    assert json.dumps(ctx.state.data[key]) == before
