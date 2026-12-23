"""Regression gates for the R2/R3 audit findings at the 0.3.2 tip.

R2: with more due checks than ``reconcile_lines``, the renderer showed only
the first ``reconcile_lines`` of them, so a busy session starved its older
reminders permanently, with no note that anything was withheld.

R3: when the ledger filled with unresolved items, ``save`` sliced them off
the end silently. The caller got no error and no way to know what was lost.

Each gate fails on the pre-fix code (see the receipt's red transcript) and
passes with the fix. The two guard tests fail only if a later change breaks
behaviour the fix must preserve.
"""
from __future__ import annotations

import json
import re

import pytest
from test_tick import T0, Clock, DirState, FakeCtx, call_tool, tick, tool, turn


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


def _add_due_checks(ctx, count):
    ids = []
    for i in range(count):
        result = call_tool(ctx, action="add", kind="check",
                           text=f"due check {i}", after_minutes=-10)
        assert result["ok"], result
        ids.append(result["id"])
    return ids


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
    assert "observations dropped (storage limit): 2" in text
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


@pytest.mark.parametrize("entry_point", ["replay", "list", "compression"])
def test_observation_cap_keeps_newest_from_out_of_order_legacy_record(
    monkeypatch, tmp_path, entry_point,
):
    monkeypatch.setattr(tick, "_now", Clock(T0))
    ctx = FakeCtx({"max_observations": 2, "observation_details": True, "ledger": entry_point == "list"})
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

    if entry_point == "list":
        assert call_tool(ctx, action="list")["ok"]
    elif entry_point == "compression":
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


# --- R2: due checks must not starve ---------------------------------------------


def test_every_due_check_surfaces_past_the_reconcile_window(env):
    """R2: all six due checks must render with reconcile_lines=2."""
    ctx, clock = env({"reconcile_lines": 2})
    turn(ctx)
    ids = _add_due_checks(ctx, 6)
    clock.t += 120
    text = turn(ctx)
    missing = [i for i in range(6) if f"due check {i}" not in text]
    assert not missing, f"starved due checks: {missing}"
    for item_id in ids:
        assert f"#{item_id}" in text, f"due item #{item_id} did not render"


def test_a_truncated_due_list_says_how_many_are_withheld(env):
    """R2: if the render window ever cuts the due list, it must say so."""
    ctx, clock = env({"reconcile_lines": 2})
    turn(ctx)
    _add_due_checks(ctx, 6)
    clock.t += 120
    text = turn(ctx)
    shown = sum(1 for i in range(6) if f"due check {i}" in text)
    if shown < 6:
        assert re.search(r"(\d+ more|and \d+ more|more due)", text), (
            "a truncated due list must say how many were withheld"
        )


# --- R3: a full ledger must not evict unresolved items silently -----------------


def test_a_full_ledger_refuses_instead_of_evicting_unresolved_items(env):
    """R3: the earliest unresolved item is never dropped without an error."""
    ctx, _ = env({"max_items": 5})
    turn(ctx)
    for i in range(5):
        assert call_tool(ctx, action="add", kind="open",
                         text=f"unresolved {i}")["ok"]
    result = call_tool(ctx, action="add", kind="open", text="one too many")
    texts = [i["text"] for i in call_tool(ctx, action="list")["items"]]
    assert "unresolved 0" in texts, "earliest unresolved item was silently evicted"
    if "one too many" not in texts:
        assert result.get("ok") is False, (
            "a rejected add must report ok=False, not succeed invisibly"
        )
        assert "max_items" in result.get("error", ""), result


def test_closing_an_item_makes_room_again(env):
    """The fix must keep the ledger usable once the user closes something."""
    ctx, _ = env({"max_items": 3})
    turn(ctx)
    for i in range(3):
        assert call_tool(ctx, action="add", kind="open", text=f"item {i}")["ok"]
    first = call_tool(ctx, action="list")["items"][0]["id"]
    assert call_tool(ctx, action="done", id=first)["ok"]
    result = call_tool(ctx, action="add", kind="open", text="after close")
    assert result.get("ok") is True, result


def test_closed_history_is_evicted_before_unresolved_items(env):
    """Closed items are history; open items are work. Order must respect that."""
    ctx, _ = env({"max_items": 3})
    turn(ctx)
    ids = [call_tool(ctx, action="add", kind="open",
                     text=f"item {i}")["id"] for i in range(3)]
    for item_id in ids[:2]:
        assert call_tool(ctx, action="done", id=item_id)["ok"]
    assert call_tool(ctx, action="add", kind="open", text="newest")["ok"]
    live = [i["text"] for i in call_tool(ctx, action="list")["items"]]
    assert "newest" in live, live
    assert "item 2" in live, f"the remaining unresolved item was evicted: {live}"


@pytest.mark.parametrize("after", [1e307, float("inf"), float("nan"), "-inf"],
                         ids=["overflow-1e307", "posinf", "nan", "neg-inf-str"])
def test_add_refuses_after_minutes_with_non_finite_due(env, after):
    """An add whose computed due is not finite is refused and saves nothing."""
    ctx, _ = env()
    turn(ctx)
    assert call_tool(ctx, action="add", kind="open", text="kept")["ok"]
    before = call_tool(ctx, action="list")["items"]
    result = call_tool(ctx, action="add", kind="check", text="never", after_minutes=after)
    assert result["ok"] is False, result
    assert "after_minutes" in result["error"]
    assert call_tool(ctx, action="list")["items"] == before
    follow = call_tool(ctx, action="add", kind="open", text="after refusal")
    assert follow == {"ok": True, "id": 2}, "a refused add consumed an item id"
