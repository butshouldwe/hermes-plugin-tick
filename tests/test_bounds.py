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

import re

import pytest

from test_tick import call_tool, env, tick, turn


def _add_due_checks(ctx, count):
    ids = []
    for i in range(count):
        result = call_tool(ctx, action="add", kind="check",
                           text=f"due check {i}", after_minutes=-10)
        assert result["ok"], result
        ids.append(result["id"])
    return ids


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
