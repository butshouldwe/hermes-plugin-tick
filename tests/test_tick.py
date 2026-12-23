"""Behaviour tests for tick. Each test fails if the feature it names is removed."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import pathlib
import sys
import threading
import time
from datetime import UTC, datetime

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    name = "tick_under_test"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


tick = _load()

# 2026-10-09 23:00:00 UTC == 19:00 EDT (UTC-04:00, daylight time)
T0 = datetime(2026, 10, 9, 23, 0, tzinfo=UTC).timestamp()
MIN = 60.0
HOUR = 3600.0


class FakeState:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return json.loads(json.dumps(self.data.get(key, default)))

    def set(self, key, value):
        self.data[key] = json.loads(json.dumps(value))


class FakeCtx:
    def __init__(self, settings=None):
        self.settings = settings or {}
        self.state = FakeState()
        self.hooks = {}
        self.tools = {}
        self.commands = {}

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def register_hook(self, name, cb):
        self.hooks[name] = cb

    def register_tool(self, name, toolset, schema, handler, **kw):
        self.tools[name] = (toolset, schema, handler, kw)

    def register_command(self, name, handler, **kw):
        self.commands = getattr(self, "commands", {})
        self.commands[name] = handler


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def turn(ctx, sid="s1", model="claude-opus-5-5", parent="", history=None):
    out = ctx.hooks["pre_llm_call"](
        session_id=sid,
        user_message="hi",
        conversation_history=history or [],
        is_first_turn=not history,
        model=model,
        platform="desktop",
        parent_session_id=parent,
    )
    return (out or {}).get("context", "")


def tool(ctx, name, args, sid="s1", status="ok", result="{}"):
    ctx.hooks["post_tool_call"](
        tool_name=name, args=args, result=result, session_id=sid, status=status
    )


def call_tool(ctx, sid="s1", **args):
    handler = ctx.tools["tick"][2]
    return json.loads(handler(args, session_id=sid))


# --- registration and manifest -------------------------------------------------


def test_registers_declared_hooks_and_tool(env):
    ctx, _ = env()
    manifest = (ROOT / "plugin.yaml").read_text()
    for hook in ctx.hooks:
        assert f"- {hook}" in manifest
    assert "- tick" in manifest
    assert set(ctx.hooks) == {"pre_llm_call", "post_tool_call", "pre_auxiliary_call"}


def test_every_setting_is_declared_in_config_schema_and_readme(env):
    manifest = (ROOT / "plugin.yaml").read_text()
    readme = (ROOT / "README.md").read_text()
    for key in tick.DEFAULTS:
        assert f"  {key}:" in manifest, key
        assert f"`{key}`" in readme, key


# --- clock ---------------------------------------------------------------------


def test_clock_line_uses_configured_timezone_with_utc_offset(env):
    ctx, _ = env()
    text = turn(ctx)
    assert "Fri 2026-10-09 19:00 EDT (UTC-04:00)" in text
    assert "2026-10-09T23:00Z" in text


def test_clock_handles_standard_time_offset(env):
    winter = datetime(2026, 1, 15, 17, 30, tzinfo=UTC).timestamp()
    ctx, _ = env(now=winter)
    assert "12:30 EST (UTC-05:00)" in turn(ctx)


def test_invalid_timezone_falls_back_to_utc_instead_of_failing(env):
    ctx, _ = env({"timezone": "Mars/Olympus"})
    assert "19:00" not in turn(ctx)
    assert "23:00 UTC" in turn(ctx, sid="s2")


def test_first_turn_says_new_session(env):
    ctx, _ = env()
    assert "new session" in turn(ctx)


def test_gap_reported_since_previous_turn(env):
    ctx, clock = env()
    turn(ctx)
    clock.t += 3 * HOUR + 12 * MIN
    text = turn(ctx)
    assert "last message 3h12m ago" in text
    assert "(19:00)" in text


def test_gap_survives_restart_through_plugin_state(env, monkeypatch):
    ctx, clock = env()
    turn(ctx)
    saved = ctx.state.data
    ctx2 = FakeCtx({"timezone": "America/New_York"})
    ctx2.state.data = saved
    tick.register(ctx2)
    clock.t += 2 * HOUR
    assert "last message 2h00m ago" in turn(ctx2)


def test_gap_falls_back_to_history_timestamps_when_state_is_empty(env):
    ctx, _clock = env()
    # Host shape: the history passed to pre_llm_call ends with the current message.
    history = [
        {"role": "user", "content": "x", "timestamp": T0 - 26 * HOUR - 60},
        {"role": "assistant", "content": "y", "timestamp": T0 - 26 * HOUR},
        {"role": "user", "content": "hi", "timestamp": T0},
    ]
    text = turn(ctx, history=history)
    assert "last message 1d02h ago" in text


def test_current_message_timestamp_is_not_the_previous_message(env):
    """Regression: a first live turn reported 'last message 0s ago'."""
    ctx, _ = env()
    text = turn(ctx, history=[{"role": "user", "content": "hi", "timestamp": T0}])
    assert "last message" not in text
    assert "[tick] now" in text


def test_resumed_session_gap_triggers_reconcile_on_first_tick_turn(env):
    ctx, _ = env()
    history = [
        {"role": "assistant", "content": "y", "timestamp": T0 - 5 * HOUR},
        {"role": "user", "content": "back", "timestamp": T0},
    ]
    text = turn(ctx, history=history)
    assert "last message 5h00m ago" in text
    assert "re-check" in text.lower() or "stale" in text.lower()


def test_day_label_for_previous_day(env):
    ctx, clock = env()
    turn(ctx)
    clock.t += 20 * HOUR
    assert "(yesterday 19:00)" in turn(ctx)


def test_cutoff_line_matches_model_by_substring(env):
    ctx, _ = env({"cutoffs": {"claude-opus-5": "2026-03"}})
    assert "training cutoff 2026-03" in turn(ctx, model="anthropic/claude-opus-5-5")
    assert "training cutoff" not in turn(ctx, sid="s2", model="gpt-6")


def test_label_is_configurable(env):
    ctx, _ = env({"label": "clock"})
    assert turn(ctx).startswith("[clock]")


def test_clock_off_and_not_stale_injects_nothing(env):
    ctx, clock = env({"clock": False})
    turn(ctx)
    clock.t += 5 * MIN
    assert turn(ctx) == ""


def test_disabled_plugin_injects_nothing(env):
    ctx, _ = env({"enabled": False})
    assert turn(ctx) == ""


# --- stale gap and re-check -----------------------------------------------------


def test_short_gap_has_no_recheck(env):
    ctx, clock = env()
    turn(ctx)
    clock.t += 10 * MIN
    assert "re-check" not in turn(ctx).lower()


def test_stale_gap_adds_configured_recheck_hint(env):
    ctx, clock = env({"recheck_hint": "Re-read the realm state; ticks have advanced."})
    turn(ctx)
    clock.t += 2 * HOUR
    text = turn(ctx)
    assert "stale" in text
    assert "Re-read the realm state; ticks have advanced." in text


def test_stale_threshold_is_configurable(env):
    ctx, clock = env({"stale_after_minutes": 5})
    turn(ctx)
    clock.t += 6 * MIN
    assert "stale" in turn(ctx)


# --- ledger: observations ------------------------------------------------------


def test_observations_listed_after_stale_gap(env):
    # observation_details opts into argument text (#6); default is metadata only.
    ctx, clock = env({"observation_details": True})
    turn(ctx)
    tool(ctx, "terminal", {"command": "gh pr view 19 --repo acme/app"})
    clock.t += 3 * HOUR
    text = turn(ctx)
    assert "gh pr view 19" in text
    assert "3h00m ago" in text


def test_observation_patterns_are_configurable(env):
    ctx, clock = env({"observe": ["browser_*"], "observation_details": True})
    turn(ctx)
    tool(ctx, "terminal", {"command": "ls"})
    tool(ctx, "browser_exec", {"code": "# Open game realm page\nnew_tab(x)"})
    clock.t += 3 * HOUR
    text = turn(ctx)
    assert "ls" not in text.split("Observed")[1]
    assert "Open game realm page" in text


def test_observation_records_failure_status(env):
    ctx, clock = env({"observation_details": True})
    turn(ctx)
    tool(ctx, "terminal", {"command": "make deploy"}, status="error")
    clock.t += 3 * HOUR
    text = turn(ctx)
    # recorded text is JSON-quoted, and the status renders quoted too
    assert "make deploy" in text and "error" in text


def test_repeat_observation_keeps_only_latest(env):
    ctx, clock = env({"observation_details": True})
    turn(ctx)
    tool(ctx, "terminal", {"command": "git status"})
    clock.t += 30 * MIN
    tool(ctx, "terminal", {"command": "git status"})
    clock.t += 2 * HOUR
    text = turn(ctx)
    assert text.count("git status") == 1
    assert "2h00m ago" in text


def test_observations_are_capped(env):
    ctx, clock = env({"max_observations": 3, "reconcile_lines": 10,
                      "observation_details": True})
    turn(ctx)
    for i in range(6):
        tool(ctx, "terminal", {"command": f"cmd{i}"})
    clock.t += 3 * HOUR
    text = turn(ctx)
    assert "cmd0" not in text and "cmd5" in text and "cmd3" in text


def test_tick_tool_calls_are_not_observations(env):
    ctx, clock = env({"observe": ["*"]})
    turn(ctx)
    tool(ctx, "tick", {"action": "list"})
    clock.t += 3 * HOUR
    assert "Observed" not in turn(ctx)


@pytest.mark.parametrize("ledger", [None, False, True], ids=["unset", "false", "true"])
def test_ledger_setting_only_controls_manual_items_and_tool(monkeypatch, tmp_path, caplog, ledger):
    settings = {"max_observations": 2}
    if ledger is not None:
        settings["ledger"] = ledger
    before = T0 - 3 * HOUR
    items = [_item(1, "open", "stored open task"),
             _item(2, "check", "stored due task", due=before),
             _item(3, "open", "stored closed task", done=True)]
    legacy = {"s:s1": _rec(before, items=items)}
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy, now=before,
                          manual_default=False, settings=settings)
    store = _ledger(ctx).files
    assert store.get("s:s1") == legacy["s:s1"], "enabled registration must migrate"
    assert "tick" in ctx.tools, "validator requires the tool to register"
    assert ctx.tools["tick"][3]["check_fn"]() is (ledger is True)
    assert "tz" in ctx.commands

    for tool_name in ("terminal", "web_search", "browser_click"):
        clock.t += MIN
        tool(ctx, tool_name, {"command": "private argument marker"}, status="error")
    row = store.get("s:s1")
    assert row["obs"] == [
        {"t": before + 2 * MIN, "tool": "web_search", "status": "error"},
        {"t": before + 3 * MIN, "tool": "browser_click", "status": "error"},
    ]
    assert row["obs_dropped"] == 1
    assert "private argument marker" not in store.path("s:s1").read_text()

    clock.t = T0
    text = turn(ctx)
    assert "Fri 2026-10-09 19:00 EDT (UTC-04:00)" in text
    assert "reconcile: stale gap (3h00m)" in text
    assert "Observed before this point" in text and "browser_click" in text and "web_search" in text
    assert "observations dropped (storage limit): 1" in text
    assert "private argument marker" not in text and "stored closed task" not in text
    if ledger is True:
        assert "Ledger (open)" in text and "stored open task" in text
        assert "Due checks" in text and "stored due task" in text
        assert "stored open items:" not in text
    else:
        assert text.splitlines().count("[tick] stored open items: 2") == 1
        for hidden in ("Ledger (open)", "Due checks", "stored open task", "stored due task"):
            assert hidden not in text
    warnings = [r.message for r in caplog.records if "deprecated" in r.message]
    assert len(warnings) == int(ledger is True)
    if warnings:
        assert "0.5.0" in warnings[0]
    assert "deprecated" not in text and "0.5.0" not in text


def test_manual_opt_in_requires_a_boolean(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": "false"})
    assert ctx.tools["tick"][3]["check_fn"]() is False


@pytest.mark.parametrize("ledger", [False, True])
def test_empty_observe_records_nothing(monkeypatch, tmp_path, ledger):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": ledger, "observe": []})
    tool(ctx, "terminal", {"command": "not stored"})
    assert not _ledger(ctx).files.path("s:s1").exists()


def test_manual_handler_refuses_while_off_without_writing(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, {"s:s1": _rec(T0)}, settings={"ledger": False})

    def snapshot():
        return {path.relative_to(tmp_path): path.read_bytes()
                for path in tmp_path.rglob("*") if path.is_file()}

    before = snapshot()
    for args in ({"action": "add", "kind": "open", "text": "must not write"},
                 {"action": "done", "id": 1}, {"action": "list"},
                 {"action": "tz", "zone": "Europe/Paris"}):
        assert call_tool(ctx, **args)["ok"] is False
    assert snapshot() == before


def test_master_switch_stops_migration_and_hooks(monkeypatch, tmp_path, caplog):
    legacy = {"s:s1": _rec(T0)}
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, legacy, settings={"enabled": False})
    assert turn(ctx) == ""
    tool(ctx, "terminal", {"command": "not stored"})
    ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="s1")
    assert "tick" not in ctx.tools and "tz" not in ctx.commands
    assert sorted(path.name for path in ctx.state.data_dir.iterdir()) == ["state.json"]
    assert json.loads(ctx.state.path.read_text()) == legacy
    assert not any("deprecated" in r.message for r in caplog.records)


def test_disabled_manual_items_survive_a_turn_and_respect_ttl(monkeypatch, tmp_path):
    items = [_item(1, "open", "keep open"), _item(2, "open", "keep closed", done=True)]
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": False, "max_items": 1})
    store = _ledger(ctx).files
    store.set("s:s1", _rec(T0, items=items))
    store.set("s:idle", _rec(T0 - 29 * 86400, items=[_item(3, "open", "idle")]))
    clock.t += 2 * 86400
    text = turn(ctx)
    assert "[tick] stored open items: 1" in text and "keep open" not in text
    assert store.get("s:s1")["items"] == items
    assert not store.path("s:idle").exists()
    ctx.settings["ledger"] = True
    tick.register(ctx)
    clock.t += 2 * HOUR
    assert "keep open" in turn(ctx)


def test_invalid_manual_collection_does_not_stop_observation_replay(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path, settings={"ledger": False})
    store = _ledger(ctx).files
    before = T0 - 3 * HOUR
    store.set("s:s1", _rec(before, items=True,
                          obs=[{"t": before, "tool": "web_good", "status": "ok"}]))
    text = turn(ctx)
    assert "[tick] stored open items: unknown" in text and "web_good" in text
    assert store.get("s:s1")["items"] is True


# --- ledger: commitments (tick tool) ---------------------------------------------


def test_tick_tool_adds_and_lists_items(env):
    ctx, _ = env()
    r = call_tool(ctx, action="add", kind="decision", text="Use tick as the plugin name")
    assert r["ok"] and r["id"] == 1
    items = call_tool(ctx, action="list")["items"]
    assert items[0]["text"] == "Use tick as the plugin name"


def test_open_items_shown_after_stale_gap_and_done_items_hidden(env):
    ctx, clock = env()
    turn(ctx)
    call_tool(ctx, action="add", kind="open", text="review verdict on PR 3")
    call_tool(ctx, action="add", kind="open", text="already closed thing")
    call_tool(ctx, action="done", id=2)
    clock.t += 3 * HOUR
    text = turn(ctx)
    assert "review verdict on PR 3" in text
    assert "already closed thing" not in text


def test_due_check_surfaces_even_without_stale_gap(env):
    ctx, clock = env()
    turn(ctx)
    call_tool(ctx, action="add", kind="check", text="PR 19 CI", after_minutes=10)
    clock.t += 5 * MIN
    assert "PR 19 CI" not in turn(ctx)
    clock.t += 6 * MIN
    text = turn(ctx)
    assert "Due" in text and "PR 19 CI" in text


def test_tool_rejects_bad_input_with_message(env):
    ctx, _ = env()
    assert call_tool(ctx, action="add", kind="nope", text="x")["ok"] is False
    assert call_tool(ctx, action="add", kind="open", text="")["ok"] is False
    assert call_tool(ctx, action="done", id=99)["ok"] is False
    assert call_tool(ctx, action="explode")["ok"] is False


def test_tool_schema_lists_actions_and_kinds(env):
    ctx, _ = env()
    schema = ctx.tools["tick"][1]
    props = schema["parameters"]["properties"]
    assert set(props["action"]["enum"]) == {"add", "done", "list", "tz"}
    assert set(props["kind"]["enum"]) == {"decision", "open", "check"}


def test_sessions_are_isolated(env):
    ctx, _ = env()
    call_tool(ctx, sid="a", action="add", kind="open", text="only in a")
    assert call_tool(ctx, sid="b", action="list")["items"] == []


# --- compaction re-grounding ---------------------------------------------------


@pytest.mark.parametrize("ledger", [None, False, True], ids=["unset", "false", "true"])
def test_compaction_triggers_reconcile_on_next_turn_only(monkeypatch, tmp_path, ledger):
    settings = {} if ledger is None else {"ledger": ledger}
    legacy = {"s:s1": _rec(T0, items=[_item(1, "decision", "Ship v0.1 first")])}
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy, manual_default=False, settings=settings)
    turn(ctx)
    tool(ctx, "mcp_before_compaction", {"command": "private argument"})
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="s1")
    clock.t += MIN
    text = turn(ctx)
    assert "reconcile: context was compacted" in text and "mcp_before_compaction" in text
    assert ("Ship v0.1 first" in text) is (ledger is True)
    assert ("stored open items: 1" in text) is (ledger is not True)
    assert "private argument" not in text
    clock.t += MIN
    afterward = turn(ctx)
    assert "reconcile:" not in afterward and "mcp_before_compaction" not in afterward
    assert "Ship v0.1 first" not in afterward


def test_other_aux_tasks_do_not_trigger_reconcile(env):
    ctx, clock = env()
    turn(ctx)
    call_tool(ctx, action="add", kind="decision", text="Ship v0.1 first")
    ctx.hooks["pre_auxiliary_call"](aux_task="title_generation", session_id="s1")
    clock.t += 1 * MIN
    assert "Ship v0.1 first" not in turn(ctx)


# --- fail-open ----------------------------------------------------------------


def test_hooks_fail_open_on_broken_state(env):
    ctx, _clock = env()

    def boom(*a, **k):
        raise RuntimeError("disk gone")

    ctx.state.get = boom
    ctx.state.set = boom
    assert turn(ctx) is not None
    tool(ctx, "terminal", {"command": "ls"})
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="s1")
    assert call_tool(ctx, action="list")["ok"] is False


def test_odd_session_ids_are_stored_safely(env):
    ctx, clock = env()
    turn(ctx, sid="telegram:-100123/thread 7")
    clock.t += 2 * HOUR
    assert "last message 2h00m ago" in turn(ctx, sid="telegram:-100123/thread 7")
    for key in ctx.state.data:
        assert len(key) <= 128 and "/" not in key and " " not in key


def test_manifest_defaults_match_code_defaults():
    yaml = pytest.importorskip("yaml")
    schema = yaml.safe_load((ROOT / "plugin.yaml").read_text())["config_schema"]
    assert set(schema) == set(tick.DEFAULTS)
    for key, spec in schema.items():
        assert spec["default"] == tick.DEFAULTS[key], key


# --- Review regressions (v0.1) ------------------------------------------------------


class RacyState(FakeState):
    """Snapshot reads with individually atomic get/set: the shape that loses updates
    when the plugin's load-modify-save is not serialized. A barrier forces overlap."""

    def __init__(self, parties):
        super().__init__()
        import threading

        self.barrier = threading.Barrier(parties, timeout=0.3)

    def get(self, key, default=None):
        snap = super().get(key, default)
        with contextlib.suppress(Exception):  # serialized callers never meet
            self.barrier.wait()
        return snap


def test_concurrent_observations_and_adds_all_survive(env):
    import threading

    ctx, _ = env({"observation_details": True})
    ctx.state = RacyState(4)
    tick.register(ctx)  # rebind to the racy state
    jobs = [
        lambda: tool(ctx, "terminal", {"command": "one"}),
        lambda: tool(ctx, "terminal", {"command": "two"}),
        lambda: call_tool(ctx, action="add", kind="open", text="A"),
        lambda: call_tool(ctx, action="add", kind="open", text="B"),
    ]
    threads = [threading.Thread(target=j) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    data = ctx.state.data["s:s1"]
    assert sorted(o["what"] for o in data["obs"]) == ["one", "two"]
    assert sorted(i["text"] for i in data["items"]) == ["A", "B"]
    assert sorted(i["id"] for i in data["items"]) == [1, 2]


def test_child_keeps_own_entries_written_before_first_turn(env):
    ctx, clock = env({"observation_details": True})
    turn(ctx, sid="old")
    call_tool(ctx, sid="old", action="add", kind="open", text="parent item")
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="old")
    tool(ctx, "terminal", {"command": "child obs"}, sid="new")
    call_tool(ctx, sid="new", action="add", kind="check", text="child check", after_minutes=0)
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="new")
    clock.t += 60
    text = turn(ctx, sid="new", parent="old")
    assert "parent item" not in text and "child obs" in text and "child check" in text
    items = call_tool(ctx, sid="new", action="list")["items"]
    assert sorted(i["id"] for i in items) == [2]
    assert call_tool(ctx, sid="new", action="add", kind="open", text="next")["id"] == 3



def test_hashed_and_raw_session_keys_cannot_alias():
    odd = "telegram:-100123/thread 7"
    hashed = tick._key(odd)
    alias = hashed.split(":", 1)[1]
    assert tick._key(alias) != hashed
    assert tick._key("h:" + alias) != hashed


def test_master_switch_disables_tool(env):
    ctx, _ = env({"enabled": False})
    assert "tick" not in ctx.tools
    handler = tick.Tick(ctx).tool
    assert json.loads(handler({"action": "add", "kind": "open", "text": "x"}, session_id="s1"))["ok"] is False


def test_child_closes_only_its_own_item_by_id(env):
    """A child can close an item by its own ID without changing the parent."""
    ctx, clock = env()
    turn(ctx, sid="old")
    parent_id = call_tool(ctx, sid="old", action="add", kind="open", text="parent obligation")["id"]
    ctx.hooks["pre_auxiliary_call"](aux_task="compression", session_id="old")
    child_id = call_tool(ctx, sid="new", action="add", kind="check", text="child check",
                         after_minutes=0)["id"]
    assert child_id != parent_id
    clock.t += 60
    turn(ctx, sid="new", parent="old")
    assert not call_tool(ctx, sid="new", action="done", id=parent_id)["ok"]
    assert call_tool(ctx, sid="new", action="done", id=child_id)["ok"]
    open_items = call_tool(ctx, sid="new", action="list")["items"]
    assert open_items == []
    assert call_tool(ctx, sid="old", action="list")["items"][0]["id"] == parent_id



# housekeeping ----------------------------------------------------------------------


class FileState:
    """File-backed like the real ctx.state: every get() parses the whole file."""

    def __init__(self, path):
        self.path = path
        self.gets = 0
        path.write_text("{}")

    def _all(self):
        return json.loads(self.path.read_text())

    def get(self, key, default=None):
        self.gets += 1
        return self._all().get(key, default)

    def set(self, key, value):
        data = self._all()
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
        self.path.write_text(json.dumps(data))


def _gc_env(env, tmp_path, fresh=200, expired=3):
    ctx, _clock = env(now=T0)
    st = FileState(tmp_path / "state.json")
    old = T0 - 31 * 86400
    data = {f"s:fresh{i}": {"touched": T0 - HOUR} for i in range(fresh)}
    data.update({f"s:old{i}": {"touched": old} for i in range(expired)})
    data["cfg:other"] = {"touched": old}  # not a session record: never collected
    st.path.write_text(json.dumps(data))
    ctx.state = st
    return ctx, st


def test_gc_drops_only_expired_session_records(env, tmp_path):
    ctx, st = _gc_env(env, tmp_path)
    turn(ctx, sid="s:trigger")
    left = st._all()
    assert not [k for k in left if k.startswith("s:old")]
    assert sum(k.startswith("s:fresh") for k in left) == 200
    assert "cfg:other" in left


def test_gc_reads_the_store_once_not_once_per_key(env, tmp_path, monkeypatch):
    # Before 0.2.3 gc called state.get() for every key, and each get re-parses the
    # file: on a store with thousands of sessions that was minutes of CPU under
    # the ledger lock, long enough to stall every hook in the process.
    ctx, st = _gc_env(env, tmp_path, fresh=200, expired=50)
    parses = []
    parse = json.load

    def count(fh, *args, **kwargs):
        if str(fh.name) == str(st.path):
            parses.append(fh.name)
        return parse(fh, *args, **kwargs)

    monkeypatch.setattr(json, "load", count)
    ctx.hooks["pre_llm_call"].__self__._gc()
    assert len(parses) + st.gets == 2  # GC's scan and locked batch


def test_gc_keeps_a_candidate_touched_after_the_snapshot(env, tmp_path, monkeypatch):
    ctx, st = _gc_env(env, tmp_path, fresh=0, expired=1)
    locked = tick._bounded

    def touch_before_lock(key, *args, **kw):
        if key == "s:old0":  # a turn touched it between the snapshot and the recheck
            st.path.write_text(json.dumps({**st._all(), "s:old0": {"touched": T0}}))
        return locked(key, *args, **kw)

    monkeypatch.setattr(tick, "_bounded", touch_before_lock)
    turn(ctx, sid="s:trigger")
    assert "s:old0" in st._all()


# storage: one file per session (0.3.0) ---------------------------------------------


class DirState(FileState):
    """Shaped like the host's PluginState: a data_dir, whole-file get and set, atomic
    replace, and a None tombstone instead of a delete."""

    def __init__(self, root):
        root.mkdir(parents=True, exist_ok=True)
        super().__init__(root / "state.json")
        self.data_dir = root
        self.sets = 0

    def set(self, key, value):
        self.sets += 1
        data = self._all()
        data[key] = value
        tmp = self.path.with_name("state.json.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path)


def _dir_ctx(monkeypatch, tmp_path, legacy=None, now=T0, *, manual_default=True, settings=None):
    clock = Clock(now)
    monkeypatch.setattr(tick, "_now", clock)
    config = {"timezone": "America/New_York"}
    if manual_default:
        config["ledger"] = True  # Older storage tests exercise manual writes and renders.
    config.update(settings or {})
    ctx = FakeCtx(config)
    ctx.state = DirState(tmp_path / "plugin-data")
    if legacy:
        ctx.state.path.write_text(json.dumps(legacy))
    tick.register(ctx)
    return ctx, clock


def _ledger(ctx):
    return ctx.hooks["pre_llm_call"].__self__.ledger


def test_overlapping_turn_does_not_move_session_time_back(monkeypatch, tmp_path):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, now=T0 - 10)
    turn(ctx)
    ledger = _ledger(ctx)
    files = ledger.files
    locked = ledger._locked
    later = T0 + 2
    last_after_b = None

    @contextlib.contextmanager
    def interleave(key):
        nonlocal last_after_b
        # Finish the second turn before the first acquires the real lock.
        monkeypatch.setattr(ledger, "_locked", locked)
        clock.t = later
        turn(ctx)
        last_after_b = files.get(key)["last"]
        with locked(key):
            yield

    clock.t = T0
    monkeypatch.setattr(ledger, "_locked", interleave)
    turn(ctx)
    assert last_after_b == later
    assert files.get("s:s1")["last"] >= later

    clock.t = later + 3599
    text = turn(ctx)
    assert "[tick] now" in text
    assert "reconcile: stale gap" not in text


def test_clock_only_turn_uses_time_after_lock_timeout(env, monkeypatch):
    ctx, clock = env(now=T0 + 59)

    def timeout(_key):
        clock.t += 5
        raise TimeoutError("session lock timed out")

    monkeypatch.setattr(_ledger(ctx), "_locked", timeout)
    assert "2026-10-09T23:01Z" in turn(ctx)


def _rec(touched, **kw):
    return {"touched": touched, "last": kw.pop("last", touched), "obs": [], "items": [], **kw}


def _item(id_, kind, text, **kw):
    return {"id": id_, "kind": kind, "text": text, "t": T0, **kw}


def _ordered_gc_env(env, monkeypatch, tmp_path, backend, records):
    """Scan in insertion order on both stores, independent of directory order."""
    if backend == "legacy":
        ctx, _ = env()
        store = ctx.state = FileState(tmp_path / "state.json")
        store.path.write_text(json.dumps(records))
    else:
        ctx, _ = _dir_ctx(monkeypatch, tmp_path)
        store = _ledger(ctx).files
        for key, record in records.items():
            store.set(key, record)
        order = {store.path(k).name: i for i, k in enumerate(records)}
        scandir = os.scandir

        def ordered_scan(path):
            if path != store.dir:
                return scandir(path)
            with scandir(path) as entries:
                return sorted(entries, key=lambda e: order.get(e.name, len(order)))

        monkeypatch.setattr(tick.os, "scandir", ordered_scan)
    return ctx, store


@pytest.mark.parametrize("backend", ["files", "legacy"])
@pytest.mark.parametrize("phase", ["scan", "recheck"])
def test_gc_keeps_unknown_age_and_collects_later_expired(env, monkeypatch, tmp_path, backend, phase):
    cutoff = T0 - 30 * 86400
    kept = {
        "s:false": {"touched": False},
        "s:null": {"touched": None},
        "s:true": {"touched": True},
        "s:missing": {},
        "s:string": {"touched": "0"},
        "s:nan": {"touched": float("nan")},
        "s:inf": {"touched": float("inf")},
        "s:neg_inf": {"touched": float("-inf")},
        "s:huge": {"touched": 10**400},
        "s:neg_huge": {"touched": -(10**400)},
        "s:boundary": {"touched": cutoff},
        "s:fresh": {"touched": T0 - HOUR},
        "s:future": {"touched": sys.float_info.max},
    }
    expired = {
        "s:expired": {"touched": cutoff - 0.5},
        "s:epoch": {"touched": 0},
        "h:old": {"touched": -sys.float_info.max},
    }
    records = {**kept, **expired}
    if phase == "recheck":
        records.update({key: {"touched": cutoff - 1} for key in kept})
    ctx, store = _ordered_gc_env(env, monkeypatch, tmp_path, backend, records)
    real_bounded, locks = tick._bounded, []

    def bounded(name, lock_file, wait=None):
        if name in records:
            locks.append((name, lock_file, wait))
            if phase == "recheck" and name in kept:
                # A writer replaces the expired record between scan and acquisition.
                store.set(name, kept[name])
        return real_bounded(name, lock_file, wait=wait)

    monkeypatch.setattr(tick, "_bounded", bounded)
    assert "[tick] now" in turn(ctx, sid="trigger")
    for key, record in kept.items():
        assert json.dumps(store.get(key)) == json.dumps(record), key  # NaN != NaN
    for key in expired:
        assert store.get(key) is None, key
    candidates = records if phase == "recheck" else expired
    assert locks == [(key, store.lock_file(key) if backend == "files" else None, 0)
                     for key in candidates]


def test_hooks_do_not_parse_or_rewrite_the_shared_store(monkeypatch, tmp_path):
    # 0.2.x kept every session in ctx.state, so each hook parsed and rewrote the whole
    # file under one profile lock, even for a multi-megabyte store with thousands of sessions.
    legacy = {f"s:old{i}": _rec(T0 - HOUR) for i in range(50)}
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy)
    st = ctx.state
    st.gets = st.sets = 0
    for _ in range(10):
        turn(ctx, sid="s1")
        tool(ctx, "terminal", {"command": "ls"}, sid="s1")
        clock.t += MIN
    assert st.sets == 0
    assert st.gets <= 2  # the two client-zone keys, read once, then cached on the file stat


def _hold(led, sid):
    entered, release = threading.Event(), threading.Event()

    def run():
        with led.update(sid):
            entered.set()
            release.wait(10)

    th = threading.Thread(target=run)
    th.start()
    assert entered.wait(5)
    return release, th


def test_a_busy_session_never_blocks_another_session(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)
    led = _ledger(ctx)
    files = getattr(led, "files", None)
    a, b = "busy", "other"
    if files is not None:  # pick a session on another lock stripe
        b = next(s for s in (f"other{i}" for i in range(500))
                 if files.lock_file(tick._key(s)) != files.lock_file(tick._key(a)))
    release, th = _hold(led, a)
    start = time.monotonic()
    text = turn(ctx, sid=b)
    took = time.monotonic() - start
    release.set()
    th.join()
    assert "[tick] now" in text
    assert took < 1.0


def test_a_hook_gives_up_on_a_busy_lock_and_fails_open(monkeypatch, tmp_path):
    monkeypatch.setattr(tick, "LOCK_WAIT_S", 0.2, raising=False)
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)
    led = _ledger(ctx)
    release, th = _hold(led, "busy")  # held by a thread in this process
    start = time.monotonic()
    text = turn(ctx, sid="busy")
    took = time.monotonic() - start
    release.set()
    th.join()
    assert "[tick] now" in text  # clock only; the turn is never blocked
    assert took < 2.0

    import fcntl  # held by another process: a separate open file description
    with open(led.files.lock_file(tick._key("busy")), "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        start = time.monotonic()
        tool(ctx, "terminal", {"command": "ls"}, sid="busy")
        assert time.monotonic() - start < 2.0


def test_gc_drops_expired_session_files_without_touching_the_store(monkeypatch, tmp_path):
    legacy = {f"s:fresh{i}": _rec(T0 - HOUR) for i in range(20)}
    legacy.update({f"s:old{i}": _rec(T0 - 29 * 86400) for i in range(3)})
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy)
    files = _ledger(ctx).files
    turn(ctx, sid="trigger")  # first gc pass: nothing is past the TTL yet
    assert files.get("s:old0") is not None
    ctx.state.sets = 0
    clock.t += 2 * 86400  # old* are now 31 days idle, fresh* 2 days
    turn(ctx, sid="trigger")
    assert [k for k in ("s:old0", "s:old1", "s:old2") if files.get(k) is not None] == []
    assert all(files.get(f"s:fresh{i}") is not None for i in range(20))
    assert ctx.state.sets == 0


def test_files_gc_keeps_a_session_touched_after_the_scan(monkeypatch, tmp_path):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, {"s:old0": _rec(T0 - 29 * 86400)})
    turn(ctx, sid="trigger")
    files = _ledger(ctx).files
    clock.t += 2 * 86400
    target, real_read, seen = files.path("s:old0"), tick.SessionFiles.read, []

    def read(path):
        doc = real_read(path)
        if str(path) == str(target) and not seen:  # a turn touches it after the scan read
            seen.append(1)
            files.set("s:old0", _rec(clock.t))
        return doc

    monkeypatch.setattr(tick.SessionFiles, "read", staticmethod(read))
    turn(ctx, sid="trigger")
    assert seen and files.get("s:old0") is not None


def test_files_gc_prefilters_only_verified_recent_files(monkeypatch, tmp_path):
    ctx, clock = _dir_ctx(monkeypatch, tmp_path)
    plugin = ctx.hooks["pre_llm_call"].__self__
    files = plugin.ledger.files
    cutoff = clock.t - 30 * 86400
    mtimes = {
        "s:fresh": clock.t - HOUR,
        "s:margin": cutoff - HOUR + 1,
        "s:boundary": cutoff - HOUR,
        "s:future": clock.t + HOUR,
        "s:stat-error": clock.t - HOUR,
        "s:restored": clock.t - HOUR,
    }
    for key, mtime in mtimes.items():
        files.set(key, _rec(cutoff + HOUR))
        os.utime(files.path(key), (mtime, mtime))
    plugin._gc_files(files)  # establish what the file contents say, not what mtime suggests

    for key in ("s:restored", "s:copied"):
        files.set(key, _rec(cutoff - 1))
        os.utime(files.path(key), (clock.t - HOUR, clock.t - HOUR))
    files.set("s:unknown", _rec(False))
    os.utime(files.path("s:unknown"), (cutoff - HOUR, cutoff - HOUR))
    files.retire("s:tombstone")
    os.utime(files.path("s:tombstone"), (clock.t - HOUR, clock.t - HOUR))

    original_read, original_scan = tick.SessionFiles.read, os.scandir
    reads = set()

    def read(path):
        reads.add(pathlib.Path(path).name)
        return original_read(path)

    class UnreadableStat:
        def __init__(self, entry):
            self.name, self.path = entry.name, entry.path

        def stat(self, **kwargs):
            raise PermissionError("fixture cannot stat this file")

    def scan(path):
        with original_scan(path) as entries:
            failing = files.path("s:stat-error").name
            return [UnreadableStat(e) if e.name == failing else e for e in entries]

    monkeypatch.setattr(tick.SessionFiles, "read", staticmethod(read))
    monkeypatch.setattr(tick.os, "scandir", scan)
    plugin._gc_files(files)
    parsed = {"s:boundary", "s:future", "s:stat-error", "s:restored",
              "s:copied", "s:unknown", "s:tombstone"}
    assert reads == {files.path(key).name for key in parsed}
    assert all(files.get(key) is not None for key in ("s:fresh", "s:margin", "s:unknown"))
    assert all(not files.path(key).exists() for key in ("s:restored", "s:copied", "s:tombstone"))

    # A cached age must still expire at the current cutoff on the next pass.
    clock.t += HOUR + 1
    plugin._gc_files(files)
    assert files.get("s:fresh") is None
    assert files.get("s:unknown") == _rec(False)


def test_zone_cache_rereads_after_the_store_file_changes(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)
    assert "set by you" not in turn(ctx, sid="z")
    ctx.state.set("client:override", {"tz": "Europe/Paris", "set": T0, "until": None})
    assert "set by you" in turn(ctx, sid="z")


# round 2: faults never replace a ledger or stall gc ------------------


def test_an_unreadable_session_file_fails_open_and_is_left_alone(monkeypatch, tmp_path):
    ctx, _ = _dir_ctx(monkeypatch, tmp_path)
    call_tool(ctx, sid="s1", action="add", kind="open", text="keep me")
    path = _ledger(ctx).files.path("s:s1")
    path.write_bytes(b'{"key": "s:s1", "record": {"items": [')  # torn or damaged
    before = path.read_bytes()
    assert "[tick] now" in turn(ctx, sid="s1")  # clock only
    tool(ctx, "terminal", {"command": "ls"}, sid="s1")
    assert call_tool(ctx, sid="s1", action="list")["ok"] is False
    assert path.read_bytes() == before


def test_fallback_gc_never_loses_a_write_made_during_its_recheck(env, tmp_path, monkeypatch):
    from tick_under_test import migration

    ctx, clock = env({"session_ttl_days": 30})
    st = ctx.state = FileState(tmp_path / "state.json")  # a store path, no data_dir
    call_tool(ctx, sid="busy", action="add", kind="open", text="mine")
    clock.t += 31 * 86400  # idle past the TTL: a gc candidate
    real_read, main, workers = migration._read_store, threading.current_thread(), []

    def read(path):
        snapshot = real_read(path)
        if path == st.path and "s:trigger" in snapshot and threading.current_thread() is main:
            # Under GC's candidate lock, an add for the same session must wait.
            w = threading.Thread(target=call_tool, args=(ctx,),
                                 kwargs=dict(sid="busy", action="add", kind="open", text="new"))
            workers.append(w)
            w.start()
            w.join(0.5)
        return snapshot

    monkeypatch.setattr(migration, "_read_store", read)
    turn(ctx, sid="trigger")
    assert len(workers) == 1
    workers[0].join(10)
    assert not workers[0].is_alive()
    rec = st._all().get("s:busy")
    assert rec is not None and "new" in [i["text"] for i in rec["items"]]


def test_files_gc_skips_busy_sessions_without_adding_up_waits(monkeypatch, tmp_path):
    legacy = {f"s:old{i}": _rec(T0 - 29 * 86400) for i in range(7)}
    ctx, clock = _dir_ctx(monkeypatch, tmp_path, legacy)
    turn(ctx, sid="trigger")
    clock.t += 2 * 86400
    files = _ledger(ctx).files
    import fcntl
    handles = []
    for lf in {files.lock_file(f"s:old{i}") for i in range(7)}:  # another process holds them
        fh = open(lf, "a+")
        fcntl.flock(fh, fcntl.LOCK_EX)
        handles.append(fh)
    held = {files.lock_file(f"s:old{i}") for i in range(7)}
    sid = next(s for s in (f"t{i}" for i in range(500)) if files.lock_file(tick._key(s)) not in held)
    try:
        start = time.monotonic()
        turn(ctx, sid=sid)
        took = time.monotonic() - start
    finally:
        [fh.close() for fh in handles]
    assert took < 2.0
    assert all(files.get(f"s:old{i}") is not None for i in range(7))


def test_a_disabled_plugin_does_not_migrate(monkeypatch, tmp_path):
    clock = Clock(T0)
    monkeypatch.setattr(tick, "_now", clock)
    ctx = FakeCtx({"timezone": "America/New_York", "enabled": False})
    ctx.state = DirState(tmp_path / "plugin-data")
    ctx.state.path.write_text(json.dumps({"s:a": _rec(T0 - HOUR)}))
    tick.register(ctx)
    assert not (tmp_path / "plugin-data" / "sessions").exists()


# --- state internals ------------------------------------------------------------


def test_session_get_refuses_a_file_holding_another_key(tmp_path):
    files = tick.SessionFiles(tmp_path)
    files.set("s:one", {"touched": T0})
    files.path("s:one").write_text(json.dumps({"key": "s:two", "record": {"touched": T0}}))
    with pytest.raises(ValueError):
        files.get("s:one")
    # The same document is still readable under the key it names.
    files.set("s:two", {"touched": T0})
    assert files.get("s:two") == {"touched": T0}


def test_register_builds_settings_once(monkeypatch):
    seen = []

    class CountingSettings(tick.Settings):
        def __init__(self, ctx):
            seen.append(1)
            super().__init__(ctx)

    monkeypatch.setattr(tick, "Settings", CountingSettings)
    ctx = FakeCtx({"timezone": "America/New_York"})
    tick.register(ctx)
    assert len(seen) == 1


def test_an_interrupted_acquire_drops_the_pool_reference(monkeypatch):
    monkeypatch.setattr(tick, "_THREAD_LOCKS_CAP", 0, raising=False)  # any leak would survive eviction
    tick._THREAD_LOCKS.clear()

    class Interrupted(BaseException):
        pass

    class ExplodingLock:
        def acquire(self, *args, **kwargs):
            raise Interrupted

        def release(self):
            raise AssertionError("release must not run after a failed acquire")

    try:
        entry = [ExplodingLock(), 0]
        with tick._THREAD_LOCKS_GUARD:
            tick._THREAD_LOCKS["tick:test:boom"] = entry
        with pytest.raises(Interrupted), tick._bounded("tick:test:boom", None, wait=1):
            pass
        assert entry[1] == 0
        assert "tick:test:boom" not in tick._THREAD_LOCKS
    finally:
        tick._THREAD_LOCKS.clear()


def test_thread_lock_pool_stays_bounded(monkeypatch):
    monkeypatch.setattr(tick, "_THREAD_LOCKS_CAP", 32, raising=False)
    tick._THREAD_LOCKS.clear()
    try:
        for i in range(200):
            with tick._bounded(f"tick:test:{i}", None, wait=0.5):
                pass
        assert 0 < len(tick._THREAD_LOCKS) <= 32
    finally:
        tick._THREAD_LOCKS.clear()


def test_thread_lock_pool_eviction_never_breaks_exclusion(monkeypatch):
    monkeypatch.setattr(tick, "_THREAD_LOCKS_CAP", -1, raising=False)  # maximal eviction pressure
    tick._THREAD_LOCKS.clear()
    depth = [0]
    overlaps = []
    completed = [0]
    failures = []
    n = 6
    barrier = threading.Barrier(n)

    def worker():
        try:
            barrier.wait()
            for _ in range(200):
                with tick._bounded("tick:test:hot", None, wait=30):
                    depth[0] += 1
                    if depth[0] != 1:
                        overlaps.append(depth[0])
                    time.sleep(0.001)  # widen the window so a second entry cannot hide
                    depth[0] -= 1
                completed[0] += 1
        except BaseException as exc:  # a dead worker must fail the test, not hide
            failures.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    try:
        assert failures == []
        assert completed[0] == n * 200
        assert overlaps == []
    finally:
        tick._THREAD_LOCKS.clear()
