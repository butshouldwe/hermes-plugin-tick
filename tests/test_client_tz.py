"""v0.2 behaviour: the clock follows the user's client zone, not the host's."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest
from test_tick import HOUR, T0, Clock, DirState, FakeCtx, call_tool, tick, turn

ROOT = pathlib.Path(__file__).resolve().parents[1]
DAY = 24 * HOUR


def device(ctx, zone, seen):
    ctx.state.set("client:device", {"tz": zone, "seen": seen, "source": "desktop"})


@pytest.mark.parametrize("ledger", [False, True])
def test_turn_resolves_home_zone_once(env, monkeypatch, ledger):
    ctx, _ = env({"ledger": ledger})
    device(ctx, "America/Los_Angeles", T0)
    calls = []
    original = tick._resolve_tz

    def resolve(name):
        calls.append(name)
        return original(name)

    monkeypatch.setattr(tick, "_resolve_tz", resolve)
    assert "your device" in turn(ctx)
    assert calls == ["America/New_York"]


@pytest.mark.parametrize("unreadable", [False, True], ids=["device", "unreadable"])
@pytest.mark.parametrize("ledger", [False, True])
def test_failed_ledger_save_reuses_turn_zone(monkeypatch, tmp_path, unreadable, ledger):
    ctx = FakeCtx({"timezone": "America/New_York", "ledger": ledger})
    state = DirState(tmp_path)
    monkeypatch.setattr(ctx, "state", state)
    monkeypatch.setattr(tick, "_now", Clock(T0))
    device(ctx, "America/Los_Angeles", T0)
    tick.register(ctx)
    files = tick.SessionFiles(tmp_path)
    files.set("s:s1", {"last": T0 - 2 * HOUR, "touched": T0, "obs": [], "items": [
        {"id": 1, "kind": "check", "text": "unsaved ledger canary", "t": T0, "due": T0 - 1},
    ]})
    path = files.path("s:s1")
    original = path.read_bytes()

    calls, reads, saves = [], [], []
    resolve_tz = tick._resolve_tz
    real_open = pathlib.Path.open

    def resolve(name):
        calls.append(name)
        return resolve_tz(name)

    def observe_open(path, *args, **kwargs):
        if path == state.path:
            reads.append(path.name)
            if unreadable:
                raise PermissionError("fixture: zone store unavailable")
        return real_open(path, *args, **kwargs)

    def fail_save(files, key, record):
        saves.append((key, record["last"]))
        raise OSError("fixture: session save failed")

    monkeypatch.setattr(tick, "_resolve_tz", resolve)
    monkeypatch.setattr(pathlib.Path, "open", observe_open)
    monkeypatch.setattr(tick.SessionFiles, "set", fail_save)
    text = turn(ctx)

    assert saves == [(tick._key("s1"), T0)]
    assert ("19:00 EDT" if unreadable else "16:00 PDT") in text
    assert ("your device" in text) is not unreadable
    assert "unsaved ledger canary" not in text
    assert "stored open items: 1" not in text
    assert path.read_bytes() == original
    assert (calls, reads) == (["America/New_York"], ["state.json"])


def test_cold_zone_resolution_reads_both_candidates_in_one_open(monkeypatch, tmp_path):
    ctx = FakeCtx({"timezone": "America/New_York"})
    state = DirState(tmp_path)
    monkeypatch.setattr(ctx, "state", state)
    # A malformed override must not hide a good device entry in the same snapshot.
    ctx.state.set("client:override", {"tz": "Europe/Paris", "until": "tomorrow"})
    device(ctx, "America/Los_Angeles", T0)
    plugin = tick.Tick(ctx)
    real_open = pathlib.Path.open
    reads = []

    def observe_open(path, *args, **kwargs):
        if path == state.path:
            reads.append(path.name)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "open", observe_open)
    zone, source = plugin.resolve_zone(T0)
    assert (zone.key, source) == ("America/Los_Angeles", "device")
    assert reads == ["state.json"]

    # The same snapshot is cached, but freshness is evaluated on every turn.
    assert plugin.resolve_zone(T0 + 73 * HOUR)[1] == "home"
    assert reads == ["state.json"]


def test_unreadable_zone_snapshot_keeps_home_clock(monkeypatch, tmp_path):
    ctx = FakeCtx({"timezone": "America/New_York"})
    state = DirState(tmp_path)
    monkeypatch.setattr(ctx, "state", state)
    state.set("client:override", {"tz": "Europe/Paris", "until": None})
    tick.register(ctx)
    assert "set by you" in turn(ctx)

    state.set("client:override", None)
    load = tick.json.load

    def decode(handle, *args, **kwargs):
        if pathlib.Path(handle.name) == state.path:
            raise RecursionError("fixture exceeded JSON nesting limit")
        return load(handle, *args, **kwargs)

    monkeypatch.setattr(tick.json, "load", decode)
    text = turn(ctx)
    assert "[tick] now" in text
    assert "set by you" not in text


# --- resolution order -----------------------------------------------------------


def test_home_zone_when_no_client_report(env):
    ctx, _ = env()
    text = turn(ctx)
    assert "19:00 EDT (UTC-04:00)" in text
    assert "home" not in text and "your device" not in text


def test_fresh_device_report_wins_and_home_is_shown(env):
    ctx, _ = env()
    device(ctx, "America/Los_Angeles", T0 - HOUR)
    text = turn(ctx)
    assert "16:00 PDT (UTC-07:00, your device)" in text
    assert "home 19:00 EDT" in text
    assert "2026-10-09T23:00Z" in text


def test_device_report_in_home_zone_shows_single_zone(env):
    ctx, _ = env()
    device(ctx, "America/New_York", T0 - HOUR)
    text = turn(ctx)
    assert "19:00 EDT (UTC-04:00)" in text and "home" not in text


def test_stale_device_report_is_ignored(env):
    ctx, _ = env({"device_max_age_hours": 72})
    device(ctx, "America/Los_Angeles", T0 - 73 * HOUR)
    assert "PDT" not in turn(ctx)


def test_override_beats_device_until_it_expires(env):
    ctx, clock = env()
    device(ctx, "America/Los_Angeles", T0 - HOUR)
    r = call_tool(ctx, action="tz", zone="Europe/London", days=2)
    assert r["ok"] and r["zone"] == "Europe/London"
    assert "00:00 BST (UTC+01:00, set by you)" in turn(ctx)
    clock.t += 2 * DAY + 60
    device(ctx, "America/Los_Angeles", clock.t - 60)
    assert "PDT" in turn(ctx, sid="s2")


def test_override_home_clears_override(env):
    ctx, _ = env()
    call_tool(ctx, action="tz", zone="Asia/Tokyo")
    assert call_tool(ctx, action="tz", zone="home")["ok"]
    assert "EDT" in turn(ctx) and "JST" not in turn(ctx, sid="s2")


def test_client_zone_is_shared_across_sessions(env):
    ctx, _ = env()
    call_tool(ctx, sid="a", action="tz", zone="Asia/Tokyo")
    assert "JST" in turn(ctx, sid="b")


def test_client_timezone_off_ignores_reports_and_overrides(env):
    ctx, _ = env({"client_timezone": False})
    device(ctx, "America/Los_Angeles", T0 - HOUR)
    ctx.state.set("client:override", {"tz": "Asia/Tokyo", "set": T0, "until": None})
    text = turn(ctx)
    assert "EDT" in text and "PDT" not in text and "JST" not in text
    assert "tz" not in ctx.commands


def test_corrupt_client_records_fall_back_to_home(env):
    ctx, _ = env()
    ctx.state.set("client:device", {"tz": "Not/AZone", "seen": T0})
    ctx.state.set("client:override", "garbage")
    assert "19:00 EDT" in turn(ctx)


def test_gap_label_uses_client_zone(env):
    ctx, clock = env()
    device(ctx, "America/Los_Angeles", T0)
    turn(ctx)
    clock.t += 2 * HOUR
    assert "(16:00)" in turn(ctx)


# --- tool and /tz command --------------------------------------------------------


def test_tz_tool_rejects_unknown_zone(env):
    ctx, _ = env()
    r = call_tool(ctx, action="tz", zone="Mars/Olympus")
    assert r["ok"] is False and "IANA" in r["error"]


def test_tz_tool_without_zone_reports_resolution(env):
    ctx, _ = env()
    device(ctx, "America/Chicago", T0 - HOUR)
    r = call_tool(ctx, action="tz")
    assert r["ok"] and r["zone"] == "America/Chicago" and r["source"] == "device"


def test_tz_command_sets_and_shows(env):
    ctx, _ = env()
    out = ctx.commands["tz"]("Europe/Paris 3")
    assert "Europe/Paris" in out and "3 day" in out
    assert "CEST" in turn(ctx)
    assert "Europe/Paris" in ctx.commands["tz"]("")
    assert "home" in ctx.commands["tz"]("home").lower()
    assert "EDT" in turn(ctx, sid="s2")


def test_tz_command_reports_bad_input(env):
    ctx, _ = env()
    assert "IANA" in ctx.commands["tz"]("Nowhere/Land")
    assert "days" in ctx.commands["tz"]("Europe/Paris soon")


def test_schema_includes_tz_action(env):
    ctx, _ = env()
    props = ctx.tools["tick"][1]["parameters"]["properties"]
    assert "tz" in props["action"]["enum"]
    assert "zone" in props and "days" in props


# --- desktop backend (dashboard/plugin_api.py) -----------------------------------


def _api():
    pytest.importorskip("fastapi")
    spec = importlib.util.spec_from_file_location("tick_plugin_api", ROOT / "dashboard" / "plugin_api.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tick_plugin_api"] = mod
    spec.loader.exec_module(mod)
    return mod


class MemState:
    def __init__(self):
        self.data = {}

    def get(self, k, d=None):
        return self.data.get(k, d)

    def set(self, k, v):
        self.data[k] = v


def test_backend_records_valid_device_zone():
    api = _api()
    st = MemState()
    out = api.record_device_zone(st, {"timezone": "America/Los_Angeles", "source": "desktop"}, T0)
    assert out == {"ok": True, "zone": "America/Los_Angeles"}
    assert st.data["client:device"] == {"tz": "America/Los_Angeles", "seen": T0, "source": "desktop"}


@pytest.mark.parametrize("body", [{}, {"timezone": ""}, {"timezone": "Not/AZone"},
                                  {"timezone": "x" * 80}, {"timezone": 5}, "nope"])
def test_backend_rejects_bad_bodies_without_writing(body):
    api = _api()
    st = MemState()
    out = api.record_device_zone(st, body, T0)
    assert out["ok"] is False and st.data == {}


def test_backend_routes_post_and_get():
    api = _api()
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    st = MemState()
    api._state = lambda: st
    app = fastapi.FastAPI()
    app.include_router(api.router)
    c = TestClient(app)
    assert c.post("/client", json={"timezone": "Asia/Tokyo"}).json()["ok"] is True
    assert c.get("/client").json()["device"]["tz"] == "Asia/Tokyo"
    assert c.post("/client", json={"timezone": "bad"}).status_code == 400


def _test_client(api, st):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    api._state = lambda: st
    app = fastapi.FastAPI()
    app.include_router(api.router)
    return TestClient(app)


@pytest.mark.parametrize("source", [
    "abc\ud800", "\udfff", "a" * 31 + "\ud800", "a" * 32 + "\ud800",
    "x" * 40 + "\udc00",
])
def test_backend_post_refuses_surrogate_source_without_writing(source, tmp_path):
    api = _api()
    st = DirState(tmp_path)
    before = b'{"client:device":{"tz":"UTC","seen":1,"source":"desktop"}}'
    st.path.write_bytes(before)
    c = _test_client(api, st)
    raw = json.dumps({"timezone": "UTC", "source": source}).encode("ascii")
    res = c.post("/client", content=raw, headers={"content-type": "application/json"})
    assert res.status_code == 400
    assert "surrogate" in res.json()["detail"]
    assert st.path.read_bytes() == before


def test_backend_refuses_surrogate_pair_split_by_source_truncation():
    api = _api()
    st = MemState()
    body = {"timezone": "UTC", "source": "a" * 31 + "\ud83d\ude00"}
    out = api.record_device_zone(st, body, T0)
    assert out["ok"] is False and "surrogate" in out["error"]
    assert st.data == {}


def test_backend_post_accepts_valid_unicode_source(tmp_path):
    api = _api()
    st = DirState(tmp_path)
    c = _test_client(api, st)
    res = c.post("/client", json={"timezone": "UTC", "source": "café 🐈"})
    assert res.status_code == 200
    assert st._all()["client:device"]["source"] == "café 🐈"


def test_backend_get_escapes_preloaded_surrogate_source_and_keeps_storage_exact():
    api = _api()
    st = MemState()
    stored = {"client:device": {"tz": "UTC", "seen": T0, "source": "abc\ud800"}}
    st.data.update(stored)
    c = _test_client(api, st)
    res = c.get("/client")
    assert res.status_code == 200
    body = res.content.decode("utf-8")
    payload = json.loads(body)
    assert payload["ok"] is True
    assert payload["device"]["source"] == "abc\\ud800"
    assert payload["device"]["tz"] == "UTC"
    assert "\ud800" not in body
    assert st.data == stored  # escaping returns a copy; storage stays exact


def test_backend_get_escapes_preloaded_nested_override_keys_and_values():
    api = _api()
    st = MemState()
    c = _test_client(api, st)
    stored = {
        "client:device": {"tz": "UTC", "seen": 7, "source": "desktop"},
        "client:override": {"tz": "UTC", "until": None, "label\udfff": ["x\udc00"]},
    }
    st.data.update(stored)
    res = c.get("/client")
    assert res.status_code == 200
    body = res.content.decode("utf-8")
    payload = json.loads(body)
    assert payload["ok"] is True
    assert payload["device"] == stored["client:device"]
    assert payload["override"] == {
        "tz": "UTC", "until": None, "label\\udfff": ["x\\udc00"],
    }
    assert "\udfff" not in body and "\udc00" not in body
    assert st.data == stored  # escaping returns a copy; storage stays exact


@pytest.mark.parametrize("text", ["plain", "a\ud800b", "\udfff\ud800", "café 🐈"])
def test_surrogate_escape_rule_parity_across_halves(text):
    """The dashboard file is spec-loaded standalone, so pin its escape rule to tick's."""
    api = _api()
    assert api._escape_surrogates(text) == tick._escape_surrogates(text)


def test_dashboard_manifest_declares_hidden_backend():
    m = json.loads((ROOT / "dashboard" / "manifest.json").read_text())
    assert m["name"] == "tick" and m["api"] == "plugin_api.py"
    assert m["tab"]["hidden"] is True
    assert (ROOT / "dashboard" / m["entry"]).is_file()


def test_backend_and_agent_share_the_state_key():
    api = _api()
    assert api.DEVICE_KEY == tick.DEVICE_KEY


@pytest.mark.parametrize("name", [None, 5, True, b"UTC", "", "UTC", "GMT",
                                  "America/New_York", "Asia/Tokyo", "Etc/GMT+5",
                                  "Not/AZone", "America/New_York ", " america/new_york",
                                  "utc", "UTC+5", "+05:00", "x" * 64, "x" * 65,
                                  "America/" + "a" * 56])
def test_zone_validation_rule_parity_across_halves(name):
    """The agent half (_zone) and the dashboard backend (_valid_zone) must accept and
    reject the same names. The dashboard file is spec-loaded standalone, so the shared
    rule cannot live in code; this pins the two copies together."""
    api = _api()
    assert (tick._zone(name) is not None) == api._valid_zone(name)


# --- Review regressions (v0.2) ------------------------------------------------------


def test_malformed_override_does_not_hide_valid_device(env):
    ctx, _ = env()
    ctx.state.set("client:override", {"tz": "Asia/Tokyo", "set": T0, "until": "bad"})
    device(ctx, "America/Los_Angeles", T0 - HOUR)
    assert "PDT" in turn(ctx)
    assert call_tool(ctx, action="tz")["source"] == "device"


def test_override_matching_home_reports_override_source(env):
    ctx, _ = env()
    device(ctx, "America/Los_Angeles", T0 - HOUR)
    r = call_tool(ctx, action="tz", zone="America/New_York", days=5)
    assert r["source"] == "override"
    text = turn(ctx)
    assert "19:00 EDT (UTC-04:00)" in text and "home" not in text and "PDT" not in text


@pytest.mark.parametrize("days", ["Infinity", "inf", "nan", "1e308"])
def test_non_finite_days_rejected_without_writing(env, days):
    ctx, _ = env()
    assert call_tool(ctx, action="tz", zone="Asia/Tokyo", days=days)["ok"] is False
    assert "finite" in ctx.commands["tz"](f"Asia/Tokyo {days}")
    assert ctx.state.data.get("client:override") is None
    json.dumps(ctx.state.data, allow_nan=False)


def test_tz_tool_works_through_session_lock(env):
    ctx, _ = env()
    assert call_tool(ctx, action="tz", zone="Asia/Tokyo")["ok"]
    assert "JST" in turn(ctx)


def test_master_switch_disables_tz_command(env):
    """Review regression: enabled=false must not register /tz or write overrides."""
    ctx, _ = env({"enabled": False})
    assert "tz" not in ctx.commands
    out = tick.Tick(ctx).command("Asia/Tokyo")
    assert "off" in out
    assert ctx.state.data.get("client:override") is None
