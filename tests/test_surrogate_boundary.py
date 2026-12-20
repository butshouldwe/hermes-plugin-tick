"""Spec A2-A8: lone surrogates store exactly and leave Tick escaped."""
import json
import logging
import math
import random
import tracemalloc

import pytest

from test_tick import DirState, FileState, T0, _ledger, _rec, call_tool, env, tick, turn


_ITEM = {"id": 1, "kind": "open", "text": "recover me", "t": T0 - 60}
SURROGATE = "\ud800"
TWO_HALVES = "\ud83d\ude00"  # two code units: a high half then a low half
EMOJI = "\U0001f600"


def _has_two_halves(text):
    return any(
        0xD800 <= ord(a) <= 0xDBFF and 0xDC00 <= ord(b) <= 0xDFFF
        for a, b in zip(text, text[1:])
    )


@pytest.mark.parametrize("store_kind", ["files", "fallback"])
@pytest.mark.parametrize("scenario", ["add-due", "add-open-compacted", "migration", "observation"])
def test_turn_output_escapes_surrogate_for_host(env, tmp_path, store_kind, scenario):
    ctx, _ = env({"observation_details": True})
    state = DirState(tmp_path) if store_kind == "files" else FileState(tmp_path / "state.json")
    ctx.state = state
    if scenario == "migration":
        key = tick._key("s1")
        record = _rec(T0, items=[{
            **_ITEM, "id": 1, "kind": "check", "text": "migrated " + SURROGATE,
            "due": T0 - 60,
        }])
        state.path.write_text(json.dumps({key: record}))
    tick.register(ctx)

    if scenario == "add-due":
        result = call_tool(ctx, sid="s1", action="add", kind="check",
                           text="due " + SURROGATE, after_minutes=0)
        assert result["ok"]
    elif scenario == "add-open-compacted":
        assert call_tool(ctx, sid="s1", action="add", kind="open",
                         text="open " + SURROGATE)["ok"]
    elif scenario == "observation":
        ctx.hooks["post_tool_call"](
            tool_name="terminal", args={"command": "run " + SURROGATE},
            session_id="s1", status="ok",
        )
    if scenario in ("add-open-compacted", "observation"):
        ctx.hooks["pre_auxiliary_call"](aux_task="compress", session_id="s1")

    out = turn(ctx, sid="s1")
    if scenario in ("add-due", "migration"):
        assert "Due checks" in out
    elif scenario == "add-open-compacted":
        assert "Ledger (open)" in out
    else:
        assert "Observed before this point" in out
    out.encode("utf-8")
    assert "\\ud800" in out
    assert SURROGATE not in out


@pytest.mark.parametrize("sid", ["parent", "parent/raw"], ids=["s", "h"])
def test_migrated_surrogate_parent_inherits_once_with_escaped_context(env, tmp_path, sid):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    key = tick._key(sid)
    parent_item = {**_ITEM, "id": 1, "text": "parent " + SURROGATE}
    parent = _rec(T0, compacted=True, items=[parent_item])
    ctx.state.path.write_text(json.dumps({key: parent}))
    tick.register(ctx)
    files = _ledger(ctx).files
    assert files.get(key) == parent
    stored = files.path(key).read_bytes()
    stored.decode("utf-8")
    assert b"\\ud800" in stored

    out = turn(ctx, sid="child", parent=sid)
    out.encode("utf-8")
    assert "parent \\ud800" in out
    assert SURROGATE not in out
    child = files.get("s:child")
    assert "inherit_from" not in child
    assert child["items"] == [parent_item]

    second = turn(ctx, sid="child")
    second.encode("utf-8")
    assert files.get("s:child")["items"] == [parent_item]


def test_write_json_keeps_raw_utf8_and_escapes_only_lone_surrogates(tmp_path):
    path = tmp_path / "state.json"
    obj = {"normal": "café 🐈", "lone": "a" + SURROGATE + "b"}
    tick._write_json(path, obj, sync=True)
    raw = path.read_bytes()
    raw.decode("utf-8")
    assert "café 🐈".encode("utf-8") in raw
    assert b'"lone": "a\\ud800b"' in raw
    assert json.loads(raw.decode("utf-8")) == obj


# A1: the deterministic writer memory check. Head measures about 29 KiB traced
# peak on CPython 3.13.5 and 153 KiB on 3.14.5. 1 MiB is at least 6.7x the
# larger head peak, under the 2 MiB cap, and under 10% of the 24.4 MB document.
# ae8a848 renders a full-document string and peaks above the document size.
WRITER_PEAK_BOUND_BYTES = 1024 * 1024
_LARGE_ENTRIES = 220_000
_LARGE_CHUNK = (
    "item text 0123456789 abcdefghij klmnopqrst uvwxyz "
    "ABCDEFGHIJ KLMNOPQRST UVWXYZ 0123456789 abcdefghij"
)


def _large_store(*, with_surrogate):
    items = [f"{_LARGE_CHUNK} {i:06d}" for i in range(_LARGE_ENTRIES)]
    if with_surrogate:
        items[_LARGE_ENTRIES // 2] += SURROGATE
    return items


@pytest.mark.parametrize("with_surrogate", [False, True], ids=["ascii", "lone-surrogate"])
def test_write_json_streams_without_a_document_sized_allocation(tmp_path, with_surrogate):
    obj = _large_store(with_surrogate=with_surrogate)
    path = tmp_path / "state.json"
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        tick._write_json(path, obj)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    raw = path.read_bytes()
    raw.decode("utf-8")
    print(
        f"writer trace peak bytes={peak} document bytes={len(raw)} "
        f"bound bytes={WRITER_PEAK_BOUND_BYTES} mode="
        f"{'lone-surrogate' if with_surrogate else 'ascii'}"
    )
    assert len(raw) >= 20 * 1024 * 1024, f"test document too small: {len(raw)}"
    assert peak < WRITER_PEAK_BOUND_BYTES, (
        f"_write_json traced peak {peak} bytes for a {len(raw)}-byte document; "
        f"the streaming bound is {WRITER_PEAK_BOUND_BYTES} bytes"
    )
    assert json.loads(raw) == obj
    if with_surrogate:
        assert b"\\ud800" in raw


def test_write_json_preserves_json_nonfinite_dialect(tmp_path):
    path = tmp_path / "state.json"
    tick._write_json(path, {"nan": float("nan"), "inf": float("inf"),
                            "neg": float("-inf")})
    raw = path.read_bytes().decode("utf-8")
    for token in ("NaN", "Infinity", "-Infinity"):
        assert token in raw
    loaded = json.loads(raw)
    assert math.isnan(loaded["nan"])
    assert loaded["inf"] == float("inf") and loaded["neg"] == float("-inf")


def test_stored_surrogates_reload_identically_and_raw_utf8_stays_raw(tmp_path):
    rng_pool = ["a", "Z", "0", " ", "é", "中", "🐈", "\\", '"', "\n"]
    result = []
    for i in range(200):
        rng = random.Random(8675309 + i)
        prefix = "café 🐈" + "".join(rng.choice(rng_pool) for _ in range(rng.randrange(0, 10)))
        suffix = "".join(rng.choice(rng_pool) for _ in range(rng.randrange(0, 10)))
        surrogate = rng.choice(["\ud800", "\udbff", "\udc00", "\udfff"])
        second = rng.choice(["\ud800", "\udbff", "\udc00", "\udfff"])
        text = prefix + surrogate + "x" + second + suffix
        assert not _has_two_halves(text)
        path = tmp_path / f"state-{i}.json"
        obj = {"text": text, "key " + surrogate: [text]}
        tick._write_json(path, obj)
        raw = path.read_bytes()
        decoded = raw.decode("utf-8")
        assert "café 🐈".encode("utf-8") in raw
        assert json.loads(decoded) == obj
        result.append(text)
    assert any(SURROGATE in text for text in result)


def test_untrusted_quotes_escape_surrogates():
    out = tick._untrusted("a" + SURROGATE + "b")
    out.encode("utf-8")
    assert "\\ud800" in out
    assert SURROGATE not in out
    assert json.loads(out) == "a" + SURROGATE + "b"


def test_tool_and_list_output_use_ascii_json_escape(env, tmp_path):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    raw = ctx.tools["tick"][2](
        {"action": "add", "kind": "open", "text": "a" + SURROGATE + "b"},
        session_id="s1",
    )
    raw.encode("utf-8")
    assert json.loads(raw)["ok"]
    listed = ctx.tools["tick"][2]({"action": "list"}, session_id="s1")
    listed.encode("utf-8")
    assert "\\ud800" in listed and SURROGATE not in listed
    assert json.loads(listed)["items"][0]["text"] == "a" + SURROGATE + "b"


def test_command_output_escapes_whatever_set_zone_reports(env, monkeypatch):
    ctx, _ = env()
    plugin = ctx.hooks["pre_llm_call"].__self__
    monkeypatch.setattr(plugin, "set_zone", lambda zone, days=None: {
        "ok": False, "error": "bad " + zone,
    })
    out = plugin.command(SURROGATE)
    out.encode("utf-8")
    assert out == "bad \\ud800"
    real = ctx.commands["tz"](SURROGATE)
    real.encode("utf-8")
    assert "\\ud800" in real


def test_hooks_return_none_and_register_returns_none(env):
    ctx, _ = env({"observation_details": True})
    assert ctx.hooks["post_tool_call"](
        tool_name="terminal", args={"command": SURROGATE},
        session_id="s1", status="ok",
    ) is None
    assert ctx.hooks["pre_auxiliary_call"](
        aux_task="compress", session_id="s1",
    ) is None
    assert tick.register(ctx) is None


@pytest.mark.parametrize("value", [
    SURROGATE, "\udbff", "\udc00", "\udfff", "\udc00\ud800",
    "\ud800\ud800", "\udc00\udc00", EMOJI, "café 🐈", "plain",
])
def test_tool_accepts_strings_without_a_high_then_low_pair(env, tmp_path, value):
    ctx, _ = env()
    ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    result = call_tool(ctx, sid="s1", action="add", kind="open", text=value)
    assert result["ok"]
    assert call_tool(ctx, sid="s1", action="list")["items"][0]["text"] == value


@pytest.mark.parametrize("args", [
    {"action": "add", "kind": "open", "text": TWO_HALVES},
    {"action": "add", "kind": "open", "text": "ok " + TWO_HALVES},
    {"action": "add", "kind": "open", "text": "\ud800" + TWO_HALVES},
    {"action": "tz", "zone": TWO_HALVES},
])
def test_tool_refuses_separate_surrogate_halves_at_ingress(env, tmp_path, args):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    before = state.path.read_bytes()
    raw = ctx.tools["tick"][2](args, session_id="s1")
    raw.encode("utf-8")
    result = json.loads(raw)
    assert result["ok"] is False
    assert "surrogate" in result["error"]
    assert state.path.read_bytes() == before
    assert not list(tmp_path.rglob("sessions"))


def _nested(value, depth):
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("leaf,accepted", [
    ("plain", True),
    (SURROGATE, True),
    (TWO_HALVES, False),
], ids=["plain", "lone-half", "split-pair"])
def test_tool_walks_deep_extra_arguments_without_recursion(env, tmp_path, leaf, accepted):
    ctx, _ = env()
    state = ctx.state = FileState(tmp_path / "state.json")
    tick.register(ctx)
    before = state.path.read_bytes()
    args = {"action": "list", "extra": _nested(leaf, 600)}
    raw = ctx.tools["tick"][2](args, session_id="s1")
    raw.encode("utf-8")
    result = json.loads(raw)
    assert result["ok"] is accepted
    if accepted:
        assert result["items"] == []
    else:
        assert "surrogate" in result["error"]
        assert state.path.read_bytes() == before  # refused before any write
        assert not list(tmp_path.rglob("sessions"))


def test_migration_warning_escapes_surrogate_key(env, tmp_path, caplog):
    ctx, _ = env()
    ctx.state = DirState(tmp_path)
    record = {"s:odd\ud800": _rec(T0)}
    ctx.state.path.write_bytes(json.dumps(record).encode("ascii"))
    with caplog.at_level(logging.WARNING, logger="tick_under_test.migration"):
        tick.register(ctx)
    kept = [r.getMessage() for r in caplog.records if "migration kept" in r.getMessage()]
    assert kept, [r.getMessage() for r in caplog.records]
    for message in kept:
        message.encode("utf-8")
        assert "s:odd\\ud800" in message
        assert "\ud800" not in message
    assert ctx.state._all() == record
