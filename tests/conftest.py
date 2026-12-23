"""Shared Tick context and clock fixture."""

import pytest
from test_tick import T0, Clock, FakeCtx, tick


@pytest.fixture
def env(monkeypatch):
    def make(settings=None, now=T0):
        # The legacy fixture exercises the optional manual tool as well as the hooks.
        base = {"timezone": "America/New_York", "ledger": True}
        base.update(settings or {})
        ctx = FakeCtx(base)
        clock = Clock(now)
        monkeypatch.setattr(tick, "_now", clock)
        tick.register(ctx)
        return ctx, clock

    return make
