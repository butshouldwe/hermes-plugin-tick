"""Probe the real Hermes plugin state and model tool list in the CI image."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def probe(case, home):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    from model_tools import get_tool_definitions
    from tools.registry import registry

    settings = {} if case == "unset" else {"ledger": case == "true"}
    # JSON is valid YAML. Write only into this subprocess's disposable home.
    (home / "config.yaml").write_text(json.dumps({"plugins": {"entries": {"tick": {"settings": settings}}}}))
    manifest = PluginManifest(name="tick", path=str(ROOT))
    ctx = PluginContext(manifest, PluginManager())
    name = "tick_runtime_probe"
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    tick = importlib.util.module_from_spec(spec)
    sys.modules[name] = tick
    spec.loader.exec_module(tick)
    files = tick.Tick(ctx).ledger.files
    assert isinstance(ctx.state.data_dir, Path) and ctx.state.data_dir.is_relative_to(home)
    assert isinstance(files, tick.SessionFiles) and files.root == ctx.state.data_dir
    assert ctx.get_config("ledger") is settings.get("ledger")
    tick.register(ctx)
    entry = registry.get_entry("tick")
    assert entry is not None, "manifest tool is not registered"
    def names(**kwargs):
        definitions = get_tool_definitions(enabled_toolsets=["tick"], quiet_mode=True, **kwargs)
        return [definition["function"]["name"] for definition in definitions]

    raw = names(skip_tool_search_assembly=True)
    model = names()
    if case == "true":
        assert raw == ["tick"] and ("tick" in model or "tool_search" in model), (raw, model)
    else:
        assert raw == model == [], f"model offered {model} (catalog: {raw}) for ledger {case}"
    print(f"ledger {case}: {type(ctx.state).__name__} -> {type(files).__name__}; "
          f"catalog: {raw}; model tools: {model}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in {"unset", "false", "true"}:
        with TemporaryDirectory(prefix="tick-hermes-probe-") as home:
            os.environ["HERMES_HOME"] = home
            probe(sys.argv[1], Path(home))
    elif len(sys.argv) == 1:
        for case in ("unset", "false", "true"):
            subprocess.run([sys.executable, __file__, case], check=True)
    else:
        sys.exit("expected no arguments")
