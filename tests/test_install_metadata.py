"""R2: keep development dependency metadata out of the plugin installer."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_root_has_no_pyproject():
    try:
        (ROOT / "pyproject.toml").lstat()
    except FileNotFoundError:
        return
    raise AssertionError("A root pyproject.toml triggers Hermes dependency consent; keep it in dev/")


def test_plugin_manifest_has_no_python_dependency_declaration():
    path = ROOT / "plugin.yaml"
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(manifest, dict), f"{path.name} must be a mapping"
    declarations = manifest.keys() & {"project", "pip_dependencies", "python_dependencies"}
    assert not declarations, f"{path.name} must not declare {sorted(declarations)}"
