#!/usr/bin/env bash
# Run from the root of the commit checked out by CI.
set -euo pipefail

ref=$(git rev-parse --verify HEAD)
checkout_url=$(python3 -c 'from pathlib import Path; print(Path.cwd().as_uri())')
work=$(mktemp -d /tmp/tick-install.XXXXXXXX)
cleanup() {
    local rc=$?
    rm -rf -- "$work" || true
    exit "$rc"
}
trap cleanup EXIT

# Serve only the committed checkout, without sharing Git objects or config.
git clone --quiet --bare --depth 1 --no-tags "$checkout_url" "$work/source.git"
source_ref=$(git -C "$work/source.git" rev-parse --verify HEAD)
if [[ $source_ref != "$ref" ]]; then
    printf 'Smoke-test source HEAD differs from checkout: %s != %s\n' "$source_ref" "$ref" >&2
    exit 1
fi

export HERMES_HOME="$work/home"
mkdir "$HERMES_HOME"
# CI checks out as root, but the pinned image runs the CLI as hermes.
if [[ $(id -u) == 0 ]]; then
    chown -R hermes:hermes "$work"
fi

cd "$work" || exit 1
hermes plugins install "file://$work/source.git" --ref "$ref" --enable </dev/null
printf 'Install exited 0 for %s; checking enabled plugins\n' "$ref"
hermes plugins list --enabled --json </dev/null | python3 -c '
import json
import sys

plugins = json.load(sys.stdin)
if not any(plugin["name"] == "tick" and plugin["status"] == "enabled" for plugin in plugins):
    sys.exit("Tick is not enabled after non-interactive install")
print("Tick is enabled after non-interactive install")
'
