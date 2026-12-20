# tick

A Hermes plugin that keeps agents grounded in time.

Agents do not know that time passed between two messages. They act on a CI
result from three hours ago, or forget a check they meant to run. tick fixes
that with one line per turn and a small working ledger.

```text
[tick] now Fri 2026-10-09 22:14 EDT (UTC-04:00) = 2026-10-10T02:14Z | last message 3h12m ago (19:02)
[tick] reconcile: stale gap (3h12m). Earlier observations of mutable state may be stale. Re-check them before acting on them.
Observed before this point (newest first):
- 3h12m ago: terminal tea pr view 19
- 3h20m ago: terminal make deploy -> error
Ledger (open):
- #4 open: review verdict on PR 19 (3h15m ago)
[tick] Due checks:
- #5 PR 19 CI (due 2h50m ago)
```

## What it does

| Part | When | Source |
| --- | --- | --- |
| Clock line | Every turn | Local time, zone name, UTC offset, UTC time, gap since the previous message |
| Training cutoff | Every turn, if configured | `cutoffs` setting |
| Observations | Recorded on matching tool calls | `post_tool_call` hook, no model involved |
| Ledger items | When the agent calls the `tick` tool | Decisions, open items, checks with a due time |
| Reconcile block | After a stale gap or a compaction | Observations, open items |
| Due checks | Every turn once a check is due | `tick` tool `after_minutes` |

Design rules:

- Context goes only into the current user message (`pre_llm_call`). The system
  prompt and past history do not change, so the prompt cache stays valid.
- State is per session, one small file each in the plugin's profile-scoped
  data directory. The gap is correct after a restart. A hook that finds its
  session locked for 5 seconds gives up and fails open; it never queues.
- When compaction gives the session a new id, the ledger carries forward from
  the parent session.
- Every hook fails open. A tick error never blocks a turn.
- Due hints appear on the next turn. tick does not wake an idle session or
  schedule anything; use a real scheduler for that.
- Collection costs no additional LLM call, but the injected context and the
  registered tool schema do consume tokens on every turn.

## What is stored, and where

Stored in the profile's plugin state directory
(`plugin-data/agent-plugin-tick-*/`): one file per session under `sessions/`,
the item-id counter in `ids.json`, and the client zone keys in `state.json`:

Item ids are unique across the profile, and `ids.json` is the only record of
ids that gc or `max_items` already removed. If it is missing, malformed or
unreadable, `tick add` refuses rather than risk reusing an id. To recover, write
`{"next": N}` with N above every id the agent has seen.

| What | Default contents |
| --- | --- |
| Clock | Last message time and last touched time per session |
| Observations | Tool name, a normalized `ok`/`error` status, and the time |
| Ledger items | Text the agent wrote through the `tick` tool |

**Argument values are not recorded by default.** With
`observation_details: true`, tick also stores up to 160 characters of one
argument value (`command`, `url`, `query`, `code`, `path`, `name` or
`question`). Those are redacted for common secret shapes, but redaction is
best effort and cannot recognise every secret.

Retention: records for sessions idle longer than `session_ttl_days` (30) are
dropped, and each session keeps at most `max_observations` (40) and
`max_items` (60) entries. Open items are never dropped: closed items are
evicted first, and once open items fill the ledger, adding another is
refused with an error until one is closed or `max_items` rises. Disabling
the plugin stops new recording but does **not** delete what is already
stored; remove the profile's plugin state directory to purge it.

Upgrading from 0.2.x copies live session records from `state.json` into
`sessions/` on the first start with the ledger enabled. A failed copy retries
on the next such start. Until then, a hook or tool can load a missing session
from `state.json`. If a newer session expires during the upgrade, tick keeps
only its key, a retirement flag and, if set, the flag that says it already
inherited its parent's work. This prevents a resumed child from reopening
checks it closed. New activity replaces the retirement file. The file alone
never authorizes deleting the old record from `state.json`.

Garbage collection removes leftover retirement files after migration. With
`ledger: false`, tick skips migration. If there are no legacy session keys,
it also removes leftover retirement files and deletes expired sessions normally.

On POSIX, tick compacts `state.json` once after migration. It keeps every
`client:` key and removes null tombstones outside `client:`. It removes a
legacy session only if the session file contains exactly its key and a
faithful copy of the entire record. A newer or empty session still wins
reads, but any difference leaves the original in `state.json` for recovery.
A missing, ambiguous or unreadable file cannot prove a copy. Retained
records can outlive the session TTL. After migration, tick does not import
them again, even if the session file disappears.

Tick reads session documents and the legacy ledger as UTF-8 with or without a
BOM. It refuses unreadable or malformed documents, duplicate members at any
depth, and number spellings it cannot write back unchanged, such as `1.00`.
An existing session or retirement marker still wins over legacy data. If no
session file exists and migration is incomplete, first-write carry uses the
same read rules as migration. A rejected read cannot create a session file.
A parent that cannot be read or merged stays pending for another turn. Tick retries
migration on the next ledger-enabled start after repair. A duplicate `next`
in `ids.json` counts as a malformed counter.

For adapters with a `state.json` path but no `data_dir`, Tick uses the host's
POSIX writer lock for shared ledger saves, expiry and ID allocation. It
validates the store under that lock before replacing it. This does not
coordinate with writers that ignore the lock. Adapters with no path expose
only `get` and `set`; Tick cannot inspect their backing bytes.

Stop old tick processes and back up the plugin data directory before
upgrading or repairing a file. Returning to 0.2.x requires the backup
because that version cannot read `sessions/`.

Reconcile output is untrusted input. Recorded text is JSON-quoted and labelled
as untrusted so it cannot forge prompt structure, but it is still sent to
whichever model provider serves the next turn, like any other context. Do not
treat tick as a place for secrets.

## Install

```bash
hermes plugins install butshouldwe/hermes-plugin-tick --enable
```

## Configure

Settings live under `plugins.entries.tick.settings` in the profile's
`config.yaml`. Every key is optional.

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Master switch |
| `label` | `tick` | Tag on injected lines, shown as `[tick]` |
| `timezone` | `""` | IANA zone, for example `America/New_York`. Empty uses the Hermes `timezone` setting, then the host zone. An unknown zone falls back to UTC |
| `clock` | `true` | Add the time line on every turn |
| `stale_after_minutes` | `60` | Gap after which earlier observations count as stale |
| `recheck_hint` | generic | What the agent should re-check after a stale gap |
| `cutoffs` | `{}` | Model-name substring to cutoff text. Longest match wins |
| `ledger` | `true` | Record observations and register the `tick` tool |
| `observe` | `terminal`, `web_*`, `browser_*`, `mcp_*` | Tool-name globs recorded as observations |
| `ignore` | `[]` | Tool-name globs never recorded |
| `observation_details` | `false` | Also record a short summary of tool arguments. See "What is stored" below |
| `max_observations` | `40` | Observations kept per session |
| `max_items` | `60` | Ledger items kept per session. Closed items are evicted first; a full ledger refuses new adds |
| `reconcile_lines` | `8` | Maximum lines per reconcile section |
| `session_ttl_days` | `30` | Drop records for sessions idle longer than this |
| `client_timezone` | `true` | Use your device zone or `/tz` override before the home zone |
| `device_max_age_hours` | `72` | Ignore a device zone report older than this |

## Your time zone, not the server's

tick shows the time where you are. It picks the first match:

| # | Source | How it arrives |
| --- | --- | --- |
| 1 | You said it | `/tz America/Los_Angeles 5` (5 days), or the agent calls `tick` with `action: tz` when you say where you are. `/tz home` clears it |
| 2 | Your device | The desktop companion reports the zone of the machine the app runs on: at start, every 15 minutes if it changed, on profile switch, and every 6 hours to stay fresh |
| 3 | Home | `timezone` setting, then the Hermes `timezone` setting, then the host zone |

When the zone in use differs from home, the line shows both:

```text
[tick] now Tue 2026-10-13 16:00 PDT (UTC-07:00, your device) | home 19:00 EDT = 2026-10-13T23:00Z
```

The zone is stored per profile, not per session, so every session sees it.

### Desktop companion

The package ships a desktop half (`desktop/plugin.js`) and a small backend
(`dashboard/plugin_api.py`, mounted at `/api/plugins/tick/client`). The
companion is opt-in: turn it on in Capabilities > Plugins. It sends only the
IANA zone name. The backend loads only when `tick` is in `plugins.enabled`.

If the desktop app connects to a remote Hermes host, install the desktop half
on each machine that runs the app. Open this link on that machine. It opens
the install dialog with the repo filled in and only the Desktop target checked:

```text
hermes://plugin-desktop/install?repo=butshouldwe%2Fhermes-plugin-tick
```

Add `&force=1` to replace an older copy. Then turn the companion on and run
**tick: send my time zone now** from the command palette.

On a remote host the desktop half installs from the default branch tip. The
dialog's pin field applies only to the agent half (upstream
[#126591](https://github.com/NousResearch/hermes-agent/issues/126591)).

Example for a game agent:

```yaml
plugins:
  entries:
    tick:
      settings:
        timezone: America/New_York
        stale_after_minutes: 20
        recheck_hint: "Game ticks have advanced. Re-read the realm state before you move."
        observe: ["mcp_*"]
        cutoffs:
          claude-opus-5: "early 2026"
```

## The `tick` tool

| Action | Arguments | Effect |
| --- | --- | --- |
| `add` | `kind` (`decision`, `open`, `check`), `text`, optional `after_minutes` for checks | Adds an item and returns its id |
| `done` | `id` | Closes an item |
| `list` | none | Returns open items |
| `tz` | optional `zone` (IANA or `home`), optional `days` | Sets your zone override, or reports the zone in use |

## Pairs well with Hermes settings

tick tells the agent what is stale. Two Hermes settings cut the cost of a
cold resume:

- `prompt_caching.cache_ttl: auto` keeps a 1-hour cache in human-paced sessions.
- `compression.idle_compact_after_seconds` compacts the history before the
  first reply after a long idle gap, when the cache is cold anyway.

## Develop

```bash
python3 -m pytest -q tests/
node --test 'tests/js/*.test.mjs'
hermes plugins validate .
```

## Credits

The per-turn clock idea also appears in
[hermes-nowstamp](https://github.com/zakiyys/hermes-nowstamp) (MIT). tick is
an independent implementation and shares no code with it.

License: MIT.
