# Design notes

Why tick works the way it does. Each invariant below has a test that fails
without it.

## Goal

Every agent knows the current time in the user's zone, how long the user was
away, and what it observed before the gap. After a long gap or a marked in-place
compaction,
it re-checks stale state (pull requests, CI, deploys, external systems)
before acting on it. Every behaviour is configurable; no use case is a
default.

## Decisions

| Decision | Why | Rejected |
| --- | --- | --- |
| Inject through `pre_llm_call` into the current user message only | The prompt cache stays valid; history rewrites break it | Replacing the context engine |
| Observations come from `post_tool_call`, with no LLM call | Zero token cost, deterministic | Asking the model to log everything |
| Mark compaction with `pre_auxiliary_call` when it carries a session ID | The mark belongs to that session; a parent ID indicates no compaction | Inferring compaction from a parent ID, or patching core |
| Ledger lives in one file per session under the plugin data dir (0.3.0) | Each `ctx.state` write rewrites the entire store. With thousands of sessions, writes queued under one profile lock and tripped the gateway watchdog. | One `ctx.state` key per session (0.2.x); a host API change |
| Serialize each session read-modify-write: a thread lock plus one of 64 striped `fcntl` lock files, every wait bounded at 5 s | Sessions no longer wait on each other; a slow holder makes hooks fail open instead of queueing past the host's 30 s hook limit | One profile-wide lock file with a blocking wait (0.2.x) |
| The item-id counter (`ids.json`) is the only memory of ids that gc or `max_items` removed. It is seeded once, from `ids:next`, and `ids.seeded` records that it was written. After that, a missing, malformed or unreadable counter refuses the add until an operator sets it | An id the agent has seen is never handed out again | Rebuilding from retained records (cannot see removed ids); reseeding from `ids:next` (stale after the first add) |
| Migrate once at register; a record already in `sessions/` wins | A session that wrote first is never overwritten; a failed run repeats on the next start | Lazy per-session fallback reads (a full store parse on every new session) |
| Client-zone resolution reads one file snapshot and caches only the two zone records by file identity and metadata | Each `ctx.state.get` parses the whole store; one snapshot keeps priority checks consistent | Two independent whole-store reads |
| Do not use `parent_session_id` | A child owns its records, and pinned Hermes supplies no parent ID to the turn after a rotating compaction | Copying state between sessions |
| With `ledger: true`, every due check renders; `reconcile_lines` caps only the summaries (observations, open list) | A busy session must not starve its oldest reminders; a reminder that never renders is invisible loss | Slicing the due list to the render window, silently |
| Enabled registration always migrates sessions. Observation hooks and reconcile do not depend on `ledger` | No extra model tool for clock, observation capture or reconcile | Disabling observation capture when hiding the manual ledger |
| Register `tick` when enabled; offer it only with `ledger: true` | Keep the manifest valid while Hermes filters the tool before model schema assembly | Skipping registration, or exposing a tool that will refuse calls |
| Open items are never evicted; an add refuses once open items fill `max_items`, and closed history goes first | A recorded obligation is never lost without an error the caller can see | Slicing the lowest ids off a full ledger (silent loss); unbounded growth |
| Hashed session keys use the `h:` prefix, raw keys `s:` | Disjoint namespaces, so no alias | An `s:h:` prefix |
| `enabled: false` also removes the tool and `/tz`, and both refuse at call time | A master switch covers all behaviour | Gating hooks only |
| Zone resolution: override, then fresh device report, then home | An explicit statement beats inference; the device beats a static default | Device only (fails on messaging and terminal surfaces) |
| The desktop half reports the `Intl` zone to the plugin backend, which writes `PluginState('tick')` | Same store the hooks read; public surfaces only | Writing `config.yaml`; an upstream per-turn client zone |
| The desktop half is opt-in and sends only the IANA zone name | Matches the desktop app's privacy default | Default-on |
| Delivery is tracked per destination profile; a failure leaves no record | `ctx.rest` is profile-aware; success on one profile proves nothing about another | One global last-sent cache |
| Provenance (`resolve_zone`) is separate from display (`client_zone`) | An override equal to home still reports `override` | One function for both |
| Each zone candidate is validated on its own; expiry must be finite | A bad override never hides a valid device record; state stays strict JSON | One shared try block |
| The previous-message gap skips the trailing current user message | Hermes passes history that already ends with the current message | Reading the last history entry |

## Invariants

- Injected text appears only in the hook's return value; history is untouched.
- Every hook returns `None` or a context dict, and never raises.
- Concurrent observations and adds in one session all persist, with unique ids.
- No hook reads or writes a session record in `ctx.state` when the host state
  has a `data_dir`; no lock wait exceeds `LOCK_WAIT_S`.
- gc never runs under a session lock, and re-reads each candidate under its
  own lock before deleting it.
- Session-file gc skips JSON only for an unchanged regular file with a
  previously read, finite `touched` at or after the current TTL cutoff. Its
  mtime must be strictly newer than the cutoff minus one hour and no later
  than the scan time. The hour allows filesystem and ledger times to differ
  near the cutoff; mtime alone cannot prove the age of a restored copy.
  Cold, changed, old, unreadable or ambiguous entries use the JSON path.
  Retirement tombstones are not cached. The in-memory cache keeps up to
  8,192 entries from the previous scan.
- A session file whose embedded key is not the requested one raises; it is
  never read as another session's record.
- The thread-lock pool keeps at most `_THREAD_LOCKS_CAP` idle names; insertion
  never evicts, a live name is never removed, and one entry can leave the pool
  only at use count zero, so a name never holds two live locks (the working
  bound is the cap plus in-flight names).
- The compaction read of the legacy store takes exactly the sibling lock the
  host's `PluginState` writers take (`state_lock_path`); the suite cross-checks
  it against `hermes_cli` when importable.
- A new session does not read its parent's state. Old records and retirement
  files still load, but Tick ignores `inherited` and `inherit_from` and never
  writes them.
- A malformed shared-store session is not read as an empty record. The turn
  can still show time, but no hook or tool replaces the rejected record.
- Each `add` takes an id from the profile-wide counter. Startup does not infer
  that counter from partial history.
- When opted in, due checks render on every turn. Otherwise reconcile shows
  a single stored open-item count, without manual item text or writes to items.
  An unreadable item collection does not count as zero.
- Metadata-only captures skip dedup when appending preserves the complete
  ascending timeline. A mixed or out-of-order timeline takes the existing
  sort and dedup path.
- The observation cap keeps the newest entries by timestamp, even when a
  legacy ledger is out of order. It trims before save and before replay.
  Only entries trimmed by the storage cap increment `obs_dropped`, an
  optional nonnegative integer in the same session record. Turns show
  the number when non-zero, without carrying dropped text.
- A full ledger never evicts an open item: the add refuses with an error and
  says how to make room. An invalid `done` value counts as open. It cannot
  justify eviction or block capture and reconcile by itself.
- Every `DEFAULTS` key is in `config_schema` with the same default, and in the
  README.
- A malformed higher-priority zone record never hides a valid lower one.
- No non-finite expiry reaches state; state serializes with `allow_nan=False`.
- A failed report for one profile is retried on the next check even if another
  profile succeeded.
- `client_timezone: false` ignores reports and overrides and does not register
  `/tz`.
- The backend never writes on invalid input and shares `DEVICE_KEY` with the
  hooks.
- Zone validation agrees across halves: the agent half and the dashboard
  backend accept and reject the same names. The dashboard file is
  spec-loaded standalone, so a parity test pins the two copies together
  instead of shared code.

## Known limits

- Ledger-seeded compaction summaries need a hook that can add text to the
  compression prompt. Hermes has none, so tick re-grounds on the first turn
  after a marked in-place compaction instead.
- With `compression.in_place: false`, the new session ID gets a fresh Tick
  record and no reconcile from the old record. The pinned Hermes image lacks
  the `post_compaction` hook with `old_session_id`. Revisit at the next
  image bump. An in-place compaction outside a turn can go unmarked if
  `pre_auxiliary_call` supplies no session ID.
- On a remote backend, the desktop install dialog clones the desktop half at
  the default branch tip; its pin field applies to the agent half only
  ([hermes-agent#126591](https://github.com/NousResearch/hermes-agent/issues/126591)).

## Id counter fault table

Each row is pinned by a test that fails on the code before its fix.

| State | Fault | Behavior |
| --- | --- | --- |
| `ids.json` | Missing, no `ids.seeded`, migration incomplete | Seed once from `ids:next` and every 0.2.x record, then write `ids.seeded` |
| `ids.json` | Missing after `ids.seeded` (lost, deleted, restored) | Refuse; migration and later adds never reseed |
| `ids.json` | Missing after migration completed | Refuse |
| `ids.json` | Malformed or unreadable | Refuse; the file is left for an operator |
| `ids.json` | Set by an operator after a refusal | Used; the first add writes `ids.seeded` |
| `ids.seeded` | Unreadable (any error but a missing file) | Refuse |
| `ids.seeded` and `ids.json` | Both lost | Read as a new store: seeded from `ids:next`. Accepted: the same as losing the plugin directory |
| `ids:next` (0.2.x) | Malformed at migration | Nothing is seeded; adds refuse until an operator sets `ids.json` |
| `ids:next` (0.2.x) | Missing with a non-null legacy row that is not an object | Do not seed; adds refuse. Repair the row and restart to retry. |
| `ids:next` (0.2.x) | Missing with a legacy row whose `items` is not a list | Do not seed; adds refuse. If migration completes, set `ids.json` with `next` above every issued id. |
| `ids:next` (fallback) | Missing after `ids:seeded` | Refuse |
| `ids:next` (fallback) | Missing, no `ids:seeded`, the store file or the session's own record holds an item id | Refuse (a store from before the marker) |
| `ids:next` (fallback) | Missing, no `ids:seeded`, no item id anywhere it can read | Start at 1 |
| `ids:next` (fallback, no store file) | Missing, no marker, ids only in other sessions | Starts at 1. Accepted: a state with neither `data_dir` nor `path` cannot be listed. No host tick supports ships one |
