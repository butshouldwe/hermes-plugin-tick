"""Synthetic Tick timings. Run as python bench.py <checkout> <fixture-parent>."""
import json
import os
import pathlib
import statistics
import sys
import tempfile
import time

repo = pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo / 'tests'))
from test_tick import DirState, FakeCtx, _rec, tick, tool, turn

N = 200
FILES = 3500
OBS = 40


def measure(run, n=N):
    wall, cpu = [], []
    for _ in range(n):
        start_cpu = time.thread_time_ns()
        start = time.perf_counter_ns()
        run()
        wall.append((time.perf_counter_ns() - start) / 1e6)
        cpu.append((time.thread_time_ns() - start_cpu) / 1e6)
    return {
        'n': n, 'median_ms': round(statistics.median(wall), 3),
        'p95_ms': round(sorted(wall)[(95 * n + 99) // 100 - 1], 3),
        'max_ms': round(max(wall), 3), 'at_least_2900ms': sum(v >= 2900 for v in wall),
        'cpu_ms_at_max_wall': round(cpu[wall.index(max(wall))], 3),
    }


with tempfile.TemporaryDirectory(prefix='tick-bench-', dir=sys.argv[2]) as name:
    root = pathlib.Path(name)
    ctx = FakeCtx({'timezone': 'America/New_York', 'max_observations': OBS})
    ctx.state = DirState(root)
    ctx.state.path.write_text(json.dumps({
        'bench:padding': 'x' * (122 * 1024),
        'client:override': {'tz': 'Europe/Paris', 'until': int(time.time()) - 60},
        'client:device': {'tz': 'America/Los_Angeles', 'seen': int(time.time())},
    }))
    tick.register(ctx)
    plugin = ctx.hooks['pre_llm_call'].__self__
    submitted = {'command': 'synthetic metadata canary'}
    def capture():
        return tool(ctx, 'terminal', submitted, sid='capture')

    def pre():
        text = turn(ctx, sid='warm')
        assert 'your device' in text

    for _ in range(OBS):
        capture()
    for _ in range(16):
        pre()
    out = {'python': sys.version.split()[0], 'post_tool_call': measure(capture), 'pre_llm_call': measure(pre)}
    rec = plugin.ledger.files.get('s:capture')
    assert len(rec['obs']) == OBS and all('what' not in item for item in rec['obs'])

    # Cold resolver each time; hot filesystem cache. Expired override forces both keys.
    def zone():
        tz, source = tick.Tick(ctx).resolve_zone(time.time())
        assert source == 'device' and tz.key == 'America/Los_Angeles'

    out['resolve_zone_cold'] = measure(zone)
    out['state_bytes'] = ctx.state.path.stat().st_size

    # Exactly 3,500 fresh session docs, identical payloads and mtime in both arms.
    gc_ctx = FakeCtx({'timezone': 'UTC'})
    gc_ctx.state = DirState(root / 'gc')
    tick.register(gc_ctx)
    gc = gc_ctx.hooks['pre_llm_call'].__self__
    files = gc.ledger.files
    now = int(time.time()) - 3600
    sample = rec['obs'][0] | {'t': now}
    record = _rec(now, obs=[sample] * OBS)
    for i in range(FILES):
        key = f's:bench{i}'
        path = files.path(key)
        path.write_text(json.dumps({'key': key, 'record': record}, separators=(',', ':')))
        os.utime(path, (now, now))

    def scan():
        return gc._gc_files(files)
    assert len(list(files.dir.glob('*.json'))) == FILES
    out['gc_first'] = measure(scan, n=1)
    out['gc_warm'] = measure(scan, n=7)
    assert len(list(files.dir.glob('*.json'))) == FILES
    out['gc_files'] = FILES
    print(json.dumps(out, indent=2))
