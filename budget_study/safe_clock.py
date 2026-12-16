"""Clock-command guard for gpu_control (drlcap_faithful is import-only).

The server froze twice during budget runs (2026-11-30 11:55, 2026-12-01
13:47) while the controller sent `nvidia-smi -lgc` about twice a second.
The cause is not confirmed (no kernel log access), so every clock command
now passes through this guard:

  * requests are clipped to the GPU's supported graphics clocks (read from
    NVML) and snapped down to the nearest supported value;
  * a value equal to the clock limit already in force is skipped;
  * at most one clock command every MIN_INTERVAL s (2 s). A cap requested
    sooner is held as pending (the newest request wins) and sent by the
    first telemetry read after the interval, so control decisions still
    reach the GPU, only later; nothing touches the GPU in between;
  * a reset (-rgc) at a job boundary or on exit is never dropped: it waits
    for the interval, then runs. gpu_control already resets on normal
    exit, exceptions, SIGTERM and SIGHUP; install() adds SIGINT.

Every command actually sent is appended to `log_path` (if given) with its
time, so a monitored run shows the real command rate.

Usage, before G.init() is used for control:  safe_clock.install(G, log_path)
"""
import signal
import sys
import time

MIN_INTERVAL = 2.0

STATS = {"requested": 0, "sent": 0, "skipped_same": 0, "deferred": 0,
         "superseded": 0, "clipped": 0}
_G = None
_clocks = []          # supported graphics clocks, ascending
_current = "unknown"  # clock limit in force: "default", an int MHz, or "unknown"
_pending = None       # cap (int MHz) waiting for the interval
_last = -1e9          # perf_counter of the last command sent
_log = None
_orig = {}


def _snap(mhz):
    mhz = int(mhz)
    lo, hi = _clocks[0], _clocks[-1]
    c = min(max(mhz, lo), hi)
    c = max(x for x in _clocks if x <= c)
    if c != mhz:
        STATS["clipped"] += 1
    return c


def _send(args, label):
    global _last
    _orig["_smi"](args)
    _last = time.perf_counter()
    STATS["sent"] += 1
    if _log is not None:
        _log.write(f"{time.time():.3f},{label}\n")
        _log.flush()


def _set_cap(cap_mhz):
    """Replacement for G.set_cap: rate-limited, clipped, deduplicated."""
    global _pending, _current
    STATS["requested"] += 1
    c = _snap(cap_mhz)
    if c == _current:
        _pending = None
        STATS["skipped_same"] += 1
        return
    if time.perf_counter() - _last < MIN_INTERVAL:
        if _pending is not None:
            STATS["superseded"] += 1
        _pending = c
        STATS["deferred"] += 1
        return
    _send(["-lgc", f"{_clocks[0]},{c}"], f"lgc {_clocks[0]},{c}")
    _current, _pending = c, None
    _G._cap_applied = True


def flush():
    """Send a pending cap once the interval has passed (called on every read)."""
    global _pending, _current
    if _pending is None or time.perf_counter() - _last < MIN_INTERVAL:
        return
    c, _pending = _pending, None
    if c != _current:
        _send(["-lgc", f"{_clocks[0]},{c}"], f"lgc {_clocks[0]},{c}")
        _current = c
        _G._cap_applied = True


def _reset_clocks():
    """Replacement for G.reset_clocks: never dropped, waits for the interval."""
    global _pending, _current
    _pending = None
    if _G._handle is None or _current == "default":
        return
    wait = MIN_INTERVAL - (time.perf_counter() - _last)
    if wait > 0:
        time.sleep(wait)
    _send(["-rgc"], "rgc")
    _current = "default"
    _G._cap_applied = False


def _read():
    flush()
    return _orig["read"]()


def _on_sigint(signum, frame):
    raise KeyboardInterrupt  # unwinds through the finally blocks; atexit resets


def install(G, log_path=None):
    """Patch gpu_control in place. Call after G.init()."""
    global _G, _clocks, _log
    if _G is not None:
        return
    import pynvml
    h = G._handle
    mem = max(pynvml.nvmlDeviceGetSupportedMemoryClocks(h))
    _clocks = sorted(set(pynvml.nvmlDeviceGetSupportedGraphicsClocks(h, mem)))
    if not _clocks:
        raise RuntimeError("no supported graphics clocks reported")
    _G = G
    _orig.update(_smi=G._smi, read=G.read)
    G.set_cap, G.reset_clocks, G.read = _set_cap, _reset_clocks, _read
    if log_path:
        _log = open(log_path, "a")
    signal.signal(signal.SIGINT, _on_sigint)
    # start from a known state; nothing else may have touched the clocks
    _reset_clocks()
    print(f"safe_clock: supported {_clocks[0]}-{_clocks[-1]} MHz "
          f"({len(_clocks)} values), min interval {MIN_INTERVAL:g} s", file=sys.stderr)


def summary():
    return ", ".join(f"{k} {v}" for k, v in STATS.items())
