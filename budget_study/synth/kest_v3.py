"""Kernel-timing slowdown estimator with safe defaults (phasebench study, v3, 2026-12-13).

v3 = v2 (kest.py) + an optional input recorder: KEst(dir, record=path) writes every
input the estimator receives (clock readings, limit changes, idle marks, the stream
records returned by each poll, and each sigma() query) to a JSON-lines file, and
replay(path, cls) feeds them to any estimator class offline. One GPU run can then
evaluate many estimator variants on identical inputs. Behaviour without record=
is identical to kest.py.


Input: cupti/libkernel_stream2.so streams, per CUDA process, kernel counts and
summed durations per 50 ms wall-clock bin, keyed by kernel name + launch shape,
flushed every KSTREAM_FLUSH_MS (100 ms). The controller feeds SM clock readings
(every ~20 ms) through clock().

For every kernel key and clock level (30 MHz) it keeps count and summed time.
  reference duration at the default clock, d0:
    * mean duration at levels >= REF_CLOCK, if seen there MIN_COUNT times;
    * else d = a + c/f from the highest level and the level furthest from it
      (>= 90 MHz apart, MIN_COUNT each), extrapolated to F0 and clipped to the
      physical range [d_hi f_hi / F0, d_hi] (between fully clock-bound and
      clock-insensitive);
    * else unknown -> SAFE DEFAULT: the kernel is treated as fully clock-bound,
      d0 = d f / F0 (added time can only be over-estimated).
  added time A = sum over keys and levels of (time - count d0); time not yet
  covered by the stream (after the latest kernel end seen, e.g. a long kernel
  still running) is counted as fully clock-bound at the current clock, except
  where the driver's 200 ms utilisation samples read 0 (no kernel ran: idle()). Time outside kernels (gaps, host work, copies) counts as
  clock-insensitive.
  slowdown so far = T / (T - A) - 1.

Modes: one kernel (same name and launch shape) can do different work from call
to call (a runtime argument). At a fixed clock level the per-call time of a
mode is stable, so a 50 ms bin whose mean per-call time differs by more than
MODE_TOL from every known mode at that level (measured there, or predicted by
that mode's fit) starts a new mode of the kernel; a new mode has no reference
and is counted as fully clock-bound until it gets one.

Clock of a bin: the clock LIMIT the controller set (limit() events with the time
window in which the command was sent), not NVML's clock reading, which lags the
real clock by up to ~1 s (kernels that ran at 2100 MHz read as 2700 MHz, and as
210 MHz right after start). A bin within SETTLE of a limit change, or whose
NVML readings (above 1000 MHz) disagree with the limit by more than 60 MHz, is
used for accounting (at the lowest clock involved, the conservative choice) but
not for learning.
Known limitation: overlapping kernels (several streams) would be double counted.
"""
import glob
import json
import os
from collections import defaultdict

F0 = 2720.0
LEVEL = 30.0
REF_CLOCK = 2670.0
MIN_COUNT = 3
MIN_SEP = 90.0
BIN = 0.05
MODE_TOL = 0.06    # relative per-call time change that marks a new mode
SETTLE = 0.05      # s after a limit command before a bin counts as stable
F_DEFAULT = 2730.0  # busy SM clock with no limit (or a limit above it)
LAG = 0.15          # s: bins younger than this may still receive records


class Stream:
    def __init__(self, path):
        self.path, self.pos, self.names = path, {}, {}

    def poll(self):
        out = []
        for p in glob.glob(os.path.join(self.path, "*.stream")):
            try:
                with open(p, "rb") as f:
                    f.seek(self.pos.get(p, 0))
                    data = f.read()
            except OSError:
                continue
            end = data.rfind(b"\n") + 1
            self.pos[p] = self.pos.get(p, 0) + end
            for line in data[:end].decode(errors="replace").splitlines():
                if line.startswith("N,"):
                    _, i, name = line.split(",", 2)
                    self.names[(p, i)] = name
                elif line.startswith("K,"):
                    f = line.split(",")
                    span = float(f[5]) / 1000.0 if len(f) > 5 else BIN
                    out.append((round(int(f[1]) / 1000.0, 3), self.names.get((p, f[2]), "?"), int(f[3]),
                                int(f[4]) / 1e9, max(span, BIN)))
        return out


def lev(f):
    return LEVEL * round(f / LEVEL)


class KEst:
    def __init__(self, stream_dir, record=None):
        self.stream = Stream(stream_dir) if stream_dir else None
        self._rec = open(record, "w") if record else None
        self.open = defaultdict(lambda: [0, 0.0, BIN])       # (bin, key) -> n, sum, span (not final yet)
        self.t_first = None                                  # first added() call (run start)
        self.idle_until = 0.0                                # end of the latest window with no kernel
        self.acc = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))    # key -> level -> n, sum (accounting)
        self.learn = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))  # key -> level -> n, sum (stable bins)
        self.clocks = []                                     # (t, MHz) NVML readings
        self.limits = []                                     # (t_from, t_to, MHz) limit changes
        self.t_done = None                                   # end of the last final bin
        self.recent = []                                     # (bin, key, sum) for unknown share
        self.modes = defaultdict(lambda: [0])                # kernel key -> list of mode ids
        self.cur = defaultdict(int)                          # kernel key -> current mode id
        self.n_modes = 0

    def _r(self, *x):
        if self._rec is not None:
            self._rec.write(json.dumps(x) + "\n")

    def clock(self, t, f):
        """NVML clock reading (cross-check only)."""
        self._r("c", t, f)
        self.clocks.append((t, f))
        if len(self.clocks) > 2000:
            self.clocks = self.clocks[-1000:]

    def limit(self, t_from, t_to, value):
        """The clock limit changed to `value` ("default" or MHz) by a command sent in [t_from, t_to]."""
        self._r("l", t_from, t_to, value)
        f = F_DEFAULT if value in ("default", "unknown", None) else min(float(value), F_DEFAULT)
        self.limits.append((t_from, t_to, f))

    def _range(self, a, b):
        """(clock for accounting, stable?) for the bin [a, b]."""
        before = [x for x in self.limits if x[1] < a - SETTLE]
        f = before[-1][2] if before else F_DEFAULT
        during = [x[2] for x in self.limits if x[1] >= a - SETTLE and x[0] <= b]
        if during:
            return min([f] + during), False
        ns = [g for t, g in self.clocks if a <= t <= b and g > 1000]
        if ns and max(abs(g - f) for g in ns) > 60:
            return min([f] + ns), False
        return f, True

    def predict(self, mkey, level):
        """Expected per-call time of a mode at a clock level, or None."""
        L = self.learn.get(mkey)
        if not L:
            return None
        v = L.get(level)
        if v and v[0] >= MIN_COUNT:
            return v[1] / v[0]
        good = {l: x for l, x in L.items() if x[0] >= MIN_COUNT}
        if len(good) >= 2:
            ls = sorted(good)
            fh, fl = ls[-1], ls[0]
            if fh - fl >= MIN_SEP:
                dh, dl = good[fh][1] / good[fh][0], good[fl][1] / good[fl][0]
                c = (dl - dh) / (1 / fl - 1 / fh)
                return dh - c / fh + c / level
        return None

    def mode_of(self, key, level, d):
        """Mode id for a stable bin of `key` at `level` with per-call time d."""
        cur = f"{key}#{self.cur[key]}"
        best, berr = None, None
        for m in self.modes[key]:
            p = self.predict(f"{key}#{m}", level)
            if p is not None:
                e = abs(d / p - 1)
                if berr is None or e < berr:
                    best, berr = m, e
        if best is not None and berr <= MODE_TOL:
            self.cur[key] = best
            return f"{key}#{best}"
        if self.predict(cur, level) is None:          # current mode never seen here: cannot tell
            return cur
        m = max(self.modes[key]) + 1                   # differs from every known mode: new mode
        self.modes[key].append(m)
        self.cur[key] = m
        self.n_modes += 1
        return f"{key}#{m}"

    def ref(self, key):
        L = self.learn.get(key)
        if not L:
            return None
        good = {l: v for l, v in L.items() if v[0] >= MIN_COUNT}
        hi = [v for l, v in good.items() if l >= REF_CLOCK]
        if hi:
            return sum(v[1] for v in hi) / sum(v[0] for v in hi)
        if len(good) < 2:
            return None
        ls = sorted(good)
        fh = ls[-1]
        fl = ls[0]
        if fh - fl < MIN_SEP:
            return None
        dh = good[fh][1] / good[fh][0]
        dl = good[fl][1] / good[fl][0]
        c = (dl - dh) / (1 / fl - 1 / fh)
        a = dh - c / fh
        d0 = a + c / F0
        return min(max(d0, dh * fh / F0), dh)

    def update(self, now, polled=None):
        if polled is None:
            polled = self.stream.poll()
        self._r("u", now, polled)
        for b, key, n, s, span in polled:
            v = self.open[(b, key)]
            v[0] += n
            v[1] += s
            v[2] = max(v[2], span)
        final = [k for k in self.open if k[0] + BIN <= now - LAG]
        for b, key in sorted(final):
            n, s, span = self.open.pop((b, key))
            fmin, stable = self._range(b, b + span)       # the whole time its kernels ran
            stable = stable and n > 0
            if stable:
                lv = lev(fmin)
                mkey = self.mode_of(key, lv, s / n)
                L = self.learn[mkey][lv]
                L[0] += n
                L[1] += s
            else:
                mkey = f"{key}#{self.cur[key]}"
            a = self.acc[mkey][lev(fmin)]
            a[0] += n
            a[1] += s
            self.recent.append((b, mkey, s))
            self.t_done = max(self.t_done or 0, b + span)
        self.recent = [r for r in self.recent if r[0] > now - 1.0]

    def idle(self, t):
        """The driver's utilisation sample ending at t read 0: no kernel ran before t."""
        self._r("i", t)
        self.idle_until = max(self.idle_until, t)

    def added(self, now, f_now):
        """Added time so far (s) and share of the last second's kernel time with no reference."""
        A = 0.0
        refs = {}
        for key, levels in self.acc.items():
            d0 = refs[key] = self.ref(key)
            for l, (n, s) in levels.items():
                if d0 is None:
                    A += s * max(0.0, 1 - l / F0)
                else:
                    A += s - n * d0
        if self.t_first is None:
            self.t_first = now
        start = max(self.t_done or self.t_first, self.idle_until)   # before any record: unseen since start
        tail = (now - start) if start else 0.0
        A += max(0.0, tail) * max(0.0, 1 - f_now / F0)
        tot = sum(s for _, _, s in self.recent)
        unk = sum(s for _, k, s in self.recent if refs.get(k, self.ref(k)) is None)
        return A, (unk / tot if tot > 0 else 0.0)

    def sigma(self, T, now, f_now):
        A, unk = self.added(now, f_now)
        W = max(T - A, 1e-6)
        self._r("s", T, now, f_now, T / W - 1)
        if self._rec is not None:
            self._rec.flush()
        return T / W - 1, W, unk


def replay(path, cls=KEst, **kw):
    """Feed a recorded input file to a fresh estimator of class `cls`.
    Returns [(T, now, sigma_recorded, sigma_replayed, unknown_share)] at every sigma() query."""
    e = cls(None, **kw)
    out = []
    for ln in open(path):
        x = json.loads(ln)
        if x[0] == "c":
            e.clock(x[1], x[2])
        elif x[0] == "l":
            e.limit(x[1], x[2], x[3])
        elif x[0] == "i":
            e.idle(x[1])
        elif x[0] == "u":
            e.update(x[1], [tuple(r) for r in x[2]])
        elif x[0] == "s":
            sig, _, unk = e.sigma(x[1], x[2], x[3])
            out.append((x[1], x[2], x[4], sig, unk))
    return out
