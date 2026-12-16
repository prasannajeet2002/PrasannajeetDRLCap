"""Estimator variants for offline replay (eval_replay.py). Each is a subclass of kest_v3.KEst.

v3a (14 Dec): the time not yet covered by kernel records (the "tail") is charged
  as fully clock-bound at the clock LIMIT in force at each moment, integrated over
  the tail, instead of at the current clock for the whole tail. Reason: with long
  kernels (>= 250 ms, back to back) the tracer delivers no records during the run,
  so the whole run is tail; v2 then read ~0 % whenever the cap returned to default
  (true 8 %) and ~29 % whenever it was at 2100 (true 14 %).
"""
import kest_v3 as K


class KEst3a(K.KEst):
    def update(self, now, polled=None):
        if polled is not None:
            polled = [r for r in polled if r[1] != "__W__"]
        return super().update(now, polled)

    def _tail(self, a, b):
        """Integral over [a, b] of max(0, 1 - f(t)/F0), f = clock limit in force (lowest during a change)."""
        if b <= a:
            return 0.0
        pts = sorted({a, b} | {x for lim in self.limits for x in lim[:2] if a < x < b})
        A = 0.0
        for t0, t1 in zip(pts, pts[1:]):
            f = K.F_DEFAULT
            for lf, lt, v in self.limits:
                if lf <= t0:
                    f = v
            during = [v for lf, lt, v in self.limits if lf < t1 and lt > t0]
            f = min([f] + during)
            A += (t1 - t0) * max(0.0, 1 - f / K.F0)
        return A

    def added(self, now, f_now):
        A, unk = super().added(now, f_now)
        if self.t_first is None:
            return A, unk
        start = max(self.t_done or self.t_first, self.idle_until)
        tail = max(0.0, now - start)
        A -= tail * max(0.0, 1 - f_now / K.F0)      # undo v2's tail term
        A += self._tail(start, now)
        return A, unk


class KEst3b(KEst3a):
    """v3b (15 Dec) = v3a + overlap correction. Kernels on several streams run at the same
    time, so the summed kernel time of a 50 ms bin can exceed the bin's wall time; v2 then
    counts added time twice. When finalising a bin, if the kernel time of all keys in it
    exceeds its span, the accounting (count and time) of every key is scaled by span/total.
    Learning (per-call times) is unchanged. Exact when overlapping kernels slow down alike;
    otherwise an approximation."""

    def update(self, now, polled=None):
        if polled is None:
            polled = self.stream.poll()
        polled = [r for r in polled if r[1] != "__W__"]   # tracing switches (v3g) are not kernels
        self._r("u", now, polled)
        for b, key, n, s, span in polled:
            v = self.open[(b, key)]
            v[0] += n
            v[1] += s
            v[2] = max(v[2], span)
        final = [k for k in self.open if k[0] + K.BIN <= now - K.LAG]
        tot = {}
        for b, key in final:
            n, s, span = self.open[(b, key)]
            t = tot.setdefault(b, [0.0, K.BIN])
            t[0] += s
            t[1] = max(t[1], span)
        for b, key in sorted(final):
            n, s, span = self.open.pop((b, key))
            fmin, stable = self._range(b, b + span)
            stable = stable and n > 0
            if stable:
                lv = K.lev(fmin)
                mkey = self.mode_of(key, lv, s / n)
                L = self.learn[mkey][lv]
                L[0] += n
                L[1] += s
            else:
                mkey = f"{key}#{self.cur[key]}"
            ts, sp = tot[b]
            k = min(1.0, sp / ts) if ts > 0 else 1.0
            a = self.acc[mkey][K.lev(fmin)]
            a[0] += n * k
            a[1] += s * k
            self.recent.append((b, mkey, s * k))
            self.t_done = max(self.t_done or 0, b + span)
        self.recent = [r for r in self.recent if r[0] > now - 1.0]


class KEst3c(KEst3b):
    """v3c (15 Dec) = v3b + two safety fixes found on longmix_s4 (live run, estimate -5.8 %):
    1. A bin that is not stable (clock change during it) was charged to the kernel's CURRENT
       mode without checking its per-call time; 5 ms calls were charged against an 83 ms
       mode (A = -4.6 s). Now such a bin goes to the known mode whose predicted per-call time
       (at any clock in the bin's range) is within MODE_TOL, else to a no-reference mode
       (counted as fully clock-bound, the safe default).
    2. Added time per (mode, clock level) is clipped at >= 0: a kernel does not get faster
       when the clock is lowered (measured exception: ai256, -2.9 % at 2100 MHz)."""

    def _match(self, key, d, levels):
        best, berr = None, None
        for m in self.modes[key]:
            for lv in levels:
                p = self.predict(f"{key}#{m}", lv)
                if p:
                    e = abs(d / p - 1)
                    if berr is None or e < berr:
                        best, berr = m, e
        return best if (best is not None and berr <= K.MODE_TOL) else None

    def update(self, now, polled=None):
        if polled is None:
            polled = self.stream.poll()
        polled = [r for r in polled if r[1] != "__W__"]   # tracing switches (v3g) are not kernels
        self._r("u", now, polled)
        for b, key, n, s, span in polled:
            v = self.open[(b, key)]
            v[0] += n
            v[1] += s
            v[2] = max(v[2], span)
        final = [k for k in self.open if k[0] + K.BIN <= now - K.LAG]
        tot = {}
        for b, key in final:
            n, s, span = self.open[(b, key)]
            t = tot.setdefault(b, [0.0, K.BIN])
            t[0] += s
            t[1] = max(t[1], span)
        for b, key in sorted(final):
            n, s, span = self.open.pop((b, key))
            fmin, stable = self._range(b, b + span)
            stable = stable and n > 0
            if stable:
                lv = K.lev(fmin)
                mkey = self.mode_of(key, lv, s / n)
                L = self.learn[mkey][lv]
                L[0] += n
                L[1] += s
            elif n > 0:
                lo, hi = K.lev(fmin), K.lev(K.F_DEFAULT)
                levels = [lo + K.LEVEL * i for i in range(int((hi - lo) / K.LEVEL) + 1)]
                m = self._match(key, s / n, levels)
                mkey = f"{key}#{m}" if m is not None else f"{key}#unref"
            else:
                mkey = f"{key}#unref"
            ts, sp = tot[b]
            k = min(1.0, sp / ts) if ts > 0 else 1.0
            a = self.acc[mkey][K.lev(fmin)]
            a[0] += n * k
            a[1] += s * k
            self.recent.append((b, mkey, s * k))
            self.t_done = max(self.t_done or 0, b + span)
        self.recent = [r for r in self.recent if r[0] > now - 1.0]

    def added(self, now, f_now):
        A = 0.0
        refs = {}
        for key, levels in self.acc.items():
            d0 = refs[key] = self.ref(key)
            for l, (n, s) in levels.items():
                if d0 is None:
                    A += s * max(0.0, 1 - l / K.F0)
                else:
                    A += max(0.0, s - n * d0)
        if self.t_first is None:
            self.t_first = now
        start = max(self.t_done or self.t_first, self.idle_until)
        A += self._tail(start, now)
        tot = sum(s for _, _, s in self.recent)
        unk = sum(s for _, k, s in self.recent if refs.get(k, self.ref(k)) is None)
        return A, (unk / tot if tot > 0 else 0.0)


class KEst3cNoClip(KEst3c):
    """Diagnostic: v3c mode handling without the per-(mode, level) clip at >= 0."""

    def added(self, now, f_now):
        return KEst3b.added(self, now, f_now)


class KEst3d(KEst3c):
    """v3d (15 Dec) = v3c with the >= 0 clip applied per MODE (summed over clock levels)
    rather than per (mode, level): measurement noise at the default level no longer adds a
    positive bias, while a mode with a wrong reference still cannot give negative added time."""

    def added(self, now, f_now):
        A = 0.0
        refs = {}
        for key, levels in self.acc.items():
            d0 = refs[key] = self.ref(key)
            if d0 is None:
                A += sum(s * max(0.0, 1 - l / K.F0) for l, (n, s) in levels.items())
            else:
                A += max(0.0, sum(s - n * d0 for n, s in levels.values()))
        if self.t_first is None:
            self.t_first = now
        start = max(self.t_done or self.t_first, self.idle_until)
        A += self._tail(start, now)
        tot = sum(s for _, _, s in self.recent)
        unk = sum(s for _, k, s in self.recent if refs.get(k, self.ref(k)) is None)
        return A, (unk / tot if tot > 0 else 0.0)


TRACER_US = 1.5   # us of tracer overhead per kernel launch (4 KB buffers; QE measured 1.48 us, others 0.3-3.0 us; 16 Dec)


class KEst3e(KEst3c):
    """v3e (16 Dec) = v3c + tracer allowance. The CUPTI tracer itself slows a program by
    about TRACER_US per kernel launch (QE: 18.6 M launches, +27.5 s = 3.7 %), which no
    kernel-time comparison can see. Added time += launches so far x TRACER_US."""

    def added(self, now, f_now):
        A, unk = super().added(now, f_now)
        n = sum(v[0] for lv in self.acc.values() for v in lv.values())
        return A + n * TRACER_US * 1e-6, unk


class KEst3f(KEst3e):
    """v3f (16 Dec) = v3e + reference correction. ref() treated every level >= REF_CLOCK
    (2670 MHz) as the default clock, but the uncapped GPU runs at ~2730 MHz. On LULESH the
    main kernel's reference came from 2670 MHz only: 11.54 ms vs 11.29 ms truly at default,
    and the estimate saw only 71 % of the added time (true 6.0 %, estimate 4.5 %). Now a
    per-call time measured at level l < F0 is scaled by l / F0 (fully clock-bound: the
    smallest possible default time, so added time can only be over-estimated)."""

    def ref(self, key):
        L = self.learn.get(key)
        if not L:
            return None
        good = {l: v for l, v in L.items() if v[0] >= K.MIN_COUNT}
        hi = [(l, v) for l, v in good.items() if l >= K.REF_CLOCK]
        if hi:
            n = sum(v[0] for _, v in hi)
            return sum(v[1] * min(1.0, l / K.F0) for l, v in hi) / n
        return super().ref(key)


class Stream3(K.Stream):
    """Stream reader that also passes on kernel_stream3's tracing switches (W lines) as
    records (t, "__W__", on, 0, 0), so that they are recorded and replayed with the rest."""

    def poll(self):
        out = []
        for p in K.glob.glob(K.os.path.join(self.path, "*.stream")):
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
                    span = float(f[5]) / 1000.0 if len(f) > 5 else K.BIN
                    out.append((round(int(f[1]) / 1000.0, 3), self.names.get((p, f[2]), "?"), int(f[3]),
                                int(f[4]) / 1e9, max(span, K.BIN)))
                elif line.startswith("W,"):
                    f = line.split(",")
                    out.append((int(f[1]) / 1000.0, "__W__", int(f[2]), 0, 0.0))
        return out


class KEst3g(KEst3f):
    """v3g (16 Dec) = v3f for duty-cycled tracing (cupti/kernel_stream3, KSTREAM_DUTY).
    Kernels launched while tracing is off are never seen. For that time the added time is
    extrapolated: potential P(dt) = integral of (1 - f/F0) over dt (what a fully clock-bound
    program would add), and k = measured added time / potential over the traced time.
    Untraced time adds k x P, with k = max(k over all traced time, k of the last window);
    k = 1 (fully clock-bound) until a traced window below F0 has been measured.
    Without W records (duty off) it behaves exactly like v3f."""

    def __init__(self, stream_dir, record=None):
        super().__init__(stream_dir, record=record)
        if stream_dir:
            self.stream = Stream3(stream_dir)
        self.sw = []                 # (t, on) tracing switches
        self.k_last = None
        self.snap = None             # (t_on, A_rec at t_on, P_traced at t_on) of the current window

    def update(self, now, polled=None):
        if polled is None:
            polled = self.stream.poll()
        w = [r for r in polled if r[1] == "__W__"]
        rest = [r for r in polled if r[1] != "__W__"]
        if w:
            self._r("u", now, w)                  # record the switches too (replay sees them)
            for t, _, on, _, _ in w:
                self.sw.append((t, on))
        super().update(now, rest)

    def _arec(self):
        A = 0.0
        for key, levels in self.acc.items():
            d0 = self.ref(key)
            if d0 is None:
                A += sum(s * max(0.0, 1 - l / K.F0) for l, (n, s) in levels.items())
            else:
                A += sum(max(0.0, s - n * d0) for n, s in levels.values())
        return A + sum(v[0] for lv in self.acc.values() for v in lv.values()) * TRACER_US * 1e-6

    def added(self, now, f_now):
        if not self.sw:
            return super().added(now, f_now)
        if self.t_first is None:
            self.t_first = now
        # traced intervals up to now
        iv, on_t = [], None
        for t, on in self.sw:
            if on and on_t is None:
                on_t = t
            elif not on and on_t is not None:
                iv.append((on_t, t))
                on_t = None
        cur_on = on_t is not None
        if cur_on:
            iv.append((on_t, now))
        start = self.t_first
        A_rec = self._arec()
        traced_done = [(a, b) for a, b in iv if b <= (self.t_done or start)]
        P_tr = sum(self._tail(max(a, start), b) for a, b in traced_done)
        k_all = (A_rec / P_tr) if P_tr > 1e-3 else 1.0
        k = min(1.0, max(k_all, self.k_last if self.k_last is not None else 0.0)) if P_tr > 1e-3 else 1.0
        # untraced time: gaps between traced intervals, from the run start
        A_un, t = 0.0, start
        for a, b in iv:
            if a > t:
                A_un += k * self._tail(t, a)
            t = max(t, b)
        if not cur_on and now > t:
            A_un += k * self._tail(t, now)
        # tail within traced time not yet covered by records
        tail_from = max(self.t_done or start, self.idle_until)
        A_tail = sum(self._tail(max(a, tail_from), b) for a, b in iv if b > tail_from)
        # per-window k: on each completed window, compare its added time with its potential
        if iv and self.snap is not None and len(traced_done) > self.snap[3]:
            a, b = traced_done[-1]
            dP = self._tail(max(a, start), b)
            if dP > 1e-3:
                self.k_last = max(0.0, (A_rec - self.snap[1]) / dP)
        if self.snap is None or len(traced_done) > self.snap[3]:
            self.snap = (now, A_rec, P_tr, len(traced_done))
        tot = sum(s for _, _, s in self.recent)
        unk = sum(s for _, kk, s in self.recent if self.ref(kk) is None)
        return A_rec + A_un + A_tail, (unk / tot if tot > 0 else 0.0)
