"""Server safety guard for GPU experiments (read-only sensors, no sudo).

The server froze three times (2026-11-30, 2026-12-01 twice). The BMC log
shows temperature sensor #0x0e going critical about a minute before each
freeze, while heavy CPU jobs (HotSniper, MuJoCo pools) and GPU jobs ran
together. The BMC sensors need sudo, so this guard watches what we can read:

  * CPU temperature: k10temp hwmon (Tctl and the eight Tccd), AMD EPYC 7713
  * system load: /proc/loadavg (128 hardware threads)
  * our GPU (index 1): temperature through NVML, if a handle is given

Use:
    g = thermal_guard.Guard(log_path, on_trip=cleanup)   # cleanup resets clocks
    g.preflight()        # waits until the server is cool and quiet, or raises
    g.start()            # background check every POLL s
    ... run ...
    if g.tripped: ...    # stop starting new jobs
    g.stop()

Thresholds are conservative on purpose. On a trip the guard calls on_trip
once (our own work only: it never touches other users' processes), logs the
reason, and keeps logging until stop().
"""
import glob
import os
import threading
import time

POLL = 2.0
CPU_START_C = 70.0      # preflight: CPU must be below this to start
LOAD_START = 48.0       # preflight: 1-min load average below this (of 128 threads)
CPU_TRIP_C = 85.0       # trip: CPU hotter than this
LOAD_TRIP = 112.0       # trip: 1-min load average above this
GPU_TRIP_C = 83.0       # trip: our GPU hotter than this (driver target is 84 C)
PREFLIGHT_TIMEOUT = 1800.0


def _hwmon(name):
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(os.path.join(d, "name")).read().strip() == name:
                return d
        except OSError:
            pass
    return None


_K10 = _hwmon("k10temp")


def cpu_temp():
    """Hottest of Tctl/Tccd in deg C, or None if unreadable."""
    if _K10 is None:
        return None
    vals = []
    for f in glob.glob(os.path.join(_K10, "temp*_input")):
        try:
            vals.append(int(open(f).read()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(vals) if vals else None


def load1():
    try:
        return float(open("/proc/loadavg").read().split()[0])
    except (OSError, ValueError):
        return None


class Guard:
    def __init__(self, log_path=None, on_trip=None, nvml_handle=None):
        self.log_path, self.on_trip, self.h = log_path, on_trip, nvml_handle
        self.tripped = None
        self._stop = threading.Event()
        self._t = None
        self.peak = {"cpu": 0.0, "load": 0.0, "gpu": 0.0}

    def _gpu_temp(self):
        if self.h is None:
            return None
        try:
            import pynvml
            return float(pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU))
        except Exception:
            return None

    def sample(self):
        return {"t": time.time(), "cpu": cpu_temp(), "load": load1(), "gpu": self._gpu_temp()}

    def _log(self, s, note=""):
        if self.log_path:
            new = not os.path.exists(self.log_path)
            with open(self.log_path, "a") as f:
                if new:
                    f.write("time,cpu_c,load1,gpu_c,note\n")
                f.write(f"{s['t']:.1f},{s['cpu']},{s['load']},{s['gpu']},{note}\n")

    def preflight(self, timeout=PREFLIGHT_TIMEOUT):
        """Wait until the server is cool and quiet enough to start."""
        if _K10 is None:
            raise RuntimeError("thermal_guard: CPU temperature sensor not found")
        t0 = time.time()
        while True:
            s = self.sample()
            ok = s["cpu"] < CPU_START_C and s["load"] < LOAD_START
            self._log(s, "preflight ok" if ok else "preflight wait")
            if ok:
                return s
            if time.time() - t0 > timeout:
                raise RuntimeError(f"thermal_guard: server busy or hot for {timeout:.0f} s: {s}")
            time.sleep(30)

    def check(self, s):
        if s["cpu"] is not None and s["cpu"] > CPU_TRIP_C:
            return f"CPU {s['cpu']:.1f} C > {CPU_TRIP_C}"
        if s["load"] is not None and s["load"] > LOAD_TRIP:
            return f"load {s['load']:.0f} > {LOAD_TRIP:.0f}"
        if s["gpu"] is not None and s["gpu"] > GPU_TRIP_C:
            return f"GPU {s['gpu']:.0f} C > {GPU_TRIP_C}"
        return None

    def _run(self):
        while not self._stop.is_set():
            s = self.sample()
            for k in self.peak:
                if s[k] is not None:
                    self.peak[k] = max(self.peak[k], s[k])
            why = None if self.tripped else self.check(s)
            self._log(s, f"TRIP {why}" if why else "")
            if why:
                self.tripped = why
                if self.on_trip:
                    try:
                        self.on_trip(why)
                    except Exception as e:  # keep guarding even if cleanup fails
                        self._log(self.sample(), f"on_trip error {e!r}")
            self._stop.wait(POLL)

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        if self._t:
            self._t.join(timeout=5)


if __name__ == "__main__":
    g = Guard()
    s = g.sample()
    print(f"CPU {s['cpu']} C, load {s['load']}; would trip: {g.check(s)}; "
          f"start allowed: {s['cpu'] < CPU_START_C and s['load'] < LOAD_START}")
