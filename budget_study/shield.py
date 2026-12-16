"""Slowdown-budget shield for frequency-capping agents.

The online estimator (E2, validated in estimator_offline.py: 1.05 pp mean
error on 500 f2 runs) turns each 300 ms sample into the fraction of
NVIDIA-default speed the program ran at:

  s = 1 / (b * F_REF / f + 1 - b),   b = util/100 * (1 - G_MEM * mem/100)

Elapsed time T and default-equivalent work W = sum(dt * s) give the
estimated slowdown so far, T / W - 1. Before each decision the shield keeps
only the caps c whose predicted slowdown after the next step,
(T + dt) / (W + dt * s(c)) - 1, stays within delta - margin (margin 1 pp:
with bucketed inputs it missed 4 of 137 over-budget f2 runs offline). The maximum
cap is always allowed, so the set is never empty.

ShieldedAgent wraps a DRLCap agent (DDQN or tabular) without changing it:
exploration samples among allowed caps, exploitation takes the best Q-value
among them. LowestSafe needs no agent: it always takes the lowest allowed
cap (a non-learning reference that shows what the shield alone achieves).

Shield v2 (raw=True, Budget(idle_util=5)): the first shield read util, mem
util and clock back from DRLCap's 5 % state buckets, so an idle GPU (util 0)
counted as 5 % busy at its own idle clock (210-570 MHz), which E2 reads as a
deep cap; CNN startup phases then used up most of the budget (replay_e2.py:
VGG16 +2.7 pp, GoogLeNet +2.1 pp). v2 reads the raw NVML sample (recorded by
watch_states) and counts samples below 5 % util as full speed.
"""

import time

import numpy as np

F_REF = 2720.0   # busy SM clock under NVIDIA default (wear run, all programs)
G_MEM = 0.9      # leave-one-program-out fit, 0.90-0.95 on every fold
DT = 0.3


def speed(f, util, mem):
    b = np.clip(util / 100.0 * (1.0 - G_MEM * mem / 100.0), 0.0, 1.0)
    ratio = max(F_REF / max(f, 1.0), 1.0)
    return 1.0 / (b * ratio + 1.0 - b)


def decode(state, bucket_n=20):
    """util, mem util and clock from drlcap.to_state(). Buckets are 5 %
    wide; util is taken at the top of its bucket and mem util at the bottom,
    which can only raise the slowdown estimate (conservative)."""
    import drlcap as D
    import gpu_control as G
    util = min(100.0, (round(float(state[0]) * bucket_n) + 1) * 100.0 / bucket_n)
    mem = round(float(state[1]) * bucket_n) * 100.0 / bucket_n
    clock = G.MIN_CLOCK_MHZ + 15.0 * round(float(state[3]) * D.CLOCK_LEVELS)
    return util, mem, clock


LAST_SAMPLE = {}


def watch_states(D):
    """Record the raw NVML sample each time DRLCap encodes a state (run_job
    calls D.to_state(cur) right before agent.act), without changing drlcap."""
    if getattr(D.to_state, "_watched", False):
        return
    orig = D.to_state

    def to_state(sample):
        LAST_SAMPLE.update(sample)
        return orig(sample)
    to_state._watched = True
    D.to_state = to_state


def raw_sample():
    s = LAST_SAMPLE
    return float(s["util"]), float(s["mem_util"]), float(s["clock"])


class Budget:
    def __init__(self, delta_pct=5.0, margin_pct=1.0, idle_util=0.0):
        self.limit = (delta_pct - margin_pct) / 100.0
        self.idle_util = idle_util
        self.T = 0.0
        self.W = 0.0
        self.last = None
        self.util = self.mem = 0.0

    def observe(self, util, mem, clock, now=None):
        """Account for the interval that ended with this sample."""
        if util < self.idle_util:  # idle: nothing for a cap to slow down
            util = 0.0
        now = time.perf_counter() if now is None else now
        if self.last is not None:
            dt = min(now - self.last, 5 * DT)
            self.T += dt
            self.W += dt * speed(clock, util, mem)
        self.last = now
        self.util, self.mem = util, mem

    def slowdown(self):
        return 0.0 if self.W <= 0 else self.T / self.W - 1.0

    def allowed(self, caps):
        """Mask over caps (MHz, None = no cap) that keep the budget."""
        mask = []
        for c in caps:
            f = F_REF if c is None else float(c)
            s = speed(f, self.util, self.mem)
            pred = (self.T + DT) / (self.W + DT * s) - 1.0
            mask.append(pred <= self.limit)
        top = int(np.argmax([F_REF if c is None else c for c in caps]))
        mask[top] = True
        self.mask = np.array(mask)
        return self.mask


class ShieldedAgent:
    """Wraps an agent; act() only returns caps the budget allows."""

    def __init__(self, agent, actions, budget, raw=False):
        object.__setattr__(self, "_agent", agent)
        object.__setattr__(self, "_caps", [a[0] for a in actions])
        object.__setattr__(self, "budget", budget)
        object.__setattr__(self, "masked_steps", 0)
        object.__setattr__(self, "raw", raw)

    def __getattr__(self, name):
        return getattr(self._agent, name)

    def __setattr__(self, name, value):
        setattr(self._agent, name, value)

    def act(self, state, greedy=False):
        b = self.budget
        b.observe(*(raw_sample() if self.raw else decode(state)))
        mask = b.allowed(self._caps)
        if not mask.all():
            object.__setattr__(self, "masked_steps", self.masked_steps + 1)
        ag = self._agent
        idx = np.flatnonzero(mask)
        if not greedy and ag.rng.random() < ag.epsilon:
            return int(ag.rng.choice(idx)), True
        q = np.asarray(ag.q_values(state), dtype=float)
        q = np.where(mask, q, -np.inf)
        best = np.flatnonzero(q == q.max())
        return int(ag.rng.choice(best)), False

    @property
    def last_mask(self):
        return self.budget.mask


class RateLimited:
    """Limits how far the cap moves per step: at most `levels` action
    indices (15 MHz each) towards the inner agent's choice. Cap travel, not
    the number of changes, tracks thermal-cycling damage in the shield runs
    (wear_budget.py: r = +0.63 vs +0.33), and about half of DRLCap's travel
    comes from uniform exploration jumps. If the inner agent is shielded, a
    limited cap the budget forbids is raised to the lowest allowed cap above
    it, so the budget is never weakened. The inner agent learns from the
    action actually returned. Actions must be sorted by cap (true for the f2
    action set). Algorithm 1's forced max cap happens after act() and is not
    seen here; the next step starts from the last limited action."""

    def __init__(self, agent, levels=4):
        object.__setattr__(self, "_agent", agent)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "prev", None)
        object.__setattr__(self, "limited_steps", 0)

    def __getattr__(self, name):
        return getattr(self._agent, name)

    def __setattr__(self, name, value):
        setattr(self._agent, name, value)

    def act(self, state, greedy=False):
        idx, explored = self._agent.act(state, greedy=greedy)
        if self.prev is not None and abs(idx - self.prev) > self.levels:
            idx = self.prev + self.levels * (1 if idx > self.prev else -1)
            object.__setattr__(self, "limited_steps", self.limited_steps + 1)
            mask = getattr(self._agent, "last_mask", None)
            if mask is not None and not mask[idx]:
                idx = int(np.flatnonzero(mask[idx:])[0]) + idx
        object.__setattr__(self, "prev", idx)
        return idx, explored


class LowestSafe:
    """No learning: always the lowest cap the budget allows."""

    def __init__(self, actions, budget, seed=0, raw=False):
        self.caps = [a[0] for a in actions]
        self.budget = budget
        self.raw = raw
        self.epsilon = 0.0
        self.updates = 0
        self.last_loss = float("nan")
        self.masked_steps = 0
        self.rng = np.random.default_rng(seed)

    def act(self, state, greedy=False):
        self.budget.observe(*(raw_sample() if self.raw else decode(state)))
        mask = self.budget.allowed(self.caps)
        idx = np.flatnonzero(mask)
        return int(idx[np.argmin([self.caps[i] for i in idx])]), False

    def remember(self, *a):
        pass

    def learn(self):
        pass


# Thermal model (thermal_model.py, fitted on budget_d5_20261122_193157 and
# tested on another day: 10 s ahead MAE 1.1 C vs 1.7 C for "no change"):
#   T = C0 + C1 LP(P, TAU_S) + C2 LP(P, TAU_D) + C3 LP(fan/100 P, TAU_S)
TAU_S, TAU_D = 30.0, 0.5
C1, C2, C3 = 0.090, 0.072, -0.035
# Power at another clock (sweep_20261122_142513, busy samples: 6 % MAE,
# +0.7 % bias): P(f') = P_S + (P - P_S) (f'/f)^ALPHA
P_S, ALPHA = 15.0, 2.5


class ThermalBudget(Budget):
    """Slowdown budget plus a temperature limit T_max (raw samples only).

    Before each decision, for every cap c: power at c is predicted from the
    current power and clock, held for `horizon` seconds, and pushed through
    the thermal model from the current filter states, anchored to the
    measured temperature. Caps predicted above t_max - margin_t are removed;
    the lowest cap always passes the temperature test. Caps must pass both
    tests; if none does, temperature wins (the highest cap that passes it),
    counted in `conflicts`. Fan speed is read by fan_fn (NVML)."""

    def __init__(self, delta_pct=5.0, margin_pct=1.0, idle_util=5.0, t_max=65.0,
                 margin_t=1.0, horizon=10.0, fan_fn=None):
        super().__init__(delta_pct, margin_pct, idle_util)
        self.t_max, self.margin_t, self.horizon = t_max, margin_t, horizon
        self.fan_fn = fan_fn or (lambda: 0.0)
        self.ls = self.ld = self.lf = None
        self.tlast = None
        self.t_masked = self.conflicts = 0

    def observe(self, util, mem, clock, now=None):
        now = time.perf_counter() if now is None else now
        P, T, fan = float(LAST_SAMPLE["power"]), float(LAST_SAMPLE["temp"]), float(self.fan_fn())
        if self.ls is None:
            self.ls = self.ld = P
            self.lf = fan / 100 * P
        else:
            dt = min(max(now - self.tlast, 0.05), 2.0)
            self.ls += dt / TAU_S * (P - self.ls)
            self.ld += min(dt / TAU_D, 1.0) * (P - self.ld)
            self.lf += dt / TAU_S * (fan / 100 * P - self.lf)
        self.tlast = now
        self.P, self.temp, self.fan, self.clock = P, T, fan, clock  # self.T is elapsed time
        super().observe(util, mem, clock, now)

    def temp_pred(self, f_cap):
        if self.util <= 0.0:  # idle (Budget.observe zeroes util below idle_util)
            Pc = self.P
        else:
            f = max(self.clock, 1.0)
            Pc = P_S + max(self.P - P_S, 0.0) * (min(f_cap, F_REF) / f) ** ALPHA
        es = 1 - np.exp(-self.horizon / TAU_S)
        ed = 1 - np.exp(-self.horizon / TAU_D)
        return (self.temp + C1 * (Pc - self.ls) * es + C2 * (Pc - self.ld) * ed
                + C3 * (self.fan / 100 * Pc - self.lf) * es)

    def allowed(self, caps):
        slow = super().allowed(caps)
        fs = [F_REF if c is None else float(c) for c in caps]
        hot = np.array([self.temp_pred(f) > self.t_max - self.margin_t for f in fs])
        hot[int(np.argmin(fs))] = False
        both = slow & ~hot
        if hot.any():
            self.t_masked += 1
        if not both.any():
            self.conflicts += 1
            ok = np.flatnonzero(~hot)
            both = np.zeros(len(caps), bool)
            both[ok[np.argmax([fs[i] for i in ok])]] = True
        self.mask = both
        return both
