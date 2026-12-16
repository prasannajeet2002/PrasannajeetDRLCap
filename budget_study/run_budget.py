"""Shield experiment on GPU 1: does a slowdown budget hold, and at what energy?

  python run_budget.py [--delta 5] [--margin 1] [--repeats 3]

Policies per program and repeat, in rotating order:
  baseline       NVIDIA default
  drlcap         f2 selected model, online learning (as in the f2 evaluation)
  drlcap_shield  the same model wrapped by the budget shield (shield.py)
  lowest_safe    no learning: always the lowest cap the shield allows
  drlcap_kshield drlcap_shield with the kernel-timing estimate (kshield.py,
                 E2 fallback); the CUPTI tracer runs only for the *_k policies,
                 so its overhead counts against them
  lowest_safe_k  lowest_safe with the kernel-timing estimate
  drlcap_shield2 shield v2: raw NVML samples, idle samples at full speed
                 (shield.py docstring); --v2 runs baseline / drlcap /
                 drlcap_shield / drlcap_shield2
  drlcap_shield2s shield v2 + rate limiter (shield.RateLimited, --levels
                 action levels per step); --smooth runs baseline / drlcap /
                 drlcap_shield2 / drlcap_shield2s
  drlcap_tshield shield v2 + temperature limit --tmax (shield.ThermalBudget);
                 Algorithm 1's forced max cap is off for it, since it would
                 bypass the limit; --thermal runs baseline / drlcap_shield2 /
                 drlcap_tshield
Reuses drlcap_faithful and the thermal_study logger unchanged.
"""

import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "thermal_study"))
sys.path.insert(0, HERE)

import run_thermal as RT  # noqa: E402  (sets CUDA_VISIBLE_DEVICES="" first)
from run_thermal import A, D, E, G, W  # noqa: E402

import pynvml  # noqa: E402

import kshield as K  # noqa: E402
import safe_clock as SC  # noqa: E402
import shield as S  # noqa: E402

POLICIES = ["baseline", "drlcap", "drlcap_shield", "lowest_safe"]
KPOLICIES = ["baseline", "drlcap", "drlcap_shield", "drlcap_kshield", "lowest_safe_k"]
V2POLICIES = ["baseline", "drlcap", "drlcap_shield", "drlcap_shield2"]
SPOLICIES = ["baseline", "drlcap", "drlcap_shield2", "drlcap_shield2s"]
TPOLICIES = ["baseline", "drlcap_shield2", "drlcap_tshield"]
LIB = os.path.join(HERE, "cupti", "libkernel_stream.so")


def tracing(ktrace_dir):
    """Workloads inherit os.environ (workloads.gpu_env)."""
    if ktrace_dir is None:
        os.environ.pop("CUDA_INJECTION64_PATH", None)
        os.environ.pop("KTRACE_DIR", None)
    else:
        os.makedirs(ktrace_dir)
        os.environ["CUDA_INJECTION64_PATH"] = LIB
        os.environ["KTRACE_DIR"] = ktrace_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, default=5.0)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workloads", nargs="+", default=W.TEST)
    ap.add_argument("--policies", nargs="+", default=POLICIES)
    ap.add_argument("--kernel", action="store_true",
                    help="default policies become " + " ".join(KPOLICIES))
    ap.add_argument("--v2", action="store_true",
                    help="default policies become " + " ".join(V2POLICIES))
    ap.add_argument("--smooth", action="store_true",
                    help="default policies become " + " ".join(SPOLICIES))
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--thermal", action="store_true",
                    help="default policies become " + " ".join(TPOLICIES))
    ap.add_argument("--tmax", type=float, default=65.0)
    ap.add_argument("--tag", default="budget")
    args = ap.parse_args()
    if args.kernel and args.policies == POLICIES:
        args.policies = KPOLICIES
    if args.v2 and args.policies == POLICIES:
        args.policies = V2POLICIES
    if args.smooth and args.policies == POLICIES:
        args.policies = SPOLICIES
    if args.thermal and args.policies == POLICIES:
        args.policies = TPOLICIES
    S.watch_states(D)

    print("GPU:", G.init())
    if G.gpu_busy_by_others():
        raise SystemExit(f"GPU {G.GPU_ID} busy: {G.gpu_busy_by_others()}")
    handle = pynvml.nvmlDeviceGetHandleByIndex(G.GPU_ID)
    out = os.path.join(HERE, "results", f"{args.tag}_d{args.delta:g}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out)
    SC.install(G, os.path.join(out, "clock_cmds.csv"))
    path = os.path.abspath(RT.F2_MODEL)
    variant, kind, settings, actions = E.load_model_spec(path)
    f = open(os.path.join(out, "trace.csv"), "w", newline="")
    wr = csv.DictWriter(f, fieldnames=RT.FIELDS)
    wr.writeheader()
    log = RT.Logger(wr, handle)
    steps_f = open(os.path.join(out, "steps.csv"), "w", newline="")
    steps = csv.DictWriter(steps_f, fieldnames=D.LOG_FIELDS)
    steps.writeheader()
    log.start()
    rows, job, pol = [], 0, args.policies
    try:
        for rep in range(args.repeats):
            for wi, name in enumerate(args.workloads):
                k = (rep + wi) % len(pol)
                for policy in pol[k:] + pol[:k]:
                    shared = D.wait_gpu_free()
                    log.tag = {"exp": "budget", "job": job, "policy": policy,
                               "workload": name, "phase": "run"}
                    est = masked = e2_est = k_est = k_valid = t_masked = conflicts = ""
                    if policy == "baseline":
                        res = E.baseline_job(name)
                    else:
                        E.use_settings(settings)
                        kdir = None
                        v2 = policy.endswith("2") or policy.endswith("2s") or policy == "drlcap_tshield"
                        if policy.endswith("_k") or policy == "drlcap_kshield":
                            kdir = os.path.join(out, "ktrace", f"job{job}")
                            budget = K.KernelBudget(kdir, args.delta, args.margin)
                        elif policy == "drlcap_tshield":
                            budget = S.ThermalBudget(args.delta, args.margin, t_max=args.tmax,
                                                     fan_fn=lambda: pynvml.nvmlDeviceGetFanSpeed(handle))
                        else:
                            budget = S.Budget(args.delta, args.margin, idle_util=5.0 if v2 else 0.0)
                        if policy.startswith("lowest_safe"):
                            ag = S.LowestSafe(actions, budget, seed=job, raw=v2)
                        else:
                            ag = D.make_agent(kind, len(actions), 1000 + job)
                            ag.load(path)
                            ag.epsilon = A.EPSILON_END
                            ag.learn_start = A.LEARN_START_ONLINE
                            if policy in ("drlcap_shield", "drlcap_kshield", "drlcap_shield2",
                                          "drlcap_shield2s", "drlcap_tshield"):
                                ag = S.ShieldedAgent(ag, actions, budget, raw=v2)
                            if policy.endswith("2s"):
                                ag = S.RateLimited(ag, args.levels)
                        # Algorithm 1's "compute-bound -> max cap" belongs to
                        # DRLCap; the non-learning reference must not get it
                        D.FORCE_CASE_A = not (policy.startswith("lowest_safe") or policy == "drlcap_tshield")
                        tracing(kdir)
                        try:
                            res = D.run_job(ag, name, actions=actions, learn=True,
                                            log=steps, job_id=job)
                        finally:
                            D.FORCE_CASE_A = True
                            tracing(None)
                        if policy != "drlcap":
                            est = round(100 * budget.slowdown(), 2)
                            masked = ag.masked_steps
                            if policy == "drlcap_tshield":
                                t_masked, conflicts = budget.t_masked, budget.conflicts
                            if kdir:
                                budget.save_diag(os.path.join(kdir, "kshield_steps.csv"))
                                e2_est = round(100 * budget.e2_slow, 2)
                                k_est = round(100 * budget.k_slow, 2)
                                k_valid = round(budget.k_valid / max(budget.n_obs, 1), 3)
                    log.tag = dict(log.tag, phase="gap")
                    res.update(policy=policy, repeat=rep, job=job,
                               est_slowdown_pct=est, masked_steps=masked,
                               e2_est_pct=e2_est, k_est_pct=k_est, k_valid_frac=k_valid,
                               t_masked_steps=t_masked, t_conflicts=conflicts, tmax=args.tmax,
                               delta=args.delta, margin=args.margin,
                               gpu_shared=int(bool(shared)))
                    rows.append(res)
                    with open(os.path.join(out, "runs.csv"), "w", newline="") as g:
                        w = csv.DictWriter(g, fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows)
                    steps_f.flush()
                    print(f"budget rep {rep} {name:12s} {policy:14s} "
                          f"t={res['time_s']:6.1f}s E={res['energy_j']:7.0f}J est={est} | clock {SC.summary()}",
                          flush=True)
                    job += 1
                    time.sleep(2.0)
    finally:
        log.close()
        f.close()
        steps_f.close()
        G.reset_cap()
        print("clock commands:", SC.summary(), flush=True)
    print("saved", out)


if __name__ == "__main__":
    main()
