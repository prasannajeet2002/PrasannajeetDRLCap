"""Apply after the 13 Dec repeats finish: control.py and real_control.py use kest_v3
(identical estimates) and record every estimator input to kin_<tag>.jsonl for offline
replay; control.py gains policy `sched` (preset cap schedule, tracer on, no feedback),
used to collect estimator test data."""
import shutil
for f in ("control.py", "real_control.py"):
    shutil.copy(f, f + ".bak_20261213v3")
s = open("control.py").read()
R = [('choices=["fixed", "adaptive", "guarded", "oracle", "oracle_guarded", "kguarded", "kprobe", "none"]',
      'choices=["fixed", "adaptive", "guarded", "oracle", "oracle_guarded", "kguarded", "kprobe", "none", "sched"]'),
     ('    ap.add_argument("--eps", type=float, default=EPS, help="error allowance for guarded rules (pp)")\n',
      '    ap.add_argument("--eps", type=float, default=EPS, help="error allowance for guarded rules (pp)")\n'
      '    ap.add_argument("--sched", default="0:4,2100:4,2400:4,2250:4",\n'
      '                    help="policy sched: cycle of cap:seconds (0 = default clocks)")\n'),
     ('    kpol = a.policy in ("kguarded", "kprobe")\n',
      '    kpol = a.policy in ("kguarded", "kprobe")\n'
      '    sched = [(int(c), float(d)) for c, d in (x.split(":") for x in a.sched.split(","))]\n'
      '    if a.policy == "sched":\n        a.trace = True\n'),
     ('        import kest as KE\n', '        import kest_v3 as KE\n'),
     ('        kest = KE.KEst(kdir)\n', '        kest = KE.KEst(kdir, record=os.path.join(out, f"kin_{tag}.jsonl"))\n'),
     ('        D = a.interval if a.policy in ("fixed", "oracle", "none") else D_MIN\n',
      '        D = a.interval if a.policy in ("fixed", "oracle", "none") else D_MIN\n'
      '        if a.policy == "sched":\n            D = 0.2\n'),
     ('            if a.policy == "none":                    # NVIDIA default clocks: energy/time reference\n',
      '            if a.policy == "sched":                   # preset schedule, independent of any estimate\n'
      '                ph = T % sum(d for _, d in sched)\n'
      '                for c_s, d_s in sched:\n'
      '                    if ph < d_s:\n                        break\n'
      '                    ph -= d_s\n'
      '                cap_new, D = (c_s if c_s else CAPS[-1]), 0.2\n'
      '            if a.policy == "none":                    # NVIDIA default clocks: energy/time reference\n'),
     ('"interval": a.interval if a.policy in ("fixed", "oracle", "none") else "adaptive"',
      '"interval": a.interval if a.policy in ("fixed", "oracle", "none") else ("sched" if a.policy == "sched" else "adaptive")')]
for x, y in R:
    assert s.count(x) == 1, x[:60]
    s = s.replace(x, y)
open("control.py", "w").write(s)
r = open("real_control.py").read()
for x, y in [("        import kest as KE\n", "        import kest_v3 as KE\n"),
             ("        kest = KE.KEst(kdir)\n", '        kest = KE.KEst(kdir, record=os.path.join(out, f"kin_{tag}.jsonl"))\n')]:
    assert r.count(x) == 1, x
    r = r.replace(x, y)
open("real_control.py", "w").write(r)
print("patched control.py and real_control.py")
