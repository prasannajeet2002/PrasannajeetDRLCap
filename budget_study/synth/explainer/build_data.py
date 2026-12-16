"""Chart data for the explainer, from the recorded runs; prints the final comparison table."""
import csv, glob, json, os, sys
import numpy as np
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, S)
import truth as TR
R = os.path.join(S, "out/record_20261210_090620")
K = os.path.join(S, "..", open(os.path.join(S, "out/LATEST_KERNEL2")).read().strip())
def rd(p): return list(csv.DictReader(l for l in open(p) if not l.startswith("#")))
def ref(sc):
    x = [np.array([float(r["t_s"]) for r in rd(p)]) for p in sorted(glob.glob(f"{R}/ticks_{sc}_r*.csv"))]
    n = min(map(len, x)); return np.mean([v[:n] for v in x], 0)
def sig(p, rt, t0=.5):
    t = np.array([float(r["t_s"]) for r in rd(p)]); m = min(len(t), len(rt)); ok = rt[:m] > t0
    return t[:m][ok], 100*(t[:m][ok]/rt[:m][ok]-1)
def thin(t, y, n=160):
    g = np.linspace(t[0], t[-1], n); return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(g, np.interp(g, t, y))]
D = {}
rt = ref("hidden_ai384")
D["live"] = dict(label="True slowdown over time under two shields, with the 5 percent budget", x=[0, 45], y=16, yt=[0, 5, 10, 15], xt=[0, 10, 20, 30, 40], budget=1, u="%", s=[
    dict(n="NVML", c="var(--o)", p=thin(*sig(f"{K}/ticks_hidden_ai384_guarded.csv", rt))), dict(n="Kernel timing", c="var(--a)", p=thin(*sig(f"{K}/ticks_hidden_ai384_kguarded.csv", rt)))])
for key, sc in (("m1", "alt_1000ms"), ("m2", "hidden_ai384")):
    rt = ref(sc); e0, tc, _, _ = TR.read_ticks(f"{R}/ticks_{sc}_c2100.csv")
    q = rd(f"{R}/tel_{sc}_c2100.csv"); tel = tuple(np.array([float(r[k]) for r in q]) for k in ("t", "util", "mem_util", "clock")); tel = (tel[0]-e0,)+tel[1:]
    q = rd(f"{R}/drv_{sc}_c2100.csv"); drv = (np.array([float(r["t"]) for r in q])-e0, np.array([0 if r["kind"] == "util" else 1 for r in q]), np.array([float(r["value"]) for r in q]))
    s = [dict(n="True", c="var(--ink)", p=thin(*sig(f"{R}/ticks_{sc}_c2100.csv", rt)))]
    for src, n, c in (("snap", "Normal NVML", "var(--o)"), ("drv", "200 ms samples", "var(--a)")):
        e = TR.replay(src, .3, tc[-1], tel, drv, {}, None); s.append(dict(n=n, c=c, p=thin(e[:, 0], e[:, 1])))
    D[key] = dict(label="True and estimated slowdown over time, "+sc, x=[0, 46], y=30, yt=[0, 10, 20, 30], xt=[0, 20, 40], u="%", s=s)
sw = [r for r in rd(os.path.join(S, "out/sweep_20261210_101312/summary.csv")) if r["policy"] == "fixed"]
for key, col, y, yt, u in (("s1", "max_true_slowdown_pct_worst", 25, [0, 5, 10, 15, 20, 25], "%"), ("s2", "time_over_budget_s_total", 200, [0, 50, 100, 150, 200], "s")):
    D[key] = dict(label=col.replace("_", " ")+" against checking interval", x=[.18, 2.2], log=1, y=y, yt=yt, xt=[.2, .3, .6, 1, 2], u=u, budget=int(key == "s1"), s=[
        dict(n=f"Margin {m:g} pp", c=c, d=d, p=[[float(r["interval"]), float(r[col])] for r in sw if float(r["margin"]) == m]) for m, c, d in ((0, "var(--o)", ""), (.5, "var(--mut)", "6 4"), (1, "var(--a)", ""))])
json.dump(D, open("data.json", "w"), separators=(",", ":"))
rows = rd(K+"/results.csv")
for r in rows: r["p"] = r["policy"]+("_traced" if r["policy"] == "none" and r["traced"] == "1" else "")
b = {r["scenario"]: float(r["energy_j"]) for r in rows if r["p"] == "none"}
print(len(rows), "runs; default energies", b)
for p in ("none_traced", "guarded", "kguarded", "kprobe", "oracle_guarded"):
    q = [r for r in rows if r["p"] == p]; f = lambda k: [float(r[k]) for r in q]
    print(f"{p:15s} peak {max(f('max_true_slowdown_pct')):.2f} overshoot {sum(f('excess_pp_s')):.1f} t>5.5 {sum(f('time_over_5p5_s')):.1f}s final {np.mean(f('final_slowdown_pct')):.2f} saved {np.mean([100*(1-float(r['energy_j'])/b[r['scenario']]) for r in q]):.1f} mae {np.mean(f('est_mae_pp')):.2f} readings {np.mean(f('readings')):.0f}")
    for r in q:
        t, s = sig(f"{K}/ticks_{r['scenario']}_{p}.csv", ref(r["scenario"])); i = s.argmax()
        print(f"   {r['scenario']:17s} peak {s[i]:6.2f} @ {t[i]:5.2f}s  after2s {s[t>2].max():5.2f} final {float(r['final_slowdown_pct']):5.2f} excess {float(r['excess_pp_s']):6.1f} saved {100*(1-float(r['energy_j'])/b[r['scenario']]):5.1f} bias {r['est_bias_pp']} mae {r['est_mae_pp']} guard {r['guard']}")
