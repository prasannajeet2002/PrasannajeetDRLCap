"""Long-kernel programs (phase lines tagged _L250/_L1000) log a tick every unit, so the
ground-truth timeline has 0.25-1 s resolution instead of 5 units = 1.25-5 s. (14 Dec)"""
FN = '''

def tick_env(phases):
    """PHASEBENCH_TICK=1 for programs with long kernels (one unit >= 250 ms)."""
    txt = open(phases).read()
    return {"PHASEBENCH_TICK": "1"} if ("_L250" in txt or "_L1000" in txt) else {}
'''
s = open("record.py").read()
old = "env=dict(os.environ, CUDA_VISIBLE_DEVICES=UUID),"
assert s.count(old) == 1
s = s.replace(old, 'env=dict(os.environ, CUDA_VISIBLE_DEVICES=UUID,\n                                         **tick_env(os.path.join(HERE, "scenarios", scen + ".phases"))),')
s = s.replace("\n\ndef run_one(", FN + "\n\ndef run_one(", 1)
open("record.py", "w").write(s)
c = open("control.py").read()
old = "    env = dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, PHASEBENCH_PROGRESS=prog_path)\n"
assert c.count(old) == 1
c = c.replace(old, old + '    env.update(tick_env(os.path.join(HERE, "scenarios", a.scen + ".phases")))\n')
c = c.replace("\n\ndef ref_timeline(", FN + "\n\ndef ref_timeline(", 1)
open("control.py", "w").write(c)
print("tick patch applied")
