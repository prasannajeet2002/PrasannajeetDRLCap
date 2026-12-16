s=open("template.html").read()
R={
"@@HEADLINE@@":"With the new method the true slowdown stays near the 5 % budget, where the NVML-based one reached 12 %",
"@@STAND@@":"on six benchmark programs, the new shield had a highest peak of 6.6 %, spent 0.9 s in total above 5.5 %, and saved 14.3 % energy. On real programs it looks promising, but the full test must be repeated.",
"@@RESHEAD@@":"Result: kernel timing almost removes the overshoot, for about 3 pp less energy saving",
"@@RESTABLE@@":'''<div class="scroll"><table><thead><tr><th>Slowdown estimate</th><th class="n">Highest peak</th><th class="n">Overshoot (pp·s)</th><th class="n">Time above 5.5 %</th><th class="n">Energy saved</th><th class="n">Average estimate error</th></tr></thead><tbody>
<tr><td>NVML, 200 ms samples</td><td class="n">13.9 %</td><td class="n">352.4</td><td class="n">63.1 s</td><td class="n">17.6 %</td><td class="n">2.28 pp</td></tr>
<tr><td><b>Kernel timing</b></td><td class="n"><b>6.6 %</b></td><td class="n"><b>1.1</b></td><td class="n"><b>0.9 s</b></td><td class="n"><b>14.3 %</b></td><td class="n"><b>0.43 pp</b></td></tr>
<tr><td>Kernel timing with probing</td><td class="n">5.9 %</td><td class="n">0.4</td><td class="n">0.3 s</td><td class="n">13.9 %</td><td class="n">0.54 pp</td></tr>
<tr><td>Oracle (true slowdown)</td><td class="n">6.0 %</td><td class="n">2.3</td><td class="n">1.0 s</td><td class="n">18.7 %</td><td class="n">0.03 pp</td></tr></tbody></table></div>''',
"@@RESTEXT@@":'''<h3>How to read it</h3><ul><li><b>NVML's extra saving isn't free.</b> On <code>hidden_ai384</code> it saved 26 % energy, but with a true final slowdown of 11.6 %. It saved more because it broke the budget.</li>
<li><b>Kernel timing is the safe, slightly cautious choice.</b> All six programs finished between 4.0 and 4.5 % slowdown.</li>
<li><b>The gap to the oracle</b> (14.3 against 18.7 % saved) is the price of caution: unknown kernels count as worst case, and we keep a 0.5 pp allowance. The oracle runs without that allowance, which is also why its overshoot is slightly higher than ours.</li>
<li><b>Small peaks remain in the first few seconds.</b> The highest, 6.6 %, came 0.6 s after the start of <code>alt_200ms</code>.</li>
<li><b>Probing makes little difference.</b> With one run each, we can't say it's better or worse.</li>
<li><b>The tracer's cost is small here:</b> with no capping, runs took 0.06 % longer on average and used about 0.3 % more energy.</li></ul>''',
"@@DATA@@":open("data.json").read()}
for k,v in R.items(): assert k in s,k; s=s.replace(k,v)
a="<li>The budget isn't strictly held in the first second or so.</li>"; assert a in s
s=s.replace(a,"<li>The budget isn't strictly held in the first few seconds: on the benchmark, short peaks reached 6.6 %.</li>")
import re  # nbsp fix: keep number and unit together, outside the script
h,t=s.rsplit("<script>{",1); h=re.sub(r"(?<=\d) (?=(%|pp|s|ms|MHz|J)\b|%)","\u00a0",h); s=h+"<script>{"+t
assert "@@" not in s; open("index.html","w").write(s)
