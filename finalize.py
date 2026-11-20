"""After the two-arm experiment finishes on Kaggle: pick the agent, fill the plan cell, push the documented version.

Usage:  python3 finalize.py runs/v3            # download outputs (if missing), decide, build, push
        python3 finalize.py runs/v3 --dry-run  # everything except the push

Decision rule (bug-fix bundle, see plan.md section 3): adopt agent_v3 if it solves at least as many
discordant tasks as agent_v2 and its projected scorer time stays under 11 h. Otherwise keep agent_v2.
Never submits to the competition.
"""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KERNEL = 'toghrulaliyev/googledeepmindcompetitionazerbaijan-0ac9a2'
run = ROOT / sys.argv[1]
dry = '--dry-run' in sys.argv

if not (run / 'local_eval').exists():
    run.mkdir(parents=True, exist_ok=True)
    subprocess.run(['kaggle', 'kernels', 'output', KERNEL, '-p', str(run)], check=True, stdout=subprocess.DEVNULL)


def load(arm):
    p = run / 'local_eval' / f'results_{arm}.csv'
    return {r['id']: r for r in csv.DictReader(open(p))} if p.exists() else {}


A, B = load('agent_v2'), load('agent_v3')
assert A, f'no results for agent_v2 in {run} (did the run fail? read the .log there)'
startup = 6.0


def stats(rows):
    t = [float(r['agent_s']) for r in rows.values() if r['agent_s'] not in ('', 'None')]
    m = sum(t) / max(1, len(t)) / 60
    return sum(r['resolved'] == 'True' for r in rows.values()), len(rows), m, (m * 116 + startup) / 60


sa = stats(A)
if B:
    sb = stats(B)
    common = [i for i in A if i in B]
    only_a = [i for i in common if A[i]['resolved'] == 'True' and B[i]['resolved'] != 'True']
    only_b = [i for i in common if B[i]['resolved'] == 'True' and A[i]['resolved'] != 'True']
    n, k = len(only_a) + len(only_b), min(len(only_a), len(only_b))
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    # tie on solved tasks -> prefer the arm with the lower projected scorer time (the 12 h limit is the bigger risk)
    chosen = 'agent_v3' if (len(only_b) >= len(only_a) and sb[3] <= sa[3]) else 'agent_v2'
    result_line = (f'agent_v2 {sa[0]}/{sa[1]}, agent_v3 {sb[0]}/{sb[1]} on the 72 locally scorable tasks; '
                   f'discordant: only v2 {len(only_a)}, only v3 {len(only_b)} (sign test p = {p:.2f}). '
                   f'Chosen: `{chosen}`')
    st = sb if chosen == 'agent_v3' else sa
else:
    chosen, st = 'agent_v2', sa
    result_line = f'agent_v2 {sa[0]}/{sa[1]} (agent_v3 arm did not finish)'
time_line = f'{st[3]:.1f} h ({st[2]:.1f} min mean agent time per task, measured at concurrency 4, so conservative)'

plan = (ROOT / 'plan.md').read_text()
plan = plan.replace('{DEFAULT}', chosen).replace('{RESULT_LINE}', result_line).replace('{TIME_LINE}', time_line)
(ROOT / 'plan_filled.md').write_text(plan)
print(result_line, '\n', time_line)

subprocess.run([sys.executable, str(ROOT / 'build_notebook.py'), '--arms', chosen, '--default', chosen, '--no-eval',
                '--label', 'v4', '--plan', 'plan_filled.md', '--embed', 'runs/v2', str(run.relative_to(ROOT))],
               check=True, cwd=ROOT)
if not dry:
    subprocess.run(['kaggle', 'kernels', 'push', '-p', str(ROOT / 'kernel')], check=True)
    print('Pushed v4 (docs + zip only, no eval). Nothing submitted to the competition.')
