"""Build the next version of the Kaggle notebook (multi-arm local evaluation).

Usage examples:
  # experiment version: write zip of the default arm, then evaluate two arms on the 72-task set
  python3 build_notebook.py --arms agent_v2 agent_v3 --default agent_v2 --label v3-experiment
  # documentation version: no eval, embed finished runs, plan cell on top
  python3 build_notebook.py --arms agent_v3 --default agent_v3 --no-eval --label v4 \
      --plan plan.md --embed runs/v3
Then: kaggle kernels push -p kernel

Inputs: ref/ours/<notebook>.ipynb (the team's notebook; its learning cells are kept),
        agent_*/ folders, eval_tasks_*.json, nb_parts/*.py (install + vLLM cell code).
Text written into the notebook is public-safe: it describes the notebook and the competition only.
"""
import argparse
import copy
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--arms', nargs='+', default=['agent_v2'])
ap.add_argument('--default', default=None, help='arm packaged into submission.zip (default: first arm)')
ap.add_argument('--tasks', default='eval_tasks_v2.json')
ap.add_argument('--concurrency', type=int, default=4)
ap.add_argument('--no-eval', action='store_true')
ap.add_argument('--label', default='dev')
ap.add_argument('--plan', help='markdown file inserted as the first cell')
ap.add_argument('--embed', nargs='*', default=[], help='run folders (with local_eval/results_*.csv) to embed')
ap.add_argument('--out-dir', default=str(ROOT / 'kernel'), help='where the notebook and metadata are written')
args = ap.parse_args()
DEFAULT = args.default or args.arms[0]
assert DEFAULT in args.arms

src_nb_path = next((ROOT / 'ref' / 'ours').glob('*.ipynb'))
src = json.loads(src_nb_path.read_text())
orig = src['cells']
PART = lambda n: (ROOT / 'nb_parts' / n).read_text()


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'source': text.strip('\n'), 'outputs': [], 'execution_count': None}


def keep(i):
    c = copy.deepcopy(orig[i])
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None
    return c


def arm_files(arm):
    d = ROOT / arm
    return {str(p.relative_to(d)): p.read_text(encoding='utf-8') for p in sorted(d.rglob('*')) if p.is_file()}


def mcnemar_p(b, c):
    """Exact two-sided sign test on discordant pairs (b = only A solved, c = only B solved)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def embed_markdown(run_dir):
    run_dir = Path(run_dir)
    files = sorted((run_dir / 'local_eval').glob('results_*.csv')) or [run_dir / 'local_eval' / 'results.csv']
    res = {}
    for f in files:
        arm = f.stem.replace('results_', '') if f.stem != 'results' else run_dir.name
        res[arm] = {r['id']: r for r in csv.DictReader(open(f))}
    out = [f'**Run `{run_dir.name}`**']
    for arm, rows in res.items():
        ok = sum(r['resolved'] == 'True' for r in rows.values())
        t = [float(r['agent_s']) for r in rows.values() if r['agent_s'] not in ('', 'None')]
        out.append(f'- `{arm}`: **{ok}/{len(rows)}** resolved, mean agent time {sum(t) / max(1, len(t)) / 60:.1f} min/task')
    arms = list(res)
    if len(arms) == 2:
        a, b = arms
        common = [i for i in res[a] if i in res[b]]
        oa = [i for i in common if res[a][i]['resolved'] == 'True' and res[b][i]['resolved'] != 'True']
        ob = [i for i in common if res[b][i]['resolved'] == 'True' and res[a][i]['resolved'] != 'True']
        out.append(f'- Paired on {len(common)} tasks: only `{a}` solved {len(oa)} {oa}; only `{b}` solved {len(ob)} {ob}; '
                   f'exact sign-test p = {mcnemar_p(len(oa), len(ob)):.2f}')
    ids = list(dict.fromkeys(i for rows in res.values() for i in rows))
    out.append('\n| task | ' + ' | '.join(arms) + ' |\n|---|' + '---|' * len(arms))
    for i in ids:
        cellv = []
        for arm in arms:
            r = res[arm].get(i)
            cellv.append('' if r is None else ('✅' if r['resolved'] == 'True' else '❌') +
                         f" {r['tool_calls']}c {float(r['agent_s'] or 0) / 60:.1f}m" +
                         (' ⏱' if 'timeout' in (r.get('error') or '') else ''))
        out.append(f'| {i} | ' + ' | '.join(cellv) + ' |')
    return '\n'.join(out)


EVAL_TASKS = json.loads((ROOT / args.tasks).read_text())
ARMS = {a: arm_files(a) for a in args.arms}
cells = []

if args.plan:
    cells.append(md((ROOT / args.plan).read_text(encoding='utf-8')))

cells.append(md(f"""
# Gemma 4 Developer Agent: single-agent coding agent + local evaluation ({args.label})

What this notebook does, top to bottom:
1. **Data exploration** of the competition files (tasks, snapshots, code graphs).
2. **Install** the offline wheelhouse (Python 3.12 image is required; the cell checks it).
3. **Build the agent(s)**: every file that goes into `submission.zip` is visible as text in one cell.
4. **Write `submission.zip`** for the default agent (`{DEFAULT}`), before any long work, so it always exists.
5. **Local evaluation** (skipped during the competition rerun): start vLLM, run each agent on the same fixed
   task list, compare them task by task, and project the 12-hour scorer time.
6. **Results** of earlier runs, embedded as static tables.

Configuration lineage: the public *Budget-Fit* recipe (8 min / 28 calls / 8192 output tokens,
credit: verracodeguacas, flexonafft) with prompt changes that are tested one at a time in section 5.
"""))

cells.append(md('## 1. Data exploration'))
cells += [keep(i) for i in range(0, 5)]

cells.append(md("""
## 2. Install packages (offline wheelhouse)
Fixes taken from the official starter: remove broken `cutlass` `.pth` hooks, restore the `+cu128` wheel tags,
silence noisy loggers. Fails fast if the image is not Python 3.12 (the wheelhouse is cp312).
"""))
cells.append(code(PART('install.py')))
cells += [keep(i) for i in (16, 17, 18)]

arm_doc = '\n'.join(f'- `{a}`' + (' (default, packaged into the zip)' if a == DEFAULT else '') for a in ARMS)
cells.append(md(f"""
## 3. Build the agent(s)
Each agent ("arm") is a dict of files. Arms differ by **one** change, so a difference in results can be
attributed to that change.
{arm_doc}
"""))
cells.append(code(
    'ARMS = ' + json.dumps(ARMS, indent=1, ensure_ascii=False) + f'\nDEFAULT_ARM = {DEFAULT!r}\n' + r'''

DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING_DIR = Path('/kaggle/working')
ARM_DIRS = {}
for arm, files in ARMS.items():
    d = WORKING_DIR / 'agents' / arm
    if d.exists():
        shutil.rmtree(d)
    for rel, text in files.items():
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')
    ARM_DIRS[arm] = d
AGENT_DIR = ARM_DIRS[DEFAULT_ARM]

models_used = {re.search(r'^model:\s*(\S+)', f['agent.yaml'], re.M).group(1) for f in ARMS.values()}
assert len(models_used) == 1, f'All arms must use one base model (one vLLM server): {models_used}'
MODEL_NAME = models_used.pop()
print('Arms:', list(ARMS), '| default:', DEFAULT_ARM, '| model:', MODEL_NAME)
print(ARMS[DEFAULT_ARM]['eval_config.yaml'])
'''))

cells += [keep(7), keep(8)]
cells.append(code(r'''
# submission.zip = default arm. agent.yaml must sit at the zip root.
import zipfile
from adk_submission import validate_directory
from swegemma.config import ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES, build_submission_limits

limits, gen_constraints = build_submission_limits()
for p in AGENT_DIR.rglob('*'):
    assert not p.is_symlink(), f'Symlink: {p}'
for d in ARM_DIRS.values():
    validate_directory(d, limits=limits)

zip_path = Path(shutil.make_archive(str(WORKING_DIR / 'submission'), 'zip', root_dir=AGENT_DIR))
with zipfile.ZipFile(zip_path) as zf:
    infos = zf.infolist()
    names = [i.filename for i in infos]
    assert 'agent.yaml' in names, 'agent.yaml zip-in kökündə olmalıdır!'
    assert sum(i.file_size for i in infos) <= MAX_SUBMISSION_SIZE_BYTES, '3 GiB limiti aşılıb'
    for i in infos:
        if not i.is_dir():
            assert Path(i.filename).suffix.lower() in ALLOWED_SUBMISSION_EXTENSIONS, f'İcazəsiz fayl: {i.filename}'
print('\n'.join(names))
print(f'\nReady: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB), arm = {DEFAULT_ARM}')
'''))

cells.append(md(f"""
## 4. Local evaluation: method
**Why local:** one public score is one noisy draw. Re-submitting identical files moves the score by about
±3 tasks of 58 (public analyses of repeated draws: pooled SD ≈ 1.6 tasks). The leaderboard cannot rank two
similar configs; a paired local comparison can.

**Task set:** the {len(EVAL_TASKS)} published tasks whose tests can be verified locally (fastapi + rich; list from
a public analysis notebook). Tasks outside this list fail verification even with a correct fix (pytest exit
code 2 / environment errors), so including them only adds noise.

**Pairing:** every arm runs on the same tasks in the same session. Only tasks whose outcome *differs*
between arms carry information; an exact sign test on those discordant tasks says whether the difference is
more than chance. Rule of thumb: adopt a change if it wins on clearly more discordant tasks than it loses
(for example 6 vs 1) **and** it does not increase time per task.

**Concurrency:** {args.concurrency} tasks run at once against one vLLM server (≈3× faster than sequential).
Per-task times are therefore slightly inflated versus the scorer; the time projection is conservative.

`RUN_LOCAL_EVAL = False` → only `submission.zip` is written. The eval never runs during the competition rerun.
"""))
cells.append(code(
    f'RUN_LOCAL_EVAL = {not args.no_eval}\nVERSION_LABEL = {args.label!r}\nCONCURRENCY = {args.concurrency}\n'
    f'ARMS_TO_EVAL = {list(ARMS)!r}\nEVAL_TASK_IDS = ' + json.dumps(EVAL_TASKS) + r'''
EVAL_WALL_BUDGET_H = 10.5  # Kaggle session limit is 12 h; no new task starts after this

IS_RERUN = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
DO_EVAL = RUN_LOCAL_EVAL and not IS_RERUN
print('DO_EVAL =', DO_EVAL, '| arms:', ARMS_TO_EVAL, '| tasks:', len(EVAL_TASK_IDS))
'''))
cells.append(code(PART('vllm.py')))
cells.append(code(r'''
if DO_EVAL:
    import asyncio, concurrent.futures, tarfile, yaml
    import pandas as pd
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    TASKS_PATH = DATA_DIR / 'tasks.jsonl'
    all_tasks = {t.instance_id: t for t in load_tasks(TASKS_PATH)}
    eval_tasks = [all_tasks[i] for i in EVAL_TASK_IDS]
    OUT = WORKING_DIR / 'local_eval'; OUT.mkdir(exist_ok=True)

    def make_evaluator(arm):
        d = ARM_DIRS[arm]
        ev = (yaml.safe_load((d / 'eval_config.yaml').read_text()) or {}).get('evaluation', {})
        return Evaluator(EvalConfig(
            tasks_path=TASKS_PATH, snapshots_dir=DATA_DIR / 'snapshots', results_dir=WORKING_DIR / f'results_{arm}',
            submission_dir=d, models=models, sandbox='subprocess',
            timeout_seconds=int(ev.get('timeout_seconds', 300)), verification_timeout_seconds=300,
            max_time_minutes=float(ev.get('max_time_minutes', 60.0)), max_tool_calls=int(ev.get('max_tool_calls', 100)),
            max_turns=int(ev['max_turns']) if ev.get('max_turns') is not None else None,
            limits=limits, generation_constraints=gen_constraints, adapter_manifest=adapters,
            context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
            events_compaction_config=EventsCompactionConfig(
                compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
            graph_dir=str(DATA_DIR / 'graphs'), embeddings_dir=str(DATA_DIR / 'embeddings'),
            wheels_dir=DATA_DIR / 'wheels', verbose=False))

    async def run_arm(arm):
        evaluator, rows, sem = make_evaluator(arm), [], asyncio.Semaphore(CONCURRENCY)
        (OUT / arm).mkdir(exist_ok=True)

        async def one(idx, task):
            async with sem:
                if (time.time() - NOTEBOOK_T0) / 3600 > EVAL_WALL_BUDGET_H:
                    return
                t = time.time()
                try:
                    r = await evaluator.evaluate_task(task=task, task_index=idx, total_tasks=len(eval_tasks))
                    patch = (r.agent_patch or '').strip()
                    row = dict(id=task.instance_id, repo=task.repo, resolved=bool(r.resolved),
                               exit_code=getattr(r, 'test_exit_code', None), patch_chars=len(patch),
                               tool_calls=getattr(r, 'tool_calls', None),
                               agent_s=round(float(getattr(r, 'duration_seconds', 0) or 0), 1),
                               wall_s=round(time.time() - t, 1), error=str(getattr(r, 'error', '') or '')[:300])
                    (OUT / arm / f'{task.instance_id}.patch').write_text(patch)
                except Exception as e:  # one broken task must not stop the run
                    row = dict(id=task.instance_id, repo=task.repo, resolved=False, exit_code=None, patch_chars=0,
                               tool_calls=None, agent_s=None, wall_s=round(time.time() - t, 1),
                               error=f'{type(e).__name__}: {e}'[:300])
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUT / f'results_{arm}.csv', index=False)  # saved after every task
                print(f"[{arm} {len(rows)}/{len(eval_tasks)}] {row['id']}: resolved={row['resolved']} "
                      f"calls={row['tool_calls']} agent={row['agent_s']}s {row['error'][:60]}", flush=True)

        await asyncio.gather(*(one(i, t) for i, t in enumerate(eval_tasks, start=1)))
        return pd.DataFrame(rows)

    def run_sync(coro):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    def pack_arm(arm):
        """Traces, logs and patches of one arm become one file: hundreds of loose files break output downloads."""
        dirs = [d for d in (WORKING_DIR / f'results_{arm}', OUT / arm) if d.exists()]
        archive = WORKING_DIR / f'run_{arm}.tar.gz'
        with tarfile.open(archive, 'w:gz') as tf:
            for d in dirs:
                tf.add(d, arcname=str(d.relative_to(WORKING_DIR)))
        with tarfile.open(archive) as tf:
            names = tf.getnames()  # reading it back proves the archive is complete
        for d in dirs:
            shutil.rmtree(d)
        print(f"{archive.name}: {sum('/traces/' in n for n in names)} traces, "
              f"{sum('/logs/' in n for n in names)} logs, {sum(n.endswith('.patch') for n in names)} patches, "
              f"{archive.stat().st_size / 1e6:.1f} MB", flush=True)

    RESULTS = {}
    for arm in ARMS_TO_EVAL:
        t = time.time()
        try:
            RESULTS[arm] = run_sync(run_arm(arm))
        finally:
            pack_arm(arm)  # right after each arm, so a later failure cannot lose it
        print(f'== {arm}: {int(RESULTS[arm].resolved.sum())}/{len(RESULTS[arm])} resolved '
              f'in {(time.time() - t) / 60:.0f} min ==')
'''))

cells.append(md("""
## 5. Paired comparison and 12-hour time check
- **Paired table:** per task, which arm solved it. The sign test uses only the discordant tasks.
- **Time:** the scorer runs ~116 tasks inside a 12-hour limit; going over gives no score at all.
  Projection = mean agent time per task × 116 + startup. It must stay under ~11 h.
"""))
cells.append(code(r'''
if DO_EVAL and RESULTS:
    from math import comb
    def sign_p(b, c):
        n, k = b + c, min(b, c)
        return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

    summary = {}
    for arm, df in RESULTS.items():
        m = df.agent_s.dropna().mean() / 60
        summary[arm] = dict(resolved=int(df.resolved.sum()), n=len(df), mean_agent_min=round(m, 2),
                            timeouts=int(df.error.str.contains('timeout').sum()),
                            projected_h=round((m * 116 + SERVER_STARTUP_MIN) / 60, 2))
        print(arm, summary[arm], '| by repo:', df.groupby('repo').resolved.sum().to_dict())
    if len(RESULTS) == 2:
        a, b = list(RESULTS)
        j = RESULTS[a][['id', 'resolved']].merge(RESULTS[b][['id', 'resolved']], on='id', suffixes=(f'_{a}', f'_{b}'))
        only_a = j[j[f'resolved_{a}'] & ~j[f'resolved_{b}']].id.tolist()
        only_b = j[~j[f'resolved_{a}'] & j[f'resolved_{b}']].id.tolist()
        p = sign_p(len(only_a), len(only_b))
        print(f'\nonly {a}: {len(only_a)} {only_a}\nonly {b}: {len(only_b)} {only_b}\nexact sign test p = {p:.3f}')
        summary['paired'] = dict(only_a=only_a, only_b=only_b, p=round(p, 3))
        display(j)
    (WORKING_DIR / 'local_eval' / 'summary.json').write_text(json.dumps(summary, indent=1))
'''))
cells.append(code(r'''
if DO_EVAL:
    server.stop()
print('submission.zip exists:', (WORKING_DIR / 'submission.zip').exists(), '| arm:', DEFAULT_ARM)
print(f'Notebook total: {(time.time() - NOTEBOOK_T0) / 3600:.2f} h')
'''))

cells.append(md('## 6. Results of earlier runs (static copies)\n\n' + (
    '\n\n'.join(embed_markdown(r) for r in args.embed) if args.embed else
    'None embedded in this version. This version\'s own results are in the section 4–5 outputs and in '
    '`local_eval/` (Output tab).') +
    '\n\nLegend: ✅ solved, ❌ not solved, `Nc` tool calls used, `Nm` minutes, ⏱ hit the 8-minute cap.'))

nb = {'cells': cells, 'metadata': src.get('metadata', {}),
      'nbformat': src.get('nbformat', 4), 'nbformat_minor': src.get('nbformat_minor', 5)}
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
meta = json.loads((ROOT / 'ref' / 'ours' / 'kernel-metadata.json').read_text())
meta['docker_image'] = json.loads((ROOT / 'ref' / 'starter' / 'kernel-metadata.json').read_text())['docker_image']
(out_dir / meta['code_file']).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(out_dir / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print(f"Wrote {out_dir / meta['code_file']} ({len(cells)} cells), arms={list(ARMS)}, default={DEFAULT}, eval={not args.no_eval}")
