"""Build the next version of our Kaggle notebook from our latest version + agent_v2/.

Usage:  python3 build_notebook.py
Input:  ref/ours/<latest notebook>.ipynb, agent_v2/**, eval_tasks_v1.json
Output: kernel/<slug>.ipynb + kernel/kernel-metadata.json  (push with: kaggle kernels push -p kernel)

The team's original learning cells (exploration, vLLM notes, images) are kept as-is.
Only broken or missing cells are replaced. Each new cell says why it exists.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / 'ref' / 'ours'
OUT_DIR = ROOT / 'kernel'
AGENT_DIR = ROOT / 'agent_v2'
EVAL_TASKS = json.loads((ROOT / 'eval_tasks_v1.json').read_text())

src_nb_path = next(SRC_DIR.glob('*.ipynb'))
src = json.loads(src_nb_path.read_text())
orig = src['cells']


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n')}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'source': text.strip('\n'),
            'outputs': [], 'execution_count': None}


def keep(i):
    c = copy.deepcopy(orig[i])
    if c['cell_type'] == 'code':
        c['outputs'], c['execution_count'] = [], None
    return c


agent_files = {
    str(p.relative_to(AGENT_DIR)): p.read_text(encoding='utf-8')
    for p in sorted(AGENT_DIR.rglob('*')) if p.is_file()
}

cells = []

import argparse, csv
ap = argparse.ArgumentParser()
ap.add_argument('--results', help='runs/<ver> folder with local_eval/results.csv to embed in the notebook')
ap.add_argument('--no-eval', action='store_true', help='set RUN_LOCAL_EVAL=False (fast version: docs + zip only)')
ap.add_argument('--version-label', default='v2')
args = ap.parse_args()


def results_markdown(run_dir):
    """Static table of an earlier run, so reviewers see results without re-running 3-4 GPU hours."""
    run_dir = Path(run_dir)
    rows = list(csv.DictReader(open(run_dir / 'local_eval' / 'results.csv')))
    summ_p = run_dir / 'local_eval' / 'summary.json'
    summ = json.loads(summ_p.read_text()) if summ_p.exists() else {}
    ok = sum(r['resolved'] == 'True' for r in rows)
    out = [f'**Resolved {ok}/{len(rows)}** on the fixed 20-task set.']
    if summ:
        out.append(f"Mean wall time per task {summ.get('mean_wall_min')} min → projected scorer run "
                   f"**{summ.get('projected_h')} h** (limit 12 h, our safety line 11 h).")
    by_repo = {}
    for r in rows:
        a = by_repo.setdefault(r['repo'], [0, 0]); a[0] += r['resolved'] == 'True'; a[1] += 1
    out.append('By repo: ' + ', '.join(f'{k} {v[0]}/{v[1]}' for k, v in sorted(by_repo.items())))
    out.append('\n| task | resolved | tool calls | agent s | wall s | error |\n|---|---|---|---|---|---|')
    for r in rows:
        err = (r.get('error') or '').replace('|', '/')[:60]
        out.append(f"| {r['id']} | {'✅' if r['resolved'] == 'True' else '❌'} | {r['tool_calls']} | "
                   f"{r['agent_s']} | {r['wall_s']} | {err} |")
    return '\n'.join(out)


cells.append(md(f"""
# Gemma 4 Developer Agent — Azerbaijan team

## 👋 Start here (review guide, {args.version_label})
This version was built by Claude (as the team asked: "keep building"). **Nothing was submitted to the
competition**; that stays our decision. Full reasoning and progress tracker: **Appendix A/B at the bottom** of this notebook.

### What changed compared to our previous version (the 0.10 submission)
| | Before (our version) | Now | Why |
|---|---|---|---|
| `submission.zip` | zip cell was inside `\"\"\"...\"\"\"`, so no zip was written | real code + validation (cell 3) | the scorer needs the zip |
| Time per task | 5 min | **8 min** | 5 min cut off many runs before the fix was written |
| Tool calls | 40 | **28** (+ 80 turns, 240 s per command) | fewer, more decisive calls (public Budget-Fit recipe, ~0.22–0.24) |
| `max_output_tokens` | 16384 | **8192** | prompt + output must fit in the 32,768 context |
| Thinking | default | budget 4096 | keeps reasoning, limits rambling |
| Prompt | starter, "finish in 8–10 turns" | our own (cell 3, `prompts/system.md`) | edit by call 12, fix sync + async copies, scratch files in `/tmp`, `git status` before submit |
| Evaluation | none | **local eval on 20 fixed tasks** + 12 h time check (sections 4–5) | the leaderboard is too noisy to steer by (±6 tasks) |

### How to review (10 minutes)
1. Read the **agent cell** (section 3): it writes `agent.yaml`, `prompts/system.md`, `configs/sampling.yaml`,
   `eval_config.yaml`. The prompt is the part most worth challenging.
2. Look at **section 6 (results)** below: which tasks were solved, how long each took.
3. Check the **time check**: projected hours must be under 11.
4. Output tab → `submission.zip` is the file we would submit; `local_eval/` has per-task patches.

Cell order: explore data → install packages → build agent → **write submission.zip** → start vLLM → local eval.
The zip is written *before* the long eval, so it exists even if the eval crashes.

Credits: *Budget-Fit* config from public notebooks (verracodeguacas/gemma-4-agent-budget-fit-single-agent,
flexonafft/gemma-4-budget-aware-coding-agent-v2); three prompt rules from the public 0.24 notebook.
"""))

# Team exploration cells (unchanged)
cells.append(md('## 1. Data exploration (team notes)'))
cells += [keep(i) for i in range(0, 5)]

# Install (starter-robust version + team comments)
cells.append(md("""
## 2. Install packages (offline wheelhouse)
Same as before, plus two fixes from the official starter: remove broken `cutlass` `.pth` hooks,
and silence noisy loggers.
"""))
cells.append(code(r'''
import os, glob, shutil, subprocess, sys, importlib, logging, json, re, time
from pathlib import Path

NOTEBOOK_T0 = time.time()

# Wheelhouse cp312 ucundur; Python 3.13 image-de pip 'not a supported wheel' verir (v1 bu sebebden dusdu)
assert sys.version_info[:2] == (3, 12), f'Python 3.12 lazımdır, bu image {sys.version.split()[0]} verir — kernel-metadata docker_image yoxla'

# Umumi meqsed gpunun tam semereli islemesi yolundadir
for k, v in {
    'TRANSFORMERS_NO_TF': '1',
    'TRANSFORMERS_NO_FLAX': '1',
    # transformers librarysi huggingface ile isleyir, internetden hecne cekmeye ehtiyac yoxdur
    'TRANSFORMERS_OFFLINE': '1',
    'VLLM_NO_USAGE_STATS': '1',
    'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
    # Modelin gpuya yuklenmesi uzun cekə biler
    'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
    'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1',
    'NCCL_DEBUG': 'WARN',
    'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
    'LITELLM_TELEMETRY': 'False',
    'LITELLM_LOG': 'WARNING',
    # vLLM lokal openai api serveri qaldirir, acar teleb olunur ve saxtasi yaradilir
    'OPENAI_API_KEY': 'EMPTY',
    'LOCAL_API_KEY': 'EMPTY',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'OTEL_SDK_DISABLED': 'true',
    'OTEL_PYTHON_DISABLED': 'true',
}.items():
    os.environ[k] = v


def configure_logging():
    for name in ('LiteLLM', 'LiteLLM Router', 'LiteLLM Proxy', 'litellm', 'httpx', 'httpcore',
                 'openai', 'urllib3', 'opentelemetry', 'opentelemetry.context'):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if 'litellm' in name.lower():
            lg.propagate = False
            lg.handlers.clear()


configure_logging()

# Wheelhouse qovluğunu avtomatik tapırıq (path deyisse de isleyir)
WHEELHOUSE = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
if not any(WHEELHOUSE.glob('*.whl')):
    candidates = sorted({Path(p).parent for p in glob.glob('/kaggle/input/**/*.whl', recursive=True)})
    assert candidates, 'Heç bir .whl tapılmadı — wheelhouse dataseti Add Input ilə əlavə olunmayıb!'
    WHEELHOUSE = candidates[0]
print('Wheelhouse:', WHEELHOUSE)

# Broken cutlass .pth hooks import xetasi verir — silirik
for pat in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
            '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pat):
        try:
            os.unlink(pth)
        except OSError:
            pass

# Kaggle dataset upload '+cu128' isaresini silir — geri qaytaririq
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp / name).exists():
        shutil.copyfile(w, tmp / name)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *sorted(map(str, tmp.glob('*.whl')))], check=True)
importlib.invalidate_caches()
configure_logging()
print('Paketlər quraşdırıldı')
'''))

# Team vLLM notes + images (unchanged)
cells += [keep(i) for i in (16, 17, 18)]

# Build agent
cells.append(md("""
## 3. Build the agent (v2)
All agent files live in one dict, so the exact submitted content is visible in one place.
To change the agent: edit this dict (or `agent_v2/` in the repo and rebuild), and change **one thing at a time**.
"""))
cells.append(code(
    "AGENT_FILES = " + json.dumps(agent_files, indent=1, ensure_ascii=False) + "\n" + r'''

DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING_DIR = Path('/kaggle/working')
AGENT_DIR = WORKING_DIR / 'my_agent'

if AGENT_DIR.exists():
    shutil.rmtree(AGENT_DIR)
for rel, text in AGENT_FILES.items():
    p = AGENT_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')

MODEL_NAME = re.search(r'^model:\s*(\S+)', AGENT_FILES['agent.yaml'], re.M).group(1)
print('Agent files:', sorted(AGENT_FILES))
print('Model:', MODEL_NAME)
print(AGENT_FILES['eval_config.yaml'])
'''))

# Submit explanation (team) + fixed zip cell
cells += [keep(7), keep(8)]
cells.append(code(r'''
# FIX: evvelki versiyada bu cell string icinde idi, ona gore submission.zip yaradilmirdi.
import zipfile
from adk_submission import validate_directory
from swegemma.config import (ALLOWED_SUBMISSION_EXTENSIONS, MAX_SUBMISSION_SIZE_BYTES,
                             build_submission_limits)

limits, gen_constraints = build_submission_limits()

# Symlink olmamalıdır
for p in AGENT_DIR.rglob('*'):
    assert not p.is_symlink(), f'Symlink: {p}'
validate_directory(AGENT_DIR, limits=limits)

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
print(f'\nHazırdır: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)')
'''))

# Local eval
cells.append(md("""
## 4. Local evaluation (our validation set)
Why: the public leaderboard is too noisy (the same zip scored anywhere from 4 to 13 of 58 tasks).
We measure on a **fixed** 20-task set (7 fastapi, 8 rich, 4 requests, 1 httpx), always the same ids,
and compare configs task by task.

`RUN_LOCAL_EVAL = False` → the notebook only writes `submission.zip` (fast, no GPU work).
The eval is skipped automatically during a competition rerun.
"""))
cells.append(code(
    "RUN_LOCAL_EVAL = " + str(not args.no_eval) + "\nVERSION_LABEL = " + repr(args.version_label) + "\nEVAL_TASK_IDS = " + json.dumps(EVAL_TASKS) + r'''
# Notebook sessiyasi 12 saatla mehduddur; yeni task bu vaxtdan sonra baslamir
EVAL_WALL_BUDGET_H = 9.5

IS_RERUN = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN'))
DO_EVAL = RUN_LOCAL_EVAL and not IS_RERUN
print('DO_EVAL =', DO_EVAL)
'''))
cells.append(code(r'''
# vLLM server (team comments saxlanilib, starter-in adapter yoxlamasi elave olunub)
if DO_EVAL:
    import torch, litellm
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
    from swegemma.models import load_tasks

    litellm.drop_params = True  # lazim olmayan parameterleri avtomatik at

    MODEL_PATH = Path(f'/kaggle/input/models/google/gemma-4/other/{MODEL_NAME}/2')
    assert MODEL_PATH.exists(), f'Model tapılmadı: {MODEL_PATH}'

    adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    adapter_map = getattr(adapters, 'adapters', None) or {}
    ranks = [r for a in adapter_map.values() if (r := getattr(a, 'rank', None))]
    extra = (('--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')
             if MODEL_NAME == 'gemma-4-12b-it-qat-w4a16-ct' else ())
    gpus = torch.cuda.device_count()
    tp = 4 if gpus >= 4 else (2 if gpus >= 2 else 1)

    server = VllmServer(VllmConfig(
        model=str(MODEL_PATH), port=8000, host='127.0.0.1',
        tool_call_parser='gemma4', reasoning_parser='gemma4',
        max_model_len=32768,            # scorer ile eyni
        dtype='bfloat16',
        gpu_memory_utilization=0.90,    # scorer ile eyni
        enable_auto_tool_choice=True,
        enable_lora=bool(adapter_map), max_loras=max(1, len(adapter_map)),
        max_lora_rank=max(ranks) if ranks else 128,
        scheduler_reserve_full_isl=False,
        tensor_parallel_size=tp,
        startup_timeout=1200,
        extra_args=extra,
    ), adapter_manifest=adapters)
    t = time.time()
    server.start()
    SERVER_STARTUP_MIN = (time.time() - t) / 60
    models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
    print(f'Server hazırdır: {server.base_url} (tp={tp}, gpus={gpus}, startup {SERVER_STARTUP_MIN:.1f} min)')
'''))
cells.append(code(r'''
if DO_EVAL:
    import asyncio, concurrent.futures, yaml
    import pandas as pd
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    def run_sync(fn_or_coro, *args, **kwargs):
        fn = (lambda: fn_or_coro(*args, **kwargs)) if callable(fn_or_coro) else (lambda: fn_or_coro)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and loop.is_running():
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(fn())).result()
        return asyncio.run(fn())

    TASKS_PATH = DATA_DIR / 'tasks.jsonl'
    all_tasks = {t.instance_id: t for t in load_tasks(TASKS_PATH)}
    eval_tasks = [all_tasks[i] for i in EVAL_TASK_IDS]

    ev = (yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text()) or {}).get('evaluation', {})
    eval_config = EvalConfig(
        tasks_path=TASKS_PATH,
        snapshots_dir=DATA_DIR / 'snapshots',
        results_dir=WORKING_DIR / 'results',
        submission_dir=AGENT_DIR,
        models=models,
        sandbox='subprocess',
        timeout_seconds=int(ev.get('timeout_seconds', 300)),
        verification_timeout_seconds=300,
        max_time_minutes=float(ev.get('max_time_minutes', 60.0)),
        max_tool_calls=int(ev.get('max_tool_calls', 100)),
        max_turns=int(ev['max_turns']) if ev.get('max_turns') is not None else None,
        limits=limits,
        generation_constraints=gen_constraints,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(DATA_DIR / 'graphs'),
        embeddings_dir=str(DATA_DIR / 'embeddings'),
        wheels_dir=DATA_DIR / 'wheels',
        verbose=False,
    )
    evaluator = Evaluator(eval_config)

    OUT = WORKING_DIR / 'local_eval'; OUT.mkdir(exist_ok=True)
    rows = []
    for idx, task in enumerate(eval_tasks, start=1):
        if (time.time() - NOTEBOOK_T0) / 3600 > EVAL_WALL_BUDGET_H:
            print('Wall budget reached; stopping before', task.instance_id)
            break
        t = time.time()
        try:
            r = run_sync(evaluator.evaluate_task, task=task, task_index=idx, total_tasks=len(eval_tasks))
            patch = (r.agent_patch or '').strip()
            row = dict(id=task.instance_id, repo=task.repo, resolved=bool(r.resolved),
                       exit_code=getattr(r, 'test_exit_code', None), patch_chars=len(patch),
                       tool_calls=getattr(r, 'tool_calls', None),
                       agent_s=round(float(getattr(r, 'duration_seconds', 0) or 0), 1),
                       wall_s=round(time.time() - t, 1), error=str(getattr(r, 'error', '') or '')[:300])
            (OUT / f'{task.instance_id}.patch').write_text(patch)
        except Exception as e:  # bir task-in xetasi butun eval-i dayandirmasin
            row = dict(id=task.instance_id, repo=task.repo, resolved=False, exit_code=None, patch_chars=0,
                       tool_calls=None, agent_s=None, wall_s=round(time.time() - t, 1),
                       error=f'{type(e).__name__}: {e}'[:300])
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / 'results.csv', index=False)  # her task-dan sonra saxla
        print(f"[{idx}/{len(eval_tasks)}] {row['id']}: resolved={row['resolved']} "
              f"calls={row['tool_calls']} agent={row['agent_s']}s wall={row['wall_s']}s {row['error'][:80]}")

    df = pd.DataFrame(rows)
    display(df)
    print(f"\nResolved {int(df.resolved.sum())}/{len(df)}  by repo:")
    print(df.groupby('repo').resolved.agg(['sum', 'count']))
'''))
cells.append(md("""
## 5. 12-hour time check
The scorer runs ~116 tasks one after another. Over 12 h → the **whole** submission fails (no partial score).
Rule: `mean wall time per task × 116 + startup` must stay under **~11 h**.
Our wall time includes sandbox setup + verification, so it is a conservative estimate.
"""))
cells.append(code(r'''
if DO_EVAL and len(df):
    N_SCORED_TASKS = 116
    mean_wall_min = df.wall_s.mean() / 60
    p90_wall_min = df.wall_s.quantile(0.9) / 60
    projected_h = (mean_wall_min * N_SCORED_TASKS + SERVER_STARTUP_MIN) / 60
    worst_h = (8 + 2) * N_SCORED_TASKS / 60  # 8 min cap + ~2 min setup/verify, every task
    print(f'mean wall/task {mean_wall_min:.1f} min, p90 {p90_wall_min:.1f} min')
    print(f'projected scorer run: {projected_h:.1f} h  (worst case if every task hits the cap: {worst_h:.1f} h)')
    print('OK (< 11 h)' if projected_h < 11 else 'RISK: over 11 h — tighten budgets before submitting')
    summary = dict(version=VERSION_LABEL, resolved=int(df.resolved.sum()), n=len(df),
                   mean_wall_min=round(mean_wall_min, 2), projected_h=round(projected_h, 2),
                   startup_min=round(SERVER_STARTUP_MIN, 1))
    (WORKING_DIR / 'local_eval' / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(summary)
'''))
cells.append(code(r'''
if DO_EVAL:
    server.stop()
print('submission.zip exists:', (WORKING_DIR / 'submission.zip').exists())
print(f'Notebook total: {(time.time() - NOTEBOOK_T0) / 3600:.2f} h')
'''))

cells.append(md("## 6. Results of the last local eval run (embedded)\n" + (
    f"From `{args.results}` (static copy, so you can read it without re-running).\n\n" + results_markdown(args.results)
    if args.results else "No finished run embedded yet. When this version's eval finishes, results appear in the "
    "output of section 4 and in `local_eval/results.csv` (Output tab).")))

for title, fname in [('Appendix A: progress tracker (PROGRESS.md)', 'PROGRESS.md'),
                     ('Appendix B: mentor report (REPORT.md)', 'REPORT.md')]:
    body = (ROOT / fname).read_text(encoding='utf-8')
    body = body.replace('\n# ', '\n### ').replace('\n## ', '\n#### ')  # nest headings under the appendix
    cells.append(md(f'---\n## {title}\n*Snapshot copied when this version was built.*\n\n' + body.lstrip('# ')))

nb = {'cells': cells, 'metadata': src.get('metadata', {}),
      'nbformat': src.get('nbformat', 4), 'nbformat_minor': src.get('nbformat_minor', 5)}

OUT_DIR.mkdir(exist_ok=True)
meta = json.loads((SRC_DIR / 'kernel-metadata.json').read_text())
# Pin the official starter's image: the wheelhouse is cp312, newer images ship Python 3.13 (v1 run failed on this).
starter_meta = json.loads((ROOT / 'ref' / 'starter' / 'kernel-metadata.json').read_text())
meta['docker_image'] = starter_meta['docker_image']
out_nb = OUT_DIR / meta['code_file']
out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(OUT_DIR / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
print(f'Wrote {out_nb} ({len(cells)} cells)')
