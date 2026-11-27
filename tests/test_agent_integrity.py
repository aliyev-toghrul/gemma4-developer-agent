"""Offline pre-push gate: agent folders, submission zip and generated Kaggle notebook.

    uv run --with pytest --with pyyaml pytest tests/ -q
"""
import ast
import difflib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_traces import counterfactual, mutates, projected_h, sign_p  # noqa: E402

ARMS = sorted(p.name for p in ROOT.glob('agent_v*') if p.is_dir())
# Scored baselines that predate a rule; they stay immutable, newer arms must comply.
NO_TIMEOUT_PREFIX_BASELINES = {'agent_v2'}
MODELS = {'gemma-4-31b-it-qat-w4a16-ct', 'gemma-4-12b-it-qat-w4a16-ct', 'gemma-4-E4B-it-qat-w4a16-ct'}
TOOLS = {'run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch',
         'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'}
ALLOWED_TOP = {'agent.yaml', 'prompts', 'configs', 'eval_config.yaml', 'skills', 'adapters'}
KEBAB = re.compile(r'^[a-z0-9]+(-[a-z0-9]+)*$')
DOCKER_PIN = ('gcr.io/kaggle-private-byod/python@sha256:'
              '37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461')
MAX_ZIP_BYTES = 100 * 1024 * 1024  # far under the 3 GiB limit


def load_yaml(path, seen=()):
    """YAML with `!include` resolved relative to the including file; missing targets raise."""
    path = path.resolve()
    assert path not in seen, f'include cycle at {path}'

    class Loader(yaml.SafeLoader):
        pass

    def include(loader, node):
        target = path.parent / loader.construct_scalar(node)
        assert target.is_file(), f'{path.name}: !include target missing: {target}'
        if target.suffix in ('.yaml', '.yml'):
            return load_yaml(target, (*seen, path))
        return target.read_text(encoding='utf-8')

    Loader.add_constructor('!include', include)
    return yaml.load(path.read_text(encoding='utf-8'), Loader=Loader)


def agent_configs(agent):
    """Every agent definition in the tree (root plus sub-agent yaml files)."""
    return [load_yaml(p) for p in [agent / 'agent.yaml', *sorted(agent.glob('configs/*agent*.yaml'))]]


def sentences(prompt):
    return [s for s in re.split(r'(?<=[.!?:])\s+|\n+', prompt) if s.strip()]


NEGATION = re.compile(r"\b(never|not|no|don't|do not|reject|cannot|only)\b", re.I)


def tmp_write_traps(prompt):
    return [s for s in sentences(prompt.replace('`', ''))
            if re.search(r'\b(write_file|edit_file)\b', s) and '/tmp' in s and not NEGATION.search(s)]


PREAMBLE = re.compile(
    r'\bpreamble\b'
    r'|\bCall\s+(?:N|\d+|<n>|\{n\})\s*:'
    r'|\b(?:before|with) (?:each|every) (?:tool )?call\b[^.\n]*\b(?:write|state|say|output|print|announce|explain|describe)\b'
    r'|\b(?:write|state|say|output|print|announce|explain|describe)\b[^.\n]*\bbefore (?:each|every) (?:tool )?call\b'
    r'|\b(?:state|write|output|share|present|outline) (?:your|a|the) plan\b'
    r'|\b(?:count|number) (?:your|each|every) (?:tool )?calls?\b'
    r'|\bcall counter\b', re.I)


def preamble_traps(prompt):
    return [m.group(0) for s in sentences(prompt) if not NEGATION.search(s) for m in [PREAMBLE.search(s)] if m]


def protected_file_traps(prompt):
    verb = r'\b(modify|edit|create|update|change|fix|repair|delete)\b[^.\n]*(\btests/|\bconftest\.py\b|\btest files?\b)'
    return [s for s in sentences(prompt.replace('`', '')) if re.search(verb, s, re.I) and not NEGATION.search(s)]


def bare_python_commands(prompt):
    """Inline example commands that run pytest/python without a timeout (negated lines excluded)."""
    bad = []
    for line in prompt.splitlines():
        if re.search(r'\bNEVER\b', line):
            continue
        for cmd in re.findall(r'`([^`]+)`', line):
            # a bare mention such as `python3 -c` (no payload) or a heredoc edit script is not an example run
            if re.match(r'(pytest|python3?)\s', cmd) and not re.match(r'python3? (-c$|- <<)', cmd):
                bad.append(cmd)
    return bad


def stated_budgets(prompt):
    num = r'(\d+(?:\.\d+)?)'
    pairs = re.findall(r'(?:Budget:|at most)\s*(\d+) tool calls(?:,| and)\s*' + num + ' minutes', prompt)
    calls = [int(a) for a, _ in pairs]
    minutes = [float(b) for _, b in pairs] + [float(m) for m in re.findall(r'\bthe ' + num + r' minutes\b', prompt)]
    return calls, minutes


# ---------------------------------------------------------------- agent folders

def test_baselines_present():
    assert {'agent_v2', 'agent_v3'} <= set(ARMS)


@pytest.fixture(params=ARMS)
def agent(request):
    return ROOT / request.param


def test_agent_yaml_includes_and_model(agent):
    for cfg in agent_configs(agent):
        if 'model' in cfg:
            assert cfg['model'] in MODELS
    root = load_yaml(agent / 'agent.yaml')
    assert root['model'] in MODELS
    assert isinstance(root['instruction'], str) and root['instruction'].strip()
    models = {c['model'] for c in agent_configs(agent) if 'model' in c}
    assert len(models) == 1, f'one base model per submission, found {models}'


def test_declarative_only(agent):
    top = {p.name for p in agent.iterdir()}
    assert top <= ALLOWED_TOP, f'unexpected entries: {sorted(top - ALLOWED_TOP)}'
    assert not list(agent.glob('*.py'))
    assert not [p for p in agent.rglob('*') if p.is_symlink()]


def test_sampling_limits(agent):
    cfg = load_yaml(agent / 'agent.yaml')['generate_content_config']
    assert 0 < cfg['max_output_tokens'] <= 8192
    assert cfg['thinking_config']['thinking_budget'] < cfg['max_output_tokens']


def test_eval_config(agent):
    ev = load_yaml(agent / 'eval_config.yaml')['evaluation']
    for key in ('timeout_seconds', 'max_tool_calls', 'max_turns'):
        assert type(ev[key]) is int and ev[key] > 0, key
    # the harness reads this one with float()
    assert type(ev['max_time_minutes']) in (int, float) and ev['max_time_minutes'] > 0


def test_skill_names(agent):
    skills = agent / 'skills'
    if skills.exists():
        for p in skills.iterdir():
            assert p.is_dir() and KEBAB.match(p.name), f'bad skill entry: {p.name}'


def test_tool_list(agent):
    tools = load_yaml(agent / 'agent.yaml')['tools']
    assert set(tools) <= TOOLS, set(tools) - TOOLS
    assert len(tools) == len(set(tools))
    assert {'submit_patch', 'edit_file'} <= set(tools)


def test_prompt_traps(agent):
    prompt = load_yaml(agent / 'agent.yaml')['instruction']
    assert not tmp_write_traps(prompt)
    assert not preamble_traps(prompt)
    assert not protected_file_traps(prompt)


def test_prompt_budget_matches_eval_config(agent):
    prompt = load_yaml(agent / 'agent.yaml')['instruction']
    ev = load_yaml(agent / 'eval_config.yaml')['evaluation']
    calls, minutes = stated_budgets(prompt)
    assert calls and minutes, 'prompt states no budget'
    assert set(calls) == {ev['max_tool_calls']}
    assert set(minutes) == {ev['max_time_minutes']}


def test_prompt_timeout_prefix(agent):
    if agent.name in NO_TIMEOUT_PREFIX_BASELINES:
        pytest.skip('agent_v2 predates the timeout-prefix rule (known latent issue, baseline is immutable)')
    prompt = load_yaml(agent / 'agent.yaml')['instruction']
    assert not bare_python_commands(prompt)
    assert re.search(r'\btimeout \d+ (pytest|python3)', prompt)


@pytest.mark.parametrize('check,bad,good', [
    (tmp_write_traps, 'Use write_file to create `/tmp/repro.py`.',
     'Never use `write_file` for `/tmp` scripts.'),
    (preamble_traps, 'Start each message with "Call 7:" and a short note.',
     'Keep your thinking short before each tool call.'),
    (preamble_traps, 'Before every tool call, write one sentence about it.', 'Do not state your plan.'),
    (preamble_traps, 'First, state your plan.', 'By your 12th tool call you must have edited a file.'),
    (protected_file_traps, 'Update the test files under tests/ if they fail.',
     'NEVER modify test files under `tests/`.'),
    (bare_python_commands, 'Run `pytest tests/x.py -q`.', 'Run `timeout 60 pytest tests/x.py -q`.'),
])
def test_prompt_checkers_catch_traps(check, bad, good):
    assert check(bad)
    assert not check(good)


@pytest.mark.parametrize('name,ok', [('code-search', True), ('a1', True), ('Code', False), ('a_b', False),
                                     ('a--b', False), ('-a', False)])
def test_kebab_pattern(name, ok):
    assert bool(KEBAB.match(name)) is ok


def test_include_loader_rejects_missing_target(tmp_path):
    (tmp_path / 'agent.yaml').write_text('instruction: !include nope.md\n')
    with pytest.raises(AssertionError, match='missing'):
        load_yaml(tmp_path / 'agent.yaml')


# ---------------------------------------------------------------- time gate

def test_time_gate():
    assert projected_h(5.66) == pytest.approx(11.19, abs=0.005)
    # finalize.py formula on the rounded mean; summary.json's 11.05 comes from the unrounded mean
    assert projected_h(5.66, startup_min=6) == pytest.approx(11.04, abs=0.005)


def test_sign_test():
    assert sign_p(3, 3) == 1.0
    assert sign_p(0, 0) == 1.0
    assert sign_p(6, 0) == pytest.approx(0.03125)


# ---------------------------------------------------------------- notebook and submission.zip

def build(tmp, arm, *extra):
    subprocess.run([sys.executable, str(ROOT / 'build_notebook.py'), '--arms', arm, '--default', arm,
                    '--label', 'ci', '--out-dir', str(tmp), *extra], cwd=ROOT, check=True, capture_output=True)
    meta = json.loads((tmp / 'kernel-metadata.json').read_text())
    return json.loads((tmp / meta['code_file']).read_text()), meta


def source(cell):
    s = cell['source']
    return s if isinstance(s, str) else ''.join(s)


def parse_cell(cell):
    """AST of a code cell; IPython magic / shell lines are replaced by `pass`."""
    lines = [re.sub(r'^(\s*)[!%].*$', r'\1pass', ln) for ln in source(cell).splitlines()]
    return ast.parse('\n'.join(lines))


@pytest.fixture(scope='module', params=ARMS)
def built(request, tmp_path_factory):
    if not list((ROOT / 'ref' / 'ours').glob('*.ipynb')):
        pytest.fail('ref/ours notebook missing: the notebook gate cannot run')
    kernel = ROOT / 'kernel'
    before = {p: p.read_bytes() for p in kernel.glob('*')}
    tmp = tmp_path_factory.mktemp(request.param)
    nb, meta = build(tmp, request.param, '--no-eval')
    assert {p: p.read_bytes() for p in kernel.glob('*')} == before, 'test build touched kernel/'
    return request.param, nb, meta


def test_notebook_structure_and_compiles(built):
    _, nb, _ = built
    assert nb['nbformat'] == 4 and isinstance(nb['nbformat_minor'], int)
    for cell in nb['cells']:
        assert cell['cell_type'] in ('code', 'markdown', 'raw')
        assert 'metadata' in cell and 'source' in cell
        if cell['cell_type'] == 'code':
            assert 'outputs' in cell and 'execution_count' in cell
            parse_cell(cell)


def test_notebook_gates(built):
    _, nb, meta = built
    code = [parse_cell(c) for c in nb['cells'] if c['cell_type'] == 'code']
    nodes = [n for tree in code for n in ast.walk(tree)]
    zips = [n for n in nodes if isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'make_archive']
    assert len(zips) == 1, 'zip cell must be executable code'
    asserts = [ast.unparse(n.test) for n in nodes if isinstance(n, ast.Assert)]
    assert any('sys.version_info[:2] == (3, 12)' in a for a in asserts)
    flags = [n.value.value for n in nodes if isinstance(n, ast.Assign)
             and any(getattr(t, 'id', '') == 'RUN_LOCAL_EVAL' for t in n.targets)]
    assert flags == [False]
    assert meta['docker_image'] == DOCKER_PIN
    assert json.loads((ROOT / 'kernel' / 'kernel-metadata.json').read_text())['docker_image'] == DOCKER_PIN


def test_eval_flag_on_without_no_eval(tmp_path):
    nb, _ = build(tmp_path, ARMS[-1])
    assert any('RUN_LOCAL_EVAL = True' in source(c) for c in nb['cells'] if c['cell_type'] == 'code')


def test_agent_v4_is_a_single_change_from_v3():
    """Guard against a confounded bundle in the H1 experiment."""
    def tree(arm):
        base = ROOT / arm
        return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob('*') if p.is_file()}
    a, b = tree('agent_v3'), tree('agent_v4')
    assert a.keys() == b.keys()
    assert [k for k in a if a[k] != b[k]] == ['configs/sampling.yaml']
    old, new = (t['configs/sampling.yaml'].decode().splitlines(keepends=True) for t in (a, b))
    assert len(old) == len(new)
    assert [(x.strip(), y.strip()) for x, y in zip(old, new) if x != y] == [
        ('thinking_budget: 4096', 'thinking_budget: 1024')]


def file_tree(arm):
    base = ROOT / arm
    return {str(p.relative_to(base)): p.read_bytes() for p in base.rglob('*') if p.is_file()}


# exact whitelist: (removed v3 lines, added v5 lines) per changed file
V3_TO_V5 = {
    'agent.yaml': (['  - get_code_neighbors', '  - search_similar_code', '  - get_code_subgraph'], []),
    'eval_config.yaml': (['  max_time_minutes: 8'], ['  max_time_minutes: 6.5']),
    'prompts/system.md': (
        ['- Do not use `search_similar_code`, `get_code_neighbors` or `get_code_subgraph`: they only accept exact '
         'fully-qualified ids, usually return nothing, and never contain `async def` functions.',
         "- If an `edit_file` call fails twice on the same change (quoting/matching problems), make the change with "
         "a short `python3 - <<'EOF'` script via `run_command` that reads the file, replaces the exact text and "
         "writes it back.",
         '## Budget: 28 tool calls, 8 minutes',
         '- You have at most 28 tool calls and 8 minutes. When either runs out, the working tree is graded as it '
         'is, so an edit made in time counts even if you never reach `submit_patch`.',
         '- Keep your thinking short before each tool call. Long reasoning wastes the 8 minutes.'],
        ["- If `edit_file` reports that `old_string` is missing, your quoting broke the call: never resend it. Make "
         "that change at once (also when `edit_file` fails twice for any other reason) with a short "
         "`python3 - <<'EOF'` script via `run_command` that reads the file, replaces the exact text and writes it "
         "back.",
         '## Budget: 28 tool calls, 6.5 minutes',
         '- You have at most 28 tool calls and 6.5 minutes. When either runs out, the working tree is graded as it '
         'is, so an edit made in time counts even if you never reach `submit_patch`.',
         '- Keep your thinking short before each tool call. Long reasoning wastes the 6.5 minutes.']),
}


def test_agent_v5_diff_is_exactly_the_whitelist():
    a, b = file_tree('agent_v3'), file_tree('agent_v5')
    assert a.keys() == b.keys()
    assert {k for k in a if a[k] != b[k]} == set(V3_TO_V5)
    for name, (removed, added) in V3_TO_V5.items():
        delta = list(difflib.ndiff(a[name].decode().splitlines(), b[name].decode().splitlines()))
        assert [x[2:] for x in delta if x.startswith('- ')] == removed, name
        assert [x[2:] for x in delta if x.startswith('+ ')] == added, name
        assert a[name].endswith(b'\n') == b[name].endswith(b'\n')


def test_agent_v5_has_no_code_graph_tools():
    cfg = load_yaml(ROOT / 'agent_v5' / 'agent.yaml')
    graph = {'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'}
    assert set(cfg['tools']) == TOOLS - graph
    assert not [g for g in graph if g in cfg['instruction']]


def test_counterfactual_and_edit_detection():
    tasks = [{'id': i, 'resolved': r, 'agent_s': s, 'timeout': t, 'patch_chars': p, 'last_edit_s': e}
             for i, r, s, t, p, e in (('early', True, 450.0, False, 9, 100.0), ('late', True, 450.0, False, 9, 440.0),
                                      ('stuck', False, 485.0, True, 0, None))]
    assert counterfactual(tasks, 8.0, 5)['expected_solved'] == [2, 2]
    cut = counterfactual(tasks, 7.0, 5)
    assert cut['expected_solved'] == [0, 1] and cut['full_cap'] == 3
    assert cut['mean_min'] == pytest.approx(425 / 60, abs=.001)
    ok, files = {'status': 'ok'}, ['pkg/a.py']
    assert mutates({'tool': 'edit_file', 'args': {'filepath': '/workspace/pkg/a.py'}, 'out': ok}, files)
    assert mutates({'tool': 'run_command', 'args': {'command': "open('pkg/a.py','w').write(s)"}, 'out': ok}, files)
    assert not mutates({'tool': 'run_command', 'args': {'command': 'cat pkg/a.py'}, 'out': ok}, files)


@pytest.fixture(scope='module')
def eval_notebook(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('eval')
    subprocess.run([sys.executable, str(ROOT / 'build_notebook.py'), '--arms', 'agent_v3', 'agent_v4',
                    '--default', 'agent_v3', '--tasks', 'eval_tasks_v2.json', '--concurrency', '4',
                    '--label', 'task002', '--out-dir', str(tmp)], cwd=ROOT, check=True, capture_output=True)
    meta = json.loads((tmp / 'kernel-metadata.json').read_text())
    nb = json.loads((tmp / meta['code_file']).read_text())
    return [parse_cell(c) for c in nb['cells'] if c['cell_type'] == 'code'], meta


def assigned(trees, name):
    values = [n.value for t in trees for n in ast.walk(t) if isinstance(n, ast.Assign)
              and any(getattr(x, 'id', '') == name for x in n.targets)]
    return ast.literal_eval(values[0])


def test_eval_notebook_audit(eval_notebook):
    trees, meta = eval_notebook
    assert assigned(trees, 'RUN_LOCAL_EVAL') is True
    assert list(assigned(trees, 'ARMS')) == ['agent_v3', 'agent_v4']
    assert assigned(trees, 'ARMS_TO_EVAL') == ['agent_v3', 'agent_v4']
    assert assigned(trees, 'DEFAULT_ARM') == 'agent_v3'
    ids = assigned(trees, 'EVAL_TASK_IDS')
    assert len(ids) == len(set(ids)) == 72
    assert meta['docker_image'] == DOCKER_PIN
    nodes = [n for t in trees for n in ast.walk(t)]
    assert sum(isinstance(n, ast.Call) and getattr(n.func, 'attr', '') == 'make_archive' for n in nodes) == 1
    assert any(isinstance(n, ast.Assert) and 'sys.version_info[:2] == (3, 12)' in ast.unparse(n.test) for n in nodes)
    # every arm is packed even if its run raises
    packed = [n for n in nodes if isinstance(n, ast.Try)
              and 'pack_arm(arm)' in [ast.unparse(s) for s in n.finalbody]]
    assert len(packed) == 1


def test_pack_arm_keeps_traces_logs_and_patches(eval_notebook, tmp_path):
    """Run the notebook's own pack function on a fake working dir, then unpack as the analysis will."""
    trees, _ = eval_notebook
    func = next(n for t in trees for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == 'pack_arm')
    work = tmp_path / 'working'
    out = work / 'local_eval'
    for arm in ('agent_v3', 'agent_v4'):
        files = [work / f'results_{arm}' / 'traces' / 'trace_x.json', work / f'results_{arm}' / 'logs' / 'x.log',
                 out / arm / 'x.patch', out / f'results_{arm}.csv']
        for f in files:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(arm)
    env = {'WORKING_DIR': work, 'OUT': out, 'tarfile': tarfile, 'shutil': shutil}
    exec(compile(ast.Module(body=[func], type_ignores=[]), 'pack_arm', 'exec'), env)
    for arm in ('agent_v3', 'agent_v4'):
        env['pack_arm'](arm)
    left = sorted(str(p.relative_to(work)) for p in work.rglob('*') if p.is_file())
    assert left == ['local_eval/results_agent_v3.csv', 'local_eval/results_agent_v4.csv',
                    'run_agent_v3.tar.gz', 'run_agent_v4.tar.gz']
    run = tmp_path / 'run'
    for archive in work.glob('run_*.tar.gz'):
        with tarfile.open(archive) as tf:
            tf.extractall(run, filter='data')
    for arm in ('agent_v3', 'agent_v4'):
        assert (run / f'results_{arm}' / 'traces' / 'trace_x.json').read_text() == arm
        assert (run / f'results_{arm}' / 'logs' / 'x.log').is_file()
        assert (run / 'local_eval' / arm / 'x.patch').is_file()


def test_submission_zip_dry_build(built, tmp_path):
    """Rebuild the zip from the files embedded in the generated notebook, as the zip cell does."""
    arm, nb, _ = built
    assigns = [n for c in nb['cells'] if c['cell_type'] == 'code' for n in parse_cell(c).body
               if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'ARMS']
    files = ast.literal_eval(assigns[0].value)[arm]
    work = tmp_path / 'agent'
    for rel, text in files.items():
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')
    zip_path = Path(shutil.make_archive(str(tmp_path / 'submission'), 'zip', root_dir=work))
    expected = {str(p.relative_to(ROOT / arm)): p.read_bytes() for p in (ROOT / arm).rglob('*') if p.is_file()}
    with zipfile.ZipFile(zip_path) as zf:
        got = {i.filename: zf.read(i) for i in zf.infolist() if not i.is_dir()}
    assert 'agent.yaml' in got
    assert got == expected
    junk = [n for n in got if '__pycache__' in n or re.search(r'\.(pyc|log|patch|bak|swp|orig)$|~$|(^|/)\.', n)]
    assert not junk, junk
    assert zip_path.stat().st_size < MAX_ZIP_BYTES
