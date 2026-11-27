#!/usr/bin/env python3
"""Trace and patch forensics for local eval runs (stdlib only, one trace in memory at a time).

    python3 scripts/analyze_traces.py --run runs/v3 --arms agent_v2 agent_v3 \
        --tasks eval_tasks_v2.json --out runs/v3/forensics
    python3 scripts/analyze_traces.py --deep --run runs/task002 --arms agent_v3 agent_v4 \
        --tasks eval_tasks_v2.json --out runs/task003/forensics

Data limits (never guessed around; a field that cannot be derived is left empty):
  * ATIF traces record `completion_tokens` per step but no separate thinking-token count.
    The `*_thinking_*` columns therefore stay empty and `*_completion_*` columns
    (thinking + visible text + tool-call arguments) are reported as the upper-bound proxy.
  * `tool_calls` is the harness count from the CSV. Trace-derived call indices also include
    malformed calls the harness rejected, so they can exceed it.
"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

CALL_CAP = 28
SPIKE_TOKENS = 3000
STARTUP_MIN_CDO = 15.0      # gate formula (stricter)
STARTUP_MIN_FINALIZE = 6.0  # finalize.py; the notebook used its measured SERVER_STARTUP_MIN
LABELS = ['f_stripped_patch', 'a_never_edited', 'd_malformed_edit', 'b_timeout', 'c_call_cap',
          'e_wrong_or_partial_file', 'g_wrong_logic']
STRIPPED_NAMES = {'conftest.py', 'pyproject.toml', 'pytest.ini', 'setup.cfg', 'tox.ini'}
EDIT_TOOLS = ('edit_file', 'write_file')
FIELDS = [
    'arm', 'id', 'repo', 'resolved', 'agent_s', 'tool_calls', 'patch_chars', 'files_in_patch',
    'touches_only_tests_or_config', 'call_of_first_edit', 'n_edit_file_calls', 'n_edit_file_errors',
    'n_run_command', 'n_reads', 'max_step_thinking_tokens', 'n_steps_thinking_ge_3000',
    'sum_thinking_tokens', 'slowest_step_s', 'ended_by',
    # additions
    'trace_status', 'n_trace_calls', 'n_malformed_calls', 'n_write_tmp_rejected', 'max_step_completion_tokens',
    'n_steps_completion_ge_3000', 'sum_completion_tokens', 'sum_llm_s', 'ref_files_missed',
    'primary_label', 'flags', 'thinking_spike',
]


def projected_h(mean_agent_min, n_tasks=116, startup_min=STARTUP_MIN_CDO):
    """Projected scorer hours for the hidden task set (gate formula: (m*116+15)/60)."""
    return (mean_agent_min * n_tasks + startup_min) / 60


def sign_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def quantile(values, q):
    """Linear-interpolation quantile (numpy default)."""
    v = sorted(values)
    if not v:
        return None
    pos = (len(v) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def is_test_or_config(path):
    parts = Path(path).parts
    name = parts[-1]
    return 'tests' in parts[:-1] or name in STRIPPED_NAMES


def patch_files(text):
    return list(dict.fromkeys(re.findall(r'^diff --git a/.+? b/(.+)$', text, re.M)
                              or re.findall(r'^\+\+\+ b/(.+)$', text, re.M)))


def reference_source_files(patch):
    return [f for f in patch_files(patch) if not is_test_or_config(f) and not f.endswith('.md')]


def _is_source_path(path):
    if not path:
        return False
    if path.startswith('/') and not path.startswith('/workspace/'):
        return False
    name = Path(path).name
    return not (is_test_or_config(path) or re.match(r'(repro|reproduce|scratch|debug|test_|tmp)', name))


def _response(step):
    content = (step.get('observation') or {}).get('content', '')
    try:
        out = json.loads(content)
        return out if isinstance(out, dict) else {}
    except (ValueError, TypeError):
        return {}


def trace_features(path):
    """Return a dict of per-task features from one ATIF trace."""
    steps = json.loads(path.read_text())['steps']
    n = edits = edit_err = runs = reads = malformed = tmp_rej = 0
    first_edit = None
    tokens, latencies, step_pairs = [], [], []
    submitted = budget_hit = False
    prev_end = None
    last_agent_had_call = None
    for s in steps:
        extra = s.get('extra') or {}
        if s.get('source') != 'agent':
            prev_end = extra.get('elapsed_s', prev_end)
            continue
        if extra.get('event_type') == 'final':
            continue
        calls = s.get('tool_calls') or []
        last_agent_had_call = bool(calls)
        start, now = prev_end, extra.get('elapsed_s')
        comp = (s.get('metrics') or {}).get('completion_tokens')
        latency = now - start if start is not None and now is not None else None
        if comp is not None:
            tokens.append(comp)
        if latency is not None:
            latencies.append(latency)
            if comp is not None:
                step_pairs.append((comp, latency))
        obs_extra = (s.get('observation') or {}).get('extra') or {}
        prev_end = obs_extra.get('elapsed_s', now)
        for call in calls:
            n += 1
            tool = call.get('function_name')
            args = call.get('arguments') or {}
            out = _response(s)
            ok = out.get('status') == 'ok'
            missing = 'mandatory input parameters' in str(out.get('error', ''))
            malformed += missing
            if out.get('error_type') == 'BudgetExceeded' and 'Tool call' in str(out.get('error_message', '')):
                budget_hit = True
            target = str(args.get('filepath') or '')
            if tool == 'edit_file':
                edits += 1
                if not ok and out.get('error_type') != 'BudgetExceeded':
                    edit_err += 1
            elif tool == 'run_command':
                runs += 1
            elif tool == 'read_file':
                reads += 1
            elif tool == 'submit_patch' and ok:
                submitted = True
            if tool in EDIT_TOOLS:
                if ok and first_edit is None and _is_source_path(target):
                    first_edit = n
                if not ok and 'escapes workspace' in str(out.get('error_message', '')):
                    tmp_rej += 1
    return {
        'n_trace_calls': n, 'call_of_first_edit': first_edit, 'n_edit_file_calls': edits,
        'n_edit_file_errors': edit_err, 'n_run_command': runs, 'n_reads': reads,
        'n_malformed_calls': malformed, 'n_write_tmp_rejected': tmp_rej,
        'max_step_completion_tokens': max(tokens, default=None),
        'n_steps_completion_ge_3000': sum(t >= SPIKE_TOKENS for t in tokens),
        'sum_completion_tokens': sum(tokens) if tokens else None,
        'sum_llm_s': round(sum(latencies), 1) if latencies else None,
        'slowest_step_s': round(max(latencies), 1) if latencies else None,
        '_submitted': submitted, '_budget_hit': budget_hit,
        '_text_turn': last_agent_had_call is False, '_tokens': tokens, '_step_pairs': step_pairs,
    }


def classify(row, timeout, ref_missed, raw_files):
    """All matching taxonomy flags in priority order; the first one is the primary label."""
    chars = int(row['patch_chars'] or 0)
    calls = int(row['tool_calls'] or 0)
    errors = row.get('n_edit_file_errors')
    hit = {
        'f_stripped_patch': bool(raw_files) and all(is_test_or_config(f) for f in raw_files),
        'a_never_edited': chars == 0,
        'd_malformed_edit': errors not in (None, '') and int(errors) >= 2 and bool(ref_missed),
        'b_timeout': timeout,
        'c_call_cap': calls >= CALL_CAP,
        'e_wrong_or_partial_file': chars > 0 and bool(ref_missed),
    }
    flags = [k for k in LABELS if hit.get(k)]
    # g = edited the right file(s) and still failed
    if chars > 0 and ref_missed is not None and not ref_missed:
        flags.append('g_wrong_logic')
    return flags or ['g_wrong_logic']


def load_references(path, ids):
    refs = {}
    if path.exists():
        with path.open() as fh:
            for line in fh:
                t = json.loads(line)
                if t['instance_id'] in ids:
                    refs[t['instance_id']] = reference_source_files(t['patch'])
    return refs


def analyse_arm(run, arm, ids, refs):
    results = {r['id']: r for r in csv.DictReader((run / 'local_eval' / f'results_{arm}.csv').open())}
    rows, step_data = [], {}
    for task_id in ids:
        if task_id not in results:
            continue
        r = results[task_id]
        row = {k: '' for k in FIELDS}
        for k in ('id', 'repo', 'resolved', 'agent_s', 'tool_calls', 'patch_chars'):
            row[k] = r[k]
        row['arm'] = arm
        patch_path = run / 'local_eval' / arm / f'{task_id}.patch'
        raw_files = None
        if patch_path.exists():
            raw_files = patch_files(patch_path.read_text(errors='replace'))
            row['files_in_patch'] = ';'.join(raw_files)
            row['touches_only_tests_or_config'] = bool(raw_files) and all(map(is_test_or_config, raw_files))
        ref_missed = None
        if task_id in refs and raw_files is not None:
            ref_missed = sorted(set(refs[task_id]) - set(raw_files))
            row['ref_files_missed'] = ';'.join(ref_missed)

        error = r.get('error') or ''
        timeout = 'timeout' in error.lower()
        trace = run / f'results_{arm}' / 'traces' / f'trace_{task_id}.json'
        feats = None
        if not trace.exists():
            row['trace_status'] = 'missing'
        else:
            try:
                feats = trace_features(trace)
                row['trace_status'] = 'ok'
            except (ValueError, KeyError):
                row['trace_status'] = 'corrupt'
        if feats:
            step_data[task_id] = (feats.pop('_tokens'), feats.pop('_step_pairs'))
            submitted, budget_hit, text_turn = (feats.pop(k) for k in ('_submitted', '_budget_hit', '_text_turn'))
            row.update({k: '' if v is None else v for k, v in feats.items()})
        if timeout:
            row['ended_by'] = 'timeout'
        elif error:
            row['ended_by'] = 'error'
        elif feats:
            row['ended_by'] = ('submit' if submitted else
                               'call_cap' if budget_hit or int(r['tool_calls'] or 0) >= CALL_CAP else
                               'text_turn' if text_turn else '')
        if r['resolved'] != 'True':
            flags = classify(row, timeout, ref_missed, raw_files)
            row['primary_label'], row['flags'] = flags[0], ';'.join(flags)
            if timeout and feats:
                row['thinking_spike'] = row['n_steps_completion_ge_3000'] > 0
        rows.append(row)
    return rows, step_data


def table(header, body):
    out = ['| ' + ' | '.join(map(str, header)) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(map(str, line)) + ' |' for line in body]
    return '\n'.join(out)


def fmt(v, digits=0):
    return '' if v is None else f'{v:.{digits}f}'


def qrow(name, values, digits=0):
    return [name, len(values)] + [fmt(quantile(values, q), digits) for q in (.25, .5, .75, .9)] + \
        [fmt(max(values, default=None), digits)]


def outcome_groups(rows):
    return {
        'solved': [r for r in rows if r['resolved'] == 'True'],
        'failed': [r for r in rows if r['resolved'] != 'True'],
        'timed out (any outcome)': [r for r in rows if r['ended_by'] == 'timeout'],
        'timed out + failed': [r for r in rows if r['ended_by'] == 'timeout' and r['resolved'] != 'True'],
    }


def token_tables(arm, rows, step_data):
    traced = [r for r in rows if r['trace_status'] == 'ok']
    qh = ['group', 'n', 'p25', 'p50', 'p75', 'p90', 'max']
    groups = outcome_groups(traced)
    per_step = [qrow(g, [t for r in rs for t in step_data[r['id']][0]]) for g, rs in groups.items()]
    task_max = [qrow(g, [r['max_step_completion_tokens'] for r in rs]) for g, rs in groups.items()]
    task_sum = [qrow(g, [r['sum_completion_tokens'] for r in rs]) for g, rs in groups.items()]

    pairs = [p for _, ps in step_data.values() for p in ps]
    mx, my = (sum(c) / len(pairs) for c in zip(*pairs))
    slope = sum((x - mx) * (y - my) for x, y in pairs) / sum((x - mx) ** 2 for x, _ in pairs)
    intercept = my - slope * mx
    sims = []
    for cap in (1024, 2048, 3072, 4096):
        line = [cap]
        for rs in (groups['solved'], groups['timed out (any outcome)']):
            over = [sum(max(0, t - cap) for t in step_data[r['id']][0]) for r in rs]
            line += [f'{sum(o > 0 for o in over)}/{len(rs)}',
                     sum(t > cap for r in rs for t in step_data[r['id']][0]),
                     fmt(slope * sum(over) / max(1, len(rs)), 1)]
        total = sum(max(0, t - cap) for r in traced for t in step_data[r['id']][0])
        line.append(fmt(slope * total / len(traced), 1))
        sims.append(line)
    md = [f'## T5. Completion-token quantiles ({arm}, from traces; proxy for thinking tokens)',
          f'{len(traced)} traced tasks. completion_tokens = thinking + visible text + tool arguments.',
          '### per step', table(qh, per_step), '### per task: largest step', table(qh, task_max),
          '### per task: sum', table(qh, task_sum),
          '### mechanical cap simulation (upper bound; ignores behaviour change)',
          f'Least-squares step latency = {intercept:.2f} s + {slope * 1000:.1f} s per 1k completion tokens '
          f'({len(pairs)} steps, concurrency 4).',
          table(['cap', 'solved tasks with a step > cap', 'such steps', 'mean s saved/solved task',
                 'timed-out tasks with a step > cap', 'such steps ', 'mean s saved/timed-out task',
                 'mean s saved/all traced'], sims)]
    return '\n\n'.join(md), {'latency_intercept_s': intercept, 'latency_s_per_1k_tokens': slope * 1000}


def build_report(all_rows, steps, arms):
    md, summary = ['# Forensics taxonomy', ''], {'arms': {}}
    for arm in arms:
        rows = all_rows[arm]
        failed = [r for r in rows if r['resolved'] != 'True']
        mins = [float(r['agent_s']) / 60 for r in rows if r['agent_s'] not in ('', 'None')]
        mean = sum(mins) / max(1, len(mins))
        status = Counter(r['trace_status'] for r in rows)
        summary['arms'][arm] = {
            'n': len(rows), 'solved': len(rows) - len(failed),
            'timeouts': sum(r['ended_by'] == 'timeout' for r in rows),
            'failed': len(failed),
            'failed_empty_patch': sum(int(r['patch_chars'] or 0) == 0 for r in failed),
            'failed_calls_ge_28': sum(int(r['tool_calls'] or 0) >= CALL_CAP for r in failed),
            'mean_agent_min': round(mean, 3),
            'projected_h_gate': round(projected_h(mean), 2),
            'projected_h_startup6': round(projected_h(mean, startup_min=STARTUP_MIN_FINALIZE), 2),
            'trace_status': dict(status),
            'primary_labels': dict(Counter(r['primary_label'] for r in failed)),
            'flags': dict(Counter(f for r in failed for f in r['flags'].split(';'))),
        }
    md.append(table(['arm', 'n', 'solved', 'timeouts', 'failed empty', 'failed calls≥28', 'mean min',
                     'gate h (startup 15)', 'h (startup 6)', 'traces'],
                    [[a, s['n'], s['solved'], s['timeouts'], s['failed_empty_patch'], s['failed_calls_ge_28'],
                      s['mean_agent_min'], s['projected_h_gate'], s['projected_h_startup6'],
                      ', '.join(f'{k} {v}' for k, v in s['trace_status'].items())]
                     for a, s in summary['arms'].items()]))
    md += ['', 'Label `d_malformed_edit` needs a trace: it is undetectable for arms/tasks without one.', '',
           '## T1. Primary label x arm (failed tasks)', '']
    body = [[lab] + [summary['arms'][a]['primary_labels'].get(lab, 0) for a in arms] for lab in LABELS]
    body.append(['total'] + [summary['arms'][a]['failed'] for a in arms])
    md += [table(['primary'] + arms, body), '', 'Secondary flags (multi-label, failed tasks):', '',
           table(['flag'] + arms, [[lab] + [summary['arms'][a]['flags'].get(lab, 0) for a in arms] for lab in LABELS])]

    last = arms[-1]
    repos = sorted({r['repo'] for r in all_rows[last]})
    md += ['', f'## T2. Primary label x repo ({last})', '',
           table(['primary'] + repos,
                 [[lab] + [sum(r['primary_label'] == lab and r['repo'] == p for r in all_rows[last]) for p in repos]
                  for lab in LABELS])]

    md += ['', '## T3. Call of first successful source edit (traces only; resolved / failed)', '']
    buckets = ['<=6', '7-12', '13-20', '21-28', '>28', 'never', 'edited outside edit tools', 'no trace']

    def bucket(r):
        if r['trace_status'] != 'ok':
            return 'no trace'
        v = r['call_of_first_edit']
        if v == '':
            return 'never' if int(r['patch_chars'] or 0) == 0 else 'edited outside edit tools'
        return '<=6' if v <= 6 else '7-12' if v <= 12 else '13-20' if v <= 20 else '21-28' if v <= 28 else '>28'

    body = []
    for b in buckets:
        line = [b]
        for a in arms:
            hits = [r for r in all_rows[a] if bucket(r) == b]
            ok = sum(r['resolved'] == 'True' for r in hits)
            line.append(f'{ok} / {len(hits) - ok}')
        body.append(line)
    md.append(table(['first edit at call'] + arms, body))

    md += ['', '## T4. Agent wall time quantiles, seconds (CSV)', '']
    body = [qrow(f'{a}: {g}', [float(r['agent_s']) for r in rs if r['agent_s'] not in ('', 'None')])
            for a in arms for g, rs in outcome_groups(all_rows[a]).items()]
    md.append(table(['group', 'n', 'p25', 'p50', 'p75', 'p90', 'max'], body))

    md.append('')
    traced_arms = [a for a in arms if steps[a]]
    for a in traced_arms:
        text, fit = token_tables(a, all_rows[a], steps[a])
        md += [text, '']
        summary['arms'][a]['latency_fit'] = fit
    for a in arms:
        if a not in traced_arms:
            md += [f'T5 for `{a}`: no traces on disk, not derivable.', '']

    if len(arms) == 2:
        a, b = arms
        ra = {r['id']: r['resolved'] == 'True' for r in all_rows[a]}
        rb = {r['id']: r['resolved'] == 'True' for r in all_rows[b]}
        common = [i for i in ra if i in rb]
        only_a = sorted(i for i in common if ra[i] and not rb[i])
        only_b = sorted(i for i in common if rb[i] and not ra[i])
        both = sum(ra[i] and rb[i] for i in common)
        neither = len(common) - both - len(only_a) - len(only_b)
        p = sign_p(len(only_a), len(only_b))
        summary['paired'] = {'a': a, 'b': b, 'both': both, 'only_a': only_a, 'only_b': only_b,
                             'neither': neither, 'p': p}
        md += [f'## T6. Paired outcomes ({len(common)} tasks)', '',
               table(['both', f'only {a}', f'only {b}', 'neither', 'sign-test p'],
                     [[both, len(only_a), len(only_b), neither, f'{p:.2f}']]),
               '', f'only {a}: {", ".join(only_a)}', '', f'only {b}: {", ".join(only_b)}', '']
    return '\n'.join(md), summary


# ---------------------------------------------------------------- TASK-003 deep forensics (--deep)

CAPS_MIN = (8.0, 7.0, 6.5)
GRAPH_TOOLS = ('get_code_neighbors', 'search_similar_code', 'get_code_subgraph')
STALL_GAP_S, STALL_MAX_TOKENS, LONG_TOKENS = 150, 2000, 2000
SHELL_WRITE = re.compile(r'\.write\(|write_text|\bsed\s+(-\w+\s+)*-i|\bgit\s+(checkout|restore|apply|stash)\b')


def calls_of(path):
    """One dict per tool call: index, tool, args, response, call/end seconds, LLM gap and tokens."""
    out, prev, first_prompt, prompt_chars = [], 0.0, None, 0
    for s in json.loads(path.read_text())['steps']:
        extra = s.get('extra') or {}
        if s.get('source') != 'agent':
            prev = extra.get('elapsed_s', prev)
            if first_prompt is None:
                prompt_chars += len(str(s.get('message') or ''))
            continue
        metrics = s.get('metrics') or {}
        first_prompt = first_prompt or metrics.get('prompt_tokens')
        at = extra.get('elapsed_s', prev)
        end = ((s.get('observation') or {}).get('extra') or {}).get('elapsed_s', at)
        for call in s.get('tool_calls') or []:
            out.append({'n': len(out) + 1, 'tool': call.get('function_name'), 'args': call.get('arguments') or {},
                        'out': _response(s), 'at': at, 'end': end, 'gap': at - prev,
                        'tokens': metrics.get('completion_tokens') or 0})
        prev = end
    return out, first_prompt, prompt_chars


def is_malformed(call):
    return 'mandatory input parameters' in str(call['out'].get('error', ''))


def mutates(call, files):
    """True if this successful call changed one of the files that ended up in the final patch."""
    if call['out'].get('status') != 'ok':
        return False
    if call['tool'] in EDIT_TOOLS:
        target = str(call['args'].get('filepath') or '').removeprefix('/workspace/')
        return target in files
    cmd = str(call['args'].get('command') or '')
    return call['tool'] == 'run_command' and bool(SHELL_WRITE.search(cmd)) and any(f in cmd for f in files)


def never_edited_flags(calls):
    """Mechanism flags for a run with an empty patch, in priority order (first = primary)."""
    runs = sum(c['tool'] == 'run_command' and bool(re.search(r'\b(python3?|pytest)\b', str(c['args'].get('command'))))
               for c in calls)
    hit = {
        'rejected_edit': any(c['tool'] == 'edit_file' and is_malformed(c) for c in calls),
        'llm_stall': any(c['gap'] >= STALL_GAP_S and c['tokens'] < STALL_MAX_TOKENS for c in calls),
        'long_generation': sum(c['gap'] for c in calls if c['tokens'] >= LONG_TOKENS) >= 150,
        'call_cap': len(calls) >= CALL_CAP,
        'repro_test_loop': runs / max(1, len(calls)) >= .35,
    }
    return [k for k, v in hit.items() if v] or ['read_grep_loop']


def counterfactual(tasks, cap_min, overhead_s):
    """Truncate observed runs at a lower cap. Assumes behaviour up to the cut is unchanged."""
    cap = cap_min * 60
    solved = [t for t in tasks if t['resolved']]
    late_finish = sorted(t['id'] for t in solved if cap_min < 8 and t['agent_s'] > cap)
    late_edit = sorted(t['id'] for t in solved if cap_min < 8 and t['last_edit_s'] is not None
                       and t['last_edit_s'] > cap)
    full = [t for t in tasks if (t['timeout'] if cap_min == 8 else t['agent_s'] > cap)]
    secs = [t['agent_s'] if cap_min == 8 or t['agent_s'] <= cap else cap + overhead_s for t in tasks]
    mean = sum(secs) / len(secs) / 60
    return {'cap_min': cap_min, 'solved_finish_after_cap': late_finish, 'solved_last_edit_after_cap': late_edit,
            'full_cap': len(full), 'full_cap_never_edited': sum(t['patch_chars'] == 0 for t in full),
            'mean_min': round(mean, 3), 'h': round(projected_h(mean), 2),
            'expected_solved': [len(solved) - len(late_finish), len(solved) - len(late_edit)]}


def load_deep(run, arm, ids):
    results = {r['id']: r for r in csv.DictReader((run / 'local_eval' / f'results_{arm}.csv').open())}
    tasks = []
    for i in ids:
        r = results[i]
        calls, first_prompt, prompt_chars = calls_of(run / f'results_{arm}' / 'traces' / f'trace_{i}.json')
        patch = run / 'local_eval' / arm / f'{i}.patch'
        files = patch_files(patch.read_text(errors='replace')) if patch.exists() else []
        edits = [c['end'] for c in calls if mutates(c, files)]
        tasks.append({'id': i, 'resolved': r['resolved'] == 'True', 'agent_s': float(r['agent_s']),
                      'timeout': 'timeout' in (r.get('error') or '').lower(),
                      'patch_chars': int(r['patch_chars'] or 0), 'tool_calls': int(r['tool_calls'] or 0),
                      'calls': calls, 'last_edit_s': max(edits) if edits else None,
                      'first_prompt': first_prompt, 'prompt_chars': prompt_chars})
    return tasks


def one_line(text, limit=90):
    return str(text).replace('\n', '\\n').replace('|', '\\|')[:limit]


def deep_report(arm, tasks):
    timeouts = sorted(t['agent_s'] for t in tasks if t['timeout'])
    overhead = max(0.0, quantile(timeouts, .5) - 480) if timeouts else 0.0
    solved = [t for t in tasks if t['resolved']]
    md = [f'# Deep forensics: {arm} ({len(tasks)} tasks, {len(solved)} solved)', '',
          '## A1. Time-cap counterfactual',
          f'Truncated runs are charged cap + {overhead:.1f} s (median overshoot of the 8-min timeouts). '
          'H = (mean_min*116+15)/60. Solved range: low = every solve that finished after the cap is lost, '
          'high = only solves whose last patch edit came after the cap are lost.']
    cf = [counterfactual(tasks, c, overhead) for c in CAPS_MIN]
    md.append(table(['cap min', 'solves finishing after cap', 'solves with last edit after cap', 'full-cap runs',
                     'of which never edited', 'mean min', 'H', 'expected solved'],
                    [[c['cap_min'], len(c['solved_finish_after_cap']), len(c['solved_last_edit_after_cap']),
                      c['full_cap'], c['full_cap_never_edited'], c['mean_min'], c['h'],
                      '{}–{}'.format(*c['expected_solved'])] for c in cf]))
    md += ['', 'Solved tasks past 390 s (finish or last edit):',
           table(['task', 'finish s', 'last edit s', 'slowest LLM gap s'],
                 [[t['id'], f"{t['agent_s']:.0f}", fmt(t['last_edit_s']),
                   fmt(max(c['gap'] for c in t['calls']))]
                  for t in sorted(solved, key=lambda t: -t['agent_s']) if t['agent_s'] > 390]),
           f"Solved tasks with no detected patch edit: {[t['id'] for t in solved if t['last_edit_s'] is None]}", '']

    stalls = [(t, c) for t in tasks for c in t['calls'] if c['gap'] >= STALL_GAP_S]
    md += [f'## Slow model turns (gap >= {STALL_GAP_S} s before a tool call)',
           table(['task', 'call', 'gap s', 'completion tokens', 'resolved'],
                 [[t['id'], c['n'], fmt(c['gap']), c['tokens'], t['resolved']] for t, c in stalls]), '']

    body, shapes = [], Counter()
    for t in tasks:
        bad = [c for c in t['calls'] if is_malformed(c)]
        if not bad:
            continue
        for c in bad:
            new = str(c['args'].get('new_string', ''))
            m = re.search(r'(.),old_string:', new, re.S)
            shapes[(c['tool'], f'new_string swallowed `{m.group(1)},old_string:`' if m else 'other')] += 1
        streak = longest = 0
        for c in t['calls']:
            streak = streak + 1 if is_malformed(c) else 0
            longest = max(longest, streak)
        after = next((c for c in t['calls'][bad[-1]['n']:]), None)
        if after is None:
            then = 'run ended (cap) on the rejected call'
        elif longest == 1 and after['out'].get('status') == 'ok' and after['tool'] == 'edit_file':
            then = 'recovered within 1 call'
        else:
            then = f"{'repeated x' + str(longest) if longest > 1 else 'single'}, then {after['tool']}"
            if 'python' in str(after['args'].get('command', '')):
                then += ' (python edit script)'
        new = str(bad[0]['args'].get('new_string', ''))
        cut = new.find(',old_string:')
        wasted = sum(c['gap'] for c in bad)
        body.append([t['id'], len(bad), longest, '`' + one_line(new[max(0, cut - 40):cut + 40]).replace('`', "'") + '`',
                     one_line(bad[0]['out'].get('error', '').split('present:')[-1].split('You could')[0].strip(), 40),
                     then, fmt(wasted), t['resolved']])
    md += ['## A2. Rejected (malformed) tool calls',
           'Harness text: "Invoking `edit_file()` failed as the following mandatory input parameters are not '
           'present: <names>". In the quoted excerpt a straight quote stands for a backtick.',
           table(['task', 'rejected', 'longest streak', 'argument excerpt', 'missing', 'next', 'LLM s spent', 'resolved'],
                 body), '', table(['tool', 'shape', 'calls'], [[*k, v] for k, v in shapes.most_common()]), '']

    body, primary = [], Counter()
    for t in tasks:
        if t['patch_chars'] or t['resolved']:
            continue
        calls = t['calls']
        flags = never_edited_flags(calls)
        primary[flags[0]] += 1
        at12 = f"{calls[11]['at'] / 60:.2f}" if len(calls) >= 12 else '-'
        body.append([t['id'], flags[0], ' '.join(flags[1:]), len(calls), at12, f"{t['agent_s'] / 60:.2f}",
                     'timeout' if t['timeout'] else 'ended', fmt(sum(c['gap'] for c in calls if c['gap'] >= STALL_GAP_S)),
                     sum(c['tokens'] >= LONG_TOKENS for c in calls),
                     sum(c['tool'] == 'read_file' for c in calls), sum(c['tool'] == 'run_command' for c in calls)])
    over12 = sum(r[3] > 12 for r in body)
    md += [f'## A3. Never-edited failures ({len(body)})',
           table(['task', 'primary mechanism', 'also', 'calls', 'min at call 12', 'end min', 'end', 'slow-turn s',
                  'turns >= 2k tok', 'reads', 'run_command'], body), '',
           table(['primary mechanism', 'tasks'], primary.most_common()),
           f'Passed call 12 without an edit: {over12}/{len(body)}.', '']

    graph = Counter(c['tool'] for t in tasks for c in t['calls'] if c['tool'] in GRAPH_TOOLS)
    pts = [(t['prompt_chars'], t['first_prompt']) for t in tasks if t['first_prompt']]
    mx, my = (sum(v) / len(pts) for v in zip(*pts))
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    fixed = my - slope * mx
    md += ['## A4. Code-graph tools',
           table(['tool', 'calls', 'tasks using it'],
                 [[g, graph[g], sum(any(c['tool'] == g for c in t['calls']) for t in tasks)] for g in GRAPH_TOOLS]),
           f'Estimate of schema cost: least squares of first-step prompt_tokens on system+task characters over '
           f'{len(pts)} tasks gives {slope:.3f} tok/char and a fixed part of {fixed:.0f} tokens (all 9 tool schemas '
           f'+ chat template). An equal share for 3 of 9 tools is <= {fixed / 3:.0f} tokens per step (upper bound: '
           'the template overhead is included and the schemas were not measured individually).', '']

    buckets = [(1, 8), (9, 12), (13, 16), (17, 20), (21, 24), (25, 27), (28, 99)]
    body = [[f'{a}–{b}' if b < 99 else '>=28',
             sum(a <= t['tool_calls'] <= b for t in solved),
             sum(a <= t['tool_calls'] <= b for t in tasks if not t['resolved'])] for a, b in buckets]
    n20 = sum(t['tool_calls'] > 20 for t in solved)
    md += ['## A5. Tool calls used (cap 28, harness count)', table(['calls', 'solved', 'failed'], body),
           f'Solves needing > 20 calls: {n20}/{len(solved)} ({100 * n20 / max(1, len(solved)):.0f}%).', '']
    data = {'overshoot_s': round(overhead, 1), 'caps': cf, 'graph_calls': sum(graph.values()),
            'never_edited_primary': dict(primary), 'malformed_calls': sum(shapes.values())}
    return '\n'.join(md), data


def run_deep(run, arms, ids, out):
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        text, data = deep_report(arm, load_deep(run, arm, ids))
        (out / f'deep_{arm}.md').write_text(text + '\n')
        (out / f'deep_{arm}.json').write_text(json.dumps(data, indent=1) + '\n')
        print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--task-data', type=Path, default=Path('ref/data/tasks.jsonl'),
                    help='tasks.jsonl with reference patches (labels e/g/d need it)')
    ap.add_argument('--deep', action='store_true', help='write the TASK-003 trace forensics instead of the taxonomy')
    args = ap.parse_args(argv)

    ids = json.loads(args.tasks.read_text())
    if args.deep:
        return run_deep(args.run, args.arms, ids, args.out)
    refs = load_references(args.task_data, set(ids))
    if len(refs) < len(ids):
        print(f'WARNING: reference patches for {len(refs)}/{len(ids)} tasks only')
    all_rows, steps = {}, {}
    for arm in args.arms:
        all_rows[arm], steps[arm] = analyse_arm(args.run, arm, ids, refs)

    report, summary = build_report(all_rows, steps, args.arms)
    summary['reference_patches'] = len(refs)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'per_task.csv').open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for arm in args.arms:
            w.writerows(all_rows[arm])
    (args.out / 'taxonomy.md').write_text(report + '\n')
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(report)


if __name__ == '__main__':
    main()
