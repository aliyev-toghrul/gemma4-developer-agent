#!/usr/bin/env python3
"""Trace and patch forensics for local eval runs (stdlib only, one trace in memory at a time).

    python3 scripts/analyze_traces.py --run runs/v3 --arms agent_v2 agent_v3 \
        --tasks eval_tasks_v2.json --out runs/v3/forensics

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--tasks', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--task-data', type=Path, default=Path('ref/data/tasks.jsonl'),
                    help='tasks.jsonl with reference patches (labels e/g/d need it)')
    args = ap.parse_args(argv)

    ids = json.loads(args.tasks.read_text())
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
