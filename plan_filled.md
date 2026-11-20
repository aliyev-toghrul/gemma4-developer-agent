# Plan, weak points and operating rules

*This cell describes the notebook and the competition: what has been measured, what is weak, and what
each next iteration should do. It is a working plan, not a result claim.*

## 1. Where things stand
| Item | Value |
|---|---|
| Agent in `submission.zip` | `agent_v3`: Gemma 4 31B (INT4), single agent, 8 min / 28 calls / 240 s per command / 80 turns, 8192 output tokens, thinking 4096 |
| Local result | agent_v2 29/72, agent_v3 29/72 on the 72 locally scorable tasks; discordant: only v2 3, only v3 3 (sign test p = 1.00). Chosen: `agent_v3` |
| Projected scorer time | 11.0 h (5.7 min mean agent time per task, measured at concurrency 4, so conservative) (limit 12 h; safety line 11 h) |
| Public leaderboard context | top 0.29 (≈17/58 tasks); a large block at 0.24 (≈14); the most re-run public config averages ≈10/58 (0.17) over 10 draws |

## 2. Core issues found (evidence from traces)
1. **Model latency dominates.** Generation is ~93% of wall time (≈12 s per step on average). A few steps
   exhaust the 4096-token thinking budget and cost ~2 minutes each. Most timeouts come from this, not from
   slow commands.
2. **Exploration without editing.** About a quarter of failures never edited a source file: many tiny reads
   (5–10 lines), repeated greps, then the call or time cap. One task found the right edit at attempt 30, after the cap.
3. **Hanging commands.** A repro of an infinite-loop bug ran without `timeout` and burned 240 s + 147 s.
4. **Prompt/tool contradiction (fixed in v3).** The v2 prompt said to write scratch files to `/tmp`, but
   `write_file` rejects any path outside `/workspace`: 14 wasted calls in 12 tasks, and one scratch file shipped in a patch.
5. **Malformed tool arguments.** ~20 `edit_file` calls failed to parse (leaked template tokens), often on quoting-heavy edits.
6. **Thin problem statements.** Several tasks have a one-line title or an empty PR template; the agent
   guesses an API shape that the hidden tests do not expect. These are the hardest to flip.
7. **Evaluation set noise (fixed).** Half of the first 20-task set was not locally verifiable (tests fail
   even for a correct fix). Evaluation now uses only the 72 locally scorable published tasks.
8. **Thin time margin.** Measured at concurrency 4, mean agent time × 116 projects to ~11 h against the 12 h limit,
   and about a quarter of tasks still hit the 8-minute cap. Four concurrent tasks slow each other down, so the
   scorer (one task at a time) is probably faster, and public configs with the same budgets do score. Still, any
   change that raises time per task must be checked against this gate before submitting.
9. **The tie.** The first prompt bug-fix bundle (v3) solved the same number of tasks as v2 (29/72 each; each
   solved 3 the other missed) but cut timeouts from 23 to 17 and mean time from 6.0 to 5.7 min. It is a time-safety
   gain, not a score gain: the next experiments must target solve rate.

## 3. Evaluation method (use for every decision)
- **Same 72 tasks, same session, two arms** (baseline vs one change). `RUN_LOCAL_EVAL = True`, `ARMS_TO_EVAL` = both.
- **Decide on discordant tasks only**: count tasks solved by exactly one arm. Exact sign test p is printed.
  Adopt a change if it wins clearly more discordant tasks than it loses (e.g. ≥5 vs ≤1, or p < 0.2 with no time cost),
  otherwise keep the baseline. A single public score is never evidence for or against a change (±3 tasks noise).
- **Time gate**: projected scorer time (mean agent minutes × 116 + startup) must stay under 11 h.
- One change per experiment. Bundled changes are allowed only for bug fixes that cannot plausibly hurt.
- Cost: ~2 GPU hours per arm on 72 tasks at concurrency 4. Weekly GPU quota allows ~6 arms per week.

## 4. Next experiments, ranked by expected value
| # | Change (vs current best) | Targets | Risk |
|---|---|---|---|
| E1 | `thinking_budget` 4096 → 1536 | latency timeouts, never-edited runs | medium: some solved tasks relied on one long think before the fix |
| E2 | Ask for one diagnosis paragraph, then edit by call 10 (stricter than 12) | never-edited runs | medium: a few solved tasks edited late (call 21–28) |
| E3 | Drop the three code-graph tools from `agent.yaml` (unused, add prompt tokens) | prompt length, tool confusion | low |
| E4 | Temperature 0.2 → 0.0 / 0.4 | variance | low, small effect expected |
| E5 | 12B or E4B model with the best prompt (small-model bonus track) | separate leaderboard | time limit risk: smaller models wander longer |
| E6 | LoRA on successful trajectories (keep the thinking format in the data) | higher ceiling | high effort; only if E1–E4 plateau early |

## 5. Calendar
| Date (UTC) | Milestone |
|---|---|
| Nov 19–22 | E1–E3, one per day, each against the current best on the 72 tasks |
| Nov 20 onward | one competition submission per day of the current best (each draw adds information; best-of-draws is what the public board shows) |
| **Nov 25** | possible cut-off for new notebook versions: the final candidate notebook versions must exist before this |
| Nov 26 – Dec 1 | no new ideas; re-submit the two strongest configs for extra draws |
| **Dec 2, 23:59** | final deadline: select 2 submissions = best local mean + one safer/faster variant |

## 6. Operating rules for whoever runs the next iteration
1. Change the agent only through the arms in section 3; keep the previous best as arm A.
2. Never submit a version that has not passed the time gate.
3. Submit early in the UTC day; queues have stalled for days.
4. Skill names in `skills/` must be kebab-case (otherwise the submission silently scores 0).
5. Do not trust one leaderboard number. Record every draw; judge a config by its mean.
6. Before editing the prompt, read 3–5 failed traces (`results_<arm>/traces/`) and name the failure pattern being targeted.
