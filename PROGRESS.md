# Gemma 4 Developer Agent: progress tracker

- **Status as of:** 2026-11-20, ~21:05 Baku time
- **Companion file:** [`REPORT.md`](REPORT.md) explains the *why* (rules, research, alternatives). This file tracks the *what* and *when*: each step done and each step left.
- **Roles:** since 2026-11-17 Claude also builds (team request: "keep building"). Claude still does **not submit**; submissions stay a team decision.

---

## 1. Snapshot (where we are right now)

| Item | Value |
|---|---|
| **Current phase** | **Phase 2 → 3: agent v2 built, notebook v2 running its first local eval on Kaggle** |
| Overall progress | **~35%** (Phases 0–1 done. Phase 2 built, waiting on the local eval result and submission #2) |
| Best public score | **0.10** (≈ 6 / 58 tasks), submission 58214270, 2026-11-10 |
| Submissions used | 1 lifetime, 0 today (limit 1/day) |
| Leaderboard reference | Top 0.29 (≈ 17 tasks). Big tie at 0.24 (≈ 14). Public baseline recipe ≈ 0.22–0.24 |
| Latest notebook | `toghrulaliyev/googledeepmindcompetitionazerbaijan-0ac9a2` **version 1 (v2 agent)**, pushed 2026-11-17 ~23:00, running: writes `submission.zip` and then runs the 20-task eval |
| Changes since 2026-11-15 | None: no new submissions or notebook versions, and the top of the leaderboard hasn't moved |

### Days left
| Deadline | Date (UTC) | Days left | Why it matters |
|---|---|---|---|
| Possible notebook publishing cutoff (*unconfirmed*) | 2026-11-25 23:59 | **~8** | Treat it as real: final notebook versions should exist by then |
| Final submission deadline | 2026-12-02 23:59 | **~15** | Last day to submit and pick the 2 final submissions |

Submission budget: at most ~15 submissions (1/day). Queues have stalled for 3–5 days at times, though, so plan for **5–8 real scored attempts**. Each one has to count.

---

## 2. Phase map

```
Phase 0  Access & setup            ██████████ DONE
Phase 1  Research & audit          ██████████ DONE
Phase 2  Fix notebook + baseline   ████████░░ built; submission #2 pending (team)
Phase 3  Local evaluation loop     █████░░░░░ ← WE ARE HERE (first eval running)
Phase 4  Improve agent (prompt)    ░░░░░░░░░░
Phase 5  Optional: LoRA / small    ░░░░░░░░░░
Phase 6  Final selection & safety  ░░░░░░░░░░
```

Approximate effort left: **~5–8 working days** for Phases 2–4 and 6, plus **5–10 more days** if you take on Phase 5 (LoRA). That's why Phase 5 is optional: it barely fits before Dec 2.

---

## 3. Done (each step taken)

### Phase 0: Access & setup ✅
| # | Step | Result | Date |
|---|---|---|---|
| 0.1 | Kaggle API access checked | Works (`~/.kaggle/access_token`, CLI 2.2.4) | 11-15 |
| 0.2 | Located our competition notebooks | 2 notebooks found. The latest is `-0ac9a2` (private) | 11-15 |
| 0.3 | First submission | 0.10 public score (5 min / 40 calls, starter prompt, 31B) | 11-10 (team) |

### Phase 1: Research & audit ✅
| # | Step | Result | Date |
|---|---|---|---|
| 1.1 | Read the official harness rules (`HARNESS_README.md`) | We understand how scoring works, the budgets, the pitfalls and the 12 h limit | 11-15 |
| 1.2 | Read the official starter notebook | Know how the local `Evaluator` and zip packaging work | 11-15 |
| 1.3 | Audited our 2 notebooks | Found 6 issues. Biggest: the zip cell is disabled, there's no local eval cell, and the starter prompt pushes the model to rush | 11-15 |
| 1.4 | Studied 5 top public notebooks | Identified the "Budget-Fit" recipe (8 min / 28 calls / 8192 tokens / edit-by-call-12) | 11-15 |
| 1.5 | Read 9 discussion threads | Leaderboard noise is ±6 tasks; async functions missing from the code graph; skill-name trap; queue delays; possible Nov 25 cutoff | 11-15 |
| 1.6 | Wrote `REPORT.md` | Strategy options, roadmap, open questions | 11-15 |
| 1.7 | Status re-check | No changes since 11-15 | 11-17 |

---

## 4. To do (each step that has to be taken)

Legend: **Owner** = who does it (team fills in). **Est.** = rough effort. **Done when** = how you know it's finished.

### Phase 2: Fix notebook + reproduce baseline ⏳ (current, ~1–2 days)
| # | Step | Owner | Est. | Done when |
|---|---|---|---|---|
| 2.1 | Turn the zip cell back into real code (remove the surrounding `"""`) | ✅ 11-17 (Claude) | 15 min | Running the notebook writes `/kaggle/working/submission.zip` with `agent.yaml` at its root |
| 2.2 | Set `max_output_tokens: 8192` in `configs/sampling.yaml` | ✅ 11-17 (Claude) | 5 min | File shows 8192 |
| 2.3 | Set budgets to Budget-Fit: 8 min / 28 calls / 240 s / 80 turns | ✅ 11-17 (Claude) | 5 min | `eval_config.yaml` matches |
| 2.4 | Rewrite the "finish in 8–10 turns" part of the prompt: make the first source edit by call 12, keep scratch files in `/tmp`, fix sync + async versions, finish with a `git status` check | ✅ 11-17 (Claude). Team: please read `agent_v2/prompts/system.md` and challenge it | 1–2 h | You wrote the prompt yourselves and can explain why each rule is there |
| 2.5 | Run the validation part of the notebook (symlinks, extensions, size, single model) | ⏳ runs inside the Kaggle notebook (cell 16) | 15 min | All asserts pass |
| 2.6 | **Submission #2** = baseline | ⬜ **team decision**: submit once the local eval looks sane | 1 day of queue | Score is back. Expect roughly 0.15–0.24 because of noise |

*Why first:* without a working, known baseline you can't tell whether any later idea helped.

### Phase 3: Local evaluation loop (~1–2 days, can overlap with 2.6)
| # | Step | Owner | Est. | Done when |
|---|---|---|---|---|
| 3.1 | Put the starter's `Evaluator` cell back (Phase 1 + Phase 2 run locally) | ✅ 11-17 (Claude) | 1 h | It runs end to end on 2 tasks |
| 3.2 | Pick a **fixed list of ~20 task ids**, mixed repos and not mostly FastAPI | ✅ `eval_tasks_v1.json` (7 fastapi, 8 rich, 4 requests, 1 httpx) | 30 min | The list is saved in the notebook and never changes |
| 3.3 | Log per task: resolved, time, tool calls, call number of the first edit, timeout | ✅ `local_eval/results.csv` + per-task patches | 1–2 h | A results table/CSV comes out of every run |
| 3.4 | Run old config vs Budget-Fit on the same 20 tasks | ⏳ v2 running. Old config not re-run, since its 0.10 makes it clearly worse; saved ~3 GPU-h | ~2–3 h of GPU each | You have a paired table of which tasks each config solved |
| 3.5 | Time check: mean time per task × 116 + 15 min < 11 h | ✅ automated in notebook section 5 | 10 min | The number is written down for every config |

*Why:* the leaderboard is too noisy to steer by. This loop becomes your validation set, the same idea as cross-validation.

### Phase 4: Improve the agent (~3–5 days, iterative)
| # | Step | Owner | Est. | Done when |
|---|---|---|---|---|
| 4.1 | Write a list of prompt/tool ideas, one change per experiment (`grep` fallback for async code, thinking budget 512 vs 4096, temperature) | | 1 h | Ideas are ranked |
| 4.2 | For each idea, run it on the same 20 tasks, then compare task by task with the baseline (count only tasks whose outcome flipped) | | ~3 h each | You've decided keep or drop, with the paired count as evidence |
| 4.3 | Submit only ideas that won locally *and* pass the time check | | 1/day | Each leaderboard score is recorded in the log below |
| 4.4 | Stop when ~2 ideas in a row don't help | | | The best config is frozen |

### Phase 5: Optional, only if Phase 4 is stable before ~Nov 22
| # | Step | Owner | Est. | Done when |
|---|---|---|---|---|
| 5.1 | Small-model track decision: try E4B with the best config | | 1 day | E4B local score + time check |
| 5.2 | LoRA: settle data legality first (ask on the forum), keep the thinking format in the training data, start with r=16 | | 5–10 days | Adapter beats the frozen config locally |

*Risk:* LoRA is the highest ceiling but the most likely to blow the deadline. Skip it if Phase 4 runs late.

### Phase 6: Final selection & safety (by Nov 25 / Dec 2)
| # | Step | Owner | Est. | Done when |
|---|---|---|---|---|
| 6.1 | Final notebook version(s) created and saved | | | **Before Nov 25** |
| 6.2 | Pick 2 final submissions: (a) best main-track config, (b) a safer one or the E4B small-model entry | | 30 min | Both selected on Kaggle |
| 6.3 | Last time-limit check on both (12 h overrun = 0) | | 10 min | Both are under ~11 h |
| 6.4 | Write a short postmortem in `REPORT.md` | | 1 h | Lessons written down |

---

## 5. Next 3 actions (start here)
1. **Wait for the Kaggle run** (version 2, started ~23:00 on 11-17, ~3–4 h). Then push the review version (v3) with these commands:
   ```
   cd ~/Projects/gemma4-developer-agent
   kaggle kernels output toghrulaliyev/googledeepmindcompetitionazerbaijan-0ac9a2 -p runs/v2
   python3 build_notebook.py --results runs/v2 --no-eval --version-label v3
   kaggle kernels push -p kernel
   ```
   v3 = same agent + zip, a "Start here" review guide, version 2's results embedded as a table, REPORT/PROGRESS as an appendix. It skips the eval, so it takes minutes. If version 2 errored, read `runs/v2/*.log` first.
2. **Team:** review `agent_v2/prompts/system.md` and decide on **submission #2** using that notebook version's `submission.zip`.
3. **Next experiment (Phase 4):** the first single change to test against v2 on the same 20 tasks (candidates: thinking budget 512, removing the unused graph tools).

---

## 6. Risks to watch
| Risk | Impact | Mitigation |
|---|---|---|
| Run goes over 12 h | Submission scores nothing | Time check (3.5) before every submission |
| Queue stalls for days | You lose attempts | Submit early in the day and don't rely on the last 3 days |
| Leaderboard noise misleads you | You chase random wins | Decide from the paired local comparison (3.4, 4.2) |
| Nov 25 cutoff turns out to be real | You can't create new versions | Finish 6.1 before Nov 25 |
| Kaggle 4×L4 GPU queue is slow | Fewer local runs | Keep the 20-task set small and batch experiments |

---

## 7. Submission & experiment log (team keeps adding to this)
| # | Date | Config / change | Local (x/20) | Est. time (h) | Public LB | Notes |
|---|---|---|---|---|---|---|
| 1 | 2026-11-10 | 31B, 5 min / 40 calls, starter prompt, 16384 tokens | n/a | ~9.7 worst case | 0.10 | First attempt |
| 2 | 2026-11-17 | v2: Budget-Fit + 3 prompt rules (8 min / 28 calls / 8192 tokens) | **5/20** (4/10 on the scorable subset) | 10.5 (sequential est.) | not submitted | Trace analysis: `runs/v2/ANALYSIS.md`. Our `/tmp` rule contradicted `write_file` (14 wasted calls) |
| 3 | 2026-11-20 | v2 vs v3 (prompt bug-fix bundle: timeout prefix, heredoc scratch files, bigger reads, edit fallback) on **72 scorable tasks**, concurrency 4 | **29/72 vs 29/72** (tie; only-v2 3, only-v3 3; timeouts 23→17; projected 11.8 h → 11.0 h) | 11.0 | **submission 58623303 (notebook version 4, agent_v3), 2026-11-20 21:00, PENDING** | Submitted at the team's request. Score expected ~0.15–0.24 with ±3 tasks noise |

---

## 8. Update history
| Date | By | Change |
|---|---|---|
| 2026-11-15 | Claude | `REPORT.md` created (research phase) |
| 2026-11-17 | Claude | `PROGRESS.md` created. Re-checked Kaggle: no changes since 11-15 |
| 2026-11-17 | Claude | Built agent v2 + notebook builder; pushed notebook version 1 (local eval running). Local git repo started |
| 2026-11-17 | Claude | Version 1 failed (Python 3.13 vs cp312 wheels). Fixed: pinned the starter's docker image + added a version guard. Pushed version 2 |
| 2026-11-18 | Claude | v2 eval done (5/20). New eval method: 72 locally scorable tasks, 2 arms paired, concurrency 4, sign test. Agent v3 built; notebook version 3 (experiment) pushed. `plan.md` + `finalize.py` ready. Notebook text made public-safe (report appendix removed) |
| 2026-11-18 (earlier) | Claude | Builder gained a review layer (start-here guide, before/after table, embedded results, appendix). v3 not pushed yet: waiting for version 2 to finish so its eval isn't interrupted. Session stopped on team request |

| 2026-11-20 | Claude | v2-vs-v3 result: tie on solved tasks, v3 faster. Chose agent_v3, pushed notebook version 4 (docs + zip, plan cell on top), and submitted it as 58623303 on the team's explicit request. Next: E1 thinking_budget 1536 vs agent_v3 on the 72 tasks |
