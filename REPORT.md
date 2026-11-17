# Gemma 4 Developer Agent: mentor report

- **Competition:** `gemma-4-developer-agent` (Kaggle, Featured, $75k + $10k small-model bonus)
- **Final deadline:** 2026-12-02 23:59 UTC
- **Report date:** 2026-11-15
- **Author:** Claude (mentor role). Research only, read-only access.
- **What I did not do:** I submitted nothing, pushed no notebook version and changed none of your files. The team builds the agent and makes the submissions.

---

## 0. Abstract

This is a **code competition where you submit an agent, not predictions**. Your notebook writes a `submission.zip` (YAML config + prompts, optionally LoRA weights). Kaggle runs that agent with a Gemma 4 model on about **116 hidden bug-fix tasks** taken from real Python repositories. Each task scores 1 if the repo's hidden tests pass after your patch, otherwise 0. The score is the fraction of tasks solved.

Where we stand: one submission so far, public score **0.10**, roughly 6 of 58 public tasks. The top of the public leaderboard is **0.29** (~17/58). A big block of teams sits at **0.22–0.24** (~13–14/58), almost all running one well-known public recipe, the "Budget-Fit" config.

Main findings:
1. Our config limits each task to **5 minutes** and keeps the starter prompt, which tells the model to finish "in 8–10 turns". Public measurements say about half of the fixes Gemma eventually finds are not yet in the file after 4 minutes. That is the most likely single cause of the gap.
2. **The leaderboard is very noisy.** The exact same zip has scored anywhere from 4 to 13 solved tasks across runs. Differences of 1–3 tasks (0.02–0.05) do not mean anything. You can only improve reliably with your own **local evaluation** on the 129 published training tasks.
3. There is a **12-hour hard limit for the whole run**. If you go over it, the submission fails completely with no partial score. Every per-task budget change is really a trade between speed and coverage, so do the math before you submit.
4. Our latest notebook version (`...-0ac9a2`) **does not produce a submission.zip at all**: the zip cell is wrapped in a string. Fix that before you use it for a submission.

Recommended path, which the team implements: (1) reproduce the Budget-Fit baseline, (2) build a small local evaluation loop, (3) improve the prompt and tool-use policy with paired comparisons, (4) only then think about LoRA fine-tuning or the small-model track.

---

## 1. The competition in plain words

Think of it as SWE-bench (a known benchmark: "here is a GitHub issue, fix the repo") on a small budget.

| Piece | What it is | Simple analogy |
|---|---|---|
| Task | A repo snapshot + an issue text ("X crashes when Y") | A ticket from your manager |
| Agent | Gemma 4 + a system prompt + tools (`run_command`, `read_file`, `edit_file`, ...) | A junior dev with a terminal |
| Container A | Sandbox where the agent works (offline, 2 CPU, 4 GB RAM) | The dev's laptop |
| `submit_patch()` | Saves `git diff` as the answer | Opening a PR |
| Container B | Fresh repo + your patch + **hidden tests** | CI running the reviewer's tests |
| Score | solved / total | % of tickets closed correctly |

What you control, all declarative and with no Python entrypoint:
- `agent.yaml`: which model, which tools, sub-agents
- `prompts/system.md`: the instructions (your main lever right now)
- `configs/sampling.yaml`: temperature, max tokens, thinking budget
- `eval_config.yaml`: per-task time / tool-call / turn limits
- `adapters/`: optional LoRA weights (< 3 GiB total)
- `skills/`: optional ADK skills

Fixed by the organizers, and you can't change these: vLLM settings, 4× L4 GPUs, 32,768-token context, and one base model per submission (31B, 12B, E4B or E2B, all INT4-quantized).

> Note: it's a `submission.zip`, not a `submission.csv`. The scorer creates the predictions file (`submission.parquet`) itself by running your agent.

---

## 2. Where we are now (audit of our notebooks)

| Notebook | State | Notes |
|---|---|---|
| `googledeepmindcompetitionazerbaijan` (public, older) | Complete | 31B, single agent, starter prompt, **5 min / 40 calls / 180 s command timeout / 60 turns**, sampling copied from the starter (16384 output tokens, thinking 4096). Most likely the source of the 0.10. |
| `googledeepmindcompetitionazerbaijan-0ac9a2` (private, latest) | Learning notebook | Good annotated exploration (Azerbaijani comments explaining vLLM, env vars, wheelhouse). Same config as above. |

Problems in the latest version, ranked by importance:
1. **The zip cell (cell 9) is a string literal**, so no `submission.zip` gets written. Submitting this version will fail.
2. **No local evaluation cell.** The older notebook had the `Evaluator` cell; the new one dropped it, so you can't measure anything before you submit.
3. **Starter prompt says "under 8–10 turns"**, which pushes the model to submit before it has verified anything.
4. **`max_output_tokens: 16384`**: vLLM rejects a request when prompt + max_output > 32,768. Late in a long task the prompt grows past 16k, so requests start failing. Public notebooks use **8192** for this reason.
5. 12B model is attached as input but unused (harmless, but decide on purpose).
6. Cells 1–4 repeat the same directory listing; cell 15 re-detects `WHEELHOUSE` after the install already ran. Only a cleanliness issue.

---

## 3. What the leaderboard and public work tell us

### 3.1 Leaderboard math
- Public split = **58 tasks** (the only count that reproduces every displayed score, per Dariush Afshar's analysis). One task ≈ **0.017**.
- Total ≈ 116 tasks (58 public + about 58 private, assumed equal).
- Top: 0.29 (17 tasks). Big tie at 0.24 (14), and many teams at 0.22 (13).

### 3.2 Noise is huge
- The same files scored **7, 7, 9, 11, 13** solved tasks across five public runs (D. Gluzdov's evidence notebook).
- Another participant: the same zip scored 0.12–0.17 (S. Yeung). Another: 0.15, then 0.13 on the identical zip.
- **What this means for you:** a jump from 0.22 to 0.24 is noise. Don't change direction based on one leaderboard result. Our 0.10 is probably a mix of a weak config and a bad draw.

### 3.3 The public recipe that most top teams are running ("Budget-Fit")
From `verracodeguacas/gemma-4-agent-budget-fit-single-agent` → `flexonafft/gemma-4-budget-aware-coding-agent-v2` → `honghanhhh/gemma-4-baseline-lb-0-24`:

| Setting | Ours | Budget-Fit | Their reason (measured on 129 local tasks) |
|---|---|---|---|
| Time per task | 5 min | **8 min** | ~half of eventual fixes land after 4 min |
| Tool calls | 40 | **28** | runs still exploring after many calls almost never succeed; a hard cap frees time |
| Command timeout | 180 s | 240 s | |
| Turns | 60 | 80 | |
| `max_output_tokens` | 16384 | **8192** | avoids the 32k context overflow |
| Prompt rule | "finish in 8–10 turns" | **"make your first source edit by call 12"** | runs with no edit by call 12 fail 87% of the time |
| Sub-agents | none | none | single agent is simpler and cheaper |

Prompt additions from the 0.24 notebook:
- Never touch `pytest.ini` / `conftest.py`. Put scratch files in `/tmp`, since anything left in `/workspace` ends up in the patch.
- Apply the fix to **every parallel implementation**: sync and async, `Client` and `AsyncClient`, overloads, `__all__`.
- Final check `git status --short && git diff`, because untracked files get included by `submit_patch`.

### 3.4 Time budget math (why 8 min is not free)
- 116 tasks × 8 min = **15.5 h** if every task hits the cap, which is over 12 h, so the whole submission errors.
- It works only because most tasks finish early. The public estimate for Budget-Fit is ~11.5–11.6 h including startup, which is **dangerously close**.
- Ours: 116 × 5 min = 9.7 h worst case. That's safe, and it's why the 5-min choice wasn't crazy. But it gives up a lot of solved tasks.
- The **12B model with the same 8-min cap went over 12 h** in one public report. Smaller is not automatically faster in this harness, because a weaker model may wander for longer.
- Lesson: every budget change needs `expected_mean_time_per_task × 116 + ~15 min startup < ~11 h` (keep a safety margin).

---

## 4. Important pitfalls found in discussions

1. **Code graph has no async functions.** `search_similar_code` / `get_code_neighbors` can never return an `async def`. The organizers say private tasks don't touch async functions, but half of the 129 training tasks are FastAPI, so your local evaluation can be misleading. The prompt should keep `grep -rn` as a fallback.
2. **Skill names must be lowercase kebab-case** (`repo-navigation`, not `repo_navigation`). Otherwise the agent fails to compile and the leaderboard shows **0.00 with no error**.
3. **Skill scripts seem to run outside the agent's sandbox**, so a "BM25 search skill" didn't actually search the repo (P. Pathak). Don't count on skills to run code over the repo.
4. **LoRA + thinking:** a team's LoRA killed reasoning output because their training targets contained no thought blocks (reasoning_content was empty in 109/109 calls). If you train a LoRA, the training data has to keep the thinking format.
5. **Test/config edits are stripped.** Any change to `tests/`, `test_*.py`, `conftest.py`, `pyproject.toml`, etc. is thrown away before verification.
6. **Submission ops:** 1 submission/day, plus a "pending submission" limit (you can't submit while one is still scoring). Queues have been stuck for **3–5 days** recently. So in practice you may have only **5–10 real attempts left**.
7. **Possible notebook publishing deadline 2026-11-25** (from the competition metadata, asked about on the forum, not confirmed by the hosts). To be safe, have your final notebook versions created before Nov 25.
8. **Data legality for LoRA:** whether trajectories from proprietary models (SWE-smith, SWE-Gym, ...) are allowed is **unanswered** (topic 759238). Ask or avoid it.

---

## 5. Strategy options (alternatives and my recommendation)

| Option | Expected gain | Cost / risk | Verdict |
|---|---|---|---|
| A. Reproduce Budget-Fit config | 0.10 → ~0.17–0.24 (≈ +4–8 tasks) | Very low; config + prompt only | **Do first.** It's a known baseline, and you can't judge any idea without one. |
| B. Prompt / tool-policy engineering on top of A | +1–3 tasks, maybe | Low cost, but hard to measure because of noise | **Do second, with local paired evaluation.** |
| C. Thinking budget tuning (512 vs 4096) | Unclear (one report: 0.15 vs 0.13, which is inside the noise) | Cheap | Try locally, don't trust the leaderboard for it. |
| D. Multi-agent (coder + analyzer sub-agent) | Mixed: public coder-analyzer archive scored 4–7 tasks | More tokens, more time per task, 12 h risk | **Skip for now.** Evidence says single agent ≥ multi-agent here. |
| E. LoRA fine-tuning on SWE trajectories | Highest ceiling (the organizers' intended direction; likely what the 0.29 team does) | High: GPU time, data legality question, thinking-format pitfall, 12 h risk | **Only after A+B are stable.** It's a good learning project, but expensive. |
| F. Small-model track (E4B/E2B) | Separate $10k prize, less competition | Uses one of your 2 final slots. Small models are weaker. | **Decide around Nov 25** based on the small-model leaderboard notebook. |

Why A → B → E in that order: each step gives you a measured baseline for the next one. If you jump straight to LoRA, then when the score drops you won't know whether the cause was the data, the config or noise.

---

## 6. Proposed experiment roadmap (the team builds it, I review)

**E0. Local evaluation loop (most important engineering task).**
- Restore the starter's `Evaluator` cell. Run a **fixed subset of ~20 training tasks**: mix repos, and don't take only FastAPI (async graph gap). Use the same tasks and the same seed every time.
- Log per task: resolved?, time used, tool calls, did it edit by call 12?, timeout?
- Hint: the starter cell shows the Phase 1 + Phase 2 flow. You only need to change `SAMPLE_TASKS = tasks[:2]` to a fixed list of ids.
- Learning goal: this is your "validation set". Same idea as CV in tabular competitions.

**E1. Reproduce Budget-Fit locally** (8 min / 28 calls / 8192 tokens / call-12 edit rule). Compare to our current config **on the same 20 tasks**. Submit it once as a sanity check, and expect something in 0.15–0.24.

**E2. One prompt change at a time** (sync/async parallel fix rule, grep fallback, `/tmp` scratch, final `git status` check). Compare paired: for each task, did A solve it and did B solve it? Count only disagreements (McNemar / sign test). Ten tasks that changed outcome tell you more than a 0.02 leaderboard move.

**E3. Time-budget check before every submission:** mean local time per task × 116 + 15 min < 11 h. Local GPUs differ from the scorer, so keep a margin.

**E4 (optional). LoRA:** plan the data source first (legality), keep the thinking format, start with r=16 on 31B (~110–220 MB).

---

## 7. Open questions for the team

1. Main track only, or also aim for the small-model bonus with one final slot?
2. How many Kaggle 4×L4 GPU hours do we have per week for local evaluation? (The queue for this machine is reported as very slow.)
3. Who owns which part: eval loop, prompt work, LoRA research?
4. Do we want to ask the hosts (forum) about the Nov 25 publishing deadline and trajectory-data legality?

---

## 8. Sources (all read on 2026-11-15)

- Competition `HARNESS_README.md` (sections 2–10) and `sample_submission/`
- Official starter: `ryanholbrook/getting-started-gemma-4-developer-agent`
- Public notebooks: `verracodeguacas/gemma-4-agent-budget-fit-single-agent`, `flexonafft/gemma-4-budget-aware-coding-agent-v2`, `honghanhhh/gemma-4-baseline-lb-0-24`, `dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence`, `ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`
- Discussions: 759388 (12 h limit, Nov 25), 751104 (small-model bonus), 758854 (async graph gap, skill names), 759329 (thinking budget, noise), 758817 (noise toolkit), 759154 (offline testing on 129 tasks), 747519 (queue delays), 759238 (LoRA data legality)
- Our notebooks: `toghrulaliyev/googledeepmindcompetitionazerbaijan`, `toghrulaliyev/googledeepmindcompetitionazerbaijan-0ac9a2`
- Leaderboard and our submission history via Kaggle CLI

Facts vs. hypotheses: the leaderboard numbers, configs, harness rules and the broken zip cell are **facts** I checked. "5-min cap is the main cause of 0.10" and "the 0.29 team uses LoRA" are **hypotheses**.

---

## 9. Progress log

| Date | Who | What |
|---|---|---|
| 2026-11-15 | Claude | Verified Kaggle API access. Read harness rules, our 2 notebooks, the starter, 5 top public notebooks, 9 discussion threads and the leaderboard. Wrote this report. Nothing submitted, nothing pushed. |
