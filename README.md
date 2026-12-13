# Gemma 4 Developer Agent (Kaggle)

Our team's entry for **Google: The Gemma 4 Developer Agent Competition** on Kaggle (Featured, Nov–Dec 2026).
The task: submit an autonomous coding agent, running on Gemma 4 (31B), that fixes real bugs in Python repositories
under strict limits on time, tool calls and tokens. Kaggle runs the agent on hidden tasks and scores the share it solves.

**Result:** final **0.13 private** (best 0.18 public). Team of 2.

## What's here

| Path | What it is |
|---|---|
| `agent_v2/` … `agent_v5/` | Agent versions: config (`agent.yaml`), budgets and system prompts |
| `build_notebook_v2.py`, `nb_parts/` | Builds the Kaggle submission notebook (writes `submission.zip`, then runs a local eval) |
| `eval_tasks_v1.json`, `eval_tasks_v2.json` | Task IDs for the local evaluation (20-task and 72-task sets) |
| `scripts/analyze_traces.py` | Reads agent traces of failed runs and groups the failure causes |
| `finalize.py` | Picks the winning version from a paired comparison and fills the submission plan |
| `tests/` | Integrity tests for the agent configs and prompts |
| `REPORT.md` | Research notes: rules, scoring, the public "Budget-Fit" baseline, options we weighed |
| `PROGRESS.md` | Step-by-step log, including every submission and its result |

## How we iterated

1. Reproduced the public "Budget-Fit" baseline as agent v2.
2. Built a local evaluation loop on 72 scorable tasks and compared versions **paired** (same tasks, both versions),
   because leaderboard noise was larger than most single changes.
3. Changed one thing per version, chosen from trace analysis of failed runs:
   v3 fixed prompt bugs (timeout prefix, scratch files, bigger reads), which cut timeouts from 23 to 17 at the same solve rate;
   v4 tested a smaller thinking budget; v5 tightened the time cap.

## Notes

- Competition data, model weights and run outputs are not included (`ref/`, `runs/` are git-ignored).
- Built with AI coding agents (Claude Code) under our direction; we chose the experiments, reviewed the results and made the submissions.
