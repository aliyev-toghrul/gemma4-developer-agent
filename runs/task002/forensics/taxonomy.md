# Forensics taxonomy

| arm | n | solved | timeouts | failed empty | failed calls≥28 | mean min | gate h (startup 15) | h (startup 6) | traces |
|---|---|---|---|---|---|---|---|---|---|
| agent_v3 | 72 | 29 | 22 | 16 | 12 | 5.758 | 11.38 | 11.23 | ok 72 |
| agent_v4 | 72 | 27 | 14 | 10 | 18 | 5.577 | 11.03 | 10.88 | ok 72 |

Label `d_malformed_edit` needs a trace: it is undetectable for arms/tasks without one.

## T1. Primary label x arm (failed tasks)

| primary | agent_v3 | agent_v4 |
|---|---|---|
| f_stripped_patch | 0 | 0 |
| a_never_edited | 16 | 10 |
| d_malformed_edit | 1 | 4 |
| b_timeout | 8 | 7 |
| c_call_cap | 8 | 9 |
| e_wrong_or_partial_file | 3 | 5 |
| g_wrong_logic | 7 | 10 |
| total | 43 | 45 |

Secondary flags (multi-label, failed tasks):

| flag | agent_v3 | agent_v4 |
|---|---|---|
| f_stripped_patch | 0 | 0 |
| a_never_edited | 16 | 10 |
| d_malformed_edit | 2 | 4 |
| b_timeout | 22 | 14 |
| c_call_cap | 12 | 18 |
| e_wrong_or_partial_file | 15 | 19 |
| g_wrong_logic | 12 | 16 |

## T2. Primary label x repo (agent_v4)

| primary | Textualize/rich | fastapi/fastapi |
|---|---|---|
| f_stripped_patch | 0 | 0 |
| a_never_edited | 8 | 2 |
| d_malformed_edit | 3 | 1 |
| b_timeout | 3 | 4 |
| c_call_cap | 6 | 3 |
| e_wrong_or_partial_file | 3 | 2 |
| g_wrong_logic | 7 | 3 |

## T3. Call of first successful source edit (traces only; resolved / failed)

| first edit at call | agent_v3 | agent_v4 |
|---|---|---|
| <=6 | 8 / 7 | 6 / 3 |
| 7-12 | 9 / 6 | 10 / 5 |
| 13-20 | 5 / 5 | 7 / 15 |
| 21-28 | 5 / 6 | 2 / 9 |
| >28 | 0 / 0 | 0 / 0 |
| never | 0 / 16 | 0 / 10 |
| edited outside edit tools | 2 / 3 | 2 / 3 |
| no trace | 0 / 0 | 0 / 0 |

## T4. Agent wall time quantiles, seconds (CSV)

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| agent_v3: solved | 29 | 182 | 228 | 348 | 425 | 491 |
| agent_v3: failed | 43 | 336 | 483 | 485 | 487 | 492 |
| agent_v3: timed out (any outcome) | 22 | 484 | 485 | 487 | 487 | 492 |
| agent_v3: timed out + failed | 22 | 484 | 485 | 487 | 487 | 492 |
| agent_v4: solved | 27 | 129 | 197 | 331 | 400 | 485 |
| agent_v4: failed | 45 | 310 | 398 | 481 | 485 | 782 |
| agent_v4: timed out (any outcome) | 14 | 481 | 484 | 485 | 485 | 782 |
| agent_v4: timed out + failed | 14 | 481 | 484 | 485 | 485 | 782 |

## T5. Completion-token quantiles (agent_v3, from traces; proxy for thinking tokens)

72 traced tasks. completion_tokens = thinking + visible text + tool arguments.

### per step

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 606 | 58 | 127 | 263 | 565 | 2370 |
| failed | 929 | 63 | 123 | 340 | 752 | 4769 |
| timed out (any outcome) | 401 | 66 | 152 | 458 | 1211 | 4564 |
| timed out + failed | 401 | 66 | 152 | 458 | 1211 | 4564 |

### per task: largest step

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 29 | 734 | 1140 | 1384 | 2203 | 2370 |
| failed | 43 | 1198 | 1815 | 2960 | 4134 | 4769 |
| timed out (any outcome) | 22 | 1614 | 2439 | 3361 | 4135 | 4564 |
| timed out + failed | 22 | 1614 | 2439 | 3361 | 4135 | 4564 |

### per task: sum

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 29 | 3580 | 4230 | 6007 | 7997 | 10115 |
| failed | 43 | 5690 | 7341 | 9236 | 10632 | 12229 |
| timed out (any outcome) | 22 | 6374 | 7954 | 10542 | 11556 | 12229 |
| timed out + failed | 22 | 6374 | 7954 | 10542 | 11556 | 12229 |

### mechanical cap simulation (upper bound; ignores behaviour change)

Least-squares step latency = 2.29 s + 41.2 s per 1k completion tokens (1535 steps, concurrency 4).

| cap | solved tasks with a step > cap | such steps | mean s saved/solved task | timed-out tasks with a step > cap | such steps  | mean s saved/timed-out task | mean s saved/all traced |
|---|---|---|---|---|---|---|---|
| 1024 | 18/29 | 23 | 13.9 | 20/22 | 48 | 105.7 | 50.6 |
| 2048 | 4/29 | 4 | 1.4 | 14/22 | 22 | 44.1 | 19.0 |
| 3072 | 0/29 | 0 | 0.0 | 7/22 | 11 | 14.7 | 6.4 |
| 4096 | 0/29 | 0 | 0.0 | 4/22 | 4 | 1.4 | 0.9 |

## T5. Completion-token quantiles (agent_v4, from traces; proxy for thinking tokens)

72 traced tasks. completion_tokens = thinking + visible text + tool arguments.

### per step

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 549 | 56 | 108 | 248 | 539 | 2349 |
| failed | 1136 | 65 | 141 | 396 | 996 | 4824 |
| timed out (any outcome) | 317 | 68 | 211 | 653 | 1061 | 4824 |
| timed out + failed | 317 | 68 | 211 | 653 | 1061 | 4824 |

### per task: largest step

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 27 | 491 | 1059 | 1252 | 1478 | 2349 |
| failed | 45 | 1061 | 1152 | 1372 | 1665 | 4824 |
| timed out (any outcome) | 14 | 1070 | 1236 | 1357 | 1936 | 4824 |
| timed out + failed | 14 | 1070 | 1236 | 1357 | 1936 | 4824 |

### per task: sum

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 27 | 2708 | 4359 | 5668 | 7547 | 9900 |
| failed | 45 | 6556 | 8235 | 9629 | 10220 | 11039 |
| timed out (any outcome) | 14 | 9543 | 9771 | 10226 | 10497 | 11039 |
| timed out + failed | 14 | 9543 | 9771 | 10226 | 10497 | 11039 |

### mechanical cap simulation (upper bound; ignores behaviour change)

Least-squares step latency = 1.26 s + 42.6 s per 1k completion tokens (1685 steps, concurrency 4).

| cap | solved tasks with a step > cap | such steps | mean s saved/solved task | timed-out tasks with a step > cap | such steps  | mean s saved/timed-out task | mean s saved/all traced |
|---|---|---|---|---|---|---|---|
| 1024 | 15/27 | 22 | 9.5 | 13/14 | 53 | 32.0 | 15.2 |
| 2048 | 1/27 | 1 | 0.5 | 2/14 | 2 | 8.6 | 2.0 |
| 3072 | 0/27 | 0 | 0.0 | 1/14 | 1 | 5.3 | 1.0 |
| 4096 | 0/27 | 0 | 0.0 | 1/14 | 1 | 2.2 | 0.4 |

## T6. Paired outcomes (72 tasks)

| both | only agent_v3 | only agent_v4 | neither | sign-test p |
|---|---|---|---|---|
| 24 | 5 | 3 | 40 | 0.73 |

only agent_v3: fastapi_5077, fastapi_9753, rich_3470, rich_3480, rich_4079

only agent_v4: fastapi_11194, fastapi_14419, rich_3676

