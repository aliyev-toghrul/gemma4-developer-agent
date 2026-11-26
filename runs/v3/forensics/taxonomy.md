# Forensics taxonomy

| arm | n | solved | timeouts | failed empty | failed calls≥28 | mean min | gate h (startup 15) | h (startup 6) | traces |
|---|---|---|---|---|---|---|---|---|---|
| agent_v2 | 72 | 29 | 23 | 19 | 11 | 6.027 | 11.9 | 11.75 | ok 65, corrupt 1, missing 6 |
| agent_v3 | 72 | 29 | 17 | 12 | 16 | 5.661 | 11.2 | 11.05 | missing 72 |

Label `d_malformed_edit` needs a trace: it is undetectable for arms/tasks without one.

## T1. Primary label x arm (failed tasks)

| primary | agent_v2 | agent_v3 |
|---|---|---|
| f_stripped_patch | 0 | 0 |
| a_never_edited | 19 | 12 |
| d_malformed_edit | 1 | 0 |
| b_timeout | 6 | 11 |
| c_call_cap | 6 | 9 |
| e_wrong_or_partial_file | 3 | 3 |
| g_wrong_logic | 8 | 8 |
| total | 43 | 43 |

Secondary flags (multi-label, failed tasks):

| flag | agent_v2 | agent_v3 |
|---|---|---|
| f_stripped_patch | 0 | 0 |
| a_never_edited | 19 | 12 |
| d_malformed_edit | 2 | 0 |
| b_timeout | 23 | 17 |
| c_call_cap | 11 | 16 |
| e_wrong_or_partial_file | 11 | 17 |
| g_wrong_logic | 13 | 14 |

## T2. Primary label x repo (agent_v3)

| primary | Textualize/rich | fastapi/fastapi |
|---|---|---|
| f_stripped_patch | 0 | 0 |
| a_never_edited | 9 | 3 |
| d_malformed_edit | 0 | 0 |
| b_timeout | 8 | 3 |
| c_call_cap | 5 | 4 |
| e_wrong_or_partial_file | 2 | 1 |
| g_wrong_logic | 5 | 3 |

## T3. Call of first successful source edit (traces only; resolved / failed)

| first edit at call | agent_v2 | agent_v3 |
|---|---|---|
| <=6 | 6 / 1 | 0 / 0 |
| 7-12 | 13 / 3 | 0 / 0 |
| 13-20 | 6 / 8 | 0 / 0 |
| 21-28 | 0 / 8 | 0 / 0 |
| >28 | 2 / 0 | 0 / 0 |
| never | 0 / 18 | 0 / 0 |
| edited outside edit tools | 0 / 0 | 0 / 0 |
| no trace | 2 / 5 | 29 / 43 |

## T4. Agent wall time quantiles, seconds (CSV)

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| agent_v2: solved | 29 | 157 | 233 | 444 | 487 | 491 |
| agent_v2: failed | 43 | 359 | 483 | 487 | 493 | 581 |
| agent_v2: timed out (any outcome) | 23 | 484 | 486 | 489 | 513 | 581 |
| agent_v2: timed out + failed | 23 | 484 | 486 | 489 | 513 | 581 |
| agent_v3: solved | 29 | 158 | 225 | 376 | 442 | 485 |
| agent_v3: failed | 43 | 297 | 423 | 483 | 485 | 782 |
| agent_v3: timed out (any outcome) | 17 | 481 | 484 | 485 | 496 | 782 |
| agent_v3: timed out + failed | 17 | 481 | 484 | 485 | 496 | 782 |

## T5. Completion-token quantiles (agent_v2, from traces; proxy for thinking tokens)

65 traced tasks. completion_tokens = thinking + visible text + tool arguments.

### per step

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 540 | 63 | 123 | 280 | 644 | 4136 |
| failed | 914 | 57 | 110 | 307 | 730 | 4187 |
| timed out (any outcome) | 399 | 66 | 152 | 378 | 820 | 4187 |
| timed out + failed | 399 | 66 | 152 | 378 | 820 | 4187 |

### per task: largest step

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 27 | 538 | 1203 | 1916 | 3453 | 4136 |
| failed | 38 | 1006 | 1412 | 2646 | 4144 | 4187 |
| timed out (any outcome) | 20 | 1047 | 1410 | 3688 | 4146 | 4187 |
| timed out + failed | 20 | 1047 | 1410 | 3688 | 4146 | 4187 |

### per task: sum

| group | n | p25 | p50 | p75 | p90 | max |
|---|---|---|---|---|---|---|
| solved | 27 | 3120 | 4112 | 9346 | 10486 | 10818 |
| failed | 38 | 5351 | 6542 | 9668 | 10758 | 11179 |
| timed out (any outcome) | 20 | 5251 | 7984 | 9993 | 10729 | 11179 |
| timed out + failed | 20 | 5251 | 7984 | 9993 | 10729 | 11179 |

### mechanical cap simulation (upper bound; ignores behaviour change)

Least-squares step latency = 2.05 s + 39.3 s per 1k completion tokens (1454 steps, concurrency 4).

| cap | solved tasks with a step > cap | such steps | mean s saved/solved task | timed-out tasks with a step > cap | such steps  | mean s saved/timed-out task | mean s saved/all traced |
|---|---|---|---|---|---|---|---|
| 1024 | 15/27 | 31 | 38.7 | 15/20 | 30 | 72.3 | 50.1 |
| 2048 | 6/27 | 9 | 15.2 | 9/20 | 13 | 35.5 | 20.2 |
| 3072 | 5/27 | 6 | 4.3 | 6/20 | 8 | 15.7 | 7.3 |
| 4096 | 2/27 | 2 | 0.1 | 5/20 | 7 | 0.7 | 0.3 |

T5 for `agent_v3`: no traces on disk, not derivable.

## T6. Paired outcomes (72 tasks)

| both | only agent_v2 | only agent_v3 | neither | sign-test p |
|---|---|---|---|---|
| 26 | 3 | 3 | 40 | 1.00 |

only agent_v2: fastapi_5624, rich_3052, rich_4079

only agent_v3: fastapi_9425, rich_3278, rich_3454

