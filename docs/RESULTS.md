# Offline table reproduction

From the submission root, run:

```bash
python -m evaluation.reproduce_tables --output-dir results
python -m unittest discover -s tests -p 'test_evaluation.py' -v
```

The evaluator uses the Python standard library. It reads the two bundled primary-record files in `data/`, performs no network requests, and requires no API key, GPU, simulator, or model weights. An optional `--data-dir` argument selects a copy of the records for inspection. This command recomputes aggregates from archived measurements; it does not rerun the experiments.

Every output table is written as CSV and JSON: `main_results`, `exploration_results`, `mission_runs`, `inference_audit`, and `paired_exploration`. `results.json` contains all five tables and the metric definitions. CSV values use paper display precision, with three decimal places for millions of input tokens and two decimal places for other noninteger values. JSON retains the computed numeric precision. Aggregate values are computed before rounding.

## Mission results

| Backbone | Split exploration | Merged obstacle traversal | Split narrow-passage traversal | Full mission | Mean T_H (sim. s) | Mean API requests | Mean input (M tokens) | Mean output (k tokens) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| gpt-6.1-terra | 3/3 | 3/3 | 2/3 | 2/3 | 744.52 | 64.67 | 1.246 | 5.27 |
| qwen3.8-flash | 3/3 | 3/3 | 2/3 | 1/3 | 1091.81 | 105.67 | 2.320 | 85.71 |
| deepseek-flash | 3/3 | 3/3 | 2/3 | 2/3 | 844.33 | 74.33 | 1.651 | 25.88 |

Each denominator is all three planned runs for that backbone. All means in the main table include these three runs, including incomplete runs. For a completed mission, T_H is its measured simulation completion time. For every incomplete mission, T_H = H = 1200 simulation seconds, even when execution stops earlier. In particular, Qwen seed 2 stops at 891.68 simulation seconds after exhausting its shared request budget, but contributes 1200 seconds to the penalized mean. Successful-run-only means are separately labeled in `inference_audit.json`: 516.78 seconds (GPT, n=2), 875.44 seconds (Qwen, n=1), and 666.49 seconds (DeepSeek, n=2).

The four milestone columns require recorded split and qualified exploration; initial reassembly and completed platform ascent; a recorded corridor split and verified corner passage by both distinct actors A and B; and final reassembly, destination entry, and completed in-room observation. Later milestones require the preceding milestones. The three mission objectives group these events as shared mapping with initial reassembly, platform ascent, and terminal observation; their per-run counts appear in `mission_runs`.

Requests and tokens cover coordinator and worker calls, including retries, over each whole run. M means 1,000,000 tokens; k means 1,000 tokens. Total tokens equal input plus output; cached input is already a subset of input and is never added again. Across all nine runs there are 734 requests, 15,652,253 input tokens, and 350,550 output tokens. Qwen's output-limit retries are 9, 1, and 4 for seeds 0, 1, and 2; all 14 recoveries are recorded. GPT seed 1 records three transport retries and three transport recoveries. Retry counters describe attempts already included in request/token usage; they are not added to those usage totals.

## Paired exploration results

| Metric | Merged AB | Split A/B |
| --- | ---: | ---: |
| Mean final coverage at 120 sim. s (%) | 71.24 | 83.92 |
| Mean new coverage (percentage points) | 50.78 | 61.56 |
| Reaching 80% coverage within 120 sim. s | 4/10 | 9/10 |

All ten paired conditions, or twenty primary episodes, contribute. Coverage is a percentage of the fixed free-floor evaluation region. New coverage is C(120) minus C(0), in percentage points, calculated separately for each episode before averaging. Target attainment uses the recorded first 80% crossing time. Missing crossing times are unreached episodes and remain in the denominator. The mean final-coverage difference is 12.67 percentage points before display rounding, and split coverage is higher in nine of ten conditions. The per-condition CSV/JSON output retains the unrounded evidence in JSON and recomputes gains and differences.

These tables connect the continuous mission's verified milestones with its inference usage, and quantify the exploration benefit of independent deployment under the shared frontier controller.
