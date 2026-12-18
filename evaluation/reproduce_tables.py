"""Recompute reported aggregates without model calls or a simulator.

Run from the submission root:
    python -m evaluation.reproduce_tables --output-dir results
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODEL_ORDER = ("gpt-6.1-terra", "qwen3.8-flash", "deepseek-flash")
MILESTONE_COLUMNS = (
    "split_exploration", "merged_obstacle_traversal",
    "split_narrow_passage_traversal", "full_mission",
)
API_FIELDS = (
    "requests", "input_tokens", "cached_input_tokens", "output_tokens",
    "incomplete_responses", "incomplete_retries", "incomplete_recoveries",
    "transport_retries", "transport_recoveries",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, label, minimum=0, maximum=None):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             label + " must be a number, not a missing value")
    _require(math.isfinite(value) and value >= minimum, label + " is invalid")
    _require(maximum is None or value <= maximum, label + " exceeds its range")
    return value


def mission_milestones(trial):
    """Require preceding milestones and two distinct corner actors."""
    events = trial["milestones"]
    names = {event["milestone"] for event in events}
    stages = {event.get("stage_id") for event in events
              if event["milestone"] == "stage_completed"}
    corner_actors = {event.get("actor") for event in events
                     if event["milestone"] == "module_corner_passed"}
    exploration = {"initial_split_verified", "initial_mapping_qualified"} <= names
    obstacle = exploration and "initial_redock_verified" in names and "platform_reached" in stages
    passage = obstacle and "corridor_split_completed" in names and {"A", "B"} <= corner_actors
    complete = (passage and trial["mission_complete"]
                and {"exit_redock_verified", "destination_room_entered"} <= names
                and "terminal_room_observed" in stages)
    return dict(zip(MILESTONE_COLUMNS, (exploration, obstacle, passage, complete)))


def load_records(data_dir=DEFAULT_DATA_DIR):
    """Validate the complete nine-trial and ten-pair archived evaluation sets."""
    data_dir = Path(data_dir)
    payload = json.loads((data_dir / "mission_trials.json").read_text(encoding="utf-8"))
    _require(payload["schema_version"] == 1, "unsupported mission schema")
    horizon = _number(payload["horizon_sim_s"], "horizon_sim_s")
    _require(horizon == 1200, "this archived evaluation uses H=1200 simulation seconds")
    trials = payload["trials"]
    _require(len(trials) == 9, "all nine mission trials must be retained")
    _require(len({trial["run_id"] for trial in trials}) == 9, "duplicate run ID")
    _require({trial["model"] for trial in trials} == set(MODEL_ORDER), "unexpected model set")
    for model in MODEL_ORDER:
        group = [trial for trial in trials if trial["model"] == model]
        _require(len(group) == 3 and {trial["seed"] for trial in group} == {0, 1, 2},
                 model + " must retain seeds 0, 1, and 2 exactly once")
    for trial in trials:
        _require(isinstance(trial["mission_complete"], bool), "mission_complete must be boolean")
        _require(trial["tasks_total"] == 3, "mission objective denominator must be three")
        _number(trial["tasks_completed"], "tasks_completed", maximum=3)
        stop = _number(trial["stop_time_sim_s"], "stop_time_sim_s", maximum=horizon)
        for event in trial["milestones"]:
            _number(event["time"], "milestone time", maximum=stop)
        for field in ("split_successes", "dock_successes"):
            _number(trial[field], field)
        api = trial["api"]
        for field in API_FIELDS:
            _require(isinstance(api[field], int) and not isinstance(api[field], bool)
                     and api[field] >= 0, field + " must be a nonnegative integer")
        _require(api["cached_input_tokens"] <= api["input_tokens"],
                 "cached input is a subset of input tokens")
        _require(api["incomplete_recoveries"] <= api["incomplete_retries"],
                 "output recoveries cannot exceed retries")
        _require(api["transport_recoveries"] <= api["transport_retries"],
                 "transport recoveries cannot exceed retries")
        _require(mission_milestones(trial)["full_mission"] == trial["mission_complete"],
                 "full mission flag is inconsistent with verified milestones")
        _require((trial["tasks_completed"] == 3) == trial["mission_complete"],
                 "objective completion is inconsistent with mission completion")
    with (data_dir / "paired_exploration.csv").open(newline="", encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))
    _require(len(pairs) == 10 and len({row["case_id"] for row in pairs}) == 10,
             "all ten unique paired conditions must be retained")
    _require({int(row["display_group"]) for row in pairs} == set(range(1, 11)),
             "paired condition indices must be 1 through 10")
    for row in pairs:
        for field in ("display_group", "seed"):
            row[field] = int(row[field])
        for prefix in ("combined", "split"):
            for suffix in ("initial_pct", "C120_pct"):
                key = prefix + "_" + suffix
                row[key] = _number(float(row[key]), key, maximum=100)
            key = prefix + "_T80_s"
            row[key] = None if row[key] == "" else _number(float(row[key]), key, maximum=120)
            key = prefix + "_skill_failure_events"
            row[key] = int(row[key])
            _number(row[key], key)
    return trials, pairs, horizon


def horizon_penalized_time(trial, horizon):
    """Incomplete episodes receive H even when their recorded stop time is earlier."""
    return trial["stop_time_sim_s"] if trial["mission_complete"] else horizon


def aggregate(trials, pairs, horizon):
    main_rows, audit_rows, run_rows = [], [], []
    for trial in trials:
        flags = mission_milestones(trial)
        run_rows.append({
            "run_id": trial["run_id"], "model": trial["model"], "seed": trial["seed"],
            "tasks": str(trial["tasks_completed"]) + "/3",
            "mission_complete": trial["mission_complete"],
            "stop_time_sim_s": trial["stop_time_sim_s"],
            "T_H_sim_s": horizon_penalized_time(trial, horizon),
            "api_requests": trial["api"]["requests"],
            "split_successes": trial["split_successes"], "dock_successes": trial["dock_successes"],
            "stop_reason": trial["stop_reason"], **flags,
        })
    for model in MODEL_ORDER:
        group = [trial for trial in trials if trial["model"] == model]
        count = len(group)
        flags = [mission_milestones(trial) for trial in group]
        main_rows.append({
            "model": model, "run_count": count,
            **{column: str(sum(row[column] for row in flags)) + "/" + str(count)
               for column in MILESTONE_COLUMNS},
            "mean_T_H_sim_s": mean(horizon_penalized_time(trial, horizon) for trial in group),
            "mean_api_requests": mean(trial["api"]["requests"] for trial in group),
            "mean_input_M_tokens": mean(trial["api"]["input_tokens"] for trial in group) / 1_000_000,
            "mean_output_k_tokens": mean(trial["api"]["output_tokens"] for trial in group) / 1_000,
        })
        totals = {field + "_total": sum(trial["api"][field] for trial in group)
                  for field in API_FIELDS}
        success_times = [trial["stop_time_sim_s"] for trial in group if trial["mission_complete"]]
        audit_rows.append({
            "model": model, "run_count": count, **totals,
            "total_tokens": totals["input_tokens_total"] + totals["output_tokens_total"],
            "successful_run_count": len(success_times),
            "mean_successful_time_sim_s": mean(success_times) if success_times else None,
        })
    exploration_rows = []
    paired_rows = []
    for prefix, label in (("combined", "Merged AB"), ("split", "Split A/B")):
        reached = sum(row[prefix + "_T80_s"] is not None for row in pairs)
        exploration_rows.append({
            "embodiment": label, "episode_count": len(pairs),
            "mean_initial_coverage_pct": mean(row[prefix + "_initial_pct"] for row in pairs),
            "mean_final_coverage_pct": mean(row[prefix + "_C120_pct"] for row in pairs),
            "mean_new_coverage_pp": mean(row[prefix + "_C120_pct"] - row[prefix + "_initial_pct"]
                                         for row in pairs),
            "reaching_80_percent": str(reached) + "/" + str(len(pairs)),
            "skill_failure_events_total": sum(row[prefix + "_skill_failure_events"] for row in pairs),
        })
    for pair in pairs:
        paired_rows.append({
            **pair,
            "combined_gain_pp": pair["combined_C120_pct"] - pair["combined_initial_pct"],
            "split_gain_pp": pair["split_C120_pct"] - pair["split_initial_pct"],
            "C120_difference_pp": pair["split_C120_pct"] - pair["combined_C120_pct"],
        })
        paired_rows[-1]["gain_difference_pp"] = (paired_rows[-1]["split_gain_pp"]
                                                   - paired_rows[-1]["combined_gain_pp"])
    return {
        "metadata": {
            "scope": "offline aggregate reproduction from archived primary records",
            "horizon_sim_s": horizon, "mission_trial_count": len(trials),
            "trials_per_model": 3, "exploration_paired_conditions": len(pairs),
            "exploration_episodes": 2 * len(pairs), "exploration_window_sim_s": 120,
            "time_unit": "simulation seconds", "coverage_unit": "percent",
            "coverage_gain_unit": "percentage points", "M_tokens": 1_000_000, "k_tokens": 1_000,
            "denominator": "all three mission runs per model, including incomplete runs",
            "incomplete_time_rule": "T_H = 1200 for every incomplete mission",
            "request_and_token_scope": "coordinator, worker, and retry attempts included",
            "token_rule": "total = input + output; cached input is a subset of input",
            "T80_missing_rule": "null means the 80 percent target was not reached within 120 seconds",
        },
        "main_results": main_rows, "exploration_results": exploration_rows,
        "mission_runs": run_rows, "inference_audit": audit_rows,
        "paired_exploration": paired_rows,
    }


def _display_value(key, value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return format(value, ".3f" if key == "mean_input_M_tokens" else ".2f")
    return value


def write_tables(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for table in ("main_results", "exploration_results", "mission_runs",
                  "inference_audit", "paired_exploration"):
        rows = results[table]
        (output_dir / (table + ".json")).write_text(
            json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (output_dir / (table + ".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows({key: _display_value(key, value) for key, value in row.items()}
                             for row in rows)
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="directory for recomputed CSV and JSON tables")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="archived input directory (defaults to the bundled data directory)")
    args = parser.parse_args(argv)
    try:
        results = aggregate(*load_records(args.data_dir))
        write_tables(results, args.output_dir)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, "Evaluation failed: " + str(error) + "\n")
    print("Recomputed 9 mission runs and 10 paired exploration conditions.")
    print("Wrote five CSV tables, five JSON tables, and results.json to " + str(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
