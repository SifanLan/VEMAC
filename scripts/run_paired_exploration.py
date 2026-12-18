#!/usr/bin/env python3
"""Plan or run the ten archived paired-deployment exploration conditions.

The default prints a plan without importing IsaacLab or creating an output
directory. Add --run to execute the paired simulator runner sequentially.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "paired_deployments.json"


def load_conditions(config_path):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if config["schema_version"] != 1:
        raise ValueError("unsupported deployment configuration schema")
    conditions = config["conditions"]
    if len(conditions) != 10 or {row["condition"] for row in conditions} != set(range(1, 11)):
        raise ValueError("the configuration must retain all ten distinct conditions")
    metrics_path = Path(config["paired_metrics"]["path"])
    if metrics_path.is_absolute() or ".." in metrics_path.parts:
        raise ValueError("paired metric provenance must use a package-relative path")
    metrics_path = ROOT / metrics_path
    if hashlib.sha256(metrics_path.read_bytes()).hexdigest() != config["paired_metrics"]["sha256"]:
        raise ValueError("bundled paired metrics differ from the deployment provenance")
    with metrics_path.open(newline="", encoding="utf-8") as stream:
        metrics = {int(row["display_group"]): row for row in csv.DictReader(stream)}
    if len(metrics) != 10:
        raise ValueError("all ten paired metric records are required")
    for row in conditions:
        metric = metrics[row["condition"]]
        if (row["case_id"], row["cohort"], row["seed"]) != (
                metric["case_id"], metric["cohort"], int(metric["seed"])):
            raise ValueError("deployment condition does not match its archived CSV record")
        pose = row["center_pose"]
        if len(pose) != 3 or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                     for value in pose):
            raise ValueError("deployment centers must contain finite x, y, and yaw")
        if row["duration_sim_s"] != 120 or row["wall_limit_s"] not in (900, 1800):
            raise ValueError("unexpected archived simulation duration or wall limit")
        source = config["sources"][row["source"]]
        if row["wall_limit_s"] != source["wall_limit_s"]:
            raise ValueError("condition wall limit disagrees with source provenance")
        for key in ("manifest", "archived_runner"):
            path = Path(source[key])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("archival provenance must use relative paths")
        for scenario in row["source_scenarios"].values():
            path = Path(scenario["path"])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("scenario provenance must use relative paths")
    return config, sorted(conditions, key=lambda row: row["condition"])


def build_plan(conditions, output, python, gpu, run):
    episodes = []
    for row in conditions:
        destination = output / ("condition_" + str(row["condition"]).zfill(2))
        # Keep original case parity, which determines the within-pair mode order.
        case_index = int(row["case_id"].removeprefix("case"))
        command = [python, "scripts/run_exploration_comparison.py",
                   "--cases", str(case_index), "--start-pose", *[repr(value) for value in row["center_pose"]],
                   "--seed", str(row["seed"]), "--duration", str(row["duration_sim_s"]),
                   "--wall-limit", str(row["wall_limit_s"]), "--gpu", str(gpu),
                   "--output", os.path.relpath(destination, ROOT)]
        if run:
            command.append("--run")
        episodes.append({
            "condition": row["condition"], "archived_case_id": row["case_id"],
            "cohort": row["cohort"], "seed": row["seed"],
            "center_pose": row["center_pose"], "duration_sim_s": row["duration_sim_s"],
            "wall_limit_s": row["wall_limit_s"], "command": command,
            "output_subdirectory": destination.name,
            "mode_order": ["COMBINED", "SPLIT"] if case_index % 2 == 0 else ["SPLIT", "COMBINED"],
        })
    return {
        "schema_version": 1, "run": run, "condition_count": len(episodes),
        "episode_count": 2 * len(episodes), "gpu": gpu,
        "schedule": "conditions sequential; original case parity determines within-pair mode order",
        "mode_order_note": "The launcher retains each center, seed, duration, wall limit, and within-pair order. Conditions are executed sequentially; the later historical cohort used three case workers.",
        "inference_requests": 0, "conditions": episodes,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", nargs="+", type=int, choices=range(1, 11),
                        help="one or more paper condition numbers; default: all ten")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA_VISIBLE_DEVICES selector")
    parser.add_argument("--python", default=os.environ.get("DDT_ISAAC_PYTHON", sys.executable),
                        help="Python executable in the configured IsaacLab environment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--run", action="store_true", help="execute the plan in IsaacLab")
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    if args.condition and len(set(args.condition)) != len(args.condition):
        parser.error("condition numbers must be distinct")
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error("use a fresh output directory; previous results are preserved")
    try:
        _, conditions = load_conditions(args.config)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.condition:
        selected = set(args.condition)
        conditions = [row for row in conditions if row["condition"] in selected]
    plan = build_plan(conditions, output, args.python, args.gpu, args.run)
    print(json.dumps(plan, indent=2, allow_nan=False), flush=True)
    if not args.run:
        return 0
    output.mkdir(parents=True, exist_ok=False)
    (output / "paired_plan.json").write_text(
        json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    environment = os.environ.copy()
    environment["DDT_ISAAC_PYTHON"] = args.python
    for row in plan["conditions"]:
        try:
            completed = subprocess.run(row["command"], cwd=ROOT, env=environment, check=False)
        except OSError as error:
            print("Paired exploration failed: " + str(error), file=sys.stderr)
            return 1
        if completed.returncode:
            return completed.returncode
        # The archived runner may return zero even when one child episode failed.
        manifest_path = output / row["output_subdirectory"] / "manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            trials = manifest["trials"]
            success = (manifest["status"] == "finished" and len(trials) == 2
                       and all(trial["status"] == "completed" for trial in trials))
        except (OSError, ValueError, KeyError):
            success = False
        if not success:
            print("Condition " + str(row["condition"]) + " did not complete both episodes; inspect "
                  + str(manifest_path), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
