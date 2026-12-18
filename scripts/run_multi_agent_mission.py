#!/usr/bin/env python3
"""Run one abstract D1h/D1 mission. CPU-only; never connects to hardware."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mission_sim.controllers import LLMController, RuleController
from mission_sim.runner import run_episode, save_episode
from mission_sim.scenarios import SCENARIOS, load_scenario


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="split_after_crossing", help=f"JSON path or one of {', '.join(SCENARIOS)}")
    parser.add_argument("--controller", choices=("rule", "single-llm", "multi-llm"), default="rule")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default=None, help="default OPENAI_MODEL or gpt-5.4-mini")
    parser.add_argument("--base-url", default=None, help="Responses API base URL, default https://api.openai.com/v1")
    parser.add_argument("--max-calls", type=int, default=90, help="total request budget across ALL roles")
    parser.add_argument("--api-timeout", type=float, default=45)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", choices=("omit", "none", "low", "medium", "high"), default="low")
    parser.add_argument("--pricing", nargs=3, type=float, metavar=("INPUT", "CACHED", "OUTPUT"), help="optional USD per 1M token rates for estimated cost")
    parser.add_argument("--max-seconds", type=float, default=300)
    parser.add_argument("--max-wall-seconds", type=float, default=900)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--decision-interval", type=float, default=1)
    parser.add_argument("--realtime-factor", type=float, help="sim seconds per wall second; default rule=0 (fast), LLM=1")
    args = parser.parse_args()
    try:
        scenario = load_scenario(args.scenario)
        if args.controller == "rule":
            controller = RuleController()
        else:
            kwargs = {"max_calls": args.max_calls, "timeout": args.api_timeout, "max_output_tokens": args.max_output_tokens,
                      "reasoning_effort": None if args.reasoning_effort == "omit" else args.reasoning_effort}
            if args.pricing:
                kwargs["pricing"] = tuple(args.pricing)
            if args.model:
                kwargs["model"] = args.model
            if args.base_url:
                kwargs["base_url"] = args.base_url
            controller = LLMController(mode=args.controller.split("-")[0], **kwargs)
        is_llm = args.controller != "rule"
        factor = args.realtime_factor if args.realtime_factor is not None else (1.0 if is_llm else 0.0)
        record = run_episode(scenario, controller, seed=args.seed, dt=args.dt,
                             max_seconds=args.max_seconds, decision_interval=args.decision_interval,
                             realtime_factor=factor, asynchronous=is_llm, max_wall_seconds=args.max_wall_seconds)
        output = args.output or ROOT / "outputs" / "multi_agent" / f"{scenario['name']}_{args.controller}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        save_episode(record, output, scenario)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(record["metrics"], ensure_ascii=False, indent=2))
    print(f"Replay: {output.resolve() / 'replay.html'}")
    print(f"Record: {output.resolve() / 'record.json'}")
    return 0 if record["metrics"]["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
