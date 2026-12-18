#!/usr/bin/env python3
"""Prepare or explicitly execute one paper-protocol Isaac mission."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def literal_values(path):
    """Read assignments without shell evaluation or interpolation."""
    values = {}
    if path is None:
        return values
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*", line)
        if match:
            value = match[2]
            if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[match[1]] = value
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("gpt", "qwen", "deepseek"), default="gpt")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--python", default=sys.executable, help="Python in the Isaac environment")
    parser.add_argument("--env-file", type=Path, help="Optional local credential assignments; never copied")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", help="Explicit model override for a fresh episode")
    parser.add_argument("--run", action="store_true", help="Start Isaac and billable model requests")
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    config = json.loads((ROOT/"configs/paper_protocol.json").read_text())
    profile = config["providers"][args.provider]
    model = args.model or profile["model"]
    output = args.output or Path(f"outputs/{args.provider}_seed{args.seed}")
    if not output.is_absolute():
        output = ROOT/output
    command = [args.python, str(ROOT/"scripts/run_multi_agent_isaac.py"),
               "--scenario", config["protocol"]["scene"], "--seed", str(args.seed),
               "--output", str(output), "--model", model,
               "--base-url", profile["base_url"], "--api-key-env", profile["api_key_env"],
               *config["runner_args"]]
    print(json.dumps({"mode": "execute" if args.run else "prepare_only", "provider": args.provider,
                      "model": model, "seed": args.seed,
                      "shared_request_limit": config["protocol"]["max_calls_per_episode"],
                      "output": str(output)}, indent=2), flush=True)
    print(shlex.join(command), flush=True)
    if not args.run:
        return 0
    if output.exists():
        parser.error("Use a fresh --output directory to preserve previous results")
    environment = dict(os.environ)
    values = literal_values(args.env_file)
    key_name = profile["api_key_env"]
    key = environment.get(key_name) or values.get(key_name)
    if not key or any(c.isspace() for c in key):
        parser.error(f"Set {key_name} in the environment or --env-file")
    # Pass only the selected provider's credential to the experiment.
    for name in ("OPENAI_API_KEY", "OPENAI_API_KEY_NEW", "QWEN_API_KEY", "DASHSCOPE_API_KEY", "DEEPSEEK_API_KEY"):
        environment.pop(name, None)
    environment[key_name] = key
    environment.update(CUDA_VISIBLE_DEVICES=str(args.gpu), DDT_LLM_HTTP_TRANSPORT="httpx",
                       PYTHONUNBUFFERED="1")
    if not (ROOT/"assets/models/grounding-dino-tiny/model.safetensors").is_file():
        parser.error("Prepare the pinned local detector first; see docs/INSTALLATION.md")
    try:
        return subprocess.run(command, cwd=ROOT, env=environment,
                              timeout=config["protocol"]["outer_timeout_seconds"]).returncode
    except subprocess.TimeoutExpired:
        print("Episode reached the outer wall-clock limit.", file=sys.stderr)
        return 124


if __name__ == "__main__":
    raise SystemExit(main())
