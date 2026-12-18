"""Episode execution and reproducible artifact export.

The decision worker receives a snapshot and cannot mutate World. In LLM mode
the world keeps advancing during network calls; returned commands are checked
against current state and morphology epoch. No automatic rule fallback exists.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time

from .core import World
from .replay import write_replay


def run_episode(scenario: dict, controller, *, seed: int = 0, dt: float = 0.1,
                max_seconds: float = 300, decision_interval: float = 1.0,
                realtime_factor: float = 0.0, frame_interval: float = 0.2,
                asynchronous: bool = False, max_wall_seconds: float = 900) -> dict:
    for name, value in (("dt", dt), ("max_seconds", max_seconds),
                        ("decision_interval", decision_interval), ("frame_interval", frame_interval),
                        ("max_wall_seconds", max_wall_seconds)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(realtime_factor) or realtime_factor < 0 or (asynchronous and realtime_factor == 0):
        raise ValueError("LLM/async runs require realtime_factor > 0 so network latency has a defined simulated duration")
    world = World(scenario, seed=seed)
    frames = [world.observe()]
    started = time.monotonic()
    next_decision = 0.0
    next_frame = frame_interval
    last_observed_event = -1
    decision_count = 0
    pending = None
    stop_reason = "horizon"
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mission-decision") if asynchronous else None

    def apply_decision(decision: dict, observed_at: float) -> None:
        nonlocal decision_count, next_decision
        if not isinstance(decision, dict) or not isinstance(decision.get("commands"), list):
            raise ValueError("controller returned an invalid decision")
        decision_count += 1
        world._emit("decision", reason=decision.get("reason", ""), commands=decision["commands"], observed_at=observed_at)
        for command in decision["commands"]:
            world.submit(command)
        next_decision = world.time + decision_interval

    try:
        while world.time < max_seconds - 1e-9:
            if world.done:
                stop_reason = "completed"
                break
            if time.monotonic() - started >= max_wall_seconds:
                stop_reason = "wall_timeout"
                break
            if pending is not None and pending.done():
                apply_decision(pending.result(), pending_observed_at)
                pending = None
            # Events and idle agents trigger deliberation. Periodic retries allow
            # wait/rejected-command recovery; no calls are spent while all busy.
            obs = world.observe()
            relevant_event = len([e for e in world.events if e["type"] in ("skill_result", "task_released", "edge_blocked", "edge_unblocked")])
            pending_tasks = any(t["status"] == "pending" for t in obs["tasks"])
            idle = any(r["active"] and not r["busy"] for r in obs["robots"].values())
            event_changed = relevant_event != last_observed_event
            if pending is None and pending_tasks and (event_changed or (idle and world.time >= next_decision)):
                last_observed_event = relevant_event
                if asynchronous:
                    pending_observed_at = world.time
                    pending = executor.submit(controller.decide, obs)
                else:
                    apply_decision(controller.decide(obs), world.time)
            step = min(dt, max_seconds - world.time)
            world.tick(step)
            if world.time >= next_frame - 1e-9:
                frames.append(world.observe())
                next_frame = world.time + frame_interval
            if realtime_factor > 0:
                deadline = started + world.time / realtime_factor
                pause = deadline - time.monotonic()
                if pause > 0:
                    time.sleep(min(pause, dt / realtime_factor))
        if world.done:
            stop_reason = "completed"
    except Exception as exc:
        stop_reason = "controller_error"
        # HTTP client errors are sanitized at the transport boundary.
        world._emit("controller_error", error_type=type(exc).__name__, reason=str(exc))
    finally:
        # Pending calls have bounded network timeouts. Never apply a late action
        # after episode termination, but preserve its accounting/transcript.
        if executor is not None:
            if pending is not None:
                pending.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
    if not frames or frames[-1] != world.observe():
        frames.append(world.observe())
    metrics = world.metrics()
    metrics.update(stop_reason=stop_reason, wall_seconds=round(time.monotonic()-started, 6),
                   decisions=decision_count, controller=getattr(controller, "stats", {}).get("controller", type(controller).__name__),
                   llm=dict(getattr(controller, "stats", {})))
    configuration = {"seed": seed, "dt": dt, "max_seconds": max_seconds,
                     "decision_interval": decision_interval, "realtime_factor": realtime_factor,
                     "asynchronous": asynchronous, "frame_interval": frame_interval,
                     "max_wall_seconds": max_wall_seconds}
    digest = hashlib.sha256(json.dumps(scenario, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {
        "schema_version": 1, "scenario": {"name": world.name, "description": scenario.get("description", ""), "graph": frames[0]["graph"]},
        "scenario_sha256": digest, "controller": metrics["controller"], "configuration": configuration,
        "frames": frames, "events": world.events, "metrics": metrics,
        "agent_transcript": getattr(controller, "transcript", []),
    }


def save_episode(record: dict, directory: str | Path, scenario: dict | None = None) -> Path:
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(record["metrics"], ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (directory / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False, allow_nan=False)+"\n" for e in record["events"]), encoding="utf-8")
    if scenario is not None:
        # Evaluator-only file for reproducing the episode. Never given to agents.
        (directory / "episode_config.json").write_text(json.dumps(scenario, ensure_ascii=False, indent=2), encoding="utf-8")
    write_replay(record, directory / "replay.html")
    return directory
