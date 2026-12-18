"""Deterministic hybrid mission simulator, not a contact/locomotion simulator.

Edges are single-occupancy corridors. Nodes represent staging regions with
separate parking bays, not collision points. Locomotion is interpolated along
the roadmap; morphology permissions are scenario assumptions, not measured
robot capabilities. Cancellation/timeout stop navigation at the next node.
"""
from __future__ import annotations

import copy
import heapq
import math
import random
from typing import Any

MODES = {"ANY", "SPLIT", "COMBINED"}
DEFAULT_PARAMETERS = {
    "split_speed": 1.0, "combined_speed": 0.8,
    "dock_duration": 5.0, "split_duration": 3.0,
    "skill_timeout": 180.0, "dock_failure_probability": 0.0,
}


def edge_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))


def route(graph: dict, start: str, target: str, mode: str) -> tuple[list[str], float]:
    """Shortest currently open capability-feasible route, ignoring traffic wait."""
    if start not in graph["nodes"] or target not in graph["nodes"]:
        return [], math.inf
    adjacency = {n: [] for n in graph["nodes"]}
    for edge in graph["edges"]:
        if edge.get("blocked") or edge.get("motion_segment") or edge.get("motion_skill_only") or edge.get("requires", "ANY") not in ("ANY", mode):
            continue
        a, b = edge["a"], edge["b"]
        length = edge.get("length", math.dist(graph["nodes"][a]["xy"], graph["nodes"][b]["xy"]))
        adjacency[a].append((b, length))
        adjacency[b].append((a, length))
    queue = [(0.0, start, [start])]
    best = {start: 0.0}
    while queue:
        distance, node, path = heapq.heappop(queue)
        if distance > best[node]:
            continue
        if node == target:
            return path, distance
        for dest, length in adjacency[node]:
            cost = distance + length
            if cost < best.get(dest, math.inf):
                best[dest] = cost
                heapq.heappush(queue, (cost, dest, path + [dest]))
    return [], math.inf


class World:
    """A single episode. Controllers receive only detached public observations."""

    def __init__(self, scenario: dict, seed: int = 0):
        self._scenario = copy.deepcopy(scenario)
        self.name = scenario.get("name", "unnamed")
        self.seed = seed
        self._rng = random.Random(seed)
        self.graph = copy.deepcopy(scenario["graph"])
        self.parameters = {**DEFAULT_PARAMETERS, **scenario.get("parameters", {})}
        self._validate(scenario)
        self._edges = {edge_key(e["a"], e["b"]): e for e in self.graph["edges"]}
        self.time = 0.0
        self.epoch = 0
        self.mode = "SPLIT"
        self.events: list[dict] = []
        self.jobs: dict[str, dict] = {}
        self._resources: dict[str, str] = {}
        self._corridors: dict[tuple[str, str], str] = {}
        self._recent: list[dict] = []
        self._counter = 0
        self._dock_failures = scenario.get("dock_failures", 0)
        self._hidden_events = sorted(copy.deepcopy(scenario.get("hidden_events", [])), key=lambda e: e["time"])
        self._event_index = 0
        self.robots = {}
        for actor in ("A", "B"):
            node = scenario["robots"][actor]
            self.robots[actor] = {"node": node, "pose": self._pose(node), "active": True, "busy": None}
        self.robots["AB"] = {"node": scenario["robots"]["A"], "pose": self._pose(scenario["robots"]["A"]), "active": False, "busy": None}
        self._tasks = {}
        for original in scenario.get("tasks", []):
            task = {"duration": 3.0, "requires": "ANY", "release": 0.0, "priority": 1.0, **copy.deepcopy(original)}
            task["status"] = "hidden"
            self._tasks[task["id"]] = task
        self._distance = {"A": 0.0, "B": 0.0, "AB": 0.0}
        self._mode_seconds = {m: 0.0 for m in ("SPLIT", "DOCKING", "COMBINED", "SPLITTING")}
        self._release_tasks()
        self._apply_events()

    def _validate(self, scenario: dict) -> None:
        nodes = self.graph["nodes"]
        if not nodes:
            raise ValueError("scenario graph must contain nodes")
        for node in nodes.values():
            if len(node["xy"]) != 2 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in node["xy"]):
                raise ValueError("node xy must contain two finite coordinates")
            node.setdefault("dock", False)
            node.setdefault("split", False)
        seen = set()
        for edge in self.graph["edges"]:
            a, b = edge["a"], edge["b"]
            if a not in nodes or b not in nodes or a == b or edge_key(a, b) in seen:
                raise ValueError("edges must connect distinct existing nodes, without duplicates")
            seen.add(edge_key(a, b))
            edge.setdefault("length", math.dist(nodes[a]["xy"], nodes[b]["xy"]))
            edge.setdefault("requires", "ANY")
            edge.setdefault("blocked", False)
            if not math.isfinite(edge["length"]) or edge["length"] <= 0 or edge["requires"] not in MODES:
                raise ValueError("invalid edge length or capability")
        for actor in ("A", "B"):
            if scenario["robots"][actor] not in nodes:
                raise ValueError("robot initial node does not exist")
        for key in ("split_speed", "combined_speed", "dock_duration", "split_duration", "skill_timeout"):
            value = self.parameters[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        probability = self.parameters["dock_failure_probability"]
        if not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
            raise ValueError("dock_failure_probability must be in [0,1]")
        task_ids = set()
        for task in scenario.get("tasks", []):
            if task["id"] in task_ids or task["node"] not in nodes or task.get("requires", "ANY") not in MODES:
                raise ValueError("invalid task id, node, or capability")
            task_ids.add(task["id"])
            for key, default in (("duration", 3), ("release", 0), ("priority", 1)):
                value = task.get(key, default)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("task durations, releases, priorities must be nonnegative")
        for event in scenario.get("hidden_events", []):
            if event.get("type") not in ("block_edge", "unblock_edge") or tuple(sorted(event.get("edge", []))) not in seen:
                raise ValueError("hidden event must block/unblock an existing edge")
            if not isinstance(event.get("time"), (int, float)) or not math.isfinite(event["time"]) or event["time"] < 0:
                raise ValueError("hidden event time must be nonnegative")

    def _pose(self, node: str) -> list[float]:
        return [*self.graph["nodes"][node]["xy"], 0.0]

    def _emit(self, event_type: str, **fields: Any) -> dict:
        event = {"time": round(self.time, 6), "type": event_type, **fields}
        self.events.append(event)
        return event

    def _release_tasks(self) -> None:
        for task in self._tasks.values():
            if task["status"] == "hidden" and task["release"] <= self.time + 1e-9:
                task["status"] = "pending"
                self._emit("task_released", task_id=task["id"], priority=task["priority"])

    def _apply_events(self) -> None:
        while self._event_index < len(self._hidden_events):
            event = self._hidden_events[self._event_index]
            if event["time"] > self.time + 1e-9:
                break
            self._event_index += 1
            blocked = event["type"] == "block_edge"
            self._edges[edge_key(*event["edge"])]["blocked"] = blocked
            self._emit("edge_blocked" if blocked else "edge_unblocked", edge=event["edge"])

    def observe(self) -> dict:
        """Shared-board protocol: map, ideal poses, released tasks and feedback.

        The upcoming events, unreleased tasks, random state, and forced failure
        count never enter this interface. Baselines use this same observation.
        """
        robots = copy.deepcopy(self.robots)
        for actor in ("A", "B"):
            robots[actor]["busy"] = self._resources.get(actor)
        robots["AB"]["busy"] = self._resources.get("A") if self.mode in ("COMBINED", "SPLITTING") else None
        jobs = []
        for job in self.jobs.values():
            public = {k: copy.deepcopy(job[k]) for k in ("id", "skill", "actor", "started", "timeout", "command", "resources")}
            if job["skill"] == "navigate":
                public.update(progress=min(1.0, job["travelled"] / max(job["length"], 1e-9)), target=job["command"]["target"], waiting=job.get("waiting", False))
            else:
                public["progress"] = min(1.0, job["elapsed"] / max(job["duration"], 1e-9))
            jobs.append(public)
        return {
            "time": round(self.time, 6), "epoch": self.epoch, "mode": self.mode,
            "robots": robots, "graph": copy.deepcopy(self.graph),
            "tasks": [copy.deepcopy(t) for t in self._tasks.values() if t["status"] != "hidden"],
            "active_jobs": jobs, "recent_results": copy.deepcopy(self._recent[-16:]),
            "parameters": copy.deepcopy(self.parameters),
            "observation_protocol": "shared_board_known_map_ideal_pose_released_tasks",
        }

    snapshot = observe

    @property
    def done(self) -> bool:
        return all(t["status"] == "done" for t in self._tasks.values()) and not self.jobs

    def _reject(self, command: Any, reason: str) -> dict:
        result = {"accepted": False, "reason": reason}
        event = self._emit("command_rejected", command=copy.deepcopy(command), **result)
        self._recent.append(event)
        return result

    def submit(self, command: dict) -> dict:
        """Check feasibility only. This method never selects a task or a mode."""
        if not isinstance(command, dict):
            return self._reject(command, "INVALID_COMMAND")
        skill, actor = command.get("skill"), command.get("actor")
        if command.get("expected_epoch", self.epoch) != self.epoch:
            return self._reject(command, "STALE_EPOCH")
        if skill == "wait":
            return {"accepted": True, "reason": "WAIT"}
        if skill == "cancel":
            job_id = command.get("job_id")
            job = self.jobs.get(job_id) if isinstance(job_id, str) else None
            if not job:
                return self._reject(command, "UNKNOWN_JOB")
            if job["skill"] == "navigate" and job.get("edge_progress", 0) > 0:
                job["stop_reason"] = "CANCELLED"
                self._emit("cancel_requested", job_id=job_id, reason="STOP_AT_NEXT_NODE")
            else:
                self._finish(job, "CANCELLED", "CANCELLED")
            return {"accepted": True, "reason": "CANCEL_REQUESTED", "job_id": job_id}
        if skill not in ("navigate", "inspect", "dock", "split"):
            return self._reject(command, "UNKNOWN_SKILL")
        timeout = command.get("timeout")
        if timeout is None:
            timeout = self.parameters["skill_timeout"]
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            return self._reject(command, "INVALID_TIMEOUT")
        if skill == "dock":
            if actor != "team" or self.mode != "SPLIT":
                return self._reject(command, "DOCK_REQUIRES_SPLIT_TEAM")
            resources = ["A", "B"]
            node = self.robots["A"]["node"]
            if node != self.robots["B"]["node"] or not self.graph["nodes"][node]["dock"]:
                return self._reject(command, "RENDEZVOUS_REQUIRED")
        elif skill == "split":
            if actor != "AB" or self.mode != "COMBINED":
                return self._reject(command, "SPLIT_REQUIRES_AB")
            resources = ["A", "B"]
            if not self.graph["nodes"][self.robots["AB"]["node"]]["split"]:
                return self._reject(command, "SPLIT_CLEARANCE_REQUIRED")
        else:
            legal = ("A", "B") if self.mode == "SPLIT" else ("AB",) if self.mode == "COMBINED" else ()
            if actor not in legal:
                return self._reject(command, "INACTIVE_ACTOR")
            resources = ["A", "B"] if actor == "AB" else [actor]
        if any(r in self._resources for r in resources):
            return self._reject(command, "RESOURCE_BUSY")
        extra = {}
        if skill == "navigate":
            target = command.get("target")
            if not isinstance(target, str) or target not in self.graph["nodes"]:
                return self._reject(command, "UNKNOWN_TARGET")
            path, length = route(self.graph, self.robots[actor]["node"], target, self.mode)
            if not path:
                return self._reject(command, "NO_FEASIBLE_ROUTE")
            extra = {"path": path, "length": length, "index": 0, "edge_progress": 0.0, "travelled": 0.0, "waiting": False}
        if skill == "inspect":
            task_id = command.get("task_id")
            task = self._tasks.get(task_id) if isinstance(task_id, str) else None
            if task is None or task["status"] == "hidden":
                return self._reject(command, "UNKNOWN_TASK")
            if task["status"] != "pending":
                return self._reject(command, "TASK_UNAVAILABLE")
            if task["node"] != self.robots[actor]["node"]:
                return self._reject(command, "NOT_AT_TASK")
            if task["requires"] not in ("ANY", self.mode):
                return self._reject(command, "TASK_CAPABILITY_MISMATCH")
            extra["duration"] = task["duration"]
        self._counter += 1
        job_id = f"job_{self._counter:04d}"
        job = {"id": job_id, "skill": skill, "actor": actor, "command": copy.deepcopy(command),
               "resources": resources, "started": self.time, "timeout": timeout, "elapsed": 0.0, **extra}
        if skill == "dock":
            job["duration"] = self.parameters["dock_duration"]
            self.mode = "DOCKING"
        elif skill == "split":
            job["duration"] = self.parameters["split_duration"]
            self.mode = "SPLITTING"
        elif skill == "inspect":
            self._tasks[command["task_id"]]["status"] = "active"
        for resource in resources:
            self._resources[resource] = job_id
        self.jobs[job_id] = job
        self._emit("skill_started", job_id=job_id, skill=skill, actor=actor, command=copy.deepcopy(command))
        return {"accepted": True, "reason": "STARTED", "job_id": job_id}

    def _finish(self, job: dict, status: str, reason: str) -> None:
        skill, actor = job["skill"], job["actor"]
        success = status == "SUCCEEDED"
        if skill == "dock":
            self.mode = "COMBINED" if success else "SPLIT"
            if success:
                self.epoch += 1
                self.robots["AB"].update(node=self.robots["A"]["node"], pose=list(self.robots["A"]["pose"]))
        elif skill == "split":
            self.mode = "SPLIT" if success else "COMBINED"
            if success:
                self.epoch += 1
                for robot in ("A", "B"):
                    self.robots[robot].update(node=self.robots["AB"]["node"], pose=list(self.robots["AB"]["pose"]))
        elif skill == "inspect":
            task = self._tasks[job["command"]["task_id"]]
            task["status"] = "done" if success else "pending"
            if success:
                task["completed_at"] = round(self.time, 6)
                task["completed_by"] = actor
        for robot in ("A", "B"):
            self.robots[robot]["active"] = self.mode in ("SPLIT", "DOCKING")
        self.robots["AB"]["active"] = self.mode in ("COMBINED", "SPLITTING")
        self._resources = {r: j for r, j in self._resources.items() if j != job["id"]}
        self._corridors = {e: j for e, j in self._corridors.items() if j != job["id"]}
        self.jobs.pop(job["id"], None)
        event = self._emit("skill_result", job_id=job["id"], skill=skill, actor=actor,
                           status=status, reason=reason, duration=round(self.time-job["started"], 6), epoch=self.epoch)
        self._recent.append(event)

    def _move(self, job: dict, dt: float) -> None:
        path = job["path"]
        actor = job["actor"]
        speed = self.parameters["combined_speed" if actor == "AB" else "split_speed"]
        remaining = speed * dt
        while job["index"] < len(path) - 1:
            a, b = path[job["index"]:job["index"]+2]
            key = edge_key(a, b)
            edge = self._edges[key]
            if job["edge_progress"] == 0:
                if job.get("stop_reason"):
                    self._finish(job, job["stop_reason"], job["stop_reason"])
                    return
                if edge["blocked"]:
                    self._finish(job, "FAILED", "ROUTE_BLOCKED")
                    return
                if key in self._corridors and self._corridors[key] != job["id"]:
                    job["waiting"] = True
                    return
                self._corridors[key] = job["id"]
                job["waiting"] = False
            distance = min(remaining, edge["length"] - job["edge_progress"])
            job["edge_progress"] += distance
            job["travelled"] += distance
            self._distance[actor] += distance
            remaining -= distance
            fraction = min(1.0, job["edge_progress"] / edge["length"])
            x0, y0 = self.graph["nodes"][a]["xy"]
            x1, y1 = self.graph["nodes"][b]["xy"]
            self.robots[actor]["pose"] = [x0 + (x1-x0)*fraction, y0 + (y1-y0)*fraction, math.atan2(y1-y0, x1-x0)]
            if job["edge_progress"] < edge["length"] - 1e-9:
                return
            self.robots[actor]["node"] = b
            job["index"] += 1
            job["edge_progress"] = 0.0
            self._corridors.pop(key, None)
            if job.get("stop_reason"):
                self._finish(job, job["stop_reason"], job["stop_reason"])
                return
            if remaining <= 1e-9:
                break
        if job["index"] == len(path) - 1:
            self._finish(job, "SUCCEEDED", "ARRIVED")

    def tick(self, dt: float = 0.1) -> None:
        if not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        # Substeps limit integration and event timing error to <= 0.1 simulated s.
        steps = max(1, math.ceil(dt / 0.1 - 1e-9))
        step = dt / steps
        for _ in range(steps):
            self._mode_seconds[self.mode] += step
            self.time = round(self.time + step, 10)
            self._release_tasks()
            self._apply_events()
            for job in list(self.jobs.values()):
                job["elapsed"] += step
                expired = self.time-job["started"] >= job["timeout"] - 1e-9
                if expired:
                    if job["skill"] == "navigate" and job["edge_progress"] > 0:
                        job.setdefault("stop_reason", "TIMEOUT")
                    else:
                        self._finish(job, "TIMEOUT", "TIMEOUT")
                        continue
                if job["skill"] == "navigate":
                    self._move(job, step)
                elif job["elapsed"] >= job["duration"] - 1e-9:
                    if job["skill"] == "dock":
                        failed = self._dock_failures > 0 or self._rng.random() < self.parameters["dock_failure_probability"]
                        if self._dock_failures > 0:
                            self._dock_failures -= 1
                        if failed:
                            self._finish(job, "FAILED", "LOCK_NOT_CONFIRMED")
                            continue
                    self._finish(job, "SUCCEEDED", "COMPLETED")
            self.assert_invariants()

    def assert_invariants(self) -> None:
        for job_id in self._resources.values():
            assert job_id in self.jobs, "orphan resource lock"
        for job in self.jobs.values():
            assert all(self._resources.get(r) == job["id"] for r in job["resources"]), "lost resource ownership"
        for owner in self._corridors.values():
            assert owner in self.jobs, "orphan corridor reservation"
        if self.mode in ("COMBINED", "SPLITTING"):
            assert self.robots["AB"]["active"] and not any(self.robots[a]["active"] for a in ("A", "B"))
            assert not any(j["actor"] in ("A", "B") for j in self.jobs.values())
        if self.mode == "DOCKING":
            assert self._resources.get("A") == self._resources.get("B") and "A" in self._resources

    def metrics(self) -> dict:
        results = [e for e in self.events if e["type"] == "skill_result"]
        done = [t for t in self._tasks.values() if t["status"] == "done"]
        weight = sum(t["priority"] for t in done)
        return {
            "scenario": self.name, "seed": self.seed, "success": self.done,
            "sim_seconds": round(self.time, 6), "tasks_completed": len(done), "tasks_total": len(self._tasks),
            "weighted_flow_time_completed": round(sum(t["priority"]*(t["completed_at"]-t["release"]) for t in done)/weight, 6) if weight else None,
            "distance_by_actor": {k: round(v, 6) for k, v in self._distance.items()},
            "mode_seconds": {k: round(v, 6) for k, v in self._mode_seconds.items()},
            "dock_successes": sum(e["skill"] == "dock" and e["status"] == "SUCCEEDED" for e in results),
            "split_successes": sum(e["skill"] == "split" and e["status"] == "SUCCEEDED" for e in results),
            "skill_failures": sum(e["status"] == "FAILED" for e in results),
            "skill_timeouts": sum(e["status"] == "TIMEOUT" for e in results),
            "skill_cancellations": sum(e["status"] == "CANCELLED" for e in results),
            "rejected_commands": sum(e["type"] == "command_rejected" for e in self.events),
            "fidelity": "roadmap_kinematics_and_abstract_skills",
        }
