"""Shared places to navigate to, independent of exploration information gain.

Registration records a task request, actual robot visit or measured free-space
cell. Each offer still requires the runtime's ordinary observed-map planner.
No scenario geometry, object catalogue or authored exit location enters here.
"""
from __future__ import annotations

import copy
import math


class NavigationGoalRegistry:
    """Small shared goal memory; candidate authority is renewed separately."""

    def __init__(self):
        self._goals = {}
        self.revision = 0

    def register(self, goal_id, *, pose, source, epoch, observed_at,
                 actors=("A", "B", "AB"), evidence_ids=(), source_actor=None, task_id=None,
                 historical_observation=False, planning_epoch=None, planning_generation=None):
        if not isinstance(goal_id, str) or not goal_id:
            raise ValueError("Navigation goal id is required")
        if (not isinstance(pose, (list, tuple)) or len(pose) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not math.isfinite(v) for v in pose)):
            raise ValueError("Navigation goals require a finite map x/y/yaw pose")
        if source not in ("task_request", "observed_place", "verified_exit", "observed_free_space_place"):
            raise ValueError("Navigation goal source must be a task request or an observed place")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Navigation goal observation epoch must be nonnegative")
        if not isinstance(historical_observation,bool) or (historical_observation and source=="task_request"):
            raise ValueError("Historical observation flag requires an observed place")
        if (isinstance(observed_at, bool) or not isinstance(observed_at, (int, float))
                or not math.isfinite(observed_at) or (observed_at < 0 and not historical_observation)):
            raise ValueError("Navigation goal observation time must be finite and nonnegative")
        for value in (planning_epoch,planning_generation):
            if value is not None and (isinstance(value,bool) or not isinstance(value,int) or value<0):
                raise ValueError("Navigation goal planning epoch/generation must be nonnegative integers")
        if (not isinstance(actors, (list, tuple)) or not actors
                or any(a not in ("A", "B", "AB") for a in actors)):
            raise ValueError("Navigation goal actors must name physical runtime actors")
        if (not isinstance(evidence_ids, (list, tuple))
                or any(not isinstance(v, str) or not v for v in evidence_ids)):
            raise ValueError("Navigation goal evidence ids must be nonempty strings")
        if source == "task_request":
            if not isinstance(task_id, str) or not task_id:
                raise ValueError("A task navigation goal must identify its task")
        elif not evidence_ids or source_actor not in ("A", "B", "AB"):
            raise ValueError("An observed place needs acquisition evidence and its source actor")
        row = {"goal_id": goal_id, "pose": list(map(float, pose)), "frame": "map",
               "source": source, "source_actor": source_actor, "task_id": task_id,
               "actors": sorted(set(actors)), "evidence_ids": sorted(set(evidence_ids)),
               "observation_epoch": epoch, "observed_at": float(observed_at)}
        if historical_observation:
            row["historical_observation"]=True
        if planning_epoch is not None:
            row["planning_epoch"]=planning_epoch
        if planning_generation is not None:
            row["planning_generation"]=planning_generation
        old = self._goals.get(goal_id)
        if old and all(old.get(key) == value for key, value in row.items()):
            return copy.deepcopy(old)
        # A free-space cell's supporting acquisition can refresh while an
        # asynchronous decision holds its unchanged geometric offer. Only this
        # source separates citation revision from execution-binding version.
        # Other goal sources retain their original any-change versioning.
        same_free_binding = (old and source == "observed_free_space_place"
            and all(old.get(key) == row.get(key) for key in (
                "goal_id", "pose", "frame", "source", "task_id", "actors",
                "observation_epoch", "historical_observation", "planning_epoch", "planning_generation")))
        self.revision += 1
        row["version"] = old["version"] if same_free_binding else self.revision
        self._goals[goal_id] = row
        return copy.deepcopy(row)

    def get(self, goal_id):
        return copy.deepcopy(self._goals.get(goal_id))

    def remove(self, goal_id):
        if goal_id in self._goals:
            del self._goals[goal_id]
            self.revision += 1
            return True
        return False

    def for_actor(self, actor):
        return [copy.deepcopy(row) for _, row in sorted(self._goals.items()) if actor in row["actors"]]

    def snapshot(self):
        return {"revision": self.revision,
                "goals": [copy.deepcopy(row) for _, row in sorted(self._goals.items())],
                "scope": "shared map places; a registered goal does not authorize a route"}


def navigation_plan_assessment(plan):
    """Keep a bounded planning failure separate from physical impossibility."""
    raw = plan.get("status", "unknown")
    status = raw if raw in ("clear", "blocked", "unknown") else "search_failure"
    return {"status": status, "planner_status": raw,
            "reason": plan.get("reason", "OBSERVED_ROUTE_NOT_ESTABLISHED"),
            "map_revision": plan.get("map_revision"),
            "scope": ("current observed map, source, destination and peer clearance; "
                      "search_failure means this planner found no route in its search budget"),
            "physical_impossibility_claim": False}
