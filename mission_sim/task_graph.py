"""Validated task dependencies projected from authoritative runtime states.

This module never commits task completion. A snapshot is a detached projection,
not another task store. Resource and evidence requirements remain separate from
precedence readiness and must be checked by the physical executor.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping


def task_dependency_ids(task):
    """Normalize the original ``after`` field and its explicit DAG alias."""
    for field in ("after", "depends_on"):
        values = task.get(field, [])
        if (not isinstance(values, (list, tuple)) or any(not isinstance(item, str) or not item for item in values)
                or len(set(values)) != len(values)):
            raise ValueError("Task dependencies must contain unique task ids")
    if "after" in task and "depends_on" in task and set(task["after"]) != set(task["depends_on"]):
        raise ValueError("Conflicting after and depends_on task dependencies")
    return list(task.get("after", task.get("depends_on", [])))


def _rows(tasks):
    if isinstance(tasks, Mapping):
        rows = list(tasks.values())
        if any(not isinstance(row, Mapping) or key != row.get("id") for key, row in tasks.items()):
            raise ValueError("Task mapping keys must match task ids")
    elif isinstance(tasks, (list, tuple)):
        rows = list(tasks)
    else:
        raise ValueError("Tasks must be a list or id-to-task mapping")
    result = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("Every task requires a nonempty id")
        if row["id"] in result:
            raise ValueError("Duplicate task id: " + row["id"])
        task_dependency_ids(row)
        for field in ("resource_requirements", "evidence_requirements", "required_capabilities"):
            if not isinstance(row.get(field, []), (list, tuple)):
                raise ValueError(f"Task {field} must be a list")
        release = row.get("released_at", row.get("release", 0.))
        if (not isinstance(release, (int, float)) or isinstance(release, bool)
                or not math.isfinite(release) or release < 0):
            raise ValueError("Task release must be finite and nonnegative")
        result[row["id"]] = row
    return result


def validate_task_graph(tasks, *, allow_external_dependencies=False):
    """Return deterministic topological order, rejecting duplicate/missing/cyclic ids."""
    rows = _rows(tasks)
    indegree, successors = {key: 0 for key in rows}, {key: [] for key in rows}
    for key, row in rows.items():
        for dependency in task_dependency_ids(row):
            if dependency not in rows:
                if not allow_external_dependencies:
                    raise ValueError(f"Unknown dependency {dependency} of {key}")
                continue
            indegree[key] += 1
            successors[dependency].append(key)
    ready = [key for key in rows if indegree[key] == 0]
    order = []
    for key in ready:
        order.append(key)
        for child in successors[key]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if len(order) != len(rows):
        raise ValueError("Task dependency graph contains a cycle")
    return order


def task_graph_snapshot(tasks, *, now=0., allow_external_dependencies=False):
    if not isinstance(now, (int, float)) or isinstance(now, bool) or not math.isfinite(now) or now < 0:
        raise ValueError("Task snapshot time must be finite and nonnegative")
    rows = _rows(tasks)
    order = validate_task_graph(rows, allow_external_dependencies=allow_external_dependencies)
    nodes = []
    for key in order:
        row = rows[key]
        dependencies = task_dependency_ids(row)
        blocked = [parent for parent in dependencies if parent not in rows or rows[parent].get("status") != "done"]
        status = row.get("status", "pending")
        released = now >= row.get("released_at", row.get("release", 0.))
        reason = ("TASK_NOT_PENDING" if status != "pending" else "TASK_NOT_RELEASED" if not released
                  else "TASK_DEPENDENCIES_PENDING" if blocked else "DEPENDENCIES_SATISFIED")
        nodes.append({"id": key, "status": status, "depends_on": dependencies,
            "ready": reason == "DEPENDENCIES_SATISFIED", "reason": reason, "blocked_by": blocked,
            "resource_requirements": copy.deepcopy(row.get("resource_requirements", [])),
            "evidence_requirements": copy.deepcopy(row.get("evidence_requirements", [])),
            "required_capabilities": copy.deepcopy(row.get("required_capabilities", []))})
    return {"nodes": nodes, "ready_task_ids": [row["id"] for row in nodes if row["ready"]],
            "topological_order": order, "source": "runtime_task_states",
            "readiness_scope": "precedence_and_release_only; execution_resources_and_evidence_are_rechecked"}


def task_readiness(tasks, task_id, *, now=0., allow_external_dependencies=False):
    graph = task_graph_snapshot(tasks, now=now, allow_external_dependencies=allow_external_dependencies)
    for row in graph["nodes"]:
        if row["id"] == task_id:
            return row
    return {"id": task_id, "ready": False, "reason": "UNKNOWN_TASK", "blocked_by": []}
