"""Plan graph travel with explicit, directed, evidence-enabled skill segments.

This returns public commands, never executes them or makes a normal navigation
edge cross a staircase. Costs are planning heuristics: nominal walking time and
the recorded skill's time budget, not measured full-mission predictions.
"""
from __future__ import annotations

import heapq
import math

from .core import edge_key


def plan_skill_route(graph, segments, actor, start, target, *, speed=.35):
    nodes = graph.get("nodes", {})
    if start not in nodes or target not in nodes:
        return None
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Route speed must be positive")
    mode = "COMBINED" if actor == "AB" else "SPLIT"
    adjacency = {node: [] for node in nodes}
    allowed_edges = {}
    for edge in graph.get("edges", []):
        a, b = edge["a"], edge["b"]
        if a not in nodes or b not in nodes or edge.get("blocked") or edge.get("requires", "ANY") not in ("ANY", mode):
            continue
        allowed_edges[edge_key(a, b)] = edge
        if edge.get("motion_segment") or edge.get("motion_skill_only"):
            continue
        distance = float(edge.get("length", math.dist(nodes[a]["xy"], nodes[b]["xy"])))
        if not math.isfinite(distance) or distance < 0:
            continue
        for source, dest in ((a, b), (b, a)):
            adjacency[source].append((dest, distance / speed,
                                      {"skill": "navigate", "actor": actor, "target": dest,
                                       "edge": [source, dest], "distance_m": distance}))
    for segment in segments:
        if segment.get("enabled") is not True or segment.get("actor") != actor or segment.get("skill") == "turn_in_place":
            continue
        a, b = segment.get("start_node"), segment.get("end_node")
        edge = allowed_edges.get(edge_key(a, b)) if isinstance(a, str) and isinstance(b, str) else None
        if edge is None or not (edge.get("motion_segment") or edge.get("motion_skill_only")):
            continue
        conditions = segment.get("conditions", {})
        preparation = float(segment.get("entry_preparation", {}).get("max_seconds", 0.))
        if not math.isfinite(preparation) or preparation < 0:
            continue
        budget = preparation + float(conditions.get("duration_s", 0)) + float(conditions.get("warmup_s", 2)) + 6.
        if not math.isfinite(budget) or budget <= 6:
            continue
        adjacency[a].append((b, budget,
                             {"skill": "run_motion_skill", "actor": actor, "target": segment["id"],
                              "edge": [a, b], "motion_skill": segment["skill"],
                              "geometry_source": segment.get("geometry_source"),
                              "evidence_ids": list(segment.get("evidence_ids", []))}))
    queue, best, previous = [(0., start)], {start: 0.}, {}
    while queue:
        cost, node = heapq.heappop(queue)
        if cost != best[node]:
            continue
        if node == target:
            break
        for dest, seconds, step in adjacency[node]:
            total = cost + seconds
            if total < best.get(dest, math.inf):
                best[dest], previous[dest] = total, (node, step)
                heapq.heappush(queue, (total, dest))
    if target not in best:
        return None
    cursor, path, actions = target, [target], []
    while cursor != start:
        cursor, step = previous[cursor]
        path.append(cursor)
        actions.append(step)
    actions.reverse()
    path.reverse()
    return {"path": path, "actions": actions, "estimated_seconds": best[target],
            "cost_basis": "nominal_navigation_time_plus_entry_and_motion_skill_time_budgets; excludes traffic and inference"}


def next_route_command(plan):
    """Collapse a walking prefix; keep motion skill execution a separate call."""
    if plan is None or not plan["actions"]:
        return None
    step = plan["actions"][0]
    if step["skill"] == "navigate":
        for candidate in plan["actions"][1:]:
            if candidate["skill"] != "navigate":
                break
            step = candidate
    return {key: step[key] for key in ("skill", "actor", "target")}
