"""Observation-only rectangular SE(2) path candidates for low-speed flat motion.

Search failure means unknown within this discretization, observation domain and
budget. A supported path checks a declared conservative rigid rectangle only;
it does not certify an RL policy, moving legs, terrain support or dynamics.
"""
from __future__ import annotations

from collections import Counter
import heapq
import math


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return float(value)


def _pose(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        raise ValueError("Poses must contain finite map x, y and yaw")
    return tuple(map(float, value))


def _angle(value):
    return (value+math.pi) % (2*math.pi)-math.pi


class _ObservedRectanglePlanner:
    def __init__(self, grid, resolution, envelope, now, ttl):
        self.grid = grid
        self.resolution = _number(resolution, "resolution", positive=True)
        self.now, self.ttl = _number(now, "now"), _number(ttl, "ttl", positive=True)
        if not isinstance(envelope, dict) or not isinstance(envelope.get("source"), str) or not envelope["source"]:
            raise ValueError("A declared envelope source is required")
        self.length = _number(envelope.get("length_m"), "envelope.length_m", positive=True)
        self.width = _number(envelope.get("width_m"), "envelope.width_m", positive=True)
        self.margin = _number(envelope.get("margin_m", 0.), "envelope.margin_m")
        offset = envelope.get("reference_offset_xy_m", (0., 0.))
        if not isinstance(offset, (list, tuple)) or len(offset) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in offset):
            raise ValueError("Envelope reference offset must be finite x,y")
        self.offset = tuple(map(float, offset))
        self.envelope = {"length_m": self.length, "width_m": self.width, "margin_m": self.margin,
                         "reference_offset_xy_m": list(self.offset), "source": envelope["source"]}
        self.corner_radius = math.hypot(self.length/2+self.margin+abs(self.offset[0]),
                                        self.width/2+self.margin+abs(self.offset[1]))
        self.rejections = Counter()
        self.missing = set()
        self.cache = {}
        self.valid = {}
        for key, row in grid.items():
            if not isinstance(key, tuple) or len(key) != 2 or any(not isinstance(v, int) for v in key):
                raise ValueError("Observed grid keys must be integer (ix,iy) tuples")
            reason = None
            if row.get("conflict"):
                reason = "conflict"
            elif row.get("state") == "occupied":
                reason = "occupied"
            elif row.get("state") != "free":
                reason = "unobserved"
            elif not isinstance(row.get("evidence_id"), str) or not row["evidence_id"]:
                reason = "uncited"
            else:
                timestamp = row.get("time")
                if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp)
                        or not -1e-9 <= self.now-timestamp <= self.ttl+1e-9):
                    reason = "stale_or_future"
            self.valid[key] = reason

    def footprint(self, pose, padding=0.):
        """SAT rectangle/square intersection, including conservative contact."""
        x, y, theta = pose
        c, s = math.cos(theta), math.sin(theta)
        x += c*self.offset[0]-s*self.offset[1]
        y += s*self.offset[0]+c*self.offset[1]
        hl, hw = self.length/2+self.margin+padding, self.width/2+self.margin+padding
        rx, ry = hl*abs(c)+hw*abs(s), hl*abs(s)+hw*abs(c)
        half = self.resolution/2
        keys = []
        # Include squares merely touching the rectangle: contact is not clearance.
        for ix in range(math.floor((x-rx)/self.resolution)-1, math.floor((x+rx)/self.resolution)+1):
            for iy in range(math.floor((y-ry)/self.resolution)-1, math.floor((y+ry)/self.resolution)+1):
                dx, dy = (ix+.5)*self.resolution-x, (iy+.5)*self.resolution-y
                if abs(dx) > rx+half+1e-10 or abs(dy) > ry+half+1e-10:
                    continue
                if abs(c*dx+s*dy) > hl+half*(abs(c)+abs(s))+1e-10:
                    continue
                if abs(-s*dx+c*dy) > hw+half*(abs(c)+abs(s))+1e-10:
                    continue
                keys.append((ix, iy))
        return keys

    def check_pose(self, pose, padding=0.):
        cache_key = (*pose, padding)
        if cache_key in self.cache:
            return self.cache[cache_key]
        evidence = set()
        result = True
        for key in self.footprint(pose, padding):
            reason = self.valid.get(key, "unobserved")
            if reason is not None:
                self.rejections[reason] += 1
                if len(self.missing) < 32:
                    self.missing.add(key)
                result = False
                break
            evidence.add(self.grid[key]["evidence_id"])
        answer = result, evidence
        if len(self.cache) < 40000:
            self.cache[cache_key] = answer
        return answer

    @staticmethod
    def advance(start, distance, yaw_delta, t):
        x, y, theta = start
        if abs(yaw_delta) < 1e-12:
            return x+distance*t*math.cos(theta), y+distance*t*math.sin(theta), theta
        radius = distance/yaw_delta
        angle = theta+yaw_delta*t
        return x+radius*(math.sin(angle)-math.sin(theta)), y-radius*(math.cos(angle)-math.cos(theta)), _angle(angle)

    def segment(self, start, distance, yaw_delta):
        bound = abs(distance)+self.corner_radius*abs(yaw_delta)
        count = max(1, math.ceil(bound/(self.resolution*.25)))
        # Every swept body point is within bound/(2N) of a sampled body point.
        # Expanding each sampled rectangle by that distance covers the interval.
        padding = bound/(2*count)
        path, evidence = [], set()
        for i in range(count+1):
            pose = self.advance(start, distance, yaw_delta, i/count)
            clear, ids = self.check_pose(pose, padding)
            if not clear:
                return None, set()
            path.append(pose)
            evidence.update(ids)
        return path, evidence


def query_configuration_path(grid, resolution, envelope, start_pose, goal_pose, *, now,
                             ttl=15., search_budget=4000, yaw_bins=16, step_m=None,
                             xy_tolerance_m=None, yaw_tolerance_rad=None):
    """Search combinations of forward/reverse travel, arcs and rotations.

    ``grid`` is measured occupancy keyed by integer (ix,iy), with state, time,
    evidence_id and optional conflict. All footprint squares must be fresh,
    cited and free. Goals are map-frame poses, never scenario target objects.
    ``supported_path`` means only the returned sampled candidate is supported
    by this observed domain and declared rigid envelope, within stated goal
    tolerances. Every other outcome is ``unknown``, including budget exhaustion.
    """
    if isinstance(search_budget, bool) or not isinstance(search_budget, int) or search_budget < 1:
        raise ValueError("search_budget must be a positive integer")
    if isinstance(yaw_bins, bool) or not isinstance(yaw_bins, int) or yaw_bins < 8:
        raise ValueError("yaw_bins must be an integer >=8")
    planner = _ObservedRectanglePlanner(grid, resolution, envelope, now, ttl)
    start, goal = _pose(start_pose), _pose(goal_pose)
    step = planner.resolution if step_m is None else _number(step_m, "step_m", positive=True)
    yaw_step = 2*math.pi/yaw_bins
    xy_tolerance = planner.resolution*.75 if xy_tolerance_m is None else _number(xy_tolerance_m, "xy_tolerance_m", positive=True)
    yaw_tolerance = yaw_step*.51 if yaw_tolerance_rad is None else _number(yaw_tolerance_rad, "yaw_tolerance_rad", positive=True)
    base = {"candidate_only": True, "execution_authorized": False, "frame": "map", "envelope": planner.envelope,
            "requested_start_pose": list(start), "requested_goal_pose": list(goal),
            "resolution_m": planner.resolution, "yaw_bins": yaw_bins, "step_m": step,
            "xy_tolerance_m": xy_tolerance, "yaw_tolerance_rad": yaw_tolerance,
            "search_budget": search_budget,
            "scope": "fresh observed flat-grid support for a declared conservative rigid rectangle",
            "limitations": ["Not RL-policy, moving-leg, payload, balance or whole-body dynamic certification",
                "No search result proves mechanical impossibility; observations/discretization/budget may be insufficient",
                "No unseen ground, free space, stair support or height clearance is inferred",
                "Candidate requires a separately validated physical skill and executor checks before execution"]}
    def result(status, reason, expansions=0, **details):
        return {**base, "status": status, "reason": reason, "expansions": expansions,
                "rejected_samples": dict(planner.rejections),
                "unsupported_cells": [list(key) for key in sorted(planner.missing)],
                "path": [], "actions": [], "evidence_ids": [], **details}
    if not planner.check_pose(start)[0]:
        return result("unknown", "START_NOT_FRESH_OBSERVED_CLEAR")
    if not planner.check_pose(goal)[0]:
        return result("unknown", "GOAL_NOT_FRESH_OBSERVED_CLEAR")

    position_quantum = planner.resolution*.5
    def key(pose):
        return (math.floor(pose[0]/position_quantum), math.floor(pose[1]/position_quantum),
                round(_angle(pose[2]-start[2])/yaw_step) % yaw_bins)
    def reached(pose):
        return math.dist(pose[:2], goal[:2]) <= xy_tolerance and abs(_angle(pose[2]-goal[2])) <= yaw_tolerance
    def heuristic(pose):
        return math.dist(pose[:2], goal[:2])+planner.corner_radius*.25*abs(_angle(pose[2]-goal[2]))
    start_key = key(start)
    # Continuous poses sharing one discretized key may differ. Immutable search
    # labels preserve the exact checked segment chain when a key is improved.
    queue = [(heuristic(start), 0., 0)]
    costs, best = {start_key:0.}, {start_key:0}
    labels = [(start_key, start, 0., None, None)]
    serial = expansions = 0
    primitives = [(direction*step, turn*yaw_step) for direction in (1,-1) for turn in (0,1,-1)]
    primitives += [(0.,yaw_step),(0.,-yaw_step)]
    terminal = None
    while queue and expansions < search_budget:
        _, cost, current_label = heapq.heappop(queue)
        current_key, current, _, _, _ = labels[current_label]
        if best.get(current_key) != current_label or cost > costs.get(current_key, math.inf)+1e-9:
            continue
        if reached(current):
            terminal = current_label
            break
        expansions += 1
        for distance, yaw_delta in primitives:
            end = planner.advance(current, distance, yaw_delta, 1.)
            target = key(end)
            edge_cost = abs(distance)*(1.05 if distance < 0 else 1.)+planner.corner_radius*.30*abs(yaw_delta)
            new_cost = cost+edge_cost
            if target == current_key or new_cost >= costs.get(target, math.inf)-1e-9:
                continue
            path, evidence = planner.segment(current, distance, yaw_delta)
            if path is None:
                continue
            costs[target] = new_cost
            serial += 1
            labels.append((target, end, new_cost, current_label, (path,evidence,distance,yaw_delta)))
            best[target] = serial
            # Weighted heuristic: useful bounded query, no optimality claim.
            heapq.heappush(queue,(new_cost+1.15*heuristic(end),new_cost,serial))
    if terminal is None:
        return result("unknown", "SEARCH_BUDGET_EXHAUSTED" if queue else "NO_PATH_IN_CURRENT_OBSERVED_DISCRETIZATION", expansions)
    chain = []
    node = terminal
    while node != 0:
        _, _, _, parent, segment = labels[node]
        chain.append(segment)
        node = parent
    path, actions = [list(start)], []
    evidence = set(planner.check_pose(start)[1])
    for segment, ids, distance, yaw_delta in reversed(chain):
        path.extend(list(pose) for pose in segment[1:])
        evidence.update(ids)
        actions.append({"distance_m":distance,"yaw_delta_rad":yaw_delta,
                        "motion":"reverse" if distance<0 else "forward" if distance>0 else "in_place_turn"})
    return result("supported_path", "OBSERVED_RECTANGULAR_SE2_SWEEP_WITHIN_GOAL_TOLERANCES", expansions,
        path=path,actions=actions,evidence_ids=sorted(evidence),cost=labels[terminal][2],
        terminal_error_xy_m=math.dist(path[-1][:2],goal[:2]),terminal_error_yaw_rad=abs(_angle(path[-1][2]-goal[2])))


def compact_configuration_result(result, max_path_poses=12):
    """Small agent-facing explanation; decimated preview is never executable."""
    if isinstance(max_path_poses, bool) or not isinstance(max_path_poses, int) or max_path_poses < 2:
        raise ValueError("max_path_poses must be an integer >=2")
    path = result.get("path", [])
    count = min(len(path), max_path_poses)
    indices = sorted({round(i*(len(path)-1)/(count-1)) for i in range(count)}) if count > 1 else range(count)
    summary = {key: result[key] for key in ("status", "reason", "envelope", "expansions", "search_budget",
        "terminal_error_xy_m", "terminal_error_yaw_rad", "limitations", "rejected_samples") if key in result}
    summary.update(candidate_only=True, execution_authorized=False, path_preview_only=True,
        path_preview=[path[i] for i in indices], full_path_sample_count=len(path),
        action_counts=dict(Counter(action["motion"] for action in result.get("actions", []))),
        evidence_ids=result.get("evidence_ids", [])[:8],
        evidence_count=len(result.get("evidence_ids", [])))
    return summary
