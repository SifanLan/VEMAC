"""Conservative bridge from a Nav2 SE(2) candidate to existing wheel skills.

No simulator geometry, map filling, body writes or new motion grants live here.
The optional bridge supports forward A/B paths only. A Reeds-Shepp reverse
segment is refused rather than silently flattened into a forward polyline.
"""
from __future__ import annotations

import copy
import math

from .nav2_backend import request_from_snapshot


DECLARED_ENVELOPES = {
    "A": {"length_m": .64, "width_m": .68},
    "B": {"length_m": .68, "width_m": .68},
    "AB": {"length_m": 1., "width_m": .68},
}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def _forward_segment_reason(start, end):
    if math.dist(start[:2], end[:2]) <= 1e-8:
        return "NAV2_NONZERO_FORWARD_PATH_REQUIRED"
    tangent = math.atan2(end[1]-start[1], end[0]-start[0])
    error = max(abs(_wrap(tangent-start[2])), abs(_wrap(tangent-end[2])))
    if error > math.pi/2:
        return "NAV2_REVERSE_SEGMENT_NOT_INTEGRATED"
    if error > .50 or abs(_wrap(end[2]-start[2])) > .50:
        return "NAV2_SEGMENT_HEADING_NOT_TRACKABLE_BY_FORWARD_ADAPTER"
    return None


def execution_request(mission, actor, candidate, profile):
    """Freeze only already-published geometry and measured robot feedback."""
    geometry = {"grid_cells": [{"ix": key[0], "iy": key[1], **{k: row[k] for k in
        ("state", "time", "evidence_id", "conflict") if k in row}}
        for key, row in mission.shared_map.shared_grid.items()],
        "resolution_m": mission.shared_map.resolution, "ttl_s": mission.shared_map.config["ttl"],
        "map_revision": mission.shared_map.revision,
        "static_observed_support": mission.shared_map.config["static_observed_support"],
        "envelopes": copy.deepcopy(DECLARED_ENVELOPES)}
    robots = {name: {"active": bool(row.get("active")), "measured": True,
                    "pose": copy.deepcopy(row.get("pose"))}
              for name, row in mission._measured.items()}
    view = {"_configuration_service": geometry,
            "exploration": {"candidates": {actor: [copy.deepcopy(candidate)]}}}
    snapshot = {"time": mission.time, "epoch": mission.epoch, "robots": robots,
                "authority": {"generation": mission.authority_generation}}
    chosen = copy.deepcopy(profile)
    chosen["motion_model_for_search"] = "DUBIN"
    return request_from_snapshot("coordinator", view, snapshot, actor=actor,
                                 target=candidate["id"], profile=chosen)


def refused(reason, *, recovery="observe_or_choose_another_observed_goal", **extra):
    return {"status": "unknown", "reason": reason, "path": [],
            "route_source": "nav2_smac_hybrid_forward_adapter",
            "physical_impossibility_claim": False, "recovery_required": recovery, **extra}


def admit_forward_candidate(request, reply, *, navigation_check, terrain_check):
    """Validate actual SE(2) directions, then reuse all observed path guards.

    The heading agreement bound is an adapter constraint, not a newly measured
    turning capability. The real measured controller still owns every tick.
    """
    for key, expected in (("epoch", request["epoch"]),
                          ("authority_generation", request["authority_generation"]),
                          ("map_revision", request["map"]["revision"])):
        if reply.get(key) != expected:
            return refused("NAV2_REPLY_DEPENDENCY_MISMATCH", recovery="replan_from_current_snapshot")
    if not reply.get("ok") or reply.get("status") != "planned":
        return refused("NAV2_SEARCH_FAILED:"+str(reply.get("reason", reply.get("status"))),
                       backend_status=reply.get("status"))
    rows = reply.get("path")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 20000:
        return refused("NAV2_FINITE_SE2_PATH_REQUIRED")
    poses = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 3 or not all(map(_finite, row)):
            return refused("NAV2_FINITE_SE2_PATH_REQUIRED")
        if poses and math.dist(row[:2], poses[-1][:2]) <= 1e-8:
            if abs(_wrap(row[2]-poses[-1][2])) > .02:
                return refused("NAV2_IN_PLACE_ROTATION_SEGMENT_NOT_INTEGRATED",
                               recovery="request_guarded_turn_then_replan")
            continue
        poses.append(list(row))
    if len(poses) < 2:
        return refused("NAV2_NONZERO_FORWARD_PATH_REQUIRED")
    resolution = request["map"].get("resolution", 0.)
    if not _finite(resolution) or resolution <= 0:
        return refused("NAV2_MAP_RESOLUTION_REQUIRED_FOR_ENDPOINT_CONNECTION")
    # Smac emits cell-centre coordinates. Their half-cell diagonal is not an
    # execution tolerance: real start/goal still need checked short connectors.
    quantization_bound = resolution/math.sqrt(2)+1e-6
    start_quantization = math.dist(poses[0][:2], request["start"][:2])
    goal_quantization = math.dist(poses[-1][:2], request["goal"][:2])
    if (start_quantization > quantization_bound
            or abs(_wrap(poses[0][2]-request["start"][2])) > .10
            or goal_quantization > quantization_bound
            or abs(_wrap(poses[-1][2]-request["goal"][2])) > .10):
        return refused("NAV2_PATH_ENDPOINT_POSE_MISMATCH", recovery="replan_from_current_snapshot")
    # Check original directions before trimming any quantized endpoint cells;
    # no reverse cusp or spin may disappear inside a connector.
    for index, (start, end) in enumerate(zip(poses, poses[1:]), 1):
        reason = _forward_segment_reason(start, end)
        if reason:
            return refused(reason, recovery="request_forward_only_replan_or_guarded_clearance_recovery",
                           rejected_segment=index, directions=["reverse" if "REVERSE" in reason else "unsupported_heading"])
    original_pose_count = len(poses)
    poses[0] = list(request["start"])
    poses[-1] = list(request["goal"])
    connector_limit = max(.30, 3.*resolution)
    # A .05m cell-centre offset can make a tiny first segment diagonal. Use a
    # bounded nearby forward lead-in instead, not a sideways motion command.
    while start_quantization > 1e-8 and _forward_segment_reason(poses[0], poses[1]):
        if len(poses) <= 2 or math.dist(poses[0][:2], poses[2][:2]) > connector_limit:
            return refused("NAV2_START_QUANTIZATION_CONNECTOR_NOT_TRACKABLE",
                           recovery="request_guarded_turn_then_replan")
        poses.pop(1)
    while goal_quantization > 1e-8 and _forward_segment_reason(poses[-2], poses[-1]):
        if len(poses) <= 2 or math.dist(poses[-3][:2], poses[-1][:2]) > connector_limit:
            return refused("NAV2_GOAL_QUANTIZATION_CONNECTOR_NOT_TRACKABLE",
                           recovery="choose_another_observed_goal_pose")
        poses.pop(-2)
    directions = []
    for index, (start, end) in enumerate(zip(poses, poses[1:]), 1):
        reason = _forward_segment_reason(start, end)
        if reason:
            return refused(reason, recovery="request_guarded_turn_then_replan", rejected_segment=index)
        directions.append("forward")
        check = navigation_check(start[:2], end[:2])
        if check.get("status") != "clear":
            return refused("NAV2_EXISTING_PATH_GUARD:"+str(check.get("reason", check.get("status"))),
                           rejected_segment=index, guard=copy.deepcopy(check))
        terrain = terrain_check(start[:2], end[:2])
        if terrain:
            return refused("NAV2_EXISTING_TERRAIN_GUARD:"+str(terrain),
                           recovery="use_registered_terrain_skill", rejected_segment=index)
    path = [row[:2] for row in poses]
    feedback = {"source": "nav2_smac_hybrid_forward_adapter", "status": "admitted_candidate",
        "motion_model": reply.get("motion_model"), "directions": ["forward"],
        "pose_count": len(poses), "epoch": request["epoch"],
        "authority_generation": request["authority_generation"], "map_revision": request["map"]["revision"],
        "reverse_integrated": False, "body_state_writes": 0,
        "endpoint_connections": {"quantization_bound_m": quantization_bound,
            "start_offset_m": start_quantization, "goal_offset_m": goal_quantization,
            "maximum_connector_m": connector_limit, "trimmed_quantized_poses": original_pose_count-len(poses),
            "scope": "bounded_actual_endpoint_connections_rechecked_by_all_original_guards"},
        "recovery_required": None, "physical_impossibility_claim": False,
        "admission": "existing_observed_full_path_and_height_guards_then_original_measured_tick_guards"}
    return {"status": "clear", "reason": "NAV2_FORWARD_PATH_ADMITTED_BY_EXISTING_GUARDS",
            "path": path, "pose_path": poses, "segment_directions": directions,
            "cost": sum(math.dist(a, b) for a, b in zip(path, path[1:])),
            "route_source": feedback["source"], "execution_feedback": feedback}
