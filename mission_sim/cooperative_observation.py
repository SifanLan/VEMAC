"""Bounded peer observation attempts for stale, previously measured floor.

Only published need fields and an observed occupancy map are consumed. A clear
path plus a plausible view never creates floor evidence or completes the need.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math

from .observation_goals import _finite, _footprint_cells, _observed_ground, _positive, _vector


def stationary_turn_support(observed_map, actor, current_pose, *, origin_pose=None):
    """Check only stationary rotation, with an immutable unknown-body anchor.

    Execution must retain ``origin_pose`` from the skill's measured start.
    Historical observed outer support may justify rotation; it never refreshes
    evidence or authorizes translation. Known occupied/conflicting cells and
    measured peers are not exempt, including inside the original body disk.
    """
    result = {"status": "unknown", "reason": "MEASURED_CURRENT_TURN_POSE_REQUIRED",
              "evidence_ids": [], "historical_support_only": True,
              "translation_authorized": False, "occupied_cells": 0,
              "unknown_or_unusable_cells": 0, "current_body_unknown_exempt_cells": 0}
    origin = current_pose if origin_pose is None else origin_pose
    if actor not in ("A", "B", "AB") or not _vector(current_pose, 3) or not _vector(origin, 3):
        return result
    radius = observed_map.config.get("combined_navigation_radius" if actor == "AB" else "split_navigation_radius")
    if not _finite(radius) or radius <= 0 or not _finite(getattr(observed_map, "now", None)):
        return result
    turn_radius = .55 if actor == "AB" else .40
    result.update(origin_pose=list(origin[:3]), turn_radius_m=turn_radius,
                  body_unknown_radius_m=float(radius))
    for other, state in getattr(observed_map, "states", {}).items():
        if other == actor or not state.get("active") or (actor == "AB" and other in ("A", "B")):
            continue
        other_pose = state.get("pose")
        peer_radius = observed_map.config.get("combined_navigation_radius" if other == "AB" else "split_navigation_radius")
        if _vector(other_pose, 2) and _finite(peer_radius) and math.dist(current_pose[:2], other_pose[:2]) < (
                turn_radius+peer_radius+observed_map.config.get("peer_margin_m", .04)):
            result.update(status="blocked", reason="MEASURED_PEER_INTERSECTS_TURN_DISK")
            return result
    occupied, missing, exempt, evidence = 0, 0, 0, set()
    for key in _footprint_cells(current_pose[:2], turn_radius, observed_map.resolution):
        row = observed_map.shared_grid.get(key)
        if row and (row.get("state") == "occupied" or row.get("conflict")):
            occupied += 1
            continue
        # The exemption never follows the live pose if physical rotation drifts.
        inside_original_body = math.dist(observed_map.cell_xy(key), origin[:2]) <= radius
        if row and _finite(row.get("height")) and abs(row["height"]) > .04:
            missing += 1
            continue
        valid = (isinstance(row, dict) and row.get("state") == "free" and _finite(row.get("height"))
                 and isinstance(row.get("evidence_id"), str) and bool(row["evidence_id"])
                 and _finite(row.get("time")) and 0 <= row["time"] <= observed_map.now)
        if valid:
            evidence.add(row["evidence_id"])
        elif inside_original_body:
            exempt += 1
        else:
            missing += 1
    result.update(occupied_cells=occupied, unknown_or_unusable_cells=missing,
                  current_body_unknown_exempt_cells=exempt, evidence_ids=sorted(evidence)[:6],
                  evidence_count=len(evidence), evidence_ids_truncated=len(evidence)>6)
    if occupied:
        result.update(status="blocked", reason="OBSERVED_OCCUPIED_TURN_DISK")
    elif missing:
        result["reason"] = "TURN_OUTER_SUPPORT_NOT_OBSERVED_FLAT_FREE"
    else:
        result.update(status="clear", reason="STATIONARY_TURN_ON_OBSERVED_CURRENT_SUPPORT")
    return result


def _target_key(value, resolution):
    if isinstance(value, dict):
        if "ix" in value and "iy" in value:
            value = [value["ix"], value["iy"]]
        elif _vector(value.get("xy"), 2):
            return tuple(math.floor(v/resolution) for v in value["xy"][:2])
        else:
            return None
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in value)):
        return None
    return tuple(value)


def _line_keys(start, end, resolution):
    """Every closed grid square touched by the segment, including corners."""
    keys = set()
    delta = [end[i]-start[i] for i in (0, 1)]
    for ix in range(math.floor(min(start[0], end[0])/resolution)-1,
                    math.floor(max(start[0], end[0])/resolution)+1):
        for iy in range(math.floor(min(start[1], end[1])/resolution)-1,
                        math.floor(max(start[1], end[1])/resolution)+1):
            enter, leave = 0., 1.
            for i, key in enumerate((ix, iy)):
                lo, hi = key*resolution-1e-12, (key+1)*resolution+1e-12
                if abs(delta[i]) < 1e-14:
                    if not lo <= start[i] <= hi:
                        enter, leave = 1., 0.
                        break
                else:
                    a, b = (lo-start[i])/delta[i], (hi-start[i])/delta[i]
                    enter, leave = max(enter, min(a, b)), min(leave, max(a, b))
            if enter <= leave:
                keys.add((ix, iy))
    return keys


def _los(observed_map, xy, targets, now, ttl):
    keys = set()
    for target in targets:
        keys.update(_line_keys(xy, observed_map.cell_xy(target), observed_map.resolution))
    unknown = 0
    for key in keys:
        row = observed_map.shared_grid.get(key)
        if row and (row.get("state") == "occupied" or row.get("conflict")):
            return False, unknown
        if (not row or row.get("state") != "free" or not _finite(row.get("time"))
                or not 0 <= now-row["time"] <= ttl):
            unknown += 1
    return True, unknown


def generate_peer_support_views(
    need, actor, robot_pose, observed_map, *, now, epoch, actor_idle=False,
    footprint_radius_m=None, max_evaluations=12, max_candidates=3,
):
    """Suggest at most three views; ``actor_idle=True`` must be explicit.

    A need has ``target_cells`` (integer [ix,iy] keys, dicts with ix/iy, or
    dicts with measured ``xy``), ``requester_actor``, ``requester_pose`` (map
    x/y/yaw), ``evidence_ids`` and current ``epoch``. Every target must still
    refer to a measured flat free map cell with a cited historical observation;
    at least one target must be stale. Missing/unknown positions are not filled.

    The map supplies resolution/config/shared_grid/cell_xy and ordinary
    plan_path. Peer clearance is never disabled. Only destination footprints
    with complete fresh flat evidence qualify. Previously occupied LOS cells
    reject a candidate even when stale; unknown LOS keeps visibility unknown.
    The current measured pose is preferred for rotation-only observation at
    .6..4 m if its current turn disk is supported; only its original body may
    exempt unknown support. Future views are sampled at .9..1.8 m and require
    wholly fresh footprints. Cheap support screening precedes at most 12
    stationary/LOS/route evaluations. A stationary view does not relax any
    translation check.
    """
    result = {"status": "unknown", "reason": "CURRENT_MEASURED_PEER_NEED_REQUIRED",
              "candidates": [], "evaluated_candidates": 0, "rejections": {},
              "execution_authorized": False, "need_completed": False}
    if not isinstance(actor, str) or not actor or not _vector(robot_pose, 3):
        raise ValueError("Actor and measured finite robot map pose are required")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    for name, value, limit in (("max_evaluations", max_evaluations, 12),
                               ("max_candidates", max_candidates, 3)):
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
            raise ValueError(f"{name} must be an integer from 1 to {limit}")
    if actor_idle is not True:
        result["reason"] = "HELPER_MUST_BE_EXPLICITLY_IDLE"
        return result
    if (not isinstance(need, dict) or need.get("epoch") != epoch
            or not isinstance(need.get("epoch"), int) or isinstance(need.get("epoch"), bool)):
        return result
    requester = need.get("requester_actor")
    requester_pose = need.get("requester_pose")
    if not isinstance(requester, str) or not requester or not _vector(requester_pose, 3):
        return result
    if requester == actor:
        result["reason"] = "REQUIRES_OTHER_PHYSICAL_ACTOR"
        return result
    cited = need.get("evidence_ids")
    if not isinstance(cited, (list, tuple)) or not cited or any(not isinstance(v, str) or not v for v in cited):
        result["reason"] = "MEASURED_NEED_EVIDENCE_REQUIRED"
        return result
    resolution = _positive(observed_map.resolution, "map resolution")
    now = _positive(now, "now", zero=True)
    ttl = _positive(observed_map.config.get("ttl"), "map evidence TTL")
    radius = footprint_radius_m
    if radius is None:
        if actor not in ("A", "B", "AB"):
            raise ValueError("Additional actors require an explicit footprint radius")
        radius = observed_map.config.get("combined_navigation_radius" if actor == "AB" else "split_navigation_radius")
    radius = _positive(radius, "footprint radius")
    targets = need.get("target_cells")
    if not isinstance(targets, (list, tuple)) or not 1 <= len(targets) <= 64:
        result["reason"] = "BOUNDED_MEASURED_FLOOR_TARGETS_REQUIRED"
        return result
    keys = [_target_key(v, resolution) for v in targets]
    if any(k is None for k in keys):
        result["reason"] = "MEASURED_FLOOR_CELL_KEYS_REQUIRED"
        return result
    keys = sorted(set(keys))
    target_ids, has_stale = set(), False
    for key in keys:
        row = observed_map.shared_grid.get(key)
        if (not isinstance(row, dict) or row.get("state") != "free" or row.get("conflict")
                or not _finite(row.get("height")) or abs(row["height"]) > .04
                or not _finite(row.get("time")) or not 0 <= row["time"] <= now
                or not isinstance(row.get("evidence_id"), str) or not row["evidence_id"]):
            result["reason"] = "TARGET_IS_NOT_PREVIOUSLY_MEASURED_FLAT_FLOOR"
            return result
        target_ids.add(row["evidence_id"])
        has_stale = has_stale or now-row["time"] > ttl
    if not target_ids.issubset(set(cited)):
        result["reason"] = "TARGET_FLOOR_EVIDENCE_NOT_CITED"
        return result
    if not has_stale:
        result["reason"] = "TARGET_FLOOR_ALREADY_FRESH"
        return result
    center = [sum(observed_map.cell_xy(k)[i] for k in keys)/len(keys) for i in (0, 1)]
    if any(math.dist(center, observed_map.cell_xy(key)) > 1. for key in keys):
        result["reason"] = "SUPPORT_NEED_MUST_DESCRIBE_A_LOCAL_FLOOR_PATCH"
        return result
    rejected, candidates = Counter(), []
    need_id = need.get("id")
    if not isinstance(need_id, str) or not need_id:
        digest = hashlib.sha256(json.dumps([requester, epoch, keys], separators=(",", ":")).encode()).hexdigest()[:12]
        need_id = f"support_refresh:{requester}:{epoch}:{digest}"

    def add_candidate(xy, cost, ground_ids, unknown_los, *, rotation_only=False, turn_support=None):
        yaw = math.atan2(center[1]-xy[1], center[0]-xy[0])
        identity = [need_id, epoch, actor, requester, keys, [round(v, 6) for v in xy], rotation_only]
        digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:16]
        evidence = sorted(target_ids|set(cited)|set(ground_ids))
        references = sorted(target_ids)[:6]
        references += [v for v in evidence if v not in references][:max(0, 8-len(references))]
        candidate = {"id": f"{actor}:observed_peer_support_view:{digest}", "actor": actor,
            "kind": "observed_peer_support_view", "requester_actor": requester, "need_id": need_id,
            "xy": list(xy), "yaw": yaw, "frontier_xy": list(center),
            "target_cells": [list(k) for k in keys], "target_xy": list(center),
            "gain": 0, "score": round((2000. if rotation_only else 1000.)-min(float(cost), 100.), 5),
            "priority": "peer_safety_observation", "cost": float(cost), "epoch": epoch, "observed_at": now,
            "evidence_ids": references, "evidence_count": len(evidence),
            "evidence_ids_truncated": len(evidence) > len(references) or bool(turn_support and turn_support.get("evidence_ids_truncated")),
            "evidence_count_is_lower_bound": bool(turn_support and turn_support.get("evidence_ids_truncated")),
            "map_revision": getattr(observed_map, "revision", None),
            "source": "peer_requested_refresh_of_measured_stale_floor",
            "support_source": "historical_current_turn_disk_only" if rotation_only else "strict_fresh_observed_flat_destination_footprint",
            "line_of_sight": "unverified_stale_or_unknown_cells" if unknown_los else "no_known_occupied_blocker",
            "line_of_sight_unknown_or_stale_cells": unknown_los,
            "rotation_only": rotation_only,
            "visibility_must_be_reobserved": True, "visibility_verified": False,
            "execution_authorized": False, "need_completed": False}
        if rotation_only:
            candidate.update(stationary_pose=list(robot_pose[:3]),
                             stationary_turn_support=turn_support)
        candidates.append(candidate)

    if (.6 <= math.dist(robot_pose[:2], center) <= 4.
            and math.dist(robot_pose[:2], requester_pose[:2]) >= .9):
        result["evaluated_candidates"] += 1
        support = stationary_turn_support(observed_map, actor, robot_pose)
        unblocked, unknown_los = _los(observed_map, robot_pose[:2], keys, now, ttl)
        if support["status"] == "clear" and unblocked:
            add_candidate(robot_pose[:2], 0., support["evidence_ids"], unknown_los,
                          rotation_only=True, turn_support=support)
        else:
            rejected["stationary_turn_not_supported" if support["status"] != "clear"
                     else "known_occupied_line_of_sight"] += 1
    # Screen inexpensive complete-footprint support before spending the route
    # budget. Nearby stale centers must not hide a farther fully observed view.
    # Enumerating observed cells does not infer free space between them.
    possible = []
    screened = 0
    for key, row in observed_map.shared_grid.items():
        if row.get("state") != "free" or row.get("conflict"):
            continue
        xy = observed_map.cell_xy(key)
        distance = math.dist(xy, center)
        if .9 <= distance <= 1.8 and math.dist(xy, requester_pose[:2]) >= .9:
            screened += 1
            fault, ground_ids = _observed_ground(observed_map, xy, radius, now, ttl, .04)
            if fault:
                rejected[fault] += 1
                continue
            possible.append((math.dist(xy, robot_pose[:2])+.1*abs(distance-1.35), key, xy, ground_ids))
    result["ground_centers_screened"] = screened
    result["complete_ground_candidates"] = len(possible)
    selected = []
    for _, key, xy, ground_ids in sorted(possible):
        if len(selected) >= max_evaluations-result["evaluated_candidates"]:
            break
        if all(math.dist(xy, other[0]) >= max(.25, resolution) for other in selected):
            selected.append((xy, ground_ids))
    for xy, ground_ids in selected:
        result["evaluated_candidates"] += 1
        unblocked, unknown_los = _los(observed_map, xy, keys, now, ttl)
        if not unblocked:
            rejected["known_occupied_line_of_sight"] += 1
            continue
        route = observed_map.plan_path(actor, list(robot_pose[:2]), xy, now=now)
        if not isinstance(route, dict) or route.get("status") != "clear":
            rejected["path_not_clear_with_peers"] += 1
            continue
        path, cost = route.get("path"), route.get("cost")
        if (not isinstance(path, (list, tuple)) or not path or not all(_vector(p, 2) for p in path)
                or math.dist(path[0][:2], robot_pose[:2]) > 1e-6 or math.dist(path[-1][:2], xy) > 1e-6
                or not _finite(cost) or cost < 0):
            rejected["path_contract_incomplete"] += 1
            continue
        add_candidate(xy, cost, ground_ids, unknown_los)
    result["candidates"] = sorted(candidates, key=lambda c: (-c["score"], c["id"]))[:max_candidates]
    result["rejections"] = dict(sorted(rejected.items()))
    if result["candidates"]:
        result.update(status="candidates", reason="PEER_OBSERVATION_ATTEMPTS_REQUIRE_NEW_SENSOR_EVIDENCE")
    else:
        result["reason"] = "NO_SUPPORTED_PEER_OBSERVATION_VIEW"
    return result
