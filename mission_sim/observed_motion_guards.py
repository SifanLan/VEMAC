"""Local control limits from observed cells and measured robot feedback only.

The existing declared navigation disk remains the body envelope. These guards
do not certify a new locomotion policy, create free cells or permit recovery
through a positive observation. They add stopping/turning reserves to control.
"""
from __future__ import annotations

import math


def _occupied(shared_map):
    cache = getattr(shared_map, "_motion_obstacle_cache", None)
    if cache is None or cache[0] != shared_map.revision:
        cache = (shared_map.revision, tuple(key for key, row in shared_map.shared_grid.items()
                    if row["state"] == "occupied" or row.get("conflict")))
        shared_map._motion_obstacle_cache = cache
    return cache[1]


def _point_segment(point, start, end):
    delta = [end[i]-start[i] for i in (0, 1)]
    length2 = sum(value*value for value in delta)
    fraction = max(0., min(1., sum((point[i]-start[i])*delta[i] for i in (0, 1))/length2)) if length2 else 0.
    return math.dist(point, [start[i]+fraction*delta[i] for i in (0, 1)])


def _segment_square(start, end, key, resolution):
    lower = [key[i]*resolution for i in (0, 1)]
    upper = [value+resolution for value in lower]
    first, last, intersects = 0., 1., True
    for i in (0, 1):
        delta = end[i]-start[i]
        if abs(delta) < 1e-12:
            if start[i] < lower[i] or start[i] > upper[i]:
                intersects = False
        else:
            cuts = sorted(((lower[i]-start[i])/delta, (upper[i]-start[i])/delta))
            first, last = max(first, cuts[0]), min(last, cuts[1])
            if first > last:
                intersects = False
    if intersects:
        return 0.
    endpoints = [math.hypot(*(max(lower[i]-point[i], point[i]-upper[i], 0.) for i in (0, 1)))
                 for point in (start, end)]
    return min(*endpoints, *(_point_segment((x, y), start, end)
                            for x in (lower[0], upper[0]) for y in (lower[1], upper[1])))


def tracking_limit(shared_map, actor, start, endpoint, nominal_speed):
    """Slow near observed walls; this never admits a route rejected elsewhere."""
    radius = shared_map._radius(actor)
    distance = min((_segment_square(start, endpoint, key, shared_map.resolution)
                    for key in _occupied(shared_map)
                    if shared_map._square_distance(start, key) <= math.dist(start, endpoint)+radius+.12), default=math.inf)
    gap = distance-radius
    return {"speed_limit_m_s": min(nominal_speed, .12) if gap < .12 else nominal_speed,
            "stop": gap < .01-1e-9, "observed_swept_disk_clearance_m": None if math.isinf(distance) else distance,
            "declared_disk_radius_m": radius, "slowdown_reserve_m": .12,
            "source": "continuous_segment_to_observed_occupied_square_distance",
            "scope": "speed_limit_only; ordinary_route_height_peer_and_freshness_guards_still_required"}


def scan_assessment(shared_map, actor, state, now, *, origin_pose=None):
    """Assess a turn in the current body disk and guard measured XY drift.

    The current disk's support shadow is the existing under-body exemption.
    The extra peer-margin band is an obstacle reserve, not new free support.
    Any actual newly entered disk cells must have observed floor support.
    """
    base = {"status": "blocked", "source": "observed_navigation_disk_and_measured_stationary_turn_guard",
            "body_envelope_source": "existing_declared_navigation_radius_not_whole_body_certification"}
    if not isinstance(state, dict) or state.get("active") is not True:
        if isinstance(state, dict) and state.get("active") is False:
            return {**base, "reason": "INACTIVE_ACTOR"}
        return {**base, "status": "unknown", "reason": "SCAN_REQUIRES_MEASURED_ROBOT_FEEDBACK"}
    pose = state.get("pose")
    if (not isinstance(pose, (list, tuple)) or len(pose) < 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in pose[:3])):
        return {**base, "status": "unknown", "reason": "SCAN_REQUIRES_MEASURED_ROBOT_FEEDBACK"}
    radius, reserve = shared_map._radius(actor), shared_map.config["peer_margin_m"]
    def measured_number(value):
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else math.inf
    speed, yaw_rate = measured_number(state.get("speed")), measured_number(state.get("yaw_rate"))
    base.update(body_disk_radius_m=radius, obstacle_reserve_m=reserve,
                maximum_xy_drift_m=.04, measured_speed_m_s=None if math.isinf(speed) else speed,
                measured_yaw_rate_rps=None if math.isinf(yaw_rate) else yaw_rate)
    if origin_pose is None and (speed > .07 or abs(yaw_rate) > .15):
        return {**base, "reason": "SCAN_REQUIRES_MEASURED_STOP"}
    if origin_pose is not None and math.dist(pose[:2], origin_pose[:2]) > .04:
        return {**base, "reason": "SCAN_POSITION_DRIFT_LIMIT"}
    distance = min((shared_map._square_distance(pose[:2], key) for key in _occupied(shared_map)), default=math.inf)
    base["observed_obstacle_clearance_m"] = None if math.isinf(distance) else distance
    if distance < radius+reserve-1e-9:
        return {**base, "reason": "SCAN_TURN_OBSTACLE_RESERVE_NOT_CLEAR"}
    if any(math.dist(pose[:2], peer) < clearance+reserve for peer, clearance in shared_map._peer_disks(actor)):
        return {**base, "reason": "SCAN_TURN_PEER_RESERVE_NOT_CLEAR"}
    heartbeat = shared_map._carrier_heartbeat(actor, now)
    base["carrier_sensor_heartbeat"] = heartbeat
    if not heartbeat.get("fresh"):
        return {**base, "status": "unknown", "reason": "SCAN_REQUIRES_OWN_FRESH_SENSOR_HEARTBEAT"}
    original = shared_map._footprint_keys((origin_pose or pose)[:2], radius)
    entered = shared_map._footprint_keys(pose[:2], radius)-original
    free = [shared_map.shared_grid[key] for key in entered if key in shared_map.shared_grid
            and shared_map.shared_grid[key]["state"] == "free" and not shared_map.shared_grid[key].get("conflict")]
    if not shared_map.config["static_observed_support"]:
        free = [row for row in free if -1e-9 <= now-row["time"] <= shared_map.config["ttl"]]
    coverage = len(free)/len(entered) if entered else 1.
    supported = {key for key in entered if key in shared_map.shared_grid
                 and shared_map.shared_grid[key] in free}
    base.update(newly_entered_support_cells=len(entered), observed_new_support_coverage=coverage,
                current_body_unknown_exemption_only=True,
                support_reference_pose=list(origin_pose or pose),
                unsupported_new_support_cell_keys=[list(key) for key in sorted(entered-supported)[:16]])
    if coverage < shared_map.config["minimum_free_coverage"]:
        return {**base, "status": "unknown", "reason": "SCAN_DRIFT_NEEDS_OBSERVED_SUPPORT"}
    return {**base, "status": "clear", "reason": "OBSERVED_TURN_DISK_WITH_CONTROL_RESERVE"}
