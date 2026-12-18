"""Flat-ground observation attempts derived only from published measurements.

An object position denotes a visible surface, never a free navigation target.
Sampled stand-off poses are hypotheses about useful views. Even an accepted
candidate does not establish visibility, indicator state or execution authority.
No scene, renderer, object catalogue or model SDK is imported here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from numbers import Real


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value, length):
    return (isinstance(value, (list, tuple)) and len(value) >= length
            and all(_finite(v) for v in value[:length]))


def _positive(value, name, *, zero=False):
    if not _finite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return float(value)


def _footprint_cells(xy, radius, resolution):
    """Every square intersecting the declared circular navigation footprint.

    Checking only cell centers would silently omit partially covered edge
    squares. This stricter destination test has no current-body exemption.
    """
    for ix in range(math.floor((xy[0]-radius)/resolution)-1,
                    math.floor((xy[0]+radius)/resolution)+1):
        for iy in range(math.floor((xy[1]-radius)/resolution)-1,
                        math.floor((xy[1]+radius)/resolution)+1):
            dx = max(ix*resolution-xy[0], xy[0]-(ix+1)*resolution, 0.)
            dy = max(iy*resolution-xy[1], xy[1]-(iy+1)*resolution, 0.)
            if dx*dx+dy*dy <= radius*radius+1e-12:
                yield ix, iy


def _observed_ground(observed_map, xy, radius, now, ttl, max_height):
    evidence = set()
    for key in _footprint_cells(xy, radius, observed_map.resolution):
        row = observed_map.shared_grid.get(key)
        if not isinstance(row, dict) or row.get("state") != "free":
            return "ground_not_observed_free", ()
        if row.get("conflict"):
            return "ground_conflict", ()
        height = row.get("height")
        if not _finite(height) or abs(height) > max_height:
            return "ground_not_measured_flat", ()
        timestamp = row.get("time")
        if not _finite(timestamp) or timestamp < 0 or not -1e-9 <= now-timestamp <= ttl+1e-9:
            return "ground_stale_or_future", ()
        identifier = row.get("evidence_id")
        if not isinstance(identifier, str) or not identifier:
            return "ground_evidence_missing", ()
        evidence.add(identifier)
    return None, evidence


def generate_observation_goals(
    observed_object, actor, robot_pose, observed_map, *, now=None, epoch=0,
    failed_sites=(), path_callback=None, standoffs=(1.2, 1.6),
    angle_offsets_degrees=(0., -25., 25.), failed_radius_m=.35,
    footprint_radius_m=None, max_ground_height_m=.04, min_travel_m=.15,
):
    """Return compact observation candidates, or explicit unknown with none.

    ``observed_object`` is one actual observation with
    ``position_measurement.status == 'measured'``,
    ``observed_position_map_m`` (x/y/z), ``evidence_id`` and ``observer_pose``
    (map x/y/yaw). Its optional ``id``/``entity_id`` only labels the result.
    Summary aliases, last-known positions and scene coordinates are not used.

    ``observed_map`` exposes ``resolution``, ``shared_grid`` and ``config``.
    Its ordinary ``plan_path`` may be replaced by a callback with signature
    ``callback(actor, start_xy, goal_xy, now=now)`` returning a clear ``path``
    and finite ``cost``. The callback retains responsibility for legal route
    geometry/peers; this module independently rejects any unknown, stale,
    conflicted, elevated or uncited destination footprint, even if a planner
    exempts its source body or reports a partially observed region as clear.

    Failed sites are map XY/poses or dictionaries with ``xy``/``pose``. They
    must already be scoped by the caller to this actor/object and retry policy.
    No input object or observed grid is modified. The robot pose is measured
    XY/yaw, so its third component is not a support height.
    """
    if not isinstance(actor, str) or not actor or not _vector(robot_pose, 3):
        raise ValueError("Actor and measured finite map x/y/yaw are required")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("epoch must be a nonnegative integer")
    resolution = _positive(observed_map.resolution, "map resolution")
    config = observed_map.config
    now = _positive(getattr(observed_map, "now", None) if now is None else now, "now", zero=True)
    ttl = _positive(config.get("ttl", config.get("evidence_ttl")), "map evidence TTL")
    if footprint_radius_m is None:
        name = "combined_navigation_radius" if actor == "AB" else "split_navigation_radius"
        if actor not in ("A", "B", "AB"):
            raise ValueError("Additional physical actors require an explicit footprint_radius_m")
        footprint_radius_m = config.get(name)
    radius = _positive(footprint_radius_m, "footprint radius")
    failed_radius = _positive(failed_radius_m, "failed radius", zero=True)
    max_height = _positive(max_ground_height_m, "maximum ground height", zero=True)
    if max_height > .04:
        raise ValueError("Flat observation goals cannot relax the .04 m ground-height bound")
    min_travel = _positive(min_travel_m, "minimum travel", zero=True)
    distances = tuple(_positive(v, "stand-off") for v in standoffs)
    angles = tuple(float(v) for v in angle_offsets_degrees if _finite(v))
    if not distances or not angles or len(angles) != len(angle_offsets_degrees):
        raise ValueError("Finite nonempty stand-offs and angle offsets are required")
    if any(abs(v) > 90 for v in angles):
        raise ValueError("Angles must stay on the historically observed side within 90 degrees")
    excluded = []
    for site in failed_sites:
        value = site.get("xy", site.get("pose")) if isinstance(site, dict) else site
        if not _vector(value, 2):
            raise ValueError("Failed observation sites require finite map XY")
        excluded.append(tuple(map(float, value[:2])))
    result = {"status": "unknown", "reason": "MEASURED_OBJECT_SURFACE_REQUIRED", "candidates": [],
              "rejections": {}, "execution_authorized": False,
              "scope": "flat observed-ground observation attempts; visibility and diagnostic result unverified"}
    if not isinstance(observed_object, dict):
        return result
    measurement = observed_object.get("position_measurement")
    position = observed_object.get("observed_position_map_m")
    if (not isinstance(measurement, dict) or measurement.get("status") != "measured"
            or not _vector(position, 3)):
        return result
    evidence_id = observed_object.get("evidence_id")
    observer = observed_object.get("observer_pose")
    if not isinstance(evidence_id, str) or not evidence_id or not _vector(observer, 3):
        result["reason"] = "SAME_OBSERVATION_EVIDENCE_AND_OBSERVER_POSE_REQUIRED"
        return result
    if observed_object.get("frame", "map") != "map":
        result["reason"] = "ALIGNED_MAP_MEASUREMENT_REQUIRED"
        return result
    surface = tuple(map(float, position[:2]))
    direction = (observer[0]-surface[0], observer[1]-surface[1])
    if math.hypot(*direction) < resolution:
        result["reason"] = "HISTORICAL_OBSERVER_DIRECTION_UNRESOLVED"
        return result
    timestamp = observed_object.get("time")
    if timestamp is not None and (not _finite(timestamp) or timestamp < 0 or timestamp > now+1e-9):
        result["reason"] = "INVALID_OR_FUTURE_OBJECT_OBSERVATION"
        return result
    identity = observed_object.get("id", observed_object.get("entity_id"))
    if not isinstance(identity, str) or not identity:
        identity = "surface:"+":".join(str(round(v, 3)) for v in position[:3])
    path_callback = observed_map.plan_path if path_callback is None else path_callback
    bearing = math.atan2(direction[1], direction[0])
    rejected, candidates, seen = Counter(), [], set()
    for distance in distances:
        for offset in angles:
            theta = bearing+math.radians(offset)
            xy = [surface[0]+distance*math.cos(theta), surface[1]+distance*math.sin(theta)]
            if math.dist(robot_pose[:2], xy) < min_travel:
                rejected["same_local_view"] += 1
                continue
            if any(math.dist(xy, site) <= failed_radius for site in excluded):
                rejected["failed_view_neighborhood"] += 1
                continue
            fault, ground_ids = _observed_ground(observed_map, xy, radius, now, ttl, max_height)
            if fault:
                rejected[fault] += 1
                continue
            route = path_callback(actor, list(robot_pose[:2]), xy, now=now)
            if not isinstance(route, dict) or route.get("status") != "clear":
                rejected["path_not_clear"] += 1
                continue
            path, cost = route.get("path"), route.get("cost")
            if (not isinstance(path, (list, tuple)) or not path or not all(_vector(p, 2) for p in path)
                    or math.dist(path[0][:2], robot_pose[:2]) > 1e-6
                    or math.dist(path[-1][:2], xy) > 1e-6 or not _finite(cost) or cost < 0):
                rejected["path_contract_incomplete"] += 1
                continue
            yaw = math.atan2(surface[1]-xy[1], surface[0]-xy[0])
            geometry = [actor, identity, *[round(v, 3) for v in (*xy, yaw)]]
            digest = hashlib.sha256(json.dumps(geometry, separators=(",", ":")).encode()).hexdigest()[:16]
            identifier = f"{actor}:observed_object_observation:{digest}"
            if identifier in seen:
                continue
            seen.add(identifier)
            ids = sorted(ground_ids-{evidence_id})
            references = [evidence_id, *ids[:5]]
            candidates.append({"id": identifier, "actor": actor, "object_id": identity,
                "entity_id": identity, "kind": "observed_object_observation", "xy": xy, "yaw": yaw,
                "frontier_xy": list(surface), "gain": 0, "cost": float(cost),
                "score": round(50.-cost-.01*abs(offset), 5), "epoch": epoch, "observed_at": now,
                "standoff_m": distance, "angle_offset_degrees": offset,
                "evidence_ids": references, "ground_evidence_count": len(ground_ids),
                "evidence_ids_truncated": len(ground_ids|{evidence_id}) > len(references),
                "map_revision": getattr(observed_map, "revision", None),
                "source": "measured_object_surface_and_same_observation_observer_direction",
                "support_source": "strict_fresh_observed_flat_destination_footprint",
                "visibility": "unknown_until_new_local_frame", "visibility_must_be_reobserved": True,
                "execution_authorized": False})
    result["candidates"] = sorted(candidates, key=lambda c: (-c["score"], c["id"]))
    result["rejections"] = dict(sorted(rejected.items()))
    result["reason"] = "OBSERVATION_ATTEMPTS_REQUIRE_NEW_LOCAL_EVIDENCE" if candidates else "NO_SUPPORTED_OBSERVATION_POSE"
    if candidates:
        result["status"] = "candidates"
    return result
