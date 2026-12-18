"""Geometry and measured progress for a complete straight ascending stair flight.

This is explicit test-fixture geometry, not a perception result. Wheel-link
centres are positional evidence only; neither these functions nor root progress
claim contact forces, foot placement, or successful descending capability.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


STAIR_TERRAIN = "straight_stair_flight"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def staircase_geometry(step_count, riser_height, tread_depth, width, start_x=1.2,
                       landing_length=2.5, crossing_margin=.7):
    """Build N contiguous, floor-supported boxes and an explicit condition set.

    N is the number of risers. The first riser is at start_x; the last is at
    start_x+(N-1)*tread_depth and begins the full top landing. ``step_height_m``
    retains the previous endpoint scorer's *total height rise* semantics;
    ``stair_riser_height_m`` is the individual riser height.
    """
    if not isinstance(step_count, int) or isinstance(step_count, bool) or not 2 <= step_count <= 100:
        raise ValueError("A stair flight needs an integer count of 2 to 100 risers")
    values = (riser_height, tread_depth, width, start_x, landing_length, crossing_margin)
    if not all(_finite(value) and value > 0 for value in values):
        raise ValueError("Stair dimensions and clear approach must be finite and positive")
    if width <= 1. or 2 * crossing_margin >= landing_length:
        raise ValueError("Need width >1 m and room for both landing body margins")
    riser_height, tread_depth, width, start_x, landing_length, crossing_margin = map(float, values)
    last_riser = start_x + (step_count - 1) * tread_depth
    total_rise = step_count * riser_height
    boxes, profile = [], []
    for i in range(step_count):
        edge, level = start_x + i * tread_depth, (i + 1) * riser_height
        length = landing_length if i == step_count - 1 else tread_depth
        boxes.append({"name": f"stair_{i + 1:02d}" if i < step_count - 1 else "top_landing",
                      "center": [edge + length / 2, 0., level / 2], "size": [length, width, level]})
        profile.append({"index": i + 1, "riser_x_m": edge, "top_z_m": level})
    conditions = {
        "terrain": STAIR_TERRAIN, "stair_count": step_count,
        "stair_riser_height_m": riser_height, "stair_tread_depth_m": tread_depth,
        "stair_total_rise_m": total_rise, "stair_last_riser_x_m": last_riser,
        "stair_landing_start_x_m": last_riser,
        "stair_landing_end_x_m": last_riser + landing_length,
        "stair_profile": profile, "step_height_m": total_rise, "step_start_x_m": start_x,
        "platform_length_m": landing_length, "platform_width_m": width,
        "platform_far_edge_x_m": last_riser + landing_length,
        "crossing_margin_m": crossing_margin, "corridor_half_width_m": width / 2 - .35,
        "target_x_m": last_riser + crossing_margin,
        "support_body_landing_margin_m": .02,
        "root_clearance_reference": "vertical_stair_surface_at_root_x",
    }
    return {"boxes": boxes, "conditions": conditions}


def validate_stair_conditions(conditions):
    """Reject incomplete/contradictory stair records, including old single steps."""
    if conditions.get("terrain") != STAIR_TERRAIN or conditions.get("maneuver", "forward") != "forward":
        raise ValueError("Ascending stairs need a forward straight_stair_flight record")
    generated = staircase_geometry(
        conditions.get("stair_count"), conditions.get("stair_riser_height_m"),
        conditions.get("stair_tread_depth_m"), conditions.get("platform_width_m"),
        conditions.get("step_start_x_m"), conditions.get("platform_length_m"),
        conditions.get("crossing_margin_m"))["conditions"]
    for key, expected in generated.items():
        actual = conditions.get(key)
        if _finite(expected):
            valid = _finite(actual) and math.isclose(actual, expected, abs_tol=1e-8, rel_tol=0.)
        else:
            valid = type(actual) is type(expected) and actual == expected
        if not valid:
            raise ValueError(f"Stair geometry field {key} disagrees with actual stair construction")
    if conditions.get("support_body_count") not in (2, 4) or isinstance(conditions.get("support_body_count"), bool):
        raise ValueError("Stair trials require the measured two or four wheel-link centres")


def stair_surface_height(x, conditions):
    """Vertical-column terrain height, including the floor beyond the landing."""
    x, start = float(x), float(conditions["step_start_x_m"])
    if x < start or x > float(conditions["stair_landing_end_x_m"]):
        return 0.
    count = min(int(conditions["stair_count"]),
                int(math.floor((x - start + 1e-10) / float(conditions["stair_tread_depth_m"]))) + 1)
    return count * float(conditions["stair_riser_height_m"])


def support_body_measurements_valid(sample, conditions):
    bodies = sample.get("support_body_centers")
    if not isinstance(bodies, list) or len(bodies) != conditions.get("support_body_count"):
        return False
    if any(not isinstance(body, Mapping) or not isinstance(body.get("name"), str)
           or not body["name"] or not all(_finite(body.get(axis)) for axis in ("x", "y", "z")) for body in bodies):
        return False
    return len({body["name"] for body in bodies}) == len(bodies)


def support_bodies_on_landing(sample, conditions):
    if not support_body_measurements_valid(sample, conditions):
        return False
    margin = float(conditions["support_body_landing_margin_m"])
    near, far = float(conditions["stair_last_riser_x_m"]), float(conditions["stair_landing_end_x_m"])
    half_width, top = float(conditions["platform_width_m"]) / 2, float(conditions["stair_total_rise_m"])
    return all(near + margin <= body["x"] <= far - margin
               and abs(body["y"]) <= half_width - margin
               and body["z"] >= top - margin for body in sample["support_body_centers"])


def stair_geometry_reached(sample, conditions, baseline):
    """Top landing geometry without claiming measured stable stopping."""
    return (float(conditions["target_x_m"]) <= float(sample["x"])
            <= float(conditions["stair_landing_end_x_m"]) - float(conditions["crossing_margin_m"])
            and abs(float(sample["y"])) <= float(conditions["corridor_half_width_m"])
            and abs(float(sample["z"]) - float(baseline["z"])
                    - float(conditions["stair_total_rise_m"])) <= float(conditions["height_tolerance_m"])
            and support_bodies_on_landing(sample, conditions))


def stair_progress_metrics(trajectory: Sequence[Mapping], conditions: Mapping, baseline: Mapping):
    """Expose root, wheel-centre and landing progress separately from success.

    Direct root-column clearance detects a collapsed body on an elevated tread.
    The lower surface behind the body is retained only as a diagnostic; it
    cannot override a failure of the direct local-clearance check.
    """
    if not trajectory:
        return {}
    margin = float(conditions["crossing_margin_m"])
    root_clearances = [float(p["z"]) - stair_surface_height(p["x"], conditions) for p in trajectory]
    support_clearances = [float(p["z"]) - stair_surface_height(float(p["x"]) - margin, conditions) for p in trajectory]
    levels = []
    for level in conditions["stair_profile"]:
        root_crossings = [p for p in trajectory if p["x"] >= level["riser_x_m"]]
        wheel_crossings = [p for p in trajectory if support_body_measurements_valid(p, conditions)
                           and all(body["x"] >= level["riser_x_m"] + conditions["support_body_landing_margin_m"]
                                   and body["z"] >= level["top_z_m"] - conditions["support_body_landing_margin_m"]
                                   for body in p["support_body_centers"])]
        levels.append({**level,
                       "first_root_crossing_t_s": root_crossings[0]["t"] if root_crossings else None,
                       "first_all_wheel_centres_beyond_riser_t_s": wheel_crossings[0]["t"] if wheel_crossings else None})
    reached = [p for p in trajectory if stair_geometry_reached(p, conditions, baseline)]
    last = trajectory[-1]
    max_root = max((level["index"] for level in levels if level["first_root_crossing_t_s"] is not None), default=0)
    max_wheels = max((level["index"] for level in levels if level["first_all_wheel_centres_beyond_riser_t_s"] is not None), default=0)
    return {
        "stair_count": conditions["stair_count"], "stair_total_rise_m": conditions["stair_total_rise_m"],
        "stair_riser_height_m": conditions["stair_riser_height_m"],
        "maximum_root_riser_index": max_root, "maximum_all_wheel_centres_riser_index": max_wheels,
        "top_landing_geometry_reached": bool(reached),
        "first_top_landing_geometry_t_s": reached[0]["t"] if reached else None,
        "final_top_landing_geometry_reached": stair_geometry_reached(last, conditions, baseline),
        "final_all_wheel_centres_on_landing": support_bodies_on_landing(last, conditions),
        "minimum_root_column_clearance_m": min(root_clearances),
        "minimum_root_lower_support_clearance_m": min(support_clearances),
        "final_root_column_clearance_m": root_clearances[-1],
        "final_root_lower_support_clearance_m": support_clearances[-1],
        "per_riser_progress": levels,
        "final_location": {key: last[key] for key in ("x", "y", "z")},
        "progress_meaning": "Measured root and wheel-link centre geometry only; not individual wheel-contact confirmation.",
    }
