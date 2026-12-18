"""Check surveyed skill declarations against the boxes actually spawned.

This validates explicit test fixtures, not sensed terrain. The current scene
builder places a horizontal floor at z=0 and world-axis-aligned obstacle boxes;
inspection panels and foreground patches are also physical collision meshes.
Step entrances therefore support headings at multiples of 90 degrees; rotated
clearance regions for flat/turn skills are checked with separating axes.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from .stair_geometry import staircase_geometry, validate_stair_conditions


TOLERANCE_M = .001


class MotionFixtureError(ValueError):
    def __init__(self, code: str, segment_id: str, detail: str):
        self.code, self.segment_id, self.detail = code, segment_id, detail
        super().__init__(f"{code}: {segment_id}: {detail}")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value, size, label):
    if not isinstance(value, (list, tuple)) or len(value) != size or not all(_number(v) for v in value):
        raise ValueError(f"{label} needs {size} finite numbers")
    return tuple(float(v) for v in value)


def _close(a, b):
    return abs(a - b) <= TOLERANCE_M


def _local_xy(point, pose):
    dx, dy = point[0] - pose[0], point[1] - pose[1]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return c * dx + s * dy, -s * dx + c * dy


def _rectangle(pose, x_min, x_max, half_width):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return [(pose[0] + c * x - s * y, pose[1] + s * x + c * y)
            for x, y in ((x_min, -half_width), (x_max, -half_width),
                         (x_max, half_width), (x_min, half_width))]


def _intersects(box, rectangle, heading):
    """Closed OBB/AABB intersection, including contact at the boundary."""
    x, y, _ = box["center"]
    sx, sy, _ = box["size"]
    corners = [(x + dx * sx / 2, y + dy * sy / 2) for dx in (-1, 1) for dy in (-1, 1)]
    axes = ((1., 0.), (0., 1.), (math.cos(heading), math.sin(heading)),
            (-math.sin(heading), math.cos(heading)))
    for ax, ay in axes:
        p = [ax * cx + ay * cy for cx, cy in corners]
        q = [ax * cx + ay * cy for cx, cy in rectangle]
        if max(p) < min(q) - TOLERANCE_M or max(q) < min(p) - TOLERANCE_M:
            return False
    return True


def _boxes(layout):
    result = []
    for index, source in enumerate(layout.get("obstacles", [])):
        if not isinstance(source, Mapping):
            raise ValueError("Each scene obstacle must be a box mapping")
        # Isaac scene currently ignores rotation fields. Do not validate an
        # imagined oriented box that is never built by the actual spawner.
        if "yaw" in source and (not _number(source["yaw"]) or abs(source["yaw"]) > 1e-9):
            raise ValueError("Obstacle yaw is unsupported by the axis-aligned scene spawner")
        if any(key in source for key in ("yaw_degrees", "rotation", "orientation", "quaternion")):
            raise ValueError("Obstacle rotation metadata is unsupported by the current scene spawner")
        center = _vector(source.get("center"), 3, "box.center")
        size = _vector(source.get("size"), 3, "box.size")
        if min(size) <= 0:
            raise ValueError("Box dimensions must be positive")
        result.append({"index": index, "name": str(source.get("name", index)), "center": center, "size": size})
    return result


def _panel_collision_bounds(layout):
    """Conservative XY bounds for the actual inspection_scene mesh planes.

    Facing yaw determines the horizontal panel tangent; the occluder uses the
    same normal offset and image-layout offset as the physical scene spawner.
    A tiny bound thickness preserves contact with a zero-thickness mesh. For
    oblique panels the world AABB is deliberately conservative.
    """
    result = []
    for index, source in enumerate(layout.get("inspection_targets", [])):
        position = _vector(source.get("position"), 3, "inspection_target.position")
        yaw, width, height = source.get("facing_yaw", math.pi), source.get("width", .75), source.get("height", .5)
        if not all(_number(v) for v in (yaw, width, height)) or min(width, height) <= 0:
            raise ValueError("Inspection plane needs finite yaw and positive width/height")
        normal, right = (math.cos(yaw), math.sin(yaw)), (-math.sin(yaw), math.cos(yaw))
        label = str(source.get("entity_id", index))
        def add(kind, center, w, h):
            result.append({"index": f"inspection_{index}_{kind}", "name": f"{kind}:{label}",
                           "center": tuple(center),
                           "size": (max(abs(right[0]) * w, 2 * TOLERANCE_M),
                                    max(abs(right[1]) * w, 2 * TOLERANCE_M), h)})
        add("panel", position, width, height)
        if source.get("occlude_indicator", False):
            offset = (704 / 960 - .5) * width
            center = (position[0] + right[0] * offset + normal[0] * .025,
                      position[1] + right[1] * offset + normal[1] * .025, position[2])
            add("occluder", center, width * .34, height * .47)
    return result


def validate_motion_fixtures(layout: Mapping, resolved_segments: Sequence[Mapping]) -> dict:
    """Validate enabled ``MotionSkillPackage.list_skills()`` rows or raise.

    Disabled rows remain disabled and are skipped. A caller must still refuse
    ordinary navigation along motion-marked edges. The audit checks static
    boxes/panel collision bounds and source geometry only; robots and dynamic
    obstacles need the runtime's own occupancy checks. Elevated objects are conservatively
    rejected throughout the protected vertical column, including overheads.
    """
    enabled = [row for row in resolved_segments if row.get("enabled")]
    if not enabled:
        return {"valid": True, "validated_segments": [], "skipped_disabled": len(resolved_segments),
                "scope": "No enabled surveyed motion fixtures."}
    try:
        boxes = _boxes(layout)
    except (TypeError, KeyError, ValueError) as exc:
        raise MotionFixtureError("INVALID_SCENE_BOX_GEOMETRY", "scene", str(exc)) from exc
    try:
        panel_bounds = _panel_collision_bounds(layout)
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        raise MotionFixtureError("INVALID_SCENE_PANEL_GEOMETRY", "scene", str(exc)) from exc
    reports = []
    for row in enabled:
        identifier = str(row.get("id", "unknown"))
        try:
            if row.get("geometry_source") != "surveyed_test_fixture":
                raise ValueError("Only surveyed test fixtures can use this checker")
            conditions, geometry = row["conditions"], row["geometry"]
            pose = _vector(geometry["start_pose"], 3, "start_pose")
            skill = row["skill"]
            margin = float(conditions["crossing_margin_m"])
            half_width = float(conditions["platform_width_m"]) / 2
            lane = float(conditions["corridor_half_width_m"])
            if not all(math.isfinite(v) for v in (margin, half_width, lane)) or not (margin > 0 and 0 < lane < half_width):
                raise ValueError("Missing conservative longitudinal/lateral fixture margins")
            matched_index = None
            matched_indices = set()
            entry_preparation = None
            if skill == "turn_in_place":
                radius = float(conditions["turn_position_tolerance_m"]) + margin
                if not math.isfinite(radius) or radius <= margin:
                    raise ValueError("Turn region needs positive position tolerance")
                rectangle = _rectangle(pose, -radius, radius, radius)
            elif skill == "navigate_flat":
                distance = float(geometry["distance_m"])
                if conditions["step_height_m"] != 0 or not math.isfinite(distance) or distance <= 0:
                    raise ValueError("Flat segment needs zero height and positive measured distance")
                rectangle = _rectangle(pose, -margin, distance + margin, half_width)
            elif skill == "ascend_step":
                height = float(conditions["step_height_m"])
                length = float(conditions["platform_length_m"])
                edge = float(geometry["step_edge_distance_m"])
                if not all(math.isfinite(v) and v > 0 for v in (height, length, edge)) or edge <= margin:
                    raise ValueError("Step height, length and clear approach must be positive")
                if not _close(float(geometry["distance_m"]), edge + margin):
                    raise ValueError("Step target disagrees with entrance plus crossing margin")
                if not _close(float(conditions["platform_far_edge_x_m"]), float(conditions["step_start_x_m"]) + length):
                    raise ValueError("Sampled platform far edge disagrees with its length")
                c, s = abs(math.cos(pose[2])), abs(math.sin(pose[2]))
                if min(c, s) > 1e-6:
                    raise MotionFixtureError("UNSUPPORTED_STEP_ORIENTATION", identifier,
                                             "Axis-aligned boxes require an entrance heading at a multiple of 90 degrees")
                candidates = []
                for box in boxes:
                    local_x, local_y = _local_xy(box["center"], pose)
                    sx, sy, sz = box["size"]
                    axial_size, lateral_size = (sx, sy) if c > s else (sy, sx)
                    if (all((_close(local_x, edge + length / 2), _close(local_y, 0.),
                             _close(axial_size, length), _close(lateral_size, 2 * half_width),
                             _close(sz, height), _close(box["center"][2] - sz / 2, 0.),
                             _close(box["center"][2] + sz / 2, height)))):
                        candidates.append(box)
                if len(candidates) != 1:
                    code = "SURVEYED_STEP_BOX_MISSING" if not boxes else "SURVEYED_STEP_BOX_MISMATCH" if not candidates else "AMBIGUOUS_SURVEYED_STEP_BOX"
                    raise MotionFixtureError(code, identifier,
                                             "Need exactly one ground-supported box matching entrance, width, length and height")
                matched_index = candidates[0]["index"]
                matched_indices.add(matched_index)
                # Include the whole sampled landing surface, not just the goal
                # root point. An extra object on the platform changes the test.
                rectangle = _rectangle(pose, -margin, edge + length, half_width)
            elif skill == "ascend_stairs":
                validate_stair_conditions(conditions)
                pose = _vector(geometry["fixture_pose"], 3, "fixture_pose")
                c, s = abs(math.cos(pose[2])), abs(math.sin(pose[2]))
                if min(c, s) > 1e-6:
                    raise MotionFixtureError("UNSUPPORTED_STAIR_ORIENTATION", identifier,
                                             "Axis-aligned stair boxes require a multiple of 90 degrees")
                expected_boxes = staircase_geometry(
                    conditions["stair_count"], conditions["stair_riser_height_m"],
                    conditions["stair_tread_depth_m"], conditions["platform_width_m"],
                    conditions["step_start_x_m"], conditions["platform_length_m"], margin)["boxes"]
                for expected in expected_boxes:
                    candidates = []
                    for box in boxes:
                        local_x, local_y = _local_xy(box["center"], pose)
                        sx, sy, sz = box["size"]
                        local_size = (sx, sy, sz) if c > s else (sy, sx, sz)
                        if (all(_close(actual, target) for actual, target in zip(
                                (local_x, local_y, box["center"][2]), expected["center"]))
                                and all(_close(actual, target) for actual, target in zip(local_size, expected["size"]))):
                            candidates.append(box)
                    if len(candidates) != 1:
                        code = ("AMBIGUOUS_SURVEYED_STAIR_BOX" if candidates else
                                "SURVEYED_STAIR_BOX_MISSING" if not boxes else "SURVEYED_STAIR_BOX_MISMATCH")
                        raise MotionFixtureError(code, identifier,
                                                 f"Need exactly one actual box matching {expected['name']}")
                    matched_indices.add(candidates[0]["index"])
                baseline = geometry["reference_trial_baseline"]
                # Entry preparation can reverse .35 m and turn within a .50 m
                # measured root disk. Check a conservative whole-body envelope
                # against every actual static box/panel, not just the old root
                # approach line. This changes the clear-region check only, not
                # the sampled stair geometry or locomotion success conditions.
                body_radius = .70 if row["actor"] == "AB" else .50
                root_radius = .50
                reach = root_radius + body_radius
                if float(baseline["x"]) + reach > conditions["step_start_x_m"] + TOLERANCE_M:
                    raise MotionFixtureError("ENTRY_PREPARATION_GROUND_REGION_TOO_SHORT", identifier,
                                             "The complete turning footprint must remain before the first riser")
                rectangle = _rectangle(pose, float(baseline["x"]) - max(margin, reach),
                                       conditions["stair_landing_end_x_m"],
                                       max(half_width, abs(float(baseline["y"])) + reach))
                entry_preparation = {"root_radius_m": root_radius, "backoff_m": .35,
                                     "conservative_body_radius_m": body_radius,
                                     "source": "explicit_bounded_ground_entry_envelope_not_stair_policy_evidence"}
            else:
                raise ValueError("Unsupported surveyed skill")
            for box in (*boxes, *panel_bounds):
                if box["index"] in matched_indices or box["center"][2] + box["size"][2] / 2 <= TOLERANCE_M:
                    continue
                if _intersects(box, rectangle, pose[2]):
                    raise MotionFixtureError("SURVEYED_CLEAR_REGION_OBSTRUCTED", identifier,
                                             f"Obstacle {box['name']} intrudes into the clear approach, travel, turn or landing region")
            reports.append({"id": identifier, "valid": True, "matched_obstacle_index": matched_index,
                            "matched_obstacle_indices": sorted(matched_indices),
                            "ground_top_z_m": 0., "protected_xy_polygon": rectangle,
                            **({"entry_preparation": entry_preparation} if entry_preparation else {}),
                            "checked_obstacle_boxes": len(boxes), "checked_panel_colliders": len(panel_bounds)})
        except MotionFixtureError:
            raise
        except (TypeError, KeyError, ValueError) as exc:
            raise MotionFixtureError("INVALID_SURVEYED_SEGMENT_GEOMETRY", identifier, str(exc)) from exc
    return {"valid": True, "validated_segments": reports, "skipped_disabled": len(resolved_segments) - len(enabled),
            "scope": "Static scene boxes plus conservative bounds of physical inspection panels/occluders, horizontal ground z=0, and declared sampled clear regions; not automatic perception or general collision certification."}
