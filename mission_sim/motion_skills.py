"""A measured policy catalogue bound to explicit, surveyed motion segments.

This is deliberately not an automatic terrain detector. Segment geometry is a
declared prior for controlled experiments. Policy names and successful network
inference alone never authorize physical movement.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping

from .core import edge_key
from .skill_capabilities import evaluate_capability
from .stair_geometry import staircase_geometry, validate_stair_conditions


SUPPORTED_SKILLS = frozenset(("navigate_flat", "turn_in_place", "ascend_step", "ascend_stairs"))
IDENTITY_FIELDS = ("policy_sha256", "control_config_sha256", "robot_asset_sha256", "collision_import_sha256")
ENVIRONMENT_FIELDS = ("ground_friction", "terrain_friction", "ground_restitution", "terrain_restitution",
                      "material_policy", "terrain_contact_offset_m", "terrain_rest_offset_m")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _hash(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _wrap(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


def _same_conditions(left, right, *, ignored=()):
    left, right = ({key: value for key, value in data.items() if key not in ignored} for data in (left, right))
    if set(left) != set(right):
        return False
    return all(math.isclose(value, right[key], abs_tol=1e-6, rel_tol=0)
               if _finite(value) and _finite(right[key]) else type(value) is type(right[key]) and value == right[key]
               for key, value in left.items())


class MotionSkillPackage:
    """Bind a finite registry to matching measured trials and loaded assets.

    ``metadata_provider(actor, profile)`` must describe the actual backend's
    policy, control configuration and robot asset fingerprints. The registry
    contains no arbitrary file paths supplied by a language model.
    """

    def __init__(self, catalogue: Mapping, graph: Mapping, segments,
                 metadata_provider: Callable[[str, str], dict]):
        self.catalogue = copy.deepcopy(catalogue)
        self.graph = copy.deepcopy(graph)
        self.metadata_provider = metadata_provider
        self.segments = {}
        rows = ([{"id": key, **value} for key, value in segments.items()]
                if isinstance(segments, Mapping) else segments)
        if not isinstance(rows, list):
            raise ValueError("motion_segments must be a list or a mapping")
        for source in rows:
            row = copy.deepcopy(source)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError("Motion segment needs a nonempty id")
            if row["id"] in self.segments:
                raise ValueError("Duplicate motion segment id")
            if row.get("actor") not in ("A", "B", "AB"):
                raise ValueError("Motion segment requires its calibrated actor identity")
            if row.get("skill") not in SUPPORTED_SKILLS:
                raise ValueError("Unsupported motion segment skill")
            if not isinstance(row.get("profile"), str) or not row["profile"]:
                raise ValueError("Motion segment requires a named policy profile")
            if row.get("geometry_source") != "surveyed_test_fixture":
                raise ValueError("Only explicitly surveyed test fixture geometry is supported")
            if any(row.get(key) not in graph.get("nodes", {}) for key in ("start_node", "end_node")):
                raise ValueError("Motion segment endpoints must be graph nodes")
            if not isinstance(row.get("conditions"), dict):
                raise ValueError("Motion segment requires the complete sampled conditions")
            if "fixture_resource" in row and (not isinstance(row["fixture_resource"], str) or not row["fixture_resource"]):
                raise ValueError("fixture_resource must be a nonempty shared resource name")
            if row["skill"] != "turn_in_place" and edge_key(row["start_node"], row["end_node"]) not in {
                    edge_key(e["a"], e["b"]) for e in graph.get("edges", [])}:
                raise ValueError("Forward motion segment must reserve an existing graph edge")
            self.segments[row["id"]] = row

    def _pose(self, node, actor):
        meta = self.graph["nodes"][node]
        if actor in meta.get("bay_poses", {}):
            return list(meta["bay_poses"][actor])
        x, y = meta["xy"]
        yaw = float(meta.get("yaw", 0))
        if actor != "AB" and (meta.get("dock") or meta.get("split")):
            sign = 1 if actor == "A" else -1
            x += sign * .85 * math.cos(yaw)
            y += sign * .85 * math.sin(yaw)
        return [x, y, yaw]

    def resolve(self, identifier: str, actor: str | None = None):
        """Return an immutable execution description with an explicit decision."""
        source = self.segments.get(identifier) if isinstance(identifier, str) else None
        if source is None:
            return {"id": identifier, "enabled": False, "reason": "UNKNOWN_MOTION_SEGMENT"}
        row = copy.deepcopy(source)
        row.update(enabled=False, reason="UNTESTED", evidence_ids=[],
                   scope="Surveyed fixture and exact sampled conditions only; not an inferred terrain capability.")
        if actor is not None and actor != row["actor"]:
            row["reason"] = "ACTOR_NOT_CALIBRATED_FOR_SEGMENT"
            return row
        try:
            metadata = self.metadata_provider(row["actor"], row["profile"])
        except Exception as exc:
            row.update(reason="POLICY_METADATA_UNAVAILABLE", metadata_error=type(exc).__name__)
            return row
        row["policy_identity"] = {key: copy.deepcopy(metadata.get(key)) for key in
                                  (*IDENTITY_FIELDS, "policy_dt_s", "physics_dt_s", "config_status", "timing_basis")}
        if any(not _hash(metadata.get(key)) for key in IDENTITY_FIELDS):
            row["reason"] = ("COLLISION_IMPORT_IDENTITY_UNAVAILABLE" if not _hash(metadata.get("collision_import_sha256"))
                             else "POLICY_CONTROL_OR_ASSET_IDENTITY_UNAVAILABLE")
            return row
        if "experimental" in str(metadata.get("config_status", "")).lower():
            row["reason"] = "EXPERIMENTAL_POLICY_CONFIGURATION"
            return row
        conditions = row["conditions"]
        environment = metadata.get("environment_conditions", {})
        if (not isinstance(environment, Mapping)
                or conditions.get("material_policy") != "explicit_static_dynamic_friction_1_restitution_0"
                or any(key not in environment or key not in conditions for key in ENVIRONMENT_FIELDS)):
            row["reason"] = "ENVIRONMENT_CONDITIONS_UNVERIFIED"
            return row
        for key in ENVIRONMENT_FIELDS:
            expected, actual = conditions[key], environment[key]
            same = (math.isclose(expected, actual, abs_tol=1e-9, rel_tol=0)
                    if _finite(expected) and _finite(actual) else type(expected) is type(actual) and expected == actual)
            if not same:
                row["reason"] = "ENVIRONMENT_CONDITION_MISMATCH"
                return row
        for key in ("policy_dt_s", "physics_dt_s"):
            if (not _finite(conditions.get(key)) or not _finite(metadata.get(key))
                    or not math.isclose(conditions[key], metadata[key], abs_tol=1e-9, rel_tol=0)):
                row["reason"] = "CONTROL_PERIOD_MISMATCH"
                return row
        assessment = evaluate_capability(
            self.catalogue, row["actor"], row["profile"], row["skill"], conditions,
            policy_sha256=metadata["policy_sha256"], control_config_sha256=metadata["control_config_sha256"],
            robot_asset_sha256=metadata["robot_asset_sha256"],
            collision_import_sha256=metadata["collision_import_sha256"], require_collision_import_identity=True)
        row["assessment_status"] = assessment["status"]
        row["assessment_reason"] = assessment["reason"]
        row["evidence_ids"] = assessment["evidence_ids"]
        if assessment["status"] != "supported_by_samples":
            row["reason"] = "NO_UNCONTRADICTED_SUCCESSFUL_POINT_SAMPLE"
            return row
        # Partial condition queries are useful for review, never for execution.
        if any(sample.get("unchecked_condition_keys") for sample in assessment["samples"]):
            row["reason"] = "INCOMPLETE_SAMPLED_CONDITIONS"
            return row
        # Flat target_x is derived from the measured post-warmup start. A
        # different warmup drift must not turn a repeated failed experiment
        # into an apparently different nominal condition that can be ignored.
        if row["skill"] == "navigate_flat":
            for trial in self.catalogue.get("trials", []):
                policy = trial.get("policy", {})
                if (trial.get("actor") == row["actor"] and trial.get("skill") == row["skill"]
                        and policy.get("profile") == row["profile"]
                        and policy.get("sha256") == metadata["policy_sha256"]
                        and policy.get("control_config_sha256") == metadata["control_config_sha256"]
                        and trial.get("robot_asset", {}).get("sha256") == metadata["robot_asset_sha256"]
                        and trial.get("collision_import_sha256") == metadata["collision_import_sha256"]
                        and trial.get("outcome", {}).get("status") == "failed"
                        and _same_conditions(conditions, trial.get("conditions", {}), ignored=("target_x_m",))):
                    row.update(reason="CONTRADICTED_REPEATED_FLAT_CONDITION", assessment_status="mixed")
                    row["evidence_ids"].append(trial["evidence_id"])
                    return row
        matches = [trial for trial in self.catalogue.get("trials", [])
                   if trial["evidence_id"] in assessment["evidence_ids"] and trial["outcome"]["status"] == "succeeded"]
        reference = row.get("reference_evidence_id")
        if reference is not None:
            matches = [trial for trial in matches if trial["evidence_id"] == reference]
        if not matches:
            row["reason"] = "REFERENCE_TRIAL_NOT_SUCCESSFUL"
            return row
        trial = matches[0]
        row["reference_evidence_id"] = trial["evidence_id"]
        try:
            geometry = self._geometry(row, trial)
        except (KeyError, TypeError, ValueError) as exc:
            row.update(reason="SEGMENT_GEOMETRY_DOES_NOT_MATCH_TRIAL", geometry_error=str(exc))
            return row
        row.update(enabled=True, reason="MATCHING_MEASURED_POLICY_SKILL", geometry=geometry)
        if row["skill"] == "ascend_stairs":
            row["entry_preparation"] = {
                "phase": "preparing_entry", "max_seconds": 45., "backoff_m": .35,
                "root_motion_radius_m": .50, "position_tolerance_m": .035,
                "yaw_tolerance_rad": .04, "speed_limit_mps": .03, "yaw_rate_limit_rps": .04,
                "stable_dwell_s": max(.5, conditions["stable_dwell_s"]), "max_retries": 2,
                "command_axes": ["vx", "wz"], "policy": "current_baseline_before_skill_switch",
                "scope": "surveyed_clear_ground_only",
                "source": "controller_protocol_not_stair_capability_evidence"}
        return row

    def _geometry(self, row, trial):
        c = row["conditions"]
        for key in ("stable_speed_mps", "stable_yaw_rate_rps", "stable_tilt_rad", "stable_dwell_s",
                    "duration_s", "height_tolerance_m", "fall_tilt_rad", "minimum_root_z_m"):
            if not _finite(c.get(key)) or c[key] <= 0:
                raise ValueError(f"Missing positive condition {key}")
        start, end = (self._pose(row[key], row["actor"]) for key in ("start_node", "end_node"))
        cosine, sine = math.cos(start[2]), math.sin(start[2])
        dx, dy = end[0] - start[0], end[1] - start[1]
        axial, lateral = cosine * dx + sine * dy, -sine * dx + cosine * dy
        result = {"start_pose": start, "end_pose": end, "reference_trial_baseline": copy.deepcopy(trial.get("baseline", {}))}
        if row["skill"] == "ascend_stairs":
            validate_stair_conditions(c)
            if c["support_body_count"] != (4 if row["actor"] == "AB" else 2):
                raise ValueError("Wheel-link feedback count does not match actor")
            baseline = trial["baseline"]
            if not all(_finite(baseline.get(key)) for key in ("x", "y", "z")):
                raise ValueError("Stairs require a measured XYZ reference baseline")
            for node, expected in ((row["start_node"], 0.), (row["end_node"], c["stair_total_rise_m"])):
                support = self.graph["nodes"][node].get("support_z")
                if not _finite(support) or not math.isclose(support, expected, abs_tol=.001, rel_tol=0.):
                    raise ValueError("Stair graph endpoint support_z must match the sampled floor and upper landing")
            # The origin belongs to the shared physical fixture, not to this
            # actor's different post-warmup root position. Preserve both x/y.
            origin = [start[0] - cosine * baseline["x"] + sine * baseline["y"],
                      start[1] - sine * baseline["x"] - cosine * baseline["y"], start[2]]
            expected_axial, expected_lateral = c["target_x_m"] - baseline["x"], -baseline["y"]
            if (abs(axial - expected_axial) > .001 or abs(lateral - expected_lateral) > .001
                    or abs(_wrap(end[2] - start[2])) > .001):
                raise ValueError("Stair endpoint must be the sampled target in the shared fixture frame")
            if (not _finite(c.get("command_x_mps")) or c["command_x_mps"] <= 0
                    or c.get("command_y_mps", 0) != 0 or c.get("command_yaw_rps", 0) != 0
                    or c["step_start_x_m"] - baseline["x"] <= c["crossing_margin_m"]):
                raise ValueError("Stair skill requires sampled forward command and a clear floor approach")
            boxes = staircase_geometry(c["stair_count"], c["stair_riser_height_m"], c["stair_tread_depth_m"],
                                       c["platform_width_m"], c["step_start_x_m"], c["platform_length_m"],
                                       c["crossing_margin_m"])["boxes"]
            recorded = trial.get("terrain_geometry", {}).get("boxes")
            if recorded is not None and recorded != boxes:
                raise ValueError("Reference terrain boxes disagree with the sampled stair conditions")
            result.update(fixture_pose=origin, stair_boxes=boxes, distance_m=expected_axial,
                          step_edge_distance_m=c["step_start_x_m"] - baseline["x"],
                          fixture_key=tuple(round(v, 6) for v in (*origin, c["step_start_x_m"],
                                            c["stair_last_riser_x_m"], c["platform_width_m"],
                                            c["platform_length_m"], c["stair_total_rise_m"])))
            return result
        if row["skill"] == "turn_in_place":
            angle = c["turn_angle_rad"]
            if not _finite(angle) or angle == 0 or abs(angle) > math.pi:
                raise ValueError("Turn angle is unsupported")
            if math.hypot(dx, dy) > .001 or abs(_wrap(end[2] - start[2] - angle)) > .001:
                raise ValueError("Turn endpoint must match the measured signed yaw at the same position")
            if not _finite(c.get("command_yaw_rps")) or angle * c["command_yaw_rps"] <= 0:
                raise ValueError("Turn command has the wrong sign")
            for key in ("turn_position_tolerance_m", "turn_overshoot_rad"):
                if not _finite(c.get(key)) or c[key] <= 0:
                    raise ValueError(f"Missing turn condition {key}")
            result.update(distance_m=0., turn_angle_rad=angle)
        else:
            if not _finite(c.get("command_x_mps")) or c["command_x_mps"] <= 0:
                raise ValueError("Forward trial requires positive speed")
            if c.get("command_y_mps", 0) != 0 or c.get("command_yaw_rps", 0) != 0:
                raise ValueError("Only constant forward surveyed segments are supported")
            if row["skill"] == "navigate_flat":
                distance = c["flat_distance_m"]
                if c["step_height_m"] != 0:
                    raise ValueError("Flat skill requires flat terrain")
            else:
                baseline = trial["baseline"]["x"]
                distance = c["target_x_m"] - baseline
                edge_distance = c["step_start_x_m"] - baseline
                if c["step_height_m"] <= 0 or edge_distance <= 0:
                    raise ValueError("Step needs positive height and approach distance")
                result["step_edge_distance_m"] = edge_distance
            if not _finite(distance) or distance <= 0:
                raise ValueError("Missing measured forward distance")
            if abs(axial - distance) > .001 or abs(lateral) > .001 or abs(_wrap(end[2] - start[2])) > .001:
                raise ValueError("Forward endpoint must match sampled distance along the start heading")
            if not _finite(c.get("corridor_half_width_m")) or c["corridor_half_width_m"] <= 0:
                raise ValueError("Missing measured lane width")
            result["distance_m"] = distance
        return result

    def list_skills(self, actor: str | None = None):
        return [self.resolve(identifier) for identifier, row in self.segments.items()
                if actor is None or row["actor"] == actor]
