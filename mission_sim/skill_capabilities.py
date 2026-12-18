"""Measured, point-specific locomotion evidence; no inferred capability ranges.

This module is intentionally independent of Isaac and model APIs.  It scores
recorded physical trajectories and builds a catalogue which an agent can query.
One successful trial only supports that sampled condition, never a success
probability or an untested step-height interval.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import xml.etree.ElementTree as ET


SCHEMA_VERSION = 1
EVIDENCE_TYPE = "measured_skill_trials"
TRIAL_TYPE = "isaac_articulated_physics_trial"
LIMITATION = ("Point samples only; no certified height range, success probability, "
              "or transfer to real robots. Unmatched conditions remain untested.")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def robot_asset_fingerprint(asset_path: str | Path) -> dict[str, Any]:
    """Fingerprint a URDF and every local referenced mesh, not a USD pathname.

    The digest covers source asset content. Solver settings, contact material
    and runtime actuator choices remain separate experimental conditions. Fail
    explicitly on unresolved package/remote URIs rather than omitting assets.
    """
    path = Path(asset_path).expanduser().resolve()
    if path.suffix.lower() != ".urdf":
        raise ValueError("Asset fingerprint currently requires a URDF source")
    root = ET.parse(path).getroot()
    manifest = [{"role": "urdf", "reference": "robot.urdf", "sha256": file_sha256(path)}]
    references = sorted({mesh.attrib["filename"] for mesh in root.iter("mesh")})
    for reference in references:
        if "://" in reference and not reference.startswith("file://"):
            raise ValueError(f"Unresolved mesh URI in capability fingerprint: {reference}")
        mesh_path = Path(reference.removeprefix("file://"))
        if not mesh_path.is_absolute():
            mesh_path = path.parent / mesh_path
        manifest.append({"role": "mesh", "reference": reference, "sha256": file_sha256(mesh_path.resolve())})
    return {"source_path": str(path), "manifest": manifest, "sha256": json_sha256(manifest),
            "scope": "Source URDF and all referenced mesh bytes; runtime physics settings are separate conditions."}


def _finite(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def endpoint_ready(sample: Mapping[str, Any], conditions: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    """Test an actual measured endpoint, including direction, lane and posture."""
    stable = (abs(float(sample["roll"])) <= float(conditions["stable_tilt_rad"])
              and abs(float(sample["pitch"])) <= float(conditions["stable_tilt_rad"])
              and float(sample["speed"]) <= float(conditions["stable_speed_mps"])
              and abs(float(sample["yaw_rate"])) <= float(conditions["stable_yaw_rate_rps"]))
    if conditions.get("terrain") == "straight_stair_flight":
        from .stair_geometry import stair_geometry_reached
        return stable and stair_geometry_reached(sample, conditions, baseline)
    if conditions.get("maneuver") == "turn":
        progress = float(sample["yaw_unwrapped"]) - float(baseline["yaw_unwrapped"])
        target = float(conditions["turn_angle_rad"])
        direction = 1. if target > 0 else -1.
        drift = math.hypot(float(sample["x"]) - float(baseline["x"]),
                           float(sample["y"]) - float(baseline["y"]))
        return (stable and direction * progress >= abs(target)
                and abs(progress - target) <= float(conditions["turn_overshoot_rad"])
                and drift <= float(conditions["turn_position_tolerance_m"])
                and abs(float(sample["z"]) - float(baseline["z"])) <= float(conditions["height_tolerance_m"]))
    progress = float(sample["x"]) - float(baseline["x"])
    target_progress = float(conditions["target_x_m"]) - float(baseline["x"])
    in_lane = abs(float(sample["y"])) <= float(conditions["corridor_half_width_m"])
    step_height = float(conditions["step_height_m"])
    rise_ok = abs((float(sample["z"]) - float(baseline["z"])) - step_height) <= float(conditions["height_tolerance_m"])
    on_platform = (step_height == 0 or float(sample["x"]) <= float(conditions["platform_far_edge_x_m"]) - float(conditions["crossing_margin_m"]))
    return progress >= target_progress and target_progress > 0 and stable and in_lane and rise_ok and on_platform


def assess_trajectory(
    trajectory: Sequence[Mapping[str, Any]],
    conditions: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> dict[str, Any]:
    """Score samples after warmup. Timed completion alone can never succeed.

    A fall or leaving the defined lane invalidates a trial even if the robot
    later happens to reach the destination. Missing/nonfinite samples are an
    invalid measurement rather than evidence of locomotion failure.
    """
    turn = conditions.get("maneuver") == "turn"
    stairs = conditions.get("terrain") == "straight_stair_flight"
    required = ("t", "x", "y", "z", "roll", "pitch", "speed", "yaw_rate") + (("yaw_unwrapped",) if turn else ())
    if not trajectory or any(not all(_finite(point.get(key)) for key in required) for point in trajectory):
        return {"status": "error", "reason": "INVALID_OR_EMPTY_TRAJECTORY", "metrics": {}}
    if any(float(b["t"]) <= float(a["t"]) for a, b in zip(trajectory, trajectory[1:])):
        return {"status": "error", "reason": "NON_MONOTONIC_SAMPLE_TIMES", "metrics": {}}
    if stairs:
        from .stair_geometry import validate_stair_conditions, support_body_measurements_valid, stair_progress_metrics
        try:
            validate_stair_conditions(conditions)
        except (KeyError, TypeError, ValueError) as exc:
            return {"status": "error", "reason": "INVALID_STAIR_CONDITIONS", "detail": str(exc), "metrics": {}}
        if any(not support_body_measurements_valid(point, conditions) for point in trajectory):
            return {"status": "error", "reason": "STAIR_MEASUREMENT_INVALID", "metrics": {}}
    last = trajectory[-1]
    max_tilt = max(max(abs(float(p["roll"])), abs(float(p["pitch"]))) for p in trajectory)
    max_y = max(abs(float(p["y"])) for p in trajectory)
    minimum_z = min(float(p["z"]) for p in trajectory)
    maximum_drift = max(math.hypot(float(p["x"]) - float(baseline["x"]),
                                  float(p["y"]) - float(baseline.get("y", 0.))) for p in trajectory)
    tail_start = float(last["t"])
    for point in reversed(trajectory):
        if not endpoint_ready(point, conditions, baseline):
            break
        tail_start = float(point["t"])
    dwell = float(last["t"]) - tail_start
    gap_limit = float(conditions.get("sample_interval_s", .05)) * 2.5
    has_gap = any(float(b["t"]) - float(a["t"]) > gap_limit + 1e-8 for a, b in zip(trajectory, trajectory[1:]))
    metrics = {
        "sample_count": len(trajectory), "elapsed_s": float(last["t"]),
        "initial_x_m": float(baseline["x"]), "initial_z_m": float(baseline["z"]),
        "final_x_m": float(last["x"]), "progress_x_m": float(last["x"]) - float(baseline["x"]),
        "target_progress_x_m": float(conditions.get("target_x_m", baseline["x"])) - float(baseline["x"]),
        "final_height_rise_m": float(last["z"]) - float(baseline["z"]),
        "max_abs_lateral_m": max_y, "max_abs_tilt_rad": max_tilt,
        "minimum_root_z_m": minimum_z, "endpoint_stable_dwell_s": dwell,
        "final_speed_mps": float(last["speed"]),
        "final_abs_yaw_rate_rps": abs(float(last["yaw_rate"])),
    }
    if turn:
        progress = float(last["yaw_unwrapped"]) - float(baseline["yaw_unwrapped"])
        metrics.update(yaw_progress_rad=progress, target_yaw_progress_rad=float(conditions["turn_angle_rad"]),
                       maximum_position_drift_m=maximum_drift)
    if stairs:
        metrics.update(stair_progress_metrics(trajectory, conditions, baseline))
    collapsed = (metrics["minimum_root_column_clearance_m"] < float(conditions["minimum_root_z_m"])
                 if stairs else minimum_z < float(conditions["minimum_root_z_m"]))
    left_landing = stairs and any(float(point["x"]) > float(conditions["stair_landing_end_x_m"])
                                  - float(conditions["crossing_margin_m"]) for point in trajectory)
    if has_gap:
        status, reason = "error", "MEASUREMENT_GAP"
    elif max_tilt > float(conditions["fall_tilt_rad"]) or collapsed:
        status, reason = "failed", "FALL_OR_LOCAL_ROOT_COLLAPSE" if stairs else "FALL_OR_ROOT_COLLAPSE"
    elif turn and maximum_drift > float(conditions["turn_position_tolerance_m"]):
        status, reason = "failed", "LEFT_TURN_REGION"
    elif not turn and max_y > float(conditions["corridor_half_width_m"]):
        status, reason = "failed", "LEFT_TEST_CORRIDOR"
    elif left_landing:
        status, reason = "failed", "LEFT_TOP_LANDING"
    elif endpoint_ready(last, conditions, baseline) and dwell + 1e-8 >= float(conditions["stable_dwell_s"]):
        status, reason = "succeeded", "MEASURED_ENDPOINT_AND_STABILITY"
    elif turn:
        status, reason = "failed", "TURN_TARGET_OR_STOP_NOT_MET"
    elif float(last["x"]) < float(conditions["target_x_m"]):
        status, reason = "failed", "TARGET_NOT_REACHED_WITHIN_DURATION"
    else:
        status, reason = "failed", "ENDPOINT_HEIGHT_OR_STABILITY_NOT_MET"
    if stairs:
        metrics["top_landing_stable_pass"] = status == "succeeded"
    return {"status": status, "reason": reason, "metrics": metrics}


def _validate_trial(trial: Mapping[str, Any]) -> None:
    if trial.get("schema_version") != SCHEMA_VERSION or trial.get("record_type") != TRIAL_TYPE:
        raise ValueError("Not a supported measured capability trial")
    if trial.get("actor") not in ("A", "B", "AB") or trial.get("skill") not in ("navigate_flat", "ascend_step", "ascend_stairs", "turn_in_place"):
        raise ValueError("Trial actor or skill is invalid")
    if not isinstance(trial.get("evidence_id"), str) or not trial["evidence_id"]:
        raise ValueError("Trial needs a nonempty evidence_id")
    policy = trial.get("policy", {})
    if not isinstance(policy.get("profile"), str) or not policy["profile"]:
        raise ValueError("Trial needs a policy profile")
    digest = policy.get("sha256", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Trial needs the actual policy SHA256")
    conditions = trial.get("conditions", {})
    if not _finite(conditions.get("step_height_m")) or conditions["step_height_m"] < 0:
        raise ValueError("Trial needs a measured, nonnegative sampled step height")
    if (trial["skill"] in ("ascend_step", "ascend_stairs")) != (conditions["step_height_m"] > 0):
        raise ValueError("Trial skill disagrees with sampled terrain")
    if (trial["skill"] == "ascend_stairs") != (conditions.get("terrain") == "straight_stair_flight"):
        raise ValueError("Stair flight evidence must not be mislabeled as a single step")
    if trial["skill"] == "ascend_stairs":
        from .stair_geometry import validate_stair_conditions
        validate_stair_conditions(conditions)
        expected_bodies = 4 if trial["actor"] == "AB" else 2
        if conditions["support_body_count"] != expected_bodies:
            raise ValueError("Stair wheel-link count disagrees with actor morphology")
    if trial["skill"] == "turn_in_place" and (conditions.get("maneuver") != "turn"
            or not _finite(conditions.get("turn_angle_rad")) or conditions["turn_angle_rad"] == 0):
        raise ValueError("Turning trial needs a nonzero signed target angle")
    for container, hash_key, value_key in ((policy, "control_config_sha256", "control_config"),
                                           (trial.get("robot_asset", {}), "sha256", "manifest")):
        if hash_key in container:
            if value_key not in container or json_sha256(container[value_key]) != container[hash_key]:
                raise ValueError("Capability control/asset fingerprint disagrees with its recorded content")
    # Historical evidence remains reviewable. Never infer an importer choice
    # from its URDF or profile: only new explicitly recorded identities match.
    collision = trial.get("collision_import_identity")
    collision_hash = trial.get("collision_import_sha256")
    if collision is not None or collision_hash is not None:
        options = collision.get("descriptor", {}).get("options") if isinstance(collision, Mapping) else None
        if (not isinstance(options, Mapping) or not options
                or collision.get("sha256") != collision_hash
                or json_sha256(options) != collision_hash):
            raise ValueError("Capability collision import fingerprint disagrees with its recorded options")
    outcome = trial.get("outcome", {})
    if outcome.get("status") not in ("succeeded", "failed", "error") or not outcome.get("reason"):
        raise ValueError("Trial needs an explicit measured outcome, including failures")
    audit = trial.get("execution_audit", {})
    if audit.get("root_pose_writes_after_reset") != 0 or audit.get("root_velocity_writes_after_reset") != 0 or audit.get("joint_state_writes_after_reset") != 0:
        raise ValueError("Trial cannot certify locomotion with state writes after reset")
    if outcome["status"] == "succeeded":
        metrics = outcome.get("metrics", {})
        if trial["skill"] == "turn_in_place":
            progress, target = metrics.get("yaw_progress_rad"), metrics.get("target_yaw_progress_rad")
            progress_valid = (_finite(progress) and _finite(target) and target != 0
                              and (1 if target > 0 else -1) * progress >= abs(target)
                              and abs(progress - target) <= conditions["turn_overshoot_rad"])
        else:
            progress_valid = (_finite(metrics.get("progress_x_m")) and _finite(metrics.get("target_progress_x_m"))
                              and metrics["target_progress_x_m"] > 0
                              and metrics["progress_x_m"] >= metrics["target_progress_x_m"])
        if (not progress_valid or not _finite(metrics.get("endpoint_stable_dwell_s"))
                or not _finite(conditions.get("stable_dwell_s"))
                or metrics["endpoint_stable_dwell_s"] + 1e-8 < conditions["stable_dwell_s"]):
            raise ValueError("Successful trial lacks measured progress and stable endpoint evidence")
        if trial["skill"] == "ascend_stairs":
            if (metrics.get("top_landing_stable_pass") is not True
                    or metrics.get("final_top_landing_geometry_reached") is not True
                    or metrics.get("final_all_wheel_centres_on_landing") is not True
                    or metrics.get("maximum_all_wheel_centres_riser_index") != conditions["stair_count"]):
                raise ValueError("Successful stair trial lacks full-flight landing and wheel geometry evidence")


def build_catalogue(paths: Iterable[str | Path]) -> dict[str, Any]:
    """Aggregate actual trial JSON; reject duplicate IDs with conflicting data."""
    files: set[Path] = set()
    for value in paths:
        path = Path(value).expanduser()
        if path.is_dir():
            files.update(path.rglob("trial.json"))
        elif path.is_file():
            files.add(path)
        else:
            raise FileNotFoundError(path)
    trials: dict[str, dict[str, Any]] = {}
    for path in sorted(files):
        trial = json.loads(path.read_text(encoding="utf-8"))
        _validate_trial(trial)
        summary = {key: value for key, value in trial.items() if key not in ("trajectory", "warmup_trajectory")}
        summary["source_path"] = str(path.resolve())
        summary["source_sha256"] = file_sha256(path)
        prior = trials.get(summary["evidence_id"])
        if prior is not None and prior["source_sha256"] != summary["source_sha256"]:
            raise ValueError(f"Conflicting trial evidence_id: {summary['evidence_id']}")
        trials[summary["evidence_id"]] = summary
    return {"schema_version": SCHEMA_VERSION, "evidence_type": EVIDENCE_TYPE,
            "limitation": LIMITATION, "trials": list(trials.values())}


def load_catalogue(path: str | Path | None) -> dict[str, Any]:
    """Load evidence, or return an explicitly empty catalogue when unconfigured."""
    if path is None:
        return {"schema_version": SCHEMA_VERSION, "evidence_type": EVIDENCE_TYPE,
                "limitation": LIMITATION, "trials": []}
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION or data.get("evidence_type") != EVIDENCE_TYPE or not isinstance(data.get("trials"), list):
        raise ValueError("Not a supported measured skill catalogue")
    seen = set()
    for trial in data["trials"]:
        _validate_trial(trial)
        if trial["evidence_id"] in seen:
            raise ValueError("Duplicate capability evidence_id")
        seen.add(trial["evidence_id"])
    return data


def _same_condition(left: Any, right: Any) -> bool:
    if _finite(left) and _finite(right):
        return math.isclose(float(left), float(right), rel_tol=0., abs_tol=1e-6)
    return type(left) is type(right) and left == right


def evaluate_capability(
    catalogue: Mapping[str, Any], actor: str, policy_profile: str,
    skill: str, conditions: Mapping[str, Any], *, policy_sha256: str | None = None,
    control_config_sha256: str | None = None, robot_asset_sha256: str | None = None,
    collision_import_sha256: str | None = None, require_collision_import_identity: bool = False,
) -> dict[str, Any]:
    """Find exact sampled conditions, never infer support for smaller heights.

    A caller must provide the height even for flat travel. Other requested
    conditions must also match. Returned full conditions expose assumptions the
    caller did not verify (speed, terrain width, policy rate, etc.).
    """
    base = {"actor": actor, "policy_profile": policy_profile, "skill": skill,
            "requested_conditions": dict(conditions), "limitation": LIMITATION,
            "policy_hash_verified": policy_sha256 is not None,
            "control_config_hash_verified": control_config_sha256 is not None,
            "robot_asset_hash_verified": robot_asset_sha256 is not None,
            "collision_import_hash_verified": collision_import_sha256 is not None,
            "collision_import_scope": "Recorded importer options only; not an authored-USD/PhysX shape certificate."}
    if require_collision_import_identity and (not isinstance(collision_import_sha256, str)
            or len(collision_import_sha256) != 64 or any(c not in "0123456789abcdef" for c in collision_import_sha256)):
        return {**base, "status": "unknown", "reason": "CURRENT_COLLISION_IMPORT_IDENTITY_UNAVAILABLE",
                "evidence_ids": [], "samples": []}
    if not _finite(conditions.get("step_height_m")):
        return {**base, "status": "unknown", "reason": "STEP_HEIGHT_NOT_SPECIFIED", "evidence_ids": [], "samples": []}
    if skill == "ascend_stairs" and any(key not in conditions for key in
            ("stair_count", "stair_riser_height_m", "stair_tread_depth_m", "platform_width_m")):
        return {**base, "status": "unknown", "reason": "STAIR_GEOMETRY_NOT_SPECIFIED", "evidence_ids": [], "samples": []}
    matches, unrecorded_collision = [], []
    for trial in catalogue.get("trials", []):
        if trial["actor"] != actor or trial["policy"]["profile"] != policy_profile or trial["skill"] != skill:
            continue
        if policy_sha256 is not None and trial["policy"]["sha256"] != policy_sha256:
            continue
        if control_config_sha256 is not None and trial["policy"].get("control_config_sha256") != control_config_sha256:
            continue
        if robot_asset_sha256 is not None and trial.get("robot_asset", {}).get("sha256") != robot_asset_sha256:
            continue
        if not all(key in trial["conditions"] and _same_condition(value, trial["conditions"][key]) for key, value in conditions.items()):
            continue
        if collision_import_sha256 is not None:
            if trial.get("collision_import_sha256") is None:
                unrecorded_collision.append(trial["evidence_id"])
                continue
            if trial.get("collision_import_sha256") != collision_import_sha256:
                continue
        matches.append({"evidence_id": trial["evidence_id"], "policy_sha256": trial["policy"]["sha256"],
                        "control_config_sha256": trial["policy"].get("control_config_sha256"),
                        "robot_asset_sha256": trial.get("robot_asset", {}).get("sha256"),
                        "collision_import_sha256": trial.get("collision_import_sha256"),
                        "robot_collision_policy": trial.get("robot_collision_policy", "unrecorded"),
                        "collision_import_recorded": trial.get("collision_import_sha256") is not None,
                        "conditions": trial["conditions"], "outcome": trial["outcome"],
                        "unchecked_condition_keys": sorted(set(trial["conditions"]) - set(conditions))})
    statuses = {sample["outcome"]["status"] for sample in matches} - {"error"}
    status = ("mixed" if statuses == {"succeeded", "failed"} else "supported_by_samples" if statuses == {"succeeded"}
              else "failed_in_samples" if statuses == {"failed"} else "unknown")
    reason = ("EXACT_POINT_SAMPLES" if statuses else "COLLISION_IMPORT_UNRECORDED_IN_MATCHING_SAMPLES"
              if unrecorded_collision else "NO_VALID_MATCHING_POINT_SAMPLE")
    return {**base, "status": status, "reason": reason,
            "collision_import_unrecorded_evidence_ids": unrecorded_collision,
            "evidence_ids": [sample["evidence_id"] for sample in matches], "samples": matches}
