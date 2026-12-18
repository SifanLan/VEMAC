"""ONNX policy locomotion for the live Isaac mission.

This module deliberately imports Isaac/Torch only when ``PolicyMotion`` is
constructed, after ``AppLauncher`` and ``SimulationContext.reset()``.  Active
articulations move exclusively through joint actuator commands.  Root and joint
state writes occur only at initial placement or a morphology asset replacement;
the audit records every such write.

Inactive assets remain registered with PhysX (changing the articulation graph
would invalidate tensor handles).  They are hidden, parked outside the mission,
have gravity disabled on every rigid link, and receive zero joint torque.  Their
root poses are never repeatedly pinned, nor are active robots given balance
assistance through root poses, root velocities, or external forces.
"""

from __future__ import annotations

import math
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence


def quaternion_euler(quaternion: Sequence[float]) -> tuple[float, float, float]:
    """Return roll, pitch, yaw in radians for Isaac's w,x,y,z quaternion."""
    w, x, y, z = (float(value) for value in quaternion)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid articulation quaternion")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def parse_reset_pose(pose: Any, default_height: float) -> tuple[float, float, float, float]:
    """Normalize a transition pose to x,y,z,yaw.

    Lists of length three are [x,y,yaw], length four are [x,y,z,yaw].  A mapping
    may instead provide x/y/yaw/z keys, or a ``pose`` [x,y,yaw] plus optional z.
    """
    if isinstance(pose, Mapping):
        if "pose" in pose:
            x, y, yaw = pose["pose"]
            z = pose.get("z", default_height)
        else:
            x, y = pose["x"], pose["y"]
            yaw, z = pose.get("yaw", 0.0), pose.get("z", default_height)
    elif len(pose) == 3:
        x, y, yaw = pose
        z = default_height
    elif len(pose) == 4:
        x, y, z, yaw = pose
    else:
        raise ValueError("Pose must be [x,y,yaw], [x,y,z,yaw], or a pose mapping")
    result = tuple(float(value) for value in (x, y, z, yaw))
    if not all(math.isfinite(value) for value in result):
        raise ValueError("Transition pose must contain finite numbers")
    return result


def reset_orientation(pose: Any, yaw: float) -> tuple[float, float, float, float]:
    """Preserve measured attitude at a morphology change, with yaw-only fallback.

    A measured quaternion takes precedence over Euler fields, which may be
    rounded or stale. Normalize without changing its represented orientation;
    reject invalid feedback before touching any articulation.
    """
    if isinstance(pose, Mapping) and "quaternion_wxyz" in pose:
        quaternion = tuple(float(value) for value in pose["quaternion_wxyz"])
        if len(quaternion) != 4 or not all(math.isfinite(value) for value in quaternion):
            raise ValueError("Transition quaternion must contain four finite values")
        norm = math.sqrt(sum(value * value for value in quaternion))
        if norm < 1e-9:
            raise ValueError("Transition quaternion must have nonzero norm")
        return tuple(value / norm for value in quaternion)
    roll = float(pose.get("roll", 0.0)) if isinstance(pose, Mapping) else 0.0
    pitch = float(pose.get("pitch", 0.0)) if isinstance(pose, Mapping) else 0.0
    if not all(math.isfinite(value) for value in (roll, pitch, yaw)):
        raise ValueError("Transition attitude must contain finite numbers")
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


def joint_transfer_plan(
    joint_names: Mapping[str, Sequence[str]], mode: str,
) -> dict[str, list[tuple[int, str, int, str]]]:
    """Map measured joints by asset name, never by articulation or policy order.

    D1h A owns the FL/FR joints and B owns RL/RR. Isaac can enumerate those
    joints differently from both the URDF and policy, so every destination is
    resolved explicitly. Missing or duplicate names abort before replacement.
    Entries are (destination index, source actor, source index, joint name).
    """
    if mode not in {"SPLIT", "COMBINED"}:
        raise ValueError(f"Unsupported morphology: {mode}")
    if set(joint_names) != {"A", "B", "AB"}:
        raise ValueError("Joint transfer requires A, B and AB joint names")
    indices = {}
    for actor, names in joint_names.items():
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate articulation joint names for {actor}")
        indices[actor] = {name: index for index, name in enumerate(names)}
    plan = {}
    for target in (("AB",) if mode == "COMBINED" else ("A", "B")):
        entries = []
        for target_index, name in enumerate(joint_names[target]):
            owner = "A" if name.startswith(("FL_", "FR_")) else (
                "B" if name.startswith(("RL_", "RR_")) else None)
            if owner is None or (target != "AB" and owner != target):
                raise ValueError(f"Unexpected joint ownership for {target}: {name}")
            source = owner if target == "AB" else "AB"
            if name not in indices[source]:
                raise ValueError(f"Cannot preserve {target}.{name}: missing from {source}")
            entries.append((target_index, source, indices[source][name], name))
        if not entries:
            raise ValueError(f"No joints available to preserve for {target}")
        plan[target] = entries
    return plan


DOCKING_GUARD_DEFAULTS = {
    "dock_surface_gap_max": .006, "dock_surface_penetration_tolerance": .003,
    "dock_lateral_tolerance": .012, "dock_vertical_tolerance": .015,
    "dock_yaw_tolerance": .05, "dock_tilt_tolerance": .08,
    "dock_settle_speed": .07, "dock_relative_speed": .06,
    "dock_settle_yaw_rate": .10,
    "dock_handoff_position_tolerance": .003,
    "dock_handoff_orientation_tolerance": .08,
}


def docking_transition_check(
    states: Mapping[str, Mapping[str, Any]], parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Independent backend guard against replacing separated/moving halves.

    The mission layer owns the continuous settling dwell. This final check
    remeasures current physics just before the irreversible model replacement;
    no passed waypoint, command result or caller-provided alignment is trusted.
    """
    from mission_sim.docking_geometry import load_docking_geometry

    parameters = parameters or {}
    limits = {key: float(parameters.get(key, default)) for key, default in DOCKING_GUARD_DEFAULTS.items()}
    # Physical replacement cannot be made permissive by a scenario override.
    limits["dock_surface_gap_max"] = min(limits["dock_surface_gap_max"], .006)
    limits["dock_handoff_position_tolerance"] = min(limits["dock_handoff_position_tolerance"], .003)
    limits["dock_handoff_orientation_tolerance"] = min(limits["dock_handoff_orientation_tolerance"], .08)
    if any(not math.isfinite(value) or value <= 0. for value in limits.values()):
        raise ValueError("Docking guard tolerances must be finite and positive")
    measured = load_docking_geometry().measure(states)
    velocities = [tuple(float(value) for value in states[actor]["linear_velocity"]) for actor in ("A", "B")]
    speeds = [float(states[actor]["speed"]) for actor in ("A", "B")]
    yaw_rates = [float(states[actor]["yaw_rate"]) for actor in ("A", "B")]
    if (any(len(velocity) != 3 for velocity in velocities)
            or not all(math.isfinite(value) for value in (*velocities[0], *velocities[1], *speeds, *yaw_rates))):
        raise ValueError("Docking guard requires finite measured velocities")
    measured.update({"max_speed": max(abs(value) for value in speeds),
                     "relative_speed": math.dist(*velocities),
                     "max_yaw_rate": max(abs(value) for value in yaw_rates)})
    rejected = []
    if not all(states[actor].get("active", False) for actor in ("A", "B")):
        rejected.append("both_halves_must_be_active")
    if not (-limits["dock_surface_penetration_tolerance"] <= measured["surface_gap"] <= limits["dock_surface_gap_max"]):
        rejected.append("surface_gap")
    for metric, key in (("lateral_error", "dock_lateral_tolerance"),
                        ("vertical_error", "dock_vertical_tolerance"),
                        ("yaw_error", "dock_yaw_tolerance"),
                        ("roll_error", "dock_tilt_tolerance"),
                        ("pitch_error", "dock_tilt_tolerance"),
                        ("max_speed", "dock_settle_speed"),
                        ("relative_speed", "dock_relative_speed"),
                        ("max_yaw_rate", "dock_settle_yaw_rate")):
        if not math.isfinite(measured[metric]) or abs(measured[metric]) > limits[key]:
            rejected.append(metric)
    if measured["handoff_position_error"] > limits["dock_handoff_position_tolerance"]:
        rejected.append("handoff_position_error")
    if measured["handoff_orientation_error"] > limits["dock_handoff_orientation_tolerance"]:
        rejected.append("handoff_orientation_error")
    return {"accepted": not rejected, "rejected_checks": rejected, "measured": measured, "limits": limits,
            "expected_pose": load_docking_geometry().combined_pose(states)}


def docking_insertion_check(states: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Authorize only the final, coaxial insertion of coarse latch envelopes.

    Those three preexisting interface pairs are simplified envelopes that
    overlap in the native assembled D1. All wheels, housings, terrain and other
    robot collisions keep their original policy. This gate is independent of
    the mission's explicit docking-operation authorization.
    """
    from mission_sim.docking_geometry import load_docking_geometry
    measured = load_docking_geometry().measure(states)
    rejected = []
    if not all(states[actor].get("active", False) and states[actor].get("upright", False)
               for actor in ("A", "B")):
        rejected.append("active_upright_halves")
    if not (-.003 <= measured["surface_gap"] and measured["coarse_surface_gap"] <= .025
            and measured["collision_clearance"] <= .015):
        rejected.append("insertion_distance_window")
    for metric, maximum in (("lateral_error", .012), ("vertical_error", .015),
                            ("yaw_error", .05), ("roll_error", .08), ("pitch_error", .08)):
        if abs(measured[metric]) > maximum:
            rejected.append(metric)
    for actor in ("A", "B"):
        speed, yaw_rate = float(states[actor]["speed"]), float(states[actor]["yaw_rate"])
        if not all(math.isfinite(v) for v in (speed, yaw_rate)) or abs(speed) > .15 or abs(yaw_rate) > .10:
            rejected.append(f"{actor}_insertion_speed")
    return {"accepted": not rejected, "rejected_checks": rejected, "measured": measured,
            "activation_scope": "explicit_dock_operation_and_coaxial_final_25mm_before_latch_envelope"}


def split_transition_check(
    states: Mapping[str, Mapping[str, Any]], poses: Mapping[str, Any],
    parameters: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Reject a split that moves either half away from its current D1 link.

    The request is checked independently against live AB feedback. The backend
    uses the recomputed poses, attitude and root-link velocities after acceptance,
    so the caller cannot inject either a distant spawn or a velocity impulse.
    """
    from mission_sim.docking_geometry import load_docking_geometry

    parameters = parameters or {}
    ab = states["AB"]
    expected = load_docking_geometry().split_poses_from_combined(ab)
    limits = {"position": .001, "orientation": .001,
              "speed": float(parameters.get("split_settle_speed", .07)),
              "yaw_rate": float(parameters.get("split_settle_yaw_rate", .10))}
    if any(not math.isfinite(value) or value <= 0. for value in limits.values()):
        raise ValueError("Split guard limits must be finite and positive")
    rejected, errors = [], {}
    if not ab.get("active", False) or not ab.get("upright", False):
        rejected.append("combined_robot_must_be_active_and_upright")
    for key in ("speed", "yaw_rate"):
        value = float(ab[key])
        if not math.isfinite(value) or abs(value) > limits[key]:
            rejected.append(key)
    for actor in ("A", "B"):
        requested = parse_reset_pose(poses[actor], expected[actor]["z"])
        wanted = parse_reset_pose(expected[actor], expected[actor]["z"])
        requested_q = reset_orientation(poses[actor], requested[3])
        wanted_q = reset_orientation(expected[actor], wanted[3])
        dot = abs(sum(a*b for a, b in zip(requested_q, wanted_q)))
        errors[actor] = {"position": math.dist(requested[:3], wanted[:3]),
                         "orientation": 2. * math.acos(min(1., dot))}
        for key, error in errors[actor].items():
            if error > limits[key]:
                rejected.append(f"{actor}_{key}")
    return {"accepted": not rejected, "rejected_checks": rejected,
            "errors": errors, "limits": limits, "expected_poses": expected}


class _SingleThreadOnnxPolicy:
    """Bound CPU inference resources for the small 100 Hz locomotion nets.

    The legacy wrapper leaves ONNX Runtime's CPU thread count automatic. On a
    many-core simulation host each session can then create a large worker pool,
    competing with PhysX and making a tiny network slower. This local wrapper
    retains the observation/history interface and does not change old demos.
    """

    def __init__(self, path: str):
        import numpy as np
        import onnxruntime as ort
        import torch

        self.np, self.torch = np, torch
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Inputs arrive on CPU from the articulation tensor interface and these
        # networks are small. Avoid introducing a second CUDA context/provider.
        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CPUExecutionProvider is required for the live motion driver")
        self.session = ort.InferenceSession(path, sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 2 or not outputs:
            raise ValueError(f"Expected observation/history inputs and action output in {path}")
        self.input_names = [item.name for item in inputs]
        self.output_name = outputs[0].name
        self.providers = self.session.get_providers()
        self.calls, self.wall_time_s = 0, 0.0
        print(f"[INFO]: Live locomotion ONNX: {path}")
        print(
            f"[INFO]: ONNX providers={self.providers}, intra_op_threads=1, inter_op_threads=1, "
            f"inputs={[(item.name, item.shape) for item in inputs]}, output={self.output_name}"
        )

    def __call__(self, obs: Any, obs_history: Any) -> Any:
        started = time.perf_counter()
        inputs = {
            self.input_names[0]: obs.detach().cpu().numpy().astype(self.np.float32, copy=False),
            self.input_names[1]: obs_history.detach().cpu().numpy().astype(self.np.float32, copy=False),
        }
        action = self.session.run([self.output_name], inputs)[0]
        result = self.torch.from_numpy(action).to(device=obs.device, dtype=self.torch.float32)
        self.calls += 1
        self.wall_time_s += time.perf_counter() - started
        return result


class PolicyMotion:
    """Drive A/B D1h and AB D1 articulations using their existing policies.

    Call order per physics step is ``step_policy`` -> ``sim.step`` -> ``update``.
    ``read_states`` returns measured physics state, never command estimates.
    Commands are robot-frame [vx,vy,yaw_rate]; separate tensors and observation
    histories prevent one D1h's commands or state contaminating the other.
    """

    def __init__(
        self,
        sim: Any,
        robots: Mapping[str, Any],
        joint_names: Mapping[str, Sequence[str]],
        *,
        policy_dt: float | None = None,
        d1h_profile: str = "flat",
        d1_profile: str = "flat_lab",
        d1h_policy_path: str | None = None,
        d1_policy_path: str | None = None,
        spawn_heights: Mapping[str, float] | None = None,
        docking_parameters: Mapping[str, Any] | None = None,
        environment_conditions: Mapping[str, Any] | None = None,
        policy_telemetry_enabled: bool = False,
        initial_mode: str = "SPLIT",
        dock_posture_mode: str = "disabled",
        dock_posture_response_gain: float | None = None,
        dock_posture_calibration_id: str | None = None,
    ):
        import torch
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

        from ddt_lab.morphology.d1_adapter import D1_POLICY_PROFILES, OfficialD1Adapter
        from ddt_lab.morphology.d1h_adapter import D1H_POLICY_PROFILES, OfficialD1hAdapter

        if set(robots) != {"A", "B", "AB"}:
            raise ValueError("Expected exactly the A, B and AB articulations")
        if initial_mode not in ("SPLIT", "COMBINED"):
            raise ValueError("initial_mode must be SPLIT or COMBINED")
        self.initial_mode = initial_mode
        from .docking_posture import DockingPosture
        self._docking_posture = DockingPosture(dock_posture_mode, dock_posture_response_gain,
                                                dock_posture_calibration_id)
        self._docking_posture_targets = {}
        self._docking_posture_native_feedback = None
        if policy_dt is not None and (policy_dt <= 0 or not math.isfinite(policy_dt)):
            raise ValueError("policy_dt must be finite and positive")
        self.sim, self.robots = sim, dict(robots)
        self.torch = torch
        self.Usd, self.UsdGeom = Usd, UsdGeom
        self.PhysxSchema, self.UsdPhysics = PhysxSchema, UsdPhysics
        self.policy_dt = float(policy_dt) if policy_dt is not None else .01
        self.profiles = {
            "A": D1H_POLICY_PROFILES[d1h_profile],
            "B": D1H_POLICY_PROFILES[d1h_profile],
            "AB": D1_POLICY_PROFILES[d1_profile],
        }
        self.policy_dt_by_actor = {actor: float(policy_dt if policy_dt is not None else profile.policy_dt)
                                   for actor, profile in self.profiles.items()}
        self._policy_joint_names = {actor: list(names) for actor, names in joint_names.items()}
        self._profile_catalogues = {"A": D1H_POLICY_PROFILES, "B": D1H_POLICY_PROFILES, "AB": D1_POLICY_PROFILES}
        self._asset_fingerprints = {}
        self._policy_switch_events = []
        self.environment_conditions = dict(environment_conditions or {})
        paths = {
            "D1h": d1h_policy_path or self.profiles["A"].policy_path,
            "D1": d1_policy_path or self.profiles["AB"].policy_path,
        }
        for name, path in paths.items():
            if not Path(path).is_file():
                raise FileNotFoundError(f"{name} locomotion policy does not exist: {path}")
        # Stateless ONNX sessions can be shared. Adapter histories cannot.
        d1h_policy = _SingleThreadOnnxPolicy(paths["D1h"])
        d1_policy = _SingleThreadOnnxPolicy(paths["D1"])
        self.policies = {"A": d1h_policy, "B": d1h_policy, "AB": d1_policy}
        self._policy_sessions = {str(Path(paths["D1h"]).resolve()): d1h_policy,
                                 str(Path(paths["D1"]).resolve()): d1_policy}
        self._actor_policy_paths = {actor: paths["D1" if actor == "AB" else "D1h"] for actor in robots}
        self.policy_paths = paths
        self.commands = {
            actor: torch.zeros((1, 3), dtype=torch.float32, device=robot.device)
            for actor, robot in self.robots.items()
        }
        self.adapters = {
            actor: OfficialD1hAdapter(
                actor, self.robots[actor], list(joint_names[actor]),
                self.commands[actor], profile=self.profiles[actor], wheel_mode="effort",
                policy_dt=self.policy_dt_by_actor[actor],
            )
            for actor in ("A", "B")
        }
        self.adapters["AB"] = OfficialD1Adapter(
            "AB", self.robots["AB"], self.commands["AB"], self.profiles["AB"],
            policy_dt=self.policy_dt_by_actor["AB"],
        )
        self.mode: str | None = None
        self.active: set[str] = set()
        self._last_policy = {actor: -math.inf for actor in robots}
        self._policy_steps = {actor: 0 for actor in robots}
        self._root_writes = {actor: 0 for actor in robots}
        self._root_velocity_writes = {actor: 0 for actor in robots}
        self._joint_state_writes = {actor: 0 for actor in robots}
        self._joint_transfer_events: list[dict[str, Any]] = []
        self._docking_guard_events: list[dict[str, Any]] = []
        self._docking_handoff_events: list[dict[str, Any]] = []
        self._split_guard_events: list[dict[str, Any]] = []
        self._transition_readback_events: list[dict[str, Any]] = []
        self._link_location_events: list[dict[str, Any]] = []
        self._split_collision_events: list[dict[str, Any]] = []
        self._split_collision_filter_active = False
        self._interface_filter_phase = None
        self._docking_authorized = False
        self._docking_authorization_events = []
        self._docking_insertion_diagnostics = {
            "evaluations": 0, "accepted": 0, "rejected_checks": {},
            "near_window_first": None, "changes": [], "dropped_changes": 0,
        }
        self._split_filter_restore_gap = .02
        self._split_contact_pairs: dict[str, dict] = {}
        self._contact_report_summary = {"callbacks": 0, "headers": 0, "contact_data": 0,
                                        "split_headers": 0, "split_contact_data": 0,
                                        "sample_headers": [], "split_sample_headers": []}
        self._policy_telemetry_enabled = bool(policy_telemetry_enabled)
        self._policy_contacts = {"physical_time": None, "pairs": []}
        self._last_policy_contact_sample = -math.inf
        self._docking_parameters = dict(docking_parameters or {})
        self._mode_events: list[dict[str, Any]] = []
        self._root_write_events: list[dict[str, Any]] = []
        self._clock = 0.0
        self._gravity_attributes: dict[str, list[Any]] = {}
        self._parked_origins: dict[str, tuple[float, float, float]] = {}
        # Dormant assets may initially be authored below the floor. Their
        # initial root height is a parking location, never an active spawn pose.
        self._default_heights = {"A": 0.48, "B": 0.48, "AB": 0.60}
        if spawn_heights is not None:
            unknown_heights = set(spawn_heights) - set(self.robots)
            if unknown_heights:
                raise ValueError(f"Unknown actors in spawn_heights: {sorted(unknown_heights)}")
            self._default_heights.update({actor: float(value) for actor, value in spawn_heights.items()})
        if any(not math.isfinite(value) or value <= 0.0 for value in self._default_heights.values()):
            raise ValueError("Active spawn heights must be finite and positive")
        self._zero_efforts = {
            actor: torch.zeros_like(robot.data.default_joint_pos)
            for actor, robot in self.robots.items()
        }
        self._indices = {
            actor: torch.arange(robot.num_instances, dtype=torch.int32, device=robot.device)
            for actor, robot in self.robots.items()
        }
        # Capture gravity flags before changing them. No collisions are disabled.
        for actor, robot in self.robots.items():
            prim = self.sim.stage.GetPrimAtPath(robot.cfg.prim_path)
            if not prim.IsValid():
                raise RuntimeError(f"Missing articulation prim: {robot.cfg.prim_path}")
            entries = []
            for child in Usd.PrimRange(prim):
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    api = PhysxSchema.PhysxRigidBodyAPI(child)
                    if not api:
                        api = PhysxSchema.PhysxRigidBodyAPI.Apply(child)
                    attribute = api.GetDisableGravityAttr()
                    original = bool(attribute.Get()) if attribute else False
                    if not attribute:
                        attribute = api.CreateDisableGravityAttr(original)
                    entries.append((attribute, original))
            if not entries:
                raise RuntimeError(f"No rigid body links found for {actor}; cannot park it safely")
            self._gravity_attributes[actor] = entries
        # Only the two interlocking interface boxes overlap at the installed
        # D1 spacing. Their original imported link prims are editable rigid
        # bodies even when their collider geometry is an instance proxy. Keep
        # every body, wheel, floor and obstacle collision enabled during split.
        self._split_interface_paths = {
            actor: f"{self.robots[actor].cfg.prim_path}/{prefix}_docking_link"
            for actor, prefix in (("A", "F"), ("B", "R"))
        }
        for path in self._split_interface_paths.values():
            prim = self.sim.stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"Missing docking rigid link for in-place split: {path}")
        # Actual PhysX contact reporting also identified the rear latch box
        # catching the front lower belly box as the two balancing halves pitch.
        # The source link has exactly one collider; the target is the specific
        # lower box, not the front body as a whole. This only models clearance
        # of the simplified interlocking geometry during physical withdrawal.
        lower_boxes = {actor: f"{self.robots[actor].cfg.prim_path}/{prefix}_base_link/collisions/mesh_1/box"
                       for actor, prefix in (("A", "F"), ("B", "R"))}
        for path in lower_boxes.values():
            box_prim = self.sim.stage.GetPrimAtPath(path)
            if not box_prim.IsValid() or not box_prim.HasAPI(UsdPhysics.CollisionAPI):
                raise RuntimeError(f"Missing lower latch-clearance collider: {path}")
        self._split_filtered_pairs = [
            {"source": self._split_interface_paths["A"], "target": self._split_interface_paths["B"],
             "reason": "interlocking_latch_box_overlap"},
            {"source": self._split_interface_paths["B"], "target": lower_boxes["A"],
             "reason": "measured_rear_latch_to_front_lower_box_contact"},
            {"source": self._split_interface_paths["A"], "target": lower_boxes["B"],
             "reason": "symmetric_front_latch_to_rear_lower_box_clearance"},
        ]
        self._split_filter_original = None
        import carb
        from omni.physx import get_physx_simulation_interface
        self._contact_settings = carb.settings.get_settings()
        self._contact_processing_original = self._contact_settings.get("/physics/disableContactProcessing")
        # IsaacLab disables processing until a ContactSensor is constructed.
        # URDF activate_contact_sensors alone only authors the reporter APIs;
        # it does not turn delivery of these diagnostic reports back on.
        self._contact_settings.set_bool("/physics/disableContactProcessing", False)
        self._split_contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_split_contacts)

    def _on_split_contacts(self, headers: Any, data: Any) -> None:
        """Record actual cross-half contacts for drift exclusion and filter audit."""
        from pxr import PhysicsSchemaTools
        summary = self._contact_report_summary
        summary["callbacks"] += 1
        summary["headers"] += len(headers)
        summary["contact_data"] += len(data)
        def sample(header):
            return {**{key: str(PhysicsSchemaTools.intToSdfPath(getattr(header, key)))
                       for key in ("actor0", "actor1", "collider0", "collider1")},
                    "num_contact_data": int(header.num_contact_data), "type": int(header.type)}
        for header in headers[:max(0, 4-len(summary["sample_headers"]))]:
            summary["sample_headers"].append(sample(header))
        if (self._policy_telemetry_enabled
                and self._clock >= self._last_policy_contact_sample + .5):
            prefixes = [str(self.robots[actor].cfg.prim_path) + "/" for actor in self.active]
            pairs = []
            for header in headers:
                pair = sample(header)
                if not any(pair[key].startswith(prefix) for key in ("actor0", "actor1")
                           for prefix in prefixes) or not header.num_contact_data:
                    continue
                points = [data[index] for index in range(header.contact_data_offset,
                                                        header.contact_data_offset + header.num_contact_data)]
                pair["minimum_separation"] = min(float(point.separation) for point in points)
                pair["maximum_impulse"] = max(math.sqrt(sum(float(v)**2 for v in point.impulse))
                                               for point in points)
                pair["positions"] = [[float(v) for v in point.position] for point in points[:4]]
                pairs.append(pair)
                if len(pairs) >= 24:
                    break
            self._policy_contacts = {"physical_time": self._clock, "pairs": pairs}
            self._last_policy_contact_sample = self._clock
        if self._split_collision_filter_active:
            summary["split_headers"] += len(headers)
            summary["split_contact_data"] += len(data)
            for header in headers[:max(0, 8-len(summary["split_sample_headers"]))]:
                summary["split_sample_headers"].append(sample(header))
        prefixes = {actor: str(self.robots[actor].cfg.prim_path) + "/" for actor in ("A", "B")}
        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(getattr(header, key)))
                      for key in ("actor0", "actor1")]
            owners = [next((actor for actor, prefix in prefixes.items() if path.startswith(prefix)), None)
                      for path in actors]
            if set(owners) != {"A", "B"} or not header.num_contact_data:
                continue
            colliders = [str(PhysicsSchemaTools.intToSdfPath(getattr(header, key)))
                         for key in ("collider0", "collider1")]
            key = " | ".join(sorted(colliders))
            points = [data[index] for index in range(header.contact_data_offset,
                                                     header.contact_data_offset + header.num_contact_data)]
            minimum = min(float(point.separation) for point in points)
            impulse = max(math.sqrt(sum(float(value)**2 for value in point.impulse)) for point in points)
            first = key not in self._split_contact_pairs
            pair = self._split_contact_pairs.setdefault(key, {
                "actors": actors, "colliders": colliders, "first_sim_time": self._clock,
                "reports": 0, "minimum_separation": minimum, "maximum_impulse": impulse,
                "interface_filter_phase_at_first_contact": self._interface_filter_phase,
            })
            pair.update(last_sim_time=self._clock, reports=pair["reports"] + 1,
                        minimum_separation=min(pair["minimum_separation"], minimum),
                        maximum_impulse=max(pair["maximum_impulse"], impulse))
            if first:
                print("[LIVE] SPLIT_CROSS_CONTACT " + json.dumps(pair), flush=True)

    def close(self) -> None:
        """Release diagnostics and restore this process's contact-report flag."""
        self._split_contact_subscription = None
        self._contact_settings.set("/physics/disableContactProcessing", self._contact_processing_original)

    @property
    def active_actors(self) -> tuple[str, ...]:
        return tuple(actor for actor in ("A", "B", "AB") if actor in self.active)

    def _visible(self, actor: str, visible: bool) -> None:
        prim = self.sim.stage.GetPrimAtPath(self.robots[actor].cfg.prim_path)
        imageable = self.UsdGeom.Imageable(prim)
        if visible:
            from mission_sim.isaac_scene import _apply_robot_colors
            _apply_robot_colors(self.sim.stage, {actor: self.robots[actor].cfg.prim_path})
        imageable.MakeVisible() if visible else imageable.MakeInvisible()

    def policy_metadata(self, actor: str, profile_name: str | None = None) -> dict:
        """Record separate control, asset and actual-config import identities.

        The existing control hash still covers adapter/control settings only.
        Import options are read from this actor's actual cfg.spawn and have
        their own hash; neither hash certifies authored USD or PhysX shapes.
        """
        from ddt_lab.morphology.policy_metadata import profile_control_spec, profile_control_sha256
        from mission_sim.skill_capabilities import file_sha256, robot_asset_fingerprint
        from mission_sim.collision_identity import collision_import_identity, validate_robot_collision_policy

        if actor not in self.robots:
            raise ValueError("Unknown motion actor")
        selected = self.profiles[actor].name if profile_name is None else profile_name
        profile = self._profile_catalogues[actor][selected]
        current = selected == self.profiles[actor].name
        period = self.policy_dt_by_actor[actor] if current else profile.policy_dt
        path = self._actor_policy_paths[actor] if current else profile.policy_path
        if actor not in self._asset_fingerprints:
            self._asset_fingerprints[actor] = robot_asset_fingerprint(self.robots[actor].cfg.spawn.asset_path)
        import_identity = collision_import_identity(self.robots[actor].cfg.spawn)
        recorded_policy = getattr(self.robots[actor], "_mission_robot_collision_policy", None)
        collision_policy = validate_robot_collision_policy("profile_default" if recorded_policy is None else recorded_policy)
        kwargs = {"policy_dt": period, "wheel_mode": None if actor == "AB" else "effort"}
        metadata = {"actor": actor, "profile": selected, "policy_sha256": file_sha256(path),
                "control_config_sha256": profile_control_sha256(profile, **kwargs),
                "control_config": profile_control_spec(profile, **kwargs),
                "robot_asset_sha256": self._asset_fingerprints[actor]["sha256"],
                "robot_collision_policy": collision_policy,
                "collision_policy_source": "scene_actor_annotation" if recorded_policy is not None else "unrecorded_legacy_profile_default_assumption",
                "collision_import_sha256": import_identity["sha256"],
                "collision_import_identity": import_identity,
                "environment_conditions": dict(getattr(self, "environment_conditions", {})),
                "policy_dt_s": period, "physics_dt_s": self.sim.get_physics_dt(),
                "config_status": profile.config_status, "timing_basis": profile.timing_basis}
        posture = getattr(self, "_docking_posture", None)
        if actor == "B" and posture is not None and posture.mode != "disabled":
            metadata["experimental_docking_posture"] = posture.config()
            state, offsets = posture.status(), posture.offsets()
            metadata["experimental_docking_posture_state"] = state
            # This identity describes the selected nominal adapter/profile,
            # including prospective profiles before a stopped policy switch.
            # Merely enabling the docking skill does not change that complete
            # contract: its applied target is nominal + an exact zero offset.
            # A nonzero or unknown residual must still reject old samples.
            values = [state.get("calf_offset_rad"), state.get("thigh_offset_rad"), *offsets]
            nominal = (state.get("zero") is True and len(offsets) == 6
                       and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                               and math.isfinite(value) and value == 0. for value in values))
            metadata["experimental_docking_posture_nominal_identity"] = nominal
            if not nominal:
                import hashlib
                metadata["control_config"] = {**metadata["control_config"], "experimental_docking_posture": posture.config()}
                metadata["control_config_sha256"] = hashlib.sha256(json.dumps(
                    metadata["control_config"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return metadata

    def switch_policy(self, actor: str, profile_name: str, reason: str = "motion_skill") -> dict:
        """Switch a stopped physical robot's network and explicit actuator gains.

        No root/joint state is written. A fresh history uses the measured pose.
        Changing PhysX joint gains would double-count these explicit PD models;
        their internal tensors, not implicit PhysX drives, must be updated.
        """
        from ddt_lab.morphology.d1_adapter import OfficialD1Adapter
        from ddt_lab.morphology.d1h_adapter import OfficialD1hAdapter

        if actor not in self.active or self.mode not in ("SPLIT", "COMBINED"):
            raise ValueError("POLICY_SWITCH_REQUIRES_ACTIVE_ACTOR")
        posture = getattr(self, "_docking_posture", None)
        if actor == "B" and posture is not None and not posture.status()["zero"]:
            raise ValueError("POLICY_SWITCH_REQUIRES_ZERO_DOCK_POSTURE")
        profile = self._profile_catalogues[actor].get(profile_name)
        if profile is None or profile.config_status.startswith("experimental"):
            raise ValueError("POLICY_CONFIGURATION_UNVERIFIED")
        state = self.read_states()[actor]
        if (not all(isinstance(state.get(key), (int, float)) and math.isfinite(state[key])
                    for key in ("speed", "yaw_rate", "roll", "pitch"))
                or not state.get("upright") or state["speed"] > .08 or abs(state["yaw_rate"]) > .10
                or max(abs(state["roll"]), abs(state["pitch"])) > math.radians(20)):
            raise ValueError("POLICY_SWITCH_REQUIRES_STATIONARY_UPRIGHT_ROBOT")
        if self.profiles[actor].name == profile_name:
            return self.policy_metadata(actor)
        metadata = self.policy_metadata(actor, profile_name)
        robot = self.robots[actor]
        path = str(Path(profile.policy_path).resolve())
        policy = self._policy_sessions.get(path)
        if policy is None:
            policy = _SingleThreadOnnxPolicy(path)
        expected_obs = 57 if actor == "AB" else profile.obs_dim
        count = 16 if actor == "AB" else 8
        inputs = policy.session.get_inputs()
        outputs = policy.session.get_outputs()
        if ([list(x.shape) for x in inputs] != [[1, expected_obs], [1, 10, expected_obs]]
                or list(outputs[0].shape) != [1, count]):
            raise ValueError("POLICY_INTERFACE_MISMATCH")
        command = self.torch.zeros_like(self.commands[actor])
        adapter = (OfficialD1Adapter(actor, robot, command, profile, policy_dt=profile.policy_dt)
                   if actor == "AB" else OfficialD1hAdapter(actor, robot, self._policy_joint_names[actor],
                        command, profile=profile, wheel_mode="effort", policy_dt=profile.policy_dt))
        adapter.reset()
        with self.torch.inference_mode():
            probe = adapter.infer_action(policy)
        if list(probe.shape) != [1, count] or not bool(self.torch.isfinite(probe).all()):
            raise ValueError("POLICY_FORWARD_INVALID")
        adapter.reset()
        kp = self.torch.zeros_like(robot.data.joint_pos)
        kd = self.torch.zeros_like(robot.data.joint_vel)
        for i, joint_id in enumerate(adapter.joint_ids):
            wheel = i % 4 == 3
            kp[:, joint_id] = 0. if wheel else profile.joint_kp[i]
            kd[:, joint_id] = (profile.joint_kd[i] if not wheel or getattr(profile, "control_type", "P") == "P_V" else 0.)
        saved = [(actuator, actuator.stiffness.clone(), actuator.damping.clone())
                 for actuator in robot.actuators.values()]
        before = list(robot.data.root_link_state_w[0].detach().cpu().tolist())
        try:
            for actuator, _, _ in saved:
                if getattr(actuator, "is_implicit_model", False):
                    raise ValueError("POLICY_SWITCH_REQUIRES_EXPLICIT_ACTUATORS")
                actuator.stiffness[:] = kp[:, actuator.joint_indices]
                actuator.damping[:] = kd[:, actuator.joint_indices]
                actuator.reset(slice(None))
            robot.set_joint_position_target(robot.data.joint_pos.clone())
            robot.set_joint_velocity_target(self.torch.zeros_like(robot.data.joint_vel))
            robot.set_joint_effort_target(self.torch.zeros_like(robot.data.joint_vel))
        except Exception:
            for actuator, old_kp, old_kd in saved:
                actuator.stiffness[:] = old_kp
                actuator.damping[:] = old_kd
            raise
        old = self.profiles[actor].name
        self.profiles[actor], self.adapters[actor], self.policies[actor] = profile, adapter, policy
        self.commands[actor] = command
        self.policy_dt_by_actor[actor] = profile.policy_dt
        self._actor_policy_paths[actor] = path
        self._policy_sessions[path] = policy
        self._last_policy[actor] = -math.inf
        event = {"sim_time": self._clock, "actor": actor, "from": old, "to": profile_name,
                 "reason": reason, "policy_dt_s": profile.policy_dt, "history_reset": True,
                 "state_writes": 0, "root_state_unchanged": before == robot.data.root_link_state_w[0].detach().cpu().tolist()}
        self._policy_switch_events.append(event)
        print("[LIVE] POLICY_SWITCH " + json.dumps(event), flush=True)
        return metadata

    def _set_gravity_active(self, actor: str, active: bool) -> None:
        for attribute, original in self._gravity_attributes[actor]:
            attribute.Set(original if active else True)

    def _set_split_collision_filter(self, active: bool, measured: dict | None = None,
                                    *, phase: str = "withdrawal") -> None:
        """Filter the three measured interlocking pairs during insertion/withdrawal."""
        if active == self._split_collision_filter_active:
            return
        if active:
            self._split_filter_original = {}
            for pair in self._split_filtered_pairs:
                prim = self.sim.stage.GetPrimAtPath(pair["source"])
                if pair["source"] not in self._split_filter_original:
                    relation = prim.GetRelationship("physics:filteredPairs")
                    self._split_filter_original[pair["source"]] = {
                        "had_api": prim.HasAPI(self.UsdPhysics.FilteredPairsAPI), "had_relation": bool(relation),
                        "targets": list(relation.GetTargets()) if relation else [],
                    }
                api = self.UsdPhysics.FilteredPairsAPI.Apply(prim)
                api.CreateFilteredPairsRel().AddTarget(pair["target"])
        else:
            for path, original in self._split_filter_original.items():
                prim = self.sim.stage.GetPrimAtPath(path)
                api = self.UsdPhysics.FilteredPairsAPI(prim)
                api.GetFilteredPairsRel().SetTargets(original["targets"])
                if not original["had_api"]:
                    prim.RemoveAPI(self.UsdPhysics.FilteredPairsAPI)
                if not original["had_relation"]:
                    prim.RemoveProperty("physics:filteredPairs")
            self._split_filter_original = None
        self._split_collision_filter_active = active
        self._interface_filter_phase = phase if active else None
        event = {
            "sim_time": self._clock, "filter_active": active,
            "pair": dict(self._split_interface_paths),
            "filtered_pairs": list(self._split_filtered_pairs),
            "phase": phase,
            "docking_operation_authorized": getattr(self, "_docking_authorized", False),
            "reason": (f"allow_in_place_latch_{phase}" if active else
                       "outgoing_halves_parked_after_validated_merge" if getattr(self, "mode", None) == "SPLIT" and
                       measured and measured.get("handoff_position_error", math.inf) <= .003 else
                       "measured_collision_boxes_clear"),
            "restore_clearance_m": self._split_filter_restore_gap,
            "measured": measured,
            "physics_link_paths": {actor: self.robots[actor].root_physx_view.link_paths for actor in ("A", "B")},
            "usd_filter_targets": {
                pair["source"]: [str(path) for path in self.sim.stage.GetPrimAtPath(pair["source"])
                                 .GetRelationship("physics:filteredPairs").GetTargets()]
                    if self.sim.stage.GetPrimAtPath(pair["source"]).GetRelationship("physics:filteredPairs") else []
                for pair in self._split_filtered_pairs},
        }
        self._split_collision_events.append(event)
        print("[LIVE] SPLIT_FILTER " + json.dumps(event), flush=True)

    def set_docking_authorized(self, active: bool) -> None:
        """Receive explicit mission authorization; this never writes robot state."""
        active = bool(active)
        if active != self._docking_authorized:
            self._docking_authorization_events.append({"sim_time": self._clock, "authorized": active})
            self._docking_authorized = active
            if not active and self._interface_filter_phase == "insertion":
                # A cancelled interlocked pair must withdraw before restoring
                # its overlapping coarse boxes. Immediate restoration explodes.
                self._interface_filter_phase = "withdrawal"

    def _update_docking_insertion_filter(self) -> None:
        if self.mode != "SPLIT" or not self._docking_authorized or self._split_collision_filter_active:
            return
        states = self.read_states()
        insertion = docking_insertion_check(states)
        self._record_docking_insertion_check(insertion, states)
        if insertion["accepted"]:
            self._set_split_collision_filter(True, insertion["measured"], phase="insertion")

    def _record_docking_insertion_check(self, insertion: dict, states: Mapping) -> None:
        """Bounded audit of the existing guard result; no additional physics read."""
        posture = getattr(self, "_docking_posture", None)
        if posture is not None and posture.mode != "disabled":
            # Reuse this tick's already-read native feedback. No new device
            # read or synchronization is introduced by the residual guard.
            from .docking_posture import native_posture_rejections
            self._docking_posture_native_feedback = {
                "physical_time": self._clock,
                "rejection_reasons": native_posture_rejections(states, insertion["measured"])}
        audit = getattr(self, "_docking_insertion_diagnostics", None)
        if audit is None:  # Also supports CPU-only guard test doubles.
            audit = self._docking_insertion_diagnostics = {
                "evaluations": 0, "accepted": 0, "rejected_checks": {},
                "near_window_first": None, "changes": [], "dropped_changes": 0,
            }
        audit["evaluations"] += 1
        audit["accepted"] += int(insertion["accepted"])
        for key in insertion["rejected_checks"]:
            audit["rejected_checks"][key] = audit["rejected_checks"].get(key, 0) + 1
        measured = insertion["measured"]
        if (posture is not None and posture.mode != "disabled"
                and "NATIVE_NUMERIC_FEEDBACK_INVALID" in self._docking_posture_native_feedback["rejection_reasons"]):
            # Unknown current numeric data is already captured by the trim
            # rejection. Do not dereference missing values or serialize NaNs
            # as a supposed native-gate observation. Counters above remain.
            return
        if measured["coarse_surface_gap"] > .05:
            return
        signature = (insertion["accepted"], tuple(insertion["rejected_checks"]))
        previous = audit["changes"][-1] if audit["changes"] else None
        if previous and signature == (previous["accepted"], tuple(previous["rejected_checks"])):
            return
        event = {
            "sim_time": getattr(self, "_clock", 0.), "accepted": insertion["accepted"],
            "rejected_checks": list(insertion["rejected_checks"]), "measured": dict(measured),
            "speeds": {actor: states[actor]["speed"] for actor in ("A", "B")},
            "yaw_rates": {actor: states[actor]["yaw_rate"] for actor in ("A", "B")},
        }
        if audit["near_window_first"] is None:
            audit["near_window_first"] = event
        audit["changes"].append(event)
        if len(audit["changes"]) > 64:
            del audit["changes"][0]
            audit["dropped_changes"] += 1

    def _update_split_collision_filter(self) -> None:
        if not self._split_collision_filter_active or self.mode != "SPLIT":
            return
        from mission_sim.docking_geometry import load_docking_geometry
        measured = load_docking_geometry().measure(self.read_states())
        # Full oriented box-corner projection is stricter than the distance
        # between face centres when either half has yawed or pitched.
        if measured["collision_clearance"] >= self._split_filter_restore_gap:
            self._set_split_collision_filter(False, measured)

    def _write_reset(
        self, actor: str, pose: tuple[float, float, float, float], reason: str,
        *, quaternion: Sequence[float] | None = None,
        joint_state: tuple[Any, Any] | None = None,
        root_velocity: Sequence[float] | None = None,
    ) -> None:
        """The only location in this driver that writes root or joint state."""
        robot = self.robots[actor]
        x, y, z, yaw = pose
        root = robot.data.default_root_state.clone()
        root[:, :3] = self.torch.tensor((x, y, z), dtype=root.dtype, device=robot.device)
        root[:, 3:7] = self.torch.tensor(
            quaternion if quaternion is not None else reset_orientation(pose, yaw),
            dtype=root.dtype, device=robot.device,
        )
        values = tuple(float(value) for value in root_velocity) if root_velocity is not None else (0.,) * 6
        if len(values) != 6 or not all(math.isfinite(value) for value in values):
            raise ValueError("Replacement root-link velocity must contain six finite values")
        root[:, 7:] = self.torch.tensor(values, dtype=root.dtype, device=robot.device)
        joint_pos, joint_vel = joint_state if joint_state is not None else (
            robot.data.default_joint_pos.clone(), self.torch.zeros_like(robot.data.default_joint_vel))
        robot.reset()
        robot.write_root_pose_to_sim(root[:, :7])
        # Unlike write_root_velocity_to_sim, this API accepts velocities at
        # the actor/root-link frame and performs the COM offset conversion.
        robot.write_root_link_velocity_to_sim(root[:, 7:])
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        robot.set_joint_position_target(joint_pos)
        robot.set_joint_velocity_target(joint_vel)
        robot.set_joint_effort_target(self._zero_efforts[actor])
        self.commands[actor].zero_()
        self._last_policy[actor] = -math.inf
        self._root_writes[actor] += 1
        self._root_velocity_writes[actor] += 1
        self._joint_state_writes[actor] += 1
        self._root_write_events.append({
            "sim_time": self._clock, "actor": actor, "reason": reason,
            "pose_xyzyaw": list(pose),
            "quaternion_wxyz": root[0, 3:7].detach().cpu().tolist(),
            "root_link_velocity": list(values),
            "joint_state_source": "measured_outgoing_articulations" if joint_state is not None else "asset_defaults",
        })

    def _capture_transition_joints(self, mode: str) -> dict[str, tuple[Any, Any]]:
        """Snapshot outgoing joint states before parking resets their tensors."""
        plan = joint_transfer_plan(
            {actor: tuple(robot.joint_names) for actor, robot in self.robots.items()}, mode)
        captured = {}
        events = []
        for target, entries in plan.items():
            robot = self.robots[target]
            position = robot.data.default_joint_pos.clone()
            velocity = self.torch.zeros_like(robot.data.default_joint_vel)
            for destination_index, source, source_index, _ in entries:
                if source not in self.active:
                    raise ValueError(f"Cannot preserve joints from inactive articulation {source}")
                position[:, destination_index] = self.robots[source].data.joint_pos[:, source_index]
                velocity[:, destination_index] = self.robots[source].data.joint_vel[:, source_index]
            if not bool(self.torch.isfinite(position).all() and self.torch.isfinite(velocity).all()):
                raise ValueError(f"Nonfinite measured joint state during replacement of {target}")
            captured[target] = (position, velocity)
            events.append({"sim_time": self._clock, "actor": target, "mode": mode,
                           "joint_names": [entry[3] for entry in entries],
                           "source_actors": [entry[1] for entry in entries],
                           "joint_position": position[0].detach().cpu().tolist(),
                           "joint_velocity": velocity[0].detach().cpu().tolist()})
        self._joint_transfer_events.extend(events)
        return captured

    def _audit_transition_readback(self, actor: str, mode: str,
                                   pose: tuple[float, float, float, float],
                                   quaternion: Sequence[float],
                                   joint_state: tuple[Any, Any],
                                   root_velocity: Sequence[float]) -> None:
        """Read PhysX tensors directly after replacement, bypassing write caches."""
        from mission_sim.docking_geometry import _rotate
        robot = self.robots[actor]
        view = robot.root_physx_view
        transform = view.get_root_transforms()[0].detach().cpu().tolist()
        # PhysX tensor transforms use xyzw; all public mission values use wxyz.
        actual_q = [transform[6], *transform[3:6]]
        actual_q = reset_orientation({"quaternion_wxyz": actual_q}, 0.)
        position = view.get_dof_positions()[0].detach().cpu().tolist()
        velocity = view.get_dof_velocities()[0].detach().cpu().tolist()
        wanted_position = joint_state[0][0].detach().cpu().tolist()
        wanted_velocity = joint_state[1][0].detach().cpu().tolist()
        com_velocity = view.get_root_velocities()[0].detach().cpu().tolist()
        com_offset = _rotate(actual_q, robot.data.body_com_pos_b[0, 0].detach().cpu().tolist())
        wx, wy, wz = com_velocity[3:]
        ox, oy, oz = com_offset
        cross = (wy*oz-wz*oy, wz*ox-wx*oz, wx*oy-wy*ox)
        actual_root_velocity = [com_velocity[k]-cross[k] for k in range(3)] + com_velocity[3:]
        dot = abs(sum(a*b for a, b in zip(actual_q, quaternion)))
        errors = {
            "root_position_m": math.dist(transform[:3], pose[:3]),
            "root_orientation_rad": 2. * math.acos(min(1., dot)),
            "root_link_velocity_max": max(abs(a-b) for a, b in zip(actual_root_velocity, root_velocity)),
            "joint_position_max": max(abs(a-b) for a, b in zip(position, wanted_position)),
            "joint_velocity_max": max(abs(a-b) for a, b in zip(velocity, wanted_velocity)),
        }
        accepted = all(math.isfinite(error) and error <= .001 for error in errors.values())
        self._transition_readback_events.append({
            "sim_time": self._clock, "actor": actor, "mode": mode,
            "source": "direct_PhysX_tensor_read_after_forward", "accepted": accepted,
            "errors": errors, "root_position": transform[:3],
            "quaternion_wxyz": list(actual_q), "root_link_velocity": actual_root_velocity,
            "joint_names": list(robot.joint_names), "joint_position": position,
            "joint_velocity": velocity,
        })
        if not accepted:
            raise RuntimeError(f"Morphology state readback mismatch for {actor}: {errors}")

    def _audit_link_locations(self) -> None:
        """Check every PhysX link location, including hidden parked bodies."""
        actors = {}
        for actor, robot in self.robots.items():
            view = robot.root_physx_view
            root = view.get_root_transforms()[0, :3].detach().cpu().tolist()
            transforms = view.get_link_transforms()[0].detach().cpu().tolist()
            paths = view.link_paths[0]
            locations = {str(path): transform[:3] for path, transform in zip(paths, transforms)}
            actors[actor] = {
                "active": actor in self.active, "root_position": root,
                "link_positions": locations,
                "link_count": len(locations),
                "maximum_link_distance_from_root": max(math.dist(root, position) for position in locations.values()),
                "bounds_min": [min(position[k] for position in locations.values()) for k in range(3)],
                "bounds_max": [max(position[k] for position in locations.values()) for k in range(3)],
            }
        event = {"sim_time": self._clock, "mode": self.mode, "actors": actors}
        self._link_location_events.append(event)
        print("[LIVE] MORPHOLOGY_LINKS " + json.dumps({**event, "actors": {
            actor: {key: value for key, value in state.items() if key != "link_positions"}
            for actor, state in actors.items()}}), flush=True)

    def activate_mode(
        self, mode: str, poses: Mapping[str, Any], *, sim_time: float | None = None,
    ) -> None:
        """Place models once after the caller validates a morphology transition.

        Explicit initial placement and the accepted SPLIT<->COMBINED replacement
        are the only legal calls. Repeated calls with the same mode are rejected
        so a controller cannot accidentally implement navigation by teleporting.
        ``poses`` must provide every actor active in the new mode.
        """
        if mode not in {"SPLIT", "COMBINED"}:
            raise ValueError(f"Unsupported morphology: {mode}")
        if mode == self.mode:
            raise ValueError("A mode is already active; root reset requires a morphology change")
        if self.mode is None and mode != getattr(self, "initial_mode", "SPLIT"):
            raise ValueError("Initial placement must match the explicitly configured initial_mode")
        if sim_time is not None:
            self._clock = float(sim_time)
        new_active = {"A", "B"} if mode == "SPLIT" else {"AB"}
        missing = new_active - set(poses)
        if missing:
            raise ValueError(f"Missing reset poses for {sorted(missing)}")
        parsed = {
            actor: parse_reset_pose(poses[actor], self._default_heights[actor])
            for actor in new_active
        }
        orientations = {actor: reset_orientation(poses[actor], parsed[actor][3]) for actor in new_active}
        # Keep audit yaw consistent with the authoritative measured quaternion.
        parsed = {actor: (*pose[:3], quaternion_euler(orientations[actor])[2])
                  for actor, pose in parsed.items()}
        previous = self.mode
        docking_guard = None
        splitting_guard = None
        root_velocities = {actor: (0.,) * 6 for actor in new_active}
        if previous == "SPLIT" and mode == "COMBINED":
            if self._split_collision_filter_active and getattr(self, "_interface_filter_phase", None) != "insertion":
                raise ValueError("Cannot merge until the split interface collision filter has been restored")
            outgoing_states = self.read_states()
            docking_guard = docking_transition_check(outgoing_states, self._docking_parameters)
            self._docking_guard_events.append({"sim_time": self._clock, **docking_guard})
            if not docking_guard["accepted"]:
                raise ValueError("Physical docking guard rejected morphology replacement: "
                                 + ", ".join(docking_guard["rejected_checks"]))
            expected = docking_guard["expected_pose"]
            expected_parsed = parse_reset_pose(expected, expected["z"])
            expected_q = reset_orientation(expected, expected_parsed[3])
            orientation_error = 2. * math.acos(min(1., abs(sum(
                a*b for a, b in zip(orientations["AB"], expected_q)))))
            if math.dist(parsed["AB"][:3], expected_parsed[:3]) > .001 or orientation_error > .001:
                raise ValueError("Docking replacement pose must fit the independently measured halves")
            parsed["AB"], orientations["AB"] = expected_parsed, expected_q
            root_velocities["AB"] = tuple(sum(float(outgoing_states[actor].get(key, [0., 0., 0.])[axis])
                                                for actor in ("A", "B")) / 2.
                                           for key in ("linear_velocity", "angular_velocity") for axis in range(3))
        elif previous == "COMBINED" and mode == "SPLIT":
            splitting_guard = split_transition_check(self.read_states(), poses, self._docking_parameters)
            self._split_guard_events.append({"sim_time": self._clock, **splitting_guard})
            if not splitting_guard["accepted"]:
                raise ValueError("Physical split guard rejected morphology replacement: "
                                 + ", ".join(splitting_guard["rejected_checks"]))
            # Use independently reconstructed live values even if a caller's
            # request differs by a sub-millimetre accepted rounding error.
            poses = splitting_guard["expected_poses"]
            parsed = {actor: parse_reset_pose(poses[actor], poses[actor]["z"]) for actor in new_active}
            orientations = {actor: reset_orientation(poses[actor], parsed[actor][3]) for actor in new_active}
            root_velocities = {actor: (*poses[actor]["linear_velocity"], *poses[actor]["angular_velocity"])
                               for actor in new_active}
        joints = self._capture_transition_joints(mode) if previous is not None else {}
        if previous == "COMBINED" and mode == "SPLIT":
            self._set_split_collision_filter(True)
        reason = "initial_placement" if previous is None else f"morphology_{previous}_to_{mode}"
        # Park outgoing assets before making incoming assets visible. PhysX is
        # not stepped during replacement, so temporary overlap cannot collide.
        for index, actor in enumerate(("A", "B", "AB")):
            if actor in new_active:
                continue
            park = (100.0 + index * 10.0, 100.0, 2.0, 0.0)
            self._set_gravity_active(actor, False)
            self._write_reset(actor, park, reason + "_park_inactive")
            self._parked_origins[actor] = park[:3]
            self._visible(actor, False)
            self.robots[actor].root_physx_view.set_dof_actuation_forces(
                self._zero_efforts[actor], self._indices[actor],
            )
        if previous == "SPLIT" and mode == "COMBINED" and self._split_collision_filter_active:
            self._set_split_collision_filter(False, docking_guard["measured"], phase="insertion")
        for actor in sorted(new_active):
            self._set_gravity_active(actor, True)
            self._write_reset(actor, parsed[actor], reason,
                              quaternion=orientations[actor], joint_state=joints.get(actor),
                              root_velocity=root_velocities[actor])
            self._visible(actor, True)
        # Refresh PhysX link kinematics before filling observation histories.
        self.sim.forward()
        for actor, robot in self.robots.items():
            robot.update(0.0)
            self.adapters[actor].reset()
        if previous == "SPLIT" and mode == "COMBINED":
            robot = self.robots["AB"]
            measured_positions = robot.data.body_link_pos_w[0].detach().cpu().tolist()
            errors, before, after = {}, {}, {}
            for actor, link in (("A", "F_base_link"), ("B", "R_base_link")):
                state = outgoing_states[actor]
                before[actor] = [*state["pose"][:2], state["z"]]
                after[actor] = measured_positions[robot.body_names.index(link)]
                errors[actor] = math.dist(before[actor], after[actor])
            event = {"sim_time": self._clock, "outgoing_root_positions": before,
                     "incoming_measured_base_link_positions": after, "position_errors_m": errors,
                     "maximum_position_error_m": max(errors.values()), "limit_m": .003,
                     "fitted_orientation_errors_rad": docking_guard["measured"]["handoff_orientation_errors_rad"],
                     "orientation_limit_rad": .08,
                     "accepted": max(errors.values()) <= .003001,
                     "source": "PhysX incoming body-link readback after sim.forward; no physics step"}
            self._docking_handoff_events.append(event)
            print("[LIVE] DOCKING_HANDOFF " + json.dumps(event), flush=True)
            if not event["accepted"]:
                raise RuntimeError("Measured morphology handoff exceeded the 3mm per-half limit")
        if previous is not None:
            for actor in sorted(new_active):
                self._audit_transition_readback(actor, mode, parsed[actor], orientations[actor],
                                                joints[actor], root_velocities[actor])
        self.active, self.mode = new_active, mode
        if "B" not in self.active and getattr(self, "_docking_posture", None) is not None:
            # Joint transfer above used actual measured joints. Only the now
            # inactive half loses its controller residual; AB is untouched.
            self._docking_posture.clear_inactive()
            self._docking_posture_targets.clear()
        self._audit_link_locations()
        self._mode_events.append({
            "sim_time": self._clock, "from": previous, "to": mode,
            "active": list(self.active_actors),
            "docking_guard": docking_guard,
            "splitting_guard": splitting_guard,
        })

    def set_docking_posture_context(self, context: Mapping[str, Any], *, issued_at: float) -> None:
        self._docking_posture.set_context(context, issued_at)

    def request_docking_posture_calibration(self, calf_offset_rad: float) -> None:
        self._docking_posture.request_calibration(calf_offset_rad)

    def clear_docking_posture_calibration(self) -> None:
        # Request zero only. This does not finish calibration or enable closing.
        self._docking_posture.request_calibration(0.)

    def finish_docking_posture_calibration(self) -> None:
        self._docking_posture.finish_calibration()

    def docking_posture_status(self) -> dict:
        return self._docking_posture.status()

    def _apply_docking_posture_targets(self, actor: str) -> None:
        posture = getattr(self, "_docking_posture", None)
        if actor != "B" or posture is None or posture.mode == "disabled":
            return
        adapter, robot = self.adapters[actor], self.robots[actor]
        # Exactly the D1h six position channels, always reconstructed from the
        # unchanged latest policy action. Never add to a previous PD target.
        indices = (0, 1, 2, 4, 5, 6)
        names = [robot.joint_names[i] for i in adapter.pos_joint_ids]
        expected = [f"{side}_{joint}_joint" for side in ("RL", "RR")
                    for joint in ("hip", "thigh", "calf")]
        if names != expected:
            raise RuntimeError("B_DOCK_POSTURE_JOINT_MAPPING_MISMATCH")
        raw = (adapter.default_joint_pos[:, indices]
               + adapter.last_action[:, indices]*adapter.action_scales[:, indices])
        offsets = self.torch.tensor([posture.offsets()], dtype=raw.dtype, device=raw.device)
        actual = raw + offsets
        robot.set_joint_position_target(actual, joint_ids=adapter.pos_joint_ids)
        self._docking_posture_targets = {"joint_names": names, "raw_position_targets": raw.detach().clone(),
                                        "actual_position_targets": actual.detach().clone(),
                                        "offsets": offsets.detach().clone()}

    def step_policy(self, commands: Mapping[str, Sequence[float]], sim_time: float) -> None:
        """Update policies at 100 Hz; apply joint commands at the physics rate."""
        if self.mode is None:
            raise RuntimeError("activate_mode must be called before stepping policies")
        self._clock = float(sim_time)
        self._update_docking_insertion_filter()
        posture = getattr(self, "_docking_posture", None)
        if posture is not None:
            native = getattr(self, "_docking_posture_native_feedback", None)
            native_reasons = (native["rejection_reasons"] if native and native["physical_time"] == self._clock
                              else ["NATIVE_FEEDBACK_NOT_CURRENT"])
            posture.tick(self._clock, active_B="B" in self.active,
                         flat_B="B" in self.profiles and self.profiles["B"].name == "flat",
                         backend_rejection_reasons=native_reasons)
        unknown = set(commands) - set(self.robots)
        if unknown:
            raise ValueError(f"Commands for unknown actors: {sorted(unknown)}")
        for actor, robot in self.robots.items():
            if actor not in self.active:
                # Do not call the explicit PD actuator model for parked assets:
                # its previous targets must not apply stale torques to them.
                self.commands[actor].zero_()
                robot.root_physx_view.set_dof_actuation_forces(
                    self._zero_efforts[actor], self._indices[actor],
                )
                continue
            values = tuple(float(v) for v in commands.get(actor, (0.0, 0.0, 0.0)))
            if len(values) != 3 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"Command for {actor} must have three finite values")
            profile = self.profiles[actor]
            # The profile also clamps observations. Clamp here so audit/GUI
            # exposes the exact command delivered to the adapter.
            values = tuple(max(low, min(high, value)) for value, low, high in zip(
                values, profile.min_commands, profile.max_commands,
            ))
            self.commands[actor][0, :] = self.torch.tensor(
                values, dtype=self.torch.float32, device=robot.device,
            )
            if self._clock - self._last_policy[actor] >= self.policy_dt_by_actor[actor] - 1e-9:
                adapter = self.adapters[actor]
                with self.torch.inference_mode():
                    action = adapter.infer_action(self.policies[actor])
                    if not bool(self.torch.isfinite(action).all().item()):
                        raise RuntimeError(f"Nonfinite locomotion policy action for {actor}")
                    adapter.apply_action(action)
                self._last_policy[actor] = self._clock
                self._policy_steps[actor] += 1
            self._apply_docking_posture_targets(actor)
            robot.write_data_to_sim()

    def update(self, dt: float) -> None:
        for robot in self.robots.values():
            robot.update(dt)
        self._update_split_collision_filter()

    def read_states(self) -> dict[str, dict[str, Any]]:
        """Return JSON-compatible measured states of all three articulations."""
        states: dict[str, dict[str, Any]] = {}
        for actor, robot in self.robots.items():
            # root_state_w mixes root-link pose with COM velocity in IsaacLab.
            # Keep both pose and velocity at the same frame for split kinematics.
            root = robot.data.root_link_state_w[0].detach().cpu().tolist()
            x, y, z = root[:3]
            quaternion = root[3:7]
            roll, pitch, yaw = quaternion_euler(quaternion)
            gravity = robot.data.projected_gravity_b[0].detach().cpu().tolist()
            wheel_ids = [i for i, name in enumerate(robot.body_names) if name.endswith("_foot")]
            wheel_positions = robot.data.body_link_pos_w[0, wheel_ids].detach().cpu().tolist()
            states[actor] = {
                "x": x, "y": y, "z": z, "yaw": yaw, "pose": [x, y, yaw],
                "roll": roll, "pitch": pitch, "quaternion_wxyz": quaternion,
                "speed": math.hypot(root[7], root[8]),
                "linear_velocity": root[7:10], "angular_velocity": root[10:13],
                "yaw_rate": root[12],
                "projected_gravity": gravity, "upright": -gravity[2] > 0.65,
                "active": actor in self.active,
                "split_collision_filter_active": self._split_collision_filter_active,
                "interface_filter_phase": self._interface_filter_phase,
                "cross_half_contact_active": any(pair["last_sim_time"] >= self._clock - .05
                                                  for pair in self._split_contact_pairs.values()),
                "support_body_centers": [{"name": robot.body_names[i], "x": p[0], "y": p[1], "z": p[2]}
                                         for i, p in zip(wheel_ids, wheel_positions)],
            }
            if actor == "B" and getattr(self, "_docking_posture", None) is not None:
                states[actor]["docking_posture"] = self._docking_posture.status()
                states[actor]["policy_profile"] = self.profiles[actor].name
        return states

    def policy_telemetry(self) -> dict[str, Any]:
        """Read active policy/actuator buffers without inference or state writes.

        This optional diagnostic samples the last completed policy and physics
        update. The history is the post-inference buffer (latest observation
        appended), not a claim to preserve the preceding inference input.
        """
        def values(tensor):
            return tensor.detach().cpu().tolist() if tensor is not None else None

        actors = {}
        for actor in self.active_actors:
            robot, adapter = self.robots[actor], self.adapters[actor]
            joint_ids = adapter.joint_ids
            wheel_ids = adapter.wheel_joint_ids
            target = self.torch.clamp(adapter.command * adapter.command_gains + adapter.command_comps,
                                      min=adapter.min_commands, max=adapter.max_commands)
            buffers = {}
            for name in ("joint_pos_target", "joint_vel_target", "joint_effort_target", "computed_torque", "applied_torque"):
                buffer = getattr(robot.data, name, None)
                buffers[name] = values(buffer[0, joint_ids]) if buffer is not None else None
            actors[actor] = {
                "profile": self.profiles[actor].name,
                "policy_steps": self._policy_steps[actor],
                # A reset uses -inf internally to request the next inference.
                # Preserve that scheduling sentinel, but emit valid JSON.
                "last_policy_physics_time": (self._last_policy[actor]
                                             if math.isfinite(self._last_policy[actor]) else None),
                "adapter_command": values(adapter.command[0]),
                "gained_bounded_command": values(target[0]),
                "last_observed_scaled_command": values(adapter.obs_history[0, -1, 6:9]),
                "post_inference_history": values(adapter.obs_history[0]),
                "last_action_before_per_joint_scale": values(adapter.last_action[0]),
                "per_joint_action_scales": values(adapter.action_scales[0]),
                "joint_names": [robot.joint_names[index] for index in joint_ids],
                "joint_positions": values(robot.data.joint_pos[0, joint_ids]),
                "joint_velocities": values(robot.data.joint_vel[0, joint_ids]),
                "wheel_names": [robot.joint_names[index] for index in wheel_ids],
                "wheel_velocities": values(robot.data.joint_vel[0, wheel_ids]),
                "root_link_state": values(robot.data.root_link_state_w[0]),
                "body_link_positions": {name: position for name, position in
                                        zip(robot.body_names, values(robot.data.body_link_pos_w[0]))},
                "joint_buffers_in_policy_order": buffers,
                "actuators": {name: {"stiffness": values(actuator.stiffness),
                                      "damping": values(actuator.damping)}
                              for name, actuator in robot.actuators.items()},
            }
            if actor == "B" and getattr(self, "_docking_posture", None) is not None:
                actors[actor]["docking_posture"] = self._docking_posture.status()
                actors[actor]["docking_posture_targets"] = {
                    key: values(value[0]) if key != "joint_names" else list(value)
                    for key, value in self._docking_posture_targets.items()}
        return {"physical_time_last_step": self._clock, "mode": self.mode, "actors": actors,
                "contact_sample": json.loads(json.dumps(getattr(self, "_policy_contacts", {}))),
                "source": "read_only_last_policy_and_articulation_buffers"}

    def audit(self) -> dict[str, Any]:
        """Expose state-write evidence and parking drift for run verification."""
        states = self.read_states()
        drift = {
            actor: math.dist(
                (states[actor]["x"], states[actor]["y"], states[actor]["z"]),
                self._parked_origins[actor],
            )
            for actor in self.robots if actor not in self.active and actor in self._parked_origins
        }
        return {
            "backend": "isaac_physx_onnx", "physics_device": str(self.sim.device), "mode": self.mode,
            "environment_conditions": dict(getattr(self, "environment_conditions", {})),
            "active_actors": list(self.active_actors), "policy_paths": dict(self.policy_paths),
            "onnx_inference": {
                name: {"providers": policy.providers, "intra_op_threads": 1, "inter_op_threads": 1,
                       "calls": policy.calls, "wall_time_s": policy.wall_time_s}
                for name, policy in (("D1h", self.policies["A"]), ("D1", self.policies["AB"]))
            },
            "policy_steps": dict(self._policy_steps), "root_pose_writes": dict(self._root_writes),
            "loaded_policy_sessions": {
                path: {"providers": policy.providers, "calls": policy.calls,
                       "wall_time_s": policy.wall_time_s}
                for path, policy in self._policy_sessions.items()
            },
            "policy_dt_by_actor": dict(self.policy_dt_by_actor),
            "active_policy_profiles": {actor: profile.name for actor, profile in self.profiles.items()},
            "policy_switch_events": list(self._policy_switch_events),
            "root_velocity_writes": dict(self._root_velocity_writes),
            "joint_state_writes": dict(self._joint_state_writes),
            "joint_transfer_events": list(self._joint_transfer_events),
            "docking_guard_events": list(self._docking_guard_events),
            "docking_handoff_events": list(self._docking_handoff_events),
            "split_guard_events": list(self._split_guard_events),
            "transition_readback_events": list(self._transition_readback_events),
            "link_location_events": list(self._link_location_events),
            "split_collision_filter_active": self._split_collision_filter_active,
            "split_collision_filter_events": list(self._split_collision_events),
            "docking_operation_authorization_events": list(self._docking_authorization_events),
            "docking_insertion_diagnostics": dict(self._docking_insertion_diagnostics),
            "docking_posture": ({"status": self._docking_posture.status(),
                                 "events": list(self._docking_posture.events),
                                 "dropped_events": self._docking_posture.dropped_events}
                                if getattr(self, "_docking_posture", None) is not None else None),
            "split_cross_contact_pairs": list(self._split_contact_pairs.values()),
            "contact_report_summary": dict(self._contact_report_summary),
            "root_write_events": list(self._root_write_events),
            "mode_transitions": list(self._mode_events),
            "inactive_parking_drift_m": drift,
            "inactive_handling": "hidden_off_scene_gravity_disabled_zero_joint_torques",
            "active_root_writes_during_navigation": 0,
            "active_gravity_and_collisions": "original_settings_except_three_temporary_interlocking_latch_and_lower_box_pairs_during_authorized_coaxial_insertion_or_in_place_withdrawal",
        }
