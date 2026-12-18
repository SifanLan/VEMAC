"""Feedback execution of measured locomotion skills in surveyed test fixtures.

Mix this class before LiveMission or GroundedMission. The base update dispatches
``run_motion_skill`` jobs to ``_motion_skill_update`` so existing resource,
health, separation, cancellation and timeout guards remain in the loop.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from .core import edge_key
from .stair_geometry import (stair_geometry_reached, stair_progress_metrics, stair_surface_height,
                             support_body_measurements_valid)


def _wrap(value):
    return (value + math.pi) % (2 * math.pi) - math.pi


def _segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length2 = dx * dx + dy * dy
    t = max(0., min(1., ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length2)) if length2 else 0.
    return math.hypot(point[0] - start[0] - t * dx, point[1] - start[1] - t * dy)


def _fixture_bounds(segment):
    """World bounding rectangle; stair fixtures only support cardinal headings."""
    c, pose = segment["conditions"], segment["geometry"]["fixture_pose"]
    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    points = [(pose[0] + cosine * x - sine * y, pose[1] + sine * x + cosine * y)
              for x in (c["step_start_x_m"], c["stair_landing_end_x_m"])
              for y in (-c["platform_width_m"] / 2, c["platform_width_m"] / 2)]
    return [min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points)]


def _same_physical_fixture(left, right):
    named = left.get("fixture_resource")
    if named and named == right.get("fixture_resource"):
        return True
    a, b = _fixture_bounds(left), _fixture_bounds(right)
    return not (a[2] < b[0] - .001 or b[2] < a[0] - .001
                or a[3] < b[1] - .001 or b[3] < a[1] - .001)


def _stair_sample(state, geometry, t):
    """Transform measured world root/wheel links into the evidence fixture frame."""
    origin = geometry["fixture_pose"]
    cosine, sine = math.cos(origin[2]), math.sin(origin[2])
    def xy(point):
        dx, dy = point[0] - origin[0], point[1] - origin[1]
        return cosine * dx + sine * dy, -sine * dx + cosine * dy
    x, y = xy(state["pose"])
    sample = {"x": x, "y": y, "z": state["z"], "t": t,
              "speed": state.get("speed"), "yaw_rate": state.get("yaw_rate"),
              "roll": state.get("roll", 0.), "pitch": state.get("pitch", 0.)}
    bodies = state.get("support_body_centers")
    if isinstance(bodies, list):
        transformed = []
        for body in bodies:
            if (not isinstance(body, dict) or not all(isinstance(body.get(axis), (int, float))
                    and not isinstance(body[axis], bool) and math.isfinite(body[axis]) for axis in ("x", "y", "z"))):
                return sample
            bx, by = xy((body["x"], body["y"]))
            transformed.append({"name": body.get("name"), "x": bx, "y": by, "z": body["z"]})
        sample["support_body_centers"] = transformed
    return sample


class MotionSkillMissionMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._motion_skill_package = None
        self._motion_skill_driver = None
        self._motion_measurement_dir = None
        self._motion_fixture_occupancies = {}

    def attach_motion_skills(self, package, motion, *, output_dir=None):
        if self.jobs:
            raise ValueError("Attach the motion package before starting jobs")
        self._motion_skill_package = package
        self._motion_skill_driver = motion
        self._motion_measurement_dir = Path(output_dir) if output_dir is not None else None

    def observe(self):
        perception = getattr(self, "perception", None)
        if perception is not None and self._motion_skill_driver is not None:
            for actor in ("A", "B", "AB"):
                metadata = self._motion_skill_driver.policy_metadata(actor)
                capability = perception.capabilities.setdefault(actor, {})
                capability.update({key: value for key, value in metadata.items() if key != "control_config"})
                capability.update(policy=metadata["profile"], validated_domain="measured_point_samples_only",
                                  **{key: metadata.get(key) for key in (
                                      "policy_sha256", "control_config_sha256", "robot_asset_sha256", "collision_import_sha256",
                                      "policy_dt_s", "physics_dt_s")})
        result = super().observe()
        for public in result.get("active_jobs", []):
            job = self.jobs.get(public["id"], {})
            if job.get("skill") == "run_motion_skill":
                public.update(self._motion_restore_diagnostic(job))
        if self._motion_skill_package is not None:
            rows = self._motion_skill_package.list_skills()
            result["motion_skills"] = rows
            for role, view in result.get("perception", {}).get("roles", {}).items():
                view["motion_skills"] = copy.deepcopy([
                    row for row in rows if role == "coordinator" or row["actor"] in (role, "AB")])
        return result

    snapshot = observe

    def _motion_stationary(self, actor, conditions):
        if not self._healthy(actor):
            return False
        state = self._measured[actor]
        return (abs(state.get("speed", 0)) <= min(.08, conditions["stable_speed_mps"])
                and abs(state.get("yaw_rate", 0)) <= min(.10, conditions["stable_yaw_rate_rps"])
                and max(abs(state.get("roll", 0)), abs(state.get("pitch", 0)))
                <= min(math.radians(20), conditions["stable_tilt_rad"]))

    def _stair_verified_dwell(self, job, field, matching):
        """Elapsed time since the first matching measured stair sample.

        The interval before that first sample is not verified stable time.
        Repeated dt=0 reads add none. Phase/authority changes, mismatches and
        sample gaps reset the origin; the gap limit is the existing independent
        assess_trajectory contract, not a new locomotion tolerance.
        """
        readings = job.setdefault("stair_verified_dwell", {})
        scope = [job["id"], job["actor"], job["phase"], self.epoch, self.authority_generation]
        previous = readings.get(field)
        now = self.time
        gap_limit = job["segment"]["conditions"].get("sample_interval_s", .05)*2.5
        if not matching:
            readings.pop(field, None)
            job[field] = 0.
            return 0.
        if (previous is None or previous["scope"] != scope or now < previous["last_measured_at"]
                or now-previous["last_measured_at"] > gap_limit+1e-8):
            previous = {"scope": scope, "first_verified_at": now}
        previous["last_measured_at"] = now
        readings[field] = previous
        job[field] = now-previous["first_verified_at"]
        return job[field]

    def _motion_corridor_blocked(self, key):
        edge = self._edges.get(key, {}) if key is not None else {}
        return bool(edge.get("blocked") or edge.get("observation_status") in ("blocked", "conflict"))

    def submit(self, command):
        if isinstance(command, dict) and command.get("skill") == "cancel":
            job = self.jobs.get(command.get("job_id"))
            if job is not None and job["skill"] == "run_motion_skill":
                if command.get("expected_epoch") != self.epoch:
                    return self._reject(command, "STALE_EPOCH")
                self._finish(job, "CANCELLED", "CANCELLED")
                return {"accepted": True, "reason": "STOPPING_AND_RESTORING_POLICY", "job_id": job["id"]}
        if not isinstance(command, dict) or command.get("skill") != "run_motion_skill":
            return super().submit(command)
        if command.get("expected_epoch") != self.epoch:
            return self._reject(command, "STALE_EPOCH")
        if self._motion_skill_package is None or self._motion_skill_driver is None:
            return self._reject(command, "MOTION_SKILL_PACKAGE_UNAVAILABLE")
        if self.fatal_error or self._pending_transition:
            return self._reject(command, "EPISODE_OR_TRANSITION_UNAVAILABLE")
        actor = command.get("actor")
        legal = ("A", "B") if self.mode == "SPLIT" else ("AB",) if self.mode == "COMBINED" else ()
        if actor not in legal:
            return self._reject(command, "INACTIVE_ACTOR")
        resources = ["A", "B"] if actor == "AB" else [actor]
        if any(resource in self._resources for resource in resources):
            return self._reject(command, "RESOURCE_BUSY")
        if actor in self._occupied_edges:
            return self._reject(command, "CLEAR_PREVIOUS_CORRIDOR_FIRST")
        segment = self._motion_skill_package.resolve(command.get("target"), actor)
        if not segment["enabled"]:
            return self._reject(command, segment["reason"])
        c, geometry = segment["conditions"], segment["geometry"]
        start, end = geometry["start_pose"], geometry["end_pose"]
        if (self.robots[actor]["node"] != segment["start_node"] or not self._at(actor, start)
                or not self._motion_stationary(actor, c)):
            return self._reject(command, "MOTION_START_REQUIRES_MEASURED_POSE_AND_STOP")
        if segment["skill"] == "ascend_stairs":
            if not support_body_measurements_valid(_stair_sample(self._measured[actor], geometry, 0.), c):
                return self._reject(command, "MOTION_STAIR_WHEEL_FEEDBACK_REQUIRED")
            if any(_same_physical_fixture(segment, occupied)
                   for occupied in self._motion_fixture_occupancies.values()):
                return self._reject(command, "MOTION_PHYSICAL_FIXTURE_OCCUPIED")
        key = None if segment["skill"] == "turn_in_place" else edge_key(segment["start_node"], segment["end_node"])
        if self._motion_corridor_blocked(key):
            return self._reject(command, "MOTION_SENSED_CORRIDOR_BLOCKED")
        if key and (key in self._corridors or any(value["edge"] == key for value in self._occupied_edges.values())):
            return self._reject(command, "MOTION_CORRIDOR_OCCUPIED")
        clearance = self.parameters["minimum_separation"] + .1
        if segment["skill"] == "turn_in_place":
            clearance += c["turn_position_tolerance_m"]
        for other, robot in self.robots.items():
            if other != actor and robot["active"] and _segment_distance(robot["pose"], start, end) < clearance:
                return self._reject(command, "MOTION_SEGMENT_OCCUPIED_BY_PARTNER")
        # A navigation arrival can retain lateral error. Prepare stair entry
        # using the original controller before replacing its policy/history.
        preparing = segment["skill"] == "ascend_stairs"
        try:
            original = self._motion_skill_driver.policy_metadata(actor)
            selected = (None if preparing else self._motion_skill_driver.switch_policy(
                actor, segment["profile"], reason="motion_skill_start"))
        except Exception as exc:
            self._emit("motion_policy_switch_failed", actor=actor, phase="start", error=type(exc).__name__)
            return self._reject(command, "POLICY_SWITCH_REJECTED")
        if selected is not None and any(selected.get(name) != segment["policy_identity"][name]
               for name in ("policy_sha256", "control_config_sha256", "robot_asset_sha256", "collision_import_sha256", "policy_dt_s", "physics_dt_s")):
            # Refuse a stale registry even if a backend changed between resolve
            # and activation. Restore at the already checked stationary pose.
            try:
                self._motion_skill_driver.switch_policy(actor, original["profile"], reason="motion_identity_rollback")
            except Exception:
                self.fatal_error = "POLICY_IDENTITY_ROLLBACK_FAILED"
            return self._reject(command, "POLICY_IDENTITY_CHANGED_DURING_ACTIVATION")
        self._counter += 1
        job_id = f"job_{self._counter:04d}"
        state = self._measured[actor]
        job = {"id": job_id, "skill": "run_motion_skill", "actor": actor, "command": copy.deepcopy(command),
               "resources": resources, "started": self.time, "elapsed": 0., "settled": 0., "progress": 0.,
               "timeout": (segment["entry_preparation"]["max_seconds"] if preparing else 0.) + c.get("warmup_s", 2.) + c["duration_s"] + 6.,
               "phase": "preparing_entry" if preparing else "policy_settling",
               "segment": segment, "original_profile": original["profile"], "policy_restored": False,
               "policy_activated": not preparing, "entry_settled": 0.,
               "policy_settling_started": self.time, "baseline_z": state["z"],
               "last_yaw": state["pose"][2], "yaw_unwrapped": 0., "corridor_key": key,
               "max_tilt_rad": 0., "max_lateral_m": 0., "max_position_drift_m": 0.}
        self.jobs[job_id] = job
        if segment["skill"] == "ascend_stairs":
            job["stair_trajectory"] = []
            self._motion_fixture_occupancies[actor] = copy.deepcopy(segment)
        for resource in resources:
            self._resources[resource] = job_id
        if key:
            self._corridors[key] = job_id
            self._occupied_edges[actor] = {"edge": key, "origin": segment["start_node"], "destination": segment["end_node"]}
        self._emit("skill_started", job_id=job_id, skill=job["skill"], actor=actor, command=copy.deepcopy(command),
                   policy_profile=segment["profile"], evidence_ids=segment["evidence_ids"],
                   geometry_source=segment["geometry_source"])
        return {"accepted": True, "reason": "STARTED", "job_id": job_id}

    def _motion_ground_start_safe(self, job, pose=None):
        """Only the surveyed flat start region can authorize entry/recovery."""
        actor, segment = job["actor"], job["segment"]
        state, g, c = self._measured[actor], segment["geometry"], segment["conditions"]
        pose = state["pose"] if pose is None else pose
        start = g["start_pose"]
        if math.dist(pose[:2], start[:2]) > .50:
            return False
        origin = g["fixture_pose"]
        cosine, sine = math.cos(origin[2]), math.sin(origin[2])
        dx, dy = pose[0] - origin[0], pose[1] - origin[1]
        axial, lateral = cosine * dx + sine * dy, -sine * dx + cosine * dy
        baseline = g["reference_trial_baseline"]
        return (baseline["x"] - c["crossing_margin_m"] <= axial <= c["step_start_x_m"] - c["crossing_margin_m"]
                and abs(lateral) <= c["corridor_half_width_m"]
                and self.support_map.height_at(pose) == self.support_map.ground_z)

    def _motion_entry_control(self, job, dt, *, hold=None):
        """Bounded reverse-line-align-forward control; no lateral command.

        A fixed reverse staging point avoids changing direction at the goal's
        polar-coordinate singularity. Position targets only generate commands;
        every transition is gated by measured pose and measured velocity.
        """
        actor = job["actor"]
        state = self._measured[actor]
        pose = state["pose"]
        target = hold or job["segment"]["geometry"]["start_pose"]
        cosine, sine = math.cos(target[2]), math.sin(target[2])
        dx, dy = target[0] - pose[0], target[1] - pose[1]
        along, cross = cosine * dx + sine * dy, -sine * dx + cosine * dy
        distance = math.hypot(dx, dy)
        # A successful ordinary approach already supplies a useful forward
        # entry state. Do not turn it into a new 35cm reverse-point task.
        direct_approach = (hold is None and distance <= self.parameters["position_tolerance"]
            and abs(cross) <= .025 and along >= -.015
            and abs(_wrap(target[2]-pose[2])) <= self.parameters["yaw_tolerance"])
        control = job.setdefault("entry_control", {
            "phase": "settle" if distance <= .025 else "forward" if direct_approach else "retreat",
            "retries": 0, "integral": 0.,
            "initialization_reason": "ORDINARY_ARRIVAL_SUPPORTS_FORWARD_ENTRY" if direct_approach
                else "REVERSE_STAGING_REQUIRED",
            "staging_position_tolerance_m": .055,
            "bias_state": {"skill": "entry", "drive_bias": {actor: 0.}, "previous_drive_commands": {}}})
        velocity = state.get("linear_velocity", [0., 0., 0.])
        body_speed = math.cos(pose[2]) * velocity[0] + math.sin(pose[2]) * velocity[1]
        heading, vx = target[2], 0.
        staging = [target[0] - .35 * cosine, target[1] - .35 * sine, target[2]]
        if hold is not None:
            control["phase"] = "settle"
        if control["phase"] == "retreat":
            sx, sy = staging[0] - pose[0], staging[1] - pose[1]
            rho = math.hypot(sx, sy)
            if rho <= .055:
                control["phase"] = "align"
            else:
                error = _wrap(math.atan2(sy, sx) - pose[2] + math.pi)
                heading = pose[2] + error
                vx = -min(.10, .8 * rho) * max(0., math.cos(error)) if abs(error) <= .35 else 0.
        if control["phase"] == "align":
            sx, sy = staging[0] - pose[0], staging[1] - pose[1]
            vx = max(-.08, min(.08, 1.1 * (math.cos(pose[2])*sx + math.sin(pose[2])*sy) - .45*body_speed))
            if math.hypot(sx, sy) > .055:
                control["phase"] = "retreat"
            elif (abs(_wrap(target[2] - pose[2])) <= .035 and state.get("speed", math.inf) <= .04
                  and abs(state.get("yaw_rate", math.inf)) <= .05):
                control["phase"] = "forward"
        if control["phase"] == "forward":
            if distance <= .025:
                control["phase"] = "settle"
            elif along < -.015 or (along < .035 and abs(cross) > .025):
                control.update(phase="retreat", retries=control["retries"] + 1, integral=0.)
            else:
                heading += max(-.25, min(.25, math.atan2(1.2*cross, max(along, .12))))
                vx = min(.10, .7 * max(0., along))
        if control["phase"] == "settle":
            if hold is None and (distance > .045 or abs(cross) > .03):
                control.update(phase="retreat", retries=control["retries"] + 1, integral=0.)
            else:
                control["integral"] = max(-.04, min(.04, control["integral"] + .15*along*dt))
                vx = max(-.08, min(.08, 1.1*(math.cos(pose[2])*dx + math.sin(pose[2])*dy)
                                      + control["integral"] - .45*body_speed))
        yaw_error = _wrap(heading - pose[2])
        if actor == "AB" and control["phase"] == "settle":
            # AB v4 physically converged through retreat/align/forward using
            # moving compensation, but its terminal yaw stayed on that law's
            # discontinuity. Use continuous feedback only for the final hold;
            # a bounded integral removes stationary policy yaw bias. Keep the
            # original measured position/yaw/speed/dwell gates unchanged.
            yaw_integral = control.get("yaw_integral", 0.)
            proportional = 1.2*yaw_error - .25*state.get("yaw_rate", 0.)
            unsaturated = proportional + yaw_integral
            if abs(unsaturated) < .45 or unsaturated*yaw_error < 0.:
                yaw_integral = max(-.12, min(.12, yaw_integral + .4*yaw_error*dt))
            control["yaw_integral"] = yaw_integral
            yaw_command = max(-.45, min(.45, proportional + yaw_integral))
        else:
            control.pop("yaw_integral", None)
            yaw_command = self._dock_yaw_velocity(actor, yaw_error, .45)
        command = [vx, 0., yaw_command]
        return self._dock_bias_commands(control["bias_state"], {actor: command}, dt)[actor]

    def _motion_prepare_entry(self, job, dt):
        actor, segment = job["actor"], job["segment"]
        state, c = self._measured[actor], segment["conditions"]
        entry = segment["entry_preparation"]
        target = segment["geometry"]["start_pose"]
        if not support_body_measurements_valid(_stair_sample(state, segment["geometry"], 0.), c):
            self._finish(job, "FAILED", "MOTION_STAIR_WHEEL_FEEDBACK_REQUIRED")
            return [0., 0., 0.]
        if not self._motion_ground_start_safe(job):
            self._finish(job, "FAILED", "MOTION_ENTRY_LEFT_SURVEYED_START_REGION")
            return [0., 0., 0.]
        command = self._motion_entry_control(job, dt)
        checks = {"settle_phase": job["entry_control"]["phase"] == "settle",
                  "position": math.dist(state["pose"][:2], target[:2]) <= entry["position_tolerance_m"],
                  "yaw": abs(_wrap(state["pose"][2] - target[2])) <= entry["yaw_tolerance_rad"],
                  "speed": state.get("speed", math.inf) <= entry["speed_limit_mps"],
                  "yaw_rate": abs(state.get("yaw_rate", math.inf)) <= entry["yaw_rate_limit_rps"]}
        ready = all(checks.values())
        failures = job.setdefault("entry_gate_failures", {key: 0 for key in checks})
        for key, passed in checks.items():
            failures[key] += int(not passed)
        job["entry_settled"] = job["entry_settled"] + dt if ready else 0.
        job["entry_diagnostic"] = {
            "phase": job["entry_control"]["phase"], "retries": job["entry_control"]["retries"],
            "initialization_reason": job["entry_control"].get("initialization_reason"),
            "intermediate_staging_position_tolerance_m": .055,
            "position_error_m": math.dist(state["pose"][:2], target[:2]),
            "yaw_error_rad": abs(_wrap(state["pose"][2] - target[2])),
            "speed_mps": state.get("speed"), "yaw_rate_rps": state.get("yaw_rate"),
            "stable_dwell_s": job["entry_settled"], "ready": ready,
            "checks": checks, "failed_control_ticks": dict(failures),
            "elapsed_s": self.time - job["started"], "requested_command": list(command),
            "source": "measured_robot_feedback_and_declared_entry_protocol"}
        if (job["entry_control"]["retries"] > entry["max_retries"]
                or self.time - job["started"] > entry["max_seconds"]):
            self._finish(job, "FAILED", "MOTION_ENTRY_PREPARATION_DID_NOT_CONVERGE")
            return [0., 0., 0.]
        if job["entry_settled"] + 1e-9 < entry["stable_dwell_s"]:
            return command
        try:
            selected = self._motion_skill_driver.switch_policy(actor, segment["profile"], reason="motion_skill_start")
            job["policy_activated"] = True
            if any(selected.get(name) != segment["policy_identity"][name] for name in (
                    "policy_sha256", "control_config_sha256", "robot_asset_sha256", "collision_import_sha256", "policy_dt_s", "physics_dt_s")):
                try:
                    self._motion_skill_driver.switch_policy(actor, job["original_profile"], reason="motion_identity_rollback")
                    job["policy_activated"] = False
                except Exception:
                    self.fatal_error = "POLICY_IDENTITY_ROLLBACK_FAILED"
                raise ValueError("POLICY_IDENTITY_CHANGED_DURING_ACTIVATION")
        except Exception as exc:
            self._emit("motion_policy_switch_failed", actor=actor, phase="prepared_start", error=type(exc).__name__)
            self._finish(job, "FAILED", "PREPARED_POLICY_SWITCH_REJECTED")
            return [0., 0., 0.]
        job.update(phase="policy_settling", policy_activated=True, policy_settling_started=self.time,
                   baseline_z=state["z"], last_yaw=state["pose"][2], yaw_unwrapped=0.,
                   timeout=self.time-job["started"]+c.get("warmup_s", 2.)+c["duration_s"]+6.)
        job.pop("entry_control", None)
        self._emit("motion_policy_activated", job_id=job["id"], actor=actor, profile=segment["profile"],
                   measured_start=copy.deepcopy(state), entry_position_tolerance_m=.035,
                   entry_yaw_tolerance_rad=.04, entry_speed_limit_mps=.03, entry_yaw_rate_limit_rps=.04)
        return [0., 0., 0.]

    def _motion_entry_stop(self, job, dt):
        if not self._motion_ground_start_safe(job):
            self.fatal_error = "MOTION_ENTRY_STOP_OUTSIDE_SURVEYED_GROUND"
            self._complete_motion_result(job, "FAILED", self.fatal_error)
            return [0., 0., 0.]
        command = self._motion_entry_control(job, dt, hold=job["entry_stop_pose"])
        stationary = self._motion_stationary(job["actor"], job["segment"]["conditions"])
        job["restore_settled"] = job["restore_settled"] + dt if stationary else 0.
        if job["restore_settled"] + 1e-9 >= job["segment"]["conditions"]["stable_dwell_s"]:
            self._complete_motion_result(job, *job["pending_result"])
        return command

    def _motion_skill_update(self, job, dt):
        actor, segment = job["actor"], job["segment"]
        c, geometry = segment["conditions"], segment["geometry"]
        state, zero = self._measured[actor], [0., 0., 0.]
        if job["phase"] == "entry_stopping":
            return self._motion_entry_stop(job, dt)
        if job["phase"] == "preparing_entry":
            if self._motion_corridor_blocked(job["corridor_key"]):
                self._finish(job, "FAILED", "MOTION_SENSED_CORRIDOR_BLOCKED")
                return zero
            return self._motion_prepare_entry(job, dt)
        pose, start = state["pose"], geometry["start_pose"]
        yaw_delta = _wrap(pose[2] - job["last_yaw"])
        job["yaw_unwrapped"] += yaw_delta
        job["last_yaw"] = pose[2]
        dx, dy = pose[0] - start[0], pose[1] - start[1]
        axial = math.cos(start[2]) * dx + math.sin(start[2]) * dy
        lateral = -math.sin(start[2]) * dx + math.cos(start[2]) * dy
        tilt = max(abs(state.get("roll", 0)), abs(state.get("pitch", 0)))
        job["max_tilt_rad"] = max(job["max_tilt_rad"], tilt)
        job["max_lateral_m"] = max(job["max_lateral_m"], abs(lateral))
        job["max_position_drift_m"] = max(job["max_position_drift_m"], math.hypot(dx, dy))
        stair_sample = None
        if segment["skill"] == "ascend_stairs":
            stair_sample = _stair_sample(state, geometry, max(0., self.time - job.get("motion_started", self.time)))
            if not support_body_measurements_valid(stair_sample, c):
                self.fatal_error = "MOTION_STAIR_WHEEL_FEEDBACK_INVALID"
                self._finish(job, "FAILED", self.fatal_error)
                return zero
            if job["phase"] != "policy_settling":
                job["stair_trajectory"].append(stair_sample)
            clearance = stair_sample["z"] - stair_surface_height(stair_sample["x"], c)
            if tilt > c["fall_tilt_rad"] or clearance < c["minimum_root_z_m"]:
                self.fatal_error = "MOTION_FALL_OR_LOCAL_ROOT_COLLAPSE"
                self._finish(job, "FAILED", self.fatal_error)
                return zero
            if abs(stair_sample["y"]) > c["corridor_half_width_m"]:
                self._finish(job, "FAILED", "MOTION_LEFT_SURVEYED_CORRIDOR")
                return zero
            if stair_sample["x"] > c["stair_landing_end_x_m"] - c["crossing_margin_m"]:
                self._finish(job, "FAILED", "MOTION_LEFT_TOP_LANDING")
                return zero
        if job["phase"] in ("braking", "restoring_policy"):
            if self._motion_corridor_blocked(job["corridor_key"]) and job.get("pending_result", (None,))[0] == "SUCCEEDED":
                self._finish(job, "FAILED", "MOTION_SENSED_CORRIDOR_BLOCKED")
                return zero
            return self._motion_restore(job, dt)
        if self._motion_corridor_blocked(job["corridor_key"]):
            self._finish(job, "FAILED", "MOTION_SENSED_CORRIDOR_BLOCKED")
            return zero
        if tilt > c["fall_tilt_rad"] or state["z"] < c["minimum_root_z_m"]:
            self._finish(job, "FAILED", "MOTION_FALL_OR_ROOT_COLLAPSE")
            return zero
        if job["phase"] == "policy_settling":
            if (math.hypot(dx, dy) > self.parameters["position_tolerance"]
                    or abs(_wrap(pose[2] - start[2])) > self.parameters["yaw_tolerance"]):
                self._finish(job, "FAILED", "POLICY_SWITCH_MOVED_OUTSIDE_START_POSE")
            elif self.time - job["policy_settling_started"] >= c.get("warmup_s", 2.):
                if self._motion_stationary(actor, c):
                    job.update(phase="executing", motion_started=self.time, baseline_z=state["z"], yaw_unwrapped=0.,
                               max_tilt_rad=tilt, max_lateral_m=abs(lateral), max_position_drift_m=math.hypot(dx, dy))
                    if stair_sample is not None:
                        job["stair_trajectory"] = [stair_sample]
                elif self.time - job["policy_settling_started"] >= c.get("warmup_s", 2.) + 2.:
                    self._finish(job, "FAILED", "POLICY_DID_NOT_SETTLE_AT_START")
            return zero
        if self.time - job["motion_started"] > c["duration_s"]:
            self._finish(job, "TIMEOUT", "MOTION_TARGET_NOT_REACHED_WITHIN_SAMPLED_DURATION")
            return zero
        if segment["skill"] == "turn_in_place":
            angle, achieved = c["turn_angle_rad"], job["yaw_unwrapped"]
            signed_progress = math.copysign(1., angle) * achieved
            if job["max_position_drift_m"] > c["turn_position_tolerance_m"]:
                self._finish(job, "FAILED", "MOTION_TURN_TRANSLATION_LIMIT")
                return zero
            reached = signed_progress >= abs(angle)
            geometry_ok = reached and abs(achieved - angle) <= c["turn_overshoot_rad"]
            action = [0., 0., c["command_yaw_rps"]]
            job["progress"] = min(.99, max(0., signed_progress / abs(angle)))
            if signed_progress > abs(angle) + c["turn_overshoot_rad"]:
                self._finish(job, "FAILED", "MOTION_TURN_OVERSHOOT")
                return zero
        elif segment["skill"] == "ascend_stairs":
            reached = tilt <= c["stable_tilt_rad"] and stair_geometry_reached(stair_sample, c, {"z": job["baseline_z"]})
            # The measured stair contract is a stable landing region, not a
            # precise navigation pose. Absolute yaw/XY alignment belongs to a
            # later flat-policy navigation action and cannot be added here.
            geometry_ok = reached
            # Match the independent trial: latch the top-landing stop command.
            # Loss of endpoint geometry cannot restart ascent near a far edge.
            job["stair_stop_latched"] = job.get("stair_stop_latched", False) or reached
            action = zero if job["stair_stop_latched"] else [c["command_x_mps"], 0., 0.]
            job["progress"] = min(.99, max(0., axial / geometry["distance_m"]))
        else:
            if job["max_lateral_m"] > c["corridor_half_width_m"]:
                self._finish(job, "FAILED", "MOTION_LEFT_SURVEYED_CORRIDOR")
                return zero
            reached = axial >= geometry["distance_m"]
            rise = state["z"] - job["baseline_z"]
            geometry_ok = (reached and abs(rise - c["step_height_m"]) <= c["height_tolerance_m"]
                           and math.dist(pose[:2], geometry["end_pose"][:2]) <= self.parameters["position_tolerance"]
                           and abs(_wrap(pose[2] - geometry["end_pose"][2])) <= self.parameters["yaw_tolerance"])
            if segment["skill"] == "ascend_step":
                far_edge = geometry["step_edge_distance_m"] + c["platform_length_m"] - c["crossing_margin_m"]
                geometry_ok = geometry_ok and axial <= far_edge
            action = [c["command_x_mps"], 0., 0.]
            job["progress"] = min(.99, max(0., axial / geometry["distance_m"]))
            if axial > geometry["distance_m"] + max(.3, self.parameters["position_tolerance"]):
                self._finish(job, "FAILED", "MOTION_ENDPOINT_OVERSHOOT")
                return zero
        job["phase"] = "endpoint_settling" if reached else "executing"
        endpoint_stable = geometry_ok and self._motion_stationary(actor, c)
        if stair_sample is not None:
            self._stair_verified_dwell(job, "settled", endpoint_stable)
        else:
            job["settled"] = job["settled"] + dt if endpoint_stable else 0.
        if job["settled"] + 1e-9 >= c["stable_dwell_s"]:
            if stair_sample is not None:
                job["stair_stable_endpoint_measured"] = True
            self._finish(job, "SUCCEEDED", "MEASURED_MOTION_ENDPOINT_AND_STABILITY")
            return zero
        return zero if reached else action

    def _finish(self, job, status, reason):
        if job.get("skill") != "run_motion_skill":
            return super()._finish(job, status, reason)
        if job.get("_motion_completing"):
            return super()._finish(job, status, reason)
        job.setdefault("pending_result", (status, reason))
        if job.get("phase") in ("preparing_entry", "entry_stopping") and not job.get("policy_activated"):
            if self.fatal_error or not self._healthy(job["actor"]) or not self._motion_ground_start_safe(job):
                self.fatal_error = self.fatal_error or "MOTION_ENTRY_STOP_OUTSIDE_SURVEYED_GROUND"
                return self._complete_motion_result(job, "FAILED", reason)
            if job["phase"] == "entry_stopping":
                if status == "TIMEOUT":
                    self.fatal_error = "MOTION_ENTRY_STOP_TIMEOUT"
                    return self._complete_motion_result(job, "FAILED", self.fatal_error)
                return
            job.update(phase="entry_stopping", policy_restored=True, restore_settled=0.,
                       entry_stop_pose=list(self._measured[job["actor"]]["pose"]),
                       timeout=self.time-job["started"]+6.)
            return
        if self.fatal_error or not self._healthy(job["actor"]):
            # Never force a controller change on a fallen/unobserved body.
            self.fatal_error = self.fatal_error or "MOTION_UNSAFE_TO_RESTORE_POLICY"
            return self._complete_motion_result(job, "FAILED", reason + ":POLICY_RESTORE_UNSAFE")
        if job.get("phase") in ("braking", "restoring_policy"):
            if status == "FAILED" and job["segment"]["skill"] == "ascend_stairs":
                # A landing excursion after the first stable endpoint still
                # invalidates the online action, even if feedback returns.
                if job["pending_result"][0] == "SUCCEEDED":
                    job["pending_result"] = (status, reason)
            if status == "TIMEOUT":
                self.fatal_error = "MOTION_POLICY_RESTORE_TIMEOUT"
                return self._complete_motion_result(job, "FAILED", self.fatal_error)
            if status == "CANCELLED":
                job["pending_result"] = (status, reason)
            return
        job.update(phase="braking", pending_result=(status, reason), restore_settled=0.,
                   timeout=self.time - job["started"] + 6., restore_started=self.time)
        if (job["segment"]["skill"] == "ascend_stairs" and "motion_started" not in job
                and self._motion_ground_start_safe(job)):
            job["ground_abort_hold_pose"] = list(self._measured[job["actor"]]["pose"])
            job.pop("entry_control", None)  # policy changed; flat bias is invalid

    def _motion_restore(self, job, dt):
        actor, c = job["actor"], job["segment"]["conditions"]
        if job["phase"] == "braking":
            stop_command = [0., 0., 0.]
            if job.get("ground_abort_hold_pose") is not None:
                if not self._motion_ground_start_safe(job):
                    self.fatal_error = "MOTION_ENTRY_STOP_OUTSIDE_SURVEYED_GROUND"
                    self._complete_motion_result(job, "FAILED", self.fatal_error)
                    return stop_command
                stop_command = self._motion_entry_control(job, dt, hold=job["ground_abort_hold_pose"])
            stationary = self._motion_stationary(actor, c)
            is_stairs = job["segment"]["skill"] == "ascend_stairs"
            if is_stairs and job["pending_result"][0] == "SUCCEEDED":
                sample = _stair_sample(self._measured[actor], job["segment"]["geometry"], self.time)
                stationary = stationary and stair_geometry_reached(sample, c, {"z": job["baseline_z"]})
            if is_stairs:
                self._stair_verified_dwell(job, "restore_settled", stationary)
            else:
                job["restore_settled"] = job["restore_settled"] + dt if stationary else 0.
            if job["restore_settled"] + 1e-9 < c["stable_dwell_s"]:
                return stop_command
            target = (job["segment"]["geometry"]["end_pose"] if job["pending_result"][0] == "SUCCEEDED" and not is_stairs
                      else self._measured[actor]["pose"])
            if is_stairs:
                # A flat policy is not a calibrated mid-flight recovery. Check
                # the stopped surface before changing controllers at all, then
                # hold this actual pose rather than seeking a nominal node.
                job["restore_hold_pose"] = list(target)
                job["handoff_pose"] = list(target)
                self._motion_restore_hold_command(job)
                if job["id"] not in self.jobs:
                    return [0., 0., 0.]
            try:
                result = self._motion_skill_driver.switch_policy(actor, job["original_profile"], reason="motion_skill_restore")
                if result.get("profile") != job["original_profile"]:
                    raise RuntimeError("Backend returned the wrong restored policy")
                # A failed/cancelled traversal must never seek its old node or
                # the unachieved endpoint. Capture the actual braking position
                # only after the sampled policy has physically stopped.
                job.update(phase="restoring_policy", restore_settled=0., policy_restored=True,
                           restore_hold_pose=list(target))
            except Exception as exc:
                self.fatal_error = "MOTION_POLICY_RESTORE_FAILED"
                self._emit("motion_policy_switch_failed", actor=actor, phase="restore", error=type(exc).__name__)
                self._complete_motion_result(job, "FAILED", self.fatal_error)
                return [0., 0., 0.]
            return self._motion_restore_hold_command(job)
        else:
            command = self._motion_restore_hold_command(job)
            if job["id"] not in self.jobs:
                return [0., 0., 0.]
            stationary = self._motion_stationary(actor, c) and self._at(actor, job["restore_hold_pose"])
            if job["segment"]["skill"] == "ascend_stairs" and job["pending_result"][0] == "SUCCEEDED":
                sample = _stair_sample(self._measured[actor], job["segment"]["geometry"], self.time)
                stationary = stationary and stair_geometry_reached(sample, c, {"z": job["baseline_z"]})
            if job["segment"]["skill"] == "ascend_stairs":
                self._stair_verified_dwell(job, "restore_settled", stationary)
            else:
                job["restore_settled"] = job["restore_settled"] + dt if stationary else 0.
            if job["restore_settled"] + 1e-9 < c["stable_dwell_s"]:
                return command
            status, reason = job["pending_result"]
            goal = (job["restore_hold_pose"] if job["segment"]["skill"] == "ascend_stairs"
                    else job["segment"]["geometry"]["end_pose"])
            if status == "SUCCEEDED" and not self._at(actor, goal):
                status, reason = "FAILED", "RESTORED_POLICY_DID_NOT_HOLD_ENDPOINT"
            self._complete_motion_result(job, status, reason)
            return command

    def _motion_restore_hold_command(self, job):
        """Bounded feedback after baseline restoration, never terrain traversal.

        Constant zero commands can drift with the baseline flat policy. Reuse
        ordinary measured station keeping only after that policy is restored.
        A step's crossing margin bounds the same-surface hold region; neither
        an old graph node nor a target across an edge can authorize recovery.
        """
        actor = job["actor"]
        pose, target = self._measured[actor]["pose"], job["restore_hold_pose"]
        command = self._station_velocity(actor, target)
        safe = math.dist(pose[:2], target[:2]) <= .30
        if job["segment"]["skill"] in ("ascend_step", "ascend_stairs"):
            c, g = job["segment"]["conditions"], job["segment"]["geometry"]
            start = g["start_pose"]
            cosine, sine = math.cos(start[2]), math.sin(start[2])

            def surface(point):
                dx, dy = point[0] - start[0], point[1] - start[1]
                axial, lateral = cosine * dx + sine * dy, -sine * dx + cosine * dy
                if job["segment"]["skill"] == "ascend_stairs":
                    baseline = g["reference_trial_baseline"]
                    axial += baseline["x"]
                    lateral += baseline["y"]
                if abs(lateral) > c["corridor_half_width_m"]:
                    return None
                edge = c["step_start_x_m"] if job["segment"]["skill"] == "ascend_stairs" else g["step_edge_distance_m"]
                margin = c["crossing_margin_m"]
                if axial <= edge - margin + 1e-9:
                    return "ground"
                if job["segment"]["skill"] == "ascend_stairs":
                    edge = c["stair_last_riser_x_m"]
                lateral_limit = (c["corridor_half_width_m"] if job["segment"]["skill"] == "ascend_stairs"
                                 else c["platform_width_m"] / 2 - margin)
                if (edge + margin - 1e-9 <= axial <= edge + c["platform_length_m"] - margin + 1e-9
                        and abs(lateral) <= lateral_limit + 1e-9):
                    return "platform"
                return None

            # This is a command guard, not a claim about future measured motion.
            # Re-evaluate measured pose every frame and abort if it leaves the
            # bounded surface. Existing separation/health guards also apply.
            cy, sy = math.cos(pose[2]), math.sin(pose[2])
            predicted = [pose[0] + .5 * (cy * command[0] - sy * command[1]),
                         pose[1] + .5 * (sy * command[0] + cy * command[1])]
            region = surface(target)
            safe = safe and region is not None and surface(pose) == region and surface(predicted) == region
        if not safe:
            self.fatal_error = "MOTION_RESTORE_HOLD_OUTSIDE_LOCAL_SAFE_REGION"
            self._complete_motion_result(job, "FAILED", self.fatal_error)
            return [0., 0., 0.]
        return command

    @staticmethod
    def _motion_restore_diagnostic(job):
        result = {"policy_restored": job.get("policy_restored", False)}
        if "entry_diagnostic" in job:
            result["entry_preparation"] = copy.deepcopy(job["entry_diagnostic"])
        if "pending_result" in job:
            status, reason = job["pending_result"]
            result["pending_result"] = {"status": status, "reason": reason}
        if "restore_hold_pose" in job:
            result["restore_hold_pose"] = list(job["restore_hold_pose"])
        if "handoff_pose" in job:
            result["handoff_pose"] = list(job["handoff_pose"])
        if "endpoint_alignment_required" in job:
            result["endpoint_alignment_required"] = job["endpoint_alignment_required"]
        return result

    def _complete_motion_result(self, job, status, reason):
        actor, segment = job["actor"], job["segment"]
        if status == "SUCCEEDED":
            self.robots[actor]["node"] = segment["end_node"]
            self._hold_targets[actor] = list(job["restore_hold_pose"] if segment["skill"] == "ascend_stairs"
                                             else segment["geometry"]["end_pose"])
            if segment["skill"] == "ascend_stairs":
                job["endpoint_alignment_required"] = not self._at(actor, segment["geometry"]["end_pose"])
            self._occupied_edges.pop(actor, None)
            self._motion_fixture_occupancies.pop(actor, None)
        elif self._healthy(actor):
            self._hold_targets[actor] = list(self._measured[actor]["pose"])
            if self._at(actor, segment["geometry"]["start_pose"], stationary=False):
                self._occupied_edges.pop(actor, None)
                self._motion_fixture_occupancies.pop(actor, None)
            elif ((not job.get("policy_activated", True)
                   or (job.get("ground_abort_hold_pose") is not None and job.get("policy_restored")))
                  and self._motion_ground_start_safe(job)):
                # A failed warmup can stop slightly outside the navigation
                # arrival tolerance while remaining wholly on the surveyed
                # ground. It is a failed skill at a real measured pose, not an
                # uncalibrated descent or permission to mark the goal reached.
                self._occupied_edges.pop(actor, None)
                self._motion_fixture_occupancies.pop(actor, None)
            elif segment["skill"] in ("ascend_step", "ascend_stairs"):
                # No calibrated descending/recovery skill exists yet. Ordinary
                # navigation must not quietly backtrack through this terrain.
                self.fatal_error = self.fatal_error or ("FAILED_STAIRS_REQUIRES_CALIBRATED_RECOVERY"
                    if segment["skill"] == "ascend_stairs" else "FAILED_STEP_REQUIRES_CALIBRATED_RECOVERY")
        stair_metrics = {}
        stair_measurements = None
        if segment["skill"] == "ascend_stairs":
            stair_metrics = stair_progress_metrics(job["stair_trajectory"], segment["conditions"], {"z": job["baseline_z"]})
            stair_metrics.update(top_landing_stable_pass=bool(job.get("stair_stable_endpoint_measured")),
                                 online_policy_restored_and_completed=status == "SUCCEEDED")
            if self._motion_measurement_dir is not None:
                relative = Path("motion_measurements") / (job["id"]+".json")
                destination = self._motion_measurement_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = {"schema_version": 1, "job_id": job["id"], "actor": actor,
                    "coordinate_frame": "fixture_local_xy_absolute_world_z",
                    "fixture_pose": segment["geometry"]["fixture_pose"],
                    "conditions": segment["conditions"], "baseline": {"z": job["baseline_z"]},
                    "motion_started_at": job.get("motion_started"), "completed_at": self.time,
                    "samples": job["stair_trajectory"],
                    "source": "measured_root_and_wheel_link_centres_no_contact_force_claim"}
                encoded = (json.dumps(data, ensure_ascii=False, allow_nan=False)+"\n").encode("utf-8")
                temporary = destination.with_suffix(".json.tmp")
                temporary.write_bytes(encoded)
                temporary.replace(destination)
                stair_measurements = {"path": relative.as_posix(), "sha256": hashlib.sha256(encoded).hexdigest(),
                    "sample_count": len(job["stair_trajectory"]),
                    "scope": "raw_measured_feedback_for_independent_offline_audit_not_agent_input"}
        self._emit("motion_skill_result", job_id=job["id"], actor=actor, segment_id=segment["id"],
                   status=status, reason=reason, profile=segment["profile"], restored_profile=job["original_profile"],
                   **self._motion_restore_diagnostic(job), evidence_ids=segment["evidence_ids"],
                   measured_endpoint=copy.deepcopy(self._measured.get(actor)),
                   max_tilt_rad=job["max_tilt_rad"], max_lateral_m=job["max_lateral_m"],
                   stair_progress=stair_metrics,
                   stair_measurements=stair_measurements,
                   geometry_source=segment["geometry_source"])
        job["_motion_completing"] = True
        result = super()._finish(job, status, reason)
        # The coordinator consumes ordinary skill_result records. Keep the
        # original motion failure visible even when restoration fails later.
        if self._recent and self._recent[-1].get("job_id") == job["id"]:
            self._recent[-1].update(self._motion_restore_diagnostic(job))
        return result
