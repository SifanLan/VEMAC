"""Feedback-driven mission skills for a running robot simulator.

Unlike :mod:`mission_sim.core`, this module never integrates robot positions.
The backend supplies measured poses on every update and receives body-frame
velocity targets. Reconfiguration is an explicitly abstract, acknowledged model
replacement; all navigation, arrival, stability and task guards use feedback.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any

from .core import World, edge_key, route
from .docking_geometry import load_docking_geometry, project_terminal_dock_commands
from .support_surfaces import SupportSurfaceMap
from .execution_ledger import ExecutionLedger
from .topology_state import TopologyState
from .task_graph import task_dependency_ids, task_graph_snapshot, task_readiness, validate_task_graph
from .wheel_path_tracking import ordinary_turn_yaw_control
from .ab_stationary_control import ab_stationary_control


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _clip(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class LiveMission:
    """Shared skill contract driven by actual simulator observations.

    ``update(states, dt)`` accepts ``{actor: {pose: [x,y,yaw], z, speed,
    upright}}``. ``speed`` is planar speed, ``upright`` may be a boolean or
    upward-axis cosine, and optional ``yaw_rate`` is used for arrival guards.
    Missing, nonfinite or fallen actor feedback fails its active skill safely.
    ``take_transition`` emits a model replacement request once. The backend
    must apply it and call ``confirm_transition``. Splitting then remains a
    running skill until the two measured robots have physically driven apart.

    Node metadata may define ``bay_poses``, ``dock_poses`` and ``split_poses``.
    Pose defaults are suitable for an open staging region, not an arbitrary
    narrow corridor. Graph edges must describe collision-free physical routes.
    """

    def __init__(self, scenario: dict, seed: int = 0):
        # Reuse schema validation only; none of World's position integration or
        # duration-based navigation methods are called by this implementation.
        validated = World(scenario, seed=seed)
        self.name, self.seed = validated.name, seed
        self.graph = copy.deepcopy(validated.graph)
        perception_config = scenario.get("perception", {})
        support_rows = scenario.get("support_surfaces", perception_config.get("support_surfaces", []))
        if ("support_surfaces" in scenario and "support_surfaces" in perception_config
                and scenario["support_surfaces"] != perception_config["support_surfaces"]):
            raise ValueError("Runtime and perception support priors must agree")
        self.support_map = SupportSurfaceMap(support_rows, perception_config.get("ground_z", 0.))
        self.parameters = {
            **validated.parameters,
            "split_speed": .35, "combined_speed": .30,
            "position_tolerance": .16, "yaw_tolerance": .20,
            "settle_speed": .15, "settle_yaw_rate": .25,
            "settle_duration": .30, "dock_position_tolerance": .10,
            "minimum_height": .18, "minimum_upright": .60,
            "maximum_arrival_clearance": .85,
            "minimum_separation": .60, "skill_timeout": 240.0,
            "station_keep_gain": 1.0, "station_keep_damping": .35,
            "position_control_deadband": .025, "yaw_control_deadband": .02,
            "scan_yaw_integral_gain": .8, "scan_yaw_integral_limit": .4,
            "scan_yaw_stall_seconds": 6., "scan_yaw_progress_epsilon": .015,
            "stationary_failure_distance": .60, "stationary_failure_yaw": 1.2,
            "dock_surface_gap_target": .002, "dock_surface_gap_max": .006,
            "dock_handoff_position_tolerance": .003,
            "dock_handoff_orientation_tolerance": .08,
            "dock_surface_penetration_tolerance": .003,
            "dock_lateral_tolerance": .012, "dock_vertical_tolerance": .015,
            "dock_yaw_tolerance": .05, "dock_tilt_tolerance": .08,
            "dock_settle_speed": .07, "dock_relative_speed": .06,
            "dock_settle_yaw_rate": .10, "dock_approach_speed": .12,
            "dock_position_deadband": .002, "dock_integral_gain": .12,
            "dock_integral_limit": .06,
            "dock_drive_bias_limit_mps": .12,
            "dock_yaw_static_compensation": .14, "dock_yaw_control_deadband": .012,
            "dock_posture_mode": "disabled",
            "dock_vertical_stall_seconds": 4.0, "dock_vertical_recovery_attempts": 1,
            "split_clearance_distance": 1.10, "split_position_tolerance": .04,
            "split_settle_speed": .07, "split_settle_yaw_rate": .10,
            "split_alignment_tolerance": .10, "split_overlap_tolerance": .015,
            "split_stall_timeout": 8.0, "split_progress_distance": .01,
            **copy.deepcopy(scenario.get("parameters", {})),
        }
        if self.parameters["dock_posture_mode"] not in ("disabled", "calibration", "feedback"):
            raise ValueError("Unknown dock_posture_mode")
        for key in ("position_tolerance", "yaw_tolerance", "settle_speed",
                    "settle_yaw_rate", "settle_duration", "dock_position_tolerance",
                    "minimum_height", "minimum_upright", "minimum_separation", "maximum_arrival_clearance",
                    "station_keep_gain", "station_keep_damping", "position_control_deadband",
                    "yaw_control_deadband", "stationary_failure_distance", "stationary_failure_yaw",
                    "scan_yaw_integral_gain", "scan_yaw_integral_limit",
                    "scan_yaw_stall_seconds", "scan_yaw_progress_epsilon"):
            value = self.parameters[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.parameters["maximum_arrival_clearance"] <= self.parameters["minimum_height"]:
            raise ValueError("maximum_arrival_clearance must exceed minimum_height")
        for key in ("dock_surface_gap_target", "dock_surface_gap_max", "dock_surface_penetration_tolerance",
                    "dock_handoff_position_tolerance", "dock_handoff_orientation_tolerance",
                    "dock_lateral_tolerance", "dock_vertical_tolerance", "dock_yaw_tolerance",
                    "dock_tilt_tolerance", "dock_settle_speed", "dock_relative_speed",
                    "dock_settle_yaw_rate", "dock_approach_speed", "dock_position_deadband",
                    "dock_integral_gain", "dock_integral_limit", "dock_vertical_stall_seconds"):
            value = self.parameters[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        attempts = self.parameters["dock_vertical_recovery_attempts"]
        bias_limit = self.parameters["dock_drive_bias_limit_mps"]
        if (isinstance(bias_limit, bool) or not isinstance(bias_limit, (int, float))
                or not math.isfinite(bias_limit) or not 0 < bias_limit <= .20):
            raise ValueError("dock_drive_bias_limit_mps must be finite and in (0, .20]")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or not 0 <= attempts <= 3:
            raise ValueError("dock_vertical_recovery_attempts must be an integer between zero and three")
        for key in ("dock_yaw_static_compensation", "dock_yaw_control_deadband"):
            if not isinstance(self.parameters[key], (int, float)) or not math.isfinite(self.parameters[key]) or self.parameters[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        self.parameters["dock_handoff_orientation_tolerance"] = min(
            self.parameters["dock_handoff_orientation_tolerance"], .08)
        for key in ("split_clearance_distance", "split_position_tolerance", "split_settle_speed",
                    "split_settle_yaw_rate", "split_alignment_tolerance", "split_overlap_tolerance",
                    "split_stall_timeout", "split_progress_distance"):
            if not isinstance(self.parameters[key], (int, float)) or not math.isfinite(self.parameters[key]) or self.parameters[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.parameters["split_clearance_distance"] - 2 * self.parameters["split_position_tolerance"] <= self.parameters["minimum_separation"]:
            raise ValueError("split_clearance_distance must leave ordinary navigation clearance")
        if self.parameters["dock_surface_gap_target"] >= self.parameters["dock_surface_gap_max"]:
            raise ValueError("dock_surface_gap_target must be below dock_surface_gap_max")
        if self.parameters["dock_surface_gap_max"] > .006 or self.parameters["dock_handoff_position_tolerance"] > .003:
            raise ValueError("Visible docking gap must be <=6mm and each morphology handoff <=3mm")
        self.docking_geometry = load_docking_geometry()
        self._dock_alignment: dict | None = None
        self._dock_transition_measurements: list[dict] = []
        self._split_transition_measurements: list[dict] = []
        self._split_separation_measurements: list[dict] = []
        self._close_pair_hold = False
        for node in self.graph["nodes"].values():
            for purpose in ("bay", "dock", "split"):
                poses = node.get(f"{purpose}_poses", {})
                if not isinstance(poses, dict):
                    raise ValueError(f"{purpose}_poses must map actors to poses")
                for actor, pose in poses.items():
                    if (actor not in ("A", "B", "AB") or not isinstance(pose, (list, tuple))
                            or len(pose) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)):
                        raise ValueError(f"{purpose}_poses must contain finite [x, y, yaw] poses")
        self.support_map.validate_nodes(self.graph["nodes"])
        self.time = 0.0
        self.fatal_error: str | None = None
        self.mode = scenario.get("initial_mode", "SPLIT")
        if self.mode not in ("SPLIT", "COMBINED"):
            raise ValueError("initial_mode must be SPLIT or COMBINED")
        self.epoch = 0
        self.jobs: dict[str, dict] = {}
        self.events: list[dict] = []
        self.execution_ledger = ExecutionLedger(self.epoch)
        # Compatibility alias used by derived skills. There is one resource
        # table, owned by the ledger; never replace this dictionary.
        self._resources = self.execution_ledger.resources
        self.topology_state = TopologyState(self.mode)
        self._dispatch_depth = 0
        self._dispatch_command = None
        self._velocity_owners = {}
        self._velocity_scopes = {}
        self._velocity_generation = self.execution_ledger.generation
        self._task_dependency_cache = None
        self._corridors: dict[tuple[str, str], str] = {}
        # Physical occupancy outlives a cancelled job. An interrupted robot must
        # clear its existing corridor before it can follow a different route.
        self._occupied_edges: dict[str, dict] = {}
        # Different edges can merge at one physical waypoint. Reserve its
        # clearance region before entering an edge. At arrival, continuously
        # measured occupancy takes over; an old waypoint center must not remain
        # a ghost obstacle after its robot moves toward a nearby waiting bay.
        self._waypoint_reservations: dict[tuple[str, str], dict] = {}
        self._recent: list[dict] = []
        self._counter = 0
        self._measured: dict[str, dict] = {}
        self._hold_targets: dict[str, list[float]] = {}
        self._pending_transition: dict | None = None
        self._transition_delivered = False
        self._rng = random.Random(seed)
        self._dock_failures = scenario.get("dock_failures", 0)
        self._hidden_events = sorted(copy.deepcopy(scenario.get("hidden_events", [])), key=lambda e: e["time"])
        self._event_index = 0
        self._edges = {edge_key(e["a"], e["b"]): e for e in self.graph["edges"]}
        self.robots = {}
        for actor in ("A", "B"):
            node = scenario["robots"][actor]
            self.robots[actor] = {"node": node, "pose": self.pose_for(node, actor), "active": True, "busy": None, "measured": False}
        self.robots["AB"] = {"node": scenario["robots"]["A"], "pose": self.pose_for(scenario["robots"]["A"], "AB"), "active": False, "busy": None, "measured": False}
        if self.mode == "COMBINED":
            initial_node = scenario.get("initial_node", scenario["robots"]["A"])
            if initial_node not in self.graph["nodes"]:
                raise ValueError("initial_node must reference an existing deployment node")
            for actor, robot in self.robots.items():
                robot["active"] = actor == "AB"
            self.robots["AB"].update(node=initial_node, pose=self.pose_for(initial_node, "AB"))
        self._tasks = {}
        for original in scenario.get("tasks", []):
            task = {"duration": 3.0, "requires": "ANY", "release": 0.0,
                    "priority": 1.0, **copy.deepcopy(original), "status": "hidden"}
            task["after"] = task_dependency_ids(task)
            self._tasks[task["id"]] = task
        self._validate_dependencies()
        self._distance = {actor: 0.0 for actor in self.robots}
        self._mode_seconds = {mode: 0.0 for mode in ("SPLIT", "COMBINED", "DOCKING", "SPLITTING")}
        self._release_events()

    def _validate_dependencies(self) -> None:
        validate_task_graph(self._tasks)

    def pose_for(self, node: str, actor: str, purpose: str = "bay") -> list[float]:
        meta = self.graph["nodes"][node]
        poses = meta.get(f"{purpose}_poses", {})
        if actor in poses:
            return list(poses[actor])
        x, y = meta["xy"]
        yaw = float(meta.get("yaw", 0.0))
        if actor == "AB" or not (meta.get("dock") or meta.get("split")):
            return [x, y, yaw]
        # Nodes denote staging regions. Keep two independently parked bodies
        # apart even when they have the same logical node label.
        offset = .45 if purpose == "dock" else .85
        sign = 1 if actor == "A" else -1
        return [x + sign * offset * math.cos(yaw), y + sign * offset * math.sin(yaw), yaw]

    def _emit(self, event_type: str, **fields: Any) -> dict:
        if event_type == "skill_started" and fields.get("job_id") in self.jobs:
            job = self.jobs[fields["job_id"]]
            source = self._dispatch_command or job["command"]
            job["command_id"] = source.get("command_id") or self.execution_ledger.next_command_id()
            for key in ("command_id", "decision_id", "expected_authority_generation", "authority_ttl_s", "issuer"):
                if key in source:
                    job["command"][key] = copy.deepcopy(source[key])
            job["command"]["command_id"] = job["command_id"]
            if job["skill"] in ("dock", "split"):
                self.execution_ledger.revoke("RECONFIGURATION_STARTED", now=self.time)
                self.topology_state.begin(job, self.time)
            self.execution_ledger.start(job, epoch=self.epoch, now=self.time)
            fields.update(command_id=job["command_id"], decision_id=job["command"].get("decision_id"),
                          transaction_id=job.get("transaction_id"), command=copy.deepcopy(job["command"]))
        fields.setdefault("authority_generation", self.execution_ledger.generation)
        event = {"time": round(self.time, 6), "type": event_type, **fields}
        self.events.append(event)
        return event

    def _release_events(self) -> None:
        for task in self._tasks.values():
            dependencies_done = all(self._tasks[dep]["status"] == "done" for dep in task_dependency_ids(task))
            if task["status"] == "hidden" and task.get("released_at", task["release"]) <= self.time + 1e-9 and dependencies_done:
                task["status"] = "pending"
                self._emit("task_released", task_id=task["id"], priority=task["priority"])
        while self._event_index < len(self._hidden_events):
            event = self._hidden_events[self._event_index]
            if event["time"] > self.time + 1e-9:
                break
            self._event_index += 1
            blocked = event["type"] == "block_edge"
            self._edges[edge_key(*event["edge"])]["blocked"] = blocked
            self._emit("edge_blocked" if blocked else "edge_unblocked", edge=event["edge"])

    def observe(self) -> dict:
        robots = copy.deepcopy(self.robots)
        for actor in ("A", "B"):
            robots[actor]["busy"] = self._resources.get(actor)
        robots["AB"]["busy"] = self._resources.get("A") if self.mode in ("COMBINED", "SPLITTING") else None
        for actor, robot in robots.items():
            for key in ("yaw_rate", "linear_velocity"):
                if key in self._measured.get(actor, {}):
                    robot[key] = copy.deepcopy(self._measured[actor][key])
            occupancy = self._occupied_edges.get(actor)
            robot["occupied_corridor"] = list(occupancy["edge"]) if occupancy else None
            robot["at_node_pose"] = bool(robot["active"] and self._at(actor, self.pose_for(robot["node"], actor)))
        jobs = []
        for job in self.jobs.values():
            public = {key: copy.deepcopy(job[key]) for key in ("id", "skill", "actor", "started", "timeout", "command", "resources")}
            public.update(progress=job.get("progress", 0.0), phase=job.get("phase", "executing"), waiting=job.get("waiting", False))
            if job["skill"] == "navigate":
                public["target"] = job["command"]["target"]
                if job.get("traffic_wait_reason"):
                    public["traffic_wait_reason"] = job["traffic_wait_reason"]
                if job.get("scan_staging_stop_control"):
                    public["scan_staging_stop_control"] = copy.deepcopy(job["scan_staging_stop_control"])
                for key in ("navigation_turn_anchor", "navigation_hold_control", "wheel_path_tracking"):
                    if key in job:
                        public[key] = copy.deepcopy(job[key])
            elif job["skill"] == "dock":
                public["dock_alignment"] = copy.deepcopy(self._dock_alignment)
                public["settled_seconds"] = job.get("settled", 0.0)
                public["diagnostic"] = copy.deepcopy(job.get("diagnostic", {}))
                public["recovery_attempts"] = job.get("vertical_recoveries", 0)
                public["vertical_stall_seconds"] = job.get("vertical_stall_elapsed", 0.0)
                public["preinsertion_bias_locked"] = job.get("preinsertion_bias_locked", False)
                public["preinsertion_bias_settle"] = copy.deepcopy(job.get("preinsertion_bias_settle", {}))
                public["terminal_stall_watchdog"] = copy.deepcopy(job.get("terminal_stall_watchdog", {}))
                public["terminal_bias_recovery_attempts"] = job.get("terminal_bias_recoveries", 0)
                if job.get("terminal_approach_active"):
                    public["terminal_approach"] = copy.deepcopy(job.get("terminal_approach", {}))
            elif job["skill"] == "split":
                public["settled_seconds"] = job.get("settled", 0.0)
                public["split_initial_measurement"] = copy.deepcopy(job.get("split_initial_measurement"))
                public["separation_targets"] = copy.deepcopy(job.get("separation_targets"))
                public["separation_measurement"] = copy.deepcopy(self._dock_alignment) if job.get("separation_started") else None
                public["separation_progress"] = {key: job.get(key) for key in
                    ("initial_root_distance", "max_root_distance", "last_separation_progress_at")}
            elif job.get("exploration_scan"):
                public["scan_origin_pose"] = copy.deepcopy(job.get("scan_origin_pose"))
                public["scan_fixed_anchor_control"] = copy.deepcopy(job.get("scan_fixed_anchor_control", {}))
            jobs.append(public)
        tasks = [copy.deepcopy(task) for task in self._tasks.values() if task["status"] != "hidden"]
        authority = self.execution_ledger.snapshot()
        topology = self.topology_state.snapshot(mode=self.mode, epoch=self.epoch, authority=authority,
                                                tasks=tasks, fatal_error=self.fatal_error)
        return {
            "time": round(self.time, 6), "mode": self.mode, "epoch": self.epoch,
            "robots": robots, "graph": copy.deepcopy(self.graph),
            "tasks": tasks,
            "topology_snapshot": topology,
            "authority": authority,
            "task_dependencies": self._task_dependencies(tasks),
            "active_jobs": jobs, "recent_results": copy.deepcopy(self._recent[-16:]),
            "scan_stop_holds": copy.deepcopy(getattr(self, "_scan_stop_holds", {})),
            "navigation_stop_holds": copy.deepcopy(getattr(self, "_wheel_navigation_stop_holds", {})),
            "parameters": copy.deepcopy(self.parameters),
            "observation_protocol": "shared_board_known_map_measured_isaac_pose_released_tasks",
            "execution_backend": "live_feedback",
            "support_prior": self.support_map.public_prior(),
            "fatal_error": self.fatal_error,
            "dock_alignment": copy.deepcopy(self._dock_alignment),
        }

    snapshot = observe

    @property
    def authority_generation(self):
        return self.execution_ledger.generation

    def _task_dependencies(self, tasks):
        # Only released task facts enter public snapshots. Cache the small DAG
        # projection so the 50 Hz scheduling view does not rebuild it each tick.
        fields = ("id", "status", "after", "depends_on", "requires", "verification", "release", "released_at",
                  "resource_requirements", "evidence_requirements", "required_capabilities")
        key = repr([({field: task.get(field) for field in fields},
                     self.time >= task.get("released_at", task.get("release", 0.))) for task in tasks])
        if self._task_dependency_cache is None or self._task_dependency_cache[0] != key:
            view = task_graph_snapshot(tasks, now=self.time, allow_external_dependencies=True)
            self._task_dependency_cache = (key, view)
        return copy.deepcopy(self._task_dependency_cache[1])

    @property
    def done(self) -> bool:
        return not self.fatal_error and all(task["status"] == "done" for task in self._tasks.values()) and not self.jobs

    def _reject(self, command: Any, reason: str) -> dict:
        result = {"accepted": False, "reason": reason}
        identity = {key: command[key] for key in ("command_id", "decision_id") if isinstance(command, dict) and key in command}
        result.update(identity)
        self._recent.append(self._emit("command_rejected", command=copy.deepcopy(command), **result))
        return result

    def dispatch(self, command, *, _handler=None):
        """The common public admission boundary, including derived skills.

        Hosts must call this method rather than a derived ``submit`` override.
        Base ``submit`` also delegates here for backwards compatibility.
        """
        handler = _handler or self.submit
        if self._dispatch_depth:
            return handler(command)
        if not isinstance(command, dict):
            return self._reject(command, "INVALID_COMMAND")
        try:
            self.execution_ledger.fingerprint(command)
            previous = self.execution_ledger.previous(command)
        except (ValueError, TypeError):
            return self._reject(command, "INVALID_COMMAND")
        if previous is not None:
            if previous.get("duplicate"):
                self._emit("command_duplicate", command_id=command["command_id"], result=previous)
                return previous
            return self._reject(command, previous["reason"])
        command = copy.deepcopy(command)
        command.setdefault("command_id", self.execution_ledger.next_command_id())
        generation = command.get("expected_authority_generation", self.authority_generation)
        ttl = command.get("authority_ttl_s")
        if command.get("expected_epoch", self.epoch) != self.epoch:
            result = self._reject(command, "STALE_EPOCH")
        elif isinstance(generation, bool) or not isinstance(generation, int) or generation != self.authority_generation:
            result = self._reject(command, "STALE_AUTHORITY")
        elif ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not math.isfinite(ttl) or ttl <= 0):
            result = self._reject(command, "INVALID_AUTHORITY_TTL")
        else:
            self._dispatch_depth += 1
            self._dispatch_command = command
            prior_jobs = set(self.jobs)
            try:
                result = handler(command)
            except Exception:
                # Derived skills may reserve resources before emitting their
                # start event. Admission failures must not leave a ghost grant
                # or make retrying the same command execute it a second time.
                for job_id in set(self.jobs) - prior_jobs:
                    self._finish(self.jobs[job_id], "FAILED", "COMMAND_ADMISSION_FAILED")
                self.execution_ledger.remember(command, {"accepted": False, "reason": "COMMAND_ADMISSION_FAILED",
                                                          "command_id": command["command_id"]})
                raise
            finally:
                self._dispatch_depth -= 1
                self._dispatch_command = None
        result = {**result, "command_id": command["command_id"]}
        self.execution_ledger.remember(command, result)
        return result

    def revoke_authority(self, reason="EXPLICIT_REVOCATION"):
        """Revoke task authority while preserving the transition's stabilizer."""
        protected_jobs = [job["id"] for job in self.jobs.values() if
                          self.execution_ledger.grants.get(job["id"], {}).get("kind") in ("transition", "recovery")]
        self.execution_ledger.revoke(reason, now=self.time, preserve_job=protected_jobs)
        self._emit("authority_revoked", reason=reason)

    def _capture_velocity_authority(self, commands):
        self._velocity_generation = self.authority_generation
        self._velocity_owners = {actor: self._resources.get("A" if actor == "AB" else actor)
                                 for actor in commands}
        self._velocity_scopes = {actor: self._velocity_scope(owner) for actor, owner in self._velocity_owners.items()}
        return commands

    def _velocity_scope(self, owner):
        grant = self.execution_ledger.grants.get(owner, {})
        job = self.jobs.get(owner, {})
        return grant.get("version"), job.get("phase")

    def _grant_motion_recovery(self, job):
        if job.get("skill") != "run_motion_skill" or self.fatal_error or not self._healthy(job["actor"]):
            return False
        if self.execution_ledger.grant_recovery(job, epoch=self.epoch, now=self.time):
            self._emit("recovery_authority_granted", job_id=job["id"], command_id=job.get("command_id"),
                       phase=job["phase"], deadline=job["started"]+job["timeout"])
            return True
        return False

    def guard_velocity_commands(self, commands, *, expected_generation=None):
        """Recheck cached velocity provenance immediately before policy dispatch.

        Idle station keeping is generated by the runtime. It is allowed only
        while the output's idle ownership remains current. New/expired/revoked
        jobs cannot inherit cached commands from an earlier owner.
        """
        generation = self._velocity_generation if expected_generation is None else expected_generation
        result = {}
        for actor, velocity in commands.items():
            owner = self._resources.get("A" if actor == "AB" else actor)
            valid = (not self.fatal_error and not self._pending_transition and generation == self.authority_generation
                     and self._velocity_generation == generation
                     and actor in self._velocity_owners and self._velocity_owners[actor] == owner
                     and self._velocity_scopes.get(actor) == self._velocity_scope(owner)
                     and self.robots.get(actor, {}).get("active"))
            if owner is not None:
                valid = valid and (self.execution_ledger.reason(owner, epoch=self.epoch, now=self.time,
                                                               phase=self.jobs.get(owner, {}).get("phase")) is None
                                   or self._dock_posture_cleanup_authorized(self.jobs.get(owner, {})))
            result[actor] = list(velocity) if valid else [0.0, 0.0, 0.0]
        return result

    def _healthy(self, actor: str) -> bool:
        state = self._measured.get(actor)
        if state is None:
            return False
        if self.support_map.surfaces and "z" not in state:
            return False
        pose = state.get("pose", [])
        if len(pose) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in pose):
            return False
        for key in ("z", "speed", "yaw_rate"):
            value = state.get(key, .5 if key == "z" else 0.0)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                return False
        for key in ("roll", "pitch"):
            value = state.get(key, 0.0)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                return False
        quaternion = state.get("quaternion_wxyz")
        if quaternion is not None and (not isinstance(quaternion, (list, tuple)) or len(quaternion) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in quaternion)
                or sum(v * v for v in quaternion) < 1e-20):
            return False
        upright = state.get("upright", True)
        if isinstance(upright, bool):
            upright = 1.0 if upright else 0.0
        if not isinstance(upright, (int, float)) or not math.isfinite(upright):
            return False
        clearance = state.get("z", .5) - self.support_map.height_at(pose)
        return clearance >= self.parameters["minimum_height"] and upright >= self.parameters["minimum_upright"]

    def _at(self, actor: str, pose: list[float], *, dock: bool = False, stationary: bool = True) -> bool:
        if not self._healthy(actor):
            return False
        state = self._measured[actor]
        # XY/yaw poses remain backward-compatible. Their support height is
        # unambiguous in the explicitly non-overlapping support map; graph
        # nodes and bay poses were checked against this same prior at setup.
        if self.support_map.surfaces:
            target_height = self.support_map.height_at(pose)
            measured_height = self.support_map.height_at(state["pose"])
            clearance = state["z"] - target_height
            if (abs(target_height - measured_height) > 1e-6
                    or not self.parameters["minimum_height"] <= clearance <= self.parameters["maximum_arrival_clearance"]):
                return False
        tolerance = self.parameters["dock_position_tolerance" if dock else "position_tolerance"]
        return (math.dist(state["pose"][:2], pose[:2]) <= tolerance
                and abs(_wrap(state["pose"][2] - pose[2])) <= self.parameters["yaw_tolerance"]
                and (not stationary or (abs(state.get("speed", 0.0)) <= self.parameters["settle_speed"]
                     and abs(state.get("yaw_rate", 0.0)) <= self.parameters["settle_yaw_rate"])))

    def _navigation_destination_conflict(self, actor: str, target: str) -> str | None:
        """Reserve physical goal space and a shared stair approach, not labels.

        The declared support map distinguishes the ground and upper platform.
        Nearby riser heights still share a vertical reservation band; this is
        not support for stacked floors, which the support schema rejects.
        """
        goal = self.pose_for(target, actor)
        support_z = self.support_map.height_at(goal)
        clearance = self.parameters["minimum_separation"] + .1

        def same_height(pose):
            return abs(self.support_map.height_at(pose) - support_z) < self.parameters["maximum_arrival_clearance"]

        package = getattr(self, "_motion_skill_package", None)
        rows = package.list_skills() if package is not None else []
        entrances = {}
        for row in rows:
            if row.get("enabled") and row.get("skill") == "ascend_stairs":
                entrances.setdefault(row["start_node"], set()).add(row.get("fixture_resource") or row["id"])
        own_fixtures = entrances.get(target, set())
        for other, robot in self.robots.items():
            if other == actor or not robot["active"]:
                continue
            if (same_height(robot["pose"])
                    and math.dist(robot["pose"][:2], goal[:2]) < clearance):
                return "DESTINATION_OCCUPIED"
            for job in self.jobs.values():
                if job["actor"] != other:
                    continue
                if job["skill"] == "navigate":
                    other_target = job["command"]["target"]
                    other_goal = self.pose_for(other_target, other)
                    if (same_height(other_goal)
                            and (math.dist(goal[:2], other_goal[:2]) < clearance
                                 or own_fixtures.intersection(entrances.get(other_target, set())))):
                        return "DESTINATION_RESERVED"
                elif job["skill"] == "run_motion_skill":
                    segment = job.get("segment", {})
                    other_goal = segment.get("geometry", {}).get("end_pose")
                    if other_goal is not None and same_height(other_goal) and math.dist(goal[:2], other_goal[:2]) < clearance:
                        return "DESTINATION_RESERVED"
                    if own_fixtures and (segment.get("fixture_resource") or segment.get("id")) in own_fixtures:
                        return "DESTINATION_RESERVED"
        return None

    def submit(self, command: dict) -> dict:
        return self.dispatch(command, _handler=self._submit_skill)

    def _submit_skill(self, command: dict) -> dict:
        if not isinstance(command, dict):
            return self._reject(command, "INVALID_COMMAND")
        if command.get("expected_epoch", self.epoch) != self.epoch:
            return self._reject(command, "STALE_EPOCH")
        skill, actor = command.get("skill"), command.get("actor")
        if skill == "wait":
            return {"accepted": True, "reason": "WAIT"}
        if skill == "cancel":
            job = self.jobs.get(command.get("job_id")) if isinstance(command.get("job_id"), str) else None
            if job is None:
                return self._reject(command, "UNKNOWN_JOB")
            if self._pending_transition:
                return self._reject(command, "TRANSITION_CONFIRMATION_PENDING")
            self._finish(job, "CANCELLED", "CANCELLED")
            return {"accepted": True, "reason": "CANCELLED", "job_id": job["id"]}
        if skill not in ("navigate", "inspect", "dock", "split"):
            return self._reject(command, "UNKNOWN_SKILL")
        if self.fatal_error:
            return self._reject(command, "EPISODE_ABORTED_UNSAFE_STATE")
        if self._pending_transition:
            return self._reject(command, "TRANSITION_CONFIRMATION_PENDING")
        timeout = command.get("timeout")
        if timeout is None:
            timeout = self.parameters["skill_timeout"]
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            return self._reject(command, "INVALID_TIMEOUT")
        extra: dict[str, Any] = {}
        if skill == "dock":
            if actor != "team" or self.mode != "SPLIT":
                return self._reject(command, "DOCK_REQUIRES_SPLIT_TEAM")
            resources, measured_actors = ["A", "B"], ["A", "B"]
            if not all(self._healthy(half) for half in measured_actors):
                return self._reject(command, "ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE")
            node = self.robots["A"]["node"]
            if (self.robots["B"]["node"] != node or not self.graph["nodes"][node].get("dock")
                    or any(half in self._occupied_edges for half in ("A", "B"))):
                return self._reject(command, "RENDEZVOUS_REQUIRED")
            # Require measured presence in the same docking region. The skill
            # itself then performs the final position/yaw approach to the ports.
            center = self.graph["nodes"][node]["xy"]
            for half in ("A", "B"):
                radius = max(math.dist(self.pose_for(node, half, purpose)[:2], center) for purpose in ("bay", "dock", "split")) + .35
                if math.dist(self.robots[half]["pose"][:2], center) > radius:
                    return self._reject(command, "RENDEZVOUS_REQUIRED")
            center_pose = self.pose_for(node, "AB")
            offset = .5 * (self.docking_geometry.contact_root_distance + self.parameters["dock_surface_gap_target"])
            yaw = center_pose[2]
            anchor = [center_pose[0] + offset * math.cos(yaw),
                      center_pose[1] + offset * math.sin(yaw), yaw]
            # Legacy dock_poses describe coarse station locations; they are not
            # evidence of latch contact. A first parks near the geometry-derived
            # anchor, then B approaches A's measured interface.
            extra.update(node=node, phase="staging_anchor", duration=self.parameters["dock_duration"],
                         anchor=anchor, rear_hold=list(self._measured["B"]["pose"]),
                         anchor_settled=0.0, anchor_ready=False,
                         rear_stage="translate", rear_settled=0.0, rear_ready=False,
                         vertical_recoveries=0, vertical_stall_elapsed=0.0,
                         vertical_recovery_active=False,
                         drive_bias={"A": 0.0, "B": 0.0}, previous_drive_commands={},
                         docking_integral={"A": [0.0, 0.0], "B": [0.0, 0.0]})
            if self._close_pair_hold:
                extra.update(anchor=list(self._measured["A"]["pose"]), anchor_ready=True,
                             rear_ready=bool(self._dock_alignment and self._dock_alignment["geometry_ready"]))
        elif skill == "split":
            if actor != "AB" or self.mode != "COMBINED":
                return self._reject(command, "SPLIT_REQUIRES_AB")
            resources, measured_actors = ["A", "B"], ["AB"]
            node = self.robots["AB"]["node"]
            if not self.graph["nodes"][node].get("split"):
                return self._reject(command, "SPLIT_CLEARANCE_REQUIRED")
            if not self._at("AB", self.pose_for(node, "AB")):
                return self._reject(command, "NOT_SETTLED_AT_SPLIT_STATION")
            extra.update(node=node, phase="unlocking", duration=self.parameters["split_duration"],
                         separation_started=False, drive_bias={"A": 0.0, "B": 0.0}, previous_drive_commands={},
                         docking_integral={"A": [0.0, 0.0], "B": [0.0, 0.0]})
        else:
            legal = ("A", "B") if self.mode == "SPLIT" else ("AB",) if self.mode == "COMBINED" else ()
            if actor not in legal:
                return self._reject(command, "INACTIVE_ACTOR")
            resources, measured_actors = (["A", "B"] if actor == "AB" else [actor]), [actor]
        if any(resource in self._resources for resource in resources):
            return self._reject(command, "RESOURCE_BUSY")
        if not all(self._healthy(a) for a in measured_actors):
            return self._reject(command, "ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE")
        if skill == "navigate":
            target = command.get("target")
            if not isinstance(target, str) or target not in self.graph["nodes"]:
                return self._reject(command, "UNKNOWN_TARGET")
            path, length = route(self.graph, self.robots[actor]["node"], target, self.mode)
            if not path:
                return self._reject(command, "NO_FEASIBLE_ROUTE")
            conflict = self._navigation_destination_conflict(actor, target)
            if conflict:
                return self._reject(command, conflict)
            extra.update(path=path, length=length, index=1 if len(path) > 1 else 0,
                         phase="navigating", waiting=False)
            if actor in self._occupied_edges:
                extra.update(recovery=copy.deepcopy(self._occupied_edges[actor]), phase="recovering_corridor")
        elif skill == "inspect":
            task_id = command.get("task_id")
            task = self._tasks.get(task_id) if isinstance(task_id, str) else None
            if task is None or task["status"] == "hidden":
                return self._reject(command, "UNKNOWN_TASK")
            if task["status"] != "pending":
                return self._reject(command, "TASK_UNAVAILABLE")
            readiness = task_readiness(self._tasks, task_id, now=self.time)
            if not readiness["ready"]:
                return self._reject(command, readiness["reason"])
            if task["node"] != self.robots[actor]["node"] or not self._at(actor, self.pose_for(task["node"], actor)):
                return self._reject(command, "NOT_AT_TASK")
            if task["requires"] not in ("ANY", self.mode):
                return self._reject(command, "TASK_CAPABILITY_MISMATCH")
            extra.update(duration=task["duration"], node=task["node"], phase="inspecting")
        self._counter += 1
        job_id = f"job_{self._counter:04d}"
        job = {"id": job_id, "skill": skill, "actor": actor, "command": copy.deepcopy(command),
               "resources": resources, "started": self.time, "timeout": timeout, "elapsed": 0.0,
               "settled": 0.0, "progress": 0.0, **extra}
        self.jobs[job_id] = job
        for resource in resources:
            self._resources[resource] = job_id
        if skill == "dock":
            self.mode = "DOCKING"
        elif skill == "split":
            self.mode = "SPLITTING"
        elif skill == "inspect":
            self._tasks[command["task_id"]]["status"] = "active"
        self._emit("skill_started", job_id=job_id, skill=skill, actor=actor, command=copy.deepcopy(command))
        return {"accepted": True, "reason": "STARTED", "job_id": job_id}

    def _inspection_can_complete(self, job):
        # The base runtime implements arrival/stationary inspection only.
        # A declared evidence contract must never silently degrade to that.
        return not self._tasks[job["command"]["task_id"]].get("verification")

    def _dock_trim_nonzero(self) -> bool:
        state = self._measured.get("B", {}).get("docking_posture", {})
        value = state.get("calf_offset_rad", 0.)
        if self.parameters["dock_posture_mode"] != "disabled" and (
                state.get("zero") is not True or not isinstance(value, (int, float)) or not math.isfinite(value)):
            return True  # Unknown is never evidence that a physical residual was released.
        return isinstance(value, (int, float)) and math.isfinite(value) and abs(value) > 1e-9

    def _dock_posture_cleanup_authorized(self, job: dict) -> bool:
        """A local, finite withdrawal/zeroing scope, never a new mission grant."""
        grant = self.execution_ledger.grants.get(job.get("id"), {})
        return bool(job.get("posture_cleanup") and job.get("phase") == "rollback_withdrawal"
                    and job.get("skill") == "dock" and not self.fatal_error
                    and not self._pending_transition
                    and self.time-job.get("rollback_started", -math.inf) <= 15.
                    and job.get("posture_cleanup_epoch") == self.epoch
                    and job.get("posture_cleanup_generation") == self.authority_generation
                    and grant.get("status") == "active"
                    and grant.get("epoch") == self.epoch
                    and grant.get("generation") == self.authority_generation
                    and all(self._resources.get(a) == job["id"] and self._healthy(a) for a in ("A", "B")))

    def docking_posture_context(self) -> dict:
        """Measured, fail-closed authorization for the experimental leg target.

        This supplies no pose, joint or collision writes. The backend separately
        caps context age against its physical clock and verifies flat B policy.
        """
        p, states = self.parameters, self._measured
        job = next((j for j in self.jobs.values() if j["skill"] == "dock"), None)
        context = {"authorized": False, "calibration_eligible": False, "release": False,
                   "rejection_reasons": [], "phase": job.get("phase") if job else None}
        reasons = context["rejection_reasons"]
        if not job:
            reasons.append("NO_DOCK_JOB")
            return context
        context.update(job_id=job["id"], epoch=self.epoch, authority_generation=self.authority_generation)
        authority = self.execution_ledger.reason(job["id"], epoch=self.epoch, now=self.time,
                                                 phase=job.get("phase"))
        context["authorized"] = bool(self.mode == "DOCKING" and not self.fatal_error
            and not self._pending_transition and (authority is None or self._dock_posture_cleanup_authorized(job))
            and all(self._resources.get(a) == job["id"] and self._healthy(a) for a in ("A", "B")))
        if not context["authorized"]: reasons.append("DOCK_AUTHORITY_MISSING")
        if p["dock_posture_mode"] == "disabled": reasons.append("DISABLED")
        alignment = self._dock_alignment
        if not alignment:
            reasons.append("MEASURED_ALIGNMENT_MISSING")
            return context
        context["vertical_error"] = alignment["vertical_error"]
        no_contact = all(states.get(a, {}).get("cross_half_contact_active") is False
                         and states[a].get("split_collision_filter_active") is False
                         and "interface_filter_phase" in states[a]
                         and states[a]["interface_filter_phase"] is None for a in ("A", "B"))
        if not no_contact: reasons.append("CONTACT_OR_FILTER_NOT_EXPLICITLY_CLEAR")
        stationary = (alignment["max_speed"] <= min(.015, p["dock_settle_speed"])
                      and alignment["relative_speed"] <= min(.02, p["dock_relative_speed"])
                      and alignment["max_yaw_rate"] <= min(.03, p["dock_settle_yaw_rate"]))
        if not stationary: reasons.append("NOT_STATIONARY")
        if states.get("B", {}).get("policy_profile") != "flat": reasons.append("B_POLICY_NOT_FLAT")
        aligned = (abs(alignment["yaw_error"]) <= min(.025, p["dock_yaw_tolerance"]*.5)
                   and abs(alignment["lateral_error"]) <= min(.012, p["dock_lateral_tolerance"])
                   and max(abs(alignment["roll_error"]), abs(alignment["pitch_error"])) <= min(.08, p["dock_tilt_tolerance"])
                   and all(max(abs(states[a].get("roll", math.inf)), abs(states[a].get("pitch", math.inf)))
                           <= .08 for a in ("A", "B")))
        if not aligned: reasons.append("POSTURE_OR_AXIS_NOT_ALIGNED")
        if abs(self.support_map.height_at(states["A"]["pose"])-self.support_map.height_at(states["B"]["pose"])) > .005:
            reasons.append("DOCK_SUPPORT_LEVELS_DIFFER")
        # Release only after the existing native withdrawal has physically
        # cleared the pair. Safety conditions still apply while ramping zero.
        safe_release = (job.get("phase") == "rollback_withdrawal"
                        and alignment["root_distance"] >= p["minimum_separation"]+.05)
        context["release"] = bool(context["authorized"] and safe_release and not reasons)
        preinsert = (job.get("phase") == "aligning_before_insertion" and job.get("preinsertion_active") is True
                     and job.get("anchor_ready") and job.get("rear_ready") and not job.get("rollback_failure"))
        if safe_release:
            return context
        if not preinsert: reasons.append("NOT_OWNED_PREINSERT_PHASE")
        if alignment["collision_clearance"] < .02: reasons.append("COARSE_CONTACT_CLEARANCE_TOO_SMALL")
        context["calibration_eligible"] = bool(context["authorized"] and preinsert and not reasons)
        return context

    def _finish(self, job: dict, status: str, reason: str) -> None:
        if (job["skill"] == "dock" and status != "SUCCEEDED" and self._dock_trim_nonzero()
                and not self.fatal_error and all(self._healthy(a) for a in ("A", "B"))):
            # Cancellation/timeout may stop closing, but cannot strand a leg
            # residual or release resources before safe physical zeroing.
            grant = self.execution_ledger.grants.get(job["id"], {})
            if (grant.get("status") != "active" or grant.get("epoch") != self.epoch
                    or grant.get("generation") != self.authority_generation):
                # Revocation is never turned into a new posture grant. Keep the
                # physical residual held, stop, and expose an incomplete cleanup.
                self.fatal_error = "DOCK_POSTURE_RELEASE_UNAUTHORIZED"
            else:
                if not job.get("rollback_failure"):
                    self._start_dock_rollback(job, reason)
                job.setdefault("posture_terminal_status", status)
                job.setdefault("posture_terminal_reason", reason)
                job.update(posture_cleanup=True, posture_cleanup_epoch=self.epoch,
                           posture_cleanup_generation=self.authority_generation)
                return
        if status == "SUCCEEDED" and job["skill"] == "inspect" and not self._inspection_can_complete(job):
            status, reason = "FAILED", "UNSUPPORTED_OR_UNVERIFIED_TASK_CONTRACT"
        if job["skill"] == "navigate":
            actor = job["actor"]
            occupancy = self._occupied_edges.get(actor)
            if occupancy and (status == "SUCCEEDED" or self._at(actor, self.pose_for(occupancy["origin"], actor), stationary=False)):
                self._occupied_edges.pop(actor, None)
        if job["skill"] == "dock" and status != "SUCCEEDED":
            if (self._dock_alignment and self._dock_alignment["root_distance"] < self.parameters["minimum_separation"]
                    and self._dock_alignment["surface_gap"] >= -self.parameters["dock_surface_penetration_tolerance"]):
                # Timeout/cancel at a close but aligned interface leaves a
                # stationary pair that can safely retry or withdraw. It does
                # not grant ordinary independent navigation a global exemption.
                self._close_pair_hold = True
            self.mode = "SPLIT"
        elif job["skill"] == "split":
            if job.get("separation_started"):
                # Physical activation cannot be undone by merely changing a
                # logical mode. An interrupted close pair aborts in place.
                self.mode = "SPLIT"
                if status != "SUCCEEDED":
                    self.fatal_error = self.fatal_error or "SPLIT_SEPARATION_INTERRUPTED"
            elif status != "SUCCEEDED":
                self.mode = "COMBINED"
        elif job["skill"] == "inspect":
            task = self._tasks[job["command"]["task_id"]]
            task["status"] = "done" if status == "SUCCEEDED" else "pending"
            if status == "SUCCEEDED":
                task.update(completed_at=round(self.time, 6), completed_by=job["actor"])
        actors = ["A", "B"] if job["actor"] == "team" or job.get("separation_started") else [job["actor"]]
        for actor in actors:
            if self.robots[actor]["active"] and self._healthy(actor):
                if status == "SUCCEEDED" and job["skill"] in ("navigate", "inspect"):
                    target = job["command"]["target"] if job["skill"] == "navigate" else job["node"]
                    self._hold_targets[actor] = self.pose_for(target, actor)
                elif status != "SUCCEEDED":
                    # A cancelled or failed navigation stops where feedback says
                    # it is; station keeping must not return to a stale node.
                    self._hold_targets[actor] = list(self._measured[actor]["pose"])
        if job["skill"] in ("dock", "split"):
            self.topology_state.finish(status, self.time, physical_uncertain=bool(self._pending_transition))
            self.execution_ledger.revoke("RECONFIGURATION_FINISHED", now=self.time)
        completion = {"status": status, "reason": reason, "job_id": job["id"],
                      "command_id": job.get("command_id"), "transaction_id": job.get("transaction_id"),
                      "time": self.time}
        self.execution_ledger.finish(job["id"], completion)
        self._corridors = {edge: owner for edge, owner in self._corridors.items() if owner != job["id"]}
        self.jobs.pop(job["id"], None)
        diagnostic = {}
        if job["skill"] == "dock":
            diagnostic = {"diagnostic": copy.deepcopy(job.get("rollback_diagnostic",
                                          (self._dock_alignment or {}).get("diagnostic", {}))),
                          "recovery_attempts": job.get("vertical_recoveries", 0),
                          "terminal_bias_recovery_attempts": job.get("terminal_bias_recoveries", 0),
                          "preinsertion_bias_settle": copy.deepcopy(job.get("preinsertion_bias_settle", {}))}
        self._recent.append(self._emit("skill_result", job_id=job["id"], command_id=job.get("command_id"),
                                      decision_id=job["command"].get("decision_id"),
                                      transaction_id=job.get("transaction_id"), skill=job["skill"], actor=job["actor"],
                                      status=status, reason=reason, duration=round(self.time - job["started"], 6),
                                      epoch=self.epoch, **diagnostic))
        self._remember_scan_stop_hold(job)
        self._remember_wheel_navigation_stop(job)
        self._remember_ab_stationary_stop(job)

    def _stationary_skill_guard(self, job, target):
        """Optional stricter observed turn/inspection guard; base is unchanged."""
        return None

    def _station_velocity(self, actor: str, target: list[float], limit: float = .22) -> list[float]:
        """Body-frame position hold, including observed world-velocity damping.

        Arrival tolerances are deliberately separate from controller deadbands.
        A locomotion policy's zero command can have residual drift, so reaching
        a goal never disables feedback. This method never changes robot poses.
        """
        measured = self._measured[actor]
        x, y, yaw = measured["pose"]
        dx, dy = target[0] - x, target[1] - y
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        velocity = measured.get("linear_velocity", [0.0, 0.0, 0.0])
        if (not isinstance(velocity, (list, tuple)) or len(velocity) < 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in velocity[:2])):
            velocity = [0.0, 0.0, 0.0]
        vx, vy = c * velocity[0] + s * velocity[1], -s * velocity[0] + c * velocity[1]
        gain, damping = self.parameters["station_keep_gain"], self.parameters["station_keep_damping"]
        if math.hypot(dx, dy) < self.parameters["position_control_deadband"]:
            bx = by = 0.0
        yaw_error = _wrap(target[2] - yaw)
        if abs(yaw_error) < self.parameters["yaw_control_deadband"]:
            yaw_error = 0.0
        return [_clip(gain * bx - damping * vx, limit),
                _clip(gain * by - damping * vy, .12),
                _clip(1.2 * yaw_error - .25 * measured.get("yaw_rate", 0.0), .45)]

    def _ordinary_wheel_navigation(self, job: dict) -> bool:
        return (self.mode == "SPLIT" and job.get("actor") in ("A", "B")
                and job.get("skill") == "navigate" and "goal_xy" in job
                and not job.get("clearance_recovery") and not job.get("scan_staging"))

    def _ab_stationary_velocity(self, job: dict, dt: float) -> list[float]:
        """AB scan/idle hold under the existing owner and fixed observed site.

        Only bounded world-velocity neutral state spans scans at the same site;
        neither a finished scan's yaw target nor its execution grant transfers.
        """
        active_scan = job.get("skill") == "observe" and job.get("exploration_scan") is True
        idle = job.get("scan_idle_stop") is True and job.get("authority") == "existing_idle_station_keep_only"
        authorized = ((idle and job.get("epoch") == self.epoch
            and job.get("generation") == self.authority_generation
            and not any(actor in self._resources for actor in ("A", "B")))
            or (active_scan and self.jobs.get(job.get("id")) is job
            and all(self._resources.get(actor) == job.get("id") for actor in ("A", "B"))
            and self.execution_ledger.reason(job["id"], epoch=self.epoch, now=self.time,
                                             phase=job.get("phase")) is None))
        if (job.get("actor") != "AB" or self.mode != "COMBINED" or not authorized
                or self.fatal_error or self._pending_transition or not self._healthy("AB")
                or not self.robots.get("AB", {}).get("active") or not hasattr(self, "shared_map")):
            job["scan_fixed_anchor_control"] = {"velocity_feedback_valid": False,
                "reason": "AB_STATIONARY_HOLD_SCOPE_OR_AUTHORITY_INVALID", "command": [0., 0., 0.],
                "time": self.time, "failure_reason": "AB_STATIONARY_HOLD_SCOPE_OR_AUTHORITY_INVALID"}
            return [0., 0., 0.]
        measured = self._measured["AB"]
        origin, target = job.get("scan_origin_pose"), job.get("stationary_pose")
        # Keep exactly the existing fixed-site/new-support/40mm guard for idle
        # too. Failure permits actual velocity braking only, not a return move.
        from .observed_motion_guards import scan_assessment
        self.shared_map.states = copy.deepcopy(self._measured)
        safety = scan_assessment(self.shared_map, "AB", measured, self.time, origin_pose=origin)
        control = ab_stationary_control(pose=measured.get("pose"),
            linear_velocity=measured.get("linear_velocity"), yaw_rate=measured.get("yaw_rate"),
            origin_pose=origin, target_yaw=target[2] if isinstance(target, (list, tuple)) and len(target) == 3 else None,
            dt=dt, now=self.time, epoch=self.epoch, generation=self.authority_generation,
            support_clear=safety["status"] == "clear",
            previous=getattr(self, "_ab_stationary_site_control", None))
        control.update(activity="observe_scan" if active_scan else "scan_idle_stop",
            owner_scope=[job.get("id"), "AB", self.epoch, self.authority_generation],
            execution_authorized=True, scan_site_assessment=safety)
        if not control["valid"]:
            control["failure_reason"] = control["reason"]
        self._ab_stationary_site_control = copy.deepcopy(control) if control["valid"] else {}
        job["scan_fixed_anchor_control"] = control
        return control["command"]

    def _remember_ab_stationary_stop(self, job: dict) -> None:
        """End AB yaw pursuit; preserve only a still-current site neutral for idle."""
        scan = job.get("skill") == "observe" and job.get("exploration_scan") is True
        navigation = job.get("skill") == "navigate"
        if job.get("actor") != "AB" or not (scan or navigation):
            return
        if navigation:
            # A navigation stop is a new actual site, never the old scan anchor.
            self._ab_stationary_site_control = {}
            getattr(self, "_scan_stop_holds", {}).pop("AB", None)
        if (self.mode != "COMBINED" or self.fatal_error or self._pending_transition
                or not self._healthy("AB") or not self.robots["AB"]["active"]):
            return
        pose = list(self._measured["AB"]["pose"])
        origin = list(job["scan_origin_pose"]) if scan else list(pose)
        stop = {"id": "AB_stop:"+job["id"], "actor": "AB", "scan_idle_stop": True,
            "scan_origin_pose": origin, "stationary_pose": [*origin[:2], pose[2]],
            "epoch": self.epoch, "generation": self.authority_generation,
            "source_scan_job" if scan else "source_navigation_job": job["id"],
            "source_kind": "observe_scan" if scan else "actual_navigation_stop",
            "authority": "existing_idle_station_keep_only"}
        if not hasattr(self, "_scan_stop_holds"):
            self._scan_stop_holds = {}
        self._scan_stop_holds["AB"] = stop

    def _prime_wheel_navigation_neutral(self, job: dict) -> None:
        """Carry a recent measured stop's scalar neutral, never its target/grant."""
        if not self._ordinary_wheel_navigation(job) or "navigation_neutral" in job:
            return
        actor = job["actor"]
        for stop, field in ((getattr(self, "_wheel_navigation_stop_holds", {}).get(actor), "navigation_hold_control"),
                            (getattr(self, "_scan_stop_holds", {}).get(actor), "scan_fixed_anchor_control")):
            if not stop or stop.get("epoch") != self.epoch or stop.get("generation") != self.authority_generation:
                continue
            control = stop.get(field, {})
            value, when = control.get("forward_bias_correction_mps"), control.get("time")
            if (control.get("velocity_feedback_valid") is True
                    and isinstance(when, (int, float)) and not isinstance(when, bool)
                    and math.isfinite(when) and 0 <= self.time-when <= .1
                    and isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and abs(value) <= .12):
                job["navigation_neutral"] = {"value_mps": value, "epoch": self.epoch,
                    "generation": self.authority_generation, "time": when,
                    "source": stop["id"], "source_kind": "recent_measured_stop_scalar_only"}
                return

    def _wheel_navigation_hold_velocity(self, job: dict, target: list[float], dt: float,
                                        *, activity: str) -> list[float]:
        """A/B navigation turn/ended-job stop with measured forward PI.

        The projections below use the original observed navigation checks.
        They are short-horizon tuning, not a certified physical stopping tube.
        An unsafe projection cancels target motion but retains measured braking:
        an actuator's learned neutral command is not an actual velocity.
        """
        actor = job.get("actor")
        previous = job.get("navigation_hold_control", {})
        scope = [job.get("id"), actor, self.epoch, self.authority_generation]
        if previous.get("scope") != scope:
            previous = {}
        control = {"source": "ordinary_wheel_navigation_measured_forward_PI_no_strafe",
                   "scope": scope, "time": self.time, "activity": activity,
                   "velocity_feedback_valid": False, "forward_bias_correction_mps": 0.,
                   "command": [0., 0., 0.]}
        job["navigation_hold_control"] = control

        def number(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        def vector(value):
            return isinstance(value, (list, tuple)) and len(value) == 3 and all(number(x) for x in value)

        idle = job.get("navigation_idle_stop") is True
        authorized = (idle and job.get("authority") == "existing_idle_station_keep_only"
            and job.get("epoch") == self.epoch and job.get("generation") == self.authority_generation
            and actor not in self._resources) or (self._ordinary_wheel_navigation(job)
            and self.jobs.get(job.get("id")) is job and self._resources.get(actor) == job.get("id")
            and self.execution_ledger.reason(job["id"], epoch=self.epoch, now=self.time,
                                             phase=job.get("phase")) is None)
        if (actor not in ("A", "B") or self.mode != "SPLIT" or not authorized or self.fatal_error
                or self._pending_transition or not hasattr(self, "shared_map")
                or not number(dt) or dt < 0 or not vector(target)):
            control["reason"] = "NAVIGATION_HOLD_SCOPE_OR_REFERENCE_INVALID"
            return control["command"]
        measured = self._measured.get(actor, {})
        pose, velocity = measured.get("pose"), measured.get("linear_velocity")
        if not vector(pose) or not number(measured.get("yaw_rate")):
            control["reason"] = "NAVIGATION_HOLD_REQUIRES_FINITE_ACTUAL_FEEDBACK"
            return control["command"]
        control.update(measured_pose=list(pose), target_pose=list(target), anchor_pose=list(target))
        if "linear_velocity" in measured:
            if not vector(velocity):
                control["reason"] = "NAVIGATION_HOLD_PROVIDED_VELOCITY_INVALID"
                return control["command"]
            source = "actual_measured_root_link_linear_velocity"
        else:
            last, when = previous.get("measured_pose"), previous.get("time")
            elapsed = self.time-when if number(when) else 0.
            if not vector(last) or not 0 < elapsed <= max(.1, 3*dt):
                control["reason"] = "NAVIGATION_HOLD_REQUIRES_SECOND_ACTUAL_POSE_FOR_VELOCITY"
                return control["command"]
            velocity = [(pose[i]-last[i])/elapsed for i in (0, 1)]+[0.]
            source = "finite_difference_of_actual_measured_xy_legacy_only"
        c, s = math.cos(pose[2]), math.sin(pose[2])
        error = [target[i]-pose[i] for i in (0, 1)]
        distance = math.hypot(*error)
        forward_error, forward_velocity = c*error[0]+s*error[1], c*velocity[0]+s*velocity[1]
        reference = _clip(1.5*forward_error, .04)
        self.shared_map.states = copy.deepcopy(self._measured)
        horizon = .20
        actual_end = [pose[i]+horizon*velocity[i] for i in (0, 1)]
        reference_end = [pose[i]+horizon*reference*(c, s)[i] for i in (0, 1)]
        actual_check = self.shared_map.navigation_check(actor, pose[:2], actual_end,
                                                        now=self.time, require_fresh=True)
        reference_check = self.shared_map.navigation_check(actor, pose[:2], reference_end,
                                                           now=self.time, require_fresh=True)
        braking_only = actual_check["status"] != "clear" or reference_check["status"] != "clear"
        if braking_only:
            reference = 0.
        neutral = job.get("navigation_neutral", {})
        seed = (neutral.get("value_mps", 0.) if neutral.get("epoch") == self.epoch
                and neutral.get("generation") == self.authority_generation else 0.)
        correction = previous.get("forward_bias_correction_mps", seed)
        correction = _clip(correction, .12) if number(correction) else 0.
        velocity_error = reference-forward_velocity
        integration_dt = 0. if previous.get("time") == self.time else dt
        proposed = _clip(correction+3.*integration_dt*velocity_error, .12)
        unbounded = reference+.65*velocity_error+proposed
        if abs(unbounded) > .16 and unbounded*velocity_error > 0:
            proposed = correction
        forward = _clip(reference+.65*velocity_error+proposed, .16)
        radial = -sum(error[i]*velocity[i] for i in (0, 1))/distance if distance > 1e-9 else 0.
        predicted_drift = distance+.15*max(0., radial)
        yaw_scale = max(0., min(1., (.03-predicted_drift)/.02)) if activity == "navigation_turn" else 1.
        yaw_error = _wrap(target[2]-pose[2])
        if abs(yaw_error) < self.parameters["yaw_control_deadband"]:
            yaw_error = 0.
        yaw = _clip((0. if braking_only else yaw_scale*1.5*yaw_error)-.50*measured["yaw_rate"], .50)
        turn_feedback = None
        if activity in ("navigation_turn", "navigation_final") and self._ordinary_wheel_navigation(job):
            # A wheel-half cannot directly remove a lateral anchor error.
            # Multiplying yaw by that error stalls the very rotation needed
            # to make it controllable. Brake on actual motion first, then
            # turn under the unchanged observed projection checks.
            final_hold = activity == "navigation_final"
            turn_state_key = "navigation_final_heading_control" if final_hold else "navigation_turn_control"
            turn_feedback = ordinary_turn_yaw_control(actor=actor, pose=pose,
                linear_velocity=velocity, yaw_rate=measured["yaw_rate"],
                target_yaw=target[2], anchor_pose=target if final_hold else job.get("navigation_turn_anchor", target),
                dt=dt, now=self.time, job_id=job["id"], epoch=self.epoch,
                generation=self.authority_generation, segment_index=job.get("index", 0),
                geometry_clear=not braking_only, previous=job.get(turn_state_key),
                continuous_heading_hold=final_hold)
            job[turn_state_key] = turn_feedback
            yaw = turn_feedback["command_yaw"]
        control.update(velocity_feedback_valid=True, velocity_source=source,
            reason="MEASURED_BRAKING_ONLY_OBSERVED_PROJECTION_BLOCKED" if braking_only else "BOUNDED_NAVIGATION_FORWARD_HOLD",
            measured_forward_velocity_mps=forward_velocity, measured_world_velocity_mps=list(velocity),
            forward_error_m=forward_error, measured_drift_m=distance,
            reference_forward_velocity_mps=reference, forward_bias_correction_mps=proposed,
            correction_limit_mps=.12, forward_command_limit_mps=.16,
            actual_velocity_projection_endpoint=actual_end, reference_projection_endpoint=reference_end,
            actual_velocity_projection_check=actual_check, reference_projection_check=reference_check,
            projection_tuning_horizon_s=horizon, projection_is_stopping_certificate=False,
            braking_only=braking_only, yaw_scale=0. if braking_only else yaw_scale,
            predicted_drift_for_yaw_tuning_m=predicted_drift, command=[forward, 0., yaw])
        if turn_feedback is not None:
            control["legacy_anchor_drift_yaw_scale_diagnostic_only"] = yaw_scale
            control["yaw_scale"] = turn_feedback.get("yaw_authority", 0.)
            control["turn_yaw_control"] = copy.deepcopy(turn_feedback)
        # This bounded scalar is a drive neutral estimate, not a saved target,
        # physical velocity measurement or authority to continue an ended job.
        job["navigation_neutral"] = {"value_mps": proposed, "epoch": self.epoch,
            "generation": self.authority_generation, "time": self.time,
            "source": job["id"], "source_kind": "measured_navigation_forward_velocity_PI"}
        return control["command"]

    def _remember_wheel_navigation_stop(self, job: dict) -> None:
        """New idle authority stops at actual finish pose, never an old goal."""
        actor = job.get("actor")
        if (not self._ordinary_wheel_navigation(job) or self.fatal_error or self._pending_transition
                or not self._healthy(actor)):
            return
        pose = list(self._measured[actor]["pose"])
        stop = {"id": "navigation_stop:"+job["id"], "actor": actor, "navigation_idle_stop": True,
            "stationary_pose": pose, "epoch": self.epoch, "generation": self.authority_generation,
            "source_navigation_job": job["id"], "authority": "existing_idle_station_keep_only"}
        grant = self.execution_ledger.grants.get(job["id"], {})
        neutral = job.get("navigation_neutral", {})
        # Expired/revoked scopes can still stop from actual feedback under idle
        # authority, but cannot donate their target, PI state or cached command.
        allowed = (grant.get("generation") == self.authority_generation and grant.get("epoch") == self.epoch
            and self.time < grant.get("expires_at", -math.inf)
            and not grant.get("revocation_reason")
            and neutral.get("generation") == self.authority_generation and neutral.get("epoch") == self.epoch
            and 0 <= self.time-neutral.get("time", -math.inf) <= 15.)
        value = neutral.get("value_mps")
        if allowed and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            stop["navigation_neutral"] = copy.deepcopy(neutral)
        if not hasattr(self, "_wheel_navigation_stop_holds"):
            self._wheel_navigation_stop_holds = {}
        self._wheel_navigation_stop_holds[actor] = stop
        self._hold_targets[actor] = list(pose)

    def _scan_fixed_anchor_velocity(self, job: dict, dt: float) -> list[float]:
        """Wheel-half scan/staging hold; no strafe or pose integration.

        An actual scan retains its original observed 40mm drift/obstacle
        guards. Staging is an authorized navigate stop, never a scan action.
        The 30mm yaw slowdown is tuning, not a certified stopping distance.
        """
        actor = job["actor"]
        measured = self._measured[actor]
        staging = job.get("scan_staging") is True and job.get("skill") == "navigate"
        field = "scan_staging_stop_control" if staging else "scan_fixed_anchor_control"
        origin = job.get("scan_staging_stop_target_pose") if staging else job.get("scan_origin_pose")
        target = origin if staging else job.get("stationary_pose")
        pose = measured.get("pose")
        previous = job.get(field, {})
        scope = [job["id"], actor, self.epoch, self.authority_generation]
        if previous.get("scope") != scope:
            previous = {}
        control = {"source": "scan_fixed_measured_origin_forward_feedback_no_strafe",
                   "scope": scope, "time": self.time, "velocity_feedback_valid": False,
                   "forward_bias_correction_mps": 0., "command": [0., 0., 0.]}
        control["activity"] = ("observed_scan_staging_navigate_stop" if staging else
                               "scan_idle_stop" if job.get("scan_idle_stop") else "observe_scan")
        job[field] = control

        def number(value):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

        def vector(value, length):
            return isinstance(value, (list, tuple)) and len(value) == length and all(number(x) for x in value)

        controlled_kind = ((job.get("skill") == "observe" and job.get("exploration_scan") is True)
                           or staging or (job.get("scan_idle_stop") is True
                                          and job.get("authority") == "existing_idle_station_keep_only"))
        if (actor not in ("A", "B") or not controlled_kind or not number(dt) or dt < 0
                or not all(vector(value, 3) for value in (origin, target, pose))
                or not number(measured.get("yaw_rate"))):
            control["reason"] = "SCAN_REQUIRES_FINITE_FIXED_ORIGIN_AND_FEEDBACK"
            return control["command"]
        control.update(origin_pose=list(origin), target_yaw_rad=target[2], measured_pose=list(pose))
        velocity = measured.get("linear_velocity")
        if "linear_velocity" in measured:
            if not vector(velocity, 3):
                control["reason"] = "SCAN_PROVIDED_VELOCITY_INVALID"
                return control["command"]
            source = "actual_measured_root_link_linear_velocity"
        else:
            # Legacy CPU adapters can omit velocity, but an invalid provided
            # vector never falls back or creates a false stop measurement.
            last, last_time = previous.get("measured_pose"), previous.get("time")
            elapsed = self.time-last_time if number(last_time) else 0.
            if not vector(last, 3) or not 0 < elapsed <= max(.1, 3*dt):
                control["reason"] = "SCAN_REQUIRES_SECOND_ACTUAL_POSE_FOR_VELOCITY"
                return control["command"]
            velocity = [(pose[i]-last[i])/elapsed for i in (0, 1)]+[0.]
            source = "finite_difference_of_actual_measured_xy_legacy_only"
        c, s = math.cos(pose[2]), math.sin(pose[2])
        error = [origin[i]-pose[i] for i in (0, 1)]
        drift = math.hypot(*error)
        forward_error = c*error[0]+s*error[1]
        forward_velocity = c*velocity[0]+s*velocity[1]
        desired_velocity = _clip(1.5*forward_error, .04)
        velocity_error = desired_velocity-forward_velocity
        correction = previous.get("forward_bias_correction_mps", 0.)
        correction = _clip(correction, .12) if number(correction) else 0.
        # A terminal callback may hand the same tick to idle hold. That does
        # not represent a second physical velocity observation or time step.
        integration_dt = 0. if previous.get("time") == self.time else dt
        proposed = _clip(correction+3.*integration_dt*velocity_error, .12)
        unbounded = desired_velocity+.65*velocity_error+proposed
        # Do not integrate further into the final actual command saturation.
        if abs(unbounded) > .16 and unbounded*velocity_error > 0:
            proposed = correction
        forward = _clip(desired_velocity+.65*velocity_error+proposed, .16)
        radial_speed = (-sum(error[i]*velocity[i] for i in (0, 1))/drift) if drift > 1e-9 else 0.
        predicted_drift = drift+.15*max(0., radial_speed)
        yaw_scale = max(0., min(1., (.03-predicted_drift)/.02))
        yaw_error = _wrap(target[2]-pose[2])
        if abs(yaw_error) < self.parameters["yaw_control_deadband"]:
            yaw_error = 0.
        # The recorded B scan could stall 0.2506 rad from its target: drift
        # tuning scaled P down to ~0.094 rad/s and the physical policy stopped
        # responding. A job-scoped integral can recover within the SAME yaw
        # scale and final command bound; it never changes support admission,
        # the 40 mm guard, target angle or the arrival tolerance.
        active_scan = (job.get("skill") == "observe" and job.get("exploration_scan") is True
                       and not staging and not job.get("scan_idle_stop"))
        yaw_integral = previous.get("yaw_integral_command_rad_s", 0.) if active_scan else 0.
        integral_limit = min(.4, self.parameters.get("scan_yaw_integral_limit", .4))
        yaw_integral = _clip(yaw_integral, integral_limit) if number(yaw_integral) else 0.
        integral_gain = self.parameters.get("scan_yaw_integral_gain", .8)
        within_arrival_yaw = abs(yaw_error) <= self.parameters["yaw_tolerance"]
        integral_reset = None
        if within_arrival_yaw or yaw_integral*yaw_error < 0.:
            yaw_integral = 0.
            integral_reset = "ARRIVAL_YAW_REACHED" if within_arrival_yaw else "YAW_ERROR_CHANGED_SIGN"
        qualified_integration = active_scan and not within_arrival_yaw and yaw_scale > 0.
        proposed_yaw_integral = (_clip(yaw_integral+integral_gain*integration_dt*yaw_error, integral_limit)
                                 if qualified_integration else yaw_integral)
        unbounded_yaw = yaw_scale*(1.2*yaw_error+proposed_yaw_integral)-.50*measured["yaw_rate"]
        yaw_antiwindup = (abs(unbounded_yaw) > .45 and
            unbounded_yaw*yaw_scale*(proposed_yaw_integral-yaw_integral) > 0.)
        if yaw_antiwindup:
            proposed_yaw_integral = yaw_integral
        yaw = _clip(yaw_scale*(1.2*yaw_error+proposed_yaw_integral)-.50*measured["yaw_rate"], .45)
        # Judge progress from real angle changes, not from a command or new
        # image. One successful +60-degree scan may legitimately take seconds;
        # fail only after a continuous window without even 0.015 rad progress.
        progress_epsilon = min(.015, self.parameters.get("scan_yaw_progress_epsilon", .015))
        stall_window = min(10., self.parameters.get("scan_yaw_stall_seconds", 6.))
        reference_yaw = previous.get("yaw_progress_reference_rad", pose[2])
        if not number(reference_yaw):
            reference_yaw = pose[2]
        reference_error = previous.get("yaw_progress_reference_error_rad", abs(yaw_error))
        if not number(reference_error):
            reference_error = abs(yaw_error)
        stall_elapsed = previous.get("yaw_stall_elapsed_s", 0.)
        stall_elapsed = max(0., stall_elapsed) if number(stall_elapsed) else 0.
        if not active_scan or within_arrival_yaw:
            stall_elapsed, reference_yaw, reference_error = 0., pose[2], abs(yaw_error)
        elif reference_error-abs(yaw_error) >= progress_epsilon:
            stall_elapsed, reference_yaw, reference_error = 0., pose[2], abs(yaw_error)
        else:
            stall_elapsed += integration_dt
        failure = ("SCAN_YAW_STALLED_REQUIRES_RELOCATION"
                   if active_scan and stall_elapsed >= stall_window else None)
        if failure:
            # End the scan target before dispatch hands back to the existing
            # idle braking/relocation path. Do not authorize a corrective move.
            yaw = 0.
        control.update(velocity_feedback_valid=True, reason="BOUNDED_SCAN_FORWARD_HOLD",
            velocity_source=source, forward_error_m=forward_error, measured_drift_m=drift,
            measured_forward_velocity_mps=forward_velocity, measured_radial_velocity_mps=radial_speed,
            reference_forward_velocity_mps=desired_velocity, forward_bias_correction_mps=proposed,
            forward_command_limit_mps=.16, correction_limit_mps=.12,
            predicted_drift_for_yaw_tuning_m=predicted_drift, yaw_scale=yaw_scale,
            yaw_slowdown_from_m=.01, yaw_zero_reference_at_m=.03,
            drift_lookahead_tuning_s=.15, original_scan_guard_drift_m=.04,
            yaw_feedback="bounded_job_scoped_PI" if active_scan else "existing_proportional_hold",
            yaw_error_rad=yaw_error, yaw_integral_command_rad_s=proposed_yaw_integral,
            yaw_integral_gain=integral_gain, yaw_integral_limit_rad_s=integral_limit,
            yaw_integral_antiwindup=yaw_antiwindup, yaw_integral_reset=integral_reset,
            yaw_integral_frozen=not qualified_integration, yaw_command_limit_rad_s=.45,
            yaw_progress_reference_rad=reference_yaw, yaw_progress_reference_error_rad=reference_error,
            yaw_stall_elapsed_s=stall_elapsed,
            yaw_stall_window_s=stall_window, yaw_progress_epsilon_rad=progress_epsilon,
            failure_reason=failure, command=[forward, 0., yaw])
        if staging:
            control.update(stop_entry_pose=copy.deepcopy(job["scan_staging_stop_origin_pose"]),
                stop_target_pose=list(origin), distance_to_accepted_goal_m=drift,
                measured_stop_entry_drift_m=math.dist(pose[:2], job["scan_staging_stop_origin_pose"][:2]),
                position_reference_source="accepted_navigate_goal_xy_and_first_actual_stop_yaw",
                remaining_path_check=copy.deepcopy(job.get("scan_staging_stop_path_check", {})))
        return control["command"]

    def _scan_staging_stop_velocity(self, job: dict, dt: float) -> list[float]:
        """Stop at the same accepted observed goal, keeping first actual yaw.

        The observed recovery executor calls this only after its original
        endpoint/support/reserve checks. No scan action or grant is invented.
        """
        actor = job.get("actor")
        valid = (actor in ("A", "B") and job.get("skill") == "navigate"
                 and job.get("scan_staging") is True and self.mode == "SPLIT"
                 and job.get("phase") == "settling_at_observed_scan_staging"
                 and self.jobs.get(job.get("id")) is job
                 and self._resources.get(actor) == job.get("id") and not self.fatal_error
                 and not self._pending_transition and self._healthy(actor)
                 and self.execution_ledger.reason(job["id"], epoch=self.epoch, now=self.time,
                                                  phase=job.get("phase")) is None)
        if not valid:
            job["scan_staging_stop_control"] = {"velocity_feedback_valid": False,
                "reason": "SCAN_STAGING_REQUIRES_OWNED_NAVIGATE_STOP", "command": [0., 0., 0.]}
            return [0., 0., 0.]

        def pair(value):
            return (isinstance(value, (list, tuple)) and len(value) == 2
                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                            for x in value))

        def reject(reason, *, terminate=True, check=None):
            previous = job.get("scan_staging_stop_control", {})
            correction = previous.get("forward_bias_correction_mps", 0.)
            if isinstance(correction, bool) or not isinstance(correction, (int, float)) or not math.isfinite(correction):
                correction = 0.
            job["scan_staging_stop_control"] = {"velocity_feedback_valid": False, "reason": reason,
                "command": [0., 0., 0.], "forward_bias_correction_mps": _clip(correction, .12),
                "remaining_path_check": copy.deepcopy(check or {})}
            if terminate:
                # _finish transfers only neutral correction to fresh measured
                # idle stop; a rejected path is never followed or repaired.
                self._finish(job, "FAILED", reason)
            return [0., 0., 0.]

        goal = job.get("goal_xy")
        waypoints = job.get("waypoints")
        endpoint = waypoints[-1] if isinstance(waypoints, (list, tuple)) and waypoints else None
        if not pair(goal) or not pair(endpoint):
            return reject("SCAN_STAGING_REQUIRES_FINITE_ACCEPTED_GOAL", terminate=False)
        locked = job.get("scan_staging_accepted_goal_xy", endpoint)
        if not pair(locked):
            return reject("SCAN_STAGING_REQUIRES_FINITE_ACCEPTED_GOAL", terminate=False)
        if (list(goal) != list(endpoint) or list(goal) != list(locked)
                or ("scan_staging_stop_goal_id" in job
                    and job["command"].get("target") != job["scan_staging_stop_goal_id"])):
            return reject("SCAN_STAGING_ACCEPTED_GOAL_CHANGED")
        if "scan_staging_stop_origin_pose" in job:
            entry, fixed = job["scan_staging_stop_origin_pose"], job.get("scan_staging_stop_target_pose")
            if (not isinstance(entry, (list, tuple)) or len(entry) != 3
                    or not isinstance(fixed, (list, tuple)) or len(fixed) != 3
                    or not pair(entry[:2]) or not pair(fixed[:2]) or not isinstance(entry[2], (int, float))
                    or isinstance(entry[2], bool) or not math.isfinite(entry[2])
                    or fixed != [*goal, entry[2]]):
                return reject("SCAN_STAGING_STOP_TARGET_CHANGED")
        mapping = getattr(self, "shared_map", None)
        if mapping is None:
            return reject("SCAN_STAGING_REQUIRES_OBSERVED_GOAL_AND_CORRIDOR", terminate=False)
        mapping.states = copy.deepcopy(self._measured)
        allowed, _, _ = mapping._planning_cells(actor)
        goal_allowed = mapping.cell_key(goal) in allowed
        path_check = mapping.navigation_check(actor, self._measured[actor]["pose"][:2], goal,
                                              now=self.time, require_fresh=True)
        goal_preparation = mapping.scan_preparation(actor, goal, arrival_tolerance=.06)
        check = {"goal_normal_admission": goal_allowed, "remaining_corridor": path_check,
                 "goal_preparation": goal_preparation}
        job["scan_staging_stop_path_check"] = check
        if not goal_allowed or path_check["status"] != "clear" or goal_preparation["status"] != "clear":
            return reject("SCAN_STAGING_STOP_REQUIRES_FRESH_OBSERVED_GOAL_AND_CORRIDOR", check=check)
        if "scan_staging_stop_origin_pose" not in job:
            job["scan_staging_stop_origin_pose"] = list(self._measured[actor]["pose"])
            job["scan_staging_accepted_goal_xy"] = list(goal)
            job["scan_staging_stop_goal_id"] = job["command"].get("target")
            job["scan_staging_stop_target_pose"] = [*goal, self._measured[actor]["pose"][2]]
            self._hold_targets[actor] = list(job["scan_staging_stop_target_pose"])
        return self._scan_fixed_anchor_velocity(job, dt)

    def _remember_scan_stop_hold(self, job: dict) -> None:
        """Retain only a wheel scan's bounded neutral correction for idle stop.

        This uses the existing idle-hold authority, never the ended scan grant.
        The stop origin/yaw are fresh measured values, not the +60 degree goal.
        A successful staging reference change rebases its bounded PI state so
        resetting the accepted goal to the actual stop does not step the drive.
        A new task, morphology/generation change, or fatal discards this state.
        """
        actor = job.get("actor")
        scan = job.get("skill") == "observe" and job.get("exploration_scan") is True
        staging = job.get("skill") == "navigate" and job.get("scan_staging") is True
        if (not (scan or staging) or actor not in ("A", "B")
                or self.fatal_error or self._pending_transition or not self._healthy(actor)):
            return
        pose = list(self._measured[actor]["pose"])
        old = job.get("scan_staging_stop_control" if staging else "scan_fixed_anchor_control", {})
        correction = old.get("forward_bias_correction_mps", 0.)
        if isinstance(correction, bool) or not isinstance(correction, (int, float)) or not math.isfinite(correction):
            correction = 0.
        transfer = {"applied": False, "reason": "NO_FRESH_SUCCESSFUL_STAGING_CONTROL"}
        if staging:
            def number(value):
                return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

            def vector(value):
                return isinstance(value, (list, tuple)) and len(value) == 3 and all(number(x) for x in value)

            grant = self.execution_ledger.grants.get(job["id"], {})
            result = grant.get("result", {})
            velocity = self._measured[actor].get("linear_velocity")
            reference = old.get("reference_forward_velocity_mps")
            previous_command = old.get("command")
            fresh_success = (self.mode == "SPLIT" and grant.get("status") == "completed"
                and grant.get("actor") == actor and grant.get("epoch") == self.epoch
                and grant.get("generation") == self.authority_generation
                and result.get("status") == "SUCCEEDED" and result.get("time") == self.time
                and result.get("job_id") == job["id"]
                and result.get("reason") == "OBSERVED_SCAN_STAGING_AND_MEASURED_STOP"
                and job.get("phase") == "settling_at_observed_scan_staging"
                and old.get("scope") == [job["id"], actor, self.epoch, self.authority_generation]
                and old.get("time") == self.time and old.get("measured_pose") == pose
                and old.get("velocity_feedback_valid") is True
                and old.get("velocity_source") == "actual_measured_root_link_linear_velocity"
                and old.get("reason") == "BOUNDED_SCAN_FORWARD_HOLD"
                and vector(pose) and vector(velocity) and vector(previous_command)
                and number(reference) and abs(reference) <= .04
                and number(old.get("measured_forward_velocity_mps"))
                and number(old.get("forward_bias_correction_mps")) and abs(correction) <= .12)
            if fresh_success:
                forward_velocity = math.cos(pose[2])*velocity[0]+math.sin(pose[2])*velocity[1]
                expected = _clip(reference+.65*(reference-forward_velocity)+correction, .16)
                if (abs(old["measured_forward_velocity_mps"]-forward_velocity) <= 1e-12
                        and abs(previous_command[0]-expected) <= 1e-12 and previous_command[1] == 0.):
                    # The new actual-position anchor has reference velocity 0.
                    # Rebase I to retain the old forward command at the same
                    # actual velocity; this is not an extra integration step.
                    unbounded = previous_command[0]+.65*forward_velocity
                    correction = _clip(unbounded, .12)
                    first_command = _clip(correction-.65*forward_velocity, .16)
                    transfer = {"applied": True, "reason": "BOUNDED_MEASURED_STAGING_REFERENCE_RESET",
                        "time": self.time, "source_reference_forward_velocity_mps": reference,
                        "source_forward_command_mps": previous_command[0],
                        "measured_forward_velocity_mps": forward_velocity,
                        "unbounded_rebased_correction_mps": unbounded,
                        "rebased_correction_mps": correction, "correction_limit_mps": .12,
                        "correction_clipped": correction != unbounded,
                        "first_idle_forward_command_mps": first_command,
                        "first_forward_command_jump_mps": first_command-previous_command[0]}
        stop = {"id": "scan_stop:"+job["id"], "actor": actor, "scan_idle_stop": True,
                "scan_origin_pose": pose, "stationary_pose": list(pose),
                "epoch": self.epoch, "generation": self.authority_generation,
                "source_scan_job": job["id"], "authority": "existing_idle_station_keep_only"}
        stop["source_kind"] = "navigate_scan_staging" if staging else "observe_scan"
        if staging:
            stop["staging_idle_reference_transfer"] = transfer
        stop["scan_fixed_anchor_control"] = {"scope": [stop["id"], actor, self.epoch, self.authority_generation],
            "time": self.time, "forward_bias_correction_mps": _clip(correction, .12)}
        if not hasattr(self, "_scan_stop_holds"):
            self._scan_stop_holds = {}
        self._scan_stop_holds[actor] = stop
        self._hold_targets[actor] = list(pose)

    def _dock_velocity(self, job: dict, actor: str, target: list[float], dt: float) -> list[float]:
        """Longitudinal hold: wheel policy cannot reliably execute strafing."""
        measured = self._measured[actor]
        x, y, yaw = measured["pose"]
        error = [target[0] - x, target[1] - y]
        integral = job["docking_integral"][actor]
        gain_i = self.parameters["dock_integral_gain"]
        for axis in range(2):
            # Integrate only in the final approach to avoid winding up while
            # waiting or moving between staging points. This compensates a
            # locomotion policy's small stationary velocity bias.
            if math.hypot(*error) < .20:
                integral[axis] = _clip(integral[axis] + dt * gain_i * error[axis],
                                       self.parameters["dock_integral_limit"])
        if math.hypot(*error) < self.parameters["dock_position_deadband"]:
            error = [0.0, 0.0]
        velocity = measured.get("linear_velocity", [0.0, 0.0, 0.0])
        if (not isinstance(velocity, (list, tuple)) or len(velocity) < 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in velocity[:2])):
            velocity = [0.0, 0.0, 0.0]
        world = [1.1 * error[i] + integral[i] - .45 * velocity[i] for i in range(2)]
        c, s = math.cos(yaw), math.sin(yaw)
        limit = self.parameters["dock_approach_speed"]
        return [_clip(c * world[0] + s * world[1], limit), 0.0,
                self._dock_yaw_velocity(actor, _wrap(target[2] - yaw), .35)]

    def _dock_terminal_command(self, job: dict, dt: float) -> list[float]:
        """Brake/hold the final four centimetres using measured relative motion.

        A command cap is not a measured speed cap. The frozen feedback17 trace
        entered the 6mm band at 29mm/s despite a nearly zero effective command.
        This independent small velocity loop discards B's approach position
        integral, retains its learned policy bias, and never changes a merge
        guard, collision filter or robot state.
        """
        alignment, p = self._dock_alignment, self.parameters
        a, b = self._measured["A"], self._measured["B"]
        yaw_a, yaw_b = a["pose"][2], b["pose"][2]
        axis = (math.cos(yaw_a), math.sin(yaw_a))
        vectors = [self._measured[actor].get("linear_velocity") for actor in ("A", "B")]
        valid_vector = lambda v: (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v))
        provided_invalid = any("linear_velocity" in self._measured[actor] and not valid_vector(v)
                               for actor, v in zip(("A", "B"), vectors))
        full_velocity = all(isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                    for x in v[:3]) for v in vectors)
        entering = (not job.get("terminal_approach_active")
                    or job.get("phase") not in ("approaching_ports", "locking"))
        previous = {} if entering else job.get("terminal_approach", {})
        if full_velocity:
            speed_a, speed_b = [sum(v[i]*axis[i] for i in range(2)) for v in vectors]
            closing = speed_b-speed_a
            source = "measured_root_link_linear_velocity_projected_on_A_axis"
        elif provided_invalid:
            speed_a, closing = 0., sum(abs(self._measured[x].get("speed", 0.)) for x in ("A", "B"))
            source = "invalid_present_linear_velocity_no_terminal_motion_authorized"
        elif previous.get("measured_at", self.time) < self.time-1e-9:
            # Legacy state contracts can omit signed velocity. Use only an
            # actual measured pose difference, never the preceding command.
            elapsed = self.time-previous["measured_at"]
            speed_a, speed_b = [sum((self._measured[actor]["pose"][i]
                -previous["root_positions_xy"][actor][i])*axis[i] for i in range(2))/elapsed
                for actor in ("A", "B")]
            closing = speed_b-speed_a
            source = "finite_difference_of_actual_measured_root_positions"
        else:
            # Until two measurements exist, planar speed magnitudes supply
            # only a conservative bound. They never imply a closing sign.
            speed_a, closing = 0., sum(abs(self._measured[x].get("speed", 0.)) for x in ("A", "B"))
            source = "conservative_sum_of_measured_planar_speed_bounds"
        projection = math.cos(_wrap(yaw_b-yaw_a))
        integral = previous.get("velocity_integrator_next_mps", previous.get("velocity_correction_mps", 0.))
        previous_guarded = job.get("previous_drive_guarded", False) is True
        previous_error = previous.get("velocity_error_mps",
            previous.get("reference_closing_speed_mps", 0.)-previous.get("relative_closing_speed_mps", 0.))
        if previous_guarded and previous_error > 0.:
            # The preceding proposal was replaced after this loop ran. Do
            # not retain an increase that the actuator never received.
            integral = previous.get("velocity_integrator_before_mps", integral)
        integral_before = integral
        # No accumulated staging/position target can keep pushing a locked pair.
        job["docking_integral"]["B"] = [0., 0.]
        job["terminal_approach_active"] = True
        gap, target = alignment["surface_gap"], p["dock_surface_gap_target"]
        # This anticipation horizon is controller tuning, not a measured
        # stopping-distance guarantee. Only actual feedback may settle a latch.
        predicted_gap = gap-.10*max(0., closing)
        reference = _clip(1.5*(predicted_gap-target), .015)
        velocity_error = reference-closing
        freeze_for_previous_guard = previous_guarded and velocity_error > 0.
        proposed_integral = (integral if freeze_for_previous_guard else
                             _clip(integral+velocity_error*min(dt, .05), .04))
        def raw_body(correction):
            return (speed_a+reference+.65*velocity_error+correction)/max(.8, projection)
        proposed_raw = raw_body(proposed_integral)
        limited = _clip(proposed_raw, p["dock_approach_speed"])
        requested = limited-job["drive_bias"]["B"]
        # Conditional integration only: saturation cannot wind the velocity
        # correction further into the current saturated command direction.
        saturated = (abs(proposed_raw-limited) > 1e-12 or abs(requested) > .20)
        if not saturated or proposed_raw*velocity_error <= 0.:
            integral = proposed_integral
        raw = _clip(raw_body(integral), p["dock_approach_speed"])
        if provided_invalid:
            # Missing legacy velocity can be estimated from two real poses;
            # an explicitly invalid vector cannot certify a stop or be used
            # to continue an earlier integral/closing command.
            integral, integral_before, reference, raw = 0., 0., 0., 0.
        axial_stop = min(.003, p["dock_relative_speed"])
        relative_stop = min(.005, p["dock_relative_speed"])
        speed_stop = min(.01, p["dock_settle_speed"])
        measured_stop = (not provided_invalid and abs(closing) <= axial_stop
                         and alignment["relative_speed"] <= relative_stop
                         and alignment["max_speed"] <= speed_stop)
        job["terminal_approach"] = {
            "started_at": previous.get("started_at", self.time), "surface_gap_m": gap,
            "measured_at": self.time, "root_positions_xy": {actor: list(self._measured[actor]["pose"][:2])
                                                            for actor in ("A", "B")},
            "predicted_gap_m": predicted_gap, "axis_A_world_xy": list(axis),
            "A_axis_speed_mps": speed_a, "relative_closing_speed_mps": closing,
            "velocity_source": source, "velocity_feedback_valid": not provided_invalid,
            "reference_closing_speed_mps": reference,
            "velocity_error_mps": velocity_error,
            "velocity_correction_mps": integral, "raw_body_velocity_command_mps": raw,
            "velocity_integrator_before_mps": integral_before,
            "velocity_integrator_next_mps": integral,
            "previous_separation_guard_overrode_command": previous_guarded,
            "external_antiwindup_active": freeze_for_previous_guard,
            "post_bias_velocity_command_mps": _clip(raw-job["drive_bias"]["B"], .20),
            "command_saturated": saturated, "measured_stop_passed": measured_stop,
            "stop_limits_mps": {"axis_relative": axial_stop, "relative_3D": relative_stop,
                                "each_planar": speed_stop},
            "command_is_not_measured_speed": True,
            "controller_tuning": {"gap_reference_gain_per_s": 1.5, "velocity_gain": .65,
                                  "anticipation_seconds": .10, "velocity_integral_gain_per_s": 1.,
                                  "velocity_integral_limit_mps": .04, "reference_limit_mps": .015},
        }
        if entering:
            self._emit("dock_terminal_feedback_started", job_id=job["id"],
                       visible_gap_m=gap, relative_closing_speed_mps=closing,
                       old_B_position_integral_cleared=True,
                       original_merge_guards_unchanged=True)
        return [raw, 0., self._dock_yaw_velocity("B", _wrap(yaw_a-yaw_b), .35)]

    def _dock_yaw_velocity(self, actor: str, error: float, limit: float = .45) -> float:
        """Compensate the observed wheel-policy turn deadzone near alignment."""
        yaw_rate = self._measured[actor].get("yaw_rate", 0.0)
        if abs(error) <= self.parameters["dock_yaw_control_deadband"]:
            return _clip(-.30 * yaw_rate, .10)
        compensation = math.copysign(self.parameters["dock_yaw_static_compensation"], error)
        return _clip(1.8 * error + compensation - .30 * yaw_rate, limit)

    def _dock_bias_commands(self, job: dict, commands: dict[str, list[float]], dt: float) -> dict[str, list[float]]:
        """Cancel measured policy velocity bias during holds and turns.

        Docking learns only in unconstrained free space, from the final command
        actually returned after separation guards. Close contact forces and a
        guarded command are not evidence of the policy's intrinsic drift. The
        free-space estimate persists through contact without editing robot state.
        """
        docking = job.get("skill") == "dock"
        contact_feedback = [self._measured.get(actor, {}).get("cross_half_contact_active") for actor in ("A", "B")]
        if all(isinstance(value, bool) for value in contact_feedback):
            # Insertion deliberately filters the interlocking *envelopes*.
            # Their geometric overlap cannot freeze free-space drift learning;
            # use actual PhysX contacts, including before filter activation.
            contact = docking and any(contact_feedback)
        else:
            # Adapters without contact reports retain the conservative envelope
            # fallback; an absent measurement is never evidence of no contact.
            contact = (docking and self._dock_alignment is not None
                       and min(self._dock_alignment["surface_gap"], self._dock_alignment.get("coarse_surface_gap", math.inf))
                           <= self.parameters["dock_surface_gap_max"])
        # Transient braking is not a stationary policy-bias observation. The
        # terminal controller retains the already learned free-space estimate.
        terminal_braking = ((job.get("terminal_approach_active") and job.get("preinsertion_ready")
                             or job.get("preinsertion_bias_locked", False))
                            and not job.get("rollback_failure"))
        freeze_learning = docking and (contact or job.get("previous_drive_guarded", False) or terminal_braking)
        for actor, command in commands.items():
            measured = self._measured[actor]
            velocity = measured.get("linear_velocity")
            previous = job["previous_drive_commands"].get(actor)
            if not freeze_learning and previous is not None and isinstance(velocity, (list, tuple)) and len(velocity) >= 2:
                yaw = measured["pose"][2]
                body_v = math.cos(yaw) * velocity[0] + math.sin(yaw) * velocity[1]
                observed_bias = _clip(body_v - previous[0], self.parameters["dock_drive_bias_limit_mps"])
                alpha = min(1.0, dt / 1.2)
                job["drive_bias"][actor] += alpha * (observed_bias - job["drive_bias"][actor])
            command[0] = _clip(command[0] - job["drive_bias"][actor], .20)
            command[1] = 0.0
            # Docking's final outgoing commands are recorded in update(), after
            # the separation guard can replace them. Preserve split control's
            # existing estimator path; it has its own outward-motion guards.
            if not docking:
                job["previous_drive_commands"][actor] = list(command)
        return commands

    def _dock_rear_staging(self, job: dict, target: list[float], dt: float) -> list[float]:
        """Drive a unicycle onto the approach line, then align its heading."""
        rear = self._measured["B"]
        x, y, yaw = rear["pose"]
        dx, dy = target[0] - x, target[1] - y
        distance = math.hypot(dx, dy)
        yaw_error = _wrap(target[2] - yaw)
        if job["rear_stage"] == "translate" and distance <= .018:
            job["rear_stage"] = "heading"
        elif job["rear_stage"] == "heading" and distance > .06:
            job["rear_stage"] = "translate"
        if job["rear_stage"] == "translate":
            heading_error = _wrap(math.atan2(dy, dx) - yaw)
            direction = 1.0
            if abs(heading_error) > math.pi / 2:
                direction = -1.0
                heading_error = _wrap(heading_error + math.pi)
            speed = direction * min(.12, .9 * distance)
            if abs(heading_error) > .40:
                speed = 0.0
            return [speed * max(0.0, math.cos(heading_error)), 0.0, self._dock_yaw_velocity("B", heading_error)]
        ready = distance <= .06 and abs(yaw_error) <= .04 and rear.get("speed", 0.0) <= .07
        job["rear_settled"] = job["rear_settled"] + dt if ready else 0.0
        if job["rear_settled"] >= self.parameters["settle_duration"]:
            job["rear_ready"] = True
        return self._dock_velocity(job, "B", target, dt)

    def _start_dock_rollback(self, job: dict, reason: str) -> None:
        job.update(rollback_failure=reason, rollback_started=self.time, rollback_settled=0.,
                   preinsertion_bias_locked=False,
                   phase="rollback_withdrawal", rollback_diagnostic=copy.deepcopy(job["diagnostic"]),
                   docking_integral={"A": [0., 0.], "B": [0., 0.]})
        self._emit("dock_rollback_started", job_id=job["id"], reason=reason,
                   diagnostic=copy.deepcopy(job["diagnostic"]))

    def _dock_free_space_bias_settle(self, job: dict, dt: float, geometry_settled: bool) -> bool:
        """Qualify the existing estimator at a real stationary free-space hold.

        No bias value is assigned here. The unchanged estimator still learns
        from actual final commands and velocity, without contact or replacement.
        """
        previous = job.get("preinsertion_bias_settle", {})
        # Sensor ingestion refreshes the view at the same physical tick with
        # dt=0. It is not a second velocity/posture sample and must neither
        # add dwell time nor reset the already measured continuous hold.
        if previous.get("measured_at") == self.time:
            return previous.get("continuous_qualified_seconds", 0.) >= 3.6
        alignment = self._dock_alignment
        no_contact = all(self._measured[a].get("cross_half_contact_active") is False
            and self._measured[a].get("split_collision_filter_active") is False
            and self._measured[a].get("interface_filter_phase", "unknown") is None for a in ("A", "B"))
        stable = (geometry_settled and no_contact and not job.get("previous_drive_guarded", False)
            and alignment["max_speed"] <= .01 and alignment["relative_speed"] <= .005
            and alignment["max_yaw_rate"] <= .03)
        measurements = {}
        for actor in ("A", "B"):
            state = self._measured[actor]
            velocity, command = state.get("linear_velocity"), job.get("previous_drive_commands", {}).get(actor)
            valid = all(isinstance(values, (list, tuple)) and len(values) >= 2
                and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in values)
                for values in (velocity, command))
            if not valid:
                stable = False
                measurements[actor] = {"status": "missing_actual_velocity_or_final_command"}
                continue
            yaw = state["pose"][2]
            body_speed = math.cos(yaw)*velocity[0]+math.sin(yaw)*velocity[1]
            residual = body_speed-command[0]-job["drive_bias"][actor]
            measurements[actor] = {"body_velocity_mps": body_speed, "previous_final_forward_command": command[0],
                "existing_estimated_bias_mps": job["drive_bias"][actor], "neutral_model_residual_mps": residual,
                "actual_observed_bias_mps": body_speed-command[0],
                "bias_estimator_limit_mps": self.parameters["dock_drive_bias_limit_mps"],
                "bias_estimator_at_limit": abs(job["drive_bias"][actor])
                    >= self.parameters["dock_drive_bias_limit_mps"]-1e-6}
            stable = stable and abs(residual) <= .005
        calf = self._measured["B"].get("docking_posture", {}).get("calf_offset_rad")
        posture_rate = None
        if self.parameters["dock_posture_mode"] != "disabled":
            elapsed = self.time-previous.get("measured_at", self.time)
            old_calf = previous.get("calf_offset_rad")
            if (isinstance(calf, (int, float)) and math.isfinite(calf)
                    and isinstance(old_calf, (int, float)) and math.isfinite(old_calf) and elapsed > 0.):
                posture_rate = abs(calf-old_calf)/elapsed
                stable = stable and posture_rate <= .001
            else:
                stable = False
        settled = previous.get("continuous_qualified_seconds", 0.)+dt if stable else 0.
        job["preinsertion_bias_settle"] = {"measured_at": self.time, "continuous_qualified_seconds": settled,
            "required_seconds": 3.6, "stable": bool(stable), "no_contact_and_filters_clear": no_contact,
            "measurements": measurements, "calf_offset_rad": calf, "calf_rate_rad_s": posture_rate,
            "maximum_neutral_residual_mps": .005, "maximum_calf_rate_rad_s": .001,
            "reason": "CONTINUOUS_ACTUAL_NEUTRAL_HOLD" if stable else "ACTUAL_FREE_SPACE_NEUTRAL_OR_POSTURE_NOT_YET_STABLE",
            "estimator_time_constant_s": 1.2,
            "estimator_bias_limit_mps": self.parameters["dock_drive_bias_limit_mps"],
            "final_forward_command_limit_mps": .20, "new_bias_assigned": False}
        return settled >= 3.6

    def _dock_terminal_stall_recovery(self, job: dict) -> bool:
        """One real withdrawal/restage for measured terminal model stagnation.

        The caller retains all existing support, authority, withdrawal and
        minimum-separation checks. This predicate grants no merge permission.
        """
        alignment, state = self._dock_alignment, job.get("terminal_approach", {})
        projection = state.get("command_projection", {})
        actual = state.get("relative_closing_speed_mps")
        model = projection.get("projected_relative_axis_closing_mps")
        numeric = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        failed = {row["predicate"] for row in alignment.get("diagnostic", {}).get("failed_predicates", [])}
        qualifies = (job.get("terminal_approach_active") and job.get("preinsertion_ready")
            and not job.get("vertical_recovery_active") and not job.get("terminal_bias_recovery_active")
            and self.parameters["dock_surface_gap_max"] < alignment["surface_gap"] <= .04
            and failed <= {"surface_gap", "handoff_continuity"}
            and state.get("velocity_feedback_valid") is True and 0 <= self.time-state.get("measured_at", -math.inf) <= .1
            and numeric(actual) and numeric(model) and abs(actual) <= .005
            and model >= .01 and model-actual >= .008
            and projection.get("valid") is True and projection.get("limited_positive_closing") is True
            and alignment["max_speed"] <= .01 and alignment["relative_speed"] <= .005
            and alignment["max_yaw_rate"] <= .03
            and all(self._measured[a].get("cross_half_contact_active") is False for a in ("A", "B")))
        old = job.get("terminal_stall_watchdog", {})
        if not qualifies:
            job["terminal_stall_watchdog"] = {"qualified": False, "checked_at": self.time,
                "reason": "NO_CONTINUOUS_STATIONARY_TERMINAL_MODEL_MISMATCH"}
            return False
        gap = alignment["surface_gap"]
        if not old.get("qualified") or old.get("reference_gap_m", gap)-gap >= .001:
            old = {"started_at": self.time, "reference_gap_m": gap}
        elapsed = self.time-old["started_at"]
        job["terminal_stall_watchdog"] = {**old, "qualified": True, "checked_at": self.time,
            "seconds_without_1mm_gap_improvement": elapsed, "required_seconds": 8., "surface_gap_m": gap,
            "actual_closing_mps": actual, "frozen_model_closing_mps": model,
            "scope": "actual_gap_progress_and_actual_velocity; not_a_merge_permission"}
        if elapsed < 8.:
            return False
        if job.get("terminal_bias_recoveries", 0) >= 1:
            self._start_dock_rollback(job, "DOCK_TERMINAL_VELOCITY_MODEL_UNRESOLVED")
            return True
        diagnosis = copy.deepcopy(job["terminal_stall_watchdog"])
        job.update(terminal_bias_recoveries=1, terminal_bias_recovery_active=True,
            terminal_approach_active=False, terminal_approach={}, preinsertion_bias_locked=False,
            preinsertion_bias_settle={}, preinsertion_ready=False, preinsertion_active=False,
            rear_ready=False, rear_stage="retreat", rear_settled=0., settled=0.,
            previous_drive_commands={}, previous_drive_guarded=False,
            docking_integral={"A": [0., 0.], "B": [0., 0.]})
        self._emit("dock_terminal_model_recovery_started", job_id=job["id"], attempt=1, maximum_attempts=1,
            recovery="existing_physical_withdraw_to_087_restaging_then_actual_neutral_estimation",
            diagnosis=diagnosis, preserved_drive_bias=copy.deepcopy(job["drive_bias"]), bias_value_assigned=False,
            original_guards_unchanged=True)
        return True

    def _dock_preinsertion(self, job: dict, dt: float) -> dict[str, list[float]] | None:
        """Align before the native coarse latch envelopes can make contact.

        At a 14--16 cm visible gap the rear holds/withdraws longitudinally and
        follows A's actual axis. Closing resumes only after a measured coaxial
        dwell. The original insertion filter and final merge gates are intact.
        """
        alignment, p = self._dock_alignment, self.parameters
        if not job.get("preinsertion_active"):
            job.update(preinsertion_active=True, preinsertion_started=self.time,
                       preinsertion_settled=0., preinsertion_lateral_stall=0.,
                       preinsertion_bias_settle={}, preinsertion_bias_locked=False,
                       preinsertion_gap=min(.16, max(.14, alignment["surface_gap"])))
            job["docking_integral"]["B"] = [0., 0.]
            self._emit("dock_preinsertion_alignment_started", job_id=job["id"],
                       hold_surface_gap_m=job["preinsertion_gap"],
                       measured=copy.deepcopy(alignment), closing_authorized=False)
        job["phase"] = "aligning_before_insertion"
        yaw_limit = min(.025, p["dock_yaw_tolerance"]*.5)
        rate_limit = min(.05, p["dock_settle_yaw_rate"]*.5)
        lateral_limit = p["dock_lateral_tolerance"]
        vertical_limit = min(.015, p["dock_vertical_tolerance"])
        tilt_limit = min(.08, p["dock_tilt_tolerance"])
        angular_ready = (abs(alignment["yaw_error"]) <= yaw_limit
                         and alignment["max_yaw_rate"] <= rate_limit)
        lateral_ready = abs(alignment["lateral_error"]) <= lateral_limit
        posture_ready = (abs(alignment["vertical_error"]) <= vertical_limit
                         and abs(alignment["roll_error"]) <= tilt_limit
                         and abs(alignment["pitch_error"]) <= tilt_limit)
        posture = self._measured.get("B", {}).get("docking_posture", {})
        calibration_complete = (p["dock_posture_mode"] != "calibration"
                                or (posture.get("calibration_finished") is True and posture.get("zero") is True))
        settled = (angular_ready and lateral_ready and posture_ready and calibration_complete
                   and alignment["max_speed"] <= p["dock_settle_speed"]
                   and alignment["relative_speed"] <= p["dock_relative_speed"])
        bias_settled = self._dock_free_space_bias_settle(job, dt, settled)
        job["preinsertion_settled"] = job["preinsertion_settled"]+dt if settled else 0.
        job["preinsertion_lateral_stall"] = (job["preinsertion_lateral_stall"]+dt
            if angular_ready and not lateral_ready else 0.)
        if job["preinsertion_settled"] >= p["settle_duration"] and bias_settled:
            job.update(preinsertion_ready=True, preinsertion_active=False, preinsertion_bias_locked=True,
                       terminal_bias_recovery_active=False)
            job["docking_integral"]["B"] = [0., 0.]
            self._emit("dock_preinsertion_alignment_verified", job_id=job["id"],
                       measured=copy.deepcopy(alignment),
                       actual_neutral_estimation=copy.deepcopy(job["preinsertion_bias_settle"]),
                       frozen_drive_bias=copy.deepcopy(job["drive_bias"]),
                       limits={"lateral_m": lateral_limit, "vertical_m": vertical_limit,
                               "tilt_rad": tilt_limit, "yaw_rad": yaw_limit, "yaw_rate_rad_s": rate_limit},
                       closing_authorized=True)
            return None
        if job["preinsertion_lateral_stall"] >= p["settle_duration"]:
            attempts = job.get("preinsertion_restages", 0)
            if attempts >= 2:
                self._start_dock_rollback(job, "DOCK_COAXIAL_ALIGNMENT_UNRESOLVED")
                return self._dock_rollback(job, dt)
            job.update(preinsertion_restages=attempts+1, preinsertion_ready=False,
                       preinsertion_active=False, preinsertion_bias_locked=False,
                       rear_ready=False, rear_stage="retreat", rear_settled=0.,
                       docking_integral={"A": [0., 0.], "B": [0., 0.]})
            self._emit("dock_preinsertion_restage_started", job_id=job["id"], attempt=attempts+1,
                       lateral_error_m=alignment["lateral_error"], maximum_attempts=2,
                       action="physical_withdrawal_then_observed_approach_line")
            yaw_error = _wrap(self._measured["A"]["pose"][2]-self._measured["B"]["pose"][2])
            return self._dock_bias_commands(job, {
                "A": self._dock_velocity(job, "A", job["anchor"], dt),
                "B": [-.10, 0., self._dock_yaw_velocity("B", yaw_error, .35)]}, dt)
        if self.time-job["preinsertion_started"] > 20.:
            reason = "DOCK_COAXIAL_ALIGNMENT_UNRESOLVED" if not settled else "DOCK_FREE_SPACE_BIAS_NOT_CONVERGED"
            job["diagnostic"]["preinsertion_bias_settle"] = copy.deepcopy(job["preinsertion_bias_settle"])
            self._start_dock_rollback(job, reason)
            return self._dock_rollback(job, dt)
        target = self.docking_geometry.target_pose_for_b(self._measured["A"],
                                                        surface_gap=job["preinsertion_gap"])
        commands = self._dock_bias_commands(job, {
            "A": self._dock_velocity(job, "A", job["anchor"], dt),
            "B": self._dock_velocity(job, "B", target, dt)}, dt)
        # Cancel relative closing after bias compensation. A raw negative wheel
        # command is often the physical stationary command of these policies.
        yaw_error = _wrap(self._measured["B"]["pose"][2]-self._measured["A"]["pose"][2])
        projection = max(.5, math.cos(yaw_error))
        anchor_velocity = commands["A"][0]+job["drive_bias"]["A"]
        rear_limit = anchor_velocity/projection-job["drive_bias"]["B"]
        commands["B"][0] = min(commands["B"][0], _clip(rear_limit, .20))
        return commands

    def _measure_docking(self) -> dict | None:
        if not all(self._healthy(actor) for actor in ("A", "B")):
            return None
        alignment = self.docking_geometry.measure(self._measured)
        speeds = [abs(self._measured[actor].get("speed", 0.0)) for actor in ("A", "B")]
        velocities = [self._measured[actor].get("linear_velocity") for actor in ("A", "B")]
        if all(isinstance(v, (list, tuple)) and len(v) >= 3
               and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v[:3]) for v in velocities):
            relative_speed = math.dist(velocities[0][:3], velocities[1][:3])
        else:
            relative_speed = sum(speeds)
        alignment.update(time=round(self.time, 6), max_speed=max(speeds), relative_speed=relative_speed,
                         max_yaw_rate=max(abs(self._measured[actor].get("yaw_rate", 0.0)) for actor in ("A", "B")))
        p = self.parameters
        alignment["geometry_ready"] = (
            -p["dock_surface_penetration_tolerance"] <= alignment["surface_gap"] <= p["dock_surface_gap_max"]
            and alignment["handoff_position_error"] <= p["dock_handoff_position_tolerance"]
            and alignment["handoff_orientation_error"] <= p["dock_handoff_orientation_tolerance"]
            and abs(alignment["lateral_error"]) <= p["dock_lateral_tolerance"]
            and abs(alignment["vertical_error"]) <= p["dock_vertical_tolerance"]
            and abs(alignment["yaw_error"]) <= p["dock_yaw_tolerance"]
            and abs(alignment["roll_error"]) <= p["dock_tilt_tolerance"]
            and abs(alignment["pitch_error"]) <= p["dock_tilt_tolerance"])
        alignment["stationary"] = (alignment["max_speed"] <= p["dock_settle_speed"]
                                   and relative_speed <= p["dock_relative_speed"]
                                   and alignment["max_yaw_rate"] <= p["dock_settle_yaw_rate"])
        alignment["ready"] = alignment["geometry_ready"] and alignment["stationary"]
        # Expose the failed predicates together with their measurements. This
        # is a diagnostic of the existing gates, not a different success gate.
        failed = []
        low, high = -p["dock_surface_penetration_tolerance"], p["dock_surface_gap_max"]
        if not low <= alignment["surface_gap"] <= high:
            failed.append({"predicate": "surface_gap", "measured": alignment["surface_gap"],
                           "allowed_range": [low, high], "unit": "m"})
        checks = (("lateral_alignment", "lateral_error", "dock_lateral_tolerance", "m"),
                  ("handoff_continuity", "handoff_position_error", "dock_handoff_position_tolerance", "m"),
                  ("handoff_orientation", "handoff_orientation_error", "dock_handoff_orientation_tolerance", "rad"),
                  ("vertical_alignment", "vertical_error", "dock_vertical_tolerance", "m"),
                  ("yaw_alignment", "yaw_error", "dock_yaw_tolerance", "rad"),
                  ("roll_alignment", "roll_error", "dock_tilt_tolerance", "rad"),
                  ("pitch_alignment", "pitch_error", "dock_tilt_tolerance", "rad"),
                  ("stationary_speed", "max_speed", "dock_settle_speed", "m/s"),
                  ("relative_speed", "relative_speed", "dock_relative_speed", "m/s"),
                  ("stationary_yaw_rate", "max_yaw_rate", "dock_settle_yaw_rate", "rad/s"))
        for predicate, field, parameter, unit in checks:
            if abs(alignment[field]) > p[parameter]:
                failed.append({"predicate": predicate, "measured": alignment[field],
                               "absolute_limit": p[parameter], "unit": unit})
        alignment["diagnostic"] = {
            "failed_predicates": failed,
            "command_axes": ["vx", "vy", "wz"],
            "direct_height_control": False, "direct_pitch_control": False,
            "recovery_options": ([{"action": "withdraw_and_reapproach", "actor": "B",
                                    "bounded_attempts_per_job": p["dock_vertical_recovery_attempts"],
                                    "success_guaranteed": False}]
                                 if any(item["predicate"] == "vertical_alignment" for item in failed) else []),
        }
        return alignment

    def _dock_rollback(self, job: dict, dt: float) -> dict[str, list[float]]:
        """Physically clear a failed latch before releasing its drift hold.

        The same dock job retains both resources and its measured policy-bias
        estimate. Dropping directly to ordinary idle control at millimetre
        clearance can send a wheel policy forward even with zero commands.
        This bounded rollback never accepts a latch or writes robot poses.
        """
        alignment = self._dock_alignment
        if self.time-job["rollback_started"] > 15.:
            self.fatal_error = "DOCK_ROLLBACK_FAILED"
            self._finish(job, "FAILED", self.fatal_error)
            return {}
        clear_distance = self.parameters["minimum_separation"]+.05
        if alignment["root_distance"] < clear_distance:
            job["rollback_settled"] = 0.
            yaw_error = _wrap(self._measured["A"]["pose"][2]-self._measured["B"]["pose"][2])
            rear = [-.10, 0., self._dock_yaw_velocity("B", yaw_error, .35)]
        else:
            if "rollback_hold" not in job:
                job["rollback_hold"] = list(self._measured["B"]["pose"])
                job["docking_integral"]["B"] = [0., 0.]
            rear = self._dock_velocity(job, "B", job["rollback_hold"], dt)
            settled = (not self._dock_trim_nonzero()
                       and alignment["max_speed"] <= self.parameters["dock_settle_speed"]
                       and alignment["max_yaw_rate"] <= self.parameters["dock_settle_yaw_rate"])
            job["rollback_settled"] = job["rollback_settled"]+dt if settled else 0.
            if job["rollback_settled"] >= self.parameters["settle_duration"]:
                self._emit("dock_rollback_completed", job_id=job["id"],
                           root_distance=alignment["root_distance"],
                           duration=self.time-job["rollback_started"])
                self._finish(job, job.get("posture_terminal_status", "FAILED"),
                             job.get("posture_terminal_reason", job["rollback_failure"]))
                return {}
        return self._dock_bias_commands(job, {
            "A": self._dock_velocity(job, "A", job["anchor"], dt), "B": rear}, dt)

    def _coarse_dock_posture_block(self) -> dict | None:
        """Classify a measured unfiltered interface blockage for recovery only.

        A coarse latch can physically touch before the visible-shell success
        distance. Reuse the unchanged backend insertion gate so that its
        unavoidable surface/handoff failure cannot starve the recovery timer.
        Missing contact/filter feedback never establishes this condition.
        """
        states, alignment, p = self._measured, self._dock_alignment, self.parameters
        contacts = [states[actor].get("cross_half_contact_active") for actor in ("A", "B")]
        if (not all(isinstance(value, bool) for value in contacts) or not any(contacts)
                or not all(states[actor].get("split_collision_filter_active") is False
                           and "interface_filter_phase" in states[actor]
                           and states[actor]["interface_filter_phase"] is None for actor in ("A", "B"))
                or not alignment["stationary"]
                or alignment["max_speed"] > min(.07, p["dock_settle_speed"])
                or alignment["relative_speed"] > min(.06, p["dock_relative_speed"])
                or alignment["max_yaw_rate"] > min(.10, p["dock_settle_yaw_rate"])
                or abs(alignment["yaw_error"]) > p["dock_yaw_tolerance"]
                or abs(alignment["lateral_error"]) > p["dock_lateral_tolerance"]):
            return None
        # CPU-safe pure guard; no PhysX reads, filter changes or state writes.
        from .isaac_motion import docking_insertion_check
        insertion = docking_insertion_check(states)
        rejected = set(insertion["rejected_checks"])
        if rejected and rejected <= {"vertical_error", "roll_error", "pitch_error"}:
            return insertion
        return None

    def _dock(self, job: dict, dt: float) -> dict[str, list[float]]:
        if job.get("rollback_failure"):
            return self._dock_rollback(job, dt)
        alignment = self._dock_alignment
        job["diagnostic"] = copy.deepcopy(alignment.get("diagnostic", {}))
        if self._dock_terminal_stall_recovery(job) and job.get("rollback_failure"):
            return self._dock_rollback(job, dt)
        # A stationary near-contact pair may have a pitch/height equilibrium
        # just outside the vertical gate. The available policy has no height
        # command. Permit one physical withdrawal/reapproach, never relax the
        # gate or edit measured robot state. Other alignment issues retain the
        # existing staging and guard behavior.
        failed = {item["predicate"] for item in job["diagnostic"].get("failed_predicates", [])}
        staged = (job["anchor_ready"] and job["rear_ready"]
                  and not job.get("vertical_recovery_active", False))
        vertical_failures = bool(failed) and failed <= {"vertical_alignment", "handoff_continuity"}
        coarse_block = self._coarse_dock_posture_block() if staged else None
        if coarse_block:
            job["diagnostic"]["coarse_interface_posture_block"] = {
                "backend_insertion_rejected_checks": coarse_block["rejected_checks"],
                "actual_unfiltered_cross_half_contact": True,
                "recovery_only_no_merge_authorization": True,
            }
        vertical_stall = staged and (coarse_block is not None or (
            vertical_failures and abs(alignment["vertical_error"]) > .004))
        previous_stall = job.get("vertical_stall_elapsed", 0.0)
        if vertical_stall:
            job["vertical_stall_elapsed"] = previous_stall + dt
        elif (staged and "stationary_yaw_rate" in failed
              and bool(failed - {"stationary_yaw_rate"})
              and failed <= {"vertical_alignment", "handoff_continuity", "stationary_yaw_rate"}
              and abs(alignment["vertical_error"]) > .004):
            # Physical replay found tiny recurring yaw-rate overshoots
            # (~0.106 versus the unchanged 0.1 rad/s gate) while the interfaces
            # stayed vertically blocked. Clearing all evidence on each pulse
            # prevented this watchdog from ever reaching its limit. Count
            # qualified time and subtract equally during yaw-rate excursions;
            # sustained rotation drains the evidence back to zero. Every
            # other geometric or translational failure still resets it.
            job["vertical_stall_elapsed"] = max(0.0, previous_stall - dt)
        else:
            job["vertical_stall_elapsed"] = 0.0
        # Withdrawal or terminal failure may only occur at a currently strict
        # stationary, otherwise-aligned observation. The success/merge gates
        # and all locomotion commands are independent of this watchdog.
        if vertical_stall and job["vertical_stall_elapsed"] >= self.parameters["dock_vertical_stall_seconds"]:
            if job.get("vertical_recoveries", 0) >= self.parameters["dock_vertical_recovery_attempts"]:
                self._start_dock_rollback(job, "DOCK_VERTICAL_ALIGNMENT_UNRESOLVED")
                return self._dock_rollback(job, dt)
            job.update(vertical_recoveries=job.get("vertical_recoveries", 0) + 1,
                       vertical_stall_elapsed=0.0, vertical_recovery_active=True,
                       rear_ready=False, rear_stage="retreat", rear_settled=0.0, settled=0.0,
                       previous_drive_commands={}, previous_drive_guarded=False,
                       preinsertion_ready=False, preinsertion_active=False, preinsertion_bias_locked=False,
                       docking_integral={"A": [0.0, 0.0], "B": [0.0, 0.0]})
            # Preserve free-space drift estimates to hold A while withdrawing
            # B; integrals and command history are reset, and contact remains
            # excluded from drift learning by _dock_bias_commands.
            self._emit("dock_recovery_started", job_id=job["id"], actor="B",
                       recovery="withdraw_and_reapproach", attempt=job["vertical_recoveries"],
                       diagnostic=copy.deepcopy(job["diagnostic"]))
        if not job["anchor_ready"]:
            a_state = self._measured["A"]
            anchor_yaw = job["anchor"][2]
            axial_error = ((a_state["pose"][0] - job["anchor"][0]) * math.cos(anchor_yaw)
                           + (a_state["pose"][1] - job["anchor"][1]) * math.sin(anchor_yaw))
            anchor_ready = (abs(axial_error) <= .08
                            and abs(_wrap(a_state["pose"][2] - job["anchor"][2])) <= .08
                            and abs(a_state.get("speed", 0.0)) <= .10)
            job["anchor_settled"] = job["anchor_settled"] + dt if anchor_ready else 0.0
            if job["anchor_settled"] >= self.parameters["settle_duration"]:
                job["anchor_ready"] = True
                job["anchor"] = list(a_state["pose"])
                job["docking_integral"]["A"] = [0.0, 0.0]
            else:
                job["phase"] = "staging_anchor"
                return self._dock_bias_commands(job,
                    {"A": self._dock_velocity(job, "A", job["anchor"], dt),
                     "B": self._dock_velocity(job, "B", job["rear_hold"], dt)}, dt)
        target_b = self.docking_geometry.target_pose_for_b(
            self._measured["A"], surface_gap=self.parameters["dock_surface_gap_target"])
        # A short-wheelbase locomotion policy may ignore lateral commands.
        # Reach a stand-off pose through actual forward/reverse driving first;
        # only then enter the straight, measured interface approach.
        if alignment["geometry_ready"] and not job.get("vertical_recovery_active", False):
            job["rear_ready"] = True
        root_gap = alignment["root_distance"]
        needs_retreat = (root_gap < .72 and (abs(alignment["lateral_error"]) > .03
                                           or abs(alignment["yaw_error"]) > .12))
        if needs_retreat:
            job.update(rear_ready=False, rear_stage="retreat", rear_settled=0.0,
                       preinsertion_ready=False, preinsertion_active=False, preinsertion_bias_locked=False)
        if job["rear_stage"] == "retreat" and root_gap >= .87:
            job["rear_stage"] = "translate"
        yaw_a = self._measured["A"]["pose"][2]
        stage_target = self.docking_geometry.target_pose_for_b(
            self._measured["A"], surface_gap=.90 - self.docking_geometry.contact_root_distance)
        if not job["rear_ready"]:
            job["settled"] = 0.0
            job["phase"] = ("recovering_vertical_alignment" if job.get("vertical_recovery_active", False)
                            else "retreating_to_align" if job["rear_stage"] == "retreat" else "staging_approach_line")
            if job["rear_stage"] == "retreat":
                rear_command = [-.10, 0.0, self._dock_yaw_velocity("B", _wrap(yaw_a - self._measured["B"]["pose"][2]), .35)]
            else:
                rear_command = self._dock_rear_staging(job, stage_target, dt)
            if job["rear_ready"] and job.get("vertical_recovery_active", False):
                job["vertical_recovery_active"] = False
                self._emit("dock_recovery_staged", job_id=job["id"], actor="B",
                           attempt=job["vertical_recoveries"], root_distance=root_gap)
            return self._dock_bias_commands(job,
                {"A": self._dock_velocity(job, "A", job["anchor"], dt), "B": rear_command}, dt)
        rear = self._measured["B"]["pose"]
        dx, dy = target_b[0] - rear[0], target_b[1] - rear[1]
        remaining = math.cos(yaw_a) * dx + math.sin(yaw_a) * dy
        lateral = -math.sin(yaw_a) * dx + math.cos(yaw_a) * dy
        # The coarse latch boxes touch ~72 mm before the visible shells meet.
        # A bearing controller kept ~0.1 rad yaw until remaining<60 mm, while
        # the insertion filter correctly required <=0.05 rad. Align first.
        if alignment["ready"] and not job.get("preinsertion_active"):
            job["preinsertion_ready"] = True
        if job.get("preinsertion_ready") and (
                abs(alignment["yaw_error"]) > self.parameters["dock_yaw_tolerance"]
                or abs(alignment["lateral_error"]) > self.parameters["dock_lateral_tolerance"]
                or abs(alignment["vertical_error"]) > min(.015, self.parameters["dock_vertical_tolerance"])
                or abs(alignment["roll_error"]) > min(.08, self.parameters["dock_tilt_tolerance"])
                or abs(alignment["pitch_error"]) > min(.08, self.parameters["dock_tilt_tolerance"])
                or alignment["max_yaw_rate"] > self.parameters["dock_settle_yaw_rate"]):
            job.update(preinsertion_ready=False, preinsertion_active=False, preinsertion_bias_locked=False)
        if not job.get("preinsertion_ready") and (alignment["surface_gap"] <= .16
                                                  or job.get("preinsertion_active")):
            prealignment = self._dock_preinsertion(job, dt)
            if prealignment is not None:
                return prealignment
        steering = (0. if job.get("preinsertion_ready") else
                    _clip(math.atan2(2.0 * lateral, max(.15, remaining)), .12))
        desired_yaw = _wrap(yaw_a + steering)
        target_b[2] = desired_yaw
        terminal = alignment["surface_gap"] <= .04
        if terminal:
            rear_command = self._dock_terminal_command(job, dt)
        else:
            job["terminal_approach_active"] = False
            rear_command = self._dock_velocity(job, "B", target_b, dt)
        commands = {"A": self._dock_velocity(job, "A", job["anchor"], dt), "B": rear_command}
        commands = self._dock_bias_commands(job, commands, dt)
        if terminal:
            # Smooth the terminal proposal inside the ORIGINAL separation
            # predictor's feasible set before that unchanged hard guard runs.
            # Effective velocity here is the guard's frozen-bias model; it is
            # not a claim about actual policy velocity or physical stopping.
            coherent = (abs(alignment["lateral_error"]) <= .05
                and abs(alignment["vertical_error"]) <= .04
                and abs(alignment["yaw_error"]) <= .15
                and abs(alignment["roll_error"]) <= .15
                and abs(alignment["pitch_error"]) <= .15)
            state = job["terminal_approach"]
            if coherent:
                projection = project_terminal_dock_commands(
                    poses={actor: [*self._measured[actor]["pose"][:2],
                                   self._measured[actor].get("z"), self._measured[actor]["pose"][2]]
                           for actor in ("A", "B")},
                    commands=commands, drive_bias=job["drive_bias"],
                    minimum_distance_m=self.docking_geometry.contact_root_distance
                        - self.parameters["dock_surface_penetration_tolerance"], horizon_s=.5)
                state["command_projection"] = projection
                if projection["valid"]:
                    commands = projection["projected_commands"]
                    # This projection only limits motion toward the peer.
                    # Freeze growth into that external limit; allow unwinding.
                    if projection["limited_positive_closing"] and state["velocity_error_mps"] > 0.:
                        state["velocity_integrator_next_mps"] = state["velocity_integrator_before_mps"]
                        state["external_antiwindup_active"] = True
            else:
                state["command_projection"] = {"valid": False,
                    "reason": "ORIGINAL_CLOSE_CONTACT_COHERENCE_NOT_SATISFIED",
                    "projected_commands": None, "execution_authorized": False}
            # Recorded frame velocity_commands remain the final actual output
            # after the original hard separation and authority guards.
            state["commands_before_original_separation_guard"] = copy.deepcopy(commands)
        if (not terminal and remaining <= .10 and abs(lateral) <= .03
                and abs(alignment["yaw_error"]) <= .12):
            # A position integral can remain positive after a long approach.
            # Bound *relative* closing speed before it reaches the separation
            # guard's 0.5 s prediction, rather than repeatedly asking that guard
            # to stop both bodies five centimetres short of the latch. Work in
            # the guard's effective (pre-bias) velocity convention, after the
            # actuator-command clamp, and project B onto A's current body axis.
            # A retains its anchor hold; B follows A plus a decreasing approach
            # speed. Negative remaining distance commands a gentle withdrawal.
            heading_projection = math.cos(_wrap(rear[2] - yaw_a))
            anchor_axial_velocity = commands["A"][0] + job["drive_bias"]["A"]
            closing_speed_limit = max(-.04, remaining)
            rear_command_limit = ((anchor_axial_velocity + closing_speed_limit) / heading_projection
                                  - job["drive_bias"]["B"])
            commands["B"][0] = min(commands["B"][0], _clip(rear_command_limit, .20))
        measured_terminal_stop = (terminal and job["terminal_approach"]["measured_stop_passed"])
        if alignment["ready"] and measured_terminal_stop:
            job["phase"] = "locking"
            job["settled"] += dt
        else:
            job["phase"] = "approaching_ports"
            job["settled"] = 0.0
        job["progress"] = min(1.0, job["settled"] / max(job["duration"], 1e-9))
        if job["settled"] >= job["duration"]:
            failed = self._dock_failures > 0 or self._rng.random() < self.parameters["dock_failure_probability"]
            self._dock_failures = max(0, self._dock_failures - 1)
            self._close_pair_hold = True
            if failed:
                self._finish(job, "FAILED", "LOCK_NOT_CONFIRMED")
            else:
                self._request_transition(job, "COMBINED")
        return commands

    def _velocity(self, actor: str, target: list[float], limit: float | None = None, *, dock: bool = False) -> list[float]:
        x, y, yaw = self._measured[actor]["pose"]
        dx, dy = target[0] - x, target[1] - y
        distance = math.hypot(dx, dy)
        limit = limit or self.parameters["combined_speed" if actor == "AB" else "split_speed"]
        if distance > .40:
            error = _wrap(math.atan2(dy, dx) - yaw)
            vx = min(limit, .7 * distance) * max(0.0, math.cos(error))
            # Turn on the spot before moving into a substantially different
            # direction; do not drive broad arcs through adjacent obstacles.
            if abs(error) > .65:
                vx = 0.0
            return [vx, 0.0, _clip(1.2 * error, .55)]
        return self._station_velocity(actor, target, limit=min(limit, .22))

    def _waypoint_clearance(self) -> float:
        # Leave arrival-error room for both robots in addition to the unchanged
        # physical separation bound. This is a scheduling buffer, not a change
        # to collision acceptance or a claim about arbitrary braking dynamics.
        return self.parameters["minimum_separation"] + 2 * self.parameters["position_tolerance"]

    def _same_navigation_level(self, first, second) -> bool:
        return abs(self.support_map.height_at(first) - self.support_map.height_at(second)) < self.parameters["maximum_arrival_clearance"]

    def _refresh_waypoint_reservations(self) -> None:
        for key, reservation in list(self._waypoint_reservations.items()):
            actor = reservation["actor"]
            if (not self.robots[actor]["active"] or reservation["arrived"]
                    or reservation["job_id"] not in self.jobs):
                # _waypoint_conflict checks current physical occupancy first,
                # including an idle/cancelled robot still at the junction.
                # Only a robot approaching a future node needs a reservation.
                del self._waypoint_reservations[key]

    def _waypoint_conflict(self, actor: str, target) -> str | None:
        clearance = self._waypoint_clearance()
        for other, robot in self.robots.items():
            if (other != actor and robot["active"] and self._same_navigation_level(target, robot["pose"])
                    and math.dist(target[:2], robot["pose"][:2]) < clearance):
                return f"WAYPOINT_OCCUPIED:{other}"
        for reservation in self._waypoint_reservations.values():
            if (not reservation["arrived"] and reservation["job_id"] in self.jobs
                    and reservation["actor"] != actor and self._same_navigation_level(target, reservation["pose"])
                    and math.dist(target[:2], reservation["pose"][:2]) < clearance):
                return f"WAYPOINT_RESERVED:{reservation['actor']}"
        return None

    def _navigation_wait(self, job: dict, reason: str) -> list[float]:
        actor = job["actor"]
        if not job.get("traffic_hold_pose"):
            # Freeze the measured stopping point once. Replacing it every tick
            # would silently permit drift; returning to an old logical node
            # could instead reverse into another robot.
            job["traffic_hold_pose"] = list(self._measured[actor]["pose"])
        if job.get("traffic_wait_reason") != reason:
            self._emit("navigation_yield", job_id=job["id"], actor=actor, reason=reason,
                       hold_pose=list(job["traffic_hold_pose"]))
        job.update(waiting=True, traffic_wait_reason=reason)
        return self._station_velocity(actor, job["traffic_hold_pose"])

    def _navigate(self, job: dict, dt: float) -> list[float]:
        actor, path, index = job["actor"], job["path"], job["index"]
        recovery = job.get("recovery")
        target_node = recovery["origin"] if recovery else path[index]
        target_pose = self.pose_for(target_node, actor)
        key = recovery["edge"] if recovery else edge_key(path[index - 1], target_node) if index else None
        if key:
            # A closure forbids starting a route, but a stranded robot may
            # retreat along its already occupied corridor to clear it safely.
            if self._edges[key].get("blocked") and not recovery:
                self._finish(job, "FAILED", "ROUTE_BLOCKED")
                return [0.0, 0.0, 0.0]
            occupied_by_other = any(other != actor and occupied["edge"] == key
                                    for other, occupied in self._occupied_edges.items())
            if self._corridors.get(key, job["id"]) != job["id"] or occupied_by_other:
                return self._navigation_wait(job, "CORRIDOR_RESERVED")
            # Reserve before movement starts. Edge locks alone do not protect
            # two different branches converging on the same physical node.
            # Already admitted movement retains its reservation, so a follower
            # cannot steal the junction while its leader is approaching it.
            reservation_key = (actor, target_node)
            if reservation_key not in self._waypoint_reservations:
                conflict = self._waypoint_conflict(actor, target_pose)
                if conflict:
                    return self._navigation_wait(job, conflict)
                self._waypoint_reservations[reservation_key] = {
                    "actor": actor, "job_id": job["id"], "pose": list(target_pose), "arrived": False}
            self._corridors[key] = job["id"]
            self._occupied_edges.setdefault(actor, {"edge": key, "origin": path[index - 1], "destination": target_node})
        if job.get("traffic_wait_reason"):
            self._emit("navigation_resumed", job_id=job["id"], actor=actor,
                       waited_for=job.pop("traffic_wait_reason"))
            job.pop("traffic_hold_pose", None)
        job["waiting"] = False
        job["settled"] = job["settled"] + dt if self._at(actor, target_pose) else 0.0
        job["progress"] = min(.99, max(0, index - 1) / max(1, len(path) - 1))
        if job["settled"] >= self.parameters["settle_duration"]:
            self.robots[actor]["node"] = target_node
            self._hold_targets[actor] = list(target_pose)
            if key:
                self._corridors.pop(key, None)
                self._occupied_edges.pop(actor, None)
                self._waypoint_reservations[(actor, target_node)]["arrived"] = True
            job["settled"] = 0.0
            if recovery:
                job["recovery"] = None
                job["phase"] = "navigating"
                return self._station_velocity(actor, target_pose)
            if index == len(path) - 1:
                self._finish(job, "SUCCEEDED", "ARRIVED_MEASURED")
                return self._station_velocity(actor, target_pose)
            job["index"] += 1
            return self._station_velocity(actor, target_pose)
        return self._velocity(actor, target_pose)

    def _request_transition(self, job: dict, mode: str) -> None:
        node = job["node"]
        poses = ({"AB": self.docking_geometry.combined_pose(self._measured)} if mode == "COMBINED"
                 else self.docking_geometry.split_poses_from_combined(self._measured["AB"]))
        self._pending_transition = {"mode": mode, "poses": poses, "node": node, "job_id": job["id"]}
        self._pending_transition.update(command_id=job.get("command_id"), transaction_id=job.get("transaction_id"))
        if mode == "COMBINED":
            alignment = self._measure_docking()
            if not alignment or not alignment["ready"]:
                self._pending_transition = None
                raise RuntimeError("A COMBINED transition requires measured near-contact alignment")
            self._pending_transition["dock_alignment"] = copy.deepcopy(alignment)
            self._dock_transition_measurements.append(copy.deepcopy(alignment))
        else:
            initial = {"time": self.time, "combined_state": copy.deepcopy(self._measured["AB"]),
                       "poses": copy.deepcopy(poses)}
            job["split_initial_measurement"] = initial
            self._pending_transition["split_initial_measurement"] = copy.deepcopy(initial)
            self._split_transition_measurements.append(copy.deepcopy(initial))
        self._transition_delivered = False
        self.topology_state.requested()
        job["phase"] = "awaiting_backend_confirmation"
        self._emit("transition_requested", mode=mode, node=node, job_id=job["id"], poses=copy.deepcopy(poses),
                   dock_alignment=copy.deepcopy(self._dock_alignment) if mode == "COMBINED" else None)

    def take_transition(self) -> dict | None:
        if self._pending_transition is None or self._transition_delivered:
            return None
        self._transition_delivered = True
        return copy.deepcopy(self._pending_transition)

    def fail_transition(self, reason: str) -> None:
        """Fail closed after a backend error or an unknown replacement outcome.

        A request is never re-issued automatically. A backend may already have
        changed physical state, so this cannot safely restore the previous mode.
        """
        transition = self._pending_transition
        if transition is None:
            raise RuntimeError("No backend transition is pending")
        self.fatal_error = "TRANSITION_RECOVERY_REQUIRED"
        job = self.jobs[transition["job_id"]]
        self._emit("transition_recovery_required", reason=str(reason),
                   transaction_id=transition.get("transaction_id"), command_id=transition.get("command_id"))
        self._finish(job, "FAILED", "TRANSITION_RECOVERY_REQUIRED")
        self._pending_transition = None
        self._transition_delivered = False

    def confirm_transition(self, states: dict[str, dict]) -> None:
        transition = self._pending_transition
        if transition is None:
            raise RuntimeError("No model transition is awaiting confirmation")
        for actor, target in transition["poses"].items():
            state = states.get(actor, {})
            pose = state.get("pose", [])
            target_pose = target["pose"] if isinstance(target, dict) else target
            pose_tolerance = .002 if transition["mode"] == "SPLIT" else self.parameters["position_tolerance"]
            angle_tolerance = .002 if transition["mode"] == "SPLIT" else self.parameters["yaw_tolerance"]
            height_tolerance = .002 if transition["mode"] == "SPLIT" else .03
            if (len(pose) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in pose)
                    or math.dist(pose[:2], target_pose[:2]) > pose_tolerance
                    or abs(_wrap(pose[2] - target_pose[2])) > angle_tolerance
                    or (isinstance(target, dict) and abs(state.get("z", math.inf) - target["z"]) > height_tolerance)):
                raise ValueError(f"Backend transition pose for {actor} does not match request")
        # Replacement displacement is not counted as locomotion distance.
        previous_measured = self._measured
        self._measured = copy.deepcopy(states)
        for actor in transition["poses"]:
            if not self._healthy(actor):
                self._measured = previous_measured
                raise ValueError(f"Backend transition state for {actor} is unstable")
        physical_mode = transition["mode"]
        self.mode = "SPLITTING" if physical_mode == "SPLIT" else physical_mode
        self.epoch += 1
        self.topology_state.confirmed(physical_mode, self.time)
        self.execution_ledger.revoke("PHYSICAL_TRANSITION_CONFIRMED", now=self.time,
                                     preserve_job=transition["job_id"], epoch=self.epoch)
        for actor, robot in self.robots.items():
            robot["active"] = actor == "AB" if physical_mode == "COMBINED" else actor in ("A", "B")
            if robot["active"]:
                robot.update(node=transition["node"], pose=list(states[actor]["pose"]), measured=True)
                self._hold_targets[actor] = list(states[actor]["pose"])
        self._close_pair_hold = False
        job = self.jobs[transition["job_id"]]
        self._pending_transition = None
        self._transition_delivered = False
        self._emit("transition_confirmed", mode=physical_mode, mission_mode=self.mode, epoch=self.epoch,
                   command_id=transition.get("command_id"), transaction_id=transition.get("transaction_id"))
        if physical_mode == "SPLIT":
            # The model activation is an in-place unlock. A/B still belong to
            # this atomic skill until measured movement establishes clearance.
            origin = job["split_initial_measurement"]["combined_state"]["pose"]
            cx, cy, yaw = origin
            half = .5 * self.parameters["split_clearance_distance"]
            job.update(separation_started=True, phase="separating", settled=0.0, progress=0.0,
                       separation_origin=list(origin), separation_started_at=self.time,
                       separation_targets={actor: [cx + sign * half * math.cos(yaw),
                                                   cy + sign * half * math.sin(yaw), yaw]
                                           for actor, sign in (("A", 1), ("B", -1))})
            self._dock_alignment = self._measure_docking()
            job.update(initial_root_distance=self._dock_alignment["root_distance"],
                       max_root_distance=self._dock_alignment["root_distance"],
                       progress_checkpoint_distance=self._dock_alignment["root_distance"],
                       last_separation_progress_at=self.time)
            self._emit("split_separation_started", job_id=job["id"],
                       alignment=copy.deepcopy(self._dock_alignment), targets=copy.deepcopy(job["separation_targets"]))
        else:
            self._finish(job, "SUCCEEDED", "MODEL_TRANSITION_CONFIRMED")
        self.assert_invariants()

    def _split(self, job: dict, dt: float) -> dict[str, list[float]]:
        if not job.get("separation_started"):
            target = self.pose_for(job["node"], "AB")
            pose = self._measured["AB"]["pose"]
            commands = {"AB": self._station_velocity("AB", target)}
            if (math.dist(pose[:2], target[:2]) > self.parameters["stationary_failure_distance"]
                    or abs(_wrap(pose[2] - target[2])) > self.parameters["stationary_failure_yaw"]):
                self._finish(job, "FAILED", "MOVED_DURING_STATIONARY_SKILL")
                return commands
            measured = self._measured["AB"]
            ready = (self._at("AB", target)
                     and abs(measured.get("speed", 0.0)) <= self.parameters["split_settle_speed"]
                     and abs(measured.get("yaw_rate", 0.0)) <= self.parameters["split_settle_yaw_rate"])
            job["settled"] = job["settled"] + dt if ready else 0.0
            job["progress"] = min(1.0, job["settled"] / max(job["duration"], 1e-9))
            if job["settled"] >= job["duration"]:
                self._request_transition(job, "SPLIT")
            return commands
        separation = self._dock_alignment["root_distance"]
        job["max_root_distance"] = max(job["max_root_distance"], separation)
        if separation >= job["progress_checkpoint_distance"] + self.parameters["split_progress_distance"]:
            job["last_separation_progress_at"] = self.time
            job["progress_checkpoint_distance"] = separation
        if (separation < self.parameters["minimum_separation"]
                and self.time - job["last_separation_progress_at"] >= self.parameters["split_stall_timeout"]):
            self._emit("split_separation_stalled", job_id=job["id"], root_distance=separation,
                       initial_root_distance=job["initial_root_distance"], max_root_distance=job["max_root_distance"],
                       last_progress_at=job["last_separation_progress_at"])
            self.fatal_error = "SEPARATION_STALLED"
            self._finish(job, "FAILED", "SEPARATION_STALLED")
            return {actor: [0.0, 0.0, 0.0] for actor in ("A", "B")}
        targets = job["separation_targets"]
        commands = {actor: self._dock_velocity(job, actor, targets[actor], dt) for actor in ("A", "B")}
        # Until ordinary clearance is established, only outward translation is
        # authorized. Turning toward unrelated map bays would sweep the bodies
        # into each other while their latches are still interleaved.
        if self._dock_alignment["root_distance"] < self.parameters["minimum_separation"]:
            commands["A"][0] = max(0.0, commands["A"][0])
            commands["B"][0] = min(0.0, commands["B"][0])
        commands = self._dock_bias_commands(job, commands, dt)
        ready = self._dock_alignment["root_distance"] >= self.parameters["minimum_separation"]
        for actor in ("A", "B"):
            measured = self._measured[actor]
            ready = (ready and math.dist(measured["pose"][:2], targets[actor][:2]) <= self.parameters["split_position_tolerance"]
                     and abs(_wrap(measured["pose"][2] - targets[actor][2])) <= self.parameters["split_alignment_tolerance"]
                     and measured.get("speed", 0.0) <= self.parameters["split_settle_speed"]
                     and abs(measured.get("yaw_rate", 0.0)) <= self.parameters["split_settle_yaw_rate"]
                     and not measured.get("split_collision_filter_active", False))
        job["settled"] = job["settled"] + dt if ready else 0.0
        job["phase"] = "separation_settling" if ready else "separating"
        initial = self.docking_geometry.combined_root_distance
        job["progress"] = min(.99, max(0.0, (self._dock_alignment["root_distance"] - initial)
                                      / (self.parameters["split_clearance_distance"] - initial)))
        if job["settled"] >= self.parameters["settle_duration"]:
            measurement = {"time": self.time, "alignment": copy.deepcopy(self._dock_alignment),
                           "states": {actor: copy.deepcopy(self._measured[actor]) for actor in ("A", "B")},
                           "targets": copy.deepcopy(targets),
                           "initial_root_distance": job["initial_root_distance"], "max_root_distance": job["max_root_distance"],
                           "last_progress_at": job["last_separation_progress_at"],
                           "separation_seconds": self.time - job["separation_started_at"]}
            self._split_separation_measurements.append(measurement)
            for actor in ("A", "B"):
                self._hold_targets[actor] = list(self._measured[actor]["pose"])
            self._emit("split_separation_completed", job_id=job["id"], measurement=measurement)
            self._finish(job, "SUCCEEDED", "SEPARATION_MEASURED")
        return commands

    def update(self, states: dict[str, dict], dt: float) -> dict[str, list[float]]:
        if not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative (zero ingests initial feedback)")
        self._mode_seconds[self.mode] += dt
        self.time = round(self.time + dt, 10)
        self._release_events()
        old_states = self._measured
        self._measured = copy.deepcopy(states)
        active = [actor for actor, robot in self.robots.items() if robot["active"]]
        ab_control = getattr(self, "_ab_stationary_site_control", {})
        if (self.mode != "COMBINED" or "AB" not in active
                or ab_control.get("scope", [None, None, None])[1:3]
                   != [self.epoch, self.authority_generation]):
            self._ab_stationary_site_control = {}
        if hasattr(self, "_scan_stop_holds"):
            self._scan_stop_holds = {actor: stop for actor, stop in self._scan_stop_holds.items()
                if actor in active and stop["epoch"] == self.epoch and stop["generation"] == self.authority_generation}
        if hasattr(self, "_wheel_navigation_stop_holds"):
            self._wheel_navigation_stop_holds = {actor: stop for actor, stop in self._wheel_navigation_stop_holds.items()
                if actor in active and stop["epoch"] == self.epoch and stop["generation"] == self.authority_generation}
        commands = {actor: [0.0, 0.0, 0.0] for actor in active}
        for actor in active:
            if not self._healthy(actor):
                self.robots[actor]["measured"] = False
                self.fatal_error = f"{actor}: ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE"
                continue
            state = states[actor]
            if (actor in old_states and len(old_states[actor].get("pose", [])) == 3
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in old_states[actor]["pose"])):
                self._distance[actor] += math.dist(old_states[actor]["pose"][:2], state["pose"][:2])
            self.robots[actor].update(pose=list(state["pose"]), measured=True, z=state.get("z"), speed=state.get("speed", 0.0))
            self._hold_targets.setdefault(actor, list(state["pose"]))
        self._refresh_waypoint_reservations()
        # A backend replacement is acknowledged synchronously by the host. Never
        # dispatch further movement or auto-complete while it is outstanding.
        if self._pending_transition:
            self._scan_stop_holds = {}
            self._wheel_navigation_stop_holds = {}
            self._ab_stationary_site_control = {}
            return self._capture_velocity_authority(commands)
        if self.fatal_error:
            self._scan_stop_holds = {}
            self._wheel_navigation_stop_holds = {}
            self._ab_stationary_site_control = {}
            for job in list(self.jobs.values()):
                self._finish(job, "FAILED", "ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE")
            return self._capture_velocity_authority(commands)
        if self.robots["A"]["active"] and self.robots["B"]["active"]:
            self._dock_alignment = self._measure_docking()
        # Check current separation before a skill can issue a model transition.
        self._guard_separation(commands)
        if self.fatal_error:
            self._scan_stop_holds = {}
            self._wheel_navigation_stop_holds = {}
            return self._capture_velocity_authority(commands)
        for job in list(self.jobs.values()):
            # Ownership starts before a skill can finish in this same update.
            # Save only a valid ordinary navigation's recent neutral scalar,
            # then discard idle targets while the new owner still exists.
            # Waiting until the final idle loop would retain a stale anchor if
            # the skill immediately failed/completed and released its resource.
            if self.execution_ledger.reason(job["id"], epoch=self.epoch, now=self.time,
                                            phase=job.get("phase")) is None:
                self._prime_wheel_navigation_neutral(job)
            if (job.get("actor") == "AB" and not job.get("exploration_scan")):
                # Navigation/reconfiguration owns actual motion now. Its next
                # stationary site must not inherit the old scan's XY PI.
                self._ab_stationary_site_control = {}
                getattr(self, "_scan_stop_holds", {}).pop("AB", None)
            for resource in job["resources"]:
                if resource in ("A", "B") and self._resources.get(resource) == job["id"]:
                    getattr(self, "_wheel_navigation_stop_holds", {}).pop(resource, None)
                    getattr(self, "_scan_stop_holds", {}).pop(resource, None)
            job["elapsed"] += dt
            actors = ["A", "B"] if job["skill"] == "dock" or job.get("separation_started") else [job["actor"]]
            if not all(self._healthy(actor) for actor in actors):
                self._finish(job, "FAILED", "ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE")
                continue
            if self.time - job["started"] >= job["timeout"] and not job.get("posture_cleanup"):
                self._finish(job, "TIMEOUT", "TIMEOUT")
                if not self._dock_posture_cleanup_authorized(job):
                    continue
            self._grant_motion_recovery(job)
            authority_error = self.execution_ledger.reason(job["id"], epoch=self.epoch, now=self.time,
                                                           phase=job.get("phase"))
            if authority_error and not self._dock_posture_cleanup_authorized(job):
                self._finish(job, "FAILED", authority_error)
                if job["id"] not in self.jobs or not self._grant_motion_recovery(job):
                    continue
            if job["skill"] == "navigate":
                commands[job["actor"]] = self._navigate(job, dt)
            elif job["skill"] == "run_motion_skill":
                commands[job["actor"]] = self._motion_skill_update(job, dt)
            elif job["skill"] == "dock":
                commands.update(self._dock(job, dt))
            elif job["skill"] == "split":
                commands.update(self._split(job, dt))
            else:
                actor = job["actor"]
                target = job.get("stationary_pose", self.pose_for(job["node"], actor))
                guard_reason = self._stationary_skill_guard(job, target)
                if guard_reason:
                    if job.get("exploration_scan") and actor in ("A", "B", "AB"):
                        # End the +60 degree yaw target. _finish transfers only
                        # the bounded neutral correction into an idle stop.
                        self._hold_targets[actor] = list(self._measured[actor]["pose"])
                    self._finish(job, "FAILED", guard_reason)
                    # AB's idle pass below applies measured braking under the
                    # unchanged failed site guard; never pursue the old point.
                    commands[actor] = ([0., 0., 0.] if actor == "AB" and job.get("exploration_scan")
                                       else self._station_velocity(actor, self._hold_targets[actor]))
                    continue
                pose = self._measured[actor]["pose"]
                if job.get("exploration_scan") and actor in ("A", "B", "AB"):
                    commands[actor] = (self._ab_stationary_velocity(job, dt) if actor == "AB"
                                       else self._scan_fixed_anchor_velocity(job, dt))
                    if not job["scan_fixed_anchor_control"]["velocity_feedback_valid"]:
                        job["settled"] = 0.
                        if actor == "AB":
                            self._finish(job, "FAILED", job["scan_fixed_anchor_control"].get(
                                "failure_reason", "AB_SCAN_REQUIRES_FINITE_ACTUAL_ROOT_VELOCITY"))
                        continue
                    scan_failure = job["scan_fixed_anchor_control"].get("failure_reason")
                    if scan_failure:
                        self._hold_targets[actor] = list(pose)
                        self._finish(job, "FAILED", scan_failure)
                        # Only the current forward neutral may transfer to
                        # idle stop. The unfinished scan yaw and its I do not.
                        commands[actor] = ([*commands[actor][:2], 0.] if actor == "AB"
                                           else [commands[actor][0], 0., 0.])
                        continue
                else:
                    commands[actor] = self._station_velocity(actor, target)
                if (math.dist(pose[:2], target[:2]) > self.parameters["stationary_failure_distance"]
                        or abs(_wrap(pose[2] - target[2])) > self.parameters["stationary_failure_yaw"]):
                    self._finish(job, "FAILED", "MOVED_DURING_STATIONARY_SKILL")
                    continue
                job["settled"] = job["settled"] + dt if self._at(actor, target) else 0.0
                job["progress"] = min(1.0, job["settled"] / max(job["duration"], 1e-9))
                if job["settled"] >= job["duration"]:
                    self._finish(job, "SUCCEEDED", "INSPECTION_COMPLETED")
        # Keep idle robots at their most recent measured stop/accepted goal.
        # A partner can spend many seconds waiting for rendezvous or an LLM call;
        # zero policy commands alone do not guarantee that it remains stationary.
        for actor in active:
            busy = "A" in self._resources if actor == "AB" else actor in self._resources
            stop = getattr(self, "_scan_stop_holds", {}).get(actor)
            if stop and (busy or stop["epoch"] != self.epoch or stop["generation"] != self.authority_generation):
                self._scan_stop_holds.pop(actor, None)
                stop = None
            navigation_stop = getattr(self, "_wheel_navigation_stop_holds", {}).get(actor)
            if navigation_stop and (busy or self.mode != "SPLIT"
                    or navigation_stop["epoch"] != self.epoch
                    or navigation_stop["generation"] != self.authority_generation):
                self._wheel_navigation_stop_holds.pop(actor, None)
                navigation_stop = None
            if (not busy and not navigation_stop and not stop and actor in ("A", "B")
                    and self.mode == "SPLIT" and not self.fatal_error and not self._pending_transition
                    and hasattr(self, "shared_map") and self._healthy(actor)):
                # A wheel half may wait without ever having owned navigation.
                # Establish one actual idle anchor; never move it each tick or
                # inherit an earlier epoch's target/PI/authorization.
                pose = list(self._measured[actor]["pose"])
                navigation_stop = {"id": f"idle_stop:{actor}:{self.epoch}:{self.authority_generation}",
                    "actor": actor, "navigation_idle_stop": True, "stationary_pose": pose,
                    "epoch": self.epoch, "generation": self.authority_generation,
                    "authority": "existing_idle_station_keep_only", "created_at": self.time,
                    "source_kind": "actual_idle_entry_without_navigation"}
                if not hasattr(self, "_wheel_navigation_stop_holds"):
                    self._wheel_navigation_stop_holds = {}
                self._wheel_navigation_stop_holds[actor] = navigation_stop
                self._hold_targets[actor] = list(pose)
            if (not busy and not stop and actor == "AB" and self.mode == "COMBINED"
                    and not self.fatal_error and not self._pending_transition
                    and hasattr(self, "shared_map") and self._healthy(actor)):
                # The actual idle-entry pose is a single fixed site, not a
                # freshly moved origin every tick. It grants no navigation.
                pose = list(self._measured[actor]["pose"])
                stop = {"id": f"idle_stop:AB:{self.epoch}:{self.authority_generation}",
                    "actor": "AB", "scan_idle_stop": True, "scan_origin_pose": pose,
                    "stationary_pose": list(pose), "epoch": self.epoch,
                    "generation": self.authority_generation,
                    "authority": "existing_idle_station_keep_only", "created_at": self.time,
                    "source_kind": "actual_idle_entry_without_navigation"}
                if not hasattr(self, "_scan_stop_holds"):
                    self._scan_stop_holds = {}
                self._scan_stop_holds[actor] = stop
                self._hold_targets[actor] = list(pose)
            if not busy and not self.fatal_error:
                commands[actor] = (self._wheel_navigation_hold_velocity(navigation_stop,
                                      navigation_stop["stationary_pose"], dt, activity="navigation_idle_stop")
                                   if navigation_stop else
                                   self._ab_stationary_velocity(stop, dt) if stop and actor == "AB" else
                                   self._scan_fixed_anchor_velocity(stop, dt) if stop else
                                   self._station_velocity(actor, self._hold_targets[actor]))
        dock_job = next((job for job in self.jobs.values() if job["skill"] == "dock"), None)
        proposed_dock_commands = {actor: list(commands[actor]) for actor in ("A", "B")} if dock_job else {}
        self._guard_separation(commands)
        for job in self.jobs.values():
            control = job.get("entry_control")
            if control and job["actor"] in commands:
                # Store the actual final command after all traffic guards.
                control["bias_state"]["previous_drive_commands"][job["actor"]] = list(commands[job["actor"]])
        if dock_job and dock_job["id"] in self.jobs:
            dock_job["previous_drive_guarded"] = any(
                commands[actor] != proposed_dock_commands[actor] for actor in ("A", "B"))
            dock_job["previous_drive_commands"] = {actor: list(commands[actor]) for actor in ("A", "B")}
        self.assert_invariants()
        self._capture_velocity_authority(commands)
        return self.guard_velocity_commands(commands)

    def _guard_separation(self, commands: dict[str, list[float]]) -> None:
        if self.fatal_error:
            return
        if not (self.robots["A"]["active"] and self.robots["B"]["active"]) or not all(self._healthy(actor) for actor in ("A", "B")):
            return
        split_job = next((job for job in self.jobs.values() if job["skill"] == "split" and job.get("separation_started")), None)
        if split_job:
            alignment = self._dock_alignment
            origin = split_job["separation_origin"]
            c, s = math.cos(origin[2]), math.sin(origin[2])
            # Only a backend-acknowledged in-place unlock may start within the
            # ordinary collision clearance. Bound any additional intrusion,
            # lateral sweep and yaw instead of globally disabling the guard.
            unsafe = alignment["root_distance"] < self.docking_geometry.combined_root_distance - self.parameters["split_overlap_tolerance"]
            for actor in ("A", "B"):
                pose = self._measured[actor]["pose"]
                lateral = -s * (pose[0] - origin[0]) + c * (pose[1] - origin[1])
                unsafe = unsafe or abs(lateral) > .10 or abs(_wrap(pose[2] - origin[2])) > .20
            if unsafe:
                self.fatal_error = "SPLIT_SEPARATION_GEOMETRY_VIOLATION"
                self._finish(split_job, "FAILED", self.fatal_error)
                for actor in ("A", "B"):
                    commands[actor] = [0.0, 0.0, 0.0]
            return
        a, b = (self._measured[actor]["pose"] for actor in ("A", "B"))
        if (self.mode == "SPLIT" and not self._close_pair_hold and self.support_map.surfaces
                and abs(self.support_map.height_at(a) - self.support_map.height_at(b)) >= self.parameters["maximum_arrival_clearance"]
                and abs(self._measured["A"]["z"] - self._measured["B"]["z"]) >= self.parameters["maximum_arrival_clearance"]):
            # Distinct surveyed levels with measured vertical separation are
            # not an XY collision. Small riser offsets retain the old guard;
            # docking/splitting never receives this exception.
            return
        separation = math.dist(a[:2], b[:2])
        minimum = self.parameters["minimum_separation"]
        alignment = self._dock_alignment
        close_authorized = (self.mode == "DOCKING" or self._close_pair_hold)
        coherent = (alignment and abs(alignment["lateral_error"]) <= .05
                    and abs(alignment["vertical_error"]) <= .04
                    and abs(alignment["yaw_error"]) <= .15
                    and abs(alignment["roll_error"]) <= .15
                    and abs(alignment["pitch_error"]) <= .15)
        if self._close_pair_hold and separation > minimum + .02:
            self._close_pair_hold = False
        # Permission to enter the close-contact region belongs only to a dock
        # operation (or its failed-latch hold), and only to aligned interfaces.
        # Every other robot interaction retains the normal separation bound.
        if close_authorized and coherent:
            minimum = self.docking_geometry.contact_root_distance - self.parameters["dock_surface_penetration_tolerance"]
            separation = alignment["root_distance"]
            if alignment["surface_gap"] < -self.parameters["dock_surface_penetration_tolerance"]:
                separation = 0.0
        if separation < minimum:
            self.fatal_error = "ROBOT_SEPARATION_VIOLATION"
            for job in list(self.jobs.values()):
                self._finish(job, "FAILED", "ROBOT_SEPARATION_VIOLATION")
            for actor in ("A", "B"):
                commands[actor] = [0.0, 0.0, 0.0]
            return
        predicted = {}
        dock_job = next((job for job in self.jobs.values() if job["skill"] == "dock"), None)
        drive_bias = dock_job["drive_bias"] if dock_job else {}
        for actor, pose in (("A", a), ("B", b)):
            vx, vy, _ = commands[actor]
            # Raw negative wheel-policy commands can represent a physical stop
            # after drift compensation. Predict effective motion rather than
            # interpreting that hold command as a backwards trajectory.
            vx += drive_bias.get(actor, 0.0)
            predicted[actor] = [pose[0] + .5 * (math.cos(pose[2]) * vx - math.sin(pose[2]) * vy),
                                pose[1] + .5 * (math.sin(pose[2]) * vx + math.cos(pose[2]) * vy)]
            if close_authorized and coherent:
                predicted[actor].append(self._measured[actor].get("z", .5))
        if math.dist(predicted["A"], predicted["B"]) < minimum:
            for actor in ("A", "B"):
                if dock_job:
                    commands[actor] = [-drive_bias.get(actor, 0.0), 0.0, commands[actor][2]]
                else:
                    commands[actor] = [0.0, 0.0, 0.0]

    def assert_invariants(self) -> None:
        assert all(owner in self.jobs for owner in self._resources.values()), "orphan resource"
        assert all(owner in self.jobs for owner in self._corridors.values()), "orphan corridor"
        for job in self.jobs.values():
            assert all(self._resources.get(resource) == job["id"] for resource in job["resources"])
        separating = any(job["skill"] == "split" and job.get("separation_started") for job in self.jobs.values())
        if self.mode == "COMBINED" or (self.mode == "SPLITTING" and not separating):
            assert self.robots["AB"]["active"] and not self.robots["A"]["active"] and not self.robots["B"]["active"]
        else:
            assert not self.robots["AB"]["active"] and self.robots["A"]["active"] and self.robots["B"]["active"]
        if self.mode in ("DOCKING", "SPLITTING"):
            assert "A" in self._resources and self._resources["A"] == self._resources.get("B")

    def metrics(self) -> dict:
        results = [event for event in self.events if event["type"] == "skill_result"]
        completed = [task for task in self._tasks.values() if task["status"] == "done"]
        return {
            "scenario": self.name, "seed": self.seed, "success": self.done,
            "sim_seconds": round(self.time, 6), "tasks_completed": len(completed), "tasks_total": len(self._tasks),
            "distance_by_actor": {actor: round(distance, 6) for actor, distance in self._distance.items()},
            "mode_seconds": {mode: round(seconds, 6) for mode, seconds in self._mode_seconds.items()},
            "dock_successes": sum(e["skill"] == "dock" and e["status"] == "SUCCEEDED" for e in results),
            "split_successes": sum(e["skill"] == "split" and e["status"] == "SUCCEEDED" for e in results),
            "skill_failures": sum(e["status"] == "FAILED" for e in results),
            "skill_timeouts": sum(e["status"] == "TIMEOUT" for e in results),
            "skill_cancellations": sum(e["status"] == "CANCELLED" for e in results),
            "rejected_commands": sum(e["type"] == "command_rejected" for e in self.events),
            "execution_authority": {"generation": self.authority_generation,
                "revocations": copy.deepcopy(self.execution_ledger.revocations),
                "duplicate_commands": sum(e["type"] == "command_duplicate" for e in self.events),
                "correlated_commands": len(self.execution_ledger.commands),
                "persistence": "process_local_no_restart_replay"},
            "fatal_error": self.fatal_error,
            "docking_geometry": self.docking_geometry.as_dict(),
            "dock_transition_measurements": copy.deepcopy(self._dock_transition_measurements),
            "split_transition_measurements": copy.deepcopy(self._split_transition_measurements),
            "split_separation_measurements": copy.deepcopy(self._split_separation_measurements),
            "fidelity": "live_measured_pose_navigation_and_acknowledged_abstract_reconfiguration",
        }
