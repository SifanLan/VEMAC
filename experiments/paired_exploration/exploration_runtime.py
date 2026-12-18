"""Unknown flat-room exploration using measured motion and onboard evidence.

Only the deployment pose/direction is a mission prior. Door planes, navigation
goals, routes and split sites are generated from observed occupancy. The map
frame is ideal localization, deliberately not a claim of LIO or C-SLAM.
"""
from __future__ import annotations

import copy
import math

from .grounded_runtime import GroundedMission
from .live_runtime import LiveMission, _clip, _wrap
from .exploration_map import ExplorationMap
from .exploration_actions import scan_affordance, scan_target_pose
from .observed_motion_guards import scan_assessment, tracking_limit
from .wheel_path_tracking import wheel_path_tracking
from .navigation_goals import NavigationGoalRegistry, navigation_plan_assessment
from .nav2_backend import NavigationBackendUnavailable
from .navigation_execution import execution_request, admit_forward_candidate, refused


class ExplorationMission(GroundedMission):
    def __init__(self, scenario, perception, seed=0, output_dir=None):
        if len(scenario["graph"]["nodes"]) != 1 or scenario["graph"]["edges"]:
            raise ValueError("Exploration accepts only one deployment node, not an environment roadmap")
        if scenario.get("support_surfaces") or scenario.get("inspection_targets"):
            raise ValueError("Unknown exploration must not receive surveyed terrain or target answers")
        # Environment geometry is consumed by the simulator and the evaluator,
        # never retained by this mission or its decision interface.
        public = {k: copy.deepcopy(scenario[k]) for k in
                  ("name", "graph", "robots", "parameters", "initial_mode", "initial_node",
                   "perception", "task_intent") if k in scenario}
        start = next(iter(public["graph"]["nodes"]))
        public["tasks"] = [{"id": "map_unknown_interior", "node": start, "duration": 0.,
                            "requires": "ANY", "verification": {"kind": "observed_exploration"}}]
        super().__init__(public, perception, seed)
        self.exploration_config = {
            "deployment_heading_rad": 0., "door_crossing_clearance_m": 1.25,
            "minimum_split_clearance_m": 1.05, "minimum_frontier_gain": 5,
            "frontier_goal_separation_m": 1.8, "completion_quiet_seconds": 12.,
            "minimum_observed_area_m2": 35., "minimum_independent_distance_m": 2.,
            "minimum_independent_frames": 8, "frontier_goal_holdoff_seconds": 15.,
            "local_scan_views": 6,
            "navigation_progress_timeout_s": 10., "navigation_progress_distance_m": .08,
            "minimum_tracking_speed_m_s": .10,
            "observed_free_place_offer_lease_seconds": 15.,
            **copy.deepcopy(scenario.get("exploration", {})),
        }
        lease = self.exploration_config["observed_free_place_offer_lease_seconds"]
        if (isinstance(lease, bool) or not isinstance(lease, (int, float))
                or not math.isfinite(lease) or not 15. <= lease <= 120.):
            raise ValueError("observed_free_place_offer_lease_seconds must be finite and within [15, 120]")
        self.shared_map = ExplorationMap({**scenario.get("perception", {}), **self.exploration_config},
                                         output_dir, perception=perception)
        self.deployment_pose = None
        self.doorway = None
        self.entry_crossed = False
        self.split_clearance = {"status": "unknown"}
        self.phase = "entering"
        self._exploration_complete = False
        self._candidate_records = {}
        self._candidate_cache = None
        self._candidate_admission_feedback = {}
        self._failed_goals = {}
        self._visited_goals = {}
        self._independent_frames = {"A": 0, "B": 0}
        self._split_distance_origin = None
        self._quiet_since = None
        self._empty_candidate_ticks = 0
        self._completion = {}
        self._last_observation_revision = -1
        self.common_origin = None
        self._last_door_position = None
        self._crossed_opening = False
        self._scan_visits = {"A": [], "B": [], "AB": []}
        self._failed_scan_origins = {}
        # A sequence of stationary turns owns one fixed support shadow. A new
        # observe command cannot turn its preceding drift into unseen "current
        # body" support. Only successful observed navigation or a new morphology
        # epoch establishes a new site.
        self._scan_site_origins = {}
        self.navigation_goals = NavigationGoalRegistry()
        self._navigation_goal_context = None
        self._navigation_goal_checks = {}
        self._navigation_backend = None
        self._navigation_profile = None
        self._navigation_execution_latest = {}
        self._navigation_failure_cache = {}

    def set_navigation_backend(self, backend, *, profile=None):
        """Explicit opt-in for A/B forward navigation; AB skills stay native.

        Configuration is not a motion grant. The caller owns the sidecar's
        lifecycle. Switching a planner while a navigation owns resources is
        refused, so no in-flight job changes execution semantics.
        """
        if any(job.get("skill") == "navigate" for job in self.jobs.values()):
            raise ValueError("NAVIGATION_BACKEND_CHANGE_REQUIRES_IDLE_NAVIGATION")
        chosen = copy.deepcopy(profile or {})
        radius = chosen.get("minimum_turning_radius")
        if backend is not None and (isinstance(radius, bool) or not isinstance(radius, (int, float))
                                    or not math.isfinite(radius) or radius <= 0):
            raise ValueError("EXPLICIT_TURNING_RADIUS_REQUIRED")
        self._navigation_backend, self._navigation_profile = backend, chosen
        self._navigation_failure_cache.clear()
        return self.navigation_execution_status()

    def navigation_execution_status(self):
        """Pure status; never starts ROS, requests a route or acquires a frame."""
        return {"enabled": self._navigation_backend is not None,
            "backend": "nav2_smac_hybrid_forward_adapter" if self._navigation_backend is not None else "native",
            "scope": "A/B ordinary observed-goal navigation", "supported_actors": ["A", "B"],
            "unsupported_actors_use_native": ["AB"],
            "directions": {"forward": "integrated_existing_guards", "reverse": "not_integrated",
                "in_place_turn": "existing_measured_stop_and_yaw_guard"},
            "direction_scope": "ordinary_Nav2_navigation_only; existing_transition_and_guarded_recovery_preserved",
            "maximum_replans_per_job": 3, "retry_cooldown_s": 5.,
            "latest": copy.deepcopy(self._navigation_execution_latest),
            "active_jobs": [{"job_id": job["id"], "actor": job["actor"],
                **copy.deepcopy(job["navigation_execution"])} for job in self.jobs.values()
                if job.get("navigation_execution")]}

    def _nav2_goal_plan(self, actor, candidate):
        """Recompute a current candidate only on submission or bounded retry."""
        if self._navigation_backend is None or actor not in ("A", "B"):
            return self._observed_goal_plan(actor, candidate)
        current = list(self._measured[actor]["pose"])
        key = (actor, candidate["id"], self.epoch, self.authority_generation)
        cached = self._navigation_failure_cache.get(key)
        # Sensor ingestion increments revision routinely. That alone must not
        # turn a stationary failed goal into one expensive ROS query per tick.
        if (cached and self.time < cached["next_retry_at"]
                and math.dist(current[:2], cached["pose"][:2]) < .10
                and abs(_wrap(current[2]-cached["pose"][2])) < .15):
            plan = refused("NAV2_RETRY_COOLDOWN", recovery=cached["recovery_required"],
                           next_retry_at=cached["next_retry_at"], previous_reason=cached["reason"])
            self._navigation_execution_latest[actor] = {"actor": actor, "target": candidate["id"],
                "time": self.time, "map_revision": self.shared_map.revision, **copy.deepcopy(plan)}
            return plan
        try:
            selected = {**candidate, "yaw": self._goal_yaw(candidate)}
            request = execution_request(self, actor, selected, self._navigation_profile)
            reply = self._navigation_backend.assess(request)
            if (self.epoch != request["epoch"] or self.authority_generation != request["authority_generation"]
                    or self.shared_map.revision != request["map"]["revision"]
                    or math.dist(current[:2], self._measured[actor]["pose"][:2]) > .01
                    or abs(_wrap(current[2]-self._measured[actor]["pose"][2])) > .02):
                plan = refused("NAV2_SNAPSHOT_CHANGED_DURING_QUERY", recovery="replan_from_current_snapshot")
            else:
                self.shared_map.states = copy.deepcopy(self._measured)
                plan = admit_forward_candidate(request, reply,
                    navigation_check=lambda a, b: self.shared_map.navigation_check(
                        actor, a, b, now=self.time, require_fresh=True),
                    terrain_check=lambda a, b: self._navigation_terrain_check(actor, a, b))
        except (NavigationBackendUnavailable, ValueError) as exc:
            plan = refused("NAV2_BACKEND_UNAVAILABLE:"+str(exc), recovery="restore_backend_or_use_explicit_native_mode")
        row = {"actor": actor, "target": candidate["id"], "time": self.time,
            "map_revision": self.shared_map.revision,
            **copy.deepcopy(plan.get("execution_feedback", {k: v for k, v in plan.items() if k != "path"}))}
        if plan.get("status") != "clear":
            row["next_retry_at"] = self.time+5.
            self._navigation_failure_cache[key] = {**copy.deepcopy(row), "pose": current}
            plan["next_retry_at"] = row["next_retry_at"]
        else:
            self._navigation_failure_cache.pop(key, None)
        self._navigation_execution_latest[actor] = row
        return plan

    def register_navigation_goal(self, goal_id, *, pose, source, actors=("A", "B", "AB"),
                                 evidence_ids=(), source_actor=None, task_id=None, observed_at=None):
        """Publish a requested task place or a real measured robot place.

        Observed places must match current feedback or a cited acquisition
        pose. A verified-exit label is supplied by the commissioning verifier;
        it creates neither map cells nor a claim that any route is traversable.
        """
        if task_id is not None and task_id not in self._tasks:
            raise ValueError("Navigation goals may reference only existing mission tasks")
        stamp = self.time if observed_at is None else observed_at
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp) or not 0 <= stamp <= self.time):
            raise ValueError("Navigation goal cannot cite a future or invalid observation")
        # Validate the public schema before inspecting runtime evidence.
        checked = NavigationGoalRegistry().register(goal_id, pose=pose, source=source,
            epoch=self.epoch, observed_at=stamp, actors=actors, evidence_ids=evidence_ids,
            source_actor=source_actor, task_id=task_id)
        if source != "task_request":
            acquisitions = []
            for identifier in checked["evidence_ids"]:
                row = self.perception.evidence.get(identifier)
                if (not row or row.get("carrier", row.get("actor")) != source_actor
                        or row.get("epoch") != self.epoch
                        or not 0 <= self.time-row.get("time", math.inf) <= self.shared_map.config["ttl"]):
                    raise ValueError("Observed navigation places need real fresh source-carrier evidence")
                acquisitions.append(row.get("pose"))
            measured = self._measured.get(source_actor, {})
            matches_current = (measured.get("active") and measured.get("pose")
                               and math.dist(pose[:2], measured["pose"][:2]) <= 1e-6)
            matches_acquisition = any(isinstance(p, (list, tuple)) and len(p) >= 2
                                      and math.dist(pose[:2], p[:2]) <= 1e-6 for p in acquisitions)
            if not (matches_current or matches_acquisition):
                raise ValueError("Observed navigation goal must be a measured robot place")
        row = self.navigation_goals.register(goal_id, pose=pose, source=source,
            epoch=self.epoch, observed_at=stamp, actors=actors, evidence_ids=evidence_ids,
            source_actor=source_actor, task_id=task_id)
        self._candidate_cache = None
        return row

    def remove_navigation_goal(self, goal_id):
        removed = self.navigation_goals.remove(goal_id)
        self._candidate_cache = None
        return removed

    def _navigation_goal_proposals(self, actor):
        return self.navigation_goals.for_actor(actor)

    def _registered_navigation_candidates(self, actor, active_goals, active_ids):
        result, checks = [], []
        for goal in self._navigation_goal_proposals(actor):
            if goal["task_id"] is not None and self._tasks[goal["task_id"]]["status"] == "done":
                continue
            identifier = f"{actor}:navigation_goal:{goal['goal_id']}:v{goal['version']}"
            if identifier in active_ids:
                continue
            candidate = {"id": identifier, "actor": actor, "xy": goal["pose"][:2],
                "yaw": goal["pose"][2], "kind": "observed_navigation_goal",
                "goal_id": goal["goal_id"], "goal_version": goal["version"], "gain": 0,
                "epoch": self.epoch, "generation": self.authority_generation, "observed_at": self.time,
                "goal_observed_at": goal["observed_at"], "source": goal["source"],
                "source_actor": goal["source_actor"], "task_id": goal["task_id"],
                "evidence_ids": list(goal["evidence_ids"])}
            plan = self._observed_goal_plan(actor, candidate)
            check = {"goal_id": goal["goal_id"], **navigation_plan_assessment(plan)}
            if (check["status"] == "clear" and any(math.dist(candidate["xy"], xy)
                    < self.exploration_config["frontier_goal_separation_m"] for xy in active_goals)):
                check.update(status="blocked", reason="NAVIGATION_GOAL_RESERVED_NEAR_ACTIVE_GOAL")
            checks.append(check)
            if check["status"] != "clear":
                continue
            if self.time-self._visited_goals.get(identifier, -math.inf) < 8.:
                continue
            failed = self._failed_goals.get(identifier)
            if failed and self.time-failed[1] < self.exploration_config["frontier_goal_holdoff_seconds"]:
                continue
            candidate.update(cost=plan["cost"], score=50.-plan["cost"], map_revision=self.shared_map.revision)
            result.append(candidate)
            self._candidate_records[identifier] = candidate
            self.graph["nodes"][identifier] = {"xy": list(candidate["xy"]), "yaw": candidate["yaw"],
                "support_z": 0., "label": "shared observed-map navigation goal", "source": goal["source"]}
        self._navigation_goal_checks[actor] = checks
        return result

    @property
    def done(self):
        return self._exploration_complete and not self.jobs and not self.fatal_error

    def update(self, states, dt):
        commands = super().update(states, dt)
        if self.deployment_pose is None and self.mode == "COMBINED" and states.get("AB", {}).get("active"):
            self.deployment_pose = list(states["AB"]["pose"])
            self.common_origin = {
                "frame": "map", "initial_carrier": "AB", "deployment_pose": self.deployment_pose,
                "half_offsets": copy.deepcopy(self.docking_geometry.combined_offsets),
                "basis": "measured_initial_AB_pose_and_known_URDF_rigid_relationship",
                "localization": "ideal_map_pose; not independently estimated odometry or SLAM",
            }
            self._emit("common_origin_established", **self.common_origin)
        if self.mode == "SPLIT" and self._split_distance_origin is None:
            self.phase = "exploring"
            self._split_distance_origin = dict(self._distance)
            self._emit("independent_exploration_started", map_revision=self.shared_map.revision)
        return commands

    def ingest(self, frames, states=None):
        # Existing RGB-D/range interpretation is reused exactly once.
        super().ingest(frames, states)
        changes = self.shared_map.ingest(frames, states, already_ingested=True)
        if self.mode == "SPLIT":
            for f in frames:
                if f.get("carrier") == f["actor"]:
                    self._independent_frames[f["actor"]] += 1
        for change in changes:
            self._emit(change["type"], **{k: v for k, v in change.items() if k not in ("type", "time")})
        self._candidate_cache = None
        self._detect_doorway()
        if self.doorway and self.mode == "COMBINED":
            pose = self._measured["AB"]["pose"]
            forward, side = self._deployment_coordinates(pose[:2])
            previous = self._last_door_position
            if previous and previous[0] < self.doorway["forward_m"] <= forward:
                fraction = (self.doorway["forward_m"]-previous[0])/max(forward-previous[0], 1e-9)
                crossing_side = previous[1]+fraction*(side-previous[1])
                margin = self.shared_map.config["combined_navigation_radius"]
                if self.doorway["right_side_m"]+margin <= crossing_side <= self.doorway["left_side_m"]-margin:
                    self._crossed_opening = True
                    self._emit("door_opening_crossed", side_m=crossing_side, doorway=copy.deepcopy(self.doorway))
            self._last_door_position = (forward, side)
            crossed = (self._crossed_opening and forward >= self.doorway["forward_m"]
                       + self.exploration_config["door_crossing_clearance_m"])
            if crossed and not self.entry_crossed:
                self.entry_crossed = True
                self._emit("doorway_crossed_measured", pose=list(pose), doorway=copy.deepcopy(self.doorway))
            if self.entry_crossed:
                self.split_clearance = self.shared_map.clearance_region(
                    pose[:2], self.exploration_config["minimum_split_clearance_m"], now=self.time)
        self._refresh_candidates()
        self._check_completion()

    def _deployment_coordinates(self, xy):
        if self.deployment_pose is None:
            return 0., 0.
        h = self.exploration_config["deployment_heading_rad"]
        dx, dy = xy[0]-self.deployment_pose[0], xy[1]-self.deployment_pose[1]
        return dx*math.cos(h)+dy*math.sin(h), -dx*math.sin(h)+dy*math.cos(h)

    def _detect_doorway(self):
        if self.doorway or self.deployment_pose is None:
            return
        bands = {}
        for key, cell in self.shared_map.shared_grid.items():
            if cell["state"] != "occupied":
                continue
            xy = self.shared_map.cell_xy(key)
            forward, side = self._deployment_coordinates(xy)
            if .7 <= forward <= self.shared_map.config["max_range"] and .65 <= abs(side) <= 3.0:
                band = round(forward/(2*self.shared_map.resolution))
                bands.setdefault(band, {"left": [], "right": []})["left" if side > 0 else "right"].append((xy, forward, side, cell))
        for _, band in sorted(bands.items()):
            if len(band["left"]) < 2 or len(band["right"]) < 2:
                continue
            left = min(band["left"], key=lambda row: abs(row[2]))
            right = min(band["right"], key=lambda row: abs(row[2]))
            width = left[2]-right[2]
            if not 1.25 <= width <= 2.8:
                continue
            plane = .5*(left[1]+right[1])
            h = self.exploration_config["deployment_heading_rad"]
            side_center = .5*(left[2]+right[2])
            center = [self.deployment_pose[0]+plane*math.cos(h)-side_center*math.sin(h),
                      self.deployment_pose[1]+plane*math.sin(h)+side_center*math.cos(h)]
            # The gap itself needs observed free support, not an absence of hits.
            check = self.shared_map.clearance_region(center, .40, now=self.time)
            if check.get("status") != "clear":
                continue
            self.doorway = {"center_xy": center, "forward_m": plane, "observed_gap_m": width,
                            "left_side_m": left[2], "right_side_m": right[2],
                            "evidence_ids": sorted(set(left[3].get("evidence_ids", [left[3]["evidence_id"]])
                                                       + right[3].get("evidence_ids", [right[3]["evidence_id"]]))),
                            "source": "paired_observed_wall_bands_with_free_central_gap",
                            "semantic_status": "geometric_doorway_candidate_not_open_vocabulary_recognition"}
            self._emit("doorway_observed", **copy.deepcopy(self.doorway))
            self._last_door_position = self._deployment_coordinates(self._measured["AB"]["pose"][:2])
            return

    def _refresh_candidates(self):
        self.shared_map.states = copy.deepcopy(self._measured)
        context = (self.epoch, self.authority_generation, self.navigation_goals.revision)
        if context != self._navigation_goal_context:
            self._candidate_cache = None
            self._navigation_goal_context = context
            self._navigation_goal_checks = {}
        if self._candidate_cache is not None:
            # Recovery support has a strict per-cell TTL even in the static
            # observed-floor mode. A cached map revision is not a fresh
            # recovery permission between sensor acquisitions.
            for actor, rows in self._candidate_cache.items():
                retained = []
                for candidate in rows:
                    if candidate.get("kind") == "clearance_recovery":
                        plan = self._recovery_candidate_plan(actor, candidate)
                        self._candidate_admission_feedback[actor] = {
                            "candidate_id": candidate["id"], "checked_at": self.time,
                            "map_revision": self.shared_map.revision,
                            "status": plan["status"], "reason": plan["reason"],
                            "scope": "current_measured_pose_and_strict_new_support_TTL; no_new_observation"}
                        if plan["status"] != "clear":
                            continue
                        candidate["admission_checked_at"] = self.time
                    retained.append(candidate)
                self._candidate_cache[actor] = retained
            return self._candidate_cache
        self._candidate_admission_feedback = {}
        records, available = {}, {}
        active_goals = [job["goal_xy"] for job in self.jobs.values() if job.get("skill") == "navigate"]
        active_ids = {job["command"]["target"] for job in self.jobs.values() if job.get("skill") == "navigate"}
        for actor, robot in self.robots.items():
            if not robot["active"] or self.mode not in ("SPLIT", "COMBINED"):
                continue
            exclusions = [xy for xy, stamp in self._failed_goals.values()
                          if self.time-stamp < self.exploration_config["frontier_goal_holdoff_seconds"]]
            candidates = self.shared_map.frontiers(actor, robot["pose"][:2], now=self.time,
                                                    excluded=exclusions, limit=18)
            recovery = self.shared_map.recovery_candidate(actor, robot["pose"], now=self.time)
            if recovery:
                candidates = [recovery]
            elif actor in ("A", "B") and self.mode == "SPLIT":
                staging = self.shared_map.scan_staging_candidate(actor, robot["pose"], now=self.time,
                    failed_origin=self._failed_scan_origin(actor))
                if staging:
                    candidates.append(staging)
            filtered = []
            for c in candidates:
                recovering = c.get("kind") == "clearance_recovery"
                if recovering:
                    plan = self._recovery_candidate_plan(actor, c)
                    if plan["status"] != "clear":
                        self._candidate_admission_feedback[actor] = {"checked_at": self.time,
                            "map_revision": self.shared_map.revision, "status": plan["status"],
                            "reason": plan["reason"], "scope": "same_guard_as_execution; no_new_observation"}
                        continue
                if not recovering and c.get("gain", 0) < self.exploration_config["minimum_frontier_gain"]:
                    continue
                forward, side = self._deployment_coordinates(c["xy"])
                if not recovering and self.mode == "SPLIT" and self.doorway and forward < self.doorway["forward_m"]+.4:
                    continue
                if (not recovering and self.mode == "COMBINED"
                        and self.exploration_config.get("deployment_direction_bias", True)):
                    # Deployment direction is known; room coordinates are not.
                    if forward < .4:
                        continue
                    c["score"] += 3.*forward-1.5*abs(side)
                elif not recovering and any(math.dist(c["xy"], xy) < self.exploration_config["frontier_goal_separation_m"]
                         for xy in active_goals):
                    continue
                identifier = actor+":"+c["id"]
                if identifier in self._visited_goals and self.time-self._visited_goals[identifier] < 8.:
                    continue
                candidate = {**copy.deepcopy(c), "id": identifier, "actor": actor,
                             "observed_at": self.time, "epoch": self.epoch}
                if recovering:
                    candidate["admission_checked_at"] = self.time
                    self._candidate_admission_feedback[actor] = {"candidate_id": identifier,
                        "checked_at": self.time, "map_revision": self.shared_map.revision,
                        "status": "clear", "reason": plan["reason"],
                        "scope": "same_guard_as_execution; not_a_future_execution_guarantee"}
                if identifier in active_ids:
                    continue
                records[identifier] = candidate
                filtered.append(candidate)
                self.graph["nodes"][identifier] = {"xy": list(c["xy"]), "yaw": self._goal_yaw(c),
                    "support_z": 0., "label": ("observed scan staging" if c.get("purpose") == "scan_staging"
                        else "observed clearance recovery" if recovering else "observed reachable frontier"),
                    "source": "onboard_map"}
            # A scan retreat is an alternative for an observation request, not
            # a replacement for otherwise legal ordinary navigation goals.
            available[actor] = sorted((row for row in filtered if row.get("purpose") != "scan_staging"),
                                      key=lambda row: row["score"], reverse=True)[:10]
            available[actor] += [row for row in filtered if row.get("purpose") == "scan_staging"][:1]
            available[actor] = self._registered_navigation_candidates(actor, active_goals, active_ids) + available[actor]
        self._candidate_records.update(records)
        self._candidate_cache = available
        return available

    def _recovery_candidate_plan(self, actor, candidate):
        """One current admission check for publication and recovery submission.

        Revalidation cannot keep an offer executable through future sensor or
        pose changes. Submission and every motion tick still recheck the
        original recovery contract, including fresh newly entered support.
        """
        start = self._measured[actor]["pose"]
        plan = self.shared_map.recovery_check(actor, start, candidate["xy"], now=self.time)
        return {**plan, "path": [list(start[:2]), list(candidate["xy"])],
                "cost": math.dist(start[:2], candidate["xy"])}

    def _goal_yaw(self, candidate):
        if candidate.get("kind") in ("clearance_recovery", "observed_navigation_goal"):
            return candidate["yaw"]
        target = candidate.get("frontier_xy", candidate["xy"])
        dx, dy = target[0]-candidate["xy"][0], target[1]-candidate["xy"][1]
        return math.atan2(dy, dx) if math.hypot(dx, dy) > .05 else self.exploration_config["deployment_heading_rad"]

    def _failed_scan_origin(self, actor):
        if actor not in ("A", "B") or self.mode != "SPLIT":
            return None
        failed = getattr(self, "_failed_scan_origins", {}).get(actor)
        return failed["pose"] if failed and failed["epoch"] == self.epoch else None

    def _scan_site_origin(self, actor):
        site = getattr(self, "_scan_site_origins", {}).get(actor)
        return site["pose"] if site and site["epoch"] == self.epoch else None

    def _scan_offer_assessment(self, actor):
        state = self._measured.get(actor)
        # Retain the ordinary measured-stop admission, which is deliberately
        # separate from the in-flight turn's permitted yaw rate.
        safety = scan_assessment(self.shared_map, actor, state, self.time)
        origin = self._scan_site_origin(actor)
        if safety["status"] == "clear" and origin is not None:
            safety = scan_assessment(self.shared_map, actor, state, self.time, origin_pose=origin)
        if origin is not None:
            safety.update(stationary_scan_site_origin_pose=list(origin),
                retry_support_policy="fixed_site_shadow_until_successful_observed_navigation_or_new_epoch")
        return safety

    def _scan_preparation(self, actor):
        return self.shared_map.scan_preparation(actor, self._measured[actor]["pose"],
                                               failed_origin=self._failed_scan_origin(actor))

    def _split_offer(self):
        if self.mode != "COMBINED" or not self.entry_crossed or self.jobs:
            return {"enabled": False, "reason": "ENTER_OBSERVED_DOORWAY_AND_STOP_FIRST"}
        clear = self.shared_map.clearance_region(self._measured["AB"]["pose"][:2],
                    self.exploration_config["minimum_split_clearance_m"], now=self.time)
        self.split_clearance = clear
        if clear.get("status") != "clear":
            return {"enabled": False, "reason": "SPLIT_SPACE_NOT_OBSERVED_CLEAR", "measurement": clear}
        state = self._measured["AB"]
        clear["withdrawal"] = self._withdrawal_measurement(state["pose"])
        if clear["withdrawal"]["unknown_or_stale_cells"] or clear["withdrawal"]["occupied_cells"]:
            return {"enabled": False, "reason": "WITHDRAWAL_PATH_SUPPORT_NOT_OBSERVED_CLEAR", "measurement": clear}
        if state.get("speed", 1) > .07 or abs(state.get("yaw_rate", 1)) > .10:
            return {"enabled": False, "reason": "WAIT_FOR_MEASURED_STOP", "measurement": clear}
        return {"enabled": True, "reason": "OBSERVED_GROUND_ENTRY_SPACE_FOR_TWO_INDEPENDENT_EXPLORERS",
                "command": {"skill": "split", "actor": "AB", "expected_epoch": self.epoch},
                "measurement": clear, "scope": "observed flat support and bounded withdrawal envelope; abstract latch"}

    def _withdrawal_measurement(self, proposed_pose, current_body_pose=None):
        # Check the withdrawal footprint itself, not just mean disk coverage.
        # A proposed future body does not exempt unseen ground at that site.
        cx, cy, yaw = proposed_pose
        bx, by, body_yaw = current_body_pose or self._measured["AB"]["pose"]
        reach = .5*self.parameters["split_clearance_distance"]+.40
        required, missing, occupied, evidence = [], [], [], set()
        static = self.shared_map.config.get("static_observed_support", False)
        heartbeat = self.shared_map._carrier_heartbeat("AB", self.time) if static else None
        static_support_valid = bool(static and heartbeat["fresh"])
        unobserved, stale = 0, 0
        r = self.shared_map.resolution
        origin_key = self.shared_map.cell_key((cx, cy))
        span = math.ceil((reach+.5)/r)
        for ix in range(origin_key[0]-span, origin_key[0]+span+1):
            for iy in range(origin_key[1]-span, origin_key[1]+span+1):
                xy = self.shared_map.cell_xy((ix, iy))
                dx, dy = xy[0]-cx, xy[1]-cy
                longitudinal = dx*math.cos(yaw)+dy*math.sin(yaw)
                lateral = -dx*math.sin(yaw)+dy*math.cos(yaw)
                if abs(longitudinal)>reach or abs(lateral)>.40:
                    continue
                key = (ix, iy)
                required.append(key)
                cell = self.shared_map.shared_grid.get(key)
                body_dx, body_dy = xy[0]-bx, xy[1]-by
                body_long = body_dx*math.cos(body_yaw)+body_dy*math.sin(body_yaw)
                body_side = -body_dx*math.sin(body_yaw)+body_dy*math.cos(body_yaw)
                if cell and (cell["state"] == "occupied" or cell.get("conflict")):
                    occupied.append(key)
                elif abs(body_long)<=.40 and abs(body_side)<=.34:
                    continue
                elif not cell or cell["state"] != "free" or abs(cell.get("height", 0.)) > .04:
                    missing.append(key)
                    unobserved += 1
                elif ((static and not static_support_valid) or
                      (not static and self.time-cell["time"]>self.shared_map.config["ttl"])):
                    missing.append(key)
                    stale += 1
                if cell:
                    evidence.add(cell["evidence_id"])
        return {"required_cells": len(required), "unknown_or_stale_cells": len(missing),
                "unobserved_or_invalid_support_cells": unobserved, "stale_or_missing_heartbeat_cells": stale,
                "occupied_cells": len(occupied), "current_body_unknown_exemption_only": True,
                "evidence_ids": sorted(evidence),
                "support_freshness_policy": "static_observed_support_with_own_carrier_heartbeat" if static else "per_cell_ttl",
                "carrier_sensor_heartbeat": heartbeat}

    def observe(self):
        obs = super().observe()
        candidates = self._refresh_candidates()
        split = self._split_offer()
        scan_counts = {a: sum(math.dist(xy, self.robots[a]["pose"][:2]) < .8
                             for xy in self._scan_visits[a]) for a in self.robots}
        scan_actions = {a: scan_affordance(a, obs["robots"][a], self.epoch,
                            scan_counts[a]<self.exploration_config["local_scan_views"], scan_counts[a],
                            max_views=self.exploration_config["local_scan_views"], mode=self.mode) for a in self.robots}
        self.shared_map.states = copy.deepcopy(self._measured)
        for actor, action in scan_actions.items():
            safety = self._scan_offer_assessment(actor)
            action["safety"] = safety
            action["retry_policy"] = {"remaining_local_attempts": max(0,
                self.exploration_config["local_scan_views"]-scan_counts[actor]),
                "support_shadow": "fixed_across_stationary_attempts",
                "unknown_support_recovery": "new_actual_support_observation_or_admitted_observed_navigation"}
            if safety["status"] != "clear":
                action.update(enabled=False, reason=safety["reason"])
            elif actor in ("A", "B") and self.mode == "SPLIT":
                preparation = self._scan_preparation(actor)
                staging = self._candidate_admission_feedback.get(actor)
                if staging and staging.get("status") != "clear":
                    preparation["staging_admission"] = copy.deepcopy(staging)
                action["preparation"] = preparation
                if preparation["status"] != "clear":
                    action.update(enabled=False, reason=preparation["reason"])
            if safety["reason"] == "SCAN_REQUIRES_MEASURED_ROBOT_FEEDBACK":
                action.update(start_pose=None, target_pose=None)
        obs["exploration"] = {"phase": self.phase, "doorway": copy.deepcopy(self.doorway),
            "entry_crossed": self.entry_crossed, "split_offer": split,
            "common_origin": copy.deepcopy(self.common_origin), "map": self.shared_map.snapshot(now=self.time),
            "candidates": copy.deepcopy(candidates), "completion": copy.deepcopy(self._completion),
            "navigation_goals": {**self.navigation_goals.snapshot(),
                                 "planning": copy.deepcopy(self._navigation_goal_checks)},
            "scan_available": {a: scan_actions[a]["enabled"] for a in self.robots},
            "scan_actions": scan_actions,
            "candidate_admission": copy.deepcopy(self._candidate_admission_feedback),
            "task_completion": "map task is committed only by measured exploration, never inspect"}
        # The prior graph had one deployment point. Every additional point is
        # an observed frontier or an executed route, never an authored room.
        for role, view in obs["perception"]["roles"].items():
            actors = (role,) if role in ("A", "B") and self.mode == "SPLIT" else tuple(candidates)
            nodes = {"deployment": copy.deepcopy(self.graph["nodes"]["deployment"])} if "deployment" in self.graph["nodes"] else {}
            edges = []
            for actor in actors:
                source = self.robots[actor]["node"]
                nodes[source] = copy.deepcopy(self.graph["nodes"][source])
                for c in candidates.get(actor, []):
                    nodes[c["id"]] = copy.deepcopy(self.graph["nodes"][c["id"]])
                    edges.append({"a": source, "b": c["id"], "length": c["cost"],
                                  "requires": "ANY", "blocked": False,
                                  "status": "bounded_recovery" if c.get("kind") == "clearance_recovery" else "observed_clear",
                                  "source": "observed_square_clearance_recovery" if c.get("kind") == "clearance_recovery" else "shared_sensor_grid_astar"})
            view["graph"] = {"nodes": nodes, "edges": edges}
            view["exploration"] = {"phase": self.phase, "doorway": copy.deepcopy(self.doorway),
                                   "split_offer": copy.deepcopy(split),
                                   "map": self.shared_map.snapshot(role, now=self.time),
                                   "shared_map": self.shared_map.snapshot(now=self.time),
                                   "navigation_goals": {**self.navigation_goals.snapshot(),
                                       "planning": {a: copy.deepcopy(self._navigation_goal_checks.get(a, [])) for a in actors}},
                                   "scan_actions": {a: copy.deepcopy(scan_actions[a]) for a in actors},
                                   "candidates": {a: copy.deepcopy(candidates.get(a, [])) for a in actors}}
            view["assumptions"].update(coarse_floorplan="not supplied; only deployment and sensor-generated goals",
                localization="ideal common map pose; shared origin uses initial AB geometry; no SLAM claim")
        obs["graph"] = copy.deepcopy(obs["perception"]["roles"]["coordinator"]["graph"])
        obs["navigation_execution"] = self.navigation_execution_status()
        for public_job in obs["active_jobs"]:
            actual = self.jobs.get(public_job["id"], {})
            if actual.get("navigation_execution"):
                public_job["navigation_execution"] = copy.deepcopy(actual["navigation_execution"])
        for role, view in obs["perception"]["roles"].items():
            state = copy.deepcopy(obs["navigation_execution"])
            if role in ("A", "B", "AB"):
                state["latest"] = {a: row for a, row in state["latest"].items() if a == role}
                state["active_jobs"] = [j for j in state["active_jobs"] if j["actor"] == role]
            view["navigation_execution"] = state
        obs["observation_protocol"] = "unknown_environment_observed_shared_map_frontier_exploration_ideal_localization"
        return obs

    snapshot = observe

    def submit(self, command):
        if isinstance(command, dict) and command.get("skill") == "observe" and command.get("target") == "scan":
            actor = command.get("actor")
            if command.get("expected_epoch") != self.epoch:
                return self._reject(command, "STALE_EPOCH")
            if actor not in self.robots or not self.robots[actor]["active"] or self.mode not in ("SPLIT", "COMBINED"):
                return self._reject(command, "INACTIVE_ACTOR")
            resources = ["A", "B"] if actor == "AB" else [actor]
            if any(r in self._resources for r in resources):
                return self._reject(command, "RESOURCE_BUSY")
            self.shared_map.states = copy.deepcopy(self._measured)
            safety = self._scan_offer_assessment(actor)
            if safety["status"] != "clear":
                return self._reject(command, safety["reason"])
            if actor in ("A", "B") and self.mode == "SPLIT":
                preparation = self._scan_preparation(actor)
                if preparation["status"] != "clear":
                    return self._reject(command, preparation["reason"])
            pose = list(self._measured[actor]["pose"])
            origin = list(self._scan_site_origin(actor) or pose)
            count = sum(math.dist(xy, pose[:2]) < .8 for xy in self._scan_visits[actor])
            if count >= self.exploration_config["local_scan_views"]:
                return self._reject(command, "LOCAL_SCAN_ALREADY_COMPLETED")
            self._scan_visits[actor].append(pose[:2])
            self._scan_site_origins[actor] = {"pose": origin, "epoch": self.epoch}
            self._counter += 1
            identifier = f"job_{self._counter:04d}"
            self.jobs[identifier] = {"id": identifier, "skill": "observe", "actor": actor,
                "command": copy.deepcopy(command), "resources": resources, "started": self.time,
                "timeout": 20., "elapsed": 0., "settled": 0., "progress": 0., "duration": .6,
                "node": self.robots[actor]["node"], "stationary_pose": scan_target_pose([*origin[:2], pose[2]]),
                "scan_origin_pose": origin, "scan_admission": safety,
                "phase": "turning_for_new_onboard_view", "exploration_scan": True}
            for r in resources:
                self._resources[r] = identifier
            self._emit("skill_started", job_id=identifier, skill="observe", actor=actor, command=copy.deepcopy(command))
            self._capture_requests.add(actor)
            return {"accepted": True, "reason": "STARTED", "job_id": identifier}
        if isinstance(command, dict) and command.get("skill") == "inspect":
            return self._reject(command, "MAPPING_TASK_REQUIRES_EXPLORATION_NOT_INSPECT")
        if not isinstance(command, dict) or command.get("skill") not in ("navigate", "split"):
            return super().submit(command)
        if command.get("expected_epoch") != self.epoch:
            return self._reject(command, "STALE_EPOCH")
        if command["skill"] == "split":
            offer = self._split_offer()
            if not offer["enabled"]:
                return self._reject(command, offer["reason"])
            # Materialize only the currently measured, observed-clear site.
            node = "observed_split_site"
            pose = list(self._measured["AB"]["pose"])
            self.graph["nodes"][node] = {"xy": pose[:2], "yaw": pose[2], "support_z": 0.,
                "split": True, "dock": False, "bay_poses": {"AB": pose},
                "source": "current_pose_with_observed_withdrawal_clearance"}
            self.robots["AB"]["node"] = node
            self.phase = "splitting"
            self._emit("split_site_observed_clear", pose=pose, measurement=offer["measurement"])
            return super().submit(command)
        actor, target = command.get("actor"), command.get("target")
        if self.mode not in ("SPLIT", "COMBINED") or actor not in self.robots or not self.robots[actor]["active"]:
            return self._reject(command, "INACTIVE_ACTOR")
        resources = ["A", "B"] if actor == "AB" else [actor]
        if any(r in self._resources for r in resources):
            return self._reject(command, "RESOURCE_BUSY")
        if not self._healthy(actor) or self._pending_transition or self.fatal_error:
            return self._reject(command, "ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE")
        candidate = self._candidate_records.get(target)
        if not candidate or candidate["actor"] != actor or candidate["epoch"] != self.epoch:
            return self._reject(command, "UNKNOWN_OR_STALE_OBSERVED_FRONTIER")
        if candidate.get("kind") == "observed_navigation_goal":
            goal = self.navigation_goals.get(candidate["goal_id"])
            if (not goal or goal["version"] != candidate["goal_version"]
                    or candidate.get("generation") != self.authority_generation
                    or (goal["task_id"] is not None and self._tasks[goal["task_id"]]["status"] == "done")):
                return self._reject(command, "UNKNOWN_OR_STALE_NAVIGATION_GOAL")
        proposal_ttl = 15.
        if candidate.get("source") == "observed_free_space_place":
            # This field belongs to the runtime's candidate record, never the
            # model's command. Other proposal sources keep the original TTL.
            proposal_ttl = candidate.get("proposal_ttl_seconds", 15.)
            if (isinstance(proposal_ttl, bool) or not isinstance(proposal_ttl, (int, float))
                    or not math.isfinite(proposal_ttl) or not 15. <= proposal_ttl <= 120.):
                return self._reject(command, "INVALID_OBSERVED_FREE_PLACE_PROPOSAL_TTL")
        if self.time-candidate["observed_at"] > proposal_ttl:
            return self._reject(command, "STALE_FRONTIER_PROPOSAL")
        goal_separation = (self.exploration_config["frontier_goal_separation_m"] if candidate.get("kind") not in
                          ("observed_traffic_yield", "observed_rendezvous", "observed_object_revisit", "observed_object_observation", "observed_peer_support_view")
                          else self.parameters["minimum_separation"]+.1)
        if any(math.dist(candidate["xy"], j["goal_xy"]) < goal_separation
               for j in self.jobs.values() if j.get("skill") == "navigate"):
            return self._reject(command, "FRONTIER_ALREADY_ASSIGNED_NEARBY")
        recovering = candidate.get("kind") == "clearance_recovery"
        if recovering:
            plan = self._recovery_candidate_plan(actor, candidate)
        else:
            plan = self._observed_goal_plan(actor, candidate)
        if plan["status"] != "clear":
            return self._reject(command, "OBSERVED_PATH_UNAVAILABLE:"+plan["reason"])
        if candidate.get("kind") == "observed_rendezvous":
            peer_wait = self._initial_navigation_peer_wait(actor, plan.get("path", []))
            if peer_wait:
                result = self._reject(command, "RENDEZVOUS_APPROACH_WAITS_FOR_MEASURED_PEER")
                result["peer_wait"] = peer_wait
                return result
        if not recovering and self._navigation_backend is not None and actor in ("A", "B"):
            plan = self._nav2_goal_plan(actor, candidate)
            if plan["status"] != "clear":
                result = self._reject(command, "OBSERVED_PATH_UNAVAILABLE:"+plan["reason"])
                result.update(recovery_required=plan.get("recovery_required"),
                              next_retry_at=plan.get("next_retry_at"), physical_impossibility_claim=False)
                return result
        self._counter += 1
        identifier = f"job_{self._counter:04d}"
        path = [list(xy) for xy in plan["path"]]
        self.jobs[identifier] = {"id": identifier, "skill": "navigate", "actor": actor,
            "command": copy.deepcopy(command), "resources": resources, "started": self.time,
            "timeout": 20. if recovering else self.parameters["skill_timeout"], "elapsed": 0., "settled": 0.,
            "progress": 0., "phase": "following_observed_grid_path", "waiting": False,
            "waypoints": path, "index": 1 if len(path)>1 else 0, "goal_xy": list(candidate["xy"]),
            "goal_yaw": self._goal_yaw(candidate), "map_revision": self.shared_map.revision,
            "initial_distance": max(plan.get("cost", .1), .1), "traffic_wait_started": None,
            "clearance_recovery": recovering, "recovery_direction": candidate.get("direction", 1),
            "scan_staging": candidate.get("purpose") == "scan_staging"}
        if plan.get("pose_path"):
            self.jobs[identifier].update(pose_path=copy.deepcopy(plan["pose_path"]),
                waypoint_yaws=[row[2] for row in plan["pose_path"]],
                navigation_execution=copy.deepcopy(plan["execution_feedback"]),
                segment_directions=list(plan["segment_directions"]))
        for resource in resources:
            self._resources[resource] = identifier
        self._hold_targets[actor] = list(self._measured[actor]["pose"])
        self._candidate_cache = None
        self._emit("skill_started", job_id=identifier, skill="navigate", actor=actor, command=copy.deepcopy(command),
                   path=path, map_revision=self.shared_map.revision,
                   route_source=plan.get("route_source", "observed_occupancy_only"))
        return {"accepted": True, "reason": "STARTED", "job_id": identifier}

    def _observed_goal_plan(self, actor, candidate):
        return self.shared_map.plan_path(actor, self._measured[actor]["pose"][:2], candidate["xy"], now=self.time)

    def _navigation_peer_wait(self, actor, start, endpoint):
        """The executor's existing approaching-peer gate, shared with offers.

        The .90 m traffic reserve is unchanged and is distinct from the map's
        disk collision margin. This predicate never authorizes movement.
        """
        for other, robot in self.robots.items():
            if other == actor or not robot["active"]:
                continue
            separation = math.dist(start[:2], robot["pose"][:2])
            ahead = math.dist(endpoint, robot["pose"][:2])
            if ahead < .90 and ahead < separation:
                return {"peer": other, "start_separation_m": separation,
                    "lookahead_separation_m": ahead, "approaching_peer_reserve_m": .90,
                    "reason": "CURRENT_APPROACHING_PEER_REQUIRES_OTHER_ACTOR_FIRST"}
        return None

    def _initial_navigation_peer_wait(self, actor, path):
        if len(path) < 2:
            return None
        start, target = self._measured[actor]["pose"], path[1]
        fraction = min(1., .65/max(math.dist(start[:2], target), .001))
        endpoint = [start[i]+fraction*(target[i]-start[i]) for i in (0, 1)]
        return self._navigation_peer_wait(actor, start, endpoint)

    def _navigate(self, job, dt):
        actor = job["actor"]
        current = self._measured[actor]["pose"]
        if job.get("clearance_recovery"):
            return self._recover_clearance(job, dt)
        path = job["waypoints"]
        nav2_path = bool(job.get("navigation_execution"))
        self.shared_map.states = copy.deepcopy(self._measured)
        # Dense SE(2) curves must not use the old .28m early corner cut. Their
        # yaw references remain paired with every admitted segment.
        advance_distance = .06 if nav2_path else .28
        while job["index"] < len(path)-1 and math.dist(current[:2], path[job["index"]]) < advance_distance:
            next_point = path[job["index"]+1]
            fraction = min(1., .65/max(math.dist(current[:2], next_point), .001))
            shortcut_end = [current[i]+fraction*(next_point[i]-current[i]) for i in range(2)]
            shortcut = self.shared_map.navigation_check(actor, current[:2], shortcut_end,
                                                        now=self.time, require_fresh=True)
            if shortcut["status"] != "clear":
                # A safe polyline need not admit this early shortcut around
                # its corner. Keep following the current segment, including
                # the ordinary guards below, before trying to advance again.
                segment_end = path[job["index"]]
                segment = self.shared_map.navigation_check(actor, current[:2], segment_end,
                                                           now=self.time, require_fresh=True)
                if segment["status"] == "clear":
                    break
                # Only a failed original segment needs bounded replanning or
                # new sensor evidence; a rejected shortcut spends no budget.
                replan = self._replan_observed_navigation(job,segment_end,segment,dt)
                if replan is not None:
                    return replan
                historical = self.shared_map.navigation_check(actor,current[:2],segment_end,
                                                               now=self.time,require_fresh=False)
                if historical["status"] == "clear":
                    observation = self._observe_stale_corridor(job,segment_end,dt)
                    if observation is not None:
                        return observation
                self._emit("navigation_waypoint_advance_blocked",actor=actor,job_id=job["id"],
                    measured_pose=list(current),previous_waypoint=list(path[job["index"]]),
                    next_waypoint=list(next_point),short_endpoint=list(segment_end),evidence_check=segment,
                    shortcut_endpoint=shortcut_end,shortcut_evidence_check=shortcut)
                self._hold_targets[actor] = list(current)
                self._finish(job,"FAILED","SENSED_NEXT_WAYPOINT_CHANGED:"+segment.get("reason",segment["status"]))
                return self._station_velocity(actor,self._hold_targets[actor])
            if not self.shared_map._lead_in_clearance_preserved(
                    actor, [current[:2], path[job["index"]], next_point], shortcut_end=shortcut_end):
                # A clear shortcut can still erase the centering margin of a
                # short observed lead-in. Follow that segment under the same
                # execution guards before attempting to advance again.
                break
            job["index"] += 1
        target = path[job["index"]]
        distance = math.dist(current[:2], target)
        final = job["index"] == len(path)-1
        remaining = distance+sum(math.dist(a, b) for a, b in zip(path[job["index"]:], path[job["index"]+1:]))
        yaw_error = abs(_wrap(current[2]-job["goal_yaw"]))
        if "last_measured_progress" not in job:
            job.update(last_measured_progress=self.time, best_remaining=remaining,
                       best_final_yaw=yaw_error, progress_waypoint=job["index"])
        if (job["index"] > job["progress_waypoint"] or
                remaining < job["best_remaining"]-self.exploration_config["navigation_progress_distance_m"] or
                (final and distance<.20 and yaw_error<job["best_final_yaw"]-.15)):
            job.update(last_measured_progress=self.time, best_remaining=remaining,
                       best_final_yaw=yaw_error, progress_waypoint=job["index"])
        if self.time-job["last_measured_progress"] > self.exploration_config["navigation_progress_timeout_s"]:
            replan = self._replan_observed_navigation(job, path[job["index"]],
                {"status": "blocked", "reason": "NAVIGATION_NOT_PROGRESSING"}, dt)
            if replan is not None:
                return replan
            self._finish(job, "FAILED", "NAVIGATION_NOT_PROGRESSING_REPLAN_REQUIRED")
            self._hold_targets[actor] = list(current)
            return [0., 0., 0.]
        # Recheck a short measured corridor on each control update. The map
        # cache changes only with sensor evidence; no simulator truth is queried.
        look = min(1., .65/max(distance, .001))
        endpoint = [current[i]+look*(target[i]-current[i]) for i in range(2)]
        terrain_reason = self._navigation_terrain_check(actor, current[:2], endpoint)
        if terrain_reason:
            self._finish(job, "FAILED", terrain_reason)
            return [0., 0., 0.]
        # A measured peer can itself make the grid corridor unavailable. Give
        # traffic coordination a chance before that conservative grid rejection.
        # Every branch here holds/cancels; it never authorizes translation.
        peer_wait = self._navigation_peer_wait(actor, current, endpoint)
        if peer_wait:
            peer_command = self._peer_obstruction(job, peer_wait["peer"], endpoint)
            if peer_command is not None:
                return peer_command
            job["traffic_wait_started"] = job["traffic_wait_started"] or self.time
            job.update(waiting=True, phase="yielding_to_measured_peer")
            if self.time-job["traffic_wait_started"] > 6.:
                self._finish(job, "FAILED", "PEER_CORRIDOR_REPLAN_REQUIRED")
            return self._station_velocity(actor, self._hold_targets[actor])
        self.shared_map.states = copy.deepcopy(self._measured)
        check = self.shared_map.navigation_check(actor, current[:2], endpoint, now=self.time, require_fresh=True)
        if check["status"] != "clear":
            historical = self.shared_map.navigation_check(actor, current[:2], endpoint, now=self.time, require_fresh=False)
            if historical["status"] == "clear":
                observation_command = self._observe_stale_corridor(job, endpoint, dt)
                if observation_command is not None:
                    return observation_command
            replan_command = self._replan_observed_navigation(job, endpoint, check, dt)
            if replan_command is not None:
                return replan_command
            diagnostic = {"measured_pose": list(current), "target_waypoint": list(target),
                "short_endpoint": list(endpoint), "path_index": job["index"],
                "map_revision": self.shared_map.revision,
                "status": check["status"], "reason": check.get("reason"),
                "historical_status": historical["status"],
                "support_freshness_policy": check.get("support_freshness_policy", "strict_cell_ttl"),
                "evidence_ids": check.get("evidence_ids", [])[:8]}
            self._emit("navigation_evidence_stop", actor=actor, job_id=job["id"],
                measured_pose=list(current), observed_path=copy.deepcopy(path), path_index=job["index"],
                target_waypoint=list(target), short_endpoint=list(endpoint),
                evidence_check=copy.deepcopy(check), historical_check=copy.deepcopy(historical))
            self._finish(job, "FAILED", "SENSED_PATH_CHANGED:"+check.get("reason", check["status"]))
            if self._recent and self._recent[-1].get("job_id") == job["id"]:
                self._recent[-1]["observation_diagnostic"] = diagnostic
            return self._station_velocity(actor, self._hold_targets[actor])
        refresh = job.get("corridor_refresh")
        if refresh and (self.shared_map.revision <= refresh["map_revision_before"]
                        or self.shared_map.now <= refresh["started"]):
            observation_command = self._observe_stale_corridor(job, endpoint, dt)
            if observation_command is not None:
                return observation_command
            self._finish(job, "FAILED", "CORRIDOR_REFRESH_REQUIRES_NEW_SENSOR_FRAME")
            return [0., 0., 0.]
        refresh = job.pop("corridor_refresh", None)
        if refresh:
            self._emit("corridor_observation_refreshed", actor=actor, job_id=job["id"],
                       evidence_ids=check.get("evidence_ids", []), duration=self.time-refresh["started"],
                       source="new_sensor_frames; not_model_text_or_relaxed_ttl")
        job.update(waiting=False, phase="following_observed_grid_path", traffic_wait_started=None)
        if nav2_path:
            job["navigation_execution"].update(status="following_with_actual_feedback",
                path_index=job["index"], active_direction=job["segment_directions"][max(0, job["index"]-1)],
                measured_pose=list(current), observed_map_revision=self.shared_map.revision,
                replanning_attempts=job.get("nav2_replan_attempts", 0),
                actual_feedback_source="existing_measured_root_velocity_yaw_and_observed_corridor_guards")
        wheel_navigation = self._ordinary_wheel_navigation(job)
        arrival_radius = (self.parameters["position_tolerance"] if wheel_navigation
            else min(.15, self.parameters["position_tolerance"]))
        terminal_reserve = min(.04, .25*arrival_radius) if wheel_navigation else 0.
        terminal_entry_radius = arrival_radius-terminal_reserve
        terminal_anchor = job.get("navigation_final_anchor")
        if terminal_anchor is not None and (not final
                or math.dist(current[:2], terminal_anchor[:2]) > terminal_reserve):
            job.pop("navigation_final_anchor", None)
            job.pop("navigation_final_heading_control", None)
            job.pop("navigation_final_reference", None)
            terminal_anchor = None
        keep_terminal_hold = (final and wheel_navigation and terminal_anchor is not None
            and math.dist(current[:2], terminal_anchor[:2]) <= terminal_reserve)
        # Start the stop/turn INSIDE the configured arrival set. This leaves
        # the existing anchor reserve for actual drift during the turn; a
        # boundary anchor can otherwise settle just outside the goal forever.
        # The same configured position tolerance is used by navigation and
        # the later rendezvous handoff. Every ordinary route guard still runs.
        if final and (distance < terminal_entry_radius or keep_terminal_hold):
            target_pose = [*job["goal_xy"], job["goal_yaw"]]
            settled = (distance < arrival_radius
                       and abs(_wrap(current[2]-target_pose[2])) < self.parameters["yaw_tolerance"]
                       and self._measured[actor].get("speed", 1)<.10
                       and abs(self._measured[actor].get("yaw_rate", 1))<.20)
            job["settled"] = job["settled"]+dt if settled else 0.
            if job["settled"] >= .4:
                self.robots[actor]["node"] = job["command"]["target"]
                self._hold_targets[actor] = list(current)
                self._finish(job, "SUCCEEDED", "ARRIVED_OBSERVED_FRONTIER")
                return ([0., 0., 0.] if self._ordinary_wheel_navigation(job)
                        else self._station_velocity(actor, target_pose, limit=.12))
            if self._ordinary_wheel_navigation(job):
                # XY already lies in the unchanged arrival set. Stop at this
                # measured point and finish the requested view with the same
                # actual-velocity PI used by ordinary navigation turns.
                anchor = job.setdefault("navigation_final_anchor", list(current))
                job["navigation_final_reference"] = {"goal_pose": list(target_pose),
                    "measured_stop_anchor": list(anchor), "arrival_tolerance_source": "configured_navigation_contract",
                    "configured_arrival_radius_m": arrival_radius, "terminal_entry_radius_m": terminal_entry_radius,
                    "terminal_hold_retained": keep_terminal_hold, "maximum_anchor_drift_m": terminal_reserve}
                return self._wheel_navigation_hold_velocity(job,
                    [*anchor[:2], target_pose[2]], dt, activity="navigation_final")
            return self._station_velocity(actor, target_pose, limit=.12)
        job.pop("navigation_final_anchor", None)
        job.pop("navigation_final_heading_control", None)
        job.pop("navigation_final_reference", None)
        error = _wrap(math.atan2(target[1]-current[1], target[0]-current[0])-current[2])
        speed = self.parameters["combined_speed" if actor == "AB" else "split_speed"]
        control = tracking_limit(self.shared_map, actor, current[:2], endpoint, speed)
        job["observed_tracking_limit"] = control
        if control["stop"]:
            self._finish(job, "FAILED", "OBSERVED_CONTINUOUS_FOOTPRINT_CLEARANCE_REQUIRED")
            return self._station_velocity(actor, self._hold_targets[actor])
        speed = control["speed_limit_m_s"]
        if self._ordinary_wheel_navigation(job):
            # Follow the fixed admitted polyline segment. A distant endpoint
            # alone provides almost no correction for centimetre-scale drift.
            measured = self._measured[actor]
            neutral = job.get("navigation_neutral", {})
            seed = (neutral.get("value_mps", 0.) if neutral.get("epoch") == self.epoch
                    and neutral.get("generation") == self.authority_generation else 0.)
            previous = job.get("wheel_path_tracking", {})
            feedback = wheel_path_tracking(actor=actor, pose=current,
                linear_velocity=measured.get("linear_velocity"), yaw_rate=measured.get("yaw_rate"),
                waypoints=path, index=job["index"],
                forward_speed=min(speed, max(self.exploration_config["minimum_tracking_speed_m_s"], .8*distance)),
                dt=dt, now=self.time, job_id=job["id"], epoch=self.epoch,
                generation=self.authority_generation, neutral_forward_m_s=seed,
                waypoint_yaws=job.get("waypoint_yaws"),
                previous=previous if previous.get("command_applied") is True else None)
            feedback["command_applied"] = False
            job["wheel_path_tracking"] = feedback
            error = feedback.get("heading_error_rad", error)
            projected_clear = False
            if feedback["valid"]:
                horizon = .5
                actual_end = [current[i]+horizon*measured["linear_velocity"][i] for i in (0, 1)]
                candidate_forward = feedback["command"][0]
                command_end = [current[i]+horizon*candidate_forward*(math.cos(current[2]), math.sin(current[2]))[i]
                               for i in (0, 1)]
                current_reserve = tracking_limit(self.shared_map, actor, current[:2], current[:2], speed)
                current_clearance = current_reserve["observed_swept_disk_clearance_m"]
                receipts = []
                for end in (actual_end, command_end):
                    admission = self.shared_map.navigation_check(actor, current[:2], end,
                                                                  now=self.time, require_fresh=True)
                    reserve = tracking_limit(self.shared_map, actor, current[:2], end, speed)
                    terrain = self._navigation_terrain_check(actor, current[:2], end)
                    # Braking starts before the original hard navigation
                    # reserve is consumed. This stricter control buffer does
                    # not alter the planner's disk or admit any blocked route.
                    required = reserve["declared_disk_radius_m"]+self.shared_map.config["peer_margin_m"]+.01
                    observed = reserve["observed_swept_disk_clearance_m"]
                    nondecreasing = (current_clearance is not None and observed is not None
                                     and observed >= current_clearance-1e-9)
                    receipts.append({"endpoint_xy": end, "status": admission["status"],
                        "reason": admission.get("reason"), "tracking_limit": reserve,
                        "minimum_projection_clearance_m": required, "extra_control_reserve_m": .01,
                        "current_observed_clearance_m": current_clearance,
                        "control_buffer_nondecreasing_motion": nondecreasing,
                        "braking_reserve_clear": observed is None or observed >= required-1e-9 or nondecreasing,
                        "terrain_refusal": terrain, "evidence_ids": admission.get("evidence_ids", [])[:4]})
                projected_clear = all(r["status"] == "clear" and not r["tracking_limit"]["stop"]
                                      and r["braking_reserve_clear"] and not r["terrain_refusal"] for r in receipts)
                feedback["motion_projection"] = {"horizon_s": horizon, "checks": receipts,
                    "source": "actual_world_velocity_and_body_command_using_original_observed_guards",
                    "clear": projected_clear, "is_stopping_certificate": False}
            braking = job.get("navigation_tracking_brake")
            keep_braking = bool(braking and measured.get("speed", math.inf) > .04)
            turn_active = job.get("navigation_turn_control", {}).get("phase") in ("BRAKING", "TURNING")
            if not feedback["valid"] or not projected_clear or keep_braking or abs(error) >= .50 or turn_active:
                anchor = job.setdefault("navigation_turn_anchor", list(current))
                if not feedback["valid"] or not projected_clear or keep_braking:
                    job.setdefault("navigation_tracking_brake", {"started": self.time, "anchor_pose": list(anchor)})
                self._hold_targets[actor] = list(anchor)
                job["progress"] = min(.99, job["index"]/max(1, len(path)-1))
                feedback["control_selection"] = "EXISTING_MEASURED_FIXED_ANCHOR_HOLD"
                return self._wheel_navigation_hold_velocity(job,
                    [*anchor[:2], current[2]+error], dt, activity="navigation_turn")
            job.pop("navigation_tracking_brake", None)
            job.pop("navigation_turn_anchor", None)
            job.pop("navigation_turn_control", None)
            feedback.update(command_applied=True, control_selection="BOUNDED_MEASURED_POLYLINE_TRACKING")
            job["navigation_neutral"] = {"value_mps": feedback["forward_bias_correction_mps"],
                "epoch": self.epoch, "generation": self.authority_generation, "time": self.time,
                "source": job["id"], "source_kind": "measured_navigation_forward_velocity_PI"}
            self._hold_targets[actor] = list(current)
            job["progress"] = min(.99, job["index"]/max(1, len(path)-1))
            return feedback["command"]
        if abs(error) >= .50:
            # Zero policy input can still translate a wheeled robot. Hold one
            # measured turn origin with existing velocity feedback, rather
            # than moving that origin forward on every control tick.
            anchor = job.setdefault("navigation_turn_anchor",list(current))
            if self._ordinary_wheel_navigation(job):
                self._hold_targets[actor] = list(anchor)
                job["progress"] = min(.99, job["index"]/max(1,len(path)-1))
                return self._wheel_navigation_hold_velocity(job,
                    [*anchor[:2], current[2]+error], dt, activity="navigation_turn")
            correction = self._station_velocity(actor,[*anchor[:2],current[2]],limit=.12)[0]
            correction_end = [current[i]+.5*correction*(math.cos(current[2]),math.sin(current[2]))[i]
                              for i in (0,1)]
            admission = self.shared_map.navigation_check(actor,current[:2],correction_end,now=self.time,require_fresh=True)
            vx = correction if admission["status"] == "clear" else 0.
            job["navigation_turn_control"] = {"source":"fixed_measured_anchor_and_existing_velocity_feedback",
                "anchor_pose":list(anchor),"correction_status":admission["status"],"lateral_command":0.}
            self._hold_targets[actor] = list(anchor)
        else:
            job.pop("navigation_turn_anchor",None)
            job.pop("navigation_turn_control",None)
            vx = min(speed,max(self.exploration_config["minimum_tracking_speed_m_s"],.8*distance))*max(0.,math.cos(error))
            self._hold_targets[actor] = list(current)
        job["progress"] = min(.99, job["index"]/max(1,len(path)-1))
        return [vx, 0., _clip(1.5*error, .50)]

    def _stationary_skill_guard(self, job, target):
        if not job.get("exploration_scan"):
            return super()._stationary_skill_guard(job, target)
        self.shared_map.states = copy.deepcopy(self._measured)
        safety = scan_assessment(self.shared_map, job["actor"], self._measured.get(job["actor"]), self.time,
                                 origin_pose=job.get("scan_origin_pose", target))
        job["scan_safety"] = safety
        if safety["status"] != "clear":
            self._emit("scan_safety_stop", job_id=job["id"], actor=job["actor"], assessment=safety)
            return safety["reason"]
        return None

    def _navigation_terrain_check(self, actor, start_xy, end_xy):
        """Optional stricter terrain gate after the actual waypoint is chosen."""
        return None

    def _replan_observed_navigation(self, job, endpoint, check, dt):
        """Bounded Nav2 retry with the same owned job and observed destination."""
        feedback = job.get("navigation_execution")
        if not feedback or self._navigation_backend is None:
            return None
        actor = job["actor"]
        valid = (self.jobs.get(job["id"]) is job and actor in ("A", "B") and self.mode == "SPLIT"
            and feedback.get("epoch") == self.epoch
            and feedback.get("authority_generation") == self.authority_generation
            and job.get("command", {}).get("expected_epoch") == self.epoch
            and not self.fatal_error and not self._pending_transition and self._healthy(actor)
            and all(self._resources.get(r) == job["id"] for r in job.get("resources", [])))
        attempts = job.get("nav2_replan_attempts", 0)
        if not valid or attempts >= 3:
            feedback.update(status="replan_declined", recovery_required="stop_and_request_new_owned_skill",
                failure_reason="NAV2_REPLAN_AUTHORITY_INVALID" if not valid else "NAV2_REPLAN_BUDGET_EXHAUSTED")
            return None
        # A stationary actuator response failure is not a reason to keep asking
        # the same geometric planner for another equivalent route.
        if (check.get("reason") == "NAVIGATION_NOT_PROGRESSING"
                and math.dist(self._measured[actor]["pose"][:2], job["waypoints"][0]) < .03):
            feedback.update(status="recovery_required", failure_reason="ACTUAL_MOTION_NOT_RESPONDING",
                recovery_required="inspect_actual_motion_feedback_or_request_guarded_turn")
            return None
        job["nav2_replan_attempts"] = attempts+1
        candidate = {"id": job["command"]["target"], "actor": actor, "xy": list(job["goal_xy"]),
            "yaw": job["goal_yaw"], "kind": "observed_navigation_goal", "epoch": self.epoch,
            "generation": self.authority_generation, "observed_at": self.time}
        plan = self._nav2_goal_plan(actor, candidate)
        if plan["status"] != "clear":
            feedback.update(status="replan_declined", failure_reason=plan["reason"],
                recovery_required=plan.get("recovery_required"), next_retry_at=plan.get("next_retry_at"),
                replanning_attempts=attempts+1)
            return None
        previous = copy.deepcopy(job["waypoints"])
        job.update(waypoints=copy.deepcopy(plan["path"]), pose_path=copy.deepcopy(plan["pose_path"]),
            waypoint_yaws=[row[2] for row in plan["pose_path"]], segment_directions=plan["segment_directions"],
            navigation_execution={**copy.deepcopy(plan["execution_feedback"]), "replanning_attempts": attempts+1},
            map_revision=self.shared_map.revision, index=1, phase="replanned_waiting_for_next_guarded_tick",
            waiting=False, traffic_wait_started=None, last_measured_progress=self.time,
            best_remaining=plan["cost"], best_final_yaw=abs(_wrap(self._measured[actor]["pose"][2]-job["goal_yaw"])),
            progress_waypoint=1)
        for key in ("wheel_path_tracking", "navigation_turn_control", "navigation_turn_anchor",
                    "navigation_tracking_brake", "corridor_refresh"):
            job.pop(key, None)
        self._hold_targets[actor] = list(self._measured[actor]["pose"])
        self._emit("navigation_replanned_from_observation", job_id=job["id"], actor=actor,
            attempts=attempts+1, maximum_attempts=3, target=candidate["id"], goal_xy=list(job["goal_xy"]),
            source=plan["route_source"], previous_route=previous, route=copy.deepcopy(plan["pose_path"]),
            failed_corridor_endpoint=list(endpoint), failure_reason=check.get("reason"),
            map_revision=self.shared_map.revision, new_job=False, new_command=False,
            total_skill_timeout_unchanged=True, this_tick="zero_then_original_guards_next_tick")
        return [0., 0., 0.]

    def _observe_stale_corridor(self, job, endpoint, dt):
        """Optional bounded observation; never replaces fresh translation checks."""
        return None

    def _peer_obstruction(self, job, other, endpoint):
        """Optional observed parking offer; never relaxes peer separation."""
        return None

    def _recover_clearance(self, job, dt):
        actor = job["actor"]
        state = self._measured[actor]
        current = state["pose"]
        terrain_reason = self._navigation_terrain_check(actor, current[:2], job["goal_xy"])
        if terrain_reason:
            self._finish(job, "FAILED", terrain_reason)
            return [0., 0., 0.]
        self.shared_map.states = copy.deepcopy(self._measured)
        if not job.get("scan_staging"):
            self._hold_targets[actor] = list(current)
        distance = math.dist(current[:2], job["goal_xy"])
        assessment = self.shared_map.start_clearance(actor, current[:2], peer_clearance=True)
        if abs(_wrap(current[2]-job["goal_yaw"]))>.12:
            self._finish(job, "FAILED", "RECOVERY_HEADING_CHANGED")
            return [0., 0., 0.]
        if job.get("scan_staging"):
            preparation = self._scan_preparation(actor)
            job["scan_preparation"] = preparation
            def stopped_number(value, limit):
                return (isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and abs(value) <= limit)
            stopped = stopped_number(state.get("speed"), .02) and stopped_number(state.get("yaw_rate"), .05)
            if distance < .06 and assessment["status"] == "clear" and preparation["status"] == "clear":
                job["phase"] = "settling_at_observed_scan_staging"
                command = self._scan_staging_stop_velocity(job, dt)
                stopped = stopped and job.get("scan_staging_stop_control", {}).get("velocity_feedback_valid") is True
                job["settled"] = job["settled"]+dt if stopped else 0.
                job.update(phase="settling_at_observed_scan_staging", staging_measured_stop=stopped,
                           staging_stop_speed_limit_m_s=.02, staging_stop_yaw_rate_limit_rps=.05,
                           staging_stop_dwell_s=.5)
                if job["settled"] >= .5:
                    self.robots[actor]["node"] = job["command"]["target"]
                    self._finish(job, "SUCCEEDED", "OBSERVED_SCAN_STAGING_AND_MEASURED_STOP")
                return command
            job["settled"] = 0.
        if distance < .06 and assessment["status"] == "clear":
            if job.get("scan_staging"):
                self._finish(job, "FAILED", "SCAN_STAGING_RESERVE_CHANGED")
                return [0., 0., 0.]
            stopped = state.get("speed", 1)<.10 and abs(state.get("yaw_rate", 1))<.20
            job["settled"] = job["settled"]+dt if stopped else 0.
            if job["settled"] >= .3:
                self.robots[actor]["node"] = job["command"]["target"]
                self._finish(job, "SUCCEEDED", "OBSERVED_CLEARANCE_RECOVERED")
            return [0., 0., 0.]
        self.shared_map.states = copy.deepcopy(self._measured)
        check = self.shared_map.recovery_check(actor, current, job["goal_xy"], now=self.time)
        if check["status"] != "clear":
            self._finish(job, "FAILED", "RECOVERY_EVIDENCE_CHANGED:"+check["reason"])
            return [0., 0., 0.]
        job.update(phase="observed_monotonic_clearance_recovery", progress=min(.99, 1-distance/job["initial_distance"]))
        return [job["recovery_direction"]*.10, 0., 0.]

    def _finish(self, job, status, reason):
        if job.get("exploration_scan"):
            if status == "SUCCEEDED":
                self._hold_targets[job["actor"]] = list(self._measured[job["actor"]]["pose"])
            elif job["actor"] in ("A", "B") and self.mode == "SPLIT":
                self._failed_scan_origins[job["actor"]] = {"pose": list(job.get("scan_origin_pose", self._measured[job["actor"]]["pose"])),
                                                          "epoch": self.epoch, "reason": reason}
            self._candidate_cache = None
            return LiveMission._finish(self, job, status, "SCAN_TURN_COMPLETED" if status == "SUCCEEDED" else reason)
        if job.get("skill") == "navigate" and "goal_xy" in job:
            key = job["command"]["target"]
            if status == "SUCCEEDED":
                self._visited_goals[key] = self.time
                self._scan_site_origins.pop(job["actor"], None)
                self._failed_scan_origins.pop(job["actor"], None)
            else:
                self._failed_goals[key] = (list(job["goal_xy"]), self.time)
            self._candidate_cache = None
        feedback = job.get("navigation_execution")
        if feedback:
            feedback.update(status=status.lower(), terminal_reason=reason, time=self.time,
                measured_pose=list(self._measured[job["actor"]]["pose"]),
                replanning_attempts=job.get("nav2_replan_attempts", 0))
            if status != "SUCCEEDED" and not feedback.get("recovery_required"):
                feedback["recovery_required"] = "observe_then_replan_or_request_guarded_recovery"
            self._navigation_execution_latest[job["actor"]] = {
                "actor": job["actor"], "target": job["command"]["target"], **copy.deepcopy(feedback)}
        result = super()._finish(job, status, reason)
        if feedback and self._recent and self._recent[-1].get("job_id") == job["id"]:
            self._recent[-1]["navigation_execution"] = copy.deepcopy(feedback)
        if job.get("clearance_recovery") and status == "SUCCEEDED":
            self._hold_targets[job["actor"]] = list(self._measured[job["actor"]]["pose"])
        return result

    def _check_completion(self):
        if self.mode != "SPLIT" or self.jobs or self.fatal_error:
            self._quiet_since = None
            return
        start_checks = {a: self.shared_map.start_clearance(a, self._measured[a]["pose"][:2], peer_clearance=False)
                        for a in ("A", "B")}
        if any(check["status"] != "clear" for check in start_checks.values()):
            self._quiet_since = None
            self._completion = {"no_actionable_frontiers": False, "quiet_seconds": 0.,
                "start_assessments": start_checks, "reason": "CURRENT_START_BLOCKED_FRONTIER_EXHAUSTION_UNASSESSABLE"}
            return
        # Assignment cooldowns and peer reservations are not evidence that an
        # unknown frontier vanished. Completion uses unfiltered map frontiers.
        raw = [c for a in ("A", "B") for c in self.shared_map.frontiers(a, self._measured[a]["pose"][:2],
                    now=self.time, excluded=(), limit=100, peer_clearance=False)]
        interior = [c for c in raw if not self.doorway or
                    self._deployment_coordinates(c["xy"])[0]>=self.doorway["forward_m"]+.4]
        active = sum(c.get("gain", 0)>=self.exploration_config["minimum_frontier_gain"] for c in interior)
        # Use the same permanent information-gain threshold as assignment.
        # Low-gain discretization remnants are explicitly reported, never
        # silently called a complete map of the hidden world.
        self._completion = {"raw_reachable_frontiers": len(raw),
            "interior_frontiers": len(interior), "actionable_frontiers": active,
            "below_gain_threshold_frontiers": len(interior)-active,
            "minimum_frontier_gain": self.exploration_config["minimum_frontier_gain"],
            "no_actionable_frontiers": active == 0, "quiet_seconds": 0.,
            "meaning": "policy_frontier_exhaustion; not proof of hidden whole-building completeness"}
        self._quiet_since = self.time if self._quiet_since is None else self._quiet_since
        if active or self.shared_map.last_new_cells > 2:
            self._quiet_since = None
            return
        distances = {a: self._distance[a]-self._split_distance_origin[a] for a in ("A", "B")}
        sufficient = (self.entry_crossed and self.shared_map.snapshot()["observed_area_m2"] >= self.exploration_config["minimum_observed_area_m2"]
            and all(x >= self.exploration_config["minimum_independent_distance_m"] for x in distances.values())
            and all(x >= self.exploration_config["minimum_independent_frames"] for x in self._independent_frames.values()))
        self._completion.update({"quiet_seconds": self.time-self._quiet_since,
            "independent_distance_m": distances, "independent_frames": dict(self._independent_frames),
            "sufficient_observed_evidence": sufficient,
            "meaning": "policy_frontier_exhaustion; not proof of hidden whole-building completeness"})
        if sufficient and self.time-self._quiet_since >= self.exploration_config["completion_quiet_seconds"]:
            self._exploration_complete = True
            self.phase = "completed"
            self._tasks["map_unknown_interior"].update(status="done", completed_at=self.time)
            self._emit("exploration_completed", **copy.deepcopy(self._completion))

    def metrics(self):
        result = super().metrics()
        result["success"] = self.done
        result["exploration"] = {"phase": self.phase, "entry_crossed": self.entry_crossed,
            "doorway": copy.deepcopy(self.doorway), "common_origin": copy.deepcopy(self.common_origin),
            "map": self.shared_map.snapshot(now=self.time), "completion": copy.deepcopy(self._completion),
            "independent_frames": dict(self._independent_frames),
            "environment_map_prior_supplied": False, "localization": "ideal_map_pose_not_SLAM"}
        return result
