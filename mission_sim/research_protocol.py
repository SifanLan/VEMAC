"""Measured three-stage commissioning over the observation-only team runtime.

The operator requests a topology sequence.  That sequence is a task prior, not
an inferred claim that only one morphology can pass this field.  Map cells,
ordinary routes and configuration clearances still come from onboard samples.
The stair skill's surveyed fixture is a separately declared commissioning prior.
"""
from __future__ import annotations

import copy
import math


STAGES = (
    ("split_mapping", "分体建图"),
    ("combined_obstacle", "合体通过完整楼梯"),
    ("split_corner", "分体通过狭窄直角路段"),
)


class ResearchProtocolMissionMixin:
    """Put before ResearchTerrainMissionMixin and FlexibleTopologyMission."""

    def __init__(self, scenario, *args, **kwargs):
        config = copy.deepcopy(scenario.get("research_protocol", {}))
        if config.get("kind") != "explicit_three_stage_commissioning" or not config.get("enabled"):
            raise ValueError("Research protocol must be explicitly enabled and identified")
        self.research_protocol_config = config
        self._research_phase = "enter_and_split"
        self._research_stage = 0
        self._research_stage_rows = [dict(id=i, label=l, status="pending", completed_at=None,
                                         evidence_ids=[]) for i, l in STAGES]
        self._research_stage_rows[0]["status"] = "active"
        self._research_event_started = False
        self._research_first_split_epoch = None
        self._research_stair_result = None
        self._research_corner_passed = {"A": False, "B": False}
        self._research_corner_trace = {"A": [], "B": []}
        self._research_corner_witnesses = {a: {"horizontal": None, "vertical": None, "exit": None}
                                            for a in ("A", "B")}
        self._research_frame_origin = {"A": 0, "B": 0}
        super().__init__(scenario, *args, **kwargs)
        # The new request is a locomotion/mapping commissioning task; device
        # identities remain observable extras, not hidden completion hurdles.
        self._tasks = {"research_"+i: {"id": "research_"+i, "node": "deployment",
            "requires": "ANY", "duration": 0., "status": "pending", "depends_on": [],
            "verification": {"kind": "measured_research_protocol_stage", "stage_id": i}}
            for i, _ in STAGES}

    @property
    def done(self):
        return self._research_phase == "complete" and not self.jobs and not self.fatal_error

    def _check_task_completion(self):
        # Original device-task success must not terminate this longer request.
        return None

    def _check_completion(self):
        # Frontier exhaustion belongs to the old standalone mapping experiment.
        # Here mapping is one measured subtask of the longer public protocol.
        self._completion = {"scope": "explicit_research_protocol_stage",
                            "whole_building_mapping_claim": False}

    def _research_evidence_ids(self):
        rows = getattr(self.perception, "evidence", {})
        return [identifier for identifier, row in rows.items()
                if row.get("epoch") == self.epoch][-16:]

    def _research_complete_stage(self, metrics):
        row = self._research_stage_rows[self._research_stage]
        row.update(status="done", completed_at=self.time,
                   evidence_ids=self._research_evidence_ids(), metrics=copy.deepcopy(metrics))
        self._tasks["research_"+row["id"]].update(status="done", completed_at=self.time)
        self._emit("stage_completed", stage_id=row["id"], label=row["label"],
                   metrics=copy.deepcopy(metrics), evidence_ids=list(row["evidence_ids"]),
                   verification="measured_physical_motion_and_actual_sensor_frames_not_model_text")
        self._research_stage += 1
        if self._research_stage < len(self._research_stage_rows):
            next_row = self._research_stage_rows[self._research_stage]
            next_row["status"] = "active"
            self._emit("stage_entered", stage_id=next_row["id"], label=next_row["label"],
                       source="explicit_operator_commissioning_protocol")

    def _research_mapping_metrics(self):
        origin = self._split_distance_origin or dict(self._distance)
        return {"independent_distance_m": {a: self._distance[a]-origin[a] for a in ("A", "B")},
            "independent_sensor_frames": dict(self._independent_frames),
            "observed_map_area_m2": self.shared_map.snapshot(now=self.time)["observed_area_m2"],
            "map_revision": self.shared_map.revision, "localization": "ideal_pose_not_SLAM",
            "whole_building_mapping_claim": False}

    def _research_first_exit_clearance(self):
        # A must leave space for B to emerge from the single-lane corridor.
        # This is an operator-protocol completion margin, never a generated
        # goal or a claim about an unobserved terminal-room support surface.
        return max(.8, self.parameters["minimum_separation"]+.2)

    def _research_corner_layout(self):
        surfaces = {row["id"]: row for row in self.research_protocol_config["support_surfaces"]}
        horizontal = surfaces["upper_horizontal_corridor"]["bounds_xy"]
        vertical = surfaces["upper_vertical_corridor"]["bounds_xy"]
        terminal = surfaces["upper_terminal_room"]["bounds_xy"]
        # The support service partitions the shared corner into nonoverlapping
        # rectangles. The horizontal leg includes their common corner area.
        horizontal = [horizontal[0], horizontal[1], vertical[2], horizontal[3]]
        return horizontal, vertical, terminal

    @staticmethod
    def _research_inside(rectangle, pose, margin=0.):
        return (rectangle[0]+margin <= pose[0] <= rectangle[2]-margin
                and rectangle[1]+margin <= pose[1] <= rectangle[3]-margin)

    def _research_exit_space(self, actor):
        """Evaluate the current terminal-room clearance, never create a goal."""
        _, vertical, terminal = self._research_corner_layout()
        pose = self._measured[actor]["pose"]
        # Distance to the real corridor mouth segment, rather than requiring
        # the actor to remain inside its narrow X projection after exiting.
        mouth_x = min(vertical[2], max(vertical[0], pose[0]))
        distance = math.hypot(pose[0]-mouth_x, pose[1]-vertical[3])
        other = self._measured["B" if actor == "A" else "A"]
        separation = math.dist(pose[:2], other["pose"][:2])
        inside = self._research_inside(terminal, pose, self.shared_map._radius(actor))
        partner_safe = bool(other.get("active") and separation >= self.parameters["minimum_separation"]+.1)
        return {"clear": bool(inside and partner_safe and distance >= self._research_first_exit_clearance()),
                "inside_terminal_support": inside, "distance_to_corridor_mouth_m": distance,
                "minimum_clearance_m": self._research_first_exit_clearance(),
                "partner_separation_m": separation, "partner_safe": partner_safe,
                "source": "current_measured_pose_and_declared_commissioning_support_not_a_navigation_goal"}

    def _research_corner_witness(self, actor, state):
        own = [(identifier, row) for identifier, row in getattr(self.perception, "evidence", {}).items()
               if row.get("actor") == actor and row.get("carrier") == actor
               and row.get("epoch") == self.epoch and row.get("time", float("inf")) <= self.time]
        own.sort(key=lambda item: item[1]["time"])
        return {"time": self.time, "pose": list(state["pose"]), "z": state["z"],
                "evidence_ids": [identifier for identifier, _ in own[-3:]],
                "independent_sensor_frames": self._independent_frames[actor]-self._research_frame_origin[actor],
                "source": "measured_root_feedback_and_own_acquisition_counter"}

    def _research_share_verified_exit(self):
        """Remember A's actual verified place for B; never derive a gate pose."""
        goal_id = "research_verified_A_exit"
        if self.navigation_goals.get(goal_id) is not None:
            return
        evidence = [(identifier, row) for identifier, row in self.perception.evidence.items()
                    if row.get("actor") == "A" and row.get("carrier") == "A"
                    and row.get("epoch") == self.epoch
                    and 0 <= self.time-row.get("time", math.inf) <= self.shared_map.config["ttl"]]
        evidence.sort(key=lambda item: item[1]["time"])
        if not evidence:
            return  # A measured pass without a real acquisition is no shared observed goal.
        goal = self.register_navigation_goal(goal_id, pose=list(self._measured["A"]["pose"]),
            source="verified_exit", actors=("B",), source_actor="A",
            evidence_ids=tuple(identifier for identifier, _ in evidence[-3:]),
            task_id="research_split_corner")
        self._emit("verified_exit_navigation_goal_shared", goal_id=goal_id,
                   pose=list(goal["pose"]), evidence_ids=list(goal["evidence_ids"]),
                   source_actor="A", target_actor="B", map_cells_created=0,
                   route_authorized=False)

    def _research_advance(self):
        if not self._research_event_started:
            self._research_event_started = True
            self._emit("stage_entered", stage_id=STAGES[0][0], label=STAGES[0][1],
                       source="explicit_operator_commissioning_protocol")
        if self.mode == "SPLIT" and self._research_first_split_epoch is None:
            self._research_first_split_epoch = self.epoch
            self._research_phase = "independent_mapping"
        if self._research_phase == "independent_mapping":
            metrics = self._research_mapping_metrics()
            c = self.research_protocol_config
            enough = (all(d >= c.get("minimum_independent_distance_m", 1.2)
                          for d in metrics["independent_distance_m"].values())
                and all(n >= c.get("minimum_independent_frames", 6)
                        for n in metrics["independent_sensor_frames"].values())
                and metrics["observed_map_area_m2"] >= c.get("minimum_observed_area_m2", 35.))
            if enough and not self.jobs:
                self._research_complete_stage(metrics)
                self._research_phase = "rendezvous_for_obstacle"
        if self._research_phase == "rendezvous_for_obstacle" and self.mode == "COMBINED":
            self._research_phase = "combined_approach"
        if self._research_phase in ("combined_approach", "combined_obstacle"):
            results = [e for e in self.events if e.get("type") == "motion_skill_result"
                       and e.get("status") == "SUCCEEDED" and e.get("actor") == "AB"]
            if results and not self.jobs:
                self._research_stair_result = copy.deepcopy(results[-1])
                self._research_complete_stage({"motion_skill_result": copy.deepcopy(results[-1]),
                    "physical_state": copy.deepcopy(self._measured["AB"]),
                    "source": "actual_motion_skill_endpoint_and_wheel_support_verification",
                    "AB_exclusive_capability_claim": False})
                self._research_phase = "upper_split"
        if self._research_phase == "upper_split" and self.mode == "SPLIT":
            self._research_phase = "narrow_corner"
            self._research_frame_origin = dict(self._independent_frames)
        if self._research_phase == "narrow_corner" and self.mode == "SPLIT":
            # Gates verify traversal; shared goal coordinates come only from
            # the actor's actual measured place after that verification.
            gates = self.research_protocol_config["corner_evaluation"]
            horizontal, vertical, terminal = self._research_corner_layout()
            for actor in ("A", "B"):
                state = self._measured[actor]
                pose = state["pose"]
                trace = self._research_corner_trace[actor]
                if not trace or math.dist(trace[-1]["pose"][:2], pose[:2]) >= .15:
                    trace.append({"time": self.time, "pose": list(pose), "z": state.get("z")})
                fresh = self._independent_frames[actor]-self._research_frame_origin[actor] >= 3
                support_z = self.research_protocol_config["support_surfaces"][0]["support_z"]
                healthy = bool(state.get("upright") and state.get("active") and
                               support_z+.15 <= state.get("z", -math.inf) <= support_z+.85)
                witnesses = self._research_corner_witnesses[actor]
                if fresh and healthy:
                    if witnesses["horizontal"] is None and self._research_inside(horizontal, pose):
                        witnesses["horizontal"] = self._research_corner_witness(actor, state)
                    if (witnesses["horizontal"] is not None and witnesses["vertical"] is None
                            and witnesses["horizontal"]["time"] < self.time
                            and self._research_inside(vertical, pose)
                            and horizontal[3]+.3 <= pose[1] < gates["exit_y_min"]):
                        witnesses["vertical"] = self._research_corner_witness(actor, state)
                    if (witnesses["vertical"] is not None and witnesses["exit"] is None
                            and witnesses["vertical"]["time"] < self.time
                            and vertical[0] <= pose[0] <= vertical[2] and pose[1] >= gates["exit_y_min"]):
                        witnesses["exit"] = self._research_corner_witness(actor, state)
                exited = witnesses["exit"] is not None
                room_clear = self._research_exit_space(actor)["clear"] if actor == "A" else self._research_inside(terminal, pose)
                if exited and room_clear and fresh and healthy:
                    self._research_corner_passed[actor] = True
                    if actor == "A":
                        self._research_share_verified_exit()
            prerequisites = (not getattr(self, "_corridor_enabled", False) or
                             all(getattr(self, "_corridor_witnesses", {}).get(k)
                                 for k in ("entered", "turn_constrained", "decision", "separated")))
            if all(self._research_corner_passed.values()) and not self.jobs and prerequisites:
                self._research_complete_stage({"passed_actors": dict(self._research_corner_passed),
                    "measured_corner_traces": copy.deepcopy(self._research_corner_trace),
                    "ordered_corner_witnesses": copy.deepcopy(self._research_corner_witnesses),
                    "first_actor_exit_clearance": self._research_exit_space("A"),
                    "new_independent_sensor_frames": {a: self._independent_frames[a]-self._research_frame_origin[a]
                                                       for a in ("A", "B")},
                    "AB_infeasibility_claim": False})
                self._research_phase = "complete"

    def update(self, states, dt):
        result = super().update(states, dt)
        self._research_advance()
        return result

    def ingest(self, frames, states=None):
        result = super().ingest(frames, states)
        self._research_advance()
        return result

    def _research_entry_candidates(self):
        if self._research_phase not in ("combined_approach", "combined_obstacle") or self.jobs:
            return []
        offer = self.research_terrain_offer()
        if offer.get("enabled"):
            return []
        pose = offer.get("entry_pose")
        if not pose or self.mode != "COMBINED":
            return []
        plan = self._observed_goal_plan("AB", {"xy": list(pose[:2]), "yaw": pose[2],
            "kind": "observed_commissioned_skill_entry", "epoch": self.epoch})
        if plan.get("status") != "clear":
            return []
        ident = "AB:observed_commissioned_stair_entry"
        evidence = sorted({row.get("evidence_id") for xy in plan.get("path", [])
                           if (row := self.shared_map.shared_grid.get(self.shared_map.cell_key(xy)))
                           and row.get("evidence_id")})
        row = {"id": ident, "actor": "AB", "xy": list(pose[:2]), "yaw": pose[2],
            "frontier_xy": list(pose[:2]), "kind": "observed_commissioned_skill_entry",
            "gain": 0, "score": 100., "cost": plan.get("cost", 0.), "epoch": self.epoch,
            "observed_at": self.time, "evidence_ids": evidence,
            "source": "declared_skill_entry_with_actual_observed_free_route_not_inferred_stair_geometry"}
        self._candidate_records[ident] = row
        self.graph["nodes"][ident] = {"xy": list(pose[:2]), "yaw": pose[2], "support_z": 0.,
                                       "source": row["source"]}
        return [row]

    def _split_preparation_candidates(self):
        if self._research_phase != "upper_split":
            return super()._split_preparation_candidates()
        if self.mode != "COMBINED" or self.jobs:
            return []
        offer = self._split_offer()
        if offer.get("enabled") or offer.get("reason") == "WAIT_FOR_MEASURED_STOP":
            return []
        position = self._measured["AB"]["pose"][:2]
        support = getattr(self, "support_map", None)
        if support is None:
            return []
        source_height = support.height_at(position)
        if source_height <= .1:
            return []
        choices = sorted((self.shared_map.cell_xy(key) for key, row in self.shared_map.shared_grid.items()
                          if row.get("state") == "free" and not row.get("conflict")),
                         key=lambda xy: math.dist(xy, position))
        for xy in choices:
            if math.dist(xy, position) < .3 or abs(support.height_at(xy)-source_height) > .01:
                continue
            if not support.constant_height_segment(position, xy):
                continue
            if self.shared_map.clearance_region(xy, self.exploration_config["minimum_split_clearance_m"],
                                                now=self.time).get("status") != "clear":
                continue
            # Keep a longitudinal withdrawal on the actual upper landing.
            headings = (self._measured["AB"]["pose"][2], 0., math.pi/2)
            for yaw in headings:
                reach = .5*self.parameters["split_clearance_distance"]+.40
                endpoints = [[xy[0]+sign*reach*math.cos(yaw), xy[1]+sign*reach*math.sin(yaw)]
                             for sign in (-1, 1)]
                if any(not support.constant_height_segment(xy, end) for end in endpoints):
                    continue
                measurement = self._withdrawal_measurement([*xy, yaw])
                if measurement["unknown_or_stale_cells"] or measurement["occupied_cells"]:
                    continue
                plan = self.shared_map.plan_path("AB", position, xy, now=self.time)
                if plan.get("status") != "clear":
                    continue
                ident = f"AB:observed_upper_split_preparation:{self.shared_map.cell_key(xy)}"
                candidate = {"id": ident, "actor": "AB", "xy": list(xy), "yaw": yaw,
                    "gain": 0, "cost": plan["cost"], "score": 100., "kind": "observed_split_preparation",
                    "epoch": self.epoch, "observed_at": self.time,
                    "evidence_ids": list(measurement["evidence_ids"]),
                    "source": "actual_observed_upper_support_with_declared_height_reference; withdrawal_rechecked_at_arrival"}
                self._candidate_records[ident] = candidate
                self.graph["nodes"][ident] = {"xy": list(xy), "yaw": yaw, "support_z": source_height,
                                              "source": candidate["source"]}
                return [candidate]
        return []

    def _goal_yaw(self, candidate):
        if candidate.get("kind") == "observed_commissioned_skill_entry":
            return candidate["yaw"]
        return super()._goal_yaw(candidate)

    def observe(self):
        observation = super().observe()
        entry = self._research_entry_candidates()
        if entry:
            observation["exploration"]["candidates"]["AB"] = entry + observation["exploration"]["candidates"].get("AB", [])
            # These candidates are generated after the base role snapshots.
            # Publish the SAME measured-map route to their read-only graphs;
            # otherwise the advertised evaluate_route target cannot resolve.
            # This adds no surveyed stair edge or execution permission.
            source = self.robots["AB"]["node"]
            for role, view in observation.get("perception", {}).get("roles", {}).items():
                if role in ("A", "B"):
                    continue
                graph = view.setdefault("graph", {"nodes": {}, "edges": []})
                graph["nodes"][source] = copy.deepcopy(self.graph["nodes"][source])
                for candidate in entry:
                    identifier = candidate["id"]
                    graph["nodes"][identifier] = copy.deepcopy(self.graph["nodes"][identifier])
                    graph["edges"] = [edge for edge in graph["edges"]
                        if {edge.get("a"), edge.get("b")} != {source, identifier}]
                    graph["edges"].append({"a": source, "b": identifier,
                        "length": candidate["cost"], "requires": "COMBINED", "blocked": False,
                        "status": "observed_clear", "source": "shared_sensor_grid_astar",
                        "evidence_ids": list(candidate["evidence_ids"]),
                        "epoch": self.epoch, "observed_at": self.time,
                        "scope": "observed_flat_approach_only_not_stair_execution_authority"})
            observation["graph"] = copy.deepcopy(observation["perception"]["roles"]["coordinator"]["graph"])
        progress = {"mapping": self._research_mapping_metrics(),
            "stair_motion_succeeded": self._research_stair_result is not None,
            "corner_passed_actors": dict(self._research_corner_passed),
            "first_actor_exit_clearance": {
                "actor": "A", "minimum_exit_clearance_m": self._research_first_exit_clearance(),
                "verified": self._research_corner_passed["A"],
                "ordered_exit_recorded": self._research_corner_witnesses["A"]["exit"] is not None,
                "clearance_scope": "distance_from_corridor_mouth_within_terminal_support_and_partner_separation",
                "reason": "first_actor_must_clear_the_exit_before_second_actor_enters_the_single_lane",
                "shared_navigation_goal_id": ("research_verified_A_exit" if
                    self.navigation_goals.get("research_verified_A_exit") is not None else None),
                "goal_source": "verified_actual_A_place_and_current_observed_map_route"}}
        public = {"kind": "explicit_operator_requested_topology_sequence",
            "phase": self._research_phase, "stages": copy.deepcopy(self._research_stage_rows),
            "progress": progress, "requirements": {key: self.research_protocol_config.get(key, default)
                for key, default in (("minimum_independent_distance_m", 1.2),
                                     ("minimum_independent_frames", 6), ("minimum_observed_area_m2", 35.))},
            "terrain_offer": self.research_terrain_offer(),
            "scope": {"environment_map_source": "actual_onboard_returns_only",
                "stair_fixture": "explicit_surveyed_skill_prior_not_a_sensor_discovery",
                "topology_order": "operator_request_not_inferred_unique_optimum",
                "corner_route": "choose_current_observed_candidates; no_authored_waypoints",
                "localization": "ideal_common_map_pose_not_SLAM",
                "AB_superiority_proven": False, "AB_corner_impossibility_proven": False}}
        observation["flexible_topology"]["research_protocol"] = copy.deepcopy(public)
        observation["research_protocol"] = copy.deepcopy(public)
        for role, view in observation.get("perception", {}).get("roles", {}).items():
            view["flexible_topology"]["research_protocol"] = copy.deepcopy(public)
            actors = (role,) if role in ("A", "B", "AB") else ("A", "B", "AB")
            view["exploration"]["candidates"] = {a: copy.deepcopy(observation["exploration"]["candidates"].get(a, []))
                                                   for a in actors}
        return observation

    snapshot = observe

    def submit(self, command):
        if isinstance(command, dict):
            skill = command.get("skill")
            phase = self._research_phase
            allowed = {
                "dock": ("rendezvous_for_obstacle",),
                "assemble": ("rendezvous_for_obstacle",),
                "plan_rendezvous": ("rendezvous_for_obstacle",),
                "split": ("enter_and_split", "upper_split", "upper_route_assessment"),
                "run_motion_skill": ("combined_approach", "combined_obstacle"),
            }
            if skill in allowed and phase not in allowed[skill]:
                return self._reject(command, "RESEARCH_PROTOCOL_PHASE_REQUIRES_DIFFERENT_ACTION")
            if phase == "narrow_corner" and skill in ("navigate", "observe"):
                leader = "A" if not self._research_corner_passed["A"] else "B"
                if (command.get("actor") != leader or (leader == "B"
                        and any(job.get("actor") == "A" for job in self.jobs.values()))):
                    return self._reject(command, "RESEARCH_SINGLE_LANE_WAIT_FOR_LEADING_ACTOR")
        return super().submit(command)

    def metrics(self):
        result = super().metrics()
        result["success"] = self.done
        result["research_protocol"] = {"phase": self._research_phase,
            "kind": "explicit_three_stage_commissioning", "stages": copy.deepcopy(self._research_stage_rows),
            "mapping": self._research_mapping_metrics(), "corner_passed_actors": dict(self._research_corner_passed),
            "AB_superiority_proven": False, "unknown_geometry_full_autonomy_claim": False}
        return result
