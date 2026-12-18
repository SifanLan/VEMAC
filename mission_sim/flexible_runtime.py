"""Unknown-map task execution with persistent shared evidence and composition.

Scene objects are accepted by the renderer, never by this mission. Goals name
identities only. Revisit poses are actual previous observer poses, not object
surface coordinates or authored viewpoints. Terrain without a validated
observed execution contract remains unavailable.
"""
from __future__ import annotations

import copy
import math

from .exploration_runtime import ExplorationMission
from .grounded_runtime import GroundedMission
from .live_runtime import LiveMission, _clip, _wrap
from .flexible_world import FlexibleWorldMemory
from .visited_places import VisitedObservationPlaces
from .reconfiguration_workflow import ReconfigurationWorkflowMixin
from .observed_free_places import observed_free_space_places
from .task_graph import task_graph_snapshot, task_readiness, validate_task_graph, task_dependency_ids
from .configuration_planner import (ConfigurationPlanner, assess_task_capability,
                                    task_evidence_check, validate_task_requirements)


class FlexibleTopologyMission(ReconfigurationWorkflowMixin, ExplorationMission):
    def __init__(self, scenario, perception, seed=0, output_dir=None):
        if scenario.get("support_surfaces") or scenario.get("motion_segments"):
            raise ValueError("Unknown flexible missions do not accept surveyed support or motion routes")
        public = copy.deepcopy({key: value for key, value in scenario.items()
                                if key not in ("inspection_targets", "private_layout", "evaluation", "obstacles")})
        super().__init__(public, perception, seed, output_dir)
        source = scenario.get("flexible_topology", {})
        goal = source.get("goal", {})
        targets = goal.get("target_ids", [])
        known = {row["entity_id"] for row in getattr(perception, "catalogue", [])}
        if not targets or len(set(targets)) != len(targets) or any(t not in known for t in targets):
            raise ValueError("Flexible goals require unique declared visual identities")
        count = goal.get("min_observations", 2)
        if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= 8:
            raise ValueError("Visual goals require two to eight independent fresh frames")
        allowed = goal.get("allowed_states", ["red", "green", "dark"])
        if not isinstance(allowed, list) or not allowed or set(allowed)-{"red", "green", "dark"}:
            raise ValueError("Goal states must be observable indicator colors")
        self.flexible_config = {
            "minimum_task_map_area_m2": float(source.get("minimum_task_map_area_m2", 20.)),
            "completion_scope": source.get("completion_scope", "task_scoped_observed_mapping"),
            "require_independent_split_mapping": source.get("require_independent_split_mapping", True),
        }
        if not isinstance(self.flexible_config["require_independent_split_mapping"], bool):
            raise ValueError("require_independent_split_mapping must be a boolean")
        self.world_memory = FlexibleWorldMemory()
        self.visited_observation_places = VisitedObservationPlaces()
        self._visited_place_binding_context = None
        self._visited_place_history_imported = False
        self._observed_free_places = {}
        self._observed_free_place_checks = {}
        self._observer_sites = {}
        self._inspection_failures = {}
        self._rendezvous_site = None
        self._assembly_workflow = None
        self._assembly_sequence = 0
        self._assembly_dispatching = False
        self._rendezvous_revision = 0
        self._failed_rendezvous_signature = None
        self._rendezvous_search_diagnostics = None
        self._traffic_yields = {}
        self._support_observation_needs = {}
        self._task_scoped_complete = False
        for entity in targets:
            self._tasks["inspect_"+entity] = {
                "id": "inspect_"+entity, "node": "deployment", "requires": "ANY", "duration": .5,
                "status": "pending", "depends_on": [], "released_at": 0.,
                "verification": {"kind": "visual_indicator", "entity_id": entity,
                                 "allowed_states": list(allowed), "min_observations": count},
                "node_meaning": "placeholder_until_an_actual_observer_pose_is_selected",
            }
        contracts = source.get("task_contracts", {})
        if not isinstance(contracts, dict):
            raise ValueError("flexible_topology.task_contracts must map existing task ids to constraints")
        fields = {"after", "depends_on", "requires", "allowed_actors", "required_capabilities",
                  "resource_requirements", "evidence_requirements"}
        for task_id, contract in contracts.items():
            if (task_id not in self._tasks or task_id == "map_unknown_interior"
                    or not isinstance(contract, dict) or set(contract)-fields):
                raise ValueError("Task contracts may only constrain declared device tasks")
            normalized = copy.deepcopy(contract)
            if "after" in contract or "depends_on" in contract:
                normalized["after"] = task_dependency_ids(contract)
                normalized["depends_on"] = list(normalized["after"])
            self._tasks[task_id].update(normalized)
        # This is the aggregate task's actual completion dependency, not a new
        # prerequisite forcing a robot or morphology to perform inspections.
        self._tasks["map_unknown_interior"]["depends_on"] = ["inspect_"+entity for entity in targets]
        self._tasks["map_unknown_interior"]["after"] = ["inspect_"+entity for entity in targets]
        validate_task_graph(self._tasks)
        for task in self._tasks.values():
            validate_task_requirements(task)
        self.configuration_planner = ConfigurationPlanner(source.get("planner", {}))
        self.configuration_planner.update_mode(self.mode, self.time)

    def update(self, states, dt):
        result = super().update(states, dt)
        self._current_rendezvous_site()
        if hasattr(self, "configuration_planner"):
            self.configuration_planner.update_mode(self.mode, self.time)
        self._advance_assembly_workflow()
        return result

    def _task_admission(self, task, actor):
        dependency = task_readiness(self._tasks, task["id"], now=self.time)
        if not dependency["ready"]:
            return {"allowed": False, "reason": dependency["reason"], "blocked_by": dependency["blocked_by"]}
        capability = assess_task_capability(task, actor, getattr(self, "_motion_skill_package", None))
        if not capability["allowed"]:
            return capability
        return task_evidence_check(task, actor, self.perception.evidence, now=self.time, epoch=self.epoch,
            visual_records=self.perception.visible_visual_records("coordinator", now=self.time, epoch=self.epoch))

    def _actor_capabilities(self):
        package = getattr(self, "_motion_skill_package", None)
        result = {actor: {"actor": actor, "module_ids": ["A", "B"] if actor == "AB" else [actor],
            "active": self.robots[actor]["active"],
            "basic_skills": {skill: {"level": "declared", "source": "guarded_runtime_interface",
                "scope": "not_a_measured_terrain_or_reliability_claim"}
                for skill in ("navigate", "observe", "inspect", "dock" if actor != "AB" else "split")},
            "catalogue_attached": package is not None,
            "tasks": {task["id"]: assess_task_capability(task, actor, package)
                      for task in self._tasks.values() if task["status"] != "hidden"}}
            for actor in ("A", "B", "AB")}
        visual = self.perception.visible_visual_records("coordinator", now=self.time, epoch=self.epoch)
        for actor, card in result.items():
            for task_id, assessment in card["tasks"].items():
                assessment["evidence_check"] = task_evidence_check(self._tasks[task_id], actor,
                    self.perception.evidence, now=self.time, epoch=self.epoch, visual_records=visual)
        return result

    @property
    def done(self):
        return bool(self._task_scoped_complete and not self.jobs and not self._assembly_active() and not self.fatal_error)

    def ingest(self, frames, states=None):
        frames = list(frames)
        super().ingest(frames, states)
        self._remember_visited_observation_places(frames)
        changes = self.world_memory.ingest(frames, perception=self.perception, shared_map=self.shared_map,
            points_by_evidence=getattr(self.perception, "latest_geometry_points", {}))
        for row in changes:
            self._emit("shared_environment_updated", update=copy.deepcopy(row))
        ids = {f["id"]: f for f in frames}
        for record in getattr(self.perception, "visual_records", []):
            frame = ids.get(record.get("evidence_id"))
            if frame is None or not record.get("identity_confirmed"):
                continue
            carrier = frame.get("carrier", frame["actor"])
            measured = (states or self._measured).get(carrier, {})
            if not measured.get("active"):
                continue
            key = (record["entity_id"], frame["actor"])
            site = {"pose": list(measured["pose"]), "time": frame["time"],
                    "evidence_id": frame["id"], "source_actor": frame["actor"], "carrier": carrier,
                    "usable": bool(record.get("usable")), "epoch": frame.get("epoch"),
                    "source": "actual_measured_observer_pose_not_authored_viewpoint"}
            old = self._observer_sites.get(key)
            if old is None or site["usable"] or not old["usable"]:
                self._observer_sites[key] = site
        self._check_task_completion()

    def _remember_visited_observation_places(self, frames):
        memory = self.visited_observation_places
        self._sync_visited_place_bindings()
        if self.mode != "SPLIT":
            return
        protected = {self._candidate_records.get(job.get("command", {}).get("target"), {}).get("goal_id")
                     for job in self.jobs.values() if job.get("skill") == "navigate"}
        for frame in frames:
            # The processed evidence must be this very acquisition; catalogue
            # detections or a different frame's pose cannot manufacture places.
            record = self.perception.evidence.get(frame.get("id"))
            if (not record or record.get("actor") != frame.get("actor")
                    or record.get("carrier",record.get("actor")) != frame.get("carrier",frame.get("actor"))
                    or record.get("time") != frame.get("time")
                    or record.get("epoch") != self.epoch
                    or record.get("pose") != frame.get("pose")):
                continue
            place, removed = memory.remember(frame, now=self.time, epoch=self.epoch,
                ttl=self.shared_map.config["ttl"], protected=protected)
            for goal_id in removed:
                self.remove_navigation_goal(goal_id)
            if place is None:
                continue
            self._bind_visited_place_goal(place)
            self._emit("visited_observation_place_shared", place=place,
                       target_actors=self._visited_place_active_actors(),
                       current_route_authorized=False, map_cells_created=0, body_state_writes=0)

    def _visited_place_active_actors(self):
        legal=("AB",) if self.mode=="COMBINED" else ("A","B") if self.mode=="SPLIT" else ()
        return tuple(actor for actor in legal if self.robots[actor].get("active"))

    def restore_historical_visited_places(self):
        """Explicit local-fixture import from disclosed actual map citations.

        These are historical place records only. No acquisition count,
        heartbeat, task witness, current pose or current observation is made.
        """
        if getattr(self,"_visited_place_history_imported",False):
            return {"restored":0,"reason":"HISTORICAL_PLACES_ALREADY_IMPORTED"}
        restored=0
        records=sorted(self.shared_map.evidence.items(),key=lambda item:item[1].get("time",math.inf))
        for identifier,record in records:
            if record.get("historical_import") is not True:
                continue
            place,removed=self.visited_observation_places.remember({**record,"id":identifier},
                now=self.time,epoch=record.get("epoch"),ttl=self.shared_map.config["ttl"],historical_citation=True)
            for goal_id in removed:
                self.remove_navigation_goal(goal_id)
            if place is not None:
                restored+=1
        self._visited_place_binding_context=None
        self._sync_visited_place_bindings()
        self._visited_place_history_imported=True
        return {"restored":restored,"source":"explicit_imported_historical_actual_acquisition_citations",
                "current_acquisitions_created":0,"heartbeats_created":0,"stage_witnesses_created":0}

    def _bind_visited_place_goal(self, place):
        actors=self._visited_place_active_actors()
        if not actors:
            return
        # This is a new planning binding of an already proven historical
        # place. The source observation epoch/time are never rewritten.
        self.navigation_goals.register(place["goal_id"],pose=place["pose"],source="observed_place",
            epoch=place["epoch"],observed_at=place["time"],actors=actors,
            source_actor=place["source_actor"],evidence_ids=place["evidence_ids"],
            historical_observation=True,planning_epoch=self.epoch,planning_generation=self.authority_generation)
        self._candidate_cache=None

    def _sync_visited_place_bindings(self):
        memory=getattr(self,"visited_observation_places",None)
        if memory is None:
            return
        context=(self.epoch,self.authority_generation,self.mode,self._visited_place_active_actors())
        if getattr(self,"_visited_place_binding_context",None)==context:
            return
        protected={self._candidate_records.get(job.get("command",{}).get("target"),{}).get("goal_id")
                   for job in self.jobs.values() if job.get("skill")=="navigate"}
        pending=False
        for place in memory.records.values():
            if place["goal_id"] in protected:
                pending=True
                continue
            self._bind_visited_place_goal(place)
        if not pending:
            self._visited_place_binding_context=context

    def _navigation_goal_proposals(self, actor):
        self._sync_visited_place_bindings()
        self._publish_observed_free_space_places(actor)
        goals = super()._navigation_goal_proposals(actor)
        memory = getattr(self, "visited_observation_places", None)
        if memory is None:
            return goals
        regular, visited = [], []
        pose = self._measured[actor]["pose"]
        for goal in goals:
            if (goal["source"] in ("observed_place","observed_free_space_place") and
                    math.dist(pose[:2], goal["pose"][:2]) <= self.parameters["position_tolerance"]):
                # Keep the historical place, but do not repeatedly offer a
                # translation to the anchor the robot already reached.
                continue
            place = memory.records.get(goal["goal_id"])
            if place is None:
                if (goal["source"]=="observed_free_space_place" and
                        (goal.get("planning_epoch")!=self.epoch or goal.get("planning_generation")!=self.authority_generation)):
                    continue
                regular.append(goal)
                continue
            if (actor not in self._visited_place_active_actors()
                    or goal.get("planning_epoch")!=self.epoch
                    or goal.get("planning_generation")!=self.authority_generation
                    or math.dist(pose[:2], place["xy"]) <= self.parameters["position_tolerance"]):
                continue
            identifier = f"{actor}:navigation_goal:{goal['goal_id']}:v{goal['version']}"
            if identifier in self._visited_goals:
                continue
            if any(math.dist(place["xy"], state["pose"][:2]) <
                    self.shared_map._radius(actor)+self.shared_map._radius(peer)+
                    self.shared_map.config.get("peer_margin_m", .1)+.08
                    for peer, state in self._measured.items() if peer != actor and state.get("active")):
                continue
            visited.append(goal)
        # Bound ordinary-route computations, not map support or freshness.
        visited.sort(key=lambda goal: (math.dist(pose[:2], goal["pose"][:2]), -goal["observed_at"]))
        return regular+visited[:12]

    def _publish_observed_free_space_places(self, actor):
        if actor not in self._visited_place_active_actors():
            return
        places,assessment=observed_free_space_places(self,actor)
        if not hasattr(self,"_observed_free_places"):
            self._observed_free_places={};self._observed_free_place_checks={}
        self._observed_free_place_checks[actor]=assessment
        if assessment.get("status")=="waiting":
            return
        selected={place["goal_id"] for place in places}
        for goal_id,place in list(self._observed_free_places.items()):
            if place["actor"]==actor and goal_id not in selected:
                self.remove_navigation_goal(goal_id)
                del self._observed_free_places[goal_id]
        for place in places:
            previous = self._observed_free_places.get(place["goal_id"])
            if previous is None or previous.get("offer_started_at") != place["offer_started_at"]:
                # Lease expiry/rebinding is an explicit retirement, even if
                # the newly proposed cell and pose happen to be identical.
                self.remove_navigation_goal(place["goal_id"])
            goal = self.navigation_goals.register(place["goal_id"],pose=place["pose"],source="observed_free_space_place",
                epoch=place["epoch"],observed_at=place["time"],actors=(actor,),source_actor=place["source_actor"],
                evidence_ids=place["evidence_ids"],historical_observation=True,
                planning_epoch=self.epoch,planning_generation=self.authority_generation)
            place["goal_version"] = goal["version"]
            self._observed_free_places[place["goal_id"]]=place

    def _registered_navigation_candidates(self, actor, active_goals, active_ids):
        rows = super()._registered_navigation_candidates(actor, active_goals, active_ids)
        memory = getattr(self, "visited_observation_places", None)
        if memory is None:
            return rows
        regular, visited = [], []
        for row in rows:
            place = memory.records.get(row.get("goal_id"))
            if place is None:
                free_place=getattr(self,"_observed_free_places",{}).get(row.get("goal_id"))
                if free_place:
                    row.update(real_visited=False,hypothesis=False,
                        observed_at=free_place["offer_started_at"],
                        offer_expires_at=free_place["offer_expires_at"],
                        proposal_ttl_seconds=free_place["offer_lease_seconds"],
                        place_observed_at=free_place["time"],place_observation_epoch=free_place["epoch"],
                        bearing_sector=free_place["bearing_sector"],navigation_requires_current_route=True,
                        source="observed_free_space_place")
                regular.append(row)
                continue
            # A remembered visit is evidence of a place, not proof of its
            # current route. Require the original fresh full-route guard too.
            plan = self._observed_goal_plan(actor, row)
            if plan.get("status") != "clear" or any(
                    self.shared_map.navigation_check(actor, a, b, now=self.time, require_fresh=True)["status"] != "clear"
                    for a,b in zip(plan["path"], plan["path"][1:])):
                continue
            row.update(real_visited=True, hypothesis=False,
                place_observed_at=place["time"], place_observation_epoch=place["epoch"],
                navigation_requires_current_route=True,
                source="persistent_actual_visited_observation_place")
            visited.append(row)
        return regular+sorted(visited,key=lambda row:row["cost"])[:4]

    def _check_task_completion(self):
        goals = [t for t in self._tasks.values() if t["id"] != "map_unknown_interior"]
        independent = (self._split_distance_origin is not None and
            all(self._distance[a]-self._split_distance_origin[a] >=
                self.exploration_config["minimum_independent_distance_m"] for a in ("A", "B")) and
            all(self._independent_frames[a] >= self.exploration_config["minimum_independent_frames"] for a in ("A", "B")))
        independent_satisfied = independent or not self.flexible_config["require_independent_split_mapping"]
        sufficient = (self.entry_crossed and independent_satisfied and
            self.shared_map.snapshot()["observed_area_m2"] >= self.flexible_config["minimum_task_map_area_m2"])
        mapped = (self._exploration_complete if self.flexible_config["completion_scope"] == "frontier_exhaustion"
                  else sufficient)
        if goals and all(t["status"] == "done" for t in goals) and mapped and not self._task_scoped_complete:
            self._task_scoped_complete = True
            self._tasks["map_unknown_interior"].update(status="done", completed_at=self.time,
                verification_scope=self.flexible_config["completion_scope"])
            self._emit("flexible_task_verified", scope=self.flexible_config["completion_scope"],
                       whole_building_mapping_claim=False)

    def _inspection_offers(self):
        offers = {}
        for actor, robot in self.robots.items():
            if not robot["active"] or self.mode not in ("SPLIT", "COMBINED"):
                continue
            rows = []
            for task in self._tasks.values():
                if task.get("verification", {}).get("kind") != "visual_indicator" or task["status"] != "pending":
                    continue
                if not self._task_admission(task, actor)["allowed"]:
                    continue
                contract = task["verification"]
                records = self.perception.visible_visual_records("coordinator", now=self.time, epoch=self.epoch)
                own = [r for r in records if r.get("entity_id") == contract["entity_id"]
                       and (r.get("carrier", r.get("actor")) == actor or
                            (actor in ("A", "B") and r.get("actor") == actor and r.get("carrier") != "AB"))]
                # Some legacy visual records omit carrier. Sensor ownership is
                # sufficient only when current physical activation agrees.
                if actor == "AB":
                    own = [r for r in records if r.get("entity_id") == contract["entity_id"]
                           and self.perception.evidence.get(r.get("evidence_id"), {}).get("carrier") == "AB"]
                # An old successful view within the TTL is a revisit hint,
                # not evidence that the current camera still sees the panel.
                latest_times = {}
                for row in own:
                    latest_times[row["actor"]] = max(latest_times.get(row["actor"], -math.inf), row["time"])
                usable = [r for r in own if r["time"] == latest_times[r["actor"]]
                          and r.get("usable") and r.get("indicator_state") in contract["allowed_states"]]
                failed = self._inspection_failures.get((actor, task["id"]))
                fresh_after_failure = not failed or any(r["time"] > failed["time"] and
                    (math.dist(robot["pose"][:2], failed["pose"][:2]) > .25 or
                     abs(_wrap(robot["pose"][2]-failed["pose"][2])) > .25) for r in usable)
                if usable and fresh_after_failure:
                    rows.append({"task_id": task["id"], "entity_id": contract["entity_id"], "enabled": True,
                        "evidence_ids": [r["evidence_id"] for r in usable[-2:]],
                        "command": {"skill": "inspect", "actor": actor, "task_id": task["id"], "expected_epoch": self.epoch},
                        "completion": "new independent local frames after skill start; current frames only justify an attempt"})
            offers[actor] = rows
        return offers

    def _revisit_candidates(self):
        result = {}
        for actor, robot in self.robots.items():
            if not robot["active"] or self.mode not in ("SPLIT", "COMBINED"):
                continue
            rows = []
            for task in self._tasks.values():
                entity = task.get("verification", {}).get("entity_id")
                if not entity or task["status"] != "pending":
                    continue
                for (identity, _), site in self._observer_sites.items():
                    if identity != entity or math.dist(robot["pose"][:2], site["pose"][:2]) < .3:
                        continue
                    failed = self._inspection_failures.get((actor, task["id"]))
                    if failed and math.dist(site["pose"][:2], failed["pose"][:2]) < .3:
                        continue
                    plan = self.shared_map.plan_path(actor, robot["pose"][:2], site["pose"][:2], now=self.time)
                    if plan["status"] != "clear":
                        continue
                    ident = f"{actor}:observed_view:{entity}:{site['source_actor']}"
                    c = {"id": ident, "actor": actor, "xy": site["pose"][:2], "yaw": site["pose"][2],
                         "frontier_xy": site["pose"][:2], "gain": 0, "cost": plan["cost"], "score": 40.-plan["cost"],
                         "kind": "observed_object_revisit", "entity_id": entity, "epoch": self.epoch,
                         "observed_at": self.time, "evidence_ids": [site["evidence_id"]],
                         "source": site["source"], "visibility": "must_be_reobserved_not_guaranteed"}
                    self._candidate_records[ident] = c
                    self.graph["nodes"][ident] = {"xy": list(c["xy"]), "yaw": c["yaw"], "support_z": 0.,
                        "source": site["source"]}
                    rows.append(c)
            result[actor] = sorted(rows, key=lambda r: r["score"], reverse=True)[:4]
        return result

    def _goal_yaw(self, candidate):
        if candidate.get("kind") in ("observed_object_revisit", "observed_object_observation", "observed_peer_support_view", "observed_rendezvous", "observed_split_preparation", "observed_traffic_yield"):
            return candidate["yaw"]
        return super()._goal_yaw(candidate)

    def _active_observation_candidates(self):
        from .observation_goals import generate_observation_goals
        result = {}
        for actor, robot in self.robots.items():
            if not robot["active"] or self.mode not in ("SPLIT", "COMBINED"):
                continue
            rows = []
            for task in self._tasks.values():
                entity = task.get("verification", {}).get("entity_id")
                if not entity or task["status"] != "pending":
                    continue
                if entity not in self.world_memory.objects:
                    continue
                summary = self.world_memory.query_object(entity, now=self.time)
                if summary.get("status") == "conflict":
                    continue
                # Position, camera pose and evidence must come from the same
                # observation; a last-known position and a newer unrelated
                # camera pose cannot be combined into a fictitious view ray.
                measured = [r for r in summary.get("observations", [])
                    if r.get("position_measurement", {}).get("status") == "measured"
                    and r.get("observed_position_map_m") is not None]
                if not measured:
                    continue
                observation = {**measured[-1], "entity_id": entity}
                failed = self._inspection_failures.get((actor, task["id"]))
                offer = generate_observation_goals(observation, actor, robot["pose"], self.shared_map,
                    now=self.time, epoch=self.epoch, failed_sites=[failed] if failed else ())
                for c in offer["candidates"][:3]:
                    self._candidate_records[c["id"]] = c
                    self.graph["nodes"][c["id"]] = {"xy": list(c["xy"]), "yaw": c["yaw"],
                        "support_z": 0., "source": c["source"]}
                    rows.append(c)
            result[actor] = sorted(rows, key=lambda r: (-r["score"], r["id"]))[:4]
        return result

    def _split_preparation_candidates(self):
        if self.mode != "COMBINED" or not self.entry_crossed or self.jobs or self._split_distance_origin is not None:
            return []
        offer = self._split_offer()
        if offer["enabled"] or offer["reason"] == "WAIT_FOR_MEASURED_STOP":
            return []
        actor = "AB"
        position = self.robots[actor]["pose"][:2]
        radius = self.exploration_config["minimum_split_clearance_m"]
        cells = [(self.shared_map.cell_xy(key), row) for key, row in self.shared_map.shared_grid.items()
                 if row["state"] == "free" and not row.get("conflict")]
        for xy, row in sorted(cells, key=lambda item: math.dist(item[0], position)):
            if math.dist(xy, position) < .3:
                continue
            forward, _ = self._deployment_coordinates(xy)
            if self.doorway and forward < self.doorway["forward_m"]+self.exploration_config["door_crossing_clearance_m"]:
                continue
            if self.shared_map.clearance_region(xy, radius, now=self.time)["status"] != "clear":
                continue
            bearing = math.atan2(xy[1]-position[1], xy[0]-position[0])
            headings = [bearing, self._measured[actor]["pose"][2], _wrap(bearing+math.pi/2)]
            feasible = [(yaw, self._withdrawal_measurement([*xy, yaw])) for yaw in headings]
            feasible = [(yaw, check) for yaw, check in feasible
                        if not check["unknown_or_stale_cells"] and not check["occupied_cells"]]
            if not feasible:
                continue
            yaw, withdrawal = feasible[0]
            plan = self.shared_map.plan_path(actor, position, xy, now=self.time)
            if plan["status"] != "clear":
                continue
            ident = f"AB:observed_split_preparation:{self.shared_map.cell_key(xy)}"
            c = {"id": ident, "actor": actor, "xy": xy, "yaw": yaw,
                "gain": 0, "cost": plan["cost"], "score": 100., "kind": "observed_split_preparation",
                "epoch": self.epoch, "observed_at": self.time, "evidence_ids": withdrawal["evidence_ids"],
                "source": "observed_clear_space_candidate; actual_withdrawal_still_requires_verification"}
            self._candidate_records[ident] = c
            self.graph["nodes"][ident] = {"xy": xy, "yaw": c["yaw"], "support_z": 0., "source": c["source"]}
            return [c]
        return []

    def publish_vacated_observer_goal(self, goal_id, *, source_actor="A", target_actor="B",
                                       task_id=None, since=None, required_task_region_bounds=None,
                                       task_region_margin_m=0.):
        """Share a real, now-vacated acquisition anchor without inventing a goal.

        A partner's occupied current pose is generally not a usable target.
        Select only its actual same-epoch RGB-D acquisition poses, leave live
        peer disks intact, and require the existing observed route/domain
        planner. ``since`` is an actual event time, never a layout coordinate.
        This is publication/planning only: no sensing, body writes or motion.
        Optional region bounds are an explicitly declared task prior. They
        select among actual acquisition poses, never create a goal or map cell.
        """
        if (source_actor not in ("A", "B") or target_actor not in ("A", "B")
                or source_actor == target_actor or self.mode != "SPLIT"):
            return {"status": "unavailable", "reason": "VACATED_GOAL_REQUIRES_TWO_DISTINCT_SPLIT_ACTORS"}
        source, target = self._measured[source_actor], self._measured[target_actor]
        if not source.get("active") or not target.get("active"):
            return {"status": "unavailable", "reason": "CURRENT_ACTIVE_SOURCE_AND_TARGET_REQUIRED"}
        if since is not None and (isinstance(since, bool) or not isinstance(since, (int,float))
                                  or not math.isfinite(since) or not 0 <= since <= self.time):
            raise ValueError("Vacated observed goal needs a real past event time")
        bounds = required_task_region_bounds
        if bounds is not None:
            if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) for v in bounds)
                    or isinstance(task_region_margin_m, bool) or not isinstance(task_region_margin_m, (int,float))
                    or not math.isfinite(task_region_margin_m) or task_region_margin_m < 0.
                    or bounds[2]-bounds[0] <= 2*task_region_margin_m
                    or bounds[3]-bounds[1] <= 2*task_region_margin_m):
                raise ValueError("Vacated goal task region requires finite nonempty bounds and margin")
        def in_task_region(pose):
            return bounds is None or (bounds[0]+task_region_margin_m <= pose[0] <= bounds[2]-task_region_margin_m
                and bounds[1]+task_region_margin_m <= pose[1] <= bounds[3]-task_region_margin_m)
        previous = self.navigation_goals.get(goal_id)
        if previous and not in_task_region(previous["pose"]):
            # Recheck an old binding before its keep-until-reached shortcut.
            # No executing job's stored trajectory or physical state is edited.
            self.remove_navigation_goal(goal_id)
            for identifier, candidate in list(self._candidate_records.items()):
                if candidate.get("goal_id") == goal_id:
                    del self._candidate_records[identifier]
            self._emit("vacated_observer_goal_task_region_invalidated", goal_id=goal_id,
                pose=list(previous["pose"]), source="declared_task_region",
                reason="PREVIOUS_FOLLOW_ANCHOR_OUTSIDE_REQUIRED_TASK_REGION",
                moving_job_geometry_modified=False, map_cells_created=0)
            previous = None
        if previous and math.dist(target["pose"][:2], previous["pose"][:2]) > .25:
            # Preserve one actual task place while the robot approaches it.
            # Candidate publication still rechecks all occupancy/peer guards.
            return {"status": "published", "reason": "EXISTING_OBSERVED_ANCHOR_RETAINED_UNTIL_REACHED",
                    "goal_id": goal_id, "pose": previous["pose"], "execution_authorized": False}
        if any(job.get("actor") == target_actor for job in self.jobs.values()):
            return {"status": "waiting", "reason": "TARGET_ALREADY_EXECUTING", "execution_authorized": False}
        signature = (self.epoch, getattr(self.perception, "revision", None),
                     tuple(round(v, 1) for v in source["pose"]),
                     tuple(round(v, 1) for v in target["pose"]), since,
                     tuple(bounds) if bounds is not None else None, task_region_margin_m,
                     previous.get("version") if previous else None)
        cache = getattr(self, "_vacated_observer_goal_checks", {})
        if cache.get(goal_id, {}).get("signature") == signature:
            return copy.deepcopy(cache[goal_id]["result"])
        records = [(identifier,row) for identifier,row in self.perception.evidence.items()
            if row.get("actor") == source_actor and row.get("carrier",row.get("actor")) == source_actor
            and row.get("epoch") == self.epoch and (since is None or row.get("time",-1) >= since)
            and (previous is None or row.get("time",-1) > previous.get("observed_at",-1)+1e-9)
            and 0 <= self.time-row.get("time",math.inf) <= self.shared_map.config["ttl"]
            and isinstance(row.get("pose"), (list,tuple)) and len(row["pose"]) >= 3]
        records.sort(key=lambda pair: pair[1]["time"], reverse=True)
        checked, seen_positions, outcome = 0, [], None
        for identifier, record in records:
            pose = list(record["pose"][:3])
            if not in_task_region(pose):
                continue
            if any(math.dist(pose[:2], xy) < .20 for xy in seen_positions):
                continue
            seen_positions.append(pose[:2])
            if math.dist(pose[:2], target["pose"][:2]) <= .25:
                continue
            peer_clear = all(math.dist(pose[:2], state["pose"][:2]) >=
                self.shared_map._radius(target_actor)+self.shared_map._radius(peer)+
                self.shared_map.config.get("peer_margin_m", .1)+.08
                for peer,state in self._measured.items() if peer != target_actor and state.get("active"))
            if not peer_clear:
                continue
            checked += 1
            if checked > 12:
                break
            self.shared_map.states = copy.deepcopy(self._measured)
            plan = self._observed_goal_plan(target_actor, {"xy":pose[:2],"yaw":pose[2],
                "kind":"observed_navigation_goal","epoch":self.epoch})
            if plan.get("status") != "clear":
                continue
            goal = self.register_navigation_goal(goal_id, pose=pose, source="observed_place",
                actors=(target_actor,), source_actor=source_actor, evidence_ids=(identifier,),
                task_id=task_id, observed_at=record["time"])
            outcome = {"status":"published", "reason":"VACATED_ACTUAL_ACQUISITION_ANCHOR_WITH_OBSERVED_ROUTE",
                "goal_id":goal_id, "pose":goal["pose"], "source_actor":source_actor,
                "target_actor":target_actor, "evidence_ids":[identifier],
                "source_observed_at":record["time"], "execution_authorized":False,
                "map_cells_created":0, "body_state_writes":0}
            if bounds is not None:
                outcome["task_region_source"] = "declared_task_region"
            self._emit("vacated_observer_navigation_goal_shared", **{k:v for k,v in outcome.items()
                if k not in ("status", "reason")}, source="actual_partner_acquisition_and_current_observed_route")
            break
        if outcome is None:
            outcome = {"status":"unknown", "reason":"NO_CURRENTLY_REACHABLE_VACATED_SOURCE_ACQUISITION_ANCHOR",
                "source_actor":source_actor, "target_actor":target_actor, "checked_anchors":min(checked,12),
                "recovery":"source_advances_using_observed_candidates_or_new_target_support_observation",
                "execution_authorized":False, "physical_impossibility_claim":False}
        self._vacated_observer_goal_checks = {**cache, goal_id:{"signature":signature,"result":copy.deepcopy(outcome)}}
        return outcome

    def _current_rendezvous_site(self):
        """Keep static site history separate from this composition's authority."""
        site = self._rendezvous_site
        if site is None or site.get("epoch") == self.epoch:
            return site
        # A confirmed split first enters SPLITTING while the atomic separation
        # skill still owns both modules. Retire only once independent control
        # is stable; never change a dock/split transaction's station mid-commit.
        stable_split = (self.mode == "SPLIT" and self._pending_transition is None
                        and not any(j["skill"] in ("dock", "split") for j in self.jobs.values()))
        if stable_split:
            node = site["node"]
            retired = [identifier for identifier, candidate in self._candidate_records.items()
                       if candidate.get("kind") == "observed_rendezvous"
                       and candidate.get("station_node") == node]
            for identifier in retired:
                del self._candidate_records[identifier]
                meta = self.graph["nodes"].get(identifier)
                if meta is not None:
                    meta.update(rendezvous_binding_valid=False, retired_at=self.time,
                                retired_in_epoch=self.epoch)
            meta = self.graph["nodes"].get(node)
            if meta is not None:
                meta.update(dock=False, rendezvous_binding_valid=False,
                            retired_at=self.time, retired_in_epoch=self.epoch)
            self._rendezvous_site = None
            self._candidate_cache = None
            self._rendezvous_peer_waits = {}
            self._failed_rendezvous_signature = None
            self._rendezvous_search_diagnostics = None
            self._emit("rendezvous_site_invalidated", node=node,
                       site_epoch=site.get("epoch"), current_epoch=self.epoch,
                       reason="COMPOSITION_EPOCH_CHANGED_STABLE_SPLIT",
                       retired_staging_candidates=retired,
                       historical_site_preserved=True, observed_map_modified=False)
        return None

    def _rendezvous(self):
        site = self._current_rendezvous_site()
        if self.mode != "SPLIT":
            return {"enabled": False, "reason": "REQUIRES_TWO_INDEPENDENT_ACTORS"}
        if self.jobs:
            return {"enabled": False, "reason": "WAIT_FOR_MEASURED_IDLE"}
        starts, recovery = self._rendezvous_start_diagnostics()
        diagnostics = {"start_assessments": starts, "recovery": recovery,
            "staging_navigation": copy.deepcopy(getattr(self, "_rendezvous_peer_waits", {}))}
        last_search = getattr(self, "_rendezvous_search_diagnostics", None)
        if last_search is not None:
            diagnostics["rendezvous_diagnostics"] = copy.deepcopy(last_search)
        if site:
            node = site["node"]
            center = self.graph["nodes"][node]["xy"]
            clear = self.shared_map.clearance_region(center, 1.25, now=self.time)
            swept = self._dock_swept_support(site)
            if clear["status"] == "clear" and swept["status"] == "clear":
                ready = all(self.robots[a]["node"] == node and self._at(a, self.pose_for(node, a)) for a in ("A", "B"))
                return {**copy.deepcopy(site), "enabled": ready,
                        "reason": "MEASURED_RENDEZVOUS_READY" if ready else "REACH_OBSERVED_STAGING_POSES",
                        "clearance": clear, "swept_support": swept,
                        **diagnostics,
                        "command": {"skill": "dock", "actor": "team", "expected_epoch": self.epoch}}
        retry = self._failed_rendezvous_signature != self._rendezvous_signature()
        blocked_start = any(check["status"] == "blocked" for check in starts.values())
        reason = ("NO_SAFE_RENDEZVOUS_START" if blocked_start else
                  "NO_OBSERVED_RENDEZVOUS_REQUESTED" if retry else "RENDEZVOUS_SEARCH_NEEDS_NEW_EVIDENCE_OR_POSE")
        return {"enabled": False, "reason": reason,
                "request_command": {"skill": "plan_rendezvous", "actor": "team", "expected_epoch": self.epoch},
                "request_enabled": retry and not blocked_start,
                **diagnostics,
                "request_semantics": "planning_only; does not move or collect sensor evidence"}

    def _rendezvous_start_diagnostics(self):
        """Describe existing observed-map guards without authorizing a move.

        A fresh image does not erase positive occupancy. Distinguish an
        unusable measured source from missing support at a remote docking
        site, and only advertise a recovery if the existing map validator
        actually produces one. A candidate still needs ordinary runtime
        publication, terrain admission and execution checks.
        """
        starts, recovery = {}, {}
        for actor in ("A", "B"):
            pose = self._measured[actor]["pose"]
            check = self.shared_map.start_clearance(actor, pose[:2], peer_clearance=True)
            starts[actor] = {**check, "measured_pose": list(pose), "observed_at": self.time}
            candidate = (self.shared_map.recovery_candidate(actor, pose, now=self.time)
                         if check["status"] == "blocked" else None)
            row = {"available": candidate is not None,
                   "reason": ("EXISTING_VALIDATED_MAP_RECOVERY_CANDIDATE" if candidate is not None else
                              "NO_VALIDATED_MAP_CLEARANCE_RECOVERY" if check["status"] == "blocked" else
                              "CURRENT_START_ALREADY_WALKABLE"),
                   "observed_at": self.time, "map_revision": self.shared_map.revision,
                   "execution_authorized": False,
                   "scope": "existing_observed_map_guard; publication_terrain_and_executor_checks_still_required"}
            if candidate is not None:
                row["candidate"] = {"id": actor+":"+candidate["id"], "kind": candidate["kind"],
                    "xy": list(candidate["xy"]), "yaw": candidate["yaw"],
                    "evidence_ids": list(candidate.get("evidence_ids", []))[:4]}
            recovery[actor] = row
        return starts, recovery

    def _rendezvous_signature(self):
        # A failed bounded search cannot repeat on unchanged evidence/poses.
        return (self.epoch, self.shared_map.revision,
                tuple(tuple(round(float(v), 2) for v in self._measured.get(actor, {}).get("pose", []))
                      for actor in ("A", "B")))

    def _dock_swept_support(self, site):
        cx, cy, yaw = site["pose"]
        missing, occupied, evidence = [], [], set()
        center = self.shared_map.cell_key((cx, cy))
        span = math.ceil(1.5/self.shared_map.resolution)
        for ix in range(center[0]-span, center[0]+span+1):
            for iy in range(center[1]-span, center[1]+span+1):
                xy = self.shared_map.cell_xy((ix, iy))
                dx, dy = xy[0]-cx, xy[1]-cy
                along, across = dx*math.cos(yaw)+dy*math.sin(yaw), -dx*math.sin(yaw)+dy*math.cos(yaw)
                if abs(along)>1.2 or abs(across)>.55:
                    continue
                row = self.shared_map.shared_grid.get((ix, iy))
                if row and (row["state"] == "occupied" or row.get("conflict")):
                    occupied.append([ix, iy])
                    continue
                current_body = any(self._measured.get(a, {}).get("active") and
                    math.dist(xy, self._measured[a]["pose"][:2]) <= self.shared_map._radius(a) for a in ("A", "B"))
                if current_body:
                    continue
                if (not row or row["state"] != "free" or abs(row.get("height", 0.))>.04
                        or self.time-row["time"] > self.shared_map.config["ttl"]):
                    missing.append([ix, iy])
                else:
                    evidence.add(row["evidence_id"])
        return {"status": "blocked" if occupied else "unknown" if missing else "clear",
                "unknown_or_stale_cells": len(missing), "occupied_cells": len(occupied),
                "evidence_ids": sorted(evidence), "map_revision": self.shared_map.revision,
                "source": "fresh_observed_docking_swept_rectangle_with_current_body_only_exemption",
                "half_length_m": 1.2, "half_width_m": .55}

    def _rendezvous_search_radius_m(self):
        """Bound computation over already observed cells; acquire no new map."""
        return 2.

    def _rendezvous_route_supported(self, actor, path):
        """Optional execution-domain guard in addition to observed-map A*."""
        return True

    def _create_rendezvous(self):
        a, b = (self._measured[x]["pose"] for x in ("A", "B"))
        midpoint = [(a[i]+b[i])/2 for i in (0, 1)]
        search_radius = self._rendezvous_search_radius_m()
        candidates = [midpoint, a[:2], b[:2]]
        candidates.extend(self.shared_map.cell_xy(k) for k, c in self.shared_map.shared_grid.items()
                          if c["state"] == "free" and math.dist(self.shared_map.cell_xy(k), midpoint) < search_radius)
        starts, recovery = self._rendezvous_start_diagnostics()
        counts = {"candidate_centers_checked": 0,
                  "center_clearance": {"clear": 0, "blocked": 0, "unknown": 0},
                  "headings_checked": 0, "route_rejected_headings": 0,
                  "route_failure_reasons": {"A": {}, "B": {}},
                  "execution_domain_rejected_headings": 0,
                  "swept_support": {"clear": 0, "blocked": 0, "unknown": 0}}
        diagnostics = {"observed_at": self.time, "map_revision": self.shared_map.revision,
            "stage_counts": counts, "start_assessments": starts, "recovery": recovery,
            "source": "existing_shared_observed_map_and_measured_robot_poses_only",
            "semantics": "bounded_search_diagnosis; not_new_sensor_evidence_or_physical_infeasibility"}
        for xy in sorted(candidates, key=lambda p: math.dist(p, midpoint)):
            counts["candidate_centers_checked"] += 1
            clear = self.shared_map.clearance_region(xy, 1.25, now=self.time)
            counts["center_clearance"][clear["status"]] += 1
            if clear["status"] != "clear":
                continue
            for yaw in (a[2], 0., math.pi/2):
                counts["headings_checked"] += 1
                bays = {actor: [xy[0]+sign*.85*math.cos(yaw), xy[1]+sign*.85*math.sin(yaw), yaw]
                        for actor, sign in (("A", 1), ("B", -1))}
                plans = {actor: self.shared_map.plan_path(actor, self._measured[actor]["pose"][:2], pose[:2], now=self.time)
                         for actor, pose in bays.items()}
                if any(p["status"] != "clear" for p in plans.values()):
                    counts["route_rejected_headings"] += 1
                    for actor, plan in plans.items():
                        if plan["status"] == "clear":
                            continue
                        reason = plan.get("reason", plan["status"])
                        reasons = counts["route_failure_reasons"][actor]
                        # The planner has a fixed small reason vocabulary;
                        # keep this public diagnostic bounded for adapters too.
                        if reason not in reasons and len(reasons) >= 4:
                            reason = "OTHER_ROUTE_REJECTION"
                        reasons[reason] = reasons.get(reason, 0)+1
                    continue
                if any(not self._rendezvous_route_supported(actor, p["path"]) for actor, p in plans.items()):
                    counts["execution_domain_rejected_headings"] += 1
                    continue
                revision = self._rendezvous_revision+1
                node = f"observed_rendezvous:{self.epoch}:r{revision}:{round(xy[0],1)}:{round(xy[1],1)}"
                site = {"node": node, "epoch": self.epoch, "pose": [*xy, yaw], "staging": bays,
                        "source": "observed_clearance_and_known_robot_geometry"}
                # A rejected planning attempt must not overwrite/delete a
                # prior station still referenced by a robot or job. Validate
                # the local proposal before publishing it, and give every
                # accepted station an immutable, episode-unique identity.
                swept = self._dock_swept_support(site)
                counts["swept_support"][swept["status"]] += 1
                if swept["status"] != "clear":
                    continue
                self.graph["nodes"][node] = {"xy": list(xy), "yaw": yaw, "support_z": 0., "dock": True,
                    "split": True, "bay_poses": {**bays, "AB": [*xy, yaw]},
                    "epoch": self.epoch, "rendezvous_binding_valid": True,
                    "source": "observed_clearance_and_known_robot_geometry"}
                self._rendezvous_revision = revision
                self._rendezvous_site = site
                diagnostics["outcome"] = "OBSERVED_RENDEZVOUS_GENERATED"
                self._rendezvous_search_diagnostics = copy.deepcopy(diagnostics)
                self._emit("rendezvous_site_observed", site=copy.deepcopy(self._rendezvous_site))
                return {"accepted": True, "reason": "OBSERVED_RENDEZVOUS_GENERATED", "planning_only": True,
                        "new_sensor_evidence": False, "rendezvous_diagnostics": copy.deepcopy(diagnostics)}
        reason = ("NO_SAFE_RENDEZVOUS_START" if any(s["status"] == "blocked" for s in starts.values()) else
                  "NO_FRESH_OBSERVED_RENDEZVOUS_SPACE")
        diagnostics["outcome"] = reason
        self._rendezvous_search_diagnostics = copy.deepcopy(diagnostics)
        return {"accepted": False, "reason": reason,
                "search_radius_m": search_radius, "candidate_centers_considered": len(candidates),
                "failure_scope": "bounded_search_of_existing_observed_cells_not_physical_infeasibility",
                "rendezvous_diagnostics": copy.deepcopy(diagnostics),
                "planning_only": True, "new_sensor_evidence": False}

    def _rendezvous_candidates(self):
        result = {}
        self._rendezvous_peer_waits = {}
        site = self._current_rendezvous_site()
        if self.mode != "SPLIT" or not site:
            return result
        node = site["node"]
        for actor in ("A", "B"):
            pose = site["staging"][actor]
            if self.robots[actor]["node"] == node and self._at(actor, pose):
                continue
            plan = self.shared_map.plan_path(actor, self.robots[actor]["pose"][:2], pose[:2], now=self.time)
            if plan["status"] != "clear":
                continue
            peer_wait = self._initial_navigation_peer_wait(actor, plan.get("path", []))
            if peer_wait:
                self._rendezvous_peer_waits[actor] = {"status": "waiting", **peer_wait,
                    "checked_at": self.time, "source": "same_approaching_peer_gate_as_actual_navigation"}
                continue
            ident = actor+":"+node
            c = {"id": ident, "actor": actor, "xy": pose[:2], "yaw": pose[2], "gain": 0,
                "cost": plan["cost"], "score": 50.-plan["cost"], "kind": "observed_rendezvous",
                "station_node": node, "epoch": self.epoch, "observed_at": self.time,
                "arrival_recheck": {"node_matches": self.robots[actor]["node"] == node,
                    "pose_matches": self._at(actor, pose),
                    "reason": "REACH_CURRENT_STAGING_POSE_AND_HEADING_USING_EXISTING_ARRIVAL_PREDICATE"},
                "evidence_ids": self._dock_swept_support(site).get("evidence_ids", [])}
            self._candidate_records[ident] = c
            self.graph["nodes"][ident] = {"xy": pose[:2], "yaw": pose[2], "support_z": 0.}
            result[actor] = [c]
        return result

    def observe(self):
        peer_views = self._peer_support_candidates()
        active_views = self._active_observation_candidates()
        revisits = self._revisit_candidates()
        rendezvous = self._rendezvous_candidates()
        base = copy.deepcopy(self._refresh_candidates())
        for actor in set(base) | set(revisits) | set(rendezvous) | set(active_views):
            base[actor] = (rendezvous.get(actor, []) + active_views.get(actor, []) +
                           revisits.get(actor, []) + base.get(actor, []))
        for actor, rows in peer_views.items():
            base[actor] = rows + base.get(actor, [])
        split_preparation = self._split_preparation_candidates()
        if split_preparation:
            base["AB"] = split_preparation + base.get("AB", [])
        traffic = self._traffic_candidates()
        for actor, rows in traffic.items():
            base[actor] = rows
        if (self.flexible_config["require_independent_split_mapping"]
                and self.mode == "COMBINED" and self._split_distance_origin is None
                and self._split_offer().get("reason") == "WAIT_FOR_MEASURED_STOP"):
            base["AB"] = []
        self._candidate_cache = base
        obs = super().observe()
        # Restore only geometric frontier cache; repeated snapshots must not
        # duplicate task candidates or manufacture new sensor observations.
        self._candidate_cache = None
        environment = self.world_memory.snapshot(now=self.time)
        visited_places = self.visited_observation_places.snapshot()
        environment["places"].update(visited_places["places"])
        environment["places"].update(copy.deepcopy(self._observed_free_places))
        environment["counts"]["places"] = len(environment["places"])
        environment["visited_navigation_places"] = {key:value for key,value in visited_places.items() if key != "places"}
        environment["observed_free_space_place_sampling"] = copy.deepcopy(self._observed_free_place_checks)
        runtime_needs = copy.deepcopy(list(self._support_observation_needs.values()))
        environment["observation_needs"] = runtime_needs + environment["observation_needs"]
        environment["counts"]["observation_needs"] += len(runtime_needs)
        require_split = self.flexible_config["require_independent_split_mapping"]
        flexible = {"goal": ("enter_split_independent_mapping_and_fresh_local_device_inspection" if require_split
                             else "enter_observe_environment_and_verify_devices_with_free_configuration_choice"),
            "inspection_offers": self._inspection_offers(), "dock_offer": self._rendezvous(),
            "completion_scope": self.flexible_config["completion_scope"],
            "terrain_execution": {"enabled": False, "reason": "OBSERVED_TERRAIN_EXECUTION_CONTRACT_NOT_YET_VALIDATED",
                                  "does_not_infer_capability_from_scene_labels": True},
            "observer_sites": copy.deepcopy(list(self._observer_sites.values()))}
        flexible["reconfiguration_workflow"] = self._assembly_snapshot()
        flexible["reconfiguration_offer"] = self._assembly_offer(flexible["dock_offer"])
        independent_distances = {actor: (self._distance[actor]-self._split_distance_origin[actor]
            if self._split_distance_origin is not None else 0.) for actor in ("A", "B")}
        flexible["completion_contract"] = {
            "kind": ("explicit_commissioning_protocol_not_a_claim_that_splitting_is_always_optimal" if require_split
                     else "configuration_neutral_task_scoped_protocol"),
            "entry_crossing_required": True,
            "require_independent_split_mapping": require_split,
            "independent_mapping_required_actors": ["A", "B"] if require_split else [],
            "minimum_independent_distance_each_m": self.exploration_config["minimum_independent_distance_m"] if require_split else 0.,
            "minimum_independent_sensor_frames_each": self.exploration_config["minimum_independent_frames"] if require_split else 0,
            "minimum_observed_map_area_m2": self.flexible_config["minimum_task_map_area_m2"],
            "device_contracts": [{"task_id": task["id"], **copy.deepcopy(task["verification"])}
                for task in self._tasks.values() if task.get("verification", {}).get("kind") == "visual_indicator"],
            "whole_building_complete_claim": False}
        flexible["completion_progress"] = {"entry_crossed": self.entry_crossed,
            "independent_distance_m": independent_distances, "independent_sensor_frames": dict(self._independent_frames),
            "observed_map_area_m2": obs["exploration"]["map"]["observed_area_m2"],
            "device_statuses": {task["id"]: task["status"] for task in self._tasks.values()
                if task.get("verification", {}).get("kind") == "visual_indicator"}}
        flexible["active_intents"] = []
        for job in self.jobs.values():
            candidate = self._candidate_records.get(job.get("command", {}).get("target"), {})
            task = self._tasks.get(job.get("command", {}).get("task_id"), {})
            entity = candidate.get("entity_id", task.get("verification", {}).get("entity_id"))
            flexible["active_intents"].append({"job_id": job["id"], "actor": job["actor"],
                "skill": job["skill"], "entity_id": entity, "candidate_kind": candidate.get("kind"),
                "target": job.get("command", {}).get("target"),
                "target_pose": [*job["goal_xy"], job["goal_yaw"]] if "goal_xy" in job else None,
                "need_id": job.get("peer_support_need_id", candidate.get("need_id")),
                "resources": list(job["resources"]), "phase": job.get("phase"),
                "source": "accepted_observed_action_not_a_completion_claim"})
        flexible["execution_observation_needs"] = [
            {"actor": job["actor"], "job_id": job["id"], **copy.deepcopy(job["corridor_refresh"])}
            for job in self.jobs.values() if job.get("corridor_refresh")]
        flexible["execution_observation_needs"] += runtime_needs
        flexible["traffic_coordination"] = copy.deepcopy(self._traffic_yields)
        obs["shared_environment"] = environment
        obs["flexible_topology"] = flexible
        flexible["task_graph"] = task_graph_snapshot(obs["tasks"], now=self.time, allow_external_dependencies=True)
        flexible["actor_capabilities"] = self._actor_capabilities()
        flexible["configuration_plan"] = self.configuration_planner.snapshot(
            obs, flexible["actor_capabilities"], parameters=self.parameters)
        flexible["planning_observation_needs"] = copy.deepcopy(flexible["configuration_plan"]["observation_needs"])
        for role, view in obs["perception"]["roles"].items():
            view["shared_environment"] = copy.deepcopy(environment)
            view["flexible_topology"] = copy.deepcopy(flexible)
            view["_configuration_service"] = {
                "grid_cells": [{"ix": key[0], "iy": key[1], **{k: row[k] for k in
                    ("state", "time", "evidence_id", "conflict") if k in row}}
                    for key, row in self.shared_map.shared_grid.items()],
                "resolution_m": self.shared_map.resolution, "ttl_s": self.shared_map.config["ttl"],
                "map_revision": self.shared_map.revision,
                "static_observed_support": self.shared_map.config["static_observed_support"],
                "search_budget": 1000,
                "envelopes": {"A": {"length_m": .64, "width_m": .68,
                                          "source": "padded_nominal_urdf_candidate_not_dynamic_certification"},
                              "B": {"length_m": .68, "width_m": .68,
                                          "source": "padded_nominal_urdf_candidate_not_dynamic_certification"},
                              "AB": {"length_m": 1., "width_m": .68,
                                          "source": "padded_nominal_urdf_candidate_not_dynamic_certification"}}}
        obs["observation_protocol"] = "flexible_topology_observed_shared_environment_ideal_pose_not_slam"
        return obs

    snapshot = observe

    def dispatch(self, command, *, _handler=None):
        # The public boundary also protects skills handled by earlier mixins
        # (e.g. terrain). Real moving resource grants remain child-job grants.
        if (not self._dispatch_depth and isinstance(command, dict)
                and self._assembly_active() and not self._assembly_dispatching
                and command.get("skill") not in ("assemble", "wait", "cancel")):
            return super().dispatch(command, _handler=lambda value:
                self._reject(value, "ASSEMBLY_WORKFLOW_OWNS_TEAM_INTENT"))
        return super().dispatch(command, _handler=_handler)

    def submit(self, command):
        if not isinstance(command, dict):
            return super().submit(command)
        if command.get("expected_epoch") != self.epoch:
            return self._reject(command, "STALE_EPOCH")
        intercepted = self._assembly_intercept(command)
        if intercepted is not None:
            return intercepted
        site = self._current_rendezvous_site()
        if command.get("skill") == "plan_rendezvous":
            if command.get("actor") != "team":
                return self._reject(command, "RENDEZVOUS_PLAN_REQUIRES_TEAM")
            if self.mode != "SPLIT" or self.jobs:
                return self._reject(command, "RENDEZVOUS_REQUIRES_IDLE_SPLIT_TEAM")
            if self._failed_rendezvous_signature == self._rendezvous_signature():
                return self._reject(command, "RENDEZVOUS_SEARCH_NEEDS_NEW_EVIDENCE_OR_POSE")
            result = self._create_rendezvous()
            if result["accepted"]:
                self._failed_rendezvous_signature = None
                return result
            self._failed_rendezvous_signature = self._rendezvous_signature()
            rejected = self._reject(command, result["reason"])
            rejected.update({key: value for key, value in result.items() if key not in ("accepted", "reason")})
            return rejected
        if command.get("skill") == "dock":
            offer = self._rendezvous()
            if not offer["enabled"]:
                return self._reject(command, offer["reason"])
            return LiveMission.submit(self, command)
        candidate = self._candidate_records.get(command.get("target"), {})
        if (command.get("skill") == "navigate" and candidate.get("kind") == "observed_rendezvous"
                and (not site or candidate.get("station_node") != site["node"])):
            return self._reject(command, "UNKNOWN_OR_STALE_RENDEZVOUS_SITE")
        if (command.get("skill") == "navigate" and candidate.get("kind") == "observed_peer_support_view"
                and not any(need["id"] == candidate.get("need_id")
                            for need in self._support_observation_needs.values())):
            return self._reject(command, "PEER_OBSERVATION_NEED_NO_LONGER_ACTIVE")
        if (command.get("skill") == "navigate" and candidate.get("kind") == "observed_peer_support_view"
                and candidate.get("rotation_only")):
            from .cooperative_observation import stationary_turn_support
            actor = command.get("actor")
            state = self._measured.get(actor, {})
            if (not state.get("active") or math.dist(state["pose"][:2], candidate["xy"]) > .04
                    or state.get("speed", 1.) > .07 or abs(state.get("yaw_rate", 1.)) > .10):
                return self._reject(command, "PEER_OBSERVATION_REQUIRES_CURRENT_MEASURED_STOP")
            self.shared_map.states = copy.deepcopy(self._measured)
            check = stationary_turn_support(self.shared_map, actor, state["pose"])
            if check["status"] != "clear":
                return self._reject(command, "PEER_OBSERVATION_TURN_SUPPORT_UNAVAILABLE")
            result = super().submit(command)
            if result["accepted"]:
                self.jobs[result["job_id"]]["peer_support_rotation_origin"] = list(state["pose"])
                self.jobs[result["job_id"]]["peer_support_need_id"] = candidate["need_id"]
                self._emit("peer_observation_view_started", job_id=result["job_id"], actor=actor,
                    need_id=candidate["need_id"], target=candidate["id"], rotation_only=True,
                    target_cells=copy.deepcopy(candidate["target_cells"]), new_support_verified=False)
            return result
        if command.get("skill") == "inspect":
            actor = command.get("actor")
            task = self._tasks.get(command.get("task_id"))
            if task:
                admission = self._task_admission(task, actor)
                if not admission["allowed"]:
                    return self._reject(command, admission["reason"])
            offers = self._inspection_offers().get(actor, [])
            if not task or not any(o["task_id"] == task["id"] for o in offers):
                return self._reject(command, "LOCAL_VISUAL_EVIDENCE_REQUIRED_FOR_DISCOVERED_TARGET")
            resources = ("A", "B") if actor == "AB" else (actor,)
            if any(r in self._resources for r in resources):
                return self._reject(command, "RESOURCE_BUSY")
            if (self._measured[actor].get("speed", 1.) > .07 or
                    abs(self._measured[actor].get("yaw_rate", 1.)) > .10):
                return self._reject(command, "INSPECTION_REQUIRES_MEASURED_STOP")
            pose = list(self._measured[actor]["pose"])
            node = f"observed_inspection:{actor}:{task['id']}:{self.epoch}"
            self.graph["nodes"][node] = {"xy": pose[:2], "yaw": pose[2], "support_z": 0.,
                "source": "current_measured_pose_with_actual_local_visual_identity"}
            task["node"] = node
            task["inspection_nodes"] = [node]
            self.robots[actor]["node"] = node
            return GroundedMission.submit(self, command)
        result = super().submit(command)
        if (result.get("accepted") and command.get("skill") == "navigate"
                and candidate.get("kind") == "observed_peer_support_view"):
            self.jobs[result["job_id"]]["peer_support_need_id"] = candidate["need_id"]
            self._emit("peer_observation_view_started", job_id=result["job_id"], actor=command["actor"],
                need_id=candidate["need_id"], target=candidate["id"], rotation_only=False,
                target_cells=copy.deepcopy(candidate["target_cells"]), new_support_verified=False)
        return result

    def _observed_goal_plan(self, actor, candidate):
        if candidate.get("kind") != "observed_peer_support_view" or not candidate.get("rotation_only"):
            return super()._observed_goal_plan(actor, candidate)
        from .cooperative_observation import stationary_turn_support
        pose = self._measured[actor]["pose"]
        if math.dist(pose[:2], candidate["xy"]) > .04:
            return {"status": "unknown", "reason": "STATIONARY_OBSERVER_POSE_CHANGED"}
        check = stationary_turn_support(self.shared_map, actor, pose)
        if check["status"] != "clear":
            return {"status": check["status"], "reason": "STATIONARY_TURN_SUPPORT_UNAVAILABLE"}
        # A rotation in the actual occupied body is not a translation to an
        # unseen goal cell. Keep the ordinary A* admission unchanged for every
        # moving action; this job has a measured zero-length path and the
        # dedicated yaw-only execution guard below.
        return {"status": "clear", "path": [list(pose[:2]), list(pose[:2])], "cost": 0.,
                "route_source": "current_measured_pose_and_observed_stationary_turn_support"}

    def _navigate(self, job, dt):
        need_id = job.get("peer_support_need_id")
        if need_id and not any(need["id"] == need_id for need in self._support_observation_needs.values()):
            self._finish(job, "CANCELLED", "PEER_OBSERVATION_NEED_NO_LONGER_ACTIVE")
            return [0., 0., 0.]
        origin = job.get("peer_support_rotation_origin")
        if origin is None:
            return super()._navigate(job, dt)
        from .cooperative_observation import stationary_turn_support
        actor = job["actor"]
        pose = self._measured[actor]["pose"]
        self.shared_map.states = copy.deepcopy(self._measured)
        check = stationary_turn_support(self.shared_map, actor, pose, origin_pose=origin)
        if math.dist(pose[:2], origin[:2]) > .08 or check["status"] != "clear":
            self._finish(job, "FAILED", "PEER_OBSERVATION_LEFT_CERTIFIED_CURRENT_SUPPORT")
            return [0., 0., 0.]
        command = super()._navigate(job, dt)
        self._capture_requests.add(actor)
        return [0., 0., command[2]]

    def _dock(self, job, dt):
        site = self._current_rendezvous_site()
        if site is None or self._dock_swept_support(site)["status"] != "clear":
            self._finish(job, "FAILED", "DOCK_SWEEP_SUPPORT_REQUIRES_FRESH_OBSERVATION")
            return {"A": [0., 0., 0.], "B": [0., 0., 0.]}
        cx, cy, yaw = site["pose"]
        for actor in ("A", "B"):
            x, y, _ = self._measured[actor]["pose"]
            if (abs((x-cx)*math.cos(yaw)+(y-cy)*math.sin(yaw))>1.2 or
                    abs(-(x-cx)*math.sin(yaw)+(y-cy)*math.cos(yaw))>.30):
                self._finish(job, "FAILED", "DOCK_MEASURED_BODY_LEFT_OBSERVED_ENVELOPE")
                return {"A": [0., 0., 0.], "B": [0., 0., 0.]}
        return super()._dock(job, dt)

    def _navigation_terrain_check(self, actor, start_xy, end_xy):
        # A low raised surface can lie within the old floor classifier's
        # tolerance. It is still not an authorized step-traversal skill.
        # Parent may advance the tracking waypoint. Validate the corridor it
        # actually selected before this command reaches the physical policy.
        start, end = start_xy, end_xy
        distance = math.dist(start, end)
        count = max(1, math.ceil(min(distance, .65)/(self.shared_map.resolution/2)))
        for i in range(count+1):
            fraction = (i/count)*min(1., .65/max(distance, .001))
            xy = [start[k]+fraction*(end[k]-start[k]) for k in (0, 1)]
            cell = self.shared_map.shared_grid.get(self.shared_map.cell_key(xy), {})
            if cell.get("state") == "free" and abs(cell.get("height", 0.)) > .04:
                return "OBSERVED_ELEVATION_REQUIRES_VALIDATED_SKILL"
        return None

    def _observe_stale_corridor(self, job, endpoint, dt):
        actor = job["actor"]
        state = self._measured[actor]
        pose = state["pose"]
        turn_radius = .55 if actor == "AB" else .40
        # The existing stationary observation skill can turn on the current
        # support. Add a stricter observed static sweep check here; unknown
        # support exemption stays inside the original current body disk.
        for key in self.shared_map._footprint_keys(pose[:2], turn_radius):
            row = self.shared_map.shared_grid.get(key)
            if row and (row["state"] == "occupied" or row.get("conflict")):
                self._publish_support_observation_need(job, endpoint, key)
                return None
            if math.dist(self.shared_map.cell_xy(key), pose[:2]) > self.shared_map._radius(actor):
                if not row or row["state"] != "free":
                    self._publish_support_observation_need(job, endpoint, key)
                    return None
        refresh = job.get("corridor_refresh")
        if refresh is None:
            bearing = math.atan2(endpoint[1]-pose[1], endpoint[0]-pose[0])
            headings = [_wrap(bearing+sign*math.pi/2) for sign in (-1, 1)]
            target = min(headings, key=lambda angle: abs(_wrap(angle-pose[2])))
            refresh = {"started": self.time, "target_yaw": target, "endpoint": list(endpoint),
                       "origin_pose": list(pose), "map_revision_before": self.shared_map.revision,
                       "kind": "fresh_local_corridor_support"}
            job["corridor_refresh"] = refresh
            self._emit("observation_need", actor=actor, job_id=job["id"], **copy.deepcopy(refresh),
                       method="stationary_side_view; translation_remains_disabled")
        if (self.time-refresh["started"] > 6. or
                math.dist(pose[:2], refresh["origin_pose"][:2])>.12):
            self._emit("observation_need_unresolved", actor=actor, job_id=job["id"],
                       reason="FRESH_SUPPORT_NOT_OBTAINED_WITHIN_BOUNDED_SIDE_VIEW")
            return None
        self._capture_requests.add(actor)
        job["phase"] = "observing_stale_short_corridor"
        # A separate six-second budget bounds this observation substage.
        # This timestamp is not a claim that translation made progress.
        job["last_measured_progress"] = self.time
        self._hold_targets[actor] = list(pose)
        error = _wrap(refresh["target_yaw"]-pose[2])
        if abs(error)<.06:
            error = .15*math.sin(2.*(self.time-refresh["started"]))
        return [0., 0., _clip(1.5*error, .45)]

    def _publish_support_observation_need(self, job, endpoint, blocked_turn_cell):
        actor = job["actor"]
        start = self._measured[actor]["pose"]
        old = self._support_observation_needs.get(actor)
        if old and old["epoch"] == self.epoch:
            # One published request is an immutable observation contract. A
            # different path can request its own missing cells after this one
            # is resolved or retired, without silently changing a peer's task.
            return
        targets, references = set(), set()
        radius = self.shared_map._radius(actor)
        distance = math.dist(start[:2], endpoint)
        steps = max(1, math.ceil(distance/.05))
        original = set(self.shared_map._footprint_keys(start[:2], radius))
        for n in range(1, steps+1):
            xy = [start[i]+n/steps*(endpoint[i]-start[i]) for i in (0, 1)]
            for key in self.shared_map._footprint_keys(xy, radius):
                row = self.shared_map.shared_grid.get(key)
                if (key not in original and row and row.get("state") == "free" and not row.get("conflict")
                        and abs(row.get("height", 0.)) <= .04
                        and self.time-row["time"] > self.shared_map.config["ttl"]):
                    targets.add(key)
                    references.add(row["evidence_id"])
        if not targets:
            return
        need_id = f"support_refresh:{actor}:{self.epoch}:{self.shared_map.revision}"
        need = {"id": need_id, "need_id": need_id,
            "kind": "stale_execution_support", "map_revision": self.shared_map.revision,
            "requester_actor": actor, "requester_pose": list(start), "epoch": self.epoch,
            "target_cells": [list(key) for key in sorted(targets)],
            "target_xy": [sum(self.shared_map.cell_xy(k)[i] for k in targets)/len(targets) for i in (0, 1)],
            "evidence_ids": sorted(references), "time": self.time,
            "created_at": self.time,
            "blocked_turn_cell": list(blocked_turn_cell),
            "reason": "STALE_SUPPORT_AND_SELF_OBSERVATION_TURN_NOT_AVAILABLE",
            "status": "requires_new_sensor_evidence", "new_support_verified": False}
        self._support_observation_needs[actor] = need
        self._emit("cooperative_observation_requested", **copy.deepcopy(need))

    def _peer_support_candidates(self):
        from .cooperative_observation import generate_peer_support_views
        result = {}
        self.shared_map.states = copy.deepcopy(self._measured)
        for requester, need in list(self._support_observation_needs.items()):
            if (need["epoch"] != self.epoch or not self._measured.get(requester, {}).get("active")
                    or math.dist(self._measured[requester]["pose"][:2], need["requester_pose"][:2]) > .8):
                del self._support_observation_needs[requester]
                continue
            rows = [self.shared_map.shared_grid.get(tuple(k), {}) for k in need["target_cells"]]
            if rows and all(row.get("state") == "free" and not row.get("conflict") and
                    abs(row.get("height", 0.)) <= .04 and
                    need["created_at"] < row.get("time", -math.inf) <= self.time and
                    self.time-row["time"] <= self.shared_map.config["ttl"] for row in rows):
                carriers, sensors = set(), set()
                unknown_source = False
                for row in rows:
                    evidence = self.shared_map.evidence.get(row.get("evidence_id"), {})
                    sensor = row.get("actor", evidence.get("actor"))
                    carrier = row.get("carrier", evidence.get("carrier", sensor))
                    if not isinstance(carrier, str) or not carrier:
                        unknown_source = True
                    else:
                        carriers.add(carrier)
                    if isinstance(sensor, str) and sensor:
                        sensors.add(sensor)
                attribution = ("unknown" if unknown_source or not carriers else
                    "self" if carriers == {requester} else "mixed" if requester in carriers else "peer")
                self._emit("cooperative_support_refreshed", requester_actor=requester, need_id=need["id"],
                    created_at=need["created_at"], target_cells=copy.deepcopy(need["target_cells"]),
                    evidence_ids=sorted({row["evidence_id"] for row in rows}),
                    evidence_attribution=attribution, source_carriers=sorted(carriers), source_sensor_actors=sorted(sensors),
                    source="new_measured_support_cells; arrival_or_model_text_is_not_completion")
                del self._support_observation_needs[requester]
                continue
            if self.mode != "SPLIT":
                continue
            for actor in ("A", "B"):
                if actor == requester or not self.robots[actor]["active"]:
                    continue
                idle = not any(j["actor"] == actor for j in self.jobs.values())
                offers = generate_peer_support_views(need, actor, self._measured[actor]["pose"],
                    self.shared_map, now=self.time, epoch=self.epoch, actor_idle=idle)
                for candidate in offers["candidates"]:
                    failed = self._failed_goals.get(candidate["id"])
                    if failed and self.time-failed[1] < self.exploration_config["frontier_goal_holdoff_seconds"]:
                        continue
                    self._candidate_records[candidate["id"]] = candidate
                    self.graph["nodes"][candidate["id"]] = {"xy": list(candidate["xy"]),
                        "yaw": candidate["yaw"], "support_z": 0., "source": candidate["source"]}
                    result.setdefault(actor, []).append(candidate)
        return result

    def _peer_obstruction(self, job, other, endpoint):
        if self.mode != "SPLIT" or job["actor"] not in ("A", "B") or other not in ("A", "B"):
            return None
        existing = next(((a, r["yield_to"]) for a, r in self._traffic_yields.items()
                         if {a, r["yield_to"]} == {job["actor"], other}), None)
        if existing:
            yielding, passing = existing
        else:
            other_job = next((j for j in self.jobs.values()
                              if j["actor"] == other and j["skill"] == "navigate"), None)
            # Among two actual navigation intents use stable A-before-B
            # priority. An idle body yields to the one actual moving intent.
            passing = min(job["actor"], other) if other_job else job["actor"]
            yielding = other if passing == job["actor"] else job["actor"]
        if yielding not in self._traffic_yields:
            passing_job = job if job["actor"] == passing else next(
                (j for j in self.jobs.values() if j["actor"] == passing and j["skill"] == "navigate"), None)
            if passing_job is None:
                return None
            origin = list(self._measured[passing]["pose"][:2])
            path = [origin, *copy.deepcopy(passing_job["waypoints"][passing_job["index"]:])]
            self._traffic_yields[yielding] = {"yield_to": passing, "started": self.time,
                "epoch": self.epoch, "reference_path": path, "status": "needs_observed_parking",
                "origin_of_passing_actor": origin,
                "meaning": "bounded_navigation_intent_not_environment_truth"}
            self._emit("traffic_yield_requested", actor=yielding, yield_to=passing,
                       source="measured_peer_obstruction", expires_after_s=40.)
        if job["actor"] == yielding:
            self._finish(job, "CANCELLED", "YIELDING_TO_HIGHER_PRIORITY_PEER")
            return [0., 0., 0.]
        return None

    def _traffic_candidates(self):
        from .perception import _distance_to_segment
        if self.mode != "SPLIT":
            self._traffic_yields.clear()
            return {}
        offers = {}
        for actor, request in list(self._traffic_yields.items()):
            passing = request["yield_to"]
            start = self._measured[actor]["pose"][:2]
            origin = request["origin_of_passing_actor"]
            path = request["reference_path"]
            point = self._measured[passing]["pose"][:2]
            nearest, progress, total = float("inf"), 0., 0.
            for a, b in zip(path, path[1:]):
                delta = [b[i]-a[i] for i in (0, 1)]
                length = math.hypot(*delta)
                fraction = min(1., max(0., sum((point[i]-a[i])*delta[i] for i in (0, 1))/max(length**2, 1e-12)))
                distance = math.dist(point, [a[i]+fraction*delta[i] for i in (0, 1)])
                if distance < nearest:
                    nearest, progress = distance, total+fraction*length
                total += length
            if (request["epoch"] != self.epoch or self.time-request["started"]>40. or
                    (progress>=min(1.8, max(0., total-.10)) and nearest<.5
                     and math.dist(start, point)>1.2)):
                del self._traffic_yields[actor]
                self._emit("traffic_yield_released", actor=actor, yield_to=passing)
                continue
            if request.get("parked"):
                offers[actor] = []
                continue
            if request.get("parking_xy"):
                choices = [request["parking_xy"]]
            else:
                choices = sorted((self.shared_map.cell_xy(k) for k, row in self.shared_map.shared_grid.items()
                    if row["state"] == "free" and not row.get("conflict") and
                    .6 <= math.dist(self.shared_map.cell_xy(k), start) <= 1.8), key=lambda xy: math.dist(xy, start))
            for xy in choices:
                if min((_distance_to_segment(xy, a, b) for a, b in zip(path, path[1:])), default=0.)<1.0:
                    continue
                if math.dist(xy, self._measured[passing]["pose"][:2])<self.parameters["minimum_separation"]+.1:
                    continue
                plan = self.shared_map.plan_path(actor, start, xy, now=self.time)
                if plan["status"] != "clear":
                    continue
                request["parking_xy"] = list(xy)
                request.setdefault("parking_yaw", self._measured[actor]["pose"][2])
                request["status"] = "moving_to_observed_parking"
                identifier = f"{actor}:observed_yield:{self.epoch}:{self.shared_map.cell_key(xy)}"
                yaw = request["parking_yaw"]
                candidate = {"id": identifier, "actor": actor, "xy": list(xy), "yaw": yaw,
                    "gain": 0, "score": 100., "cost": plan["cost"], "kind": "observed_traffic_yield",
                    "observed_at": self.time, "epoch": self.epoch, "yield_to": passing,
                    "source": "observed_free_parking_off_current_partner_route"}
                self._candidate_records[identifier] = candidate
                self.graph["nodes"][identifier] = {"xy": list(xy), "yaw": yaw, "support_z": 0.,
                    "source": candidate["source"]}
                offers[actor] = [candidate]
                break
            else:
                request["status"] = "parking_support_or_route_unknown"
                offers[actor] = []
        return offers

    def _finish(self, job, status, reason):
        candidate = self._candidate_records.get(job.get("command", {}).get("target"), {})
        event_start = len(self.events)
        super()._finish(job, status, reason)
        # GroundedMission may convert an attempted success into either a
        # bounded sample wait or an actual failed visual verification. Track
        # the final measured result, not this method's input status.
        if job["skill"] == "inspect":
            final = next((e for e in reversed(self.events[event_start:])
                          if e.get("type") == "skill_result" and e.get("job_id") == job["id"]), None)
            if final and final["status"] != "SUCCEEDED":
                self._inspection_failures[job["actor"], job["command"]["task_id"]] = {
                    "time": self.time, "pose": list(self._measured[job["actor"]]["pose"]), "reason": final["reason"]}
        if status == "SUCCEEDED" and candidate.get("kind") == "observed_rendezvous":
            self.robots[job["actor"]]["node"] = candidate["station_node"]
        if status == "SUCCEEDED" and candidate.get("kind") == "observed_traffic_yield":
            if job["actor"] in self._traffic_yields:
                self._traffic_yields[job["actor"]].update(parked=True, status="holding_for_partner_passage")
        if status == "SUCCEEDED" and candidate.get("kind") == "observed_peer_support_view":
            self._capture_requests.add(job["actor"])
            self._emit("peer_observation_view_reached", actor=job["actor"], need_id=candidate.get("need_id"),
                       new_support_verified=False, meaning="view_attempt_only; new measured cells must resolve the need")
        self._check_task_completion()

    def metrics(self):
        result = super().metrics()
        result["success"] = self.done
        result["flexible_topology"] = {"completion_scope": self.flexible_config["completion_scope"],
            "require_independent_split_mapping": self.flexible_config["require_independent_split_mapping"],
            "task_verified": self._task_scoped_complete, "localization": "ideal_pose_not_slam",
            "mapping_source": "onboard_ranges_and_registered_rgbd_not_scene_geometry",
            "terrain_execution_validated": False,
            "static_observed_support": self.shared_map.config.get("static_observed_support", False),
            "shared_environment_revision": self.world_memory.snapshot(now=self.time)["revision"]}
        result["reconfiguration_workflow"] = self._assembly_snapshot()
        result["cooperative_observation"] = {
            "requests": sum(e["type"] == "cooperative_observation_requested" for e in self.events),
            "views_reached": sum(e["type"] == "peer_observation_view_reached" for e in self.events),
            "support_refreshes": sum(e["type"] == "cooperative_support_refreshed" for e in self.events),
            "peer_evidence_refreshes": sum(e["type"] == "cooperative_support_refreshed" and
                e.get("evidence_attribution") in ("peer", "mixed") for e in self.events),
            "self_only_refreshes": sum(e["type"] == "cooperative_support_refreshed" and
                e.get("evidence_attribution") == "self" for e in self.events),
            "unresolved_at_stop": copy.deepcopy(list(self._support_observation_needs.values())),
            "completion_basis": "new_measured_support_cells; viewpoint_arrival_is_not_completion",
            "attribution_scope": "measured_source_provenance; not_a_causal_assistance_success_rate"}
        return result
