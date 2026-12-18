"""Explicit commissioning terrain service for the research demonstration.

This opt-in adapter reuses the measured motion-skill controller.  The fixture
and support-height priors belong to the commissioning service, not to the
observation map or elevation detector.  They never create free map cells.
Unknown-map FlexibleTopologyMission retains its original disabled terrain gate.
"""
from __future__ import annotations

import copy
import math

from .core import edge_key
from .motion_fixture_validation import MotionFixtureError, validate_motion_fixtures
from .motion_skill_runtime import MotionSkillMissionMixin
from .motion_skills import MotionSkillPackage
from .support_surfaces import SupportSurfaceMap


def _finite_pose(pose):
    return (isinstance(pose, (tuple, list)) and len(pose) == 3 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in pose))


def build_research_terrain_package(catalogue, metadata_provider, fixture):
    """Bind a named measured trial to an explicitly surveyed translated fixture.

    The trial's complete conditions are preserved, including policy, collision,
    material and timing identities.  No inferred partial staircase supplies a
    missing number of stairs, landing dimension, or capability certificate.
    """
    if fixture.get("source") != "surveyed_commissioning_fixture":
        raise ValueError("Research terrain requires an explicit commissioning fixture")
    pose = fixture.get("fixture_pose")
    if not _finite_pose(pose) or abs(pose[2] / (math.pi / 2) - round(pose[2] / (math.pi / 2))) > 1e-8:
        raise ValueError("Research terrain fixture needs a finite cardinal pose")
    identifier = fixture.get("id", "research_stairs")
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("Research terrain requires a nonempty identifier")
    matches = [t for t in catalogue.get("trials", []) if t.get("evidence_id") == fixture.get("reference_evidence_id")]
    if len(matches) != 1:
        raise ValueError("Research terrain requires exactly one declared reference trial")
    trial = matches[0]
    if trial.get("actor") != "AB" or trial.get("skill") != "ascend_stairs" or trial.get("outcome", {}).get("status") != "succeeded":
        raise ValueError("Research terrain requires a successful AB full-stair trial")
    c, baseline = trial["conditions"], trial["baseline"]
    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    def xy(x, y):
        return [pose[0] + cosine*x - sine*y, pose[1] + sine*x + cosine*y]
    start, end = identifier + ":entry", identifier + ":landing"
    graph = {"nodes": {
        start: {"xy": xy(baseline["x"], baseline["y"]), "yaw": pose[2], "support_z": 0.,
                "source": "commissioned_skill_entry_not_observed_environment_goal"},
        end: {"xy": xy(c["target_x_m"], 0.), "yaw": pose[2], "support_z": c["stair_total_rise_m"],
              "source": "commissioned_skill_endpoint_not_sensor_discovery"}},
        "edges": [{"a": start, "b": end, "requires": "ANY", "motion_skill_only": True,
                   "motion_segment": identifier, "source": "surveyed_commissioning_fixture"}]}
    segment = {"id": identifier, "actor": "AB", "profile": trial["policy"]["profile"],
        "skill": "ascend_stairs", "start_node": start, "end_node": end,
        "fixture_resource": identifier, "geometry_source": "surveyed_test_fixture",
        "conditions": copy.deepcopy(c), "reference_evidence_id": trial["evidence_id"]}
    package = MotionSkillPackage(catalogue, graph, [segment], metadata_provider)
    return package, graph


def validate_research_terrain_fixture(scenario, resolved):
    """Validate the sampled subfixture while allowing a longer flat landing.

    The physical research landing extends beyond the 2.5 m trial landing.
    Only that extension can be clipped for the existing strict checker.  Every
    riser, front edge, width and height stays exact; an obstructed sampled
    region, duplicate slab or shorter landing is still rejected.  Ground-based
    upper slabs with the same top height merely extend that flat landing;
    boxes taller than the landing remain independently checked obstacles.
    """
    from .stair_geometry import staircase_geometry
    if not resolved.get("enabled"):
        raise ValueError("Cannot validate a disabled terrain package")
    c, g = resolved["conditions"], resolved["geometry"]
    pose = g["fixture_pose"]
    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    expected = staircase_geometry(c["stair_count"], c["stair_riser_height_m"], c["stair_tread_depth_m"],
        c["platform_width_m"], c["step_start_x_m"], c["platform_length_m"], c["crossing_margin_m"])["boxes"][-1]
    exp_x0 = expected["center"][0] - expected["size"][0]/2
    exp_x1 = expected["center"][0] + expected["size"][0]/2
    exp_y0, exp_y1 = -c["platform_width_m"]/2, c["platform_width_m"]/2
    local = []
    for index, box in enumerate(scenario.get("obstacles", [])):
        dx, dy = box["center"][0]-pose[0], box["center"][1]-pose[1]
        x, y = cosine*dx+sine*dy, -sine*dx+cosine*dy
        sx, sy, sz = box["size"] if abs(cosine)>.5 else (box["size"][1], box["size"][0], box["size"][2])
        local.append((index, x-sx/2, y-sy/2, x+sx/2, y+sy/2, box["center"][2]-sz/2, box["center"][2]+sz/2))
    slabs = [r for r in local if abs(r[1]-exp_x0)<.001 and r[3]>=exp_x1-.001 and
        abs(r[2]-exp_y0)<.001 and abs(r[4]-exp_y1)<.001 and abs(r[5])<.001 and abs(r[6]-c["stair_total_rise_m"])<.001]
    if len(slabs) != 1:
        raise MotionFixtureError("RESEARCH_LANDING_MISMATCH", resolved["id"], "Need one continuous full-height slab covering the measured landing")
    clipped = copy.deepcopy(scenario)
    slab_index = slabs[0][0]
    for axis, value in enumerate((pose[0]+cosine*expected["center"][0]-sine*expected["center"][1],
                                  pose[1]+sine*expected["center"][0]+cosine*expected["center"][1], expected["center"][2])):
        clipped["obstacles"][slab_index]["center"][axis] = value
    clipped["obstacles"][slab_index]["size"] = list(expected["size"] if abs(cosine)>.5 else
        [expected["size"][1], expected["size"][0], expected["size"][2]])
    # Existing checker deliberately treats touching objects as obstruction.
    # Remove only elevated support slabs with no interior overlap with its
    # protected rectangle.  Boxes in the approach/corridor stay checked.
    baseline = g["reference_trial_baseline"]
    xmin = baseline["x"]-max(c["crossing_margin_m"], 1.2)
    half_width = max(c["platform_width_m"]/2, abs(baseline["y"])+1.2)
    boundary_only = {r[0] for r in local if r[0] != slab_index and
        abs(r[6]-c["stair_total_rise_m"])<.001 and abs(r[5])<.001 and
        (r[1] >= c["stair_landing_start_x_m"]-1e-8 or
         min(r[3], c["stair_landing_end_x_m"])-max(r[1], xmin)<=1e-8 or
         min(r[4], half_width)-max(r[2], -half_width)<=1e-8)}
    clipped["obstacles"] = [box for i, box in enumerate(clipped["obstacles"]) if i not in boundary_only]
    audit = validate_motion_fixtures(clipped, [resolved])
    audit["research_landing_extension"] = {"source_box_index": slab_index,
        "actual_landing_end_local_x_m": slabs[0][3], "validated_sample_end_local_x_m": exp_x1,
        "extension_is_not_extra_capability_evidence": True, "compatible_upper_support_boxes_omitted": sorted(boundary_only),
        "omission_rule": "same_top_height_ground_based_upper_slabs_or_zero_interior_boundary; never_higher_obstacles_or_steps"}
    return audit


class ResearchTerrainMissionMixin(MotionSkillMissionMixin):
    """Opt-in bridge before FlexibleTopologyMission in a commissioning class."""

    def __init__(self, *args, **kwargs):
        self._research_terrain = None
        self._research_local_replan_enabled = False
        self.research_terrain_audit = None
        super().__init__(*args, **kwargs)

    def attach_research_terrain(self, scenario, catalogue, motion):
        if self.jobs or self.shared_map.evidence or self._research_terrain is not None:
            raise ValueError("Attach commissioning terrain before any acquisition or task")
        config = scenario.get("research_protocol", {})
        if config.get("kind") not in ("explicit_three_stage_commissioning", "goal_driven_semantic_room_mission"):
            raise ValueError("Terrain adapter requires an explicit commissioning or goal-driven room mission contract")
        search_radius = config.get("rendezvous_search_radius_m", 4.)
        if (isinstance(search_radius, bool) or not isinstance(search_radius, (int, float))
                or not math.isfinite(search_radius) or not 2. <= search_radius <= 8.):
            raise ValueError("Research rendezvous_search_radius_m must be finite and between 2 and 8 metres")
        local_replan_enabled = config.get("local_navigation_replan_enabled", False)
        if not isinstance(local_replan_enabled, bool):
            raise ValueError("Research local_navigation_replan_enabled must be a boolean")
        package, graph = build_research_terrain_package(catalogue, motion.policy_metadata, config["terrain_fixture"])
        resolved = package.list_skills()[0]
        self.research_terrain_audit = validate_research_terrain_fixture(scenario, resolved)
        surfaces = [{"id": resolved["id"], "source": "surveyed_test_fixture", "kind": "stair_flight",
            "fixture_pose": resolved["geometry"]["fixture_pose"], "conditions": resolved["conditions"]}]
        surfaces.extend(copy.deepcopy(config.get("support_surfaces", [])))
        support = SupportSurfaceMap(surfaces)
        # A support-height reference classifies actual endpoint returns only.
        # It never populates occupancy, elevation memory or target identities.
        self.support_map = support
        self.perception.support_map = support
        self.perception.config["support_surfaces"] = copy.deepcopy(support.surfaces)
        # Register empty observation regions for the declared skill corridor.
        # GroundedMission refreshes edge beliefs from these on each ingest;
        # no authored route is silently treated as an observed clear corridor.
        from .perception import PerceptionSystem
        regions = PerceptionSystem(graph, self.perception.config)
        self.perception.graph["nodes"].update(copy.deepcopy(graph["nodes"]))
        self.perception.graph["edges"].extend(copy.deepcopy(graph["edges"]))
        for name in ("regions", "_region_keys", "_sample_keys", "_last_status"):
            getattr(self.perception, name).update(copy.deepcopy(getattr(regions, name)))
        self.graph["nodes"].update(copy.deepcopy(graph["nodes"]))
        self.graph["edges"].extend(copy.deepcopy(graph["edges"]))
        for edge in self.graph["edges"]:
            self._edges[edge_key(edge["a"], edge["b"])] = edge
        self.attach_motion_skills(package, motion, output_dir=self.shared_map.output_dir)
        self._research_rendezvous_radius_m = float(search_radius)
        self._research_local_replan_enabled = local_replan_enabled
        self._research_terrain = resolved
        self._emit("commissioning_terrain_contract_attached", segment_id=resolved["id"],
            reference_evidence_id=resolved["reference_evidence_id"], map_cells_created=0,
            source="explicit_surveyed_commissioning_fixture_not_sensor_inference",
            capability_scope="exact_sample_contract_no_AB_superiority_claim")

    def research_terrain_offer(self):
        row = self._research_terrain
        if row is None:
            return {"enabled": False, "reason": "COMMISSIONING_TERRAIN_NOT_ATTACHED"}
        start = row["geometry"]["start_pose"]
        at_start = self.mode == "COMBINED" and self._at("AB", start)
        ready = bool(at_start and not self.jobs and self._motion_stationary("AB", row["conditions"]))
        return {"id": row["id"], "enabled": ready,
            "reason": "MATCHED_COMMISSIONED_SKILL_AT_MEASURED_STOP" if ready else "REACH_COMMISSIONED_ENTRY_AND_STOP",
            "entry_pose": list(start), "entry_node": row["start_node"],
            "landing_node": row["end_node"], "profile": row["profile"],
            "evidence_ids": list(row["evidence_ids"]),
            "command": {"skill": "run_motion_skill", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch},
            "source": "surveyed_commissioning_fixture_and_matching_measured_policy_sample",
            "geometry_inferred_from_current_elevation": False,
            "map_free_space_prefilled": False, "AB_only_capability_claim": False}

    terrain_offer = research_terrain_offer

    def _rendezvous_search_radius_m(self):
        if self._research_terrain is None:
            return super()._rendezvous_search_radius_m()
        return self._research_rendezvous_radius_m

    def _rendezvous_route_supported(self, actor, path):
        return super()._rendezvous_route_supported(actor, path) and self._research_flat_route(actor, path)

    def _research_flat_route(self, actor, path):
        """Check a 2-D observed route against the disclosed height reference.

        The observation map intentionally contains no prefabricated free cells.
        Its ordinary A* search is 2-D, though, and can connect observed returns
        on separate levels.  Test every returned segment, including intervals
        whose endpoints happen to share a height.  A rejected route remains
        unknown; this does not prove that no alternative flat route exists.
        """
        if self._research_terrain is None:
            return True
        if not path:
            return False
        points = [self._measured[actor]["pose"][:2], *path]
        return all(self.support_map.constant_height_segment(a, b) for a, b in zip(points, points[1:]))

    def _observed_goal_plan(self, actor, candidate):
        plan = super()._observed_goal_plan(actor, candidate)
        if plan.get("status") == "clear" and not self._research_flat_route(actor, plan.get("path")):
            return {"status": "unknown", "reason": "HEIGHT_TRANSITION_REQUIRES_COMMISSIONED_TERRAIN_SKILL",
                    "route_source": "observed_2d_route_rejected_by_disclosed_support_height_reference"}
        return plan

    def observe(self):
        obs = super().observe()
        if self._research_terrain is None:
            return obs
        offer = self.research_terrain_offer()
        service = {"enabled": True, "scope": "explicit_commissioning_fixture_only",
            "offer": offer, "unknown_terrain_remains_disabled": True,
            "rendezvous_candidate_search": {"radius_m": self._rendezvous_search_radius_m(),
                "meaning": "bounded_service_computation_over_existing_observed_cells_not_new_map_or_sensing",
                "failed_search_does_not_prove_physical_infeasibility": True},
            "local_navigation_replanning": {"enabled": self._research_local_replan_enabled,
                "maximum_attempts_per_job": 3, "new_command_or_sensor_evidence": False},
            "support_reference": "declared_fixture_height_prior; occupancy_still_requires_actual_sensor_returns"}
        rejected = {}
        allowed = {}
        for actor, candidates in obs.get("exploration", {}).get("candidates", {}).items():
            kept = []
            for candidate in candidates:
                if candidate.get("kind") == "clearance_recovery":
                    same_level = self._research_flat_route(actor, [candidate["xy"]])
                else:
                    same_level = self._observed_goal_plan(actor, candidate).get("status") == "clear"
                if same_level:
                    kept.append(candidate)
            rejected[actor] = len(candidates)-len(kept)
            allowed[actor] = {c["id"] for c in kept}
            obs["exploration"]["candidates"][actor] = kept
        service["ordinary_navigation"] = {
            "scope": "whole_observed_route_on_one_declared_flat_level_only",
            "excluded_candidate_counts": rejected,
            "failed_route_search_is_not_proof_of_no_alternative": True}
        obs["research_terrain"] = copy.deepcopy(service)
        obs["flexible_topology"]["terrain_execution"] = copy.deepcopy(service)
        # Flexible frontier generation predates elevated fixtures.  Annotate
        # generated endpoint heights from the disclosed reference, never by
        # modifying their measured XY or filling an occupancy cell.
        for graph in [self.graph, obs.get("graph", {}), *[v.get("graph", {}) for v in
                obs.get("perception", {}).get("roles", {}).values()]]:
            for node in graph.get("nodes", {}).values():
                node["support_z"] = self.support_map.height_at(node["xy"])
        for view in obs.get("perception", {}).get("roles", {}).values():
            for actor, candidates in view.get("exploration", {}).get("candidates", {}).items():
                view["exploration"]["candidates"][actor] = [
                    c for c in candidates if c["id"] in allowed.get(actor, set())]
            view["research_terrain"] = copy.deepcopy(service)
            view["flexible_topology"]["terrain_execution"] = copy.deepcopy(service)
            view["assumptions"]["commissioning_support_prior"] = "declared_fixture_and_upper_support_height; not_unknown_geometry_reconstruction"
        return obs

    snapshot = observe

    def _navigation_terrain_check(self, actor, start_xy, end_xy):
        if self._research_terrain is not None and not self.support_map.constant_height_segment(start_xy, end_xy):
            return "HEIGHT_TRANSITION_REQUIRES_COMMISSIONED_TERRAIN_SKILL"
        return super()._navigation_terrain_check(actor, start_xy, end_xy)

    def _replan_observed_navigation(self, job, endpoint, check, dt):
        """Retain an accepted goal while safely updating its observed route.

        A stopped conservative corridor check need not revoke the user's
        destination when a different already-observed flat route is available.
        This opt-in skill-internal retry changes no body, observation, command,
        resource owner, goal, start time or total timeout.  The next physical
        tick still runs all ordinary navigation guards on the new route.
        """
        if job.get("navigation_execution"):
            # The opt-in SE(2) adapter keeps its yaw/direction semantics and
            # bounded retry budget; do not fall back to an XY-only route.
            return super()._replan_observed_navigation(job, endpoint, check, dt)
        if not getattr(self, "_research_local_replan_enabled", False):
            return None
        actor = job.get("actor")
        if (self._research_terrain is None or job.get("skill") != "navigate"
                or job.get("clearance_recovery") or self.mode not in ("SPLIT", "COMBINED")
                or self.fatal_error or self._pending_transition or self.jobs.get(job.get("id")) is not job
                or actor not in self._measured or not self._measured[actor].get("active")
                or job.get("command", {}).get("expected_epoch") != self.epoch
                or not job.get("resources")
                or any(self._resources.get(r) != job["id"] for r in job["resources"])):
            return None
        current = list(self._measured[actor]["pose"])
        last = job.get("observed_replan_last_attempt")
        attempts = job.get("observed_replan_attempts", 0)
        if attempts >= 3:
            self._emit("navigation_local_replan_declined", job_id=job["id"], actor=actor,
                reason="BOUNDED_REPLAN_BUDGET_EXHAUSTED", attempts=attempts, maximum_attempts=3)
            return None
        if (last and last["map_revision"] == self.shared_map.revision
                and self.time-last["time"] < .75 and math.dist(current[:2], last["pose"][:2]) < 1e-6
                and math.dist(endpoint, last.get("endpoint", endpoint)) < 1e-6):
            self._emit("navigation_local_replan_declined", job_id=job["id"], actor=actor,
                reason="SAME_MAP_AND_NEAR_IDENTICAL_MEASURED_POSE", attempts=attempts)
            return None
        attempts += 1
        job["observed_replan_attempts"] = attempts
        job["observed_replan_last_attempt"] = {"time": self.time, "map_revision": self.shared_map.revision,
                                               "pose": list(current), "endpoint": list(endpoint)}
        self.shared_map.states = copy.deepcopy(self._measured)
        plan = self.shared_map.plan_path(actor, current[:2], job["goal_xy"], now=self.time)
        reason = None
        if plan.get("status") != "clear" or len(plan.get("path", [])) < 2:
            reason = "NO_ALTERNATIVE_OBSERVED_PATH"
        elif not self._research_flat_route(actor, plan["path"]):
            reason = "ALTERNATIVE_ROUTE_REQUIRES_UNREGISTERED_HEIGHT_TRANSITION"
        else:
            first = plan["path"][1]
            fraction = min(1., .65/max(math.dist(current[:2], first), .001))
            first_endpoint = [current[i]+fraction*(first[i]-current[i]) for i in (0, 1)]
            fresh = self.shared_map.navigation_check(actor, current[:2], first_endpoint,
                                                      now=self.time, require_fresh=True)
            if fresh.get("status") != "clear":
                reason = "ALTERNATIVE_FIRST_CORRIDOR_NOT_FRESH_AND_CLEAR:"+fresh.get("reason", fresh["status"])
        if reason is not None:
            self._emit("navigation_local_replan_declined", job_id=job["id"], actor=actor,
                reason=reason, attempts=attempts, maximum_attempts=3,
                map_revision=self.shared_map.revision, goal_xy=list(job["goal_xy"]),
                new_sensor_evidence=False, new_command=False)
            return None
        previous = copy.deepcopy(job["waypoints"])
        previous_revision = job["map_revision"]
        previous_index = job["index"]
        path = [list(point) for point in plan["path"]]
        job.update(waypoints=path, index=1, map_revision=self.shared_map.revision,
            phase="following_observed_grid_path", waiting=False, traffic_wait_started=None,
            last_measured_progress=self.time, best_remaining=plan["cost"],
            best_final_yaw=abs((current[2]-job["goal_yaw"]+math.pi)%(2*math.pi)-math.pi), progress_waypoint=1)
        job.pop("corridor_refresh", None)
        self._hold_targets[actor] = list(current)
        self._emit("navigation_replanned_from_observation", job_id=job["id"], actor=actor,
            attempts=attempts, maximum_attempts=3, goal_xy=list(job["goal_xy"]), goal_yaw=job["goal_yaw"],
            target=job["command"]["target"], measured_pose=list(current),
            previous_map_revision=previous_revision, map_revision=self.shared_map.revision,
            previous_path_index=previous_index, previous_route=previous, route=copy.deepcopy(path),
            failed_corridor_endpoint=list(endpoint), first_checked_endpoint=first_endpoint,
            first_corridor_check=copy.deepcopy(fresh), evidence_ids=list(fresh.get("evidence_ids", [])),
            source="same_goal_observed_ASTAR_with_unchanged_height_peer_and_freshness_guards",
            new_command=False, new_job=False, new_sensor_evidence=False, body_state_writes=0,
            total_skill_timeout_unchanged=True, this_tick="zero_motion_command_then_full_guards_next_tick")
        return [0., 0., 0.]

    def _dock_swept_support(self, site):
        if self._research_terrain is None or not self.shared_map.config.get("static_observed_support"):
            return super()._dock_swept_support(site)
        # This commissioning scene already declares stationary support and
        # latches observed occupancy. Docking uses that same explicit policy
        # as ordinary navigation: old *measured* floor may persist, but both
        # physical carriers must still acquire new sensor frames. No-return,
        # never-observed, conflicted or occupied cells remain unavailable.
        heartbeats = {a: self.shared_map._carrier_heartbeat(a, self.time) for a in ("A", "B")}
        live = all(row["fresh"] for row in heartbeats.values())
        cx, cy, yaw = site["pose"]
        missing, occupied, evidence = [], [], set()
        historical = 0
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
                if not row or row["state"] != "free" or abs(row.get("height", 0.))>.04:
                    missing.append([ix, iy])
                else:
                    evidence.add(row["evidence_id"])
                    historical += self.time-row["time"] > self.shared_map.config["ttl"]
        return {"status": "blocked" if occupied else "unknown" if missing or not live else "clear",
                "unknown_or_stale_cells": len(missing), "occupied_cells": len(occupied),
                "persistent_observed_support_cells": historical,
                "carrier_sensor_heartbeats": heartbeats,
                "reason": "OBSERVED_STATIC_SUPPORT_WITH_TWO_LIVE_CARRIERS" if live else "BOTH_CARRIER_SENSOR_HEARTBEATS_REQUIRED",
                "evidence_ids": sorted(evidence), "map_revision": self.shared_map.revision,
                "source": "explicit_static_observed_docking_support_with_current_body_only_exemption",
                "support_freshness_policy": "persistent_static_observed_support_with_both_carrier_heartbeats",
                "half_length_m": 1.2, "half_width_m": .55}

    def submit(self, command):
        if isinstance(command, dict) and command.get("skill") == "navigate" and self._research_terrain is not None:
            candidate = self._candidate_records.get(command.get("target"), {})
            actor = command.get("actor")
            # Recovery navigation uses its own admission path in the parent;
            # it must receive the same height boundary check as ordinary A*.
            if (candidate.get("kind") == "clearance_recovery" and actor in self._measured
                    and not self._research_flat_route(actor, [candidate["xy"]])):
                return self._reject(command, "HEIGHT_TRANSITION_REQUIRES_COMMISSIONED_TERRAIN_SKILL")
        if isinstance(command, dict) and command.get("skill") == "run_motion_skill":
            if command.get("expected_epoch") != self.epoch:
                return self._reject(command, "STALE_EPOCH")
            if command.get("actor") != "AB":
                return self._reject(command, "COMMISSIONED_TERRAIN_REQUIRES_AB")
            offer = self.research_terrain_offer()
            if command.get("target") != offer.get("id") or not offer.get("enabled"):
                return self._reject(command, offer.get("reason", "COMMISSIONING_TERRAIN_NOT_AVAILABLE"))
            # Bind logical location from checked real pose, without changing
            # any simulator body, height, velocity or policy state.
            self.robots["AB"]["node"] = self._research_terrain["start_node"]
        return super().submit(command)

    def metrics(self):
        result = super().metrics()
        if self._research_terrain is not None:
            result["commissioning_terrain"] = {"source": "explicit_surveyed_fixture_not_sensor_inference",
                "registered_segment": self._research_terrain["id"],
                "fixture_audit": copy.deepcopy(self.research_terrain_audit),
                "observed_free_space_prefilled": False,
                "successful_traversals": sum(e["type"] == "motion_skill_result" and e.get("status") == "SUCCEEDED"
                    for e in self.events), "AB_superiority_proven": False}
        return result
