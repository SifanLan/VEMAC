"""Goal-driven room survey over measured maps and guarded robot skills.

The original room contract asks for spatial outcomes. Contract v2 additionally
honors the user's explicit two-module corner traversal and exit-room reassembly
requirements. The declared assembly/destination task regions are explicit
task priors; remaining scoring layout is private and never becomes a map/path.
The stair entry/skill/support reference remains an explicitly declared prior.
"""
from __future__ import annotations

import copy
import math
from collections import Counter, deque

KIND = "goal_driven_semantic_room_mission"
DEFAULT_INSTRUCTION = (
    "以AB合体状态进入前方房间，建立完成任务所需的共享几何与语义地图，再沿具备可执行技能的楼梯登上高台。"
    "保持AB实际进入直角通道，停稳观察并评估已注册转向动作；依据真实受限证据及安全撤离许可分体。"
    "让A、B分别实际通过直角通道，进入出口组装区并让出单行出口；两台在已观测安全空间会合、贴近并重新合体。"
    "合体成功后由AB穿过最后一道门进入目标房间，停稳获取足够的新RGB-D环境观测并报告。"
    "未知空间不得当作可通行；若缺少安全动作、技能或证据，报告具体阻塞。"
)
STAGES = (("room_mapping", "进入前方房间并建立任务地图"),
          ("platform_reached", "沿可执行楼梯登上高台"),
          ("terminal_room_observed", "经直角通道入室并停稳观测"))


def _inside(bounds, xy, margin=0.):
    return bounds[0]+margin <= xy[0] <= bounds[2]-margin and bounds[1]+margin <= xy[1] <= bounds[3]-margin


def _angle_coverage(yaws, fov_degrees):
    """Union of measured horizontal sensor viewing sectors, in degrees."""
    if not yaws:
        return 0.
    bins = set()
    for yaw in yaws:
        heading = math.degrees(yaw)
        for offset in range(-int(fov_degrees/2), int(fov_degrees/2)+1):
            bins.add(int(round(heading+offset)) % 360)
    return float(len(bins))


def _camera_yaw(frame):
    camera = frame.get("camera_pose", {})
    q = camera.get("quaternion_wxyz")
    convention = camera.get("convention")
    if not isinstance(q, (list, tuple)) or len(q) != 4 or convention not in ("world", "ros", "opengl"):
        return None  # body yaw is not silently substituted for camera extrinsics
    if not all(isinstance(x, (float, int)) and math.isfinite(x) for x in q):
        return None
    norm = math.sqrt(sum(x*x for x in q))
    if norm <= 1e-9:
        return None
    w, x, y, z = [v/norm for v in q]
    if convention == "world":
        forward = (1-2*(y*y+z*z), 2*(x*y+w*z))
    else:
        sign = -1. if convention == "opengl" else 1.
        forward = (sign*2*(x*z+w*y), sign*2*(y*z-w*x))
    return math.atan2(forward[1], forward[0]) if math.hypot(*forward) > .1 else None


class RoomMissionMixin:
    """MRO: ObservedCorridor, RoomMission, ResearchTerrain, FlexibleTopology."""

    def __init__(self, scenario, *args, **kwargs):
        config = copy.deepcopy(scenario.get("room_mission", {}))
        if not config.get("enabled") or scenario.get("research_protocol", {}).get("kind") != KIND:
            raise ValueError("Room mission needs an explicitly enabled goal-driven scenario")
        self.room_mission_config = config
        self.research_protocol_config = copy.deepcopy(scenario["research_protocol"])
        self._require_both_corner = config.get("require_both_modules_corner_traversal", False)
        self._require_terminal_redock = config.get("require_redock_before_terminal_entry", False)
        self._require_initial_split_mapping = config.get("require_initial_split_mapping", False)
        if not isinstance(self._require_initial_split_mapping, bool):
            raise ValueError("require_initial_split_mapping must be a boolean")
        self._initial_mapping_distance = config.get("minimum_initial_mapping_distance_m", 1.)
        self._initial_mapping_frames = config.get("minimum_initial_mapping_frames_each", 3)
        if (isinstance(self._initial_mapping_distance, bool)
                or not isinstance(self._initial_mapping_distance, (int, float))
                or not math.isfinite(self._initial_mapping_distance) or self._initial_mapping_distance <= 0.):
            raise ValueError("minimum_initial_mapping_distance_m must be finite and positive")
        if (isinstance(self._initial_mapping_frames, bool) or not isinstance(self._initial_mapping_frames, int)
                or self._initial_mapping_frames < 1):
            raise ValueError("minimum_initial_mapping_frames_each must be a positive integer")
        coverage = config.get("initial_mapping_coverage", {})
        if not isinstance(coverage, dict):
            raise ValueError("initial_mapping_coverage must be a configuration object")
        self._initial_mapping_coverage = {
            "enabled": False, "tile_size_m": .6, "minimum_samples_per_tile": 3,
            "minimum_coverage_ratio": .82, "minimum_observed_floor_area_m2": 55.,
            "world_ground_tolerance_m": .12, "minimum_travel_each_m": 6.,
            "minimum_distinct_viewpoints_each": 3, "viewpoint_separation_m": 1., **copy.deepcopy(coverage)}
        if not isinstance(self._initial_mapping_coverage["enabled"], bool):
            raise ValueError("initial_mapping_coverage.enabled must be boolean")
        for field in ("tile_size_m", "minimum_coverage_ratio", "minimum_observed_floor_area_m2",
                      "world_ground_tolerance_m", "minimum_travel_each_m", "viewpoint_separation_m"):
            value = self._initial_mapping_coverage[field]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0.):
                raise ValueError("initial_mapping_coverage."+field+" must be finite and positive")
        if self._initial_mapping_coverage["minimum_coverage_ratio"] > 1.:
            raise ValueError("initial_mapping_coverage.minimum_coverage_ratio cannot exceed one")
        for field in ("minimum_samples_per_tile", "minimum_distinct_viewpoints_each"):
            value = self._initial_mapping_coverage[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("initial_mapping_coverage."+field+" must be a positive integer")
        self._room_coverage_cache = None
        if not isinstance(self._require_both_corner, bool) or not isinstance(self._require_terminal_redock, bool):
            raise ValueError("Room team-contract requirements must be explicit booleans")
        if self._require_terminal_redock and (not self._require_both_corner or config.get("terminal_required_actor") != "AB"):
            raise ValueError("Terminal redock requires both-module traversal and terminal_required_actor=AB")
        evaluation = scenario.get("evaluation", {})
        # Scoring geometry creates no observations, free cells, goals or paths.
        # The team contract separately discloses assembly/destination bounds as
        # task-designated regions, explicitly distinct from sensed architecture.
        self._room_scoring = {
            "lower": copy.deepcopy(evaluation["lower_hall_bounds_xy"]),
            "landing": copy.deepcopy(evaluation["upper_walkable_rectangles_xy"][0]),
            "horizontal": copy.deepcopy(evaluation["upper_walkable_rectangles_xy"][1]),
            "vertical": copy.deepcopy(evaluation["upper_walkable_rectangles_xy"][2]),
            "terminal": copy.deepcopy(evaluation["upper_walkable_rectangles_xy"][3]),
            "upper_z": float(evaluation["upper_support_z_m"]),
        }
        if self._require_terminal_redock:
            areas = evaluation.get("room_mission_areas", {})
            if not all(key in areas for key in ("assembly_bounds_xy", "terminal_room_bounds_xy", "final_door", "support_z_m")):
                raise ValueError("Team room mission requires separate private assembly, final-door and destination scoring areas")
            self._room_scoring.update(assembly=copy.deepcopy(areas["assembly_bounds_xy"]),
                terminal=copy.deepcopy(areas["terminal_room_bounds_xy"]), final_door=copy.deepcopy(areas["final_door"]),
                upper_z=float(areas["support_z_m"]))
            if self._room_scoring["final_door"].get("direction") != "positive_y":
                raise ValueError("Current final-door verifier supports only the declared positive_y door")
        else:
            self._room_scoring["assembly"] = copy.deepcopy(self._room_scoring["terminal"])
        self._research_phase = "room_mapping"
        self._research_stage = 0
        self._research_stage_rows = [dict(id=i, label=l, status="active" if n == 0 else "pending",
            completed_at=None, evidence_ids=[]) for n, (i, l) in enumerate(STAGES)]
        self._research_event_started = False
        self._research_first_split_epoch = None
        self._research_stair_result = None
        self._research_frame_origin = {"A": 0, "B": 0}
        self._room_frames = {}
        self._room_area_cache = {}
        self._room_corridor_witnesses = {a: {k: None for k in ("horizontal", "vertical", "assembly_entry", "entry")}
                                         for a in ("A", "B", "AB")}
        self._room_observation_result = None
        self._room_corner_passed = {"A": False, "B": False}
        self._room_redock_result = None
        self._room_final_door_crossing = None
        self._room_last_combined_pose = None
        self._room_follow_goal_status = {"status": "not_needed"}
        self._room_assembly_candidate_ids = {"A": [], "B": []}
        self._room_initial_split = None
        self._room_initial_mapping_motion = {}
        self._room_initial_mapping_satisfied_at = None
        self._room_initial_mapping_qualification = None
        self._room_initial_redock_result = None
        super().__init__(scenario, *args, **kwargs)
        self.flexible_config["require_independent_split_mapping"] = self._require_initial_split_mapping
        self.task_intent = config.get("user_instruction", DEFAULT_INSTRUCTION)
        self._tasks = {identifier: {"id": identifier, "node": "deployment", "requires": "ANY",
            "duration": 0., "status": "pending", "depends_on": [STAGES[n-1][0]] if n else [],
            "verification": {"kind": "measured_room_mission_goal", "goal_id": identifier},
            "target_description": label, "node_meaning": "task_anchor_not_a_navigation_waypoint"}
            for n, (identifier, label) in enumerate(STAGES)}
        if self._require_terminal_redock:
            label = "双模块通过直角通道、出口重合体并由AB入室观测"
            self._research_stage_rows[2]["label"] = label
            self._tasks["terminal_room_observed"]["target_description"] = label
        if self._require_initial_split_mapping:
            label = "AB入场后分体独立共享建图，再会合重组为AB"
            self._research_stage_rows[0]["label"] = label
            self._tasks["room_mapping"]["target_description"] = label

    @property
    def done(self):
        return (self._research_phase == "complete" and not self.jobs
                and not self._assembly_active() and not self.fatal_error)

    def _check_task_completion(self):
        return None  # device-inspection completion cannot finish this request

    def _check_completion(self):
        self._completion = {"scope": KIND, "whole_building_mapping_claim": False}

    def _research_complete_stage(self, metrics):
        row = self._research_stage_rows[self._research_stage]
        ids = metrics.get("evidence_ids", [])
        row.update(status="done", completed_at=self.time, evidence_ids=list(ids)[-16:],
                   metrics=copy.deepcopy(metrics))
        self._tasks[row["id"]].update(status="done", completed_at=self.time)
        self._emit("stage_completed", stage_id=row["id"], label=row["label"],
            metrics=copy.deepcopy(metrics), evidence_ids=list(ids)[-16:],
            verification="measured_motion_and_acquired_sensor_frames_not_model_self_report")
        self._research_stage += 1
        if self._research_stage < len(STAGES):
            following = self._research_stage_rows[self._research_stage]
            following["status"] = "active"
            self._emit("stage_entered", stage_id=following["id"], label=following["label"], source="user_spatial_goal_order")

    def _observed_area(self, bounds, evidence_ids=None):
        # A physics tick acquires no new map. Reuse the exact same evidence
        # calculation until a real ingestion changes the map revision.
        cache_key = (self.shared_map.revision, tuple(bounds),
                     None if evidence_ids is None else frozenset(evidence_ids))
        if cache_key not in self._room_area_cache:
            value = round(sum(1 for key, row in self.shared_map.shared_grid.items()
                if _inside(bounds, self.shared_map.cell_xy(key)) and row.get("state") in ("free", "occupied")
                and row.get("evidence_id") and (evidence_ids is None or row["evidence_id"] in evidence_ids))
                * self.shared_map.resolution**2, 4)
            if len(self._room_area_cache) >= 16:
                self._room_area_cache.clear()
            self._room_area_cache[cache_key] = value
        return self._room_area_cache[cache_key]

    def _observed_mapping_coverage(self):
        """Coarse coverage of an observed floor envelope, never a navigation map.

        The entry plane comes from observed wall bands. World ground heights
        come from actual surface returns; shared_grid.height alone is relative
        to local support and cannot separate the lower and upper floors.
        """
        config = self._initial_mapping_coverage
        if not config["enabled"]:
            return {"enabled": False, "coverage_satisfied": True}
        cache_key = (self.shared_map.revision, self.epoch,
                     self.doorway.get("forward_m") if self.doorway else None)
        if self._room_coverage_cache and self._room_coverage_cache[0] == cache_key:
            return copy.deepcopy(self._room_coverage_cache[1])
        tile = config["tile_size_m"]
        minimum = config["minimum_samples_per_tile"]
        ground = self.shared_map.config["ground_z"]
        tolerance = config["world_ground_tolerance_m"]
        floor = {}
        if self.doorway and self.deployment_pose is not None:
            for grid in getattr(self.perception, "surface_grids", {}).values():
                for key, surface in grid.items():
                    current = self.shared_map.shared_grid.get(key, {})
                    if current.get("state") != "free" or current.get("conflict") or not surface.get("ground_count"):
                        continue
                    support = surface.get("support_height_range_m")
                    height = surface.get("ground_height_range_m")
                    if (not support or not height or
                            not ground-tolerance <= support[0]+height[0] <= support[1]+height[1] <= ground+tolerance):
                        continue
                    xy = self.shared_map.cell_xy(key)
                    if self._deployment_coordinates(xy)[0] <= self.doorway["forward_m"]+.15:
                        continue
                    floor[key] = surface
        counts = Counter((math.floor(self.shared_map.cell_xy(k)[0]/tile),
                          math.floor(self.shared_map.cell_xy(k)[1]/tile)) for k in floor)
        # Connectivity only groups actual measurement bins. It grants neither
        # clearance across those bins nor support in their unobserved portions.
        component = set()
        if counts:
            origins = [r["origin_pose"] for r in self._room_initial_mapping_motion.values()]
            if not origins and self._measured.get("AB", {}).get("active"):
                origins = [self._measured["AB"]["pose"]]
            seeds = [min(counts, key=lambda k: math.dist(((k[0]+.5)*tile, (k[1]+.5)*tile), p[:2]))
                     for p in origins]
            todo = deque(seeds)
            component.update(seeds)
            while todo:
                x, y = todo.popleft()
                for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                    key = x+dx, y+dy
                    if key in counts and key not in component:
                        component.add(key)
                        todo.append(key)
        bounds = None
        envelope = set()
        known = set()
        floor_keys = []
        if component:
            xmin, xmax = min(k[0] for k in component), max(k[0] for k in component)
            ymin, ymax = min(k[1] for k in component), max(k[1] for k in component)
            bounds = [xmin*tile, ymin*tile, (xmax+1)*tile, (ymax+1)*tile]
            envelope = {(x,y) for x in range(xmin,xmax+1) for y in range(ymin,ymax+1)}
            known = {k for k in component if counts[k] >= minimum}
            # Measured obstacles also explain a tile; they never become floor.
            blocked = Counter((math.floor(self.shared_map.cell_xy(k)[0]/tile),
                               math.floor(self.shared_map.cell_xy(k)[1]/tile))
                              for k, row in self.shared_map.shared_grid.items()
                              if row.get("state") == "occupied" and row.get("evidence_id"))
            known.update(k for k in envelope if blocked[k] >= minimum)
            floor_keys = [k for k in floor if (math.floor(self.shared_map.cell_xy(k)[0]/tile),
                                             math.floor(self.shared_map.cell_xy(k)[1]/tile)) in component]
        ratio = len(known)/len(envelope) if envelope else 0.
        area = len(floor_keys)*self.shared_map.resolution**2
        unknown = envelope-known
        boundary = sum(any((k[0]+dx,k[1]+dy) in unknown for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
                       for k in known)
        missing = []
        if not self.doorway:
            missing.append("observed_entry_plane")
        if area < config["minimum_observed_floor_area_m2"]:
            missing.append("more_actual_lower_floor_surface_observations")
        if ratio < config["minimum_coverage_ratio"]:
            missing.append("unobserved_pockets_in_observed_floor_envelope")
        result = {"enabled": True, "coverage_satisfied": not missing, "missing": missing,
            "map_revision": self.shared_map.revision, "tile_size_m": tile,
            "minimum_samples_per_tile": minimum, "observed_envelope_bounds_xy_m": bounds,
            "observed_floor_area_m2": round(area,4), "required_floor_area_m2": config["minimum_observed_floor_area_m2"],
            "coarse_coverage_ratio": round(ratio,4), "required_coverage_ratio": config["minimum_coverage_ratio"],
            "observed_envelope_tiles": len(envelope), "observed_tiles": len(known), "unknown_tile_count": len(unknown),
            "observed_unknown_boundary_tiles": boundary,
            "evidence_ids": sorted({floor[k]["evidence_id"] for k in floor_keys})[-8:],
            "source": "actual_world_ground_surface_returns_inside_observed_entry_plane",
            "scope": "coarse_observed_connected_floor_envelope_not_hidden_room_or_building_completeness",
            "bounds_status": "observation_derived_envelope_not_authored_room_bounds",
            "world_ground_reference_m": ground, "world_ground_tolerance_m": tolerance,
            "relative_support_height_alone_used": False,
            "unobserved_tiles_are_navigation_goals": False, "map_cells_created": 0}
        self._room_coverage_cache = (cache_key, result)
        return copy.deepcopy(result)

    def _mapping_metrics(self):
        rows = [r for r in self._room_frames.values() if _inside(self._room_scoring["lower"], r["pose"])]
        metrics = {"entry_crossed": bool(self.entry_crossed),
            "observed_room_area_m2": self._observed_area(self._room_scoring["lower"]),
            "actual_rgbd_frames_inside_room": len(rows), "evidence_ids": [r["id"] for r in rows[-12:]],
            "localization": "ideal_common_pose_not_SLAM", "independent_split_mapping_required": self._require_initial_split_mapping,
            "whole_building_mapping_claim": False}
        if not self._require_initial_split_mapping:
            return metrics
        split = self._room_initial_split
        coverage = self._observed_mapping_coverage()
        coverage_required = self._initial_mapping_coverage["enabled"]
        actors = {}
        for actor in ("A", "B"):
            independent = [r for r in rows if split and r["carrier"] == actor
                and r["epoch"] == split["epoch"] and r["time"] > split["time"]]
            motion = self._room_initial_mapping_motion.get(actor, {})
            displacement = motion.get("maximum_displacement_m", 0.)
            viewpoints = []
            for record in independent:
                if all(math.dist(record["pose"][:2], p[:2]) >= self._initial_mapping_coverage["viewpoint_separation_m"]
                       for p in viewpoints):
                    viewpoints.append(record["pose"])
            travel_required = self._initial_mapping_coverage["minimum_travel_each_m"] if coverage_required else 0.
            views_required = self._initial_mapping_coverage["minimum_distinct_viewpoints_each"] if coverage_required else 0
            actors[actor] = {"frames": len(independent), "travel_m": round(motion.get("travel_m", 0.), 4),
                "displacement_m": round(displacement, 4), "evidence_ids": [r["id"] for r in independent[-6:]],
                "distinct_viewpoints": len(viewpoints), "required_travel_m": travel_required,
                "required_distinct_viewpoints": views_required,
                "exploration_satisfied": bool(split and len(independent) >= self._initial_mapping_frames
                    and displacement >= self._initial_mapping_distance
                    and motion.get("travel_m", 0.) >= travel_required and len(viewpoints) >= views_required),
                "motion_source": "actual_lower_room_module_poses_after_successful_initial_split"}
        sufficient = bool(split and all(r["exploration_satisfied"] for r in actors.values())
                          and coverage["coverage_satisfied"])
        qualification = self._room_initial_mapping_qualification
        qualified = bool(qualification and split and qualification["epoch"] == split["epoch"])
        # This is a coarse mapping milestone, not a continuously maintained
        # percentage of a fixed, known room. Later real observations can expand
        # its denominator or reclassify cells without undoing that milestone.
        coverage["completion_effect"] = ("live_dynamic_envelope_statistics_only; saved_qualification_not_revoked"
            if qualified else "current_observation_statistics_used_for_initial_qualification")
        missing = []
        if not self.entry_crossed:
            missing.append("AB_must_enter_front_room")
        if not split:
            missing.append("actual_initial_split_after_room_entry")
        for actor, row in actors.items():
            if row["frames"] < self._initial_mapping_frames:
                missing.append(actor+"_independent_new_RGBD_frames")
            if row["displacement_m"] < self._initial_mapping_distance:
                missing.append(actor+"_actual_independent_exploration_displacement")
            if row["travel_m"] < row["required_travel_m"]:
                missing.append(actor+"_actual_independent_exploration_travel")
            if row["distinct_viewpoints"] < row["required_distinct_viewpoints"]:
                missing.append(actor+"_spatially_distributed_actual_RGBD_viewpoints")
        missing.extend(coverage.get("missing", []))
        if qualified:
            missing = []
        if not self._room_initial_redock_result:
            missing.append("actual_initial_redock_after_independent_mapping")
        metrics.update(initial_split=copy.deepcopy(split), independent_actors=actors,
            independent_mapping_satisfied=qualified or sufficient, exploration_coverage=coverage,
            mapping_qualification=copy.deepcopy(qualification),
            independent_mapping_completion_basis=("saved_actual_mapping_qualification" if qualified
                else "current_actual_mapping_requirements"),
            initial_redock={"status": "done" if self._room_initial_redock_result else
                "awaiting_observed_rendezvous" if self._room_initial_mapping_satisfied_at is not None else "not_ready",
                "result": copy.deepcopy(self._room_initial_redock_result)}, missing=missing,
            independent_mapping_scope="task_scoped_shared_map_not_full_building_coverage")
        return metrics

    def _advance_initial_mapping(self):
        """Verify lower-room exploration and redock without prescribing actions."""
        if not self._require_initial_split_mapping or self._research_stage != 0:
            return
        if self._room_initial_split is None and self.entry_crossed and self.mode == "SPLIT" and not self.jobs:
            results = [e for e in self.events if e.get("type") == "skill_result" and e.get("skill") == "split"
                and e.get("status") == "SUCCEEDED" and e.get("epoch") == self.epoch]
            if results and all(self._measured[a].get("active") and
                    _inside(self._room_scoring["lower"], self._measured[a]["pose"]) for a in ("A", "B")):
                self._room_initial_split = {**copy.deepcopy(results[-1]), "epoch": self.epoch,
                    "source": "actual_initial_split_result_after_measured_room_entry"}
                self._room_initial_mapping_motion = {a: {"origin_pose": list(self._measured[a]["pose"]),
                    "last_pose": list(self._measured[a]["pose"]), "travel_m": 0., "maximum_displacement_m": 0.}
                    for a in ("A", "B")}
                self._research_phase = "initial_independent_mapping"
                self._emit("initial_room_split_verified", result=copy.deepcopy(self._room_initial_split))
        split = self._room_initial_split
        if split and self.mode == "SPLIT" and self.epoch == split["epoch"]:
            for actor, motion in self._room_initial_mapping_motion.items():
                state = self._measured[actor]
                pose, previous = state["pose"], motion["last_pose"]
                if (state.get("active") and state.get("upright") and self._healthy(actor)
                        and _inside(self._room_scoring["lower"], pose)
                        and _inside(self._room_scoring["lower"], previous)):
                    motion["travel_m"] += math.dist(pose[:2], previous[:2])
                    motion["maximum_displacement_m"] = max(motion["maximum_displacement_m"],
                        math.dist(pose[:2], motion["origin_pose"][:2]))
                motion["last_pose"] = list(pose)
            metrics = self._mapping_metrics()
            if (metrics["independent_mapping_satisfied"]
                    and metrics["observed_room_area_m2"] >= self.room_mission_config.get("minimum_room_map_area_m2", 30.)):
                if self._room_initial_mapping_satisfied_at is None:
                    self._room_initial_mapping_satisfied_at = self.time
                    self._room_initial_mapping_qualification = {
                        "status": "qualified", "qualified": True, "qualified_at": self.time, "epoch": self.epoch,
                        "map_revision": self.shared_map.revision,
                        "evidence_ids": sorted(set(metrics["evidence_ids"])
                            | set(metrics["exploration_coverage"].get("evidence_ids", []))
                            | {identifier for row in metrics["independent_actors"].values()
                               for identifier in row["evidence_ids"]}),
                        "coverage_at_qualification": copy.deepcopy(metrics["exploration_coverage"]),
                        "independent_actors_at_qualification": copy.deepcopy(metrics["independent_actors"]),
                        "source": "first_actual_mapping_requirements_verified_after_initial_split",
                        "live_envelope_updates_revoke_qualification": False,
                        "scope": "coarse_initial_mapping_milestone_not_full_room_or_SLAM_certificate"}
                    metrics = self._mapping_metrics()
                    self._emit("initial_independent_mapping_verified", metrics=copy.deepcopy(metrics))
                self._research_phase = "initial_rendezvous"
        if (split and self._room_initial_mapping_satisfied_at is not None and self.mode == "COMBINED"
                and not self.jobs and self._healthy("AB")
                and _inside(self._room_scoring["lower"], self._measured["AB"]["pose"])):
            results = [e for e in self.events if e.get("type") == "skill_result" and e.get("skill") == "dock"
                and e.get("status") == "SUCCEEDED" and e.get("time", -math.inf) >= self._room_initial_mapping_satisfied_at
                and e.get("epoch") == self.epoch and self.epoch > split["epoch"]]
            if results and self._room_initial_redock_result is None:
                self._room_initial_redock_result = {**copy.deepcopy(results[-1]),
                    "pose": list(self._measured["AB"]["pose"]),
                    "source": "actual_initial_dock_after_two_independent_mapping_witnesses"}
                self._emit("initial_mapping_redock_verified", result=copy.deepcopy(self._room_initial_redock_result))

    def _valid_upper_actor(self, actor):
        state = self._measured[actor]
        return (state.get("active") and state.get("upright") and
            self._room_scoring["upper_z"]+.15 <= state.get("z", -math.inf) <= self._room_scoring["upper_z"]+.90)

    def _terminal_metrics(self, actor):
        witness = self._room_corridor_witnesses[actor]["entry"]
        state = self._measured[actor]
        inside = self._valid_upper_actor(actor) and _inside(self._room_scoring["terminal"], state["pose"], .35)
        rows = [r for r in self._room_frames.values() if witness and r["carrier"] == actor
            and r["epoch"] == self.epoch and r["time"] > witness["time"]
            and _inside(self._room_scoring["terminal"], r["pose"], .35) and r["translation_stable"]]
        evidence = {r["id"] for r in rows}
        yaws = [r["camera_yaw"] for r in rows if r["camera_yaw"] is not None]
        area = self._observed_area(self._room_scoring["terminal"], evidence)
        coverage = _angle_coverage(yaws, self.room_mission_config.get("sensor_horizontal_fov_degrees", 75.))
        stopped = state.get("speed", 1.) <= .07 and abs(state.get("yaw_rate", 1.)) <= .10
        span = max((r["time"] for r in rows), default=0)-min((r["time"] for r in rows), default=0)
        needed = self.room_mission_config
        requirements = {"new_rgbd_frames": int(needed.get("terminal_minimum_frames", 4)),
            "horizontal_view_coverage_deg": float(needed.get("terminal_minimum_view_coverage_degrees", 100.)),
            "observed_room_area_m2": float(needed.get("terminal_minimum_observed_area_m2", 4.)),
            "acquisition_span_s": float(needed.get("terminal_minimum_acquisition_span_s", 1.))}
        missing = []
        if self._require_terminal_redock:
            if actor != "AB":
                missing.append("terminal_observation_requires_redocked_AB")
            if not all(self._room_corner_passed.values()):
                missing.append("both_modules_must_traverse_corner")
            if not self._room_redock_result:
                missing.append("actual_redock_in_exit_assembly_area")
            elif self._room_redock_result.get("epoch") != self.epoch:
                missing.append("current_composition_requires_new_redock_verification")
            if not self._room_final_door_crossing:
                missing.append("combined_AB_must_cross_final_door_after_redock")
        if not witness or not inside:
            missing.append("measured_entry_into_destination_room_via_observed_corridor")
        if not stopped:
            missing.append("measured_stop")
        if len(rows) < requirements["new_rgbd_frames"]:
            missing.append("new_rgbd_frames_after_room_entry")
        if coverage < requirements["horizontal_view_coverage_deg"]:
            missing.append("additional_observed_view_direction")
        if area < requirements["observed_room_area_m2"]:
            missing.append("actual_depth_coverage_inside_room")
        if span < requirements["acquisition_span_s"]:
            missing.append("independent_acquisition_time_span")
        return {"actor": actor, "inside_destination_room_verified": bool(inside and witness),
            "measured_stopped": stopped, "new_rgbd_frames": len(rows), "acquisition_span_s": round(span, 3),
            "horizontal_view_coverage_deg": coverage, "observed_room_area_m2": area,
            "requirements": requirements, "missing": missing, "evidence_ids": [r["id"] for r in rows[-12:]],
            "scope": "task_scoped_sensor_view_sectors_not_complete_room_semantics_or_360_coverage"}

    def _room_team_contract_status(self):
        witnesses = getattr(self, "_corridor_witnesses", {})
        entered = witnesses.get("entered")
        turn = witnesses.get("turn_constrained")
        separated = witnesses.get("separated")
        split_valid = bool(entered and turn and separated and
            entered.get("time", math.inf) <= turn.get("time", -math.inf) < separated.get("time", -math.inf) and
            separated.get("result", {}).get("status") == "SUCCEEDED")
        return {"AB_corridor_entered": bool(entered), "registered_turn_constrained": bool(turn),
                "split_after_observation": split_valid, "separation": copy.deepcopy(separated) if split_valid else None}

    def _room_assembly_presence(self):
        bounds = self._room_scoring["assembly"]
        if self.mode == "COMBINED":
            return bool(self._valid_upper_actor("AB") and _inside(bounds, self._measured["AB"]["pose"], .35))
        return bool(self.mode == "SPLIT" and all(self._valid_upper_actor(actor) and
            _inside(bounds, self._measured[actor]["pose"], .35) for actor in ("A", "B")))

    def _room_task_region_membership(self, pose):
        assembly = _inside(self._room_scoring["assembly"], pose, .35)
        destination = _inside(self._room_scoring["terminal"], pose)
        return {"source": "declared_task_region", "frame": "map",
            "region_ids": (["exit_assembly"] if assembly else [])+(["destination_room"] if destination else []),
            "exit_assembly": assembly, "destination_room": destination,
            "pre_redock_assembly_candidate": assembly, "assembly_root_margin_m": .35,
            "semantics": "task_region_membership_only_not_visual_inference_or_navigation_authority"}

    def _room_declared_task_regions(self):
        return {"source": "declared_task_region", "frame": "map",
            "scope": "explicit_task_region_prior_not_observed_architecture_or_free_space",
            "regions": {
                "exit_assembly": {"bounds_xy_m": list(self._room_scoring["assembly"]), "root_margin_m": .35},
                "destination_room": {"bounds_xy_m": list(self._room_scoring["terminal"])}},
            "map_cells_created": 0, "physical_route_or_clearance_certified": False}

    def _room_tag_task_region_candidates(self, observation):
        ids = {"A": [], "B": []}
        if not self._require_terminal_redock:
            return ids
        groups = [observation.get("exploration", {}).get("candidates", {})]
        groups.extend(view.get("exploration", {}).get("candidates", {})
                      for view in observation.get("perception", {}).get("roles", {}).values())
        for index, group in enumerate(groups):
            for actor, rows in group.items():
                for row in rows:
                    xy = row.get("xy")
                    if (not isinstance(xy, (list,tuple)) or len(xy) < 2
                            or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy[:2])):
                        continue
                    membership = self._room_task_region_membership(xy)
                    row["declared_task_region_membership"] = membership
                    current = self._candidate_records.get(row.get("id"))
                    if current is not None and current.get("epoch") == self.epoch:
                        current["declared_task_region_membership"] = copy.deepcopy(membership)
                    if index == 0 and actor in ids and membership["pre_redock_assembly_candidate"]:
                        ids[actor].append(row["id"])
        return ids

    def _room_exit_clearance(self):
        """Task verification feedback, never a generated room coordinate."""
        state, peer = self._measured["A"], self._measured["B"]
        minimum = max(.8, self.parameters["minimum_separation"]+.2)
        if not self._room_corridor_witnesses["A"]["assembly_entry"] or not self._valid_upper_actor("A"):
            return {"verified": False, "minimum_exit_clearance_m": minimum, "status": "not_yet_applicable",
                    "scope": "no_private_corridor_distance_before_actual_module_assembly_entry"}
        pose, vertical = state["pose"], self._room_scoring["vertical"]
        mouth_x = min(vertical[2], max(vertical[0], pose[0]))
        distance = math.hypot(pose[0]-mouth_x, pose[1]-vertical[3])
        separation = math.dist(pose[:2], peer["pose"][:2])
        verified = bool(self._valid_upper_actor("A") and _inside(self._room_scoring["assembly"], pose, .35)
            and peer.get("active") and separation >= self.parameters["minimum_separation"]+.1 and distance >= minimum)
        return {"verified": verified, "minimum_exit_clearance_m": minimum,
                "distance_to_observed_corridor_mouth_m": distance, "partner_separation_m": separation,
                "scope": "private_task_verifier_feedback_not_a_navigation_goal"}

    def _room_team_progress(self):
        contract = self._room_team_contract_status()
        redock = self._room_redock_result
        passage = {**{k: contract[k] for k in ("AB_corridor_entered", "registered_turn_constrained", "split_after_observation")},
            "passed_actors": dict(self._room_corner_passed),
            "leader_suggestion": "A" if not self._room_corner_passed["A"] else "B" if not self._room_corner_passed["B"] else None,
            "first_actor_exit_clearance": self._room_exit_clearance(),
            "shared_follow_goal": copy.deepcopy(self._room_follow_goal_status),
            "scope": "both_actual_independent_carriers_must_traverse_after_guarded_split; no_claim_AB_all_paths_impossible"}
        reassembly = {"status": "done" if redock else "awaiting_observed_rendezvous" if all(self._room_corner_passed.values()) else "not_ready",
            "both_modules_currently_in_assembly": self._room_assembly_presence(),
            "per_actor_assembly_presence": {actor: {
                "active": bool(self._measured[actor].get("active")),
                "inside": bool(self._measured[actor].get("active") and self._valid_upper_actor(actor)
                    and _inside(self._room_scoring["assembly"], self._measured[actor]["pose"], .35)),
                "source": "declared_task_region", "region_id": "exit_assembly"} for actor in ("A","B","AB")},
            "assembly_candidate_ids": copy.deepcopy(self._room_assembly_candidate_ids),
            "required_pre_redock_task_region": "exit_assembly", "task_region_source": "declared_task_region",
            "redock_result": copy.deepcopy(redock),
            "scope": "actual_successful_dock_after_both_corner_passes_and_within_exit_assembly_area"}
        entry = self._room_corridor_witnesses["AB"]["entry"]
        missing = []
        if not all(self._room_corner_passed.values()):
            missing.append("both_modules_must_traverse_corner")
        if not redock:
            missing.append("actual_redock_in_exit_assembly_area")
        if not self._room_final_door_crossing:
            missing.append("combined_AB_must_cross_final_door_after_redock")
        if not entry:
            missing.append("combined_AB_must_enter_destination_room")
        return {"team_traversal": passage, "reassembly": reassembly,
                "final_entry": {"required_actor": "AB", "door_crossed": bool(self._room_final_door_crossing),
                    "inside_destination_room_verified": bool(entry and self.mode == "COMBINED" and self._valid_upper_actor("AB")
                        and _inside(self._room_scoring["terminal"], self._measured["AB"]["pose"], .35)),
                    "missing": missing,
                    "source": "ordered_actual_module_motion_dock_result_and_final_door_crossing_verifier"}}

    def _advance_required_team_route(self):
        """User-required team milestones; no stage transition grants motion."""
        if self._research_stage != 2 or self._research_phase == "complete":
            return
        contract = self._room_team_contract_status()
        separated = contract["separation"]
        if self._room_redock_result is not None and self._room_redock_result.get("epoch") != self.epoch:
            self._emit("terminal_reassembly_epoch_invalidated", previous_redock_epoch=self._room_redock_result.get("epoch"),
                current_epoch=self.epoch, source="actual_composition_epoch_changed_requires_new_dock_and_door_witness")
            self._room_redock_result = None
            self._room_final_door_crossing = None
            self._room_last_combined_pose = None
            self._room_corridor_witnesses["AB"]["entry"] = None
            self._research_phase = "terminal_rendezvous"
        if self.mode == "SPLIT" and contract["split_after_observation"]:
            split_epoch, split_time = separated["epoch"], separated["time"]
            horizontal = list(self._room_scoring["horizontal"])
            vertical = self._room_scoring["vertical"]
            horizontal[2] = vertical[2]  # include the measured corner's common area
            for actor in ("A", "B"):
                if not self._valid_upper_actor(actor) or self.epoch != split_epoch:
                    continue
                state = self._measured[actor]
                own = [r for r in self._room_frames.values() if r["carrier"] == actor and r["epoch"] == split_epoch
                    and split_time < r["time"] <= self.time and self.time-r["time"] <= self.shared_map.config["ttl"]]
                if not own:
                    continue
                witness = self._room_corridor_witnesses[actor]
                sample = {"time": self.time, "epoch": self.epoch, "pose": list(state["pose"]),
                    "evidence_ids": [r["id"] for r in own[-2:]], "source": "actual_independent_carrier_feedback_and_new_frames"}
                if witness["horizontal"] is None and _inside(horizontal, state["pose"]):
                    witness["horizontal"] = copy.deepcopy(sample)
                if (witness["horizontal"] and witness["vertical"] is None and witness["horizontal"]["time"] < self.time
                        and _inside(vertical, state["pose"]) and state["pose"][1] > horizontal[3]+.3):
                    witness["vertical"] = copy.deepcopy(sample)
                if (witness["vertical"] and witness["assembly_entry"] is None and witness["vertical"]["time"] < self.time
                        and _inside(self._room_scoring["assembly"], state["pose"], .35)):
                    witness["assembly_entry"] = copy.deepcopy(sample)
                    self._emit("module_entered_exit_assembly", actor=actor, task_id="terminal_room_observed", **sample)
                safe_exit = self._room_exit_clearance()["verified"] if actor == "A" else True
                if witness["assembly_entry"] and safe_exit and _inside(self._room_scoring["assembly"], state["pose"], .35):
                    if not self._room_corner_passed[actor]:
                        self._room_corner_passed[actor] = True
                        self._emit("module_corner_traversal_verified", actor=actor, task_id="terminal_room_observed",
                            **copy.deepcopy(sample), exit_clearance=self._room_exit_clearance() if actor == "A" else None)
            if self._room_corner_passed["A"] and not self._room_corner_passed["B"]:
                publish = getattr(self, "publish_vacated_observer_goal", None)
                if callable(publish):
                    self._room_follow_goal_status = publish("room_corner_A_vacated_place_for_B", source_actor="A", target_actor="B",
                        task_id="terminal_room_observed", since=split_time,
                        required_task_region_bounds=self._room_scoring["assembly"], task_region_margin_m=.35)
            if all(self._room_corner_passed.values()) and self._room_assembly_presence() and not self.jobs:
                self.remove_navigation_goal("room_corner_A_vacated_place_for_B")
                self._room_follow_goal_status = {"status": "completed", "reason": "both_modules_physically_reached_exit_assembly"}
                self._research_phase = "terminal_rendezvous"
        if (separated and self._research_phase == "terminal_rendezvous" and self.mode == "COMBINED" and self._room_assembly_presence()
                and not self.jobs and all(self._room_corner_passed.values()) and self._room_redock_result is None):
            after = max(self._room_corridor_witnesses[a]["assembly_entry"]["time"] for a in ("A", "B"))
            results = [row for row in self.events if row.get("type") == "skill_result" and row.get("skill") == "dock"
                and row.get("status") == "SUCCEEDED" and row.get("time", -math.inf) > after
                and row.get("epoch", -1) > separated["epoch"] and row.get("epoch") == self.epoch]
            if results:
                self._room_redock_result = {**copy.deepcopy(results[-1]), "pose": list(self._measured["AB"]["pose"]),
                    "source": "actual_dock_result_after_two_verified_corner_traversals", "inside_exit_assembly_verified": True}
                self._room_last_combined_pose = list(self._measured["AB"]["pose"])
                self._research_phase = "terminal_room_entry"
                self._emit("exit_assembly_redock_verified", task_id="terminal_room_observed", result=copy.deepcopy(self._room_redock_result))
        if self._research_phase == "terminal_room_entry" and self._room_redock_result and self.mode == "COMBINED" and self._valid_upper_actor("AB"):
            pose = self._measured["AB"]["pose"]
            previous = self._room_last_combined_pose
            door = self._room_scoring["final_door"]
            plane = door["plane_y"]
            if previous and previous[1] < plane <= pose[1] and pose[1] > previous[1]:
                fraction = (plane-previous[1])/(pose[1]-previous[1])
                crossing_x = previous[0]+fraction*(pose[0]-previous[0])
                opening = door["opening_x_range"]
                radius = self.shared_map.config["combined_navigation_radius"]
                if opening[0]+radius <= crossing_x <= opening[1]-radius and self._room_final_door_crossing is None:
                    self._room_final_door_crossing = {"time": self.time, "epoch": self.epoch, "pose": list(pose),
                        "redock_job_id": self._room_redock_result["job_id"],
                        "source": "actual_combined_root_trajectory_across_final_physical_door_not_a_navigation_goal"}
                    self._emit("combined_final_door_crossed", task_id="terminal_room_observed", **copy.deepcopy(self._room_final_door_crossing))
            self._room_last_combined_pose = list(pose)
            entry = self._room_corridor_witnesses["AB"]["entry"]
            if self._room_final_door_crossing and entry is None and _inside(self._room_scoring["terminal"], pose, .35):
                self._room_corridor_witnesses["AB"]["entry"] = {"time": self.time, "epoch": self.epoch, "pose": list(pose),
                    "source": "redocked_AB_actual_entry_after_final_door_crossing"}
                self._emit("destination_room_entered_measured", actor="AB", task_id="terminal_room_observed",
                    source="redocked_AB_after_both_module_traversals_and_actual_final_door_crossing")
            metric = self._terminal_metrics("AB")
            if not metric["missing"] and not self.jobs:
                metric["team_milestones"] = self._room_team_progress()
                metric["ordered_module_witnesses"] = {a: copy.deepcopy(self._room_corridor_witnesses[a]) for a in ("A", "B")}
                metric["redock_result"] = copy.deepcopy(self._room_redock_result)
                metric["final_door_crossing"] = copy.deepcopy(self._room_final_door_crossing)
                self._room_observation_result = copy.deepcopy(metric)
                self._research_complete_stage(metric)
                self._research_phase = "complete"

    def _research_advance(self):
        if not self._research_event_started:
            self._research_event_started = True
            self._emit("stage_entered", stage_id=STAGES[0][0], label=STAGES[0][1], source="user_spatial_goal_order")
        if self.mode == "SPLIT" and self._research_first_split_epoch is None:
            self._research_first_split_epoch = self.epoch
        self._advance_initial_mapping()
        if self._research_phase in ("room_mapping", "initial_independent_mapping", "initial_rendezvous"):
            metrics = self._mapping_metrics()
            if (metrics["entry_crossed"] and metrics["observed_room_area_m2"] >= self.room_mission_config.get("minimum_room_map_area_m2", 30.)
                    and metrics["actual_rgbd_frames_inside_room"] >= self.room_mission_config.get("minimum_mapping_frames", 8)
                    and (not self._require_initial_split_mapping or self._room_initial_redock_result is not None)
                    and not self.jobs):
                self._research_complete_stage(metrics)
                self._research_phase = "platform_approach"
        if self._research_phase == "platform_approach":
            results = [e for e in self.events if e.get("type") == "motion_skill_result" and e.get("status") == "SUCCEEDED"
                and e.get("segment_id") == self.research_protocol_config["terrain_fixture"]["id"]]
            for result in reversed(results):
                actor = result.get("actor")
                if actor in self._measured and self._valid_upper_actor(actor) and not self.jobs and _inside(
                        self._room_scoring["landing"], self._measured[actor]["pose"], .25):
                    self._research_stair_result = copy.deepcopy(result)
                    self._research_complete_stage({"actor": actor, "motion_skill_result": copy.deepcopy(result),
                        "evidence_ids": result.get("evidence_ids", []), "AB_exclusive_capability_claim": False,
                        "source": "matched_skill_result_and_actual_upper_landing_feedback"})
                    self._research_phase = "upper_split" if self.mode == "COMBINED" else "narrow_corner"
                    break
        if self._require_terminal_redock and self._research_stage == 2:
            self._advance_required_team_route()
            return
        if self._research_phase in ("upper_route_assessment", "upper_split", "narrow_corner"):
            for actor in ("A", "B", "AB"):
                if not self._valid_upper_actor(actor):
                    continue
                state = self._measured[actor]
                pose = state["pose"]
                witness = self._room_corridor_witnesses[actor]
                horizontal = self._room_scoring["horizontal"]
                vertical = self._room_scoring["vertical"]
                terminal = self._room_scoring["terminal"]
                # Consecutive real poses verify the intended route without
                # making the private scoring rectangles navigation targets.
                if witness["horizontal"] is None and _inside(horizontal, pose):
                    witness["horizontal"] = {"time": self.time, "epoch": self.epoch}
                if witness["horizontal"] and witness["vertical"] is None and _inside(vertical, pose) and pose[1] > horizontal[3]+.3:
                    witness["vertical"] = {"time": self.time, "epoch": self.epoch}
                if witness["vertical"] and witness["entry"] is None and _inside(terminal, pose, .35):
                    witness["entry"] = {"time": self.time, "epoch": self.epoch}
                    self._emit("destination_room_entered_measured", actor=actor, task_id="terminal_room_observed",
                        source="ordered_measured_corridor_traversal_private_goal_verifier_not_a_navigation_goal")
                # The split transition inherits only the actually traversed
                # entry leg; it does not acquire a vertical/room witness.
                if actor == "AB" and self.mode == "COMBINED" and witness["horizontal"]:
                    for module in ("A", "B"):
                        self._room_corridor_witnesses[module]["horizontal"] = copy.deepcopy(witness["horizontal"])
                metric = self._terminal_metrics(actor)
                if not metric["missing"] and not self.jobs:
                    self._room_observation_result = copy.deepcopy(metric)
                    self._research_complete_stage(metric)
                    self._research_phase = "complete"
                    break

    def update(self, states, dt):
        result = super().update(states, dt)
        self._research_advance()
        return result

    def ingest(self, frames, states=None):
        result = super().ingest(frames, states)
        measured = states or self._measured
        for frame in frames:
            evidence = self.perception.evidence.get(frame.get("id"), {})
            geometry = evidence.get("depth_geometry", {})
            if geometry.get("counts", {}).get("retained_points", 0) < 64 or not frame.get("image_path"):
                continue
            carrier = frame.get("carrier", frame.get("actor"))
            state = measured.get(carrier, {})
            if not state.get("active") or frame.get("epoch") != self.epoch:
                continue
            self._room_frames[frame["id"]] = {"id": frame["id"], "time": frame["time"],
                "carrier": carrier, "epoch": frame.get("epoch"), "pose": list(state["pose"]),
                "camera_yaw": _camera_yaw(frame), "translation_stable": state.get("speed", 1.) <= .07}
        self._research_advance()
        return result

    def _room_entry_candidates(self):
        if self._research_phase != "platform_approach" or self.jobs or self.mode != "COMBINED":
            return []
        offer = self.research_terrain_offer()
        pose = offer.get("entry_pose")
        if offer.get("enabled") or not pose:
            return []
        plan = self._observed_goal_plan("AB", {"xy": pose[:2], "yaw": pose[2],
            "kind": "observed_commissioned_skill_entry", "epoch": self.epoch})
        if plan.get("status") != "clear":
            return []
        evidence = sorted({r["evidence_id"] for xy in plan.get("path", [])
            if (r := self.shared_map.shared_grid.get(self.shared_map.cell_key(xy))) and r.get("evidence_id")})
        ident = "AB:observed_commissioned_stair_entry"
        row = {"id": ident, "actor": "AB", "xy": list(pose[:2]), "yaw": pose[2], "frontier_xy": list(pose[:2]),
            "kind": "observed_commissioned_skill_entry", "gain": 0, "score": 100., "cost": plan.get("cost", 0.),
            "epoch": self.epoch, "observed_at": self.time, "evidence_ids": evidence,
            "source": "declared_skill_entry_with_actual_observed_free_route_not_inferred_stair_geometry"}
        self._candidate_records[ident] = row
        self.graph["nodes"][ident] = {"xy": list(pose[:2]), "yaw": pose[2], "support_z": 0., "source": row["source"]}
        return [row]

    def _goal_yaw(self, candidate):
        return candidate["yaw"] if candidate.get("kind") == "observed_commissioned_skill_entry" else super()._goal_yaw(candidate)

    def observe(self):
        observation = super().observe()
        # Reuse just the publication helper, not legacy protocol progression,
        # role constraints, topology order or dual-traversal completion rules.
        entries = self._room_entry_candidates()
        if entries:
            observation["exploration"]["candidates"].setdefault("AB", [])[:0] = entries
            source = self.robots["AB"]["node"]
            for role, view in observation.get("perception", {}).get("roles", {}).items():
                if role in ("A", "B"):
                    continue
                graph = view["graph"]
                graph["nodes"][source] = copy.deepcopy(self.graph["nodes"][source])
                for row in entries:
                    graph["nodes"][row["id"]] = copy.deepcopy(self.graph["nodes"][row["id"]])
                    graph["edges"].append({"a": source, "b": row["id"], "length": row["cost"], "requires": "COMBINED",
                        "status": "observed_clear", "blocked": False, "source": row["source"], "evidence_ids": row["evidence_ids"]})
            observation["graph"] = copy.deepcopy(observation["perception"]["roles"]["coordinator"]["graph"])
        self._room_assembly_candidate_ids = self._room_tag_task_region_candidates(observation)
        active = self._research_stage_rows[min(self._research_stage, len(STAGES)-1)]
        terminal = {a: self._terminal_metrics(a) for a in ("A", "B", "AB") if self._measured[a].get("active")}
        if self._require_terminal_redock:
            terminal = ({"AB": self._terminal_metrics("AB")} if self._room_redock_result else
                {"status": "awaiting_required_team_reassembly", "required_actor": "AB"})
        public = {"kind": KIND, "phase": self._research_phase, "user_instruction": self.task_intent,
            "original_user_instruction": self.room_mission_config.get("original_user_instruction"),
            "contract_version": self.room_mission_config.get("contract_version", 1),
            "stages": copy.deepcopy(self._research_stage_rows), "active_goal": {"id": active["id"],
                "description": active["label"], "status": active["status"],
                "target_description": "高台上直角通道之后的房间" if self._research_stage >= 2 else active["label"]},
            "topology_choice": {"order_prescribed": self._require_terminal_redock, "minimum_required_module_traversals": 2 if self._require_both_corner else 1,
                "split_mapping_required": self._require_initial_split_mapping,
                "require_initial_split_mapping": self._require_initial_split_mapping,
                "initial_redock_before_stairs_required": self._require_initial_split_mapping,
                "both_robots_terminal_entry_required": self._require_terminal_redock,
                "require_both_modules_corner_traversal": self._require_both_corner,
                "require_redock_before_terminal_entry": self._require_terminal_redock,
                "terminal_required_actor": "AB" if self._require_terminal_redock else "ANY",
                "order_source": "explicit_user_team_requirement" if self._require_terminal_redock else "free_configuration_choice",
                "current_registered_stair_actors": ["AB"], "unregistered_A_B_stair_capability": "unknown"},
            "progress": {"mapping": self._mapping_metrics(), "stair_motion_succeeded": self._research_stair_result is not None,
                         "terminal_observation": terminal},
            "requirements": {"minimum_room_map_area_m2": self.room_mission_config.get("minimum_room_map_area_m2", 30.),
                "minimum_mapping_frames": self.room_mission_config.get("minimum_mapping_frames", 8),
                "require_initial_split_mapping": self._require_initial_split_mapping,
                "minimum_independent_distance_each_m": self._initial_mapping_distance if self._require_initial_split_mapping else 0.,
                "minimum_independent_sensor_frames_each": self._initial_mapping_frames if self._require_initial_split_mapping else 0,
                "initial_mapping_coverage": copy.deepcopy(self._initial_mapping_coverage),
                "initial_redock_before_stairs_required": self._require_initial_split_mapping},
            "terrain_offer": self.research_terrain_offer(),
            "scope": {"environment_map_source": "actual_onboard_returns_only", "localization": "ideal_common_pose_not_SLAM",
                "stair_fixture": "explicit_surveyed_skill_prior_not_sensor_discovery",
                "topology_order": "not_prescribed_by_user_or_stage_completion", "unknown_terrain": "disabled_without_matching_execution_contract",
                "private_goal_verifier": "scoring_only_no_hidden_room_bounds_or_paths_in_agent_input",
                "normal_AB_motion_support_shadow": {
                    "policy": "fixed_initial_registered_raster",
                    "origin": "fixed_until_measured_successful_navigation_or_composition_epoch_change",
                    "status": "grid_model_assumption_not_measured_floor_or_contact_certificate",
                    "map_cells_written": 0,
                    "occupied_conflict_and_new_unknown_not_exempt": True,
                    "split_withdrawal_uses_original_strict_shadow": True},
                "AB_superiority_proven": False, "AB_corner_impossibility_proven": False}}
        if self._require_terminal_redock:
            public["progress"].update(self._room_team_progress())
            public["scope"]["topology_order"] = "explicit_user_required_probe_split_both_traverse_redock_AB_final_entry_not_an_optimality_claim"
        if self._require_initial_split_mapping:
            public["scope"]["initial_topology_order"] = "AB_room_entry_split_independent_shared_mapping_actual_redock_before_stairs"
            if self._research_stage == 0:
                public["terrain_offer"] = {**public["terrain_offer"], "enabled": False,
                    "reason": "INITIAL_SPLIT_SHARED_MAPPING_AND_ACTUAL_REDOCK_REQUIRED_BEFORE_STAIRS"}
        if self._require_terminal_redock:
            public["scope"]["assembly_region_source"] = "declared_task_region"
            public["scope"]["assembly_region_is_visual_inference"] = False
            public["scope"]["private_goal_verifier"] = (
                "assembly_and_destination_task_regions_explicitly_declared; remaining_scoring_private; no_surveyed_paths_or_free_map")
        observation["research_protocol"] = copy.deepcopy(public)
        flexible = observation["flexible_topology"]
        flexible["research_protocol"] = copy.deepcopy(public)
        flexible["goal"] = KIND
        flexible["completion_scope"] = "ordered_spatial_goals_verified_from_motion_and_sensor_frames"
        flexible["completion_contract"] = {"kind": KIND, "entry_crossing_required": True,
            "require_independent_split_mapping": self._require_initial_split_mapping,
            "require_initial_split_mapping": self._require_initial_split_mapping,
            "initial_redock_before_stairs_required": self._require_initial_split_mapping,
            "topology_order_prescribed": self._require_terminal_redock or self._require_initial_split_mapping,
            "both_robots_terminal_entry_required": self._require_terminal_redock,
            "require_both_modules_corner_traversal": self._require_both_corner,
            "require_redock_before_terminal_entry": self._require_terminal_redock,
            "terminal_required_actor": "AB" if self._require_terminal_redock else "ANY", "whole_building_complete_claim": False,
            "stage_ids": [i for i, _ in STAGES]}
        flexible["completion_progress"] = copy.deepcopy(public["progress"])
        if self._require_terminal_redock:
            flexible["declared_task_regions"] = self._room_declared_task_regions()
        if (self._require_initial_split_mapping and self._research_stage == 0
                and self._research_phase != "initial_rendezvous"):
            dock = flexible["dock_offer"]
            dock["underlying_motion_reason"] = dock.get("reason")
            dock.update(enabled=False, request_enabled=False,
                reason="INITIAL_INDEPENDENT_MAPPING_REQUIRES_BOTH_ACTORS_MOVE_AND_ACQUIRE_NEW_RGBD_BEFORE_REDOCK",
                task_precedence_scope="explicit_user_initial_split_mapping_requirement; physical_docking_guards_unchanged")
            flexible["reconfiguration_offer"].update(enabled=False, reason=dock["reason"])
        if (self._require_terminal_redock and self._research_stage == 2
                and (not all(self._room_corner_passed.values()) or not self._room_assembly_presence())):
            dock = flexible["dock_offer"]
            dock["underlying_motion_reason"] = dock.get("reason")
            dock.update(enabled=False, request_enabled=False,
                reason="USER_CONTRACT_BOTH_MODULES_MUST_REACH_EXIT_ASSEMBLY_BEFORE_REDOCK",
                task_precedence_scope="explicit_user_requirement; physical_docking_guards_unchanged")
            flexible["reconfiguration_offer"].update(enabled=False, reason=dock["reason"])
        for role, view in observation.get("perception", {}).get("roles", {}).items():
            view["flexible_topology"] = copy.deepcopy(flexible)
            if entries and role not in ("A", "B"):
                view["exploration"]["candidates"].setdefault("AB", [])[:0] = copy.deepcopy(entries)
        return observation

    snapshot = observe

    def submit(self, command):
        if (isinstance(command, dict) and self._require_terminal_redock and self._research_stage == 2
                and self._room_redock_result is None and command.get("skill") == "navigate"
                and command.get("actor") in ("A", "B")):
            candidate = self._candidate_records.get(command.get("target"))
            # Compute from the actual stored target again: old labels/candidate
            # records cannot bypass the current task's pre-redock region rule.
            if candidate and _inside(self._room_scoring["terminal"], candidate["xy"]):
                return self._reject(command, "DECLARED_TASK_REGION_REQUIRES_REDOCK_BEFORE_DESTINATION_ROOM_ENTRY")
        if (isinstance(command, dict) and self._require_initial_split_mapping and self._research_stage == 0
                and command.get("skill") in ("dock", "plan_rendezvous", "assemble")
                and self._research_phase != "initial_rendezvous"):
            return self._reject(command, "INITIAL_INDEPENDENT_MAPPING_MUST_PRECEDE_REDOCK")
        if isinstance(command, dict) and command.get("skill") == "run_motion_skill" and self._research_stage < 1:
            return self._reject(command, "USER_ORDER_REQUIRES_ROOM_MAPPING_BEFORE_PLATFORM")
        if (isinstance(command, dict) and self._require_terminal_redock and self._research_stage == 2
                and command.get("skill") in ("dock", "plan_rendezvous", "assemble")
                and (not all(self._room_corner_passed.values()) or not self._room_assembly_presence())):
            return self._reject(command, "USER_CONTRACT_REQUIRES_BOTH_MODULES_THROUGH_CORNER_AND_IN_ASSEMBLY_BEFORE_REDOCK")
        return super().submit(command)

    def metrics(self):
        result = super().metrics()
        result["success"] = self.done
        result["research_protocol"] = {"kind": KIND, "phase": self._research_phase,
            "stages": copy.deepcopy(self._research_stage_rows), "contract_version": self.room_mission_config.get("contract_version", 1),
            "topology_order_prescribed": self._require_terminal_redock,
            "both_robots_terminal_entry_required": self._require_terminal_redock,
            "require_both_modules_corner_traversal": self._require_both_corner,
            "require_redock_before_terminal_entry": self._require_terminal_redock, "mapping": self._mapping_metrics(),
            "require_initial_split_mapping": self._require_initial_split_mapping,
            "initial_redock_before_stairs_required": self._require_initial_split_mapping,
            "terminal_observation": copy.deepcopy(self._room_observation_result),
            "AB_superiority_proven": False, "unknown_geometry_full_autonomy_claim": False}
        if self._require_terminal_redock:
            result["research_protocol"].update(self._room_team_progress())
        return result
