"""Task-facing observations built only from onboard RGB-D and published reports.

The target catalogue is a declared identity prior, never a source of indicator
state or target pose. Dense geometry stays here; agents get compact evidence.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import sys

from .perception import PerceptionSystem, measured_robot_exclusion_boxes


class TaskPerceptionSystem(PerceptionSystem):
    def __init__(self, graph, config=None, output_dir=None, capabilities=None, *, catalogue=()):
        super().__init__(graph, config, output_dir, capabilities)
        self.task_config = dict(config or {})
        self.catalogue = [{"entity_id": item["entity_id"], "marker_id": int(item["marker_id"])}
                          for item in catalogue]
        if len({item["entity_id"] for item in self.catalogue}) != len(self.catalogue):
            raise ValueError("Inspection entity IDs must be unique")
        if len({item["marker_id"] for item in self.catalogue}) != len(self.catalogue):
            raise ValueError("Inspection marker IDs must be unique")
        self.depth_enabled = bool(self.task_config.get("depth_geometry", True))
        self.surface_grids = {"A": {}, "B": {}}
        self.visual_records = []
        from .semantic_mapping import SemanticMappingMemory
        self.semantic_memory = SemanticMappingMemory(resolution=self.config["resolution"],
            freshness_s=self.config["ttl"]) if self.task_config.get("semantic_mapping", True) else None
        # Optional adapter consumes actual RGB/depth; no language-generated pose.
        self.semantic_detector = None
        self.semantic_detector_error = None
        self._analyses = {}
        # Optional local consumer interface. Dense points never enter the
        # language-model observation and reuse this acquisition's depth read.
        self.latest_geometry_points = {}
        self.pointcloud_recorder = None
        self.pointcloud_recording_error = None
        if self.output_dir and self.depth_enabled and self.task_config.get("pointcloud_recording", True):
            from .pointcloud_recording import PointCloudRecorder
            try:
                self.pointcloud_recorder = PointCloudRecorder(self.output_dir)
            except (OSError, ValueError) as exc:
                self.pointcloud_recording_error = str(exc)
                print("[pointcloud] Display recording unavailable: " + str(exc), file=sys.stderr)
        self._task_counts = {"depth_frames": 0, "depth_ground_cells": 0, "depth_obstacle_cells": 0, "depth_overhead_cells": 0,
                             "visual_frames": 0, "usable_visual_observations": 0}
        if self.output_dir:
            (self.output_dir / "task_observations.jsonl").write_text("")

    def _exclusion_boxes(self):
        boxes = []
        for actor, state in self._states.items():
            if not state.get("active", False):
                continue
            boxes.extend(measured_robot_exclusion_boxes(actor, state,
                         half_length=.58 if actor == "AB" else .35, half_width=.32))
        return boxes

    def _frame_updates(self, frame):
        updates, counts = super()._frame_updates(frame)
        analysis = self._analyses.get(frame["id"], {})
        for cell in analysis.get("cells", []):
            key = (int(cell["ix"]), int(cell["iy"]))
            self.surface_grids[frame["actor"]][key] = {
                **copy.deepcopy(cell), "time": frame["time"], "epoch": frame.get("epoch"),
                "evidence_id": frame["id"], "actor": frame["actor"], "carrier": frame.get("carrier"),
            }
            self._task_counts["depth_overhead_cells"] += bool(cell.get("overhead_count", 0))
            state = "occupied" if cell.get("obstacle_count", 0) else "free" if cell.get("ground_count", 0) else None
            if state is None:
                continue
            # A ground pixel never erases an obstacle also observed in this
            # cell in the same acquisition. No unseen ray path is freed.
            if updates.get(key, {}).get("state") == "occupied" and state == "free":
                continue
            height = cell.get("max_height_above_support", cell["max_z"] - self.config["ground_z"])
            if self.config["navigation_clearance_height_m"] is not None:
                # The raw cell still contains every retained Z sample. A low
                # obstacle's navigation height must not become its high lintel;
                # a free update must come from a separate real ground return.
                height_range = cell.get("navigation_obstacle_height_range_m" if state == "occupied" else "ground_height_range_m")
                if height_range is not None:
                    height = height_range[1]
            updates[key] = {"state": state, "time": frame["time"],
                            "height": height,
                            "evidence_id": frame["id"], "source": "onboard_depth_surface"}
            self._task_counts["depth_ground_cells" if state == "free" else "depth_obstacle_cells"] += 1
        return updates, counts

    def ingest(self, frames, states=None):
        if states is not None:
            self._states = copy.deepcopy(states)
        from .depth_geometry import analyze_depth_frame
        from .semantic_geometry import associate_visual_depth, load_recorded_depth
        from .visual_inspection import analyze_visual_frame
        self._analyses = {}
        self.latest_geometry_points = {}
        visual = []
        semantic_by_frame = {}
        for frame in frames:
            # Share this one read between dense geometry and every recognized
            # identity in the same RGB image. No target scene pose is queried.
            depth = load_recorded_depth(frame) if frame.get("depth_path") else None
            if self.depth_enabled and frame.get("depth_path"):
                analysis = analyze_depth_frame(frame, depth=depth if depth is not None else [], config={
                    "resolution": self.config["resolution"], "ground_z": self.config["ground_z"],
                    "support_surfaces": self.config["support_surfaces"],
                    "ground_tolerance": self.config["ground_tolerance"],
                    "obstacle_height": self.config["obstacle_height"],
                    "navigation_clearance_height_m": self.config["navigation_clearance_height_m"],
                    "max_depth": self.config["max_range"], "max_points": 4096,
                    "include_points": bool(self.task_config.get("retain_world_points_for_shared_memory", False)
                                           or self.pointcloud_recorder is not None),
                }, exclude_boxes=self._exclusion_boxes())
                self._analyses[frame["id"]] = analysis
                if "world_points" in analysis:
                    points = analysis.pop("world_points")
                    if self.task_config.get("retain_world_points_for_shared_memory", False):
                        self.latest_geometry_points[frame["id"]] = points
                    analysis.pop("pixel_samples", None)
                    if self.pointcloud_recorder is not None:
                        try:
                            self.pointcloud_recorder.record(frame, points, source_counts=analysis.get("counts"))
                        except (OSError, ValueError, TypeError) as exc:
                            self.pointcloud_recording_error = str(exc)
                            self.pointcloud_recorder.mark_failed(exc)
                            self.pointcloud_recorder = None
                            print("[pointcloud] Display recording stopped: " + str(exc), file=sys.stderr)
                self._task_counts["depth_frames"] += 1
            if self.catalogue and frame.get("image_path"):
                observations = analyze_visual_frame(frame, self.catalogue)
                visual.extend(associate_visual_depth(frame, observations, depth=depth))
                self._task_counts["visual_frames"] += 1
            if self.semantic_memory is not None:
                from .semantic_mapping import ground_image_detections
                detections = frame.get("semantic_detections", [])
                if self.semantic_detector is not None and frame.get("image_path"):
                    try:
                        detections = self.semantic_detector(frame, depth=depth)
                    except (OSError, ValueError, TypeError, RuntimeError) as exc:
                        self.semantic_detector_error = str(exc)
                        detections = []
                semantic_by_frame[frame["id"]] = ground_image_detections(
                    frame, detections, depth, exclude_boxes=self._exclusion_boxes())
        events = super().ingest(frames, states)
        self.visual_records.extend(visual)
        self._task_counts["usable_visual_observations"] += sum(bool(v.get("usable")) for v in visual)
        for frame in frames:
            identifier = frame["id"]
            geometry = self._analyses.get(identifier)
            observations = [value for value in visual if value.get("evidence_id") == identifier]
            evidence = self.evidence[identifier]
            if geometry:
                evidence["depth_geometry"] = {key: value for key, value in geometry.items()
                                              if key not in ("cells", "world_points", "pixel_samples")}
            semantic_observations = semantic_by_frame.get(identifier, [])
            # Existing finite-catalogue image measurements also contribute real
            # instances; no unobserved catalogue member is instantiated.
            if self.semantic_memory is not None:
                self.semantic_memory.ingest(frame, geometry=geometry,
                    detections=[*observations, *semantic_observations])
            evidence["semantic_observations"] = copy.deepcopy(semantic_observations)
            evidence["visual_observations"] = copy.deepcopy([*observations, *semantic_observations])
            evidence["interpretation"] = "observed RGB-D geometry and image detector measurements; no scene truth"
            if self.output_dir:
                with (self.output_dir / "task_observations.jsonl").open("a") as stream:
                    stream.write(json.dumps({"id": identifier, "time": frame["time"], "actor": frame["actor"],
                                             "epoch": frame.get("epoch"), "depth": geometry,
                                             "visual": observations, "semantic": semantic_observations}, ensure_ascii=False, allow_nan=False) + "\n")
        for actor, grid in self.surface_grids.items():
            self.surface_grids[actor] = {key: value for key, value in grid.items()
                                         if self.now - value["time"] <= 4 * self.config["ttl"]}
        self._analyses = {}
        return events

    def measure_region(self, region_id, role="coordinator", now=None, epoch=None):
        if region_id not in self.regions:
            return {"status": "unknown", "reason": "UNKNOWN_REGION"}
        now = self.now if now is None else now
        actors = ("A", "B") if role == "coordinator" else (role,)
        cells = [cell for actor in actors for key, cell in self.surface_grids.get(actor, {}).items()
                 if key in self._region_keys[region_id] and 0 <= now - cell["time"] <= self.config["ttl"]
                 and (epoch is None or cell.get("epoch") == epoch)]
        if not cells:
            return {"status": "unknown", "region_id": region_id, "reason": "NO_FRESH_DEPTH_SUPPORT",
                    "evidence_ids": [], "ground_support": "unknown", "step_height_m": None,
                    "width_m": None, "landing_support": "unknown"}
        keys = {(c["ix"], c["iy"]) for c in cells}
        ground = {(c["ix"], c["iy"]) for c in cells if c.get("ground_count", 0)}
        coverage = len(ground.intersection(self._sample_keys[region_id])) / max(1, len(self._sample_keys[region_id]))
        return {"status": "observed_partial", "region_id": region_id, "frame": "map",
                "observed_cells": len(keys), "observed_ground_cells": len(ground),
                "ground_sample_coverage": round(coverage, 4),
                "observed_height_range_m": [round(min(c.get("min_height_above_support", c["min_z"] - self.config["ground_z"]) for c in cells), 4),
                                             round(max(c.get("max_height_above_support", c["max_z"] - self.config["ground_z"]) for c in cells), 4)],
                "height_reference": "surveyed_support_height_at_each_measured_xy" if self.support_map.surfaces else "configured_map_z_prior_not_estimated",
                "ground_support": "partial" if ground else "unknown",
                "evidence_ids": sorted({c["evidence_id"] for c in cells}),
                "sources": sorted({c["actor"] for c in cells}),
                "updated_at": max(c["time"] for c in cells),
                "step_height_m": None, "width_m": None, "landing_support": "unknown",
                "limits": "Visible surface heights relative to declared support prior. Not fitted step height, full support, or clearance certification."}

    def visible_visual_records(self, role, now=None, epoch=None):
        now = self.now if now is None else now
        return [copy.deepcopy(value) for value in self.visual_records
                if (role == "coordinator" or value.get("actor") == role)
                and 0 <= now - value.get("time", -math.inf) <= self.config["ttl"]
                and (epoch is None or value.get("epoch") == epoch)]

    def entity_view(self, role, now=None, epoch=None):
        records = self.visible_visual_records(role, now, epoch)
        result = {}
        for target in self.catalogue:
            relevant = [v for v in records if v.get("entity_id") == target["entity_id"]]
            by_actor = {}
            for observation in relevant:
                by_actor[observation["actor"]] = observation
            latest = list(by_actor.values())
            positioned_by_actor = {}
            for observation in sorted(relevant, key=lambda item: item["time"]):
                if (observation.get("position_measurement", {}).get("status") == "measured"
                        and observation.get("observed_position_map_m") is not None):
                    positioned_by_actor[observation["actor"]] = observation
            positioned = list(positioned_by_actor.values())
            usable = [v for v in latest if v.get("usable") and v.get("indicator_state") != "unknown"]
            states = {v["indicator_state"] for v in usable}
            result[target["entity_id"]] = {
                "entity_id": target["entity_id"], "identity_basis": "declared visual marker catalogue",
                "indicator_state": next(iter(states)) if len(states) == 1 else "unknown",
                "status": "conflict" if len(states) > 1 else "observed" if states else "unknown",
                "evidence_ids": [v["evidence_id"] for v in usable],
                "sources": [v["actor"] for v in usable],
                "latest_observations": copy.deepcopy(latest),
                "position_status": "measured" if positioned else "unknown",
                "latest_position_observations": copy.deepcopy(positioned),
                "position_evidence_ids": [v["evidence_id"] for v in positioned],
                "position_meaning": "Last fresh measured marker surface per observer; not a whole-device location or navigation goal. Color and position validity are independent.",
                "meaning": "visible indicator color only; not diagnosis of device health or electrical power",
            }
        return result

    def verify_inspection(self, contract, actor, *, since, now, epoch):
        from .visual_inspection import verify_visual_inspection
        return verify_visual_inspection(self.visual_records, contract, actor=actor,
                                        epoch=epoch, since=since, now=now, ttl=self.config["ttl"])

    def decorate(self, observation):
        result = super().decorate(observation)
        now, epoch = observation["time"], observation["epoch"]
        for role, view in result["perception"]["roles"].items():
            view["entities"] = self.entity_view(role, now, epoch)
            view["measurements"] = {rid: self.measure_region(rid, role, now, epoch) for rid in self.regions}
            view["visual_records"] = self.visible_visual_records(role, now, epoch)
            view["capability_trials"] = copy.deepcopy(self.capabilities.get("trial_catalogue", {}))
            # Sharing summaries is explicit; workers do not gain raw image
            # access to a partner's evidence through an entity record.
            view["shared_entities"] = self.entity_view("coordinator", now, epoch)
            if self.semantic_memory is not None:
                # These processed records are explicitly published shared data;
                # raw partner images/depth remain in role-local evidence.
                view["semantic_memory"] = self.semantic_memory.snapshot(now=now, epoch=epoch)
        result["observation_protocol"] = "role_local_rgbd_measurements_visual_target_evidence_explicit_sharing"
        return result

    def metrics(self):
        return {**super().metrics(), **self._task_counts,
                "semantic_classifier": "finite_marker_indicator_pixels" if self.catalogue else "none",
                "depth_geometry": "calibrated_observed_surfaces" if self.depth_enabled else "disabled",
                "semantic_mapping_revision": self.semantic_memory.revision if self.semantic_memory else None,
                "semantic_detector_error": self.semantic_detector_error}

    def export(self):
        result = super().export()
        result.update(entities=self.entity_view("coordinator"), visual_records=copy.deepcopy(self.visual_records),
                      measurements={rid: self.measure_region(rid) for rid in self.regions},
                      capability_trials=copy.deepcopy(self.capabilities.get("trial_catalogue", {})))
        if self.semantic_memory is not None:
            result["semantic_memory"] = self.semantic_memory.snapshot()
        if self.output_dir:
            (self.output_dir / "perception.json").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False))
            if self.semantic_memory is not None:
                (self.output_dir / "semantic_memory.json").write_text(json.dumps(
                    result["semantic_memory"], ensure_ascii=False, allow_nan=False))
        return result
