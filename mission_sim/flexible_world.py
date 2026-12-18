"""Evidence memory for unknown-environment, reconfigurable robot missions.

The input boundary is processed onboard records, measured map-frame poses and
optional *already self/peer-filtered* map points. No scene, target catalogue,
support fixture or renderer is read. Local surface fits are visible geometry,
not terrain semantics, load-bearing support or permission to climb.
"""
from __future__ import annotations

from collections import defaultdict, deque
import copy
import math

import numpy as np

from .elevation_map import ObservedElevationMap, project_cell, project_summary


DEFAULT_CONFIG = {
    "evidence_ttl": 15., "place_spacing_m": 1., "position_consistency_m": .4,
    "association_distance_m": .35, "point_voxel_m": .06, "surface_tile_m": .4,
    "height_cluster_gap_m": .035, "min_patch_points": 6,
    "max_patch_residual_m": .015, "max_patch_slope_degrees": 10.,
    "min_height_transition_m": .10, "max_height_transition_m": 1.2,
    "surface_pair_gap_m": .18, "max_points": 24000, "history_revisions": 64,
    "max_terrain_candidates": 24,
    "summary_max_objects": 20, "summary_max_places": 16,
    "summary_max_surfaces": 12, "summary_max_terrain": 8, "summary_max_needs": 8,
    "elevation_resolution_m": .15, "elevation_max_cells": 4096,
    "elevation_max_points": 24000, "elevation_max_cell_points": 48,
}


def _finite_vector(value, length):
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) < length:
        return False
    return all(not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.number))
               and math.isfinite(float(v)) for v in value[:length])


def _public(value):
    """Only finite, JSON-shaped detector quality data crosses the boundary."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_public(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _public(item) for key, item in value.items()}
    return None


class FlexibleWorldMemory:
    """Persistent objects, visited places and partial multi-height observations.

    Accepted inputs are considered published to the shared service. Every role
    can query their summaries; raw image paths remain local to their observer.
    Roles are arbitrary IDs, so C can contribute once its adapter supplies an
    aligned map-frame pose. This service does not estimate that alignment.
    """

    def __init__(self, config=None):
        supplied = dict(config or {})
        if any(supplied.get(key) for key in ("obstacles", "support_surfaces", "inspection_targets", "scene")):
            raise ValueError("World memory cannot receive surveyed scene geometry or target answers")
        self.config = {**DEFAULT_CONFIG, **{key: value for key, value in supplied.items() if key in DEFAULT_CONFIG}}
        for key, value in self.config.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid world-memory {key}")
        for key in ("min_patch_points", "max_points", "history_revisions", "max_terrain_candidates",
                    "elevation_max_cells", "elevation_max_points", "elevation_max_cell_points"):
            if not isinstance(self.config[key], int):
                raise ValueError(f"{key} must be an integer")
        self.revision = 0
        self.now = 0.
        self.evidence = {}
        self.objects = {}
        self.places = {}
        self.place_edges = {}
        self.support_surfaces = {}
        self.terrain_candidates = {}
        self.elevation = ObservedElevationMap({
            "resolution_m": self.config["elevation_resolution_m"],
            "max_cells": self.config["elevation_max_cells"],
            "max_points": self.config["elevation_max_points"],
            "max_points_per_cell": self.config["elevation_max_cell_points"],
            "evidence_ttl": self.config["evidence_ttl"],
        })
        self._points = {}
        self._object_counter = self._place_counter = 0
        self._last_places = {}
        self._map_summary = {}
        self._history = deque(maxlen=self.config["history_revisions"])
        self._commit()

    def _commit(self):
        self._history.append({"revision": self.revision, "time": self.now,
            **{name: copy.deepcopy(getattr(self, name)) for name in
               ("evidence", "objects", "places", "place_edges", "support_surfaces", "terrain_candidates")},
            "map": copy.deepcopy(self._map_summary),
            "elevation": self.elevation.freeze()})

    def ingest(self, frames, *, perception=None, shared_map=None, points_by_evidence=None):
        """Consume one processed batch without re-reading images or depth.

        ``points_by_evidence[id]`` (or ``frame.points_map``) is finite Nx3 map
        geometry after real sensor range checks and robot-body masking. There
        is deliberately no fallback from missing points to simulator geometry.
        ``perception`` contributes only its evidence[id]/visual_records fields.
        """
        frames = list(frames)
        prepared = []
        seen = set()
        for frame in frames:
            identifier, actor = frame.get("id"), frame.get("actor")
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                raise ValueError("World records require unique evidence IDs")
            seen.add(identifier)
            if not isinstance(actor, str) or not actor or frame.get("frame") != "map" or not _finite_vector(frame.get("pose"), 3):
                raise ValueError("World records require an observer and aligned measured map pose")
            timestamp = frame.get("time")
            if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < 0:
                raise ValueError("World evidence time must be finite and nonnegative")
            epoch = frame.get("epoch", 0)
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                raise ValueError("World evidence epoch must be nonnegative")
            if not isinstance(frame.get("carrier", actor), str) or not frame.get("carrier", actor):
                raise ValueError("World evidence needs a physical carrier identity")
            record = {"id": identifier, "source_actor": actor, "actor": actor,
                      "carrier": frame.get("carrier", actor), "time": float(timestamp),
                      "epoch": epoch, "frame": "map", "pose": list(map(float, frame["pose"][:3])),
                      "pose_source": frame.get("pose_source", "declared_ideal_common_map_localization"),
                      "source": "processed_onboard_observation"}
            for key in ("sensor_id", "sensor_model", "transform_version", "image_path", "depth_path"):
                if key in frame:
                    record[key] = _public(frame[key])
            if identifier in self.evidence:
                if self.evidence[identifier] != record:
                    raise ValueError("Evidence ID collision")
                continue
            processed = getattr(perception, "evidence", {}).get(identifier, {}) if perception is not None else {}
            visual = frame.get("visual_observations", processed.get("visual_observations", []))
            if not visual and perception is not None:
                visual = [row for row in getattr(perception, "visual_records", []) if row.get("evidence_id") == identifier]
            points = (points_by_evidence or {}).get(identifier, frame.get("points_map"))
            if isinstance(points, dict):
                if points.get("frame", "map") != "map":
                    raise ValueError("Unaligned point cloud")
                points = points.get("points_map", points.get("world_points"))
            array = np.empty((0, 3)) if points is None else np.asarray(points, dtype=np.float64)
            if array.size == 0:
                array = np.empty((0, 3))
            if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
                raise ValueError("World points must be finite Nx3 measured map coordinates")
            prepared.append((record, copy.deepcopy(visual), array))
        if not prepared:
            return []
        if shared_map is not None:
            summary = shared_map.snapshot(now=max(self.now, max(record["time"] for record, _, _ in prepared)))
            self._map_summary = {key: copy.deepcopy(summary[key]) for key in
                ("revision", "resolution_m", "observed_cells", "free_cells", "occupied_cells", "source", "pose_source") if key in summary}
        new_objects = set(self.objects)
        for record, visual, points in prepared:
            self.evidence[record["id"]] = record
            self.now = max(self.now, record["time"])
            place = self._visit(record, shared_map)
            for row in visual:
                self._observe_object(row, record, place)
            for point in points:
                key = tuple(np.floor(point/self.config["point_voxel_m"]).astype(int))
                if key not in self._points or record["time"] >= self._points[key]["time"]:
                    self._points[key] = {"point": point.tolist(), "evidence_id": record["id"],
                        "source_actor": record["source_actor"], "carrier": record["carrier"],
                        "epoch": record["epoch"], "time": record["time"]}
        if len(self._points) > self.config["max_points"]:
            self._points = dict(sorted(self._points.items(), key=lambda pair: pair[1]["time"], reverse=True)[:self.config["max_points"]])
        if any(len(points) for _, _, points in prepared):
            self._derive_surfaces()
        self.elevation.ingest_batch([(record, points) for record, _, points in prepared], now=self.now)
        # Keep legacy patch hypotheses and add bounded connected stair geometry.
        # Neither representation enters the flat navigation/execution authority.
        self.terrain_candidates = dict(list({**self.elevation.candidates,
            **self.terrain_candidates}.items())[:self.config["max_terrain_candidates"]])
        self.revision += 1
        self._commit()
        return [{"type": "world_memory_updated", "revision": self.revision, "time": self.now,
                 "evidence_ids": [record["id"] for record, _, _ in prepared],
                 "new_objects": len(set(self.objects)-new_objects), "objects": len(self.objects),
                 "places": len(self.places), "visible_surface_patches": len(self.support_surfaces),
                 "observed_elevation_cells": len(self.elevation.cells),
                 "terrain_candidates": len(self.terrain_candidates)}]

    @staticmethod
    def _observed_connection(a, b, shared_map):
        if shared_map is None:
            return False
        steps = max(1, math.ceil(math.dist(a, b)/(shared_map.resolution*.4)))
        return all((row := shared_map.shared_grid.get(shared_map.cell_key(
            [a[j]+(b[j]-a[j])*i/steps for j in (0, 1)]))) is not None
            and row["state"] == "free" and not row.get("conflict") for i in range(steps+1))

    def _visit(self, record, shared_map):
        actor, xy = record["source_actor"], record["pose"][:2]
        previous = self._last_places.get(actor)
        near = sorted((math.dist(xy, place["xy"]), key) for key, place in self.places.items()
                      if math.dist(xy, place["xy"]) < self.config["place_spacing_m"])
        match = next((key for _, key in near if self._observed_connection(xy, self.places[key]["xy"], shared_map)), None)
        if match is None and previous and math.dist(xy, self.places[previous["place_id"]]["xy"]) < self.config["place_spacing_m"]:
            # Preserve one's visited anchor, but never fuse two observers' places
            # across an unknown/occupied wall merely due to Euclidean proximity.
            match = previous["place_id"]
        if match is None:
            self._place_counter += 1
            match = f"place:{self._place_counter:04d}"
            self.places[match] = {"id": match, "xy": list(xy), "semantic_label": "unknown",
                "kind": "observed_visit_anchor_not_a_room", "evidence_ids": [], "visits": [], "object_ids": []}
        place = self.places[match]
        visit = {key: copy.deepcopy(record[key]) for key in ("source_actor", "carrier", "time", "epoch", "pose")}
        visit["evidence_id"] = record["id"]
        place["visits"].append(visit)
        place["visits"].sort(key=lambda value: (value["time"], value["evidence_id"]))
        place["evidence_ids"].append(record["id"])
        if previous and previous["time"] <= record["time"] and previous["place_id"] != match and previous["carrier"] == record["carrier"] and previous["epoch"] == record["epoch"]:
            # A temporal observation gap is not proof of a traversed connection.
            if math.dist(previous["pose"][:2], xy) <= self.config["place_spacing_m"]*1.5:
                edge_id = f"{previous['place_id']}->{match}:{record['carrier']}"
                self.place_edges[edge_id] = {"a": previous["place_id"], "b": match,
                    "carrier": record["carrier"], "source": "measured_observer_motion",
                    "scope": "executed trace; not a clearance certificate for other configurations",
                    "evidence_ids": [previous["evidence_id"], record["id"]]}
        if previous is None or record["time"] >= previous["time"]:
            self._last_places[actor] = {**visit, "place_id": match}
        return match

    def _observe_object(self, row, record, place):
        if not isinstance(row, dict) or row.get("evidence_id", record["id"]) != record["id"]:
            return
        if row.get("actor", record["source_actor"]) != record["source_actor"] or row.get("time", record["time"]) != record["time"]:
            return
        if row.get("epoch", record["epoch"]) != record["epoch"] or row.get("carrier", record["carrier"]) != record["carrier"]:
            return
        category = row.get("category", row.get("class_name"))
        confirmed = bool(row.get("identity_confirmed", bool(category) and row.get("usable", True)))
        if not confirmed:
            return  # An unseen catalogue entry never becomes a discovered object.
        category = category if isinstance(category, str) and category else "marked_entity"
        entity = row.get("entity_id")
        track = row.get("track_id")
        position = row.get("observed_position_map_m")
        measured = row.get("position_measurement", {}).get("status") == "measured" and _finite_vector(position, 3)
        position = list(map(float, position[:3])) if measured else None
        key = str(entity) if isinstance(entity, str) and entity else None
        if key is None and isinstance(track, (str, int)):
            key = f"track:{record['source_actor']}:{track}"
        association = "decoded_or_adapter_tracked_identity" if key else "new_visual_instance"
        if key is None and position is not None:
            near = []
            for identifier, obj in self.objects.items():
                latest = obj["observations"][-1]
                if latest["category"] == category and latest.get("observed_position_map_m") is not None:
                    if math.dist(position, latest["observed_position_map_m"]) < self.config["association_distance_m"]:
                        near.append(identifier)
            if len(near) == 1:
                key, association = near[0], "spatial_category_association_hypothesis"
        if key is None:
            self._object_counter += 1
            key = f"object:{self._object_counter:04d}"
        obj = self.objects.setdefault(key, {"id": key, "observations": [], "place_ids": []})
        observation = {"evidence_id": record["id"], "source_actor": record["source_actor"],
            "carrier": record["carrier"], "epoch": record["epoch"], "time": record["time"],
            "observer_pose": copy.deepcopy(record["pose"]), "place_id": place, "category": category,
            "association": association, "identity_confirmed": True, "usable": bool(row.get("usable", True)),
            "observed_position_map_m": position,
            "position_measurement": _public(row.get("position_measurement", {"status": "unknown"})),
            "position_meaning": "visible surface observation; not object center, extent or a navigation goal",
            "indicator_state": row.get("indicator_state", "unknown") if isinstance(row.get("indicator_state", "unknown"), str) else "unknown",
            "indicator_applicable": "indicator_state" in row,
            "quality": _public(row.get("quality", {})),
            "classification_score": _public(row.get("classification_score", row.get("confidence"))),
            "bbox_px": _public(row.get("bbox_px", row.get("bbox"))),
            "required_fields": _public(row.get("required_fields", []))}
        obj["observations"].append(observation)
        obj["observations"].sort(key=lambda value: (value["time"], value["evidence_id"]))
        if place not in obj["place_ids"]:
            obj["place_ids"].append(place)
        if key not in self.places[place]["object_ids"]:
            self.places[place]["object_ids"].append(key)

    def _derive_surfaces(self):
        groups = defaultdict(list)
        tile = self.config["surface_tile_m"]
        for row in self._points.values():
            point = row["point"]
            groups[math.floor(point[0]/tile), math.floor(point[1]/tile)].append(row)
        surfaces = {}
        verticals = []
        for (ix, iy), rows in sorted(groups.items()):
            # A continuous vertical riser must not join the lower and upper
            # horizontal samples into one height cluster.
            layers = defaultdict(list)
            for row in rows:
                layers[round(row["point"][2]/self.config["height_cluster_gap_m"])].append(row)
            for cluster in layers.values():
                if len(cluster) < self.config["min_patch_points"]:
                    continue
                points = np.array([row["point"] for row in cluster])
                center = points.mean(axis=0)
                xy = points[:, :2]-center[:2]
                if np.linalg.matrix_rank(xy, tol=1e-6) < 2:
                    continue
                design = np.column_stack((xy, np.ones(len(points))))
                coefficients, _, _, _ = np.linalg.lstsq(design, points[:, 2], rcond=None)
                residual = float(np.quantile(np.abs(points[:, 2]-design@coefficients), .95))
                slope = math.degrees(math.atan(math.hypot(*coefficients[:2])))
                if residual > self.config["max_patch_residual_m"] or slope > self.config["max_patch_slope_degrees"]:
                    continue
                height = float(coefficients[2])
                identifier = f"surface:{ix}:{iy}:{round(height/.05)}"
                normal = np.array([-coefficients[0], -coefficients[1], 1.]); normal /= np.linalg.norm(normal)
                surfaces[identifier] = {"id": identifier, "tile": [ix, iy], "centroid_map_m": center.tolist(),
                    "height_at_centroid_m": height, "normal": normal.tolist(), "slope_degrees": slope,
                    "fit_residual_p95_m": residual, "sample_count": len(points),
                    "visible_bounds_xy_m": [*points[:, :2].min(axis=0).tolist(), *points[:, :2].max(axis=0).tolist()],
                    "time": max(row["time"] for row in cluster),
                    "oldest_sample_time": min(row["time"] for row in cluster),
                    "evidence_ids": sorted({row["evidence_id"] for row in cluster}),
                    "sources": sorted({row["source_actor"] for row in cluster}),
                    "source_observations": [{field: copy.deepcopy(self.evidence[eid][field])
                        for field in ("id", "source_actor", "carrier", "epoch", "time", "pose", "transform_version")
                        if field in self.evidence[eid]} for eid in sorted({row["evidence_id"] for row in cluster})],
                    "status": "observed_local_horizontal_patch", "complete_extent": "unknown",
                    "load_bearing": "unknown", "source": "fitted_measured_map_points"}
            # A nearly vertical return distribution is only a boundary hint.
            # Its z extent is never substituted for a measured step height.
            columns = defaultdict(list)
            for row in rows:
                point = row["point"]
                columns[math.floor(point[0]/.08), math.floor(point[1]/.08)].append(row)
            vertical_rows = [row for column in columns.values()
                if len({round(row["point"][2]/.04) for row in column}) >= 4 for row in column]
            if not vertical_rows:
                continue
            points = np.array([row["point"] for row in vertical_rows])
            z_levels = {round(float(point[2])/.04) for point in points}
            if len(z_levels) >= 4 and float(np.ptp(points[:, 2])) >= self.config["min_height_transition_m"]:
                xy = points[:, :2]-points[:, :2].mean(axis=0)
                covariance = xy.T@xy/max(1, len(xy))
                values, vectors = np.linalg.eigh(covariance)
                if values[0] < .0025 and values[1] > .001:
                    verticals.append({"id": f"boundary:{ix}:{iy}", "xy": points[:, :2].mean(axis=0).tolist(),
                        "points": points, "time": max(row["time"] for row in vertical_rows),
                        "evidence_ids": sorted({row["evidence_id"] for row in vertical_rows})})
        self.support_surfaces = surfaces
        candidates = {}
        values = list(surfaces.values())
        by_tile = defaultdict(list)
        for patch in values:
            by_tile[tuple(patch["tile"])].append(patch)
        for lower in values:
            ix, iy = lower["tile"]
            neighbors = [patch for dx in (-1,0,1) for dy in (-1,0,1)
                         for patch in by_tile.get((ix+dx, iy+dy), ())]
            for upper in neighbors:
                a, b = lower["visible_bounds_xy_m"], upper["visible_bounds_xy_m"]
                gaps = [max(a[i]-b[i+2], b[i]-a[i+2], 0.) for i in (0, 1)]
                if math.hypot(*gaps) > self.config["surface_pair_gap_m"]:
                    continue
                # Overlapping XY planes may be a table/ceiling, not a step.
                overlap = min(a[2], b[2])-max(a[0], b[0]), min(a[3], b[3])-max(a[1], b[1])
                if overlap[0] > .04 and overlap[1] > .04:
                    continue
                center = [(lower["centroid_map_m"][i]+upper["centroid_map_m"][i])/2 for i in (0, 1)]
                # Compare both fitted planes at the SAME boundary anchor.
                # Centroid height differences on a continuous ramp are not a step.
                def at_anchor(patch):
                    normal = patch["normal"]; centroid = patch["centroid_map_m"]
                    return patch["height_at_centroid_m"]-sum(normal[i]*(center[i]-centroid[i]) for i in (0, 1))/normal[2]
                lower_height, upper_height = at_anchor(lower), at_anchor(upper)
                rise = upper_height-lower_height
                if not self.config["min_height_transition_m"] <= rise <= self.config["max_height_transition_m"]:
                    continue
                boundaries = [v for v in verticals if math.dist(v["xy"], center) < tile
                    and float(v["points"][:, 2].min()) <= lower["height_at_centroid_m"]+.05
                    and float(v["points"][:, 2].max()) >= upper["height_at_centroid_m"]-.05]
                identifier = f"height_transition:{lower['id']}:{upper['id']}"
                ids = set(lower["evidence_ids"]+upper["evidence_ids"])
                ids.update(eid for v in boundaries for eid in v["evidence_ids"])
                candidates[identifier] = {"id": identifier, "kind": "observed_height_transition_candidate",
                    "xy": center, "lower_surface_id": lower["id"], "upper_surface_id": upper["id"],
                    "step_height_m": rise, "height_measurement": "difference_of_two_local_planes_at_common_boundary_anchor",
                    "lower_height_at_anchor_m": lower_height, "upper_height_at_anchor_m": upper_height,
                    "height_error_bound_m": None,
                    "fit_residuals_m": [lower["fit_residual_p95_m"], upper["fit_residual_p95_m"]],
                    "edge_status": "observed_vertical_connection_partial" if boundaries else "unknown",
                    "edge_width_m": None, "approach_clearance": "unknown",
                    "landing_visibility": "observed_partial", "landing_visible_bounds_xy_m": b,
                    "landing_complete_extent": "unknown", "landing_support": "unknown", "load_bearing": "unknown",
                    "traversability": "unknown", "required_configuration": "unknown",
                    "time": max(lower["time"], upper["time"]), "evidence_ids": sorted(ids),
                    "missing_fields": ["edge_width", "whole_landing_support", "approach_clearance", "conditional_skill_support"]
                        + ([] if boundaries else ["vertical_edge_connection"])}
        for boundary in verticals:
            if any(math.dist(boundary["xy"], value["xy"]) < tile for value in candidates.values()):
                continue
            nearby = [p for p in values if math.dist(p["centroid_map_m"][:2], boundary["xy"]) < tile*1.5]
            if not nearby:
                continue
            lower = min(nearby, key=lambda p: p["height_at_centroid_m"])
            identifier = f"height_transition:{boundary['id']}"
            candidates[identifier] = {"id": identifier, "kind": "vertical_boundary_candidate",
                "xy": boundary["xy"], "lower_surface_id": lower["id"], "upper_surface_id": None,
                "step_height_m": None, "height_measurement": "unknown_upper_surface_not_observed",
                "edge_status": "observed_vertical_return_distribution", "edge_width_m": None,
                "landing_visibility": "unknown", "landing_complete_extent": "unknown", "landing_support": "unknown",
                "approach_clearance": "unknown", "load_bearing": "unknown", "traversability": "unknown",
                "required_configuration": "unknown", "time": boundary["time"],
                "evidence_ids": sorted(set(boundary["evidence_ids"]+lower["evidence_ids"])),
                "missing_fields": ["upper_surface", "step_height", "edge_width", "whole_landing_support", "conditional_skill_support"]}
        self.terrain_candidates = dict(sorted(candidates.items())[:self.config["max_terrain_candidates"]])

    def _object_view(self, obj, now, compact):
        observations = obj["observations"]
        latest = {}
        for row in observations:
            latest[row["source_actor"]] = row
        recent = [row for row in latest.values() if 0 <= now-row["time"] <= self.config["evidence_ttl"]]
        category = {row["category"] for row in recent}
        positioned = [row for row in recent if row["observed_position_map_m"] is not None]
        indicators = {row["indicator_state"] for row in recent if row["usable"] and row["indicator_state"] != "unknown"}
        position_conflict = any(math.dist(a["observed_position_map_m"], b["observed_position_map_m"])
                                > self.config["position_consistency_m"] for a in positioned for b in positioned)
        conflict = len(category) > 1 or len(indicators) > 1 or position_conflict
        missing = []
        if not positioned:
            missing.append("surface_position")
        if any(row["indicator_applicable"] for row in observations) and not indicators:
            missing.append("indicator_state")
        if conflict:
            missing.append("cross_observer_consistency")
        if not recent:
            missing.append("fresh_observation")
        newest = observations[-1]
        last_positioned = next((row for row in reversed(observations) if row["observed_position_map_m"] is not None), None)
        result = {"id": obj["id"], "category": next(iter(category)) if len(category) == 1 else "unknown",
            "last_observed_category": newest["category"],
            "status": "conflict" if conflict else "stale" if not recent else "observed_partial" if missing else "observed",
            "position_status": "conflict" if position_conflict else "measured_surface" if positioned else "unknown",
            "observed_position_map_m": max(positioned, key=lambda row: row["time"])["observed_position_map_m"] if positioned and not position_conflict else None,
            "last_known_surface_position_map_m": last_positioned["observed_position_map_m"] if last_positioned else None,
            "last_position_evidence_id": last_positioned["evidence_id"] if last_positioned else None,
            "last_position_time": last_positioned["time"] if last_positioned else None,
            "position_meaning": newest["position_meaning"], "indicator_state": next(iter(indicators)) if len(indicators) == 1 else "unknown",
            "place_ids": copy.deepcopy(obj["place_ids"]), "missing_fields": missing,
            "sources": sorted({row["source_actor"] for row in observations}),
            "carriers": sorted({row["carrier"] for row in observations}),
            "evidence_ids": sorted({row["evidence_id"] for row in observations}),
            "last_seen": newest["time"], "age_seconds": max(0., now-newest["time"]),
            "last_observer_pose": copy.deepcopy(newest["observer_pose"]),
            "viewpoints": [{key: copy.deepcopy(row[key]) for key in
                ("source_actor", "carrier", "epoch", "time", "observer_pose", "evidence_id")} for row in latest.values()],
            "confidence": {"calibrated": False, "classification_score": newest["classification_score"],
                           "quality": copy.deepcopy(newest["quality"]), "missing_is_not_absent": True}}
        if not compact:
            result["observations"] = copy.deepcopy(observations)
        return result

    def _needs(self, state, objects, now):
        needs = []
        for obj in objects.values():
            if obj["missing_fields"]:
                needs.append({"id": f"need:object:{obj['id']}", "target_type": "object", "target_id": obj["id"],
                    "missing_fields": obj["missing_fields"], "reason": obj["status"], "priority": 70 if obj["status"] == "conflict" else 50,
                    "anchor_xy": obj["last_observer_pose"][:2], "evidence_ids": obj["evidence_ids"],
                    "action_hint": "revisit_known_observer_anchor_then_obtain_new_object_view"})
        for candidate in state["terrain_candidates"].values():
            fields = list(candidate["missing_fields"])
            if now-candidate.get("oldest_sample_time", candidate["time"]) > self.config["evidence_ttl"]:
                fields.append("fresh_geometry")
            partial_stairs = candidate["kind"] == "partial_stair_sequence_candidate"
            needs.append({"id": f"need:terrain:{candidate['id']}", "target_type": "terrain_candidate", "target_id": candidate["id"],
                "missing_fields": fields, "reason": "VISIBLE_REPEATED_HEIGHT_PATTERN_WITH_UNVERIFIED_TREAD_CONTINUITY" if partial_stairs
                    else "PARTIAL_SURFACES_DO_NOT_CERTIFY_TRAVERSABILITY", "priority": 45,
                "anchor_xy": candidate["xy"], "evidence_ids": candidate["evidence_ids"],
                "action_hint": "obtain_overlapping_lateral_or_higher_rgbd_view_of_tread_fragments_and_next_upper_surface_from_runtime_validated_observed_support" if partial_stairs
                    else "observe_missing_upper_surface_edge_and_landing_from_known_free_view"})
        for need in needs:
            need.update(status="open", required_freshness_s=self.config["evidence_ttl"],
                target_is="observed_region_anchor_not_a_navigation_goal", execution_authority=False,
                completion="new_sensor_evidence_resolves_missing_fields; action submission_is_not_observation")
        return sorted(needs, key=lambda row: (-row["priority"], row["id"]))

    def snapshot(self, role="coordinator", now=None, revision=None, compact=True):
        if not isinstance(role, str) or not role:
            raise ValueError("A query role is required")
        state = next((state for state in reversed(self._history) if revision is None or state["revision"] == revision), None)
        if state is None:
            raise ValueError("REVISION_NOT_RETAINED")
        now = state["time"] if now is None else float(now)
        if not math.isfinite(now) or now < state["time"]-1e-9:
            raise ValueError("Query time precedes the requested immutable snapshot")
        objects = {key: self._object_view(value, now, compact) for key, value in state["objects"].items()}
        places = copy.deepcopy(state["places"])
        if compact:
            for place in places.values():
                place["visit_count"] = len(place["visits"])
                place["sources"] = sorted({visit["source_actor"] for visit in place["visits"]})
                place["latest_viewpoint"] = place["visits"][-1]
                place.pop("visits")
        surfaces = copy.deepcopy(state["support_surfaces"])
        for patch in surfaces.values():
            patch["stale"] = now-patch["oldest_sample_time"] > self.config["evidence_ttl"]
        terrain = copy.deepcopy(state["terrain_candidates"])
        for candidate in terrain.values():
            candidate["stale"] = now-candidate.get("oldest_sample_time", candidate["time"]) > self.config["evidence_ttl"]
        needs = self._needs(state, objects, now)
        edges = copy.deepcopy(state["place_edges"])
        counts = {"objects": len(objects), "places": len(places), "support_surfaces": len(surfaces),
                  "terrain_candidates": len(terrain), "observation_needs": len(needs), "evidence": len(state["evidence"]),
                  "elevation_cells": len(state["elevation"]["cells"])}
        if compact:
            objects = dict(sorted(objects.items(), key=lambda item: (-item[1]["last_seen"], item[0]))[:int(self.config["summary_max_objects"])])
            places = dict(sorted(places.items(), key=lambda item: (-item[1]["latest_viewpoint"]["time"], item[0]))[:int(self.config["summary_max_places"])])
            surfaces = dict(sorted(surfaces.items(), key=lambda item: (-item[1]["time"], item[0]))[:int(self.config["summary_max_surfaces"])])
            for patch in surfaces.values():
                patch.pop("source_observations", None)
            terrain = dict(sorted(terrain.items(), key=lambda item: (-item[1]["time"], item[0]))[:int(self.config["summary_max_terrain"])])
            edges = {key: value for key, value in edges.items() if value["a"] in places and value["b"] in places}
            needs = needs[:int(self.config["summary_max_needs"])]
            for obj in objects.values():
                obj["evidence_count"] = len(obj["evidence_ids"])
                obj["evidence_ids"] = obj["evidence_ids"][-6:]
            for place in places.values():
                place["evidence_count"] = len(place["evidence_ids"])
                place["evidence_ids"] = place["evidence_ids"][-6:]
            for need in needs:
                need["evidence_ids"] = need["evidence_ids"][-6:]
        return {"schema_version": 1, "revision": state["revision"], "time": now, "snapshot_time": state["time"], "role": role,
            "objects": objects, "places": places, "place_edges": edges,
            "support_surfaces": surfaces, "terrain_candidates": terrain,
            "observation_needs": needs, "map": copy.deepcopy(state["map"]), "counts": counts,
            "elevation": project_summary(state["elevation"], now),
            "summary_truncated": compact and (counts["objects"] > len(objects) or counts["places"] > len(places)
                or counts["support_surfaces"] > len(surfaces) or counts["terrain_candidates"] > len(terrain) or counts["observation_needs"] > len(needs)),
            "unknowns": ["unobserved_objects_and_places", "unseen_surface_extent", "load_bearing_and_friction", "conditional_terrain_skill_support"],
            "assumptions": {"localization": "ideal_aligned_common_map_pose; not_SLAM_or_map_registration",
                "inputs": "processed_onboard_visual_evidence_and_filtered_measured_map_points",
                "sharing": "accepted_input_is_published_shared_memory; not_a_distributed_transport",
                "points_missing": "unknown; never_substitute_scene_geometry",
                "semantics": "detector_or_marker_hypotheses; no_room_labels_from_scene",
                "terrain": "local_visible_patch_fits_only; all_terrain_traversability_remains_unknown",
                "elevation": "sensor_only_partial_2.5D; multi_layer_columns_are_ambiguous; no_climb_authorization",
                "confidence": "quality_gates_and_provenance_not_calibrated_probabilities"}}

    def observation_needs(self, role="coordinator", now=None, revision=None):
        return self.snapshot(role, now, revision)["observation_needs"]

    def _query_state(self, role, now, revision):
        """Select the same immutable revision/time as a full snapshot query."""
        if not isinstance(role, str) or not role:
            raise ValueError("A query role is required")
        state = next((state for state in reversed(self._history) if revision is None or state["revision"] == revision), None)
        if state is None:
            raise ValueError("REVISION_NOT_RETAINED")
        now = state["time"] if now is None else float(now)
        if not math.isfinite(now) or now < state["time"]-1e-9:
            raise ValueError("Query time precedes the requested immutable snapshot")
        return state, now

    def query_object(self, identifier, role="coordinator", now=None, revision=None):
        state, now = self._query_state(role, now, revision)
        record = state["objects"].get(identifier)
        result = self._object_view(record, now, compact=False) if record is not None else {
            "id": identifier, "status": "unknown", "reason": "NO_PUBLISHED_OBJECT_EVIDENCE"}
        return copy.deepcopy(result)

    def query_place(self, identifier, role="coordinator", now=None, revision=None):
        state, _ = self._query_state(role, now, revision)
        return copy.deepcopy(state["places"].get(identifier, {
            "id": identifier, "status": "unknown", "reason": "NO_OBSERVED_VISIT"}))

    def query_terrain(self, identifier, role="coordinator", now=None, revision=None):
        state, now = self._query_state(role, now, revision)
        row = state["terrain_candidates"].get(identifier)
        if row is None:
            return {"id": identifier, "status": "unknown", "reason": "NO_PUBLISHED_TERRAIN_EVIDENCE",
                    "execution_authorized": False}
        result = copy.deepcopy(row)
        result["stale"] = now-row.get("oldest_sample_time", row["time"]) > self.config["evidence_ttl"]
        return result

    def query_elevation_cell(self, identifier, role="coordinator", now=None, revision=None):
        state, now = self._query_state(role, now, revision)
        return project_cell(state["elevation"], identifier, now)

    query_elevation = query_elevation_cell

    def query_elevation_region(self, bounds_xy_m, max_cells=32, role="coordinator", now=None, revision=None):
        state, now = self._query_state(role, now, revision)
        if (not _finite_vector(bounds_xy_m, 4) or bounds_xy_m[0] >= bounds_xy_m[2]
                or bounds_xy_m[1] >= bounds_xy_m[3] or isinstance(max_cells, bool)
                or not isinstance(max_cells, int) or not 1 <= max_cells <= 64):
            raise ValueError("Elevation region requires finite ordered XY bounds and 1..64 max_cells")
        identifiers = [key for key, row in state["elevation"]["cells"].items()
            if all(row["xy_bounds_m"][i] < bounds_xy_m[i+2]
                   and row["xy_bounds_m"][i+2] > bounds_xy_m[i] for i in (0, 1))]
        identifiers.sort()
        return {"frame": "map", "revision": state["revision"], "time": now,
                "bounds_xy_m": list(bounds_xy_m), "observed_cell_count": len(identifiers),
                "truncated": len(identifiers) > max_cells,
                "cells": {key: project_cell(state["elevation"], key, now) for key in identifiers[:max_cells]},
                "unlisted_or_unseen_cells": "unknown", "execution_authorized": False}

    def export(self):
        return {**self.snapshot(compact=False), "config": copy.deepcopy(self.config),
                "evidence": copy.deepcopy(self.evidence), "retained_point_voxels": len(self._points),
                "elevation_map": self.elevation.export(),
                "retained_revisions": [state["revision"] for state in self._history]}
