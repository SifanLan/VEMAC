"""Observation-only shared semantic memory inspired by RGB-D object graphs.

This lightweight front end associates measured image detections across views and
segments *observed* surface cells into conservative region hypotheses. It is not
ConceptGraphs/SAM/CLIP, SLAM, room completion, or an execution authority. No scene
layout, evaluator, target coordinates, or unseen free space is accepted here.
"""
from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np

from .depth_geometry import backproject_pixels, _exclude


def _finite(value, count=None):
    return (isinstance(value, (list, tuple)) and (count is None or len(value) == count)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value))


def _proof(frame):
    return {"evidence_ids": [frame["id"]], "sources": [frame["actor"]],
            "carriers": [frame.get("carrier", frame["actor"])], "time": float(frame["time"]),
            "epoch": frame.get("epoch", 0), "frame": "map"}


def ground_image_detections(frame, detections, depth=None, *, exclude_boxes=()):
    """Ground image-box/mask detections with that acquisition's registered depth.

    Input: ``label``/``category`` and ``bbox_xyxy_px`` (pixel xyxy), optional HxW
    ``mask``. Output geometry is sampled visible surface, not an object centre,
    whole extent, doorway opening width, or a safe goal. Source images are never
    shipped in the returned record. Invalid/missing depth keeps geometry unknown.
    """
    result = []
    try:
        array = np.asarray(depth)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        registered = frame.get("rgb_depth_registered", frame.get("sensor_model") == "ideal_physx_ranges_and_pinhole_rgbd") is True
        valid_depth = (registered and frame.get("frame", "map") == "map" and array.ndim == 2
                       and bool(array.size) and array.dtype.kind in "fiu")
    except (TypeError, ValueError):
        array, valid_depth = None, False
    for detection in detections or []:
        if not isinstance(detection, dict):
            continue
        if any(key in detection and detection[key] != expected for key, expected in (
                ("evidence_id", frame["id"]), ("actor", frame["actor"]),
                ("time", frame["time"]), ("epoch", frame.get("epoch", 0)),
                ("carrier", frame.get("carrier", frame["actor"])))):
            continue
        label = detection.get("label", detection.get("category", detection.get("class_name")))
        if not isinstance(label, str) or not label.strip():
            continue
        row = {"label": label.strip()[:100], "category": label.strip().lower()[:100], **_proof(frame),
               "actor": frame["actor"], "carrier": frame.get("carrier", frame["actor"]),
               "evidence_id": frame["id"], "source": detection.get("source", "image_detector_adapter"),
               "classification_score": detection.get("score", detection.get("confidence")),
               "identity_confirmed": False, "semantic_classification": "image_category_hypothesis",
               "usable": True, "observed_position_map_m": None,
               "position_measurement": {"status": "unknown", "reason": "REGISTERED_DEPTH_OR_VALID_BOX_REQUIRED"},
               "geometry_scope": "visible_surface_samples_not_complete_object_or_navigation_goal"}
        bbox = detection.get("bbox_xyxy_px", detection.get("bbox_px", detection.get("bbox")))
        if _finite(bbox, 4):
            row["bbox_xyxy_px"] = list(map(float, bbox))
        if valid_depth and _finite(bbox, 4):
            h, w = array.shape
            x0, y0, x1, y1 = bbox
            x0, x1 = max(0, int(math.ceil(x0))), min(w, int(math.floor(x1)))
            y0, y1 = max(0, int(math.ceil(y0))), min(h, int(math.floor(y1)))
            if x1 > x0 and y1 > y0:
                # Regularly sample the actual box; do not assume its centre has
                # object support (an opening often shows a background surface).
                stride = max(1, math.ceil(math.sqrt((x1-x0)*(y1-y0)/192)))
                yy, xx = np.mgrid[y0:y1:stride, x0:x1:stride]
                z = array[yy, xx].astype(float)
                keep = np.isfinite(z) & (z > .035) & (z <= float(frame.get("max_range", 8.)))
                mask = detection.get("mask")
                if mask is not None:
                    mask = np.asarray(mask)
                    if mask.shape != array.shape:
                        keep[:] = False
                    else:
                        keep &= mask[yy, xx].astype(bool)
                if keep.sum() >= 5:
                    try:
                        points = backproject_pixels(np.column_stack((xx[keep], yy[keep])), z[keep],
                            frame["camera_intrinsics"], frame["camera_pose"])
                        points = points[_exclude(points, list(exclude_boxes))]
                        if len(points) >= 5:
                            # Reject extreme mixed foreground/background depths
                            # for the location estimate, retain explicit limits.
                            centre = np.median(points, axis=0)
                            row["observed_position_map_m"] = centre.tolist()
                            row["visible_bounds_map_m"] = {"min": points.min(0).tolist(), "max": points.max(0).tolist()}
                            row["position_measurement"] = {"status": "measured", "reason": "SAME_FRAME_BOX_OR_MASK_DEPTH",
                                "sample_count": len(points), "source": "registered_rgbd_pixels",
                                "uncertainty": "not_calibrated; box_can_include_background",
                                "bbox_is_object_extent": False}
                    except (KeyError, ValueError, TypeError):
                        pass
        result.append(row)
    return result


def semantic_family(category):
    """Normalize detector aliases, never turn a category into an identity."""
    label = str(category).lower()
    for family, tokens in (("stairs", ("stair",)), ("doorway", ("door", "entrance", "opening")),
                           ("corridor", ("corridor", "hallway")), ("ceiling", ("ceiling",)),
                           ("floor", ("floor",)), ("wall", ("wall",)), ("platform", ("platform",))):
        if any(token in label for token in tokens):
            return family
    return label


def semantic_relevance(category):
    return {"stairs": 5, "platform": 4, "doorway": 3, "corridor": 3,
            "floor": 0, "wall": 0, "ceiling": 0}.get(semantic_family(category), 1)


class SemanticMappingMemory:
    """Persistent measured object tracks and partial region/portal hypotheses."""

    def __init__(self, *, resolution=.15, freshness_s=20., max_cells=24000, max_objects=64):
        self.resolution = float(resolution)
        self.freshness_s = float(freshness_s)
        self.max_cells, self.max_objects = int(max_cells), int(max_objects)
        self.revision, self.time = 0, 0.
        self.objects, self.regions, self.portals, self.affordances, self.relations = {}, {}, {}, {}, {}
        self.structures = {}
        self.max_structures = 32
        self.capacity = {"object_evictions": 0, "object_drops": 0, "structure_evictions": 0}
        self._cells, self._region_cells, self._seen = {}, {}, set()
        self._object_counter = self._region_counter = self._portal_counter = 0
        self._last_partition = -math.inf
        self.frontend = {"status": "geometry_and_available_image_detections", "open_vocabulary": "not_connected"}

    def ingest(self, frame, *, geometry=None, detections=()):
        if frame.get("frame", "map") != "map" or not isinstance(frame.get("id"), str):
            raise ValueError("Semantic memory requires identified aligned map observations")
        if frame["id"] in self._seen:
            return
        if not math.isfinite(float(frame.get("time", math.nan))):
            raise ValueError("Semantic observation time must be finite")
        self._seen.add(frame["id"])
        self.time = max(self.time, float(frame["time"]))
        for row in (geometry or {}).get("cells", []):
            if not isinstance(row, dict) or not all(k in row for k in ("ix", "iy", "min_z", "max_z")):
                continue
            key = int(row["ix"]), int(row["iy"])
            # A locally fitted raised horizontal patch is retained without
            # treating the configured floor prior as the only possible floor.
            horizontal = row.get("horizontal_patch")
            support = bool(row.get("ground_count")) or (horizontal is not None and
                not row.get("overhead_count") and not row.get("below_ground_count") and
                row["max_z"]-row["min_z"] < .10)
            occupied = bool(row.get("obstacle_count")) and not (horizontal and support)
            value = {"state": "occupied" if occupied else "support" if support else "unknown",
                     "height_m": float(row["min_z"]), **_proof(frame)}
            old = self._cells.get(key)
            if old is None or value["time"] >= old["time"]:
                self._cells[key] = value
        for detection in detections:
            self._observe_object(frame, detection)
        if len(self._cells) > self.max_cells:
            self._cells = dict(sorted(self._cells.items(), key=lambda p: p[1]["time"], reverse=True)[:self.max_cells])
        # Partition once per simulated second, not once per RGB pixel or role.
        if self.time-self._last_partition >= 1.:
            self._partition()
            self._last_partition = self.time
        self._derive_relations()
        self.revision += 1

    def _observe_object(self, frame, detection):
        if not isinstance(detection, dict) or not detection.get("usable", True):
            return
        # A detector cannot attach its stale result to a different acquisition.
        for key, expected in (("evidence_id", frame["id"]), ("actor", frame["actor"]),
                              ("time", frame["time"]), ("epoch", frame.get("epoch", 0)),
                              ("carrier", frame.get("carrier", frame["actor"]))):
            if key in detection and detection[key] != expected:
                return
        label = detection.get("label", detection.get("category", detection.get("entity_id")))
        if not isinstance(label, str) or not label:
            return
        category = str(detection.get("category", label)).lower()
        family = semantic_family(category)
        position = detection.get("observed_position_map_m")
        position = list(map(float, position)) if (_finite(position, 3) and
            detection.get("position_measurement", {}).get("status") == "measured") else None
        identity = detection.get("entity_id") if detection.get("identity_confirmed") else None
        if identity is None and family in ("floor", "wall", "ceiling", "corridor"):
            self._observe_structure(frame, detection, label, family, position)
            return
        match = next((k for k, v in self.objects.items() if identity and v.get("entity_id") == identity), None)
        association = "decoded_identity" if match else "new_instance"
        if match is None and position is not None:
            near = [(math.dist(position, row["observed_position_map_m"]), key) for key, row in self.objects.items()
                    if semantic_family(row["category"]) == family and row.get("observed_position_map_m") is not None]
            near = sorted((d, key) for d, key in near if d < (.95 if family == "doorway" else .65))
            if near and (len(near) == 1 or near[1][0]-near[0][0] > .2):
                match, association = near[0][1], "label_and_3d_proximity_hypothesis"
        if match is None and family == "doorway":
            # Box support can slide over an extended door/frame/background.
            # Associate overlapping nearby surface hypotheses; not instances.
            box = detection.get("visible_bounds_map_m", {})
            low, high = box.get("min"), box.get("max")
            overlapping = []
            if _finite(low, 3) and _finite(high, 3) and position:
                for key, obj in self.objects.items():
                    other = obj.get("visible_bounds_map_m", {})
                    a, b = other.get("min"), other.get("max")
                    if semantic_family(obj["category"]) != family or not (_finite(a,3) and _finite(b,3)):
                        continue
                    gap = math.sqrt(sum(max(0., a[i]-high[i], low[i]-b[i])**2 for i in range(3)))
                    distance = math.dist(position, obj["observed_position_map_m"]) if obj.get("observed_position_map_m") else math.inf
                    if gap <= .15 and distance <= 2.:
                        overlapping.append((distance, key))
            if overlapping:
                match = min(overlapping)[1]
                association = "category_and_overlapping_surface_region_hypothesis_not_identity"
        if match is None:
            if len(self.objects) >= self.max_objects and not self._make_object_room(frame, family):
                return
            self._object_counter += 1
            match = f"semantic_object:{self._object_counter:04d}"
        previous = self.objects.get(match, {})
        evidences = list(dict.fromkeys(previous.get("evidence_ids", [])+[frame["id"]]))[-16:]
        sources = sorted(set(previous.get("sources", [])+[frame["actor"]]))
        carriers = sorted(set(previous.get("carriers", [])+[frame.get("carrier", frame["actor"])]))
        row = {"id": match, "kind": "visual_category_region_hypothesis" if family == "doorway" and not identity else "visual_instance",
            "label": label, "category": category, "semantic_family": family,
            "entity_id": identity, "status": "observed_partial", "epistemic_status": "image_detection_with_optional_depth",
            "source": detection.get("source", "published_visual_measurement"), "association": association,
            "first_seen": previous.get("first_seen", frame["time"]), "last_seen": frame["time"],
            **_proof(frame), "evidence_ids": evidences, "sources": sources, "carriers": carriers,
            "observation_count": previous.get("observation_count", 0)+1,
            "observed_position_map_m": position or previous.get("observed_position_map_m"),
            "position_time": frame["time"] if position else previous.get("position_time"),
            "position_epoch": frame.get("epoch", 0) if position else previous.get("position_epoch"),
            "classification_score": detection.get("classification_score", detection.get("score")),
            "position_meaning": "visible_surface_samples_not_whole_extent_or_safe_goal",
            "unknowns": ["whole_object_extent", "category_score_not_calibrated", "current_action_clearance"]}
        if row["observed_position_map_m"] is None:
            row["unknowns"].append("map_position")
        for key in ("bbox_xyxy_px", "visible_bounds_map_m", "position_measurement", "indicator_state"):
            if key in detection:
                row[key] = copy.deepcopy(detection[key])
        self.objects[match] = row
        if family == "doorway":
            portal_id = "portal:visual:"+match.split(":")[-1]
            self.portals[portal_id] = {"id": portal_id, "kind": "visually_detected_portal_candidate",
                "label": "doorway_candidate", "object_id": match, "source": "image_detection_with_depth_surface",
                "observed_position_map_m": row["observed_position_map_m"], **_proof(frame),
                "status": "hypothesis", "connected_region_ids": [], "execution_authorized": False,
                "unknowns": ["opening_width", "opening_clearance", "regions_on_both_sides", "door_state"]}

    def _observe_structure(self, frame, detection, label, family, position):
        region = None
        if position:
            cell = math.floor(position[0]/self.resolution), math.floor(position[1]/self.resolution)
            region = next((r for r, cells in self._region_cells.items() if cell in cells), None)
        # Walls/corridors are extended observations, not physical instances.
        # Surface-height bands retain separate floors without counting each view.
        height = round(position[2]/.35) if position and family in ("floor", "ceiling") else "extended"
        identifier = f"structure:{family}:{region or 'unassigned'}:{height}"
        old = self.structures.get(identifier, {})
        row = {"id": identifier, "kind": "extended_structural_observation", "label": label,
            "category": family, "semantic_family": family, "region_id": region,
            "association": "category_observed_region_height_aggregation_not_instance_identity",
            "identity_confirmed": False, "status": "hypothesis", "source": detection.get("source", "image_category_measurement"),
            **_proof(frame), "last_seen": frame["time"], "first_seen": old.get("first_seen", frame["time"]),
            "observation_count": old.get("observation_count", 0)+1,
            "evidence_ids": list(dict.fromkeys(old.get("evidence_ids", [])+[frame["id"]]))[-16:],
            "sources": sorted(set(old.get("sources", [])+[frame["actor"]])),
            "carriers": sorted(set(old.get("carriers", [])+[frame.get("carrier", frame["actor"])])),
            "observed_position_map_m": position or old.get("observed_position_map_m"),
            "execution_authorized": False,
            "unknowns": ["complete_surface_extent", "within_bounds_can_be_unobserved", "current_motion_clearance"]}
        bounds = detection.get("visible_bounds_map_m")
        previous = old.get("visible_bounds_map_m")
        if bounds and _finite(bounds.get("min"),3) and _finite(bounds.get("max"),3):
            row["visible_bounds_map_m"] = {"min": [min(bounds["min"][i], previous["min"][i]) if previous else bounds["min"][i] for i in range(3)],
                                             "max": [max(bounds["max"][i], previous["max"][i]) if previous else bounds["max"][i] for i in range(3)]}
        elif previous:
            row["visible_bounds_map_m"] = copy.deepcopy(previous)
        self.structures[identifier] = row
        if len(self.structures) > self.max_structures:
            oldest = min(self.structures, key=lambda key: self.structures[key]["last_seen"])
            self.structures.pop(oldest)
            self.capacity["structure_evictions"] += 1

    def _make_object_room(self, frame, incoming_family):
        candidates = [(key, row) for key, row in self.objects.items() if not row.get("entity_id")]
        if not candidates:
            self.capacity["object_drops"] += 1
            return False
        key, victim = min(candidates, key=lambda item: (
            frame["time"]-item[1].get("last_seen", 0.) <= self.freshness_s,
            semantic_relevance(item[1].get("category")), item[1].get("last_seen", 0.),
            item[1].get("observation_count", 0)))
        if (frame["time"]-victim.get("last_seen", 0.) <= self.freshness_s and
                semantic_relevance(incoming_family) < semantic_relevance(victim.get("category"))):
            self.capacity["object_drops"] += 1
            return False
        self.objects.pop(key)
        removed = {key} | {pid for pid, row in self.portals.items() if row.get("object_id") == key}
        self.portals = {pid: row for pid,row in self.portals.items() if pid not in removed}
        self.relations = {rid: row for rid,row in self.relations.items()
                          if row.get("source") not in removed and row.get("target") not in removed}
        self.affordances = {aid: row for aid,row in self.affordances.items() if row.get("target_id") not in removed}
        self.capacity["object_evictions"] += 1
        return True

    @staticmethod
    def _components(keys, heights=None):
        remaining, result = set(keys), []
        while remaining:
            seed = min(remaining)
            remaining.remove(seed)
            part, queue = {seed}, deque([seed])
            while queue:
                x, y = queue.popleft()
                for key in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if key in remaining and (heights is None or abs(heights[(x,y)]-heights[key]) <= .12):
                        remaining.remove(key)
                        part.add(key)
                        queue.append(key)
            result.append(part)
        return result

    def _partition(self):
        # Static observed surfaces persist across carrier/epoch changes; their
        # existence never means an old motion permission is reusable.
        free = {key for key, row in self._cells.items() if row["state"] == "support"}
        occupied = {key for key, row in self._cells.items() if row["state"] == "occupied"}
        if len(free) < 6:
            return
        narrow = set()
        wall_proofs = {}
        limit = max(2, int(1.6/self.resolution))
        for x, y in free:
            for dx, dy in ((1, 0), (0, 1)):
                bounds = []
                for sign in (-1, 1):
                    for distance in range(1, limit+1):
                        key = x+dx*distance*sign, y+dy*distance*sign
                        if key in occupied:
                            bounds.append((distance, key))
                            break
                        if key not in free:  # Unknown is not an enclosing wall.
                            break
                if len(bounds) == 2:
                    width = (bounds[0][0]+bounds[1][0]-1)*self.resolution
                    if .55 <= width <= 1.6:
                        narrow.add((x, y))
                        wall_proofs[(x, y)] = [k for _, k in bounds]
                        break
        heights = {key: self._cells[key]["height_m"] for key in free}
        components = [c for c in self._components(free-narrow, heights) if len(c) >= 6]
        if not components:
            components = [c for c in self._components(free, heights) if len(c) >= 6]
            narrow = set()
        old_regions = self._region_cells
        regions, region_cells, claimed = {}, {}, set()
        for cells in sorted(components, key=lambda c: (-len(c), min(c)))[:24]:
            matches = sorted(((len(cells & old)/max(1, min(len(cells), len(old))), key)
                              for key, old in old_regions.items() if key not in claimed), reverse=True)
            if matches and matches[0][0] >= .2:
                identifier = matches[0][1]
            else:
                self._region_counter += 1
                identifier = f"region:{self._region_counter:04d}"
            claimed.add(identifier)
            region_cells[identifier] = cells
            xs, ys = zip(*cells)
            bounds = [min(xs)*self.resolution, min(ys)*self.resolution,
                      (max(xs)+1)*self.resolution, (max(ys)+1)*self.resolution]
            width, length = sorted((bounds[2]-bounds[0], bounds[3]-bounds[1]))
            label = "corridor_candidate" if length/max(width, self.resolution) >= 2.5 and width <= 2. else "room_region_candidate"
            rows = [self._cells[k] for k in cells]
            boundary_unknown = sum(any(neighbor not in free and neighbor not in occupied for neighbor in
                ((x-1,y),(x+1,y),(x,y-1),(x,y+1))) for x, y in cells)
            regions[identifier] = {"id": identifier, "kind": "observed_surface_region", "label": label,
                "status": "hypothesis", "epistemic_status": "geometric_region_hypothesis",
                "xy": [sum(xs)/len(xs)*self.resolution+self.resolution/2,
                       sum(ys)/len(ys)*self.resolution+self.resolution/2],
                "visible_bounds_xy_m": bounds, "observed_area_m2": round(len(cells)*self.resolution**2, 4),
                "height_at_centroid_m": float(np.median([r["height_m"] for r in rows])),
                "observed_cell_count": len(cells), "unknown_boundary_cell_count": boundary_unknown,
                "evidence_ids": list(dict.fromkeys(e for r in rows for e in r["evidence_ids"]))[-16:],
                "sources": sorted({s for r in rows for s in r["sources"]}),
                "carriers": sorted({s for r in rows for s in r["carriers"]}),
                "epochs": sorted({r["epoch"] for r in rows}), "time": max(r["time"] for r in rows), "frame": "map",
                "source": "connected_measured_support_cells_with_observed_wall_bottleneck_cuts",
                "execution_authorized": False,
                "unknowns": ["complete_room_boundary", "functional_room_name", "unseen_space", "current_motion_clearance"]}
        self.regions, self._region_cells = regions, region_cells
        # A bottleneck joins observed regions only if each side really has
        # support. Long narrow stretches are links, not asserted door leaves.
        geometrical = {}
        for neck in self._components(narrow):
            adjacent = sorted({identifier for identifier, cells in region_cells.items() if any(
                any((x+dx,y+dy) in cells for dx,dy in ((-1,0),(1,0),(0,-1),(0,1))) for x,y in neck)})
            if len(adjacent) < 2:
                continue
            nx, ny = zip(*neck)
            xy = [(sum(nx)/len(nx)+.5)*self.resolution, (sum(ny)/len(ny)+.5)*self.resolution]
            nearby = [(math.dist(xy, p["xy"]), k) for k,p in self.portals.items() if p.get("xy")]
            match = min(nearby)[1] if nearby and min(nearby)[0] < .7 else None
            if match is None:
                self._portal_counter += 1
                match = f"portal:geometry:{self._portal_counter:04d}"
            proof_keys = neck | {k for n in neck for k in wall_proofs.get(n, [])}
            rows = [self._cells[k] for k in proof_keys]
            extent = max(max(nx)-min(nx)+1, max(ny)-min(ny)+1)*self.resolution
            geometrical[match] = {"id": match, "kind": "observed_bottleneck_connection_candidate",
                "label": "narrow_passage_candidate" if extent > 1.8 else "portal_candidate",
                "xy": xy, "connected_region_ids": adjacent[:4], "status": "hypothesis",
                "source": "measured_support_and_both_observed_wall_sides", "time": max(r["time"] for r in rows),
                "frame": "map", "evidence_ids": list(dict.fromkeys(e for r in rows for e in r["evidence_ids"]))[-16:],
                "sources": sorted({s for r in rows for s in r["sources"]}),
                "execution_authorized": False, "unknowns": ["vertical_clearance", "configuration_swept_volume", "door_leaf_state"]}
        self.portals = {**{k: v for k, v in self.portals.items() if k.startswith("portal:visual:")}, **geometrical}

    def _derive_relations(self):
        relations, affordances = {}, {}
        for key, obj in self.objects.items():
            position = obj.get("observed_position_map_m")
            region = None
            if position:
                cell = math.floor(position[0]/self.resolution), math.floor(position[1]/self.resolution)
                region = next((r for r, cells in self._region_cells.items() if cell in cells), None)
            if region:
                rid = key+"|observed_surface_within|"+region
                relations[rid] = {"id": rid, "source": key, "target": region,
                    "predicate": "observed_surface_within_region", "status": "hypothesis",
                    "evidence_ids": obj["evidence_ids"], "time": obj["time"], "execution_authorized": False}
                obj["region_id"] = region
            aid = "affordance:observe:"+key
            affordances[aid] = {"id": aid, "target_id": key, "kind": "observe", "status": "semantic_candidate",
                "reason": "published_image_detection", "evidence_ids": obj["evidence_ids"],
                "time": obj["time"], "action_admissibility": "requires_runtime_observed_observer_pose",
                "execution_authorized": False}
        for key, region in self.regions.items():
            aid = "affordance:map:"+key
            affordances[aid] = {"id": aid, "target_id": key, "kind": "explore_region",
                "status": "semantic_candidate", "reason": "partial_observed_region_with_unknown_boundaries",
                "evidence_ids": region["evidence_ids"], "time": region["time"],
                "action_admissibility": "requires_runtime_observed_frontier_or_scan_offer", "execution_authorized": False}
        for key, portal in self.portals.items():
            for region in portal.get("connected_region_ids", []):
                rid = key+"|connects_candidate|"+region
                relations[rid] = {"id": rid, "source": key, "target": region, "predicate": "connects_candidate",
                    "status": "hypothesis", "evidence_ids": portal["evidence_ids"], "time": portal["time"],
                    "execution_authorized": False}
        self.relations, self.affordances = relations, affordances

    def snapshot(self, *, now=None, epoch=None):
        now = self.time if now is None else float(now)
        collections = {name: copy.deepcopy(getattr(self, name)) for name in
                       ("regions", "portals", "objects", "structures", "relations", "affordances")}
        for name, rows in collections.items():
            # Publication order is useful before graph/task-specific ranking.
            collections[name] = rows = dict(sorted(rows.items(), key=lambda pair: (
                now-pair[1].get("last_seen", pair[1].get("time", now)) <= self.freshness_s,
                semantic_relevance(pair[1].get("category", pair[1].get("label", ""))),
                pair[1].get("last_seen", pair[1].get("time", 0.)),
                pair[1].get("observation_count", len(pair[1].get("evidence_ids", [])))), reverse=True))
            for row in rows.values():
                row["age_seconds"] = max(0., now-row.get("last_seen", row.get("time", now)))
                row["stale"] = row["age_seconds"] > self.freshness_s
                row["current_action_qualification"] = "not_evaluated_use_runtime_skill_contract"
                if epoch is not None:
                    row["current_epoch"] = epoch
        return {"schema_version": 1, "revision": self.revision, "time": now, "frame": "map",
            **collections, "counts": {name: len(rows) for name, rows in collections.items()},
            "frontend": copy.deepcopy(self.frontend), "static_memory_survives_reconfiguration": True,
            "capacity": {**self.capacity, "max_objects": self.max_objects, "max_structures": self.max_structures},
            "truncated": any(self.capacity.values()),
            "selection_policy": "freshness_task_category_time_evidence; confirmed_named_identity_not_evicted",
            "execution_authorized": False, "dense_sensor_payloads_included": False,
            "unknowns": ["unseen_room_boundaries", "functional_room_names", "full_building_completeness", "current_configuration_traversability"],
            "scope": "persistent_image_instances_and_observed_geometric_region_portal_hypotheses; not_completed_scene_truth",
            "geometry_limits": "single_observed_support_layer_per_xy_cell; height_discontinuous_components_separated; rooms_not_functionally_named"}
