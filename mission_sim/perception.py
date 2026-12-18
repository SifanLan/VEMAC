"""Evidence-grounded local maps and explicitly published team beliefs.

Input is a coarse floorplan and timestamped sensor rays. This module cannot
access scene objects, task truth labels, or future events. Localization is ideal
broadcast body telemetry. Flat-ground projection is an explicit experiment prior,
not a general three-dimensional traversability or terrain classifier.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from .support_surfaces import SupportSurfaceMap


DEFAULT_CONFIG = {
    "resolution": 0.15,
    "ttl": 15.0,
    "ground_z": 0.0,
    "support_surfaces": [],
    "ground_tolerance": 0.08,
    "obstacle_height": 0.12,
    # Explicit opt-in vertical body envelope above the local support surface.
    # None preserves legacy all-height occupancy. Overhead hits remain unknown.
    "navigation_clearance_height_m": None,
    "flat_ground_prior": True,
    "node_radius": 0.35,
    "corridor_half_width": 0.35,
    "clear_coverage": 0.8,
    "peer_half_length": 0.34,
    # D1h URDF nominal collision half-width is 0.24035 m. The flat-policy
    # recording reaches 0.28254 m in the yaw-projected body frame; 0.30 m
    # includes posture/tilt padding. This is a bounded observation mask for
    # the current flat demo, not a validated envelope for every motion policy.
    "peer_half_width": 0.30,
    "split_navigation_radius": 0.30,
    "combined_navigation_radius": 0.45,
    "max_evidence_records": 96,
    "max_range": 5.0,
}

NAVIGATION_CLEARANCE_SCOPE = (
    "Explicit conservative height above local support for the current unloaded D1h/D1 and existing sensor mounts; "
    "no added payload or manipulator, no automatic posture envelope certification. None keeps legacy all-height occupancy.")


def edge_region(a: str, b: str) -> str:
    return "edge:" + ":".join(sorted((a, b)))


def node_region(node: str) -> str:
    return "node:" + node


def _distance_to_segment(point: tuple | list, a: tuple | list, b: tuple | list) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    denominator = dx * dx + dy * dy
    if denominator <= 1e-12:
        return math.hypot(point[0] - a[0], point[1] - a[1])
    fraction = min(1.0, max(0.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / denominator))
    return math.hypot(point[0] - a[0] - fraction * dx, point[1] - a[1] - fraction * dy)


def _finite_vector(value: Any, length: int) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) >= length
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in value[:length]))


def measured_robot_exclusion_boxes(actor, state, *, half_length, half_width):
    """Bounded occlusion masks from broadcast robot telemetry, never scene truth.

    The root box retains the calibrated flat-body mask. Support bodies use
    measured centers and a 0.12 m half extent: the D1 wheel visual mesh fits
    in a 0.094 m sphere, with 0.026 m for support-link/measurement padding.
    These boxes discard ambiguous returns; they never certify free space.
    Invalid or implausibly distant support telemetry cannot enlarge the mask.
    """
    pose = state.get("pose")
    if not _finite_vector(pose, 3):
        return []
    z = state.get("z", .48)
    if not isinstance(z, (int, float)) or not math.isfinite(z):
        return []
    boxes = [{"center": [pose[0], pose[1], z],
              "half_extents": [half_length, half_width, .48], "yaw": pose[2]}]
    for body in state.get("support_body_centers", []):
        center = [body.get(axis) for axis in ("x", "y", "z")]
        if (not _finite_vector(center, 3)
                or math.dist(center, [pose[0], pose[1], z]) > (1.0 if actor == "AB" else .75)):
            continue
        boxes.append({"center": center, "half_extents": [.12, .12, .12], "yaw": 0.})
    return boxes


class PerceptionSystem:
    """A/B own grids, publication records, and a fused coordinator view."""

    def __init__(self, graph: dict, config: dict | None = None, output_dir: str | Path | None = None,
                 capabilities: dict | None = None) -> None:
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        supplied = dict(config or {})
        for alias, canonical in {"grid_resolution": "resolution", "evidence_ttl": "ttl",
                                 "obstacle_min_height": "obstacle_height", "region_radius": "node_radius"}.items():
            if alias in supplied and canonical not in supplied:
                supplied[canonical] = supplied[alias]
        self.config.update({key: value for key, value in supplied.items() if key in DEFAULT_CONFIG})
        for key in ("resolution", "ttl", "ground_tolerance", "obstacle_height", "node_radius",
                    "corridor_half_width", "peer_half_length", "peer_half_width",
                    "split_navigation_radius", "combined_navigation_radius", "max_range"):
            value = self.config[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Perception {key} must be finite and positive")
        if not isinstance(self.config["flat_ground_prior"], bool):
            raise ValueError("flat_ground_prior must be a boolean")
        clearance = self.config["navigation_clearance_height_m"]
        if clearance is not None and (isinstance(clearance, bool) or not isinstance(clearance, (int, float))
                or not math.isfinite(clearance) or clearance <= max(self.config["obstacle_height"], self.config["ground_tolerance"])):
            raise ValueError("navigation_clearance_height_m must be finite and exceed the ground and obstacle thresholds")
        if not math.isfinite(float(self.config["ground_z"])) or not 0 < self.config["clear_coverage"] <= 1:
            raise ValueError("Invalid perception ground plane or coverage threshold")
        if not isinstance(self.config["max_evidence_records"], int) or self.config["max_evidence_records"] < 1:
            raise ValueError("max_evidence_records must be a positive integer")
        self.graph = copy.deepcopy(graph)
        self.support_map = SupportSurfaceMap(self.config["support_surfaces"], self.config["ground_z"])
        self.config["support_surfaces"] = copy.deepcopy(self.support_map.surfaces)
        self.support_map.validate_nodes(self.graph.get("nodes", {}))
        self.capabilities = copy.deepcopy(capabilities or {})
        self.output_dir = Path(output_dir).resolve() if output_dir is not None else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "reports.jsonl").write_text("", encoding="utf-8")
        self.regions: dict[str, dict] = {}
        for name, meta in self.graph.get("nodes", {}).items():
            if not _finite_vector(meta.get("xy"), 2):
                raise ValueError("Perception nodes require finite xy coordinates")
            self.regions[node_region(name)] = {"kind": "node", "node": name, "center": list(meta["xy"]),
                                               "radius": self.config["node_radius"], "viewpoints": [name]}
        for edge in self.graph.get("edges", []):
            a, b = edge["a"], edge["b"]
            edge.setdefault("length", math.dist(self.graph["nodes"][a]["xy"], self.graph["nodes"][b]["xy"]))
            edge.setdefault("requires", "ANY")
            self.regions[edge_region(a, b)] = {
                "kind": "corridor", "a": a, "b": b,
                "start": list(self.graph["nodes"][a]["xy"]), "end": list(self.graph["nodes"][b]["xy"]),
                "half_width": self.config["corridor_half_width"], "viewpoints": [a, b],
            }
        self._region_keys = {}
        self._sample_keys = {}
        resolution = self.config["resolution"]
        for identifier, definition in self.regions.items():
            points = [definition["center"]] if definition["kind"] == "node" else [definition["start"], definition["end"]]
            padding = definition.get("radius", definition.get("half_width"))
            xmin = math.floor((min(point[0] for point in points) - padding) / resolution)
            xmax = math.floor((max(point[0] for point in points) + padding) / resolution)
            ymin = math.floor((min(point[1] for point in points) - padding) / resolution)
            ymax = math.floor((max(point[1] for point in points) + padding) / resolution)
            self._region_keys[identifier] = {(ix, iy) for ix in range(xmin, xmax + 1) for iy in range(ymin, ymax + 1)
                                             if self._contains(definition, self._center((ix, iy)))}
            self._sample_keys[identifier] = {self._cell(point) for point in self._samples(definition)}
            self._region_keys[identifier].update(self._sample_keys[identifier])
        self.grids: dict[str, dict[tuple[int, int], dict]] = {"A": {}, "B": {}}
        # Navigation reads only these explicitly published copies, not an
        # unshared worker grid or scene collision geometry.
        self._published_grids: dict[str, dict[tuple[int, int], dict]] = {"A": {}, "B": {}}
        self.evidence: dict[str, dict] = {}
        self.reports: list[dict] = []
        self.revision = 0
        self.now = 0.0
        self._states: dict = {}
        self._last_status = {region_id: "unknown" for region_id in self.regions}
        self._counts = {"frames": 0, "rays": 0, "valid_ground_returns": 0,
                        "obstacle_returns": 0, "unknown_returns": 0, "peer_returns_filtered": 0,
                        "surveyed_riser_returns": 0,
                        "overhead_returns": 0,
                        "published_reports": 0, "region_status_changes": 0,
                        "unknown_to_observed": 0, "clear_to_blocked": 0, "conflicts": 0}

    def _cell(self, point: tuple | list) -> tuple[int, int]:
        resolution = self.config["resolution"]
        return math.floor(point[0] / resolution), math.floor(point[1] / resolution)

    def _center(self, key: tuple[int, int]) -> tuple[float, float]:
        resolution = self.config["resolution"]
        return (key[0] + 0.5) * resolution, (key[1] + 0.5) * resolution

    def _contains(self, region: dict, point: tuple | list) -> bool:
        if region["kind"] == "node":
            return math.dist(point[:2], region["center"][:2]) <= region["radius"]
        return _distance_to_segment(point, region["start"], region["end"]) <= region["half_width"]

    def _samples(self, region: dict) -> list[tuple[float, float]]:
        resolution = self.config["resolution"]
        if region["kind"] == "node":
            center, radius = region["center"], region["radius"]
            # A small circular region, sampled across its interior rather than
            # certifying the whole node from a single central return.
            extent = math.ceil(radius / resolution)
            return [(center[0] + ix * resolution, center[1] + iy * resolution)
                    for ix in range(-extent, extent + 1) for iy in range(-extent, extent + 1)
                    if math.hypot(ix * resolution, iy * resolution) <= radius]
        start, end = region["start"], region["end"]
        count = max(1, math.ceil(math.dist(start, end) / (resolution * 0.75)))
        return [(start[0] + (end[0] - start[0]) * index / count,
                 start[1] + (end[1] - start[1]) * index / count) for index in range(count + 1)]

    def _fresh(self, cell: dict, now: float) -> bool:
        return 0 <= now - cell["time"] <= self.config["ttl"] + 1e-9

    def _local_region(self, region_id: str, actor: str, now: float, *, published: bool = False) -> dict:
        definition = self.regions[region_id]
        grid = (self._published_grids if published else self.grids)[actor]
        relevant = {key: grid[key] for key in self._region_keys[region_id] if key in grid}
        fresh = {key: cell for key, cell in relevant.items() if self._fresh(cell, now)}
        occupied = [cell for cell in fresh.values() if cell["state"] == "occupied"]
        sample_keys = self._sample_keys[region_id]
        observed = sum(key in fresh and fresh[key]["state"] == "free" for key in sample_keys)
        coverage = observed / max(1, len(sample_keys))
        if occupied:
            status = "blocked"
        elif coverage >= self.config["clear_coverage"]:
            status = "clear"
        elif fresh:
            status = "partial"
        else:
            status = "unknown"
        timestamps = [cell["time"] for cell in fresh.values()]
        old_timestamps = [cell["time"] for cell in relevant.values()]
        ids = sorted({cell["evidence_id"] for cell in fresh.values()})
        return {"region_id": region_id, "status": status, "coverage": round(coverage, 4),
                "observed_cells": len(fresh), "occupied_cells": len(occupied),
                "evidence_ids": ids, "sources": [actor] if ids else [],
                "updated_at": max(timestamps) if timestamps else None,
                "last_observed_at": max(old_timestamps) if old_timestamps else None,
                "age_seconds": round(now - max(timestamps), 4) if timestamps else None,
                "stale": bool(relevant and not fresh),
                "max_observed_height": round(max((cell.get("height", 0.0) for cell in occupied), default=0.0), 4) if fresh else None,
                "viewpoints": copy.deepcopy(definition["viewpoints"]), "frame": "map",
                "meaning": "flat-ground occupancy evidence; no semantic object or climbing certification"}

    def region(self, region_id: str, role: str = "coordinator", now: float | None = None) -> dict:
        if region_id not in self.regions:
            raise KeyError(region_id)
        now = self.now if now is None else float(now)
        if role in ("A", "B"):
            return self._local_region(region_id, role, now)
        if role != "coordinator":
            raise ValueError("Perception role must be A, B or coordinator")
        reports = {actor: self._local_region(region_id, actor, now, published=True) for actor in ("A", "B")}
        states = {report["status"] for report in reports.values()}
        sample_keys = self._sample_keys[region_id]
        observed = sum(any(key in grid and self._fresh(grid[key], now) and grid[key]["state"] == "free"
                           for grid in self._published_grids.values()) for key in sample_keys)
        coverage = observed / max(1, len(sample_keys))
        if "blocked" in states and "clear" in states:
            status = "conflict"
        elif "blocked" in states:
            status = "blocked"
        elif coverage >= self.config["clear_coverage"]:
            status = "clear"
        elif "partial" in states:
            status = "partial"
        else:
            status = "unknown"
        ids = sorted({identifier for report in reports.values() for identifier in report["evidence_ids"]})
        updates = [report["updated_at"] for report in reports.values() if report["updated_at"] is not None]
        observed = [report["last_observed_at"] for report in reports.values() if report["last_observed_at"] is not None]
        return {"region_id": region_id, "status": status,
                "coverage": round(coverage, 4),
                "evidence_ids": ids, "sources": [actor for actor, report in reports.items() if report["evidence_ids"]],
                "updated_at": max(updates) if updates else None,
                "last_observed_at": max(observed) if observed else None,
                "age_seconds": round(now - max(updates), 4) if updates else None,
                "stale": bool(observed and not updates),
                "conflict": status == "conflict",
                "source_status": {actor: report["status"] for actor, report in reports.items()},
                "max_observed_height": max((report["max_observed_height"] for report in reports.values()
                                             if report["max_observed_height"] is not None), default=None),
                "viewpoints": copy.deepcopy(self.regions[region_id]["viewpoints"]), "frame": "map",
                "source": "explicitly_published_robot_evidence",
                "meaning": "flat-ground occupancy evidence; no semantic object or climbing certification"}

    def _peer_hit(self, endpoint: list, actor: str, carrier: str) -> bool:
        for other, state in self._states.items():
            if other == actor or other == carrier or not state.get("active", False):
                continue
            half_length = 0.6 if other == "AB" else self.config["peer_half_length"]
            for box in measured_robot_exclusion_boxes(other, state, half_length=half_length,
                                                       half_width=self.config["peer_half_width"]):
                dx, dy, dz = [endpoint[i] - box["center"][i] for i in range(3)]
                c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
                local = [c * dx + s * dy, -s * dx + c * dy, dz]
                if all(abs(local[i]) <= box["half_extents"][i] for i in range(3)):
                    # Unknown/occluded: never trace free space through a peer.
                    return True
        return False

    def _frame_updates(self, frame: dict) -> tuple[dict, dict]:
        updates: dict[tuple[int, int], dict] = {}
        counts = {"ray_count": len(frame.get("rays", [])), "ground_returns": 0,
                  "obstacle_returns": 0, "unknown_returns": 0, "peer_returns_filtered": 0,
                  "surveyed_riser_returns": 0}
        counts["overhead_returns"] = 0
        heights = []
        actor, identifier, timestamp = frame["actor"], frame["id"], float(frame["time"])

        def add(point, state, height):
            key = self._cell(point)
            if key in updates and updates[key]["state"] == "occupied":
                return
            updates[key] = {"state": state, "time": timestamp, "evidence_id": identifier,
                            "height": float(height)}

        for ray in frame.get("rays", []):
            endpoint, origin = ray.get("endpoint"), ray.get("origin", frame.get("origin"))
            if not ray.get("hit") or not _finite_vector(endpoint, 3) or not _finite_vector(origin, 3):
                counts["unknown_returns"] += 1
                continue
            if self._peer_hit(endpoint, actor, frame.get("carrier", actor)):
                counts["peer_returns_filtered"] += 1
                continue
            if self.support_map.matching_stair_riser(endpoint) is not None:
                # A known vertical face is neither new obstruction evidence
                # nor flat free space. Do not clear any existing occupied cell
                # or the occluded ray beyond it. Ordinary navigation still
                # requires measured free space; stair skills require evidence.
                counts["surveyed_riser_returns"] += 1
                counts["unknown_returns"] += 1
                continue
            support = self.support_map.sample(endpoint)
            height = endpoint[2] - support["support_z"]
            clearance = self.config["navigation_clearance_height_m"]
            if clearance is not None and height > clearance:
                # Seeing a high surface says nothing about clearance below it.
                # Do not write free, refresh, or erase a previous occupied cell.
                counts["overhead_returns"] += 1
                counts["unknown_returns"] += 1
                continue
            if height > self.config["obstacle_height"]:
                counts["obstacle_returns"] += 1
                heights.append(height)
                add(endpoint, "occupied", height)
            elif abs(height) <= self.config["ground_tolerance"]:
                counts["ground_returns"] += 1
                if self.config["flat_ground_prior"] and self.support_map.constant_height_segment(origin, endpoint):
                    count = max(1, math.ceil(math.dist(origin[:2], endpoint[:2]) / (self.config["resolution"] * 0.45)))
                    for index in range(count + 1):
                        point = [origin[axis] + (endpoint[axis] - origin[axis]) * index / count for axis in (0, 1)]
                        add(point, "free", height)
                else:
                    # With support fixtures, a line in XY can cross risers,
                    # upper decks or occluded lower ground. A measured endpoint
                    # does not clear that line merely because a prior exists.
                    add(endpoint, "free", height)
            else:
                # Low or missing returns are not enough to label a gap.
                counts["unknown_returns"] += 1
        counts["max_observed_height"] = max(heights) if heights else None
        return updates, counts

    def ingest(self, frames: list[dict], states: dict | None = None) -> list[dict]:
        if states is not None:
            self._states = copy.deepcopy(states)
        for frame in frames:
            actor, identifier, timestamp = frame.get("actor"), frame.get("id"), frame.get("time")
            if actor not in ("A", "B") or not isinstance(identifier, str) or not identifier:
                raise ValueError("Sensor frame requires logical actor A/B and an evidence id")
            if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < self.now - 1e-9:
                raise ValueError("Sensor evidence timestamps must be finite and not move backwards")
            if identifier in self.evidence:
                raise ValueError("Duplicate sensor evidence id")
            if not _finite_vector(frame.get("origin"), 3) or not _finite_vector(frame.get("pose"), 3):
                raise ValueError("Sensor evidence requires finite origin and body pose")
            self.now = float(timestamp)
            updates, counts = self._frame_updates(frame)
            self.grids[actor].update(updates)
            support = {region_id: len(self._region_keys[region_id].intersection(updates)) for region_id in self.regions}
            evidence = {key: copy.deepcopy(frame[key]) for key in
                        ("id", "actor", "time", "epoch", "frame", "mode", "carrier", "origin", "pose",
                         "quaternion_wxyz", "image_path", "depth_path", "camera_pose", "sensor_model", "pose_source", "max_range")
                        if key in frame}
            evidence.update(counts=counts, observed_region_cells={key: value for key, value in support.items() if value},
                            flat_ground_prior=self.config["flat_ground_prior"],
                            interpretation="geometric occupancy only; no semantic labels")
            self.evidence[identifier] = evidence
            # Explicit publication is the only path into the coordinator's grid.
            self._published_grids[actor].update(copy.deepcopy(updates))
            report = {"id": f"report:{identifier}", "owner": actor, "recipient": "team",
                      "time": self.now, "epoch": frame.get("epoch"), "evidence_id": identifier,
                      "regions": {region_id: self._local_region(region_id, actor, self.now) for region_id in self.regions},
                      "published_cell_count": len(updates), "frame": "map"}
            self.reports.append(report)
            if self.output_dir:
                full_report = {**report, "grid_delta": [[key[0], key[1], cell["state"], round(cell["height"], 4)]
                                                        for key, cell in sorted(updates.items())]}
                with (self.output_dir / "reports.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(full_report, separators=(",", ":"), allow_nan=False) + "\n")
            self._counts["frames"] += 1
            self._counts["rays"] += counts["ray_count"]
            self._counts["valid_ground_returns"] += counts["ground_returns"]
            self._counts["obstacle_returns"] += counts["obstacle_returns"]
            self._counts["unknown_returns"] += counts["unknown_returns"]
            self._counts["peer_returns_filtered"] += counts["peer_returns_filtered"]
            self._counts["surveyed_riser_returns"] += counts["surveyed_riser_returns"]
            self._counts["overhead_returns"] += counts["overhead_returns"]
            self._counts["published_reports"] += 1
            self.revision += 1
        # Retain stale cells for diagnostics for four TTLs, then bound memory.
        for collection in (self.grids, self._published_grids):
            for actor, grid in collection.items():
                collection[actor] = {key: cell for key, cell in grid.items() if self.now - cell["time"] <= 4 * self.config["ttl"]}
        events = []
        for region_id in self.regions:
            value = self.region(region_id)
            old, new = self._last_status[region_id], value["status"]
            if old != new:
                event = {"type": "region_belief_changed", "time": self.now, "region_id": region_id,
                         "old": old, "new": new, "evidence_ids": value["evidence_ids"]}
                events.append(event)
                self._counts["region_status_changes"] += 1
                self._counts["unknown_to_observed"] += int(old == "unknown" and new != "unknown")
                self._counts["clear_to_blocked"] += int(old == "clear" and new in ("blocked", "conflict"))
                self._counts["conflicts"] += int(new == "conflict")
                self._last_status[region_id] = new
        return events

    def _graph_view(self, regions: dict) -> dict:
        result = copy.deepcopy(self.graph)
        for edge in result.get("edges", []):
            identifier = edge_region(edge["a"], edge["b"])
            belief = regions[identifier]
            edge.update(region_id=identifier, status=belief["status"],
                        blocked=belief["status"] in ("blocked", "conflict"),
                        coverage=belief["coverage"], evidence_ids=belief["evidence_ids"])
        return result

    def _evidence_view(self, role: str, regions: dict) -> dict:
        available = {identifier: evidence for identifier, evidence in self.evidence.items()
                     if role == "coordinator" or evidence["actor"] == role}
        referenced = {identifier for value in regions.values() for identifier in value["evidence_ids"]}
        recent = sorted(available, key=lambda identifier: available[identifier]["time"])[-self.config["max_evidence_records"]:]
        selected = set(recent) | referenced
        return {identifier: copy.deepcopy(available[identifier]) for identifier in sorted(selected) if identifier in available}

    def decorate(self, observation: dict) -> dict:
        result = copy.deepcopy(observation)
        now = float(observation.get("time", self.now))
        roles = {}
        latest_reports = {}
        for report in reversed(self.reports):
            latest_reports.setdefault(report["owner"], report)
            if len(latest_reports) == 2:
                break
        for role in ("A", "B", "coordinator"):
            regions = {identifier: self.region(identifier, role, now) for identifier in self.regions}
            shared_reports = []
            for owner, report in sorted(latest_reports.items()):
                if role != owner:
                    shared_reports.append({"id": report["id"], "owner": owner, "recipient": report["recipient"],
                                           "time": report["time"], "epoch": report["epoch"],
                                           "evidence_id": report["evidence_id"],
                                           "age_seconds": max(0.0, now - report["time"]),
                                           "regions": {identifier: self._local_region(identifier, owner, now, published=True)
                                                       for identifier in self.regions}})
            own_state = observation.get("robots", {}).get(role, {}) if role != "coordinator" else {}
            latest_sensor = next((e for e in reversed(list(self.evidence.values())) if e.get("actor") == role), {})
            roles[role] = {"self": {"identity": role, "telemetry": copy.deepcopy(own_state),
                                     "physical_carrier": latest_sensor.get("carrier"),
                                     "sensor_pose": copy.deepcopy(latest_sensor.get("pose")),
                                     "sensor_epoch": latest_sensor.get("epoch"),
                                     "sensor_time": latest_sensor.get("time"),
                                     "localization": "ideal broadcast map-frame pose; geometry comes from rays"},
                           "graph": self._graph_view(regions), "regions": regions,
                           "evidence": self._evidence_view(role, regions), "shared_reports": shared_reports,
                           "capabilities": copy.deepcopy(self.capabilities),
                           "assumptions": {"flat_ground_prior": self.config["flat_ground_prior"],
                                           "support_prior": self.support_map.public_prior(),
                                           "ray_projection": "flat_prior_only_on_constant_support_height_segments" if self.support_map.surfaces else "legacy_flat_prior_projection",
                                           "ground_z": self.config["ground_z"], "grid_resolution": self.config["resolution"],
                                           "evidence_ttl_seconds": self.config["ttl"],
                                           "navigation_clearance_height_m": self.config["navigation_clearance_height_m"],
                                           "navigation_clearance_scope": NAVIGATION_CLEARANCE_SCOPE,
                                           "overhead_returns": "above the configured local-support-relative body envelope remain unknown; no free space is inferred",
                                           "coarse_floorplan": "supplied prior; live occupancy is observed",
                                           "no_return": "unknown; never interpreted as a gap"}}
            roles[role]["assumptions"]["surveyed_riser_returns"] = (
                "known vertical faces within 1e-5 m remain unknown, never free space or climbing permission")
        result["graph"] = copy.deepcopy(roles["coordinator"]["graph"])
        result["perception"] = {"revision": self.revision, "roles": roles,
                                "source": "onboard_collision_rays_and_explicit_reports", "time": now}
        result["observation_protocol"] = "role_local_occupancy_explicit_evidence_sharing_ideal_localization"
        return result

    def evidence_for(self, actor: str, region_id: str, since: float, now: float,
                     epoch: int | None = None) -> list[str]:
        if actor not in ("A", "B", "AB") or region_id not in self.regions:
            return []
        result = []
        for identifier, evidence in self.evidence.items():
            owner_ok = (evidence.get("actor") == actor if actor != "AB" else evidence.get("carrier") == "AB")
            timestamp = evidence["time"]
            if (owner_ok and since + 1e-9 < timestamp <= now + 1e-9
                    and now - timestamp <= self.config["ttl"] + 1e-9
                    and (epoch is None or evidence.get("epoch") == epoch)
                    and evidence.get("observed_region_cells", {}).get(region_id, 0) > 0):
                result.append(identifier)
        return sorted(result, key=lambda identifier: self.evidence[identifier]["time"])

    def navigation_check(self, actor: str, start_xy: list | tuple, target_xy: list | tuple, now: float,
                         lookahead: float = 0.8) -> dict:
        if actor not in ("A", "B", "AB") or not _finite_vector(start_xy, 2) or not _finite_vector(target_xy, 2):
            raise ValueError("Navigation check requires an actor and finite endpoints")
        if not math.isfinite(lookahead) or lookahead <= 0:
            raise ValueError("lookahead must be positive")
        distance = math.dist(start_xy[:2], target_xy[:2])
        radius = self.config["combined_navigation_radius" if actor == "AB" else "split_navigation_radius"]
        fraction = min(1.0, lookahead / max(distance, 1e-12))
        endpoint = [start_xy[index] + fraction * (target_xy[index] - start_xy[index]) for index in (0, 1)]
        grids = self._published_grids.values()
        cells = [(key, cell) for grid in grids for key, cell in grid.items() if self._fresh(cell, now)
                 and _distance_to_segment(self._center(key), start_xy, endpoint) <= radius]
        blocked = [(key, cell) for key, cell in cells if cell["state"] == "occupied"]
        if blocked:
            return {"status": "blocked", "coverage": 0.0,
                    "evidence_ids": sorted({cell["evidence_id"] for _, cell in blocked}),
                    "lookahead_endpoint": endpoint, "inflation_radius": radius,
                    "reason": "observed occupied cell intersects the inflated local motion corridor"}
        count = max(1, math.ceil(math.dist(start_xy[:2], endpoint) / (self.config["resolution"] * 0.75)))
        # The robot already occupies its current contact footprint. This is a
        # measured mechanical support assumption, never a way to clear walls.
        support_radius = min(radius, 0.25 if actor != "AB" else 0.30)
        sample_points = [[start_xy[axis] + (endpoint[axis] - start_xy[axis]) * index / count for axis in (0, 1)]
                         for index in range(count + 1)]
        fresh_free = {key: cell for key, cell in cells if cell["state"] == "free"}
        covered, evidence_ids = 0, set()
        for point in sample_points:
            cell = fresh_free.get(self._cell(point))
            if cell:
                covered += 1
                evidence_ids.add(cell["evidence_id"])
            elif math.dist(point, start_xy[:2]) <= support_radius:
                covered += 1
        coverage = covered / len(sample_points)
        return {"status": "clear" if coverage >= self.config["clear_coverage"] else "unknown",
                "coverage": round(coverage, 4), "evidence_ids": sorted(evidence_ids),
                "lookahead_endpoint": endpoint, "inflation_radius": radius,
                "reason": "known occupied cells inflated for body clearance; centerline ground coverage under explicit flat-ground prior",
                "limitation": "sparse rays cannot certify arbitrary 3D swept-volume safety"}

    def metrics(self) -> dict:
        return {**copy.deepcopy(self._counts), "revision": self.revision,
                "stored_evidence": len(self.evidence), "local_grid_cells": {actor: len(grid) for actor, grid in self.grids.items()},
                "shared_region_status": {identifier: self.region(identifier)["status"] for identifier in self.regions},
                "flat_ground_prior": self.config["flat_ground_prior"],
                "navigation_clearance_height_m": self.config["navigation_clearance_height_m"],
                "navigation_clearance_scope": NAVIGATION_CLEARANCE_SCOPE,
                "localization": "ideal measured Isaac pose", "semantic_classifier": "none"}

    def export(self) -> dict:
        def serialize_grid(grid):
            return [{"ix": key[0], "iy": key[1], "x": self._center(key)[0], "y": self._center(key)[1], **copy.deepcopy(cell)}
                    for key, cell in sorted(grid.items())]
        result = {"schema_version": 1, "config": copy.deepcopy(self.config), "revision": self.revision,
                  "time": self.now, "regions": copy.deepcopy(self.regions),
                  "local_regions": {actor: {identifier: self.region(identifier, actor) for identifier in self.regions} for actor in ("A", "B")},
                  "shared_regions": {identifier: self.region(identifier) for identifier in self.regions},
                  "grids": {actor: serialize_grid(grid) for actor, grid in self.grids.items()},
                  "published_grids": {actor: serialize_grid(grid) for actor, grid in self._published_grids.items()},
                  "evidence": copy.deepcopy(self.evidence), "reports": copy.deepcopy(self.reports), "metrics": self.metrics()}
        if self.output_dir:
            (self.output_dir / "perception.json").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        return result
