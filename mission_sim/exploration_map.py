"""Observation-only shared occupancy and frontier planning for the flat lab.

This module never takes a scenario, obstacle list, floorplan or target poses.
It reuses the onboard ray/depth interpreter with an empty region graph, then
keeps key-indexed A/B observations in a persistent shared map. Positions are
the supplied ideal map-frame localization: this is mapping, not a SLAM backend.

The experiment assumes a horizontal supporting floor. Inflation and observed
floor coverage are conservative navigation filters, not arbitrary terrain or
whole-body collision certification. Raw no-return rays remain unknown.

The opt-in ``static_observed_support`` development mode keeps measured floor
support until contradicted and latches positive occupancy. It requires a live
sensor heartbeat from the moving physical carrier and assumes stationary
floor/obstacles; it does not certify a changing floor or unseen geometry.
"""
from __future__ import annotations

from collections import Counter, deque
import copy
import heapq
import json
import math
from pathlib import Path


DEFAULT_CONFIG = {
    "resolution": .15,
    "ttl": 15.,
    "ground_z": 0.,
    "flat_ground_prior": True,
    "ground_tolerance": .08,
    "obstacle_height": .12,
    "split_navigation_radius": .30,
    "combined_navigation_radius": .45,
    "minimum_free_coverage": .80,
    "frontier_min_cells": 3,
    "frontier_cluster_span_m": 1.2,
    "frontier_goal_standoff_m": .45,
    "frontier_min_travel_m": .35,
    "frontier_exclusion_m": .70,
    # One shared configured extra reserve for ordinary navigation, scan
    # clearance/preparation and peer disks; body radii are separate.
    "peer_margin_m": .04,
    "max_plan_cells": 100000,
    "depth_geometry": True,
    "max_range": 5.,
    "navigation_clearance_height_m": None,
    # Explicit static-world development assumption; never for mutable floors.
    "static_observed_support": False,
}


def _xy(value):
    if (not isinstance(value, (list, tuple)) or len(value) < 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value[:2])):
        raise ValueError("Map coordinates must contain finite x and y")
    return float(value[0]), float(value[1])


class ExplorationMap:
    """Persistent evidence map, local views, conservative A* and frontiers.

    ``perception`` may be the runner's existing TaskPerceptionSystem. Call
    ingest(..., already_ingested=True) after that system has processed frames
    to avoid a second image/depth pass. Only its measured grid updates enter
    this map; its graph/region definitions are never read.
    """

    def __init__(self, config=None, output_dir=None, perception=None):
        supplied = dict(config or {})
        for old, new in (("grid_resolution", "resolution"), ("evidence_ttl", "ttl"),
                         ("obstacle_min_height", "obstacle_height")):
            if old in supplied and new not in supplied:
                supplied[new] = supplied[old]
        if supplied.get("support_surfaces"):
            raise ValueError("Unknown flat exploration cannot receive surveyed support surfaces")
        self.config = {**DEFAULT_CONFIG, **{k: v for k, v in supplied.items() if k in DEFAULT_CONFIG}}
        if not isinstance(self.config["static_observed_support"], bool):
            raise ValueError("static_observed_support must be a boolean")
        for name in ("resolution", "ttl", "ground_tolerance", "obstacle_height",
                     "split_navigation_radius", "combined_navigation_radius", "frontier_cluster_span_m",
                     "frontier_goal_standoff_m", "frontier_min_travel_m", "frontier_exclusion_m", "max_range",
                     "peer_margin_m"):
            value = self.config[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Exploration {name} must be finite and positive")
        if not 0 < self.config["minimum_free_coverage"] <= 1:
            raise ValueError("minimum_free_coverage must lie in (0, 1]")
        for name in ("frontier_min_cells", "max_plan_cells"):
            if isinstance(self.config[name], bool) or not isinstance(self.config[name], int) or self.config[name] < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.resolution = self.config["resolution"]
        if perception is None:
            from .task_perception import TaskPerceptionSystem
            perception = TaskPerceptionSystem({"nodes": {}, "edges": []}, self.config, catalogue=[])
        self.perception = perception
        if not math.isclose(perception.config["resolution"], self.resolution):
            raise ValueError("Exploration and perception resolutions must agree")
        if perception.config.get("support_surfaces"):
            raise ValueError("Unknown exploration must not import a surveyed fixture map")
        self.grids = {"A": {}, "B": {}}
        self.shared_grid = {}
        self.states = {}
        self.evidence = {}
        self.carrier_heartbeats = {}
        self._sensor_carriers = {}
        self.revision = 0
        self.now = 0.
        self.last_new_cells = 0
        self.last_changed_cells = 0
        self.total_unique_cells = 0
        self._planning_cache = {}
        self._geometry_cache = {}
        self._offset_cache = {}
        self._history = deque(maxlen=500)
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "exploration_map_updates.jsonl").write_text("")
            (self.output_dir / "mapping_updates.jsonl").write_text("")

    def cell_key(self, xy):
        x, y = _xy(xy)
        return math.floor(x / self.resolution), math.floor(y / self.resolution)

    def cell_xy(self, key):
        return [(key[0] + .5) * self.resolution, (key[1] + .5) * self.resolution]

    def _radius(self, actor):
        if actor not in ("A", "B", "AB"):
            raise ValueError("Unknown actor")
        return self.config["combined_navigation_radius" if actor == "AB" else "split_navigation_radius"]

    @staticmethod
    def _positive_record(row):
        return {key: copy.deepcopy(row[key]) for key in
                ("state", "evidence_id", "time", "actor", "carrier", "epoch", "height") if key in row}

    def _static_latched_cell(self, previous, incoming):
        """A floor sample cannot erase positive occupancy in the static mode.

        Retain one original positive record and at most one latest conflicting
        floor record. The cell's main timestamp/evidence still refer to a real
        positive observation; conflict timestamps never refresh that evidence.
        """
        if not self.config["static_observed_support"]:
            return incoming
        old_positive = previous is not None and previous.get("state") == "occupied"
        if not old_positive and incoming.get("state") != "occupied":
            return incoming
        positive = incoming if incoming.get("state") == "occupied" else previous
        result = copy.deepcopy(positive)
        original = (previous.get("original_positive_evidence") if old_positive else None)
        result["original_positive_evidence"] = copy.deepcopy(original or self._positive_record(positive))
        conflicts = [row["latest_floor_conflict"] for row in (previous, incoming)
                     if row is not None and row.get("latest_floor_conflict")]
        if incoming.get("state") == "free":
            conflicts.append(self._positive_record(incoming))
        if conflicts:
            result["latest_floor_conflict"] = copy.deepcopy(max(conflicts, key=lambda row: row["time"]))
        result["occupied_latched"] = True
        result["conflict"] = bool(conflicts) or bool(result.get("conflict"))
        result["fusion"] = "static_positive_occupancy_latch; floor_samples_cannot_clear"
        sources = set(result.get("sources", ())) | set(incoming.get("sources", ()))
        sources.update(row["actor"] for row in (previous, incoming) if row is not None and "actor" in row)
        if "sources" in incoming or (previous is not None and "sources" in previous):
            result["sources"] = sorted(sources)
        identifiers = {result["evidence_id"], result["original_positive_evidence"]["evidence_id"]}
        identifiers.update(incoming.get("evidence_ids", ()))
        if conflicts:
            identifiers.add(result["latest_floor_conflict"]["evidence_id"])
        if "evidence_ids" in incoming or (previous is not None and "evidence_ids" in previous):
            result["evidence_ids"] = sorted(identifiers)
        return result

    def _carrier_heartbeat(self, actor, now):
        record = self.carrier_heartbeats.get(actor)
        age = None if record is None else now-record["time"]
        carried_now = actor in self._sensor_carriers.values()
        active = carried_now and self.states.get(actor, {}).get("active") is not False
        fresh = bool(record is not None and active and -1e-9 <= age <= self.config["ttl"]+1e-9)
        return {"carrier": actor, "evidence_id": record["evidence_id"] if record else None,
                "time": record["time"] if record else None, "sensor_actor": record["sensor_actor"] if record else None,
                "epoch": record["epoch"] if record else None, "age_seconds": age,
                "ttl_seconds": self.config["ttl"], "active_carrier": active, "fresh": fresh,
                "meaning": "actual_carrier_sensor_acquisition; not_a_new_floor_observation"}

    def ingest_processed(self, perception, frames, states=None):
        if perception is not self.perception:
            if not math.isclose(perception.config["resolution"], self.resolution):
                raise ValueError("Processed grid has a different resolution")
            if perception.config.get("support_surfaces"):
                raise ValueError("Unknown exploration cannot import surveyed support surfaces")
            self.perception = perception
        return self.ingest(frames, states, already_ingested=True)

    def ingest(self, frames, states=None, *, already_ingested=False):
        if states is not None:
            self.states = copy.deepcopy(states)
        frames = list(frames)
        if not frames:
            return []
        identifiers = [frame.get("id") for frame in frames]
        if (any(not isinstance(identifier,str) for identifier in identifiers)
                or len(set(identifiers)) != len(identifiers)
                or any(identifier in self.evidence for identifier in identifiers)):
            raise ValueError("Duplicate or invalid exploration evidence id")
        if self.config["static_observed_support"] and any(
                frame.get("carrier", frame.get("actor")) not in ("A", "B", "AB") for frame in frames):
            raise ValueError("Static support heartbeat requires an A/B/AB physical carrier")
        if not already_ingested:
            self.perception.ingest(frames, states)
        before = len(self.shared_grid)
        changed = set()
        touched = set()
        added_ids = []
        for frame in frames:
            actor, identifier, timestamp = frame["actor"], frame["id"], frame["time"]
            if actor not in self.grids or not isinstance(identifier, str):
                raise ValueError("A/B identity and evidence id required")
            if identifier in self.evidence:
                raise ValueError("Duplicate exploration evidence id")
            if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp) or timestamp < self.now - 1e-9:
                raise ValueError("Exploration evidence time cannot move backwards")
            self.now = float(timestamp)
            self.evidence[identifier] = {k: copy.deepcopy(frame[k]) for k in
                ("id", "actor", "time", "epoch", "frame", "mode", "carrier", "pose", "pose_source", "sensor_model") if k in frame}
            carrier = frame.get("carrier", actor)
            self._sensor_carriers[actor] = carrier
            if isinstance(carrier, str) and carrier in ("A", "B", "AB"):
                self.carrier_heartbeats[carrier] = {"evidence_id": identifier, "time": float(timestamp),
                    "sensor_actor": actor, "carrier": carrier, "epoch": frame.get("epoch", 0)}
            added_ids.append(identifier)
            updates = {key: row for key, row in self.perception.grids[actor].items()
                       if row.get("evidence_id") == identifier}
            for key, row in updates.items():
                touched.add(key)
                item = {**copy.deepcopy(row), "actor": actor, "carrier": frame.get("carrier", actor),
                        "epoch": frame.get("epoch", 0), "frame": "map"}
                self.grids[actor][key] = self._static_latched_cell(self.grids[actor].get(key), item)
                sources = {who: grid[key] for who, grid in self.grids.items() if key in grid}
                newest = max(value["time"] for value in sources.values())
                latest = [value for value in sources.values() if abs(value["time"] - newest) <= 1e-9]
                winner = max(latest, key=lambda value: value["state"] == "occupied")
                fused = {**copy.deepcopy(winner), "sources": sorted(sources),
                         "evidence_ids": sorted({value["evidence_id"] for value in sources.values()}),
                         "conflict": len({value["state"] for value in latest}) > 1,
                         "fusion": "newest_measurement; occupied_dominates_equal_timestamp"}
                if self.config["static_observed_support"]:
                    floor_conflicts = [self._positive_record(value) for value in sources.values()
                                       if value["state"] == "free"]
                    floor_conflicts += [value["latest_floor_conflict"] for value in sources.values()
                                        if value.get("latest_floor_conflict")]
                    if floor_conflicts and (fused["state"] == "occupied"
                                            or self.shared_grid.get(key, {}).get("state") == "occupied"):
                        fused["latest_floor_conflict"] = copy.deepcopy(max(floor_conflicts, key=lambda row: row["time"]))
                old = self.shared_grid.get(key)
                fused = self._static_latched_cell(old, fused)
                if old is None or old.get("state") != fused["state"] or old.get("conflict") != fused["conflict"]:
                    changed.add(key)
                self.shared_grid[key] = fused
        if frames:
            self.revision += 1
        self.last_new_cells = len(self.shared_grid) - before
        self.total_unique_cells = len(self.shared_grid)
        self.last_changed_cells = len(changed)
        update = {"type": "shared_map_updated", "time": self.now, "map_revision": self.revision,
                  "new_cells": self.last_new_cells, "changed_cells": self.last_changed_cells,
                  "total_cells": len(self.shared_grid), "evidence_ids": added_ids,
                  "source": "onboard_observations_in_ideal_common_frame"}
        self._history.append(update)
        self._planning_cache.clear()
        self._geometry_cache.clear()
        if self.output_dir:
            with (self.output_dir / "exploration_map_updates.jsonl").open("a") as stream:
                stream.write(json.dumps(update, allow_nan=False) + "\n")
            cells = [{"ix": key[0], "iy": key[1], **{field: copy.deepcopy(self.shared_grid[key][field])
                       for field in ("state", "time", "height", "actor", "carrier", "epoch", "evidence_id",
                                     "evidence_ids", "sources", "conflict", "occupied_latched",
                                     "original_positive_evidence", "latest_floor_conflict") if field in self.shared_grid[key]}}
                     for key in sorted(touched)]
            with (self.output_dir / "mapping_updates.jsonl").open("a") as stream:
                stream.write(json.dumps({**update, "resolution_m": self.resolution, "cells": cells},
                                        separators=(",", ":"), allow_nan=False) + "\n")
        return [update] if frames else []

    def snapshot(self, role="coordinator", now=None, *, include_cells=False):
        if role not in ("A", "B", "coordinator", "AB"):
            raise ValueError("Unknown map role")
        now = self.now if now is None else float(now)
        grid = self.grids[role] if role in ("A", "B") else self.shared_grid
        counts = Counter(row["state"] for row in grid.values())
        result = {"revision": self.revision, "frame": "map", "resolution_m": self.resolution,
                  "time": now, "role": role, "observed_cells": len(grid), "free_cells": counts["free"],
                  "occupied_cells": counts["occupied"], "observed_area_m2": round(len(grid) * self.resolution ** 2, 4),
                  "last_new_cells": self.last_new_cells, "last_changed_cells": self.last_changed_cells,
                  "unknown_outside_observations": True, "pose_source": "ideal_broadcast_map_frame_localization",
                  "source": "onboard_rays_and_registered_depth_not_scene_geometry",
                  "map_scope": "persistent_flat_floor_occupancy_not_slam_or_unseen_terrain_certification",
                  "freshness": "historical_map_persists; cell_age_and_live_corridor_checks_are_separate",
                  "assumptions": {"flat_ground_prior": self.config["flat_ground_prior"],
                                  "ground_z": self.config["ground_z"], "surveyed_environment_map": False,
                                  "static_observed_support": self.config["static_observed_support"],
                                  "support_scope": "stationary_floor_and_obstacles_only; mutable_floor_requires_strict_mode"
                                      if self.config["static_observed_support"] else "cell_ttl_required_for_live_navigation"},
                  "carrier_sensor_heartbeats": {actor: self._carrier_heartbeat(actor, now)
                                                for actor in sorted(self.carrier_heartbeats)}}
        if grid:
            keys = list(grid)
            result["observed_bounds_m"] = [min(k[0] for k in keys) * self.resolution,
                min(k[1] for k in keys) * self.resolution, (max(k[0] for k in keys)+1) * self.resolution,
                (max(k[1] for k in keys)+1) * self.resolution]
        if include_cells:
            result["cells"] = [{"ix": key[0], "iy": key[1], "xy": self.cell_xy(key),
                                **copy.deepcopy(row), "age_seconds": round(max(0., now-row["time"]), 4)}
                               for key, row in sorted(grid.items())]
        return result

    def export(self):
        return {"schema_version": 1, "config": copy.deepcopy(self.config),
                "shared": self.snapshot(include_cells=True),
                "local": {actor: self.snapshot(actor, include_cells=True) for actor in self.grids},
                "evidence": copy.deepcopy(self.evidence), "updates": list(self._history)}

    def _offsets(self, radius):
        if radius in self._offset_cache:
            return self._offset_cache[radius]
        extent = math.ceil(radius / self.resolution)
        result = tuple((dx, dy) for dx in range(-extent, extent+1) for dy in range(-extent, extent+1)
                       if math.hypot(dx * self.resolution, dy * self.resolution) <= radius + 1e-9)
        self._offset_cache[radius] = result
        return result

    def _peer_disks(self, actor):
        result = []
        for other, state in self.states.items():
            if other == actor or not state.get("active", False):
                continue
            pose = state.get("pose")
            if pose is None:
                continue
            try:
                xy = _xy(pose)
            except ValueError:
                continue
            # A/B logical streams carried by AB are not independent obstacles.
            if actor == "AB" and other in ("A", "B"):
                continue
            result.append((xy, self._radius(other) + self._radius(actor) + self.config["peer_margin_m"]))
        return result

    def _planning_cells(self, actor, *, peer_clearance=True):
        radius = self._radius(actor)
        peers = self._peer_disks(actor) if peer_clearance else []
        signature = (self.revision, actor, tuple((tuple(xy), round(r, 4)) for xy, r in peers))
        if signature in self._planning_cache:
            return self._planning_cache[signature]
        geometry_key = self.revision, actor
        if geometry_key not in self._geometry_cache:
            free = {key for key, row in self.shared_grid.items() if row["state"] == "free" and not row.get("conflict")}
            occupied = {key for key, row in self.shared_grid.items() if row["state"] == "occupied" or row.get("conflict")}
            blocked = set()
            # A cell is an area, not a mathematical point. Inflate its half diagonal.
            for key in occupied:
                for dx, dy in self._offsets(radius + self.resolution / math.sqrt(2)):
                    blocked.add((key[0]+dx, key[1]+dy))
            offsets = self._offsets(radius)
            required = math.ceil(len(offsets) * self.config["minimum_free_coverage"] - 1e-9)
            allowed = {key for key in free if key not in blocked
                       and sum((key[0]+dx, key[1]+dy) in free for dx,dy in offsets) >= required}
            self._geometry_cache[geometry_key] = allowed, blocked, free
        allowed, blocked, free = self._geometry_cache[geometry_key]
        if peers:
            allowed = {key for key in allowed
                       if not any(math.dist(self.cell_xy(key),center) < distance for center,distance in peers)}
        result = (allowed, blocked, free)
        self._planning_cache[signature] = result
        return result

    def clearance_region(self, center_xy, radius, actor="AB", now=None):
        center = _xy(center_xy)
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("Clearance radius must be finite and positive")
        key = self.cell_key(center)
        keys = {(key[0]+dx, key[1]+dy) for dx, dy in self._offsets(radius)}
        occupied = [self.shared_grid[k] for k in keys if k in self.shared_grid
                    and (self.shared_grid[k]["state"] == "occupied" or self.shared_grid[k].get("conflict"))]
        free = [self.shared_grid[k] for k in keys if k in self.shared_grid and self.shared_grid[k]["state"] == "free"]
        coverage = len(free) / max(1, len(keys))
        status = "blocked" if occupied else "clear" if coverage >= self.config["minimum_free_coverage"] else "unknown"
        return {"status": status, "center_xy": list(center), "radius_m": radius,
                "coverage": round(coverage, 4), "observed_free_cells": len(free), "occupied_cells": len(occupied),
                "unknown_cells": len(keys)-len(free)-len(occupied),
                "evidence_ids": sorted({r["evidence_id"] for r in free+occupied}),
                "source": "observed_flat_floor_cells", "map_revision": self.revision}

    @staticmethod
    def _neighbors(key, allowed):
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nxt = (key[0]+dx, key[1]+dy)
            if nxt not in allowed:
                continue
            if dx and dy and ((key[0]+dx, key[1]) not in allowed or (key[0], key[1]+dy) not in allowed):
                continue
            yield nxt, math.hypot(dx, dy)

    def _start_cells(self, actor, start, allowed, blocked, free, *, peer_clearance=True):
        start_key = self.cell_key(start)
        # Only the current footprint is exempt from unknown-support coverage.
        # This does not edit occupancy or make a remote unknown target legal.
        peers = self._peer_disks(actor) if peer_clearance else []
        # Sensor self-occlusion can leave every cell under the current body
        # unknown. Exempt the complete CURRENT footprint in the temporary
        # search set, rather than one isolated root cell. This never writes
        # free evidence and never exempts unknown cells at a future pose.
        origin = self.cell_key(start)
        span = math.ceil(self._radius(actor)/self.resolution)+1
        seeds = {(ix, iy) for ix in range(origin[0]-span, origin[0]+span+1)
                 for iy in range(origin[1]-span, origin[1]+span+1)
                 if (ix, iy) not in blocked
                 and math.dist(self.cell_xy((ix, iy)), start) <= self._radius(actor)
                 and not any(math.dist(self.cell_xy((ix, iy)),xy) < radius for xy,radius in peers)}
        # At the first pose just outside that disk, ordinary coverage can
        # still count the same under-body shadow and create a disconnected
        # ring. Check its NEW support separately, keeping the exemption fixed
        # at the original measured body (never moving it to a future pose).
        for ix in range(origin[0]-2*span, origin[0]+2*span+1):
            for iy in range(origin[1]-2*span, origin[1]+2*span+1):
                key = (ix, iy)
                if key in allowed or key in seeds or key not in free or key in blocked:
                    continue
                xy = self.cell_xy(key)
                if math.dist(xy, start) > 2*self._radius(actor):
                    continue
                if any(math.dist(xy, peer) < distance for peer, distance in peers):
                    continue
                new = [(ix+dx, iy+dy) for dx, dy in self._offsets(self._radius(actor))
                       if math.dist(self.cell_xy((ix+dx, iy+dy)), start) > self._radius(actor)]
                if new and sum(k in free for k in new)/len(new) >= self.config["minimum_free_coverage"]:
                    seeds.add(key)
        if start_key not in blocked and not any(math.dist(start, xy) < r for xy, r in peers):
            seeds.add(start_key)
        return allowed | seeds, start_key

    def start_clearance(self, actor, start_xy, peer_clearance=False):
        """Distinguish an unusable measured source from frontier exhaustion."""
        start = _xy(start_xy)
        allowed, blocked, free = self._planning_cells(actor, peer_clearance=peer_clearance)
        walkable, source = self._start_cells(actor, start, allowed, blocked, free,
                                             peer_clearance=peer_clearance)
        row = self.shared_grid.get(source, {})
        peer_blocked = any(math.dist(start, xy) < radius for xy, radius in self._peer_disks(actor))
        continuous = self.continuous_clearance(actor,start,start,peer_clearance=peer_clearance)
        clear = source in walkable and continuous["status"] == "clear"
        raw_distance = continuous["nearby_observed_square_clearance_m"]
        reserve_blocked = raw_distance is not None and raw_distance < continuous["required_obstacle_clearance_m"]-1e-9
        raw_collision = raw_distance is not None and raw_distance < self._radius(actor)-1e-9
        reason = ("SOURCE_WALKABLE" if clear else "CURRENT_FOOTPRINT_LACKS_CONTINUOUS_TRACKING_RESERVE"
                  if source in walkable and reserve_blocked and not raw_collision and not peer_blocked
                  else "CURRENT_FOOTPRINT_INTERSECTS_OBSTACLE_OR_PEER")
        return {"status": "clear" if clear else "blocked", "reason": reason,
                "source_key": list(source), "source_raw_state": row.get("state", "unknown"),
                "source_conflict": bool(row.get("conflict")), "inflation_blocked": source in blocked,
                "continuous_reserve_blocked": reserve_blocked, "raw_footprint_collision": raw_collision,
                "continuous_clearance": continuous,
                "peer_blocked": peer_blocked, "peer_clearance": peer_clearance,
                "current_footprint_support_exemption": clear and source not in allowed,
                "map_revision": self.revision}

    def _square_distance(self, point, key):
        center = self.cell_xy(key)
        return math.hypot(*(max(abs(point[i]-center[i])-self.resolution/2, 0.) for i in (0, 1)))

    def _footprint_keys(self, point, radius):
        """All map squares with positive-area intersection with a body disk."""
        x, y = point
        return {(ix, iy)
                for ix in range(math.floor((x-radius)/self.resolution), math.floor((x+radius)/self.resolution)+1)
                for iy in range(math.floor((y-radius)/self.resolution), math.floor((y+radius)/self.resolution)+1)
                if self._square_distance(point, (ix, iy)) < radius-1e-10}

    def _square_distance_polynomial(self, start, delta, key, t):
        # Squared point-to-square distance is quadratic between boundary crossings.
        a = b = c = 0.
        for i in (0, 1):
            lo, hi = key[i]*self.resolution, (key[i]+1)*self.resolution
            value = start[i]+delta[i]*t
            if value < lo:
                slope, intercept = delta[i], start[i]-lo
            elif value > hi:
                slope, intercept = delta[i], start[i]-hi
            else:
                continue
            a += slope*slope; b += 2*slope*intercept; c += intercept*intercept
        return a, b, c

    @staticmethod
    def _quadratic_roots(a, b, c):
        if abs(a) < 1e-12:
            return [] if abs(b) < 1e-12 else [-c/b]
        disc = b*b-4*a*c
        if disc < -1e-12:
            return []
        root = math.sqrt(max(0., disc))
        return [(-b-root)/(2*a), (-b+root)/(2*a)]

    def _recovery_clearances(self, start, end, occupied):
        """Exact swept clearance and monotonic lower envelope of square distances.

        Pairwise quadratic crossings and derivative roots partition the lower
        envelope. This catches an obstacle approached between sampling points;
        recovery never tunnels through a small obstacle or a clearance dip.
        """
        delta = end[0]-start[0], end[1]-start[1]
        distance = math.dist(start, end)
        first = min(self._square_distance(start, key) for key in occupied)
        relevant = []
        for key in occupied:
            if self._square_distance(start, key) > first+2*distance+1e-9:
                continue  # Lipschitz bound: cannot form the nearest envelope.
            cuts = {0., 1.}
            for i in (0, 1):
                if abs(delta[i]) > 1e-12:
                    cuts.update(t for edge in (key[i]*self.resolution, (key[i]+1)*self.resolution)
                                if 0. < (t := (edge-start[i])/delta[i]) < 1.)
            relevant.append((key, cuts))
        cuts = sorted({t for _, points in relevant for t in points})
        previous, minimum, monotonic = first*first, first*first, True
        for left, right in zip(cuts, cuts[1:]):
            polys = [self._square_distance_polynomial(start, delta, key, (left+right)/2)
                     for key, _ in relevant]
            probes = {left, right}
            for i, (a, b, c) in enumerate(polys):
                if a > 1e-12 and left < -b/(2*a) < right:
                    probes.add(-b/(2*a))
                for aa, bb, cc in polys[i+1:]:
                    probes.update(t for t in self._quadratic_roots(a-aa, b-bb, c-cc) if left < t < right)
            for t in sorted(probes):
                value = max(0., min(a*t*t+b*t+c for a,b,c in polys))
                monotonic = monotonic and value >= previous-1e-10
                minimum = min(minimum, value)
                previous = value
        return first, math.sqrt(minimum), math.sqrt(previous), monotonic

    def recovery_check(self, actor, start_pose, endpoint, now=None):
        """Validate a short, straight, non-turning clearance exit, each tick.

        Candidate generation requires a statically inflated source. Validation
        also accepts a source that has already left inflation, so execution can
        finish the remaining segment. No occupancy or normal planning rule is
        changed. New support outside the initial body disk must be fresh.
        """
        start, end = _xy(start_pose), _xy(endpoint)
        if len(start_pose) < 3 or not isinstance(start_pose[2], (int, float)) or not math.isfinite(start_pose[2]):
            raise ValueError("Recovery requires measured x, y and yaw")
        now = self.now if now is None else float(now)
        radius, length = self._radius(actor), math.dist(start, end)
        base = {"actor": actor, "map_revision": self.revision, "source": "observed_square_clearance_recovery",
                "frame": "map", "path": [list(start), list(end)], "evidence_ids": [], "needs_observation": False}
        def reject(reason, status="blocked", **details):
            return {**base, "status": status, "reason": reason, **details}
        source = self.shared_grid.get(self.cell_key(start))
        if not source or source["state"] != "free" or source.get("conflict"):
            return reject("RECOVERY_SOURCE_NOT_OBSERVED_FREE", "blocked" if source else "unknown")
        if length > .6+1e-9 or length < 1e-6:
            return reject("RECOVERY_DISTANCE_OUT_OF_BOUNDS")
        heading = math.cos(start_pose[2]), math.sin(start_pose[2])
        along = sum((end[i]-start[i])*heading[i] for i in (0, 1))
        across = abs((end[0]-start[0])*heading[1]-(end[1]-start[1])*heading[0])
        if across > min(.015, length*math.sin(.08))+1e-9:
            return reject("RECOVERY_REQUIRES_TURN")
        allowed, _, _ = self._planning_cells(actor)
        if self.cell_key(end) not in allowed:
            return reject("RECOVERY_ENDPOINT_NOT_NORMAL_CLEAR_FREE")
        if self.continuous_clearance(actor,end,end)["status"] != "clear":
            return reject("RECOVERY_ENDPOINT_LACKS_CONTINUOUS_TRACKING_RESERVE")
        occupied = [key for key, row in self.shared_grid.items()
                    if row["state"] == "occupied" or row.get("conflict")]
        if not occupied:
            return reject("RECOVERY_REQUIRES_OBSERVED_INFLATION_BOUNDARY")
        initial, minimum, final, monotonic = self._recovery_clearances(start, end, occupied)
        geometry = {"initial_clearance_m": initial, "minimum_clearance_m": minimum,
                    "final_clearance_m": final, "radius_m": radius, "direction": 1 if along >= 0 else -1}
        if minimum < radius+.01-1e-9:
            return reject("RECOVERY_RAW_OBSTACLE_CLEARANCE", **geometry)
        if not monotonic or final <= initial+1e-6:
            return reject("RECOVERY_CLEARANCE_NOT_MONOTONIC_INCREASING", **geometry)
        peers = self._peer_disks(actor)
        for xy, clearance in peers:
            t = max(0., min(1., sum((xy[j]-start[j])*(end[j]-start[j]) for j in (0, 1))/length**2))
            nearest = [start[j]+t*(end[j]-start[j]) for j in (0, 1)]
            if math.dist(nearest, xy) < clearance:
                return reject("RECOVERY_PEER_CLEARANCE", **geometry)
        steps = max(1, math.ceil(length/min(.02, self.resolution*.15)))
        minimum_coverage, minimum_fresh = 1., 1.
        required_coverage = max(.8, self.config["minimum_free_coverage"])
        evidence = set()
        half = self.resolution/2
        for i in range(steps+1):
            point = [start[j]+(end[j]-start[j])*i/steps for j in (0, 1)]
            if any(math.dist(point, xy) < clearance for xy, clearance in peers):
                return reject("RECOVERY_PEER_CLEARANCE", **geometry)
            keys = self._footprint_keys(point, radius)
            rows = {key: self.shared_grid[key] for key in keys if key in self.shared_grid}
            if any(row["state"] == "occupied" or row.get("conflict") for row in rows.values()):
                return reject("RECOVERY_FOOTPRINT_OCCUPIED", **geometry)
            free = {key for key, row in rows.items() if row["state"] == "free" and not row.get("conflict")}
            coverage = len(free)/max(1, len(keys))
            minimum_coverage = min(minimum_coverage, coverage)
            # A boundary square counts as new support unless wholly contained
            # in the initial disk. This conservatively includes partial cells.
            entered = {key for key in keys if i and any(
                math.dist(start, (self.cell_xy(key)[0]+dx*half, self.cell_xy(key)[1]+dy*half)) > radius+1e-9
                for dx in (-1, 1) for dy in (-1, 1))}
            fresh = {key for key in entered & free if -1e-9 <= now-rows[key]["time"] <= self.config["ttl"]+1e-9}
            fresh_coverage = len(fresh)/len(entered) if entered else 1.
            minimum_fresh = min(minimum_fresh, fresh_coverage)
            evidence.update(rows[key]["evidence_id"] for key in free)
            support = {"minimum_free_coverage": minimum_coverage, "minimum_fresh_new_support_coverage": minimum_fresh,
                       "evidence_ids": sorted(evidence)}
            if coverage < required_coverage-1e-9:
                return reject("RECOVERY_NEEDS_OBSERVED_SUPPORT", "unknown", needs_observation=True, **geometry, **support)
            if fresh_coverage < required_coverage-1e-9:
                return reject("RECOVERY_NEEDS_FRESH_NEW_SUPPORT", "unknown", needs_observation=True, **geometry, **support)
        return {**base, "status": "clear", "reason": "SHORT_STRAIGHT_MONOTONIC_CLEARANCE_EXIT", **geometry,
                "minimum_free_coverage": minimum_coverage, "minimum_fresh_new_support_coverage": minimum_fresh,
                "evidence_ids": sorted(evidence), "cost": length, "yaw": float(start_pose[2])}

    def recovery_candidate(self, actor, start_pose, now=None):
        """Nearest validated forward/backward exit from static inflation only."""
        start = _xy(start_pose)
        guard = self.start_clearance(actor, start, peer_clearance=False)
        if (guard["status"] != "blocked" or not (guard["inflation_blocked"] or guard["continuous_reserve_blocked"])
                or guard["source_raw_state"] != "free" or guard["source_conflict"] or guard["peer_blocked"]):
            return None
        if len(start_pose) < 3 or not isinstance(start_pose[2], (int, float)) or not math.isfinite(start_pose[2]):
            raise ValueError("Recovery requires measured x, y and yaw")
        heading = math.cos(start_pose[2]), math.sin(start_pose[2])
        step = min(.02, self.resolution*.15)
        unavailable = set()
        for i in range(1, math.ceil(.6/step)+1):
            distance = min(.6, i*step)
            for direction in (1, -1):
                if direction in unavailable:
                    continue
                end = [start[j]+direction*distance*heading[j] for j in (0, 1)]
                check = self.recovery_check(actor, start_pose, end, now)
                if check["status"] == "clear":
                    # Stop comfortably inside the normal planning region:
                    # millimetres beyond a grid boundary are vulnerable to drift.
                    staged_distance = distance+.12
                    unavailable.add(direction)
                    if staged_distance > .6+1e-9:
                        continue
                    end = [start[j]+direction*staged_distance*heading[j] for j in (0, 1)]
                    check = self.recovery_check(actor, start_pose, end, now)
                    if check["status"] != "clear":
                        continue
                    key = self.cell_key(end)
                    return {**check, "id": f"recovery:{actor}:{key[0]}:{key[1]}:{direction}", "xy": end,
                            "gain": 0, "score": 100., "kind": "clearance_recovery",
                            "frontier_cells": 0, "unknown_adjacent_cells": 0, "staging_margin_m": .12}
        return None

    def scan_preparation(self, actor, pose, *, failed_origin=None, arrival_tolerance=0.):
        """Reserve room for the existing turn disk, drift and a bounded stop.

        These are declared control margins, not a new whole-body certificate or
        a measured stopping-distance guarantee. Actual scan admission/execution
        still require the original measured-stop, support and 40 mm drift guards.
        """
        point = _xy(pose)
        radius, drift, stop = self._radius(actor), .04, .04
        required = radius+self.config["peer_margin_m"]+drift+stop+arrival_tolerance
        occupied = [key for key, row in self.shared_grid.items()
                    if row["state"] == "occupied" or row.get("conflict")]
        distance = min((self._square_distance(point, key) for key in occupied), default=math.inf)
        relocation = math.dist(point, failed_origin[:2]) if failed_origin is not None else None
        reason = ("SCAN_FAILED_ORIGIN_REQUIRES_RELOCATION" if relocation is not None and relocation < .12+arrival_tolerance-1e-9
                  else "SCAN_REQUIRES_SAFE_STAGING" if distance < required-1e-9
                  else "SCAN_REQUIRES_PEER_STAGING" if any(math.dist(point, peer) < clearance+drift+stop+arrival_tolerance-1e-9
                       for peer, clearance in self._peer_disks(actor))
                  else "OBSERVED_TURN_AND_STOP_RESERVES_CLEAR")
        return {"status": "clear" if reason == "OBSERVED_TURN_AND_STOP_RESERVES_CLEAR" else "blocked",
                "reason": reason, "source": "observed_occupied_squares_and_live_peer_disks",
                "map_revision": self.revision, "body_disk_radius_m": radius,
                "obstacle_reserve_m": self.config["peer_margin_m"], "maximum_xy_drift_m": drift,
                "declared_stopping_margin_m": stop, "arrival_tolerance_m": arrival_tolerance,
                "required_obstacle_clearance_m": required,
                "observed_obstacle_clearance_m": None if math.isinf(distance) else distance,
                "failed_origin_relocation_m": relocation, "minimum_failed_origin_relocation_m": .12,
                "body_envelope_source": "existing_declared_navigation_disk_not_whole_body_certification"}

    def scan_staging_candidate(self, actor, start_pose, now=None, *, failed_origin=None):
        """Find a short straight exit to a roomier observed turn position.

        Reuse the unmodified monotonic recovery contract, including its .6 m
        bound, .31 m raw clearance floor and fresh newly entered support. There
        is no turn, hidden coordinate, new free cell or emergency escape right.
        """
        if actor not in ("A", "B"):
            return None
        if self.scan_preparation(actor, start_pose, failed_origin=failed_origin)["status"] == "clear":
            return None
        if (len(start_pose) < 3 or isinstance(start_pose[2], bool)
                or not isinstance(start_pose[2], (int, float)) or not math.isfinite(start_pose[2])):
            return None
        start, heading = _xy(start_pose), (math.cos(start_pose[2]), math.sin(start_pose[2]))
        now = self.now if now is None else now
        for i in range(6, 31):
            length = i*.02
            for direction in (1, -1):
                end = [start[j]+direction*length*heading[j] for j in (0, 1)]
                preparation = self.scan_preparation(actor, end, failed_origin=failed_origin, arrival_tolerance=.06)
                if preparation["status"] != "clear":
                    continue
                check = self.recovery_check(actor, start_pose, end, now)
                if check["status"] != "clear":
                    continue
                # Any possible 40 mm drift outside the current body shadow
                # still needs measured support, not an absence of obstacles.
                entered = self._footprint_keys(end, self._radius(actor)+.04)-self._footprint_keys(start, self._radius(actor))
                support = [self.shared_grid.get(key, {}) for key in entered]
                supported = sum(row.get("state") == "free" and not row.get("conflict")
                    and (self.config["static_observed_support"] or -1e-9 <= now-row["time"] <= self.config["ttl"])
                    for row in support)
                if supported/max(1, len(entered)) < self.config["minimum_free_coverage"]:
                    continue
                key = self.cell_key(end)
                return {**check, "id": f"scan-staging:{actor}:{key[0]}:{key[1]}:{direction}", "xy": end,
                        "kind": "clearance_recovery", "purpose": "scan_staging", "score": 0., "gain": 0,
                        "frontier_cells": 0, "unknown_adjacent_cells": 0, "direction": direction,
                        "scan_preparation": preparation, "arrival_tolerance_m": .06,
                        "drift_support_coverage": supported/max(1, len(entered)),
                        "staging_margin_m": .12}
        return None

    def _line_keys(self, start, end):
        """Traverse every intersected grid interval, independently of length.

        Fixed-distance sampling can skip a thin cell interval near a grid
        corner.  Resampling a short prefix then produces a different diagonal
        and makes an admitted path fail its first execution check.  Integer
        grid traversal preserves crossing order for full lines and prefixes;
        simultaneous X/Y crossings retain the existing no-corner-cut rule in
        ``_line_clear``.  No occupancy/support evidence is added here.
        """
        start, end = _xy(start), _xy(end)
        x, y = self.cell_key(start)
        target = self.cell_key(end)
        keys = [(x, y)]
        dx, dy = end[0]-start[0], end[1]-start[1]
        sx = 1 if dx > 0 else -1 if dx < 0 else 0
        sy = 1 if dy > 0 else -1 if dy < 0 else 0
        tx = (((x+1 if sx > 0 else x)*self.resolution-start[0])/dx if sx else math.inf)
        ty = (((y+1 if sy > 0 else y)*self.resolution-start[1])/dy if sy else math.inf)
        dtx = self.resolution/abs(dx) if sx else math.inf
        dty = self.resolution/abs(dy) if sy else math.inf
        # Each step crosses at least one remaining cell boundary. Stop at the
        # floor-defined endpoint cell rather than stepping past a negative
        # direction endpoint that lies exactly on a grid boundary.
        while (x, y) != target:
            if x == target[0]:
                tx = math.inf
            if y == target[1]:
                ty = math.inf
            if math.isclose(tx, ty, rel_tol=0., abs_tol=1e-12):
                x, y = x+sx, y+sy
                tx, ty = tx+dtx, ty+dty
            elif tx < ty:
                x, tx = x+sx, tx+dtx
            else:
                y, ty = y+sy, ty+dty
            keys.append((x, y))
        return keys

    def continuous_clearance(self, actor, start, end, *, peer_clearance=True):
        """Check a measured segment against occupied square areas, not centers.

        The existing peer margin also reserves space for tracking/stopping at
        static obstacles. This check creates neither floor nor recovery rights.
        """
        from .observed_motion_guards import _point_segment, _segment_square
        start, end = _xy(start), _xy(end)
        radius = self._radius(actor)
        required = radius+self.config["peer_margin_m"]
        cache = getattr(self, "_continuous_geometry_cache", None)
        if cache is None or cache[0] != self.revision:
            cache = self._continuous_geometry_cache = (self.revision, {})
        segment = tuple(sorted((start, end)))
        signature = (required, segment)
        if signature not in cache[1]:
            # Only squares in this bounding band can violate the reserve.
            lower = [math.floor((min(start[i], end[i])-required)/self.resolution) for i in (0, 1)]
            upper = [math.floor((max(start[i], end[i])+required)/self.resolution) for i in (0, 1)]
            distance = math.inf
            for ix in range(lower[0], upper[0]+1):
                for iy in range(lower[1], upper[1]+1):
                    row = self.shared_grid.get((ix, iy), {})
                    if row.get("state") == "occupied" or row.get("conflict"):
                        distance = min(distance, _segment_square(start, end, (ix, iy), self.resolution))
            cache[1][signature] = distance
        distance = cache[1][signature]
        peer_blocked = (peer_clearance and any(_point_segment(center, start, end) < clearance-1e-9
                        for center, clearance in self._peer_disks(actor)))
        clear = distance >= required-1e-9 and not peer_blocked
        return {"status": "clear" if clear else "blocked",
                "reason": "CONTINUOUS_OBSERVED_SQUARE_AND_PEER_RESERVE" if clear else "OBSERVED_CONTINUOUS_FOOTPRINT_CLEARANCE_REQUIRED",
                "declared_disk_radius_m": radius, "tracking_reserve_m": self.config["peer_margin_m"],
                "required_obstacle_clearance_m": required,
                "nearby_observed_square_clearance_m": None if math.isinf(distance) else distance,
                "peer_blocked": bool(peer_blocked), "map_revision": self.revision}

    def _line_clear(self, start, end, allowed, actor=None, *, peer_clearance=True):
        keys = self._line_keys(start, end)
        if any(key not in allowed for key in keys):
            return False
        for a, b in zip(keys, keys[1:]):
            if a[0] != b[0] and a[1] != b[1]:
                if (a[0], b[1]) not in allowed or (b[0], a[1]) not in allowed:
                    return False
        return actor is None or self.continuous_clearance(actor, start, end, peer_clearance=peer_clearance)["status"] == "clear"

    def _planning_line_checker(self, actor, allowed, *, peer_clearance=True):
        """Reuse exact directed edge checks for identical geometry inputs.

        Frontier search and its candidate paths often examine the same edges.
        Keep only one current context per actor. This never caches sensor
        freshness, navigation authorization, or an executed motion command.
        """
        peers = self._peer_disks(actor) if peer_clearance else []
        signature = (self.revision, self.resolution, self._radius(actor),
            self.config["peer_margin_m"], peer_clearance,
            tuple((tuple(xy), radius) for xy, radius in peers), frozenset(allowed))
        if not hasattr(self, "_planning_line_cache"):
            self._planning_line_cache = {}
        previous = self._planning_line_cache.get(actor)
        if previous is None or previous[0] != signature:
            previous = self._planning_line_cache[actor] = (signature, {})
        memo = previous[1]
        allowed_cells = signature[-1]

        def check(start, end):
            # Preserve direction: boundary traversal is not approximated by
            # an undirected cell-center or rounded-position identity.
            key = (tuple(start), tuple(end))
            if key not in memo:
                clear = self._line_clear(start, end, allowed_cells, actor,
                                         peer_clearance=peer_clearance)
                if len(memo) >= 50000:
                    memo.clear()
                memo[key] = clear
            return memo[key]

        return check

    def _lead_in_clearance_preserved(self, actor, route, *, shortcut_end=None):
        """Retain an observed lead-in when a shortcut spends its wall margin.

        This bounded square-distance comparison only retains existing path
        points. It never authorizes motion or replaces support/peer checks.
        Distances are capped at a finite query band, not inferred as infinity
        from continuous_clearance's absence of a nearby violating square.
        """
        from .observed_motion_guards import _segment_square
        band = self._radius(actor)+self.config["peer_margin_m"]+self.resolution
        signature = self.revision, self.resolution, band
        cache = getattr(self, "_lead_in_clearance_cache", None)
        if cache is None or cache[0] != signature:
            cache = self._lead_in_clearance_cache = (signature, {})

        def clearance(a, b):
            a, b = _xy(a), _xy(b)
            key = tuple(sorted((a, b)))
            if key not in cache[1]:
                lower = [math.floor((min(a[i], b[i])-band)/self.resolution) for i in (0, 1)]
                upper = [math.floor((max(a[i], b[i])+band)/self.resolution) for i in (0, 1)]
                distance = band
                for ix in range(lower[0], upper[0]+1):
                    for iy in range(lower[1], upper[1]+1):
                        row = self.shared_grid.get((ix, iy), {})
                        if row.get("state") == "occupied" or row.get("conflict"):
                            distance = min(distance, _segment_square(a, b, (ix, iy), self.resolution))
                if len(cache[1]) >= 50000:
                    cache[1].clear()
                cache[1][key] = distance
            return cache[1][key]

        baseline = min(clearance(a, b) for a, b in zip(route, route[1:]))
        end = route[-1] if shortcut_end is None else shortcut_end
        return clearance(route[0], end) >= baseline-1e-9

    def plan_path(self, actor, start_xy, goal_xy, now=None, *, peer_clearance=True):
        start, goal = _xy(start_xy), _xy(goal_xy)
        allowed, blocked, free = self._planning_cells(actor, peer_clearance=peer_clearance)
        allowed, source = self._start_cells(actor, start, allowed, blocked, free, peer_clearance=peer_clearance)
        line_clear = self._planning_line_checker(actor, allowed, peer_clearance=peer_clearance)
        target = self.cell_key(goal)
        base = {"actor": actor, "map_revision": self.revision,
                "source": "observed_occupancy_only", "frame": "map"}
        if source not in allowed:
            return {**base, "status": "blocked", "path": [],
                    "reason": "CURRENT_FOOTPRINT_INTERSECTS_OBSTACLE_OR_PEER", "cost": None}
        if self.continuous_clearance(actor,start,start,peer_clearance=peer_clearance)["status"] != "clear":
            return {**base, "status": "blocked", "path": [],
                    "reason": "CURRENT_FOOTPRINT_LACKS_CONTINUOUS_TRACKING_RESERVE", "cost": None}
        if target not in allowed or target not in free:
            return {**base, "status": "blocked" if target in blocked else "unknown", "path": [],
                    "reason": "GOAL_NOT_OBSERVED_WITH_CLEARANCE", "cost": None}
        if self.continuous_clearance(actor,goal,goal,peer_clearance=peer_clearance)["status"] != "clear":
            return {**base, "status": "blocked", "path": [],
                    "reason": "GOAL_LACKS_CONTINUOUS_TRACKING_RESERVE", "cost": None}
        queue = [(math.dist(source, target), 0., source)]
        costs, parent = {source: 0.}, {}
        found = False
        while queue and len(costs) <= self.config["max_plan_cells"]:
            _, cost, node = heapq.heappop(queue)
            if cost > costs[node] + 1e-9:
                continue
            if node == target:
                found = True
                break
            for nxt, step in self._neighbors(node, allowed):
                a = start if node == source else self.cell_xy(node)
                b = goal if nxt == target else self.cell_xy(nxt)
                if not line_clear(a, b):
                    continue
                new = cost + step
                if new < costs.get(nxt, math.inf):
                    costs[nxt], parent[nxt] = new, node
                    heapq.heappush(queue, (new+math.dist(nxt, target), new, nxt))
        if not found:
            return {**base, "status": "unreachable", "path": [], "reason": "NO_KNOWN_FREE_PATH", "cost": None}
        keys = [target]
        while keys[-1] != source:
            keys.append(parent[keys[-1]])
        keys.reverse()
        points = [list(start), *[self.cell_xy(k) for k in keys[1:-1]], list(goal)]
        # Do not erase a short centering lead-in with a barely-clear tangent.
        path, index = [points[0]], 0
        while index < len(points)-1:
            end = len(points)-1
            while end > index+1 and (not line_clear(points[index], points[end])
                    or not self._lead_in_clearance_preserved(actor, points[index:end+1])):
                end -= 1
            if not line_clear(points[index], points[end]):
                return {**base, "status": "unreachable", "path": [],
                        "reason": "NO_CONTINUOUSLY_CLEAR_OBSERVED_PATH", "cost": None}
            path.append(points[end])
            index = end
        return {**base, "status": "clear", "path": path, "reason": "KNOWN_FREE_INFLATED_ASTAR",
                "cost": round(sum(math.dist(a,b) for a,b in zip(path,path[1:])), 5),
                "grid_path_cells": len(keys)}

    def navigation_check(self, actor, start_xy, end_xy, now=None, *, require_fresh=False):
        start, end = _xy(start_xy), _xy(end_xy)
        allowed, blocked, free = self._planning_cells(actor)
        allowed, _ = self._start_cells(actor, start, allowed, blocked, free)
        keys = self._line_keys(start, end)
        occupied = [key for key in keys if key in blocked]
        continuous = self.continuous_clearance(actor,start,end)
        status = "blocked" if occupied or continuous["status"] != "clear" else "clear" if self._line_clear(start, end, allowed) else "unknown"
        now = self.now if now is None else now
        static = self.config["static_observed_support"]
        heartbeat = self._carrier_heartbeat(actor, now)
        reason = "OBSERVED_INFLATED_CORRIDOR" if status == "clear" else "OCCUPIED_OR_UNOBSERVED_CORRIDOR"
        if continuous["status"] != "clear":
            reason = continuous["reason"]
        if require_fresh and status == "clear":
            outside = [k for k in keys if math.dist(self.cell_xy(k),start) > self._radius(actor)]
            if static:
                if any(k not in self.shared_grid or self.shared_grid[k]["state"] != "free"
                       or self.shared_grid[k].get("conflict") for k in outside):
                    status, reason = "unknown", "OCCUPIED_OR_UNOBSERVED_CORRIDOR"
                elif not heartbeat["fresh"]:
                    status, reason = "unknown", "OWN_CARRIER_SENSOR_HEARTBEAT_MISSING_OR_STALE"
            elif any(k not in self.shared_grid or now-self.shared_grid[k]["time"] > self.config["ttl"] for k in outside):
                status = "unknown"
                reason = "OCCUPIED_OR_UNOBSERVED_CORRIDOR"
        return {"status": status, "reason": reason,
                "continuous_clearance": continuous,
                "map_revision": self.revision, "require_fresh": require_fresh,
                "support_freshness_policy": "persistent_static_observed_support_with_own_carrier_heartbeat" if static else "per_cell_ttl",
                "carrier_sensor_heartbeat": heartbeat,
                "heartbeat_evidence_ids": [heartbeat["evidence_id"]] if heartbeat["evidence_id"] is not None else [],
                "evidence_ids": sorted({self.shared_grid[k]["evidence_id"] for k in keys if k in self.shared_grid})}

    def frontiers(self, actor, start_xy, now=None, excluded=(), *, limit=12, peer_clearance=True):
        """Return reachable observation goals, optionally ignoring live peers.

        Normal assignment keeps peer clearance enabled. Completion audits must
        use ``peer_clearance=False`` and no caller exclusions: another robot
        temporarily blocking a corridor is not evidence of map completeness.
        """
        start = _xy(start_xy)
        allowed, blocked, free = self._planning_cells(actor, peer_clearance=peer_clearance)
        walkable, source = self._start_cells(actor, start, allowed, blocked, free,
                                             peer_clearance=peer_clearance)
        line_clear = self._planning_line_checker(actor, walkable, peer_clearance=peer_clearance)
        if source not in walkable:
            return []
        reachable, distance = {source}, {source: 0.}
        queue = [(0., source)]
        while queue and len(reachable) <= self.config["max_plan_cells"]:
            cost, key = heapq.heappop(queue)
            if cost > distance[key] + 1e-9:
                continue
            for nxt, step in self._neighbors(key, walkable):
                a = start if key == source else self.cell_xy(key)
                if not line_clear(a, self.cell_xy(nxt)):
                    continue
                new = cost+step
                if new < distance.get(nxt, math.inf):
                    distance[nxt] = new
                    reachable.add(nxt)
                    heapq.heappush(queue,(new,nxt))
        boundary = {key for key in free if any((key[0]+dx,key[1]+dy) not in self.shared_grid
                    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))}
        remaining = set(boundary)
        clusters = []
        span = max(1, int(self.config["frontier_cluster_span_m"] / self.resolution))
        while remaining:
            seed = min(remaining)
            cluster, todo = {seed}, deque([seed])
            remaining.remove(seed)
            while todo:
                key = todo.popleft()
                for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                    nxt = key[0]+dx,key[1]+dy
                    if nxt in remaining and max(abs(nxt[0]-seed[0]),abs(nxt[1]-seed[1])) <= span:
                        remaining.remove(nxt);cluster.add(nxt);todo.append(nxt)
            if len(cluster) >= self.config["frontier_min_cells"]:
                clusters.append(cluster)
        excluded_ids, excluded_xy = set(), []
        for value in excluded:
            if isinstance(value,str):
                excluded_ids.add(value)
            elif isinstance(value,dict) and value.get("xy") is not None:
                excluded_xy.append(_xy(value["xy"]))
            elif isinstance(value,(tuple,list)):
                excluded_xy.append(_xy(value))
        candidates = []
        for cluster in clusters:
            center = [sum(self.cell_xy(k)[axis] for k in cluster)/len(cluster) for axis in (0,1)]
            identifier = "frontier:"+":".join(map(str,self.cell_key(center)))
            if identifier in excluded_ids:
                continue
            staging = {key for key in reachable.intersection(allowed)
                       if math.dist(self.cell_xy(key),start) >= self.config["frontier_min_travel_m"]
                       and not any(math.dist(self.cell_xy(key),xy) < self.config["frontier_exclusion_m"] for xy in excluded_xy)}
            choices = [key for key in staging
                       if math.dist(self.cell_xy(key),center) <= self.config["frontier_goal_standoff_m"]+self._radius(actor)]
            anchor_source = "observed_frontier_cluster_centroid"
            if not choices:
                # Raw boundary connectivity can include floor on the far side
                # of an unobserved or footprint-blocked gap. Its centroid must
                # not hide a reachable part of that same observed boundary.
                # Only normally allowed, reachable frontier cells qualify;
                # no unknown support or obstacle exemption is introduced.
                choices = list(staging.intersection(cluster))
                anchor_source = "reachable_observed_frontier_fragment"
            if not choices:
                continue
            key = min(choices,key=lambda k:(math.dist(self.cell_xy(k),center),distance[k],k))
            xy = self.cell_xy(key)
            # Gain counts currently unknown cells adjacent to this observed
            # frontier, not hidden area or a promise about what lies beyond.
            unknown = {(k[0]+dx,k[1]+dy) for k in cluster for dx,dy in ((1,0),(-1,0),(0,1),(0,-1))
                       if (k[0]+dx,k[1]+dy) not in self.shared_grid}
            cost = distance[key]*self.resolution
            candidates.append({"id": identifier, "xy": xy, "frontier_xy": center,
                               "goal_anchor_xy": xy if anchor_source == "reachable_observed_frontier_fragment" else center,
                               "goal_anchor_source": anchor_source,
                               "reachable_frontier_cells": len(cluster.intersection(reachable,allowed)),
                               "yaw": math.atan2(center[1]-xy[1],center[0]-xy[0]),
                               "frontier_cells": len(cluster), "unknown_adjacent_cells":len(unknown),
                               "gain": len(unknown), "cost":round(cost,5),
                               "score":round(len(unknown)/(1+cost),5), "map_revision":self.revision,
                               "source":"observed_free_unknown_boundary", "actor":actor})
        # Multiple clusters can retreat onto the same known-free staging cell.
        selected = []
        for candidate in sorted(candidates,key=lambda c:(-c["score"],c["cost"],c["id"])):
            if any(math.dist(candidate["xy"],old["xy"]) < self.config["frontier_exclusion_m"] for old in selected):
                continue
            path = self.plan_path(actor,start,candidate["xy"],now,peer_clearance=peer_clearance)
            if path["status"] != "clear":
                continue
            selected.append({**candidate,"path":path["path"]})
            if len(selected) >= limit:
                break
        return selected
