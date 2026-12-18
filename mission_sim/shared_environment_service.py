"""Queries over an already published, role-visible environment observation.

This is an adapter, not another world model. It retains references to the host's
frozen view, selects only published fields, and copies only the requested public
record. It never opens files, calls perception, or refreshes runtime state.
"""
from __future__ import annotations

from collections.abc import Mapping
import itertools
import math

from .semantic_scene_graph import build_semantic_map, semantic_map_index, semantic_subgraph


KINDS = ("map", "elevation", "support_surface", "terrain", "object", "place",
         "evidence", "observation_need", "topology", "skill_feedback", "semantic_map",
         "region", "portal", "semantic_object", "affordance", "structure")
_SINGLETONS = ("map", "elevation", "topology", "skill_feedback", "semantic_map")
_COLLECTIONS = {"support_surface": "support_surfaces", "terrain": "terrain_candidates",
                "object": "objects", "place": "places", "observation_need": "observation_needs",
                "region": "regions", "portal": "portals", "semantic_object": "semantic_objects",
                "affordance": "affordances", "structure": "structural_layers"}
_DENSE_FIELDS = frozenset(("_configuration_service", "grid_cells", "shared_grid", "dense_grid", "grid",
    "cells", "data", "points", "points_map", "world_points", "world_points_map_m", "pointcloud",
    "point_cloud", "raw_points", "raw_samples", "pixel_samples", "rgb", "depth", "image",
    "image_bytes", "image_url", "image_path"))


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _pairs(value):
    if isinstance(value, Mapping):
        return value.items()
    if isinstance(value, (list, tuple)):
        return ((row.get("id", str(index)), row) for index, row in enumerate(value) if isinstance(row, Mapping))
    return iter(())


def _project(value):
    """Bound a selected record without ever copying dense sensor containers."""
    omitted = []
    remaining = [512]

    def visit(item, path="", depth=0):
        remaining[0] -= 1
        if remaining[0] < 0 or depth > 7:
            omitted.append(path or "record")
            return None
        if isinstance(item, Mapping):
            result = {}
            for index, (key, child) in enumerate(item.items()):
                key = str(key)
                location = path + "." + key if path else key
                if key in _DENSE_FIELDS or key.endswith("_path") or key.startswith("_"):
                    omitted.append(location)
                    continue
                if index >= 48:
                    omitted.append((path or "record") + ".additional_fields")
                    break
                result[key] = visit(child, location, depth + 1)
            return result
        if isinstance(item, (list, tuple)):
            if len(item) > 16:
                omitted.append((path or "record") + ".additional_items")
            return [visit(child, path, depth + 1) for child in item[:16]]
        if item is None or isinstance(item, (bool, int)):
            return item
        if isinstance(item, float):
            return item if math.isfinite(item) else None
        if isinstance(item, str):
            if len(item) > 512:
                omitted.append(path)
            return item[:512]
        omitted.append(path or "unsupported_record_value")
        return None

    return visit(value), list(dict.fromkeys(omitted))[:16]


class SharedEnvironmentService:
    """A small manifest and bounded per-record queries from published snapshots.

    ``view`` is the role's frozen perception view, not the outer simulator
    observation. ``mission`` is optional shared runtime telemetry. A narrower
    worker view is never replaced with the coordinator's environment or evidence.
    The caller owns snapshot immutability; this adapter never mutates its input.
    """

    def __init__(self, role, view, mission=None):
        self.role = role
        self._view = _mapping(view)
        self._mission = _mapping(mission)

    def _shared(self):
        if "shared_environment" in self._view:
            return _mapping(self._view["shared_environment"])
        return _mapping(self._mission.get("shared_environment")) if self.role == "coordinator" else {}

    def _exploration(self):
        if "exploration" in self._view:
            return _mapping(self._view["exploration"])
        return _mapping(self._mission.get("exploration")) if self.role == "coordinator" else {}

    def _collection(self, kind):
        shared = self._shared()
        if kind == "evidence":
            return self._view.get("evidence", shared.get("evidence", {}))
        name = _COLLECTIONS[kind]
        if kind == "object" and name not in shared:
            return self._view.get("entities", {})
        return shared.get(name, {})

    def _singleton(self, kind):
        shared, exploration = self._shared(), self._exploration()
        if kind == "semantic_map":
            return shared.get("semantic_map") or build_semantic_map(
                {"shared_environment": shared}, self._mission)
        if kind == "map":
            return exploration.get("shared_map", exploration.get("map", shared.get("map", {})))
        if kind == "elevation":
            return shared.get("elevation", self._view.get("elevation", {}))
        if kind == "topology":
            return self._view.get("topology_snapshot", self._mission.get("topology_snapshot", {}))
        if "skill_feedback" in self._view:
            return self._view["skill_feedback"]
        visible = lambda row: self.role == "coordinator" or row.get("actor") == self.role
        feedback = {"active_jobs": [row for row in self._mission.get("active_jobs", [])
                                    if isinstance(row, Mapping) and visible(row)],
                    "recent_results": [row for row in self._mission.get("recent_results", [])
                                       if isinstance(row, Mapping) and visible(row)][-8:]}
        navigation = self._view.get("navigation_execution", self._mission.get("navigation_execution"))
        if isinstance(navigation, Mapping):
            # Global execution limits are shared; per-actor feedback stays scoped.
            feedback["navigation_execution"] = {key: value for key, value in navigation.items()
                                                if key not in ("latest", "active_jobs")}
            feedback["navigation_execution"]["latest"] = {actor: row for actor, row in
                _mapping(navigation.get("latest")).items() if self.role == "coordinator" or actor == self.role}
            feedback["navigation_execution"]["active_jobs"] = [row for row in navigation.get("active_jobs", [])
                if isinstance(row, Mapping) and visible(row)]
        flexible = self._view.get("flexible_topology", self._mission.get("flexible_topology", {}))
        protocol = _mapping(_mapping(flexible).get("research_protocol"))
        corridor = _mapping(protocol.get("corridor"))
        need = corridor.get("observation_need")
        if (protocol.get("phase") == "upper_route_assessment" and isinstance(need, Mapping)
                and self.role in ("coordinator", "AB")):
            # Project the executor's unmet prerequisite; periodic sensor frames
            # alone need not yield a feasible observation or motion action.
            scans = _mapping(self._exploration().get("scan_actions"))
            feedback["blocked_actions"] = [{"actor": "AB", "skill": "navigate",
                "reason": need.get("reason", "OBSERVATION_PREREQUISITE_UNKNOWN"),
                "precondition_status": need.get("status", "unknown"),
                "observation_need": dict(need), "map_revision": corridor.get("map_revision"),
                "observation_action_available": _mapping(scans.get("AB")).get("enabled") is True,
                "motion_offer_available": any(_mapping(corridor.get(key)).get("enabled") is True
                                               for key in ("advance_offer", "retreat_offer")),
                "recovery_required": "feasible_observation_or_changed_start_condition",
                "physical_impossibility_claim": False}]
        return feedback if any(feedback.values()) else {}

    def version(self):
        shared = self._shared()
        topology = _mapping(self._singleton("topology"))
        return {"epoch": self._mission.get("epoch", topology.get("morphology_epoch",
                    _mapping(self._view.get("self")).get("sensor_epoch"))),
                "environment_revision": shared.get("revision"),
                "map_revision": _mapping(self._singleton("map")).get("revision"),
                "topology_revision": topology.get("topology_revision", topology.get("revision")),
                "authority_generation": self._mission.get("authority_generation",
                    _mapping(self._mission.get("authority")).get("generation", topology.get("authority_generation")))}

    def _context(self):
        shared = self._shared()
        return {"role": self.role, "execution": "READ_ONLY", "new_observation": False,
                "execution_authorized": False, "snapshot_revision": shared.get("revision"),
                "version": self.version(), "snapshot_time": self._mission.get("time", shared.get("time")),
                "note": "Frozen published evidence; a query does not observe, update a claim or grant motion."}

    def _source(self, kind):
        shared = "view.shared_environment" if "shared_environment" in self._view else "mission.shared_environment"
        if kind == "evidence":
            return "view.evidence" if "evidence" in self._view else shared + ".evidence"
        if kind == "object" and "objects" not in self._shared():
            return "view.entities"
        if kind in _COLLECTIONS:
            return shared + "." + _COLLECTIONS[kind]
        if kind == "map":
            exploration = self._exploration()
            if "shared_map" in exploration or "map" in exploration:
                suffix = ".shared_map" if "shared_map" in exploration else ".map"
                return ("view.exploration" if "exploration" in self._view else "mission.exploration") + suffix
            return shared + ".map"
        if kind == "elevation":
            return shared + ".elevation" if "elevation" in self._shared() else "view.elevation"
        if kind == "topology":
            return "view.topology_snapshot" if "topology_snapshot" in self._view else "mission.topology_snapshot"
        return "view.skill_feedback" if "skill_feedback" in self._view else "mission.runtime_skill_feedback"

    def manifest(self):
        if self.role not in ("coordinator", "A", "B", "AB"):
            return {"ok": False, "reason": "UNKNOWN_ROLE", "execution": "READ_ONLY"}
        categories = {}
        for kind in KINDS:
            if kind in _SINGLETONS:
                available = bool(self._singleton(kind))
                identifiers, count = (["current"], 1) if available else ([], 0)
            else:
                rows = self._collection(kind)
                identifiers = [str(identifier) for identifier, _ in itertools.islice(_pairs(rows), 6)]
                count = len(rows) if isinstance(rows, (Mapping, list, tuple)) else 0
            categories[kind] = {"status": "published" if count else "unknown", "count": count,
                "ids": identifiers, "index_truncated": count > len(identifiers),
                "query": "query_environment_item(kind='" + kind + "',id='<listed id or current>')"}
        return {"ok": True, **self._context(), "id": "environment:manifest", "schema_version": 1, "categories": categories,
            "semantic_map": semantic_map_index(self._singleton("semantic_map")),
            "semantic_scope": {"objects": "published_visual_identity_or_category_hypotheses",
                "open_vocabulary_semantics": self._shared().get("semantic_memory", {}).get("frontend", {}).get("open_vocabulary", "not_connected"),
                "regions": "observed_geometric_hypotheses_not_completed_rooms", "unseen_objects_and_rooms": "unknown",
                "category_is_traversability": False},
            "geometry_scope": "observed_partial_2.5D_and_declared_ideal_common_map_pose_not_SLAM",
            "unknowns": list(self._shared().get("unknowns", []))[:8],
            "detail_access": "query_environment_item; legacy query_shared_environment remains available",
            "dense_sensor_payloads_included": False}

    def query(self, kind, identifier="current"):
        context = {"ok": True, "kind": kind, "id": identifier, **self._context()}
        if self.role not in ("coordinator", "A", "B", "AB"):
            return {**context, "ok": False, "status": "unknown", "reason": "UNKNOWN_ROLE"}
        if kind not in KINDS:
            return {**context, "ok": False, "status": "unknown", "reason": "UNKNOWN_ENVIRONMENT_KIND"}
        if kind == "semantic_map":
            item = semantic_subgraph(self._singleton(kind), identifier)
            return ({**context, "status": "unknown", "reason": "NODE_NOT_IN_PUBLISHED_PARTIAL_GRAPH"}
                    if item is None else {**context, "status": "published_partial_graph", "item": item,
                                          "omitted_fields": [], "execution_authorized": False})
        row = (self._singleton(kind) if identifier in ("current", kind + ":current") else None) if kind in _SINGLETONS else next(
            (record for key, record in _pairs(self._collection(kind)) if str(key) == identifier), None)
        if not isinstance(row, Mapping) or not row:
            return {**context, "status": "unknown", "reason": "NO_PUBLISHED_SHARED_ENVIRONMENT_ENTRY"}
        item, omitted = _project(row)
        status = row.get("status", "conflict" if row.get("conflict") else "stale" if row.get("stale") else "recorded")
        observed_at = next((row[key] for key in ("time", "observed_at", "last_seen", "updated_at", "timestamp") if key in row), None)
        if observed_at is None:
            observed_at = _mapping(row.get("latest_viewpoint")).get("time")
        frame = row.get("frame", "map" if any(key in row for key in ("observed_position_map_m", "centroid_map_m", "xy", "pose")) else "unknown")
        item.setdefault("id", identifier if kind not in _SINGLETONS else kind + ":current")
        item.setdefault("frame", frame)
        item.setdefault("time", observed_at)
        item.setdefault("epoch", row.get("epoch", context["version"]["epoch"]))
        item["version"] = context["version"].copy()
        item["provenance"] = {**_mapping(item.get("provenance")), "adapter_source": self._source(kind),
            "role": self.role, "evidence_ids": item.get("evidence_ids", []),
            "record_time_known": observed_at is not None, "epoch_is_snapshot_context": "epoch" not in row}
        item["quality"] = {**_mapping(item.get("quality")), "status": status,
            "unknowns": item.get("unknowns", item.get("missing_fields", [])),
            "measurement_quality": "published" if row.get("quality") or row.get("confidence") else "unknown",
            "confidence_meaning": "published_quality_gates_or_unknown_not_calibrated_probability"}
        if kind in ("terrain", "support_surface", "elevation", "map"):
            item.setdefault("traversability", "unknown")
            item["execution_authorized"] = False
        return {**context, "status": status, "item": item, "omitted_fields": omitted}
