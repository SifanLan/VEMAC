"""Bounded memory of exact robot acquisition poses, independent of frontiers.

A remembered place is historical evidence of a visit, never a statement that
the place or the route is currently clear. Current navigation still needs the
ordinary observed-map, peer, support-height and execution guards.
"""
from __future__ import annotations

import copy
import math


class VisitedObservationPlaces:
    def __init__(self, *, per_actor_limit=64, spacing_m=.10):
        self.per_actor_limit = per_actor_limit
        self.spacing_m = spacing_m
        self.records = {}
        self.counter = 0

    def remember(self, frame, *, now, epoch, ttl, protected=(), historical_citation=False):
        """Sample a real SAME-frame pose while its acquisition is still fresh.

        Spatial suppression keeps the retained exact anchor unchanged. It does
        not average poses, refresh an old evidence timestamp or infer identity.
        """
        actor = frame.get("actor")
        stamp, pose = frame.get("time"), frame.get("pose")
        finite = lambda value: (isinstance(value, (int, float)) and not isinstance(value, bool)
                                and math.isfinite(value))
        if (actor not in ("A", "B") or frame.get("carrier", actor) != actor
                or frame.get("frame", "map") != "map" or frame.get("epoch") != epoch
                or not isinstance(frame.get("id"), str) or not frame["id"]
                or not finite(stamp) or not (0 <= now-stamp <= ttl if not historical_citation else
                    frame.get("historical_import") is True and bool(frame.get("source_evidence_id")) and stamp <= now)
                or not isinstance(pose, (list, tuple)) or len(pose) < 3
                or not all(finite(value) for value in pose[:3])):
            return None, []
        own = [row for row in self.records.values() if row["source_actor"] == actor]
        if any(math.dist(pose[:2], row["pose"][:2]) < self.spacing_m for row in own):
            return None, []
        removed = []
        if len(own) >= self.per_actor_limit:
            expendable = sorted((row for row in own if row["goal_id"] not in protected),
                                key=lambda row: (row["time"], row["goal_id"]))
            if not expendable:
                return None, []
            key = expendable[0]["goal_id"]
            del self.records[key]
            removed.append(key)
        self.counter += 1
        identifier = f"visited_observation_place:{actor}:e{epoch}:{self.counter:05d}"
        row = {"id": identifier, "goal_id": identifier, "source_actor": actor,
               "carrier": actor, "epoch": epoch, "frame": "map", "time": float(stamp),
               "pose": list(map(float, pose[:3])), "xy": list(map(float, pose[:2])),
               "evidence_ids": [frame["id"]], "kind": "real_visited_observation_place",
               "real_visited": True, "hypothesis": False, "semantic_label": "unknown",
               "source": "same_frame_actual_independent_robot_acquisition_pose",
               "scope": "historical_visit_not_current_free_space_or_route_authority",
               "execution_authorized": False}
        if historical_citation:
            row["restored_historical_citation"]=True
            row["source_evidence_id"]=frame["source_evidence_id"]
        self.records[identifier] = row
        return copy.deepcopy(row), removed

    def snapshot(self):
        return {"places": copy.deepcopy(self.records), "count": len(self.records),
                "per_actor_limit": self.per_actor_limit, "sampling_spacing_m": self.spacing_m,
                "topology_changes_retire_authority_not_historical_places":True,
                "scope": "exact_historical_acquisition_anchors; current_route_rechecked_separately"}
