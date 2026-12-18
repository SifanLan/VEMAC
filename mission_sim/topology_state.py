"""Deterministic, detached topology snapshots projected from runtime authority.

Physical connectivity is acknowledged backend state, not a connector estimator.
Logical AB represents the same two persistent modules, not another robot.
"""
from __future__ import annotations

import copy
import json


class TopologyState:
    def __init__(self, physical_mode="SPLIT"):
        self.physical_mode = physical_mode
        self.physical_confirmed_at = 0.0
        self.physical_state_current = True
        self.transition = None
        self.revision = 0
        self._last = None

    def begin(self, job, now):
        self.transition = {"transaction_id": f"transition:{job['command_id']}",
                           "command_id": job["command_id"], "job_id": job["id"],
                           "from": self.physical_mode,
                           "to": "COMBINED" if job["skill"] == "dock" else "SPLIT",
                           "phase": "QUIESCING", "requested_at": now,
                           "last_verified_physical_state": self.physical_mode}
        job["transaction_id"] = self.transition["transaction_id"]

    def requested(self):
        if self.transition:
            self.transition["phase"] = "PHYSICAL_CHANGE"

    def confirmed(self, mode, now):
        self.physical_mode = mode
        self.physical_state_current = True
        self.physical_confirmed_at = now
        if self.transition:
            self.transition.update(phase="VERIFYING_SEPARATION" if mode == "SPLIT" else "VERIFIED",
                                   last_verified_physical_state=mode, confirmed_at=now)

    def finish(self, status, now, *, physical_uncertain=False):
        if physical_uncertain:
            self.physical_state_current = False
        if self.transition:
            changed = self.transition["from"] != self.physical_mode
            self.transition.update(phase="COMMITTED" if status == "SUCCEEDED" else
                                   "RECOVERY_REQUIRED" if changed or physical_uncertain else "ABORTED",
                                   completed_at=now)

    def snapshot(self, *, mode, epoch, authority, tasks, fatal_error=None):
        ordinary = mode in ("SPLIT", "COMBINED") and not fatal_error and self.physical_state_current
        active = (["AB"] if mode == "COMBINED" else ["A", "B"]) if ordinary else []
        bindings = {actor: {"module_ids": ["A", "B"] if actor == "AB" else [actor],
                            "adapter_actor": actor, "ordinary_execution_enabled": actor in active}
                    for actor in ("A", "B", "AB")}
        relation = [{"kind": "execution_grant", **row} for row in authority["active_grants"]]
        relation += [{"kind": "task_status", "task_id": task["id"], "status": task["status"],
                      "completed_by": task.get("completed_by")} for task in tasks]
        snapshot = {
            "morphology_epoch": epoch, "authority_generation": authority["generation"],
            "physical_mode": self.physical_mode, "physical_state_current": self.physical_state_current,
            "mission_mode": mode,
            "physical_edges": [{"modules": ["A", "B"],
                "connector_state": ("connected" if self.physical_mode == "COMBINED" else "disconnected")
                                   if self.physical_state_current else "unknown",
                "measured_at": self.physical_confirmed_at,
                "source": "acknowledged_abstract_backend_not_connector_estimation"}],
            "communication_edges": [{"sender": actor, "recipient": "coordinator", "availability": "available",
                                     "transport": "ideal_in_process"} for actor in ("A", "B", "AB")],
            "functional_relations": relation,
            "coalitions": ({"AB": ["A", "B"]} if self.physical_mode == "COMBINED" else {"A": ["A"], "B": ["B"]})
                          if self.physical_state_current else {},
            "actor_bindings": bindings, "active_workers": active,
            "transition": copy.deepcopy(self.transition),
            "source": "runtime_authority_projection", "read_only": True}
        fingerprint = json.dumps(snapshot, sort_keys=True, allow_nan=False)
        if fingerprint != self._last:
            self.revision += 1
            self._last = fingerprint
        snapshot["revision"] = self.revision
        snapshot["topology_revision"] = self.revision
        return copy.deepcopy(snapshot)
