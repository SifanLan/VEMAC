"""Persistent assembly choreography over the existing measured skill executor.

The workflow owns a task-level intent, not a second velocity/resource grant.
Every moving child goes through dispatch and the ordinary execution ledger.
Sites and paths are selected from current observed support; no trajectory or
successful model transition is manufactured by this module.
"""
from __future__ import annotations

import copy
import math


class ReconfigurationWorkflowMixin:
    def _assembly_active(self):
        row = getattr(self, "_assembly_workflow", None)
        return bool(row and row["status"] == "RUNNING")

    def _assembly_snapshot(self):
        if self._assembly_workflow is None:
            return None
        row = self._assembly_workflow
        public = {key: copy.deepcopy(row[key]) for key in (
            "id", "skill", "actor", "status", "phase", "command_id", "started",
            "deadline", "initial_epoch", "site_node", "blocker", "children", "result")}
        public["resources_intended"] = ["A", "B"] if self._assembly_active() else []
        public["execution"] = "existing_dispatch_and_measured_child_skills"
        public["fixed_sequence"] = ["plan_observed_site", "navigate_staging", "dock_and_confirm"]
        public["active_children"] = [
            {"id": job["id"], "skill": job["skill"], "actor": job["actor"],
             "phase": job.get("phase"), "progress": job.get("progress", 0.)}
            for job in self.jobs.values() if job.get("reconfiguration_workflow_id") == row["id"]]
        return public

    def _assembly_offer(self, dock_offer):
        row = self._assembly_workflow
        offer = {"enabled": False,
                 "command": {"skill": "assemble", "actor": "team", "expected_epoch": self.epoch},
                 "semantics": "one_request_automatically_plans_navigates_and_physically_docks"}
        if self._assembly_active():
            offer.update(reason="ASSEMBLY_WORKFLOW_RUNNING", workflow_id=row["id"],
                cancel_command={"skill": "cancel", "actor": "team", "job_id": row["id"],
                                "expected_epoch": self.epoch})
        elif self.fatal_error or self._pending_transition:
            offer["reason"] = "EPISODE_ABORTED_UNSAFE_STATE" if self.fatal_error else "TRANSITION_CONFIRMATION_PENDING"
        elif self.mode != "SPLIT" or self.jobs:
            offer["reason"] = "REQUIRES_IDLE_SPLIT_TEAM"
        else:
            ready = bool(dock_offer.get("enabled") or dock_offer.get("request_enabled")
                         or dock_offer.get("reason") == "REACH_OBSERVED_STAGING_POSES")
            offer.update(enabled=ready, reason="FIXED_ASSEMBLY_SEQUENCE_AVAILABLE" if ready else dock_offer.get("reason"))
        return offer

    def _start_assembly_workflow(self, command):
        if command.get("actor") != "team":
            return self._reject(command, "ASSEMBLY_REQUIRES_TEAM")
        if command.get("issuer", "coordinator") != "coordinator":
            return self._reject(command, "ROLE_NOT_AUTHORIZED_FOR_TEAM_ACTION")
        if self.fatal_error or self._pending_transition:
            return self._reject(command, "EPISODE_ABORTED_UNSAFE_STATE" if self.fatal_error else "TRANSITION_CONFIRMATION_PENDING")
        if self.mode != "SPLIT" or self.jobs or self._assembly_active():
            return self._reject(command, "ASSEMBLY_REQUIRES_IDLE_SPLIT_TEAM")
        duration = command.get("timeout", 3. * self.parameters["skill_timeout"])
        ttl = command.get("authority_ttl_s", duration)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in (duration, ttl)):
            return self._reject(command, "INVALID_TIMEOUT")
        offer = self._assembly_offer(self._rendezvous())
        if not offer["enabled"]:
            return self._reject(command, offer["reason"])
        self._assembly_sequence += 1
        identifier = f"assembly_{self._assembly_sequence:04d}"
        self._assembly_workflow = {
            "id": identifier, "skill": "assemble", "actor": "team", "status": "RUNNING",
            "phase": "planning", "command_id": command.get("command_id"),
            "command": copy.deepcopy(command), "started": self.time,
            "deadline": self.time + min(duration, ttl), "initial_epoch": self.epoch,
            "generation": self.authority_generation, "site_node": None,
            "children": [], "blocker": None, "result": None,
            "event_cursor": len(self.events), "next_tick": self.time}
        self._emit("reconfiguration_workflow_started", workflow=self._assembly_snapshot(),
                   decision_id=command.get("decision_id"))
        return {"accepted": True, "reason": "ASSEMBLY_WORKFLOW_STARTED",
                "job_id": identifier, "workflow_id": identifier}

    def _assembly_child(self, skill, actor, **fields):
        row = self._assembly_workflow
        command = {"skill": skill, "actor": actor, "expected_epoch": self.epoch,
                   "expected_authority_generation": self.authority_generation,
                   "command_id": self.execution_ledger.next_command_id(),
                   "issuer": "coordinator", **fields}
        if row["command"].get("decision_id") is not None:
            command["decision_id"] = row["command"]["decision_id"]
        # This flag is in-process executor scope, never a model-supplied field.
        self._assembly_dispatching = True
        try:
            result = self.dispatch(command)
        finally:
            self._assembly_dispatching = False
        if skill != "cancel":
            child = {"skill": skill, "actor": actor, "target": fields.get("target"),
                     "command_id": command["command_id"], "job_id": result.get("job_id"),
                     "started": self.time, "status": "RUNNING" if result.get("job_id") else
                         "SUCCEEDED" if result.get("accepted") else "REJECTED", "reason": result.get("reason")}
            row["children"].append(child)
            if result.get("job_id") in self.jobs:
                self.jobs[result["job_id"]]["reconfiguration_workflow_id"] = row["id"]
            self._emit("reconfiguration_workflow_step", workflow_id=row["id"], **copy.deepcopy(child))
        return result

    def _complete_assembly_workflow(self, status, reason):
        row = self._assembly_workflow
        row.update(status=status, phase="complete" if status == "SUCCEEDED" else "stopped", blocker=None)
        result = {"status": status, "reason": reason, "job_id": row["id"],
                  "workflow_id": row["id"], "command_id": row["command_id"],
                  "time": self.time, "epoch": self.epoch}
        row["result"] = copy.deepcopy(result)
        record = self.execution_ledger.commands.get(row["command_id"])
        if record is not None:
            record["completion"] = copy.deepcopy(result)
        self._recent.append(self._emit("skill_result", **result, skill="assemble", actor="team",
            decision_id=row["command"].get("decision_id"), duration=round(self.time-row["started"], 6),
            completion_source="actual_child_results_and_confirmed_topology"))

    def _stop_assembly_workflow(self, status, reason):
        row = self._assembly_workflow
        row.update(phase="stopping", terminal_status=status, terminal_reason=reason, blocker=reason)
        # Preserve dock's existing rollback/posture cleanup and pending backend
        # confirmation. A parent never forcibly drops a moving child's grant.
        if not self._pending_transition:
            for child in row["children"]:
                if child.get("job_id") in self.jobs:
                    self._assembly_child("cancel", "team", job_id=child["job_id"])
        if not any(child.get("job_id") in self.jobs for child in row["children"]):
            self._complete_assembly_workflow(status, reason)

    def _advance_assembly_workflow(self):
        if not self._assembly_active():
            return
        row = self._assembly_workflow
        # Read actual terminal events once, not predictions or submitted jobs.
        events = self.events[row["event_cursor"]:]
        row["event_cursor"] = len(self.events)
        failure = None
        for event in events:
            if event.get("type") != "skill_result":
                continue
            for child in row["children"]:
                if child.get("job_id") is not None and child["job_id"] == event.get("job_id"):
                    child.update(status=event["status"], reason=event["reason"], finished=event["time"])
                    if child["status"] != "SUCCEEDED":
                        failure = f"{child['skill']}:{child['actor']}:{child['reason']}"
        if row["phase"] == "stopping":
            if self.time >= row["next_tick"]:
                row["next_tick"] = self.time + 1.
                self._stop_assembly_workflow(row["terminal_status"], row["terminal_reason"])
            return
        if failure or self.fatal_error:
            self._stop_assembly_workflow("FAILED", failure or self.fatal_error)
            return
        dock_children = [child for child in row["children"] if child["skill"] == "dock"]
        if dock_children:
            child = dock_children[-1]
            if child["status"] == "SUCCEEDED":
                if self.mode == "COMBINED" and self.robots["AB"]["active"]:
                    self._complete_assembly_workflow("SUCCEEDED", "ASSEMBLED_FROM_MEASURED_DOCK_AND_BACKEND_CONFIRMATION")
                else:
                    self._stop_assembly_workflow("FAILED", "DOCK_RESULT_WITHOUT_CONFIRMED_COMBINED_TOPOLOGY")
            # The dock transaction owns legitimate epoch/generation changes.
            # Its existing ledger checks still reject external revocation.
            elif self.time >= row["deadline"]:
                self._stop_assembly_workflow("TIMEOUT", "ASSEMBLY_WORKFLOW_TIMEOUT")
            return
        if self.epoch != row["initial_epoch"] or self.authority_generation != row["generation"]:
            self._stop_assembly_workflow("FAILED", "ASSEMBLY_WORKFLOW_AUTHORITY_CHANGED")
            return
        if self.time >= row["deadline"]:
            self._stop_assembly_workflow("TIMEOUT", "ASSEMBLY_WORKFLOW_TIMEOUT")
            return
        if self.time < row["next_tick"]:
            return
        row["next_tick"] = self.time + 1.
        if row["phase"] == "planning":
            offer = self._rendezvous()
            if self._current_rendezvous_site() is None or offer.get("request_enabled"):
                result = self._assembly_child("plan_rendezvous", "team")
                if not result.get("accepted"):
                    self._stop_assembly_workflow("FAILED", result["reason"])
                    return
            site = self._current_rendezvous_site()
            row.update(phase="staging_navigation", site_node=site["node"])
        if self._current_rendezvous_site() is None:
            self._stop_assembly_workflow("FAILED", "ASSEMBLY_SITE_NO_LONGER_CURRENT")
            return
        if not self.jobs:
            offer = self._rendezvous()
            if offer.get("enabled"):
                result = self._assembly_child("dock", "team")
                if result.get("accepted"):
                    row.update(phase="docking", blocker=None)
                else:
                    self._stop_assembly_workflow("FAILED", result["reason"])
                return
        # Refresh real proposals after each dispatch. The same peer and route
        # predicates used by manual navigation arbitrate parallel approaches.
        for actor in ("A", "B"):
            if actor in self._resources:
                continue
            staging = self._rendezvous_candidates()
            traffic = self._traffic_candidates()
            choices = traffic[actor] if actor in traffic else staging.get(actor, [])
            if choices:
                result = self._assembly_child("navigate", actor, target=choices[0]["id"])
                if not result.get("accepted"):
                    row["blocker"] = result["reason"]
        if self.jobs:
            return
        # A genuine missing route/support or traffic recovery is returned to
        # the task planner. Do not spend API calls repeating unchanged waits,
        # guess a goal, spin a staged robot, or silently enlarge tolerances.
        offer = self._rendezvous()
        if offer.get("enabled"):
            row["next_tick"] = self.time
            return
        reason = row["blocker"] or offer.get("reason", "NO_CURRENT_ASSEMBLY_STAGING_ACTION")
        self._stop_assembly_workflow("FAILED", reason)

    def _assembly_intercept(self, command):
        if self._assembly_dispatching:
            return None
        if command.get("skill") == "assemble":
            return self._start_assembly_workflow(command)
        if not self._assembly_active():
            return None
        if command.get("skill") == "wait":
            return None
        if command.get("skill") == "cancel":
            if command.get("issuer", "coordinator") != "coordinator":
                return self._reject(command, "ROLE_NOT_AUTHORIZED_FOR_TEAM_ACTION")
            row = self._assembly_workflow
            owned = {row["id"], *(child.get("job_id") for child in row["children"])}
            if command.get("job_id") not in owned:
                return self._reject(command, "UNKNOWN_ASSEMBLY_WORKFLOW_JOB")
            if self._pending_transition:
                return self._reject(command, "TRANSITION_CONFIRMATION_PENDING")
            self._stop_assembly_workflow("CANCELLED", "ASSEMBLY_WORKFLOW_CANCELLED")
            return {"accepted": True, "reason": "ASSEMBLY_STOP_REQUESTED", "job_id": row["id"]}
        return self._reject(command, "ASSEMBLY_WORKFLOW_OWNS_TEAM_INTENT")
