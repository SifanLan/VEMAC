"""Single in-process command and resource authority for feedback-driven skills.

This ledger is deliberately not a network lock service or a physical occupancy
certificate. Revocation retains resource reservations until the runtime has
stopped/finished the skill. Records are process-local; restarting a simulator
does not authorize replaying a command from an old log.
"""
from __future__ import annotations

import copy
import json
import math


class ExecutionLedger:
    recovery_phases = ("entry_stopping", "braking", "restoring_policy")

    def __init__(self, epoch=0):
        self.epoch = epoch
        self.generation = 0
        self.resources = {}
        self.grants = {}
        self.commands = {}
        self.revocations = []
        self._sequence = 0

    def next_command_id(self):
        self._sequence += 1
        while f"command_{self._sequence:06d}" in self.commands:
            self._sequence += 1
        return f"command_{self._sequence:06d}"

    @staticmethod
    def fingerprint(command):
        return json.dumps(command, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def previous(self, command):
        identifier = command.get("command_id")
        if "command_id" not in command:
            return None
        if not isinstance(identifier, str) or not identifier.strip():
            return {"accepted": False, "reason": "INVALID_COMMAND_ID"}
        previous = self.commands.get(identifier)
        if previous is None:
            return None
        if previous["fingerprint"] != self.fingerprint(command):
            return {"accepted": False, "reason": "COMMAND_ID_COLLISION", "command_id": identifier}
        result = copy.deepcopy(previous["result"])
        result["duplicate"] = True
        if previous.get("completion") is not None:
            result["completion"] = copy.deepcopy(previous["completion"])
        return result

    def remember(self, command, result):
        self.commands[command["command_id"]] = {
            "fingerprint": self.fingerprint(command), "result": copy.deepcopy(result)}

    def start(self, job, *, epoch, now):
        identifier = job["id"]
        if identifier in self.grants:
            return
        resources = list(job["resources"])
        if any(self.resources.get(resource) != identifier for resource in resources):
            raise ValueError("Skill must own its resources before authorization")
        command = job["command"]
        ttl = command.get("authority_ttl_s", job["timeout"])
        if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("authority_ttl_s must be finite and positive")
        self.grants[identifier] = {
            "job_id": identifier, "command_id": job["command_id"],
            "actor": job["actor"], "owner": command.get("issuer", "coordinator"),
            "module_ids": resources, "epoch": epoch, "generation": self.generation,
            "kind": "transition" if job["skill"] in ("dock", "split") else "task",
            "version": 0,
            "granted_at": now, "expires_at": now + min(float(ttl), job["timeout"]),
            "status": "active"}

    def reason(self, job_id, *, epoch, now, phase=None):
        grant = self.grants.get(job_id)
        if grant is None:
            return "AUTHORITY_MISSING"
        if grant["status"] != "active":
            return "AUTHORITY_REVOKED"
        if grant["generation"] != self.generation or grant["epoch"] != epoch or epoch != self.epoch:
            return "STALE_AUTHORITY"
        if now >= grant["expires_at"]:
            return "AUTHORITY_EXPIRED"
        if grant["kind"] == "recovery" and phase not in self.recovery_phases:
            return "RECOVERY_AUTHORITY_SCOPE_EXCEEDED"
        if any(self.resources.get(resource) != job_id for resource in grant["module_ids"]):
            return "AUTHORITY_RESOURCE_MISMATCH"
        return None

    def revoke(self, reason, *, now, preserve_job=None, epoch=None):
        self.generation += 1
        if epoch is not None:
            self.epoch = epoch
        preserved = set(preserve_job) if isinstance(preserve_job, (list, tuple, set)) else {preserve_job}
        for job_id, grant in self.grants.items():
            if grant["status"] != "active":
                continue
            if job_id in preserved and grant["kind"] in ("transition", "recovery"):
                grant.update(epoch=self.epoch, generation=self.generation)
            else:
                grant.update(status="revoked", revocation_reason=reason)
        self.revocations.append({"time": now, "reason": reason, "generation": self.generation,
                                 "epoch": self.epoch, "preserved_transition": preserve_job})

    def grant_recovery(self, job, *, epoch, now):
        """Replace task authority with a bounded stop/policy-restoration grant.

        This never extends traversal authorization. Only runtime-owned recovery
        phases are legal, and their existing stop deadline is not renewed.
        """
        old = self.grants.get(job["id"])
        if (old is None or old["kind"] == "recovery" or job.get("skill") != "run_motion_skill"
                or job.get("phase") not in self.recovery_phases or not job.get("pending_result")):
            return False
        deadline = job["started"] + job["timeout"]
        if deadline <= now:
            return False
        self.grants[job["id"]] = {**old, "kind": "recovery", "owner": "runtime_recovery",
            "epoch": epoch, "generation": self.generation, "version": old.get("version", 0)+1,
            "status": "active", "granted_at": now, "expires_at": deadline,
            "allowed_phases": list(self.recovery_phases), "recovery_reason": job["pending_result"][1]}
        return True

    def finish(self, job_id, result):
        grant = self.grants.get(job_id)
        if grant:
            grant.update(status="completed", result=copy.deepcopy(result))
            record = self.commands.get(grant["command_id"])
            if record is not None:
                record["completion"] = copy.deepcopy(result)
        for resource in [resource for resource, owner in self.resources.items() if owner == job_id]:
            del self.resources[resource]

    def snapshot(self):
        return {"epoch": self.epoch, "generation": self.generation,
                "active_grants": copy.deepcopy([row for row in self.grants.values() if row["status"] == "active"]),
                "resources": dict(self.resources), "persistence": "process_local_no_restart_replay"}
