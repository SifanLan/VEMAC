"""Deterministic physical integration checks through the public skill protocol.

This controller is an offline test sequence, not an LLM or a task planner. Each
command is submitted once, acknowledged through measured runtime results, and
only a successful result advances the sequence. Remaining inspection tasks are
then delegated to the ordinary rule baseline.
"""
from __future__ import annotations

import copy
import json
import math

from .controllers import RuleController


class SequentialSkillController:
    requires_perception = True

    def __init__(self, sequence, *, readiness_timeout_s=30., feedback_timeout_s=5.):
        if not isinstance(sequence, list) or not sequence:
            raise ValueError("A skill sequence must contain command templates")
        allowed = {"navigate", "observe", "inspect", "dock", "split", "run_motion_skill"}
        for command in sequence:
            if (not isinstance(command, dict) or command.get("skill") not in allowed
                    or command.get("actor") not in ("A", "B", "AB", "team")
                    or set(command) - {"skill", "actor", "target", "task_id"}):
                raise ValueError("Sequence entries must be bounded public skill command templates")
            required = {"navigate": "target", "observe": "target", "inspect": "task_id", "run_motion_skill": "target"}.get(command["skill"])
            if required and (not isinstance(command.get(required), str) or not command[required]):
                raise ValueError(f"Sequence {command['skill']} needs {required}")
            if any(value is not None and not isinstance(value, str) for key, value in command.items() if key in ("target", "task_id")):
                raise ValueError("Sequence command references must be strings")
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
               for v in (readiness_timeout_s, feedback_timeout_s)):
            raise ValueError("Sequence timeouts must be finite and positive")
        self.sequence = copy.deepcopy(sequence)
        self.index = 0
        self.halted = False
        self.halt_reason = None
        self.pending = None
        self.pending_job_id = None
        self.submitted_at = None
        self.ready_since = None
        self._seen_before_submission = set()
        self.readiness_timeout_s = float(readiness_timeout_s)
        self.feedback_timeout_s = float(feedback_timeout_s)
        self.fallback = RuleController()
        self.transcript = []
        self.stats = {"controller": "offline_skill_sequence", "requests": 0, "input_tokens": 0,
                      "output_tokens": 0, "inference_seconds": 0., "error": None,
                      "cost_usd_estimate": 0., "sequence_index": 0, "sequence_length": len(sequence),
                      "sequence_completed": False, "sequence_halted": False}

    @property
    def completed(self):
        return self.index >= len(self.sequence) and self.pending is None and not self.halted

    @staticmethod
    def _event_key(event):
        return json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _same_command(left, right):
        return all(left.get(key) == right.get(key) for key in ("skill", "actor", "target", "task_id", "expected_epoch"))

    def _halt(self, reason):
        self.halted, self.halt_reason = True, reason
        self.stats.update(error=reason, sequence_halted=True)
        return {"commands": [], "reason": f"Offline skill validation halted: {reason}"}

    def _ready(self, observation, command):
        actor, skill = command["actor"], command["skill"]
        mode, robots = observation["mode"], observation["robots"]
        if mode in ("DOCKING", "SPLITTING"):
            return False, "WAIT_FOR_MORPHOLOGY_TRANSITION"
        if skill == "dock":
            if actor != "team" or mode != "SPLIT":
                return False, "INVALID_SEQUENCE_MODE_FOR_DOCK"
            actors = ("A", "B")
            if robots["A"]["node"] != robots["B"]["node"]:
                return False, "WAIT_FOR_RENDEZVOUS"
        elif skill == "split":
            if actor != "AB" or mode != "COMBINED":
                return False, "INVALID_SEQUENCE_MODE_FOR_SPLIT"
            actors = (actor,)
        else:
            actors = (actor,)
        for name in actors:
            robot = robots.get(name, {})
            if not robot.get("active"):
                return False, "WAIT_FOR_ACTIVE_ACTOR"
            if robot.get("busy"):
                return False, "WAIT_FOR_IDLE_RESOURCE"
            if not robot.get("measured"):
                return False, "WAIT_FOR_MEASURED_FEEDBACK"
            if not isinstance(robot.get("speed"), (float, int)) or not math.isfinite(robot["speed"]) or abs(robot["speed"]) > .08:
                return False, "WAIT_FOR_MEASURED_STOP"
            # Navigation itself is the available way to correct an off-node
            # pose. Stationary/transition skills need a measured node arrival.
            if skill != "navigate" and not robot.get("at_node_pose"):
                return False, "WAIT_FOR_MEASURED_NODE_POSE"
            if "yaw_rate" in robot and abs(robot["yaw_rate"]) > .1:
                return False, "WAIT_FOR_MEASURED_YAW_STOP"
        return True, "READY"

    def decide(self, observation):
        self.stats["sequence_index"] = self.index
        if self.halted:
            return {"commands": [], "reason": f"Offline skill validation remains halted: {self.halt_reason}"}
        if observation.get("fatal_error"):
            return self._halt("RUNTIME_FATAL_ERROR:" + str(observation["fatal_error"]))
        now = float(observation["time"])
        if self.pending is not None:
            active = next((job for job in observation.get("active_jobs", [])
                           if self._same_command(job.get("command", {}), self.pending)), None)
            if active is not None:
                self.pending_job_id = active["id"]
            events = [event for event in observation.get("recent_results", [])
                      if self._event_key(event) not in self._seen_before_submission
                      and event.get("time", -math.inf) >= self.submitted_at]
            for event in events:
                if event.get("type") == "command_rejected" and self._same_command(event.get("command", {}), self.pending):
                    return self._halt(f"STEP_{self.index}_REJECTED:{event.get('reason')}")
                if event.get("type") != "skill_result" or event.get("actor") != self.pending["actor"] or event.get("skill") != self.pending["skill"]:
                    continue
                if self.pending_job_id is not None and event.get("job_id") != self.pending_job_id:
                    continue
                if event.get("status") != "SUCCEEDED":
                    return self._halt(f"STEP_{self.index}_{event.get('status')}:{event.get('reason')}")
                self.transcript.append({"step": self.index, "command": copy.deepcopy(self.pending), "result": copy.deepcopy(event)})
                self.index += 1
                self.pending = self.pending_job_id = self.submitted_at = None
                self.ready_since = now
                self.stats["sequence_index"] = self.index
                break
            if self.pending is not None:
                if active is None and now - self.submitted_at > self.feedback_timeout_s:
                    return self._halt(f"STEP_{self.index}_MISSING_EXECUTION_FEEDBACK")
                return {"commands": [], "reason": f"Await measured result for validation step {self.index}."}
        if self.completed:
            self.stats["sequence_completed"] = True
            answer = self.fallback.decide(observation)
            answer["reason"] = "Offline motion sequence completed. " + answer["reason"]
            return answer
        if self.ready_since is None:
            self.ready_since = now
        template = self.sequence[self.index]
        ready, reason = self._ready(observation, template)
        if not ready:
            if reason.startswith("INVALID_SEQUENCE") or now - self.ready_since > self.readiness_timeout_s:
                return self._halt(f"STEP_{self.index}_PRECONDITION:{reason}")
            return {"commands": [], "reason": f"Validation step {self.index}: {reason}."}
        command = {**copy.deepcopy(template), "expected_epoch": observation["epoch"]}
        self.pending, self.submitted_at = command, now
        self.pending_job_id = None
        self._seen_before_submission = {self._event_key(event) for event in observation.get("recent_results", [])}
        self.stats["sequence_submissions"] = self.stats.get("sequence_submissions", 0) + 1
        return {"commands": [command], "reason": f"Execute offline validation step {self.index + 1}/{len(self.sequence)} once."}
