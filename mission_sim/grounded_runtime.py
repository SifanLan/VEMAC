"""Sensor-evidence adapter around the tested physical skill state machine.

No perception module sees scenario obstacles. The route skeleton is a declared
prior; its occupancy is replaced by received sensor reports. Model replacement
and physical split/dock guards remain owned by LiveMission / PolicyMotion.
"""
from __future__ import annotations

import copy
import math

from .live_runtime import LiveMission
from .perception import edge_region


class GroundedMission(LiveMission):
    def __init__(self, scenario, perception, seed=0):
        if scenario.get("hidden_events"):
            raise ValueError("Sensor missions require physical scene changes, not oracle graph events")
        super().__init__(scenario, seed=seed)
        self.perception = perception
        perception_support = getattr(self.perception, "support_map", None)
        if ((perception_support is None and (self.support_map.surfaces or self.support_map.ground_z != 0.))
                or (perception_support is not None and self.support_map.public_prior() != perception_support.public_prior())):
            raise ValueError("Sensor and runtime support priors must match explicitly")
        self.task_intent = str(scenario.get("task_intent", "Complete the released tasks under their declared verification contracts."))
        known_entities = {item["entity_id"] for item in getattr(perception, "catalogue", [])}
        for task in self._tasks.values():
            contract = task.get("verification", {})
            if contract.get("kind") != "visual_indicator":
                continue
            if contract.get("entity_id") not in known_entities:
                raise ValueError("Visual task entity must be declared in the inspection catalogue")
            nodes = task.get("inspection_nodes", [task["node"]])
            if not isinstance(nodes, list) or not nodes or any(node not in self.graph["nodes"] for node in nodes):
                raise ValueError("Inspection viewpoints must be non-empty known graph nodes")
            if task["node"] not in nodes:
                raise ValueError("Default inspection node must be an allowed viewpoint")
            if (isinstance(contract.get("min_observations", 2), bool)
                    or not isinstance(contract.get("min_observations", 2), int)
                    or not 2 <= contract.get("min_observations", 2) <= 8):
                raise ValueError("Visual inspection requires two to eight distinct fresh observations")
            states = contract.get("allowed_states", ["red", "green", "dark"])
            if not isinstance(states, list) or not states or set(states) - {"red", "green", "dark"}:
                raise ValueError("Allowed indicator states must be observed color labels")
        self._capture_requests = set()
        self._perception_stops = 0

    def ingest(self, frames, states=None):
        changes = self.perception.ingest(frames, states)
        for change in changes:
            self._emit("belief_changed", **{k: v for k, v in change.items() if k not in ("time", "type")})
        # Keep the objects referred to by LiveMission._edges in place.
        for edge in self.graph["edges"]:
            belief = self.perception.region(edge_region(edge["a"], edge["b"]), now=self.time)
            edge["blocked"] = belief["status"] in ("blocked", "conflict")
            edge["observation_status"] = belief["status"]
            edge["evidence_ids"] = belief.get("evidence_ids", [])
        self._capture_requests.clear()

    def observe(self):
        observation = super().observe()
        observation["task_intent"] = self.task_intent
        return self.perception.decorate(observation)

    snapshot = observe

    @property
    def capture_requested(self):
        return bool(self._capture_requests)

    def submit(self, command):
        if isinstance(command, dict) and command.get("skill") == "inspect":
            task = self._tasks.get(command.get("task_id"))
            actor = command.get("actor")
            if task and task.get("verification", {}).get("kind") == "visual_indicator" and actor in self.robots:
                # Candidate observation poses are a declared prior. Actual
                # target identity and color still have to come from fresh RGB.
                viewpoints = task.get("inspection_nodes", [task["node"]])
                current = self.robots[actor]["node"]
                if current in viewpoints:
                    original = task["node"]
                    try:
                        task["node"] = current
                        result = super().submit(command)
                    finally:
                        task["node"] = original
                    if result.get("accepted"):
                        self._capture_requests.add(actor)
                    return result
        if not isinstance(command, dict) or command.get("skill") != "observe":
            return super().submit(command)
        if command.get("expected_epoch") != self.epoch:
            return self._reject(command, "STALE_EPOCH")
        actor = command.get("actor")
        legal = ("A", "B") if self.mode == "SPLIT" else ("AB",) if self.mode == "COMBINED" else ()
        if self.fatal_error or self._pending_transition:
            return self._reject(command, "EPISODE_OR_TRANSITION_UNAVAILABLE")
        if actor not in legal:
            return self._reject(command, "INACTIVE_ACTOR")
        resources = ["A", "B"] if actor == "AB" else [actor]
        if any(resource in self._resources for resource in resources):
            return self._reject(command, "RESOURCE_BUSY")
        if not self._healthy(actor):
            return self._reject(command, "ROBOT_FEEDBACK_UNAVAILABLE_OR_UNSTABLE")
        region_id = command.get("target")
        try:
            region = self.perception.region(region_id, now=self.time)
        except (KeyError, TypeError):
            return self._reject(command, "UNKNOWN_OBSERVATION_REGION")
        if not region:
            return self._reject(command, "UNKNOWN_OBSERVATION_REGION")
        node = self.robots[actor]["node"]
        viewpoints = region.get("viewpoints", [])
        if viewpoints:
            distance = min(math.dist(self._measured[actor]["pose"][:2], self.graph["nodes"][n]["xy"])
                           for n in viewpoints if n in self.graph["nodes"])
            if distance > float(self.perception.config.get("max_range", 4.0)):
                return self._reject(command, "VIEWPOINT_REQUIRED")
        self._counter += 1
        job_id = f"job_{self._counter:04d}"
        self.jobs[job_id] = {"id": job_id, "skill": "observe", "actor": actor,
                            "command": copy.deepcopy(command), "resources": resources,
                            "started": self.time, "timeout": 8.0, "elapsed": 0.0,
                            "settled": 0.0, "progress": 0.0, "node": node,
                            "duration": .5, "phase": "acquiring_evidence",
                            "stationary_pose": list(self._measured[actor]["pose"])}
        self._hold_targets[actor] = list(self._measured[actor]["pose"])
        for resource in resources:
            self._resources[resource] = job_id
        self._capture_requests.add(actor)
        self._emit("skill_started", job_id=job_id, skill="observe", actor=actor, command=copy.deepcopy(command))
        return {"accepted": True, "reason": "STARTED", "job_id": job_id}

    def _inspection_can_complete(self, job):
        contract = self._tasks[job["command"]["task_id"]].get("verification", {})
        if contract.get("kind") != "visual_indicator":
            return super()._inspection_can_complete(job)
        return bool(hasattr(self.perception, "verify_inspection") and self.perception.verify_inspection(
            contract, job["actor"], since=job["started"], now=self.time, epoch=self.epoch).get("verified"))

    def _finish(self, job, status, reason):
        if status == "SUCCEEDED" and job["skill"] == "inspect":
            task = self._tasks[job["command"]["task_id"]]
            contract = task.get("verification", {})
            if contract.get("kind") == "visual_indicator":
                if not hasattr(self.perception, "verify_inspection"):
                    return super()._finish(job, "FAILED", "VISUAL_VERIFIER_UNAVAILABLE")
                result = self.perception.verify_inspection(contract, job["actor"], since=job["started"],
                                                           now=self.time, epoch=self.epoch)
                task["inspection_result"] = result
                if not result.get("verified"):
                    # Wait only for the declared number of fresh samples;
                    # unreadable/occluded evidence becomes an explicit failure.
                    minimum_window = max(1.5, float(contract.get("sample_window_seconds", 2.0)))
                    if self.time - job["started"] < minimum_window:
                        job.update(waiting=True, phase="acquiring_visual_verification")
                        self._capture_requests.add(job["actor"])
                        return
                    self._emit("inspection_verification", task_id=task["id"], actor=job["actor"], result=result)
                    failed = task.setdefault("failed_viewpoints", [])
                    if job["node"] not in failed:
                        failed.append(job["node"])
                    super()._finish(job, "FAILED", "INSPECTION_UNRESOLVED:" + result.get("reason", "UNKNOWN"))
                    if self._recent:
                        self._recent[-1]["verification"] = result
                    return
                task["evidence_ids"] = result["evidence_ids"]
                self._emit("inspection_verification", task_id=task["id"], actor=job["actor"], result=result)
                super()._finish(job, "SUCCEEDED", "VISUAL_INSPECTION_VERIFIED")
                if self._recent:
                    self._recent[-1]["verification"] = result
                return
        if status == "SUCCEEDED" and job["skill"] in ("inspect", "observe"):
            region_id = job["command"]["target"] if job["skill"] == "observe" else "node:" + job["node"]
            evidence = self.perception.evidence_for(job["actor"], region_id,
                                                    since=job["started"], now=self.time, epoch=self.epoch)
            if not evidence:
                job.update(waiting=True, phase="waiting_for_relevant_fresh_evidence")
                self._capture_requests.add(job["actor"])
                return
            if job["skill"] == "inspect":
                self._tasks[job["command"]["task_id"]]["evidence_ids"] = evidence
                reason = "INSPECTION_EVIDENCE_CAPTURED"
            else:
                reason = "OBSERVATION_CAPTURED"
            self._emit("skill_evidence", job_id=job["id"], actor=job["actor"], skill=job["skill"],
                       region_id=region_id, evidence_ids=evidence,
                       belief=self.perception.region(region_id, now=self.time))
        super()._finish(job, status, reason)

    def _navigate(self, job, dt):
        actor = job["actor"]
        recovery = job.get("recovery")
        target_node = recovery["origin"] if recovery else job["path"][job["index"]]
        target = self.pose_for(target_node, actor)
        current = self._measured[actor]["pose"]
        # Recheck known occupancy even in the final alignment and yaw sweep.
        # Only unknown support inside the already occupied footprint is exempt.
        check = self.perception.navigation_check(actor, current[:2], target[:2], now=self.time,
                                                 lookahead=.65 + abs(self._measured[actor].get("speed", 0)) * .5)
        if check["status"] == "blocked" or (check["status"] != "clear" and math.dist(current[:2], target[:2]) > .22):
            self._perception_stops += 1
            reason = "SENSED_OBSTACLE" if check["status"] == "blocked" else "NAVIGATION_OBSERVATION_REQUIRED"
            self._emit("navigation_evidence_stop", actor=actor, reason=reason, evidence_check=check)
            self._finish(job, "FAILED", reason)
            return self._station_velocity(actor, self._hold_targets[actor])
        return super()._navigate(job, dt)

    def metrics(self):
        result = super().metrics()
        result["perception"] = {**self.perception.metrics(), "navigation_stops": self._perception_stops}
        visual = [task for task in self._tasks.values() if task.get("verification", {}).get("kind") == "visual_indicator"]
        if visual:
            result["visual_inspection"] = {
                "task_count": len(visual), "verified_count": sum(task["status"] == "done" for task in visual),
                "results": {task["id"]: {"status": task["status"], "contract": task["verification"],
                                          "result": task.get("inspection_result")} for task in visual},
            }
        return result
