"""Semantic decision scheduling; no model calls or physical execution authority.

The scheduler watches task/actor/offer changes and dependencies actually read by
a worker. Sensor frame IDs, wall clocks and unrelated map revisions are not
events. A bounded simulation-time heartbeat permits recovery from quiet holds.
Cached outputs remain advisory and must cross the bus and executor again.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import threading


def authority_generation(observation):
    value = observation.get("authority_generation")
    if value is None:
        value = observation.get("authority", {}).get("generation")
    if value is None:
        value = observation.get("topology_snapshot", {}).get("authority_generation")
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
        raise ValueError("authority_generation must be a nonnegative integer")
    return value


_VOLATILE = {"time", "timestamp", "observed_at", "updated_at", "created_at", "age_seconds",
             "measured_at", "revision", "map_revision", "evidence_ids", "evidence_id",
             "frame_id", "frame_ids", "image_path", "depth_path", "confidence", "coverage",
             "score", "cost", "gain", "progress", "elapsed", "remaining", "last_seen"}
_VOLATILE.update({"recheck_at", "hold_remaining_s", "hold_remaining", "estimated_finish_s", "estimated_cost_s"})


def _semantic(value):
    if isinstance(value, dict):
        return {k: _semantic(v) for k, v in sorted(value.items())
                if k not in _VOLATILE and not k.startswith("_") and not k.endswith("_path")}
    if isinstance(value, (list, tuple)):
        return [_semantic(v) for v in value]
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else str(value)
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _pick(row, names):
    return {k: row[k] for k in names if k in row}


class EventDrivenOrchestrator:
    def __init__(self, scheduling="event_driven", heartbeat_s=30., proposal_ttl_s=15.):
        if scheduling not in ("event_driven", "periodic"):
            raise ValueError("scheduling must be event_driven or periodic")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
               for v in (heartbeat_s, proposal_ttl_s)):
            raise ValueError("orchestration durations must be finite and positive")
        self.scheduling, self.heartbeat_s, self.proposal_ttl_s = scheduling, heartbeat_s, proposal_ttl_s
        self._lock = threading.RLock()
        self._last_signature = None
        self._last_time = None
        self._sequence = 0
        self._workers = {}
        self.stats = {"scheduling": scheduling, "heartbeat_s": heartbeat_s,
                      "decisions": 0, "semantic_decisions": 0, "heartbeat_decisions": 0,
                      "periodic_decisions": 0, "worker_queries": 0, "worker_cache_hits": 0}

    @staticmethod
    def _tasks(obs):
        return [{**_pick(row, ("id", "status", "requires", "after", "depends_on", "dependencies", "task_revision",
                            "assigned_to", "completed_by", "verification", "node", "target_id", "capability_requirements")),
                 "task_revision": row.get("task_revision", row.get("revision", 0))}
                for row in obs.get("tasks", [])]

    def worker_signature(self, obs, role, actor=None, view_role=None):
        view_role = view_role or role
        if view_role == "AB":
            view_role = "coordinator"
        view = obs.get("perception", {}).get("roles", {}).get(view_role, {})
        robot = obs.get("robots", {}).get(actor, {}) if actor else {}
        if actor and not robot.get("active"):
            return _digest({"mode": obs.get("mode"), "epoch": obs.get("epoch"),
                            "authority": authority_generation(obs), "active": False})
        cache = self._workers.get(role, {})
        dependencies = cache.get("dependencies", {})
        regions = view.get("regions", {})
        entities = view.get("entities", {})
        if dependencies.get("regions"):
            regions = {key: regions.get(key) for key in dependencies["regions"]}
        if dependencies.get("entities"):
            entities = {key: entities.get(key) for key in dependencies["entities"]}
        tasks = self._tasks(obs)
        if dependencies.get("tasks"):
            tasks = [row for row in tasks if row["id"] in dependencies["tasks"]]
        # A moving actor's continuously changing frontier list is not a request
        # to interrupt its committed skill. Its result/busy change is an event.
        available = not robot.get("busy")
        exploration = obs.get("exploration", {})
        flexible = obs.get("flexible_topology", {})
        task_nodes = flexible.get("task_graph", obs.get("task_graph", {})).get("nodes", [])
        if dependencies.get("tasks"):
            task_nodes = [row for row in task_nodes if row.get("id") in dependencies["tasks"]]
        shared_reads = {}
        shared = view.get("shared_environment", obs.get("shared_environment", {}))
        for kind, identifier in dependencies.get("shared", []):
            collection = shared.get({"object": "objects", "place": "places", "terrain": "terrain_candidates",
                                     "observation_need": "observation_needs"}.get(kind, ""), {})
            shared_reads[kind+":"+identifier] = (collection.get(identifier) if isinstance(collection, dict)
                else next((row for row in collection if row.get("id") == identifier), None))
        candidates = exploration.get("candidates", {}).get(actor, []) if available else []
        offers = flexible.get("inspection_offers", {}).get(actor, []) if available else []
        edges = view.get("graph", {}).get("edges", [])
        if dependencies.get("targets"):
            edges = [row for row in edges if row.get("b") in dependencies["targets"]
                     or row.get("a") in dependencies["targets"] or row.get("region_id") in dependencies.get("regions", [])]
        jobs = [_pick(row, ("id", "job_id", "actor", "skill", "phase", "status", "waiting", "reason"))
                for row in obs.get("active_jobs", []) if actor is None or row.get("actor") == actor]
        results = [_pick(row, ("type", "job_id", "command_id", "actor", "skill", "status", "reason"))
                   for row in obs.get("recent_results", []) if actor is None or row.get("actor") in (actor, "team")]
        return _digest(_semantic({
            "mode": obs.get("mode"), "epoch": obs.get("epoch"), "authority": authority_generation(obs),
            "actor": _pick(robot, ("active", "busy", "node", "at_node_pose", "upright")),
            "tasks": tasks, "jobs": jobs, "results": results,
            "task_readiness": task_nodes, "shared_dependencies": shared_reads,
            "regions": regions if available else {}, "entities": entities if available else {}, "capabilities": view.get("capabilities", {}),
            "measurements": {key: view.get("measurements", {}).get(key) for key in dependencies.get("regions", [])},
            "capability_trials": view.get("capability_trials", {}) if dependencies.get("capability_trials") else None,
            "edges": [_pick(row, ("a", "b", "blocked", "status", "state", "requires", "region_id", "motion_segment")) for row in edges] if available else [],
            "actor_capabilities": flexible.get("actor_capabilities", {}).get(actor, {}),
            "motion_skills": view.get("motion_skills", []),
            "candidates": [_pick(row, ("id", "actor", "kind", "entity_id", "enabled", "reason")) for row in candidates],
            "inspection_offers": offers,
            "scan_available": exploration.get("scan_available", {}).get(actor),
            "split_offer": _pick(exploration.get("split_offer", {}), ("enabled", "reason")),
            "traffic": flexible.get("traffic_coordination", {}).get(actor),
            "needs": [row for row in obs.get("shared_environment", {}).get("observation_needs", [])
                      if actor is None or row.get("requester", row.get("actor")) in (None, actor)],
        }))

    def signature(self, obs, bindings, views=None):
        return _digest({"workers": {role: self.worker_signature(obs, role, actor, (views or {}).get(role))
                                    for role, actor in bindings.items()},
                        "mode": obs.get("mode"), "epoch": obs.get("epoch"),
                        "authority": authority_generation(obs), "fatal_error": obs.get("fatal_error"),
                        "tasks": _semantic(self._tasks(obs)),
                        "phase": obs.get("exploration", {}).get("phase"),
                        "entry_crossed": obs.get("exploration", {}).get("entry_crossed"),
                        "task_graph": _semantic(obs.get("task_graph", obs.get("flexible_topology", {}).get("task_graph", {}))),
                        "configuration_plan": _semantic(obs.get("configuration_plan", obs.get("flexible_topology", {}).get("configuration_plan", {}))),
                        "completion": _semantic(obs.get("flexible_topology", {}).get("completion_progress", {}))})

    def reason(self, obs, bindings, views=None):
        with self._lock:
            if self.scheduling == "periodic":
                return "periodic"
            if self.signature(obs, bindings, views) != self._last_signature:
                return "semantic"
            if self._last_time is None or obs.get("time", 0.) - self._last_time >= self.heartbeat_s:
                return "heartbeat"
            return None

    def should_decide(self, obs, bindings, views=None):
        return self.reason(obs, bindings, views) is not None

    def begin(self, obs, bindings, views=None):
        with self._lock:
            reason = self.reason(obs, bindings, views)
            if reason is None:
                return None
            self._sequence += 1
            return {"decision_id": f"decision:{self._sequence:06d}", "trigger": reason,
                    "epoch": obs.get("epoch"), "authority_generation": authority_generation(obs)}

    def finish(self, obs, bindings, decision, views=None):
        with self._lock:
            self._last_signature = self.signature(obs, bindings, views)
            self._last_time = obs.get("time", 0.)
            self.stats["decisions"] += 1
            self.stats[decision["trigger"] + "_decisions"] += 1

    def cached(self, obs, role, actor=None, view_role=None):
        with self._lock:
            cache = self._workers.get(role)
            if self.scheduling == "periodic" or not cache:
                return None
            if not cache.get("reusable", True):
                return None
            age = obs.get("time", 0.) - cache["created_at"]
            if age < 0 or age >= self.proposal_ttl_s:
                return None
            if cache["signature"] != self.worker_signature(obs, role, actor, view_role):
                return None
            self.stats["worker_cache_hits"] += 1
            return copy.deepcopy(cache)

    def remember(self, obs, role, actor, view_role, proposal, trace, decision_id, *, created_at=None):
        dependencies = {"regions": [], "entities": [], "tasks": [], "targets": [], "shared": []}
        reusable = True
        for call in trace.get("tool_calls", []):
            args = call.get("arguments") or {}
            if not isinstance(args, dict):
                continue
            for key, field in (("regions", "region_id"), ("regions", "region"),
                               ("entities", "entity_id"), ("tasks", "task_id")):
                if args.get(field):
                    dependencies[key].append(args[field])
            if args.get("target"):
                dependencies["targets"].append(args["target"])
            if call.get("name") == "query_shared_environment" and args.get("id"):
                dependencies["shared"].append((args.get("kind"), args["id"]))
            if call.get("name") == "evaluate_skill":
                dependencies["capability_trials"] = True
            if call.get("name") in ("get_evidence", "verify_task", "evaluate_configuration_path"):
                # Raw-image interpretation, fresh-frame verification and dense
                # SE(2) search lack a bounded semantic dependency certificate.
                # Do not reuse their advice when another decision is requested.
                reusable = False
            result = call.get("result", {})
            if isinstance(result, dict):
                path = result.get("path", [])
                dependencies["targets"].extend(node for node in path if isinstance(node, str))
        dependencies["tasks"].extend(command["task_id"] for command in proposal.get("commands", []) if command.get("task_id"))
        dependencies["targets"].extend(command["target"] for command in proposal.get("commands", []) if command.get("target"))
        with self._lock:
            self._workers[role] = {"dependencies": dependencies, "reusable": reusable, "decision": copy.deepcopy(proposal),
                "observation_requests": copy.deepcopy(trace.get("observation_requests", [])),
                "created_at": obs.get("time", 0.) if created_at is None else created_at,
                "observed_at": obs.get("time", 0.), "source_decision_id": decision_id}
            self._workers[role]["signature"] = self.worker_signature(obs, role, actor, view_role)
            self.stats["worker_queries"] += 1

    @staticmethod
    def decorate(result, context, obs):
        result = copy.deepcopy(result)
        result.update(decision_id=context["decision_id"], decision_trigger=context["trigger"])
        # Old external/fake runtimes have no authority contract. Preserve their
        # command shape; current runtimes advertise the fence in observations.
        if authority_generation(obs) is not None:
            for index, command in enumerate(result.get("commands", [])):
                command.update(command_id=f"{context['decision_id']}:command:{index:03d}",
                               decision_id=context["decision_id"],
                               expected_authority_generation=authority_generation(obs))
        return result
