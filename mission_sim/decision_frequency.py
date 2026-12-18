"""Bound expensive deliberation without changing physical execution authority.

Sensor updates are coalesced by leaving them in the runtime until the next
admitted immutable snapshot. This gate never queues old observations, caches
commands, sends a model request, or delays the executor's safety checks.
"""
from __future__ import annotations

from collections import deque
import json
import math
import threading
import time
import hashlib

from .orchestration import authority_generation, _semantic


def required_protocol_actor(observation):
    protocol = observation.get("flexible_topology", {}).get("research_protocol", {})
    if protocol.get("phase") == "upper_route_assessment":
        return "AB"
    if protocol.get("kind") == "goal_driven_semantic_room_mission":
        if protocol.get("phase") == "terminal_room_entry":
            return "AB"
        return None  # Neither contract prescribes which module leads the corner.
    if protocol.get("phase") != "narrow_corner":
        return None
    cleared = protocol.get("progress", {}).get("first_actor_exit_clearance", {}).get("verified") is True
    return "B" if cleared else "A"


def corridor_wakeup_state(protocol):
    """Actionable corridor changes, without sensor/pose/evidence churn."""
    row = protocol.get("corridor")
    if not isinstance(row, dict):
        return None
    result = {key: row[key] for key in ("status", "entered", "split_preference") if key in row}
    for name in ("split_offer", "advance_offer", "retreat_offer", "observation_need"):
        offer = row.get(name, {})
        result[name] = {key: _semantic(offer[key]) for key in ("enabled", "reason", "status", "command") if key in offer}
        if name == "split_offer":
            result[name]["measurement_status"] = offer.get("measurement", {}).get("status")
    turn = row.get("turn_assessment")
    result["turn_recorded"] = bool(turn)
    if isinstance(turn, dict):
        result["turn_status"] = turn.get("status")
    return result


def dependency_hold_reason(observation):
    """Recognize two explicit demo dependencies, never choose a robot action.

    An idle robot that has met its mapping contract, or is already stopped at
    an observed rendezvous, cannot advance this protocol until its committed
    partner reports a result. New observation requests and unrelated tasks
    prevent the hold. Missing requirements and pose evidence prevent it too.
    """
    flexible = observation.get("flexible_topology", {})
    protocol = flexible.get("research_protocol", {})
    if protocol.get("kind") != "explicit_operator_requested_topology_sequence":
        return None
    if flexible.get("execution_observation_needs") or flexible.get("planning_observation_needs"):
        return None
    if any(flexible.get("inspection_offers", {}).values()):
        return None
    research_tasks = {"research_split_mapping", "research_combined_obstacle", "research_split_corner"}
    if any(row.get("id") not in research_tasks and row.get("status") not in ("done", "cancelled", "failed")
           for row in observation.get("tasks", [])):
        return None
    robots = observation.get("robots", {})
    active = {actor: row for actor, row in robots.items() if row.get("active")}
    if set(active) != {"A", "B"}:
        return None
    idle = [actor for actor, row in active.items() if not row.get("busy")]
    if len(idle) != 1:
        return None
    actor = idle[0]
    robot = active[actor]
    if protocol.get("phase") == "independent_mapping":
        mapping = protocol.get("progress", {}).get("mapping", {})
        requirements = protocol.get("requirements", {})
        checks = [(mapping.get("independent_distance_m", {}).get(actor), requirements.get("minimum_independent_distance_m")),
                  (mapping.get("independent_sensor_frames", {}).get(actor), requirements.get("minimum_independent_frames")),
                  (mapping.get("observed_map_area_m2"), requirements.get("minimum_observed_area_m2"))]
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
               and isinstance(limit, (int, float)) and not isinstance(limit, bool) and math.isfinite(limit)
               and limit > 0 and value >= limit for value, limit in checks):
            return "own_mapping_contract_met_waiting_for_partner"
    if (protocol.get("phase") == "rendezvous_for_obstacle" and robot.get("at_node_pose") is True
            and robot.get("measured") is True):
        view = observation.get("perception", {}).get("roles", {}).get("coordinator", {})
        nodes = view.get("graph", observation.get("graph", {})).get("nodes", {})
        node = nodes.get(robot.get("node"), {})
        if (node.get("dock") is True and node.get("source") == "observed_clearance_and_known_robot_geometry"
                and actor in node.get("bay_poses", {})):
            return "stopped_at_observed_rendezvous_waiting_for_partner"
    return None


class DecisionFrequencyGate:
    """Per-controller cycle gate with independent simulation and wall clocks.

    A new failed skill result or authority/morphology change can bypass the
    simulation interval once. It cannot bypass the hard wall interval or the
    error cooldown. Committed skills and transition controllers keep running
    locally while cloud deliberation is suppressed.
    """

    def __init__(self, minimum_sim_s=0., minimum_wall_s=0., error_cooldown_s=0., *, clock=None,
                 idle_heartbeat_s=60.):
        values = (minimum_sim_s, minimum_wall_s, error_cooldown_s)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Decision intervals must be finite nonnegative seconds")
        self.minimum_sim_s, self.minimum_wall_s, self.error_cooldown_s = map(float, values)
        if (isinstance(idle_heartbeat_s, bool) or not isinstance(idle_heartbeat_s, (int, float))
                or not math.isfinite(idle_heartbeat_s) or idle_heartbeat_s <= 0):
            raise ValueError("Idle heartbeat must be finite positive seconds")
        self.idle_heartbeat_s = float(idle_heartbeat_s)
        self.enabled = any(values)
        self.clock = clock or time.monotonic
        self._lock = threading.RLock()
        self._started_sim = self._started_wall = None
        self._failed_sim = self._failed_wall = None
        self._topology = None
        self._seen_results = set()
        self._result_order = deque()
        self._in_flight = False
        self._wait_commitment = None
        self.stats = {"enabled": self.enabled, "minimum_sim_seconds": self.minimum_sim_s,
                      "minimum_wall_seconds": self.minimum_wall_s,
                      "error_cooldown_seconds_on_both_clocks": self.error_cooldown_s,
                      "started_cycles": 0, "critical_event_cycles": 0,
                      "failed_cycles": 0, "suppressed_checks": {}, "last_reason": "not_checked",
                      "idle_heartbeat_seconds": self.idle_heartbeat_s,
                      "no_op_wait_commitments": 0, "idle_no_op_wait_commitments": 0,
                      "wait_commitment_heartbeat_cycles": 0,
                      "invalid_or_filtered_cycles": 0, "discarded_wait_commitments": 0}

    @staticmethod
    def intent_is_validated(trace):
        """A scope-filtered action is not a model's intentional empty plan."""
        if not isinstance(trace, dict):
            return True
        if trace.get("revoked") or trace.get("error") or trace.get("invalid_result"):
            return False
        if any(key.startswith("suppressed_") and value for key, value in trace.items()):
            return False
        return all(DecisionFrequencyGate.intent_is_validated(role)
                   for role in trace.get("roles", {}).values())

    def discard_wait(self, reason):
        with self._lock:
            if self._wait_commitment is not None:
                self.stats["discarded_wait_commitments"] += 1
            self._wait_commitment = None
            self.stats["last_wait_record_reason"] = reason

    @staticmethod
    def _active_job_ids(observation):
        # No job phase/progress/remaining-time values: execution owns them.
        identifiers = set()
        for row in observation.get("active_jobs", []):
            identifier = row.get("id", row.get("job_id"))
            if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
                return ()  # Unknown identity cannot certify the same job.
            identifiers.add(str(identifier))
        for robot in observation.get("robots", {}).values():
            if robot.get("active") and robot.get("busy"):
                identifier = robot["busy"]
                if isinstance(identifier, bool) or not isinstance(identifier, (str, int)):
                    return ()
                identifiers.add(str(identifier))
        return tuple(sorted(identifiers))

    @staticmethod
    def _wait_wakeup_signature(observation):
        """Only explicit new requests/contracts invalidate an accepted wait.

        The perception map, candidate ranking, age, velocity, at_node_pose and
        job phase can change every frame. They do not cancel a model's wait
        for a still-running job. A safety event remains executor-local and a
        failed job or published observation/traffic need wakes the planner.
        """
        def rows(value, fields):
            if isinstance(value, dict):
                value = [{"scope": key, **row} if isinstance(row, dict) else {"scope": key, "value": row}
                         for key, row in value.items()]
            return sorted(({key: row[key] for key in fields if key in row} for row in value or []
                           if isinstance(row, dict)), key=lambda row: json.dumps(row, sort_keys=True, default=str))

        flexible = observation.get("flexible_topology", {})
        need_fields = ("id", "need_id", "job_id", "kind", "type", "actor", "requester", "requester_actor",
                       "entity_id", "task_id", "task_ids", "region_id", "status", "enabled", "blocking",
                       "new_support_verified", "target_cells", "endpoint", "predicate", "resolution")
        needs = [*rows(flexible.get("execution_observation_needs", []), need_fields),
                 *rows(flexible.get("planning_observation_needs", []), need_fields),
                 *rows(observation.get("shared_environment", {}).get("observation_needs", []), need_fields)]
        offers = flexible.get("inspection_offers", {})
        offer_rows = {actor: rows(values, ("id", "task_id", "entity_id", "enabled", "target"))
                      for actor, values in offers.items()}
        tasks = rows(observation.get("tasks", []), ("id", "status", "after", "depends_on", "dependencies",
                      "assigned_to", "task_revision", "released", "requires", "target_id", "verification"))
        traffic = rows(flexible.get("traffic_coordination", {}),
                       ("scope", "yield_to", "status", "parked", "need_id", "job_id", "epoch"))
        public = observation.get("perception", {}).get("roles", {}).get("coordinator", {})
        profiles = rows(public.get("motion_skills", observation.get("motion_skills", [])),
                        ("id", "segment_id", "actor", "skill", "profile", "enabled", "reason", "status",
                         "policy", "validated", "assessment_status"))
        state = {"tasks": tasks, "task_intent": observation.get("task_intent"),
                 "task_requests": observation.get("task_requests"),
                 "needs": needs, "inspection_offers": offer_rows, "traffic": traffic,
                 "protocol_phase": flexible.get("research_protocol", {}).get("phase"),
                 "corridor": corridor_wakeup_state(flexible.get("research_protocol", {})),
                 # Public capability availability is actionable even while a
                 # partner runs. Raw private worker views are never compared.
                 "actor_capabilities": _semantic(flexible.get("actor_capabilities", {})),
                 "profile_availability": profiles,
                 "fatal_error": observation.get("fatal_error")}
        return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()

    @staticmethod
    def _idle_offer_signature(observation):
        """Observe new actionable choices without treating map churn as one."""
        def pick(row, fields):
            return {key: row[key] for key in fields if key in row}

        def ordered(values):
            return sorted(values, key=lambda row: json.dumps(row, sort_keys=True, default=str))

        active = sorted(actor for actor, robot in observation.get("robots", {}).items() if robot.get("active"))
        exploration = observation.get("exploration", {})
        flexible = observation.get("flexible_topology", {})
        candidate_fields = ("id", "actor", "kind", "entity_id", "target_id", "need_id", "enabled", "blocked",
                            "status", "observation_status", "reason", "requires", "motion_skill_only")
        candidates = {actor: ordered(pick(row, candidate_fields)
                         for row in exploration.get("candidates", {}).get(actor, [])) for actor in active}
        targets = {row.get("id") for values in candidates.values() for row in values if row.get("id")}
        public = observation.get("perception", {}).get("roles", {}).get("coordinator", {})
        graph = public.get("graph", observation.get("graph", {}))
        edges = ordered(pick(edge, ("a", "b", "status", "state", "observation_status", "blocked", "requires",
                                      "motion_segment", "motion_skill_only"))
                        for edge in graph.get("edges", []) if edge.get("a") in targets or edge.get("b") in targets)
        skill_fields = ("id", "segment_id", "actor", "skill", "profile", "enabled", "reason", "status",
                        "policy", "start_node", "end_node", "validated", "assessment_status")
        skills = ordered(pick(row, skill_fields)
                         for row in public.get("motion_skills", observation.get("motion_skills", []))
                         if row.get("actor") in active)
        offer_fields = ("id", "enabled", "reason", "request_enabled", "status", "profile", "target_mode")
        offers = {"dock": pick(flexible.get("dock_offer", {}), offer_fields),
                  "split": pick(exploration.get("split_offer", {}), offer_fields),
                  "terrain": pick(flexible.get("research_protocol", {}).get("terrain_offer", {}), offer_fields),
                  "corridor": corridor_wakeup_state(flexible.get("research_protocol", {})),
                  "scan_available": {actor: exploration.get("scan_available", {}).get(actor) for actor in active}}
        state = {"active": active, "candidates": candidates, "candidate_route_states": edges,
                 "registered_skills": skills, "offers": offers}
        return hashlib.sha256(json.dumps(state, sort_keys=True, default=str).encode()).hexdigest()

    def record_decision(self, observation, decision, *, runtime_time=None, decision_trace=None):
        """Remember a validated no-op commitment, never an executable action."""
        with self._lock:
            if not self.intent_is_validated(decision_trace):
                self.discard_wait("filtered_or_invalid_model_intent")
                self.stats["invalid_or_filtered_cycles"] += 1
                return False
            if not self.enabled:
                return True
            commands = decision.get("commands", [])
            jobs = self._active_job_ids(observation)
            active = [robot for robot in observation.get("robots", {}).values() if robot.get("active")]
            all_idle = bool(active) and not observation.get("active_jobs") and not any(robot.get("busy") for robot in active)
            if (jobs or all_idle) and all(command.get("skill") == "wait" for command in commands):
                now = float(observation.get("time", 0.))
                self._wait_commitment = {"jobs": jobs,
                    "wake_signature": self._wait_wakeup_signature(observation),
                    "idle_offers": self._idle_offer_signature(observation) if all_idle else None,
                    "started_sim": max(now, float(runtime_time) if runtime_time is not None else now)}
                self.stats["no_op_wait_commitments"] += 1
                self.stats["idle_no_op_wait_commitments"] += int(all_idle)
                self.stats["last_wait_record_reason"] = "intentional_validated_no_op"
            else:
                self._wait_commitment = None
                self.stats["last_wait_record_reason"] = "validated_action_or_unknown_job_identity"
            return True

    @staticmethod
    def _topology_key(observation):
        return (observation.get("epoch"), observation.get("mode"), authority_generation(observation))

    @staticmethod
    def _terminal_results(observation):
        rows = []
        for row in observation.get("recent_results", []):
            status = str(row.get("status", "")).upper()
            if status not in {"SUCCEEDED", "FAILED", "CANCELLED", "CANCELED", "REJECTED", "ABORTED", "TIMED_OUT"}:
                continue
            # Sensor revisions, rolling age and prose changes are not new
            # completions. Real results have a stable job/command identity.
            identifier = row.get("job_id") or row.get("command_id") or row.get("id")
            key = (identifier, row.get("actor"), row.get("skill"), status)
            if identifier is None:
                key += (row.get("time", row.get("timestamp")), row.get("reason"))
            rows.append(json.dumps(key, sort_keys=True, default=str))
        return rows

    def reason(self, observation):
        """Return an admission/suppression reason without consuming an event."""
        with self._lock:
            return self._reason(observation, self.clock())

    def _reason(self, observation, wall_now):
        if not self.enabled:
            return "disabled"
        if self._in_flight:
            return "decision_in_flight"
        if observation.get("mode") in ("DOCKING", "SPLITTING"):
            return "physical_transition_in_progress"
        robots = observation.get("robots", {})
        available = [actor for actor, robot in robots.items()
                     if robot.get("active") and not robot.get("busy")]
        required = required_protocol_actor(observation)
        if required and required not in available:
            return "required_protocol_actor_busy"
        if not available:
            return "all_physical_resources_busy_or_inactive"
        hold = dependency_hold_reason(observation)
        # A fresh failed/cancelled skill is a reason to reconsider the plan;
        # old successful terminal rows are not repeated cloud wakeups.
        unseen_failure = any(str(row.get("status", "")).upper() in {
            "FAILED", "CANCELLED", "CANCELED", "REJECTED", "ABORTED", "TIMED_OUT"}
            and any(key not in self._seen_results for key in self._terminal_results({"recent_results": [row]}))
            for row in observation.get("recent_results", []))
        if hold and not unseen_failure and self._wait_commitment is None:
            return hold
        now = float(observation.get("time", 0.))
        if self._failed_sim is not None and (
                now - self._failed_sim < self.error_cooldown_s
                or wall_now - self._failed_wall < self.error_cooldown_s):
            return "model_error_cooldown"
        if self._started_wall is not None and wall_now - self._started_wall < self.minimum_wall_s:
            return "minimum_wall_interval"
        if self._started_sim is None:
            return "initial"
        # Successful jobs are coalesced behind the ordinary simulation floor.
        # Failure/authority changes can wake earlier, never past the wall floor.
        critical = self._topology_key(observation) != self._topology or unseen_failure
        if critical:
            return "new_failure_or_topology"
        if now - self._started_sim < self.minimum_sim_s:
            return "minimum_sim_interval"
        wait = self._wait_commitment
        if wait:
            if (wait["jobs"] != self._active_job_ids(observation)
                    or wait["wake_signature"] != self._wait_wakeup_signature(observation)
                    or (wait.get("idle_offers") is not None
                        and wait["idle_offers"] != self._idle_offer_signature(observation))):
                return "model_wait_dependency_changed"
            if now - wait["started_sim"] < self.idle_heartbeat_s:
                return ("model_wait_committed_unchanged_idle_offers" if wait.get("idle_offers") is not None
                        else "model_wait_committed_same_active_jobs")
            return "model_wait_idle_heartbeat"
        return "interval_elapsed"

    @staticmethod
    def admitted(reason):
        return reason in {"disabled", "initial", "new_failure_or_topology", "interval_elapsed", "model_wait_idle_heartbeat",
                          "model_wait_dependency_changed"}

    def allows(self, observation):
        with self._lock:
            reason = self._reason(observation, self.clock())
            self.stats["last_reason"] = reason
            if not self.admitted(reason):
                counts = self.stats["suppressed_checks"]
                counts[reason] = counts.get(reason, 0) + 1
            return self.admitted(reason)

    def begin(self, observation):
        with self._lock:
            wall_now = self.clock()
            reason = self._reason(observation, wall_now)
            self.stats["last_reason"] = reason
            if not self.admitted(reason):
                return None
            if not self.enabled:
                return reason
            self._in_flight = True
            self._started_sim = float(observation.get("time", 0.))
            self._started_wall = wall_now
            self._topology = self._topology_key(observation)
            for key in self._terminal_results(observation):
                if key not in self._seen_results:
                    self._seen_results.add(key)
                    self._result_order.append(key)
            while len(self._result_order) > 512:
                self._seen_results.remove(self._result_order.popleft())
            self.stats["started_cycles"] += 1
            self.stats["critical_event_cycles"] += int(reason == "new_failure_or_topology")
            self.stats["wait_commitment_heartbeat_cycles"] += int(reason == "model_wait_idle_heartbeat")
            self.stats["last_started_sim_time"] = self._started_sim
            self.stats["last_started_wall_time"] = self._started_wall
            return reason

    def finish(self, runtime_time, *, failed=False):
        with self._lock:
            if not self.enabled:
                return
            self._in_flight = False
            if failed:
                self._failed_sim = float(runtime_time)
                self._failed_wall = self.clock()
                self.stats["failed_cycles"] += 1
                self.stats["last_failed_sim_time"] = self._failed_sim

