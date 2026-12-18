"""Finite, evidence-bound configuration candidates for the flexible runtime.

This is a one-step, lexicographic planner over existing execution offers, not a
global optimizer or an estimator of energy, success probability or unseen robot
capability. All commands remain subject to the live executor's current guards.
"""
from __future__ import annotations

import copy
import math

from .skill_capabilities import evaluate_capability
from .task_graph import task_graph_snapshot


MODULES = {"A": ["A"], "B": ["B"], "AB": ["A", "B"]}
IDENTITIES = ("policy_sha256", "control_config_sha256", "robot_asset_sha256", "collision_import_sha256")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_task_requirements(task):
    if task.get("requires", "ANY") not in ("ANY", "SPLIT", "COMBINED"):
        raise ValueError("Task requires must be ANY, SPLIT or COMBINED")
    actors = task.get("allowed_actors", list(MODULES))
    if not isinstance(actors, list) or not actors or any(a not in MODULES for a in actors):
        raise ValueError("allowed_actors must name supported physical actors")
    resources = task.get("resource_requirements", [])
    if not isinstance(resources, list) or any(r not in ("A", "B") for r in resources):
        raise ValueError("Task resources must name physical modules A/B")
    requirements = task.get("required_capabilities", [])
    if not isinstance(requirements, list):
        raise ValueError("required_capabilities must be a list")
    for requirement in requirements:
        if (not isinstance(requirement, dict) or not isinstance(requirement.get("skill"), str)
                or not requirement["skill"] or not isinstance(requirement.get("profile"), str)
                or not requirement["profile"] or not isinstance(requirement.get("conditions"), dict)):
            raise ValueError("Capability requirements need skill, profile and complete conditions")
    for requirement in task.get("evidence_requirements", []):
        if (not isinstance(requirement, dict) or requirement.get("kind", "sensor_frame") not in ("sensor_frame", "visual_indicator")
                or not _number(requirement.get("max_age_s")) or requirement["max_age_s"] <= 0):
            raise ValueError("Evidence requirements need a supported predicate and positive max_age_s")
        if "evidence_id" in requirement and (not isinstance(requirement["evidence_id"], str) or not requirement["evidence_id"]):
            raise ValueError("Evidence anchors must be nonempty ids")
        if requirement.get("kind") == "visual_indicator" and not isinstance(requirement.get("entity_id"), str):
            raise ValueError("Visual evidence predicates require an entity_id")
        if "source_actor" in requirement and requirement["source_actor"] not in ("A", "B"):
            raise ValueError("Evidence source_actor must identify a real A/B sensor")
        if not isinstance(requirement.get("exact_reference", False), bool):
            raise ValueError("exact_reference must be a boolean")
        if requirement.get("exact_reference") and not requirement.get("evidence_id"):
            raise ValueError("An exact evidence reference requires an evidence_id")
        if "not_before_s" in requirement and (not _number(requirement["not_before_s"]) or requirement["not_before_s"] < 0):
            raise ValueError("Evidence not_before_s must be finite and nonnegative")


def assess_task_capability(task, actor, package=None):
    """Use the existing measured catalogue; declarations never become trials."""
    validate_task_requirements(task)
    base = {"actor": actor, "task_id": task["id"], "evidence_ids": [], "requirements": [],
            "scope": "task prerequisite only; geometry, activation and skill guards still apply"}
    if actor not in MODULES or actor not in task.get("allowed_actors", MODULES):
        return {**base, "allowed": False, "level": "declared", "reason": "TASK_ACTOR_NOT_ALLOWED"}
    mode = "COMBINED" if actor == "AB" else "SPLIT"
    if task.get("requires", "ANY") not in ("ANY", mode):
        return {**base, "allowed": False, "level": "declared", "reason": "TASK_MORPHOLOGY_REQUIREMENT"}
    if not set(task.get("resource_requirements", [])).issubset(MODULES[actor]):
        return {**base, "allowed": False, "level": "declared", "reason": "TASK_MODULE_REQUIREMENT"}
    requirements = task.get("required_capabilities", [])
    if not requirements:
        return {**base, "allowed": True, "level": "declared", "reason": "RUNTIME_TASK_CONTRACT",
                "source": "registered_skill_interface_not_measured_locomotion_capability"}
    for requirement in requirements:
        row = {"skill": requirement["skill"], "profile": requirement["profile"],
               "conditions": copy.deepcopy(requirement["conditions"]), "level": "unknown",
               "allowed": False, "evidence_ids": []}
        try:
            metadata = package.metadata_provider(actor, requirement["profile"]) if package else {}
        except Exception as exc:
            metadata = {}
            row["metadata_error"] = type(exc).__name__
        if not package or any(not isinstance(metadata.get(k), str) or len(metadata[k]) != 64
                              or any(c not in "0123456789abcdef" for c in metadata[k]) for k in IDENTITIES):
            row["reason"] = "CURRENT_CAPABILITY_IDENTITIES_UNAVAILABLE"
        else:
            assessment = evaluate_capability(package.catalogue, actor, requirement["profile"],
                requirement["skill"], requirement["conditions"], require_collision_import_identity=True,
                **{key: metadata[key] for key in IDENTITIES})
            row.update(assessment_status=assessment["status"], evidence_ids=assessment["evidence_ids"],
                       reason=assessment["reason"], identities={key: metadata[key] for key in IDENTITIES})
            complete = bool(assessment["samples"]) and all(not sample["unchecked_condition_keys"]
                                                          for sample in assessment["samples"])
            row["allowed"] = complete and assessment["status"] == "supported_by_samples"
            row["level"] = "measured" if assessment["samples"] else "unknown"
            if assessment["samples"] and not complete:
                row["reason"] = "INCOMPLETE_SAMPLED_CONDITIONS"
            durations = [sample["outcome"].get("metrics", {}).get("elapsed_s") for sample in assessment["samples"]
                         if sample["outcome"]["status"] == "succeeded"]
            durations = [value for value in durations if _number(value) and value >= 0]
            if durations:
                row["sample_duration_s"] = {"count": len(durations), "minimum": min(durations),
                    "maximum": max(durations), "mean": sum(durations)/len(durations),
                    "source": "matching_point_trials_not_success_probability"}
        base["requirements"].append(row)
        base["evidence_ids"].extend(row["evidence_ids"])
    allowed = all(row["allowed"] for row in base["requirements"])
    return {**base, "allowed": allowed,
            "level": "measured" if all(row["level"] == "measured" for row in base["requirements"]) else "unknown",
            "reason": "MATCHING_MEASURED_TASK_PREREQUISITES" if allowed else "TASK_CAPABILITY_UNVERIFIED"}


def task_evidence_check(task, actor, evidence, *, now, epoch, visual_records=()):
    """Evaluate fresh predicates; a newer matching frame can repair an old anchor."""
    missing, matched = [], []
    for index, requirement in enumerate(task.get("evidence_requirements", [])):
        anchor_id = requirement.get("evidence_id")
        anchor = evidence.get(anchor_id, {})
        source_actor = requirement.get("source_actor", anchor.get("actor"))
        usable_visual = {row.get("evidence_id") for row in visual_records
            if row.get("entity_id") == requirement.get("entity_id") and row.get("identity_confirmed") and row.get("usable")}
        matches = []
        for identifier, row in evidence.items():
            if requirement.get("exact_reference") and identifier != anchor_id:
                continue
            if source_actor is not None and row.get("actor") != source_actor:
                continue
            if requirement.get("kind") == "visual_indicator" and identifier not in usable_visual:
                continue
            stamp = row.get("time", row.get("timestamp"))
            if (_number(stamp) and requirement.get("not_before_s", 0.) <= stamp <= now
                    and now-stamp <= requirement["max_age_s"] and row.get("epoch") == epoch
                    and row.get("carrier", row.get("actor")) == actor):
                matches.append((stamp, identifier))
        if matches:
            matched.append(max(matches)[1])
        else:
            local_sources = ("A", "B") if actor == "AB" else (actor,)
            refreshable = not requirement.get("exact_reference") and (source_actor is None or source_actor in local_sources)
            missing.append({"id": f"task_evidence:{task['id']}:{index}", "requirement": copy.deepcopy(requirement),
                            "locally_refreshable": refreshable,
                            "resolution": "new_local_sensor_frame" if refreshable else "matching_original_evidence_or_contract_change_required"})
    return {"allowed": not missing, "missing_requirements": missing, "evidence_ids": matched,
            "reason": "TASK_EVIDENCE_CURRENT" if not missing else "TASK_EVIDENCE_UNAVAILABLE_OR_STALE"}


class ConfigurationPlanner:
    def __init__(self, config=None):
        self.config = {"minimum_mode_hold_s": 5., "switch_penalty_s": 2.,
                       "switch_min_improvement_s": 2., "wait_interval_s": 1.,
                       "maximum_candidates_per_actor": 4, **copy.deepcopy(config or {})}
        for key in ("minimum_mode_hold_s", "switch_penalty_s", "switch_min_improvement_s", "wait_interval_s"):
            if not _number(self.config[key]) or self.config[key] < 0 or (key == "wait_interval_s" and self.config[key] == 0):
                raise ValueError("Planner costs/hold times must be finite and nonnegative")
        limit = self.config["maximum_candidates_per_actor"]
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 16:
            raise ValueError("Candidate budget must be an integer between one and sixteen")
        self.mode = None
        self.mode_since = 0.

    def update_mode(self, mode, now):
        if mode in ("SPLIT", "COMBINED") and mode != self.mode:
            self.mode, self.mode_since = mode, now

    def switch_admission(self, *, required, benefit_seconds, now):
        """A requirement is not a measured benefit; optional switches need both."""
        remaining = max(0., self.config["minimum_mode_hold_s"]-(now-self.mode_since))
        if remaining:
            return {"allowed": False, "reason": "MINIMUM_MODE_HOLD", "hold_remaining_s": remaining}
        if required:
            return {"allowed": True, "reason": "DECLARED_TASK_REQUIRES_CONFIGURATION", "hold_remaining_s": 0.}
        threshold = self.config["switch_penalty_s"]+self.config["switch_min_improvement_s"]
        if not _number(benefit_seconds) or benefit_seconds <= threshold:
            return {"allowed": False, "reason": "NO_EVIDENCED_SWITCH_IMPROVEMENT", "hold_remaining_s": 0.}
        return {"allowed": True, "reason": "ESTIMATED_BENEFIT_EXCEEDS_SWITCH_MARGIN", "hold_remaining_s": 0.}

    def snapshot(self, observation, capabilities, *, parameters=None):
        """Compare finite current offers, keeping waits distinct from completion."""
        obs, params = observation, parameters or {}
        now, mode, epoch = obs["time"], obs["mode"], obs["epoch"]
        flexible, exploration = obs.get("flexible_topology", {}), obs.get("exploration", {})
        tasks = {row["id"]: row for row in obs.get("tasks", [])}
        graph = task_graph_snapshot(list(tasks.values()), now=now, allow_external_dependencies=True)
        ready = set(graph["ready_task_ids"])
        candidates, needs = [], []
        target_mode = "SPLIT" if mode == "COMBINED" else "COMBINED"
        target_actors = ("A", "B") if target_mode == "SPLIT" else ("AB",)
        current_actors = ("AB",) if mode == "COMBINED" else ("A", "B")
        required_tasks = sorted(t for t in ready
            if any(capabilities.get(a, {}).get("tasks", {}).get(t, {}).get("allowed") for a in target_actors)
            and not any(capabilities.get(a, {}).get("tasks", {}).get(t, {}).get("allowed") for a in current_actors))
        declared_split = (mode == "COMBINED" and exploration.get("entry_crossed")
                          and flexible.get("completion_contract", {}).get("require_independent_split_mapping", False))
        required = bool(required_tasks or declared_split)
        transition_offer = exploration.get("split_offer", {}) if mode == "COMBINED" else flexible.get("dock_offer", {})
        active = [a for a, state in obs.get("robots", {}).items()
                  if a in MODULES and state.get("active") and not state.get("busy")]
        active = [a for a in active if not flexible.get("traffic_coordination", {}).get(a, {}).get("parked")]
        if (mode == "COMBINED" and flexible.get("completion_contract", {}).get("require_independent_split_mapping")
                and exploration.get("split_offer", {}).get("reason") == "WAIT_FOR_MEASURED_STOP"):
            active = []
        stable = mode in ("SPLIT", "COMBINED")

        def add(identifier, kind, commands, *, tier, seconds=None, source, evidence_ids=(),
                enabled=True, reason="CURRENT_EXECUTION_OFFER", **extra):
            row = {"id": identifier, "kind": kind, "commands": copy.deepcopy(commands),
                   "enabled": bool(enabled and stable), "reason": reason if stable else "TRANSITION_IN_PROGRESS",
                   "cost": {"estimated_seconds": seconds, "source": source,
                            "switch_penalty_s": self.config["switch_penalty_s"] if kind == "reconfigure" else 0.,
                            "energy": None, "failure_probability": None},
                   "priority_tier": tier, "evidence_ids": sorted(set(evidence_ids)), **extra}
            candidates.append(row)

        for actor in active:
            for offer in flexible.get("inspection_offers", {}).get(actor, []):
                task_id = offer.get("task_id", offer.get("command", {}).get("task_id"))
                task = tasks.get(task_id, {})
                assessment = capabilities.get(actor, {}).get("tasks", {}).get(task_id, {})
                allowed = task_id in ready and assessment.get("allowed", False)
                add(f"inspect:{actor}:{task_id}", "keep", [offer["command"]], tier=0,
                    seconds=task.get("duration"), source="declared_task_duration_not_measured_eta",
                    evidence_ids=offer.get("evidence_ids", []), enabled=offer.get("enabled", True) and allowed,
                    reason="READY_TASK_AND_LOCAL_VISUAL_OFFER" if allowed else "TASK_PRECONDITIONS_UNSATISFIED",
                    task_ids=[task_id], actor=actor)
            route_offers = exploration.get("candidates", {}).get(actor, [])
            if required:
                # Retain the required preparation offer inside the finite
                # budget even when many object viewpoints precede it.
                route_offers = sorted(route_offers, key=lambda row:
                    row.get("kind") not in ("observed_rendezvous", "observed_split_preparation"))
            for row in route_offers[:self.config["maximum_candidates_per_actor"]]:
                cost = row.get("cost")
                speed = params.get("combined_speed" if actor == "AB" else "split_speed")
                seconds = cost/speed if _number(cost) and cost >= 0 and _number(speed) and speed > 0 else None
                kind = row.get("kind", "frontier")
                observing = kind in ("observed_object_observation", "observed_object_revisit", "observed_peer_support_view")
                tier = 1 if kind in ("observed_traffic_yield", "clearance_recovery", "observed_peer_support_view") else 2 if observing else 3
                if required and kind in ("observed_rendezvous", "observed_split_preparation"):
                    tier = 1
                add("goal:"+row["id"], "observe" if observing else "keep",
                    [{"skill": "navigate", "actor": actor, "target": row["id"], "expected_epoch": epoch}],
                    tier=tier, seconds=seconds, source="observed_route_distance_over_declared_speed_not_measured_eta",
                    evidence_ids=row.get("evidence_ids", []), actor=actor, goal_xy=copy.deepcopy(row.get("xy")),
                    need_id=row.get("need_id"), candidate_kind=kind,
                    preparation_for_tasks=required_tasks if kind in ("observed_rendezvous", "observed_split_preparation") else [],
                    reason="OBSERVED_CANDIDATE_REQUIRES_EXECUTOR_RECHECK")
            if exploration.get("scan_available", {}).get(actor):
                scan = exploration.get("scan_actions", {}).get(actor, {})
                refresh_tasks = sorted(t for t in ready
                    if capabilities.get(actor, {}).get("tasks", {}).get(t, {}).get("allowed")
                    and any(row.get("locally_refreshable") for row in capabilities[actor]["tasks"][t].get("evidence_check", {}).get("missing_requirements", [])))
                needs_transition_support = required and mode == "SPLIT" and transition_offer.get("request_enabled") is False
                add("scan:"+actor, "observe", [{"skill": "observe", "actor": actor, "target": "scan", "expected_epoch": epoch}],
                    tier=2 if refresh_tasks or needs_transition_support else 4,
                    source="scan_duration_unknown_until_measured", enabled=scan.get("enabled", True),
                    actor=actor, resolves_task_predicates=refresh_tasks,
                    reason="ACQUIRE_NEW_SENSOR_EVIDENCE_NOT_A_COMPLETION_CLAIM")

        for task_id in sorted(ready):
            task = tasks[task_id]
            for actor in active:
                assessment = capabilities.get(actor, {}).get("tasks", {}).get(task_id, {})
                if not assessment.get("allowed"):
                    continue
                for missing in assessment.get("evidence_check", {}).get("missing_requirements", []):
                    needs.append({**copy.deepcopy(missing), "actor": actor, "task_id": task_id,
                        "kind": "task_evidence_predicate", "status": "requires_new_sensor_evidence",
                        "epoch": epoch, "source": "runtime_task_contract", "viewpoint_arrival_is_completion": False})
            if task.get("verification", {}).get("kind") != "visual_indicator":
                continue
            eligible = [a for a in MODULES if capabilities.get(a, {}).get("tasks", {}).get(task_id, {}).get("allowed")]
            offered = [a for a in active if any(o.get("task_id", o.get("command", {}).get("task_id")) == task_id
                      for o in flexible.get("inspection_offers", {}).get(a, []))]
            if not eligible:
                needs.append({"id": "capability:"+task_id, "task_id": task_id, "kind": "capability_evidence",
                    "status": "unknown", "resolution": "matching_independent_trials_and_current_identities_required",
                    "source": "runtime_task_contract", "observation_alone_can_resolve": False})
            elif not offered:
                needs.append({"id": "visual:"+task_id, "task_id": task_id, "kind": "fresh_local_visual_evidence",
                    "entity_id": task["verification"]["entity_id"], "eligible_actors": eligible,
                    "status": "requires_new_sensor_evidence", "epoch": epoch,
                    "source": "runtime_task_verification_contract", "viewpoint_arrival_is_completion": False})
        needs.extend(copy.deepcopy(flexible.get("execution_observation_needs", [])))

        offer = transition_offer
        command = ({"skill": "split", "actor": "AB", "expected_epoch": epoch} if mode == "COMBINED"
                   else offer.get("command", {"skill": "dock", "actor": "team", "expected_epoch": epoch}))
        admission = self.switch_admission(required=required, benefit_seconds=None, now=now)
        if mode == "SPLIT" and required and offer.get("request_command"):
            add("prepare:observed_rendezvous", "reconfigure", [offer["request_command"]], tier=1,
                source="bounded_computation_over_existing_observed_support; duration_not_measured",
                enabled=offer.get("request_enabled", True) and not obs.get("active_jobs"),
                reason="REQUIRED_TASK_NEEDS_OBSERVED_RENDEZVOUS" if offer.get("request_enabled", True) else offer.get("reason"),
                task_ids=required_tasks, target_mode="COMBINED", planning_only=True,
                new_sensor_evidence=False, switch_committed=False)
            if not offer.get("request_enabled", True):
                needs.append({"id": "support:observed_rendezvous", "kind": "rendezvous_support",
                    "task_ids": required_tasks, "status": "requires_new_sensor_evidence",
                    "epoch": epoch, "source": "bounded_observed_map_search_failure",
                    "viewpoint_arrival_is_completion": False})
        switch_enabled = offer.get("enabled", False) and admission["allowed"] and not obs.get("active_jobs")
        reason = (admission["reason"] if not admission["allowed"]
                  else offer.get("reason", "RECONFIGURATION_OFFER_UNAVAILABLE"))
        add("switch:"+target_mode, "reconfigure", [command], tier=1 if required else 2,
            seconds=params.get("split_duration" if target_mode == "SPLIT" else "dock_duration"),
            source="declared_transition_duration_not_measured_eta", evidence_ids=offer.get("evidence_ids", []),
            enabled=switch_enabled, reason="DECLARED_TASK_REQUIRES_CONFIGURATION" if switch_enabled else reason,
            target_mode=target_mode, task_ids=required_tasks,
            necessity_source="explicit_commissioning_contract" if declared_split else "task_actor_capability_constraints",
            hold_remaining_s=admission["hold_remaining_s"], minimum_improvement_s=self.config["switch_min_improvement_s"],
            benefit_seconds=None,
            benefit_scope="No optional benefit estimate; switching requires an otherwise unavailable declared task")
        add("wait", "wait", [], tier=5, seconds=self.config["wait_interval_s"],
            source="requested_recheck_interval_subject_to_scheduler", enabled=True, reason="WAIT_FOR_FEEDBACK_OR_NEW_EVIDENCE",
            wake_on=["skill_result", "new_observation", "topology_change", "task_release"],
            recheck_at=now+self.config["wait_interval_s"], scheduled_by="runner_orchestration_not_this_planner",
            is_completion=False)
        # Wait remains usable in transition, but never outranks available progress.
        candidates[-1]["enabled"] = True
        enabled = [row for row in candidates if row["enabled"]]
        chosen = min(enabled, key=lambda row: (row["priority_tier"],
            row["cost"]["estimated_seconds"]+row["cost"]["switch_penalty_s"]
            if _number(row["cost"]["estimated_seconds"]) else math.inf, row["id"]))
        return {"schema_version": 1, "epoch": epoch, "observed_at": now,
            "task_graph": graph, "candidates": candidates, "selected_id": chosen["id"],
            "observation_needs": needs, "minimum_mode_hold_s": self.config["minimum_mode_hold_s"],
            "config": copy.deepcopy(self.config), "mode_since": self.mode_since,
            "hysteresis_scope": "planner_recommendations; direct_execution_still_uses_runtime_safety_guards",
            "parameters": {key: params.get(key) for key in ("combined_speed", "split_speed", "dock_duration", "split_duration")},
            "objective": "lexicographic_task_progress_then_estimated_first_action_time",
            "scope": "finite_current_validated_offers; not a full-mission cost or global optimum",
            "execution_authority": "live_executor_rechecks_all_preconditions"}
