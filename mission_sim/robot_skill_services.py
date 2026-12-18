"""Read-only published environment views and the existing skill admission gate.

The host supplies its latest *published* mission observation. Queries never call
``observe()``, refresh a map, inspect simulator objects, or load scenario files.
This module imports neither simulator, ROS, nor model clients. It owns no jobs,
resource reservations, authorization grants, or replay registry: execution goes
through the mission's existing ``dispatch`` and execution ledger.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping


ACTORS = ("A", "B", "AB")
ROLES = ("coordinator", *ACTORS)
ACTION_SKILLS = ("explore", "navigate", "observe", "inspect", "run_motion_skill",
                 "dock", "split", "plan_rendezvous", "assemble", "wait", "cancel")


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _card(status, reason, **fields):
    return {"status": status, "available": status == "available", "reason": reason, **fields}


def rendezvous_workflow_hint(observation, role="coordinator"):
    """Explain published rendezvous offers without planning or authorizing motion."""
    flexible = observation.get("flexible_topology", {})
    protocol = flexible.get("research_protocol", {})
    phase = protocol.get("phase")
    workflow = flexible.get("reconfiguration_workflow") or {}
    assembly = flexible.get("reconfiguration_offer") or {}
    if workflow.get("status") == "RUNNING":
        result = {"phase": phase, "next_step": "wait_workflow", "workflow_id": workflow.get("id"),
            "workflow_phase": workflow.get("phase"), "workflow_status": "RUNNING",
            "reason": workflow.get("blocker") or workflow.get("reason") or "ASSEMBLY_WORKFLOW_OWNS_RENDEZVOUS_EXECUTION",
            "movement_rule": "runtime_runs_plan_staging_and_dock; do_not_dispatch_competing_motion_or_scans",
            "source": "published_reconfiguration_workflow", "execution_authorized": False}
        if role == "coordinator" and assembly.get("cancel_command"):
            result["cancel_command"] = copy.deepcopy(assembly["cancel_command"])
        return result
    if phase not in ("initial_rendezvous", "terminal_rendezvous"):
        return None
    offer = flexible.get("dock_offer", {})
    candidates = observation.get("exploration", {}).get("candidates", {})
    actors = (role,) if role in ACTORS else ("A", "B")
    staging = {actor: [row["id"] for row in candidates.get(actor, [])
                       if row.get("kind") == "observed_rendezvous"] for actor in actors}
    yields = {actor: [row["id"] for row in candidates.get(actor, [])
                      if row.get("kind") == "observed_traffic_yield"] for actor in actors}
    busy = sorted({row.get("actor") for row in observation.get("active_jobs", [])
                   if row.get("actor") in ACTORS} | {
                       actor for actor, row in observation.get("robots", {}).items()
                       if actor in ACTORS and row.get("busy")})
    has_site = bool(offer.get("node") or offer.get("rendezvous_node") or any(staging.values()))
    next_step, command = None, None
    if (not busy and assembly.get("enabled")
            and assembly.get("command", {}).get("skill") == "assemble"):
        result = {"phase": phase, "next_step": "assemble", "reason": assembly.get("reason"),
            "workflow_id": assembly.get("workflow_id"),
            "movement_rule": "one_assemble_command; runtime_runs_plan_staging_and_dock",
            "source": "published_reconfiguration_offer", "execution_authorized": False,
            "busy_actors": busy}
        if role == "coordinator":
            result["command"] = copy.deepcopy(assembly["command"])
        return result
    if isinstance(flexible.get("reconfiguration_offer"), Mapping):
        return {"phase": phase, "next_step": "wait_busy" if busy else "workflow_unavailable",
            "reason": assembly.get("reason", "ASSEMBLY_WORKFLOW_CURRENTLY_UNAVAILABLE"),
            "workflow_id": assembly.get("workflow_id", workflow.get("id")),
            "workflow_status": workflow.get("status"), "busy_actors": busy,
            "movement_rule": "read_current_blocker; do_not_manually_decompose_connected_assembly_workflow",
            "source": "published_reconfiguration_offer", "execution_authorized": False}
    if busy or offer.get("reason") == "WAIT_FOR_MEASURED_IDLE":
        next_step = "wait_busy"
    elif offer.get("enabled") and offer.get("command", {}).get("skill") == "dock":
        next_step, command = "dock", offer["command"]
    elif offer.get("request_enabled") and offer.get("request_command", {}).get("skill") == "plan_rendezvous":
        next_step, command = "plan", offer["request_command"]
    elif has_site or offer.get("reason") == "REACH_OBSERVED_STAGING_POSES":
        next_step = "navigate_current_staging"
    result = {"phase": phase, "next_step": next_step, "reason": offer.get("reason"),
        "dock_enabled": bool(offer.get("enabled")), "plan_request_enabled": bool(offer.get("request_enabled")),
        "busy_actors": busy, "current_staging_candidate_ids": staging,
        "current_traffic_yield_candidate_ids": yields,
        "site_status": "reported" if has_site else "not_reported_while_busy" if next_step == "wait_busy" else "not_reported",
        "plan_batch": "plan_rendezvous_alone_then_read_new_snapshot",
        "movement_rule": "current_staging_or_explicit_current_traffic_yield; generic_nearby_places_do_not_complete_staging",
        "missing_staging_rule": "absence_may_be_peer_or_traffic_guard; never_invent_clear_staging_or_automatically_replan",
        "source": "published_offer_cards_current_candidates_and_jobs_only", "execution_authorized": False}
    if command is not None:
        result["command"] = copy.deepcopy(command)
    return result


class SkillServiceFacade:
    """Project current service availability without creating another scheduler.

    ``snapshot_provider()`` returns the same observation the host has published
    to its agents. ``describe()["snapshot"]`` is a read token; pass it back as
    ``submit_skill(command, snapshot=token)`` when acting on a prior query. The
    Epoch and authority generation are always checked. Other revisions are
    audit metadata unless explicitly declared as dependencies. An optional age
    limit applies only to a caller-supplied snapshot, using simulation time.
    The live runtime rechecks all physical and resource guards.
    """

    def __init__(self, mission, snapshot_provider: Callable[[], Mapping | None], *,
                 max_snapshot_age_s: float | None = None):
        if not callable(snapshot_provider):
            raise TypeError("snapshot_provider must return the current published observation")
        if max_snapshot_age_s is not None and (not _finite(max_snapshot_age_s) or max_snapshot_age_s <= 0):
            raise ValueError("max_snapshot_age_s must be finite and positive")
        self._mission = mission
        self._snapshot_provider = snapshot_provider
        self._max_snapshot_age_s = float(max_snapshot_age_s) if max_snapshot_age_s is not None else None

    @staticmethod
    def _token(observation):
        topology = observation.get("topology_snapshot", {})
        topology = topology if isinstance(topology, Mapping) else {}
        authority = observation.get("authority", {})
        authority = authority if isinstance(authority, Mapping) else {}
        revisions = {}
        for field, section in (("environment_revision", "shared_environment"),
                               ("perception_revision", "perception")):
            value = observation.get(section)
            revisions[field] = value.get("revision") if isinstance(value, Mapping) else None
        exploration = observation.get("exploration")
        mapping = exploration.get("map") if isinstance(exploration, Mapping) else None
        return {"time": observation.get("time"), "epoch": observation.get("epoch"),
                "authority_generation": authority.get("generation"),
                "topology_revision": topology.get("topology_revision", topology.get("revision")),
                "map_revision": mapping.get("revision") if isinstance(mapping, Mapping) else None,
                **revisions}

    def _read(self, role):
        if role not in ROLES:
            return None, {"ok": False, "reason": "UNKNOWN_ROLE"}
        published = self._snapshot_provider()
        if not isinstance(published, Mapping) or not published:
            return None, {"ok": False, "reason": "PUBLISHED_SNAPSHOT_UNAVAILABLE"}
        observation = copy.deepcopy(dict(published))
        token = self._token(observation)
        if (not _finite(token["time"]) or isinstance(token["epoch"], bool)
                or not isinstance(token["epoch"], int)
                or isinstance(token["authority_generation"], bool)
                or not isinstance(token["authority_generation"], int)):
            return None, {"ok": False, "reason": "PUBLISHED_AUTHORITY_UNAVAILABLE"}
        return observation, None

    def _freshness(self, observation):
        token = self._token(observation)
        if token["epoch"] != getattr(self._mission, "epoch", None):
            return "STALE_EPOCH"
        if token["authority_generation"] != getattr(self._mission, "authority_generation", None):
            return "STALE_AUTHORITY"
        return None

    def _backend(self, observation):
        name = observation.get("execution_backend")
        ledger = getattr(self._mission, "execution_ledger", None)
        if (not callable(getattr(self._mission, "dispatch", None))
                or ledger is None or name not in (None, "live_feedback")):
            return _card("not_connected", "LIVE_FEEDBACK_BACKEND_NOT_CONNECTED")
        return _card("available", "EXISTING_MISSION_DISPATCH", name=name or "unknown",
                     adapter_state="published" if name else "backend_name_not_published")

    @staticmethod
    def _map(observation, role):
        view = observation.get("perception", {}).get("roles", {}).get(role, {})
        exploration = view.get("exploration", {})
        return exploration.get("shared_map", exploration.get("map",
            observation.get("exploration", {}).get("map")))

    def _actor(self, observation, actor, *, idle=False):
        backend = self._backend(observation)
        if not backend["available"]:
            return backend
        stale = self._freshness(observation)
        if stale:
            return _card("unavailable", stale)
        topology = observation.get("topology_snapshot", {})
        robot = observation.get("robots", {}).get(actor, {})
        if actor not in topology.get("active_workers", []) or not robot.get("active"):
            return _card("unavailable", "INACTIVE_TOPOLOGY_WORKER")
        pose = robot.get("pose")
        if (not robot.get("measured") or not isinstance(pose, (list, tuple))
                or len(pose) != 3 or not all(_finite(v) for v in pose)):
            return _card("unavailable", "MEASURED_POSE_UNAVAILABLE")
        if observation.get("fatal_error"):
            return _card("unavailable", "EPISODE_ABORTED_UNSAFE_STATE")
        if idle and robot.get("busy"):
            return _card("unavailable", "RESOURCE_BUSY")
        return _card("available", "PUBLISHED_MEASURED_WORKER")

    def _availability(self, observation, skill, actor):
        if skill in ("wait", "cancel"):
            stale = self._freshness(observation)
            return _card("unavailable", stale) if stale else self._backend(observation)
        base = self._actor(observation, actor, idle=skill not in ("wait", "cancel"))
        if not base["available"]:
            return base
        exploration = observation.get("exploration", {})
        flexible = observation.get("flexible_topology", {})
        if skill == "explore":
            if "exploration" not in observation:
                return _card("not_connected", "EXPLORATION_BACKEND_NOT_CONNECTED")
            candidates = [row for row in exploration.get("candidates", {}).get(actor, [])
                          if row.get("kind") != "observed_navigation_goal"]
            return _card("available" if candidates else "unavailable",
                         "PUBLISHED_OBSERVED_CANDIDATES" if candidates else "NO_CURRENT_EXPLORATION_CANDIDATE")
        if skill == "navigate":
            return _card("available", "EXISTING_MISSION_NAVIGATION_DISPATCH")
        if skill == "observe":
            if "perception" not in observation:
                return _card("not_connected", "OBSERVATION_BACKEND_NOT_CONNECTED")
            offer = exploration.get("scan_actions", {}).get(actor)
            if offer is not None:
                return _card("available" if offer.get("enabled") else "unavailable",
                             offer.get("reason", "PUBLISHED_SCAN_AFFORDANCE"))
            return _card("available", "GROUNDED_OBSERVATION_DISPATCH")
        if skill == "inspect":
            offers = flexible.get("inspection_offers", {}).get(actor)
            if offers is not None:
                enabled = any(row.get("enabled") for row in offers)
                return _card("available" if enabled else "unavailable",
                             "PUBLISHED_INSPECTION_OFFER" if enabled else "NO_CURRENT_INSPECTION_OFFER")
            return _card("available", "RUNTIME_TASK_VERIFICATION_REQUIRED")
        if skill == "run_motion_skill":
            protocol = flexible.get("research_protocol", {})
            if (protocol.get("topology_choice", {}).get("require_initial_split_mapping")
                    and protocol.get("phase") in ("room_mapping", "initial_independent_mapping", "initial_rendezvous")):
                return _card("unavailable", "INITIAL_SPLIT_MAPPING_AND_REASSEMBLY_PENDING")
            if "motion_skills" not in observation:
                return _card("not_connected", "CONDITIONAL_MOTION_BACKEND_NOT_CONNECTED")
            rows = [row for row in observation["motion_skills"] if row.get("actor") == actor]
            enabled = any(row.get("enabled") for row in rows)
            return _card("available" if enabled else "unavailable",
                         "PUBLISHED_CONDITIONAL_MOTION_SEGMENT" if enabled else "NO_ENABLED_MOTION_SEGMENT")
        if skill in ("dock", "plan_rendezvous", "assemble"):
            if actor == "AB":
                return _card("unavailable", "REQUIRES_SPLIT_TEAM")
            for member in ("A", "B"):
                team = self._actor(observation, member, idle=True)
                if not team["available"]:
                    return team
            if skill == "assemble":
                offer = flexible.get("reconfiguration_offer")
                if not isinstance(offer, Mapping):
                    return _card("not_connected", "ASSEMBLY_WORKFLOW_NOT_CONNECTED")
                return _card("available" if offer.get("enabled") else "unavailable",
                             offer.get("reason", "PUBLISHED_ASSEMBLY_WORKFLOW_OFFER"))
            if skill == "plan_rendezvous":
                offer = flexible.get("dock_offer", {})
                if "request_enabled" in offer:
                    return _card("available" if offer["request_enabled"] else "unavailable",
                                 offer.get("reason", "PUBLISHED_RENDEZVOUS_REQUEST_OFFER"))
                return (_card("available", "EXISTING_RENDEZVOUS_PLANNER") if flexible else
                        _card("not_connected", "RENDEZVOUS_PLANNER_NOT_CONNECTED"))
            offer = flexible.get("dock_offer")
            if offer is not None:
                return _card("available" if offer.get("enabled") else "unavailable",
                             offer.get("reason", "PUBLISHED_DOCK_OFFER"))
            return _card("available", "RUNTIME_DOCK_GUARDS_REQUIRED")
        if skill == "split":
            if actor != "AB":
                return _card("unavailable", "REQUIRES_COMBINED_ACTOR")
            offer = exploration.get("split_offer")
            if offer is not None:
                return _card("available" if offer.get("enabled") else "unavailable",
                             offer.get("reason", "PUBLISHED_SPLIT_OFFER"))
            return _card("available", "RUNTIME_SPLIT_GUARDS_REQUIRED")
        return _card("available", "EXISTING_RUNTIME_CONTROL")

    def health(self, role="coordinator"):
        observation, error = self._read(role)
        if error:
            return error
        stale = self._freshness(observation)
        backend = self._backend(observation)
        return {"ok": stale is None and backend["available"],
                "reason": stale or backend["reason"], "role": role,
                "snapshot": self._token(observation), "read_only": True,
                "execution_backend": backend,
                "active_workers": copy.deepcopy(observation.get("topology_snapshot", {}).get("active_workers", [])),
                "actors": {actor: self._actor(observation, actor) for actor in ACTORS},
                "nav2": _card("not_connected", "NAV2_ADAPTER_NOT_CONNECTED"),
                "slam": _card("not_connected", "LOCALIZATION_IS_DECLARED_IDEAL_POSE_NOT_SLAM")}

    def describe(self, role="coordinator"):
        observation, error = self._read(role)
        if error:
            return error
        actors = {actor: self._actor(observation, actor) for actor in ACTORS}
        mapping = self._map(observation, role)
        groups = {"explore": "exploration", "navigate": "goal_navigation",
                  "observe": "observation", "inspect": "observation",
                  "run_motion_skill": "terrain", "dock": "reconfiguration",
                  "split": "reconfiguration", "plan_rendezvous": "planning", "assemble": "reconfiguration",
                  "wait": "runtime_control", "cancel": "runtime_control"}
        return {"ok": True, "role": role, "snapshot": self._token(observation),
                "read_only": True, "source": "current_published_mission_observation",
                "rendezvous_workflow_hint": rendezvous_workflow_hint(observation, role),
                "resident_services": {
                    "localization": {"kind": "resident", "method": "query_pose",
                        "source": "published_measured_ideal_map_pose", "slam": False, "actors": actors},
                    "mapping": {"kind": "resident", "method": "query_map",
                        "source": "published_shared_observed_map", "actors": {
                            actor: (copy.deepcopy(card) if not card["available"] or mapping is not None else
                                    _card("not_connected", "OBSERVED_MAP_NOT_CONNECTED"))
                            for actor, card in actors.items()}},
                    "nav2": _card("not_connected", "NAV2_ADAPTER_NOT_CONNECTED"),
                    "slam": _card("not_connected", "LOCALIZATION_IS_DECLARED_IDEAL_POSE_NOT_SLAM")},
                "actions": {skill: {"kind": "action", "group": groups[skill],
                    "dispatch_skill": "navigate" if skill == "explore" else skill,
                    "authorization": "coordinator_only" if skill in ("dock", "plan_rendezvous", "assemble") else "own_actor_or_coordinator",
                    "actors": {actor: self._availability(observation, skill, actor) for actor in ACTORS}}
                    for skill in ACTION_SKILLS}}

    def query_pose(self, actor, role="coordinator"):
        observation, error = self._read(role)
        if error:
            return error
        if actor not in ACTORS:
            return {"ok": False, "reason": "UNKNOWN_ACTOR"}
        card = self._actor(observation, actor)
        return {"ok": card["available"], **card, "actor": actor,
                "pose": copy.deepcopy(observation["robots"][actor].get("pose")) if card["available"] else None,
                "snapshot": self._token(observation), "read_only": True,
                "source": "published_measured_ideal_map_pose", "slam": False}

    def query_map(self, role="coordinator"):
        observation, error = self._read(role)
        if error:
            return error
        stale = self._freshness(observation)
        if stale:
            return {"ok": False, "reason": stale, "snapshot": self._token(observation)}
        mapping = self._map(observation, role)
        view = observation.get("perception", {}).get("roles", {}).get(role, {})
        return {"ok": mapping is not None, "reason": "PUBLISHED_OBSERVED_MAP" if mapping is not None else "OBSERVED_MAP_NOT_CONNECTED",
                "map": copy.deepcopy(mapping),
                "shared_environment": copy.deepcopy(view.get("shared_environment", observation.get("shared_environment"))),
                "declared_graph": copy.deepcopy(view.get("graph", observation.get("graph"))),
                "snapshot": self._token(observation), "read_only": True,
                "source": "current_published_mission_observation"}

    def submit_skill(self, command, *, role="coordinator", snapshot=None, dependencies=None):
        """Validate a published decision context, then call only mission.dispatch.

        ``explore`` is an explicit alias for navigating to a currently published
        candidate ID. No goal, route, evidence, or command authorization is
        invented here. Optional command backend must name ``live_feedback``.
        ``dependencies`` maps selected revision token fields to expected values;
        unrelated map updates and ordinary control ticks do not revoke a goal.
        """
        def reject(reason):
            identity = {key: copy.deepcopy(command[key]) for key in ("command_id", "decision_id")
                        if isinstance(command, Mapping) and key in command}
            return {"accepted": False, "reason": reason, **identity}

        observation, error = self._read(role)
        if error:
            return reject(error["reason"])
        if not isinstance(command, Mapping):
            return reject("INVALID_COMMAND")
        current = self._token(observation)
        if snapshot is not None:
            if not isinstance(snapshot, Mapping):
                return reject("INVALID_SNAPSHOT_TOKEN")
            supplied = self._token(snapshot) if "authority" in snapshot else dict(snapshot)
            if any(isinstance(supplied.get(field), bool) or not isinstance(supplied.get(field), int)
                   for field in ("epoch", "authority_generation")):
                return reject("INVALID_SNAPSHOT_TOKEN")
            if supplied.get("epoch") != current["epoch"]:
                return reject("STALE_EPOCH")
            if supplied.get("authority_generation") != current["authority_generation"]:
                return reject("STALE_AUTHORITY")
            if self._max_snapshot_age_s is not None:
                observed_at, now = supplied.get("time"), getattr(self._mission, "time", None)
                if (not _finite(observed_at) or not _finite(now) or observed_at > now + 1e-6
                        or now - observed_at > self._max_snapshot_age_s):
                    return reject("STALE_SNAPSHOT")
        revision_fields = ("topology_revision", "map_revision", "environment_revision", "perception_revision")
        if dependencies is not None and (not isinstance(dependencies, Mapping)
                or any(field not in revision_fields for field in dependencies)):
            return reject("INVALID_SNAPSHOT_DEPENDENCIES")
        required = dict(dependencies or {})
        required.update({field: command["expected_" + field] for field in revision_fields if "expected_" + field in command})
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in required.values()):
            return reject("INVALID_SNAPSHOT_DEPENDENCIES")
        if any(current[field] is None for field in required):
            return reject("SNAPSHOT_DEPENDENCY_UNAVAILABLE")
        if any(current[field] != value for field, value in required.items()):
            return reject("STALE_SNAPSHOT_DEPENDENCY")
        stale = self._freshness(observation)
        if stale:
            return reject(stale)
        skill, actor = command.get("skill"), command.get("actor")
        if skill not in ACTION_SKILLS:
            return reject("UNKNOWN_SKILL")
        if command.get("backend", "live_feedback") != "live_feedback":
            return reject("BACKEND_NOT_CONNECTED")
        if "expected_epoch" in command and (isinstance(command["expected_epoch"], bool)
                or not isinstance(command["expected_epoch"], int) or command["expected_epoch"] != current["epoch"]):
            return reject("STALE_EPOCH")
        generation = command.get("expected_authority_generation", current["authority_generation"])
        if isinstance(generation, bool) or not isinstance(generation, int) or generation != current["authority_generation"]:
            return reject("STALE_AUTHORITY")
        workflow = observation.get("flexible_topology", {}).get("reconfiguration_workflow") or {}
        workflow_cancel = bool(skill == "cancel" and workflow.get("id")
                               and workflow["id"] == command.get("job_id"))
        if workflow_cancel:
            if role != "coordinator":
                return reject("ROLE_NOT_AUTHORIZED_FOR_TEAM_ACTION")
            checked_actor = "A"
        elif skill in ("dock", "plan_rendezvous", "assemble"):
            if role != "coordinator":
                return reject("ROLE_NOT_AUTHORIZED_FOR_TEAM_ACTION")
            if actor != "team":
                return reject("TEAM_ACTOR_REQUIRED")
            checked_actor = "A"
        elif skill in ("wait", "cancel") and actor == "team" and role == "coordinator":
            checked_actor = "A"
        else:
            if actor not in ACTORS:
                return reject("UNKNOWN_ACTOR")
            if role != "coordinator" and role != actor:
                return reject("ROLE_NOT_AUTHORIZED_FOR_ACTOR")
            checked_actor = actor
        issuer = command.get("issuer", role)
        if issuer != role:
            return reject("ISSUER_ROLE_MISMATCH")
        admitted = copy.deepcopy(dict(command))
        admitted.update(skill="navigate" if skill == "explore" else skill,
                        expected_epoch=current["epoch"],
                        expected_authority_generation=current["authority_generation"], issuer=role)
        admitted.pop("backend", None)
        ledger = getattr(self._mission, "execution_ledger", None)
        if "command_id" in admitted and callable(getattr(ledger, "previous", None)):
            try:
                previous = ledger.previous(admitted)
            except (ValueError, TypeError):
                previous = None
            if previous is not None:
                if not self._backend(observation)["available"]:
                    return reject("LIVE_FEEDBACK_BACKEND_NOT_CONNECTED")
                return copy.deepcopy(self._mission.dispatch(admitted))
        card = self._availability(observation, skill, checked_actor)
        if not card["available"]:
            return reject(card["reason"])
        if skill == "cancel" and not workflow_cancel:
            job = next((row for row in observation.get("active_jobs", []) if row.get("id") == command.get("job_id")), None)
            if job is None:
                return reject("UNKNOWN_JOB")
            if role != "coordinator" and job.get("actor") != role:
                return reject("ROLE_NOT_AUTHORIZED_FOR_JOB")
        if skill == "explore":
            candidates = observation.get("exploration", {}).get("candidates", {}).get(actor, [])
            if not any(row.get("id") == command.get("target")
                       and row.get("kind") != "observed_navigation_goal" for row in candidates):
                return reject("UNKNOWN_CURRENT_EXPLORATION_CANDIDATE")
        if skill == "run_motion_skill":
            rows = observation.get("motion_skills", [])
            if not any(row.get("id") == command.get("target") and row.get("actor") == actor
                       and row.get("enabled") for row in rows):
                return reject("MOTION_SEGMENT_NOT_ENABLED")
        if "command_id" not in admitted:
            if not callable(getattr(ledger, "next_command_id", None)):
                return reject("EXECUTION_LEDGER_NOT_CONNECTED")
            admitted["command_id"] = ledger.next_command_id()
        return copy.deepcopy(self._mission.dispatch(admitted))


def publish_skill_directory(mission, observation, *, nav2_status=None):
    """Attach a truthful directory to an already acquired public snapshot.

    Build metadata from small public fields: do not copy dense configuration
    grids once per role, refresh sensors, or introduce another authority store.
    """
    keys = ("time", "epoch", "mode", "authority", "authority_generation", "topology_snapshot",
            "robots", "active_jobs", "fatal_error", "execution_backend", "exploration",
            "flexible_topology", "motion_skills")
    base = {k: observation[k] for k in keys if k in observation}
    # Shared-world item payloads and private geometry are unnecessary for a
    # skill availability directory; mapping uses its published summary only.
    base["perception"] = {"revision": observation.get("perception", {}).get("revision"),
                           "roles": {}}
    directory = SkillServiceFacade(mission, lambda: base).describe()
    navigation_execution = observation.get("navigation_execution")
    if navigation_execution is None:
        status_query = getattr(mission, "navigation_execution_status", None)
        if callable(status_query):
            navigation_execution = status_query()
    if isinstance(navigation_execution, Mapping) and directory.get("ok"):
        directory["actions"]["navigate"]["execution_contract"] = copy.deepcopy(navigation_execution)
    if nav2_status is not None and directory.get("ok"):
        directory["resident_services"]["nav2"] = copy.deepcopy(nav2_status)
    observation["robot_services"] = directory
    for role, view in observation.get("perception", {}).get("roles", {}).items():
        if role not in ROLES:
            continue
        view["robot_services"] = copy.deepcopy(directory)
        view["robot_services"]["role"] = role
        view["robot_services"]["rendezvous_workflow_hint"] = rendezvous_workflow_hint(observation, role)
    return observation


def skill_directory_index(directory):
    """Small model index; full published details stay in the query tool."""
    if not isinstance(directory, Mapping) or not directory.get("ok"):
        return {"status": "not_published"}
    resident = directory.get("resident_services", {})
    return {"source": directory.get("source"), "snapshot": copy.deepcopy(directory.get("snapshot")),
            "rendezvous_workflow_hint": copy.deepcopy(directory.get("rendezvous_workflow_hint")),
            "resident_services": {name: {key: copy.deepcopy(row[key]) for key in
                ("status", "reason", "source", "slam", "scope", "controller_connected") if key in row}
                for name, row in resident.items()},
            "actions": {name: {"group": row.get("group"), "available_actors": [actor for actor, card in
                row.get("actors", {}).items() if card.get("available")],
                "authorization": row.get("authorization")}
                for name, row in directory.get("actions", {}).items()},
            "detail_access": "query_robot_services; read-only frozen directory, not motion permission"}
