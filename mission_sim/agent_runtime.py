"""Small, simulator-independent contracts for extensible robot agent roles.

This is an in-process protocol, not a distributed transport or a model SDK.
Sensor services publish observations; language agents publish proposals.  The
robot executor remains the authority for physical preconditions and completion.
All clock values are supplied by the caller (normally mission/simulation time).
"""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict, dataclass, field
import json
import math
import threading
from typing import Any, ClassVar, Mapping

from .orchestration import authority_generation


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ValueError(f"{name} must be a nonempty identifier of at most 256 characters")
    return value


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (positive and value <= 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return float(value)


def _version(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _json_copy(value: Any) -> Any:
    # Check the wire contract, including NaN and objects that json cannot send.
    return json.loads(json.dumps(value, allow_nan=False, ensure_ascii=False))


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{name} must be a sequence of nonempty strings")
    return tuple(value)


def _mapping(value: Any, name: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object")
    return _json_copy(value)


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    role: str
    robot_ids: tuple[str, ...] = ()
    actor_id: str | None = None
    subscriptions: tuple[str, ...] = ("*",)
    tools: tuple[str, ...] = ()
    publish_types: tuple[str, ...] = ("action_proposal", "task_status")
    timeout_s: float = 45.0
    max_calls: int = 90
    memory_turns: int = 3
    can_publish_observations: bool = False
    failure_limit: int = 3

    def __post_init__(self):
        _identifier(self.agent_id, "agent_id")
        _identifier(self.role, "role")
        if self.actor_id is not None:
            _identifier(self.actor_id, "actor_id")
        for name in ("robot_ids", "subscriptions", "tools", "publish_types"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)):
                raise ValueError(f"{name} must be a sequence")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} contains duplicates")
            for value in values:
                _identifier(value, name)
            object.__setattr__(self, name, tuple(values))
        _number(self.timeout_s, "timeout_s", positive=True)
        for name in ("max_calls", "memory_turns", "failure_limit"):
            if _version(getattr(self, name), name) < 1:
                raise ValueError(f"{name} must be positive")
        if not isinstance(self.can_publish_observations, bool):
            raise ValueError("can_publish_observations must be boolean")


class AgentRegistry:
    """Role registration, private bounded history, budgets and failure state."""

    def __init__(self):
        self._specs: dict[str, AgentSpec] = {}
        self._histories: dict[str, deque] = {}
        self._states: dict[str, dict] = {}
        self.failures: list[dict] = []

    def register(self, spec: AgentSpec) -> None:
        if not isinstance(spec, AgentSpec):
            raise TypeError("register requires AgentSpec")
        if spec.agent_id in self._specs:
            raise ValueError("agent already registered")
        self._specs[spec.agent_id] = spec
        self._histories[spec.agent_id] = deque(maxlen=spec.memory_turns)
        self._states[spec.agent_id] = dict(calls=0, active_call=None, failure_streak=0)

    def get(self, agent_id: str) -> AgentSpec:
        return self._specs[agent_id]

    def ids(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def specs(self) -> list[dict]:
        return [asdict(spec) for spec in self._specs.values()]

    def allows_tool(self, agent_id: str, tool_name: str) -> bool:
        _identifier(tool_name, "tool_name")
        return tool_name in self.get(agent_id).tools

    def append_memory(self, agent_id: str, record: Mapping) -> None:
        self.get(agent_id)
        self._histories[agent_id].append(_json_copy(record))

    def history(self, agent_id: str) -> list[dict]:
        self.get(agent_id)
        return copy.deepcopy(list(self._histories[agent_id]))

    def status(self, agent_id: str) -> dict:
        spec, state = self.get(agent_id), self._states[agent_id]
        status = ("suspended" if state.get("lifecycle") == "suspended" else
                  "busy" if state["active_call"] else "budget_exhausted" if state["calls"] >= spec.max_calls
                  else "degraded" if state["failure_streak"] >= spec.failure_limit else "ready")
        return {"agent_id": agent_id, "status": status, **copy.deepcopy(state)}

    def set_activation(self, agent_id: str, active: bool, epoch: int) -> None:
        """Suspend scheduling without deleting identity, private memory or budget."""
        self.get(agent_id)
        _version(epoch, "epoch")
        state = self._states[agent_id]
        if epoch < state.get("topology_epoch", -1):
            raise ValueError("activation epoch cannot move backwards")
        state.update(lifecycle="active" if active else "suspended", topology_epoch=epoch)
        if not active:
            state["active_call"] = None

    def fallback_candidates(self, *, exclude=(), role: str | None = None) -> list[str]:
        return [agent_id for agent_id in self.ids() if agent_id not in exclude
                and (role is None or self.get(agent_id).role == role)
                and self.status(agent_id)["status"] == "ready"]

    def begin_call(self, agent_id: str, now: float) -> dict:
        _number(now, "now")
        status = self.status(agent_id)
        if status["status"] != "ready":
            return {"accepted": False, "reason": status["status"].upper()}
        state = self._states[agent_id]
        state["calls"] += 1
        call = {"id": f"call:{agent_id}:{state['calls']}", "started_at": now,
                "deadline": now + self.get(agent_id).timeout_s}
        state["active_call"] = call
        return {"accepted": True, "reason": "STARTED", **copy.deepcopy(call)}

    def record_failure(self, agent_id: str, reason: str, now: float, *, call_id: str | None = None) -> dict:
        self.get(agent_id)
        _number(now, "now")
        _identifier(reason, "reason")
        self._states[agent_id]["failure_streak"] += 1
        record = {"agent_id": agent_id, "reason": reason, "time": now, "call_id": call_id}
        self.failures.append(record)
        return copy.deepcopy(record)

    def finish_call(self, agent_id: str, call_id: str, now: float, *, result=None, error: str | None = None) -> dict:
        _number(now, "now")
        state = self._states[agent_id]
        call = state["active_call"]
        if call is None or call["id"] != call_id:
            return {"accepted": False, "reason": "STALE_CALL"}
        if now < call["started_at"]:
            raise ValueError("call completion precedes its start")
        state["active_call"] = None
        if now > call["deadline"] or error is not None:
            reason = "ROLE_TIMEOUT" if now > call["deadline"] else error
            self.record_failure(agent_id, reason, now, call_id=call_id)
            return {"accepted": False, "reason": reason}
        state["failure_streak"] = 0
        return {"accepted": True, "reason": "COMPLETED", "result": _json_copy(result)}

    def expire_calls(self, now: float) -> list[dict]:
        _number(now, "now")
        expired = []
        for agent_id, state in self._states.items():
            call = state["active_call"]
            if call is not None and now > call["deadline"]:
                state["active_call"] = None
                expired.append(self.record_failure(agent_id, "ROLE_TIMEOUT", now, call_id=call["id"]))
        return expired

    def recover(self, agent_id: str) -> None:
        self.get(agent_id)
        self._states[agent_id]["failure_streak"] = 0


class TopologyLifecycle:
    """Feedback-driven role scheduling and public, structured handovers.

    This does not grant actuator leases. Epoch invalidation can run while a
    model request is outstanding; its generation token then revokes the reply.
    """
    stable_modes = ("SPLIT", "COMBINED")

    def __init__(self):
        self._lock = threading.RLock()
        self.epoch = -1
        self.mode = None
        self.generation = 0
        self.feedback_barrier_time = -1.
        self.active_workers = ()
        self.events = []
        self.handover = {}
        self._evidence = {}
        self._failures = {}
        self.authority_generation = None

    def invalidate(self, epoch: int, *, phase=None, observed_at=None, authority_generation=None) -> None:
        _version(epoch, "epoch")
        with self._lock:
            if epoch < self.epoch:
                return
            if authority_generation is not None:
                _version(authority_generation, "authority_generation")
                if self.authority_generation is not None and authority_generation < self.authority_generation:
                    return
            changed_authority = authority_generation is not None and authority_generation != self.authority_generation
            if epoch > self.epoch or (phase is not None and phase != self.mode) or changed_authority:
                if observed_at is not None:
                    self.feedback_barrier_time = max(self.feedback_barrier_time, _number(observed_at, "observed_at"))
                self.epoch = epoch
                if authority_generation is not None:
                    self.authority_generation = authority_generation
                self.mode = phase if phase is not None else self.mode
                self.active_workers = ()
                self.generation += 1
                self.events.append({"type": "topology_authority_invalidated", "epoch": epoch,
                                    "mode": self.mode, "generation": self.generation,
                                    "authority_generation": self.authority_generation})

    def update(self, observation: dict, bindings: Mapping[str, str | None]) -> int:
        epoch, mode = observation["epoch"], observation["mode"]
        _version(epoch, "epoch")
        authority = authority_generation(observation)
        with self._lock:
            if epoch < self.epoch or (epoch == self.epoch and observation.get("time", 0.) < self.feedback_barrier_time-1e-9):
                return -1
            if self.authority_generation is not None and (authority is None or authority < self.authority_generation):
                return -1
            snapshot = observation.get("topology_snapshot", {})
            enabled_actors = snapshot.get("active_workers")
            active = []
            for role, actor in bindings.items():
                if actor is None:
                    active.append(role)
                elif (mode in self.stable_modes and observation.get("robots", {}).get(actor, {}).get("active")
                      and (enabled_actors is None or actor in enabled_actors)):
                    if actor not in ("A", "B", "AB") or ((actor == "AB") == (mode == "COMBINED")):
                        active.append(role)
            changed = (epoch, mode, tuple(active), authority) != (self.epoch, self.mode, self.active_workers, self.authority_generation)
            for identifier, record in observation.get("perception", {}).get("roles", {}).get("coordinator", {}).get("evidence", {}).items():
                self._evidence[identifier] = {"id": identifier, **{k: copy.deepcopy(record[k]) for k in
                    ("actor", "time", "timestamp", "epoch", "carrier") if k in record}}
            self._evidence = dict(list(self._evidence.items())[-192:])
            for record in observation.get("recent_results", []):
                if record.get("status") not in (None, "SUCCEEDED") or record.get("type") == "command_rejected":
                    key = str((record.get("job_id"), record.get("time"), record.get("reason")))
                    self._failures[key] = {k: copy.deepcopy(record[k]) for k in
                        ("job_id", "actor", "skill", "time", "epoch", "status", "reason") if k in record}
            self._failures = dict(list(self._failures.items())[-24:])
            if changed:
                previous = {"mode": self.mode, "epoch": self.epoch, "active_workers": list(self.active_workers)}
                self.epoch, self.mode, self.active_workers = epoch, mode, tuple(active)
                self.authority_generation = authority
                self.generation += 1
                self.handover = {"from": previous, "to": {"mode": mode, "epoch": epoch, "active_workers": active},
                    "time": observation.get("time"), "generation": self.generation,
                    "map_revision": observation.get("perception", {}).get("revision"),
                    "tasks": [{k: copy.deepcopy(task[k]) for k in
                        ("id", "status", "revision", "task_revision", "completed_by", "requires", "verification") if k in task}
                        for task in observation.get("tasks", [])][-32:],
                    "evidence_refs": list(self._evidence.values()), "failure_summary": list(self._failures.values()),
                    "invalidated": ["old_epoch_action_proposals", "old_actor_execution_authority", "unverified_routes_and_preconditions"],
                    "private_contexts_transferred": False, "authority": "runtime_measured_feedback",
                    "authority_generation": authority, "topology_revision": snapshot.get("revision")}
                self.events.append({"type": "topology_handover", **copy.deepcopy(self.handover)})
            return self.generation

    def current(self, token: int, epoch: int) -> bool:
        with self._lock:
            return token == self.generation and epoch == self.epoch

    def context(self, view_role: str) -> dict:
        with self._lock:
            result = copy.deepcopy(self.handover)
            if view_role in ("A", "B"):
                result["evidence_refs"] = [record for record in result.get("evidence_refs", []) if record.get("actor") == view_role]
            return result

    def commit_current(self, token, epoch, commit) -> bool:
        """Commit private context atomically against feedback invalidation."""
        with self._lock:
            if not self.current(token, epoch):
                return False
            commit()
            return True


@dataclass(frozen=True, kw_only=True)
class AgentMessage:
    message_id: str
    sender: str
    created_at: float
    epoch: int
    recipient: str = "team"
    ttl_s: float = 15.0
    map_revision: int = 0
    task_id: str | None = None
    task_revision: int = 0
    evidence_ids: tuple[str, ...] = ()
    decision_id: str | None = None
    correlation_id: str | None = None
    causation_id: str | None = None
    authority_generation: int | None = None
    observed_at: float | None = None
    kind: ClassVar[str] = "message"

    def __post_init__(self):
        for name in ("message_id", "sender", "recipient"):
            _identifier(getattr(self, name), name)
        _number(self.created_at, "created_at")
        _number(self.ttl_s, "ttl_s", positive=True)
        for name in ("epoch", "map_revision", "task_revision"):
            _version(getattr(self, name), name)
        if self.task_id is not None:
            _identifier(self.task_id, "task_id")
        for name in ("decision_id", "correlation_id", "causation_id"):
            if getattr(self, name) is not None:
                _identifier(getattr(self, name), name)
        if self.authority_generation is not None:
            _version(self.authority_generation, "authority_generation")
        if self.observed_at is not None:
            _number(self.observed_at, "observed_at")
            if self.observed_at > self.created_at:
                raise ValueError("observation cannot follow message creation")
        object.__setattr__(self, "evidence_ids", _strings(self.evidence_ids, "evidence_ids"))
        for identifier in self.evidence_ids:
            _identifier(identifier, "evidence_id")
        _json_copy(asdict(self))

    def to_dict(self) -> dict:
        return {"kind": self.kind, **_json_copy(asdict(self))}


@dataclass(frozen=True, kw_only=True)
class ObservationReport(AgentMessage):
    observations: dict[str, Any] = field(default_factory=dict)
    unknowns: tuple[str, ...] = ()
    kind: ClassVar[str] = "observation_report"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "observations", _mapping(self.observations, "observations"))
        object.__setattr__(self, "unknowns", _strings(self.unknowns, "unknowns"))
        if self.observations and not self.evidence_ids:
            raise ValueError("observations require evidence_ids")


@dataclass(frozen=True, kw_only=True)
class ActionProposal(AgentMessage):
    actions: tuple[dict, ...] = ()
    reason: str = ""
    missing_preconditions: tuple[str, ...] = ()
    observation_requests: tuple[dict, ...] = ()
    source_decision_id: str | None = None
    kind: ClassVar[str] = "action_proposal"

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.actions, (tuple, list)):
            raise ValueError("actions must be a sequence")
        object.__setattr__(self, "actions", tuple(_mapping(row, "action") for row in self.actions))
        object.__setattr__(self, "missing_preconditions", _strings(self.missing_preconditions, "missing_preconditions"))
        object.__setattr__(self, "observation_requests", tuple(_mapping(row, "observation_request") for row in self.observation_requests))
        if self.source_decision_id is not None:
            _identifier(self.source_decision_id, "source_decision_id")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")


@dataclass(frozen=True, kw_only=True)
class TaskAssignment(AgentMessage):
    objective: dict[str, Any] = field(default_factory=dict)
    completion_contract: dict[str, Any] = field(default_factory=dict)
    resources: tuple[str, ...] = ()
    kind: ClassVar[str] = "task_assignment"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "objective", _mapping(self.objective, "objective"))
        object.__setattr__(self, "completion_contract", _mapping(self.completion_contract, "completion_contract"))
        object.__setattr__(self, "resources", _strings(self.resources, "resources"))


@dataclass(frozen=True, kw_only=True)
class TaskStatus(AgentMessage):
    status: str
    detail: dict[str, Any] = field(default_factory=dict)
    kind: ClassVar[str] = "task_status"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "detail", _mapping(self.detail, "detail"))
        if self.status not in ("accepted", "rejected", "executing", "blocked", "needs_information", "completed", "failed", "cancelled"):
            raise ValueError("unknown task status")


@dataclass(frozen=True, kw_only=True)
class SkillResult(AgentMessage):
    command_id: str
    skill: str
    actor: str
    status: str
    result: dict[str, Any] = field(default_factory=dict)
    kind: ClassVar[str] = "skill_result"

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "result", _mapping(self.result, "result"))
        for name in ("command_id", "skill", "actor", "status"):
            _identifier(getattr(self, name), name)


def _bus_locked(method):
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class EventBus:
    """Typed pub/sub and direct mailboxes; never invokes a model or executor."""

    def __init__(self, registry: AgentRegistry, *, epoch: int = 0, inbox_limit: int = 256):
        self.registry = registry
        self.epoch = _version(epoch, "epoch")
        if _version(inbox_limit, "inbox_limit") < 1:
            raise ValueError("inbox_limit must be positive")
        self.inbox_limit = inbox_limit
        self.task_revisions: dict[str, int] = {}
        self._inboxes: dict[str, list[dict]] = {}
        self._seen: dict[str, str] = {}
        self.rejections: list[dict] = []
        self._lock = threading.RLock()
        self.authority_generation = None

    @_bus_locked
    def set_epoch(self, epoch: int) -> None:
        if _version(epoch, "epoch") < self.epoch:
            raise ValueError("epoch cannot move backwards")
        self.epoch = epoch

    @_bus_locked
    def set_authority_generation(self, generation: int | None) -> None:
        if generation is None:
            return
        _version(generation, "authority_generation")
        if self.authority_generation is not None and generation < self.authority_generation:
            raise ValueError("authority_generation cannot move backwards")
        self.authority_generation = generation

    @_bus_locked
    def set_task_revision(self, task_id: str, revision: int) -> None:
        _identifier(task_id, "task_id")
        revision = _version(revision, "task_revision")
        if revision < self.task_revisions.get(task_id, 0):
            raise ValueError("task revision cannot move backwards")
        self.task_revisions[task_id] = revision

    def _invalid(self, row: dict, now: float) -> str | None:
        if row["created_at"] > now + 1e-9:
            return "FUTURE_MESSAGE"
        if now - row["created_at"] > row["ttl_s"] + 1e-9:
            return "EXPIRED_MESSAGE"
        if row["epoch"] != self.epoch:
            return "STALE_EPOCH"
        if (row["kind"] in ("action_proposal", "task_assignment") and self.authority_generation is not None
                and row.get("authority_generation") != self.authority_generation):
            return "STALE_AUTHORITY_GENERATION"
        if row["task_id"] in self.task_revisions and row["task_revision"] != self.task_revisions[row["task_id"]]:
            return "STALE_TASK_REVISION"
        return None

    @_bus_locked
    def publish(self, message: AgentMessage, now: float, *, publisher: str | None = None) -> dict:
        _number(now, "now")
        if not isinstance(message, AgentMessage) or type(message) is AgentMessage:
            raise TypeError("publish requires a typed message")
        row = message.to_dict()
        reason = self._invalid(row, now)
        if publisher is not None and publisher != message.sender:
            reason = "SENDER_MISMATCH"
        if message.sender not in self.registry.ids():
            reason = "UNREGISTERED_SENDER"
        else:
            spec = self.registry.get(message.sender)
            permitted = message.kind in spec.publish_types or "*" in spec.publish_types
            if message.kind == "observation_report":
                permitted = spec.can_publish_observations
            if not permitted:
                reason = "MESSAGE_TYPE_NOT_PERMITTED"
        fingerprint = json.dumps(row, sort_keys=True, ensure_ascii=False)
        if message.message_id in self._seen:
            reason = "DUPLICATE_MESSAGE" if self._seen[message.message_id] == fingerprint else "MESSAGE_ID_COLLISION"
        if reason is None:
            if message.recipient == "team":
                candidates = [key for key in self.registry.ids() if key != message.sender]
            elif message.recipient not in self.registry.ids():
                candidates, reason = [], "UNKNOWN_RECIPIENT"
            else:
                candidates = [message.recipient]
            recipients = [key for key in candidates if "*" in self.registry.get(key).subscriptions
                          or message.kind in self.registry.get(key).subscriptions]
            if reason is None and not recipients:
                reason = "NO_SUBSCRIBERS"
            if reason is None and any(len(self._inboxes.get(key, [])) >= self.inbox_limit for key in recipients):
                reason = "INBOX_FULL"
        else:
            recipients = []
        if reason is not None:
            result = {"accepted": False, "reason": reason, "message_id": message.message_id, "recipients": []}
            self.rejections.append(result)
            return copy.deepcopy(result)
        self._seen[message.message_id] = fingerprint
        for recipient in recipients:
            delivered = copy.deepcopy(row)
            delivered["sent_at"] = now
            delivered["received_at"] = now
            self._inboxes.setdefault(recipient, []).append(delivered)
        return {"accepted": True, "reason": "DELIVERED", "message_id": message.message_id, "recipients": recipients}

    @_bus_locked
    def drain(self, agent_id: str, now: float) -> list[dict]:
        self.registry.get(agent_id)
        _number(now, "now")
        rows = self._inboxes.pop(agent_id, [])
        result = []
        for row in rows:
            reason = self._invalid(row, now)
            if reason:
                self.rejections.append({"accepted": False, "reason": reason,
                                        "message_id": row["message_id"], "recipient": agent_id})
            else:
                result.append(row)
        return result


class SharedEnvironmentStore:
    """A provenance journal for trusted observations, separate from proposals.

    This does not fuse geometry. That job belongs to a map service. All records
    remain source-scoped; receiving a forwarded observation never makes it a
    second independent measurement. Snapshots expose only still-live reports.
    """

    def __init__(self, registry: AgentRegistry):
        self.registry = registry
        self.revision = 0
        self._reports: dict[str, dict] = {}

    def commit_observation(self, report: ObservationReport, now: float) -> dict:
        _number(now, "now")
        if not isinstance(report, ObservationReport):
            return {"accepted": False, "reason": "OBSERVATION_REPORT_REQUIRED"}
        if report.sender not in self.registry.ids() or not self.registry.get(report.sender).can_publish_observations:
            return {"accepted": False, "reason": "FACT_WRITE_NOT_PERMITTED"}
        row = report.to_dict()
        if row["created_at"] > now + 1e-9 or now - row["created_at"] > row["ttl_s"] + 1e-9:
            return {"accepted": False, "reason": "OBSERVATION_NOT_CURRENT"}
        if report.message_id in self._reports:
            old = self._reports[report.message_id]
            return {"accepted": False, "reason": "DUPLICATE_OBSERVATION" if old == row else "OBSERVATION_ID_COLLISION"}
        self._reports[report.message_id] = row
        self.revision += 1
        return {"accepted": True, "reason": "OBSERVATION_COMMITTED", "revision": self.revision}

    def snapshot(self, now: float) -> dict:
        _number(now, "now")
        reports = [copy.deepcopy(row) for row in self._reports.values()
                   if 0 <= now - row["created_at"] <= row["ttl_s"] + 1e-9]
        latest = {}
        for row in sorted(reports, key=lambda value: value["created_at"]):
            latest[row["sender"]] = row
        return {"revision": self.revision, "reports": reports, "latest_by_source": latest,
                "meaning": "Source-scoped observations, not model proposals or fused geometric truth."}


class ResourceManager:
    """Exclusive command authority, not a physical-occupancy certificate.

    An executor must check ``authorize`` before applying commands, stop after a
    lease expires, and retain its own collision/physical occupancy guards. Lease
    expiry alone never proves that a robot has actually stopped or driven away.
    """

    def __init__(self, *, epoch: int = 0, groups: Mapping[str, tuple[str, ...]] | None = None):
        self.epoch = _version(epoch, "epoch")
        self.groups = {"AB": ("A", "B"), **dict(groups or {})}
        self._commands: dict[str, dict] = {}
        # Validate group expansion and cycles before accepting any command.
        for group in self.groups:
            self._expand((group,))

    def _expand(self, resources, visiting=()) -> tuple[str, ...]:
        if not isinstance(resources, (tuple, list)):
            raise ValueError("resources and resource groups must be sequences")
        result = set()
        for resource in resources:
            _identifier(resource, "resource")
            if resource in visiting:
                raise ValueError("resource group cycle")
            if resource in self.groups:
                if not self.groups[resource]:
                    raise ValueError("resource group must be nonempty")
                result.update(self._expand(self.groups[resource], (*visiting, resource)))
            else:
                result.add(resource)
        if not result:
            raise ValueError("resources must be nonempty")
        return tuple(sorted(result))

    def _expire(self, now: float) -> None:
        for command in self._commands.values():
            if command["status"] == "active" and now > command["expires_at"]:
                command["status"] = "expired"

    def acquire(self, owner: str, resources, command_id: str, epoch: int, now: float, ttl_s: float = 30.0) -> dict:
        _identifier(owner, "owner")
        _identifier(command_id, "command_id")
        _version(epoch, "epoch")
        _number(now, "now")
        _number(ttl_s, "ttl_s", positive=True)
        expanded = self._expand(resources)
        self._expire(now)
        if epoch != self.epoch:
            return {"accepted": False, "reason": "STALE_EPOCH"}
        existing = self._commands.get(command_id)
        if existing is not None:
            if existing["owner"] != owner or tuple(existing["resources"]) != expanded or existing["epoch"] != epoch:
                return {"accepted": False, "reason": "COMMAND_ID_COLLISION"}
            if existing["status"] == "active":
                return {"accepted": True, "reason": "ALREADY_GRANTED", "lease": copy.deepcopy(existing)}
            return {"accepted": False, "reason": "COMMAND_ALREADY_" + existing["status"].upper()}
        conflicts = [row["command_id"] for row in self._commands.values()
                     if row["status"] == "active" and set(row["resources"]).intersection(expanded)]
        if conflicts:
            return {"accepted": False, "reason": "RESOURCE_BUSY", "conflicts": conflicts}
        lease = {"command_id": command_id, "owner": owner, "resources": list(expanded), "epoch": epoch,
                 "granted_at": now, "expires_at": now + ttl_s, "status": "active"}
        self._commands[command_id] = lease
        return {"accepted": True, "reason": "GRANTED", "lease": copy.deepcopy(lease)}

    def release(self, command_id: str, owner: str) -> dict:
        row = self._commands.get(command_id)
        if row is None or row["owner"] != owner:
            return {"accepted": False, "reason": "LEASE_NOT_OWNED"}
        if row["status"] != "active":
            return {"accepted": False, "reason": "LEASE_NOT_ACTIVE"}
        row["status"] = "released"
        return {"accepted": True, "reason": "RELEASED"}

    def authorize(self, command_id: str, owner: str, epoch: int, now: float) -> bool:
        _number(now, "now")
        self._expire(now)
        row = self._commands.get(command_id)
        return bool(row and row["status"] == "active" and row["owner"] == owner
                    and row["epoch"] == epoch == self.epoch)

    def set_epoch(self, epoch: int) -> None:
        if _version(epoch, "epoch") < self.epoch:
            raise ValueError("epoch cannot move backwards")
        if epoch != self.epoch:
            self.epoch = epoch
            for row in self._commands.values():
                if row["status"] == "active":
                    row["status"] = "revoked"

    def snapshot(self, now: float) -> dict:
        _number(now, "now")
        self._expire(now)
        return {"epoch": self.epoch, "commands": copy.deepcopy(list(self._commands.values()))}
