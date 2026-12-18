"""Decision policies sharing one public observation and skill contract.

RuleController is an explicitly offline cost heuristic, not a simulated LLM.
LLMController keeps three logical identities across physical merge/split events;
only its coordinator sends executable commands to the skill runtime.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import heapq
import json
import math
import time
from typing import Any

from .llm import LLMError, ResponsesClient
from .skill_routes import plan_skill_route, next_route_command


COMMAND_SCHEMA = {
    "type": "object",
    "properties": {
        "skill": {"type": "string", "enum": ["navigate", "observe", "inspect", "dock", "split", "plan_rendezvous", "assemble", "run_motion_skill", "cancel", "wait"]},
        "actor": {"type": "string", "enum": ["A", "B", "AB", "team"]},
        "target": {"type": ["string", "null"]},
        "task_id": {"type": ["string", "null"]},
        "job_id": {"type": ["string", "null"]},
        "expected_epoch": {"type": "integer", "minimum": 0},
    },
    "required": ["skill", "actor", "target", "task_id", "job_id", "expected_epoch"],
    "additionalProperties": False,
}

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "commands": {"type": "array", "maxItems": 4, "items": COMMAND_SCHEMA},
        "reason": {"type": "string"},
    },
    "required": ["commands", "reason"],
    "additionalProperties": False,
}


def validate_decision(value: dict[str, Any]) -> dict[str, Any]:
    """Validate the boundary even when an alternate provider ignores the schema."""
    if not isinstance(value, dict) or set(value) != {"commands", "reason"}:
        raise LLMError("Decision must contain exactly commands and reason")
    if not isinstance(value["reason"], str) or not isinstance(value["commands"], list):
        raise LLMError("Decision reason/commands types are invalid")
    if len(value["commands"]) > 4:
        raise LLMError("A decision may contain at most four commands")
    normalized = []
    for command in value["commands"]:
        if not isinstance(command, dict) or set(command) - set(COMMAND_SCHEMA["properties"]):
            raise LLMError("Command contains invalid fields")
        if command.get("skill") not in COMMAND_SCHEMA["properties"]["skill"]["enum"]:
            raise LLMError("Command has an unknown skill")
        if command.get("actor") not in COMMAND_SCHEMA["properties"]["actor"]["enum"]:
            raise LLMError("Command has an unknown actor")
        epoch = command.get("expected_epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise LLMError("Command must include a nonnegative expected_epoch")
        for key in ("target", "task_id", "job_id"):
            if command.get(key) is not None and not isinstance(command[key], str):
                raise LLMError(f"Command {key} must be a string or null")
        required = {"navigate": "target", "observe": "target", "run_motion_skill": "target", "inspect": "task_id", "cancel": "job_id"}.get(command["skill"])
        if required is not None and not command.get(required):
            raise LLMError(f"Skill {command['skill']} requires {required}")
        normalized.append({key: item for key, item in command.items() if item is not None})
    return {"commands": normalized, "reason": value["reason"]}


_SYSTEM_PROMPT = """You plan tasks for two reconfigurable robots through high-level simulation skills.
A and B are independent D1h resources in SPLIT mode; docking creates the one AB
resource in COMBINED mode. A/B identities and memories persist, but their separate
motion resources are unavailable while combined. Your input is the entire public
shared board: known map, supplied pose, released tasks, jobs, and feedback. The
execution_backend/observation_protocol identify abstract or live measured feedback.
Unreleased
events and simulator failure draws are NOT available. Do not assume any future event.

Return JSON matching the decision schema. Every command must carry the observed
epoch. Skills: navigate(actor,target) follows graph edges; inspect(actor,task_id)
requires an idle actor at the task node with matching mode; dock(actor='team')
requires idle A and B at the SAME dock=true node; split(actor='AB') requires idle
AB at a split=true node; cancel(actor,job_id) cancels an existing job; wait gives
no movement. When motion_skills are present, run_motion_skill(actor,target) runs
an enabled registered segment by its id, requiring a stopped actor at its start.
Edges marked motion_segment or motion_skill_only cannot use ordinary navigate.
Use only the registered actor/profile/geometry; a trial sample is not permission
to cross arbitrary terrain. Irrelevant target/task_id/job_id fields must be null. A decision may
be empty while work runs. Never issue more than one new action per resource.
DOCKING and SPLITTING are time-consuming transitions; wait for their result.
In live feedback, a logical node label does not guarantee arrival at its task
pose. When at_node_pose is false, navigate to that node before inspecting,
including after the halves have physically separated at the same station.
Ordinary navigation edges are undirected. Registered motion segments run only
from start_node to end_node; an ascent does not authorize a descent.
ANY edges allow both modes; COMBINED edges require
AB; SPLIT edges require A or B. blocked edges cannot be traversed. Tasks have the
same requires semantics. Navigation does not inspect automatically. Busy actors
cannot start another action. A failed skill must be reasoned about using feedback.

Choose tasks, rendezvous location, merge timing, and split timing to finish all
released tasks, favoring priority and shorter completion time. Compare parallel
work, detours, combined-only access, reconfiguration cost, and partner commitments;
do not merge just because an obstacle exists. Replan after failures and new tasks.
This is graph-level locomotion, not physical proof of climbing or sim-to-real.
"""


class LLMController:
    """Single-agent comparator or persistent A/B/coordinator collaboration.

    ``decide`` is synchronous so a caller can isolate it in an executor while the
    simulator continues stepping. All roles use one shared client and call budget.
    Histories are bounded by ``memory_turns``; no simulator internals are consulted.
    ``transcript`` records role outputs for the experiment log, never credentials.
    """

    def __init__(self, mode: str = "multi", client: ResponsesClient | None = None,
                 memory_turns: int = 8, **client_kwargs: Any) -> None:
        if mode not in ("single", "multi"):
            raise ValueError("mode must be single or multi")
        if memory_turns < 1:
            raise ValueError("memory_turns must be positive")
        self.mode = mode
        self.client = client or ResponsesClient(**client_kwargs)
        self.memory_turns = memory_turns
        self.histories: dict[str, list[dict[str, str]]] = {role: [] for role in ("A", "B", "coordinator")}
        self.transcript: list[dict[str, Any]] = []
        self.stats = self.client.stats
        self.stats.setdefault("decision_seconds", 0.0)
        self.stats["controller"] = f"{mode}-llm"

    def _query(self, role: str, payload: dict[str, Any], role_prompt: str) -> dict[str, Any]:
        user = {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}
        messages = [{"role": "system", "content": _SYSTEM_PROMPT + "\n" + role_prompt}]
        messages.extend(self.histories[role])
        messages.append(user)
        result = validate_decision(self.client.complete(messages, DECISION_SCHEMA))
        self.histories[role].extend([user, {"role": "assistant", "content": json.dumps(result, ensure_ascii=False)}])
        self.histories[role] = self.histories[role][-2 * self.memory_turns:]
        return result

    def decide(self, observation: dict[str, Any]) -> dict[str, Any]:
        started = time.monotonic()
        entry: dict[str, Any] = {"time": observation.get("time"), "epoch": observation.get("epoch"), "mode": self.mode}
        try:
            payload = {"observation": observation}
            if self.mode == "single":
                result = self._query("coordinator", payload, "You are the sole planner and choose all executable commands.")
            else:
                # Both workers see the same public board, as does the single-agent
                # comparator. Their different responsibilities, not privileged
                # information, produce complementary proposals in this version.
                with ThreadPoolExecutor(max_workers=2, thread_name_prefix="robot-proposal") as pool:
                    futures = {
                        role: pool.submit(
                            self._query, role, payload,
                            f"You are robot {role}. Propose a team plan emphasizing your own workload, "
                            "capability constraints, rendezvous cost, and whether to accept a merge. "
                            "Your commands are advisory only; the coordinator decides execution. "
                            "Keep identifying as this robot when the physical resource is AB."
                        ) for role in ("A", "B")
                    }
                    proposals = {role: future.result() for role, future in futures.items()}
                entry["proposals"] = proposals
                result = self._query(
                    "coordinator", {**payload, "proposals": proposals},
                    "You are the coordinator. Negotiate the two robot proposals against the shared "
                    "board and choose the only executable commands. Explain agreement or override. "
                    "A/B proposals are suggestions, not facts or completed actions."
                )
            entry["decision"] = result
            return result
        except LLMError as exc:
            self.stats["error"] = str(exc)
            entry["error"] = str(exc)
            raise
        finally:
            elapsed = time.monotonic() - started
            self.stats["decision_seconds"] += elapsed
            entry["wall_seconds"] = elapsed
            self.transcript.append(entry)


def _distance(graph: dict[str, Any], start: str, goal: str, mode: str) -> float:
    if start == goal:
        return 0.0
    adjacent: dict[str, list[tuple[str, float]]] = {}
    for edge in graph["edges"]:
        if edge.get("blocked") or edge.get("motion_segment") or edge.get("motion_skill_only") or edge.get("requires", "ANY") not in ("ANY", mode):
            continue
        length = float(edge["length"])
        adjacent.setdefault(edge["a"], []).append((edge["b"], length))
        adjacent.setdefault(edge["b"], []).append((edge["a"], length))
    queue = [(0.0, start)]
    seen: dict[str, float] = {}
    while queue:
        distance, node = heapq.heappop(queue)
        if node in seen:
            continue
        if node == goal:
            return distance
        seen[node] = distance
        for neighbor, length in adjacent.get(node, []):
            if neighbor not in seen:
                heapq.heappush(queue, (distance + length, neighbor))
    return math.inf


class RuleController:
    """Public-state greedy throughput baseline, with persistent task commitments.

    Scores are priority / estimated completion time. It compares a joint task
    against the best two distinct split tasks, counting rendezvous, docking, and
    splitting time. This is a documented heuristic, not an optimal oracle.
    """

    def __init__(self) -> None:
        self.assignments: dict[str, str] = {}
        self.team_task: str | None = None
        self.meeting: str | None = None
        self.split_target: str | None = None
        self._planned_fixtures: set[str] = set()
        self.stats = {"controller": "rule", "requests": 0, "input_tokens": 0,
                      "output_tokens": 0, "inference_seconds": 0.0, "error": None,
                      "cost_usd_estimate": None}

    @staticmethod
    def _command(obs: dict[str, Any], skill: str, actor: str, **kwargs: Any) -> dict[str, Any]:
        return {"skill": skill, "actor": actor, "expected_epoch": obs["epoch"], **kwargs}

    @staticmethod
    def _score(task: dict[str, Any], seconds: float) -> float:
        # Priority zero is legal and still means unfinished work; a tiny floor
        # prevents a feasible combined-only zero-priority task from starving.
        return max(1e-6, float(task.get("priority", 1.0))) / max(0.001, seconds)

    def _task_command(self, obs: dict[str, Any], actor: str, task: dict[str, Any]) -> dict[str, Any]:
        target = (self._task_target(obs, actor, task)
                  if task.get("verification", {}).get("kind") == "visual_indicator" else task["node"])
        if target is None:
            return self._command(obs, "wait", actor)
        if (obs["robots"][actor]["node"] == target
                and obs["robots"][actor].get("at_node_pose", True)):
            return self._command(obs, "inspect", actor, task_id=task["id"])
        return self._travel_command(obs, actor, target)

    @staticmethod
    def _travel_plan(obs, actor, start, target):
        speed = obs.get("parameters", {}).get("combined_speed" if actor == "AB" else "split_speed", .35)
        return plan_skill_route(obs["graph"], obs.get("motion_skills", []), actor, start, target, speed=speed)

    def _travel_seconds(self, obs, actor, start, target):
        plan = self._travel_plan(obs, actor, start, target)
        return plan["estimated_seconds"] if plan is not None else math.inf

    def _travel_command(self, obs, actor, target):
        source = obs["robots"][actor]["node"]
        if source == target:
            return self._command(obs, "navigate", actor, target=target)
        plan = self._travel_plan(obs, actor, source, target)
        step = next_route_command(plan)
        if step is None:
            return self._command(obs, "navigate" if source == target else "wait", actor,
                                 **({"target": target} if source == target else {}))
        rows = {row["id"]: row for row in obs.get("motion_skills", [])}
        future_motion = next((item for item in plan["actions"] if item["skill"] == "run_motion_skill"), None)
        if future_motion is not None:
            segment = rows[future_motion["target"]]
            resource = segment.get("fixture_resource", segment["id"])
            entrances = {row["start_node"] for row in rows.values()
                         if row.get("fixture_resource", row["id"]) == resource}
            occupied = resource in getattr(self, "_planned_fixtures", set())
            for job in obs.get("active_jobs", []):
                if job.get("actor") == actor:
                    continue
                command = job.get("command", {})
                occupied |= (command.get("skill") == "navigate" and command.get("target") in entrances)
                other = rows.get(command.get("target"), {}) if command.get("skill") == "run_motion_skill" else {}
                occupied |= bool(other and other.get("fixture_resource", other["id"]) == resource)
            occupied |= any(name != actor and robot.get("active") and robot.get("node") in entrances
                            for name, robot in obs["robots"].items())
            if occupied:
                # Approach only as far as the last distinct waiting node. The
                # shared entry itself remains reserved by the other actor.
                entry_index = plan["actions"].index(future_motion)
                prefix = plan["actions"][:entry_index]
                if len(prefix) >= 2 and prefix[-2]["target"] not in entrances:
                    return self._command(obs, "navigate", actor, target=prefix[-2]["target"])
                return self._command(obs, "wait", actor)
            self._planned_fixtures.add(resource)
        return self._command(obs, step["skill"], actor, target=step["target"])

    @staticmethod
    def _task_viewpoints(task):
        if task.get("verification", {}).get("kind") != "visual_indicator":
            return [task["node"]]
        failed = set(task.get("failed_viewpoints", []))
        return [node for node in task.get("inspection_nodes", [task["node"]]) if node not in failed]

    def _task_target(self, obs, actor, task, start=None):
        mode = "COMBINED" if actor == "AB" else "SPLIT"
        source = start if start is not None else obs["robots"][actor]["node"]
        options = [(self._travel_seconds(obs, actor, source, node), index, node)
                   for index, node in enumerate(self._task_viewpoints(task))]
        options = [item for item in options if math.isfinite(item[0])]
        return min(options)[2] if options else None

    def decide(self, obs: dict[str, Any]) -> dict[str, Any]:
        self._planned_fixtures = set()
        tasks = {task["id"]: task for task in obs["tasks"]
                 if task["status"] == "pending" and self._task_viewpoints(task)}
        if obs["mode"] in ("DOCKING", "SPLITTING"):
            return {"commands": [], "reason": "Wait for the active reconfiguration skill."}
        if not tasks:
            return {"commands": [], "reason": "No untried released task viewpoint; wait for active jobs or retain unresolved tasks as unknown."}
        for actor, task_id in list(self.assignments.items()):
            if task_id not in tasks:
                del self.assignments[actor]
        if self.team_task not in tasks:
            self.team_task = None
            self.meeting = None
        if obs["mode"] == "COMBINED":
            return self._combined(obs, tasks)
        self.split_target = None
        return self._split(obs, tasks)

    def _single_candidates(self, obs: dict[str, Any], actor: str, tasks: dict[str, Any],
                           excluded: set[str], start: str | None = None,
                           overhead: float = 0.0) -> list[tuple[float, str]]:
        speed = float(obs["parameters"]["split_speed"])
        node = start if start is not None else obs["robots"][actor]["node"]
        candidates = []
        for task_id, task in tasks.items():
            if task_id in excluded or task.get("requires", "ANY") == "COMBINED":
                continue
            target = self._task_target(obs, actor, task, start=node)
            seconds = self._travel_seconds(obs, actor, node, target) if target is not None else math.inf
            if math.isfinite(seconds):
                score = self._score(task, overhead + seconds + task["duration"])
                candidates.append((score, task_id))
        return sorted(candidates, reverse=True)

    def _meeting_for(self, obs: dict[str, Any], task: dict[str, Any]) -> tuple[float, str | None]:
        params = obs["parameters"]
        best = (math.inf, None)
        for node, meta in obs["graph"]["nodes"].items():
            if not meta.get("dock"):
                continue
            a = self._travel_seconds(obs, "A", obs["robots"]["A"]["node"], node)
            b = self._travel_seconds(obs, "B", obs["robots"]["B"]["node"], node)
            target = self._task_target(obs, "AB", task, start=node)
            onward = self._travel_seconds(obs, "AB", node, target) if target is not None else math.inf
            seconds = max(a, b) + params["dock_duration"] + onward + task["duration"]
            if seconds < best[0]:
                best = (seconds, node)
        return best

    def _split(self, obs: dict[str, Any], tasks: dict[str, Any]) -> dict[str, Any]:
        robots = obs["robots"]
        idle = [actor for actor in ("A", "B") if robots[actor].get("active", True) and not robots[actor].get("busy")]
        if not idle:
            return {"commands": [], "reason": "Both independent robots are executing skills."}
        if self.team_task is not None:
            task = tasks[self.team_task]
            cost, meeting = self._meeting_for(obs, task)
            if meeting is None or not math.isfinite(cost):
                self.team_task = self.meeting = None
            elif len(idle) == 2:
                self.meeting = meeting
                if all(robots[actor]["node"] == meeting for actor in ("A", "B")):
                    return {"commands": [self._command(obs, "dock", "team")], "reason": f"Both halves reached {meeting}; dock for {task['id']}."}
                commands = [self._travel_command(obs, actor, meeting) for actor in idle if robots[actor]["node"] != meeting]
                return {"commands": commands, "reason": f"Honor the joint-task commitment to {task['id']}; rendezvous at {meeting}."}
            else:
                return {"commands": [], "reason": "Wait for partner's committed work before rendezvous."}

        # Preserve individual assignments while traveling. Do not claim a task
        # assigned to the other robot merely because navigation is not inspection.
        for actor in idle:
            assigned = self.assignments.get(actor)
            if assigned is not None and self._task_target(obs, actor, tasks[assigned]) is None:
                del self.assignments[actor]
        options: dict[str, list[tuple[float, str | None]]] = {}
        for actor in idle:
            assigned = self.assignments.get(actor)
            reserved = {task_id for owner, task_id in self.assignments.items() if owner != actor}
            available = self._single_candidates(obs, actor, tasks, reserved)
            if assigned is not None and any(task_id == assigned for _, task_id in available):
                options[actor] = [next(item for item in available if item[1] == assigned)]
            else:
                options[actor] = available + [(0.0, None)]
        # With only two halves we can compare all distinct task pairs cheaply.
        # Choosing A's task greedily first can steal B's nearby inspection.
        choices: dict[str, str] = {}
        single_score = -1.0
        if len(idle) == 2:
            for first in options["A"]:
                for second in options["B"]:
                    if first[1] is not None and first[1] == second[1]:
                        continue
                    score = first[0] + second[0]
                    if score > single_score:
                        single_score = score
                        choices = {actor: item[1] for actor, item in (("A", first), ("B", second)) if item[1] is not None}
        else:
            actor = idle[0]
            score, task_id = options[actor][0]
            single_score = score
            if task_id is not None:
                choices[actor] = task_id

        if len(idle) == 2 and not self.assignments:
            best_team: tuple[float, str | None, str | None] = (0.0, None, None)
            for task_id, task in tasks.items():
                if task.get("requires", "ANY") == "SPLIT":
                    continue
                seconds, meeting = self._meeting_for(obs, task)
                score = self._score(task, seconds) if math.isfinite(seconds) else 0.0
                if score > best_team[0]:
                    best_team = (score, task_id, meeting)
            if best_team[1] is not None and best_team[0] > single_score * 1.05:
                self.team_task, self.meeting = best_team[1], best_team[2]
                return self._split(obs, tasks)

        self.assignments.update(choices)
        commands = [self._task_command(obs, actor, tasks[task_id]) for actor, task_id in choices.items()]
        return {"commands": commands, "reason": "Choose independent tasks by public priority/completion-time score, retaining travel commitments." if commands else "No reachable independent task or feasible rendezvous is currently available."}

    def _combined(self, obs: dict[str, Any], tasks: dict[str, Any]) -> dict[str, Any]:
        robot = obs["robots"]["AB"]
        if robot.get("busy"):
            return {"commands": [], "reason": "The combined resource is executing a skill."}
        params = obs["parameters"]
        if self.team_task in tasks:
            task = tasks[self.team_task]
            if self._task_target(obs, "AB", task) is not None:
                return {"commands": [self._task_command(obs, "AB", task)], "reason": f"Finish the joint commitment {task['id']}."}
            self.team_task = None

        candidates = []
        for task_id, task in tasks.items():
            if task.get("requires", "ANY") == "SPLIT":
                continue
            target = self._task_target(obs, "AB", task)
            seconds = self._travel_seconds(obs, "AB", robot["node"], target) if target is not None else math.inf
            if math.isfinite(seconds):
                candidates.append((self._score(task, seconds + task["duration"]), task_id))
        candidates.sort(reverse=True)
        combined_score = candidates[0][0] if candidates else 0.0

        best_split: tuple[float, str | None] = (0.0, None)
        for node, meta in obs["graph"]["nodes"].items():
            if not meta.get("split"):
                continue
            seconds = self._travel_seconds(obs, "AB", robot["node"], node)
            if not math.isfinite(seconds):
                continue
            overhead = seconds + params["split_duration"]
            if any(task.get("requires") == "COMBINED" for task in tasks.values()):
                overhead += params["dock_duration"]
            singles = self._single_candidates(obs, "A", tasks, set(), start=node, overhead=overhead)
            score = sum(item[0] for item in singles[:2])
            if score > best_split[0]:
                best_split = (score, node)
        if self.split_target is not None:
            if math.isfinite(self._travel_seconds(obs, "AB", robot["node"], self.split_target)):
                best_split = (math.inf, self.split_target)
            else:
                self.split_target = None
        if best_split[1] is not None and best_split[0] > combined_score * 1.15:
            self.split_target = best_split[1]
            if robot["node"] == self.split_target:
                command = self._command(obs, "split", "AB")
            else:
                command = self._travel_command(obs, "AB", self.split_target)
            self.assignments.clear()
            return {"commands": [command], "reason": "Predicted parallel task throughput justifies splitting, including travel and reconfiguration cost."}
        if candidates:
            task = tasks[candidates[0][1]]
            self.team_task = task["id"]
            return {"commands": [self._task_command(obs, "AB", task)], "reason": "Retain the combined resource for the highest public completion-time score."}
        return {"commands": [], "reason": "No currently feasible combined task or useful split location."}
