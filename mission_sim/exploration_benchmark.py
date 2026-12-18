"""Fixed-budget exploration with a shared frontier policy for A/B and AB.

This isolated benchmark starts with the requested morphology already deployed
inside the room.  It measures exploration during a fixed physical-time budget;
door entry, docking and separation time are outside its scope.  Scene geometry
and evaluation ROI are not exposed to the controller.  The ordinary observed
map, navigation, scanning and execution guards remain unchanged.
"""
from __future__ import annotations

import copy
import math

from .exploration_controller import ExplorationController
from .exploration_runtime import ExplorationMission
from .live_runtime import LiveMission


class BenchmarkExplorationMission(ExplorationMission):
    """Keep one morphology and measure exploration until the common deadline.

    ``add_ingest_callback`` provides an evaluation-only observation hook.  Its
    callbacks receive ``(mission, frames, states)`` after the shared map has
    ingested actual observations.  They must not alter the mission or expose
    scene truth to the controller.
    """

    def __init__(self, scenario, perception, seed=0, output_dir=None):
        config = scenario.get("exploration_benchmark", {})
        mode = config.get("mode", scenario.get("initial_mode", "COMBINED"))
        duration = config.get("duration_s", 120.)
        if mode not in ("SPLIT", "COMBINED"):
            raise ValueError("Exploration benchmark mode must be SPLIT or COMBINED")
        if mode != scenario.get("initial_mode", "SPLIT"):
            raise ValueError("Benchmark mode must match the simulator's initial_mode")
        if (isinstance(duration, bool) or not isinstance(duration, (int, float))
                or not math.isfinite(duration) or duration <= 0):
            raise ValueError("Exploration benchmark duration_s must be finite and positive")
        # Only the experimental condition and time budget are retained here.
        # Ground-truth ROI / scene bounds belong exclusively to the evaluator.
        self.benchmark_mode = mode
        self.benchmark_duration_s = float(duration)
        self._benchmark_callbacks = []
        self._benchmark_origin_measured = False
        self._benchmark_deadline_cancellations = 0
        local = copy.deepcopy(scenario)
        local.setdefault("exploration", {})["deployment_direction_bias"] = False
        super().__init__(local, perception, seed, output_dir)
        initial_node = local.get("initial_node", local["robots"]["A"])
        self.deployment_pose = list(self.pose_for(initial_node, "AB"))
        self.entry_crossed = True
        self.phase = "exploring"
        self.doorway = None
        self.common_origin = {
            "frame": "map", "initial_carrier": mode,
            "deployment_pose": list(self.deployment_pose),
            "basis": "known_indoor_deployment_poses_in_common_map_frame",
            "localization": "ideal_common_map_pose",
            "environment_map_prior_supplied": False,
        }

    def add_ingest_callback(self, callback):
        if not callable(callback):
            raise TypeError("Observation callback must be callable")
        self._benchmark_callbacks.append(callback)

    def _detect_doorway(self):
        # Both arms begin inside the same room, so doorway detection cannot
        # constrain either arm's candidate region or activate a split phase.
        return None

    def _split_offer(self):
        return {"enabled": False, "reason": "FIXED_MORPHOLOGY_EXPLORATION_CONDITION"}

    def update(self, states, dt):
        commands = super().update(states, dt)
        if not self._benchmark_origin_measured:
            active = [actor for actor, robot in self.robots.items() if robot["active"]]
            if all(states.get(actor, {}).get("pose") for actor in active):
                poses = {actor: list(states[actor]["pose"]) for actor in active}
                center = [sum(p[i] for p in poses.values())/len(poses) for i in (0, 1)]
                self.common_origin.update(initial_measured_poses=poses, measured_team_center_xy=center)
                self._benchmark_origin_measured = True
                self._emit("exploration_benchmark_started", mode=self.benchmark_mode,
                           duration_s=self.benchmark_duration_s,
                           common_origin=copy.deepcopy(self.common_origin))
        self._check_completion()
        if self._exploration_complete:
            # The runner normally terminates immediately here.  If it asks
            # for another update, no expired navigation command is returned.
            commands = {actor: [0., 0., 0.] for actor in commands}
            return self._capture_velocity_authority(commands)
        return commands

    def ingest(self, frames, states=None):
        super().ingest(frames, states)
        for callback in tuple(self._benchmark_callbacks):
            callback(self, frames, states)

    def _check_completion(self):
        self._completion = {
            "criterion": "fixed_simulation_time_budget",
            "duration_s": self.benchmark_duration_s,
            "elapsed_s": min(self.time, self.benchmark_duration_s),
            "budget_reached": self.time >= self.benchmark_duration_s-1e-9,
            "meaning": "completed_measurement_window; not_exhaustive_map_completion",
        }
        if self._exploration_complete or self.fatal_error or not self._completion["budget_reached"]:
            return
        for job in list(self.jobs.values()):
            # Administrative censoring at the common deadline is recorded as
            # cancellation, never as a failed navigation or fabricated arrival.
            LiveMission._finish(self, job, "CANCELLED", "BENCHMARK_TIME_BUDGET_EXHAUSTED")
            self._benchmark_deadline_cancellations += 1
        self._exploration_complete = True
        self.phase = "completed"
        self._tasks["map_unknown_interior"].update(status="done", completed_at=self.time,
                                                   completion_kind="measurement_window_finished")
        self._emit("exploration_benchmark_completed", mode=self.benchmark_mode,
                   **copy.deepcopy(self._completion))

    def submit(self, command):
        if self._exploration_complete:
            return self._reject(command, "BENCHMARK_TIME_BUDGET_EXHAUSTED")
        if isinstance(command, dict) and command.get("skill") in ("split", "dock", "assemble", "separate"):
            return self._reject(command, "FIXED_MORPHOLOGY_EXPLORATION_CONDITION")
        return super().submit(command)

    def observe(self):
        observation = super().observe()
        benchmark = {
            "mode": self.benchmark_mode, "duration_s": self.benchmark_duration_s,
            "elapsed_s": self.time, "budget_reached": self._exploration_complete,
            "frontier_goal_separation_m": self.exploration_config["frontier_goal_separation_m"],
            "policy": "shared_frontier_score_with_peer_goal_reservations",
            "reconfiguration_enabled": False,
        }
        observation["exploration_benchmark"] = benchmark
        observation["exploration"]["task_completion"] = "fixed_time_window; coverage_is_evaluated_separately"
        for view in observation["perception"]["roles"].values():
            view["exploration_benchmark"] = copy.deepcopy(benchmark)
        return observation

    snapshot = observe

    def metrics(self):
        result = super().metrics()
        result["exploration_benchmark"] = {
            "mode": self.benchmark_mode, "duration_s": self.benchmark_duration_s,
            "budget_reached": self._exploration_complete,
            "run_completed": self.done,
            "success_definition": "measurement_window_finished_without_fatal_error",
            "full_map_completion_claimed": False,
            "deadline_cancellations": self._benchmark_deadline_cancellations,
            "deployment_direction_bias": False,
            "reconfiguration_enabled": False,
            "policy": "shared_frontier_score_with_peer_goal_reservations",
            "scope": "physical_exploration_parallelism; not_LLM_architecture_comparison",
        }
        return result


class BenchmarkExplorationController(ExplorationController):
    """Use exactly the same frontier selection logic for every active actor."""

    def __init__(self, mode="rule", *args, **kwargs):
        if mode != "rule":
            raise ValueError("This physical exploration comparison uses the common rule policy, not an API")
        super().__init__(mode, *args, **kwargs)
        self.stats["controller"] = "fixed_morphology_shared_frontier_rule"

    def _rule(self, obs):
        if obs["mode"] not in self.topology.stable_modes:
            return {"commands": [], "reason": "Await stable measured execution authority."}
        benchmark = obs.get("exploration_benchmark", {})
        if benchmark.get("budget_reached"):
            return {"commands": [], "reason": "The common exploration measurement window has ended."}
        exploration = obs["exploration"]
        separation = benchmark.get("frontier_goal_separation_m", 1.8)
        commands, selected, proposals = [], [], {}
        # Candidate generation already excludes goals reserved by running
        # peers.  'selected' prevents duplicate assignments in this same round.
        for actor in ("A", "B", "AB"):
            robot = obs["robots"].get(actor, {})
            if not robot.get("active") or robot.get("busy"):
                continue
            rows = [row for row in exploration["candidates"].get(actor, [])
                    if all(math.dist(row["xy"], goal) >= separation for goal in selected)]
            if rows:
                chosen = max(rows, key=lambda row: row["score"])
                command = self._command("navigate", actor, obs["epoch"], target=chosen["id"])
                selected.append(chosen["xy"])
                reason = ("Bounded recovery through observed support before exploration resumes."
                          if chosen.get("kind") == "clearance_recovery" else
                          "Highest-scoring observed reachable frontier, excluding peer-reserved goals.")
            elif exploration["scan_available"].get(actor):
                command = self._command("observe", actor, obs["epoch"], target="scan")
                reason = "No allocatable frontier; acquire another measured onboard view using the existing scan skill."
            else:
                continue
            commands.append(command)
            proposals[actor] = {"commands": [command], "reason": reason}
        return {"commands": commands, "worker_proposals": proposals,
                "reason": "Apply the same observed-frontier rule to all active execution bodies within the fixed time budget."}
