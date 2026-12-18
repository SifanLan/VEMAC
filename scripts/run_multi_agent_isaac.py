#!/usr/bin/env python3
"""Live D1h/D1 multi-agent mission in Isaac, with actual policy-driven movement.

Run in env_isaaclab. No robot hardware or ROS interfaces are opened. The latch
is abstract; active locomotion uses joint physics and measured pose feedback.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "source" / "ddt_lab"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, default=ROOT / "scenarios/isaac/cooperative_inspection.json")
    parser.add_argument("--controller", choices=("rule", "single-llm", "multi-llm"), default="rule")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=180)
    parser.add_argument("--max-wall-seconds", type=float, default=1200)
    parser.add_argument("--physics-dt", type=float, default=0.0025)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--transition-settle", type=float, default=1.5)
    parser.add_argument("--frame-interval", type=float, default=0.2)
    parser.add_argument("--print-interval", type=float, default=2)
    parser.add_argument("--policy-telemetry", action="store_true",
                        help="Write read-only policy/actuator snapshots at --print-interval to policy_telemetry.jsonl")
    parser.add_argument("--dock-posture-mode", choices=("disabled", "calibration", "feedback"), default="disabled",
                        help="Experimental B leg residual; disabled until measured response calibration.")
    parser.add_argument("--dock-posture-response-gain-m-per-rad", type=float, default=None,
                        help="Measured derivative of mating-frame vertical_error with respect to calf residual.")
    parser.add_argument("--dock-posture-calibration-id", default=None)
    parser.add_argument("--diagnostic-snapshots", action="store_true",
                        help="Atomically save latest public mission view and measured bodies at each print interval.")
    parser.add_argument("--render-interval", type=int, default=20)
    parser.add_argument("--realtime-factor", type=float, default=0, help="maximum sim/wall speed; 0 is unpaced, including inference waiting")
    parser.add_argument("--capture", action="store_true", help="Save real Isaac RGB images at initialization and each mode change")
    parser.add_argument("--capture-interval", type=float, default=0, help="Optional periodic RGB images in simulated seconds")
    parser.add_argument("--video", action="store_true", help="Record the full live physics mission to simulation.mp4, in simulation time")
    parser.add_argument("--video-global", action="store_true",
                        help="Also record a fixed full-field camera to simulation_global.mp4 in the same physical episode; implies --video")
    parser.add_argument("--video-fps", type=float, default=10, help="Overview video frames per simulated second")
    parser.add_argument("--video-width", type=int, default=960)
    parser.add_argument("--video-height", type=int, default=540)
    parser.add_argument("--video-camera", choices=("overview", "follow"), default="overview",
                        help="Presentation only: fixed scene overview or measured active-team tracking.")
    parser.add_argument("--fast-exit", action="store_true", help="Exit batch process after flushing artifacts, skipping Kit teardown; preserves success/failure exit code")
    parser.add_argument("--motion-check", choices=("none", "stand", "forward"), default="none", help="Explicit low-level diagnostic; does not execute the mission")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--perception", choices=("auto", "off", "local"), default="auto",
                        help="local: onboard observations and evidence-scoped agents; off: known-map comparator")
    parser.add_argument("--sensor-rgb", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--sensor-interval", type=float, default=None)
    parser.add_argument("--user-instruction-file", type=Path,
                        help="UTF-8 user instruction for the configured goal-driven room task; does not invent arbitrary task verifiers.")
    parser.add_argument("--vision", action="store_true", help="Allow get_evidence to send recorded onboard RGB to a vision-capable model")
    parser.add_argument("--max-tool-rounds", type=int, default=3)
    parser.add_argument("--prompt-profile", choices=("full", "compact"), default="full")
    parser.add_argument("--agent-memory-turns", type=int, default=3)
    parser.add_argument("--decision-interval", type=float, default=3.0)
    parser.add_argument("--decision-min-interval", type=float, default=0.0,
                        help="Minimum simulation seconds between ordinary LLM deliberations; 0 preserves legacy scheduling.")
    parser.add_argument("--decision-min-wall-seconds", type=float, default=0.0,
                        help="Hard minimum wall seconds between LLM deliberations, including event-triggered ones.")
    parser.add_argument("--model-error-cooldown", type=float, default=0.0,
                        help="Simulation seconds to coalesce observations after a failed deliberation.")
    parser.add_argument("--agent-heartbeat", type=float, default=30.0,
                        help="Quiet idle refresh period in simulation seconds; active skills do not require model polling.")
    parser.add_argument("--agent-scheduling", choices=("event_driven", "periodic"), default="event_driven",
                        help="Event-driven collaboration with bounded refresh, or periodic deliberation baseline.")
    parser.add_argument("--max-calls", type=int, default=90)
    parser.add_argument("--api-timeout", type=float, default=90)
    parser.add_argument("--max-output-tokens", type=int, default=8192)
    parser.add_argument("--model-failure-limit", type=int, default=3,
                        help="Stop after this many consecutive failed model decisions; earlier failures issue no new commands, never rule takeover")
    parser.add_argument("--model-error-policy", choices=("hold", "explicit-rule-fallback"), default="explicit-rule-fallback",
                        help="Exploration/flexible LLM errors: hold forwards errors to the no-new-command runner failure budget; explicit-rule-fallback retains the logged rule fallback")
    parser.add_argument("--incomplete-retries", type=int, default=1, help="Bounded retries before an incomplete inference may return a decision")
    parser.add_argument("--transport-retries", type=int, choices=(0, 1, 2), default=0,
                        help="Explicit same-model transient transport retries, included in the hard API budget; no rule takeover.")
    parser.add_argument("--max-retry-output-tokens", type=int, default=16384)
    parser.add_argument("--capability-catalogue", type=Path, help="Measured capability trial catalogue; no untested capability is inferred")
    parser.add_argument("--nav2-route-assessment", action="store_true",
                        help="Connect optional real Nav2 read-only path assessment; does not replace the physical skill controller.")
    parser.add_argument("--nav2-execute-paths", action="store_true",
                        help="Explicitly use validated Nav2 forward paths for ordinary A/B navigation; requires route assessment. AB retains its registered native skills.")
    parser.add_argument("--nav2-turning-radius", type=float,
                        help="Explicit geometric Hybrid-A* profile radius; not a measured locomotion capability.")
    parser.add_argument("--skill-sequence", type=Path, help="Explicit offline validation command sequence; requires --controller rule")
    parser.add_argument("--reasoning-effort", choices=("omit", "none", "low", "medium", "high", "xhigh", "max"), default="medium")
    parser.add_argument("--pricing", nargs=3, type=float)
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    # Two small articulations are faster on CPU PhysX on this host; Isaac
    # rendering still uses the GPU. GPU physics remains an explicit option.
    parser.set_defaults(device="cpu")
    args = parser.parse_args()
    from mission_sim.docking_posture import DockingPosture
    try:
        DockingPosture(args.dock_posture_mode, args.dock_posture_response_gain_m_per_rad, args.dock_posture_calibration_id)
    except ValueError as exc:
        parser.error(str(exc))
    if args.model_failure_limit < 1:
        parser.error("--model-failure-limit must be positive")
    if args.agent_memory_turns < 1:
        parser.error("--agent-memory-turns must be positive")
    if args.nav2_execute_paths and not args.nav2_route_assessment:
        parser.error("--nav2-execute-paths requires --nav2-route-assessment")
    if args.nav2_route_assessment and (args.nav2_turning_radius is None
            or not math.isfinite(args.nav2_turning_radius) or args.nav2_turning_radius <= 0):
        parser.error("--nav2-route-assessment requires a positive explicit --nav2-turning-radius")
    for name in ("max_seconds", "max_wall_seconds", "physics_dt", "control_dt", "frame_interval", "print_interval", "decision_interval", "video_fps"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("warmup", "transition_settle", "realtime_factor", "capture_interval"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    for name in ("decision_min_interval", "decision_min_wall_seconds", "model_error_cooldown"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not math.isfinite(args.agent_heartbeat) or args.agent_heartbeat <= 0:
        parser.error("--agent-heartbeat must be finite and positive")
    if args.render_interval < 1:
        parser.error("--render-interval must be positive")
    if args.sensor_interval is not None and (not math.isfinite(args.sensor_interval) or args.sensor_interval <= 0):
        parser.error("--sensor-interval must be finite and positive")
    ratio = args.control_dt / args.physics_dt
    if abs(ratio-round(ratio)) > 1e-6 or ratio < 1:
        parser.error("--control-dt must be an integer multiple of --physics-dt")
    if args.video_fps * args.physics_dt > 1:
        parser.error("--video-fps must not exceed the physics tick rate")
    if any(value <= 0 or value % 2 for value in (args.video_width, args.video_height)):
        parser.error("--video-width and --video-height must be positive even integers")
    if args.video_global:
        args.video = True
    if args.capture or args.video:
        args.enable_cameras = True
    # AppLauncher consumes/removes its livestream argument when resolving its
    # settings. Preserve our presentation intent before handing it the args.
    stream_arg = getattr(args, "livestream", -1)
    args.live_view = stream_arg > 0 if stream_arg >= 0 else os.environ.get("LIVESTREAM", "0") in ("1", "2")
    args.output = (args.output or ROOT / "outputs/live_isaac" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    return args, AppLauncher


def make_controller(args, scenario=None):
    from mission_sim.controllers import LLMController, RuleController
    exploration = bool((scenario or {}).get("exploration", {}).get("enabled"))
    flexible = bool((scenario or {}).get("flexible_topology", {}).get("enabled"))
    allow_rule_fallback = getattr(args, "model_error_policy", "explicit-rule-fallback") == "explicit-rule-fallback"
    scheduling = getattr(args, "agent_scheduling", "event_driven")
    grounded_scheduling = dict(
        heartbeat_s=getattr(args, "agent_heartbeat", 30.0),
        decision_min_interval_s=getattr(args, "decision_min_interval", 0.0),
        minimum_decision_wall_s=getattr(args, "decision_min_wall_seconds", 0.0),
        model_error_cooldown_s=getattr(args, "model_error_cooldown", 0.0),
    )
    if args.skill_sequence:
        if args.controller != "rule":
            raise ValueError("--skill-sequence is an offline validation controller; choose --controller rule")
        from mission_sim.skill_sequence_controller import SequentialSkillController
        return SequentialSkillController(json.loads(args.skill_sequence.read_text(encoding="utf-8")))
    if args.controller == "rule":
        if flexible:
            from mission_sim.flexible_controller import FlexibleTopologyController
            return FlexibleTopologyController("rule", output_dir=args.output, allow_rule_fallback=allow_rule_fallback,
                                              scheduling=scheduling)
        if exploration:
            from mission_sim.exploration_controller import ExplorationController
            return ExplorationController("rule", output_dir=args.output, allow_rule_fallback=allow_rule_fallback,
                                         scheduling=scheduling)
        return RuleController()
    kwargs = dict(max_calls=args.max_calls, timeout=args.api_timeout, max_output_tokens=args.max_output_tokens,
                  api_key_env=args.api_key_env,
                  incomplete_retries=args.incomplete_retries, max_retry_output_tokens=args.max_retry_output_tokens,
                  transport_retries=getattr(args, "transport_retries", 0),
                  reasoning_effort=None if args.reasoning_effort == "omit" else args.reasoning_effort)
    if args.model:
        kwargs["model"] = args.model
    if args.base_url:
        kwargs["base_url"] = args.base_url
    if args.pricing:
        kwargs["pricing"] = tuple(args.pricing)
    if flexible:
        from mission_sim.flexible_controller import FlexibleTopologyController
        return FlexibleTopologyController(args.controller.split("-")[0], output_dir=args.output,
                                          mission_kind=scenario.get("research_protocol", {}).get("kind"),
                                          allow_rule_fallback=allow_rule_fallback,
                                          scheduling=scheduling,
                                          prompt_profile=getattr(args, "prompt_profile", "full"),
                                          memory_turns=getattr(args, "agent_memory_turns", 3),
                                          **grounded_scheduling,
                                          vision=args.vision, max_tool_rounds=args.max_tool_rounds, **kwargs)
    if exploration:
        from mission_sim.exploration_controller import ExplorationController
        return ExplorationController(args.controller.split("-")[0], output_dir=args.output,
                                     allow_rule_fallback=allow_rule_fallback,
                                     scheduling=scheduling,
                                     prompt_profile=getattr(args, "prompt_profile", "full"),
                                     memory_turns=getattr(args, "agent_memory_turns", 3),
                                     **grounded_scheduling,
                                     vision=args.vision, max_tool_rounds=args.max_tool_rounds, **kwargs)
    if args.perception == "local":
        from mission_sim.grounded_controller import GroundedLLMController
        return GroundedLLMController(mode=args.controller.split("-")[0], vision=args.vision,
                                     prompt_profile=getattr(args, "prompt_profile", "full"),
                                     memory_turns=getattr(args, "agent_memory_turns", 3),
                                     **grounded_scheduling,
                                     max_tool_rounds=args.max_tool_rounds, scheduling=scheduling, **kwargs)
    return LLMController(mode=args.controller.split("-")[0], **kwargs)


def dispatch_controller_decision(mission, controller, decision, observed_at, *, authority_generation=None,
                                 tick_recording=None):
    """Apply proposals through the runtime's single command admission gateway.

    Kept independent of Isaac so stale asynchronous decisions, idempotent
    retries and result correlation can be checked without a simulator or API.
    The controller never gets access to the mutable mission during inference.
    """
    if not isinstance(decision, dict) or not isinstance(decision.get("commands"), list):
        raise ValueError("Controller returned invalid commands")
    if any(not isinstance(command, dict) for command in decision["commands"]):
        raise ValueError("Controller commands must be objects")
    if tick_recording is not None:
        # Even a same-time submit can change jobs, resources and offers. A
        # saved frame is reusable only before this admission gateway mutates.
        tick_recording.invalidate()
    import copy
    commands = copy.deepcopy(decision["commands"])
    for command in commands:
        if authority_generation is not None:
            command.setdefault("expected_authority_generation", authority_generation)
        if decision.get("decision_id"):
            command.setdefault("decision_id", decision["decision_id"])
    mission._emit("decision", commands=commands, reason=decision.get("reason", ""),
                  observed_at=observed_at, decision_id=decision.get("decision_id"))
    results = []
    for command in commands:
        result = mission.dispatch(command)
        if hasattr(controller, "on_submit"):
            controller.on_submit(command, result, mission.time)
        results.append(result)
    return results


def deliberation_has_work(observation, *, sequence_pending=False, observation_needs=False):
    """Cheap scheduling gate that keeps idle peers available for assistance.

    A navigation commitment suppresses redundant planning only while it can
    progress. A blocked skill or unmet support request may need another actor,
    even when every remaining task already has a traveler.
    """
    jobs = observation.get("active_jobs", [])
    blocked = observation_needs or any(job.get("waiting") or job.get("phase", "").startswith("waiting")
                                       for job in jobs)
    tasks = observation.get("tasks", [])
    pending = sequence_pending or blocked or any(task["status"] == "pending" for task in tasks)
    idle = any(robot["active"] and not robot["busy"] for robot in observation["robots"].values())
    commitments = {job.get("target") for job in jobs if job["skill"] == "navigate"}
    unassigned = any(task["status"] == "pending" and task.get("node") not in commitments for task in tasks)
    return bool(pending and idle and (unassigned or not jobs or blocked))


def record_frame(observation):
    """Keep the timeline compact; full evidence lives in the sensor manifest.

    Controller inputs and actual tool exchanges have their own transcript. Do
    not duplicate hundreds of images' metadata in every 0.2-second robot frame.
    """
    import copy
    # Project before copying: dense query grids and historical evidence can
    # dwarf the actual timeline frame. Projection creates detached containers
    # without mutating input; the final deepcopy isolates every retained leaf.
    result = dict(observation)
    if "perception" in observation:
        perception = dict(observation["perception"])
        if "roles" in perception:
            discarded = {"_configuration_service", "evidence", "graph", "shared_reports",
                         "capabilities", "visual_records", "capability_trials"}
            roles = {}
            for role, original in perception["roles"].items():
                view = {key: value for key, value in original.items() if key not in discarded}
                regions = {}
                for name, region in original.get("regions", {}).items():
                    compact = {key: value for key, value in region.items() if key in
                               ("status", "coverage", "evidence_ids", "sources", "updated_at", "stale", "conflict")}
                    compact["evidence_ids"] = region.get("evidence_ids", [])[-3:]
                    regions[name] = compact
                view["regions"] = regions
                roles[role] = view
            perception["roles"] = roles
        result["perception"] = perception
    return copy.deepcopy(result)


class ControlTickRecording:
    """Reuse only a detached recorded frame for this control tick's diagnostic.

    Decision inputs are never cached here. The runner creates a fresh instance
    on each control tick, and command admission invalidates any saved frame.
    """

    def __init__(self, project=record_frame):
        self._project = project
        self._frame = None
        self._added_commands = False

    def invalidate(self):
        self._frame = None

    @property
    def has_frame(self):
        return self._frame is not None

    def record(self, observation, commands):
        self._added_commands = "velocity_commands" not in observation
        self._frame = self._project({**observation, "velocity_commands": commands})
        return self._frame

    def diagnostic(self, observe):
        if self._frame is None:
            return self._project(observe())
        result = self._project(self._frame)
        if self._added_commands:
            result.pop("velocity_commands", None)
        return result


class RuntimeWallTimings:
    """Low-overhead host timings at non-nested main-thread call sites.

    No per-tick samples, profiling hooks, GPU synchronization or changes to
    simulator clocks. Async inference/kernel execution is not GPU-time data.
    """

    def __init__(self, clock=None):
        self._clock = clock or time.perf_counter
        self._stages = {}
        self.counters = {}

    def call(self, stage, operation, *args, **kwargs):
        began = self._clock()
        failed = False
        try:
            return operation(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            elapsed = self._clock()-began
            row = self._stages.setdefault(stage, {"calls": 0, "host_wall_seconds": 0.,
                                                  "maximum_call_seconds": 0., "failed_calls": 0})
            row["calls"] += 1
            row["host_wall_seconds"] += elapsed
            row["maximum_call_seconds"] = max(row["maximum_call_seconds"], elapsed)
            row["failed_calls"] += int(failed)

    def snapshot(self, window_wall_seconds):
        import copy
        stages = copy.deepcopy(self._stages)
        measured = sum(row["host_wall_seconds"] for row in stages.values())
        return {"scope": "episode loop and finalization; excludes setup, initial observations and warmup",
                "clock": "perf_counter host wall; no GPU synchronization or kernel attribution",
                "call_sites": "non-nested on the runner thread; async model work may overlap",
                "window_wall_seconds": window_wall_seconds, "measured_call_wall_seconds": measured,
                "unattributed_wall_seconds": max(0., window_wall_seconds-measured),
                "stages": stages, "counters": dict(self.counters)}


def write_runtime_diagnostic(output, latest):
    temporary = output / "latest_runtime.json.tmp"
    temporary.write_text(json.dumps(latest, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(output / "latest_runtime.json")


def append_terminal_observation(mission, frames):
    """Keep existing evidence if a runtime bug also breaks the last view.

    A stale frame is never retimed or presented as terminal measurement. The
    original failure can still be exported with metrics, video and events.
    """
    try:
        observation = mission.observe()
        frames.append(record_frame(observation))
        return observation, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def validate_task_sensors(args, scenario):
    visual = any(task.get("verification", {}).get("kind") == "visual_indicator" for task in scenario.get("tasks", []))
    rgb = args.sensor_rgb if args.sensor_rgb is not None else scenario.get("perception", {}).get("rgb", True)
    if visual and (args.perception != "local" or not rgb):
        raise ValueError("Visual inspection tasks require --perception local with onboard RGB enabled")


def execute(app, args, scenario, controller):
    validate_task_sensors(args, scenario)
    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationContext
    from mission_sim.isaac_scene import build_scene, setup_overview_camera, aim_overview_camera, save_camera_frame
    from mission_sim.isaac_motion import PolicyMotion
    from mission_sim.live_runtime import LiveMission
    from mission_sim.runner import save_episode

    grounded = args.perception == "local"
    exploration = bool(scenario.get("exploration", {}).get("enabled"))
    flexible = bool(scenario.get("flexible_topology", {}).get("enabled"))
    if (exploration or flexible) and not grounded:
        raise ValueError("Unknown exploration requires onboard --perception local")
    sim = SimulationContext(sim_utils.SimulationCfg(dt=args.physics_dt, device=args.device,
                            render_interval=args.render_interval, enable_scene_query_support=grounded))
    # Batch cameras are sampled explicitly below. Continuous rendering adds no
    # feedback to this state-based controller; keep it for GUI/livestream only.
    continuous_render = not args.headless or args.live_view
    robots, joints, scene = build_scene(sim, scenario)
    if scenario.get("inspection_targets"):
        from mission_sim.inspection_scene import spawn_inspection_targets
        spawn_inspection_targets(sim, scenario, args.output)
    overview_focal = (35. if args.video and args.video_camera == "follow"
                      else float(scenario.get("overview_focal_length", 20.)))
    if not math.isfinite(overview_focal) or overview_focal <= 0:
        raise ValueError("overview_focal_length must be finite and positive")
    camera = (setup_overview_camera(args.video_width, args.video_height, focal_length=overview_focal) if args.video
              else setup_overview_camera(focal_length=overview_focal) if args.capture else None)
    global_camera = global_framing = None
    if args.video_global:
        from mission_sim.camera_framing import fixed_scene_camera
        global_framing = fixed_scene_camera(scenario, width=args.video_width, height=args.video_height)
        global_camera = setup_overview_camera(args.video_width, args.video_height,
            focal_length=global_framing["focal_length_mm"], prim_path="/World/MissionGlobalCamera")
    sensors = perception = None
    sensor_config = {**scenario.get("perception", {})}
    if flexible:
        sensor_config["retain_world_points_for_shared_memory"] = True
        if scenario.get("support_surfaces") or scenario.get("motion_segments"):
            raise ValueError("Flexible unknown-map runs reject authored support and motion routes")
    # Explicit surveyed support prior only; scene obstacles/target truth are
    # never passed to perception. This fixture map is not a SLAM estimate.
    if scenario.get("support_surfaces"):
        sensor_config["support_surfaces"] = scenario["support_surfaces"]
    if args.sensor_rgb is not None:
        sensor_config["rgb"] = args.sensor_rgb
    sensor_interval = args.sensor_interval or sensor_config.get("sample_period", .5)
    if grounded:
        from mission_sim.isaac_sensors import OnboardSensors
        from mission_sim.perception import PerceptionSystem
        from mission_sim.grounded_runtime import GroundedMission
        sensors = OnboardSensors(sim, scene, args.output, sensor_config)
        capabilities = {
            "A": {"morphology": "D1h", "policy": scenario.get("d1h_profile", "flat"), "validated_domain": "flat demo routes", "step_height_m": None},
            "B": {"morphology": "D1h", "policy": scenario.get("d1h_profile", "flat"), "validated_domain": "flat demo routes", "step_height_m": None},
            "AB": {"morphology": "D1", "policy": scenario.get("d1_profile", "flat_lab"), "validated_domain": "flat demo routes", "step_height_m": None,
                   "motion_resources": 1, "independent_viewpoint_motion": False},
            "note": "Task requires is an explicit workflow constraint. No measured stair/high-platform capability is claimed."
        }
        if args.capability_catalogue:
            from mission_sim.skill_capabilities import load_catalogue
            capabilities["trial_catalogue"] = load_catalogue(args.capability_catalogue)
        if scenario.get("inspection_catalogue") or sensor_config.get("depth_geometry"):
            from mission_sim.task_perception import TaskPerceptionSystem
            perception = TaskPerceptionSystem(scenario["graph"], sensor_config, args.output, capabilities,
                                               catalogue=scenario.get("inspection_catalogue", []))
        else:
            perception = PerceptionSystem(scenario["graph"], sensor_config, args.output, capabilities)
        semantic_frontend = sensor_config.get("semantic_detection", {})
        if semantic_frontend.get("enabled"):
            if not hasattr(perception, "semantic_memory"):
                raise ValueError("Semantic image detection requires the RGB-D task perception adapter")
            from mission_sim.semantic_detector import GroundingDinoSemanticDetector
            detector_options = {key: semantic_frontend[key] for key in (
                "model_directory", "device", "threshold", "text_threshold", "minimum_interval_s",
                "heartbeat_s", "maximum_boxes") if key in semantic_frontend}
            perception.semantic_detector = GroundingDinoSemanticDetector(output_dir=args.output, **detector_options)
            perception.semantic_memory.frontend = perception.semantic_detector.metadata()
            print("[SEMANTIC] Local Grounding DINO loaded; detections require same-frame depth grounding.", flush=True)
    sim.reset()
    if camera:
        aim_overview_camera(camera, scene)
    if global_camera is not None:
        aim_overview_camera(global_camera, global_framing)
    motion = PolicyMotion(sim, robots, joints, spawn_heights=scene["spawn_heights"],
                          d1h_profile=scenario.get("d1h_profile", "flat"), d1_profile=scenario.get("d1_profile", "flat_lab"),
                          docking_parameters=scenario.get("parameters", {}),
                          environment_conditions=scene["motion_environment_conditions"],
                          policy_telemetry_enabled=args.policy_telemetry,
                          initial_mode=scenario.get("initial_mode", "SPLIT"),
                          dock_posture_mode=getattr(args, "dock_posture_mode", "disabled"),
                          dock_posture_response_gain=getattr(args, "dock_posture_response_gain_m_per_rad", None),
                          dock_posture_calibration_id=getattr(args, "dock_posture_calibration_id", None))
    if perception:
        for actor in ("A", "B", "AB"):
            metadata = motion.policy_metadata(actor)
            perception.capabilities[actor].update({key: value for key, value in metadata.items()
                                                   if key != "control_config"})
    motion.activate_mode(scenario.get("initial_mode", "SPLIT"), scene["spawn_poses"], sim_time=0)
    isaac_time_start = float(sim.current_time)
    args.output.mkdir(parents=True, exist_ok=True)
    physics_time = 0.0
    physics_steps = 0
    warmup_frames = []
    print(f"[LIVE] WARMUP {args.warmup:.2f}s, physical joint control; output={args.output}", flush=True)
    while physics_time < args.warmup - 1e-9 and app.is_running():
        if hasattr(motion, "set_docking_authorized"):
            motion.set_docking_authorized(False)
        motion.step_policy({}, physics_time)
        sim.step(render=False)
        if continuous_render and physics_steps % args.render_interval == 0:
            sim.render()
        motion.update(args.physics_dt)
        physics_steps += 1
        physics_time += args.physics_dt
    measured = motion.read_states()
    warmup_frames.append({"physics_time": physics_time, "robots": measured})
    print("[LIVE] INITIAL " + json.dumps({a: {k:s[k] for k in ("pose", "z", "speed", "upright")} for a,s in measured.items() if s["active"]}), flush=True)
    if scenario.get("motion_segments"):
        from mission_sim.motion_skills import MotionSkillPackage
        from mission_sim.motion_skill_runtime import MotionSkillMissionMixin
        from mission_sim.motion_fixture_validation import validate_motion_fixtures
        from mission_sim.skill_capabilities import load_catalogue
        if not args.capability_catalogue:
            raise ValueError("motion_segments require --capability-catalogue with matching physical trials")
        class MotionLiveMission(MotionSkillMissionMixin, LiveMission):
            pass
        if grounded:
            class MotionGroundedMission(MotionSkillMissionMixin, GroundedMission):
                pass
            mission = MotionGroundedMission(scenario, perception, seed=args.seed)
        else:
            mission = MotionLiveMission(scenario, seed=args.seed)
        package = MotionSkillPackage(load_catalogue(args.capability_catalogue), scenario["graph"],
                                      scenario["motion_segments"], motion.policy_metadata)
        scene["motion_fixture_validation"] = validate_motion_fixtures(scenario, package.list_skills())
        mission.attach_motion_skills(package, motion, output_dir=args.output)
    elif flexible:
        from mission_sim.flexible_runtime import FlexibleTopologyMission
        research_kind = scenario.get("research_protocol", {}).get("kind")
        if research_kind in ("explicit_three_stage_commissioning", "goal_driven_semantic_room_mission"):
            from mission_sim.research_terrain_runtime import ResearchTerrainMissionMixin
            from mission_sim.research_protocol import ResearchProtocolMissionMixin
            from mission_sim.observed_corridor_runtime import ObservedCorridorMissionMixin
            from mission_sim.skill_capabilities import load_catalogue
            if not args.capability_catalogue:
                raise ValueError("Research commissioning requires a matching measured capability catalogue")
            if research_kind == "goal_driven_semantic_room_mission":
                from mission_sim.room_mission import RoomMissionMixin
                protocol_mixin = RoomMissionMixin
            else:
                protocol_mixin = ResearchProtocolMissionMixin
            class ResearchMission(ObservedCorridorMissionMixin, protocol_mixin, ResearchTerrainMissionMixin, FlexibleTopologyMission):
                pass
            mission = ResearchMission(scenario, perception, seed=args.seed, output_dir=args.output)
            mission.attach_research_terrain(scenario, load_catalogue(args.capability_catalogue), motion)
            scene["motion_fixture_validation"] = mission.research_terrain_audit
        else:
            mission = FlexibleTopologyMission(scenario, perception, seed=args.seed, output_dir=args.output)
    elif exploration:
        from mission_sim.exploration_runtime import ExplorationMission
        mission = ExplorationMission(scenario, perception, seed=args.seed, output_dir=args.output)
    else:
        mission = GroundedMission(scenario, perception, seed=args.seed) if grounded else LiveMission(scenario, seed=args.seed)
    mission.update(measured, 0)
    if sensors:
        mission.ingest(sensors.capture(measured, mission.mode, mission.epoch, mission.time), measured)
    next_sensor = sensor_interval
    last_sensor = mission.time
    dashboard = None
    if not args.headless or args.live_view:
        from mission_sim.isaac_dashboard import MissionDashboard
        dashboard = MissionDashboard()
    frames = [record_frame(mission.observe())]
    mode_seen = None
    next_frame = args.frame_interval
    next_print = 0.0
    next_capture = 0.0
    commands = {}
    posture_measured_at = physics_time
    commands_authority_generation = mission.authority_generation
    controller_pending = None
    controller_observed_at = 0.0
    controller_observed_authority = None
    next_decision = 0.0
    decision_count = 0
    last_decision_reason = "等待任务决策"
    settle_until = 0.0
    started = time.monotonic()
    timings = RuntimeWallTimings()
    tick_recording = None
    control_steps = round(args.control_dt / args.physics_dt)
    episode_steps = 0
    stop_reason = "horizon"
    error = None
    from mission_sim.model_faults import ModelFailureBudget
    from mission_sim.llm import LLMError
    model_failures = ModelFailureBudget(args.model_failure_limit)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-agent") if args.controller != "rule" else None
    video = None
    video_recorders, video_metadata = {}, {}
    recording_session_id = uuid.uuid4().hex if args.video else None
    episode_start_isaac_time = float(sim.current_time)
    telemetry_stream = ((args.output / "policy_telemetry.jsonl").open("w", encoding="utf-8")
                        if args.policy_telemetry else None)
    camera_trace = []
    navigation_backend = None
    navigation_status_at_close = None

    def full_observation():
        from mission_sim.robot_skill_services import publish_skill_directory
        from mission_sim.semantic_scene_graph import publish_semantic_maps
        if getattr(perception, "semantic_detector", None) is not None:
            perception.semantic_memory.frontend = perception.semantic_detector.metadata()
        observation = timings.call("full_observe", mission.observe)
        publish_semantic_maps(observation)
        execution_status = getattr(mission, "navigation_execution_status", None)
        if callable(execution_status):
            observation["navigation_execution"] = execution_status()
        status = navigation_backend.health() if navigation_backend is not None else None
        return publish_skill_directory(mission, observation, nav2_status=status)

    def project_record(observation):
        return timings.call("record_projection", record_frame, observation)

    def capture_video_frame(stamp, *, dt=0., final=False):
        if args.video_camera == "follow":
            from mission_sim.camera_framing import measured_team_camera
            framing = measured_team_camera(motion.read_states())
            if framing is not None:
                aim_overview_camera(camera, framing)
                camera_trace.append({"time": stamp, **framing})
        cameras = {"primary": camera}
        if global_camera is not None:
            cameras["global"] = global_camera
        capture_video_streams(sim, cameras, video_recorders, stamp,
                              physics_tick=episode_steps, dt=dt, final=final)

    def apply_decision(decision, observed_at, observed_authority):
        nonlocal next_decision, decision_count, last_decision_reason
        results = timings.call("decision_dispatch", dispatch_controller_decision,
            mission, controller, decision, observed_at, authority_generation=observed_authority,
            tick_recording=tick_recording)
        decision_count += 1
        last_decision_reason = decision.get("reason", "")
        for command, result in zip(decision["commands"], results):
            print(f"[LIVE] COMMAND t={mission.time:.2f} {json.dumps(command)} -> {json.dumps(result)}", flush=True)
        next_decision = mission.time + args.decision_interval

    interrupted_by = None

    def request_stop(signum, _frame):
        nonlocal interrupted_by
        interrupted_by = signal.Signals(signum).name

    # Isaac installs its own interrupt handler. Request a loop exit instead so
    # finite validation runs can retain their failure metrics and video.
    prior_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        if getattr(args, "nav2_route_assessment", False):
            if not flexible:
                raise ValueError("Nav2 assessment currently requires the flexible observed-grid snapshot")
            from mission_sim.nav2_backend import Nav2PlanningClient
            navigation_backend = Nav2PlanningClient(repository=ROOT,
                log_path=args.output / "nav2_planner.log")
            navigation_backend.start()
            if getattr(args, "nav2_execute_paths", False):
                mission.set_navigation_backend(navigation_backend, profile={
                    "planner": "hybrid", "minimum_turning_radius": args.nav2_turning_radius,
                    "motion_model_for_search": "DUBIN"})
            model_controller = getattr(controller, "model", controller)
            if hasattr(model_controller, "navigation_backend"):
                model_controller.navigation_backend = navigation_backend
                model_controller.navigation_profile = {
                    "planner": "hybrid", "minimum_turning_radius": args.nav2_turning_radius}
        if args.video:
            from mission_sim.video import SimulationVideoRecorder, capture_video_streams, close_video_streams
            identity = {"recording_session_id": recording_session_id,
                        "source_run": args.output.name,
                        "scenario_sha256": hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest(),
                        "physics_tick_dt_seconds": args.physics_dt,
                        "physics_tick_origin": "episode_start_after_warmup",
                        "warmup_physics_steps": physics_steps,
                        "isaac_episode_start": episode_start_isaac_time,
                        "sampling": "same_live_physics_tick_single_render",
                        "presentation_only": True}
            manifest_path = args.output / "implementation_manifest.json"
            if manifest_path.is_file():
                identity["implementation_manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            video = SimulationVideoRecorder(args.output, width=args.video_width, height=args.video_height,
                fps=args.video_fps, sim_start=mission.time,
                identity={**identity, "camera_id": "primary", "camera_mode": args.video_camera,
                          "camera_focal_length_mm": overview_focal})
            video_recorders["primary"] = video
            if global_camera is not None:
                video_recorders["global"] = SimulationVideoRecorder(args.output,
                    width=args.video_width, height=args.video_height, fps=args.video_fps,
                    sim_start=mission.time, stream_name="global",
                    identity={**identity, "camera_id": "global", "camera_mode": "fixed_global",
                              "camera_focal_length_mm": global_framing["focal_length_mm"],
                              "camera_framing": global_framing})
        with torch.inference_mode():
            if video:
                timings.call("video_capture", capture_video_frame, mission.time)
            while app.is_running() and mission.time < args.max_seconds - 1e-9:
                if interrupted_by:
                    stop_reason = "interrupted"
                    error = f"Run interrupted by {interrupted_by} before completion"
                    mission._emit("execution_interrupted", reason=error)
                    break
                if getattr(controller, "halted", False):
                    stop_reason = "skill_sequence_failed"
                    break
                if time.monotonic() - started >= args.max_wall_seconds:
                    stop_reason = "wall_timeout"
                    break
                if episode_steps % control_steps == 0:
                    # This instance cannot reuse a view from an earlier tick.
                    tick_recording = ControlTickRecording(project_record)
                    states = timings.call("state_read", motion.read_states)
                    commands = timings.call("mission_update", mission.update,
                                            states, 0 if episode_steps == 0 else args.control_dt)
                    posture_measured_at = physics_time
                    commands_authority_generation = mission.authority_generation
                    if hasattr(controller, "on_runtime_events"):
                        controller.on_runtime_events(mission.events, mission.time, mission.epoch)
                    if mission.fatal_error:
                        stop_reason = "robot_state_failure"
                        error = mission.fatal_error
                        break
                    transition = mission.take_transition()
                    if transition:
                        # Preserve the physical pre-switch state. A picture
                        # after replacement cannot verify that the halves
                        # actually approached each other before latching.
                        before = full_observation()
                        before["transition_pending"] = transition
                        before["physical_states"] = states
                        frames.append(project_record(before))
                        if camera and args.capture:
                            sim.render()
                            sim.render()
                            save_camera_frame(camera, args.output / "captures" / f"{mission.time:07.2f}_before_{transition['mode']}.png", args.control_dt)
                        try:
                            timings.call("native_mode_activation", motion.activate_mode,
                                transition["mode"], transition["poses"], sim_time=physics_time)
                            states = timings.call("state_read", motion.read_states)
                            timings.call("native_transition_acknowledgement", mission.confirm_transition, states)
                        except Exception as exc:
                            # A backend may fail after changing articulation.
                            # Record uncertainty; never replay or pretend to
                            # roll the physical operation back from a log.
                            if mission._pending_transition is not None:
                                mission.fail_transition(f"{type(exc).__name__}: {exc}")
                            raise
                        # Unlocked halves must immediately receive the closed-
                        # loop separation commands. Zero wheel-policy commands
                        # during a blanket delay can drift the touching pair.
                        settle_until = mission.time + (args.transition_settle if transition["mode"] == "COMBINED" else 0.0)
                        commands = (timings.call("mission_update", mission.update, states, 0.0)
                                    if transition["mode"] == "SPLIT" else {})
                        commands_authority_generation = mission.authority_generation
                        after = full_observation()
                        after["transition_applied"] = transition
                        after["physical_states"] = states
                        frames.append(project_record(after))
                        if camera and args.capture:
                            sim.render()
                            sim.render()
                            save_camera_frame(camera, args.output / "captures" / f"{mission.time:07.2f}_after_{transition['mode']}.png", args.control_dt)
                        print(f"[LIVE] MORPHOLOGY t={mission.time:.2f} -> physics={transition['mode']} skill_mode={mission.mode}", flush=True)
                        # PhysX query broadphase is refreshed by a physics
                        # step, not by a render. Do not map the activation
                        # instant before the next measured control tick.
                        next_sensor = mission.time + args.control_dt
                    requested_capture = sensors and not transition and mission.capture_requested and mission.time >= last_sensor + min(.25, sensor_interval)
                    if sensors and not transition and (mission.time >= next_sensor - 1e-9 or requested_capture):
                        acquired = timings.call("sensor_capture", sensors.capture,
                                                states, mission.mode, mission.epoch, mission.time)
                        timings.call("sensor_ingest", mission.ingest, acquired, states)
                        commands = timings.call("mission_update", mission.update, states, 0.0)
                        commands_authority_generation = mission.authority_generation
                        last_sensor = mission.time
                        next_sensor = mission.time + sensor_interval
                    if args.motion_check != "none":
                        commands = {actor: ([0.25, 0, 0] if args.motion_check == "forward" else [0, 0, 0]) for actor in motion.active_actors}
                    else:
                        if mission.done and (not args.skill_sequence or controller.completed):
                            stop_reason = "completed"
                            break
                        if controller_pending is not None and controller_pending.done():
                            try:
                                decision = controller_pending.result()
                            except LLMError as exc:
                                event = model_failures.failed(exc, mission.time,
                                    budget_exhausted=controller.stats.get("requests", 0) >= args.max_calls)
                                mission._emit("model_decision_failed_no_new_commands", **{k: v for k, v in event.items() if k != "time"})
                                if event["stop"]:
                                    stop_reason, error = "model_unavailable", str(exc)
                                    break
                                decision = {"commands": [], "reason": "MODEL_ERROR_NO_NEW_COMMANDS: "+str(exc)}
                            else:
                                model_failures.succeeded()
                            apply_decision(decision, controller_observed_at, controller_observed_authority)
                            controller_pending = None
                        # Scheduling needs only runtime telemetry. Building all
                        # role-local maps, image metadata and task measurements
                        # at the 50 Hz control rate adds work without acquiring
                        # new evidence. Build a full immutable view only when a
                        # decision is actually dispatched (and for recordings).
                        obs = timings.call("light_observe", LiveMission.observe, mission)
                        sequence_pending = bool(args.skill_sequence and not controller.completed)
                        work_available = deliberation_has_work(obs, sequence_pending=sequence_pending,
                            observation_needs=bool(getattr(mission, "_support_observation_needs", {})))
                        if mission.time >= settle_until and controller_pending is None and work_available and mission.time >= next_decision:
                            if getattr(controller, "requires_perception", True):
                                obs = full_observation()
                            should_decide = getattr(controller, "should_decide", lambda _obs: True)
                            if should_decide(obs):
                                if executor:
                                    controller_observed_at = mission.time
                                    controller_observed_authority = mission.authority_generation
                                    controller_pending = executor.submit(controller.decide, obs)
                                else:
                                    decision = timings.call("controller_decide_sync", controller.decide, obs)
                                    apply_decision(decision, mission.time, mission.authority_generation)
                            else:
                                # Recheck at the deliberation rate. High-rate
                                # state/authority validation remains in update.
                                next_decision = mission.time + args.decision_interval
                    if mission.time < settle_until:
                        commands = {}
                    if mission.time >= next_frame - 1e-9:
                        frame = full_observation()
                        frames.append(tick_recording.record(frame, commands))
                        # Dashboard receives its own full view as before.
                        frame["velocity_commands"] = commands
                        if dashboard:
                            dashboard.update(frame, last_decision_reason)
                        next_frame = mission.time + args.frame_interval
                    if camera and args.capture and (mode_seen != mission.mode or (args.capture_interval > 0 and mission.time >= next_capture)):
                        sim.render()
                        sim.render()
                        save_camera_frame(camera, args.output / "captures" / f"{mission.time:07.2f}_{mission.mode}.png", args.control_dt)
                        next_capture = mission.time + args.capture_interval
                    mode_seen = mission.mode
                    if mission.time >= next_print - 1e-9:
                        if args.diagnostic_snapshots:
                            counter = "diagnostic_reused_recording" if tick_recording.has_frame else "diagnostic_fresh_observation"
                            timings.counters[counter] = timings.counters.get(counter, 0)+1
                            latest = {"time": mission.time, "view": tick_recording.diagnostic(full_observation),
                                      "measured": timings.call("state_read", motion.read_states), "last_decision_reason": last_decision_reason,
                                      "model_summary": {key: controller.stats.get(key) for key in (
                                          "requests", "errors", "model", "returned_model", "transport_retries",
                                          "transport_recoveries", "incomplete_retries")},
                                      "transport_failures": list(controller.stats.get("transport_failures", []))}
                            timings.call("diagnostic_write", write_runtime_diagnostic, args.output, latest)
                        if telemetry_stream is not None:
                            telemetry = motion.policy_telemetry()
                            telemetry.update(mission_time=mission.time, requested_commands=commands)
                            telemetry_stream.write(json.dumps(telemetry, ensure_ascii=False, allow_nan=False) + "\n")
                            telemetry_stream.flush()
                        summary = {a:{"xy":[round(v,3) for v in s["pose"][:2]], "yaw":round(s["pose"][2],2), "z":round(s["z"],3), "speed":round(s["speed"],2)} for a,s in states.items() if s["active"]}
                        print(f"[LIVE] STATE t={mission.time:.2f} mode={mission.mode} jobs={len(mission.jobs)} {json.dumps(summary)}", flush=True)
                        if mission.mode == "DOCKING":
                            alignment = timings.call("light_observe", LiveMission.observe, mission).get("dock_alignment")
                            if alignment:
                                dock_job = next((job for job in mission.jobs.values() if job["skill"] == "dock"), {})
                                print("[LIVE] DOCK " + json.dumps({**alignment, "phase": dock_job.get("phase"), "commands": commands}), flush=True)
                        if mission.mode == "SPLITTING":
                            split_job = next((job for job in timings.call("light_observe", LiveMission.observe, mission)["active_jobs"] if job["skill"] == "split"), {})
                            print("[LIVE] SPLIT " + json.dumps({
                                "phase": split_job.get("phase"),
                                "settled_seconds": split_job.get("settled_seconds"),
                                "measurement": split_job.get("separation_measurement"),
                                "commands": commands,
                            }), flush=True)
                        next_print = mission.time + args.print_interval
                # Use the actual episode physics tick clock, including ticks
                # between the 50 Hz high-level mission updates. Rendering does
                # not advance physics or change control-policy refresh rates.
                video_time = episode_steps * args.physics_dt
                if video and video.due(video_time):
                    timings.call("video_capture", capture_video_frame, video_time, dt=1 / args.video_fps)
                if args.motion_check == "none":
                    commands = mission.guard_velocity_commands(commands,
                        expected_generation=commands_authority_generation)
                if hasattr(motion, "set_docking_authorized"):
                    motion.set_docking_authorized(mission.mode == "DOCKING")
                if hasattr(motion, "set_docking_posture_context"):
                    motion.set_docking_posture_context(mission.docking_posture_context(),
                                                       issued_at=posture_measured_at)
                timings.call("policy_step", motion.step_policy, commands, physics_time)
                # Core step(render=True) advances a rendering_dt interval,
                # which can contain multiple physics ticks without policy/PD
                # refresh. Step exactly once, then render without advancing.
                timings.call("physics_step", sim.step, render=False)
                if continuous_render and physics_steps % args.render_interval == 0:
                    timings.call("continuous_render", sim.render)
                # Diagnostic wrappers around motion.update remain inside this
                # measured stage, including any native root trace serialization.
                timings.call("motion_update", motion.update, args.physics_dt)
                physics_steps += 1
                episode_steps += 1
                physics_time += args.physics_dt
                if args.realtime_factor > 0:
                    delay = started + episode_steps * args.physics_dt / args.realtime_factor - time.monotonic()
                    if delay > 0:
                        time.sleep(min(delay, args.physics_dt / args.realtime_factor))
            if not app.is_running() and stop_reason == "horizon":
                stop_reason = "window_closed"
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        error = "Run interrupted before completion"
        mission._emit("execution_interrupted", reason=error)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        stop_reason = "execution_error"
        mission._emit("execution_error", reason=error)
        traceback.print_exc()
    finally:
        if telemetry_stream is not None:
            telemetry_stream.close()
        if video_recorders:
            try:
                # Preserve the terminal scene even when completion occurs
                # between regular camera deadlines. This is a final still,
                # not additional simulated motion.
                terminal_video_time = episode_steps * args.physics_dt
                if app.is_running() and (not video.capture_times or terminal_video_time > video.capture_times[-1] + 1e-9):
                    timings.call("video_capture", capture_video_frame, terminal_video_time, final=True)
            except Exception as exc:
                error = error or f"video_final_capture: {type(exc).__name__}: {exc}"
                mission._emit("video_error", reason=str(exc))
            finally:
                video_metadata, video_errors = timings.call("video_finalize", close_video_streams, video_recorders,
                    episode_steps * args.physics_dt, completed=stop_reason == "completed" and error is None)
                for stream_name, reason in video_errors.items():
                    error = error or f"video_finalize[{stream_name}]: {reason}"
                    mission._emit("video_error", stream=stream_name, reason=reason)
        if executor:
            if controller_pending:
                controller_pending.cancel()
            timings.call("controller_shutdown_wait", executor.shutdown, wait=True, cancel_futures=True)
        if navigation_backend is not None:
            navigation_status_at_close = navigation_backend.health()
            navigation_backend.close()
    terminal_view, terminal_view_error = timings.call("terminal_observation", append_terminal_observation, mission, frames)
    if terminal_view is not None:
        from mission_sim.semantic_scene_graph import publish_semantic_maps
        publish_semantic_maps(terminal_view)
        if frames and frames[-1]["time"] == terminal_view["time"]:
            frames[-1] = record_frame(terminal_view)
    if terminal_view_error:
        error = error or "terminal_observation: "+terminal_view_error
        if stop_reason == "completed":
            stop_reason = "execution_error"
        mission._emit("terminal_observation_unavailable", reason=terminal_view_error,
                      last_recorded_frame_time=frames[-1]["time"] if frames else None,
                      no_stale_frame_retiming=True)
    if dashboard and terminal_view is not None:
        dashboard.update(terminal_view, last_decision_reason)
    metrics = mission.metrics()
    metrics["success"] = bool(metrics["success"] and stop_reason == "completed" and error is None)
    if args.motion_check != "none":
        stop_reason = "diagnostic_completed" if not mission.fatal_error and stop_reason == "horizon" else stop_reason
        metrics["success"] = stop_reason == "diagnostic_completed"
    metrics.update(stop_reason=stop_reason, error=error, controller=args.controller if args.motion_check == "none" else f"diagnostic_{args.motion_check}",
                   wall_seconds=round(time.monotonic()-started,3), decisions=decision_count,
                   llm=dict(controller.stats), physics_steps=physics_steps, physics_seconds=physics_time,
                   isaac_elapsed_seconds=float(sim.current_time)-isaac_time_start,
                   physics_clock_error_seconds=(float(sim.current_time)-isaac_time_start)-physics_time,
                   motion_audit=motion.audit(), fidelity="isaac_articulated_physics_onnx_with_abstract_latch")
    metrics["runtime_performance"] = timings.snapshot(time.monotonic()-started)
    metrics["model_availability"] = {"failed_decisions": len(model_failures.events),
        "consecutive_failures_at_stop": model_failures.consecutive, "events": model_failures.events,
        "runner_rule_takeover": False,
        "controller_rule_fallback_decisions": controller.stats.get("fallback_decisions", 0),
        "scope": "runner failures issue no new commands; controller-specific explicit_rule_fallback is separately recorded"}
    metrics["agent_framework"] = {
        "scheduling_requested": args.agent_scheduling,
        "scheduling_effective": controller.stats.get("orchestration", {}).get("scheduling", "legacy_periodic"),
        "command_gateway": "LiveMission.dispatch",
        "physics_tick_authority_check": True,
        "transport": "ideal_in_process",
        "planning_scope": "finite_current_offers" if flexible else "controller_specific",
        "robot_service_directory": "published_frozen_services_and_actions",
        "nav2_route_assessment": navigation_status_at_close or {"status": "not_connected"},
        "nav2_motion_controller_connected": False,
        "nav2_path_execution_adapter_connected": bool(mission.navigation_execution_status().get("enabled"))
            if callable(getattr(mission, "navigation_execution_status", None)) else False,
        "navigation_execution": (mission.navigation_execution_status()
            if callable(getattr(mission, "navigation_execution_status", None)) else
            {"backend": "native", "nav2_execution_connected": False}),
    }
    metrics["collision_geometry_audit"] = {key: scene.get(key) for key in
        ("robot_collision_policy", "collision_import_identity", "collision_shape_audit",
         "support_collision_union_audit")}
    if scenario.get("motion_segments") or scenario.get("research_protocol", {}).get("kind") == "explicit_three_stage_commissioning":
        results = [event for event in mission.events if event.get("type") == "motion_skill_result"]
        metrics["motion_skills"] = {
            "registered": (mission._motion_skill_package.list_skills()
                           if getattr(mission, "_motion_skill_package", None) is not None else []),
            "attempts": len(results),
            "succeeded": sum(event.get("status") == "SUCCEEDED" for event in results),
            "results": results,
            "fixture_validation": scene.get("motion_fixture_validation"),
        }
    if video_metadata:
        for stream_name, metadata in video_metadata.items():
            key = "video" if stream_name == "primary" else f"video_{stream_name}"
            metrics[key] = {name: value for name, value in metadata.items()
                            if name not in ("capture_times", "capture_physics_ticks", "capture_isaac_times")}
        if camera_trace:
            (args.output / "video_camera.json").write_text(json.dumps({
                "scope": "Presentation camera only; no robot state writes or agent sensor changes",
                "frames": camera_trace}, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    record = {"schema_version":1, "scenario":{"name":scenario["name"],"description":scenario.get("description",""),"graph":mission.graph},
              "recording_session_id": recording_session_id,
              "scenario_sha256":hashlib.sha256(json.dumps(scenario,sort_keys=True).encode()).hexdigest(),
              "controller":metrics["controller"], "configuration":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ("kit_args",)},
              "frames":frames, "events":mission.events, "metrics":metrics,
              "terminal_observation_error": terminal_view_error,
              "agent_transcript":getattr(controller,"transcript",[]),"warmup":warmup_frames}
    save_episode(record,args.output,scenario)
    if perception:
        (args.output / "perception.json").write_text(json.dumps(perception.export(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if hasattr(mission, "shared_map"):
        (args.output / "exploration_map.json").write_text(json.dumps(mission.shared_map.export(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if hasattr(mission, "world_memory"):
        memory_export = mission.world_memory.export()
        memory_export["runtime_observation_needs"] = list(getattr(mission, "_support_observation_needs", {}).values())
        terminal_graph = (terminal_view or {}).get("shared_environment", {}).get("semantic_map")
        if terminal_graph is not None:
            memory_export["semantic_map"] = terminal_graph
            (args.output / "semantic_map.json").write_text(
                json.dumps(terminal_graph, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (args.output / "shared_environment.json").write_text(json.dumps(memory_export, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if sensors:
        sensors.close()
    if camera and args.capture:
        sim.render()
        save_camera_frame(camera,args.output/"captures"/"final.png",args.control_dt)
    if dashboard:
        dashboard.close()
    motion.close()
    for sig, handler in prior_handlers.items():
        signal.signal(sig, handler)
    print("[LIVE] RESULT " + json.dumps(metrics, ensure_ascii=False), flush=True)
    return 0 if metrics["success"] else 1


def main():
    args, AppLauncher = parse_args()
    from mission_sim.scenarios import load_scenario
    from mission_sim.isaac_scene import validate_layout
    scenario = load_scenario(args.scenario)
    if args.user_instruction_file is not None:
        if scenario.get("research_protocol", {}).get("kind") != "goal_driven_semantic_room_mission":
            raise ValueError("User instruction override currently requires the configured room-mission goal contract")
        instruction = args.user_instruction_file.read_text(encoding="utf-8").strip()
        if not 1 <= len(instruction) <= 1200:
            raise ValueError("Room task instruction must contain 1 to 1200 characters")
        scenario["room_mission"]["user_instruction"] = instruction
        scenario["room_mission"]["user_instruction_source"] = {
            "kind": "user_text_for_configured_room_goal_contract",
            "sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest()}
        scenario["task_intent"] = instruction
    # CLI opt-in is recorded in the saved scenario; default runs retain the
    # exact original scenario configuration and control identity.
    if args.dock_posture_mode != "disabled":
        scenario.setdefault("parameters", {})["dock_posture_mode"] = args.dock_posture_mode
    validate_layout(scenario)
    if args.perception == "auto":
        args.perception = "local" if scenario.get("perception", {}).get("enabled") else "off"
    validate_task_sensors(args, scenario)
    rgb = args.sensor_rgb if args.sensor_rgb is not None else scenario.get("perception", {}).get("rgb", True)
    if args.perception == "local" and rgb:
        args.enable_cameras = True
    # Keep the implementation used to start a research run reviewable even
    # while later fixes are developed. No credentials or environment files
    # belong to this source snapshot.
    source_manifest = {}
    for source in sorted((ROOT/"mission_sim").glob("*.py")) + [Path(__file__).resolve()]:
        relative = source.relative_to(ROOT)
        data = source.read_bytes()
        destination = args.output/"implementation"/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        source_manifest[str(relative)] = hashlib.sha256(data).hexdigest()
    (args.output/"implementation_manifest.json").write_text(json.dumps({
        "scope": "Python source present at startup; no credentials; later edits do not rewrite this record",
        "files": source_manifest}, indent=2)+"\n", encoding="utf-8")
    # Persist the evaluator-only input before allocating the simulator. A host
    # interruption must not leave observations without their exact run setup.
    (args.output/"episode_config.json").write_text(
        json.dumps(scenario, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    # Fail missing API credentials before allocating GPU or opening a window.
    controller = make_controller(args, scenario)
    app = AppLauncher(args).app
    exit_code = 1
    try:
        exit_code = execute(app,args,scenario,controller)
    except Exception:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        # All record/image writes above are synchronous and closed. Kit native
        # stage teardown can hang on this host. Explicit batch fast-exit lets
        # the OS release this process's GPU resources and preserves failure
        # codes, unlike native immediate shutdown which may force code zero.
        if args.fast_exit:
            os._exit(exit_code)
        app.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
