# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Scene construction helpers for split D1h simulation."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import Articulation

from ddt_lab.assets.ddt_robot import DDT_D1H_B1_POLICY_CFG, DDT_D1H_FRONT_CFG, DDT_D1H_REAR_CFG

from .constants import POLICY_JOINT_NAMES, POS_ACTION_INDICES, WHEEL_ACTION_INDICES, policy_defaults_by_joint, rear_joint_name
from .d1h_adapter import D1hPolicyProfile


def apply_official_d1h_actuators(robot_cfg, joint_names: list[str], profile: D1hPolicyProfile | None = None):
    """Override actuator settings to match ddt_ros2_control D1h flat policy deployment."""
    leg_joint_names = [joint_names[index] for index in POS_ACTION_INDICES]
    wheel_joint_names = [joint_names[index] for index in WHEEL_ACTION_INDICES]
    leg_stiffness = float(profile.joint_kp[0]) if profile else 40.0
    leg_damping = float(profile.joint_kd[0]) if profile else 1.2
    robot_cfg.actuators = {
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=leg_joint_names,
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=leg_stiffness,
            damping=leg_damping,
            friction=0.0,
            min_delay=0,
            max_delay=0,
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=wheel_joint_names,
            effort_limit=20.0,
            velocity_limit=30.0,
            stiffness=0.0,
            damping=0.0,
            friction=0.0,
            min_delay=0,
            max_delay=0,
        ),
    }


def spawn_d1h_robot(
    name: str,
    cfg,
    prim_path: str,
    pos: tuple[float, float, float],
    joint_names: list[str],
    actuator_profile: str = "official",
    policy_profile: D1hPolicyProfile | None = None,
    asset_path: str | None = None,
) -> Articulation:
    robot_cfg = cfg.copy()
    robot_cfg.prim_path = prim_path
    if asset_path is not None:
        robot_cfg.spawn.asset_path = asset_path
    robot_cfg.init_state.pos = pos
    if policy_profile:
        robot_cfg.init_state.joint_pos = {
            actual_name: policy_profile.default_joint_pos[policy_index]
            for policy_index, actual_name in enumerate(joint_names)
        }
    else:
        robot_cfg.init_state.joint_pos = policy_defaults_by_joint(joint_names)
    if actuator_profile == "official":
        apply_official_d1h_actuators(robot_cfg, joint_names, policy_profile)
    robot = Articulation(cfg=robot_cfg)
    print(f"[INFO]: Spawned {name} at {prim_path}, pos={pos}, actuator_profile={actuator_profile}")
    return robot


def build_split_d1h_scene(
    robot: str = "both",
    rear_geometry: str = "physical",
    spawn_height: float = 0.48,
    actuator_profile: str = "official",
    initial_positions: dict[str, tuple[float, float, float]] | None = None,
    create_ground: bool = True,
    policy_profile: D1hPolicyProfile | None = None,
    asset_paths: dict[str, str] | None = None,
) -> tuple[dict[str, Articulation], dict[str, list[str]]]:
    """Build a flat-ground split-D1h scene and return robots plus actual joint names."""
    if create_ground:
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.8, 0.8, 0.8))
    light_cfg.func("/World/Light", light_cfg)

    robots = {}
    joint_names_by_robot = {}

    if robot in ("front", "both"):
        front_joint_names = list(POLICY_JOINT_NAMES)
        robots["front"] = spawn_d1h_robot(
            "D1h front",
            DDT_D1H_FRONT_CFG,
            "/World/D1H_Front",
            initial_positions.get("front", (0.0, -0.8 if robot == "both" else 0.0, spawn_height))
            if initial_positions
            else (0.0, -0.8 if robot == "both" else 0.0, spawn_height),
            front_joint_names,
            actuator_profile,
            policy_profile,
            asset_paths.get("front") if asset_paths else None,
        )
        joint_names_by_robot["front"] = front_joint_names

    if robot in ("rear", "both"):
        if rear_geometry == "canonical":
            rear_cfg = DDT_D1H_B1_POLICY_CFG
            rear_joint_names = list(POLICY_JOINT_NAMES)
        else:
            rear_cfg = DDT_D1H_REAR_CFG
            rear_joint_names = [rear_joint_name(joint_name) for joint_name in POLICY_JOINT_NAMES]

        robots["rear"] = spawn_d1h_robot(
            "D1h rear",
            rear_cfg,
            "/World/D1H_Rear",
            initial_positions.get("rear", (0.0, 0.8 if robot == "both" else 0.0, spawn_height))
            if initial_positions
            else (0.0, 0.8 if robot == "both" else 0.0, spawn_height),
            rear_joint_names,
            actuator_profile,
            policy_profile,
            asset_paths.get("rear") if asset_paths else None,
        )
        joint_names_by_robot["rear"] = rear_joint_names

    return robots, joint_names_by_robot
