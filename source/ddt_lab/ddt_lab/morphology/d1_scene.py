# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Scene construction helpers for combined D1 simulation."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import Articulation

from ddt_lab.assets.ddt_robot import DDT_D1_CFG

from .constants import D1_POLICY_JOINT_NAMES, D1_POS_ACTION_INDICES, D1_WHEEL_ACTION_INDICES
from .d1_adapter import D1PolicyProfile


def policy_defaults_by_d1_joint(default_joint_pos: tuple[float, ...]) -> dict[str, float]:
    return {
        joint_name: default_joint_pos[index]
        for index, joint_name in enumerate(D1_POLICY_JOINT_NAMES)
    }


def apply_official_d1_actuators(robot_cfg, profile: D1PolicyProfile):
    hip_joint_names = [D1_POLICY_JOINT_NAMES[index] for index in (0, 4, 8, 12)]
    thigh_calf_joint_names = [D1_POLICY_JOINT_NAMES[index] for index in (1, 2, 5, 6, 9, 10, 13, 14)]
    wheel_joint_names = [D1_POLICY_JOINT_NAMES[index] for index in D1_WHEEL_ACTION_INDICES]
    hip_stiffness = float(profile.joint_kp[0])
    hip_damping = float(profile.joint_kd[0])
    thigh_calf_stiffness = float(profile.joint_kp[1])
    thigh_calf_damping = float(profile.joint_kd[1])
    wheel_damping = float(profile.joint_kd[D1_WHEEL_ACTION_INDICES[0]])

    if profile.name == "flat":
        robot_cfg.actuators = {
            "hips": DelayedPDActuatorCfg(
                joint_names_expr=hip_joint_names,
                effort_limit=80.0,
                velocity_limit=20.0,
                stiffness=hip_stiffness,
                damping=hip_damping,
                friction=0.0,
                min_delay=0,
                max_delay=0,
            ),
            "thigh_calves": DelayedPDActuatorCfg(
                joint_names_expr=thigh_calf_joint_names,
                effort_limit=80.0,
                velocity_limit=20.0,
                stiffness=thigh_calf_stiffness,
                damping=thigh_calf_damping,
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
        return

    robot_cfg.actuators = {
        "hips": DelayedPDActuatorCfg(
            joint_names_expr=hip_joint_names,
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=hip_stiffness,
            damping=hip_damping,
            friction=0.0,
            min_delay=0,
            max_delay=0,
        ),
        "thigh_calves": DelayedPDActuatorCfg(
            joint_names_expr=thigh_calf_joint_names,
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=thigh_calf_stiffness,
            damping=thigh_calf_damping,
            friction=0.0,
            min_delay=0,
            max_delay=0,
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=wheel_joint_names,
            effort_limit=20.0,
            velocity_limit=30.0,
            stiffness=0.0,
            damping=wheel_damping if profile.control_type == "P_V" else 0.0,
            friction=0.0,
            min_delay=0,
            max_delay=0,
        ),
    }


def spawn_d1_robot(
    prim_path: str,
    pos: tuple[float, float, float],
    profile: D1PolicyProfile,
    actuator_profile: str = "official",
) -> Articulation:
    robot_cfg = DDT_D1_CFG.copy()
    robot_cfg.prim_path = prim_path
    robot_cfg.init_state.pos = pos
    robot_cfg.init_state.joint_pos = policy_defaults_by_d1_joint(profile.default_joint_pos)
    if actuator_profile == "official":
        apply_official_d1_actuators(robot_cfg, profile)
    robot = Articulation(cfg=robot_cfg)
    print(f"[INFO]: Spawned D1 at {prim_path}, pos={pos}, policy_profile={profile.name}")
    return robot


def build_d1_scene(
    profile: D1PolicyProfile,
    spawn_height: float = 0.60,
    actuator_profile: str = "official",
    create_ground: bool = True,
) -> Articulation:
    if create_ground:
        ground_cfg = sim_utils.GroundPlaneCfg()
        ground_cfg.func("/World/defaultGroundPlane", ground_cfg)

    light_cfg = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.8, 0.8, 0.8))
    light_cfg.func("/World/Light", light_cfg)

    return spawn_d1_robot(
        prim_path="/World/D1",
        pos=(0.0, 0.0, spawn_height),
        profile=profile,
        actuator_profile=actuator_profile,
    )
