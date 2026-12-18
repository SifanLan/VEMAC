# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Official ddt_ros2_control style adapter for combined D1 locomotion policies."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

from .constants import (
    COMMAND_SCALES,
    D1_FLAT_ACTION_SCALES,
    D1_FLAT_DEFAULT_JOINT_POS,
    D1_FLAT_JOINT_KD,
    D1_FLAT_JOINT_KP,
    D1_FLAT_LAB_ACTION_SCALES,
    D1_FLAT_LAB_DEFAULT_JOINT_POS,
    D1_FLAT_LAB_JOINT_KD,
    D1_FLAT_LAB_JOINT_KP,
    D1_POLICY_JOINT_NAMES,
    D1_POS_ACTION_INDICES,
    D1_WHEEL_ACTION_INDICES,
)
from .asset_paths import policy_path
from .onnx_policy import OnnxPolicy
from .policy_metadata import limit_command_step


@dataclass(frozen=True)
class D1PolicyProfile:
    name: str
    policy_path: str
    default_joint_pos: tuple[float, ...]
    action_scales: tuple[float, ...]
    joint_kp: tuple[float, ...]
    joint_kd: tuple[float, ...]
    control_type: str
    command_scales: tuple[float, float, float] = (2.0, 2.0, 0.25)
    command_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    command_comps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_commands: tuple[float, float, float] = (3.0, 1.0, 1.0)
    min_commands: tuple[float, float, float] = (-3.0, -1.0, -1.0)
    reindex: tuple[int, ...] = ()
    re_sign: tuple[float, ...] = ()
    policy_dt: float = 0.01
    timing_basis: str = "existing_isaac_runtime_baseline_not_confirmed_hardware_timing"
    config_status: str = "existing_runtime_profile"
    min_command_rates: tuple[float | None, ...] = (None, None, None)
    max_command_rates: tuple[float | None, ...] = (None, None, None)


D1_POLICY_PROFILES = {
    "flat": D1PolicyProfile(
        name="flat",
        policy_path=policy_path('d1', 'flat.onnx'),
        default_joint_pos=D1_FLAT_DEFAULT_JOINT_POS,
        action_scales=D1_FLAT_ACTION_SCALES,
        joint_kp=D1_FLAT_JOINT_KP,
        joint_kd=D1_FLAT_JOINT_KD,
        control_type="P",
    ),
    "flat_lab": D1PolicyProfile(
        name="flat_lab",
        policy_path=policy_path('d1', 'flat_lab.onnx'),
        default_joint_pos=D1_FLAT_LAB_DEFAULT_JOINT_POS,
        action_scales=D1_FLAT_LAB_ACTION_SCALES,
        joint_kp=D1_FLAT_LAB_JOINT_KP,
        joint_kd=D1_FLAT_LAB_JOINT_KD,
        control_type="P_V",
        max_commands=(1.0, 1.0, 1.0),
        min_commands=(-1.0, -1.0, -1.0),
    ),
    "flat_np3o_still": D1PolicyProfile(
        name="flat_np3o_still",
        policy_dt=0.02,
        timing_basis="simulation_candidate_export_header_default_0.02_hardware_scheduler_unconfirmed",
        config_status="export_config_candidate",
        policy_path=(
            policy_path('d1', 'flat_np3o_still.onnx')
        ),
        default_joint_pos=(0.0, 0.8, -1.5, 0.0, -0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0, -0.0, 0.8, -1.5, 0.0),
        action_scales=D1_FLAT_ACTION_SCALES,
        joint_kp=(100.0, 80.0, 80.0, 10.0, 100.0, 80.0, 80.0, 10.0, 100.0, 80.0, 80.0, 10.0, 100.0, 80.0, 80.0, 10.0),
        joint_kd=(4.0, 2.5, 2.5, 0.5, 4.0, 2.5, 2.5, 0.5, 4.0, 2.5, 2.5, 0.5, 4.0, 2.5, 2.5, 0.5),
        control_type="P",
    ),
    "stair_np3o": D1PolicyProfile(
        name="stair_np3o",
        policy_dt=0.02,
        timing_basis="simulation_candidate_export_header_default_0.02_hardware_scheduler_unconfirmed",
        config_status="export_config_candidate",
        min_command_rates=(-5.0, None, None),
        max_command_rates=(5.0, None, None),
        policy_path=(
            policy_path('d1', 'stair_np3o.onnx')
        ),
        default_joint_pos=(0.0, 0.8, -1.5, 0.0, -0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0, -0.0, 0.8, -1.5, 0.0),
        action_scales=D1_FLAT_ACTION_SCALES,
        joint_kp=(100.0, 80.0, 80.0, 10.0, 100.0, 80.0, 80.0, 10.0, 100.0, 80.0, 80.0, 10.0, 100.0, 80.0, 80.0, 10.0),
        joint_kd=(4.0, 2.5, 2.5, 0.5, 4.0, 2.5, 2.5, 0.5, 4.0, 2.5, 2.5, 0.5, 4.0, 2.5, 2.5, 0.5),
        control_type="P",
        command_gains=(0.5, 0.0, 1.0),
        max_commands=(0.7, 0.0, 1.0),
        min_commands=(-0.7, -0.0, -1.0),
    ),
    "climb_np3o": D1PolicyProfile(
        name="climb_np3o",
        policy_dt=0.02,
        timing_basis="simulation_candidate_export_header_default_0.02_hardware_scheduler_unconfirmed",
        config_status="export_config_candidate",
        policy_path=(
            policy_path('d1', 'climb_np3o.onnx')
        ),
        default_joint_pos=D1_FLAT_DEFAULT_JOINT_POS,
        action_scales=D1_FLAT_ACTION_SCALES,
        joint_kp=(80.0, 48.0, 48.0, 10.0, 80.0, 48.0, 48.0, 10.0, 80.0, 48.0, 48.0, 10.0, 80.0, 48.0, 48.0, 10.0),
        joint_kd=(3.0, 1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.5),
        control_type="P",
        max_commands=(0.5, 1.0, 1.0),
        min_commands=(-0.5, -1.0, -1.0),
    ),
    "climb_np3o_concave": D1PolicyProfile(
        name="climb_np3o_concave",
        policy_dt=0.02,
        timing_basis="simulation_candidate_borrowed_climb_timing_hardware_scheduler_unconfirmed",
        config_status="experimental_borrowed_config",
        policy_path=(
            policy_path('d1', 'climb_np3o_concave.onnx')
        ),
        default_joint_pos=D1_FLAT_DEFAULT_JOINT_POS,
        action_scales=D1_FLAT_ACTION_SCALES,
        joint_kp=(80.0, 48.0, 48.0, 10.0, 80.0, 48.0, 48.0, 10.0, 80.0, 48.0, 48.0, 10.0, 80.0, 48.0, 48.0, 10.0),
        joint_kd=(3.0, 1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.5, 3.0, 1.0, 1.0, 0.5),
        control_type="P",
        max_commands=(0.5, 1.0, 1.0),
        min_commands=(-0.5, -1.0, -1.0),
    ),
    "stair_legacy": D1PolicyProfile(
        name="stair_legacy",
        policy_dt=0.02,
        timing_basis="simulation_candidate_export_header_default_0.02_hardware_scheduler_unconfirmed",
        config_status="export_config_candidate",
        policy_path=(
            policy_path('d1', 'test_new_robot_ucloud_0128_6500_phase_y1urdf_airswt_yaw0dot10_flaghp_curri_5kg.onnx')
        ),
        default_joint_pos=D1_FLAT_DEFAULT_JOINT_POS,
        action_scales=D1_FLAT_ACTION_SCALES,
        joint_kp=(54.0, 54.0, 54.0, 11.0, 54.0, 54.0, 54.0, 11.0, 54.0, 54.0, 54.0, 11.0, 54.0, 54.0, 54.0, 11.0),
        joint_kd=(1.35, 1.35, 1.35, 0.5, 1.35, 1.35, 1.35, 0.5, 1.35, 1.35, 1.35, 0.5, 1.35, 1.35, 1.35, 0.5),
        control_type="P",
        command_gains=(0.5, 0.0, 1.0),
        max_commands=(0.7, 0.0, 1.1),
        min_commands=(-0.7, 0.0, -1.1),
        reindex=(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11),
    ),
}


class OfficialD1Adapter:
    """Observation/action adapter matching the official DDT D1 ROS2 controller."""

    def __init__(
        self,
        name: str,
        robot: Articulation,
        command: torch.Tensor,
        profile: D1PolicyProfile,
        history_len: int = 10,
        action_scale: float = 1.0,
        policy_dt: float | None = None,
    ):
        self.name = name
        self.robot = robot
        self.command = command
        self.profile = profile
        self.history_len = history_len
        self.action_scale = action_scale
        self.policy_dt = float(profile.policy_dt if policy_dt is None else policy_dt)
        if not math.isfinite(self.policy_dt) or self.policy_dt <= 0:
            raise ValueError("policy_dt must be finite and positive")
        self._rate_limited = any(value is not None for value in (*profile.min_command_rates, *profile.max_command_rates))
        self._filtered_command = torch.zeros_like(command)

        self.last_action = torch.zeros((1, 16), device=robot.device)
        self.obs_history = torch.zeros((1, history_len, 57), device=robot.device)
        self.default_joint_pos = torch.tensor([profile.default_joint_pos], dtype=torch.float32, device=robot.device)
        self.action_scales = torch.tensor([profile.action_scales], dtype=torch.float32, device=robot.device)
        self.joint_kp = torch.tensor([profile.joint_kp], dtype=torch.float32, device=robot.device)
        self.joint_kd = torch.tensor([profile.joint_kd], dtype=torch.float32, device=robot.device)
        self.command_scales = torch.tensor([profile.command_scales], dtype=torch.float32, device=robot.device)
        self.command_gains = torch.tensor([profile.command_gains], dtype=torch.float32, device=robot.device)
        self.command_comps = torch.tensor([profile.command_comps], dtype=torch.float32, device=robot.device)
        self.max_commands = torch.tensor([profile.max_commands], dtype=torch.float32, device=robot.device)
        self.min_commands = torch.tensor([profile.min_commands], dtype=torch.float32, device=robot.device)
        self.reindex = list(profile.reindex)
        self.re_sign = torch.tensor([profile.re_sign], dtype=torch.float32, device=robot.device) if profile.re_sign else None

        self.joint_ids, resolved_joint_names = robot.find_joints(list(D1_POLICY_JOINT_NAMES), preserve_order=True)
        if resolved_joint_names != list(D1_POLICY_JOINT_NAMES):
            raise RuntimeError(
                f"{name} joint order mismatch. Expected {list(D1_POLICY_JOINT_NAMES)}, got {resolved_joint_names}."
            )

        self.pos_joint_ids = [self.joint_ids[index] for index in D1_POS_ACTION_INDICES]
        self.wheel_joint_ids = [self.joint_ids[index] for index in D1_WHEEL_ACTION_INDICES]
        print(f"[INFO]: {name} D1 policy joint mapping: {list(zip(D1_POLICY_JOINT_NAMES, resolved_joint_names))}")

    def reset(self):
        self.last_action.zero_()
        self._filtered_command.zero_()
        obs = self.compute_observation()
        self.obs_history[:] = obs.unsqueeze(1).repeat(1, self.history_len, 1)

    def compute_observation(self) -> torch.Tensor:
        joint_pos = self.robot.data.joint_pos[:, self.joint_ids].clone()
        joint_vel = self.robot.data.joint_vel[:, self.joint_ids].clone()
        joint_pos[:, D1_WHEEL_ACTION_INDICES] = 0.0
        pos_obs = joint_pos - self.default_joint_pos
        vel_obs = joint_vel
        if self.reindex:
            pos_obs = pos_obs[:, self.reindex]
            vel_obs = vel_obs[:, self.reindex]
        if self.re_sign is not None:
            pos_obs = pos_obs * self.re_sign
            vel_obs = vel_obs * self.re_sign

        command = self._filtered_command if self._rate_limited else self._target_command()
        obs = torch.cat(
            [
                self.robot.data.root_ang_vel_b * 0.25,
                self.robot.data.projected_gravity_b,
                command * self.command_scales,
                pos_obs,
                vel_obs * 0.05,
                self.last_action,
            ],
            dim=-1,
        )
        if obs.shape[-1] != 57:
            raise RuntimeError(f"{self.name} observation has shape {tuple(obs.shape)}, expected (*, 57).")
        return obs

    def _target_command(self) -> torch.Tensor:
        return torch.clamp(self.command * self.command_gains + self.command_comps,
                           min=self.min_commands, max=self.max_commands)

    def infer_action(self, policy: OnnxPolicy | None, dt: float | None = None) -> torch.Tensor:
        # The exported stair YAML declares command rate limits but omits its
        # deployed implementation. This simulation contract limits the gained,
        # bounded physical command before observation scaling, once per policy
        # inference. Repeated observation reads do not advance the limiter.
        if self._rate_limited:
            values = limit_command_step(
                self._target_command()[0].tolist(), self._filtered_command[0].tolist(),
                self.policy_dt if dt is None else dt,
                self.profile.min_command_rates, self.profile.max_command_rates,
            )
            self._filtered_command[0] = torch.tensor(values, dtype=self.command.dtype, device=self.command.device)
        obs = self.compute_observation()
        action = torch.zeros_like(self.last_action) if policy is None else policy(obs, self.obs_history)
        self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :].clone()
        self.obs_history[:, -1, :] = obs
        return action

    def apply_action(self, action: torch.Tensor):
        action = action * self.action_scale
        self.last_action = action.detach().clone()
        if self.reindex:
            action = action[:, self.reindex]
        if self.re_sign is not None:
            action = action * self.re_sign
        action_scaled = action * self.action_scales

        pos_targets = self.default_joint_pos[:, D1_POS_ACTION_INDICES] + action_scaled[:, D1_POS_ACTION_INDICES]
        self.robot.set_joint_position_target(pos_targets, joint_ids=self.pos_joint_ids)

        if self.profile.control_type == "P_V":
            self.robot.set_joint_velocity_target(action_scaled[:, D1_WHEEL_ACTION_INDICES], joint_ids=self.wheel_joint_ids)
            self.robot.set_joint_effort_target(torch.zeros((1, 4), device=self.robot.device), joint_ids=self.wheel_joint_ids)
            return

        wheel_vel = self.robot.data.joint_vel[:, self.wheel_joint_ids]
        wheel_command = action_scaled[:, D1_WHEEL_ACTION_INDICES]
        wheel_torque = (
            self.joint_kp[:, D1_WHEEL_ACTION_INDICES] * wheel_command
            - self.joint_kd[:, D1_WHEEL_ACTION_INDICES] * wheel_vel
        )
        self.robot.set_joint_velocity_target(torch.zeros((1, 4), device=self.robot.device), joint_ids=self.wheel_joint_ids)
        self.robot.set_joint_effort_target(wheel_torque, joint_ids=self.wheel_joint_ids)
