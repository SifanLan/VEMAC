# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Official ddt_ros2_control style adapter for D1h locomotion policies."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

from .constants import (
    ACTION_SCALES,
    COMMAND_SCALES,
    DEFAULT_JOINT_POS,
    JOINT_KD,
    JOINT_KP,
    POLICY_JOINT_NAMES,
    POS_ACTION_INDICES,
    WHEEL_ACTION_INDICES,
)
from .asset_paths import policy_path
from .onnx_policy import OnnxPolicy


@dataclass(frozen=True)
class D1hPolicyProfile:
    name: str
    policy_path: str
    obs_dim: int
    default_joint_pos: tuple[float, ...]
    action_scales: tuple[float, ...]
    joint_kp: tuple[float, ...]
    joint_kd: tuple[float, ...]
    dof_pos_nwp: bool = False
    command_scales: tuple[float, float, float] = (2.0, 2.0, 0.25)
    command_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    command_comps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_commands: tuple[float, float, float] = (1.0, 0.8, 1.0)
    min_commands: tuple[float, float, float] = (-0.5, -0.8, -1.0)
    policy_dt: float = 0.01
    timing_basis: str = "export_or_public_controller_yaml_time_interval_0.01"
    config_status: str = "export_config_candidate"


D1H_POLICY_PROFILES = {
    "flat": D1hPolicyProfile(
        name="flat",
        config_status="existing_runtime_profile",
        policy_path=policy_path('d1h', 'flat.onnx'),
        obs_dim=33,
        default_joint_pos=DEFAULT_JOINT_POS,
        action_scales=ACTION_SCALES,
        joint_kp=JOINT_KP,
        joint_kd=JOINT_KD,
    ),
    "sidewalk": D1hPolicyProfile(
        name="sidewalk",
        policy_path=(
            policy_path('d1h', 'd1h_sidewalk.onnx')
        ),
        obs_dim=31,
        default_joint_pos=DEFAULT_JOINT_POS,
        action_scales=ACTION_SCALES,
        joint_kp=JOINT_KP,
        joint_kd=JOINT_KD,
        dof_pos_nwp=True,
        max_commands=(1.0, 0.7, 1.0),
        min_commands=(-0.5, -0.7, -1.0),
    ),
    "climb": D1hPolicyProfile(
        name="climb",
        policy_path=(
            policy_path('d1h', 'y1v0h_evt1_stairs_nwp.onnx')
        ),
        obs_dim=31,
        default_joint_pos=DEFAULT_JOINT_POS,
        action_scales=ACTION_SCALES,
        joint_kp=JOINT_KP,
        joint_kd=JOINT_KD,
        dof_pos_nwp=True,
        max_commands=(0.8, 0.1, 1.0),
        min_commands=(-0.5, -0.1, -1.0),
    ),
    "rollover": D1hPolicyProfile(
        name="rollover",
        policy_path=(
            policy_path('d1h', 'y1v0h_evt1_rollover.onnx')
        ),
        obs_dim=31,
        default_joint_pos=DEFAULT_JOINT_POS,
        action_scales=ACTION_SCALES,
        joint_kp=JOINT_KP,
        joint_kd=(5.0, 5.0, 5.0, 0.6, 5.0, 5.0, 5.0, 0.6),
        dof_pos_nwp=True,
        max_commands=(0.8, 0.1, 1.0),
        min_commands=(-0.8, -0.1, -1.0),
    ),
}


class OfficialD1hAdapter:
    """Observation/action adapter matching the official DDT D1h ROS2 controller."""

    def __init__(
        self,
        name: str,
        robot: Articulation,
        actual_joint_names: list[str],
        command: torch.Tensor,
        profile: D1hPolicyProfile | None = None,
        history_len: int = 10,
        action_scale: float = 1.0,
        wheel_mode: str = "effort",
        policy_dt: float | None = None,
    ):
        self.name = name
        self.robot = robot
        self.command = command
        self.profile = profile or D1H_POLICY_PROFILES["flat"]
        self.history_len = history_len
        self.action_scale = action_scale
        self.wheel_mode = wheel_mode
        self.policy_dt = float(self.profile.policy_dt if policy_dt is None else policy_dt)
        if not math.isfinite(self.policy_dt) or self.policy_dt <= 0:
            raise ValueError("policy_dt must be finite and positive")

        self.last_action = torch.zeros((1, 8), device=robot.device)
        self.obs_history = torch.zeros((1, history_len, self.profile.obs_dim), device=robot.device)
        self.default_joint_pos = torch.tensor([self.profile.default_joint_pos], dtype=torch.float32, device=robot.device)
        self.action_scales = torch.tensor([self.profile.action_scales], dtype=torch.float32, device=robot.device)
        self.joint_kp = torch.tensor([self.profile.joint_kp], dtype=torch.float32, device=robot.device)
        self.joint_kd = torch.tensor([self.profile.joint_kd], dtype=torch.float32, device=robot.device)
        self.command_scales = torch.tensor([self.profile.command_scales], dtype=torch.float32, device=robot.device)
        self.command_gains = torch.tensor([self.profile.command_gains], dtype=torch.float32, device=robot.device)
        self.command_comps = torch.tensor([self.profile.command_comps], dtype=torch.float32, device=robot.device)
        self.max_commands = torch.tensor([self.profile.max_commands], dtype=torch.float32, device=robot.device)
        self.min_commands = torch.tensor([self.profile.min_commands], dtype=torch.float32, device=robot.device)

        self.joint_ids, resolved_joint_names = robot.find_joints(actual_joint_names, preserve_order=True)
        if resolved_joint_names != actual_joint_names:
            raise RuntimeError(f"{name} joint order mismatch. Expected {actual_joint_names}, got {resolved_joint_names}.")

        self.pos_joint_ids = [self.joint_ids[index] for index in POS_ACTION_INDICES]
        self.wheel_joint_ids = [self.joint_ids[index] for index in WHEEL_ACTION_INDICES]
        print(f"[INFO]: {name} policy joint mapping: {list(zip(POLICY_JOINT_NAMES, resolved_joint_names))}")

    def reset(self):
        self.last_action.zero_()
        obs = self.compute_observation()
        self.obs_history[:] = obs.unsqueeze(1).repeat(1, self.history_len, 1)

    def compute_observation(self) -> torch.Tensor:
        joint_pos = self.robot.data.joint_pos[:, self.joint_ids].clone()
        joint_vel = self.robot.data.joint_vel[:, self.joint_ids].clone()
        joint_pos[:, WHEEL_ACTION_INDICES] = 0.0

        command_obs = torch.clamp(
            self.command * self.command_gains + self.command_comps,
            min=self.min_commands,
            max=self.max_commands,
        ) * self.command_scales
        pos_obs = joint_pos[:, POS_ACTION_INDICES] if self.profile.dof_pos_nwp else joint_pos

        obs = torch.cat(
            [
                self.robot.data.root_ang_vel_b * 0.25,
                self.robot.data.projected_gravity_b,
                command_obs,
                pos_obs - (self.default_joint_pos[:, POS_ACTION_INDICES] if self.profile.dof_pos_nwp else self.default_joint_pos),
                joint_vel * 0.05,
                self.last_action,
            ],
            dim=-1,
        )
        if obs.shape[-1] != self.profile.obs_dim:
            raise RuntimeError(f"{self.name} observation has shape {tuple(obs.shape)}, expected (*, {self.profile.obs_dim}).")
        return obs

    def infer_action(self, policy: OnnxPolicy | None, dt: float | None = None) -> torch.Tensor:
        obs = self.compute_observation()
        action = torch.zeros_like(self.last_action) if policy is None else policy(obs, self.obs_history)
        self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :].clone()
        self.obs_history[:, -1, :] = obs
        return action

    def apply_action(self, action: torch.Tensor):
        action = action * self.action_scale
        self.last_action = action.detach().clone()
        action_scaled = action * self.action_scales

        pos_targets = self.default_joint_pos[:, POS_ACTION_INDICES] + action_scaled[:, POS_ACTION_INDICES]
        self.robot.set_joint_position_target(pos_targets, joint_ids=self.pos_joint_ids)

        if self.wheel_mode == "velocity":
            self.robot.set_joint_velocity_target(action_scaled[:, WHEEL_ACTION_INDICES], joint_ids=self.wheel_joint_ids)
            self.robot.set_joint_effort_target(torch.zeros((1, 2), device=self.robot.device), joint_ids=self.wheel_joint_ids)
            return

        wheel_vel = self.robot.data.joint_vel[:, self.wheel_joint_ids]
        wheel_command = action_scaled[:, WHEEL_ACTION_INDICES]
        wheel_torque = (
            self.joint_kp[:, WHEEL_ACTION_INDICES] * wheel_command
            - self.joint_kd[:, WHEEL_ACTION_INDICES] * wheel_vel
        )
        self.robot.set_joint_velocity_target(torch.zeros((1, 2), device=self.robot.device), joint_ids=self.wheel_joint_ids)
        self.robot.set_joint_effort_target(wheel_torque, joint_ids=self.wheel_joint_ids)
