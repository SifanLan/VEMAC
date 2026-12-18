# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""DDT actuator models used by the D1h policy training setup."""

from __future__ import annotations

from dataclasses import MISSING

import torch
from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg
from isaaclab.utils import configclass
from isaaclab.utils.types import ArticulationActions


class DDTActuator(DelayedPDActuator):
    """Delayed PD actuator with a simple torque-speed envelope and friction model."""

    cfg: "DDTActuatorCfg"

    def __init__(self, cfg: "DDTActuatorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._effort_y1 = self._parse_joint_parameter(cfg.Y1, 1e9)
        self._effort_y2 = self._parse_joint_parameter(cfg.Y2, cfg.Y1)
        self._velocity_x1 = self._parse_joint_parameter(cfg.X1, 1e9)
        self._velocity_x2 = self._parse_joint_parameter(cfg.X2, 1e9)
        self._friction_static = self._parse_joint_parameter(cfg.Fs, 0.0)
        self._friction_dynamic = self._parse_joint_parameter(cfg.Fd, 0.0)
        self._activation_vel = self._parse_joint_parameter(cfg.Va, 0.01)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        self._joint_vel[:] = joint_vel
        control_action = super().compute(control_action, joint_pos, joint_vel)

        self.applied_effort -= (
            self._friction_static * torch.tanh(joint_vel / self._activation_vel) + self._friction_dynamic * joint_vel
        )

        control_action.joint_positions = None
        control_action.joint_velocities = None
        control_action.joint_efforts = self.applied_effort
        return control_action

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        same_direction = (self._joint_vel * effort) > 0
        max_effort = torch.where(same_direction, self._effort_y1, self._effort_y2)
        max_effort = torch.where(
            self._joint_vel.abs() < self._velocity_x1, max_effort, self._compute_effort_limit(max_effort)
        )
        return torch.clip(effort, -max_effort, max_effort)

    def _compute_effort_limit(self, max_effort: torch.Tensor) -> torch.Tensor:
        k = -max_effort / (self._velocity_x2 - self._velocity_x1)
        limit = k * (self._joint_vel.abs() - self._velocity_x1) + max_effort
        return limit.clip(min=0.0)


@configclass
class DDTActuatorCfg(DelayedPDActuatorCfg):
    """Configuration for DDT actuator torque-speed limits."""

    class_type: type = DDTActuator

    X1: float = 1e9
    """Maximum speed at full torque in rad/s."""

    X2: float = 1e9
    """No-load speed in rad/s."""

    Y1: float = MISSING
    """Peak torque when torque and velocity have the same sign."""

    Y2: float | None = None
    """Peak torque when torque and velocity have opposite signs."""

    Fs: float = 0.0
    """Static friction coefficient."""

    Fd: float = 0.0
    """Dynamic friction coefficient."""

    Va: float = 0.01
    """Velocity at which friction is fully activated."""


@configclass
class DDTActuatorCfgP10(DDTActuatorCfg):
    X1 = 12.3
    X2 = 19.37
    Y1 = 80
    Y2 = 90

    Fs = 0.0
    Fd = 0.0
    armature = 0.042282


@configclass
class DDTActuatorCfgM1505(DDTActuatorCfg):
    X1 = 2.963
    X2 = 24.88
    Y1 = 7.5
    Y2 = 8.5

    Fs = 0.0
    Fd = 0.0
    armature = 0.00386
