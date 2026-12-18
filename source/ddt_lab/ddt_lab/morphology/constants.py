# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared constants for D1h policy deployment."""

from .asset_paths import policy_path

DEFAULT_D1H_ONNX_POLICY = policy_path("d1h", "flat.onnx")
DEFAULT_D1_ONNX_POLICY = policy_path("d1", "flat_lab.onnx")
DEFAULT_D1_FLAT_ONNX_POLICY = policy_path("d1", "flat.onnx")

POLICY_JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FL_foot_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FR_foot_joint",
)

DEFAULT_JOINT_POS = (0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0)
ACTION_SCALES = (0.25, 0.5, 0.5, 0.5, 0.25, 0.5, 0.5, 0.5)
JOINT_KP = (40.0, 40.0, 40.0, 10.0, 40.0, 40.0, 40.0, 10.0)
JOINT_KD = (1.2, 1.2, 1.2, 0.6, 1.2, 1.2, 1.2, 0.6)
COMMAND_SCALES = (2.0, 2.0, 0.25)

POS_ACTION_INDICES = (0, 1, 2, 4, 5, 6)
WHEEL_ACTION_INDICES = (3, 7)

D1_POLICY_JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FL_foot_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FR_foot_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RL_foot_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RR_foot_joint",
)

D1_WHEEL_ACTION_INDICES = (3, 7, 11, 15)
D1_POS_ACTION_INDICES = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)

D1_FLAT_DEFAULT_JOINT_POS = (
    0.1,
    0.8,
    -1.5,
    0.0,
    -0.1,
    0.8,
    -1.5,
    0.0,
    0.1,
    1.0,
    -1.5,
    0.0,
    -0.1,
    1.0,
    -1.5,
    0.0,
)
D1_FLAT_ACTION_SCALES = (
    0.125,
    0.25,
    0.25,
    0.25,
    0.125,
    0.25,
    0.25,
    0.25,
    0.125,
    0.25,
    0.25,
    0.25,
    0.125,
    0.25,
    0.25,
    0.25,
)
D1_FLAT_JOINT_KP = (100.0, 60.0, 60.0, 10.0, 100.0, 60.0, 60.0, 10.0, 100.0, 60.0, 60.0, 10.0, 100.0, 60.0, 60.0, 10.0)
D1_FLAT_JOINT_KD = (4.0, 1.5, 1.5, 0.5, 4.0, 1.5, 1.5, 0.5, 4.0, 1.5, 1.5, 0.5, 4.0, 1.5, 1.5, 0.5)

D1_FLAT_LAB_DEFAULT_JOINT_POS = (0.0, 0.8, -1.5, 0.0, -0.0, 0.8, -1.5, 0.0, 0.0, 0.8, -1.5, 0.0, -0.0, 0.8, -1.5, 0.0)
D1_FLAT_LAB_ACTION_SCALES = (0.25, 0.25, 0.25, 5.0, 0.25, 0.25, 0.25, 5.0, 0.25, 0.25, 0.25, 5.0, 0.25, 0.25, 0.25, 5.0)
D1_FLAT_LAB_JOINT_KP = (60.0, 60.0, 60.0, 0.0, 60.0, 60.0, 60.0, 0.0, 60.0, 60.0, 60.0, 0.0, 60.0, 60.0, 60.0, 0.0)
D1_FLAT_LAB_JOINT_KD = (1.5, 1.5, 1.5, 0.5, 1.5, 1.5, 1.5, 0.5, 1.5, 1.5, 1.5, 0.5, 1.5, 1.5, 1.5, 0.5)


def rear_joint_name(policy_joint_name: str) -> str:
    """Map the official front-half D1h policy joint name to the physical rear D1h joint name."""
    if policy_joint_name.startswith("FL_"):
        return policy_joint_name.replace("FL_", "RL_", 1)
    if policy_joint_name.startswith("FR_"):
        return policy_joint_name.replace("FR_", "RR_", 1)
    raise ValueError(f"Unexpected policy joint name: {policy_joint_name}")


def policy_defaults_by_joint(actual_joint_names: list[str] | tuple[str, ...]) -> dict[str, float]:
    """Return default joint positions keyed by actual robot joint names."""
    return {
        actual_name: DEFAULT_JOINT_POS[policy_index]
        for policy_index, actual_name in enumerate(actual_joint_names)
    }
