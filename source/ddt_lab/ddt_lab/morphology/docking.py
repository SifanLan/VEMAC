# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Docking geometry helpers for D1/D1h morphology tests."""

from __future__ import annotations

D1_FRONT_BASE_OFFSET_X = 0.1875
D1_REAR_BASE_OFFSET_X = -0.1875
D1H_FRONT_DOCKING_OFFSET_X = -0.187
D1H_REAR_DOCKING_OFFSET_X = 0.187
D1H_DOCKING_COLLISION_CENTER_X = 0.0065
D1H_DOCKING_COLLISION_SIZE_X = 0.0851
D1H_DOCKING_CONTACT_GAP_X = D1H_DOCKING_COLLISION_SIZE_X - 2.0 * D1H_DOCKING_COLLISION_CENTER_X


def d1h_docked_positions(
    d1_center: tuple[float, float, float],
    lateral_separation: float = 0.0,
) -> dict[str, tuple[float, float, float]]:
    """Return front/rear D1h root positions aligned to a D1 center pose.

    The split D1h URDF roots coincide with their F/R base links. In the combined
    D1 URDF those base links are fixed at +/-0.1875 m from the D1 root.
    """
    x, y, z = d1_center
    return {
        "front": (x + D1_FRONT_BASE_OFFSET_X, y - lateral_separation * 0.5, z),
        "rear": (x + D1_REAR_BASE_OFFSET_X, y + lateral_separation * 0.5, z),
    }


def d1h_interface_aligned_positions(
    interface_center: tuple[float, float, float],
    lateral_separation: float = 0.0,
) -> dict[str, tuple[float, float, float]]:
    """Return root positions where the front/rear docking links coincide.

    The combined D1 URDF places front/rear base links at +/-0.1875 m, while the
    actual D1h docking link joints are at -0.187 m and +0.187 m relative to each
    half's base. For visual/physical docking, the interface links are the better
    alignment target than the base-link offsets.
    """
    x, y, z = interface_center
    return {
        "front": (x - D1H_FRONT_DOCKING_OFFSET_X, y - lateral_separation * 0.5, z),
        "rear": (x - D1H_REAR_DOCKING_OFFSET_X, y + lateral_separation * 0.5, z),
    }


def create_fixed_docking_joint(
    stage,
    front_docking_prim_path: str = "/World/D1H_Front_Docked/F_docking_link",
    rear_docking_prim_path: str = "/World/D1H_Rear_Docked/R_docking_link",
):
    """Create a USD/PhysX fixed joint between the front and rear docking links."""
    from omni.physx.scripts import utils as physx_utils

    front_prim = stage.GetPrimAtPath(front_docking_prim_path)
    rear_prim = stage.GetPrimAtPath(rear_docking_prim_path)
    if not front_prim.IsValid():
        raise RuntimeError(f"Front docking prim not found: {front_docking_prim_path}")
    if not rear_prim.IsValid():
        raise RuntimeError(f"Rear docking prim not found: {rear_docking_prim_path}")

    joint_prim = physx_utils.createJoint(
        stage=stage,
        joint_type="Fixed",
        from_prim=front_prim,
        to_prim=rear_prim,
    )
    print(
        "[INFO]: Created fixed docking joint "
        f"{joint_prim.GetPath().pathString} between {front_docking_prim_path} and {rear_docking_prim_path}"
    )
    return joint_prim
