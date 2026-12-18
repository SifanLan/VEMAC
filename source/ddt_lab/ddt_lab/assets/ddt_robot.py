# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DDT D1/front/rear configurations used by the formal simulator entry point.

The physical configurations preserve the source settings. The optional canonical
B1 configuration requires an externally supplied b1_description asset directory.
"""

import os
import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from ddt_lab.assets.ddt_actuators import DDTActuatorCfgM1505, DDTActuatorCfgP10
from ddt_lab.morphology.asset_paths import robot_root

DDT_MODEL_DIR = robot_root()
ROBOT_LAB_B1_URDF = os.path.join(DDT_MODEL_DIR, "b1_description", "urdf", "ddt_b1.urdf")

ARMATURE_P10 = 0.042282


ARMATURE_M1505 = 0.00386


NATURAL_FREQ = 10 * 2.0 * 3.1415926535


DAMPING_RATIO = 2.0


STIFFNESS_P10 = ARMATURE_P10 * NATURAL_FREQ**2


DAMPING_P10 = 2.0 * DAMPING_RATIO * (ARMATURE_P10 * NATURAL_FREQ)


DDT_D1_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=f"{DDT_MODEL_DIR}/d1/urdf/robot.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.60),
        joint_pos={
            ".*L_hip_joint": 0.0,
            ".*R_hip_joint": -0.0,
            "F.*_thigh_joint": 0.8,
            "R.*_thigh_joint": 0.8,
            ".*_calf_joint": -1.5,
            ".*_foot_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # "legs": DCMotorCfg(
        #     joint_names_expr=[".*"],
        #     effort_limit=60.0,
        #     saturation_effort=80.0,
        #     velocity_limit=30.0,
        #     stiffness=25.0,
        #     damping=0.5,
        #     friction=0.0,
        # ),
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*(hip|thigh|calf)_joint"],
            effort_limit=60.0,
            # saturation_effort=100.0,
            velocity_limit=20.0,
            stiffness=60.0,
            damping=1.5,
            friction=0.0,
            min_delay=0,  # physics time steps (min: 2.0*0=0.0ms)
            max_delay=4,  # physics time steps (max: 2.0*4=8.0ms)
        ),
        "wheels": DelayedPDActuatorCfg(
            joint_names_expr=[".*_foot_joint"],
            effort_limit=20.0,
            # saturation_effort=10.0,
            velocity_limit=20.0,
            stiffness=0.0,
            damping=0.5,
            friction=0.0,
            min_delay=0,  # physics time steps (min: 2.0*0=0.0ms)
            max_delay=4,  # physics time steps (max: 2.0*4=8.0ms)
        ),
    },
)


DDT_D1H_FRONT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=True,
        asset_path=f"{DDT_MODEL_DIR}/d1h_front/urdf/robot.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.32),
        joint_pos={
            "FL_hip_joint": 0.0,
            "FR_hip_joint": 0.0,
            "FL_thigh_joint": 0.44,
            "FR_thigh_joint": 0.44,
            "FL_calf_joint": -0.9,
            "FR_calf_joint": -0.9,
            "FL_foot_joint": 0.0,
            "FR_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip": DDTActuatorCfgP10(
            joint_names_expr=["FL_hip_joint", "FR_hip_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "thigh": DDTActuatorCfgP10(
            joint_names_expr=["FL_thigh_joint", "FR_thigh_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "calf": DDTActuatorCfgP10(
            joint_names_expr=["FL_calf_joint", "FR_calf_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "wheel": DDTActuatorCfgM1505(
            joint_names_expr=["FL_foot_joint", "FR_foot_joint"],
            effort_limit=8.5,
            velocity_limit=24.88,
            stiffness=0.0,
            damping=0.5,
            friction=0.01,
            dynamic_friction=0.01,
            viscous_friction=0.2,
            armature=ARMATURE_M1505,
            min_delay=0,
            max_delay=3,
        ),
    },
)


DDT_D1H_B1_POLICY_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=True,
        asset_path=ROBOT_LAB_B1_URDF,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.32),
        joint_pos={
            "FL_hip_joint": 0.0,
            "FR_hip_joint": 0.0,
            "FL_thigh_joint": 0.44,
            "FR_thigh_joint": 0.44,
            "FL_calf_joint": -0.9,
            "FR_calf_joint": -0.9,
            "FL_foot_joint": 0.0,
            "FR_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip": DDTActuatorCfgP10(
            joint_names_expr=["FL_hip_joint", "FR_hip_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "thigh": DDTActuatorCfgP10(
            joint_names_expr=["FL_thigh_joint", "FR_thigh_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "calf": DDTActuatorCfgP10(
            joint_names_expr=["FL_calf_joint", "FR_calf_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "wheel": DDTActuatorCfgM1505(
            joint_names_expr=["FL_foot_joint", "FR_foot_joint"],
            effort_limit=8.5,
            velocity_limit=24.88,
            stiffness=0.0,
            damping=0.5,
            friction=0.01,
            dynamic_friction=0.01,
            viscous_friction=0.2,
            armature=ARMATURE_M1505,
            min_delay=0,
            max_delay=3,
        ),
    },
)


DDT_D1H_REAR_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=True,
        asset_path=f"{DDT_MODEL_DIR}/d1h_rear/urdf/robot.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.32),
        joint_pos={
            "RL_hip_joint": 0.0,
            "RR_hip_joint": 0.0,
            "RL_thigh_joint": 0.44,
            "RR_thigh_joint": 0.44,
            "RL_calf_joint": -0.9,
            "RR_calf_joint": -0.9,
            "RL_foot_joint": 0.0,
            "RR_foot_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "hip": DDTActuatorCfgP10(
            joint_names_expr=["RL_hip_joint", "RR_hip_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "thigh": DDTActuatorCfgP10(
            joint_names_expr=["RL_thigh_joint", "RR_thigh_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "calf": DDTActuatorCfgP10(
            joint_names_expr=["RL_calf_joint", "RR_calf_joint"],
            effort_limit=80.0,
            velocity_limit=20.0,
            stiffness=STIFFNESS_P10,
            damping=DAMPING_P10,
            friction=0.0,
            dynamic_friction=0.0,
            viscous_friction=0.1,
            armature=ARMATURE_P10,
            min_delay=0,
            max_delay=3,
        ),
        "wheel": DDTActuatorCfgM1505(
            joint_names_expr=["RL_foot_joint", "RR_foot_joint"],
            effort_limit=8.5,
            velocity_limit=24.88,
            stiffness=0.0,
            damping=0.5,
            friction=0.01,
            dynamic_friction=0.01,
            viscous_friction=0.2,
            armature=ARMATURE_M1505,
            min_delay=0,
            max_delay=3,
        ),
    },
)


