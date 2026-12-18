"""Serializable locomotion contracts; this module does not import Isaac/Torch.

The hash describes adapter/control settings, not demonstrated terrain ability.
The ONNX digest and robot asset digest are separate parts of a capability record.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from typing import Any, Sequence

from .constants import D1_POLICY_JOINT_NAMES, POLICY_JOINT_NAMES


ADAPTER_CONTRACT_VERSION = "ddt_locomotion_v2_profile_period_and_command_rate"


def limit_command_step(
    target: Sequence[float], previous: Sequence[float], dt: float,
    minimum_rates: Sequence[float | None], maximum_rates: Sequence[float | None],
) -> tuple[float, float, float]:
    """Limit gained/clamped physical commands before observation scaling.

    ``None`` means an unbounded derivative on that axis. This is an explicit
    simulation interpretation of exported YAML limits, not a claim that the
    unavailable deployed controller implementation is bit-for-bit equivalent.
    """
    if not isinstance(dt, (float, int)) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Command limiter dt must be finite and positive")
    if any(len(values) != 3 for values in (target, previous, minimum_rates, maximum_rates)):
        raise ValueError("Command limiter requires three axes")
    output = []
    for wanted, old, low, high in zip(target, previous, minimum_rates, maximum_rates):
        if not all(math.isfinite(float(value)) for value in (wanted, old)):
            raise ValueError("Commands must be finite")
        if low is not None and (not math.isfinite(low) or low > 0):
            raise ValueError("Minimum command rates must be finite nonpositive or None")
        if high is not None and (not math.isfinite(high) or high < 0):
            raise ValueError("Maximum command rates must be finite nonnegative or None")
        delta = float(wanted) - float(old)
        if low is not None:
            delta = max(delta, low * dt)
        if high is not None:
            delta = min(delta, high * dt)
        output.append(float(old) + delta)
    return tuple(output)


def profile_control_spec(
    profile: Any, *, policy_dt: float | None = None, history_len: int = 10,
    action_scale: float = 1.0, wheel_mode: str | None = None,
) -> dict:
    """Return the effective finite JSON control contract for a profile.

    The absolute ONNX path is deliberately excluded: model bytes are identified
    by their own SHA256. Record ``policy_dt`` explicitly when overriding the
    profile period in a trial or live runner; a .01 trial does not validate .02.
    ``canonical_joint_names`` describe policy order, not Isaac's storage order.
    A/B mapping and morphology identity remain part of the surrounding record.
    """
    if not is_dataclass(profile):
        raise TypeError("Expected a locomotion policy profile dataclass")
    values = asdict(profile)
    values.pop("policy_path", None)
    period = float(values.get("policy_dt", 0.01) if policy_dt is None else policy_dt)
    if not math.isfinite(period) or period <= 0:
        raise ValueError("policy_dt must be finite and positive")
    if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 1:
        raise ValueError("history_len must be a positive integer")
    if not math.isfinite(action_scale) or action_scale <= 0:
        raise ValueError("action_scale must be finite and positive")
    count = len(values["default_joint_pos"])
    if count not in (8, 16):
        raise ValueError("Only D1/D1h locomotion profiles are supported")
    is_d1 = count == 16
    derived_wheel_mode = "velocity" if values.get("control_type") == "P_V" else "effort"
    if wheel_mode is not None:
        if wheel_mode not in ("velocity", "effort"):
            raise ValueError("wheel_mode must be velocity or effort")
        if is_d1 and wheel_mode != derived_wheel_mode:
            raise ValueError("D1 wheel_mode must agree with profile.control_type")
        derived_wheel_mode = wheel_mode
    values["policy_dt"] = period
    values.update(
        adapter_contract_version=ADAPTER_CONTRACT_VERSION,
        adapter="OfficialD1Adapter" if is_d1 else "OfficialD1hAdapter",
        num_observations=57 if is_d1 else int(values["obs_dim"]),
        num_actions=count,
        history_len=history_len,
        action_scale=float(action_scale),
        wheel_mode=derived_wheel_mode,
        actuator_profile="official",
        actuator_limits={"leg_effort_nm": 80.0, "wheel_effort_nm": 20.0,
                         "leg_velocity_rps": 20.0, "wheel_velocity_rps": 30.0},
        actuator_delay_ticks=[0, 0],
        actuator_friction=0.0,
        wheel_control=("velocity_target_with_physics_rate_pd" if derived_wheel_mode == "velocity"
                       else "kp_times_scaled_action_minus_kd_times_velocity_sampled_at_policy_rate"),
        canonical_joint_names=list(D1_POLICY_JOINT_NAMES if is_d1 else POLICY_JOINT_NAMES),
        observation_order=["body_ang_vel", "projected_gravity", "gained_bounded_commands",
                           "joint_position_delta_without_wheel_positions" if values.get("dof_pos_nwp")
                           else "joint_position_delta_with_zero_wheel_positions",
                           "joint_velocity", "previous_action"],
        body_ang_vel_scale=0.25,
        joint_velocity_scale=0.05,
        history_initialization="repeat_current_observation_after_zero_previous_action",
        history_update="infer_with_previous_history_then_append_current_observation",
        command_rate_semantics="gain_then_bound_then_rate_limit_once_per_inference_then_scale",
        command_rate_initialization="zero_on_adapter_reset",
        action_clipping=None,
        observation_clipping=None,
    )
    # Round-trip gives callers the exact JSON representation being fingerprinted
    # and rejects accidental infinities/NaNs instead of serializing them silently.
    return json.loads(json.dumps(values, sort_keys=True, allow_nan=False))


def profile_control_sha256(profile: Any, **kwargs: Any) -> str:
    specification = profile_control_spec(profile, **kwargs)
    canonical = json.dumps(specification, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
