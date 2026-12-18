"""Bounded experimental B leg targets for an owned docking prealignment.

No robot states, policy tensors, wheels, gains or collisions are changed here.
A measured response gain is required for optional feedback; the geometric
thigh/calf mode alone is not evidence of a physical height response.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping


def native_posture_rejections(states, measured):
    """Fail closed on the already-read current PhysX numeric feedback.

    This guard is independent of the unmodified insertion/merge guards. It
    authorizes only experimental leg target updates, never collision changes.
    """
    reasons = []
    if (not isinstance(states, Mapping) or not isinstance(measured, Mapping)
            or not all(isinstance(states.get(a), Mapping) for a in ("A", "B"))):
        return ["NATIVE_NUMERIC_FEEDBACK_INVALID"]
    if not all(states[a].get("active") is True and states[a].get("upright") is True for a in ("A", "B")):
        reasons.append("NATIVE_HALVES_NOT_ACTIVE_UPRIGHT")
    if not all(states[a].get("cross_half_contact_active") is False
               and states[a].get("split_collision_filter_active") is False
               and "interface_filter_phase" in states[a]
               and states[a]["interface_filter_phase"] is None for a in ("A", "B")):
        reasons.append("NATIVE_CONTACT_OR_FILTER_NOT_CLEAR")
    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    metrics = ("vertical_error", "yaw_error", "lateral_error", "roll_error", "pitch_error", "collision_clearance")
    scalar_fields = ("speed", "yaw_rate", "roll", "pitch")
    numeric_valid = (all(finite(measured.get(key)) for key in metrics)
        and all(all(finite(states[a].get(key)) for key in scalar_fields)
                and isinstance(states[a].get("linear_velocity"), (list, tuple))
                and len(states[a]["linear_velocity"]) == 3
                and all(finite(value) for value in states[a]["linear_velocity"]) for a in ("A", "B")))
    if not numeric_valid:
        return reasons + ["NATIVE_NUMERIC_FEEDBACK_INVALID"]
    if (max(abs(states[a]["speed"]) for a in ("A", "B")) > .015
            or max(abs(states[a]["yaw_rate"]) for a in ("A", "B")) > .03
            or math.dist(states["A"]["linear_velocity"], states["B"]["linear_velocity"]) > .02):
        reasons.append("NATIVE_NOT_STATIONARY")
    if (abs(measured["yaw_error"]) > .025 or abs(measured["lateral_error"]) > .012
            or max(abs(measured["roll_error"]), abs(measured["pitch_error"])) > .08
            or any(max(abs(states[a]["roll"]), abs(states[a]["pitch"])) > .08 for a in ("A", "B"))):
        reasons.append("NATIVE_POSTURE_OR_AXIS_NOT_ALIGNED")
    if measured["collision_clearance"] < .02:
        reasons.append("NATIVE_COARSE_CONTACT_CLEARANCE_TOO_SMALL")
    return reasons


class DockingPosture:
    def __init__(self, mode='disabled', response_gain=None, calibration_id=None):
        if mode not in ('disabled', 'calibration', 'feedback'):
            raise ValueError('Unknown docking posture mode')
        if response_gain is not None and (not isinstance(response_gain, (int, float))
                or isinstance(response_gain, bool) or not math.isfinite(response_gain)):
            raise ValueError('Response gain must be finite when provided')
        if calibration_id is not None and not isinstance(calibration_id, str):
            raise ValueError('Calibration identity must be text')
        if mode == 'feedback' and (not isinstance(response_gain, (int, float)) or isinstance(response_gain, bool) or not math.isfinite(response_gain)
                or abs(response_gain) < 1e-6 or not isinstance(calibration_id, str) or not calibration_id.strip()):
            raise ValueError('Feedback requires a measured nonzero response gain and calibration identity')
        self.mode, self.response_gain, self.calibration_id = mode, response_gain, calibration_id
        self.calf_limit, self.calf_rate, self.thigh_ratio = .04, .02, -.5
        self.context, self.issued_at, self.last_clock = {}, None, None
        self.owner, self.calf, self.requested, self.target = None, 0., 0., 0.
        self.calibration_finished = False
        self.eligible, self.reasons, self.action = False, ['DISABLED'], 'idle'
        self.events, self.dropped_events = [], 0
        self._last_event = None

    def config(self):
        return {'mode': self.mode, 'response_gain_m_per_rad': self.response_gain,
                'calibration_id': self.calibration_id, 'calf_limit_rad': .04,
                'thigh_limit_rad': .02, 'calf_rate_rad_s': .02, 'thigh_rate_rad_s': .01,
                'thigh_to_calf_ratio': -.5, 'feedback_rate_gain_s_inverse': .5,
                'response_quantity': 'measured_mating_frame_vertical_error_derivative_per_calf_rad',
                'scope': 'experimental_dock_B_only_not_a_calibrated_capability'}

    def set_context(self, context, clock):
        if not math.isfinite(clock):
            raise ValueError('Posture context needs a finite physical clock')
        self.context, self.issued_at = copy.deepcopy(context), float(clock)

    def request_calibration(self, calf):
        if (self.mode != 'calibration' or not isinstance(calf, (int, float))
                or isinstance(calf, bool) or not math.isfinite(calf) or abs(calf) > self.calf_limit):
            raise ValueError('Calibration requires a finite calf offset within0.04rad')
        if calf and not self.eligible:
            raise ValueError('Calibration context is not eligible')
        self.requested = float(calf)
        if calf:
            self.calibration_finished = False

    def finish_calibration(self):
        if self.mode != 'calibration' or not self.eligible or abs(self.calf) > 1e-9 or self.requested:
            raise ValueError('Calibration can finish only at eligible measured zero offset')
        self.calibration_finished = True

    def clear_inactive(self):
        self.calf = self.requested = self.target = 0.
        self.owner = None
        self.eligible, self.reasons, self.action = False, ['B_INACTIVE'], 'inactive_clear'
        self.calibration_finished = False

    def tick(self, clock, *, active_B, flat_B, backend_rejection_reasons=()):
        if not isinstance(clock, (int, float)) or not math.isfinite(clock):
            raise ValueError('Posture physical clock must be finite')
        if self.last_clock is not None and clock < self.last_clock-1e-9:
            raise ValueError('Posture physical clock moved backwards')
        dt = min(.05, max(0., clock-self.last_clock)) if self.last_clock is not None else 0.
        self.last_clock = clock
        if not active_B:
            self.clear_inactive()
            return
        context = self.context
        token = (context.get('job_id'), context.get('epoch'), context.get('authority_generation'))
        fresh = self.issued_at is not None and 0 <= clock-self.issued_at <= .10
        authorized = fresh and context.get('authorized') is True and all(v is not None for v in token)
        reasons = list(context.get('rejection_reasons', [])) + list(backend_rejection_reasons)
        if self.mode == 'disabled': reasons.append('DISABLED')
        if not fresh: reasons.append('STALE_CONTEXT')
        if not authorized: reasons.append('DOCK_AUTHORITY_MISSING')
        if not flat_B: reasons.append('B_POLICY_NOT_FLAT')
        if authorized and self.owner != token:
            if abs(self.calf) <= 1e-9:
                self.owner, self.requested, self.calibration_finished = token, 0., False
            else:
                reasons.append('POSTURE_OWNER_CHANGED_WITH_NONZERO_OFFSET')
        owned = authorized and self.owner == token and flat_B and self.mode != 'disabled'
        self.eligible = (owned and context.get('phase') == 'aligning_before_insertion'
                         and context.get('calibration_eligible') is True and not reasons)
        self.reasons = reasons
        target = self.calf
        self.action = 'hold'
        if (owned and context.get('release') is True
                and context.get('phase') == 'rollback_withdrawal' and not reasons):
            target, self.requested, self.action = 0., 0., 'safe_release_to_zero'
        elif self.eligible:
            if self.mode == 'calibration':
                target, self.action = self.requested, 'calibration'
            else:
                error = context.get('vertical_error')
                if isinstance(error, (int, float)) and math.isfinite(error):
                    target = self.calf-.5*error/self.response_gain*dt
                    self.action = 'measured_height_feedback'
        target = max(-self.calf_limit, min(self.calf_limit, target))
        self.target = target
        step = max(-self.calf_rate*dt, min(self.calf_rate*dt, target-self.calf))
        self.calf += step
        if abs(self.calf) < 1e-12:self.calf = 0.
        signature = (self.owner, self.action, tuple(self.reasons), target)
        if signature != self._last_event:
            self.events.append({'physical_time': clock, 'owner': self.owner, 'action': self.action,
                                'requested_calf_rad': target, 'offset_calf_rad': self.calf,
                                'rejection_reasons': list(self.reasons)})
            if len(self.events)>64:
                del self.events[0];self.dropped_events+=1
            self._last_event=signature

    def status(self):
        return {'mode': self.mode, 'owner_job_id': self.owner[0] if self.owner else None,
                'owner_epoch': self.owner[1] if self.owner else None,
                'authority_generation': self.owner[2] if self.owner else None,
                'calibration_eligible': self.eligible, 'rejection_reasons': list(self.reasons),
                'calf_offset_rad': self.calf, 'thigh_offset_rad': self.thigh_ratio*self.calf,
                'target_calf_offset_rad': self.target,
                'requested_calibration_calf_offset_rad': self.requested, 'zero': abs(self.calf)<=1e-9,
                'calibration_finished': self.calibration_finished, 'write_reason': self.action,
                'phase': self.context.get('phase'), 'config': self.config()}

    def offsets(self):
        return [0., self.thigh_ratio*self.calf, self.calf,
                0., self.thigh_ratio*self.calf, self.calf]
