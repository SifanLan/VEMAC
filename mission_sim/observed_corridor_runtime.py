"""Observation-triggered corridor reconfiguration for the commissioning field.

This service tests the registered fixed-anchor turn, not every possible AB
manoeuvre. Geometry is read exclusively from the acquired shared grid. The
surveyed height service remains an explicitly disclosed support prior.
"""
from __future__ import annotations

import copy
import math

from .corridor_axis import estimate_corridor_axis
from .corridor_geometry import (assess_longitudinal_split, assess_rectangular_sweep,
                               assess_pose_sweep, assess_twist_sweep)
from .live_runtime import _clip, _wrap
from .corridor_velocity_control import corridor_forward_velocity_control


DEFAULT_ENVELOPES = {
    a: {"length_m": length, "width_m": .68,
        "source": "padded_nominal_urdf_candidate_not_dynamic_certification"}
    for a, length in (("A", .64), ("B", .68), ("AB", 1.))}


class ObservedCorridorMissionMixin:
    """Place before ResearchProtocolMissionMixin; disabled for legacy scenes."""

    def __init__(self, scenario, *args, **kwargs):
        self.corridor_config = copy.deepcopy(scenario.get("research_protocol", {}).get("observed_corridor", {}))
        self.corridor_config.setdefault("native_tube_required",
            self.corridor_config.get("original_native_withdrawal_tube_required", True))
        if not isinstance(self.corridor_config["native_tube_required"], bool):
            raise ValueError("native_tube_required must be a boolean")
        self.corridor_config.setdefault("require_withdrawal_wall_flanks", True)
        if not isinstance(self.corridor_config["require_withdrawal_wall_flanks"], bool):
            raise ValueError("require_withdrawal_wall_flanks must be a boolean")
        self.corridor_config.setdefault("require_alignment_aabb_level_support", True)
        if not isinstance(self.corridor_config["require_alignment_aabb_level_support"], bool):
            raise ValueError("require_alignment_aabb_level_support must be a boolean")
        self._corridor_enabled = self.corridor_config.get("enabled") is True
        self._corridor_envelopes = copy.deepcopy(self.corridor_config.get("geometry_envelopes", DEFAULT_ENVELOPES))
        self._corridor_witnesses = {k: None for k in ("entered", "turn_constrained", "decision", "separated")}
        self._corridor_retreat_anchor = None
        self._corridor_axis_reference = None
        self._corridor_retreat_qualification = None
        self._corridor_cache = None
        self._corridor_split_cache = None
        self._corridor_support_shadow = None
        self._corridor_alignment_view_wait = None
        self._corridor_preentry_forward_history = []
        super().__init__(scenario, *args, **kwargs)

    def _corridor_active(self):
        return self._corridor_enabled and self._research_phase == "upper_route_assessment"

    def _corridor_shadow(self, pose):
        # The nominal sweep and its starting shadow use the same declared
        # rectangle. Raster cells intersecting the initial body can straddle
        # its boundary; requiring a whole cell inside a shorter legacy .8m
        # shadow falsely rejects the unchanged body at fraction zero. This
        # explicit cell-level assumption does not create free map evidence.
        cached = getattr(self, "_corridor_support_shadow", None)
        if cached is None or cached["epoch"] != self.epoch:
            shadow = {"pose": list(pose), "envelope": copy.deepcopy(self._corridor_envelopes["AB"]),
                "unknown_cell_policy": "fixed_initial_registered_raster",
                "source": "measured_initial_registered_AB_raster_not_observed_free_or_contact_certificate"}
            self._corridor_support_shadow = {"epoch": self.epoch, "shadow": shadow}
        return copy.deepcopy(self._corridor_support_shadow["shadow"])

    def _corridor_sweep(self, pose, *, distance=0., turn=0., shadow=None):
        return assess_rectangular_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
            self._corridor_envelopes["AB"], pose, distance_m=distance, yaw_delta_rad=turn,
            now=self.time, ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
            fixed_unknown_exemption=shadow, static_observed_support=self.shared_map.config["static_observed_support"],
            carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)

    def _corridor_flanks(self, pose, half_length=None):
        """Positive wall samples on both sides of the measured whole body.

        No scene bounds, room IDs or private evaluation gates are consulted.
        This is a local narrow-segment observation, not semantic recognition.
        """
        r, rows = self.shared_map.resolution, self.shared_map.shared_grid
        c, s = math.cos(pose[2]), math.sin(pose[2])
        half = self._corridor_envelopes["AB"]["length_m"]/2 if half_length is None else half_length
        slices, evidence = [], set()
        for along in (-half, 0., half):
            sides = {}
            for key, row in rows.items():
                if not (row.get("state") == "occupied" or row.get("conflict")) or not row.get("evidence_id"):
                    continue
                xy = self.shared_map.cell_xy(key)
                dx, dy = xy[0]-pose[0], xy[1]-pose[1]
                longitudinal, lateral = c*dx+s*dy, -s*dx+c*dy
                if abs(longitudinal-along) > r*.5+1e-9:
                    continue
                sign = 1 if lateral > 0 else -1
                if .34 < abs(lateral) < .80:
                    old = sides.get(sign)
                    if old is None or abs(lateral) < old[0]:
                        sides[sign] = (abs(lateral), row["evidence_id"], list(key))
            if len(sides) == 2:
                evidence.update(v[1] for v in sides.values())
                slices.append({"longitudinal_offset_m": along,
                    "observed_inner_gap_upper_estimate_m": sum(v[0] for v in sides.values())+r,
                    "wall_cells": [v[2] for v in sides.values()]})
        return {"observed": len(slices) == 3, "slices": slices, "evidence_ids": sorted(evidence),
                "source": "positive_onboard_wall_cells_flanking_measured_AB_body",
                "map_revision": self.shared_map.revision, "pose": list(pose)}

    def _corridor_observed_axis(self, pose):
        """Fit the unique observed wall band, including offset approach poses."""
        return estimate_corridor_axis(self.shared_map.shared_grid, self.shared_map.resolution,
                                      pose, map_revision=self.shared_map.revision)

    def _corridor_projected_entrance_fit(self, pose, axis):
        """Choose preparation early from observed walls, never grant a route."""
        yaw = axis["target_pose"][2]
        c, s = math.cos(yaw), math.sin(yaw)
        distance = axis["first_observed_wall_forward_m"]
        point = [pose[0]+distance*math.cos(pose[2]), pose[1]+distance*math.sin(pose[2])]
        offset = -s*(point[0]-axis["target_pose"][0])+c*(point[1]-axis["target_pose"][1])
        along = c*(point[0]-axis["target_pose"][0])+s*(point[1]-axis["target_pose"][1])
        # Reuse cited facing-wall observations inside the measured entrance.
        probe = [axis["target_pose"][0]+c*(along+.6), axis["target_pose"][1]+s*(along+.6), yaw]
        flanks = self._corridor_flanks(probe, half_length=.3)
        gaps = [row["observed_inner_gap_upper_estimate_m"]-2*self.shared_map.resolution
                for row in flanks["slices"]]
        report = {"status": "unknown", "source": "actual_observed_axis_and_facing_wall_cells",
            "projected_body_center_lateral_m": offset, "axis_coincidence_required": False,
            "execution_authorized": False, "evidence_ids": flanks["evidence_ids"]}
        if not gaps:
            return report
        envelope = self._corridor_envelopes["AB"]
        difference = _wrap(pose[2]-yaw)
        half_body = (abs(math.cos(difference))*envelope["width_m"]/2
            +abs(math.sin(difference))*envelope["length_m"]/2+envelope.get("margin_m", 0.))
        gap = min(gaps)
        fits = abs(offset)+half_body <= gap/2
        report.update(status="fits_observed_width" if fits else "requires_lateral_preparation",
            observed_inner_gap_lower_estimate_m=gap, projected_body_half_width_m=half_body,
            remaining_lateral_room_m=gap/2-abs(offset)-half_body)
        return report

    def _corridor_preentry_reverse_candidate(self, pose):
        """Retrace only a real successful approach, with all current sweeps."""
        state = self._measured["AB"]
        speed, yaw_rate = state.get("speed"), state.get("yaw_rate")
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (speed, yaw_rate)) or speed > .02 or abs(yaw_rate) > .02):
            return None, {"status": "waiting", "reason": "WAIT_FOR_MEASURED_STOP_BEFORE_REVERSING_APPROACH",
                "maximum_speed_mps": .02, "maximum_yaw_rate_rps": .02, "attempts": []}
        attempts = []
        for history in reversed(self._corridor_preentry_forward_history):
            if history["epoch"] != self.epoch:
                continue
            origin = history["origin"]
            finish = history["measured_finish_pose"]
            delta = [finish[i]-origin[i] for i in (0, 1)]
            length2 = sum(v*v for v in delta)
            if length2 <= 1e-10:
                continue
            fraction = sum((pose[i]-origin[i])*delta[i] for i in (0, 1))/length2
            closest = [origin[i]+max(0., min(1., fraction))*delta[i] for i in (0, 1)]
            # Membership concerns the actual completed approach segment,
            # not alignment of its old origin with the current body yaw.
            trace_offset = math.dist(pose[:2], closest)
            if trace_offset > .04:
                continue
            dx, dy = origin[0]-pose[0], origin[1]-pose[1]
            along = dx*math.cos(pose[2])+dy*math.sin(pose[2])
            if along >= -.05:
                continue
            row, check = self._corridor_motion_candidate(max(along, -.4),
                "recover_platform_preparation_on_traversed_heading", use_axis_projection=False)
            attempts.append({"source_job_id": history["job_id"], "status": check["status"], "reason": check["reason"],
                "actual_segment_fraction": fraction, "actual_segment_offset_m": trace_offset})
            if row:
                row["recovery_source_job_id"] = history["job_id"]
                return row, {"status": "clear", "reason": "ACTUAL_APPROACH_REVERSE_SWEEP_SUPPORTED", "attempts": attempts}
            break
        return None, {"status": "unknown", "reason": "NO_CURRENTLY_SUPPORTED_REVERSE_OF_ACTUAL_APPROACH", "attempts": attempts}

    def _corridor_platform_alignment(self, axis):
        """Use registered turn/forward navigation, never assume AB can strafe.

        Select an observed-axis point BEFORE the first measured narrow wall
        section. Ordinary AB navigation retains its original circular guards.
        Every proposed straight/turn rectangle is additionally checked here.
        """
        pose = self._measured["AB"]["pose"]
        forward = min(1.2, axis["first_observed_wall_forward_m"]-.85)
        if forward < .35:
            return None, {"status": "unknown", "reason": "OBSERVED_PLATFORM_TOO_SHORT_FOR_TURN_FORWARD_ALIGNMENT"}
        lateral = axis["lateral_offset_m"]+math.tan(axis["heading_correction_rad"])*forward
        c, s = math.cos(pose[2]), math.sin(pose[2])
        target = [pose[0]+c*forward-s*lateral, pose[1]+s*forward+c*lateral, axis["target_pose"][2]]
        return self._corridor_platform_target_candidate(target, forward, lateral)

    def _corridor_single_pair_preparation(self, axis):
        """Use one observed gap midpoint as a local goal, never as an axis."""
        if (axis.get("reason") != "INSUFFICIENT_UNIQUE_COHERENT_OBSERVED_WALL_PAIRS"
                or axis.get("facing_pair_count") != 1):
            return None, {"status": "unknown", "reason": "NO_UNIQUE_SINGLE_OBSERVED_WALL_GAP"}
        pose, resolution = self._measured["AB"]["pose"], self.shared_map.resolution
        c, s = math.cos(pose[2]), math.sin(pose[2])
        sections = {}
        for key, row in self.shared_map.shared_grid.items():
            if not (row.get("state") == "occupied" or row.get("conflict")) or not row.get("evidence_id"):
                continue
            xy = self.shared_map.cell_xy(key)
            dx, dy = xy[0]-pose[0], xy[1]-pose[1]
            along, lateral = c*dx+s*dy, -s*dx+c*dy
            if .5 <= along <= 4.5 and abs(lateral) < 1.5:
                sections.setdefault(round(along/resolution), []).append((lateral, along, key, row["evidence_id"]))
        pairs = []
        for points in sections.values():
            ordered = sorted(points)
            for lower, upper in zip(ordered, ordered[1:]):
                if .8-1e-9 <= upper[0]-lower[0] <= 1.35+1e-9:
                    pairs.append((lower, upper))
        if len(pairs) != 1:
            return None, {"status": "unknown", "reason": "SINGLE_OBSERVED_GAP_NOT_UNIQUE_AT_CELL_RESOLUTION"}
        lower, upper = pairs[0]
        pair_forward, lateral = (lower[1]+upper[1])/2, (lower[0]+upper[0])/2
        stand_off = self._corridor_envelopes["AB"]["length_m"]/2+.15
        forward = max(0., min(1.2, pair_forward-stand_off))
        target = [pose[0]+c*forward-s*lateral, pose[1]+s*forward+c*lateral, pose[2]]
        details = {"source": "unique_actual_facing_wall_cell_pair_midpoint",
            "wall_cells": [list(lower[2]), list(upper[2])], "evidence_ids": sorted({lower[3], upper[3]}),
            "portal_midpoint_body_xy": [pair_forward, lateral], "preparation_target_pose": target,
            "stand_off_m": stand_off, "axis_direction": "unknown", "target_heading": "current_measured_heading",
            "not_a_portal_traversal_permission": True}
        if math.dist(target[:2], pose[:2]) <= self.parameters["position_tolerance"]:
            return None, {**details, "status": "unknown", "reason": "LOCAL_GAP_PREPARATION_ALREADY_REACHED_REQUIRES_NEW_VIEW"}
        row, check = self._corridor_platform_target_candidate(target, forward, lateral,
            tag="single_pair_portal_preparation", source="local_observed_gap_midpoint_not_an_estimated_corridor_axis")
        if row:
            row["portal_preparation"] = copy.deepcopy(details)
        return row, {**check, "local_gap_preparation": details}

    def _corridor_platform_target_candidate(self, target, forward, lateral, *, tag="platform_alignment",
            source="ordinary_AB_turn_forward_navigation_to_actual_observed_wall_axis"):
        """Reuse ordinary turn/forward execution for a fully checked target."""
        pose = self._measured["AB"]["pose"]
        plan = self.shared_map.plan_path("AB", pose[:2], target[:2], now=self.time)
        if plan.get("status") != "clear":
            return None, plan
        previous = list(pose)
        reports = []
        path = plan["path"]
        for xy in path[1:]:
            heading = math.atan2(xy[1]-previous[1], xy[0]-previous[0])
            for end in ([*previous[:2], heading], [*xy, heading]):
                report = assess_pose_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
                    self._corridor_envelopes["AB"], previous, end, now=self.time,
                    ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
                    fixed_unknown_exemption=self._corridor_shadow(pose), static_observed_support=self.shared_map.config["static_observed_support"],
                    carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
                reports.append(report)
                if report["status"] != "clear":
                    return None, report
                previous = end
        endpoint_turn = self._corridor_sweep(previous, turn=_wrap(target[2]-previous[2]), shadow=self._corridor_shadow(pose))
        if endpoint_turn["status"] != "clear":
            return None, endpoint_turn
        # The disclosed support atlas may reject cliffs; it never creates map
        # cells or the X/Y goal. Check the complete proposed platform corridor.
        middle = [(pose[0]+target[0])/2, (pose[1]+target[1])/2, pose[2]]
        require_aabb = self.corridor_config["require_alignment_aabb_level_support"]
        if require_aabb and not self._corridor_level_rectangle(middle, forward/2+.65, abs(lateral)/2+.65):
            return None, {"status": "unknown", "reason": "PLATFORM_ALIGNMENT_REQUIRES_WHOLE_LEVEL_SUPPORT"}
        identifier = "AB:observed_corridor:"+tag+":"+str(self.shared_map.cell_key(target[:2]))
        row = {"id": identifier, "actor": "AB", "kind": "observed_corridor_platform_alignment",
            "purpose": "turn_forward_align_on_observed_axis" if tag == "platform_alignment" else "prepare_single_observed_gap",
            "xy": target[:2], "yaw": target[2],
            "frontier_xy": target[:2], "cost": plan["cost"], "score": 100., "gain": 0,
            "epoch": self.epoch, "observed_at": self.time, "map_revision": self.shared_map.revision,
            "start_pose": list(pose), "source": source,
            "evidence_ids": sorted({eid for report in reports+[endpoint_turn] for eid in report["evidence_ids"]})}
        self._candidate_records[identifier] = row
        self.graph["nodes"][identifier] = {"xy": target[:2], "yaw": target[2],
            "support_z": self.support_map.height_at(target[:2]), "source": row["source"]}
        return row, {"status": "clear", "reason": "OBSERVED_PLATFORM_TURN_FORWARD_ALIGNMENT_SUPPORTED"
                         if tag == "platform_alignment" else "OBSERVED_LOCAL_GAP_PREPARATION_SWEEP_SUPPORTED",
                     "evidence_ids": row["evidence_ids"], "execution_authorized": False,
                     "require_alignment_aabb_level_support": require_aabb,
                     "actual_path_pose_sweeps_and_endpoint_turn_verified": True}

    def _corridor_alignment_observation_candidate(self, axis, unmet):
        """A bounded already-supported turn can obtain the missing next view.

        A later unknown cell must not suppress every safe prefix. This uses
        the existing heading-alignment navigation executor and full nominal
        rectangle checks, not the smaller ordinary circular scan certificate.
        The action is only a view change; it does not resolve the unmet claim.
        """
        if unmet.get("status") != "unknown" or not unmet.get("missing_cells"):
            return None, {"status": "unknown", "reason": "NO_GEOMETRIC_SUPPORT_OBSERVATION_TARGET"}
        pose = self._measured["AB"]["pose"]
        forward = min(1.2, axis["first_observed_wall_forward_m"]-.85)
        if forward < .35:
            return None, {"status": "unknown", "reason": "NO_OBSERVED_PLATFORM_ALIGNMENT_PREFIX"}
        lateral = axis["lateral_offset_m"]+math.tan(axis["heading_correction_rad"])*forward
        c,s = math.cos(pose[2]),math.sin(pose[2])
        target = [pose[0]+c*forward-s*lateral,pose[1]+s*forward+c*lateral]
        plan = self.shared_map.plan_path("AB",pose[:2],target,now=self.time)
        next_xy = next((xy for xy in plan.get("path",[])[1:] if math.dist(xy,pose[:2])>.04),None)
        if plan.get("status") != "clear" or next_xy is None:
            return None, {"status": "unknown", "reason": "NO_OBSERVED_ALIGNMENT_PATH_DIRECTION"}
        delta = _wrap(math.atan2(next_xy[1]-pose[1],next_xy[0]-pose[0])-pose[2])
        if abs(delta)<.04:
            return None, {"status": "unknown", "reason": "NEW_VIEW_REQUIRES_OBSERVED_TRANSLATION_NOT_AN_UNCHANGED_TURN"}
        target_yaw = _wrap(pose[2]+_clip(delta,.20))
        row,assessment = self._corridor_motion_candidate(0.,"observe_platform_alignment_support",[*pose[:2],target_yaw])
        if row:
            row.update(rotation_only=True,observation_targets=copy.deepcopy(unmet["missing_cells"][:8]),
                completion="measured_turn_then_new_onboard_acquisition; missing_support_is_not_assumed_resolved")
        return row,assessment

    def _corridor_split_measurement(self):
        state = self._measured["AB"]
        pose = state["pose"]
        initial = self.docking_geometry.split_poses_from_combined(state)
        half = self.parameters["split_clearance_distance"]/2
        targets = {a: [pose[0]+sign*half*math.cos(pose[2]),
                       pose[1]+sign*half*math.sin(pose[2]), pose[2]] for a, sign in (("A", 1), ("B", -1))}
        result = assess_longitudinal_split(self.shared_map.shared_grid, self.shared_map.resolution,
            self._corridor_envelopes, pose, initial, targets, now=self.time,
            ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
            minimum_peer_distance_m=self.parameters["minimum_separation"],
            carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch,
            static_observed_support=self.shared_map.config["static_observed_support"],
            tracking_margin_m=self.shared_map.config["peer_margin_m"],
            lateral_tolerance_m=self.parameters["split_position_tolerance"],
            alignment_tolerance_rad=self.parameters["split_alignment_tolerance"],
            native_tube_required=self.corridor_config["native_tube_required"])
        result["tracking_margin_source"] = "shared_map.peer_margin_m; native_split_arrival_tolerances_unchanged"
        if self.corridor_config["native_tube_required"]:
            level = self._corridor_level_rectangle(pose, half+.40, .40)
            result["declared_support_check_scope"] = "research_native_withdrawal_tube"
        else:
            # The demo explicitly admits the actual registered AB and module
            # sweeps. Do not reintroduce its diagnostic-only enclosing tube as
            # a second height gate when the actual bodies fit supported floor.
            checks = {name: self._corridor_level_bounds(
                result["assessments"][name].get("swept_bounds_xy"), pose[:2])
                for name in result["admission_assessments"]}
            level = bool(checks) and all(checks.values())
            result["declared_support_check_scope"] = "actual_admitted_body_sweeps"
            result["declared_support_checks"] = checks
        result["declared_constant_support_height"] = level
        if not level and result["status"] != "blocked":
            result.update(status="unknown", reason="DECLARED_LEVEL_SUPPORT_REQUIRED_FOR_NATIVE_SPLIT")
        return result

    def _corridor_level_rectangle(self, pose, half_length, half_width):
        """Conservative whole-tube support check against disclosed height priors.

        Partition its world AABB at every authored support/riser boundary.
        The AABB over-approximates a rotated tube; it never creates free cells.
        """
        support = getattr(self, "support_map", None)
        if support is None:
            return False
        c, s = abs(math.cos(pose[2])), abs(math.sin(pose[2]))
        rx, ry = c*half_length+s*half_width, s*half_length+c*half_width
        return self._corridor_level_bounds([pose[0]-rx, pose[1]-ry, pose[0]+rx, pose[1]+ry], pose[:2])

    def _corridor_level_bounds(self, bounds_xy, reference_xy):
        support = getattr(self, "support_map", None)
        if support is None or bounds_xy is None:
            return False
        xmin, ymin, xmax, ymax = bounds_xy
        xs, ys = {xmin, xmax}, {ymin, ymax}
        for row, bounds in zip(support.surfaces, support._bounds):
            xs.update(x for x in (bounds[0], bounds[2]) if xmin < x < xmax)
            ys.update(y for y in (bounds[1], bounds[3]) if ymin < y < ymax)
            if row["kind"] == "stair_flight":
                ox, oy, yaw = row["fixture_pose"]
                for step in row["conditions"]["stair_profile"]:
                    x, y = ox+math.cos(yaw)*step["riser_x_m"], oy+math.sin(yaw)*step["riser_x_m"]
                    if abs(math.cos(yaw)) > .5 and xmin < x < xmax:
                        xs.add(x)
                    if abs(math.sin(yaw)) > .5 and ymin < y < ymax:
                        ys.add(y)
        xs, ys = sorted(xs), sorted(ys)
        xs += [(a+b)/2 for a, b in zip(xs, xs[1:])]
        ys += [(a+b)/2 for a, b in zip(ys, ys[1:])]
        reference = support.height_at(reference_xy)
        return all(abs(support.height_at((x, y))-reference) <= 1e-8 for x in xs for y in ys)

    def _corridor_record(self, kind, **fields):
        if self._corridor_witnesses[kind] is None:
            row = {"time": self.time, "epoch": self.epoch, "map_revision": self.shared_map.revision, **copy.deepcopy(fields)}
            self._corridor_witnesses[kind] = row
            self._emit("corridor_"+kind, **row)

    def _research_advance(self):
        super()._research_advance()
        if not self._corridor_enabled:
            return
        if self._research_phase == "upper_split":
            self._research_phase = "upper_route_assessment"
            self._emit("corridor_assessment_started", requirement="physically_enter_then_observe_registered_turn_constraint",
                       split_preference="inside_then_retreat", mechanical_impossibility_claim=False)
        if (self._corridor_active() and self.mode == "COMBINED"
                and self._corridor_witnesses["turn_constrained"] is None and not self.jobs
                and self._measured["AB"].get("speed", 1.) <= .07
                and abs(self._measured["AB"].get("yaw_rate", 1.)) <= .10):
            pose = self._measured["AB"]["pose"]
            flanks = self._corridor_flanks(pose,
                self._corridor_envelopes["AB"]["length_m"]/2+self.shared_map.resolution)
            if flanks["observed"]:
                self._corridor_record("entered", pose=list(pose), evidence_ids=flanks["evidence_ids"], observation=flanks)
                heartbeat = self.shared_map._carrier_heartbeat("AB", self.time)
                if not heartbeat.get("fresh") or heartbeat.get("time", -1) <= self._corridor_witnesses["entered"]["time"]:
                    self._capture_requests.add("AB")
                    return
                state = self._measured["AB"]
                if self.jobs or state.get("speed", 1.) > .07 or abs(state.get("yaw_rate", 1.)) > .10:
                    return
                turns = [self._corridor_sweep(pose, turn=sign*math.pi/2, shadow=self._corridor_shadow(pose))
                         for sign in (1, -1)]
                if all(t["status"] == "blocked" and any(c.get("evidence_id") for c in t["blocked_cells"]) for t in turns):
                    self._corridor_record("turn_constrained", pose=list(pose), assessments=turns,
                        evidence_ids=sorted({eid for t in turns for eid in t["evidence_ids"]}),
                        scope="both_registered_fixed_anchor_quarter_turns_only_not_all_AB_paths",
                        mechanical_impossibility_claim=False)
        if (self._corridor_active() and self.mode == "SPLIT" and not self.jobs
                and self._corridor_witnesses["decision"] is not None):
            successes = [e for e in self.events if e.get("type") == "skill_result" and e.get("skill") == "split"
                         and e.get("status") == "SUCCEEDED" and e.get("job_id") == self._corridor_witnesses["decision"].get("job_id")]
            if successes:
                self._corridor_record("separated", result=successes[-1],
                    measured_module_poses={a: list(self._measured[a]["pose"]) for a in ("A", "B")})
                self._research_phase = "narrow_corner"
                self._research_frame_origin = dict(self._independent_frames)

    def _split_preparation_candidates(self):
        return [] if self._corridor_active() else super()._split_preparation_candidates()

    def _refresh_candidates(self):
        if self._corridor_active():
            self.shared_map.states = copy.deepcopy(self._measured)
            return {"AB": []}
        return super()._refresh_candidates()

    def _split_offer(self):
        if not self._corridor_active():
            return super()._split_offer()
        if not self._corridor_witnesses["entered"] or not self._corridor_witnesses["turn_constrained"]:
            return {"enabled": False, "reason": "ENTER_AND_OBSERVE_REGISTERED_TURN_CONSTRAINT_FIRST"}
        if self.mode != "COMBINED" or self.jobs or self._pending_transition or not self._healthy("AB"):
            return {"enabled": False, "reason": "WAIT_FOR_HEALTHY_IDLE_AB"}
        cache_key = (self.time, self.epoch, self.shared_map.revision, tuple(self._measured["AB"]["pose"]))
        if self._corridor_split_cache and self._corridor_split_cache[0] == cache_key:
            measure = copy.deepcopy(self._corridor_split_cache[1])
        else:
            measure = self._corridor_split_measurement()
            self._corridor_split_cache = (cache_key, copy.deepcopy(measure))
        self.split_clearance = measure
        if measure["status"] != "clear":
            return {"enabled": False, "reason": "LONGITUDINAL_SPLIT_SUPPORT_"+measure["status"].upper(), "measurement": measure}
        flanks = self._corridor_flanks(self._measured["AB"]["pose"],
            self.parameters["split_clearance_distance"]/2+.40+self.shared_map.resolution)
        measure["inside_withdrawal_flanks"] = flanks
        require_flanks = self.corridor_config["require_withdrawal_wall_flanks"]
        measure["withdrawal_wall_flanks_required"] = require_flanks
        measure["withdrawal_flanks_scope"] = ("research_inside_site_classification_after_native_split_sweep"
            if require_flanks else "explicit_demo_inside_classification_uses_actual_entry_and_turn_witnesses; native_split_sweep_unchanged")
        if require_flanks and not flanks["observed"]:
            qualification = self._corridor_retreat_qualification or {}
            completed = any(e.get("type") == "skill_result" and e.get("skill") == "navigate"
                and e.get("status") == "SUCCEEDED" and e.get("job_id") == qualification.get("job_id")
                for e in self.events) and qualification.get("epoch") == self.epoch
            if not completed:
                return {"enabled": False, "reason": "ADVANCE_TO_OBSERVED_IN_CORRIDOR_WITHDRAWAL_SITE", "measurement": measure}
            wide = self.shared_map.clearance_region(self._measured["AB"]["pose"][:2],
                self.exploration_config["minimum_split_clearance_m"], now=self.time)
            measure["fallback_general_circle"] = wide
            if wide.get("status") != "clear":
                return {"enabled": False, "reason": "RETREATED_SPLIT_SITE_REQUIRES_ORIGINAL_OBSERVED_CLEARANCE", "measurement": measure}
        state = self._measured["AB"]
        if state.get("speed", 1.) > self.parameters["split_settle_speed"] or abs(state.get("yaw_rate", 1.)) > self.parameters["split_settle_yaw_rate"]:
            return {"enabled": False, "reason": "WAIT_FOR_MEASURED_STOP", "measurement": measure}
        return {"enabled": True, "reason": "OBSERVED_LONGITUDINAL_NATIVE_SPLIT_CLEAR",
            "command": {"skill": "split", "actor": "AB", "expected_epoch": self.epoch},
            "measurement": measure, "scope": "coaxial_native_withdrawal_only; general_circle_guard_unchanged",
            "site_preference": "inside_then_retreat"}

    def _corridor_motion_candidate(self, distance, purpose, target_pose=None, *, use_axis_projection=True):
        pose = self._measured["AB"]["pose"]
        axis = self._corridor_axis_reference
        if use_axis_projection and distance > 0 and target_pose is None and axis and axis["epoch"] == self.epoch:
            # Retain the observed wall axis, not the arrival controller's
            # tolerated actual yaw. All support is still re-audited below.
            anchor = axis["pose"]
            c, s = math.cos(anchor[2]), math.sin(anchor[2])
            side = -(pose[0]-anchor[0])*s+(pose[1]-anchor[1])*c
            target_pose = [pose[0]+distance*c+side*s, pose[1]+distance*s-side*c, anchor[2]]
        if target_pose is None:
            sweep = self._corridor_sweep(pose, distance=distance, shadow=self._corridor_shadow(pose))
        else:
            sweep = assess_pose_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
                self._corridor_envelopes["AB"], pose, target_pose, now=self.time,
                ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
                fixed_unknown_exemption=self._corridor_shadow(pose), static_observed_support=self.shared_map.config["static_observed_support"],
                carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
        target = sweep["end_pose"]
        support = getattr(self, "support_map", None)
        dx, dy = target[0]-pose[0], target[1]-pose[1]
        level = self._corridor_level_bounds(sweep.get("swept_bounds_xy"), pose[:2])
        sweep["declared_constant_support_height"] = level
        if not level and sweep["status"] != "blocked":
            sweep.update(status="unknown", reason="DIRECTIONAL_SWEEP_REQUIRES_DECLARED_LEVEL_SUPPORT")
        if sweep["status"] != "clear" or support is None or not level:
            return None, sweep
        identifier = "AB:observed_corridor:"+purpose+":"+str(self.shared_map.cell_key(target[:2]))
        if purpose == "observe_platform_alignment_support":
            identifier += ":yaw:"+str(round(target[2],3))
        row = {"id": identifier, "actor": "AB", "kind": "observed_corridor_straight", "purpose": purpose,
            "xy": target[:2], "yaw": target[2], "frontier_xy": target[:2], "cost": math.hypot(dx, dy), "score": 100.,
            "gain": 0, "epoch": self.epoch, "observed_at": self.time, "map_revision": self.shared_map.revision,
            "evidence_ids": sweep["evidence_ids"], "source": "actual_observed_continuous_rectangle_not_circular_Astar",
            "signed_distance_m": distance, "start_pose": list(pose), "sweep": sweep,
            "heading_reference": "observed_axis_projection_or_explicit_target" if use_axis_projection
                else "actual_body_X_at_offer_no_axis_coincidence_requirement"}
        self._candidate_records[identifier] = row
        self.graph["nodes"][identifier] = {"xy": target[:2], "yaw": target[2],
            "support_z": support.height_at(target[:2]), "source": row["source"]}
        return row, sweep

    def _corridor_public(self):
        pose = self._measured["AB"]["pose"]
        split = self._split_offer()
        result = {"status": "awaiting_entry" if not self._corridor_witnesses["entered"] else "registered_turn_constrained" if self._corridor_witnesses["turn_constrained"] else "observing_turn",
            "entered": bool(self._corridor_witnesses["entered"]), "split_preference": "inside_then_retreat",
            "split_offer": split, "advance_offer": {"enabled": False}, "retreat_offer": {"enabled": False},
            "witnesses": copy.deepcopy(self._corridor_witnesses), "map_revision": self.shared_map.revision,
            "turn_assessment": copy.deepcopy(self._corridor_witnesses["turn_constrained"]),
            "counterfactual": {"candidate_only": True, "execution_authorized": False,
                "status": "unverified", "reason": "AB_turn_blockage_does_not_prove_A_or_B_route_feasibility"},
            "scope": "registered_fixed_anchor_turn_and_nominal_envelopes_only; no_global_AB_impossibility_or_unique_optimum_claim"}
        margin = self.shared_map.config["peer_margin_m"]
        result["demo_scope"] = {"enabled": margin < .04 or not self.corridor_config["require_withdrawal_wall_flanks"]
                or not self.corridor_config["require_alignment_aabb_level_support"]
                or not self.corridor_config["native_tube_required"],
            "shared_navigation_scan_and_peer_margin_m": margin, "research_default_margin_m": .04,
            "split_module_extra_tracking_margin_m": margin,
            "native_tube_required": self.corridor_config["native_tube_required"],
            "research_default_native_tube_required": True,
            "native_tube_remains_recorded_as_diagnostic": True,
            "native_split_arrival_tolerances_and_separation_targets_unchanged": True,
            "require_withdrawal_wall_flanks": self.corridor_config["require_withdrawal_wall_flanks"],
            "research_default_require_withdrawal_wall_flanks": True,
            "require_alignment_aabb_level_support": self.corridor_config["require_alignment_aabb_level_support"],
            "research_default_require_alignment_aabb_level_support": True,
            "platform_alignment_actual_path_pose_sweeps_and_endpoint_turn_still_required": True,
            "support_prior_populates_map": False,
            "scope": "explicit_tracking_reserve_inside_site_extra_alignment_aabb_and_redundant_split_tube_configuration",
            "physical_body_dimensions_unknown_current_route_native_targets_actual_collision_unchanged": True,
            "actual_entered_and_registered_turn_witnesses_still_required": True}
        if self.mode != "COMBINED" or self.jobs:
            result["status"] = "waiting_for_owned_action"
            return result, []
        if self._corridor_waiting_alignment_view():
            result["observation_need"] = {"status":"pending_acquisition",
                "reason":"WAIT_FOR_ACTUAL_POST_TURN_SENSOR_FRAME",
                "required_action":"acquire_new_onboard_frame_before_reassessing_support",
                "observation_result_pending":True}
            return result, []
        if split.get("enabled") or split.get("reason") == "WAIT_FOR_MEASURED_STOP":
            return result, []
        # Retain an actually observed wide place as a fallback. This is not a
        # generated platform coordinate and does not authorize a reverse move.
        if not self._corridor_witnesses["entered"]:
            wide = self.shared_map.clearance_region(pose[:2], self.exploration_config["minimum_split_clearance_m"], now=self.time)
            if wide.get("status") == "clear":
                self._corridor_retreat_anchor = {"pose": list(pose), "time": self.time, "epoch": self.epoch,
                                                 "evidence_ids": list(wide.get("evidence_ids", []))}
            axis = self._corridor_observed_axis(pose)
            result["alignment_assessment"] = axis
            forward = {"mode": "actual_body_X", "measured_start_pose": list(pose),
                "axis_coincidence_required": False, "execution_authorized": False,
                "immediate_attempts": [], "alignment_needed_reason": None}
            result["forward_assessment"] = forward
            preview = None
            prefer_lateral_preparation = False
            if axis["status"] == "candidate":
                self._corridor_axis_reference = {"pose": list(axis["target_pose"]), "time": self.time,
                    "epoch": self.epoch, "evidence_ids": list(axis["evidence_ids"])}
                # An observed axis describes the entrance; matching it is not
                # itself a task. Check whether the CURRENT body heading fits
                # through the observed entrance before requesting alignment.
                entrance = axis["first_observed_wall_forward_m"]
                preview_distance = entrance+self._corridor_envelopes["AB"]["length_m"]/2
                preview = self._corridor_sweep(pose, distance=preview_distance,
                    shadow=self._corridor_shadow(pose))
                level = self._corridor_level_bounds(preview.get("swept_bounds_xy"), pose[:2])
                if not level and preview["status"] != "blocked":
                    preview.update(status="unknown", reason="DIRECTIONAL_SWEEP_REQUIRES_DECLARED_LEVEL_SUPPORT")
                forward.update(measured_entrance_forward_m=entrance,
                    entrance_preview_distance_m=preview_distance,
                    minimum_platform_alignment_preparation_distance_m=1.2,
                    preparation_distance_after_short_step_m=entrance-.4,
                    entrance_preview={key: copy.deepcopy(preview[key]) for key in
                        ("status", "reason", "unknown_or_stale_cells", "occupied_cells") if key in preview})
                forward["entrance_preview"].update(declared_constant_support_height=level,
                    missing_cells=copy.deepcopy(preview.get("missing_cells", [])[:4]),
                    evidence_ids=list(preview.get("evidence_ids", []))[-8:],
                    scope="observed_same_heading_entry_preview_only; not_a_long_move_permission")
                fit = self._corridor_projected_entrance_fit(pose, axis)
                forward["projected_entrance_fit"] = fit
                prefer_lateral_preparation = fit["status"] == "requires_lateral_preparation"
                distances = ((1.2, .8, .4) if preview["status"] == "clear" else
                             (.4,) if preview["status"] == "unknown" and entrance-.4 >= 1.2 else ())
                forward["alignment_needed_reason"] = (None if preview["status"] == "clear" else
                    "ACTUAL_BODY_HEADING_ENTRANCE_SWEEP_BLOCKED" if preview["status"] == "blocked" else
                    "ENTRANCE_SUPPORT_UNKNOWN_RETAIN_PLATFORM_PREPARATION_SPACE")
                if prefer_lateral_preparation:
                    distances = ()
                    forward["alignment_needed_reason"] = "PROJECTED_BODY_LATERAL_EXTENT_DOES_NOT_FIT_OBSERVED_ENTRANCE"
            else:
                # No unique entrance fit: permit only a short fully observed
                # body-X exploration step, without inventing an axis or width.
                distances = (.4,)
                forward["entrance_preview"] = {"status": "unknown", "reason": axis["reason"]}
            last_forward_check = None
            for distance in distances:
                row, check = self._corridor_motion_candidate(distance, "advance_on_current_heading",
                    use_axis_projection=False)
                last_forward_check = check
                forward["immediate_attempts"].append({"distance_m": distance,
                    **{key: check[key] for key in ("status", "reason", "unknown_or_stale_cells", "occupied_cells") if key in check}})
                if row:
                    result["advance_offer"] = {"enabled": True,
                        "command": {"skill": "navigate", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch},
                        "reason": "OBSERVED_CURRENT_BODY_HEADING_FORWARD_SWEEP_SUPPORTED"}
                    return result, [row]
            if axis["status"] != "candidate":
                preparation_row, preparation_check = self._corridor_single_pair_preparation(axis)
                result["local_portal_preparation"] = copy.deepcopy(preparation_check)
                if preparation_row:
                    result["advance_offer"] = {"enabled": True,
                        "command": {"skill": "navigate", "actor": "AB", "target": preparation_row["id"], "expected_epoch": self.epoch},
                        "reason": "PREPARE_BEFORE_UNIQUE_OBSERVED_GAP_MIDPOINT_WITHOUT_ASSUMING_AXIS"}
                    return result, [preparation_row]
            if axis["status"] == "candidate":
                if .025 < abs(axis["heading_correction_rad"]) <= .30:
                    row, sweep = self._corridor_motion_candidate(0., "align_heading_to_observed_axis", [*pose[:2], axis["target_pose"][2]])
                    if row:
                        result["advance_offer"] = {"enabled": True, "command": {"skill": "navigate", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch},
                            "reason": "OBSERVED_SMALL_HEADING_ALIGNMENT_SWEEP_SUPPORTED"}
                        return result, [row]
            if axis["status"] == "candidate" and (prefer_lateral_preparation or preview["status"] == "blocked"
                    or abs(axis["lateral_offset_m"]) > .05 or abs(axis["heading_correction_rad"]) > .04):
                row, sweep = self._corridor_platform_alignment(axis)
                axis["sweep_assessment"] = {k: copy.deepcopy(sweep[k]) for k in (
                    "status", "reason", "map_revision", "evidence_ids", "occupied_cells", "unknown_or_stale_cells",
                    "missing_cells", "first_blocked_pose", "envelope_status", "candidate_only", "execution_authorized") if k in sweep}
                if row:
                    result["advance_offer"] = {"enabled": True, "command": {"skill": "navigate", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch}, "reason": "ALIGN_ON_OBSERVED_WALL_AXIS_WITH_FULL_SUPPORTED_SWEEP"}
                    return result, [row]
                result["observation_need"] = {"status": sweep["status"], "reason": sweep["reason"],
                    "required_action": "observe_alignment_support_before_centering", "evidence_ids": sweep.get("evidence_ids", [])[-8:],
                    "unknown_or_stale_cells": sweep.get("unknown_or_stale_cells", 0), "occupied_cells": sweep.get("occupied_cells", 0),
                    "missing_cells": copy.deepcopy(sweep.get("missing_cells", [])[:8])}
                observation_row, observation_check = self._corridor_alignment_observation_candidate(axis,sweep)
                result["observation_need"]["registered_observation_turn_assessment"] = {
                    key:copy.deepcopy(observation_check[key]) for key in
                    ("status","reason","unknown_or_stale_cells","occupied_cells","evidence_ids") if key in observation_check}
                if observation_row:
                    command={"skill":"navigate","actor":"AB","target":observation_row["id"],"expected_epoch":self.epoch}
                    result["advance_offer"]={"enabled":True,"command":command,
                        "reason":"OBSERVED_RECTANGULAR_VIEW_CHANGE_FOR_MISSING_ALIGNMENT_SUPPORT"}
                    result["observation_need"].update(required_action="execute_registered_observation_turn_then_acquire_new_frames",
                        command=copy.deepcopy(command),observation_result_pending=True)
                    return result,[observation_row]
            reverse_row, reverse_check = self._corridor_preentry_reverse_candidate(pose)
            forward["preparation_recovery"] = reverse_check
            if reverse_row:
                command = {"skill": "navigate", "actor": "AB", "target": reverse_row["id"], "expected_epoch": self.epoch}
                result["retreat_offer"] = {"enabled": True, "command": command,
                    "reason": "RETRACE_ACTUAL_APPROACH_TO_RECOVER_PLATFORM_PREPARATION_SPACE"}
                result["advance_offer"] = copy.deepcopy(result["retreat_offer"])
                return result, [reverse_row]
            unmet = last_forward_check or preview or axis
            result.setdefault("observation_need", {"status": unmet.get("status", "unknown"),
                "reason": unmet.get("reason", "NO_SUPPORTED_CURRENT_HEADING_FORWARD_CANDIDATE"),
                "required_action": "observe_forward_support_or_platform_preparation_space",
                "missing_cells": copy.deepcopy(unmet.get("missing_cells", [])[:8]),
                "evidence_ids": list(unmet.get("evidence_ids", []))[-8:]})
            # Never fall through to an axis-projected diagonal endpoint that
            # would then be executed by the registered straight controller.
            return result, []
        if self._corridor_witnesses["turn_constrained"] and split.get("measurement", {}).get("status") == "blocked":
            # A small actual heading offset can obstruct the longer A/B
            # withdrawal sweeps even though AB itself fits. Prepare this
            # particular split in place before considering a retreat.
            axis = self._corridor_observed_axis(pose)
            target_yaw = axis.get("target_pose", [None, None, None])[2] if axis.get("status") == "candidate" else None
            axis_source = "current_observed_wall_axis"
            reference = self._corridor_axis_reference
            if target_yaw is None and reference and reference["epoch"] == self.epoch:
                # A corner opens one flank. Retain the actually observed
                # same-epoch static axis as a heading proposal; the current
                # complete rotation sweep and level support below still have
                # to admit that proposal before it becomes an executable offer.
                target_yaw = reference["pose"][2]
                axis_source = "same_epoch_observed_axis_rechecked_by_current_rotation_sweep"
            if target_yaw is not None:
                delta = _wrap(target_yaw-pose[2])
                if .01 < abs(delta) <= .30:
                    bounded_yaw = _wrap(pose[2]+_clip(delta, .20))
                    row, sweep = self._corridor_motion_candidate(0., "align_heading_to_observed_axis",
                        [*pose[:2], bounded_yaw], use_axis_projection=False)
                    result["onsite_split_preparation"] = {"source": axis_source,
                        "required_because": "ACTUAL_MODULE_WITHDRAWAL_SWEEP_BLOCKED",
                        "measured_start_yaw_rad": pose[2], "proposed_yaw_rad": bounded_yaw,
                        "same_xy": True, "split_must_be_reassessed_after_actual_motion": True,
                        "sweep_assessment": {k: copy.deepcopy(sweep[k]) for k in
                            ("status", "reason", "occupied_cells", "unknown_or_stale_cells",
                             "declared_constant_support_height", "evidence_ids") if k in sweep}}
                    if row:
                        result["advance_offer"] = {"enabled": True,
                            "command": {"skill": "navigate", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch},
                            "reason": "ONSITE_OBSERVED_AXIS_TURN_PREPARES_BLOCKED_MODULE_WITHDRAWAL"}
                        return result, [row]
            anchor = self._corridor_retreat_anchor
            if anchor and anchor["epoch"] == self.epoch:
                dx, dy = anchor["pose"][0]-pose[0], anchor["pose"][1]-pose[1]
                along, side = dx*math.cos(pose[2])+dy*math.sin(pose[2]), -dx*math.sin(pose[2])+dy*math.cos(pose[2])
                if along < -.05 and abs(side) < .04 and abs(_wrap(anchor["pose"][2]-pose[2])) < .05:
                    row, sweep = self._corridor_motion_candidate(along, "retreat_to_observed_wide_support", use_axis_projection=False)
                    if row:
                        self._corridor_retreat_qualification = {"time": self.time, "epoch": self.epoch,
                            "onsite_pose": list(pose), "onsite_split": copy.deepcopy(split),
                            "reverse_sweep": copy.deepcopy(sweep), "target": row["id"]}
                        result["retreat_offer"] = {"enabled": True, "command": {"skill": "navigate", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch}, "reason": "ONSITE_SPLIT_BLOCKED_AND_REVERSE_SWEEP_OBSERVED_CLEAR"}
                        return result, [row]
            result["observation_need"] = {"status": "unresolved", "reason": "ONSITE_SPLIT_BLOCKED_NO_VERIFIED_REVERSE_ROUTE"}
            return result, []
        needs_inside_site = split.get("reason") == "ADVANCE_TO_OBSERVED_IN_CORRIDOR_WITHDRAWAL_SITE"
        if self._corridor_witnesses["turn_constrained"] and not needs_inside_site:
            result["observation_need"] = {"status": "unknown", "reason": "SPLIT_WITHDRAWAL_REQUIRES_ADDITIONAL_ACTUAL_SUPPORT_OBSERVATIONS"}
            return result, []
        step = .15 if needs_inside_site else float(self.corridor_config.get("forward_step_m", .4))
        row, sweep = self._corridor_motion_candidate(step, "advance_and_observe", use_axis_projection=False)
        if row:
            result["advance_offer"] = {"enabled": True, "command": {"skill": "navigate", "actor": "AB", "target": row["id"], "expected_epoch": self.epoch}, "reason": "OBSERVED_STRAIGHT_AB_SWEEP_ON_LEVEL_SUPPORT"}
            return result, [row]
        result.setdefault("observation_need", {"status": sweep["status"], "reason": sweep["reason"],
            "required_action": "observe_forward_support", "evidence_ids": sweep["evidence_ids"][-8:],
            "unknown_or_stale_cells": sweep["unknown_or_stale_cells"], "occupied_cells": sweep["occupied_cells"],
            "missing_cells": copy.deepcopy(sweep["missing_cells"][:8])})
        return result, []

    def _observed_goal_plan(self, actor, candidate):
        if self._corridor_active() and candidate.get("kind") == "observed_corridor_straight":
            pose = self._measured["AB"]["pose"]
            if actor != "AB" or math.dist(pose[:2], candidate["start_pose"][:2]) > .04 or abs(_wrap(pose[2]-candidate["start_pose"][2])) > .05:
                return {"status": "unknown", "reason": "CORRIDOR_START_POSE_CHANGED"}
            sweep = assess_pose_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
                self._corridor_envelopes["AB"], pose, [*candidate["xy"], candidate["yaw"]], now=self.time,
                ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
                fixed_unknown_exemption=self._corridor_shadow(pose), static_observed_support=self.shared_map.config["static_observed_support"],
                carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
            return {**sweep, "path": [list(pose[:2]), list(candidate["xy"])], "cost": candidate["cost"], "route_source": candidate["source"]}
        return super()._observed_goal_plan(actor, candidate)

    def _goal_yaw(self, candidate):
        return candidate["yaw"] if candidate.get("kind") in ("observed_corridor_straight", "observed_corridor_platform_alignment") else super()._goal_yaw(candidate)

    def submit(self, command):
        if not self._corridor_active() or not isinstance(command, dict):
            return super().submit(command)
        skill = command.get("skill")
        if skill in ("navigate","split") and self._corridor_waiting_alignment_view():
            return self._reject(command,"WAIT_FOR_ACTUAL_POST_TURN_SENSOR_FRAME")
        row = self._candidate_records.get(command.get("target")) if skill == "navigate" else None
        if skill == "navigate" and (not row or row.get("kind") not in ("observed_corridor_straight", "observed_corridor_platform_alignment")):
            return self._reject(command, "CORRIDOR_REQUIRES_CURRENT_DIRECTIONAL_MOTION_OFFER")
        if (row and row.get("purpose", "").startswith("advance_")
                and self._corridor_witnesses["turn_constrained"] and self._split_offer().get("enabled")):
            return self._reject(command, "CURRENT_CORRIDOR_FEEDBACK_READY_FOR_ONSITE_SPLIT")
        if row and row.get("purpose") == "recover_platform_preparation_on_traversed_heading":
            state = self._measured["AB"]
            speed, yaw_rate = state.get("speed"), state.get("yaw_rate")
            if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in (speed, yaw_rate)) or speed > .02 or abs(yaw_rate) > .02):
                return self._reject(command, "WAIT_FOR_MEASURED_STOP_BEFORE_REVERSING_APPROACH")
        if skill == "observe":
            return self._reject(command, "UNVERIFIED_TURN_NOT_EXECUTABLE_USE_PERIODIC_ONBOARD_OBSERVATIONS")
        measured_start = list(self._measured["AB"]["pose"])
        result = super().submit(command)
        if result.get("accepted") and result.get("job_id") in self.jobs:
            job = self.jobs[result["job_id"]]
            if skill == "navigate":
                job["corridor_support_shadow"] = self._corridor_shadow(measured_start)
            if skill == "navigate" and row["kind"] == "observed_corridor_straight":
                job["corridor_motion"] = {"origin": measured_start, "target": [*row["xy"], row["yaw"]],
                    "shadow": self._corridor_shadow(measured_start), "purpose": row["purpose"]}
                if row["purpose"] == "retreat_to_observed_wide_support":
                    self._corridor_retreat_qualification["job_id"] = job["id"]
                    self._emit("corridor_retreat_started", job_id=job["id"],
                               qualification=copy.deepcopy(self._corridor_retreat_qualification))
            elif skill == "split":
                self.graph["nodes"]["observed_split_site"]["support_z"] = self.support_map.height_at(measured_start[:2])
                self._corridor_record("decision", job_id=job["id"], command=job["command"],
                    pose=measured_start, site="observed_corridor" if self._corridor_flanks(measured_start)["observed"] else "observed_retreat_site",
                    measurement=copy.deepcopy(self.split_clearance), fallback=copy.deepcopy(self._corridor_retreat_qualification))
        return result

    def _navigate(self, job, dt):
        motion = job.get("corridor_motion")
        if motion is None:
            return super()._navigate(job, dt)
        pose, state = self._measured["AB"]["pose"], self._measured["AB"]
        measured_velocity = state.get("linear_velocity")
        if (not isinstance(measured_velocity, (list, tuple)) or len(measured_velocity) < 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in (*measured_velocity[:2], state.get("speed"), state.get("yaw_rate")))
                or state["speed"] < 0):
            self._finish(job, "FAILED", "CORRIDOR_MEASURED_VELOCITY_REQUIRED")
            return [0., 0., 0.]
        origin, target = motion["origin"], motion["target"]
        length = math.dist(origin[:2], target[:2])
        c, s = ((target[0]-origin[0])/length, (target[1]-origin[1])/length) if length > 1e-6 else (math.cos(origin[2]), math.sin(origin[2]))
        side = -(pose[0]-origin[0])*s+(pose[1]-origin[1])*c
        yaw_error = _wrap(target[2]-pose[2])
        heading_alignment = motion["purpose"] in ("align_heading_to_observed_axis","observe_platform_alignment_support")
        if ((math.dist(pose[:2], origin[:2]) > .10 if heading_alignment else abs(side) > .04)
                or abs(yaw_error) > (.30 if heading_alignment else .10)):
            self._finish(job, "FAILED", "CORRIDOR_MEASURED_TRACKING_BOUND_EXCEEDED")
            return [0., 0., 0.]
        along = (target[0]-pose[0])*c+(target[1]-pose[1])*s
        # Test the actual remaining sweep, including the small measured yaw
        # correction. A stopped/unknown controller never invents free cells.
        sweep = assess_pose_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
            self._corridor_envelopes["AB"], pose, target, now=self.time,
            ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
            fixed_unknown_exemption=motion["shadow"], static_observed_support=self.shared_map.config["static_observed_support"],
            carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
        current = self._corridor_sweep(pose, turn=yaw_error, shadow=motion["shadow"])
        if sweep["status"] != "clear" or current["status"] != "clear":
            self._finish(job, "FAILED", "CORRIDOR_CONTINUOUS_OBSERVATION_GUARD")
            return [0., 0., 0.]
        endpoint_yaw_tolerance = .008 if heading_alignment else .035
        endpoint_yaw_rate_limit = .02 if heading_alignment else .1
        endpoint_checks = {"along": abs(along) <= .035, "cross_track": abs(side) <= .035,
            "yaw": abs(yaw_error) <= endpoint_yaw_tolerance, "speed": state["speed"] <= .07,
            "yaw_rate": abs(state["yaw_rate"]) <= endpoint_yaw_rate_limit}
        stopped = all(endpoint_checks.values())
        job["settled"] = job["settled"]+max(0., dt) if stopped else 0.
        endpoint_verification = {"source": "actual_registered_corridor_endpoint_and_continuous_dwell",
            "heading_alignment": heading_alignment, "purpose": motion["purpose"], "time": self.time,
            "measured_pose": list(pose), "target_pose": list(target),
            "along_error_m": along, "cross_track_error_m": side, "yaw_error_rad": yaw_error,
            "measured_speed_mps": state["speed"], "measured_yaw_rate_rad_s": state["yaw_rate"],
            "maximum_abs_along_error_m": .035, "maximum_abs_cross_track_error_m": .035,
            "maximum_abs_yaw_error_rad": endpoint_yaw_tolerance, "maximum_speed_mps": .07,
            "maximum_abs_yaw_rate_rad_s": endpoint_yaw_rate_limit,
            "required_continuous_dwell_s": .5, "continuous_dwell_s": job["settled"],
            "checks": endpoint_checks, "all_checks_pass": stopped}
        job["corridor_endpoint_verification"] = endpoint_verification
        if job["settled"] >= .5:
            self._emit("corridor_endpoint_verified", job_id=job["id"], actor="AB",
                verification=copy.deepcopy(endpoint_verification))
            self.robots["AB"]["node"] = job["command"]["target"]
            self._finish(job, "SUCCEEDED", "OBSERVED_CORRIDOR_STRAIGHT_ENDPOINT_VERIFIED")
            return [0., 0., 0.]
        limit = float(self.corridor_config.get("max_linear_speed_m_s", .12))
        velocity = self._station_velocity("AB", target, limit=limit)
        # Audit the exact finite body-twist arc used by this controller, with
        # braking lookahead. This check is independent of the old circular A*.
        velocity[0] = _clip(velocity[0], limit)
        # The live flat_lab experiment did not produce useful pure lateral
        # motion. Use forward/reverse with a bounded heading correction.
        velocity[1] = 0.
        cy, sy = math.cos(pose[2]), math.sin(pose[2])
        measured_twist = [cy*measured_velocity[0]+sy*measured_velocity[1],
                          -sy*measured_velocity[0]+cy*measured_velocity[1], state["yaw_rate"]]
        forward_feedback = corridor_forward_velocity_control(nominal_forward_mps=velocity[0],
            measured_forward_mps=measured_twist[0], command_limit_mps=limit,
            origin_pose=origin, target_pose=target, purpose=motion["purpose"], job_id=job["id"],
            epoch=self.epoch, generation=self.authority_generation, now=self.time, dt=dt,
            previous=motion.get("forward_velocity_control"))
        if not forward_feedback["valid"]:
            self._finish(job, "FAILED", forward_feedback["reason"])
            return [0., 0., 0.]
        velocity[0] = forward_feedback["command_forward_mps"]
        steering = target[2]
        if not heading_alignment and math.dist(pose[:2], target[:2]) > .06:
            desired = math.atan2(target[1]-pose[1], target[0]-pose[0])
            if motion["purpose"] == "retreat_to_observed_wide_support":
                desired = _wrap(desired+math.pi)
            steering = target[2]+_clip(_wrap(desired-target[2]), .08)
        error = _wrap(steering-pose[2])
        integral = _clip(motion.get("heading_integral", 0.)+error*max(0., min(dt, .05)), .5)
        motion["heading_integral"] = integral
        velocity[2] = _clip(2.*error+.8*integral-.25*state.get("yaw_rate", 0.), .40 if heading_alignment else .25)
        next_sweep = assess_twist_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
            self._corridor_envelopes["AB"], pose, velocity, max(.25, dt), now=self.time,
            ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
            fixed_unknown_exemption=motion["shadow"], static_observed_support=self.shared_map.config["static_observed_support"],
            carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
        if next_sweep["status"] != "clear":
            self._finish(job, "FAILED", "CORRIDOR_NEXT_TWIST_NOT_OBSERVED_CLEAR")
            return [0., 0., 0.]
        inertia = assess_twist_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
            self._corridor_envelopes["AB"], pose, measured_twist, max(.25, dt), now=self.time,
            ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
            fixed_unknown_exemption=motion["shadow"], static_observed_support=self.shared_map.config["static_observed_support"],
            carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
        if inertia["status"] != "clear":
            self._finish(job, "FAILED", "CORRIDOR_MEASURED_INERTIA_SWEEP_NOT_CLEAR")
            return [0., 0., 0.]
        # Commit only after the unchanged remaining/current, final-command and
        # measured-inertia swept-support guards all accept this actual tick.
        forward_feedback.update(execution_authorized=True,
            velocity_source="actual_measured_root_link_linear_velocity",
            remaining_sweep_status=sweep["status"], current_sweep_status=current["status"],
            next_command_sweep_status=next_sweep["status"], actual_inertia_sweep_status=inertia["status"],
            measured_pose=list(pose), measured_world_velocity_mps=list(measured_velocity),
            final_command=list(velocity), endpoint_verification=copy.deepcopy(endpoint_verification))
        motion["forward_velocity_control"] = forward_feedback
        # Existing standard navigation diagnostics already expose this field.
        job["navigation_hold_control"] = copy.deepcopy(forward_feedback)
        job.update(phase="following_observed_directional_corridor", progress=max(0., min(1., 1-abs(along)/max(job["initial_distance"], .01))))
        return velocity

    def _split(self, job, dt):
        if (self._corridor_active() and not job.get("separation_started")
                and self._pending_transition is None):
            measurement = self._corridor_split_measurement()
            if measurement["status"] != "clear":
                self._finish(job, "FAILED", "CORRIDOR_SPLIT_ADMISSION_NO_LONGER_OBSERVED_CLEAR")
                return {"AB": [0., 0., 0.]}
        return super()._split(job, dt)

    def observe(self):
        obs = super().observe()
        if not self._corridor_active():
            return obs
        public, rows = self._corridor_public()
        obs["exploration"]["candidates"]["AB"] = copy.deepcopy(rows)
        obs["exploration"]["scan_available"]["AB"] = False
        obs["exploration"]["scan_actions"]["AB"].update(enabled=False, reason="REGISTERED_TURN_REQUIRES_DIRECTIONAL_SWEEP_CHECK")
        obs["research_protocol"]["corridor"] = copy.deepcopy(public)
        obs["flexible_topology"]["research_protocol"]["corridor"] = copy.deepcopy(public)
        for role, view in obs.get("perception", {}).get("roles", {}).items():
            view["flexible_topology"]["research_protocol"]["corridor"] = copy.deepcopy(public)
            if role in ("A", "B"):
                continue
            view["exploration"]["candidates"]["AB"] = copy.deepcopy(rows)
            view["exploration"]["scan_actions"]["AB"].update(enabled=False, reason="REGISTERED_TURN_REQUIRES_DIRECTIONAL_SWEEP_CHECK")
            graph = view["graph"]
            source = self.robots["AB"]["node"]
            graph["nodes"][source] = copy.deepcopy(self.graph["nodes"][source])
            for row in rows:
                graph["nodes"][row["id"]] = copy.deepcopy(self.graph["nodes"][row["id"]])
                graph["edges"].append({"a": source, "b": row["id"], "length": row["cost"],
                    "requires": "COMBINED", "blocked": False, "status": "observed_clear", "source": row["source"],
                    "evidence_ids": row["evidence_ids"], "epoch": self.epoch, "observed_at": self.time})
        obs["graph"] = copy.deepcopy(obs["perception"]["roles"]["coordinator"]["graph"])
        return obs

    snapshot = observe

    def _corridor_waiting_alignment_view(self):
        pending=getattr(self,"_corridor_alignment_view_wait",None)
        if pending is None:
            return False
        if pending["epoch"]!=self.epoch:
            self._corridor_alignment_view_wait=None
            return False
        heartbeat=self.shared_map._carrier_heartbeat("AB",self.time)
        if (heartbeat.get("fresh") and heartbeat.get("epoch")==self.epoch
                and heartbeat.get("time") is not None and heartbeat["time"]>pending["completed_at"]
                and heartbeat.get("evidence_id")!=pending["previous_evidence_id"]):
            self._corridor_alignment_view_wait=None
            return False
        self._capture_requests.add("AB")
        return True

    def _ab_stationary_velocity(self, job, dt):
        velocity = super()._ab_stationary_velocity(job, dt)
        hold = job.get("corridor_completed_heading_hold")
        control = job.get("scan_fixed_anchor_control", {})
        if (not hold or not job.get("scan_idle_stop") or not control.get("valid")
                or not self._corridor_active() or control["measured_drift_m"] > .04):
            return velocity
        state = self._measured["AB"]
        error = _wrap(job["stationary_pose"][2]-state["pose"][2])
        previous = hold["integral"]
        elapsed = 0. if hold.get("updated_at") == self.time else max(0., min(dt, .05))
        proposed = _clip(previous+error*elapsed, .5)
        # A narrow corridor can reject the generic full-circle scan disk even
        # though this completed, same-site small heading hold fits its real
        # registered rectangle. Keep the original drift tuning and base XY
        # braking; admit yaw only through the command/actual rectangle sweeps
        # below. The scan disk must not zero this separate hold's yaw scale.
        scale = max(0., min(1., (.03-control["predicted_drift_for_yaw_tuning_m"])/.02))
        unbounded = scale*(2.*error+.8*proposed)-.25*state["yaw_rate"]
        if abs(unbounded) > .40 and unbounded*error > 0.:
            proposed = previous
        command = list(velocity)
        command[2] = _clip(scale*(2.*error+.8*proposed)-.25*state["yaw_rate"], .40)
        measured_velocity = state["linear_velocity"]
        c, s = math.cos(state["pose"][2]), math.sin(state["pose"][2])
        actual_twist = [c*measured_velocity[0]+s*measured_velocity[1],
            -s*measured_velocity[0]+c*measured_velocity[1], state["yaw_rate"]]
        reports = [assess_twist_sweep(self.shared_map.shared_grid, self.shared_map.resolution,
            self._corridor_envelopes["AB"], state["pose"], twist, max(.25, dt), now=self.time,
            ttl=self.shared_map.config["ttl"], map_revision=self.shared_map.revision,
            fixed_unknown_exemption=self._corridor_shadow(state["pose"]),
            static_observed_support=self.shared_map.config["static_observed_support"],
            carrier_heartbeat=self.shared_map._carrier_heartbeat("AB", self.time), epoch=self.epoch)
            for twist in (command, actual_twist)]
        clear = all(report["status"] == "clear" and
            self._corridor_level_bounds(report.get("swept_bounds_xy"), state["pose"][:2]) for report in reports)
        control["completed_corridor_heading_hold"] = {"source_job_id": hold["source_job_id"],
            "target_yaw_rad": job["stationary_pose"][2], "actual_error_rad": error,
            "integral": proposed if clear else previous, "next_and_actual_twist_clear": clear,
            "yaw_scale": scale, "measured_drift_m": control["measured_drift_m"],
            "admission_source": "current_registered_rectangle_sweeps_for_same_completed_heading_site",
            "base_scan_position_reference_allowed": control.get("position_reference_allowed"),
            "xy_control": "unchanged_base_station_keep_or_measured_braking",
            "scope": "same_successful_heading_site_epoch_generation_idle_only"}
        if clear:
            hold.update(integral=proposed, updated_at=self.time)
            control["command"] = list(command)
            return command
        return velocity

    def _finish(self, job, status, reason):
        motion = job.get("corridor_motion")
        if (status == "SUCCEEDED" and motion and motion.get("purpose") == "advance_on_current_heading"
                and not self._corridor_witnesses["entered"]):
            self._corridor_preentry_forward_history.append({"origin": list(motion["origin"]),
                "measured_finish_pose": list(self._measured["AB"]["pose"]), "time": self.time,
                "epoch": self.epoch, "job_id": job["id"]})
            self._corridor_preentry_forward_history = self._corridor_preentry_forward_history[-16:]
        if motion is not None:
            motion.pop("forward_velocity_control", None)
            if job.get("navigation_hold_control", {}).get("source", "").startswith("registered_AB_corridor_"):
                job["navigation_hold_control"].update(terminal=True, integral_state_discarded=True,
                    integral_reset_reason="JOB_"+status)
        refresh_shadow = (status == "SUCCEEDED" and job.get("skill") == "navigate"
                          and job.get("actor") == "AB" and job.get("corridor_support_shadow") is not None)
        result = super()._finish(job, status, reason)
        if status == "SUCCEEDED" and motion:
            stop = getattr(self, "_scan_stop_holds", {}).get("AB")
            if stop and stop.get("source_navigation_job") == job["id"]:
                # Preserve each completed corridor heading contract and its already
                # learned neutral across API latency; a new skill/site/epoch
                # replaces this stop through the existing lifecycle.
                stop["stationary_pose"][2] = motion["target"][2]
                stop["corridor_completed_heading_hold"] = {"source_job_id": job["id"],
                    "integral": _clip(motion.get("heading_integral", 0.), .5), "updated_at": self.time}
        if (refresh_shadow and job.get("corridor_motion",{}).get("purpose")=="observe_platform_alignment_support"):
            heartbeat=self.shared_map._carrier_heartbeat("AB",self.time)
            self._corridor_alignment_view_wait={"epoch":self.epoch,"completed_at":self.time,
                "previous_evidence_id":heartbeat.get("evidence_id")}
            self._capture_requests.add("AB")
        if refresh_shadow:
            # Consecutive admitted segments share the SAME initial body mask.
            # Rebasing it at each endpoint loses the original rear-edge cells
            # that the continuous padded sweep still touches, and can reject
            # even reversing an actually completed segment at fraction zero.
            # Keep that fixed mask until the morphology epoch changes. It
            # neither expands with travel nor marks any map cell observed;
            # all newly entered cells and positive occupancy stay checked.
            self._corridor_cache = None
        return result

    def metrics(self):
        result = super().metrics()
        if self._corridor_enabled:
            result["research_protocol"]["corridor_witnesses"] = copy.deepcopy(self._corridor_witnesses)
            result["research_protocol"]["registered_turn_constraint_only"] = True
        return result
