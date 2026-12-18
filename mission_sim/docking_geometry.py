"""Measured D1h mating geometry, derived from this project's URDF/STL assets.

The latch's coarse collision boxes enclose an interlocking mechanism. Their
first contact is 72 mm before the visible housings meet, so those boxes cannot
define docking success. The mating datum is the actual base housing mesh end
face; the original collision envelope is retained as a separate diagnostic.
All lengths are metres; quaternions are normalized ``w, x, y, z``.
"""

from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


def _vec(text: str) -> tuple[float, float, float]:
    values = tuple(float(v) for v in text.split())
    if len(values) != 3 or not all(math.isfinite(v) for v in values):
        raise ValueError(f"Invalid URDF vector: {text!r}")
    return values


def _stl_bounds(path: Path) -> dict:
    """Read the binary source STL, without renderer/physics dependencies."""
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * count or not count:
        raise ValueError(f"Expected a nonempty binary source STL: {path}")
    low, high = [math.inf] * 3, [-math.inf] * 3
    for triangle in range(count):
        for vertex in range(3):
            xyz = struct.unpack_from("<3f", data, 84 + triangle * 50 + 12 + vertex * 12)
            if not all(math.isfinite(v) for v in xyz):
                raise ValueError(f"Nonfinite source STL vertex: {path}")
            for axis, value in enumerate(xyz):
                low[axis], high[axis] = min(low[axis], value), max(high[axis], value)
    return {"source": str(path.resolve()), "min": low, "max": high}


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _mul(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return (w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
            w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v)


def _conjugate(q):
    return (q[0], -q[1], -q[2], -q[3])


def _normalize(q):
    values = tuple(float(v) for v in q)
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError("Docking quaternion must contain four finite values")
    length = math.sqrt(sum(v*v for v in values))
    if length < 1e-12:
        raise ValueError("Docking quaternion has zero norm")
    return tuple(v / length for v in values)


def _rotate(q, v):
    return _mul(_mul(q, (0., *v)), _conjugate(q))[1:]


def _from_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return (cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
            cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy)


def _rpy(q):
    w, x, y, z = q
    return (math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
            math.asin(max(-1., min(1., 2*(w*y-z*x)))),
            math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def _state_pose(state):
    pose = state.get("pose", [state.get("x", 0.), state.get("y", 0.), state.get("yaw", 0.)])
    position = (float(pose[0]), float(pose[1]), float(state.get("z", 0.)))
    if not all(math.isfinite(v) for v in position):
        raise ValueError("Docking position must be finite")
    q = state.get("quaternion_wxyz")
    if q is None:
        q = _from_rpy(float(state.get("roll", 0.)), float(state.get("pitch", 0.)), float(pose[2]))
    return position, _normalize(q)


def _average_quaternion(a, b):
    sign = 1 if sum(x*y for x, y in zip(a, b)) >= 0 else -1
    return _normalize(tuple(x+sign*y for x, y in zip(a, b)))


class D1DockingGeometry:
    """Read source geometry once, then transform measured mating faces.

    A is the front half and B the rear half. Their body headings agree when
    docking; their URDF docking frames face in opposite directions. The face
    positions are transformed with full root attitude, including body pitch.
    """

    def __init__(self, project_root: str | Path | None = None):
        root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
        asset_root = root / "source/ddt_lab/data/robots"
        self.sources = {
            "A": str(asset_root / "d1h_front/urdf/robot.urdf"),
            "B": str(asset_root / "d1h_rear/urdf/robot.urdf"),
            "AB": str(asset_root / "d1/urdf/robot.urdf"),
        }
        self.port_offsets = {}
        self.port_quaternions = {}
        self.surface_offsets = {}
        self.coarse_surface_offsets = {}
        self.surface_normals = {}
        self.collision_boxes = {}
        self.housing_mesh_bounds = {}
        self.combined_offsets = {}
        for actor, prefix in (("A", "F"), ("B", "R")):
            tree = ET.parse(self.sources[actor]).getroot()
            joint = tree.find(f"joint[@name='{prefix}_docking_joint']")
            origin = joint.find("origin")
            offset = _vec(origin.get("xyz", "0 0 0"))
            orientation = _from_rpy(*_vec(origin.get("rpy", "0 0 0")))
            collision = tree.find(f"link[@name='{prefix}_docking_link']/collision")
            box = collision.find("geometry/box")
            collision_origin = collision.find("origin")
            if box is None or any(abs(v) > 1e-10 for v in _vec(collision_origin.get("rpy", "0 0 0"))):
                raise ValueError("Docking geometry expects the source axis-aligned collision box")
            center = _vec(collision_origin.get("xyz", "0 0 0"))
            size = _vec(box.get("size"))
            face = (center[0]-size[0]/2, center[1], center[2])
            self.port_offsets[actor] = offset
            self.port_quaternions[actor] = orientation
            self.coarse_surface_offsets[actor] = _add(offset, _rotate(orientation, face))
            visual = tree.find(f"link[@name='{prefix}_base_link']/visual")
            visual_origin = visual.find("origin")
            if any(abs(v) > 1e-10 for v in _vec(visual_origin.get("rpy", "0 0 0"))):
                raise ValueError("Housing datum expects the source axis-aligned visual mesh")
            mesh = visual.find("geometry/mesh")
            if mesh is None or mesh.get("scale", "1 1 1") != "1 1 1":
                raise ValueError("Housing datum expects the original unscaled source mesh")
            bounds = _stl_bounds(Path(self.sources[actor]).parent / mesh.get("filename"))
            self.housing_mesh_bounds[actor] = bounds
            # Rear base_link.STL is already the rear asset's body frame; only
            # its docking link is rotated by pi. Measure its +x housing face.
            housing_x = bounds["min" if actor == "A" else "max"][0]
            self.surface_offsets[actor] = _add(_vec(visual_origin.get("xyz", "0 0 0")), (housing_x, 0., 0.))
            self.surface_normals[actor] = _rotate(orientation, (-1., 0., 0.))
            self.collision_boxes[actor] = {"center": center, "size": size}
        combined = ET.parse(self.sources["AB"]).getroot()
        for actor, prefix in (("A", "F"), ("B", "R")):
            origin = combined.find(f"joint[@name='{prefix}_base_joint']/origin")
            if any(abs(v) > 1e-10 for v in _vec(origin.get("rpy", "0 0 0"))):
                raise ValueError("Combined D1 base transforms must share the root orientation")
            self.combined_offsets[actor] = _vec(origin.get("xyz", "0 0 0"))
        # The rear URDF stores pi as 3.14159. Preserve that actual orientation,
        # but its sub-micrometre sine component is not a lateral docking goal.
        self.contact_root_distance = self.surface_offsets["B"][0] - self.surface_offsets["A"][0]
        self.coarse_contact_root_distance = self.coarse_surface_offsets["B"][0] - self.coarse_surface_offsets["A"][0]
        self.interface_root_distance = self.port_offsets["B"][0] - self.port_offsets["A"][0]
        self.collision_surface_gap = self.coarse_contact_root_distance - self.interface_root_distance
        self.combined_root_distance = self.combined_offsets["A"][0] - self.combined_offsets["B"][0]
        self.target_root_separation = self.contact_root_distance + .002
        if not (0 < self.contact_root_distance <= self.combined_root_distance < self.coarse_contact_root_distance < .6):
            raise ValueError("Unexpected D1 docking dimensions; review the changed robot assets")

    def measure(self, states: dict) -> dict:
        """Return signed separations in the mean body frame and attitude error.

        Positive surface_gap means separated visible housing end faces. Negative
        means overlap along their common docking axis; a success guard should
        reject excessive overlap as well as excessive separation. Facing error
        measures departure from counter-facing *port normals*, in radians.
        """
        pa, qa = _state_pose(states["A"])
        pb, qb = _state_pose(states["B"])
        frame = _average_quaternion(qa, qb)
        ports, surfaces, coarse_surfaces, normals, centers, extents = {}, {}, {}, {}, {}, {}
        for actor, p, q in (("A", pa, qa), ("B", pb, qb)):
            ports[actor] = _add(p, _rotate(q, self.port_offsets[actor]))
            surfaces[actor] = _add(p, _rotate(q, self.surface_offsets[actor]))
            coarse_surfaces[actor] = _add(p, _rotate(q, self.coarse_surface_offsets[actor]))
            normals[actor] = _rotate(q, self.surface_normals[actor])
            box = self.collision_boxes[actor]
            box_q = _mul(q, self.port_quaternions[actor])
            centers[actor] = _add(ports[actor], _rotate(box_q, box["center"]))
            # Exact extrema of all eight box corners projected on the mean
            # mating axis. A centre-face gap alone misses protruding corners
            # when the two halves have different yaw/pitch during separation.
            relative_q = _mul(_conjugate(frame), box_q)
            extents[actor] = sum(
                .5 * size * abs(_rotate(relative_q, axis)[0])
                for size, axis in zip(box["size"], ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))))
        port_delta = _rotate(_conjugate(frame), _sub(ports["A"], ports["B"]))
        face_delta = _rotate(_conjugate(frame), _sub(surfaces["A"], surfaces["B"]))
        coarse_delta = _rotate(_conjugate(frame), _sub(coarse_surfaces["A"], coarse_surfaces["B"]))
        collision_clearance = (_rotate(_conjugate(frame), _sub(centers["A"], centers["B"]))[0]
                               - extents["A"] - extents["B"])
        roll, pitch, yaw = _rpy(_mul(_conjugate(qa), qb))
        facing_dot = -sum(a*b for a, b in zip(normals["A"], normals["B"]))
        fitted = self.split_poses_from_combined(self.combined_pose(states))
        handoff_errors = {actor: math.dist(_state_pose(states[actor])[0], _state_pose(fitted[actor])[0])
                          for actor in ("A", "B")}
        orientation_errors = {
            actor: 2 * math.acos(min(1., abs(sum(a*b for a, b in zip(
                _state_pose(states[actor])[1], _state_pose(fitted[actor])[1])))))
            for actor in ("A", "B")}
        return {
            "root_distance": math.dist(pa, pb),
            "axial_gap": port_delta[0], "surface_gap": face_delta[0],
            "visible_shell_gap": face_delta[0], "coarse_surface_gap": coarse_delta[0],
            "collision_clearance": collision_clearance,
            "lateral_error": face_delta[1], "vertical_error": face_delta[2],
            "yaw_error": yaw, "roll_error": roll, "pitch_error": pitch,
            "facing_error": math.acos(max(-1., min(1., facing_dot))),
            "port_positions": {k: list(v) for k, v in ports.items()},
            "surface_positions": {k: list(v) for k, v in surfaces.items()},
            "coarse_surface_positions": {k: list(v) for k, v in coarse_surfaces.items()},
            "handoff_position_errors_m": handoff_errors,
            "handoff_position_error": max(handoff_errors.values()),
            "handoff_orientation_errors_rad": orientation_errors,
            "handoff_orientation_error": max(orientation_errors.values()),
            "contact_root_distance": self.contact_root_distance,
            "coarse_contact_root_distance": self.coarse_contact_root_distance,
            "combined_root_distance": self.combined_root_distance,
        }

    def target_pose_for_b(self, a_state: dict, surface_gap: float = .002) -> list[float]:
        """Planar B target behind actual A, allowing a small positive gap."""
        position, q = _state_pose(a_state)
        target = _add(position, _rotate(q, (-(self.contact_root_distance+surface_gap), 0., 0.)))
        return [target[0], target[1], _rpy(q)[2]]

    def combined_pose(self, states: dict) -> dict:
        """Register the native rigid half-root pair to the two measured roots.

        The longitudinal axis must follow the measured root-to-root chord.
        Averaging body attitudes first can move both roots several millimetres
        even when their separation already matches the native 375 mm assembly.
        The shortest rotation from the mean attitude to that chord preserves
        its roll as closely as possible. Independent handoff position AND
        orientation gates still reject a physically incompatible registration.
        """
        pa, qa = _state_pose(states["A"])
        pb, qb = _state_pose(states["B"])
        position = tuple((a+b)/2 for a, b in zip(pa, pb))
        q = _average_quaternion(qa, qb)
        chord = _sub(pa, pb)
        length = math.sqrt(sum(v*v for v in chord))
        if length > 1e-9:
            axis = _rotate(q, (1., 0., 0.))
            target = tuple(v/length for v in chord)
            dot = max(-1., min(1., sum(a*b for a, b in zip(axis, target))))
            cross = (axis[1]*target[2]-axis[2]*target[1],
                     axis[2]*target[0]-axis[0]*target[2],
                     axis[0]*target[1]-axis[1]*target[0])
            correction = ((0., *_rotate(q, (0., 0., 1.))) if dot < -1.+1e-10
                          else _normalize((1.+dot, *cross)))
            q = _normalize(_mul(correction, q))
        roll, pitch, yaw = _rpy(q)
        return {"pose": [position[0], position[1], yaw], "z": position[2],
                "roll": roll, "pitch": pitch, "quaternion_wxyz": list(q)}

    def split_poses_from_combined(self, ab_state: dict) -> dict:
        """Recover the two half roots at their current assembled locations.

        The original fixed transforms place the halves in the measured D1
        frame. No station coordinates, default height or separation clearance
        are added here. The resulting roots are still only 0.375 m apart;
        locomotion must create the subsequent separation.

        Input/output linear velocities refer to the *root-link origin*, in
        world coordinates (not the centre of mass). The simulator adapter must
        convert its velocity convention if necessary. Each half inherits the
        rigid assembly velocity v + omega cross rotated_offset.
        """
        position, q = _state_pose(ab_state)
        velocities = {}
        for key in ("linear_velocity", "angular_velocity"):
            values = tuple(float(v) for v in ab_state.get(key, (0., 0., 0.)))
            if len(values) != 3 or not all(math.isfinite(v) for v in values):
                raise ValueError(f"Combined {key} must contain three finite world-frame values")
            velocities[key] = values
        linear, angular = velocities["linear_velocity"], velocities["angular_velocity"]
        wx, wy, wz = angular
        roll, pitch, yaw = _rpy(q)
        result = {}
        for actor in ("A", "B"):
            offset = _rotate(q, self.combined_offsets[actor])
            x, y, z = _add(position, offset)
            rx, ry, rz = offset
            rotational_velocity = (wy*rz-wz*ry, wz*rx-wx*rz, wx*ry-wy*rx)
            result[actor] = {
                "pose": [x, y, yaw], "z": z, "roll": roll, "pitch": pitch,
                "quaternion_wxyz": list(q),
                "linear_velocity": list(_add(linear, rotational_velocity)),
                "angular_velocity": list(angular),
            }
        return result

    def as_dict(self) -> dict:
        return {"source": "source STL visible housing end faces and URDF installed half frames",
                "sources": self.sources, "port_offsets": self.port_offsets,
                "port_quaternions_wxyz": self.port_quaternions,
                "surface_offsets": self.surface_offsets,
                "coarse_surface_offsets": self.coarse_surface_offsets,
                "housing_mesh_bounds": self.housing_mesh_bounds,
                "collision_boxes": self.collision_boxes,
                "combined_offsets": self.combined_offsets,
                "contact_root_distance": self.contact_root_distance,
                "coarse_contact_root_distance": self.coarse_contact_root_distance,
                "interface_root_distance": self.interface_root_distance,
                "collision_surface_gap": self.collision_surface_gap,
                "target_root_separation": self.target_root_separation,
                "combined_root_distance": self.combined_root_distance}


@lru_cache(maxsize=1)
def load_docking_geometry() -> D1DockingGeometry:
    return D1DockingGeometry()


def project_terminal_dock_commands(*, poses, commands, drive_bias,
                                   minimum_distance_m, horizon_s=.5):
    """Project a terminal proposal into the existing frozen-bias guard model.

    ``poses`` maps A/B to [x, y, z, yaw]; ``commands`` maps A/B to [vx, 0, wz].
    The caller must bind the original dock authorization, coherence predicate,
    minimum distance and prediction horizon. This pure function does not grant
    any of them. The original separation guard remains the final authority.

    Both effective forwards (vx+bias) are scaled by one alpha in [0,1]; yaw is
    unchanged. Alpha=0 is the model's zero effective translation, not an actual
    measured stop. The whole predicted relative line prefix, including a
    possible pass-through collision before a safe endpoint, must satisfy the
    unchanged minimum. This certifies only that original constant-velocity
    model, not actual braking, rotating bodies, contact or learned-policy motion.

    Invalid inputs or an unsafe starting distance return no projected command;
    they cannot be repaired by declaring a zero actuator command safe.
    """
    result = {"valid": False, "candidate_only": True, "execution_authorized": False,
              "proposed_commands": None, "projected_commands": None,
              "scale": None, "limited": None, "start_safe": False,
              "closed_predicate": False, "prefix_safe": False,
              "model": "original_frozen_bias_effective_forward_constant_velocity_prefix",
              "actual_stop_certified": False,
              "caller_must_bind_original_authorization_coherence_threshold_and_horizon": True}

    def number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

    def vector(value, size):
        return isinstance(value, (list, tuple)) and len(value) == size and all(number(v) for v in value)

    if (not all(isinstance(x, dict) and set(x) == {"A", "B"} for x in (poses, commands, drive_bias))
            or not number(minimum_distance_m) or minimum_distance_m <= 0
            or not number(horizon_s) or horizon_s <= 0
            or not all(vector(poses[a], 4) and vector(commands[a], 3)
                       and commands[a][1] == 0 and number(drive_bias[a]) for a in ("A", "B"))):
        result["reason"] = "TERMINAL_PROJECTION_REQUIRES_FINITE_XYZYAW_AND_ZERO_LATERAL_COMMANDS"
        return result
    proposed = {a: list(commands[a]) for a in ("A", "B")}
    effective = {a: commands[a][0]+drive_bias[a] for a in ("A", "B")}
    relative = [poses["B"][i]-poses["A"][i] for i in range(3)]
    displacement = {a: [horizon_s*effective[a]*math.cos(poses[a][3]),
                         horizon_s*effective[a]*math.sin(poses[a][3]), 0.] for a in ("A", "B")}
    delta = [displacement["B"][i]-displacement["A"][i] for i in range(3)]
    if not all(number(v) for v in list(effective.values())+relative+delta):
        result["reason"] = "TERMINAL_PROJECTION_NUMERICAL_RANGE_INVALID"
        return result

    def prefix_metrics(scale, motion):
        try:
            length2 = math.fsum(v*v for v in motion)
            dot = math.fsum(relative[i]*motion[i] for i in range(3))
            if not math.isfinite(length2) or not math.isfinite(dot):
                return None
            fraction = max(0., min(scale, -dot/length2)) if length2 > 0 else 0.
            closest = math.hypot(*(relative[i]+fraction*motion[i] for i in range(3)))
            endpoint = math.hypot(*(relative[i]+scale*motion[i] for i in range(3)))
            if not math.isfinite(closest) or not math.isfinite(endpoint):
                return None
            return {"prefix_min_distance_m": closest, "closest_prefix_fraction": fraction,
                    "endpoint_distance_m": endpoint}
        except (OverflowError, ValueError):
            return None

    start_distance = math.hypot(*relative)
    original_metrics = prefix_metrics(1., delta)
    if not number(start_distance) or original_metrics is None:
        result["reason"] = "TERMINAL_PROJECTION_NUMERICAL_RANGE_INVALID"
        return result
    result.update(start_distance_m=start_distance, start_safe=start_distance >= minimum_distance_m,
                  minimum_distance_m=minimum_distance_m, horizon_s=horizon_s,
                  proposed_commands=proposed, proposed_effective_forward_mps=dict(effective),
                  proposed_prefix_min_distance_m=original_metrics["prefix_min_distance_m"],
                  proposed_endpoint_distance_m=original_metrics["endpoint_distance_m"])
    if not result["start_safe"]:
        result["reason"] = "CURRENT_DISTANCE_ALREADY_VIOLATES_ORIGINAL_GUARD"
        return result
    scale = 1.
    if original_metrics["prefix_min_distance_m"] < minimum_distance_m:
        low, high = 0., 1.
        # Prefix feasibility is monotone in alpha, unlike endpoint distance.
        for _ in range(32):
            middle = (low+high)/2
            metrics = prefix_metrics(middle, delta)
            if metrics is None:
                result["reason"] = "TERMINAL_PROJECTION_NUMERICAL_RANGE_INVALID"
                return result
            if metrics["prefix_min_distance_m"] >= minimum_distance_m:
                low = middle
            else:
                high = middle
        scale = low

    projected = None
    projected_effective = None
    final_metrics = None
    for _ in range(9):
        projected = (proposed if scale == 1. else
                     {a: [scale*effective[a]-drive_bias[a], 0., commands[a][2]] for a in ("A", "B")})
        projected_effective = (dict(effective) if scale == 1. else
                               {a: projected[a][0]+drive_bias[a] for a in ("A", "B")})
        actual_delta = [horizon_s*(projected_effective["B"]*math.cos(poses["B"][3])
                                   -projected_effective["A"]*math.cos(poses["A"][3])),
                        horizon_s*(projected_effective["B"]*math.sin(poses["B"][3])
                                   -projected_effective["A"]*math.sin(poses["A"][3])), 0.]
        final_metrics = prefix_metrics(1., actual_delta)
        if final_metrics is not None and final_metrics["prefix_min_distance_m"] >= minimum_distance_m:
            break
        scale = math.nextafter(scale, 0.)
    else:
        result["reason"] = "TERMINAL_PROJECTION_ROUNDING_COULD_NOT_VERIFY_PREFIX"
        return result
    relative_axis = effective["B"]*math.cos(poses["B"][3]-poses["A"][3])-effective["A"]
    projected_axis = (projected_effective["B"]*math.cos(poses["B"][3]-poses["A"][3])
                      -projected_effective["A"])
    result.update(valid=True, reason="ORIGINAL_GUARD_MODEL_PREFIX_PROJECTED" if scale < 1. else
                  "ORIGINAL_GUARD_MODEL_PREFIX_ALREADY_CLEAR", projected_commands=projected,
                  projected_effective_forward_mps=projected_effective, scale=scale, limited=scale < 1.,
                  closed_predicate=True, prefix_safe=True, endpoint_safe=True,
                  **final_metrics, binary_iterations=32 if scale < 1. else 0,
                  scale_accuracy_interval=2.**-32 if scale < 1. else 0.,
                  proposed_relative_axis_closing_mps=relative_axis,
                  projected_relative_axis_closing_mps=projected_axis,
                  limited_positive_closing=scale < 1. and relative_axis > projected_axis)
    return result
