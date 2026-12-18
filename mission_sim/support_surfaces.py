"""Explicit 2.5-D support priors for surveyed, non-overlapping test fixtures.

This module consumes declared support geometry only, never scene objects or
sensor truth. A prior height does not prove that a surface was seen, is free of
obstacles, or supports a locomotion policy. Vertically stacked floors and holes
are intentionally unsupported; outside the declared fixtures is the old plane.
"""
from __future__ import annotations

import copy
import math

from .stair_geometry import staircase_geometry, stair_surface_height


SOURCE = "surveyed_test_fixture"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class SupportSurfaceMap:
    def __init__(self, surfaces=None, ground_z=0.):
        if not _finite(ground_z):
            raise ValueError("Support ground_z must be finite")
        if surfaces is None:
            surfaces = []
        if not isinstance(surfaces, list):
            raise ValueError("support_surfaces must be a list")
        self.ground_z = float(ground_z)
        self.surfaces, self._bounds = [], []
        identifiers = set()
        for source in surfaces:
            row = copy.deepcopy(source)
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
                    or row["id"] in identifiers or row.get("source") != SOURCE):
                raise ValueError("Support surfaces need unique IDs and explicit surveyed_test_fixture source")
            identifiers.add(row["id"])
            if "level" in row and (not isinstance(row["level"], str) or not row["level"]):
                raise ValueError("Support surface level must be a nonempty string")
            if row.get("kind") == "flat":
                bounds = row.get("bounds_xy")
                if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
                        or not all(_finite(v) for v in bounds) or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]
                        or not _finite(row.get("support_z")) or row["support_z"] < self.ground_z):
                    raise ValueError("Flat supports require bounds_xy [xmin,ymin,xmax,ymax] and finite support_z >= ground_z")
                row = {key: row[key] for key in ("id", "source", "kind", "bounds_xy", "support_z", "level") if key in row}
                bounds = tuple(bounds)
            elif row.get("kind") == "stair_flight":
                pose, c = row.get("fixture_pose"), row.get("conditions")
                if (not isinstance(pose, (list, tuple)) or len(pose) != 3 or not all(_finite(v) for v in pose)
                        or abs(pose[2] / (math.pi / 2) - round(pose[2] / (math.pi / 2))) > 1e-8
                        or not isinstance(c, dict) or self.ground_z != 0.):
                    raise ValueError("Stair support needs a cardinal fixture_pose, geometry conditions, and zero base height")
                expected = staircase_geometry(c.get("stair_count"), c.get("stair_riser_height_m"),
                    c.get("stair_tread_depth_m"), c.get("platform_width_m"), c.get("step_start_x_m"),
                    c.get("platform_length_m"), c.get("crossing_margin_m"))["conditions"]
                for key, value in expected.items():
                    actual = c.get(key)
                    if _finite(value):
                        valid = _finite(actual) and math.isclose(value, actual, abs_tol=1e-8, rel_tol=0.)
                    else:
                        valid = actual == value
                    if not valid:
                        raise ValueError(f"Stair support conditions disagree at {key}")
                # Keep support geometry only, not policies, outcome labels or
                # actor-specific trial conditions supplied alongside it.
                row = {"id": row["id"], "source": SOURCE, "kind": "stair_flight",
                       "fixture_pose": list(pose), "conditions": expected,
                       **({"level": row["level"]} if "level" in row else {})}
                cos, sin = math.cos(pose[2]), math.sin(pose[2])
                corners = [(pose[0] + cos*x - sin*y, pose[1] + sin*x + cos*y)
                           for x in (expected["step_start_x_m"], expected["stair_landing_end_x_m"])
                           for y in (-expected["platform_width_m"] / 2, expected["platform_width_m"] / 2)]
                bounds = (min(p[0] for p in corners), min(p[1] for p in corners),
                          max(p[0] for p in corners), max(p[1] for p in corners))
            else:
                raise ValueError("Support kind must be flat or stair_flight")
            for prior in self._bounds:
                if min(bounds[2], prior[2]) - max(bounds[0], prior[0]) > 1e-8 and min(bounds[3], prior[3]) - max(bounds[1], prior[1]) > 1e-8:
                    raise ValueError("Support surface XY interiors may not overlap; stacked floors are unsupported")
            self.surfaces.append(row)
            self._bounds.append(bounds)

    def sample(self, xy):
        x, y = xy[:2]
        if not _finite(x) or not _finite(y):
            raise ValueError("Support query needs finite XY")
        matches = []
        for row, (xmin, ymin, xmax, ymax) in zip(self.surfaces, self._bounds):
            if not (xmin - 1e-9 <= x <= xmax + 1e-9 and ymin - 1e-9 <= y <= ymax + 1e-9):
                continue
            if row["kind"] == "flat":
                z = row["support_z"]
            else:
                ox, oy, yaw = row["fixture_pose"]
                local_x = math.cos(yaw) * (x - ox) + math.sin(yaw) * (y - oy)
                c = row["conditions"]
                local_x = min(c["stair_landing_end_x_m"], max(c["step_start_x_m"], local_x))
                z = stair_surface_height(local_x, c)
            matches.append({"support_z": float(z), "surface_id": row["id"], "source": SOURCE,
                            "level": row.get("level"), "kind": row["kind"]})
        # Adjacent patches may share a boundary; use the higher side there.
        return max(matches, key=lambda value: value["support_z"]) if matches else {
            "support_z": self.ground_z, "surface_id": "default_ground", "source": "configured_map_z_prior_not_estimated",
            "level": "ground", "kind": "flat"}

    def height_at(self, xy):
        return self.sample(xy)["support_z"]

    def matching_stair_riser(self, point):
        """Recognize only a measured point on a surveyed vertical riser face.

        PhysX float32 ray coordinates can land a few ULPs before an exact
        riser, where a vertical-column query selects the lower tread. A 10 um
        face tolerance handles that representation error. This does not label
        free space, alter support heights, or mask an object above the face.
        """
        tolerance = 1e-5
        if not isinstance(point, (list, tuple)) or len(point) < 3 or not all(_finite(v) for v in point[:3]):
            return None
        for row in self.surfaces:
            if row["kind"] != "stair_flight":
                continue
            ox, oy, yaw = row["fixture_pose"]
            cosine, sine = math.cos(yaw), math.sin(yaw)
            x = cosine * (point[0] - ox) + sine * (point[1] - oy)
            y = -sine * (point[0] - ox) + cosine * (point[1] - oy)
            c = row["conditions"]
            if abs(y) > c["platform_width_m"] / 2 + tolerance:
                continue
            for step in c["stair_profile"]:
                low, high = step["top_z_m"] - c["stair_riser_height_m"], step["top_z_m"]
                if abs(x - step["riser_x_m"]) <= tolerance and low - tolerance <= point[2] <= high + tolerance:
                    return {"surface_id": row["id"], "riser_index": step["index"],
                            "source": SOURCE, "face_tolerance_m": tolerance,
                            "meaning": "compatible_with_surveyed_riser_not_free_space_or_traversability"}
        return None

    def constant_height_segment(self, start, end):
        """Check every height interval, including narrow patches and risers.

        This only scopes an already-declared flat-ground ray projection prior;
        it is not a sensor measurement or permission to navigate the segment.
        """
        dx, dy = end[0] - start[0], end[1] - start[1]
        breaks = {0., 1.}
        def add(value, initial, delta):
            if abs(delta) > 1e-12:
                t = (value - initial) / delta
                if 0. < t < 1.:
                    breaks.add(t)
        for row, bounds in zip(self.surfaces, self._bounds):
            for x in (bounds[0], bounds[2]):
                add(x, start[0], dx)
            for y in (bounds[1], bounds[3]):
                add(y, start[1], dy)
            if row["kind"] == "stair_flight":
                ox, oy, yaw = row["fixture_pose"]
                c, s = math.cos(yaw), math.sin(yaw)
                initial, delta = c*(start[0]-ox) + s*(start[1]-oy), c*dx + s*dy
                for step in row["conditions"]["stair_profile"]:
                    add(step["riser_x_m"], initial, delta)
        points = sorted(breaks)
        points.extend((left + right)/2 for left, right in zip(sorted(breaks), sorted(breaks)[1:]))
        reference = self.height_at(end)
        return all(abs(self.height_at([start[0]+t*dx, start[1]+t*dy])-reference) <= 1e-8 for t in points)

    def public_prior(self):
        return {"source": SOURCE if self.surfaces else "configured_map_z_prior_not_estimated",
                "default_ground_z": self.ground_z, "surfaces": copy.deepcopy(self.surfaces),
                "scope": "non_overlapping_surveyed_support_prior_not_sensor_evidence",
                "does_not_certify": ["observed_free_space", "obstacle_absence", "locomotion_capability", "stacked_floors"]}

    def validate_nodes(self, nodes):
        for name, node in nodes.items():
            z = node.get("support_z", self.height_at(node["xy"]))
            if not _finite(z) or abs(z - self.height_at(node["xy"])) > 1e-6:
                raise ValueError(f"Node {name} support_z must agree with its declared support surface")
            if "level" in node and (not isinstance(node["level"], str) or not node["level"]):
                raise ValueError(f"Node {name} level must be a nonempty string")
            for purpose in ("bay_poses", "dock_poses", "split_poses"):
                for pose in node.get(purpose, {}).values():
                    if abs(self.height_at(pose) - z) > 1e-6:
                        raise ValueError(f"Node {name} {purpose} crosses a support height boundary")
