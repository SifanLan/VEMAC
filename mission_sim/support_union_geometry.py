"""Bounded, explicit unions of equal-height axis-aligned support boxes.

This changes collision representation only. It does not create navigation free
space, a support prior, or a physical traversability certificate. The caller
must disable the member box collisions and use this as a *static triangle*
mesh, never a convex hull. Original visuals may remain unchanged.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import hashlib
import json
import math


MAX_GROUPS = 8
MAX_MEMBERS = 64
MAX_ARRANGEMENT_CELLS = 4096
MAX_TRIANGLES = 32768
MAX_POINTS = 16384
MAX_ABSOLUTE_COORDINATE_M = 1_000_000.
COORDINATE_MERGE_ULPS = 8


def _number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(_number(v) for v in value):
        raise ValueError(f"Support union {name} requires three finite numbers")
    return [float(v) for v in value]


def _bounds(box):
    # These are the only transforms supported by the source Cuboid contract.
    # Reject other representations rather than silently treating them as zero.
    for key in ("orientation", "quaternion", "quaternion_wxyz", "quaternion_xyzw", "axis_angle", "transform"):
        if key in box:
            raise ValueError("Support union members cannot specify " + key)
    for key in ("yaw", "yaw_rad", "yaw_degrees", "roll", "roll_rad", "roll_degrees",
                "pitch", "pitch_rad", "pitch_degrees", "rotation", "rotation_degrees", "rotation_euler"):
        if key in box:
            value = box[key]
            values = value if isinstance(value, (list, tuple)) else [value]
            if not values or not all(_number(v) and float(v) == 0. for v in values):
                raise ValueError("Support union members must be unrotated")
    center = _vector(box.get("center"), "center")
    size = _vector(box.get("size"), "size")
    if any(v <= 0 for v in size):
        raise ValueError("Support union sizes must be positive")
    result = [center[i] - size[i] / 2 for i in range(3)] + [center[i] + size[i] / 2 for i in range(3)]
    if (not all(math.isfinite(v) and abs(v) <= MAX_ABSOLUTE_COORDINATE_M for v in result)
            or any(result[i] >= result[i + 3] for i in range(3))):
        raise ValueError("Support union bounds exceed the finite coordinate budget or collapse")
    return result


def _axis(values):
    """Merge construction-roundoff coedges, never use a metre/grid tolerance.

    Each cluster is bounded against its first value, so a chain of near values
    cannot bridge a larger gap. Every displacement is exported in the audit.
    """
    mapping, representatives = {}, []
    for value in sorted(set(values)):
        if (representatives and value - representatives[-1] <= COORDINATE_MERGE_ULPS
                * max(math.ulp(value), math.ulp(representatives[-1]))):
            mapping[value] = representatives[-1]
        else:
            representative = 0. if value == 0. else value
            representatives.append(representative)
            mapping[value] = representative
    return representatives, mapping


def _connected(cells):
    reached = {next(iter(cells))}
    queue = deque(reached)
    while queue:
        i, j = queue.popleft()
        for key in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if key in cells and key not in reached:
                reached.add(key)
                queue.append(key)
    return len(reached) == len(cells)


def _boundary_loops(edges):
    outgoing, incoming = defaultdict(list), Counter()
    for start, end in edges:
        outgoing[start].append(end)
        incoming[end] += 1
    if any(len(ends) != 1 or incoming[start] != 1 for start, ends in outgoing.items()):
        raise ValueError("Support union boundary has a non-manifold point contact")
    unseen = set(outgoing)
    loops = 0
    while unseen:
        start = next(iter(unseen))
        current = start
        while current in unseen:
            unseen.remove(current)
            current = outgoing[current][0]
        if current != start:
            raise ValueError("Support union boundary is not a closed loop")
        loops += 1
    return loops


def _mesh(xs, ys, bottom, top, occupied):
    points, faces, indices = [], [], {}
    boundary = []

    def vertex(x, y, layer):
        key = (x, y, layer)
        if key not in indices:
            indices[key] = len(points)
            points.append([xs[x], ys[y], top if layer else bottom])
        return indices[key]

    def quad(corners):
        a, b, c, d = [vertex(*key) for key in corners]
        faces.extend(((a, b, c), (a, c, d)))

    for i, j in sorted(occupied):
        # Every top/bottom uses the same global XY arrangement: no T-junctions.
        quad(((i, j, 1), (i + 1, j, 1), (i + 1, j + 1, 1), (i, j + 1, 1)))
        quad(((i, j, 0), (i, j + 1, 0), (i + 1, j + 1, 0), (i + 1, j, 0)))
        for neighbor, a, b in (
            ((i, j - 1), (i, j), (i + 1, j)),
            ((i + 1, j), (i + 1, j), (i + 1, j + 1)),
            ((i, j + 1), (i + 1, j + 1), (i, j + 1)),
            ((i - 1, j), (i, j + 1), (i, j)),
        ):
            if neighbor not in occupied:
                boundary.append((a, b))
                quad(((*a, 0), (*b, 0), (*b, 1), (*a, 1)))
    if len(points) > MAX_POINTS or len(faces) > MAX_TRIANGLES:
        raise ValueError("Support union mesh exceeds the point/triangle budget")
    loops = _boundary_loops(boundary)
    directed = Counter((a, b) for face in faces for a, b in zip(face, (*face[1:], face[0])))
    if any(count != 1 or directed[b, a] != 1 for (a, b), count in directed.items()):
        raise ValueError("Support union mesh edges are not paired with opposite winding")
    # Translate to the local lower corner before the signed-volume calculation.
    origin = [xs[0], ys[0], bottom]
    terms = []
    for face in faces:
        a, b, c = [[points[index][k] - origin[k] for k in range(3)] for index in face]
        cross = (b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0])
        terms.append(math.fsum(a[k] * cross[k] for k in range(3)) / 6)
    return points, faces, loops, math.fsum(terms), len(boundary)


def _build(name, members, member_indices, boxes):
    originals = [_bounds(box) for box in boxes]
    xs, xm = _axis(v for row in originals for v in (row[0], row[3]))
    ys, ym = _axis(v for row in originals for v in (row[1], row[4]))
    _, zm = _axis(v for row in originals for v in (row[2], row[5]))
    normalized = [[xm[row[0]], ym[row[1]], zm[row[2]], xm[row[3]], ym[row[4]], zm[row[5]]] for row in originals]
    if (len({row[2] for row in normalized}) != 1 or len({row[5] for row in normalized}) != 1
            or any(row[i] >= row[i + 3] for row in normalized for i in range(3))):
        raise ValueError("Support union members must share the same bottom and top without collapse")
    if (len(xs) - 1) * (len(ys) - 1) > MAX_ARRANGEMENT_CELLS:
        raise ValueError("Support union exceeds the XY arrangement budget")
    xi, yi = {v: i for i, v in enumerate(xs)}, {v: i for i, v in enumerate(ys)}
    occupied = {(i, j) for row in normalized for i in range(xi[row[0]], xi[row[3]])
                for j in range(yi[row[1]], yi[row[4]])}
    if not occupied or not _connected(occupied):
        raise ValueError("Support union must be a single edge-connected component; real gaps are not filled")
    area = math.fsum((xs[i + 1] - xs[i]) * (ys[j + 1] - ys[j]) for i, j in occupied)
    bottom, top = normalized[0][2], normalized[0][5]
    volume = area * (top - bottom)
    points, faces, loops, signed_volume, boundary_count = _mesh(xs, ys, bottom, top, occupied)
    if (not math.isfinite(volume) or volume <= 0
            or not math.isclose(signed_volume, volume, rel_tol=1e-11, abs_tol=64 * math.ulp(volume))):
        raise ValueError("Support union oriented mesh volume differs from its analytic footprint")
    geometry = {"points": points, "face_vertex_counts": [3] * len(faces),
                "face_vertex_indices": [index for face in faces for index in face]}
    geometry_sha = hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    audits = [{"name": member, "member_index": index, "source_bounds": before,
               "mesh_bounds": after, "max_coordinate_adjustment_m": max(abs(a - b) for a, b in zip(before, after))}
              for member, index, before, after in zip(members, member_indices, originals, normalized)]
    return {"name": name, "members": list(members), "member_indices": list(member_indices),
            "source_bounds_audit": audits, **geometry,
            "bounds": [xs[0], ys[0], bottom, xs[-1], ys[-1], top],
            "area_m2": area, "volume_m3": volume, "geometry_sha256": geometry_sha,
            "audit": {"single_edge_connected": True, "closed_oriented_manifold": True,
                      "boundary_loop_count": loops, "hole_count": loops - 1,
                      "internal_vertical_faces": 0, "boundary_xy_edge_count": boundary_count,
                      "arrangement_cell_count": (len(xs) - 1) * (len(ys) - 1),
                      "occupied_cell_count": len(occupied), "point_count": len(points),
                      "triangle_count": len(faces), "signed_mesh_volume_m3": signed_volume,
                      "coordinate_merge_ulp_limit": COORDINATE_MERGE_ULPS,
                      "maximum_coordinate_adjustment_m": max(row["max_coordinate_adjustment_m"] for row in audits),
                      "collision_representation": "static_triangle_mesh_not_convex_hull",
                      "navigation_or_dynamic_certification_claim": False}}


def build_support_collision_unions(layout):
    """Build only explicitly named ``layout['support_collision_unions']``.

    Declaration: ``[{'name': str, 'members': [exact_obstacle_name, ...]}]``.
    Invalid declarations raise ValueError atomically; inputs are never mutated.
    Each returned dict contains USD-compatible triangle mesh arrays and an
    analytic/source-bounds audit. Names and members cannot repeat across groups.
    """
    if not isinstance(layout, dict):
        raise ValueError("Support union layout must be a dictionary")
    groups = layout.get("support_collision_unions", [])
    if not isinstance(groups, list) or len(groups) > MAX_GROUPS:
        raise ValueError("Support collision unions must be a bounded list")
    if not groups:
        return []
    obstacles = layout.get("obstacles")
    if not isinstance(obstacles, list):
        raise ValueError("Support union layout requires obstacles")
    locations = defaultdict(list)
    for index, box in enumerate(obstacles):
        if isinstance(box, dict) and isinstance(box.get("name"), str):
            locations[box["name"]].append(index)
    seen_names, seen_members, result = set(), set(), []
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"name", "members"}:
            raise ValueError("Support union requires only an explicit name and members")
        name, members = group["name"], group["members"]
        if not isinstance(name, str) or not name.strip() or name in seen_names:
            raise ValueError("Support union names must be nonempty and unique")
        if (not isinstance(members, list) or not 1 <= len(members) <= MAX_MEMBERS
                or not all(isinstance(v, str) and v for v in members)
                or len(set(members)) != len(members) or seen_members.intersection(members)):
            raise ValueError("Support union members must be bounded, named, and unique across groups")
        if any(len(locations[member]) != 1 for member in members):
            raise ValueError("Every support union member must identify exactly one existing obstacle")
        indices = [locations[member][0] for member in members]
        result.append(_build(name, members, indices, [obstacles[i] for i in indices]))
        seen_names.add(name)
        seen_members.update(members)
    return result
