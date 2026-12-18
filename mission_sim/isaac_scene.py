"""Construct the physical Isaac scene for live multi-agent missions.

Importing this module does not start Isaac or import its simulator packages.
Call :func:`build_scene` after ``AppLauncher`` and before ``sim.reset()``.
Robot collisions follow their profile defaults unless a scene explicitly opts
into a supported collision-import policy. Gravity and articulations remain.
Floor markings and optional arena decoration are nonphysical. Robot activation,
locomotion and abstract coupling are owned by the live runner, never by this
scene builder.
"""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .collision_identity import (
    audit_robot_collision_shapes, clone_robot_collision_config, collision_import_identity, validate_robot_collision_policy,
)
from .support_union_geometry import build_support_collision_unions


PRIM_PATHS = {"A": "/World/D1H_Front", "B": "/World/D1H_Rear", "AB": "/World/D1"}
ACTOR_COLORS = {"A": (0.025, 0.28, 0.85), "B": (0.95, 0.20, 0.025), "AB": (0.46, 0.08, 0.70)}
GROUND_COLLIDER_PATH = "/World/MissionGroundSupportPlane"
GROUND_CONTACT_OFFSET_M = 0.02
GROUND_REST_OFFSET_M = 0.0


def _add_ground_support_plane(stage: Any, physics_material_path: str) -> Any:
    """Author a local, analytic ground plane without downloading an asset.

    A large, thin Cube caused the original D1 cylinder wheels to lose physical
    contact in the 26.1 m field, even while raycasts still hit those wheels.
    The plane provides the intended horizontal support; the finite floor is
    rendering geometry only. Robot and stair collision geometry is untouched.
    """
    from pxr import UsdGeom, UsdPhysics, UsdShade

    material = UsdShade.Material.Get(stage, physics_material_path)
    if not material:
        raise ValueError(f"Missing ground physics material: {physics_material_path}")
    plane = UsdGeom.Plane.Define(stage, GROUND_COLLIDER_PATH)
    plane.CreateAxisAttr().Set("Z")
    plane.CreatePurposeAttr().Set("guide")
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(material, materialPurpose="physics")
    return plane.GetPrim()


def _add_support_collision_unions(stage: Any, unions: list[dict],
                                 physics_material_path: str) -> list[dict]:
    """Replace only explicitly grouped visual boxes with welded static support.

    The pure builder preserves the source solid union, including concavities
    and holes. A convex hull would change the field and is never used. Shared
    coplanar top triangles have no internal vertical box faces. This authors
    setup geometry; it grants no robot motion or traversal certificate.
    """
    if not unions:
        return []
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

    material = UsdShade.Material.Get(stage, physics_material_path)
    if not material:
        raise ValueError(f"Missing support physics material: {physics_material_path}")
    pending, paths = [], set()
    for spec in unions:
        path = "/World/MissionObstacles/support_union_" + _safe_name(spec["name"])
        if path in paths or stage.GetPrimAtPath(path).IsValid():
            raise ValueError(f"Support union path already exists: {path}")
        paths.add(path)
        source_paths = [f"/World/MissionObstacles/box_{i}_{_safe_name(name)}"
                        for i, name in zip(spec["member_indices"], spec["members"])]
        for source_path in source_paths:
            source = stage.GetPrimAtPath(source_path)
            if not source.IsValid():
                raise ValueError(f"Missing support source visual: {source_path}")
            if any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(source)):
                raise ValueError(f"Support source still has independent collision: {source_path}")
        pending.append((spec, path, source_paths))
    result = []
    for spec, path, source_paths in pending:
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr().Set([Gf.Vec3f(*point) for point in spec["points"]])
        mesh.CreateFaceVertexCountsAttr().Set(spec["face_vertex_counts"])
        mesh.CreateFaceVertexIndicesAttr().Set(spec["face_vertex_indices"])
        mesh.CreateSubdivisionSchemeAttr().Set("none")
        mesh.CreateOrientationAttr().Set("rightHanded")
        mesh.CreatePurposeAttr().Set("guide")
        mesh.CreateExtentAttr().Set([Gf.Vec3f(*spec["bounds"][:3]),
                                    Gf.Vec3f(*spec["bounds"][3:])])
        prim = mesh.GetPrim()
        collision = UsdPhysics.CollisionAPI.Apply(prim)
        collision.CreateCollisionEnabledAttr().Set(True)
        approximation = UsdPhysics.MeshCollisionAPI.Apply(prim)
        approximation.CreateApproximationAttr().Set("none")
        physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx.CreateContactOffsetAttr().Set(.02)
        physx.CreateRestOffsetAttr().Set(0.)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

        # Read back the real authored USD values, including float32 points.
        points = [list(p) for p in mesh.GetPointsAttr().Get()]
        counts = list(mesh.GetFaceVertexCountsAttr().Get())
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        quantization = max(abs(a-b) for p, q in zip(points, spec["points"])
                           for a, b in zip(p, q))
        def normal(vertices, triangle):
            a, b, c = [vertices[index] for index in triangle]
            u, v = [b[i]-a[i] for i in range(3)], [c[i]-a[i] for i in range(3)]
            return (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        triangles = [indices[i:i+3] for i in range(0, len(indices), 3)]
        winding_preserved = all(sum(a*b for a, b in zip(
            normal(points, triangle), normal(spec["points"], triangle))) > 0.
            for triangle in triangles)
        bound, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial(materialPurpose="physics")
        material_api = UsdPhysics.MaterialAPI(material.GetPrim())
        checks = {
            "static_triangle_mesh_not_convex_hull": (
                prim.IsA(UsdGeom.Mesh) and not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                and approximation.GetApproximationAttr().Get() == "none"),
            "collision_enabled": collision.GetCollisionEnabledAttr().Get() is True,
            "all_source_visuals_without_independent_collision": all(
                not p.HasAPI(UsdPhysics.CollisionAPI)
                for source_path in source_paths for p in Usd.PrimRange(stage.GetPrimAtPath(source_path))),
            "topology_matches_pure_solid_union": (counts == spec["face_vertex_counts"]
                                                    and indices == spec["face_vertex_indices"]),
            "point_quantization_bounded_10um": quantization <= 1e-5,
            "no_float32_vertex_collapse": len({tuple(p) for p in points}) == len(points),
            "triangle_winding_and_non_degeneracy_preserved": winding_preserved,
            "original_contact_and_rest_offsets": (
                math.isclose(physx.GetContactOffsetAttr().Get(), .02, abs_tol=1e-8)
                and physx.GetRestOffsetAttr().Get() == 0.),
            "physics_material_bound": bool(bound and bound.GetPath() == material.GetPath()),
            "original_friction_and_restitution": bool(material_api
                and material_api.GetStaticFrictionAttr().Get() == 1.
                and material_api.GetDynamicFrictionAttr().Get() == 1.
                and material_api.GetRestitutionAttr().Get() == 0.),
        }
        if not all(checks.values()):
            raise RuntimeError(f"Authored support union failed readback: {spec['name']}: {checks}")
        actual_geometry = {"points": points, "face_vertex_counts": counts,
                           "face_vertex_indices": indices}
        result.append({
            "name": spec["name"], "collider_path": path,
            "representation": "static_welded_boundary_triangle_mesh",
            "members": spec["members"], "member_indices": spec["member_indices"],
            "source_visual_prim_paths": source_paths,
            "source_geometry_sha256": spec["geometry_sha256"],
            "authored_geometry_sha256": hashlib.sha256(json.dumps(
                actual_geometry, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
            "source_bounds_audit": spec["source_bounds_audit"],
            "bounds": spec["bounds"], "area_m2": spec["area_m2"], "volume_m3": spec["volume_m3"],
            "maximum_point_quantization_error_m": quantization,
            "source_topology_audit": spec["audit"], "authored_geometry": actual_geometry,
            "contact_offset_m": .02, "rest_offset_m": 0.,
            "material_path": physics_material_path, "checks": checks, "passed": True,
            "scope": "setup-only collision representation; unchanged solid union; no physical traversal claim",
        })
    return result


def _vector(value: Any, length: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must contain {length} numbers")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


def validate_layout(layout: dict) -> None:
    """Validate geometry before starting expensive asset import.

    ``spawn_poses`` maps A/B to ``[x, y, yaw]`` in metres/radians.
    ``obstacles`` are static axis-aligned boxes with ``center`` and ``size``.
    Graph edges are navigation annotations, not barriers or imposed motion.
    """
    if not isinstance(layout, dict):
        raise ValueError("Scene layout must be an object")
    validate_robot_collision_policy(layout.get("robot_collision_policy", "profile_default"))
    from .arena_environment import validate_arena_environment
    validate_arena_environment(layout)
    build_support_collision_unions(layout)
    spawns = layout.get("spawn_poses", {"A": [-2.0, -1.5, 0.0], "B": [-2.0, 1.5, 0.0]})
    initial_mode = layout.get("initial_mode", "SPLIT")
    if initial_mode not in ("SPLIT", "COMBINED"):
        raise ValueError("initial_mode must be SPLIT or COMBINED")
    for actor in ("A", "B"):
        if actor not in spawns:
            raise ValueError(f"spawn_poses needs {actor}")
        _vector(spawns[actor], 3, f"spawn_poses.{actor}")
    if initial_mode == "COMBINED":
        _vector(spawns.get("AB"), 3, "spawn_poses.AB")
    if initial_mode == "SPLIT" and math.dist(spawns["A"][:2], spawns["B"][:2]) < 0.85:
        raise ValueError("A and B must start at least 0.85 m apart")
    for index, obstacle in enumerate(layout.get("obstacles", [])):
        center = _vector(obstacle.get("center"), 3, f"obstacles[{index}].center")
        size = _vector(obstacle.get("size"), 3, f"obstacles[{index}].size")
        if min(size) <= 0:
            raise ValueError(f"obstacles[{index}].size must be positive")
        # Reject a robot placed inside a wall, while permitting a support deck
        # below the robot. Full route clearance is the navigation layer's job.
        if center[2] + size[2] / 2 > 0.20:
            for actor in (("AB",) if initial_mode == "COMBINED" else ("A", "B")):
                x, y = spawns[actor][:2]
                if abs(x - center[0]) < size[0] / 2 + 0.30 and abs(y - center[1]) < size[1] / 2 + 0.30:
                    raise ValueError(f"{actor} spawn overlaps obstacle {index}")
    nodes = layout.get("graph", {}).get("nodes", {})
    for name, node in nodes.items():
        _vector(node.get("xy"), 2, f"graph.nodes.{name}.xy")
    for edge in layout.get("graph", {}).get("edges", []):
        if edge.get("a") not in nodes or edge.get("b") not in nodes:
            raise ValueError(f"Graph edge references a missing node: {edge}")
    for name, height in layout.get("spawn_heights", {}).items():
        if not math.isfinite(float(height)) or float(height) <= 0:
            raise ValueError(f"spawn_heights.{name} must be positive")


def _safe_name(name: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(name)) or "item"


def _scene_bounds(layout: dict) -> tuple[float, float, float]:
    points = [tuple(node["xy"]) for node in layout.get("graph", {}).get("nodes", {}).values()]
    points.extend(tuple(pose[:2]) for pose in layout.get("spawn_poses", {}).values())
    for obstacle in layout.get("obstacles", []):
        x, y, _ = obstacle["center"]
        sx, sy, _ = obstacle["size"]
        points.extend(((x - sx / 2, y - sy / 2), (x + sx / 2, y + sy / 2)))
    if not points:
        return 0.0, 0.0, 8.0
    xs, ys = zip(*points)
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(max(xs) - min(xs), max(ys) - min(ys), 7.0)


def _set_initial_yaw(robot: Any, stage: Any, path: str, yaw: float) -> None:
    """Keep asset default state and authored spawn orientation consistent."""
    from pxr import Gf, UsdGeom

    quat = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
    robot.cfg.init_state.rot = quat
    xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    for operation in xform.GetOrderedXformOps():
        if operation.GetOpType() == UsdGeom.XformOp.TypeOrient:
            value = Gf.Quatd(*quat) if operation.GetPrecision() == UsdGeom.XformOp.PrecisionDouble else Gf.Quatf(*quat)
            operation.Set(value)
            return
    xform.AddOrientOp().Set(Gf.Quatf(*quat))


def _make_markings(stage: Any, layout: dict) -> dict[str, Any]:
    """Navigation markings have no collision API and do not move robots."""
    from pxr import Gf, UsdGeom

    root = UsdGeom.Xform.Define(stage, "/World/MissionMarkers")
    # Keep the graph and marker handles available to debugging code while
    # excluding their render-only geometry from all scene cameras.
    if not layout.get("show_debug_markings", True):
        root.MakeInvisible()
    nodes = layout.get("graph", {}).get("nodes", {})
    edge_prims = {}
    for index, zone in enumerate(layout.get("visual_zones", [])):
        tile = UsdGeom.Cube.Define(stage, f"/World/MissionMarkers/zone_{index}_{_safe_name(zone['name'])}")
        tile.CreateSizeAttr(1.)
        tile.AddTranslateOp().Set(Gf.Vec3d(*zone["center"]))
        tile.AddScaleOp().Set(Gf.Vec3f(*zone["size"], .004))
        tile.CreateDisplayColorAttr([Gf.Vec3f(*zone["color"])])
    for index, edge in enumerate(layout.get("graph", {}).get("edges", [])):
        # The actual risers show the vertical route. A straight ground-level
        # stripe would disappear under them and misrepresent the climb.
        if edge.get("motion_skill_only") or edge.get("motion_segment"):
            continue
        start, end = nodes[edge["a"]]["xy"], nodes[edge["b"]]["xy"]
        z = float(nodes[edge["a"]].get("support_z", 0.))
        length = math.dist(start, end)
        cube = UsdGeom.Cube.Define(stage, f"/World/MissionMarkers/route_{index}")
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, z + 0.006))
        cube.AddRotateZOp().Set(math.degrees(math.atan2(end[1] - start[1], end[0] - start[0])))
        cube.AddScaleOp().Set(Gf.Vec3f(max(length, 0.01), 0.055, 0.01))
        color = (0.57, 0.35, 0.85) if edge.get("requires") == "COMBINED" else (0.1, 0.65, 0.58) if edge.get("requires") == "SPLIT" else (0.35, 0.46, 0.57)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        edge_prims[index] = cube
    for index, (name, node) in enumerate(nodes.items()):
        marker = UsdGeom.Cylinder.Define(stage, f"/World/MissionMarkers/node_{index}_{_safe_name(name)}")
        marker.CreateRadiusAttr(0.38 if node.get("dock") else 0.18)
        marker.CreateHeightAttr(0.012)
        marker.AddTranslateOp().Set(Gf.Vec3d(*node["xy"], float(node.get("support_z", 0.)) + 0.012))
        marker.CreateDisplayColorAttr([Gf.Vec3f(*( (0.95, 0.73, 0.18) if node.get("dock") else (0.21, 0.52, 0.70)))])
        marker.GetPrim().SetCustomDataByKey("mission:node", str(name))
    stations = list(layout.get("docking_stations", []))
    stations.extend({"name": name, "staging": node.get("bay_poses", {})}
                    for name, node in nodes.items() if node.get("dock") or node.get("split"))
    for index, station in enumerate(stations):
        for actor, pose in station.get("staging", {}).items():
            if actor not in ("A", "B"):
                continue
            marker = UsdGeom.Cube.Define(stage, f"/World/MissionMarkers/dock_{index}_{_safe_name(actor)}")
            marker.CreateSizeAttr(1.0)
            marker.AddTranslateOp().Set(Gf.Vec3d(pose[0], pose[1], 0.016))
            marker.AddRotateZOp().Set(math.degrees(pose[2]))
            marker.AddScaleOp().Set(Gf.Vec3f(0.60, 0.50, 0.01))
            marker.CreateDisplayColorAttr([Gf.Vec3f(*ACTOR_COLORS[actor])])
    return edge_prims


def robot_link_color(actor: str, link_name: str) -> str:
    """Keep module identity across D1h -> D1 -> D1h replacement."""
    if actor not in ACTOR_COLORS:
        raise ValueError(f"Unknown robot actor: {actor}")
    name = link_name.lower()
    if "foot" in name or "wheel" in name:
        return "Wheel"
    if actor == "AB":
        if name.startswith(("f_", "fl_", "fr_")):
            return "A"
        if name.startswith(("r_", "rl_", "rr_")):
            return "B"
    return actor


def _apply_robot_colors(stage: Any, actor_paths: dict[str, str] | None = None) -> None:
    """Bind temporary render materials without changing source assets/physics.

    The imported ``visuals`` are shared instances. Bind directly to their meshes
    so the renderer does not have to inherit a per-robot override into a shared
    prototype when an articulation is hidden and shown. Only visual instances
    are made editable; collision instances, rigid bodies and source assets are
    unchanged. Reapplying this before showing an actor restores its identity.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    UsdGeom.Xform.Define(stage, "/World/MissionMaterials")
    materials = {}
    for name, color in {**ACTOR_COLORS, "Wheel": (0.015, 0.02, 0.025)}.items():
        path = f"/World/MissionMaterials/{name}"
        material = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.70)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.05)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material
    for actor, path in (PRIM_PATHS if actor_paths is None else actor_paths).items():
        root = stage.GetPrimAtPath(path)
        if not root.IsValid():
            raise ValueError(f"Missing robot prim for {actor}: {path}")
        # Collect the links before changing instance composition below them.
        for prim in list(Usd.PrimRange(root)):
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            material = materials[robot_link_color(actor, prim.GetName())]
            visual = prim.GetChild("visuals")
            if not visual.IsValid():
                continue
            # Leave the physics hierarchy and its instancing intact. These
            # overrides exist only on the live stage, never in the referenced
            # mesh/URDF/USD files.
            visual.SetInstanceable(False)
            UsdShade.MaterialBindingAPI.Apply(visual).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            for mesh in Usd.PrimRange(visual):
                if mesh.IsA(UsdGeom.Mesh):
                    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(
                        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)


def _spawn_scene_robots(layout, spawn_poses, heights, parking, d1_profile, d1h_profile):
    """Select one named import policy without modifying global robot configs."""
    from ddt_lab.morphology.d1_scene import spawn_d1_robot
    from ddt_lab.morphology.split_scene import build_split_d1h_scene
    policy = validate_robot_collision_policy(layout.get("robot_collision_policy", "profile_default"))
    if policy == "profile_default":
        # Preserve the exact legacy helper path and its independent defaults.
        split, joint_names = build_split_d1h_scene(
            rear_geometry=layout.get("rear_geometry", "physical"),
            initial_positions={"front": (*spawn_poses["A"][:2], heights["A"]),
                               "rear": (*spawn_poses["B"][:2], heights["B"])},
            create_ground=False, policy_profile=d1h_profile,
        )
        joined = spawn_d1_robot(PRIM_PATHS["AB"], parking["AB"], d1_profile)
        for robot in (*split.values(), joined):
            # Python-side provenance only; no importer, actuator or USD field.
            robot._mission_robot_collision_policy = policy
        return split, joint_names, joined

    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from ddt_lab.assets.ddt_robot import DDT_D1_CFG, DDT_D1H_FRONT_CFG, DDT_D1H_REAR_CFG, DDT_D1H_B1_POLICY_CFG
    from ddt_lab.morphology.constants import POLICY_JOINT_NAMES, rear_joint_name
    from ddt_lab.morphology.d1_scene import apply_official_d1_actuators, policy_defaults_by_d1_joint
    from ddt_lab.morphology.split_scene import spawn_d1h_robot

    # Match the original split helper's light, joint naming, pose and actuator
    # initialization while supplying per-scene cloned collision configurations.
    light = sim_utils.DomeLightCfg(intensity=3000., color=(.8, .8, .8))
    light.func("/World/Light", light)
    front_names = list(POLICY_JOINT_NAMES)
    canonical_rear = layout.get("rear_geometry", "physical") == "canonical"
    rear_names = list(POLICY_JOINT_NAMES) if canonical_rear else [rear_joint_name(n) for n in POLICY_JOINT_NAMES]
    rear_source = DDT_D1H_B1_POLICY_CFG if canonical_rear else DDT_D1H_REAR_CFG
    front_cfg = clone_robot_collision_config(DDT_D1H_FRONT_CFG, policy)
    rear_cfg = clone_robot_collision_config(rear_source, policy)
    split = {
        "front": spawn_d1h_robot("D1h front", front_cfg, PRIM_PATHS["A"], (*spawn_poses["A"][:2], heights["A"]),
                                 front_names, policy_profile=d1h_profile),
        "rear": spawn_d1h_robot("D1h rear", rear_cfg, PRIM_PATHS["B"], (*spawn_poses["B"][:2], heights["B"]),
                                rear_names, policy_profile=d1h_profile),
    }
    combined_cfg = clone_robot_collision_config(DDT_D1_CFG, policy)
    combined_cfg.prim_path = PRIM_PATHS["AB"]
    combined_cfg.init_state.pos = parking["AB"]
    combined_cfg.init_state.joint_pos = policy_defaults_by_d1_joint(d1_profile.default_joint_pos)
    apply_official_d1_actuators(combined_cfg, d1_profile)
    joined = Articulation(cfg=combined_cfg)
    for robot in (*split.values(), joined):
        robot._mission_robot_collision_policy = policy
    return split, {"front": front_names, "rear": rear_names}, joined


def build_scene(sim: Any, layout: dict) -> tuple[dict[str, Any], dict[str, list[str]], dict[str, Any]]:
    """Spawn D1h A/B, a dormant D1, collision obstacles and map markings.

    Returns ``(robots, joint_names, meta)``. Robot keys are A/B/AB; joint names
    contain A/B actual URDF names. ``meta`` includes policy profiles, prim paths,
    spawn/parking poses and camera view. No simulator reset or step is performed.
    AB is invisible and spawned at z=-20; the runtime must manage dormancy and
    activate it only after a validated docking operation. The builder deliberately
    never disables collision or gravity on active A/B robots.
    """
    validate_layout(layout)
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom, UsdLux, UsdPhysics
    from ddt_lab.morphology.d1_adapter import D1_POLICY_PROFILES
    from ddt_lab.morphology.d1h_adapter import D1H_POLICY_PROFILES

    d1_profile = D1_POLICY_PROFILES[layout.get("d1_profile", "flat_lab")]
    d1h_profile = D1H_POLICY_PROFILES[layout.get("d1h_profile", "flat")]
    spawn_poses = {name: list(pose) for name, pose in layout.get("spawn_poses", {"A": [-2.0, -1.5, 0.0], "B": [-2.0, 1.5, 0.0]}).items()}
    heights = {"A": 0.48, "B": 0.48, "AB": 0.60, **layout.get("spawn_heights", {})}
    parking = {"A": (0.0, 0.0, -20.0), "B": (4.0, 0.0, -20.0), "AB": (8.0, 0.0, -20.0)}
    cx, cy, span = _scene_bounds(layout)

    # Keep the visible floor finite. Its analytic support plane avoids the
    # demonstrated native-cylinder contact failure against a large thin Cube.
    floor_side = max(20.0, span + 8.0)
    floor = sim_utils.CuboidCfg(
        size=(floor_side, floor_side, 0.20),
        collision_props=None,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.19, 0.22, 0.26), roughness=0.85),
        physics_material=None,
    )
    floor.func("/World/MissionGround", floor, translation=(cx, cy, -0.10))
    ground_material_path = "/World/MissionGround/SupportMaterial"
    ground_material = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
    ground_material.func(ground_material_path, ground_material)
    _add_ground_support_plane(sim.stage, ground_material_path)
    sim_utils.define_collision_properties(
        GROUND_COLLIDER_PATH,
        sim_utils.CollisionPropertiesCfg(collision_enabled=True,
                                         contact_offset=GROUND_CONTACT_OFFSET_M,
                                         rest_offset=GROUND_REST_OFFSET_M),
    )
    UsdGeom.Xform.Define(sim.stage, "/World/MissionObstacles")
    support_unions = build_support_collision_unions(layout)
    union_members = {i for spec in support_unions for i in spec["member_indices"]}
    for index, obstacle in enumerate(layout.get("obstacles", [])):
        continuous_support = index in union_members
        cfg = sim_utils.CuboidCfg(
            size=tuple(obstacle["size"]),
            collision_props=(None if continuous_support else
                             sim_utils.CollisionPropertiesCfg(contact_offset=.02, rest_offset=0.)),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(obstacle.get("color", [0.43, 0.48, 0.53])), roughness=0.80),
            physics_material=(None if continuous_support else
                              sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)),
        )
        cfg.func(f"/World/MissionObstacles/box_{index}_{_safe_name(obstacle.get('name', index))}", cfg, translation=tuple(obstacle["center"]))
    support_union_audit = _add_support_collision_unions(
        sim.stage, support_unions, ground_material_path)

    arena_meta = None
    if (layout.get("arena_environment") or {}).get("enabled", False):
        from .arena_environment import build_arena_environment
        arena_meta = build_arena_environment(sim.stage, layout)

    split, joint_names, joined = _spawn_scene_robots(layout, spawn_poses, heights, parking, d1_profile, d1h_profile)
    # The legacy helper's 3000-intensity dome washes out small robots in the
    # overview. Adjust illumination only; rigid body properties are untouched.
    UsdLux.DomeLight(sim.stage.GetPrimAtPath("/World/Light")).CreateIntensityAttr(float(layout.get("light_intensity", 700.0)))
    robots = {"A": split["front"], "B": split["rear"], "AB": joined}
    # Declare the optional latch-pair relation before PhysX/Fabric create the
    # scene. It is empty during ordinary motion and docking; the motion driver
    # supplies a target only for the in-place unlocking/withdrawal interval.
    for actor, prefix in (("A", "F"), ("B", "R")):
        latch = sim.stage.GetPrimAtPath(PRIM_PATHS[actor] + f"/{prefix}_docking_link")
        UsdPhysics.FilteredPairsAPI.Apply(latch).CreateFilteredPairsRel()
    for name in ("A", "B"):
        _set_initial_yaw(robots[name], sim.stage, PRIM_PATHS[name], spawn_poses[name][2])
    UsdGeom.Imageable(sim.stage.GetPrimAtPath(PRIM_PATHS["AB"])).MakeInvisible()
    _apply_robot_colors(sim.stage)
    edge_prims = _make_markings(sim.stage, layout)
    eye = list(layout.get("camera_eye", [cx + span * 0.68, cy - span * 0.90, span * 0.85]))
    target = list(layout.get("camera_target", [cx, cy, 0.15]))
    sim.set_camera_view(eye, target)
    meta = {
        "prim_paths": dict(PRIM_PATHS), "spawn_poses": spawn_poses,
        "spawn_heights": heights, "parking_poses": parking,
        "d1_profile": d1_profile, "d1h_profile": d1h_profile,
        "camera_eye": eye, "camera_target": target,
        "obstacles": list(layout.get("obstacles", [])), "edge_prims": edge_prims,
        "fidelity": "articulated_physics_with_abstract_latch",
        "robot_collision_policy": layout.get("robot_collision_policy", "profile_default"),
        "collision_import_identity": {actor: collision_import_identity(robot.cfg.spawn) for actor, robot in robots.items()},
        "collision_shape_audit": audit_robot_collision_shapes(sim.stage, PRIM_PATHS),
        "support_collision_union_audit": support_union_audit,
        "ground": {
            "collision_geometry": "native_plane", "collider_path": GROUND_COLLIDER_PATH,
            "collision_extent": "infinite_xy", "support_z_m": 0.0,
            "visual_geometry": "finite_cuboid_without_collision",
            "visual_bounds_xy": [cx - floor_side / 2, cy - floor_side / 2,
                                 cx + floor_side / 2, cy + floor_side / 2],
            "scope": "Horizontal ground for this bounded mission; does not model a cliff at the visible floor edge.",
        },
        "motion_environment_conditions": {
            "ground_friction": 1., "terrain_friction": 1.,
            "ground_restitution": 0., "terrain_restitution": 0.,
            "ground_collision_geometry": "native_plane", "ground_collision_extent": "infinite_xy",
            "ground_support_z_m": 0., "ground_contact_offset_m": GROUND_CONTACT_OFFSET_M,
            "ground_rest_offset_m": GROUND_REST_OFFSET_M,
            "material_policy": "explicit_static_dynamic_friction_1_restitution_0",
            "terrain_contact_offset_m": .02, "terrain_rest_offset_m": 0.,
            **({"support_collision_representation": {
                "kind": "explicit_static_welded_solid_unions",
                "source_geometry_sha256": [row["source_geometry_sha256"] for row in support_union_audit],
                "authored_geometry_sha256": [row["authored_geometry_sha256"] for row in support_union_audit],
                "scope": "new collision realization; previous box-contact runs are not same-identity validation",
            }} if support_union_audit else {}),
        },
    }
    if arena_meta is not None:
        meta["arena_environment"] = arena_meta
    return robots, {"A": joint_names["front"], "B": joint_names["rear"]}, meta


def setup_overview_camera(width: int = 1280, height: int = 720, *, focal_length: float = 20.,
                          prim_path: str = "/World/MissionOverviewCamera") -> Any:
    """Create an optional RGB sensor before reset; requires --enable_cameras."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg

    return Camera(CameraCfg(
        prim_path=prim_path, width=width, height=height,
        update_period=0.0, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=focal_length, horizontal_aperture=36.0, clipping_range=(0.1, 1000.0)),
    ))


def aim_overview_camera(camera: Any, meta: dict) -> None:
    """Aim an initialized overview camera after sim.reset()."""
    import torch

    eye = torch.tensor([meta["camera_eye"]], dtype=torch.float32, device=camera.device)
    target = torch.tensor([meta["camera_target"]], dtype=torch.float32, device=camera.device)
    camera.set_world_poses_from_view(eye, target)


def save_camera_frame(camera: Any, destination: str | Path, dt: float = 0.0) -> Path:
    """Save the current rendered RGB image. Caller renders the scene first."""
    from PIL import Image
    import torch

    # Sensor buffers may have been created while the physics loop was inside
    # inference_mode. Updating them during final export must use the same mode
    # even when the caller has already left its simulation-loop context.
    with torch.inference_mode():
        camera.update(dt, force_recompute=True)
        pixels = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].copy()
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.astype("uint8")).save(target)
    return target
