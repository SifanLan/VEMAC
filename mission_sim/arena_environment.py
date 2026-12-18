"""Self-contained, non-colliding industrial finish for an optional arena.

The *physical* walls, columns and equipment remain in ``layout.obstacles``.
This module only authors descendants of ``/World/ArenaEnvironment`` and never
edits robots, the ground support plane, stair geometry, lights or cameras.
Importing it does not import Isaac or start a simulator.

Contract: ``layout.arena_environment`` is opt-in via ``enabled: true``. It has
``bounds_xy=[xmin,ymin,xmax,ymax]``; ``wall_names``, ``column_names`` and
``equipment_names`` reference physical obstacles. ``doors`` contain ``id``,
``center=[x,y,sill_z]``, ``width``, ``height`` and ``yaw`` in radians: yaw is the
door *normal*, so yaw=0 opens along X and has its width along Y. ``rooms`` and
``work_zones`` contain ``id``, ``center=[x,y]`` and ``size=[width,depth]``.
Optional ``floor_labels`` contain ``text``, ``center=[x,y,support_z]``, ``height``
and ``yaw``; their yaw rotates the text baseline in the floor plane.

Resource provenance: original procedural geometry and a small built-in vector
stencil alphabet, using OpenUSD UsdGeom and UsdPreviewSurface available in the
local Isaac installation. No downloaded assets, external fonts, textures, MDL
packages or absolute asset references are needed; an exported USD is portable.
The local inventory included Isaac kit/resources/models and kit/mdl/OmniSurface;
neither is referenced because native USD is sufficient and more reproducible.
"""

from __future__ import annotations

import math
import re
from typing import Any


ARENA_ROOT = "/World/ArenaEnvironment"
ASSET_SOURCE = "original_procedural_OpenUSD_UsdGeom_UsdPreviewSurface"
# Existing visual-zone slabs end at z=.010; route strips end at .011 and
# node disks at .018. Keep new paint above the zone slabs and text above node
# disks to avoid exact coplanarity or buried lettering. These are visual only.
PAINT_Z = .018
TEXT_Z = .024
PALETTE = {
    "Floor": ((.30, .335, .36), .91, .0),
    "Joint": ((.20, .23, .25), .98, .0),
    "Edge": ((.39, .43, .46), .88, .0),
    "Graphite": ((.075, .105, .13), .72, .15),
    "Metal": ((.38, .43, .48), .40, .65),
    "LightMetal": ((.63, .67, .70), .46, .45),
    "White": ((.86, .89, .88), .82, .0),
    "Yellow": ((.96, .66, .10), .80, .0),
    "Teal": ((.08, .46, .47), .82, .0),
    "Blue": ((.15, .35, .52), .82, .0),
}

# Original 5x7 stencil patterns. Contiguous cells in a row are emitted as a
# single face, not as individual prims. Signs therefore need no texture/font.
_GLYPHS = {
    "A": (14,17,17,31,17,17,17), "B": (30,17,17,30,17,17,30),
    "C": (14,17,16,16,16,17,14), "D": (30,17,17,17,17,17,30),
    "E": (31,16,16,30,16,16,31), "F": (31,16,16,30,16,16,16),
    "G": (14,17,16,23,17,17,15), "H": (17,17,17,31,17,17,17),
    "I": (31,4,4,4,4,4,31), "J": (7,2,2,2,18,18,12),
    "K": (17,18,20,24,20,18,17), "L": (16,16,16,16,16,16,31),
    "M": (17,27,21,21,17,17,17), "N": (17,25,25,21,19,19,17),
    "O": (14,17,17,17,17,17,14), "P": (30,17,17,30,16,16,16),
    "Q": (14,17,17,17,21,18,13), "R": (30,17,17,30,20,18,17),
    "S": (15,16,16,14,1,1,30), "T": (31,4,4,4,4,4,4),
    "U": (17,17,17,17,17,17,14), "V": (17,17,17,17,17,10,4),
    "W": (17,17,17,21,21,27,17), "X": (17,17,10,4,10,17,17),
    "Y": (17,17,10,4,4,4,4), "Z": (31,1,2,4,8,16,31),
    "0": (14,17,19,21,25,17,14), "1": (4,12,4,4,4,4,14),
    "2": (14,17,1,2,4,8,31), "3": (30,1,1,14,1,1,30),
    "4": (2,6,10,18,31,2,2), "5": (31,16,16,30,1,1,30),
    "6": (14,16,16,30,17,17,14), "7": (31,1,2,4,8,8,8),
    "8": (14,17,17,14,17,17,14), "9": (14,17,17,15,1,1,14),
    "-": (0,0,0,31,0,0,0), "/": (1,1,2,4,8,16,16),
    ".": (0,0,0,0,0,6,6), " ": (0,0,0,0,0,0,0),
}


def _vector(value: Any, length: int, field: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{field} must contain {length} numbers")
    try:
        result = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must contain finite numbers") from exc
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{field} must contain finite numbers")
    return result


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be finite") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{field} must be {'positive and ' if positive else ''}finite")
    return result


def validate_arena_environment(layout: dict) -> dict | None:
    """Check the opt-in contract before a costly Isaac scene is constructed."""
    cfg = layout.get("arena_environment")
    if cfg is None:
        return None
    if not isinstance(cfg, dict):
        raise ValueError("arena_environment must be an object")
    if not cfg.get("enabled", False):
        return None
    if cfg.get("style", "industrial_lab") != "industrial_lab":
        raise ValueError("arena_environment.style must be industrial_lab")
    xmin, ymin, xmax, ymax = _vector(cfg.get("bounds_xy"), 4, "arena_environment.bounds_xy")
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("arena_environment.bounds_xy must have positive area")
    spacing = _number(cfg.get("floor_joint_spacing", 2.), "floor_joint_spacing", positive=True)
    if (xmax - xmin + ymax - ymin) / spacing > 1000:
        raise ValueError("floor_joint_spacing would create more than 1000 floor joints")
    obstacles = layout.get("obstacles", [])
    for key in ("wall_names", "equipment_names", "column_names"):
        names = cfg.get(key, [])
        if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
            raise ValueError(f"arena_environment.{key} must be a list of obstacle names")
        if len(names) != len(set(names)):
            raise ValueError(f"arena_environment.{key} contains duplicate names")
        for name in names:
            matches = [ob for ob in obstacles if ob.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"arena_environment.{key} references missing or ambiguous physical obstacle {name!r}")
            _vector(matches[0].get("center"), 3, f"obstacle {name}.center")
            size = _vector(matches[0].get("size"), 3, f"obstacle {name}.size")
            if min(size) <= 0:
                raise ValueError(f"obstacle {name}.size must be positive")
    for key in ("rooms", "work_zones", "doors", "floor_labels"):
        rows = cfg.get(key, [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError(f"arena_environment.{key} must contain objects")
        for i, row in enumerate(rows):
            field = f"arena_environment.{key}[{i}]"
            _vector(row.get("center"), 3 if key in ("doors", "floor_labels") else 2, field + ".center")
            _number(row.get("yaw", 0.), field + ".yaw")
            if key in ("rooms", "work_zones"):
                if min(_vector(row.get("size"), 2, field + ".size")) <= 0:
                    raise ValueError(field + ".size must be positive")
            if key == "doors":
                _number(row.get("width"), field + ".width", positive=True)
                _number(row.get("height"), field + ".height", positive=True)
                _number(row.get("wall_thickness", .18), field + ".wall_thickness", positive=True)
            if key == "floor_labels":
                _number(row.get("height", .35), field + ".height", positive=True)
                if not str(row.get("text", "")).strip():
                    raise ValueError(field + ".text must not be empty")
    return cfg


def _safe(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(value)) or "item"


def camera_views(bounds_xy: list[float] | tuple[float, ...]) -> dict:
    """Suggested preview views only; no cameras are created or moved."""
    xmin, ymin, xmax, ymax = bounds_xy
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    span = max(xmax - xmin, ymax - ymin)
    return {
        "overview_south": {"eye": [cx + span * .70, cy - span * 1.05, span * 1.20], "target": [cx, cy, .6]},
        "overview_north": {"eye": [cx + span * .70, cy + span * 1.05, span * 1.00], "target": [cx, cy, .6]},
        "plan": {"eye": [cx, cy - .01, span * 1.35], "target": [cx, cy, 0.]},
    }


def build_arena_environment(stage: Any, layout: dict) -> dict:
    """Add render-only finish and return provenance/preview metadata.

    No CollisionAPI, RigidBodyAPI or PhysX schema is applied. Each named solid
    must already exist in the layout's physical obstacle list; decoration is
    never a substitute for that solid. All bounds and dimensions are metres.
    """
    cfg = validate_arena_environment(layout)
    if cfg is None:
        return {"enabled": False}
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    if stage.GetPrimAtPath(ARENA_ROOT).IsValid():
        raise ValueError(f"Arena environment already exists: {ARENA_ROOT}")
    root = UsdGeom.Xform.Define(stage, ARENA_ROOT)
    root.GetPrim().SetCustomDataByKey("arena:role", "non_colliding_environment_finish")
    root.GetPrim().SetCustomDataByKey("arena:asset_source", ASSET_SOURCE)
    for child in ("Materials", "Floor", "Walls", "Doors", "Rooms", "WorkZones", "Equipment", "Columns", "Signs"):
        UsdGeom.Xform.Define(stage, f"{ARENA_ROOT}/{child}")
    if not layout.get("show_debug_markings", True):
        UsdGeom.Imageable(stage.GetPrimAtPath(f"{ARENA_ROOT}/WorkZones")).MakeInvisible()
    materials = {}
    for name, (color, roughness, metallic) in PALETTE.items():
        material = UsdShade.Material.Define(stage, f"{ARENA_ROOT}/Materials/{name}")
        shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        materials[name] = material
    count = 0

    def finish(geom, material):
        nonlocal count
        geom.CreateDisplayColorAttr([Gf.Vec3f(*PALETTE[material][0])])
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(materials[material])
        count += 1
        return geom

    def box(path, center, size, material="Graphite", yaw=0.):
        cube = UsdGeom.Cube.Define(stage, f"{ARENA_ROOT}/{path}")
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        if yaw:
            cube.AddRotateZOp().Set(math.degrees(yaw))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        return finish(cube, material)

    def mesh(path, points, faces, material="White"):
        geom = UsdGeom.Mesh.Define(stage, f"{ARENA_ROOT}/{path}")
        geom.CreatePointsAttr(points)
        geom.CreateFaceVertexCountsAttr([len(face) for face in faces])
        geom.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
        geom.CreateDoubleSidedAttr(True)
        geom.CreateSubdivisionSchemeAttr("none")
        geom.CreateExtentAttr([tuple(min(p[k] for p in points) for k in range(3)),
                               tuple(max(p[k] for p in points) for k in range(3))])
        return finish(geom, material)

    def label(path, text, center, height, *, right=(1.,0.,0.), up=(0.,1.,0.), material="White"):
        text = "".join(c if c in _GLYPHS else "-" for c in str(text).upper())[:40]
        cell, width = height / 7., (6 * len(text) - 1) * height / 7.
        points, faces = [], []
        for index, char in enumerate(text):
            for row, bits in enumerate(_GLYPHS[char]):
                col = 0
                while col < 5:
                    if not bits & (1 << (4 - col)):
                        col += 1
                        continue
                    start = col
                    while col < 5 and bits & (1 << (4 - col)):
                        col += 1
                    x0, x1 = (6 * index + start) * cell - width / 2., (6 * index + col) * cell - width / 2.
                    y0, y1 = height / 2. - (row + 1) * cell, height / 2. - row * cell
                    offset = len(points)
                    for u, v in ((x0,y0), (x1,y0), (x1,y1), (x0,y1)):
                        points.append(tuple(center[k] + u * right[k] + v * up[k] for k in range(3)))
                    faces.append([offset, offset+1, offset+2, offset+3])
        if points:
            geom = mesh(path, points, faces, material)
            geom.GetPrim().SetCustomDataByKey("arena:text", text)
            return geom
        return None

    def local_point(center, x, y, z, yaw):
        return (center[0] + x * math.cos(yaw) - y * math.sin(yaw),
                center[1] + x * math.sin(yaw) + y * math.cos(yaw), z)

    def outline(path, center, size, material, *, yaw=0., width=.045, z=.009):
        sx, sy = size
        for axis, sign in ((0,-1), (0,1), (1,-1), (1,1)):
            offset = (0., sign * sy / 2.) if axis == 0 else (sign * sx / 2., 0.)
            dimensions = (sx + width, width, .001) if axis == 0 else (width, sy + width, .001)
            box(f"{path}/edge_{axis}_{'p' if sign > 0 else 'n'}", local_point(center, *offset, z, yaw), dimensions, material, yaw)

    xmin, ymin, xmax, ymax = map(float, cfg["bounds_xy"])
    # A visual film over the existing finite display floor, never a collider.
    mesh("Floor/Concrete", [(xmin,ymin,.001), (xmax,ymin,.001), (xmax,ymax,.001), (xmin,ymax,.001)], [[0,1,2,3]], "Floor")
    spacing = float(cfg.get("floor_joint_spacing", 2.))
    for axis, low, high in ((0,xmin,xmax), (1,ymin,ymax)):
        for i in range(1, math.ceil((high - low) / spacing)):
            value = low + i * spacing
            center = (value,(ymin+ymax)/2.,.002) if axis == 0 else ((xmin+xmax)/2.,value,.002)
            size = (.012,ymax-ymin,.001) if axis == 0 else (xmax-xmin,.012,.001)
            box(f"Floor/Joint_{axis}_{i}", center, size, "Joint")
    outline("Floor/Perimeter", ((xmin+xmax)/2.,(ymin+ymax)/2.), (xmax-xmin-.24,ymax-ymin-.24), "Edge", width=.10, z=.003)

    obstacles = {ob["name"]: ob for ob in layout.get("obstacles", []) if "name" in ob}
    for index, name in enumerate(cfg.get("wall_names", [])):
        ob = obstacles[name]
        x, y, z = map(float, ob["center"])
        sx, sy, sz = map(float, ob["size"])
        bottom, top = z - sz / 2., z + sz / 2.
        path = f"Walls/wall_{index}_{_safe(name)}"
        UsdGeom.Xform.Define(stage, f"{ARENA_ROOT}/{path}").GetPrim().SetCustomDataByKey("arena:physical_obstacle", name)
        major = 0 if sx >= sy else 1
        # Narrow skirting and head flashing on both sides follow the actual
        # wall segments. They cannot accidentally bridge a doorway gap.
        for sign in (-1, 1):
            center = (x,y+sign*(sy/2.+.006),bottom+.07) if major == 0 else (x+sign*(sx/2.+.006),y,bottom+.07)
            size = (sx,.012,.14) if major == 0 else (.012,sy,.14)
            box(f"{path}/Skirting_{'p' if sign > 0 else 'n'}", center, size, "Graphite")
            cap_center = (center[0],center[1],top-.055)
            cap_size = (sx,.014,.055) if major == 0 else (.014,sy,.055)
            box(f"{path}/HeadTrim_{'p' if sign > 0 else 'n'}", cap_center, cap_size, "LightMetal")
        box(f"{path}/TopCapping", (x,y,top+.008), (sx+.016,sy+.016,.016), "Metal")
        # Sparse panel seams make long walls read as assembled construction.
        length = sx if major == 0 else sy
        for joint in range(1, math.ceil(length / 2.4)):
            offset = -length/2. + joint*2.4
            for sign in (-1,1):
                center = (x+offset,y+sign*(sy/2.+.007),z) if major == 0 else (x+sign*(sx/2.+.007),y+offset,z)
                size = (.012,.005,sz-.18) if major == 0 else (.005,.012,sz-.18)
                if sz > .18:
                    box(f"{path}/PanelJoint_{joint}_{'p' if sign > 0 else 'n'}", center, size, "Edge")

    for index, door in enumerate(cfg.get("doors", [])):
        center = tuple(map(float, door["center"]))
        width, height, yaw = float(door["width"]), float(door["height"]), float(door.get("yaw", 0.))
        thickness = float(door.get("wall_thickness", .18))
        path = f"Doors/door_{index}_{_safe(door.get('id', index))}"
        UsdGeom.Xform.Define(stage, f"{ARENA_ROOT}/{path}")
        # Jambs lie OUTSIDE the stated clear opening; they do not pretend to
        # be new load-bearing solids. yaw is the normal, local Y is the width.
        for sign in (-1,1):
            box(f"{path}/Jamb_{'p' if sign > 0 else 'n'}", local_point(center,0.,sign*(width/2.+.035),center[2]+height/2.,yaw), (thickness+.018,.07,height), "Metal", yaw)
            box(f"{path}/JambFoot_{'p' if sign > 0 else 'n'}", local_point(center,0.,sign*(width/2.+.045),center[2]+.12,yaw), (thickness+.03,.09,.24), "Graphite", yaw)
        box(f"{path}/Header", (center[0],center[1],center[2]+height+.045), (thickness+.018,width+.14,.09), "Metal", yaw)
        normal, right = (math.cos(yaw),math.sin(yaw),0.), (-math.sin(yaw),math.cos(yaw),0.)
        title = str(door.get("label", door.get("id", f"R{index+1}"))).upper()
        sign_width = min(width, max(.72,len(title)*.13))
        for face in (-1,1):
            side = "front" if face > 0 else "back"
            sign_center = local_point(center,face*(thickness/2.+.018),0.,center[2]+height+.22,yaw)
            box(f"{path}/Sign_{side}", sign_center, (.015,sign_width,.27), "Blue", yaw)
            text_center = tuple(sign_center[k]+face*normal[k]*.009 for k in range(3))
            # Back face is reversed so both approaches see readable text.
            label(f"{path}/Text_{side}", title, text_center, .15,
                  right=tuple(face*v for v in right), up=(0.,0.,1.))
        outline(f"{path}/Threshold", center[:2], (.26,width), "White", yaw=yaw, width=.025, z=center[2]+.005)

    for index, room in enumerate(cfg.get("rooms", [])):
        center, size = tuple(room["center"]), tuple(room["size"])
        yaw, title = float(room.get("yaw",0.)), str(room.get("id",f"R{index+1}"))
        path = f"Rooms/room_{index}_{_safe(title)}"
        outline(path, center, (max(.1,size[0]-.36),max(.1,size[1]-.36)), "Edge", yaw=yaw, width=.04, z=PAINT_Z)
        label(f"{path}/RoomId", title, (center[0],center[1],TEXT_Z), min(.65,min(size)*.17),
              right=(math.cos(yaw),math.sin(yaw),0.), up=(-math.sin(yaw),math.cos(yaw),0.))

    for index, zone in enumerate(cfg.get("work_zones", [])):
        center, size, yaw = tuple(zone["center"]), tuple(zone["size"]), float(zone.get("yaw",0.))
        path = f"WorkZones/zone_{index}_{_safe(zone.get('id',index))}"
        outline(path, center, size, "Yellow", yaw=yaw, width=.055, z=PAINT_Z)
        # Four inward corner returns and an external hatch strip distinguish
        # a reserved coupling workspace from an ordinary route marking.
        for sx in (-1,1):
            for sy in (-1,1):
                point = local_point(center,sx*(size[0]/2.-.24),sy*(size[1]/2.-.05),PAINT_Z,yaw)
                box(f"{path}/Corner_{_safe(sx)}_{_safe(sy)}",point,(.38,.06,.001),"Yellow",yaw)
        hatch_count = max(1,int(size[0]/.23))
        for i in range(hatch_count):
            point = local_point(center,-size[0]/2.+.12+i*(size[0]-.24)/max(1,hatch_count-1),-size[1]/2.-.10,PAINT_Z,yaw)
            box(f"{path}/Hatch_{i}",point,(.065,.18,.001),"Yellow",yaw+math.pi/5.)
        text_center = local_point(center,0.,-size[1]/2.+.35,TEXT_Z,yaw)
        label(f"{path}/StationId",zone.get("label",f"S{index}"),text_center,.32,
              right=(math.cos(yaw),math.sin(yaw),0.),up=(-math.sin(yaw),math.cos(yaw),0.),material="Yellow")

    for index, name in enumerate(cfg.get("equipment_names", [])):
        ob = obstacles[name]
        x,y,z = map(float,ob["center"])
        sx,sy,sz = map(float,ob["size"])
        path = f"Equipment/unit_{index}_{_safe(name)}"
        # Edge treatment only: the center of every equipment face is left
        # clear for separately authored inspection panels and camera evidence.
        for a in (-1,1):
            for b in (-1,1):
                box(f"{path}/Corner_{_safe(a)}_{_safe(b)}",(x+a*(sx/2.-.009),y+b*(sy/2.-.009),z),(.021,.021,sz),"Metal")
        box(f"{path}/TopCap",(x,y,z+sz/2.+.006),(sx+.012,sy+.012,.012),"LightMetal")
        for i in range(5):
            # Vent slots on the TOP are away from forward-facing targets.
            box(f"{path}/TopVent_{i}",(x+(i-2)*min(.065,sx/7.),y,z+sz/2.+.013),(.018,sy*.46,.002),"Graphite")

    for index, name in enumerate(cfg.get("column_names", [])):
        ob = obstacles[name]
        x,y,z = map(float,ob["center"])
        sx,sy,sz = map(float,ob["size"])
        path = f"Columns/column_{index}_{_safe(name)}"
        guard_height = min(.48,sz)
        guard_z = z-sz/2.+guard_height/2.
        for a in (-1,1):
            for b in (-1,1):
                box(f"{path}/GuardX_{_safe(a)}_{_safe(b)}",(x+a*(sx/2.+.006),y+b*(sy/2.-.04),guard_z),(.012,.08,guard_height),"Yellow")
                box(f"{path}/GuardY_{_safe(a)}_{_safe(b)}",(x+a*(sx/2.-.04),y+b*(sy/2.+.006),guard_z),(.08,.012,guard_height),"Yellow")
        box(f"{path}/TopCap",(x,y,z+sz/2.+.008),(sx+.02,sy+.02,.016),"Metal")

    for index, row in enumerate(cfg.get("floor_labels", [])):
        x,y,z = map(float,row["center"])
        yaw = float(row.get("yaw",0.))
        label(f"Signs/FloorLabel_{index}",row["text"],(x,y,z+TEXT_Z),float(row.get("height",.35)),
              right=(math.cos(yaw),math.sin(yaw),0.),up=(-math.sin(yaw),math.cos(yaw),0.))

    return {
        "enabled": True, "style": "industrial_lab", "root_prim": ARENA_ROOT,
        "geometry_prims": count, "asset_source": ASSET_SOURCE,
        "external_assets": [], "collision_policy": "decoration_has_no_collision_physical_solids_are_layout_obstacles",
        "bounds_xy": [xmin,ymin,xmax,ymax], "camera_views": camera_views(cfg["bounds_xy"]),
        "physical_wall_names": list(cfg.get("wall_names", [])),
    }
