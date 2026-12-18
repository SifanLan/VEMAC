"""Author finite visual inspection panels; scene truth stays in this module.

``inspection_targets`` is evaluator/scene configuration. Only the separate
identity catalog should be supplied to perception or a model. State, position,
and optional occlusion geometry are never returned by the detector.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

from .visual_inspection import make_inspection_panel, public_inspection_catalog


def spawn_inspection_targets(sim, scenario: dict, output_dir: str | Path) -> dict:
    """Spawn textured panels before ``sim.reset``; return identity-only catalog.

    A target has ``entity_id``, ``marker_id``, ``position=[x,y,z]``,
    ``facing_yaw`` (radians, normal toward observer), ``indicator_state`` and
    optional ``width``/``height``. Normal [-1,0,0] (yaw=pi) faces a robot looking
    along +X. Defaults .75x.50m and z supplied by position; center z=.60m and a
    range near 1m work with the current forward RGB-D camera.
    ``occlude_indicator`` adds a real foreground patch over the indicator while
    leaving the marker visible. It is a separate USD plane, not metadata hidden
    from the rendered image.
    """
    rows = scenario.get("inspection_targets", [])
    catalog = public_inspection_catalog(rows)
    if not rows:
        return {"catalog": catalog, "count": 0}
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    directory = Path(output_dir).resolve() / "inspection_assets"
    directory.mkdir(parents=True, exist_ok=True)
    stage = sim.stage
    root = "/World/InspectionTargets"
    UsdGeom.Xform.Define(stage, root)

    def mesh_plane(path, center, right, normal, width, height, *, texture=None, color=(.5, .5, .5)):
        mesh = UsdGeom.Mesh.Define(stage, path)
        vertices = []
        for u, v in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)):
            vertices.append(tuple(center[k] + u * width * right[k] + (v * height if k == 2 else 0) for k in range(3)))
        mesh.CreatePointsAttr(vertices)
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateDoubleSidedAttr(False)
        mesh.CreateNormalsAttr([tuple(normal)] * 4)
        mesh.SetNormalsInterpolation("vertex")
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        mesh.CreateExtentAttr([tuple(min(p[k] for p in vertices) for k in range(3)),
                               tuple(max(p[k] for p in vertices) for k in range(3))])
        material = UsdShade.Material.Define(stage, path + "Material")
        shader = UsdShade.Shader.Define(stage, path + "Material/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        if texture is not None:
            st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying)
            st.Set([(0., 0.), (1., 0.), (1., 1.), (0., 1.)])
            reader = UsdShade.Shader.Define(stage, path + "Material/StReader")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(stage, path + "Material/Texture")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        else:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        return mesh

    for i, row in enumerate(rows):
        position = row.get("position")
        if not isinstance(position, (list, tuple)) or len(position) != 3 or not all(math.isfinite(float(x)) for x in position):
            raise ValueError("Inspection target position must contain three finite coordinates")
        yaw, width, height = float(row.get("facing_yaw", math.pi)), float(row.get("width", .75)), float(row.get("height", .5))
        if not all(math.isfinite(x) for x in (yaw, width, height)) or min(width, height) <= 0:
            raise ValueError("Inspection panel orientation/dimensions are invalid")
        normal = (math.cos(yaw), math.sin(yaw), 0.)
        right = (-math.sin(yaw), math.cos(yaw), 0.)
        identifier = re.sub(r"[^A-Za-z0-9_]", "_", row["entity_id"])
        texture = directory / f"panel_{i}_{identifier}.png"
        Image.fromarray(make_inspection_panel(row["marker_id"], row.get("indicator_state", row.get("state", "unknown")),
                                              entity_label=row["entity_id"])).save(texture)
        path = f"{root}/Target_{i}_{identifier}"
        mesh_plane(path, position, right, normal, width, height, texture=texture)
        if row.get("occlude_indicator", False):
            # Center of the indicator in the panel's canonical image; y=320
            # is the center line. Include its black reference ring/anchors.
            offset = (704 / 960 - .5) * width
            center = [position[k] + right[k] * offset + normal[k] * .025 for k in range(3)]
            mesh_plane(path + "Occluder", center, right, normal, width * .34, height * .47, color=(.55, .55, .55))
    return {"catalog": catalog, "count": len(catalog)}
