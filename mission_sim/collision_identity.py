"""Explicit collision-import choices, independent of Isaac initialization.

This identity covers requested geometry/collision options only. Source asset
bytes need their own fingerprint; neither this descriptor nor a URDF hash
certifies the shapes actually authored into USD or used by PhysX.
"""
from __future__ import annotations

import copy
from dataclasses import MISSING
import hashlib
import json
import math
from numbers import Real
from collections.abc import Mapping


ROBOT_COLLISION_POLICIES = ("profile_default", "source_cylinder")
GEOMETRY_IMPORT_FIELDS = (
    "replace_cylinders_with_capsules", "merge_fixed_joints", "fix_base",
    "collision_from_visuals", "collider_type", "self_collision", "scale",
    "root_link_name", "convert_mimic_joints_to_normal_joints", "make_instanceable",
)
COLLISION_PROPERTY_FIELDS = (
    "collision_enabled", "contact_offset", "rest_offset",
    "torsional_patch_radius", "min_torsional_patch_radius",
)
ARTICULATION_COLLISION_FIELDS = ("enabled_self_collisions",)


def validate_robot_collision_policy(value="profile_default"):
    if not isinstance(value, str) or value not in ROBOT_COLLISION_POLICIES:
        raise ValueError("robot_collision_policy must be profile_default or source_cylinder")
    return value


def clone_robot_collision_config(robot_cfg, policy="profile_default"):
    """Deep-copy a robot config; only the named cylinder policy changes it.

    Accept a full robot config with ``spawn``. No caller-provided dictionary of
    importer overrides is applied. Source configs, actors and later scenes
    therefore cannot inherit a previous scene's selected flag by mutation.
    """
    validate_robot_collision_policy(policy)
    result = copy.deepcopy(robot_cfg)
    if not hasattr(result, "spawn") or result.spawn is None:
        raise ValueError("A robot config with an explicit spawn config is required")
    if policy == "source_cylinder":
        if not hasattr(result.spawn, "replace_cylinders_with_capsules"):
            raise ValueError("Source-cylinder policy requires an explicit cylinder replacement option")
        result.spawn.replace_cylinders_with_capsules = False
    return result


def _get(config, name):
    if isinstance(config, Mapping):
        return (True, config[name]) if name in config else (False, None)
    return (True, getattr(config, name)) if hasattr(config, name) else (False, None)


def _json_value(value):
    if value is MISSING:
        return {"unconfigured_required_value": "dataclasses.MISSING"}
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Real):
        if not math.isfinite(value):
            raise ValueError("Collision import options must contain finite numbers")
        # A scale written as (1,1,1) and (1.,1.,1.) is the same choice.
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise TypeError("Collision import option mappings require string keys")
        return {k: _json_value(v) for k, v in value.items()}
    raise TypeError(f"Unsupported collision import option value: {type(value).__name__}")


def collision_import_identity(spawn_cfg):
    """Return ``{sha256, descriptor, scope}`` for exposed collision options.

    SHA256 hashes only ``descriptor['options']`` as sorted compact JSON. Missing
    attributes are omitted from options; actual None and False remain distinct.
    Asset paths, prim paths, converter cache paths, world poses, material color,
    policy/drive settings and solver settings do not enter this identity.
    """
    if spawn_cfg is None:
        raise ValueError("An actual spawn config is required")
    options, missing = {}, []
    for name in GEOMETRY_IMPORT_FIELDS:
        exists, value = _get(spawn_cfg, name)
        if exists:
            options[name] = _json_value(value)
        else:
            missing.append(name)
    for parent, fields in (("collision_props", COLLISION_PROPERTY_FIELDS),
                           ("articulation_props", ARTICULATION_COLLISION_FIELDS)):
        exists, value = _get(spawn_cfg, parent)
        if not exists:
            missing.append(parent)
        elif value is None or value is MISSING:
            options[parent] = _json_value(value)
        else:
            nested = {}
            for name in fields:
                exposed, actual = _get(value, name)
                if exposed:
                    nested[name] = _json_value(actual)
                else:
                    missing.append(parent+"."+name)
            options[parent] = nested
    encoded = json.dumps(options, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"sha256": hashlib.sha256(encoded).hexdigest(),
            "descriptor": {"schema_version": 1, "options": options,
                           "fields_not_exposed": missing,
                           "none_semantics": "JSON null records an exposed actual None; it is neither False nor a missing attribute. Effective behavior depends on the importer field; no default is inferred.",
                           "hash_basis": "Only options, canonical sorted compact JSON; finite numeric geometry values normalized to floats."},
            "scope": "Requested collision-import and exposed collision override options only. Combine with source asset fingerprints and a separate authored-USD/PhysX audit; this is not actual runtime shape, cache, engine-version or dynamic-clearance certification."}


def audit_robot_collision_shapes(stage, prim_paths):
    """Read actual composed USD collision primitives below spawned robot roots.

    Call after spawning, on the current stage. This uses composed CollisionAPI
    state (including instance proxies), not URDF dimensions or importer flags.
    Dimensions are local authored/schema values, not a swept body envelope.
    The function writes no USD/physics state and inspects no mesh vertices.
    """
    from pxr import Usd, UsdGeom, UsdPhysics

    def provenance(prim):
        layers, references = set(), []
        current = prim
        while current and current.IsValid() and str(current.GetPath()) != "/":
            for spec in current.GetPrimStack():
                layers.add(str(spec.layer.identifier))
            reference_list = current.GetMetadata("references")
            if reference_list is not None:
                for reference in reference_list.GetAddedOrExplicitItems():
                    item = {"authored_on_prim": str(current.GetPath()),
                            "asset_path": str(reference.assetPath), "prim_path": str(reference.primPath),
                            "layer_offset": str(reference.layerOffset)}
                    if item not in references:
                        references.append(item)
            current = current.GetParent()
        return {"contributing_layer_identifiers": sorted(layers), "references": references}

    result = {"schema_version": 1, "source": "current_composed_usd_stage_read_only",
              "meters_per_stage_unit": float(UsdGeom.GetStageMetersPerUnit(stage)),
              "up_axis": str(UsdGeom.GetStageUpAxis(stage)), "actors": {},
              "scope": "Enabled composed USD CollisionAPI prims at capture time, including instance proxies. Capsule/Cylinder dimensions are local schema values; transforms, PhysX cooking/contact behavior, dynamic swept clearance and capability are not certified. Mesh vertices are not inspected."}
    for actor, path in sorted(prim_paths.items()):
        root = stage.GetPrimAtPath(path)
        row = {"root_prim_path": str(path), "status": "unavailable", "enabled_collision_primitives": [],
               "disabled_collision_prim_paths": [], "unresolved_collision_prim_paths": [], "errors": []}
        result["actors"][actor] = row
        if not root or not root.IsValid():
            row["reason"] = "ROOT_PRIM_NOT_PRESENT"
            continue
        row.update(status="recorded", **provenance(root))
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            prim_path = str(prim.GetPath())
            try:
                enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                if enabled is False:
                    row["disabled_collision_prim_paths"].append(prim_path)
                    continue
                if enabled is not True:
                    row["unresolved_collision_prim_paths"].append(prim_path)
                    continue
                primitive = {"prim_path": prim_path, "type_name": str(prim.GetTypeName()),
                             "collision_enabled": True, "is_instance_proxy": bool(prim.IsInstanceProxy()),
                             **provenance(prim)}
                if prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Cylinder):
                    schema = UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cylinder(prim)
                    primitive["local_dimensions"] = {"radius": _json_value(schema.GetRadiusAttr().Get()),
                        "height": _json_value(schema.GetHeightAttr().Get()), "axis": str(schema.GetAxisAttr().Get()),
                        "basis": "USD local schema attributes; do not treat as world dimensions"}
                row["enabled_collision_primitives"].append(primitive)
            except Exception as exc:
                row["errors"].append({"prim_path": prim_path, "error_type": type(exc).__name__, "detail": str(exc)})
        row["enabled_collision_primitive_count"] = len(row["enabled_collision_primitives"])
        if row["errors"] or row["unresolved_collision_prim_paths"]:
            row["status"] = "partial"
    return result
