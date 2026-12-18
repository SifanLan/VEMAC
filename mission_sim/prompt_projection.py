"""Compact model indexes; full immutable snapshots stay in read-only tools.

This projection does not edit maps, sensor timestamps, execution guards or
authority. Omitted detail is never evidence of free space or permission.
"""
from __future__ import annotations

import copy

from .shared_environment_service import SharedEnvironmentService
from .robot_skill_services import rendezvous_workflow_hint


def pick(row, keys):
    return {k: copy.deepcopy(row[k]) for k in keys if k in row} if isinstance(row, dict) else {}


def evidence(row):
    result = pick(row, ("source", "actor", "carrier", "epoch", "time", "observed_at",
                        "updated_at", "stale", "conflict", "age_seconds"))
    if isinstance(row, dict) and "evidence_ids" in row:
        result["evidence_ids"] = list(row["evidence_ids"])[-2:]
    return result


def candidate(row):
    return {**pick(row, ("id", "actor", "kind", "entity_id", "task_id", "xy", "yaw", "enabled",
        "reason", "score", "cost", "gain", "support_z", "level", "map_revision", "goal_id",
        "goal_version", "generation", "goal_observed_at", "source_actor",
        "declared_task_region_membership")), **evidence(row)}


def offer(row):
    return {**pick(row, ("id", "enabled", "reason", "request_enabled", "command", "request_command", "actor", "node",
        "entry_node", "landing_node", "entry_pose", "profile", "source", "target_pose", "target_poses",
        "guards", "required", "available", "missing", "rendezvous_node", "rendezvous_pose",
        "geometry_inferred_from_current_elevation", "map_free_space_prefilled", "AB_only_capability_claim",
        "start_assessments", "recovery", "rendezvous_diagnostics", "workflow_id", "cancel_command")),
        **evidence(row)}


def exploration(row):
    result = pick(row, ("phase", "entry_crossed", "scan_available", "completion", "task_completion"))
    result["split_offer"] = offer(row.get("split_offer", {}))
    result["candidates"] = {a: [candidate(x) for x in items[:8]] for a, items in row.get("candidates", {}).items()}
    result["candidate_counts"] = {a: len(items) for a, items in row.get("candidates", {}).items()}
    if "navigation_goals" in row:
        goals = row["navigation_goals"]
        result["navigation_goals"] = {**pick(goals, ("revision", "scope")),
            "goals": [pick(goal, ("goal_id", "pose", "frame", "source", "source_actor", "task_id",
                "actors", "evidence_ids", "observation_epoch", "observed_at", "version"))
                for goal in goals.get("goals", [])[:8]],
            "planning": {actor: copy.deepcopy(checks[:8]) for actor, checks in goals.get("planning", {}).items()}}
    result["scan_actions"] = {a: pick(x, ("enabled", "command", "target_pose", "relative_yaw_delta_rad",
        "views_used", "max_local_views", "budget_counts")) for a, x in row.get("scan_actions", {}).items()}
    result["map"] = pick(row.get("map", {}), ("revision", "time", "frame", "resolution_m", "observed_area_m2",
        "observed_cells", "free_cells", "occupied_cells", "unknown_outside_observations", "pose_source", "source",
        "assumptions", "carrier_sensor_heartbeats"))
    return result


def shared_environment(row):
    result = pick(row, ("schema_version", "revision", "time", "role", "counts", "unknowns", "assumptions"))
    if isinstance(row.get("semantic_map"), dict):
        from .semantic_scene_graph import semantic_map_index
        result["semantic_map"] = semantic_map_index(row["semantic_map"])
    result["map"] = pick(row.get("map", {}), ("revision", "time", "frame", "resolution_m", "observed_cells", "free_cells",
        "occupied_cells", "observed_area_m2", "unknown_outside_observations", "pose_source"))
    result["elevation"] = pick(row.get("elevation", {}), ("frame", "time", "resolution_m", "observed_cells",
        "horizontal_patch_cells", "ambiguous_multilayer_cells", "vertical_boundary_cells", "stair_candidates",
        "candidate_ids", "unknown_outside_observed_cells", "height_reference", "traversability", "execution_authorized"))
    for name in ("objects", "places", "support_surfaces", "terrain_candidates", "observation_needs",
                 "regions", "portals", "semantic_objects", "affordances"):
        collection = row.get(name, {})
        pairs = list(collection.items()) if isinstance(collection, dict) else [
            (x.get("id", str(i)), x) for i, x in enumerate(collection) if isinstance(x, dict)]
        result[name] = {str(k): {**pick(x, ("id", "kind", "type", "status", "label", "reason", "actor",
            "requester", "unknowns", "execution_authorized", "traversability", "category", "indicator_state",
            "observed_position_map_m", "position_status", "xy", "anchor_xy", "missing_fields", "stale",
            "age_seconds", "observed_riser_m", "step_height_m", "step_count", "riser_height_m",
            "visible_width_span_m", "upper_observed_depth_m", "horizontal_gap_m", "landing_visibility",
            "landing_visible_depth_m", "landing_support", "height_dispersion_m", "edge_status",
            "region_id", "connected_region_ids", "observed_area_m2", "current_action_qualification",
            "centroid_map_m", "height_at_centroid_m", "normal", "slope_degrees", "fit_residual_p95_m",
            "visible_bounds_xy_m", "complete_extent", "load_bearing")), **evidence(x)} for k, x in pairs[:(3 if name in ("regions", "portals", "semantic_objects", "affordances") else 8)]}
        result[name + "_count"] = len(pairs)
        result[name + "_index_truncated"] = len(pairs) > (3 if name in ("regions", "portals", "semantic_objects", "affordances") else 8)
    result["detail_access"] = "query_shared_environment reads full role-visible items; omitted detail stays unknown until queried"
    return result


def corridor_assessment(row):
    result = {**pick(row, ("status", "reason", "scope", "candidate_only", "execution_authorized",
        "envelope_status", "envelope", "frame", "map_revision", "start_pose", "end_pose", "distance_m",
        "yaw_delta_rad", "continuous_cover", "sample_count", "maximum_between_sample_point_motion_m",
        "required_cells", "occupied_cells", "unknown_or_stale_cells", "first_blocked_pose", "limitations", "rejected_checks",
        "combined_pose", "initial_module_poses", "separation_target_poses", "carrier_heartbeat",
        "live_AB_carrier_evidence", "initial_root_distance_m", "terminal_root_distance_m",
        "minimum_terminal_root_distance_with_tracking_margin_m", "minimum_peer_distance_m",
        "tracking_margin_m", "declared_constant_support_height", "unknown_shadow_policy",
        "initial_shadow_raster_cells", "fixed_unknown_exemption")), **evidence(row)}
    if isinstance(row, dict):
        if isinstance(row.get("inside_withdrawal_flanks"), dict):
            result["inside_withdrawal_flanks"] = pick(row["inside_withdrawal_flanks"], ("observed",))
        for name in ("blocked_cells", "missing_cells", "stale_cells"):
            if name in row:
                result[name] = copy.deepcopy(row[name][:3])
        if "assessments" in row:
            values = row["assessments"]
            result["assessments"] = ({name: corridor_assessment(x) for name, x in values.items()}
                if isinstance(values, dict) else [corridor_assessment(x) for x in values])
    return result


def corridor(row):
    result = pick(row, ("status", "entered", "split_preference", "map_revision", "scope", "counterfactual"))
    result["turn_assessment"] = corridor_assessment(row["turn_assessment"]) if row.get("turn_assessment") else None
    if isinstance(row.get("onsite_split_preparation"), dict):
        preparation = row["onsite_split_preparation"]
        result["onsite_split_preparation"] = pick(preparation, ("source", "required_because",
            "measured_start_yaw_rad", "proposed_yaw_rad", "same_xy",
            "split_must_be_reassessed_after_actual_motion"))
        if isinstance(preparation.get("sweep_assessment"), dict):
            result["onsite_split_preparation"]["sweep_assessment"] = corridor_assessment(preparation["sweep_assessment"])
    if isinstance(row.get("alignment_assessment"), dict):
        alignment = row["alignment_assessment"]
        result["alignment_assessment"] = {**pick(alignment, ("status", "reason", "target_pose",
            "lateral_offset_m", "heading_correction_rad", "residual_m", "section_count", "map_revision")),
            **evidence(alignment)}
        if isinstance(alignment.get("sweep_assessment"), dict):
            result["alignment_assessment"]["sweep_assessment"] = corridor_assessment(alignment["sweep_assessment"])
    for name in ("split_offer", "advance_offer", "retreat_offer"):
        original = row.get(name, {})
        result[name] = offer(original)
        result[name].update(pick(original, ("scope", "site_preference")))
        if "measurement" in original:
            result[name]["measurement"] = corridor_assessment(original["measurement"])
    result["observation_need"] = {**pick(row.get("observation_need", {}),
        ("status", "reason", "actor", "enabled", "command", "scope", "required_action",
         "unknown_or_stale_cells", "occupied_cells")), **evidence(row.get("observation_need", {}))}
    if "missing_cells" in row.get("observation_need", {}):
        result["observation_need"]["missing_cells"] = copy.deepcopy(row["observation_need"]["missing_cells"][:3])
    result["witnesses"] = {name: {**pick(value, ("pose", "job_id", "site", "scope")), **evidence(value)}
        if isinstance(value, dict) else None for name, value in row.get("witnesses", {}).items()}
    return result


def research_protocol(row):
    result = pick(row, ("kind", "phase", "contract_version", "requirements", "scope", "user_instruction", "original_user_instruction",
                        "active_goal", "topology_choice", "terminal_observation", "recovery"))
    result["progress"] = pick(row.get("progress", {}), ("mapping", "stair_motion_succeeded", "corner_passed_actors",
                                                         "first_actor_exit_clearance", "terminal_observation",
                                                         "team_traversal", "reassembly", "final_entry"))
    result["stages"] = [pick(x, ("id", "label", "status", "completed_at")) for x in row.get("stages", [])]
    result["terrain_offer"] = offer(row.get("terrain_offer", {}))
    if isinstance(row.get("corridor"), dict):
        result["corridor"] = corridor(row["corridor"])
    return result


def flexible(row):
    result = pick(row, ("goal", "completion_scope", "completion_progress", "completion_contract",
                        "traffic_coordination", "execution_observation_needs", "active_intents",
                        "declared_task_regions"))
    result["dock_offer"] = offer(row.get("dock_offer", {}))
    if isinstance(row.get("reconfiguration_offer"), dict):
        result["reconfiguration_offer"] = offer(row["reconfiguration_offer"])
    workflow = row.get("reconfiguration_workflow")
    if isinstance(workflow, dict):
        result["reconfiguration_workflow"] = pick(workflow, (
            "id", "status", "phase", "reason", "blocker", "failure_reason", "epoch", "generation",
            "authority_generation", "started_at", "finished_at", "deadline", "child_job_ids", "cancel_command",
            "initial_epoch", "started", "site_node", "active_children"))
        for key in ("result", "last_result"):
            if isinstance(workflow.get(key), dict):
                result["reconfiguration_workflow"][key] = pick(workflow[key], (
                    "accepted", "status", "reason", "job_id", "time", "epoch", "mode"))
        result["reconfiguration_workflow"]["children"] = [pick(child, (
            "skill", "actor", "job_id", "status", "reason")) for child in workflow.get("children", [])[-4:]]
    result["terrain_execution"] = pick(row.get("terrain_execution", {}),
        ("enabled", "reason", "source", "geometry_authorizes_execution", "unknown_terrain_execution"))
    result["inspection_offers"] = {a: [offer(x) for x in items[:6]] for a, items in row.get("inspection_offers", {}).items()}
    if row.get("research_protocol"):
        result["research_protocol"] = research_protocol(row["research_protocol"])
    return result


_ROOM_KIND = "goal_driven_semantic_room_mission"
_ROOM_COLLECTIONS = ("objects", "places", "support_surfaces", "terrain_candidates", "observation_needs",
                     "regions", "portals", "semantic_objects", "affordances")


def _small_collection(value, *, total=None, upstream_truncated=False):
    pairs = list(value.items()) if isinstance(value, dict) else [
        (row.get("id", str(index)), row) for index, row in enumerate(value or []) if isinstance(row, dict)]
    index = []
    for identifier, row in pairs[:4]:
        if not isinstance(row, dict):
            continue
        entry = {"id": row.get("id", str(identifier)), **pick(row, ("label", "status", "stale"))}
        if "label" not in entry:
            label = row.get("category", row.get("kind"))
            if label is not None:
                entry["label"] = copy.deepcopy(label)
        unknowns = row.get("unknowns", row.get("missing_fields", []))
        if isinstance(unknowns, list) and unknowns:
            entry["unknowns"] = copy.deepcopy(unknowns[:2])
            entry["unknown_count"] = len(unknowns)
        for coordinate in ("observed_position_map_m", "xy", "centroid_map_m", "anchor_xy", "pose"):
            if coordinate in row:
                entry[coordinate] = copy.deepcopy(row[coordinate])
                break
        position = next(([name, entry[name]] for name in ("observed_position_map_m", "xy", "centroid_map_m", "anchor_xy", "pose") if name in entry), None)
        if position is not None and isinstance(position[1], (list, tuple)):
            position[1] = [round(value, 3) if isinstance(value, float) else value for value in position[1]]
        index.append([entry["id"], entry.get("label"), entry.get("status"),
                      [entry.get("unknown_count", 0), entry.get("unknowns", [])], position, entry.get("stale")])
    count = max(len(pairs), total if isinstance(total, int) and not isinstance(total, bool) else 0)
    return {"count": count, "index": index,
            "truncated": bool(upstream_truncated or count > len(index))}


def _small_assumptions(row):
    result = pick(row, ("flat_ground_prior", "ground_z", "grid_resolution", "evidence_ttl_seconds",
                        "navigation_clearance_height_m", "coarse_floorplan", "no_return", "localization",
                        "static_observed_support", "unknown_cells", "live_carrier_sensor_heartbeat_required"))
    if "support_prior" in row or "commissioning_support_prior" in row:
        result["support_prior"] = {"type": "declared_commissioning_fixture_height_reference",
            "sensor_discovery": False, "detail": "query environment/skill tools; no prefabricated free cells"}
    return result


def _small_semantic_map(row):
    return {**pick(row, ("revision", "time", "counts", "truncated", "execution_authorized")),
            "node_ids": copy.deepcopy(row.get("node_ids", [])[:4]),
            "detail_access": "query_environment_item(kind='semantic_map',id='current' or node ID)"}


def _small_environment(row):
    result = pick(row, ("schema_version", "revision", "time", "role", "counts", "unknowns"))
    if "assumptions" in row:
        result["assumptions"] = _small_assumptions(row["assumptions"])
    result["map"] = pick(row.get("map", {}), ("revision", "frame", "resolution_m", "observed_area_m2",
        "observed_cells", "free_cells", "occupied_cells", "unknown_outside_observations", "pose_source"))
    result["elevation"] = pick(row.get("elevation", {}), ("resolution_m", "observed_cells", "stair_candidates",
        "candidate_ids", "height_reference", "traversability", "execution_authorized"))
    for name in _ROOM_COLLECTIONS:
        total = max(row.get("counts", {}).get(name, 0), row.get(name+"_count", 0))
        result[name] = _small_collection(row.get(name, {}), total=total,
                                         upstream_truncated=row.get(name+"_index_truncated", False))
    if "semantic_map" in row:
        result["semantic_map"] = _small_semantic_map(row["semantic_map"])
    if "observed_free_space_place_sampling" in row:
        result["observed_free_space_place_sampling"] = {
            actor: pick(sampling, ("status", "reason", "sampling_policy", "actual_reachable_frontiers",
                "frontier_handoff_candidates", "known_free_vantages_withheld", "preferred_observation_leg_m",
                "repeated_same_epoch_views_excluded", "peer_reserved_goals_excluded", "completion_claim"))
            for actor, sampling in row["observed_free_space_place_sampling"].items()
            if isinstance(sampling, dict)}
    result["detail_access"] = "query_environment_item(kind,id) reads full ROLE-VISIBLE frozen items; omitted details remain unknown and grant no motion"
    return result


def _small_manifest(row):
    result = pick(row, ("ok", "role", "execution", "new_observation", "execution_authorized",
                        "version", "snapshot_time", "snapshot_revision"))
    result["categories"] = {}
    for kind, category in row.get("categories", {}).items():
        ids = copy.deepcopy(category.get("ids", [])[:1])
        result["categories"][kind] = [category.get("status"), category.get("count", 0), ids,
            bool(category.get("index_truncated") or category.get("count", 0) > len(ids))]
    if "semantic_map" in row:
        result["semantic_map"] = _small_semantic_map(row["semantic_map"])
    result["detail_access"] = "query_environment_item(kind,id); read-only role-visible snapshot, no new observation or execution authority"
    return result


def _small_exploration(projected, source, epoch):
    result = copy.deepcopy(projected)
    result["candidates"] = {}
    for actor, rows in source.get("candidates", {}).items():
        # Preserve EVERY offered ID. This room-only pass supersedes the generic
        # first-eight compact list without granting any additional permission.
        result["candidates"][actor] = []
        for row in rows:
            entry = pick(row, ("id", "actor", "kind", "xy", "yaw", "enabled", "reason", "purpose",
                               "entity_id", "task_id", "goal_id", "rotation_only", "command",
                               "gain", "score", "cost", "information_gain", "viewpoint_novelty",
                               "declared_task_region_membership"))
            entry["next_command_template"] = copy.deepcopy(row.get("next_command_template", {
                "skill": "navigate", "actor": actor, "target": row.get("id"), "expected_epoch": epoch,
                "task_id": None, "job_id": None}))
            result["candidates"][actor].append(entry)
    result["candidate_counts"] = {actor: len(rows) for actor, rows in source.get("candidates", {}).items()}
    for actor, row in result.get("scan_actions", {}).items():
        original = source.get("scan_actions", {}).get(actor, {})
        if "reason" in original:
            row["reason"] = original["reason"]
        for name in ("safety", "preparation"):
            if isinstance(original.get(name), dict):
                row[name] = pick(original[name], ("status", "reason", "missing_support_cells",
                    "failed_origin_relocation_m", "minimum_failed_origin_relocation_m"))
    scan_counts = {row.get("budget_counts") for row in result.get("scan_actions", {}).values() if row.get("budget_counts")}
    if len(scan_counts) == 1:
        result["scan_budget_counts"] = scan_counts.pop()
        for row in result.get("scan_actions", {}).values():
            row.pop("budget_counts", None)
    if isinstance(result.get("map"), dict) and "assumptions" in result["map"]:
        result["map"]["assumptions"] = _small_assumptions(result["map"]["assumptions"])
    return result


def _small_room_progress(flexible):
    result = copy.deepcopy(flexible)
    protocol = result.get("research_protocol", {})
    if protocol.get("kind") != _ROOM_KIND:
        return result
    same_progress = result.get("completion_progress") == protocol.get("progress")
    if protocol.get("phase") in ("room_mapping", "initial_independent_mapping", "initial_rendezvous", "platform_approach"):
        not_ready = {"status": "not_yet_ready", "reason": "upper_platform_and_destination_room_entry_pending"}
        protocol.setdefault("progress", {})["terminal_observation"] = not_ready
        if "terminal_observation" in protocol:
            protocol["terminal_observation"] = copy.deepcopy(not_ready)
        if "terminal_observation" in result.get("completion_progress", {}):
            result["completion_progress"]["terminal_observation"] = copy.deepcopy(not_ready)
    mapping = protocol.get("progress", {}).get("mapping", {})
    if isinstance(mapping.get("evidence_ids"), list) and len(mapping["evidence_ids"]) > 2:
        mapping["evidence_id_count"] = len(mapping["evidence_ids"])
        mapping["evidence_ids"] = mapping["evidence_ids"][-2:]
    # Keep the initial split / independent A+B / actual redock requirements
    # visible without resending every frame ID on each decision. Counts and
    # measured motion/status stay intact; omitted citations remain queryable.
    for actor in mapping.get("independent_actors", {}).values():
        if isinstance(actor, dict) and isinstance(actor.get("evidence_ids"), list) and len(actor["evidence_ids"]) > 2:
            actor["evidence_id_count"] = len(actor["evidence_ids"])
            actor["evidence_ids"] = actor["evidence_ids"][-2:]
    # This is an exact same-snapshot local alias, not a substitute for a
    # narrower worker's independently published environment.
    if same_progress:
        result["completion_progress"] = {"reference": "research_protocol.progress"}
    return result


def _focus_rendezvous_candidates(exploration, hint):
    """Focus an input index on current staging; leave physical guards untouched."""
    if not hint or hint.get("next_step") in (None, "workflow_unavailable"):
        return exploration
    step = hint["next_step"]
    before = {actor: len(rows) for actor, rows in exploration.get("candidates", {}).items()}
    for actor, rows in exploration.get("candidates", {}).items():
        if step in ("assemble", "wait_workflow", "plan", "dock") or actor in hint.get("busy_actors", []):
            selected = []
        else:
            staging = set(hint.get("current_staging_candidate_ids", {}).get(actor, []))
            yielding = set(hint.get("current_traffic_yield_candidate_ids", {}).get(actor, []))
            allowed = (staging or yielding) if step == "navigate_current_staging" else yielding
            selected = [row for row in rows if row.get("id") in allowed]
        exploration["candidates"][actor] = selected
    exploration["candidate_counts_before_rendezvous_focus"] = before
    exploration["candidate_counts"] = {actor: len(rows) for actor, rows in exploration.get("candidates", {}).items()}
    exploration["candidate_focus"] = ("assembly_workflow_owns_motion; no_competing_navigation"
        if step in ("assemble", "wait_workflow") else
        "published_current_rendezvous_staging_or_traffic_yield_only; no_new_permission")
    return exploration


def _room_mission_index(result, source_payload):
    """Second-stage room-only prompt index; full tools keep original snapshots."""
    source_mission = source_payload.get("mission", {})
    mission = result["mission"]
    source_view = source_payload.get("view", {})
    view = result["view"]
    role = source_payload.get("agent_role", "coordinator")
    mission_rendezvous = rendezvous_workflow_hint(source_mission, role)
    view_source = {**source_mission, "exploration": source_view.get("exploration", {}),
                   "flexible_topology": source_view.get("flexible_topology", source_mission.get("flexible_topology", {}))}
    view_rendezvous = rendezvous_workflow_hint(view_source, role)
    if "shared_environment" in mission:
        mission["shared_environment"] = _small_environment(source_mission.get("shared_environment", {}))
    if "exploration" in mission:
        mission["exploration"] = _small_exploration(mission["exploration"], source_mission.get("exploration", {}), mission.get("epoch"))
        _focus_rendezvous_candidates(mission["exploration"], mission_rendezvous)
    if "flexible_topology" in mission:
        mission["flexible_topology"] = _small_room_progress(mission["flexible_topology"])
        if mission_rendezvous:
            mission["flexible_topology"]["rendezvous_workflow_hint"] = mission_rendezvous
    if isinstance(mission.get("task_dependencies"), dict):
        dependencies = mission["task_dependencies"]
        for row in dependencies.get("nodes", []):
            for key in ("resource_requirements", "evidence_requirements", "required_capabilities"):
                if row.get(key) == []:
                    row.pop(key)
    # Always use THIS ROLE'S source, including when it differs from public
    # coordinator memory. No non-visible ID/position is imported to a worker.
    if "shared_environment" in source_view:
        view.pop("shared_environment_reference", None)
        view["shared_environment"] = _small_environment(source_view["shared_environment"])
        for name in _ROOM_COLLECTIONS:
            own = source_view["shared_environment"].get(name, {})
            public = source_mission.get("shared_environment", {}).get(name, {})
            own_index = view["shared_environment"].get(name)
            public_index = mission.get("shared_environment", {}).get(name)
            if own == public and own_index.get("index") == public_index.get("index"):
                # Totals can differ after an earlier role-specific truncation.
                # Alias only the proven identical visible rows, keeping this
                # role's own count/truncation instead of importing public totals.
                view["shared_environment"][name] = {"index_reference": "mission.shared_environment."+name+".index",
                    "count": own_index["count"], "truncated": own_index["truncated"]}
        for singleton in ("map", "elevation"):
            if view["shared_environment"].get(singleton) == mission.get("shared_environment", {}).get(singleton):
                view["shared_environment"][singleton] = {"reference": "mission.shared_environment."+singleton}
    if "exploration" in view:
        view["exploration"] = _small_exploration(view["exploration"], source_view.get("exploration", {}), mission.get("epoch"))
        _focus_rendezvous_candidates(view["exploration"], view_rendezvous)
        for actor, rows in list(view["exploration"].get("candidates", {}).items()):
            if rows == mission.get("exploration", {}).get("candidates", {}).get(actor):
                view["exploration"]["candidates"][actor] = {"reference": "mission.exploration.candidates."+actor,
                    "ids": [row["id"] for row in rows]}
        for name in ("map", "navigation_goals"):
            if view["exploration"].get(name) == mission.get("exploration", {}).get(name):
                view["exploration"][name] = {"reference": "mission.exploration."+name}
    if "flexible_topology" in view:
        view["flexible_topology"] = _small_room_progress(view["flexible_topology"])
        if view_rendezvous:
            view["flexible_topology"]["rendezvous_workflow_hint"] = view_rendezvous
    if "assumptions" in view:
        view["assumptions"] = _small_assumptions(source_view.get("assumptions", {}))
    if "environment_manifest" in view:
        view["environment_manifest"] = _small_manifest(view["environment_manifest"])
        manifest_graph = view["environment_manifest"].get("semantic_map")
        if isinstance(manifest_graph, dict) and "reference" not in manifest_graph:
            public_graph = mission.get("shared_environment", {}).get("semantic_map")
            own_graph = view.get("shared_environment", {}).get("semantic_map")
            if public_graph == manifest_graph:
                mission["shared_environment"]["semantic_map"] = {"reference": "view.environment_manifest.semantic_map"}
            if isinstance(own_graph, dict) and all(own_graph.get(key) == manifest_graph.get(key)
                    for key in own_graph if key != "node_ids") and (not own_graph.get("node_ids") or own_graph.get("node_ids") == manifest_graph.get("node_ids")):
                view["shared_environment"]["semantic_map"] = {"reference": "view.environment_manifest.semantic_map"}
    for category in ("regions", "entities", "shared_entities", "measurements"):
        if category in view:
            rows = source_view.get(category, {})
            pairs = list(rows.items()) if isinstance(rows, dict) else []
            view[category] = {"count": len(pairs), "id_status": [[identifier, row.get("status")] for identifier, row in pairs[:4]],
                              "truncated": len(pairs) > 4}
    if "evidence" in view:
        records = source_view.get("evidence", {})
        view["evidence"] = {"count": len(records), "ids": list(records)[-4:]}
    if "agent_messages" in view:
        view["agent_messages"] = [pick(row, ("kind", "message_id", "sender", "recipient", "epoch", "created_at", "status", "actions"))
                                  for row in view["agent_messages"][-3:]]
    if "shared_reports" in view:
        reports = source_view.get("shared_reports", [])
        view["shared_reports"] = {"count": len(reports), "ids": [r.get("id") for r in reports[-4:] if isinstance(r, dict)],
                                  "detail_access": "query published evidence/report tools"}
    original_capabilities = source_view.get("capabilities", {})
    view["capabilities"] = {**pick(original_capabilities, ("validated", "status", "unknown")),
        "detail_access": "evaluate_skill/list_motion_skills reads full policy/control/asset identities and conditional capability; missing remains unknown"}
    for actor in ("A", "B", "AB"):
        if isinstance(original_capabilities.get(actor), dict):
            view["capabilities"][actor] = pick(original_capabilities[actor], ("actor", "morphology", "profile", "step_height_m", "motion_resources", "independent_viewpoint_motion"))
    if isinstance(view.get("graph"), dict):
        view["graph"] = {**pick(view["graph"], ("node_count", "edge_count")),
            "detail_access": "evaluate_route(actor,current_candidate_id); no path is authorized by this index"}
    if isinstance(view.get("robot_services"), dict):
        services = source_view.get("robot_services", {})
        view["robot_services"] = {"resident_services": {name: pick(row, ("status", "slam"))
                for name, row in services.get("resident_services", {}).items()},
            "available_actions": [name for name, row in services.get("actions", {}).items() if row.get("available_actors")],
            "rendezvous_workflow_hint": copy.deepcopy(view_rendezvous),
            "detail_access": "query_robot_services reads full role-scoped skill/resource contract"}
    result["prompt_projection"]["room_index_version"] = 1
    result["prompt_projection"]["collection_index_row_fields"] = ["id", "label", "status", "unknowns_count_and_first_fields", "position_field_and_value", "stale"]
    result["prompt_projection"]["manifest_category_fields"] = ["status", "total", "first_ids", "truncated"]
    result["prompt_projection"]["non_executable_index_position_rounding_digits"] = 3
    result["prompt_projection"]["omitted_details"] = "query_environment_item and execution tools retain the original role snapshot"
    return result


def compact_payload(payload):
    """Preserve action IDs, live guards and unknowns; remove service replicas."""
    result = pick(payload, ("agent_role", "perception_revision", "vision_enabled", "worker_proposals"))
    mission = payload["mission"]
    result["mission"] = pick(mission, ("time", "mode", "epoch", "robots", "fatal_error", "task_intent",
        "observation_protocol", "execution_backend", "authority", "authority_generation", "task_dependencies"))
    result["mission"]["tasks"] = [pick(x, ("id", "node", "target_id", "requires", "status", "depends_on",
        "verification", "completed_at")) for x in mission.get("tasks", [])]
    result["mission"]["active_jobs"] = [pick(x, ("id", "actor", "skill", "phase", "status", "started", "timeout",
        "progress", "waiting", "command", "resources")) for x in mission.get("active_jobs", [])]
    result["mission"]["recent_results"] = [{**pick(x, ("time", "type", "job_id", "skill", "actor", "status",
        "reason", "policy_restored")), **evidence(x)} for x in mission.get("recent_results", [])[-6:]]
    result["mission"]["parameters"] = pick(mission.get("parameters", {}), ("minimum_separation", "position_tolerance",
        "yaw_tolerance", "dock_surface_gap_max", "minimum_height", "minimum_upright"))
    projections = (("exploration", exploration), ("flexible_topology", flexible), ("shared_environment", shared_environment))
    for key, projector in projections:
        if key in mission:
            result["mission"][key] = projector(mission[key])
    result["mission"]["dock_alignment"] = pick(mission.get("dock_alignment", {}),
        ("ready", "failed_predicates", "surface_gap", "lateral_error", "vertical_error", "yaw_error"))
    view = payload.get("view", {})
    result["view"] = pick(view, ("self", "assumptions", "regions", "evidence", "entities", "shared_entities",
                                 "measurements", "shared_reports", "index_only", "robot_services", "environment_manifest"))
    if "environment_manifest" not in result["view"]:
        identity = view.get("self", {}).get("identity", view.get("self", {}).get("actor", payload.get("agent_role", "coordinator")))
        result["view"]["environment_manifest"] = SharedEnvironmentService(identity, view, mission).manifest()
    result["view"]["capabilities"] = pick(view.get("capabilities", {}),
        ("validated", "status", "source", "unknown", "motion_skills_query", "limits_are_claims", "policy", "step_height"))
    for actor in ("A", "B", "AB"):
        value = view.get("capabilities", {}).get(actor)
        if isinstance(value, dict):
            result["view"]["capabilities"][actor] = {k: copy.deepcopy(v) for k, v in value.items()
                if isinstance(v, (str, int, float, bool, type(None)))}
    result["view"]["capabilities"]["detail_access"] = "evaluate_skill and list_motion_skills retain full conditional validation; missing capability is not permission"
    result["view"]["motion_skills"] = [pick(x, ("id", "segment_id", "actor", "skill", "enabled", "reason", "profile",
        "start_node", "end_node", "source", "evidence_ids")) for x in view.get("motion_skills", [])]
    graph = view.get("graph", {})
    current = result["mission"].get("exploration", {}).get("candidates", {})
    identifiers = {x["id"] for rows in current.values() for x in rows if "id" in x}
    edges = [pick(x, ("a", "b", "blocked", "status", "state", "requires", "source", "motion_skill_only"))
             for x in graph.get("edges", []) if x.get("a") in identifiers or x.get("b") in identifiers]
    result["view"]["graph"] = {"node_count": len(graph.get("nodes", {})), "edge_count": len(graph.get("edges", [])),
        "current_candidate_edge_states": edges,
        "detail_access": "evaluate_route reads full role-scoped graph; navigate only to currently offered IDs"}
    for actor, rows in current.items():
        for item in rows:
            item["route_query"] = {"name": "evaluate_route", "arguments": {"actor": actor, "target": item.get("id")}}
            item["route_index"] = [x for x in edges if x.get("a") == item.get("id") or x.get("b") == item.get("id")]
            item["next_command_template"] = {"skill": "navigate", "actor": actor, "target": item.get("id"),
                "expected_epoch": mission.get("epoch"), "task_id": None, "job_id": None}
            item["command_is_proposal_executor_must_recheck"] = True
    # Do not substitute a public coordinator service for a narrower worker view.
    for key, projector in projections:
        if key in view and view[key] != mission.get(key):
            result["view"][key] = projector(view[key])
        elif key in view:
            result["view"][key + "_reference"] = "mission." + key
    result["view"]["agent_messages"] = [pick(x, ("kind", "message_id", "sender", "recipient", "epoch", "created_at",
        "observed_at", "source_decision_id", "status", "actions", "reason")) for x in view.get("agent_messages", [])[-6:]]
    handover = payload.get("topology_handover", {})
    result["topology_handover"] = pick(handover, ("from", "to", "time", "mode", "epoch", "generation",
        "active_workers", "authority_generation", "feedback_barrier_time", "private_contexts_transferred", "authority", "invalidated"))
    result["topology_handover"]["failure_summary"] = copy.deepcopy(handover.get("failure_summary", [])[-3:])
    result["topology_handover"]["evidence_refs"] = copy.deepcopy(handover.get("evidence_refs", [])[-4:])
    if isinstance(handover.get("handover"), dict):
        result["topology_handover"]["handover"] = pick(handover["handover"],
            ("from_mode", "to_mode", "from_epoch", "to_epoch", "time", "reason", "source"))
    result["prompt_projection"] = {"profile": "compact", "full_snapshot_retained_by_tools": True,
        "not_execution_authority": True, "detail_omission_is_not_free_space_or_permission": True}
    if mission.get("flexible_topology", {}).get("research_protocol", {}).get("kind") == _ROOM_KIND:
        result = _room_mission_index(result, payload)
    return result
