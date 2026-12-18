"""Bounded ordinary navigation proposals sampled from actually observed floor.

Eight map-bearing sectors provide representative distant known places even
when exploration frontiers are empty. They are not visited poses, rooms,
scene waypoints or permission to cross unknown cells.
"""
from __future__ import annotations

import math

FREE_PLACE_OFFER_LEASE_SECONDS = 15.


def _current_offer(mission, actor, key, xy, row, lease_seconds):
    """Reuse only the exact live cell binding during its original offer lease."""
    goal_id = f"observed_free_space_place:{actor}:{key[0]}:{key[1]}"
    previous = getattr(mission, "_observed_free_places", {}).get(goal_id)
    goal = mission.navigation_goals.get(goal_id)
    if not previous or not goal:
        return None
    started = previous.get("offer_started_at")
    if (not isinstance(started, (int, float)) or isinstance(started, bool)
            or not math.isfinite(started) or not 0 <= mission.time-started <= lease_seconds
            or previous.get("offer_lease_seconds") != lease_seconds
            or previous.get("actor") != actor or previous.get("xy") != list(xy)
            or previous.get("geometry", {}).get("cell") != list(key)
            or previous.get("geometry", {}).get("resolution_m") != mission.shared_map.resolution
            or previous.get("goal_version") != goal.get("version")
            or goal.get("source") != "observed_free_space_place" or goal.get("actors") != [actor]
            or goal.get("pose") != previous.get("pose") or goal["pose"][:2] != list(xy)
            or goal.get("observation_epoch") != row.get("epoch")
            or goal.get("planning_epoch") != mission.epoch
            or goal.get("planning_generation") != mission.authority_generation):
        return None
    return previous


def observed_free_space_places(mission, actor):
    shared, now = mission.shared_map, mission.time
    lease_seconds = mission.exploration_config.get(
        "observed_free_place_offer_lease_seconds", FREE_PLACE_OFFER_LEASE_SECONDS)
    task_distance = mission.exploration_config.get("initial_mapping_goal_distance_m")
    if (task_distance is not None and (isinstance(task_distance, bool)
            or not isinstance(task_distance, (int, float)) or not math.isfinite(task_distance)
            or task_distance <= 0.)):
        raise ValueError("initial_mapping_goal_distance_m must be null or finite and positive")
    local_mapping = (getattr(mission, "_require_initial_split_mapping", False) and
        getattr(mission, "_research_phase", None) in ("room_mapping", "initial_independent_mapping"))
    # Mapping is driven by real free/unknown boundaries. The former 1.4m
    # demonstration radius must not turn coverage into short mileage loops.
    if local_mapping:
        task_distance = 2.5
    task_band = [1.8, 3.2] if local_mapping else None
    doorway = getattr(mission, "doorway", None)
    stay_inside = bool(local_mapping and getattr(mission, "entry_crossed", False) and doorway
        and getattr(mission, "deployment_pose", None) is not None)
    if any(job.get("actor")==actor for job in mission.jobs.values()):
        return [],{"status":"waiting","reason":"KEEP_EXECUTING_TARGET_UNCHANGED"}
    if not shared._carrier_heartbeat(actor,now).get("fresh"):
        return [],{"status":"unknown","reason":"OWN_FRESH_CARRIER_ACQUISITION_REQUIRED"}
    start=mission._measured[actor]["pose"]
    peer_goals = [job["goal_xy"] for job in mission.jobs.values()
        if job.get("skill") == "navigate" and job.get("actor") != actor and job.get("goal_xy") is not None]
    if local_mapping:
        excluded = [xy for xy, stamp in getattr(mission, "_failed_goals", {}).values()
            if now-stamp < mission.exploration_config["frontier_goal_holdoff_seconds"]]
        frontiers = shared.frontiers(actor, start[:2], now=now, excluded=excluded, limit=12)
        available = []
        for frontier in frontiers:
            if frontier.get("gain", 0) < mission.exploration_config["minimum_frontier_gain"]:
                continue
            forward = mission._deployment_coordinates(frontier["xy"])[0]
            if (stay_inside and forward < doorway["forward_m"]+.4
                    or mission.mode == "COMBINED" and forward < .4
                    or any(math.dist(frontier["xy"], xy) < mission.exploration_config["frontier_goal_separation_m"]
                           for xy in peer_goals)
                    or now-getattr(mission, "_visited_goals", {}).get(actor+":"+frontier["id"], -math.inf) < 8.):
                continue
            plan = mission._observed_goal_plan(actor, {"xy": frontier["xy"], "yaw": frontier["yaw"],
                "kind": "observed_frontier", "epoch": mission.epoch})
            if plan.get("status") == "clear" and all(shared.navigation_check(actor,a,b,now=now,
                    require_fresh=True)["status"] == "clear" for a,b in zip(plan["path"],plan["path"][1:])):
                available.append({key:frontier[key] for key in ("id","xy","gain","cost")})
        if available:
            return [], {"status": "frontiers_available", "reason": "PREFER_CURRENT_REACHABLE_INFORMATION_FRONTIERS",
                "sampling_policy": "initial_mapping_actual_frontiers_first", "actual_reachable_frontiers": len(available),
                "frontier_handoff_candidates": available[:8], "known_free_vantages_withheld": True,
                "preferred_observation_leg_m": 2.5, "map_revision": shared.revision,
                "free_cells_created": 0, "new_sensor_observations": 0,
                "completion_claim": False}
    visits = getattr(getattr(mission, "visited_observation_places", None), "records", {})
    previous_views = [place["pose"] for place in visits.values() if local_mapping
        and place.get("epoch") == mission.epoch and place.get("source_actor") in ("A", "B", "AB")
        and isinstance(place.get("pose"), (list, tuple)) and len(place["pose"]) >= 3]
    repeated_views = 0
    allowed,_,_=shared._planning_cells(actor)
    sectors=[[] for _ in range(8)]
    for key,row in shared.shared_grid.items():
        if (key not in allowed or row.get("state")!="free" or row.get("conflict")
                or not isinstance(row.get("evidence_id"),str) or not row["evidence_id"]):
            continue
        stamp,height=row.get("time"),row.get("height",0.)
        if (not isinstance(stamp,(int,float)) or not math.isfinite(stamp) or stamp>now
                or not isinstance(height,(int,float)) or not math.isfinite(height) or abs(height)>.04):
            continue
        if not shared.config["static_observed_support"] and now-stamp>shared.config["ttl"]:
            continue
        xy=shared.cell_xy(key);distance=math.dist(start[:2],xy)
        if distance<=max(.35,2*mission.parameters["position_tolerance"]):
            continue
        if local_mapping and not task_band[0]-1e-9 <= distance <= task_band[1]+1e-9:
            continue
        if stay_inside and mission._deployment_coordinates(xy)[0] < doorway["forward_m"]+shared._radius(actor):
            continue
        if local_mapping and any(math.dist(xy, goal) < mission.exploration_config["frontier_goal_separation_m"]
                for goal in peer_goals):
            continue
        support=getattr(mission,"support_map",None)
        if support is not None and abs(support.height_at(start[:2])-support.height_at(xy))>1e-8:
            continue
        bearing=math.atan2(xy[1]-start[1],xy[0]-start[0])
        if local_mapping and any(math.dist(xy, view[:2]) < .6 and
                abs(math.atan2(math.sin(bearing-view[2]), math.cos(bearing-view[2]))) < math.pi/4
                for view in previous_views):
            repeated_views += 1
            continue
        sector=int(((bearing+math.pi/8)%(2*math.pi))/(math.pi/4))
        sectors[sector].append((distance,key,xy,bearing,row))
    places=[];checks=[]
    for sector,rows in enumerate(sectors):
        # Cover far-to-near radial bands. Picking eight neighbouring cells
        # from one distant disconnected room would hide all reachable prefixes.
        samples=[]
        if local_mapping:
            ranked = sorted(rows, key=lambda item: (abs(item[0]-task_distance), abs(math.atan2(
                math.sin(item[3]-sector*math.pi/4), math.cos(item[3]-sector*math.pi/4))), item[1]))
            # Preserve an existing exact offered binding for its ordinary
            # lease; the task radius is a preference, never a moving target.
            retained = [item for item in ranked if _current_offer(mission, actor, item[1], item[2], item[4], lease_seconds)]
            samples = (retained[:1]+[item for item in ranked if not retained or item[1] != retained[0][1]])[:8]
        else:
            farthest=max((row[0] for row in rows),default=0.)
            nearest=max(.35,2*mission.parameters["position_tolerance"])
            for band in reversed(range(8)):
                lower=nearest+(farthest-nearest)*band/8
                upper=nearest+(farthest-nearest)*(band+1)/8
                options=[item for item in rows if lower-1e-9<=item[0]<=upper+1e-9]
                if options:
                    samples.append(min(options,key=lambda item:(abs(math.atan2(
                        math.sin(item[3]-sector*math.pi/4),math.cos(item[3]-sector*math.pi/4))),-item[0],item[1])))
        for distance,key,xy,bearing,row in samples:
            goal_id=f"observed_free_space_place:{actor}:{key[0]}:{key[1]}"
            previous = _current_offer(mission, actor, key, xy, row, lease_seconds)
            # Freeze the complete target BEFORE planning it. A tiny measured
            # body drift must not turn one cell into a new desired orientation.
            pose = list(previous["pose"]) if previous else [*xy, bearing]
            offered_at = previous["offer_started_at"] if previous else now
            candidate={"xy":pose[:2],"yaw":pose[2],"kind":"observed_navigation_goal","epoch":mission.epoch}
            plan=mission._observed_goal_plan(actor,candidate)
            reason=plan.get("reason")
            clear=plan.get("status")=="clear"
            if clear:
                for a,b in zip(plan["path"],plan["path"][1:]):
                    measured=shared.navigation_check(actor,a,b,now=now,require_fresh=True)
                    if measured["status"]!="clear":
                        clear=False;reason=measured["reason"];break
            checks.append({"sector":sector,"cell":list(key),"status":"clear" if clear else plan.get("status","unknown"),"reason":reason})
            if not clear:
                continue
            places.append({"id":goal_id,"goal_id":goal_id,"actor":actor,"xy":list(xy),"pose":pose,
                "kind":"observed_free_space_place","real_visited":False,"hypothesis":False,
                "semantic_label":"unknown","semantic_region_hypothesis":None,
                "source":"actual_observed_free_shared_grid_cell_not_a_visited_pose",
                "source_actor":row.get("carrier",row.get("actor")),"epoch":row["epoch"],"time":row["time"],
                "evidence_ids":[row["evidence_id"]],"geometry":{"cell":list(key),"resolution_m":shared.resolution},
                "bearing_sector":sector,"sector_count":8,"planning_epoch":mission.epoch,
                "planning_generation":mission.authority_generation,"current_route_checked_at":now,
                "offer_started_at":offered_at,"offer_expires_at":offered_at+lease_seconds,
                "offer_lease_seconds":lease_seconds,
                "current_body_radius_m":shared._radius(actor),"execution_authorized":False,
                "scope":"measured_floor_cell_and_current_ordinary_route; not_semantic_room_or_physical_body_certification"})
            if local_mapping:
                places[-1].update(candidate_purpose="new_observation_vantage_after_no_reachable_frontier",
                    preferred_observation_leg_m=2.5, expected_information_gain="unknown_until_actual_acquisition",
                    previous_same_epoch_view_near_same_heading=False,
                    unknown_space_marked_free=False)
            break
    return places,{"status":"candidate" if places else "unknown","reason":"OBSERVED_FREE_CELL_SECTOR_ROUTE_SAMPLING",
        "sector_count":8,"maximum_samples_per_sector":8,"checked":len(checks),"checks":checks,
        "sampling_policy": "initial_mapping_new_vantages_after_no_reachable_frontier" if local_mapping else "far_to_near_radial_bands",
        "actual_reachable_frontiers": 0 if local_mapping else None,
        "repeated_same_epoch_views_excluded": repeated_views,
        "peer_reserved_goals_excluded": bool(local_mapping and peer_goals),
        "completion_claim": False,
        "initial_mapping_goal_distance_m": task_distance if local_mapping else None,
        "task_distance_band_m": task_band, "observed_entry_task_side_filter": stay_inside,
        "map_revision":shared.revision,"free_cells_created":0,"new_sensor_observations":0}
