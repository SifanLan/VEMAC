"""Bounded semantic topology projected from published observations, without IO.

Places are measured visited viewpoints; regions/portals are conservative online
geometric hypotheses when supplied by the RGB-D semantic memory. Edges describe
observations, hypotheses or historical transitions, never navigation permission.
The existing world memory and execution runtime remain the authoritative stores.
"""
from __future__ import annotations

import copy
import math

from .semantic_mapping import semantic_family, semantic_relevance


def _rows(value):
    if isinstance(value, dict):
        return [(str(key), row) for key, row in value.items() if isinstance(row, dict)]
    if isinstance(value, (tuple, list)):
        return [(str(row.get('id', i)), row) for i, row in enumerate(value) if isinstance(row, dict)]
    return []


def _finite_vector(value):
    return (isinstance(value, (list, tuple)) and 2 <= len(value) <= 4
            and all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) for x in value))


def _proof(row):
    return {key: copy.deepcopy(row[key]) for key in
            ('time', 'observed_at', 'last_seen', 'epoch', 'stale', 'conflict', 'position_status') if key in row} | {
        'provenance_source': row.get('source', 'unknown'),
        'evidence_ids': list(row.get('evidence_ids', []))[-8:],
        'sources': list(row.get('sources', []))[:6],
        'confidence': 'unknown_not_calibrated'}


def semantic_map_index(graph):
    return {key: copy.deepcopy(graph[key]) for key in
            ('schema_version', 'revision', 'time', 'frame', 'version', 'counts', 'truncated',
             'hierarchy', 'semantic_scope', 'selection_policy', 'execution_authorized') if key in graph} | {
        'node_ids': [node['id'] for node in graph.get('nodes', [])][:8],
        'region_ids': [n['id'] for n in graph.get('nodes', []) if n['type'] == 'region'][:6],
        'portal_ids': [n['id'] for n in graph.get('nodes', []) if n['type'] == 'portal'][:6],
        'detail_access': "query_environment_item(kind='semantic_map',id='current' or listed node ID)"}


def _selection_rank(row, mission, now):
    """Rank published hypotheses; selection never supplies missing evidence."""
    pending = next((task for _,task in _rows(mission.get('tasks', []))
                    if task.get('status') not in ('done', 'complete', 'completed')), {})
    phase = mission.get('research_protocol', {}).get('phase', '')
    if not phase:
        phase = mission.get('flexible_topology', {}).get('research_protocol', {}).get('phase', '')
    target = (str(pending.get('id', ''))+' '+str(pending.get('target_id', ''))+' '+str(phase)).lower()
    family = semantic_family(row.get('category', row.get('label', row.get('kind', ''))))
    relevant = 0
    if any(token in target for token in ('platform', 'stair', 'terrain', '楼梯', '高台')):
        relevant = 3 if family in ('stairs', 'platform') else 0
    elif any(token in target for token in ('corridor', 'terminal', 'room', '通道', '房间')):
        relevant = 3 if family in ('doorway', 'corridor') else 0
    if row.get('entity_id') and row.get('entity_id') == pending.get('target_id'):
        relevant = 5
    seen = row.get('last_seen', row.get('time', row.get('updated_at', 0.)))
    seen = float(seen) if isinstance(seen, (int,float)) and math.isfinite(seen) else 0.
    fresh = not row.get('stale', False)
    evidence_count = row.get('observation_count', len(row.get('evidence_ids', [])))
    return relevant, fresh, semantic_relevance(family), seen, evidence_count


def build_semantic_map(view, mission=None, *, max_nodes=32, max_edges=64):
    """Select small typed records; do not discover objects or fill map cells."""
    mission = mission or {}
    env = view.get('shared_environment', {})
    now = mission.get('time', env.get('time'))
    version = {'environment_revision': env.get('revision'),
               'map_revision': env.get('map', {}).get('revision'),
               'epoch': mission.get('epoch'),
               'authority_generation': mission.get('authority', {}).get('generation')}
    nodes, edges, lookup = [], [], {}
    proposed_nodes = proposed_edges = 0

    def node(identifier, kind, label, row, *, epistemic='direct_observed'):
        nonlocal proposed_nodes
        proposed_nodes += 1
        if len(nodes) >= max_nodes:
            return
        row = dict(row)
        latest = row.get('latest_viewpoint', {})
        for key in ('time', 'epoch', 'carrier'):
            if key not in row and key in latest:
                row[key] = latest[key]
        geometry = {key: copy.deepcopy(row[key]) for key in
                    ('observed_position_map_m', 'xy', 'pose', 'centroid_map_m',
                     'visible_bounds_xy_m', 'height_at_centroid_m', 'observed_riser_m',
                     'step_height_m', 'step_count', 'riser_height_m', 'visible_width_span_m',
                     'visible_bounds_map_m', 'observed_area_m2', 'observed_cell_count') if key in row}
        entry = {'id': identifier, 'type': kind, 'kind': kind, 'label': str(label)[:100],
                 'frame': row.get('frame', 'map'), 'status': row.get('status', 'recorded'),
                 'epistemic_status': epistemic, 'geometry': geometry, **_proof(row),
                 'unknowns': list(row.get('unknowns', row.get('missing_fields', [])))[:8]}
        for key in ('entity_id', 'indicator_state', 'category', 'active', 'requires', 'busy', 'task_id',
                    'region_id', 'connected_region_ids', 'association', 'observation_count', 'position_time',
                    'position_epoch', 'epochs', 'current_action_qualification'):
            if key in row:
                entry[key] = copy.deepcopy(row[key])
        nodes.append(entry)
        lookup[identifier] = entry

    def edge(source, predicate, target, row=None, *, epistemic='direct_observed'):
        nonlocal proposed_edges
        proposed_edges += 1
        if len(edges) >= max_edges or source not in lookup or target not in lookup:
            return
        edges.append({'id': f'{source}|{predicate}|{target}', 'source': source, 'target': target,
                      'predicate': predicate, 'epistemic_status': epistemic,
                      'execution_authorized': False, **_proof(row or {})})

    # Telemetry and task contracts have their own provenance, not camera labels.
    for actor, state in _rows(mission.get('robots', {})):
        if state.get('active'):
            node('robot:'+actor, 'robot', actor, {**state, 'time': now, 'source': 'published_runtime_telemetry'},
                 epistemic='runtime_measured')
    for key, row in _rows(mission.get('tasks', []))[:4]:
        node('task:'+key, 'task', key, {**row, 'time': now, 'source': 'published_task_contract'},
             epistemic='declared_task')
    groups = (('regions', 'region', 4, 'geometric_hypothesis'),
              ('portals', 'portal', 3, 'hypothesis'),
              ('semantic_objects', 'semantic_object', 5, 'image_detection_with_optional_depth'),
              ('objects', 'object', 4 if env.get('semantic_memory') else 8, 'direct_observed'),
              ('places', 'place', 3 if env.get('semantic_memory') else 8, 'direct_observed'),
              ('terrain_candidates', 'terrain', 5, 'hypothesis'),
              ('support_surfaces', 'surface', 3, 'direct_observed'),
              ('structural_layers', 'structure', 2, 'image_category_region_hypothesis'))
    for collection, kind, cap, epistemic in groups:
        all_rows = _rows(env.get(collection, {}))
        if collection in ('regions', 'portals', 'semantic_objects', 'structural_layers', 'terrain_candidates'):
            all_rows = sorted(all_rows, key=lambda pair: _selection_rank(pair[1], mission, now), reverse=True)
        for key, row in all_rows[:cap]:
            label = row.get('label') or row.get('entity_id') or row.get('category') or row.get('kind', key)
            identifier = key if kind in ('region', 'portal', 'semantic_object', 'structure') and key.startswith(kind+':') else kind+':'+key
            node(identifier, kind, label, row, epistemic=epistemic)
        proposed_nodes += max(0, len(all_rows)-cap)
    for key, row in _rows(env.get('semantic_relations', {})):
        edge(str(row.get('source')), str(row.get('predicate')), str(row.get('target')), row, epistemic='hypothesis')
    for key, row in _rows(env.get('place_edges', {})):
        edge('place:'+str(row.get('a')), 'historical_transition_not_current_route',
             'place:'+str(row.get('b')), row, epistemic='historical_observation')
    for key, row in _rows(env.get('objects', {})):
        for place in row.get('place_ids', []):
            edge('object:'+key, 'observed_from', 'place:'+str(place), row)
    for key, row in _rows(env.get('terrain_candidates', {})):
        for field in ('lower_surface_id', 'upper_surface_id', 'lower_patch_id', 'upper_patch_id'):
            if field in row:
                edge('terrain:'+key, field, 'surface:'+str(row[field]), row, epistemic='hypothesis')
    for actor, state in _rows(mission.get('robots', {})):
        pose = state.get('pose')
        if not state.get('active') or not _finite_vector(pose):
            continue
        nearby = []
        for key, row in _rows(env.get('places', {})):
            xy = row.get('xy', row.get('pose'))
            if _finite_vector(xy):
                nearby.append((math.dist(pose[:2], xy[:2]), key, row))
        if nearby and min(nearby, key=lambda x: x[0])[0] <= 1.:
            _, place, row = min(nearby, key=lambda x: x[0])
            edge('robot:'+actor, 'geometric_near_not_room_membership', 'place:'+place, row, epistemic='hypothesis')
    by_entity = {row.get('entity_id', key): 'object:'+key for key, row in _rows(env.get('objects', {}))}
    for key, row in _rows(mission.get('tasks', [])):
        target = by_entity.get(row.get('target_id'))
        if target:
            edge('task:'+key, 'declared_inspection_target', target, row, epistemic='declared_task')
        for dependency in row.get('depends_on', []):
            edge('task:'+key, 'depends_on', 'task:'+str(dependency), row, epistemic='declared_task')
    graph = {'schema_version': 1, 'revision': env.get('revision'), 'time': now, 'frame': 'map',
             'version': version, 'nodes': nodes, 'edges': edges,
             'counts': {'nodes': len(nodes), 'edges': len(edges),
                        'by_type': {kind: sum(n['type'] == kind for n in nodes)
                                    for kind in ('robot', 'task', 'region', 'portal', 'semantic_object', 'structure', 'place', 'object', 'terrain', 'surface')}},
             'truncated': bool(env.get('summary_truncated') or env.get('semantic_memory', {}).get('truncated') or proposed_nodes > len(nodes)
                               or proposed_edges > len(edges)),
             'hierarchy': {'floor_labels': 'unknown_not_segmented',
                           'room_labels': ('observed_geometric_region_hypotheses_not_functional_rooms' if env.get('regions') else 'unknown_not_segmented'),
                           'places_mean': 'visited_viewpoints_not_rooms'},
             'semantic_scope': ('persistent_multiview_image_instances_and_observed_region_portal_hypotheses' if env.get('semantic_memory') else
                                'published_detector_objects_and_geometric_hypotheses; open_vocabulary_frontend_not_connected'),
             'frontend': copy.deepcopy(env.get('semantic_memory', {}).get('frontend', {})),
             'execution_authorized': False,
             'selection_policy': 'current_pending_goal_relevance_then_freshness_category_time_evidence',
             'limits': {'max_nodes': max_nodes, 'max_edges': max_edges,
                        'source': 'role_visible_published_records_only', 'completeness': 'partial'},
             'unknowns': ['unseen_rooms_and_objects', 'current_route_traversability', 'load_bearing_support']}
    return graph


def semantic_subgraph(graph, identifier='current'):
    """One-hop query with no dangling edges; absence in this partial graph is unknown."""
    if identifier == 'current':
        return copy.deepcopy(graph)
    nodes = {row['id']: row for row in graph.get('nodes', [])}
    if identifier not in nodes:
        return None
    edges = [row for row in graph.get('edges', []) if identifier in (row['source'], row['target'])]
    ids = {identifier} | {row[key] for row in edges for key in ('source', 'target')}
    result = {key: copy.deepcopy(value) for key, value in graph.items() if key not in ('nodes', 'edges', 'counts')}
    result.update(query_node=identifier, nodes=[copy.deepcopy(row) for key, row in nodes.items() if key in ids],
                  edges=copy.deepcopy(edges), counts={'nodes': len(ids), 'edges': len(edges)})
    return result


def publish_semantic_maps(observation):
    """Publish at the same frozen boundary used by agents and the recorder."""
    public = {key: observation[key] for key in ('time', 'epoch', 'authority', 'robots', 'tasks', 'topology_snapshot', 'research_protocol', 'flexible_topology')
              if key in observation}
    coordinator = None
    for role, view in observation.get('perception', {}).get('roles', {}).items():
        if not isinstance(view.get('shared_environment'), dict):
            continue
        memory = view.get('semantic_memory')
        if isinstance(memory, dict):
            env = view['shared_environment']
            env['semantic_memory'] = memory
            for source, target in (('regions', 'regions'), ('portals', 'portals'), ('objects', 'semantic_objects'), ('structures', 'structural_layers'),
                                   ('relations', 'semantic_relations'), ('affordances', 'affordances')):
                env[target] = memory.get(source, {})
        graph = build_semantic_map(view, public)
        view['shared_environment']['semantic_map'] = graph
        if role == 'coordinator':
            coordinator = graph
    if coordinator is not None and isinstance(observation.get('shared_environment'), dict):
        source = observation['perception']['roles']['coordinator']['shared_environment']
        for name in ('semantic_memory', 'regions', 'portals', 'semantic_objects', 'structural_layers', 'semantic_relations', 'affordances'):
            if name in source:
                observation['shared_environment'][name] = source[name]
        observation['shared_environment']['semantic_map'] = coordinator
    return observation
