"""Compaction must preserve tool access, scope, guards and failure triggers."""
import copy
import json
import unittest

from mission_sim.grounded_controller import GroundedLLMController, SnapshotTools
from mission_sim.llm import ResponsesClient
from mission_sim.prompt_projection import compact_payload


def fixture():
    shared = {"revision": 7, "unknowns": ["unseen landing"], "assumptions": {"ideal_pose": True},
              "terrain_candidates": {"stairs": {"id": "stairs", "status": "partial",
                  "execution_authorized": False, "evidence_ids": ["own-1"],
                  "observed_riser_m": .14, "raw_samples": list(range(1000))}}}
    view = {"self": {"identity": "A"}, "graph": {"nodes": {}, "edges": []},
            "regions": {}, "evidence": {}, "shared_environment": copy.deepcopy(shared)}
    protocol = {"phase": "narrow_corner", "progress": {"first_actor_exit_clearance": {"verified": False}}}
    mission = {"time": 12., "mode": "SPLIT", "epoch": 3,
        "robots": {"A": {"active": True}, "B": {"active": True}}, "tasks": [], "recent_results": [],
        "shared_environment": copy.deepcopy(shared), "flexible_topology": {"research_protocol": protocol},
        "exploration": {"candidates": {"A": [{"id": "observed-only", "path": [[0, 0], [1, 0]],
                           "epoch": 3, "source": "onboard", "enabled": False, "reason": "unknown support"}]}}}
    return {"agent_role": "A", "mission": mission, "view": view,
            "topology_handover": {"from": {"mode": "COMBINED"}, "to": {"mode": "SPLIT"},
                                  "private_contexts_transferred": False}}


class ProjectionTests(unittest.TestCase):
    def test_no_mutation_and_unknown_disabled_candidate_survives(self):
        data = fixture(); before = copy.deepcopy(data)
        projected = compact_payload(data)
        self.assertEqual(before, data)
        row = projected["mission"]["exploration"]["candidates"]["A"][0]
        self.assertFalse(row["enabled"])
        self.assertEqual(row["reason"], "unknown support")
        self.assertEqual(row["id"], "observed-only")
        self.assertNotIn("path", row)
        self.assertEqual(projected["mission"]["shared_environment"]["unknowns"], ["unseen landing"])
        self.assertEqual(projected["topology_handover"]["from"]["mode"], "COMBINED")
        self.assertFalse(projected["topology_handover"]["private_contexts_transferred"])

    def test_full_read_only_terrain_remains_queryable_and_role_scoped(self):
        data = fixture(); projected = compact_payload(data)
        index = projected["mission"]["shared_environment"]["terrain_candidates"]["stairs"]
        self.assertNotIn("raw_samples", index)
        self.assertFalse(index["execution_authorized"])
        tools = SnapshotTools("A", data["view"], data["mission"])
        queried, image = tools.run("query_shared_environment", {"kind": "terrain", "id": "stairs"})
        self.assertEqual(queried["item"]["observed_riser_m"], .14)
        self.assertEqual(len(queried["item"]["raw_samples"]), 1000)
        self.assertFalse(queried["new_observation"])
        self.assertEqual(queried["execution"], "READ_ONLY")
        self.assertIsNone(image)
        missing, _ = tools.run("query_shared_environment", {"kind": "terrain", "id": "not-visible"})
        self.assertEqual(missing["status"], "unknown")

    def test_rendezvous_failure_keeps_current_blocker_separate_from_historical_search(self):
        data = fixture()
        diagnostics = {"observed_at": 10., "map_revision": 4,
                       "stage_counts": {"start_blocked": 3}}
        data["mission"]["flexible_topology"]["dock_offer"] = {
            "enabled": False, "request_enabled": False, "reason": "NO_SAFE_RENDEZVOUS_START",
            "start_assessments": {"A": {"status": "blocked", "map_revision": 7}},
            "recovery": {"A": {"available": False, "reason": "NO_VALIDATED_RECOVERY"}},
            "rendezvous_diagnostics": diagnostics}
        projected = compact_payload(data)["mission"]["flexible_topology"]["dock_offer"]
        self.assertFalse(projected["request_enabled"])
        self.assertEqual(projected["reason"], "NO_SAFE_RENDEZVOUS_START")
        self.assertEqual(projected["start_assessments"]["A"]["map_revision"], 7)
        self.assertFalse(projected["recovery"]["A"]["available"])
        self.assertEqual(projected["rendezvous_diagnostics"], diagnostics)

    def test_narrower_worker_world_is_not_replaced_by_coordinator_world(self):
        data = fixture()
        data["view"]["shared_environment"]["terrain_candidates"] = {}
        projected = compact_payload(data)
        self.assertEqual(projected["view"]["shared_environment"]["terrain_candidates"], {})
        self.assertIn("stairs", projected["mission"]["shared_environment"]["terrain_candidates"])

    def test_model_index_and_original_snapshot_tools_use_same_epoch_and_command(self):
        captured = []
        def transport(request, **_):
            captured.append(json.loads(request.data))
            return {"output_text": json.dumps({"commands": [], "reason": "证据不足，保持未知"})}
        controller = GroundedLLMController(client=ResponsesClient(api_key="fixture", transport=transport),
                                          prompt_profile="compact", memory_turns=1)
        data = fixture(); obs = {**data["mission"], "perception": {"revision": 7, "roles": {"A": data["view"]}}}
        decision, trace = controller._query("A", obs)
        actual = json.loads(captured[0]["input"][-1]["content"])
        self.assertEqual(actual, trace["input"])
        self.assertEqual(actual["mission"]["epoch"], 3)
        self.assertEqual(decision["commands"], [])
        self.assertLess(trace["prompt_payload_bytes"], trace["prompt_payload_original_bytes"])

    def test_route_index_keeps_observed_clear_and_blocked_separate(self):
        data = fixture()
        data["view"]["graph"]["edges"] = [
            {"a": "home", "b": "observed-only", "status": "observed_clear", "source": "shared_sensor_grid_astar"},
            {"a": "blocked-branch", "b": "observed-only", "status": "blocked", "blocked": True}]
        projected = compact_payload(data)
        row = projected["mission"]["exploration"]["candidates"]["A"][0]
        self.assertEqual({x["status"] for x in row["route_index"]}, {"observed_clear", "blocked"})
        self.assertFalse(row["enabled"])  # A template never changes a guard.
        self.assertTrue(row["command_is_proposal_executor_must_recheck"])
        self.assertEqual(row["next_command_template"]["expected_epoch"], 3)
        self.assertEqual(row["route_query"]["name"], "evaluate_route")

    def test_committed_corridor_motion_skips_calls_but_failure_and_release_reactivate(self):
        client = ResponsesClient(api_key="fixture", transport=lambda *_: None)
        controller = GroundedLLMController(client=client, prompt_profile="compact")
        obs = fixture()["mission"]
        obs["robots"]["A"]["busy"] = "job-A"
        self.assertFalse(controller.should_decide(obs))
        obs["robots"]["A"]["busy"] = None
        self.assertTrue(controller.should_decide(obs))
        obs["robots"]["A"]["busy"] = "job-A"
        obs["flexible_topology"]["research_protocol"]["progress"]["first_actor_exit_clearance"]["verified"] = True
        self.assertTrue(controller.should_decide(obs))  # B can now enter.
        obs["robots"]["B"]["busy"] = "job-B"
        self.assertFalse(controller.should_decide(obs))
        self.assertEqual(client.stats["requests"], 0)


if __name__ == "__main__":
    unittest.main()
