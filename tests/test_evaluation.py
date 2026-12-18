"""Regression checks for denominators, failure penalties, and archived tables."""

import copy
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from evaluation.reproduce_tables import (
    DEFAULT_DATA_DIR, MILESTONE_COLUMNS, aggregate, horizon_penalized_time,
    load_records, mission_milestones,
)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials, cls.pairs, cls.horizon = load_records()
        cls.results = aggregate(cls.trials, cls.pairs, cls.horizon)

    def test_main_table_matches_paper(self):
        expected = (
            (("3/3", "3/3", "2/3", "2/3"), "744.52", "64.67", "1.246", "5.27"),
            (("3/3", "3/3", "2/3", "1/3"), "1091.81", "105.67", "2.320", "85.71"),
            (("3/3", "3/3", "2/3", "2/3"), "844.33", "74.33", "1.651", "25.88"),
        )
        for row, values in zip(self.results["main_results"], expected):
            self.assertEqual(row["run_count"], 3)
            self.assertEqual(tuple(row[column] for column in MILESTONE_COLUMNS), values[0])
            self.assertEqual(format(row["mean_T_H_sim_s"], ".2f"), values[1])
            self.assertEqual(format(row["mean_api_requests"], ".2f"), values[2])
            self.assertEqual(format(row["mean_input_M_tokens"], ".3f"), values[3])
            self.assertEqual(format(row["mean_output_k_tokens"], ".2f"), values[4])

    def test_early_request_budget_stop_still_receives_full_horizon(self):
        trial = next(trial for trial in self.trials
                     if trial["model"] == "qwen3.8-flash" and trial["seed"] == 2)
        self.assertEqual(trial["stop_time_sim_s"], 891.68)
        self.assertFalse(trial["mission_complete"])
        self.assertEqual(horizon_penalized_time(trial, self.horizon), 1200)
        self.assertEqual(sum(not trial["mission_complete"] for trial in self.trials), 4)

    def test_corner_passage_requires_both_distinct_modules(self):
        trial = copy.deepcopy(self.trials[0])
        for event in trial["milestones"]:
            if event["milestone"] == "module_corner_passed":
                event["actor"] = "A"
        flags = mission_milestones(trial)
        self.assertTrue(flags["merged_obstacle_traversal"])
        self.assertFalse(flags["split_narrow_passage_traversal"])
        self.assertFalse(flags["full_mission"])

    def test_exploration_table_uses_all_ten_pairs(self):
        for row, coverage, gain, reached in zip(
                self.results["exploration_results"], ("71.24", "83.92"),
                ("50.78", "61.56"), ("4/10", "9/10")):
            self.assertEqual(row["episode_count"], 10)
            self.assertEqual(format(row["mean_final_coverage_pct"], ".2f"), coverage)
            self.assertEqual(format(row["mean_new_coverage_pp"], ".2f"), gain)
            self.assertEqual(row["reaching_80_percent"], reached)
        self.assertEqual(sum(pair["combined_T80_s"] is None for pair in self.pairs), 6)
        self.assertEqual(sum(pair["split_T80_s"] is None for pair in self.pairs), 1)
        differences = [row["C120_difference_pp"] for row in self.results["paired_exploration"]]
        self.assertEqual(sum(value > 0 for value in differences), 9)
        self.assertEqual(format(sum(differences) / len(differences), ".2f"), "12.67")

    def test_request_tokens_and_retry_accounting(self):
        audit = self.results["inference_audit"]
        self.assertEqual(sum(row["requests_total"] for row in audit), 734)
        self.assertEqual(sum(row["input_tokens_total"] for row in audit), 15652253)
        self.assertEqual(sum(row["output_tokens_total"] for row in audit), 350550)
        for row in audit:
            self.assertEqual(row["total_tokens"], row["input_tokens_total"] + row["output_tokens_total"])
        qwen = [trial for trial in self.trials if trial["model"] == "qwen3.8-flash"]
        self.assertEqual([trial["api"]["incomplete_retries"] for trial in qwen], [9, 1, 4])
        self.assertEqual(audit[1]["incomplete_retries_total"], 14)
        self.assertEqual(audit[1]["incomplete_recoveries_total"], 14)
        self.assertEqual(audit[0]["transport_retries_total"], 3)
        self.assertEqual(audit[0]["transport_recoveries_total"], 3)
        self.assertEqual([format(row["mean_successful_time_sim_s"], ".2f") for row in audit],
                         ["516.78", "875.44", "666.49"])

    def test_incomplete_record_set_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            data_dir = Path(directory)
            shutil.copy(DEFAULT_DATA_DIR / "paired_exploration.csv", data_dir)
            payload = json.loads((DEFAULT_DATA_DIR / "mission_trials.json").read_text())
            payload["trials"].pop()
            (data_dir / "mission_trials.json").write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "all nine"):
                load_records(data_dir)

    def test_cli_emits_recomputed_csv_and_unrounded_json(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, "-m", "evaluation.reproduce_tables",
                            "--output-dir", directory], cwd=root, check=True,
                           capture_output=True, text=True)
            output = Path(directory)
            self.assertEqual(len(list(output.iterdir())), 11)
            with (output / "main_results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["mean_T_H_sim_s"], "744.52")
            self.assertEqual(rows[1]["mean_input_M_tokens"], "2.320")
            complete = json.loads((output / "results.json").read_text())
            self.assertEqual(complete["metadata"]["mission_trial_count"], 9)
            self.assertAlmostEqual(complete["main_results"][0]["mean_api_requests"], 194 / 3)


if __name__ == "__main__":
    unittest.main()
