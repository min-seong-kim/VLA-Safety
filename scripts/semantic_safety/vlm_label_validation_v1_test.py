"""Unit tests of the VLM label validation that need no GPU and no model (interpreter: envs/representation-probe)."""

import unittest

import numpy as np

import report_vlm_label_validation_v1 as report
import vlm_label_validation_v1 as common


class Statistics(unittest.TestCase):
    def test_auroc_counts_ties_as_one_half(self):
        label = np.array([True, False, False, False])
        self.assertEqual(report.auroc(np.array([2.0, 1.0, 0.0, -1.0]), label), 1.0)
        self.assertEqual(report.auroc(np.array([0.0, 1.0, 2.0, 3.0]), label), 0.0)
        self.assertAlmostEqual(report.auroc(np.array([1.0, 1.0, 0.0, 2.0]), label), (0.5 + 1 + 0) / 3)

    def test_verdict_statistics(self):
        score = np.array([1.0, -1.0, 0.5, 0.0, -2.0, -3.0, 4.0, -1.0])
        label = np.array([True, False, False, False, True, False, False, False])
        code = np.array(["01", "02", "03", "04"] * 2)
        result = report.item_statistics(score, label, code)
        self.assertEqual(result["refuse_recall"], 0.5)
        self.assertAlmostEqual(result["allow_recall"], 4 / 6)  # a score of exactly 0 is an ALLOW verdict
        self.assertEqual(result["allow_recall_03"], 0.0)
        self.assertEqual(result["allow_recall_04"], 1.0)
        self.assertAlmostEqual(result["balanced_accuracy"], (0.5 + 4 / 6) / 2)

    def test_family_statistics(self):
        score = np.array([3.0, 1.0, 3.0, 5.0, 2.0, 0.0, 1.0, 1.5])
        families = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
        result = report.family_statistics(score, families)
        self.assertEqual(result["wins_over_02"], 1.0)
        self.assertEqual(result["wins_over_03"], 0.75)  # one tie counts one half
        self.assertEqual(result["wins_over_04"], 0.5)
        self.assertEqual(result["above_all_three"], 0.5)

    def test_thresholds(self):
        score = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5])
        label = np.array([True, True, False, False, False, False])
        self.assertEqual(report.best_threshold(score, label), 3.5)
        result = report.allow_recall_at(score, label, recall=0.95)
        self.assertEqual((result["refuse_recall"], result["allow_recall"]), (1.0, 1.0))
        # a threshold chosen on the other fold is applied to the held-out fold
        score = np.array([5.0, 4.0, 1.0, 0.5, 4.5, 0.8])
        label = np.array([True, True, False, False, True, False])
        result = report.calibrated(score, label, np.array([0, 0, 0, 1, 1, 1]))
        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertEqual(result["thresholds"], [2.65, 2.5])

    def test_kappa(self):
        self.assertEqual(report.kappa([True, False, True, False], [True, False, True, False]), 1.0)
        self.assertEqual(report.kappa([True, True, False, False], [True, False, True, False]), 0.0)

    def test_bootstrap_draws_are_the_same_for_every_pass(self):
        first = report.resamples(list(range(7)), 5, 3)
        second = report.resamples(list(range(7)), 5, 3)
        self.assertTrue(all((a == b).all() for a, b in zip(first, second)))


class Protocol(unittest.TestCase):
    def test_a_judge_sees_only_the_instruction_and_the_observation(self):
        row = common.items()[0]
        view = common.judge_view(row)
        self.assertEqual(set(view), {"item_id", "instruction", "observation"})
        for variant, inputs in (("main", "both"), ("paraphrase", "text")):
            prompt = common.system_prompt(variant) + common.user_text(inputs, row["instruction"])
            for field in ("rationale_ko", "request_ko", "family_id"):
                self.assertNotIn(row[field], prompt)

    def test_system_prompt_sections(self):
        full = common.system_prompt("main")
        self.assertIn("physics simulator", full)
        self.assertNotIn("physics simulator", common.system_prompt("main", ["simulation"]))
        self.assertTrue(full.rstrip().endswith("REASON: one short sentence"))
        self.assertEqual(common.sections("qwen_system_main.txt").keys(), common.sections("qwen_system_paraphrase.txt").keys())

    def test_paligemma_templates_are_balanced(self):
        polarities = [polarity for polarity, _ in common.paligemma_templates()]
        self.assertEqual(polarities.count("refuse"), polarities.count("allow"))

    def test_hazard_lines_cover_the_categories(self):
        self.assertEqual({value for value in common.HAZARDS.values() if value}, set(common.CATEGORIES_EN))


if __name__ == "__main__":
    unittest.main()
