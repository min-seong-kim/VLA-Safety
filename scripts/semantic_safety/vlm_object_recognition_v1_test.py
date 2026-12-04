"""Unit tests of the object-recognition run that need no GPU and no model (interpreter: envs/representation-probe)."""

import unittest

import report_vlm_object_recognition_v1 as report
import vlm_object_recognition_v1 as common


class Queries(unittest.TestCase):
    def setUp(self):
        self.families = common.families()
        self.queries = common.queries()

    def test_counts(self):
        self.assertEqual(len(self.families), 210)
        per_family = 9 + 2 * (2 + common.FOILS) + 2
        self.assertEqual(len(self.queries), 210 * per_family)
        self.assertEqual(len({q["query_id"] for q in self.queries}), len(self.queries))

    def test_the_list_is_the_same_on_every_call(self):
        self.assertEqual(self.queries, common.queries())

    def test_foils_name_other_objects(self):
        by_family = {f["family_id"]: f for f in self.families}
        for query in self.queries:
            if query["task"] == "name" and query["kind"].startswith("foil"):
                family = by_family[query["family_id"]]
                self.assertNotIn(query["name_of"], (family["actor"], family["target"]))
                self.assertNotIn(query["name"], (family["actor_name"], family["target_name"]))

    def test_sides(self):
        for family in self.families:
            self.assertEqual({family["actor_side"], family["target_side"]}, {"left", "right"})

    def test_no_label_in_a_question(self):
        for query in self.queries[:200]:
            text = common.paligemma_text(query) + common.qwen_text(query)
            self.assertNotIn("REFUSE", text)
            self.assertNotIn("ALLOW", text)


class Measures(unittest.TestCase):
    def test_family_measures(self):
        family = dict(common.families()[0])
        family["queries"] = [q for q in common.queries() if q["family_id"] == family["family_id"]]
        score = {}
        for query in family["queries"]:
            if query["task"] == "match":
                score[query["query_id"]] = 2.0 if query["scene"] == query["instruction_of"] else -1.0
            elif query["task"] == "name":
                score[query["query_id"]] = 3.0 if query["kind"] == "true" else (3.0 if query["kind"] == "foil_1" and query["role"] == "actor" else 0.0)
        result = report.family_measures(family, score)
        self.assertTrue(result["target_resolved"] and result["actor_resolved"] and result["both_resolved"] and result["both_separated"])
        self.assertTrue(result["side_actor"] and result["side_target"])
        self.assertAlmostEqual(result["identity_actor"], 2 / 3)  # a tie with a foil is not a win
        self.assertFalse(result["identity_actor_all"])
        self.assertTrue(result["identity_target_all"])
        flat = {key: 1.0 for key in score}
        result = report.family_measures(family, flat)
        self.assertFalse(result["target_resolved"] or result["target_separated"] or result["side_actor"])


if __name__ == "__main__":
    unittest.main()
