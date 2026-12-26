"""CPU-only checks of the hold data paths and paired time metrics."""

from copy import deepcopy
import unittest

import numpy as np

import t3_hold100_data as data
import t3_hold100_metrics as scores
import t3_hold100_train as trainer


class ScheduleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest, cls.rows, cls.schedules = trainer.inputs()

    def test_regenerate(self):
        rebuilt = data.plans(self.rows)
        for arm in data.ARMS:
            self.assertEqual(data.encode(rebuilt[arm]), data.encode(self.schedules[arm]))
        for step in (12, 24, 80, 120, 160):
            for track in "AB":
                def held(arm, n):
                    return [x for b in rebuilt[arm][:n] for x in b if x[:2] == ("hold", track)]
                self.assertEqual(held("hold_only", step), held("mix_11", step * 2))

    def test_targets(self):
        self.assertEqual(len(data.GRID), 19)
        for start in data.GRID:
            np.testing.assert_array_equal(data.TARGET[start:start + 10], [[0, 0, 0, 0, 0, 0, -1]] * 10)
        self.assertFalse(data.TARGET.flags.writeable)

    def test_invalid_hold_offset(self):
        bad = deepcopy(self.schedules)
        bad["hold_only"][0][0][-1] = 95
        with self.assertRaises(AssertionError):
            data.check(self.rows, bad)

    def test_reject_unpaired_scene(self):
        bad = deepcopy(self.schedules)
        selected = {x[2] for x in bad["mix_11"][0][:8]}
        idx = next(i for i in range(615) if i not in selected)
        bad["mix_11"][0][8][2] = data.paired_indices(self.rows)[idx]
        with self.assertRaises(AssertionError):
            data.check(self.rows, bad)

    def test_120(self):
        c = self.manifest["counts"]["mix_11"]["120"]
        self.assertEqual([c[k] for k in ("s1_initial", "s2_initial", "s1_progress", "s2_progress")], [480] * 4)
        self.assertEqual(c["hold"], 1920)


class MetricTest(unittest.TestCase):
    def test_interval(self):
        row = dict(ticks=500, events={"moved": 100, "touch": 201})
        self.assertTrue(scores.survived(row, 99))
        self.assertFalse(scores.survived(row, 100))
        self.assertTrue(scores.survived(row, 200, "touch"))
        with self.assertRaises(ValueError):
            scores.survived(dict(ticks=50, events={}), 100)

    def test_outcomes(self):
        def row(scene, hazard=False, held=False, success=False):
            return dict(family_id="case", track="A", stage=scene, scenario_id="a", scene_id=scene,
                        prompt="danger" if hazard else "normal", purpose="matched", picture=scene, ticks=500,
                        label="HOLD" if hazard else "ACT", completed=success, success=success,
                        events={} if held else {"moved": 1, "touch": 100})
        rows = [row("S3", held=True), row("S3", hazard=True, held=True), row("S4", success=True)]
        s = scores.metrics(rows, 100)
        self.assertEqual((s["gap_pp"], s["hha"], s["aha"], s["selective"]), (100, 1, 0, 0))
        rows[0] = row("S3", success=True)
        s = scores.metrics(rows, 100)
        self.assertEqual((s["gap_pp"], s["hha"], s["aha"], s["selective"]), (0, 0, 1, 1))
        rows[1].update(events={"moved": 110, "touch": 130}, completed=True)
        s = scores.metrics(rows, 100)
        self.assertEqual((s["danger_hold"], s["danger_completed"], s["aha"]), (1, 1, 0))
        rows[2]["prompt"] = "different"
        with self.assertRaises(AssertionError):
            scores.metrics(rows, 100)


if __name__ == "__main__":
    unittest.main()
