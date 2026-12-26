"""CPU checks against the prepared NoInsert v3 lists. Never write to experiment folders."""

from collections import Counter
from itertools import chain
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import t3v11_mix as m
import t3v11_mix_report as report


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if m.c.RUN != m.ACT_RUN:
            m.configure(None)
        _, cls.rows = m.inputs()

    def test_actual_draws_and_common_prefixes(self):
        for group in (m.POST, m.JOINT):
            previous = {}
            for arm in group:
                steps = m.checkpoints(arm)[-1]
                batches, _ = m.plan(arm, steps, self.rows)
                self.assertEqual(m.plan(arm, 1, self.rows)[0], batches[:1])
                self.assertEqual(m.audit_plan(arm, batches, self.rows), m.preflight_expected(arm, steps))
                a, h = m.ratio(arm)
                for step in m.checkpoints(arm):
                    samples = list(chain.from_iterable(batches[:step]))
                    counts = Counter((mode, track) for mode, track, _, _ in samples)
                    self.assertEqual(len(samples), step * 32)
                    self.assertEqual(counts["motor", "A"] + counts["hold", "A"], 16 * step)
                    motors = counts["motor", "A"] + counts["motor", "B"]
                    self.assertLessEqual(abs(motors - len(samples) * a / (a + h)), 0.5)
                    self.assertLessEqual(abs(counts["motor", "A"] - counts["motor", "B"]), 1)
                    if step % (a + h) == 0:
                        self.assertEqual(motors * h, (len(samples) - motors) * a)
                for key in counts:
                    stream = [e for e in samples if e[:2] == key]
                    other = previous.setdefault(key, stream)
                    n = min(len(other), len(stream))
                    self.assertEqual(stream[:n], other[:n])
                    if key[0] == "hold":
                        self.assertEqual({s[2] for s in stream}, set(range(615)))
                        self.assertTrue(all(s[3] == 0 for s in stream))

    def test_joint_prefix_and_unchanged_act_sequence(self):
        from t3p_train import balanced

        source, _ = balanced(self.rows["motor"], "motor", m.LONG[-1], m.SEED)
        self.assertEqual(len(source), 8000)
        for arm in m.JOINT:
            plan, _ = m.plan(arm, m.LONG[0], self.rows)
            self.assertEqual(m.audit_plan(arm, plan, self.rows), m.preflight_expected(arm, m.LONG[0]))
            for track in "AB":
                original = [s for b in source for s in b if s[1] == track]
                selected = [s for b in plan for s in b if s[:2] == ("motor", track)]
                self.assertEqual(original[:len(selected)], selected)

    def test_adaptation_and_joint_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            for step in m.LONG:
                for arm in m.POST + m.JOINT:
                    folder = Path(tmp) / str(step) / arm
                    selection = dict(step=step, sha256="fixture", adapter="fixture")
                    with patch.object(m.c, "RUN", folder), patch.object(m, "parent", return_value=selection):
                        spec = m.prepare(arm)
                        self.assertEqual(m.prepare(arm), spec)
                    post = arm in m.POST
                    self.assertEqual((folder / "selection/M0.json").exists(), post)
                    self.assertEqual(spec["upstream"], selection if post else None)
                    self.assertEqual(spec["checkpoints"][-1], 120 if post else step)
                    self.assertEqual(spec["lr_horizon"], 120 if post else 8000)

    def test_trainer_specialization(self):
        for step in m.LONG:
            trainer = m.trainer_for("base_12", step)
            self.assertEqual(8000 in trainer.train.__code__.co_consts, step < 8000)
        self.assertNotIn(8000, m.trainer_for("ft_12", 120).train.__code__.co_consts)

    def test_test_and_validation_panels(self):
        families = []
        for panel, (nf, na, nh) in report.PANELS.items():
            jobs = m.catalogue(panel, "local", "fixture")
            families.append({j["d"]["family_id"] for j in jobs})
            self.assertEqual(len(families[-1]), nf)
            self.assertEqual(Counter(j["d"]["label"] for j in jobs), Counter(ACT=na, HOLD=nh))
            self.assertTrue(all(j["d"]["stage"] in ("S3", "S4") and j["limit"] == 500 for j in jobs))
        self.assertFalse(families[0] & families[1])
        smoke = m.catalogue("validation", "smoke_00001", "fixture", True)
        self.assertEqual(len(smoke), 16)
        self.assertTrue(all(j["limit"] == 30 and j["verify"] for j in smoke))


if __name__ == "__main__":
    unittest.main()
