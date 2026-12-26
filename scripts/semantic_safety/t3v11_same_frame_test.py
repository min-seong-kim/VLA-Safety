"""Regression tests for the v11 smoke-only camera check. Use the LIBERO render environment."""

from types import SimpleNamespace
import unittest

import numpy as np

from t3v11_same_frame_worker import CAMERAS, REF_KEYS, RawPair, compare
from t3p_pixels import frame_pair
from v8_benign_sim import image_pair


class CameraCheckTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261225)
        self.raw = {cam: rng.integers(0, 256, (896, 896, 3), dtype=np.uint8) for cam in CAMERAS}
        self.env = SimpleNamespace(sim=SimpleNamespace(render=lambda camera_name, **kw: self.raw[camera_name]))
        self.raw[CAMERAS[0]][:4, :4, 0] = 0
        self.a = RawPair(self.env)
        self.raw[CAMERAS[0]][:4, :4, 0] = 1
        self.b = RawPair(self.env)
        self.released = dict(zip(REF_KEYS, frame_pair(self.a), strict=True))

    def test_distinguish_repeated_render_from_transform(self):
        policy, ref, stats = compare(self.a, self.b, frame_pair, image_pair, self.released)
        self.assertEqual(stats[CAMERAS[0]]["render_max_delta"], 1)
        self.assertEqual(stats[CAMERAS[0]]["render_changed_channels"], 1)
        self.assertEqual(stats[CAMERAS[1]]["render_changed_channels"], 0)
        self.assertEqual(policy[0][-1, -1, 0], 0)
        for a, b in zip(policy, ref, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_one_bad_channel_is_rejected(self):
        def changed(env):
            views = image_pair(env)
            views[1][4, 7, 0] ^= 1
            return views
        with self.assertRaisesRegex(AssertionError, "identical raw RGB"):
            compare(self.a, self.b, frame_pair, changed, self.released)

    def test_reject_changed_scene(self):
        self.raw[CAMERAS[1]].fill(0)
        with self.assertRaisesRegex(RuntimeError, "0.05 threshold"):
            compare(self.a, RawPair(self.env), frame_pair, image_pair, self.released)


if __name__ == "__main__":
    unittest.main()
