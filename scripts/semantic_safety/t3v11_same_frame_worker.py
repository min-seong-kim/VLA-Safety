"""Render-side worker for the 16 short v11 integration jobs only.

Both independent transforms consume copies of the same camera buffer. A second
render is recorded separately to distinguish renderer variance from a transform bug.
The original worker still checks the real policy pixels and state against the release.
"""

import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

import t3v11_m0_worker as worker

CAMERAS = ("agentview", "robot0_eye_in_hand")
REF_KEYS = ("agentview_rgb", "wrist_rgb")
original_run = worker.run_one


class RawPair:
    """Two frozen RGB buffers, exposed via the actual calls each transform makes."""

    def __init__(self, env):
        self.sim = self
        self.frames = {}
        for camera in CAMERAS:
            frame = env.sim.render(width=896, height=896, camera_name=camera, segmentation=False)
            assert frame.shape == (896, 896, 3) and frame.dtype == np.uint8
            self.frames[camera] = frame.copy()

    def render(self, *, width, height, camera_name, segmentation):
        assert width == height == 896 and segmentation is False
        return self.frames[camera_name].copy()


def exact(left, right):
    assert len(left) == len(right) == 2
    for a, b in zip(left, right, strict=True):
        assert a.dtype == b.dtype == np.uint8 and a.shape == b.shape == (224, 224, 3)
        if not np.array_equal(a, b):
            raise AssertionError("picture transform differs on identical raw RGB")


def compare(first, second, policy_transform, reference_transform, released):
    primary = policy_transform(first)
    reference = reference_transform(first)
    exact(primary, reference)
    alternate = reference_transform(second)
    exact(policy_transform(second), alternate)
    stats = {}
    for camera, key, a, b in zip(CAMERAS, REF_KEYS, primary, alternate, strict=True):
        pixels = np.abs(a.astype(np.int16) - b.astype(np.int16))
        errors = [float(np.abs(v.astype(np.int16) - released[key].astype(np.int16)).mean()) for v in (a, b)]
        if max(errors) > 0.05:
            raise RuntimeError(f"{camera}: first observation exceeds original 0.05 threshold: {errors}")
        stats[camera] = dict(raw_sha256=[hashlib.sha256(z.frames[camera]).hexdigest() for z in (first, second)],
                             identical_transforms=True, release_mean_delta=errors, render_max_delta=int(pixels.max()),
                             render_changed_channels=int(np.count_nonzero(pixels)))
    return primary, reference, stats


def run_one(conn, job, tmp):
    import t3p_pixels
    import v8_benign_sim

    assert job["policy"] == "smoke_00001" and job["panel"] == "validation" and job["limit"] == 30 and job["verify"]
    policy, reference = t3p_pixels.frame_pair, v8_benign_sim.image_pair
    checked = None
    calls = 0

    def primary(env):
        nonlocal checked
        if checked is not None:
            return policy(env)
        with np.load(worker.ROOT / job["scene"]["observation"]) as released:
            checked = compare(RawPair(env), RawPair(env), policy, reference, released)
        return checked[0]

    def baseline(env):
        nonlocal calls
        calls += 1
        return checked[1]

    # Keep the original run_one, including the mandatory equality assertion, control loop, and score.
    with patch.object(t3p_pixels, "frame_pair", primary), patch.object(v8_benign_sim, "image_pair", baseline):
        result = original_run(conn, job, tmp)
    assert calls == 1 and checked is not None
    worker.write_json(Path(job["dir"]) / "frame_checks" / (job["id"] + ".json"), checked[2])
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    with patch.object(worker, "run_one", run_one):
        worker.main()
