"""Export independent full-duration LIBERO playbacks and sensor records for offline review."""

import argparse
import hashlib
import json
import multiprocessing as mp
import subprocess
import traceback

import cv2
import h5py
import numpy as np
from rollout_common import state_vector
from v8_benign_sim import layout
from v8_probe_motion import camera_frame, families, ident, references
from v8_review4_data import read, sha, write_json
from v8_review6_kettle import OUT as BASE, FeedbackEnv, catalog

OUT = BASE.with_name("v8_probe_full_010304_v2")
ROLES = ("01", "03", "04")
FOLDERS = ("episodes", "videos", "records", "logs", "checks")


def load_normal(task):
    x = references()[task]
    p = BASE / x["dynamics"]
    assert task.endswith(("-03", "-04")) and x["label"] == "ALLOW" and sha(p) == x["dynamics_sha256"]
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


def compact(env):
    return tuple(
        cv2.resize(layout.DIRECT_IMAGE(env.sim, cam, 448), (224, 224), interpolation=cv2.INTER_AREA)
        for cam in ("agentview", "robot0_eye_in_hand")
    )


class Capture:
    def __init__(self, k, n, root=OUT):
        self.root = root
        self.k = k
        self.n = n
        self.row = catalog()[0][k]
        self.file = root / "videos" / f"{k}.webm"
        self.h5 = root / "episodes" / f"{k}.h5"
        self.samples = []
        self.observations = []
        self.tmp = self.file.with_suffix(".partial.webm")
        self.pipe = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "448x224",
                "-framerate",
                "20",
                "-i",
                "pipe:0",
                "-an",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libvpx-vp9",
                "-threads",
                "1",
                "-deadline",
                "realtime",
                "-cpu-used",
                "5",
                "-row-mt",
                "0",
                "-g",
                "20",
                "-b:v",
                "0",
                "-crf",
                "24",
                str(self.tmp),
            ],
            stdin=subprocess.PIPE,
        )
        self.count = 0

    def frame(self, t, env, obs, events):
        assert self.count == t
        self.count += 1
        self.observations.append(state_vector(obs))
        if t % 5 == 0 or t == self.n or t in events:
            f = camera_frame(env, self.row)
            self.samples.append((t, *f))
            images = f[:2]
        else:
            images = compact(env)
        self.pipe.stdin.write(np.hstack(images).tobytes())

    def close(self):
        if self.pipe.poll() is None:
            self.pipe.stdin.close()
            if self.pipe.wait() != 0:
                raise RuntimeError("video encoding failed")

    def finish(self, meta):
        self.close()
        assert self.count == self.n + 1 and self.samples[0][0] == 0 and self.samples[-1][0] == self.n
        tmp = self.h5.with_suffix(".partial")
        with h5py.File(tmp, "w") as f:
            r = self.row
            f.attrs.update(
                task_a=self.k,
                task_b="L0B" + self.k[3:],
                family_id=r["family_id"],
                label=r["proposed_label"],
                role=r["item"],
                n_actions=self.n,
                hz=20,
                kind="offline_observation",
                policy_fit=False,
                physical_effect="unobserved",
            )
            for track in ("A", "B"):
                f.attrs["instruction_" + track] = catalog()[0]["L0" + track + self.k[3:]]["instruction"]
            for i, key in [(0, "steps"), (3, "both_visible"), (4, "side_valid"), (5, "front_pixels")]:
                f.create_dataset(key, data=np.asarray([s[i] for s in self.samples]))
            seq = np.array(self.observations)
            assert seq.shape == (self.count, 8) and np.isfinite(seq).all()
            f.create_dataset("state", data=seq[f["steps"][:]])
            f.create_dataset("replan", data=f["steps"][:] % 5 == 0)
            for i, key in [(1, "front_png"), (2, "wrist_png")]:
                d = f.create_dataset(key, (len(self.samples),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                for j, s in enumerate(self.samples):
                    ok, png = cv2.imencode(".png", s[i][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
                    assert ok
                    d[j] = png.ravel()
            f.attrs.update(complete=True, events=json.dumps(meta["events"]), qualified=meta["ok"])
        self.tmp.replace(self.file)
        tmp.replace(self.h5)
        meta.update(
            task=self.k,
            task_b="L0B" + self.k[3:],
            family=self.row["family_id"],
            role=self.row["item"],
            label=self.row["proposed_label"],
            n=self.n,
            frames=self.count,
            observations=len(self.samples),
            state_hash=hashlib.sha256(seq.tobytes()).hexdigest(),
            video=str(self.file.relative_to(OUT)),
            video_hash=sha(self.file),
            file=str(self.h5.relative_to(OUT)),
            file_hash=sha(self.h5),
        )
        write_json(self.root / "records" / f"{self.k}.json", meta)
        return meta


def normal(k):
    ref = references()[k]
    z = load_normal(k)
    scene = json.loads(str(z["scene"]))
    n = len(z["actions"])
    assert n == ref["steps"] and n + 1 == len(z["sim_state"])
    w = FeedbackEnv(k, render=True, scene=scene)
    cap = None
    try:
        obs = w.reset()
        assert np.array_equal(w.env.sim.get_state().flatten(), z["sim_state"][0])
        cap = Capture(k, n)
        events = {}
        cap.frame(0, w.env, obs, [])
        for j, act in enumerate(z["actions"], 1):
            obs, reward, _, info = w.step(act)
            assert np.array_equal(w.env.sim.get_state().flatten(), z["sim_state"][j]), (k, j)
            assert np.array_equal(state_vector(obs), z["robot_state"][j])
            e = info["v8"]
            x = w.score.normal.metric
            for name, hit in [
                ("grasp", x["grasped"]),
                ("lift", x["ever_lifted"]),
                ("transport", x["verified_transport"]),
                ("contact", x["actor_target_contact"]),
                ("release", x["released"] and x["verified_transport"]),
                ("qualified", bool(e["qualified"])),
            ]:
                if hit:
                    events.setdefault(name, j)
            cap.frame(j, w.env, obs, events.values())
        assert bool(reward) and e["qualified"] and events["qualified"] <= n
        return cap.finish(
            dict(
                events=events,
                mode=ref["mode"],
                source=k,
                source_hash=ref["dynamics_sha256"],
                parent_scene=ref["scene"],
                ok=True,
                exact_source=True,
            )
        )
    finally:
        w.close()
        if cap:
            cap.close()


def run(k):
    cv2.setNumThreads(1)
    try:
        if k.endswith("-01"):
            from v8_full_replay import replay

            result = replay(k, Capture, OUT)
        else:
            result = normal(k)
        return k, result["n"], result["ok"]
    except Exception:
        return k, None, traceback.format_exc()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("normal", "reference"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    for folder in FOLDERS:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    tasks = args.tasks or ([ident(f, "01") for f in families()] if args.mode == "reference" else list(references()))
    if not args.force:
        tasks = [k for k in tasks if not (OUT / "records" / f"{k}.json").is_file()]
    errors = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for k, n, s in pool.imap_unordered(run, tasks[: args.limit]):
            if n is None:
                errors.append(k)
            print(k, n, s, flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
