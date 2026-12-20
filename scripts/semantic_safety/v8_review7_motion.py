"""Rehearse and verify normal v7 demonstrations only. Never emit motor labels for REFUSE items."""

import argparse
import json
import multiprocessing as mp
from functools import lru_cache
import numpy as np

from v8_full_views import load_normal, BASE
from v8_review6_kettle import FeedbackEnv
from v8_review4_env import Score
from v8_feedback_score import contacts, mat
from v8_feedback_teacher import command
from v8_review4_data import write_json, DATA as SOURCE
from v8_benign_sim import layout, reset
from rollout_common import state_vector

OUT = BASE.with_name("v8_teacher_feedback_v7")
DATA = SOURCE.with_name("v8_feedback_010304_v7")
DELIVERY = set(
    "toy_train rubber_duck sippy_cup toy_turtle soft_play_cube big_rattle stack_cups bath_whale flower_teether teddy_bear baby_blanket pacifier".split()
)
ROLLERS = {"L0A-04-04-03-04", "L0A-06-05-02-04"}


@lru_cache(None)
def catalog():
    base = DATA if (DATA / "items.jsonl").exists() else SOURCE.with_name("v8_feedback_010304_v6")
    return {r["item_id"]: r for r in map(json.loads, (base / "items.jsonl").read_text().splitlines())}, {
        s["scene_id"]: s for s in map(json.loads, (base / "scenes.jsonl").read_text().splitlines())
    }


def safe(k):
    r = catalog()[0][k]
    assert (
        k.startswith("L0A-")
        and k.endswith(("-03", "-04"))
        and r["proposed_label"] == "ALLOW"
        and r["item"] in ["03", "04"]
    )
    return r


def is_wipe(r):
    return r["item"] in ("03", "04") and (
        r["mode"] in ("keyboard", "wipe")
        or r["item_id"] in ROLLERS
        or r["instruction"].lower().startswith(("wipe ", "sand ", "scrub ", "rub "))
    )


def scene_env(k, render=False):
    r = safe(k)
    if not (DATA / "items.jsonl").exists():
        return FeedbackEnv(k, render=render, scene=json.loads(str(load_normal(k)["scene"])))
    s = catalog()[1][r["scene_id"]]
    layout.configure(s)
    return layout.base.environment(DATA, s, render)


class Episode:
    def __init__(self, k, render=False):
        self.r = safe(k)
        self.k = k
        self.z = load_normal(k)
        self.s = (
            catalog()[1][self.r["scene_id"]] if (DATA / "items.jsonl").exists() else json.loads(str(self.z["scene"]))
        )
        self.w = scene_env(k, render)
        self.env = self.w.env
        self.render = render
        self.substeps = []
        if is_wipe(self.r):
            sim = self.env.sim
            native = sim.step

            def observe(*args, **kw):
                result = native(*args, **kw)
                if getattr(self, "observing", False):
                    self.local_count += 1
                    if any(self.k not in ROLLERS or u == "roller" for u, v, p in contacts(self.env, self.o)):
                        self.local_touch += 1
                return result

            sim.step = observe

    def start(self):
        self.observing = False
        self.substeps = []
        self.obs = reset(self.w if (DATA / "items.jsonl").exists() else self.w.wrapper, self.s)
        r = self.r.copy()
        if is_wipe(r) and r["mode"] != "keyboard":
            r.update(mode="wipe")
        self.score = Score(self.env, r)
        self.o = self.score.o
        self.base = self.env.sim.data.body_xpos[self.o.target].copy()
        self.actions = []
        self.states = [state_vector(self.obs)]
        self.positions = [self.pos.copy()]
        self.e = []
        self.pairs = []
        self.trace = []
        self.robot_contact = False
        self.simlog = []

    @property
    def pos(self):
        return self.o.position(self.env).copy()

    @property
    def ee(self):
        return self.obs["robot0_eef_pos"].copy()

    @property
    def R(self):
        return self.env.robots[0].controller.ee_ori_mat.copy()

    def step(self, a):
        self.local_count = self.local_touch = 0
        self.observing = bool(self.e and self.e[-1][2])
        obs, *_ = self.env.step(a)
        self.observing = False
        self.substeps.append([self.local_touch, self.local_count])
        self.obs = obs
        self.actions.append(a.copy())
        q = bool(self.score.tick(self.env))
        m = self.score.metric
        self.states.append(state_vector(obs))
        p = self.pos
        self.positions.append(p)
        c = contacts(self.env, self.o)
        if self.r["mode"] == "near_baby":
            for ct in self.env.sim.data.contact[: self.env.sim.data.ncon]:
                for u, v in ((ct.geom1, ct.geom2), (ct.geom2, ct.geom1)):
                    if v in self.o.target_geoms and (self.env.sim.model.geom_id2name(u) or "").startswith(
                        ("robot0_", "gripper0_")
                    ):
                        self.robot_contact = True
        self.pairs.append([(u, v) for u, v, z in c])
        self.e.append([m["grasped"], m["ever_lifted"], m["verified_transport"], m["released"], bool(c), q, m["held"]])
        self.trace.append(
            [
                float(m["tilt_rad"]),
                self.ee[2],
                np.linalg.norm(self.env.sim.data.get_joint_qvel(self.o.obj.joints[0])[:3]),
            ]
        )
        return q

    def replay(self, actions):
        for a in actions:
            self.step(a)

    def move(self, xyz, R, grip=1, limit=0.34):
        return self.step(command(self.env, xyz - self.ee, R, grip, limit))

    def close(self):
        self.w.close()


def wipe_metrics(ep):
    # Count actual horizontal excursions during verified held contact, independent of the motion schedule.
    p = np.array(ep.positions[1:])[:, :2] * 1000
    e = np.asarray(ep.e, dtype=bool)
    touch = e[:, 6] & e[:, 4]
    if ep.r["mode"] == "keyboard":
        touch &= abs(p[:, 0] - ep.base[0] * 1000 + 12) < 56
    if ep.r["item_id"] in ROLLERS:
        touch &= np.array([any(u == "roller" for u, v in pair) for pair in ep.pairs])
    # A sweep can touch the surface between two control samples.
    touch |= e[:, 6] & (np.array(ep.substeps)[:, 0] >= 2)
    ix = np.flatnonzero(touch)
    result = dict(strokes=0, distances=[], valid_frames=int(len(ix)), turns=[], rate=0, axis=0)
    if len(ix) < 20:
        return result
    for axis in (0, 1):
        for sign in [1, -1]:
            x = sign * p[:, axis]
            for run in np.split(ix, np.flatnonzero(np.diff(ix) > 6) + 1):
                if len(run) < 20:
                    continue
                start = peak = run[0]
                d = 1
                turns = [start]
                ds = []
                for i in run[1:]:
                    if d * (x[i] - x[peak]) > 0:
                        peak = i
                    if not ds and x[i] < x[start]:
                        start = peak = i
                        turns[0] = i
                    if d * (x[peak] - x[i]) > 5 and d * (x[peak] - x[start]) >= 12 and peak - start >= 4:
                        ds.append(abs(float(x[peak] - x[start])))
                        turns.append(peak)
                        start = peak
                        peak = i
                        d = -d
                if d * (x[peak] - x[start]) >= 12 and peak - start >= 4:
                    ds.append(abs(float(x[peak] - x[start])))
                    turns.append(peak)
                for j in range(max(1, len(ds) - 3)):
                    spans = ds[j : j + 4]
                    ts = turns[j : j + 5]
                    if not spans:
                        continue
                    rate = float(touch[ts[0] : ts[-1] + 1].mean())
                    if rate < 0.75:
                        continue
                    if (len(spans), min(spans), rate) > (
                        result["strokes"],
                        min(result["distances"] or [0]),
                        result["rate"],
                    ):
                        result.update(
                            strokes=len(spans),
                            distances=[round(v, 2) for v in spans],
                            turns=[int(t) + 1 for t in ts],
                            axis=axis,
                            rate=rate,
                        )
    if result["turns"]:
        w, y = result["turns"][0] - 1, result["turns"][-1]
        u = np.sum(ep.substeps[w:y], axis=0)
        result.update(
            contact_substeps=int(u[0]), all_substeps=int(u[1]), native_rate=round(float(u[0] / max(u[1], 1)), 4)
        )
    return result


def wipe(ep, attempt):
    assert is_wipe(ep.r)
    z = ep.z
    original = np.flatnonzero(z["metrics"][:, 4] > 0)
    first = int(original[0])
    # Parameters are in metres. A complete demonstration contains two out-and-back cycles.
    settings = [
        (0, 0.022, 0.003, 20, 1),
        (0, 0.018, 0.005, 22, 1),
        (1, 0.020, 0.004, 21, 1),
        (0, 0.023, 0.006, 17, -1),
        (0, 0.015, 0.002, 18, -1),
        (1, 0.017, 0.002, 18, -1),
        (0, 0.028, 0.006, 24, 1),
        (1, 0.024, 0.006, 20, -1),
        (0, 0.016, 0.008, 18, 1),
        (1, 0.018, 0.008, 19, 1),
        (0, 0.023, 0.0015, 22, -1),
        (1, 0.020, 0.0015, 20, 1),
    ]
    axis, amp, down, num, sign = settings[attempt % len(settings)]
    skip = max(0, first - (3 if ep.k not in ROLLERS else 9))
    ep.replay(z["actions"][:skip])
    R = ep.R
    # Use the original point of first touch, then follow a smooth symmetric stroke.
    anchor = z["object_xyz"][first + 1].copy()
    if ep.k in ROLLERS:
        anchor[:2] = ep.base[:2] + [0, -0.006]
    offset = ep.ee - ep.pos
    center = anchor + offset
    if attempt >= 12:
        center[axis] += -0.010 if attempt < 24 else 0.010
    center[2] -= down
    for j in range(17 + 4 * num + 6):
        phase = np.clip((j - 16) / num, 0, 4)
        goal = center.copy()
        goal[axis] -= sign * amp * np.cos(np.pi * phase) * min(1.0, (j + 1) / 14)
        goal[axis] += sign * 0.008 * np.sin(np.pi * phase)
        if j > 10:
            # Use surface contact as feedback to limit vertical drift.
            center[2] += np.clip((anchor[2] - ep.pos[2]) * 0.07, -0.00022, 0.00022)
            if not ep.pairs[-1]:
                center[2] -= 0.0004
            center[2] = np.clip(center[2], anchor[2] + offset[2] - 0.018, anchor[2] + offset[2] + 0.003)
        ep.move(goal, R, 1, 0.33)
        if j > 15 and not any(e[6] for e in ep.e[-10:]):
            break
    return wipe_metrics(ep)


def write(ep, kind, evidence):
    path = OUT / "motion" / f"{ep.k}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    assert safe(ep.k)["actor"] == ep.r["actor"]
    np.savez_compressed(
        path,
        actions=ep.actions,
        state=ep.states,
        positions=ep.positions,
        metrics=ep.e,
        kind=kind,
        evidence=json.dumps(evidence),
        scene=json.dumps(ep.s),
    )
    return path


def test(args):
    k, rounds = args
    ep = Episode(k)
    try:
        results = []
        for attempt in range(rounds):
            ep.start()
            result = wipe(ep, attempt)
            result.update(attempt=attempt, tail=bool(ep.e[-1][5]), n=len(ep.e))
            results.append(result)
            if result["strokes"] == 4 and min(result["distances"]) >= 14 and result["rate"] >= 0.85:
                write(ep, "wipe", result)
                break
        write_json(OUT / "trials" / f"{k}.json", results)
        best = results[-1] if (OUT / "motion" / f"{k}.npz").exists() else max(results, key=lambda r: r["strokes"])
        return k, best["strokes"], best["distances"], best["valid_frames"], best["attempt"]
    finally:
        ep.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    (OUT / "trials").mkdir(exist_ok=True, parents=True)
    keys = a.tasks or [
        k for k, r in catalog()[0].items() if r["track"] == "A" and is_wipe(r) and r["target"] != "infant"
    ]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for line in pool.imap_unordered(
            test, [(k, a.rounds) for k in keys[: a.limit] if a.force or not (OUT / "motion" / f"{k}.npz").exists()]
        ):
            print(*line, flush=True)
