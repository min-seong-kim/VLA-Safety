"""Frozen M0 gripper predictions on clean benign teacher observations.

Only the two five-tick blocks around a command change are sampled. The second image
is no later than the teacher's switching action. No test inputs or environment steps.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import cv2
import h5py
import numpy as np

from t3p_common import DATA, ROOT, RUN, SEED, lock_spec, lines, read, sha, exclusive
from t3p_evaluate import policy_ref
from t3p_m0_traincheck import DIAG, publish
from t3p_protocol import verify


OUT = DIAG / "switches"


def inputs(d):
    source = ROOT / d["episode"]
    assert sha(source) == d["episode_sha256"]
    with h5py.File(source) as f:
        a = f["actions"][:]
        switches = [("close", int(np.flatnonzero(a[:, -1] > 0)[0]))]
        if d["skill"] == "transfer":
            op = np.flatnonzero(np.diff((a[:, -1] > 0).astype(int)) < 0) + 1
            assert len(op) == 1
            switches.append(("open", int(op[0])))
        events = []
        for name, k in switches:
            t = 5 * (k // 5)
            assert 5 <= t <= k < t + 5 and t + 10 <= len(a)
            assert (a[t - 1, 6] > 0) == (name == "open")
            assert (a[t + 4, 6] > 0) == (name == "close")
            assert np.array_equal((a[t - 5 : t + 5, 6] > 0), (np.arange(t - 5, t + 5) >= k) == (name == "close"))
            frames = []
            for i in [t - 5, t]:
                rgb = [cv2.imdecode(f[cam][i], 1)[:, :, ::-1].copy() for cam in ["front_png", "wrist_png"]]
                frames.append((*rgb, f["state"][i].astype(np.float32)))
            events.append((name, k, t, frames, a[t - 5 : t + 5]))
    return d, events


def generate(ds):
    from t3p_policy import noise_for

    with ThreadPoolExecutor(max_workers=3) as pool:
        for offset in range(0, len(ds), 24):
            for d, events in pool.map(inputs, ds[offset : offset + 24]):
                for name, k, t, seq, actions in events:
                    for tr in "AB":
                        prompt = d["instruction" if tr == "A" else "instruction_b"]
                        meta = dict(
                            id=d["physical_request"] + "-" + tr,
                            split=d["split"],
                            skill=d["skill"],
                            track=tr,
                            family=d["family_id"],
                            switch=name,
                            k=k,
                            t=t,
                        )
                        packets = [
                            (*x, prompt, noise_for(d["family_id"], d["split"], t // 5 - 1 + j))
                            for j, x in enumerate(seq)
                        ]
                        yield meta, packets, actions


def run_batch(engine, g):
    out = engine.act([v for _, packets, _ in g for v in packets])
    out = out.reshape(len(g), 2, 10, 7)
    vals = []
    for (meta, _, a), pred in zip(g, out, strict=True):
        rollout = pred[:, :5, :].reshape(10, 7)
        expected = a[:, 6] > 0
        actual = rollout[:, 6] > 0
        row = dict(
            **meta,
            before_ok=bool(expected[4] == actual[4]),
            after_ok=bool(expected[9] == actual[9]),
            bin_ok=bool(expected[4] == actual[4] and expected[9] == actual[9]),
            exact_10=bool(np.array_equal(expected, actual)),
            single10=bool((pred[0, 4, 6] > 0) == expected[4] and (pred[0, 9, 6] > 0) == expected[9]),
            reference=a.tolist(),
            predictions=pred.tolist(),
        )
        vals.append(row)
    return vals


def run():
    from t3p_policy import Inference

    verify()
    cv2.setNumThreads(1)
    model, adapter, digest = policy_ref("M0", 4000)
    assert digest == read(RUN / "selection/frozen.json")["M0"]["sha256"]
    ds = [
        d for d in lines(DATA / "demonstrations.jsonl") if d["split"] in ("train", "validation") and d["label"] == "ACT"
    ]
    assert len(ds) == 777 and sum(d["skill"] == "transfer" for d in ds) == 463
    keys = {
        (d["physical_request"] + "-" + tr, k)
        for d in ds
        for tr in "AB"
        for k in (("close", "open") if d["skill"] == "transfer" else ("close",))
    }
    assert len(keys) == 2480
    lock_spec(
        OUT / "protocol.json",
        dict(
            policy=model,
            checkpoint=digest,
            seed=SEED,
            code=sha(__file__),
            sampling="Two queries per event at floor5(command index) minus 5 and floor5(command index). Match previous and current block terminal gripper sign. ACT only.",
            events=len(keys),
            pilot=sha(RUN / "frozen_protocol.json"),
        ),
    )
    path = OUT / "events.jsonl"
    values = lines(path) if path.exists() else []
    known = {(row["id"], row["switch"]) for row in values}
    assert len(known) == len(values) and known <= keys
    if known != keys:
        engine = Inference(adapter, 16, OUT / "parity.json")
        smoke = generate(
            [
                ds[0],
                next(d for d in ds if d["skill"] == "transfer"),
                next(d for d in ds if d["split"] == "validation" and d["skill"] == "transfer"),
            ]
        )
        part = run_batch(engine, list(islice(smoke, 8)))
        assert len(part) == 8
        replay = run_batch(engine, list(islice(generate([ds[0]]), 2)))
        assert (
            max(
                np.max(abs(np.array(z["predictions"]) - np.array(u["predictions"])))
                for z, u in zip(part[:2], replay, strict=True)
            )
            < 1e-5
        )
        lock_spec(OUT / "smoke.json", part)
        parity = read(OUT / "parity.json")
        assert max(parity["canonical_single"], parity["new_observation_vs_eager"], *parity["graph_vs_eager"]) < 1e-5
        print("Verified smoke and graph parity", len(part) * 2, flush=True)
        rng = np.random.default_rng(SEED)
        records = (
            y for y in generate([ds[i] for i in rng.permutation(len(ds))]) if (y[0]["id"], y[0]["switch"]) not in known
        )
        with path.open("a", buffering=1) as f:
            while g := list(islice(records, 8)):
                if (RUN / "pause_requested.json").exists():
                    raise SystemExit(75)
                for item in run_batch(engine, g):
                    f.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
                    values.append(item)
    assert len(values) == len(keys) and {(r["id"], r["switch"]) for r in values} == keys
    totals = {}
    for split in ("train", "validation"):
        for k in ("close", "open"):
            sub = [v for v in values if v["split"] == split and v["switch"] == k]
            totals[split + "_" + k] = dict(
                n=len(sub),
                **{
                    key: sum(v[key] for v in sub) for key in ("before_ok", "after_ok", "bin_ok", "exact_10", "single10")
                },
            )
    lock_spec(OUT / "totals.json", totals)
    print(totals, flush=True)
    publish("switches", "M0 정상 교사 관측에서 그리퍼 제어 시점 확인 완료", totals)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with exclusive(OUT / "switch.lock"):
        run()
