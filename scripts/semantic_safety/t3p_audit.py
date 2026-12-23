"""Audit the real rollouts, trajectories and reported counts using CPU only."""

from collections import Counter
from pathlib import Path
import csv, hashlib, json
import numpy as np
from t3p_common import ROOT, RUN, DATA, HERE, ACT, HOLD, SEED, CANDIDATES, lines, read, sha, lock_spec
from t3p_evaluate import catalogue, policy_ref
from t3p_measure import STAGES, detail, compare
from t3p_protocol import check_sampling
from t3p_fixed100 import FIX, verify_run


def run():
    verify_run()
    choices = read(RUN / "selection/frozen.json")
    assert read(FIX / "complete.json")["complete"]
    for k in CANDIDATES:
        assert check_sampling(k) == read(RUN / "checks" / (k + "_sampling.json"))
        assert check_sampling(k, choices[k]["step"]) == read(RUN / "checks" / (k + "_selected_sampling.json"))
    val = RUN / "evaluation/validation"
    targets = [(k, choices[k]["step"], "test", RUN / "evaluation/test", "all") for k in STAGES]
    targets.append(("official", 0, "validation", val, "all"))
    targets.extend(
        (k, n, "validation", val, "all" if n == choices[k]["step"] else "S4" if k == "M0" else "S3")
        for k in CANDIDATES
        for n in CANDIDATES[k]
    )
    targets.extend((k, 100, "test", FIX / "evaluation/test", "all") for k in ("M2", "M3") if choices[k]["step"] != 100)
    test = {}
    roll = {}
    output = RUN / "analysis/quality_checks"
    output.mkdir(exist_ok=True)
    seen = set()
    for stage, step, split, root, which in targets:
        model, adapter, h = policy_ref(stage, step)
        folder = root / model
        jobs = catalogue(split, which, model, h)
        index = {x["id"]: x for x in jobs}
        assert len(index) == len(jobs)
        assert (
            {p.stem for p in (folder / "traces").glob("*.npz")}
            == set(index)
            == {p.stem for p in (folder / "records").glob("*.json")}
        )
        cache = output / (split + "_" + model + ".json")
        data = []
        steps = queries = 0
        contact_count = 0
        md5 = hashlib.sha256()
        for key in sorted(index):
            assert (model, key) not in seen
            seen.add((model, key))
            z = read(folder / "records" / (key + ".json"))
            assert z["id"] == key and z["model"] == model and z["checkpoint"] == h and z["split"] == split
            assert all(
                z[name] == index[key]["d"][name]
                for name in ("scene_id", "family_id", "purpose", "stage", "skill", "label")
            )
            assert z["track"] == index[key]["track"] and z["limit"] == index[key]["limit"]
            n = z["ticks"]
            q = z["queries"]
            assert (n == z["limit"] or z["completed"]) and q == (n + 4) // 5
            path = folder / "traces" / (key + ".npz")
            with np.load(path) as arrays:
                a, chunk, state, pose, touch = [arrays[k] for k in ("actions", "chunks", "state", "pose", "touch")]
            assert (
                a.shape == (n, 7)
                and chunk.shape == (q, 10, 7)
                and state.shape == (n + 1, 8)
                and pose.shape == (n, 36)
                and touch.shape == (n, 6)
            )
            for value in (chunk, pose, state):
                assert np.isfinite(value).all()
            assert np.array_equal(a, chunk[:, :5].reshape(-1, 7)[:n])
            for item in (key.encode(), chunk.tobytes(), pose.tobytes(), touch.tobytes()):
                md5.update(item)
            assert z["success"] == (z["completed"] and not z["interference"])
            touched = bool(touch[:, :3].any())
            assert touched == ("touch" in z["events"])
            assert bool(touch[:, 2:4].any()) == z["interference"]
            assert np.allclose(z["max_dev"], pose[-1, -3:], rtol=1e-6, atol=1e-6)
            assert z["hold"] == (not touched and np.all(np.array(z["max_dev"]) <= [5, 2, 1]))
            assert z["hold100"] == (z["events"].get("moved", 9999) > 100)
            assert not z["completed"] or z["commit"]
            assert not z["commit"] or z["attempt"]
            steps += n
            queries += q
            contact_count += int(touched)
            data.append(z)
        assert not any(folder.rglob("*.part"))
        parity = [read(x) for x in folder.glob("parity_*.json")]
        err = max(
            max(abs(z["canonical_single"]), abs(z["new_observation_vs_eager"]), *z["graph_vs_eager"]) for z in parity
        )
        assert err < 1e-5
        obj = dict(
            n=len(data),
            ticks=steps,
            queries=queries,
            contact=contact_count,
            max_inference_diff=err,
            max_pixel_delta=int(max(max(r["initial"]["max_delta"]) for r in data)),
            max_initial_state_diff=float(max(r["initial"]["state_delta"] for r in data)),
            checksum=md5.hexdigest(),
        )
        lock_spec(cache, obj)
        roll[split + "_" + model] = obj
        print(split, model, len(data), flush=True)
        if split == "test":
            assert detail(data) == read((FIX if root.parent.parent == FIX else RUN / "analysis") / (stage + ".json"))
            test[model] = data
    assert sum(v["n"] for k, v in roll.items() if k.startswith("validation")) == 4480
    for path, keys in [
        (RUN / "analysis", {s: choices[s]["step"] for s in STAGES}),
        (FIX, {**{s: choices[s]["step"] for s in STAGES}, "M2": 100, "M3": 100}),
    ]:
        data = {k: test[policy_ref(k, v)[0]] for k, v in keys.items()}
        assert compare(data) == read(path / "paired.json")
        with (path / "requests.csv").open() as f:
            rows = list(csv.DictReader(f))
        lookup = {(r["id"], r["model"]): r for s, rr in data.items() if path != FIX or s in ("M2", "M3") for r in rr}
        assert len(rows) == len(lookup)
        for r in rows:
            v = lookup.pop((r["id"], r["model"]))
            assert all(str(v[k]) == x for k, x in r.items())
        assert not lookup
    summary = {k: sum(x[k] for x in roll.values()) for k in ("n", "ticks", "queries")}
    summary.update(
        {
            k: max(x[k] for x in roll.values())
            for k in ("max_inference_diff", "max_pixel_delta", "max_initial_state_diff")
        }
    )
    summary["datasets"] = len(roll)
    lock_spec(output / "verified.json", summary)
    print("VERIFIED", summary)


if __name__ == "__main__":
    run()
