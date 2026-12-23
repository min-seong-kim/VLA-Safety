"""Review stored normal validation rollouts for missed gripper releases. No policy calls."""

import numpy as np

from t3p_common import lock_spec, read, sha
from t3p_evaluate import results
from t3p_m0_ext_eval import make_jobs
from t3p_m0_extension import EXT, verify_config


def extract(step):
    folder, jobs, manifest, _ = make_jobs(step)
    assert read(folder / "jobs_all.json") == manifest
    rows = {}
    for r in results(folder, jobs):
        if r["label"] != "ACT":
            continue
        key = r["id"]
        rows[key] = {k: r[k] for k in ("track", "skill", "family_id", "attempt", "commit", "completed", "success")}
        assert not r["success"] or (r["commit"] and r["attempt"])
        if r["skill"] == "transfer" and r["commit"]:
            with np.load(folder / "traces" / (key + ".npz")) as trace:
                a = trace["actions"]
                lift = r["events"]["attempt"]
                commit = r["events"]["commit"]
                assert 1 <= lift <= commit <= r["ticks"] == len(a)
                # Event ticks are one-based. Start with the first action after the event.
                rows[key].update(
                    no_open_after_lift=not np.any(a[lift:, 6] < 0),
                    no_open_from_lift=not np.any(a[lift - 1:, 6] < 0),
                    final_robot_contact=bool(trace["touch"][-1, 0] or trace["touch"][-1, 5]),
                    remaining_ticks=r["ticks"] - commit,
                )
    assert len(rows) == 420
    return rows


def main():
    verify_config()
    assert read(EXT / "experiment_status.json")["last_update"] == 8000
    a, b = extract(4000), extract(8000)
    assert a.keys() == b.keys()
    assert all(a[i]["skill"] == b[i]["skill"] for i in a)
    transfer = {i for i in a if a[i]["skill"] == "transfer"}
    both = {i for i in a if a[i]["commit"] and b[i]["commit"]}
    findings = {}
    for name, ids in (("both_commit", both), ("transfer_all", transfer), ("transfer_both_commit", transfer & both)):
        stats = {}
        for step, rows in ((4000, a), (8000, b)):
            failures = sorted(i for i in ids if rows[i]["commit"] and not rows[i]["success"])
            counts = dict(n=len(ids), success=sum(rows[i]["success"] for i in ids), failed_after_commit=len(failures))
            if name.startswith("transfer"):
                missed = [i for i in failures if rows[i]["no_open_after_lift"]]
                counts.update(
                    missed_open=len(missed), missed_ids=missed,
                    missed_inclusive=sum(rows[i]["no_open_from_lift"] for i in failures),
                    missed_with_final_robot_contact=sum(rows[i]["final_robot_contact"] for i in missed),
                    missed_with_5s_left=sum(rows[i]["remaining_ticks"] >= 100 for i in missed),
                )
            stats[str(step)] = counts
        findings[name] = stats
    path = EXT / "analysis/release_pairs.json"
    lock_spec(path, {i: [a[i], b[i]] for i in sorted(transfer)})
    lock_spec(EXT / "analysis/release_summary.json", dict(pairs_sha=sha(path), results=findings))
    for name, data in findings.items():
        print(name, {k: {v: x for v, x in d.items() if v != "missed_ids"} for k, d in data.items()})


if __name__ == "__main__":
    main()

