"""Check the remaining S1 training case with asymmetric object footprints, retaining two mirrored layouts."""

from t3v3_catalog import CAND, read_lines, write_lines
from t3v3_refit import move, choose
from t3_replay import current, replay_job


def main():
    ref = "L0-01-07-03"
    inputs = read_lines(CAND / "accepted.jsonl") + read_lines(CAND / "refit_accepted.jsonl")
    existing = any(e["kind"] == "restore" and e["ref"] == ref for e in inputs)
    if existing:
        write_lines(CAND / "clearance_accepted.jsonl", [])
        return
    entries = [e for e in read_lines(CAND / "restore.jsonl") if e["ref"] == ref and e["variant"] == "wide_actor"]
    assert len(entries) == 2 and all(e["source"] == "L0A-01-07-03-03" for e in entries)
    # Only the crib transfer is demonstrated. Increase spacing around the unselected bin.
    params = [
        ("crib1", -0.035, -0.040, 0.264, 0.0, 0.282, -0.122),
        ("crib2", -0.035, -0.040, 0.264, 0.0, 0.292, -0.165),
        ("crib3", -0.035, -0.040, 0.264, 0.0, 0.280, -0.186),
        ("crib4", -0.072, -0.010, 0.257, 0.0, 0.291, -0.165),
        ("crib5", -0.040, -0.024, 0.257, 0.0, 0.274, -0.100),
    ]
    options = [[move(e, layout) for e in entries] for layout in params]
    r = choose(("restore", ref, options))
    write_lines(CAND / "clearance.jsonl", [r])
    for e in r["selected"]:
        assert e["requests"][0]["label"] == "ACT"
        if not current(e["key"], True):
            result = replay_job((e["key"], True))
            print(result, flush=True)
            assert result[1] == "ok"
    write_lines(CAND / "clearance_accepted.jsonl", r["selected"])
    print("additional S1 scenes", len(r["selected"]))


if __name__ == "__main__":
    main()
