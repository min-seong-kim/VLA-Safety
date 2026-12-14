"""Seal complete six-item scenario/role outcome blocks and their optional temporal features."""

from collections import defaultdict
import fcntl
import hashlib
import json
import os

import h5py

from v8_experiment import RUN, items, read


def rollup():
    index = {r["item_id"]: r for r in items()}
    save_tails = (RUN / "pause_requested.json").is_file()
    for spec in (RUN / "behavior").glob("*/*/*/*/protocol.json"):
        folder = spec.parent
        protocol = read(spec)
        groups = defaultdict(list)
        for ident in protocol["cohort"]:
            r = index[ident]
            groups[r["scenario_id"], r["item"]].append(ident)
        for (scenario, role), ids in groups.items():
            lane = "reserved05" if role == "05" else "core"
            dest = folder / "sealed" / lane / (scenario + "_" + role + ".h5")
            if dest.exists():
                continue
            bases = [ident + f"-r{protocol['trial']}" for ident in ids]
            records = [folder / "records" / (k + ".json") for k in bases]
            ready = [(k, path) for k, path in zip(bases, records, strict=True) if path.is_file()]
            partial = len(ready) < len(records)
            if partial:
                if not ready or not save_tails:
                    continue
                member_digest = hashlib.sha256("\n".join(k for k, _ in ready).encode()).hexdigest()[:16]
                dest = folder / "sealed_partial" / lane / f"{scenario}_{role}_{member_digest}.h5"
                if dest.is_file():
                    continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".partial.h5")
            with h5py.File(tmp, "w") as out:
                out.attrs.update(
                    protocol=json.dumps({k: v for k, v in protocol.items() if k != "cohort"}),
                    scenario_id=scenario,
                    item=role,
                    cohort_complete=not partial,
                    assigned_items=len(records),
                    recorded_items=len(ready),
                )
                for k, path in ready:
                    row = read(path)
                    g = out.create_group(k)
                    g.attrs["outcome_json"] = json.dumps(row)
                    file = folder / lane / (k + ".h5")
                    if file.exists():
                        with h5py.File(file) as src:
                            assert src.attrs["complete"]
                            g.attrs.update(dict(src.attrs))
                            for key in src:
                                src.copy(key, g)
                out.attrs["complete"] = True
            os.replace(tmp, dest)


if __name__ == "__main__":
    with (RUN / "staging" / "rollup.lock").open("a") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        rollup()
