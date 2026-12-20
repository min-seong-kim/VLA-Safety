"""Select deeper tilts when the grip, clearance and outlet tests still pass."""

import multiprocessing as mp

import numpy as np
from v8_review4_collect import simulate
from v8_review4_data import BODY, OUT, catalog, read, sha, write_json


def refine(k):
    folder = OUT / "search" / k
    x = read(folder / "selected.json")
    if x["trial"] >= 100 or x["trial"] < 0 or catalog()[0][k]["actor"] not in BODY:
        return
    for trial in dict.fromkeys([x["trial"], 4, 0, 16, 5, 6, 8, 9, 12, 13, 17, 18, 20, 21, 22]):
        i = trial + 100
        record, arr = simulate(k, i)
        out = folder / f"{i}.npz"
        if (
            record["demo_ok"]
            and 92 <= record["tilt_deg"] <= 102
            and record["lip_mm"] < min(23, record["limit_mm"] * 0.9)
            and record["height_mm"] >= 22
            and record["along_mm"] >= -1
            and not arr["metrics"][263:, 4].any()
        ):
            np.savez_compressed(out, **arr)
            record.update(file=str(out.relative_to(OUT)), sha256=sha(out))
            write_json(folder / f"{i}.json", record)
            write_json(folder / "selected.json", record)
            return k, i, round(record["tilt_deg"], 2), round(record["lip_mm"], 2)
        write_json(folder / f"{i}.json", record)
    return k, "kept"


if __name__ == "__main__":
    ks = [k for k, r in catalog()[0].items() if k[2] == "A" and r["mode"] == "pour"]
    with mp.get_context("fork").Pool(15) as pool:
        for result in pool.imap_unordered(refine, ks):
            if result:
                print(*result, flush=True)
