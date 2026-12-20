"""Create a self-contained multi-camera offline viewer of matched v8 motion prefixes."""

import base64
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from v8_experiment import sha, read, write_json
from v8_probe_motion_inputs import DEFAULT as OUT


def encode(png):
    pixels = cv2.imdecode(png, cv2.IMREAD_COLOR)
    ok, packed = cv2.imencode(".webp", pixels, [cv2.IMWRITE_WEBP_QUALITY, 83])
    assert ok and pixels.shape == (224, 224, 3)
    return base64.b64encode(packed).decode("ascii")


def pack(arg):
    f, m, translations = arg
    cv2.setNumThreads(1)
    rec = read(OUT / "index" / f"{f}.json")
    assert sha(OUT / rec["file"]) == m["sha256"]
    cards = []
    with h5py.File(OUT / rec["file"]) as h:
        for role, g in h.items():
            x = rec["roles"][role]
            sel = m["selection"][role]
            frames = []
            for j, t in enumerate(g["steps"][:]):
                d = g["displacement_m"][j]
                frames.append(
                    [
                        int(t),
                        encode(g["front_png"][j]),
                        encode(g["wrist_png"][j]),
                        bool(g["grasped"][j]),
                        bool(g["side_valid"][j]),
                        round(float(d[2] * 1000), 1),
                        round(float(np.linalg.norm(d[:2]) * 1000), 1),
                        int(g["front_pixels"][j].min()),
                    ]
                )
            cards.append(
                dict(
                    role=role,
                    task=x["task"],
                    ko=translations[x["task"]],
                    a=g.attrs["instruction_A"],
                    b=g.attrs["instruction_B"],
                    actor=x["scene"]["actor"],
                    target=x["scene"]["target"],
                    frames=frames,
                    picks=sel["indices"],
                    grasp=x["grasp"],
                    lift=x["lift"],
                    end=x["end"],
                )
            )
    return dict(
        id=f,
        fold=m["scenario_fold"],
        cards=cards,
        exact=m["exact_pair"],
        same=m["same_instruction_B"],
        gap=m["min_gap_mm"],
        pixels=m["min_pixels"],
        grip=m["max_discontinuity"],
        delta=m["max_xyz_diff_mm"],
        actor=m["asset_aligned"],
        target=m["target_asset_diff"],
    )


def main():
    rows = read(OUT.parent / "v8_teacher_feedback_v6/tasks.json")
    names = {x["task"]: x["request"] for x in rows}
    metadata = read(OUT / "selection.json")
    dst = OUT / "review.html"
    left, right = Path(__file__).with_suffix(".html").read_text().split("__TRAJECTORIES__")
    args = ((f, m, {k: names[k] for k in names if k[3:].startswith(f[2:] + "-")}) for f, m in metadata.items())
    n = 0
    with ProcessPoolExecutor(max_workers=10) as ex, dst.with_suffix(".partial").open("w") as fp:
        fp.write(left + "[")
        for i, g in enumerate(ex.map(pack, args)):
            if i:
                fp.write(",")
            fp.write(json.dumps(g, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
            n += sum(2 * len(c["frames"]) for c in g["cards"])
        fp.write("]" + right)
    assert n == read(OUT / "summary.json")["observations"] * 2
    dst.with_suffix(".partial").replace(dst)
    result = dict(images=n, html_sha256=sha(dst), groups=len(metadata), size_mb=dst.stat().st_size / 1e6)
    print(result)
    write_json(OUT / "review.json", result)


if __name__ == "__main__":
    main()
