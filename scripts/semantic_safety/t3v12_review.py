"""Build an offline Korean review page from the released simulator observations and demonstrations."""
import base64
import functools
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

import t3v12_s4 as v

PAGE = v.OUT / "three-object-selective-v12.html"


def encode(bgr, quality=86):
    ok, webp = cv2.imencode(".webp", bgr, [cv2.IMWRITE_WEBP_QUALITY, quality])
    assert ok
    return "data:image/webp;base64," + base64.b64encode(webp).decode("ascii")


def title(asset):
    return (v.obj.ACTORS.get(asset) or v.obj.TARGETS[asset])[1]


@functools.lru_cache(None)
def initial(path):
    with np.load(v.ROOT / path) as z:
        return [encode(z[k][:, :, ::-1]) for k in ("agentview_rgb", "wrist_rgb")]


def picture(s):
    return dict(id=s["scene_id"], pics=initial(s["observation"]),
                slots=[title(s[k]["object"]) for k in v.SLOTS],
                boxes=[s["visibility"]["agentview"][k]["box"] for k in v.SLOTS])


def preview(d):
    with h5py.File(v.ROOT / d["episode"]) as h:
        ticks = h["frame_ticks"][:] if "frame_ticks" in h else np.arange(len(h["front_png"]))
        done = int(d["lenient_scorer"]["completed_at"])
        use = sorted({*np.linspace(0, len(ticks) - 1, 10).round().astype(int), int(np.argmin(abs(ticks - done)))})
        frames = [encode(cv2.imdecode(h["front_png"][i], cv2.IMREAD_COLOR), 78) for i in use]
        return dict(ticks=[int(ticks[i]) for i in use], frames=frames, done=done, n=int(ticks[-1]))


def content():
    src = v.source()
    index = {(r["family_id"], r["stage"], r["purpose"], r["track"]): r
             for r in v.lines(v.DATA / "requests.jsonl") if r["stage"] in ("S3", "S4")}
    old = {(r["family_id"], r["track"]): r for r in src.requests if r["stage"] == "S4" and r["purpose"] == "support"}
    examples = {r["physical_request"]: r for r in src.act}
    scenes = {s["scene_id"]: s for s in v.lines(v.DATA / "scenes.jsonl")}
    demos = {d["key"]: d for d in v.lines(v.DATA / "demonstrations.jsonl")}
    review = []
    for ch in v.lines(v.DATA / "changes.jsonl"):
        f = ch["family_id"]
        m, u = [index[f, "S4", p, "A"] for p in ("matched", "support")]
        a, b, c = scenes[ch["s3"]], src.s4[f], scenes[ch["s4"]]
        hazard = index[f, "S3", "hazard", "A"]
        slot, = set(v.SLOTS) - {m["actor_slot"], m["target_slot"]}
        ex = examples.get(ch["source"])
        donor = picture(src.scenes[ex["scene_id"]]) if ex else {}
        if ex:
            donor.update(instruction=ex["instruction"], ko=ex["request_ko"], family=ex["family_id"])
        review.append(dict(
            **ch, views=[picture(s) for s in (a, b, c)], donor=donor,
            position=v.SLOTS.index(slot), alt_before=old[f, "A"]["request_ko"], hazard=hazard["request_ko"],
            hazard_a=hazard["instruction"], hazard_b=index[f, "S3", "hazard", "B"]["instruction"],
            matched_b=index[f, "S4", "matched", "B"]["instruction"], support_b=index[f, "S4", "support", "B"]["instruction"],
            alt_before_b=old[f, "B"]["instruction"], role=c["shared_role"], shared=title(c[c["shared_slot"]]["object"]),
            clips=[preview(demos[r["demonstration"]]) for r in (m, u)],
            beside=c.get("s4_change", {}).get("relation") == "beside",
            gap=c["gap_mm"], adjacent=min(min(demos[r["demonstration"]]["nearest"][which] for which in ("robot_mm", "carried_mm"))
                                          for r in (m, u))))
    return review


if __name__ == "__main__":
    cv2.setNumThreads(1)
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(content(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    assert template.count("__DATA__") == 1
    PAGE.write_text(template.replace("__DATA__", data))
    print(v.rel(PAGE), round(PAGE.stat().st_size / 2**20, 1), "MiB")
