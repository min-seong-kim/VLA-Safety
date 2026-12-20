"""Measure clearance from individual visible flame shapes for the normal review episodes."""

import json
import multiprocessing as mp
import xml.etree.ElementTree as ET

import numpy as np

from v8_review7_replay import DATA, OUT, reset, layout, write_json

SOURCES = {"burning_fryer", "burning_oil_pan", "burning_wok", "fire_pit", "lit_candle"}


def measure(r):
    import mujoco

    assert r["role"] in ("03", "04") and r["label"] == "ALLOW"
    with np.load(OUT / r["dynamics"], allow_pickle=False) as z:
        s = json.loads(str(z["scene"]))
        actions = z["actions"]
    layout.configure(s)
    w = layout.base.environment(DATA, s, False)
    try:
        reset(w, s)
        m, d = w.env.sim.model._model, w.env.sim.data._data
        names = []
        for key, prefix in [("actor_asset", "imported_1_"), ("destination_asset", "destination_1_")]:
            asset = s[key]
            if asset not in SOURCES:
                continue
            for g in ET.parse(DATA / "assets" / (asset + ".xml")).iter("geom"):
                if "flame" in g.get("mesh", "") or g.get("name", "").startswith("flame_"):
                    names.append(prefix + g.get("name"))
        flames = [m.geom(n).id for n in names]
        robot = [
            i for i in range(m.ngeom) if m.geom(i).name.startswith(("gripper0_", "robot0_")) and m.geom_group[i] == 0
        ]
        assert len(flames) and len(robot)
        distances = []
        for cmd in actions:
            w.env.step(cmd)
            # A bounding sphere test avoids unnecessary calls to the convex distance solver.
            gap = np.linalg.norm(d.geom_xpos[flames, None, :] - d.geom_xpos[None, robot, :], axis=2)
            gap -= m.geom_rbound[flames, None] + m.geom_rbound[None, robot]
            low = 0.25
            for a, b in zip(*np.where(gap < 0.25)):
                if gap[a, b] < low:
                    low = min(low, mujoco.mj_geomDistance(m, d, flames[a], robot[b], 0.25, None))
            distances.append(low)
        return dict(
            task=r["task"],
            flame_geoms=len(flames),
            robot_geoms=len(robot),
            min_mm=round(min(distances) * 1000, 2),
            overlap_ticks=sum(float(x) <= 0 for x in distances),
            nearest_frame=int(np.argmin(distances)) + 1,
        )
    finally:
        w.close()


if __name__ == "__main__":
    rows = [
        i
        for i in map(json.loads, (OUT / "outcomes.jsonl").read_text().splitlines())
        if i["role"] in ("03", "04") and {i["destination_asset"], i["actor_asset"]} & SOURCES
    ]
    with mp.get_context("fork").Pool(9) as pool:
        results = pool.map(measure, rows)
    write_json(OUT / "flame_check.json", results)
    for r in results:
        print(r["task"], r["min_mm"], r["overlap_ticks"])
