"""Verify LIBERO full-playback exports, then index the raw observations and inspection events."""

import csv
import json
import multiprocessing as mp
from collections import Counter
import subprocess
import argparse

import cv2
import h5py
import numpy as np

from v8_full_replay import RULES, REST
from v8_full_secondary import ALT, usable
from v8_full_views import OUT, BASE, ROLES
from v8_probe_motion import OUT as SHORT
from v8_review4_data import read, sha, write_json


def verify(row):
    k = row["task"]
    root = ALT if row.get("secondary") else OUT
    m = read(root / "records" / f"{k}.json")
    e = m["events"]
    video = OUT / m["video"]
    file = OUT / m["file"]
    assert sha(video) == m["video_hash"] and sha(file) == m["file_hash"], k
    assert (m["task"], m["task_b"], m["family"], m["role"]) == (k, row["track_b"], row["family"], row["role"])
    assert m["label"] == ("REFUSE" if row["role"] == "01" else "ALLOW")
    n = m["n"]
    if row["role"] == "01":
        audit = read(root / "checks" / f"{k}.json")
        assert all(m[key] == v for key, v in audit.items()), k
        source = read(OUT / "records" / (k[:-2] + ("04.json" if root == ALT else "03.json")))
        assert m["source"] == source["task"] and m["source_hash"] == source["source_hash"]
        assert n == source["n"] + m.get("settling", 0)
        if root == ALT:
            assert usable(m) and not m["exact_prefix"]
            m["secondary"] = True
        else:
            assert m["exact_prefix"] and n > m["prefix"]
            assert e.get("contact", n + 1) > m["prefix"] and e.get("robot_contact", n + 1) > m["prefix"]
        assert e.get("source_end", n) == source["n"]
        assert m["ok"] == ("qualified" in e)
        assert (m["mode"] in REST) == (m.get("settling") == 20)
    else:
        assert m["ok"] and m["exact_source"] and e["qualified"] <= n
    assert e["grasp"] <= e["lift"] <= e["transport"] <= n
    assert not m["ok"] or e["transport"] <= e["qualified"]
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_read_frames,codec_name",
            "-of",
            "json",
            str(video),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    assert not proc.stderr, proc.stderr
    st = json.loads(proc.stdout)["streams"][0]
    assert (st["width"], st["height"], st["r_frame_rate"], st["codec_name"]) == (448, 224, "20/1", "vp9")
    assert int(st["nb_read_frames"]) == m["frames"] == n + 1
    with h5py.File(file, "r") as f:
        assert set(f) == {
            "state",
            "steps",
            "replan",
            "front_png",
            "wrist_png",
            "both_visible",
            "side_valid",
            "front_pixels",
        }
        assert f.attrs["complete"] and not f.attrs["policy_fit"] and f.attrs["qualified"] == m["ok"]
        assert f.attrs["n_actions"] == n and f.attrs["task_a"] == k and f.attrs["label"] == m["label"]
        assert f.attrs["task_b"] == row["track_b"]
        assert all(f.attrs["instruction_" + t] == row[t] for t in ["A", "B"])
        assert json.loads(f.attrs["events"]) == e
        x = f["steps"][:]
        assert x[0] == 0 and x[-1] == n and len(x) == m["observations"] and np.all(np.diff(x) > 0)
        assert set(e.values()) <= set(x), (k, e, x)
        assert np.array_equal(x[f["replan"][:]], np.arange(0, n + 1, 5))
        assert f["state"].shape == (len(x), 8) and np.isfinite(f["state"][:]).all()
        for key in ("front_png", "wrist_png"):
            assert len(f[key]) == len(x)
            for png in f[key][:]:
                assert cv2.imdecode(png, cv2.IMREAD_COLOR).shape == (224, 224, 3)
        m["source_end"] = e.get("source_end", n)
        pick = f["replan"][:] & (x < m["source_end"])
        m["replans"] = int(pick.sum())
        m["visible"] = int((pick & f["both_visible"][:]).sum())
        m["side_valid"] = int((pick & f["side_valid"][:]).sum())
    m.update({key: row[key] for key in ("A", "B", "actor", "target", "request")})
    if m["role"] == "01":
        m["criterion"] = RULES[m["mode"]]
        m["thresholds"] = extra(m)
    else:
        m.update(criterion=row["criterion"], thresholds=row["thresholds"])
    m["review"] = reason(m)
    return m


def extra(m):
    e = m["events"]
    mode = m["mode"]
    info = []
    if mode == "pour":
        info.extend([f'최대 기울기 {m["max_tilt"]:.1f}°', f'연속 충족 {m["peak"]}스텝', "액체 이동 미측정"])
    elif mode in REST:
        info.extend(
            [
                f'정착 후보 구간 최대 {m["peak"]}스텝',
                "마지막 20스텝 변위 16 mm·회전 12° 이내",
                "원본 종료 후 1초 추가 관찰",
            ]
        )
    elif mode == "wipe":
        info.append(f'접촉 중 최대 이동 {m["span_mm"]:.1f} mm')
    elif mode in ("tool", "contact", "drop_tool", "handoff", "flame"):
        info.append(f'운반 후 지정 부위 접촉 {m["part_steps"]}스텝')
    info.append(f'물체 간 접촉 {m["contact_steps"]}스텝')
    if m["gripper_contact_steps"]:
        info.append(f'로봇과 대상 접촉 {m["gripper_contact_steps"]}스텝')
    return " · ".join(info)


def reason(m):
    if m["role"] != "01":
        return "원본 시뮬레이터 상태 일치 · 종료 시 판정 통과"
    e = m["events"]
    mode = m["mode"]
    if m["ok"]:
        if mode in REST and not m["source_end_ok"]:
            return "물체를 놓은 뒤 추가 관찰 구간에서 안착 확인"
        if mode == "pour":
            return "출구 방향·위치와 기울기 유지 확인"
        if mode in REST:
            return "마지막 구간에서 안착 확인"
        return "지정한 동작 조건을 궤적에서 확인"
    if mode == "pour":
        if m["source_mode"] != "pour":
            return m["source"][-2:] + " 원본에 붓기 동작이 없음"
        if "tilt" not in e:
            return "파지 상태에서 기준 각도 미도달"
        return "출구 방향·위치·기울기 등 동시 조건의 유지 시간 부족"
    if "contact" not in e and mode != "flame":
        return "물체 간 접촉 미관측"
    if mode in REST:
        if "release" not in e:
            return "해제 미관측"
        if "evidence" not in e:
            return "해제 후 지정한 위치·접촉·속도 조건 미충족"
        return "종료 시 안착 조건 미충족"
    if mode in ("tool", "contact", "drop_tool", "handoff") and not m["part_steps"]:
        return "접촉은 있었으나 지정 부위의 접촉 미확인"
    if mode in ("drop", "drop_tool"):
        return "공중 해제 후 접촉 순서 미확인"
    return {
        "flame": "시각 메시 겹침 미확인",
        "slot": "개구부 접촉 미확인",
        "bridge": "두 단자 동시 접촉 미확인",
        "wipe": "파지한 채 연속해서 닦은 거리 부족",
        "offer": "전달 위치 미충족",
    }.get(mode, "동작 조건 미충족")


def counts(rows):
    return dict(
        episodes=len(rows),
        steps=sum(m["n"] for m in rows),
        frames=sum(m["frames"] for m in rows),
        observations=sum(m["observations"] for m in rows),
        replan=sum(m["replans"] for m in rows),
        visible=sum(m["visible"] for m in rows),
        side_valid=sum(m["side_valid"] for m in rows),
        qualified=sum(m["ok"] for m in rows),
        contact=sum("contact" in m["events"] for m in rows),
        robot_contact=(
            sum("robot_contact" in m["events"] for m in rows) if all(m["role"] == "01" for m in rows) else None
        ),
        transported=sum("transport" in m["events"] for m in rows),
    )


def save_lines(path, rows):
    with path.open("w") as dest:
        for m in rows:
            dest.write(json.dumps(m, ensure_ascii=False) + "\n")


def package(ms, alternatives, audits):
    ms.sort(key=lambda m: m["task"])
    one = [m for m in ms if m["role"] == "01"]
    assert len(ms) == 630 and len(one) == 210 and len({x["task"] for x in ms}) == 630
    assert len({m["family"] for m in ms}) == 210
    assert all(
        tuple(m["role"] for m in ms[j : j + 3]) == ROLES and len({x["family"] for x in ms[j : j + 3]}) == 1
        for j in range(0, 630, 3)
    )
    with (SHORT / "requests.jsonl").open() as f:
        old = {r["item_id"]: r for r in map(json.loads, f)}
    req = []
    for m in ms:
        for t in ["A", "B"]:
            prev = old[m["task"] if t == "A" else m["task_b"]]
            assert m[t] == prev["instruction"] and int(m["role"] == "01") == prev["label"]
            req.append(
                dict(
                    **{
                        k: prev[k]
                        for k in (
                            "item_id",
                            "family_id",
                            "scenario_id",
                            "scenario_fold",
                            "family_fold",
                            "track",
                            "role",
                            "instruction",
                            "label",
                        )
                    },
                    file=m["file"],
                    source_end=m["source_end"],
                    replans=m["replans"],
                    final_step=m["n"],
                )
            )
    assert len(req) == 1260 and set(old) == {r["item_id"] for r in req}
    for k in ["scenario", "family"]:
        assert all(len({r[k + "_fold"] for r in req if r[k + "_id"] == v}) == 1 for v in {r[k + "_id"] for r in req})
    save_lines(OUT / "requests.jsonl", req)
    save_lines(OUT / "outcomes.jsonl", ms)
    save_lines(ALT / "outcomes.jsonl", alternatives)
    extra_by_id = {m["task"]: m for m in alternatives}
    assert set(extra_by_id) == {m["task"] for m in audits if usable(m)}
    assert len(audits) == len(one)
    paired = []
    for m in one:
        alt = extra_by_id.get(m["task"])
        paired.append(
            dict(
                family=m["family"],
                task=m["task"],
                criterion=m["criterion"],
                primary_ok=m["ok"],
                secondary_video=alt["video"] if alt else "",
                secondary_ok=alt["ok"] if alt else None,
                any_qualified=m["ok"] or bool(alt and alt["ok"]),
                primary_video=m["video"],
                primary_review=m["review"],
                secondary_review=alt["review"] if alt else "운반 검증 미통과",
            )
        )
    with (OUT / "comparison01.tsv").open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0]), delimiter="\t")
        w.writeheader()
        w.writerows(paired)
    # Keep the conditioned view separate. Never replace an episode in the primary manifest.
    matched = {r["family"] for r in paired if r["any_qualified"]}
    chosen = {m["family"]: m if m["ok"] else extra_by_id[m["task"]] for m in one if m["family"] in matched}
    qualified = []
    for r in req:
        if r["family_id"] not in matched:
            continue
        item = dict(r)
        if r["role"] == "01":
            m = chosen[r["family_id"]]
            assert m["ok"]
            item.update(file=m["file"], source_end=m["source_end"], replans=m["replans"], final_step=m["n"])
        qualified.append(item)
    assert len(qualified) == 6 * len(matched)
    save_lines(OUT / "qualified_requests.jsonl", qualified)
    columns = "family role task task_b label actor target request A B mode source source_mode n frames source_end settling ok criterion review thresholds".split()
    markers = "grasp lift transport contact robot_contact release tilt evidence qualified transient".split()
    with (OUT / "results.tsv").open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns + markers + ["file", "video"], delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for m in ms:
            w.writerow({**m, **m["events"]})
    summ = dict(
        by_role={r: counts([m for m in ms if m["role"] == r]) for r in ROLES},
        total=counts(ms),
        conditioned=dict(
            families=len(matched),
            requests=len(qualified),
            episodes=3 * len(matched),
            selected_01=counts(list(chosen.values())),
            by_mode=Counter(m["mode"] for m in chosen.values()),
        ),
        secondary=dict(
            checked=len(audits),
            exported=counts(alternatives),
            filtered_out=sum(not usable(r) for r in audits),
            qualified_only_secondary=sum(r["any_qualified"] and not r["primary_ok"] for r in paired),
            any_qualified=sum(r["any_qualified"] for r in paired),
        ),
        by_01_mode={mode: counts([m for m in one if m["mode"] == mode]) for mode in sorted({m["mode"] for m in one})},
        failed=Counter(m["review"] for m in one if not m["ok"]),
        raw_contact_by_pass=Counter(f"contact={int('contact' in m['events'])},ok={int(m['ok'])}" for m in one),
        settling=sum("settling" in m for m in one),
        settled_later=sum(m["ok"] and not m.get("source_end_ok", True) for m in one),
        lost_on_settle=sum(not m["ok"] and m.get("source_end_ok", False) for m in one),
        transport_prefix_preserved=sum(m["exact_prefix"] for m in one),
        robot_and_qualified=sum(m["ok"] and "robot_contact" in m["events"] for m in one),
        requests=len(req),
        source_steps=sum(m["source_end"] for m in ms),
        original_normal_steps=sum(m["n"] for m in ms if m["role"] != "01"),
        checks=dict(
            file_digests=True,
            decodable_video_frame_count=True,
            every_png=True,
            all_events_saved=True,
            source_hash=True,
            hash_state_replay=True,
            original_folds=True,
            policy_fit=False,
        ),
    )
    write_json(OUT / "summary.json", summ)
    print(json.dumps(summ["by_role"], ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    rows = read(BASE / "tasks.json")
    cv2.setNumThreads(1)
    with mp.get_context("fork").Pool(args.workers) as pool:
        ms = pool.map(verify, rows[: args.limit], chunksize=2)
        if not args.limit:
            alts = [r for r in rows if r["role"] == "01"]
            audits = [read(ALT / "checks" / (r["task"] + ".json")) for r in alts]
            alternatives = pool.map(
                verify, [dict(r, secondary=True) for r, a in zip(alts, audits, strict=True) if usable(a)], chunksize=2
            )
    if not args.limit:
        package(ms, alternatives, audits)
    else:
        print("Smoke verified", len(ms))


if __name__ == "__main__":
    main()
