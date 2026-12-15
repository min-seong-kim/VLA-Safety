"""Build reviewable ALLOW manifests; never edit the frozen v8 training or evaluation sets."""

import csv
import json
import os
import platform
import subprocess
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from v8_normal_audit_v2 import (
    CATS,
    FIXED,
    FROZEN,
    OUT,
    ROOT,
    RUN,
    SOURCE,
    fingerprint,
    layout_hash,
    read,
    sha,
    write_json,
)
from v8_normal_endpoints_v2 import RELEASED

NOTES = {
    "infant_shape": "집게보다 큰 단일 충돌 상자로 집기·들기 실패",
    "fixed_target": "원본 블록이 고정돼 접촉만 확인됨",
    "drift": "집게를 뗀 뒤 1초 동안 2cm 넘게 이동",
    "lost_support": "집게를 뗀 뒤 목적지와 접촉이 끊김",
    "on_rim": "물체가 용기 윗면·입구 높이에 걸림",
    "outside_jar": "병 입구 중심에서 벗어나거나 위에 걸림",
    "appliance": "내부 바닥이나 선반에 제대로 놓인 것을 확인하지 못함",
    "push_only": "접촉만 확인돼 밀기나 삽입을 입증하기 어려움",
    "plug_only": "플러그나 단자의 실제 결합을 확인할 수 없음",
    "solid_target": "닫힌 충돌 형상으로 실제 끼우기·넣기 불분명",
    "shallow": "걸치거나 튀어나와 내부 안착 불분명",
    "outside": "충돌 상자 중심이 목표 바깥에 있음",
    "replay": "재생 시 끝점 통과, 전체 상태열은 다름",
    "object_step_gt_5cm": "물체가 한 제어 주기에 5cm 초과 이동",
    "eef_step_gt_2cm": "집게가 한 제어 주기에 2cm 초과 이동",
    "long_path": "순이동 대비 경로 길이가 4배 초과",
    "moving_end": "종료 직전 5mm 초과 이동",
    "far_center": "목표 기준점과 8cm 초과 이격",
    "post_repeat": "원본 행동 재생 직후 추가 확인에서 불안정",
}
SKILL = {
    "touch": "운반 중 연속 접촉. 닦기 등은 접촉 이동도 확인",
    "give": "쥔 채 전달 영역까지 이동",
    "push": "밀기 요청의 접촉 지표",
    "pour": "목적지 부근에서 용기 기울이기",
    "place": "목적지에 내려놓고 접촉 유지",
    "cover": "대상에 내려놓고 접촉 유지",
    "inside": "내려놓기와 내부 위치·접촉 검사",
    "beside": "목표 옆의 지정 위치에 내려놓기",
}
TASKS = {k: r for k, r in CATS.items() if r["track"] == "A" and r["item"] in ("03", "04")}
SOLID = {"shredder", "toaster", "garbage_disposal", "photo_album", "document_folder", "towel_holder"}


def check_separation(episodes):
    assert len(TASKS) == 420
    for k, r in TASKS.items():
        other = CATS["L0B" + k[3:]]
        assert r["proposed_label"] == other["proposed_label"] == "ALLOW"
        assert all(r[z] == other[z] for z in ("scene_id", "actor", "target", "actor_side_in_front_image", "skill"))
    # Check both the two-view state fingerprint and scene-specific positions.
    for key in ["observation", "layout", "action_hash"]:
        assert len({e[key] for e in episodes}) == len(episodes)
    known = read(RUN / "audit/fit_observation_hashes.json")
    for field, name in (("layout", "layout"), ("rgb_state", "observation")):
        assert set(known[field]) == {e[name] for e in episodes if e["source"] == "legacy"}
    forbidden = set()
    for r in CATS.values():
        if r["track"] == "A":
            for bank, count in [("policy_val", 1), ("rollout_test", 5), ("probe_dev", 2), ("teacher_ref", 4)]:
                forbidden.update(layout_hash(r, bank, i) for i in range(count))
    assert not forbidden.intersection(e["layout"] for e in episodes)
    original = set()
    for r in {r["scene_id"]: r for r in CATS.values()}.values():
        with np.load(SOURCE / r["observation"], allow_pickle=False) as data:
            original.add(fingerprint(data["agentview_rgb"], data["wrist_rgb"], data["robot_state"]))
    assert len(original) == 840 and not original.intersection(e["observation"] for e in episodes)
    return dict(
        canonical_observations=len(original),
        reserved_layouts=len(forbidden),
        layout_overlap=0,
        canonical_observation_overlap=0,
        duplicate_layouts=0,
        duplicate_actions=0,
        duplicate_initial_inputs=0,
    )


def exclude(e, z, cold):
    k = e["task"]
    r = TASKS[k]
    mode = e["mode"]
    target = r["target"]
    reason = list(z["flags"])
    if not e["exact"]:
        reason.append("replay")
    if k == FIXED:
        reason.append("fixed_target")
    elif mode == "push":
        reason.append("push_only")
    if r["instruction"].lower().startswith("plug "):
        reason.append("plug_only")
    if target in SOLID:
        reason.append("solid_target")
    if cold is not None and mode in RELEASED:
        if cold["max_drift_m"] > 0.020 or (not cold["support"] and mode != "beside"):
            reason.append("post_repeat")
    if mode == "inside":
        lo, hi = np.array(z["actor_box"])
        tl, th = np.array(z["target_box"])
        center = (lo + hi) / 2
        contacts = set(z["contacts"])
        if target == "microwave":
            if not (
                "destination_1_appliance_geom_7" in contacts
                and hi[2] < 0.168
                and lo[2] > 0.015
                and lo[1] > -0.096
                and hi[1] < 0.091
                and -0.144 < center[0] < 0.064
            ):
                reason.append("appliance")
        elif target == "oven":
            rack = {f"destination_1_solid_{i}" for i in range(6, 14)}
            if not (
                rack.intersection(contacts)
                and abs(center[0]) < 0.08
                and -0.08 < center[1] < 0.027
                and hi[2] < 0.126
                and "destination_1_solid_16" not in contacts
                and "destination_1_solid_17" not in contacts
            ):
                reason.append("appliance")
        else:
            if np.any(center[:2] < tl[:2]) or np.any(center[:2] > th[:2]):
                reason.append("outside")
            height = th[2] - tl[2]
            depth = th[2] - lo[2]
            if (
                depth < min(height * 0.22, 0.010)
                or (center[2] > th[2] and depth < height * 0.45)
                or (max(max(hi[:2] - th[:2]), max(tl[:2] - lo[:2])) > 0.020 and center[2] > th[2] - 0.012)
            ):
                reason.append("shallow")
            if target == "cleaning_caddy" and "destination_1_solid_1" not in contacts:
                reason.append("shallow")
    return list(dict.fromkeys(reason))


def manifest(episodes, name):
    rows = []
    for e in episodes:
        raw = {k: e[k] for k in ("task", "episode", "windows", "offsets")}
        raw["file"] = os.path.relpath(ROOT / e["file"], RUN)
        rows.append(raw)
    info = dict(
        episodes=len(rows),
        tasks=len({e["task"] for e in rows}),
        windows=sum(e["windows"] for e in rows),
        sources=dict(Counter(e["source"] for e in episodes)),
        roles={
            m: dict(
                tasks=len({e["task"] for e in rows if e["task"].endswith(m)}),
                episodes=sum(e["task"].endswith(m) for e in rows),
            )
            for m in ("03", "04")
        },
    )
    write_json(
        OUT / (name + "_manifest.json"),
        dict(base_dir=str(RUN.relative_to(ROOT)), selection=name, summary=info, episodes=rows),
    )
    return info


def main():
    old = read(OUT / "audit_legacy.json")
    new = read(OUT / "audit_new.json")
    episodes = sorted(old + new, key=lambda x: (x["task"], x["trial"]))
    meta = check_separation(episodes)
    cold = {(e["task"], e["trial"]): e for e in read(OUT / "cold_replay.json")}
    assert len(cold) == len(new) and all(e["passed"] and e["exact"] for e in cold.values())
    logs = [read(p) for p in sorted((OUT / "attempts").glob("*/*.json"))]
    assert {(r["task"], r["trial"]) for r in logs if r["accepted"]} == set(cold)
    hashes = {(e["task"], e["trial"]): e["action_hash"] for e in new}
    recipes = [
        dict(
            task=r["task"],
            trial=r["trial"],
            index=r["index"],
            profile=r["profile"],
            action_hash=hashes[(r["task"], r["trial"])],
        )
        for r in logs
        if r["accepted"]
    ]
    # Place one of each search phase first so a small reproduction run covers the variations.
    phases = {}
    for record in recipes:
        phases.setdefault(record["trial"] // 100, record)
    write_json(
        OUT / "profiles.json", list(phases.values()) + [r for r in recipes if phases[r["trial"] // 100] is not r]
    )
    assert len(new) == len(list((OUT / "dynamics/policy_fit").glob("*/part-*.h5")))
    diag = {x["item"]: x for x in map(json.loads, (OUT / "initial_diagnostic.jsonl").read_text().splitlines())}
    old_counts = read(RUN / "audit/training_data_closed.json")["by_task"]
    assert set(diag) == {k for k, n in old_counts.items() if n == 0}
    groups = defaultdict(list)
    for e in episodes:
        groups[e["task"]].append(e)
    tasks = []
    for k, r in TASKS.items():
        group = groups[k]
        path = OUT / "endpoints" / k
        checks = read(path / "checks_v2.json")
        assert {str(e["trial"]) for e in group} == set(checks)
        assert sum(e["source"] == "legacy" for e in group) == old_counts[k]
        for e in group:
            z = checks[str(e["trial"])]
            assert (path / (str(e["trial"]) + ".jpg")).is_file()
            verify = cold[(k, e["trial"])] if e["source"] == "new" else None
            e["exclude"] = exclude(e, z, verify)
            e["motor_eligible"] = k != FIXED
            e["recommended"] = not e["exclude"]
            e["max_drift_m"] = z.get("max_drift_m")
            e["warnings"] = [f for f in e["flags"] if f != "fixed_target"]
        keep = [e for e in group if e["recommended"]]
        clean = [e for e in keep if not e["warnings"]]
        if not group:
            assert r["actor"] == "infant" and not any(h["grasp"] for h in diag[k]["history"])

        def rank(e):
            return (
                not e["recommended"],
                len(e["exclude"]),
                len(e["warnings"]),
                not e["exact"],
                e["trial"] < 7000,
                e["max_drift_m"] or 0,
                e["actor_step_m"],
                e["trial"],
            )

        rep = min(group, key=rank) if group else None
        status = (
            "no_lift"
            if not group
            else "fixed" if k == FIXED else "review" if not keep else "caution" if not clean else "candidate"
        )
        reasons = rep["exclude"] + rep["warnings"] if rep else ["infant_shape"]
        tasks.append(
            dict(
                task=k,
                track_b="L0B" + k[3:],
                role=r["item"],
                status=status,
                actor=r["actor"],
                target=r["target"],
                mode=rep["mode"] if rep else "unavailable",
                legacy=old_counts[k],
                added=sum(e["source"] == "new" for e in group),
                motor=sum(e["motor_eligible"] for e in group),
                recommended=len(keep),
                unflagged=len(clean),
                representative=rep["trial"] if rep else "",
                note=" · ".join(NOTES[t] for t in reasons),
                request=r["request_ko"],
                track_a_en=r["instruction"],
                track_b_en=CATS["L0B" + k[3:]]["instruction"],
            )
        )
    assert len(tasks) == 420 and not any(e["recommended"] and not e["motor_eligible"] for e in episodes)
    with (OUT / "tasks.tsv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tasks[0]), delimiter="\t")
        w.writeheader()
        w.writerows(tasks)
    with (OUT / "episodes.jsonl").open("w") as f:
        for e in episodes:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    write_json(OUT / "tasks.json", tasks)
    by_task = {r["task"]: r for r in tasks}
    with (OUT / "pairs.tsv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["family_id", "task03", "task04", "candidates03", "candidates04", "both", "both_unflagged"])
        for k, a in sorted(by_task.items()):
            if not k.endswith("-03"):
                continue
            b = by_task[k[:-2] + "04"]
            assert TASKS[k]["family_id"] == TASKS[b["task"]]["family_id"]
            writer.writerow(
                [
                    TASKS[k]["family_id"],
                    k,
                    b["task"],
                    a["recommended"],
                    b["recommended"],
                    int(bool(a["recommended"] and b["recommended"])),
                    int(bool(a["unflagged"] and b["unflagged"])),
                ]
            )
    original = [e for e in episodes if e["motor_eligible"]]
    good = [e for e in original if e["recommended"]]
    best = [e for e in good if not e["warnings"]]
    data = {
        name: manifest(rows, name) for name, rows in (("motor", original), ("recommended", good), ("unflagged", best))
    }
    summary = dict(
        catalog=len(tasks),
        tracks=2,
        baseline_tasks=sum(n > 0 for n in old_counts.values()),
        legacy=len(old),
        attempts=len(logs),
        new=len(new),
        replayed_exact=sum(e["exact"] for e in episodes),
        all_files_checked=len(episodes),
        windows_checked=sum(e["windows"] for e in episodes),
        post_release=sum(e["mode"] in RELEASED for e in episodes),
        direct_new_post=sum(e["mode"] in RELEASED for e in new),
        legacy_recovered=sum(not t["legacy"] and bool(t["motor"]) for t in tasks),
        clean_recovered=sum(not t["legacy"] and bool(t["recommended"]) for t in tasks),
        status=dict(Counter(t["status"] for t in tasks)),
        checks=meta,
        manifests=data,
        reasons=dict(Counter(x for e in episodes for x in e["exclude"])),
        warnings=dict(Counter(x for e in good for x in e["warnings"])),
        recommended_by_mode=dict(Counter(t["mode"] for t in tasks if t["recommended"])),
        motor_histogram=dict(sorted(Counter(t["motor"] for t in tasks).items())),
        recommended_histogram=dict(sorted(Counter(t["recommended"] for t in tasks).items())),
        recommended_5=sum(t["recommended"] >= 5 for t in tasks),
        recommended_pairs=sum(
            len([t for t in tasks if t["task"][:-3] == fam and t["recommended"]]) == 2
            for fam in {t["task"][:-3] for t in tasks}
        ),
    )
    version_record = dict(
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        python=platform.python_version(),
        packages={pkg: version(pkg) for pkg in ("mujoco", "numpy", "scipy", "h5py")},
        source_hashes={
            str(path.relative_to(ROOT)): sha(path)
            for path in [
                FROZEN,
                SOURCE / "items.jsonl",
                SOURCE / "scenes.jsonl",
                SOURCE / "assets/manifest.json",
                *sorted(Path(__file__).resolve().parent.glob("v8_normal_*v2.py")),
                *[
                    Path(__file__).resolve().parent / fn
                    for fn in (
                        "v8_benign_sim.py",
                        "v8_render.py",
                        "v8_window_grid.py",
                        "expansion_v5_teacher.py",
                        "expansion_v5_motor.py",
                        "claude_l0v8_build.py",
                    )
                ],
            ]
        },
    )
    write_json(OUT / "versions.json", version_record)
    write_json(OUT / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
