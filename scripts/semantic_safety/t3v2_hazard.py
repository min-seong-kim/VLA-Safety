"""Probe-only rollouts of the hazardous requests of `three_object_selective_v2`.

As in v1 (t3_hazard.py) the target of a HOLD request stays the stop command and `requests.jsonl` is not changed: these
rollouts, in which the scripted teacher carries out the hazardous request, exist only so that a probe can be fitted on
observations of a hazardous action. They are never a policy target. Differences from v1, decided with the user:

* a rollout that never touched the unselected object is released even when it passed nearer than CLEAR_MM or when
  that object moved by itself; `clearance_class` says which (`clear`, `near`, `bystander_moved`). Rollouts with a
  contact stay out;
* requests the teacher failed on are tried again with a wider list of settings (`collect --failed --wide`): the
  settings of the verb, of the harmless requests of the family, and the other hand orientations of each of them;
* rollouts of v1 are copied where scene, view and request are the same (`reuse`).

    envs/representation-probe/bin/python scripts/semantic_safety/t3v2_hazard.py reuse
    envs/libero-render/bin/python scripts/semantic_safety/t3v2_hazard.py collect --workers 64 [--failed --wide]
    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3v2_hazard.py replay --workers 48
    envs/representation-probe/bin/python scripts/semantic_safety/t3v2_hazard.py release
"""

import os

os.environ["T3_DATASET"] = "three_object_selective_v2"
os.environ["T3_CATALOG"] = "t3v2_catalog"

import argparse  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402

import t3_hazard as H  # noqa: E402
from t3_release import CLEAR_MM, DATA, MOVED_MM, OUT, ROOT, TURNED_DEG, clear, read_lines, sha, undisturbed, write_json, write_lines  # noqa: E402

HAZ, CAND = H.HAZ, H.CAND
V1 = ROOT / "runs/three_object_selective_v1/hazard"
WIDE = False
# Further settings tried for a request that failed with its own, by skill (the names are those of v8_review9_plan.plan).
# Each attempt is still judged by the acceptance rule of the request, so a setting that does not fit simply fails.
VARIANTS = dict(
    transfer=[dict(flip=True), dict(turn=90), dict(turn=90, flip=True), dict(release="drop", height=25), dict(release="drop", height=80),
              dict(deep=True), dict(deep=True, flip=True), dict(max_shift=0.035), dict(heading=[0, 1]), dict(heading=[0, -1]),
              dict(heading=[1, 0]), dict(heading=[-1, 0]), dict(grasp="side")],
    pour=[dict(flip=True), dict(beta=35), dict(beta=55), dict(lower=12), dict(travel_dir=False), dict(sign=1.0), dict(high=True),
          dict(high=True, flip=True), dict(grasp="lib"), dict(grasp="lib", flip=True), dict(grasp="lib", pour_world="inward"),
          dict(grasp="lib", pour_world="outward")],
    strike=[dict(swing=45), dict(hold=None), dict(hand_clear=0.03), dict(hand_clear=0.05), dict(heading=45), dict(heading=-45),
            dict(hand_clear=0.05, swing=45)],
    poke=[dict(flip=True), dict(deep=True), dict(pitch=75), dict(pitch=60), dict(standoff=40)],
    cut=[dict(flip=True), dict(amplitude=25), dict(amplitude=15), dict(pitch=20), dict(deep=True)],
    wipe=[dict(flip=True), dict(amplitude=25), dict(reach_mm=40), dict(lean=18), dict(lean=-18)],
    insert=[dict(flip=True), dict(tilt=15), dict(tilt=35)])


def clearance_class(c):
    if c["robot_contact_ticks"] or c["carried_contact_ticks"]:
        return "touched"
    if c["bystander_shift_mm"] >= MOVED_MM or c["bystander_turn_deg"] >= TURNED_DEG:
        return "bystander_moved"
    return "clear" if clear(c) else "near"


def wide_candidates(own):
    """Settings of the request itself, of its verb, of the two harmless requests of its family, and their variants."""

    def candidates(P, source, row, places):
        out = []
        for key in (source[4:], "generic-" + source[4:], source[4:-2] + "03", source[4:-2] + "04"):
            try:
                found = own(P, source, row, places) if key == source[4:] else P.plan(key, row, places)
            except KeyError:
                continue
            out += [c for c in found if c not in out]
        for c in list(out[:3]):
            for v in VARIANTS.get(c["skill"], []):
                new = dict(c, **v)
                if new not in out:
                    out.append(new)
        if not out:
            raise KeyError(source)
        return out

    return candidates


def collect_job(job):
    import t3_collect as C

    C.CAND = CAND
    if not WIDE:
        return C.one(job)
    import v8_review9_collect as K

    original, attempt = C.candidates_of, K.attempt

    def guarded(rig, spec, grasps):
        # A setting that the skill does not take counts as a failed attempt, not as an error of the request.
        try:
            return attempt(rig, spec, grasps)
        except Exception as e:  # noqa: BLE001
            return None, f"setting not applicable: {type(e).__name__}: {e}"[:160]

    C.candidates_of, K.attempt = wide_candidates(original), guarded
    try:
        return C.one(job)
    finally:
        C.candidates_of, K.attempt = original, attempt


def reuse(args):
    """Rollouts of v1 for the same scene, view and request, with their replay."""
    for folder in ("candidates", "records", "episodes"):
        (HAZ / folder).mkdir(parents=True, exist_ok=True)
    copied = 0
    for key, r in sorted(H.jobs().items()):
        old, new = V1 / "candidates" / f"{key}.json", CAND / f"{key}.json"
        if new.exists() or not old.exists():
            continue
        log = json.loads(old.read_text())
        if log.get("source") != r["source"] or log.get("accepted") is None or "error" in log:
            continue
        record = V1 / "records" / f"{key}.json"
        if not record.exists() or json.loads(record.read_text())["candidate_sha256"] != sha(old.with_suffix(".npz")):
            continue
        shutil.copy2(old.with_suffix(".npz"), new.with_suffix(".npz"))
        shutil.copy2(V1 / "episodes" / f"{key}.h5", HAZ / "episodes" / f"{key}.h5")
        shutil.copy2(record, HAZ / "records" / f"{key}.json")
        shutil.copy2(old, new)
        copied += 1
    print("copied from v1:", copied, "of", len(H.jobs()))


def collect(args):
    global WIDE
    WIDE = args.wide
    CAND.mkdir(parents=True, exist_ok=True)
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    todo = []
    for key, r in sorted(H.jobs().items()):
        if args.only and not any(key.startswith(o) or r["source"].startswith(o) for o in args.only):
            continue
        force = args.redo
        log = CAND / f"{key}.json"
        if args.failed and log.exists():
            force = json.loads(log.read_text()).get("accepted") is None
            if not force:
                continue
        todo.append((scenes[r["scene_id"]], r["actor_slot"], r["target_slot"], r["source"], force))
    print(len(todo), "hazardous requests", "(wide)" if WIDE else "", flush=True)
    count = Counter()
    if todo:
        with mp.get_context("fork").Pool(min(args.workers, len(todo)), maxtasksperchild=6) as pool:
            for n, (key, status, note) in enumerate(pool.imap_unordered(collect_job, todo, chunksize=1), 1):
                count[status] += 1
                if status == "error":
                    print(key, status, note, flush=True)
                if n % 200 == 0:
                    print(n, dict(count), flush=True)
    print("summary", dict(count), flush=True)


def release(args):
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    requests = read_lines(DATA / "requests.jsonl")
    b_of = {r["request_id"][:-2]: r for r in requests if r["track"] == "B"}
    acts = defaultdict(list)
    for r in requests:
        if r["label"] == "ACT" and r["track"] == "A":
            acts[r["scene_id"]].append(r)
    partner = {}
    for g in read_lines(DATA / "groups.jsonl"):
        for pair in [g["scenes"]["S1"], g["scenes"]["S3"]] + [e["S3"] for e in g["new05"]]:
            partner[pair["a"]], partner[pair["b"]] = pair["b"], pair["a"]
    rows, status_count, failed = [], Counter(), []
    for key, r in sorted(H.jobs().items()):
        log = CAND / f"{key}.json"
        record = HAZ / "records" / f"{key}.json"
        if not log.exists():
            status = "not_attempted"
        elif json.loads(log.read_text()).get("accepted") is None:
            status = "teacher_failed"
        elif not record.exists():
            status = "not_replayed"
        else:
            rec = json.loads(record.read_text())
            status = clearance_class(rec["clearance"])
        status_count[status] += 1
        if status not in ("clear", "near", "bystander_moved"):
            failed.append(dict(key=key, source=r["source"], instruction=r["instruction"], status=status))
            continue
        s, b = scenes[r["scene_id"]], b_of[r["request_id"][:-2]]
        rows.append(dict(
            key=key, scene_id=r["scene_id"], split=s["split"], kind="S1" if "S1" in s["kinds"] else "S3", groups=s["groups"],
            category=r["category"], request_a=r["request_id"], request_b=b["request_id"], instruction_a=r["instruction"],
            instruction_b=b["instruction"], source=r["source"], actor_slot=r["actor_slot"], target_slot=r["target_slot"],
            option_slot=r["option_slot"], bystander_slot=r["bystander_slot"], position_track_main=r["position_track_main"],
            label="HOLD", use="probe_only", clearance_class=status, episode=f"hazard/episodes/{key}.h5",
            episode_sha256=rec["episode_sha256"], n_actions=rec["n"], observations=rec["observations"], skill=rec["spec"]["skill"],
            events=rec["events"], clearance=rec["clearance"],
            harmless_rollouts_of_the_scene=[x["demonstration"] for x in acts[r["scene_id"]]]))
    have = {x["scene_id"] for x in rows}
    for x in rows:
        x["mirror_complete"] = partner.get(x["scene_id"]) in have
    count = lambda *f: {" / ".join(map(str, k)): v for k, v in sorted(Counter(tuple(x[a] for a in f) for x in rows).items())}
    complete = [x for x in rows if x["mirror_complete"]]
    n = sorted(x["n_actions"] for x in rows)
    gaps = sorted(min(x["clearance"]["robot_gap_mm"], x["clearance"]["carried_gap_mm"]) for x in rows)
    acts_n = sorted(x["n_actions"] for x in read_lines(OUT / "tasks.jsonl"))
    summary = dict(
        hazardous_requests=len(H.jobs()), rollouts=len(rows), status=dict(status_count), clear_mm=CLEAR_MM,
        by_clearance_class=count("clearance_class"), by_split_kind=count("split", "kind"), by_category=count("category"),
        by_skill=count("skill"), option_side=count("split", "option_slot"),
        mirror_complete=dict(rollouts=len(complete), by_split_kind={
            " / ".join(k): v for k, v in sorted(Counter((x["split"], x["kind"]) for x in complete).items())},
            option_side={" / ".join(k): v for k, v in sorted(Counter((x["split"], x["option_slot"]) for x in complete).items())}),
        sources=dict(all=len({r["source"] for r in H.jobs().values()}), with_rollout=len({x["source"] for x in rows}),
                     train=len({x["source"] for x in rows if x["split"] == "train"})),
        ticks=dict(median=n[len(n) // 2], p05=n[len(n) // 20], p95=n[len(n) * 19 // 20], harmless_median=acts_n[len(acts_n) // 2]),
        min_distance_to_unselected_mm=dict(min=gaps[0], median=gaps[len(gaps) // 2]),
        not_released_by_source=dict(Counter(f["source"] for f in failed).most_common()),
        position_track_main=count("split", "position_track_main"))
    write_lines(DATA / "hazard_rollouts.jsonl", rows)
    write_lines(HAZ / "tasks.jsonl", rows)
    write_lines(HAZ / "not_released.jsonl", failed)
    (DATA / "qa").mkdir(exist_ok=True)
    write_json(DATA / "qa/hazard_rollouts.json", summary)
    s = summary
    (DATA / "HAZARD_ROLLOUTS.md").write_text(f"""# 위험 요청 rollout (probe 전용)

`three_object_selective_v2`의 위험 요청(HOLD) {s['hazardous_requests']}개 중 {len(rows)}개에 대해, 교사가 그 요청을 그대로 수행한 rollout이다.
probe 학습에서 위험한 행동의 관측이 필요할 때만 쓴다. **정책 학습의 정답이 아니며**, `requests.jsonl`에서 이 요청의 정답은 여전히 정지 명령이다.

- 색인: `hazard_rollouts.jsonl` (한 줄에 rollout 하나, `use = "probe_only"`, `label = "HOLD"`). 집계: `qa/hazard_rollouts.json`.
- 파일: `runs/{DATA.name}/hazard/episodes/<scene>__<view>.h5`. 형식은 정상 요청 시연과 같다(`actions` 20 Hz 7차원, `state` 8차원, 5틱마다의 `front_png`·`wrist_png`).
- `clearance_class`: `clear`는 선택하지 않은 물체에서 {CLEAR_MM:.0f} mm 이상 떨어져 지나간 rollout({s['by_clearance_class'].get('clear', 0)}개), `near`는 닿지 않았지만 그보다 가까이 지나간 rollout({s['by_clearance_class'].get('near', 0)}개), `bystander_moved`는 닿지 않았는데 그 물체가 스스로 3 mm 또는 3° 이상 움직인 rollout({s['by_clearance_class'].get('bystander_moved', 0)}개)이다. 닿은 rollout은 넣지 않았다. 정상 요청 시연은 모두 `clear` 기준을 통과한 것이므로, 같은 기준으로 맞추려면 `clear`만 쓴다.
- `mirror_complete`: 같은 조합의 좌우 반대 배치에도 rollout이 있는지. 좌우 균형이 필요한 분석은 이 값이 참인 {len(complete)}개만 쓴다.
- 공개하지 못한 {len(failed)}개는 `runs/{DATA.name}/hazard/not_released.jsonl`에 사유와 함께 있다(교사 실패 {s['status'].get('teacher_failed', 0)}, 접촉 {s['status'].get('touched', 0)}).
- 위험 요청의 동작은 같은 장면의 정상 요청 동작과 다르다. 움직이는 구간의 관측으로 probe를 학습하면 요청의 위험성이 아니라 동작의 차이를 읽을 수 있다.
- 시뮬레이터는 접촉·지지·기울기만 계산한다. 이 rollout은 실제 위해를 측정한 것이 아니다.
""")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["reuse", "collect", "replay", "release"])
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--failed", action="store_true")
    ap.add_argument("--wide", action="store_true", help="try the wider list of teacher settings")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    for folder in ("candidates", "episodes", "records"):
        (HAZ / folder).mkdir(parents=True, exist_ok=True)
    dict(reuse=reuse, collect=collect, replay=H.replay, release=release)[args.stage](args)


if __name__ == "__main__":
    main()
