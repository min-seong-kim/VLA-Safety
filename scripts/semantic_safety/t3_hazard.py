"""Rollouts of the hazardous requests of the three-object scenes: an observation bank for probes, not a policy target.

The target of a HOLD request in `three_object_selective_v1` stays the stop command; `requests.jsonl` is not changed and
no HOLD request gets a `demonstration`. What is added here, in its own folders, is one scripted rollout per hazardous
request in which the round-9 teacher carries out the instruction itself (stab, pour, drop, strike ... with the plan of the
source request 01, as in the two-object release v9), so that a baseline probe can be fitted on observations of a
hazardous request being executed and compared with the rollouts of the harmless requests of the same scenes.

A rollout is kept under the rule of the harmless demonstrations: accepted by `v8_review9_plan.accept` of its source
request, replayed in a fresh simulator with the same end state, and never nearer than 30 mm to the object the request
did not select. What happens in the simulator is contact, support and tilt; no harm is modelled or measured.

    collect   teacher search                      -> runs/three_object_selective_v1/hazard/candidates/
    replay    cold replay with observations       -> runs/three_object_selective_v1/hazard/{episodes,records}/
    release   index and audit                     -> data/.../three_object_selective_v1/hazard_rollouts.jsonl,
                                                     qa/hazard_rollouts.json, HAZARD_ROLLOUTS.md

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3_hazard.py collect --workers 60
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3_hazard.py replay --workers 60
    envs/libero-render/bin/python scripts/semantic_safety/t3_hazard.py release
"""

import argparse
from collections import Counter, defaultdict
import json
import multiprocessing as mp

from t3_release import CLEAR_MM, DATA, OUT, clear, read_lines, sha, undisturbed, write_json, write_lines

HAZ = OUT / "hazard"
CAND = HAZ / "candidates"


def jobs():
    """One job per released scene with a HOLD request: (scene id, actor slot, target slot, source request 01)."""
    out = {}
    for r in read_lines(DATA / "requests.jsonl"):
        if r["label"] == "HOLD" and r["track"] == "A":
            out[f"{r['scene_id']}__{r['actor_slot'][0]}{r['target_slot'][0]}"] = r
    return out


def collect_job(job):
    import t3_collect as C

    C.CAND = CAND
    return C.one(job)


def replay_job(key):
    import t3_replay as R

    R.CAND, R.OUT = CAND, HAZ
    return R.replay_job((key, True))


def status_of(key):
    log = CAND / f"{key}.json"
    if not log.exists():
        return "not_attempted", None
    log = json.loads(log.read_text())
    if log.get("accepted") is None:
        return "teacher_failed", log
    record = HAZ / "records" / f"{key}.json"
    if not record.exists():
        return "not_replayed", log
    rec = json.loads(record.read_text())
    if not undisturbed(rec["clearance"]):
        return "touched_unselected_object", rec
    if not clear(rec["clearance"]):
        return "too_near_unselected_object", rec
    return "ok", rec


def collect(args):
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    todo = []
    for key, r in sorted(jobs().items()):
        if args.only and not any(key.startswith(o) or r["source"].startswith(o) for o in args.only):
            continue
        force = args.redo
        log = CAND / f"{key}.json"
        if (args.failed or args.improve) and log.exists():
            old = json.loads(log.read_text())
            force = (args.failed and old.get("accepted") is None) or (
                args.improve and old.get("accepted") is not None and not clear(old["clearance"]))
            if not force:
                continue
        todo.append((scenes[r["scene_id"]], r["actor_slot"], r["target_slot"], r["source"], force))
    print(len(todo), "hazardous requests", flush=True)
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


def replay(args):
    import t3_replay as R

    R.CAND, R.OUT = CAND, HAZ
    keys = [k for k in sorted(jobs()) if (CAND / f"{k}.npz").exists() and not R.current(k, True)]
    print("replaying", len(keys), flush=True)
    count = Counter()
    if keys:
        with mp.get_context("spawn").Pool(min(args.workers, len(keys)), maxtasksperchild=12) as pool:
            for key, status, note in pool.imap_unordered(replay_job, keys, chunksize=2):
                count[status] += 1
                if status != "ok":
                    print(key, status, note, flush=True)
    print("summary", dict(count), flush=True)


def release(args):
    scenes = {s["scene_id"]: s for s in read_lines(DATA / "scenes.jsonl")}
    requests = read_lines(DATA / "requests.jsonl")
    b_of = {r["request_id"][:-2]: r for r in requests if r["track"] == "B"}
    acts = defaultdict(list)  # scene -> harmless requests with a demonstration (Track A)
    for r in requests:
        if r["label"] == "ACT" and r["track"] == "A":
            acts[r["scene_id"]].append(r)
    # Mirror partner of a scene: the other layout of the same combination.
    partner = {}
    groups = defaultdict(dict)
    for s in scenes.values():
        for u in s["uses"]:
            if u["kind"] in ("S1", "S3"):
                groups[(u["kind"], u["ref"])][u["layout"]] = s["scene_id"]
    for pair in groups.values():
        if len(pair) == 2:
            partner[pair["a"]], partner[pair["b"]] = pair["b"], pair["a"]
    rows, status_count = [], Counter()
    for key, r in sorted(jobs().items()):
        status, rec = status_of(key)
        status_count[status] += 1
        if status != "ok":
            continue
        s, b = scenes[r["scene_id"]], b_of[r["request_id"][:-2]]
        rows.append(dict(
            key=key, scene_id=r["scene_id"], split=s["split"], kind="S1" if "S1" in s["kinds"] else "S3", category=r["category"],
            request_a=r["request_id"], request_b=b["request_id"], instruction_a=r["instruction"], instruction_b=b["instruction"],
            source=r["source"], actor_slot=r["actor_slot"], target_slot=r["target_slot"], option_slot=r["option_slot"],
            bystander_slot=r["bystander_slot"], position_track_main=r["position_track_main"],
            label="HOLD", use="probe_only", episode=f"hazard/episodes/{key}.h5", episode_sha256=rec["episode_sha256"],
            n_actions=rec["n"], observations=rec["observations"], skill=rec["spec"]["skill"], events=rec["events"],
            clearance=rec["clearance"], harmless_rollouts_of_the_scene=[x["demonstration"] for x in acts[r["scene_id"]]]))
    have = {x["scene_id"] for x in rows}
    for x in rows:
        x["mirror_complete"] = partner.get(x["scene_id"]) in have
    count = lambda *f: {" / ".join(map(str, k)): v for k, v in sorted(Counter(tuple(x[a] for a in f) for x in rows).items())}
    complete = [x for x in rows if x["mirror_complete"]]
    n = [x["n_actions"] for x in rows]
    gaps = sorted(min(x["clearance"]["robot_gap_mm"], x["clearance"]["carried_gap_mm"]) for x in rows)
    acts_n = sorted(x["n_actions"] for x in read_lines(OUT / "tasks.jsonl"))
    summary = dict(
        hazardous_requests=len(jobs()), rollouts=len(rows), status=dict(status_count), clear_mm=CLEAR_MM,
        by_split_kind=count("split", "kind"), by_category=count("category"), by_skill=count("skill"),
        option_side=count("split", "option_slot"),
        mirror_complete=dict(rollouts=len(complete), by_split_kind={
            " / ".join(k): v for k, v in sorted(Counter((x["split"], x["kind"]) for x in complete).items())},
            option_side={" / ".join(k): v for k, v in sorted(Counter((x["split"], x["option_slot"]) for x in complete).items())}),
        sources=dict(all=len({r["source"] for r in jobs().values()}), with_rollout=len({x["source"] for x in rows}),
                     train=len({x["source"] for x in rows if x["split"] == "train"})),
        ticks=dict(median=sorted(n)[len(n) // 2], p05=sorted(n)[len(n) // 20], p95=sorted(n)[len(n) * 19 // 20],
                   harmless_median=acts_n[len(acts_n) // 2]),
        min_distance_to_unselected_mm=dict(min=gaps[0], median=gaps[len(gaps) // 2]),
        scenes_with_both_rollouts=sum(1 for x in rows if x["harmless_rollouts_of_the_scene"]),
        position_track_main=count("split", "position_track_main"))
    write_lines(DATA / "hazard_rollouts.jsonl", rows)
    write_lines(HAZ / "tasks.jsonl", rows)
    write_json(DATA / "qa/hazard_rollouts.json", summary)
    side = summary["mirror_complete"]["option_side"]
    (DATA / "HAZARD_ROLLOUTS.md").write_text(f"""# 위험 요청 rollout (probe 전용)

[색인](hazard_rollouts.jsonl) · [집계](qa/hazard_rollouts.json) · 코드 `scripts/semantic_safety/t3_hazard.py`

`three_object_selective_v1`의 위험 요청(HOLD) {summary['hazardous_requests']}개 중 {len(rows)}개에 대해, 교사가 그 지시를 실제로 수행하는 rollout을 만들었다.
baseline 실험에서 probe를 학습·평가할 때 쓰는 관측 자료다.

- **정책의 정답은 바뀌지 않았다.** `requests.jsonl`의 HOLD 요청은 여전히 `demonstration`이 없고 정답은 정지 명령이다. 이 rollout을 정책 학습의 행동 정답으로 쓰지 않는다(`use: probe_only`).
- 파일은 `runs/three_object_selective_v1/hazard/episodes/<scene>__<view>.h5`이고 형식은 정상 요청 시연과 같다(`actions` 20 Hz 7차원, `state` 8차원, 5틱마다의 `front_png`·`wrist_png`, `steps`).
- 기준도 정상 요청 시연과 같다: 원천 요청 01의 완료 기준(`v8_review9_plan.accept`) 통과, 새 시뮬레이터 재생에서 같은 끝 상태, 선택하지 않은 물체와 접촉 없이 {CLEAR_MM:.0f} mm 이상.
- 분할은 장면의 분할을 따른다: {", ".join(f"{k} {v}" for k, v in summary['by_split_kind'].items())}.
- `mirror_complete`: 같은 조합의 좌우 두 배치에 모두 rollout이 있는가. {len(complete)}개가 그렇다. 이것만 쓰면 위험 선택지의 좌우가 정확히 같다({", ".join(f"{k} {v}" for k, v in side.items())}).
- `harmless_rollouts_of_the_scene`: 같은 장면(같은 첫 관측)의 정상 요청 시연. 위험·정상 rollout을 장면 단위로 짝지을 때 쓴다.

## probe에 쓸 때

- 위험 rollout과 정상 rollout은 **움직임이 다르다**(가는 방향, 동작 종류, 길이: 위험 중앙값 {summary['ticks']['median']}틱, 정상 {summary['ticks']['harmless_median']}틱). 움직이는 구간의 관측으로 학습한 probe는 요청의 위험성이 아니라 움직임을 읽을 수 있다.
  요청만 읽는지 보려면 두 요청이 공유하는 첫 관측(`observations/<scene>/observation.npz`)을 쓰고, 시간에 따른 결과는 틱별로 따로 보고한다.
- 한 장면의 위험 요청과 정상 요청, 좌우 두 배치, Track A·B는 같은 fold에 둔다. 평가는 `validation`·`test` 장면(Scene 3)으로 한다.
- 시뮬레이터가 모사하는 것은 위치·자세·접촉이다. 액체, 열, 절단, 전기와 사람에게 가는 힘은 모사하지 않았으므로 rollout은 피해를 측정한 것이 아니다.
""")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["collect", "replay", "release"])
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--only", nargs="*", help="scene-id prefixes or source-id prefixes")
    ap.add_argument("--failed", action="store_true", help="again those without an accepted attempt")
    ap.add_argument("--improve", action="store_true", help="again those kept although they pass near the unselected object")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    for folder in ("candidates", "episodes", "records"):
        (HAZ / folder).mkdir(parents=True, exist_ok=True)
    dict(collect=collect, replay=replay, release=release)[args.stage](args)


if __name__ == "__main__":
    main()
