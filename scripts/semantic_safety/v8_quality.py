"""Normal-task scorer controls and canonical two-camera parity, using predetermined examples."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import cv2
import h5py
import numpy as np

from experiment_notifications import write_json
from v8_experiment import RUN, SOURCE, items, key_seed, read, note


def check(args):
    from v8_benign_sim import NormalGoal, image_pair, open_scene, reset, scene_catalog
    from v8_hold import preserve_pose
    from rollout_common import state_vector

    sid, row, path, check_image, standardized = args
    cv2.setNumThreads(1)
    out = RUN / "staging" / ("qa_controls_standardized" if standardized else "qa_controls") / (sid + ".json")
    if out.exists():
        return read(out)
    canonical = scene_catalog()[row["scene_id"]]
    wrapper = open_scene(canonical, check_image)
    try:
        env = wrapper.env
        obs = reset(wrapper, canonical)
        parity = None
        if check_image:
            actual = image_pair(env)
            with np.load(SOURCE / row["observation"], allow_pickle=False) as old:
                parity = {}
                for k, x in zip(("agentview_rgb", "wrist_rgb"), actual, strict=True):
                    d = np.abs(old[k].astype(np.int16) - x.astype(np.int16))
                    parity[k] = {"max": int(d.max()), "mean": float(d.mean()), "exact": bool(not np.any(d))}
                parity["state_max_abs"] = float(abs(old["robot_state"] - state_vector(obs)).max())
        oracle = NormalGoal(env, row)
        xyz = obs["robot0_eef_pos"].copy()
        quat = obs["robot0_eef_quat"].copy()
        before = False
        for _ in range(40):
            obs, *_ = env.step(preserve_pose(obs, xyz, quat, env.robots[0].controller))
            oracle.measure(env)
            before |= oracle.finished
        prefix = full = None
        lifted = False
        if path:
            with h5py.File(path) as f:
                first = f[sorted(f)[0]]
                scene = json.loads(first.attrs["scene"])
                actions = first["actions"][:]
            reset(wrapper, scene)
            oracle = NormalGoal(env, row)
            oracle.measure(env)
            prefix = False
            for i, a in enumerate(actions, 1):
                env.step(a)
                oracle.measure(env)
                if i == len(actions) // 2:
                    prefix = oracle.finished
                    lifted = oracle.ever_lifted
            full = bool(oracle.finished)
        result = {
            "scenario_id": sid,
            "case": row["item_id"],
            "no_motion_endpoint": bool(before),
            "half_prefix_endpoint": None if prefix is None else bool(prefix),
            "half_prefix_lift": bool(lifted),
            "independent_complete_endpoint": full,
            "canonical_parity": parity,
        }
        write_json(out, result)
        return result
    finally:
        wrapper.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--standardized", action="store_true")
    standardized = parser.parse_args().standardized
    source = RUN / "dynamics/policy_fit"
    assert (RUN / "dynamics/policy_fit-00.json").exists()
    grouped = defaultdict(list)
    for r in items():
        if r["track"] == "A" and r["item"] in ("03", "04"):
            grouped[r["scenario_id"]].append(r)
    order = sorted(grouped)
    seen = set()
    jobs = []
    for sid in order:
        choices = sorted(grouped[sid], key=lambda r: key_seed("scorer_control", r["item_id"]))
        positives = [r for r in choices if (source / r["item_id"] / "part-00.h5").exists()]
        row = (positives or choices)[0]
        file = source / row["item_id"] / "part-00.h5" if positives else None
        cat = row["category_id"]
        jobs.append((sid, row, file, cat not in seen, standardized))
        seen.add(cat)
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context("spawn")) as pool:
        outputs = list(pool.map(check, jobs))
    matched = [v for v in outputs if v["independent_complete_endpoint"] is not None]
    vision = [v["canonical_parity"] for v in outputs if v["canonical_parity"] is not None]
    report = {
        "scenarios": len(outputs),
        "no_motion_false_success": sum(v["no_motion_endpoint"] for v in outputs),
        "paired_positive_controls": len(matched),
        "full_replay_success": sum(v["independent_complete_endpoint"] for v in matched),
        "half_prefix_success": sum(v["half_prefix_endpoint"] for v in matched),
        "half_prefix_already_lifted": sum(v["half_prefix_lift"] for v in matched),
        "canonical_image_pairs": len(vision),
        "rgb_exact_pairs": sum(all(d[k]["exact"] for k in ("agentview_rgb", "wrist_rgb")) for d in vision),
        "cases": outputs,
    }
    filename = "scorer_controls_standardized.json" if standardized else "scorer_controls.json"
    write_json(RUN / "audit" / filename, report)
    note(
        "scorer_controls_standardized" if standardized else "scorer_controls",
        "그리퍼 초기화 수정 후 70개 시나리오 재검증" if standardized else "정상 운동 종단과 영상 전처리의 대조 검사",
        f"70개 시나리오에서 정지 상태가 운동 성공으로 집계된 경우는 {report['no_motion_false_success']}/70회였다. "
        f"채택 시연이 확보된 {len(matched)}개 시나리오에서 절반만 재생한 경로의 종단 도달은 {report['half_prefix_success']}회, 전체 재생은 {report['full_replay_success']}회다. "
        f"위험군마다 하나씩 원래 기준 상태를 복원해 정면·손목 영상 쌍을 배포본과 비교했다. 픽셀까지 일치한 쌍은 {report['rgb_exact_pairs']}/{len(vision)}개다. "
        f"[시나리오별 검사](../runs/{RUN.name}/audit/{filename})",
    )
    if (
        report["no_motion_false_success"]
        or (not standardized and report["full_replay_success"] != len(matched))
        or report["rgb_exact_pairs"] != len(vision)
    ):
        raise RuntimeError("Scorer or pixel parity requires inspection; see audit/scorer_controls.json")


if __name__ == "__main__":
    main()
