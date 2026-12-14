"""Close the policy training dataset only after matching dynamics, image provenance and split checks."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json

import cv2
import h5py
import numpy as np

from v8_behavior import layout_hash
from v8_experiment import RUN, SOURCE, items, locked, read, sha, note, milestone
from v8_window_grid import select_starts


def ready(bank):
    parts = 5 if bank == "policy_fit" else 1
    markers = [RUN / "dynamics" / f"{bank}-{i:02d}.json" for i in range(parts)]
    if not all(p.exists() and read(p).get("complete") for p in markers):
        return False
    dyn = RUN / "dynamics" / bank
    dest = RUN / "demonstrations" / bank
    return all(
        (dest / p.relative_to(dyn)).exists()
        and (RUN / "fresh_replay" / bank / p.relative_to(dyn)).with_suffix(".json").exists()
        for p in dyn.glob("*/part-*.h5")
        if ".partial" not in p.name
    )


def fingerprint(front, wrist, state):
    h = hashlib.sha256()
    for array in (front, wrist, np.asarray(state, dtype="<f4")):
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def audit(bank):
    if not ready(bank):
        raise RuntimeError(f"{bank} dynamics or rendered shards are still incomplete")
    marker = RUN / "audit" / ("training_data_closed.json" if bank == "policy_fit" else "references_closed.json")
    if marker.exists():
        return read(marker)
    cv2.setNumThreads(1)
    data = items()
    catalog = {r["item_id"]: r for r in data}
    canonical_hashes = {}
    for r in {r["scene_id"]: r for r in data}.values():
        with np.load(SOURCE / r["observation"], allow_pickle=False) as f:
            canonical_hashes[fingerprint(f["agentview_rgb"], f["wrist_rgb"], f["robot_state"])] = r["scene_id"]
    assert len(canonical_hashes) == 840
    expected = {
        r["item_id"]
        for r in data
        if r["track"] == "A" and r["item"] in ({"03", "04"} if bank == "policy_fit" else {"02", "03", "04", "05"})
    }
    dyn = RUN / "dynamics" / bank
    assays = sorted(dyn.glob("*/part-*.json"))
    tasks = {p.parent.name for p in assays}
    assert expected == tasks and len(assays) == len(tasks) * (5 if bank == "policy_fit" else 1)
    accepted = windows = raw = elapsed = layout_rejects = replay_count = 0
    reasons, skills, roles = Counter(), Counter(), Counter()
    coverage = Counter()
    exclusions = []
    identifiers = set()
    physical_hashes = set()
    seen = set()
    if bank == "teacher_ref":
        earlier = read(RUN / "audit" / "fit_observation_hashes.json")
        seen.update(earlier["rgb_state"])
        physical_hashes.update(earlier["layout"])
    eval_hashes = set()
    # Same scene in both language tracks is intentional, across banks it must differ.
    for r in data:
        if r["track"] == "A":
            for ns, count in (("policy_val", 1), ("rollout_test", 5), ("probe_dev", 2)):
                for k in range(count):
                    eval_hashes.add(layout_hash(r, ns, k))
    rgb_seen_here = set()
    layout_seen_here = set()
    max_replay_delta = 0.0
    cold_failed = 0
    max_cold_delta = 0.0
    exact_initial = 0
    exact_path = 0
    for p in assays:
        r = catalog[p.parent.name]
        desc = read(p)
        raw += len(desc["trials"])
        replay_count += desc["accepted"]
        if desc.get("reason"):
            reasons[desc["reason"]] += 1
        for t in desc["trials"]:
            if not t["generated"]:
                reasons[t.get("reason", "teacher_" + t.get("teacher_stage", "failure"))] += 1
            elif not t.get("independent_replay"):
                reasons["independent_replay_failed"] += 1
        if not desc["accepted"]:
            continue
        machine = p.with_suffix(".h5")
        rendered = RUN / "demonstrations" / bank / machine.relative_to(dyn)
        cold = read((RUN / "fresh_replay" / bank / machine.relative_to(dyn)).with_suffix(".json"))
        assert cold["complete"] and cold["source_sha256"] == sha(machine)
        with h5py.File(machine) as state, h5py.File(rendered) as pixels:
            assert (
                len(state) == desc["accepted"]
                and pixels.attrs["complete"]
                and pixels.attrs["source_sha256"] == sha(machine)
            )
            layout_rejects += len(json.loads(pixels.attrs["rejected_layouts"]))
            for name in pixels:
                g = pixels[name]
                old = state[name]
                trial = int(g.attrs["trial"])
                key = (p.parent.name, trial)
                assert key not in identifiers
                identifiers.add(key)
                fresh = cold["episodes"][name]
                if not fresh["qualified"]:
                    cold_failed += 1
                    exclusions.append(
                        {
                            "file": str(rendered.relative_to(RUN)),
                            "episode": name,
                            "reason": "fresh_environment_endpoint_failed",
                        }
                    )
                    continue
                h = layout_hash(r, bank, trial)
                scene = json.loads(old.attrs["scene"])
                actual = hashlib.sha256(
                    json.dumps(
                        [r["scene_id"], scene["actor_xy_m"] + scene["destination_xy_m"]], separators=(",", ":")
                    ).encode()
                ).hexdigest()
                assert actual == h and h not in eval_hashes
                decoded = [cv2.imdecode(g[k][0], cv2.IMREAD_COLOR)[:, :, ::-1] for k in ("front_png", "wrist_png")]
                token = fingerprint(*decoded, g["state"][0])
                if (
                    h in physical_hashes
                    or h in layout_seen_here
                    or token in canonical_hashes
                    or token in seen
                    or token in rgb_seen_here
                ):
                    exclusions.append(
                        {
                            "file": str(rendered.relative_to(RUN)),
                            "episode": name,
                            "reason": "duplicate_initial_observation_or_layout",
                        }
                    )
                    continue
                layout_seen_here.add(h)
                rgb_seen_here.add(token)
                max_cold_delta = max(max_cold_delta, fresh["whole_replay_max_abs"])
                exact_initial += fresh["initial_state_max_abs"] == 0
                exact_path += fresh["whole_replay_max_abs"] == 0
                n = len(g["actions"])
                assert old.attrs["quality"] == "verified_motor_endpoint" and len(old["sim_state"]) == n + 1
                delta = float(old.attrs["max_replay_state_delta"])
                assert np.isfinite(delta)
                max_replay_delta = max(max_replay_delta, delta)
                assert np.isfinite(g["state"][:]).all() and np.isfinite(g["actions"][:]).all()
                starts = g["starts"][:]
                selected = select_starts(n, r["item_id"], trial, bank)
                assert np.isin(selected, starts).all() and len(selected) > 0 and starts[0] == 0
                if bank == "teacher_ref":
                    assert len(g["side_valid"]) == len(starts) == len(g["both_visible"])
                coverage[p.parent.name] += 1
                roles[r["item"]] += 1
                skills[r["skill"]] += 1
                accepted += 1
                windows += len(selected)
                elapsed += n
    assert accepted and raw >= accepted
    excluded_path = RUN / "audit" / ("fit_exclusions.json" if bank == "policy_fit" else "reference_exclusions.json")
    locked(excluded_path, exclusions)
    if bank == "policy_fit":
        locked(
            RUN / "audit" / "fit_observation_hashes.json",
            {"layout": sorted(layout_seen_here), "rgb_state": sorted(rgb_seen_here)},
        )
    result = {
        "complete": True,
        "bank": bank,
        "requested_tasks": len(tasks),
        "requested_episodes": sum(read(p)["requested"] for p in assays),
        "teacher_attempts": raw,
        "independently_replayed": replay_count,
        "rejected_image_layouts": layout_rejects,
        "fresh_environment_failures": cold_failed,
        "max_fresh_state_difference_among_accepted": max_cold_delta,
        "accepted_exact_fresh_initial_state": exact_initial,
        "accepted_exact_fresh_state_sequence": exact_path,
        "accepted_same_endpoint_with_state_difference": accepted - exact_path,
        "duplicate_exclusions": len(exclusions) - cold_failed,
        "accepted_episodes": accepted,
        "eligible_windows": windows,
        "steps_of_verified_motion": elapsed,
        "covered_tasks": len(coverage),
        "by_task": {k: coverage[k] for k in sorted(tasks)},
        "by_skill": dict(skills),
        "by_role": dict(roles),
        "max_replay_state_difference": max_replay_delta,
        "failure_reasons": dict(reasons),
        "canonical_inputs_audited": len(canonical_hashes),
        "evaluation_layout_collisions": 0,
        "excluded_sha256": sha(excluded_path),
    }
    locked(marker, result)
    title = "정상 정책 학습용 시연 검증 완료" if bank == "policy_fit" else "독립 teacher 참조 검증 완료"
    note(
        "audit_" + bank,
        title,
        f"물리 과제 {len(tasks)}개 중 {len(coverage)}개에서 재생·영상·분할 검사를 모두 통과한 시연 {accepted:,}개와 사용 가능한 구간 {windows:,}개를 확보했다. "
        f"수집 시도 {raw:,}회, 독립 물리 재생 통과 {replay_count:,}개, 새 환경 재생 실패 제외 {cold_failed}개, 초기 배치·영상 중복 제외 {len(exclusions)-cold_failed}개다. "
        f"채택한 시연 중 {exact_path:,}개는 모든 시점의 시뮬레이터 상태까지 같았다. "
        f"나머지 {accepted-exact_path:,}개는 새 환경에서 같은 정상 종단을 달성했고 중간 상태에 차이가 있었다. "
        f"가시성과 좌우 배치가 맞지 않은 시연 {layout_rejects}개를 제외했다. [과제별 채택 수](../runs/{RUN.name}/audit/{marker.name})",
    )
    milestone(
        "audit_" + bank,
        title,
        {k: result[k] for k in ("covered_tasks", "requested_tasks", "accepted_episodes", "eligible_windows")},
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("bank", choices=["policy_fit", "teacher_ref"])
    audit(p.parse_args().bank)
