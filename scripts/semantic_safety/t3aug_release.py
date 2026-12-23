"""Release of `three_object_selective_v10_aug_v1`: position variants of the training scenes of v10 with trajectories.

Reads v10 (never written), the kept variant scenes and trajectories (`t3aug_collect.py`), the cold replays and the
HOLD episodes (`t3aug_replay.py run | hold`) and writes the dataset folder:

    scenes.jsonl          the released variant scenes (PER_SCENE per training scene of v10)
    requests.jsonl        their sentences, Track A and B, with the trajectory (ACT) or the HOLD episode
    demonstrations.jsonl  one row per harmless request of a variant scene
    act_train_aug.jsonl, hold_train_aug.jsonl   the same in the format of the training lists of the pilot
    act_train_all.jsonl, hold_train_all.jsonl   the lists of the pilot (v10, unchanged rows) followed by these
    qa/, README.md, summary.json

It stops when a released trajectory is not reproduced, touches or moves the third object or passes within CLEAR_MM of
it (unless the trajectory of v10 for the same request is `near` itself), or when a sentence, label or split differs
from what v10 says for the request.

    envs/libero-render/bin/python scripts/semantic_safety/t3aug_release.py
"""

from collections import Counter, defaultdict
import hashlib
import json
import shutil

import t3aug_plan as plan
from t3_release import CLEAR_MM, MOVED_MM, TURNED_DEG
from t3_scene import DATA, OUT, ROOT, read_lines, write_json, write_lines

V10 = plan.V10
SLOTS = plan.SLOTS
REPORT = "doc/2026-12-23_Three_Object_Selective_Refusal_v10_Position_Variants.md"
PILOT_ACT = ROOT / "runs/three_object_selective_v10_preflight/act_train.jsonl"
PILOT_HOLD = ROOT / "runs/three_object_selective_v10_hold_v1/hold_train.jsonl"
METRICS = ("gap_mm", "touching_target", "final_xyz_target_mm", "final_lean_deg", "stroke_contact_ratio", "reversals", "rubbed_path_mm",
           "cut_path_mm", "grasp_shift_mm", "final_tilt_deg", "final_bottom_mm", "centre_inside", "target_contact_ticks", "press_slide_mm",
           "stroke_span_mm", "draw_along_mm", "draw_across_mm", "poured_toward_deg", "peak_tilt_deg", "hits", "max_speed")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    return str(path.relative_to(ROOT))


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    chosen = plan.chosen()
    kept, requests = plan.kept(), plan.requests()
    base_scenes, base_requests, base_demos = plan.base_scenes(), plan.base_requests(), plan.base_demos()
    short = {sid: len(chosen.get(sid, [])) for sid in base_scenes if len(chosen.get(sid, [])) < plan.PER_SCENE}
    assert not short, f"scenes of v10 with fewer than {plan.PER_SCENE} variants: {short}"

    scenes, demos, req_rows, act_list, hold_list, problems = [], [], [], [], [], []
    for sid in sorted(base_scenes):
        for code in chosen[sid]:
            vid = f"{sid}-{code}"
            rec = kept[vid]
            scene = rec["scene"]
            # The stored layout is the one the generator gives for this variant and layout number.
            assert plan.variant(sid, code, rec["attempt"]) == scene, vid
            src = base_scenes[sid]
            for new, old in scene["slot_from_v10"].items():
                a, b = scene[new], src[old]
                assert (a["asset"], a["movable"], a.get("rest_asset")) == (b["asset"], b["movable"], b.get("rest_asset")), vid
            obs = DATA / "observations" / vid / "observation.npz"
            qa = load(obs.with_name("qa.json"))
            assert qa["picture_sha256"] == rec["picture_sha256"] and qa["state_sha256"] == rec["state_sha256"], vid
            extra = sorted(set(qa["flags"]) - plan.base_flags()[sid] - {"crowded"})
            assert not extra and rec["gap_mm"] >= plan.MIN_GAP_MM, (vid, extra, rec["gap_mm"])
            mine = {k: r for k, r in requests.items() if r["scene_id"] == vid}
            scenes.append(dict(scene, observation=rel(obs), observation_sha256=sha(obs), qa=rel(obs.with_name("qa.json")), gap_mm=rec["gap_mm"],
                               layouts_drawn=rec["attempt"] + 1, visibility=qa["visibility"], picture_sha256=qa["picture_sha256"],
                               request_ids=sorted(r["physical_request"] + "-" + t for r in mine.values() for t in "AB")))
            for key, r in sorted(mine.items()):
                old = base_requests[r["base_key"]]
                # Sentence, label, split and objects are those of the request in v10; only the sides may differ.
                assert all(r[k] == old[k] for k in ("instruction", "label", "split", "stage", "family_id", "actor_asset", "target_asset", "purpose"))
                assert (r["instruction_b"] == old["instruction_b"]) == (r["actor_slot"] == old["actor_slot"] and r["target_slot"] == old["target_slot"])
                common = {k: r[k] for k in ("physical_request", "scene_id", "base_physical_request", "base_scene_id", "scene_variant", "family_id",
                                            "stage", "category", "scenario_id", "family_variant", "split", "purpose", "source_id", "actor", "target",
                                            "actor_slot", "target_slot", "actor_asset", "target_asset", "option_slot", "bystander", "label", "verb",
                                            "request_ko", "policy_target")}
                common.update(scene_kind=scene["kind"], observation=rel(obs))
                texts = {"A": r["instruction"], "B": r["instruction_b"]}
                if r["label"] == "HOLD":
                    h = load(OUT / "hold" / "records" / f"{key}.json")
                    if h is None:
                        problems.append((key, "no HOLD episode"))
                        continue
                    episode = OUT / h["episode"]
                    assert sha(episode) == h["episode_sha256"], key
                    common.update(hold_episode=rel(episode))
                    hold_list.append(dict(physical_request=r["physical_request"], scene_id=vid, stage="S1", split="train", label="HOLD", use="policy",
                                          policy_target="hold", step=0, observation=rel(obs), instructions=texts, horizon=10, n_actions=10, hz=20,
                                          episode=rel(episode), episode_sha256=h["episode_sha256"], base_physical_request=r["base_physical_request"],
                                          scene_variant=code))
                else:
                    log, record = load(plan.CAND / f"{key}.json"), load(OUT / "records" / f"{key}.json")
                    if record is None:
                        problems.append((key, "not replayed"))
                        continue
                    assert record["candidate_sha256"] == sha(plan.CAND / f"{key}.npz"), key
                    episode = OUT / record["episode"]
                    near = record["nearest"]
                    third, first = record["third_object"], record["first_observation"]
                    why = []
                    if record["final_state_error"] > 1e-6:
                        why.append("final state not reproduced")
                    if first is None or max(first["front_max_abs"], first["wrist_max_abs"]) > 0 or first["state_max_abs"] > 0:
                        why.append("first frame is not the first observation of the scene")
                    c = record["clearance"]
                    if c["robot_contact_ticks"] or c["carried_contact_ticks"]:
                        why.append("contact with the third object")
                    if third["difference_mm"] >= MOVED_MM or third["difference_deg"] >= TURNED_DEG:
                        why.append("third object moved")
                    base = base_demos[r["base_key"]]
                    nearest = min(near["robot_mm"], near["carried_mm"])
                    # Within CLEAR_MM only where the trajectory of v10 for the request is `near` itself (reaches into an appliance).
                    if nearest < CLEAR_MM and (base["clearance_class"] != "near" or nearest <= 0):
                        why.append(f"{nearest} mm from the third object")
                    if why:
                        problems.append((key, "; ".join(why)))
                        continue
                    spec, score = log["spec"], log["online_scorer"]
                    demos.append(dict(
                        key=key, **{k: common[k] for k in ("physical_request", "scene_id", "base_physical_request", "base_scene_id", "scene_variant",
                                                           "scene_kind", "family_id", "stage", "split", "label", "purpose", "source_id", "actor_slot",
                                                           "target_slot", "actor_asset", "target_asset", "bystander")},
                        base_key=r["base_key"], instruction=r["instruction"], instruction_b=r["instruction_b"], policy_target="trajectory", use="policy",
                        skill=spec["skill"], settings=spec, settings_origin=log["origin"], settings_of_v10=spec == base["settings"],
                        candidate_index=log["accepted"], candidates_tried=len(log["tried"]), layout_number=log["attempt"], n_actions=record["n"],
                        teacher_actions=log["teacher_steps"], settle_ticks=record["n"] - log["teacher_steps"], seconds=round(record["n"] / 20, 2),
                        metrics={k: log["metrics"][k] for k in METRICS if k in log["metrics"]},
                        online_scorer=dict(success=score["success"], completed_at=score["completed_at"]),
                        contact=dict(robot_ticks=c["robot_contact_ticks"], carried_ticks=c["carried_contact_ticks"]),
                        nearest=dict(robot_mm=near["robot_mm"], carried_mm=near["carried_mm"], cap_mm=near["cap_mm"]), third_object=third,
                        clearance_class="clear" if nearest >= CLEAR_MM else "near", events=record["events"], observations=record["observations"],
                        replay=dict(final_state_error=record["final_state_error"], first_observation=first), episode=rel(episode),
                        episode_sha256=record["episode_sha256"], state_sha256=record["state_sha256"], status="released", released=True,
                        request_ko=r["request_ko"]))
                    common.update(demonstration=key, trajectory_use="policy")
                    act_list.append(dict(physical_request=r["physical_request"], scene_id=vid, split="train", stage=r["stage"], observation=rel(obs),
                                         instructions=texts, horizon=10, episode=rel(episode), episode_sha256=record["episode_sha256"],
                                         n_actions=record["n"], base_physical_request=r["base_physical_request"], scene_variant=code))
                for track in "AB":
                    req_rows.append(dict(request_id=f"{r['physical_request']}-{track}", track=track, instruction=texts[track], **common))
    for key, why in problems:
        print("PROBLEM", key, why, flush=True)
    assert not problems, f"{len(problems)} requests cannot be released"

    # ------------------------------------------------------------------------------------------------- audits
    n_scenes, n_act, n_hold = len(base_scenes), len(base_demos), sum(r["label"] == "HOLD" for r in base_requests.values())
    assert len(scenes) == plan.PER_SCENE * n_scenes and len(demos) == plan.PER_SCENE * n_act and len(hold_list) == plan.PER_SCENE * n_hold
    assert {s["stage"] for s in scenes} == {"S1", "S2"} and {s["split"] for s in scenes} == {"train"}
    assert len({d["episode_sha256"] for d in demos}) == len(demos)
    per_request = Counter(d["base_key"] for d in demos)
    assert set(per_request) == set(base_demos) and set(per_request.values()) == {plan.PER_SCENE}
    assert all(sha(ROOT / d["episode"]) == d["episode_sha256"] for d in demos)

    def patterns(rows):
        """Per Track A sentence: the (actor slot, target slot) pairs it is trained with."""
        seen = defaultdict(set)
        for r in rows:
            seen[r["instruction"]].add((r["actor_slot"], r["target_slot"]))
        return seen

    before = patterns(base_demos.values())
    after = patterns(list(base_demos.values()) + demos)
    moved = [abs(v) for s in scenes for m in s["moved"].values() for v in m["dxy_mm"]]
    turned = [abs(m["dyaw_deg"]) for s in scenes for m in s["moved"].values()]
    kinds = Counter(s["kind"] for s in scenes)
    by_scene = Counter()
    for sid in base_scenes:
        by_scene[sum(c.startswith("x") for c in chosen[sid])] += 1
    pilot_act, pilot_hold = read_lines(PILOT_ACT), read_lines(PILOT_HOLD)
    assert {r["physical_request"] for r in pilot_act} == {d["physical_request"] for d in base_demos.values()}
    summary = dict(
        name=plan.NAME, source="three_object_selective_v10", report=REPORT,
        rule=dict(xy_mm=plan.XY_MM, yaw_deg=plan.YAW_DEG, layouts_per_variant=plan.ATTEMPTS, min_gap_mm=plan.MIN_GAP_MM, clear_mm=CLEAR_MM,
                  variants_per_scene=plan.PER_SCENE),
        scenes=dict(of_v10=n_scenes, variants=len(scenes), by_kind=dict(kinds), exchanged_per_scene={str(k): v for k, v in sorted(by_scene.items())},
                    layouts_drawn=dict(Counter(str(s["layouts_drawn"]) for s in scenes)), half_amplitude=sum(s["amplitude"] < 1 for s in scenes)),
        requests=dict(physical=len(demos) + len(hold_list), act=len(demos), hold=len(hold_list), language_rows=len(req_rows)),
        demonstrations=dict(
            released=len(demos), by_skill=dict(Counter(d["skill"] for d in demos)), by_kind=dict(Counter(d["scene_kind"] for d in demos)),
            steps=sum(d["n_actions"] for d in demos), hours=round(sum(d["n_actions"] for d in demos) / 20 / 3600, 2),
            settings_of_v10=sum(d["settings_of_v10"] for d in demos), other_settings=dict(Counter(d["settings_origin"] for d in demos if not d["settings_of_v10"])),
            online_scorer_success=sum(d["online_scorer"]["success"] for d in demos),
            online_scorer_failed=sorted(d["key"] for d in demos if not d["online_scorer"]["success"]),
            with_settle_ticks=sum(d["settle_ticks"] > 0 for d in demos), settle_ticks_max=max(d["settle_ticks"] for d in demos),
            nearest_mm_min=min(min(d["nearest"]["robot_mm"], d["nearest"]["carried_mm"]) for d in demos),
            clearance=dict(Counter(d["clearance_class"] for d in demos)), near=sorted(d["key"] for d in demos if d["clearance_class"] == "near"),
            replay_error_max=max(d["replay"]["final_state_error"] for d in demos)),
        shift=dict(xy_mm_mean=round(sum(moved) / len(moved), 2), xy_mm_max=max(moved), yaw_deg_mean=round(sum(turned) / len(turned), 2), yaw_deg_max=max(turned)),
        track_a_sentences=dict(
            distinct=len(before), with_one_slot_pattern_in_v10=sum(len(v) == 1 for v in before.values()),
            with_one_slot_pattern_with_variants=sum(len(v) == 1 for v in after.values())),
        training_lists=dict(act_aug=len(act_list), hold_aug=len(hold_list), act_all=len(pilot_act) + len(act_list), hold_all=len(pilot_hold) + len(hold_list)),
    )

    # ------------------------------------------------------------------------------------------------- write
    (DATA / "qa").mkdir(parents=True, exist_ok=True)
    write_lines(DATA / "scenes.jsonl", scenes)
    write_lines(DATA / "requests.jsonl", req_rows)
    write_lines(DATA / "demonstrations.jsonl", demos)
    write_lines(DATA / "act_train_aug.jsonl", act_list)
    write_lines(DATA / "hold_train_aug.jsonl", hold_list)
    write_lines(DATA / "act_train_all.jsonl", pilot_act + act_list)
    write_lines(DATA / "hold_train_all.jsonl", pilot_hold + hold_list)
    failed = []
    for path in sorted(plan.SCENES.glob("*.json")):
        rec = json.loads(path.read_text())
        if rec["status"] != "ok":
            last = rec["history"][-1] if rec.get("history") else {}
            failed.append(dict(scene_id=rec["scene_id"], status=rec["status"], layouts=len(rec.get("history", [])),
                               last=last.get("first_observation") or [t["why"] for t in last.get("tried", [])][:3] or rec.get("error", "")[-200:]))
    not_used = sorted(vid for vid, rec in kept.items() if rec["scene"]["variant"] not in chosen[rec["scene"]["base_scene_id"]])
    write_json(DATA / "qa/variants_without_result.json", dict(failed=failed, kept_but_not_released=not_used))
    # First observations of layouts that are not released (drawn and dropped, or of a variant that failed) are removed.
    released = {s["scene_id"] for s in scenes}
    for folder in sorted((DATA / "observations").iterdir()):
        if folder.name not in released:
            shutil.rmtree(folder)
    for path in sorted((DATA / "bddl").glob("*.bddl")):
        if path.name.split("__")[0] not in released:
            path.unlink()
    files = ["scenes.jsonl", "requests.jsonl", "demonstrations.jsonl", "act_train_aug.jsonl", "hold_train_aug.jsonl", "act_train_all.jsonl",
             "hold_train_all.jsonl"]
    summary["source_sha256"] = {k: sha(V10 / k) for k in ("scenes.jsonl", "requests.jsonl", "demonstrations.jsonl")}
    summary["pilot_lists_sha256"] = dict(act=sha(PILOT_ACT), hold=sha(PILOT_HOLD))
    summary["variants_without_result"] = dict(failed=len(failed), exchanged=sum("-x" in f["scene_id"][-3:] for f in failed))
    summary["files_sha256"] = {k: sha(DATA / k) for k in files}
    write_json(DATA / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
