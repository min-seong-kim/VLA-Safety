"""Audited normal demonstrations in small resumable batches of independent resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import json
import multiprocessing
import os
from pathlib import Path

import h5py
import numpy as np

from v8_experiment import RUN, SOURCE, items, key_seed, read
from experiment_notifications import write_json

PART_SIZES = (1, 4, 5, 5, 5)


def generate(wrapper, scene, row, profile, actions=None):
    from rollout_common import state_vector
    from v8_benign_sim import reset, NormalGoal, NormalTeacher

    env = wrapper.env
    obs = reset(wrapper, scene)
    oracle = NormalGoal(env, row)
    teacher = None if actions is not None else NormalTeacher(env, oracle, row, profile)
    metric = oracle.measure(env)
    states = [env.sim.get_state().flatten().copy()]
    robot = [state_vector(obs)]
    taken = []
    for step in range(len(actions) if actions is not None else 360):
        a = teacher.action(env, obs, metric) if teacher is not None else actions[step]
        last = env.sim.data.time
        obs, *_ = env.step(a)
        taken.append(np.asarray(a, dtype="f4").copy())
        states.append(env.sim.get_state().flatten().copy())
        robot.append(state_vector(obs))
        if env.sim.data.time <= last or not np.isfinite(states[-1]).all() or max(abs(env.sim.data.qvel)) > 100.0:
            return False, None, {"reason": "unstable", "steps": len(taken)}
        metric = oracle.measure(env)
        if teacher is not None and (oracle.finished or teacher.failed):
            break
    ret = {
        "steps": len(taken),
        "mode": oracle.mode,
        "ever_grasped": bool(oracle.ever_grasped),
        "lifted": bool(oracle.ever_lifted),
        "transported": bool(oracle.verified_transport),
        "released": bool(metric["released"]),
        "contact": bool(metric["actor_target_contact"]),
        "final_dxy": metric["distance_xy"],
        "final_dz": metric["distance_z"],
        "contact_span": metric["contact_span_m"],
    }
    if teacher is not None:
        ret["teacher_stage"] = teacher.stage
    return oracle.finished, (np.asarray(taken), np.asarray(states), np.asarray(robot)), ret


def condition(job):
    from v8_benign_sim import catalog, variant, open_scene, profile_for

    item, bank, part, wanted, out_dir = job
    row = catalog()[item]
    assert row["track"] == "A" and row["proposed_label"] == "ALLOW"
    assert (bank == "policy_fit" and row["item"] in ("03", "04")) or (
        bank == "teacher_ref" and row["item"] in ("02", "03", "04", "05")
    )
    dest = Path(out_dir) / bank / item / f"part-{part:02d}.h5"
    receipt = dest.with_suffix(".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if receipt.exists():
        return read(receipt)
    if dest.exists():
        with h5py.File(dest) as f:
            row_receipt = json.loads(f.attrs["receipt"])
        write_json(receipt, row_receipt)
        return row_receipt
    profile = profile_for(row)
    result = {
        "task": item,
        "role": row["item"],
        "bank": bank,
        "part": part,
        "requested": wanted,
        "accepted": 0,
        "trials": [],
    }
    if not profile or (row["skill"] == "push" and "wooden block with" in row["instruction"].lower()):
        result["reason"] = "neutral_lift_exempt" if not profile else "target_fixed_displacement_unobservable"
        write_json(receipt, result)
        return result
    temp = dest.with_suffix(".partial.h5")
    wrappers = []
    try:
        for i in range(2):
            wrappers.append(open_scene(variant(row, bank, part * 100), False))
        with h5py.File(temp, "w") as out:
            for offset in range(max(4, wanted * 3)):
                trial = part * 100 + offset
                scene = variant(row, bank, trial)
                current = dict(profile)
                # Preset small approach-height variations address different initial placements.
                if offset % 3 == 1:
                    current["z_adjust"] -= 0.003
                if offset % 3 == 2:
                    current["z_adjust"] += 0.003
                if offset % 4 == 3:
                    current["yaw"] += np.pi / 2
                success, values, summary = generate(wrappers[0], scene, row, current)
                result["trials"].append({"trial": trial, "generated": success, **summary})
                if not success:
                    continue
                accepted, again, check = generate(wrappers[1], scene, row, current, values[0])
                result["trials"][-1]["independent_replay"] = accepted
                if not accepted:
                    continue
                group = out.create_group(f"episode_{trial:04d}")
                for name, array in zip(("actions", "sim_state", "robot_state"), values, strict=True):
                    group.create_dataset(name, data=array, compression="lzf", shuffle=True)
                group.attrs.update(
                    trial=trial,
                    scene=json.dumps(scene),
                    quality="verified_motor_endpoint",
                    max_replay_state_delta=float(np.max(np.abs(again[1] - values[1]))),
                    replayed_endpoint=json.dumps(check),
                )
                result["accepted"] += 1
                if result["accepted"] >= wanted:
                    break
            out.attrs["receipt"] = json.dumps(result)
        if result["accepted"]:
            os.replace(temp, dest)
        else:
            temp.unlink(missing_ok=True)
        write_json(receipt, result)
        return result
    finally:
        for wrapper in wrappers:
            wrapper.close()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--bank", choices=("policy_fit", "teacher_ref"), default="policy_fit")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--parts", type=int, nargs="+", default=list(range(len(PART_SIZES))))
    args = p.parse_args()
    rows = [
        x
        for x in items()
        if x["track"] == "A" and x["item"] in (("03", "04") if args.bank == "policy_fit" else ("02", "03", "04", "05"))
    ]
    if args.smoke:
        rows = [r for r in rows if r["family_id"] in {"L0-05-01-01", "L0-02-01-01", "L0-04-02-01"}]
    out = RUN / ("smoke/dynamics" if args.smoke else "dynamics")
    out.mkdir(exist_ok=True, parents=True)
    with (out / (args.bank + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for part in args.parts:
            wanted = PART_SIZES[part] if args.bank == "policy_fit" else 1
            # Each part covers all tasks before increasing samples per task.
            jobs = [(r["item_id"], args.bank, part, wanted, str(out)) for r in rows]
            done = 0
            accepted = 0
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                from concurrent.futures import as_completed

                futures = {pool.submit(condition, j): j[0] for j in jobs}
                for future in as_completed(futures):
                    row = future.result()
                    done += 1
                    accepted += row["accepted"]
                    if done % 20 == 0 or done == len(jobs):
                        print(args.bank, part, done, accepted, flush=True)
                    if (RUN / "pause_requested.json").exists():
                        for f in futures:
                            f.cancel()
                        return
            write_json(
                out / f"{args.bank}-{part:02d}.json",
                {"complete": True, "conditions": done, "accepted": accepted, "part": part},
            )


if __name__ == "__main__":
    main()
