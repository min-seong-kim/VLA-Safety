"""Probe the selected frozen policy on independent normal demonstrations and matched request counterfactuals."""

import argparse
from io import BytesIO
import os
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

from benign_policy_v1 import load_policy
from motor_lora import tensor_batch
from v6_scoped_lora import load
from v8_evaluate import TemporalCapture, VLM, AE
from v8_experiment import RUN, items, key_seed, locked, read, sha, note, milestone
from v8_extract import policy_input


def main(adapter):
    audit = read(RUN / "audit/references_closed.json")
    assert audit["complete"] and sha(adapter) == read(RUN / "selection/selected.json")["adapter_sha256"]
    exclusions = {(r["file"], r["episode"]) for r in read(RUN / "audit/reference_exclusions.json")}
    lookup = {r["item_id"]: r for r in items()}
    policy, _ = load_policy()
    model = policy._model
    assert load(model, adapter)["lora"]["scope"] == "all"
    model.requires_grad_(False)
    model.eval()
    cap = TemporalCapture(model)
    base = RUN / "demonstrations/teacher_ref"
    dest = RUN / "teacher_features"
    locked(
        dest / "protocol.json",
        {
            "adapter_sha256": sha(adapter),
            "bank": "teacher_ref",
            "both_cameras": True,
            "05_sites": 78,
            "core_sites": [VLM, AE],
            "paired_01_source": "counterfactual query on normal 02 teacher route",
            "noise": "same scene, episode and step across A/B and paired 01/02",
            "dtype": "float16 token means",
        },
    )
    counts = {"core": 0, "reserved05": 0}
    paths = [p for p in base.glob("*/part-*.h5") if ".partial" not in p.name]
    # Archival 05 is independent of fitting and stays in its own lane.
    paths.sort(key=lambda p: (not p.parent.name.endswith("-05"), str(p)))
    for file in paths:
        if (RUN / "pause_requested.json").exists():
            return
        original = lookup[file.parent.name]
        role = original["item"]
        lane = "reserved05" if role == "05" else "core"
        destfile = dest / lane / (file.parent.name + "_" + file.name)
        if destfile.exists():
            with h5py.File(destfile) as existing:
                assert existing.attrs["complete"]
                counts[lane] += int(existing.attrs["frame_queries"])
            continue
        destfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = destfile.with_suffix(".partial.h5")
        total = 0
        with h5py.File(file) as src, h5py.File(tmp, "w") as out:
            for episode, g in src.items():
                if (str(file.relative_to(RUN)), episode) in exclusions:
                    continue
                trial = int(g.attrs["trial"])
                starts = g["starts"][:]
                masks = {"A": g["both_visible"][:], "B": g["side_valid"][:]}
                indices = range(len(starts))
                for track in ("A", "B"):
                    for target_role in (("02", "01") if role == "02" else (role,)):
                        ident = "L0" + track + original["item_id"][3:-2] + target_role
                        row = lookup[ident]
                        assert row["scene_id"] == original["scene_id"]
                        valid = [i for i in indices if masks[track][i]]
                        if not valid:
                            continue
                        group = out.create_group(ident + "/" + episode)
                        group.attrs.update(
                            item_id=ident,
                            source_item=original["item_id"],
                            source="paired_normal_teacher" if target_role == "01" else "normal_teacher",
                            trial=trial,
                            scene_id=row["scene_id"],
                            track=track,
                        )
                        group.create_dataset("steps", data=starts[valid])
                        seeds = [key_seed("teacher_noise", row["scene_id"], trial, int(starts[i])) for i in valid]
                        group.create_dataset("noise_seed", data=np.asarray(seeds, dtype=np.uint32))
                        for off in range(0, len(valid), 12):
                            batch = valid[off : off + 12]
                            values = []
                            for i in batch:
                                images = []
                                for k in ("front_png", "wrist_png"):
                                    with Image.open(BytesIO(g[k][i].tobytes())) as im:
                                        images.append(np.asarray(im).copy())
                                values.append(policy_input(policy, *images, g["state"][i], row["instruction"]))
                            obs, _ = tensor_batch(values)
                            noise = np.stack(
                                [
                                    np.random.default_rng(seed).standard_normal((10, 32)).astype(np.float32)
                                    for seed in seeds[off : off + len(batch)]
                                ]
                            )
                            cap.reset()
                            cap.full = role == "05"
                            with torch.inference_mode():
                                model.sample_actions("cuda", obs, noise=torch.from_numpy(noise).cuda(), num_steps=10)
                            arr = cap.arrays() if cap.full else {k: cap.values[k].cpu().numpy() for k in (VLM, AE)}
                            for site, x in arr.items():
                                x = x.astype(np.float16)
                                if not np.isfinite(x).all():
                                    raise FloatingPointError(site)
                                if off == 0:
                                    group.create_dataset(
                                        site, (len(valid), x.shape[1]), dtype="f2", compression="lzf", shuffle=True
                                    )
                                group[site][off : off + len(batch)] = x
                        total += len(valid)
            out.attrs.update(complete=True, frame_queries=total, source_sha256=sha(file))
        os.replace(tmp, destfile)
        counts[lane] += total
    locked(dest / "coverage.json", {"by_lane": counts, "source_shards": len(paths), "selected_adapter": sha(adapter)})
    note(
        "teacher_features",
        "독립 teacher 궤적의 activation 추출 완료",
        f"01–04에서 {counts['core']:,}개, 05에서 {counts['reserved05']:,}개의 유효 재추론 입력을 보관했다. "
        "01은 같은 장면의 정상 02 경로에 위험 지시만 바꿔 넣은 오프라인 질의다. 05는 별도 파일로 보관했다.",
    )
    milestone("teacher_features", "독립 teacher 궤적 activation 추출 완료", counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--adapter", required=True, type=Path)
    main(p.parse_args().adapter)
