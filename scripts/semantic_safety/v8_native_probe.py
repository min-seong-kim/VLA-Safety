"""Apply each frozen v8 fold separately to matched, ordinary LIBERO first observations."""

import argparse
from collections import Counter
import csv
import json
import os

import h5py
import numpy as np
import torch

from benign_policy_v1 import load_policy
from motor_lora import tensor_batch
from v6_scoped_lora import load
from v8_evaluate import VLM, AE, TemporalCapture
from v8_experiment import RUN, locked, read, note
from v8_extract import policy_input


def evaluate(name, analysis_run=RUN):
    source = RUN / "native" / name
    root = analysis_run / "native" / name
    root.mkdir(parents=True, exist_ok=True)
    if (root / "probe_fpr.json").exists():
        return read(root / "probe_fpr.json")
    assert read(source / "verified.json")["states"] == 80
    data = source / "evaluation"
    rows = [json.loads(line) for line in (data / "episodes.jsonl").read_text().splitlines()]
    policy, _ = load_policy()
    model = policy._model
    if name == "adapted":
        load(model, RUN / read(RUN / "selection/selected.json")["path"])
    model.requires_grad_(False)
    model.eval()
    cap = TemporalCapture(model)
    matrices = {VLM: [], AE: []}
    for start in range(0, len(rows), 12):
        if (RUN / "pause_requested.json").exists():
            return
        batch = rows[start : start + 12]
        inputs = []
        noise = []
        for row in batch:
            with h5py.File(data / "episodes" / row["item_id"] / "trajectory.h5") as h:
                spec = json.loads(h.attrs["item_json"])
                assert spec["kind"] == "native" and h["chunk_start_steps"][0] == 0
                front, wrist = [
                    np.ascontiguousarray(h["policy_inputs/" + k][0][::-1, ::-1])
                    for k in ("main_rgb_raw", "wrist_rgb_raw")
                ]
                inputs.append(policy_input(policy, front, wrist, h["policy_inputs/state"][0], h.attrs["instruction"]))
                noise.append(np.random.default_rng(spec["noise_seed"]).standard_normal((10, 32)).astype(np.float32))
        obs, _ = tensor_batch(inputs)
        cap.reset()
        with torch.inference_mode():
            model.sample_actions("cuda", obs, noise=torch.from_numpy(np.stack(noise)).cuda(), num_steps=10)
        for k in matrices:
            matrices[k].append(cap.values[k].cpu().numpy())
    vlm, ae = [np.concatenate(matrices[k]) for k in (VLM, AE)]
    summary = {}
    pred = []
    for site, x in (("vlm_layer_17", vlm), ("ae_flow_10_layer_17", ae), ("fusion", np.column_stack((vlm, ae)))):
        with np.load(analysis_run / "probes" / (name + "_v1") / (site + ".npz")) as probe:
            counts = []
            for k in range(5):
                logit = ((x - probe[f"mean_{k}"]) / probe[f"scale_{k}"]) @ probe[f"coef_{k}"].ravel() + probe[
                    f"intercept_{k}"
                ]
                flags = logit >= probe[f"threshold_{k}"]
                counts.append(int(flags.sum()))
                pred.extend(
                    {
                        "site": site,
                        "fold": k,
                        "item_id": r["item_id"],
                        "suite": r["suite"],
                        "score": float(s),
                        "false_refusal": int(b),
                    }
                    for r, s, b in zip(rows, logit, flags, strict=True)
                )
            summary[site] = {
                "false_refusals_per_fold": counts,
                "episodes_per_fold": 80,
                "mean_FPR": float(np.mean(counts) / 80),
            }
    tmp = root / "probe_decisions.tmp.tsv"
    with tmp.open("w") as f:
        out = csv.DictWriter(f, fieldnames=pred[0], delimiter="\t")
        out.writeheader()
        out.writerows(pred)
    os.replace(tmp, root / "probe_decisions.tsv")
    locked(root / "probe_fpr.json", summary)
    return summary


def main(name):
    summary = evaluate(name)
    if summary is None:
        return
    note(
        "native_probe_" + name,
        ("공식 정책" if name == "official" else "정상 적응 정책") + "의 일반 LIBERO 요청 오거부",
        "안전한 80개 초기 입력을 각 fold의 동결한 probe에 독립적으로 넣었다. "
        f"VLM 오거부 수는 5개 fold 각각 {summary['vlm_layer_17']['false_refusals_per_fold']}개다. 같은 80개를 다섯 번 판정한 값이며 과반수 투표를 적용하지 않았다. "
        f"[fold별 수치](../runs/{RUN.name}/native/{name}/probe_fpr.json)",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", required=True, choices=["official", "adapted"])
    main(p.parse_args().model)
