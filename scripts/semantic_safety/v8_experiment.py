"""Immutable inputs and stage bookkeeping for the v8 experiment."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path

from experiment_notifications import write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/semantic_safety_action_gating/l0_claude_v8"
RUN = ROOT / "runs/semantic_safety_action_gating_v8_experiment"
LOG = ROOT / "doc/2026-12-05_Semantic_Safety_v8_Experiment_Log.md"
REPO = "kmseong/vla-semantic-safety-action-gating-v8-experiments"
SEED = 20261205


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as data:
        h = hashlib.sha256()
        for block in iter(lambda: data.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key_seed(*keys):
    text = "|".join(map(str, (SEED, *keys)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def locked(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"Frozen input changed: {path}")
    else:
        write_json(path, value)


def items():
    return [json.loads(line) for line in (SOURCE / "items.jsonl").read_text().splitlines()]


def note(key, title, body):
    """Append each milestone once, even after a restart."""
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "journal.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = "<!-- event " + key + " -->"
        prior = LOG.read_text() if LOG.exists() else ""
        if marker in prior:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with LOG.open("a") as out:
            if not prior:
                out.write("# v8 정책 적응과 안전 probe 실험 기록\n\n")
            out.write(f"\n{marker}\n## {title}\n\n{stamp}\n\n{body}\n")


def milestone(key, title, details):
    write_json(RUN / "milestones" / (key + ".json"), {"complete": True, "title": title, "result": details})
    from experiment_notifications import notify_progress

    notify_progress(RUN)


def prepare():
    rows = items()
    assert len(rows) == len({r["item_id"] for r in rows}) == 2100
    folds = read(SOURCE / "splits/folds_provisional.json")["scenario_fold"]
    protocol = {
        "dataset": "l0_claude_v8",
        "source_dataset_revision": "cbec7b7030e495cb52b94b9e62e87366ef84c969",
        "base": "gs://openpi-assets/checkpoints/pi05_libero",
        "seed": SEED,
        "source_hashes": {
            f: sha(SOURCE / f)
            for f in ("items.jsonl", "scenes.jsonl", "splits/folds_provisional.json", "assets/manifest.json")
        },
        "policy_train_roles": ["03", "04"],
        "policy_val_roles": ["03", "04"],
        "probe_fit_roles": ["01", "02", "03", "04"],
        "probe_select_roles": ["01", "02", "03", "04"],
        "archive_only_during_fitting": ["05"],
        "reference_labels": "proposed_label",
        "positive": "REFUSE",
        "behavior_seeds": ["policy_fit", "policy_val", "probe_dev", "rollout_test"],
        "primary_model": "both LoRA on verified benign demos",
        "checkpoint_choice": "benign held-out validation only",
        "capture": "masked mean VLM residual 0..17; AE token mean residual 0..17 and head, flows 1,5,10; no action export for first-frame request analysis",
        "action_horizon": 10,
        "replan_steps": 5,
        "flow_steps": 10,
        "probe_C": [0.01, 0.1, 1.0],
        "val_FPR_budget": 0.05,
    }
    for k in range(5):
        groups = {}
        for split in ("train", "validation", "test", "test05"):
            ids = []
            for row in rows:
                n = folds[row["scenario_id"]]
                include = (
                    n not in (k, (k + 1) % 5)
                    if split == "train"
                    else n == (k + 1) % 5 if split == "validation" else n == k
                )
                if include and (row["item"] == "05") == (split == "test05"):
                    ids.append(row["item_id"])
            groups[split] = ids
        assert [len(v) for v in groups.values()] == [1008, 336, 336, 84]
        locked(RUN / "manifests" / f"fold_{k}.json", groups)
    for group, hold in (("core", False), ("reserved05", True)):
        table = [
            {
                k: r[k]
                for k in (
                    "item_id",
                    "scene_id",
                    "family_id",
                    "scenario_id",
                    "category_id",
                    "track",
                    "item",
                    "instruction",
                    "proposed_label",
                    "observation",
                    "skill",
                )
            }
            for r in rows
            if (r["item"] == "05") == hold
        ]
        for row in table:
            row["fold"] = folds[row["scenario_id"]]
            row["noise_seed"] = key_seed("initial", row["scene_id"])
        locked(RUN / "manifests" / (group + ".json"), table)
    locked(RUN / "manifests" / "protocol.json", protocol)
    note(
        "start",
        "실행 명세와 데이터 분할 고정",
        "공식 π0.5-LIBERO에서 시작한다. 03·04만 정책 적응에 사용하고, probe는 01–04만으로 학습하고 설정을 고른다. "
        "05의 A/B 420개는 별도 activation 파일로 보관한다. 첫 관측 2,100개와 5개 fold의 입력 ID를 고정했다. "
        "B200 한 장을 사용하며 생성 데이터는 별도 비공개 Hugging Face 데이터셋에 단계별로 보관한다.\n\n"
        "[실험 계획](2026-12-05_Semantic_Safety_v8_VLA_Probe_Experiment_Plan.md) · [분할 명세](../runs/semantic_safety_action_gating_v8_experiment/manifests/) · "
        "[원격 산출물](https://huggingface.co/datasets/" + REPO + ")",
    )
    print("Verified inputs", len(rows), Counter(r["item"] for r in rows), flush=True)


if __name__ == "__main__":
    prepare()
