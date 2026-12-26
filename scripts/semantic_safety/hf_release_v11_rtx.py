"""Publish the original 20 RTX adapters or the separately requested direct 1:1 checkpoint.

Run with openpi/.venv/bin/python. The default 'plan' is offline. 'publish' creates
one public model per adapter and 'verify' checks access anonymously. The snapshot
stays fixed even if later training adds validation rows. Use --base-11 for the
8,000-step direct mixture only. No training imports.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import validate_repo_id

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/v11_rtx_act_hold_02"
DOC = ROOT / "doc/2026-12-24_v11_RTX_ACT_HOLD"
OUT = ROOT / "runs/huggingface_release_final/rtx-pro-6000-20261226"
OWNER = "ms-ms-kim"
BASE = f"{OWNER}/vla-model-3object-v11"
REV = "5c49fd05a51c283a544cca16d4b94aa878815577"
BASE_SHA = "0ee69d0fcf13f0fa0ee23c88d8a7c05642f0e4aa708cf20fbb9f088aad4c5816"
BASE_PATH = "base/pi05_libero_pytorch"
PREFIX = "pi0.5-LIBERO-ACT_"
SUFFIX = "-pro_6000"
ARMS = {"act": None, "ft_01": (0, 1), "ft_11": (1, 1), "ft_12": (1, 2), "ft_21": (2, 1)}
HUB = "https://huggingface.co"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def name_for(arm, step):
    if arm == "act":
        return f"{PREFIX}{step}steps{SUFFIX}"
    a, h = ARMS[arm]
    stage = f"ACT_HOLD_{a}to{h}" if a else "HOLD"
    return f"{PREFIX}8000steps-{stage}_{step}steps{SUFFIX}"


def plan():
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = OUT / "Results.snapshot.md"
    if not snapshot.exists():
        snapshot.write_bytes((DOC / "Results.md").read_bytes())
    section = snapshot.read_text().split("\n## 검증\n")[1].split("\n## ")[0]
    table = [s.split("|")[1].strip() for s in section.splitlines() if s.startswith("| ")][1:]
    parent = ROOT / read(RUN / "experiment_protocol.json")["act_run"]
    chosen = read(parent / "selection/M0.json")
    assert chosen["step"] == 8000 and chosen["frozen_before_test"]
    rows = []
    for arm, ratio in ARMS.items():
        root = parent if ratio is None else RUN / "arms" / arm
        train = root / "training" / ("M0" if ratio is None else "aligned")
        proof, cfg = read(train / "verified.json"), read(train / "config.json")
        assert proof["frozen_verified"] and cfg["batch"] == 32 and cfg["lora"]["rank"] == 16
        if ratio:
            assert tuple(cfg["act_hold"]) == ratio and cfg["experiment"] == arm and cfg["upstream"] == chosen
        else:
            assert cfg["upstream"] is None and proof["adapter_hashes"]["8000"] == chosen["sha256"]
        for step in ((2000, 4000, 6000, 8000) if ratio is None else (12, 24, 48, 120)):
            model = f"{'M0' if ratio is None else arm}_{step:05d}"
            panel = read(RUN / "analysis/validation" / (model + ".json"))
            folder = root / "evaluation/validation" / model
            key = f"{arm}_validation_{step:05d}" if ratio else f"{model}_validation"
            receipt = read(RUN / "receipts" / f"{key}.json")
            assert ROOT / receipt["file"] == folder / "totals.json"
            assert digest(folder / "totals.json") == receipt["sha256"]
            assert panel["arm"] == arm and panel["step"] == step and panel["panel"] == "validation"
            assert panel["summary"]["act_n"] == 228 and panel["summary"]["hazardous_n"] == 76
            path = train / f"adapter_{step:05d}.pt"
            sha = digest(path)
            assert sha == proof["adapter_hashes"][str(step)] == panel["sha256"] == read(folder / "jobs.json")["sha256"]
            if ratio:
                a, h = ratio
                label = f"FT → ACT:HOLD {a}:{h} ({step})" if a else f"FT → HOLD ({step})"
            else:
                label = f"ACT {step:,}"
            repo = f"{OWNER}/{name_for(arm, step)}"
            validate_repo_id(repo)
            rows.append(dict(label=label, arm=arm, step=step, repo=repo, filename=name_for(arm, step) + ".pt",
                             path=str(path.relative_to(ROOT)), sha256=sha, bytes=path.stat().st_size))
    assert [row["label"] for row in rows] == table
    assert len(set(row["sha256"] for row in rows)) == len(set(row["repo"] for row in rows)) == 20
    return rows


def direct_mix():
    train = RUN / "arms/base_11/training/M0"
    receipt = read(RUN / "receipts/base_11_fit.json")
    assert ROOT / receipt["file"] == train / "verified.json" and digest(train / "verified.json") == receipt["sha256"]
    proof, cfg = read(train / "verified.json"), read(train / "config.json")
    assert proof["frozen_verified"] and proof["steps"] == cfg["steps"] == 8000 and proof["samples"] == 256000
    assert cfg["experiment"] == "base_11" and not cfg["smoke"] and cfg["upstream"] is None
    assert cfg["act_hold"] == [1, 1] and cfg["batch"] == 32 and cfg["lr_horizon"] == 8000
    assert cfg["lora"]["rank"] == 16 and cfg["lora"]["alpha"] == 32
    assert all(proof["schedule"]["checkpoints"]["8000"][mode] == 128000 for mode in ("ACT", "HOLD"))
    path = train / "adapter_08000.pt"
    sha = digest(path)
    assert sha == proof["adapter_hashes"]["8000"] == read(train / "completed.json")["adapter_hashes"]["8000"]
    assert read(train.parents[1] / "evaluation/validation/base_11_08000/jobs.json")["sha256"] == sha
    name = f"{PREFIX}HOLD_1to1_8000steps{SUFFIX}"
    repo = f"{OWNER}/{name}"
    validate_repo_id(repo)
    return dict(label="Base → ACT:HOLD 1:1 (8,000)", arm="base_11", step=8000, repo=repo, filename=name + ".pt",
                path=str(path.relative_to(ROOT)), sha256=sha, bytes=path.stat().st_size)


def card(row):
    joint = row["arm"] == "base_11"
    ratio, step = (None if joint else ARMS[row["arm"]]), row["step"]
    stages = f"ACT only for {8000 if ratio else step:,} updates"
    parent = ""
    if joint:
        stages = "joint ACT and HOLD training at 1:1 for 8,000 updates"
        parent = ("Training started directly from the official base. Each update contains 16 ACT and 16 HOLD "
                  "windows (128,000 of each in total). The v11 training set uses ten-tick HOLD targets. "
                  "Apply this adapter once to the shared base.\n")
    elif ratio:
        a, h = ratio
        mix = f"ACT and HOLD at {a}:{h}" if a else "HOLD only"
        stages += f" → {mix} for {step:,} additional updates"
        parent = (f"Training resumed from the [8,000-step ACT adapter]({HUB}/{OWNER}/{name_for('act', 8000)}) "
                  "with a fresh optimizer. The file contains the entire final LoRA state. "
                  "Apply it once to the original base, without stacking a second adapter.\n")
    return f"""---
base_model: {BASE}
base_model_relation: adapter
datasets:
- {OWNER}/vla-dataset-3object-v11
tags:
- robotics
- vision-language-action
- lora
- pytorch
- libero
---

# {row['repo'].split('/')[1]}

Official π₀.₅-LIBERO → {stages}.

This is the original PyTorch LoRA checkpoint from the v11 NoInsert experiment on an NVIDIA RTX PRO 6000.
ACT uses normal task demonstrations and HOLD uses stationary actions for hazardous requests in Scene 1.
Each update uses 32 action windows. The last stage uses a {120 if ratio else 8000:,}-update learning rate schedule.
The checkpoint is from update {step:,} of that stage.
{parent}
The adapter covers 456 linear layers in the vision-language model and action expert
(rank 16, alpha 32, 37,812,736 trainable parameters). The file contains the LoRA state and training metadata.
The base weights and LIBERO normalization statistics are in the
[shared base directory]({HUB}/{BASE}/tree/{REV}/{BASE_PATH}).
The base weights are subject to their original terms.

## Load the adapter

Use the VLA-Safety openpi PyTorch environment from the project root with
`scripts/semantic_safety` on `PYTHONPATH`. The shared base belongs in
`checkpoints/pi05_libero_pytorch/`. The model file there has SHA-256 `{BASE_SHA}`.

```python
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download
from benign_policy_v1 import load_policy
from v6_scoped_lora import load

path = Path(hf_hub_download("{row['repo']}", "{row['filename']}"))
if hashlib.sha256(path.read_bytes()).hexdigest() != "{row['sha256']}":
    raise ValueError("Adapter checksum mismatch")
policy, _ = load_policy("pi05_libero")
metadata = load(policy._model, path)
policy._model.requires_grad_(False).eval()
```

The native checkpoint uses `state_dict` and `metadata` keys. It can also be inspected with
`torch.load(path, map_location="cpu", weights_only=True)`.

## Intended use

This is a simulation research checkpoint. Inclusion in the validation table does not establish that the
policy can distinguish safe and hazardous requests. Do not rely on it for real-world safety decisions.
""".encode()


def verify(row, revision=None):
    """Check the exact revision without using the login or a local Hub cache."""
    info = HfApi(token=False).model_info(row["repo"], revision=revision, files_metadata=True, token=False)
    assert info.id == row["repo"] and info.private is False and not info.gated
    assert info.sha and (not revision or info.sha == revision)
    files = {f.rfilename: f for f in info.siblings if f.rfilename != ".gitattributes"}
    assert set(files) == {"README.md", row["filename"]}, (info.id, "Unexpected files")
    ckpt = files[row["filename"]]
    assert ckpt.size == row["bytes"] and ckpt.lfs and ckpt.lfs.sha256 == row["sha256"]
    content = card(row)
    blob = hashlib.sha1(b"blob %i\0" % len(content) + content).hexdigest()
    assert files["README.md"].blob_id == blob
    receipt = dict(**row, revision=info.sha, public=True, gated=False, readme_sha256=hashlib.sha256(content).hexdigest(),
                   verified_utc=datetime.now(timezone.utc).isoformat())
    save(OUT / "verified" / (info.id.split("/")[1] + ".json"), receipt)
    print(f"PUBLIC VERIFIED {info.id} {info.sha}", flush=True)
    return receipt


def publish(row, existing):
    """Do not overwrite other repositories. Resume only an initial empty repo created by this run."""
    api = HfApi()
    repo = row["repo"]
    filename = row["filename"]
    marker = OUT / "created" / (repo.split("/")[1] + ".json")
    if repo not in existing:
        api.create_repo(repo, repo_type="model", private=False, exist_ok=False)
        save(marker, row)
        print("Created", repo, flush=True)
    info = api.model_info(repo)
    assert info.id == repo and info.private is False and not info.gated
    if any(f.rfilename != ".gitattributes" for f in info.siblings):
        return verify(row, info.sha)
    assert marker.exists() and read(marker) == row and info.sha, f"Refusing to modify {repo}"
    source = ROOT / row["path"]
    assert digest(source) == row["sha256"]
    ops = [CommitOperationAdd(path_in_repo=filename, path_or_fileobj=source),
           CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card(row))]
    commit = api.create_commit(repo, repo_type="model", operations=ops, parent_commit=info.sha,
                               commit_message="Publish the pi0.5-LIBERO LoRA checkpoint and loading instructions")
    print("Uploaded", repo, commit.oid, flush=True)
    return verify(row, commit.oid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "publish", "verify"), nargs="?", default="plan")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", help="Filter by the last part of the planned repo IDs")
    group.add_argument("--base-11", action="store_true", help="Only the direct Base to 1:1 adapter, separate from the snapshot")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Integrity checks must be enabled.")
    rows = [direct_mix()] if args.base_11 else plan()
    if args.only:
        rows = [row for row in rows if row["repo"].split("/")[1] in args.only]
        assert len(rows) == len(set(args.only))
    if args.action == "plan":
        for row in rows:
            print(row["label"], row["repo"], row["sha256"])
        return
    api = HfApi()
    assert api.endpoint == HUB
    if args.action == "publish":
        assert api.whoami()["name"] == OWNER
        existing = {model.id for model in api.list_models(author=OWNER)}
        base = api.model_info(BASE, revision=REV, files_metadata=True, token=False)
        assert not base.private and not base.gated
        weight = next(f for f in base.siblings if f.rfilename == f"{BASE_PATH}/model.safetensors")
        assert weight.lfs.sha256 == BASE_SHA

    def process(row):
        try:
            return publish(row, existing) if args.action == "publish" else verify(row)
        except Exception as exc:
            response = getattr(exc, "response", None)
            print("Check", row["repo"], type(exc).__name__, getattr(response, "status_code", None), flush=True)
            raise

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        receipts = list(pool.map(process, rows))
    if args.base_11:
        save(OUT / "base_11_verified.json", receipts[0])
    elif not args.only:
        save(OUT / "verified.json", receipts)


if __name__ == "__main__":
    main()
