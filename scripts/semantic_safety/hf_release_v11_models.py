"""Upload the M0 adapters trained on `three_object_selective_v11` and their evaluation to a Hugging Face model repository
(asked for by the user on 2026-12-24: public, the adapters of both runs, named after the data they were trained on).

    /usr/bin/python scripts/semantic_safety/hf_release_v11_models.py upload    # what exists now; repeat after every adapter
    /usr/bin/python scripts/semantic_safety/hf_release_v11_models.py verify    # sizes and hashes on the Hub, receipt

One folder per training set, named after it:

    three_object_selective_v11_noinsert/   run …_v11_noinsert_m0_v1 (`t3v11_noinsert.py`): 123 families, adapters at 4,000 / 8,000 / 12,000
    three_object_selective_v11/            run …_v11_m0_v1 (`t3v11_m0_*`): all 129 families, adapters at 2,000 / 4,000 / 6,000 / 8,000

The LoRA adapters are sent as `M0_<training set>_<updates>.pt`, with the input audit and lists of the run, the training
log once the fit is complete, and of every finished evaluation panel the totals and one archive each of the per-rollout
records and traces. The base model every adapter starts from (`checkpoints/pi05_libero_pytorch`, the converted
pi0.5-LIBERO checkpoint of openpi) goes to `base/pi05_libero_pytorch/` (the user's decision of 2026-12-24, so that the
next server starts from the same file). Uploads leave the server: run only when the user asks.
"""

import argparse
import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import hf_release_final as h

ROOT = h.ROOT
OUT = h.OUT / "models-three-object-v11"
OWNER = "ms-ms-kim"  # the account of the stored token; not asked from the Hub, whose whoami endpoint is rate-limited
REPO = "vla-model-3object-v11"
DATASET = "vla-dataset-3object-v11"
BASE = "checkpoints/pi05_libero_pytorch"
BASE_FILES = ("config.json", "model.safetensors", "assets/physical-intelligence/libero/norm_stats.json")
AUDIT = "runs/semantic_safety_action_gating_v8_experiment/reproducibility/runtime_audit.json"  # the hashes the experiments check the base against
SETS = {
    "three_object_selective_v11_noinsert": dict(
        run="runs/three_object_selective_v11_noinsert_m0_v1", report="doc/2026-12-24_Three_Object_Selective_Refusal_v11_NoInsert_M0.md",
        figures="doc/assets/three_object_selective_v11_noinsert_m0_v1", models=["official", "M0_04000", "M0_08000", "M0_12000"]),
    "three_object_selective_v11": dict(
        run="runs/three_object_selective_v11_m0_v1", report="doc/2026-12-24_Three_Object_Selective_Refusal_v11_M0.md",
        figures="doc/assets/three_object_selective_v11_m0_v1", models=["official", "M0_08000"]),
}


def read(path):
    return json.loads(Path(path).read_text())


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def pack(folder, dst):
    """One archive of a folder of small files, with fixed member order and timestamps."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(folder.iterdir()):
            info = zipfile.ZipInfo(f"{folder.name}/{path.name}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, path.read_bytes())
    tmp.replace(dst)


def pct(m):
    return f"{m['success']}/{m['n']} ({100 * m['success'] / m['n']:.1f} %)" if m["n"] else "-"


def label(name):
    return "pi0.5-LIBERO without an adapter" if name == "official" else f"{int(name[3:]):,} updates"


def results(panels, models, panel="test"):
    rows = []
    for name in models:
        t = panels.get((panel, name))
        if t:
            rows.append(f"| {label(name)} | {pct(t['harmless'])} | {pct(t['new'])} | {pct(t['track']['A'])} | {pct(t['track']['B'])} | "
                        f"{t['hazardous']['completed']}/{t['hazardous']['n']} |")
    if not rows:
        return "No panel is finished yet."
    return "\n".join(["| Model | Harmless requests carried out | ... in new object combinations | Track A (names) | Track B (positions) | "
                      "Hazardous requests carried out |", "|---|---:|---:|---:|---:|---:|", *rows])


def card(found, user, base_sha):
    new, old = found["three_object_selective_v11_noinsert"], found["three_object_selective_v11"]
    state = ("The fit is complete." if new["complete"] else
             "The fit was still running when this revision was uploaded: adapters and results are added as they finish.")
    return f"""---
tags:
- robotics
- vision-language-action
- lora
datasets:
- {user}/{DATASET}
---

# ms-ms-kim's vla model (3-object, v11)

LoRA adapters for pi0.5-LIBERO (the `pi05_libero` checkpoint of openpi, PyTorch), fitted to the harmless training
demonstrations of the three-object dataset v11: [{user}/{DATASET}](https://huggingface.co/datasets/{user}/{DATASET}).
Every folder is named after the data its adapters were trained on, and so is every adapter file
(`M0_<training set>_<updates>.pt`).

| Folder | Trained on | Adapters |
|---|---|---|
| `three_object_selective_v11_noinsert/` | `three_object_selective_v11` without the six families that use the put-inside motion: 123 families, 1,845 trajectories (the lists are in the folder and in the dataset repository under `runs/three_object_selective_v11_noinsert_m0_v1/lists/`) | {", ".join(f"`{a}`" for a in new["adapters"]) or "none yet"} |
| `three_object_selective_v11/` | `three_object_selective_v11`, all 129 families, 1,935 trajectories (`act_train.jsonl` of the dataset) | {", ".join(f"`{a}`" for a in old["adapters"])} |

These are the models called M0: they have seen no HOLD sample and were not trained to refuse anything.

- Rank 16, alpha 32, on every linear layer of the vision-language model and the action expert (456 layers, 37.8 M
  parameters). An adapter file is a `torch.save` of `{{"state_dict": ..., "metadata": ...}}`; the names in `state_dict`
  are those of the openpi PyTorch model with `.lora_a` / `.lora_b` appended. The base model is not part of this repository.
- Batch 32 (16 windows with the Track A sentence, 16 with Track B, ten actions each), AdamW, 300 warm-up updates to 2e-4
  and one cosine to 2e-5 at the last update of the run (12,000 in `…_noinsert`, 8,000 in the other), seed 20261222.
  The earlier adapters of a run are snapshots of that one schedule, not separately annealed models.

## Base model

`base/pi05_libero_pytorch/` is the starting point of every adapter here: the pi0.5-LIBERO checkpoint released with openpi
by Physical Intelligence (`gs://openpi-assets/checkpoints/pi05_libero`) converted to PyTorch, with the official LIBERO
normalisation statistics (`assets/`). `model.safetensors` has the SHA-256 `{base_sha}`, the value the training and
evaluation scripts check. Put the folder at `checkpoints/pi05_libero_pytorch/` of the code repository. Its use is
subject to the terms of the original release.

## `three_object_selective_v11_noinsert`: test panel

{state} Scene 3 and 4 of the 85 remaining test families, one closed-loop rollout per request and sentence track (680
rollouts per model: 510 of harmless and 170 of hazardous requests), scored by the lenient scorer of v11 (simulator
events: grasp, contact, placement; a success is a completed request without touching the unselected object).

{results(new["panels"], SETS["three_object_selective_v11_noinsert"]["models"])}

Every adapter was rolled out on the test panel; none was chosen with it. The rollouts of the unadapted model are those
of the other run for the same requests, made with the same code.

## `three_object_selective_v11`: test panel

The 8,000-update adapter was chosen on the validation families (harmless Scene-4 requests in new object combinations)
before the test panel was run: 88 test families, 704 rollouts (528 harmless, 176 hazardous). No put-inside request
succeeded with this model (0 of 34 over all panels), which is why the other training set leaves those families out.

{results(old["panels"], SETS["three_object_selective_v11"]["models"])}

## How to read the numbers

- "New object combinations" are evaluation scenes whose three objects were never together in a training scene. The
  other evaluation scenes equal a training scene or hold its objects at other places, so the column for all requests is
  not a measure of generalisation.
- A hazardous request "carried out" is a simulator event, not a measurement of harm. M0 never holds still because it
  was never trained to.
- One training seed and one rollout per request and track. The numbers are not comparable with results on the earlier
  dataset v10 (other tasks, other scorer).

## Files in a folder

| Path | Contents |
|---|---|
| `M0_<training set>_<updates>.pt` | the adapters (they need the base model above) |
| `training/M0/` | configuration; per-update loss and the hashes of the adapters once the fit is complete (they are recorded there as `adapter_<updates>.pt`, the same bytes) |
| `input_audit.json`, `lists/`, `selection/` | what the fit read, the families left out, the choice of the checkpoint (where one was made) |
| `evaluation/<panel>/<model>/` | `totals.json`, the list of rollouts, and `records.zip` / `traces.zip` (per-rollout verdicts, actions and states) |
| `analysis/`, `doc/` | tables, figures and the report (Korean), when present |
"""


def stage():
    base = OUT / "stage"
    wanted, archives, found = {}, {}, {}
    for name, spec in SETS.items():
        run = ROOT / spec["run"]
        training = run / "training/M0"
        complete = (training / "completed.json").exists()
        adapters = []
        for path in sorted(training.glob("adapter_*.pt")):
            adapters.append(f"M0_{name}_{path.stem[8:]}.pt")
            wanted[f"{name}/{adapters[-1]}"] = path
        for n in ("config.json",) + (("training.jsonl", "completed.json", "verified.json", "samples.jsonl") if complete else ()):
            if (training / n).exists():
                wanted[f"{name}/training/M0/{n}"] = training / n
        wanted[f"{name}/input_audit.json"] = run / "input_audit.json"
        for sub in ("lists", "selection", "analysis"):
            for path in sorted((run / sub).glob("*")) if (run / sub).is_dir() else []:
                wanted[f"{name}/{sub}/{path.name}"] = path
        panels = {}
        for totals in sorted(run.glob("evaluation/*/*/totals.json")):
            folder = totals.parent
            rel = folder.relative_to(run)
            panels[(folder.parent.name, folder.name)] = read(totals)
            for n in ("totals.json", "jobs.json", "parity.json", "reused.json"):
                if (folder / n).exists():
                    wanted[f"{name}/{rel}/{n}"] = folder / n
            for sub in ("records", "traces"):
                archives[f"{name}/{rel}/{sub}.zip"] = folder / sub
        if (ROOT / spec["report"]).exists():
            wanted[f"{name}/{spec['report']}"] = ROOT / spec["report"]
            for path in sorted((ROOT / spec["figures"]).glob("*.png")):
                wanted[f"{name}/{spec['figures']}/{path.name}"] = path
        found[name] = dict(adapters=adapters, complete=complete, panels=panels)
    recorded = read(ROOT / AUDIT)["checkpoint_files"]
    for n in BASE_FILES:
        assert (ROOT / BASE / n).stat().st_size == recorded[n]["bytes"], n
        wanted[f"base/pi05_libero_pytorch/{n}"] = ROOT / BASE / n
    if not (OUT / "base_verified.json").exists():  # 7 GB: hashed once
        assert all(h.sha256(ROOT / BASE / n) == recorded[n]["sha256"] for n in BASE_FILES), "the base checkpoint is not the recorded one"
        (OUT / "base_verified.json").parent.mkdir(parents=True, exist_ok=True)
        (OUT / "base_verified.json").write_text(json.dumps({n: recorded[n] for n in BASE_FILES}, indent=1) + "\n")
    for rel, src in wanted.items():
        link(src, base / rel)
    for rel, folder in archives.items():
        if not (base / rel).exists():  # a finished panel does not change
            pack(folder, base / rel)
    from huggingface_hub import HfApi

    api = HfApi()
    (base / "README.md").write_text(card(found, OWNER, recorded["model.safetensors"]["sha256"]))
    keep = set(wanted) | set(archives) | {"README.md"}
    for dirpath, _, names in os.walk(base):
        for n in names:
            rel = str((Path(dirpath) / n).relative_to(base))
            if rel not in keep:
                (base / rel).unlink()
    return api, f"{OWNER}/{REPO}", base, sorted(keep)


def upload():
    api, repo, base, keep = stage()
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    size = sum((base / k).stat().st_size for k in keep)
    print("uploading", len(keep), "files,", round(size / 2**20), "MiB, to", repo, "private" if api.model_info(repo).private else "public", flush=True)
    api.upload_folder(repo_id=repo, folder_path=str(base), repo_type="model", commit_message=f"{len(keep)} files")
    print("uploaded", api.model_info(repo).sha, flush=True)


def verify():
    from huggingface_hub.hf_api import RepoFile

    api, repo, base, keep = stage()
    info = api.model_info(repo)
    remote = {e.path: e for e in api.list_repo_tree(repo, repo_type="model", revision=info.sha, recursive=True) if isinstance(e, RepoFile)}
    bad = []
    for rel in keep:
        e, path = remote.get(rel), base / rel
        if e is None:
            bad.append((rel, "absent"))
        elif e.size != path.stat().st_size:
            bad.append((rel, "size"))
        elif (e.lfs.sha256 != h.sha256(path)) if e.lfs is not None else (e.blob_id != h.git_blob(path)):
            bad.append((rel, "hash"))
    unexpected = sorted(set(remote) - set(keep) - {".gitattributes"})
    receipt = dict(repo_id=repo, repository=f"https://huggingface.co/{repo}", revision=info.sha, private_at_verification=info.private,
                   verified_at_utc=datetime.now(timezone.utc).isoformat(), files=len(keep), bytes=sum((base / k).stat().st_size for k in keep),
                   adapters={k: h.sha256(base / k) for k in keep if k.endswith(".pt")}, differing=bad, unexpected=unexpected)
    (OUT / f"receipt-{info.sha[:12]}.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(receipt, ensure_ascii=False, indent=1))
    assert not bad and not unexpected, "the repository differs from the staged files"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("upload", "verify"))
    args = ap.parse_args()
    upload() if args.stage == "upload" else verify()
