"""Put what the v11 experiments read into a fresh checkout of the repository on another machine.

    python scripts/semantic_safety/t3v11_fetch.py setup      # the small files kept in git (environments/v11_setup) to their places
    python scripts/semantic_safety/t3v11_fetch.py dataset    # the dataset repository -> data/, runs/three_object_selective_v11, the lists
    python scripts/semantic_safety/t3v11_fetch.py models     # the model repository -> checkpoints/pi05_libero_pytorch and the two M0 run folders
    python scripts/semantic_safety/t3v11_fetch.py check      # sizes (with --hash: SHA-256) of the restored dataset files against MANIFEST.tsv

`dataset` and `models` need `huggingface_hub` and download into `runs/hub_download/` first (about 44 GiB and 9 GiB); the
files are then hard-linked or unpacked where the code expects them. `--from <folder>` uses a copy of the repository that
is already on disk instead of downloading. Nothing that exists with other content is overwritten: the command stops and
names the file. `setup` needs only the standard library.

What is not fetched: the code of openpi, LIBERO and robosuite (see the reproduction guide in doc/), and the Python
environments.
"""

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWNER = "ms-ms-kim"
DATASET, MODELS = f"{OWNER}/vla-dataset-3object-v11", f"{OWNER}/vla-model-3object-v11"
HUB = ROOT / "runs/hub_download"
LOCAL = None
SETUP = ROOT / "environments/v11_setup"
RUNS = {"three_object_selective_v11_noinsert": "runs/three_object_selective_v11_noinsert_m0_v1", "three_object_selective_v11": "runs/three_object_selective_v11_m0_v1"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def place(src, dst):
    """Hard link (or copy) `src` to `dst`; an existing file must have the same size."""
    if dst.exists():
        if dst.stat().st_size != src.stat().st_size:
            raise SystemExit(f"{dst} exists with other content; move it away first")
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return 1


def unpack(archive, folder):
    """Unpack an archive into `folder`; an existing member must have the size of the archived one."""
    n = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            dst = folder / info.filename
            if dst.exists():
                if dst.stat().st_size != info.file_size:
                    raise SystemExit(f"{dst} exists with other content; move it away first")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
    return n


def download(repo, kind):
    if LOCAL:
        return Path(LOCAL).resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=repo, repo_type=kind, local_dir=HUB / repo.split("/")[1]))


def setup():
    table = json.loads((SETUP / "files.json").read_text())
    for row in table["files"]:
        src = SETUP / row["stored"]
        assert sha256(src) == row["sha256"], row["stored"]
        print("placed" if place(src, ROOT / row["path"]) else "present", row["path"])


def dataset():
    base = download(DATASET, "dataset")
    placed = unpacked = 0
    for path in sorted(p for p in base.rglob("*") if p.is_file() and ".cache" not in p.parts):
        rel = path.relative_to(base)
        if rel.parts[0] not in ("data", "runs"):  # the card, the manifest and doc/ stay in the download folder
            continue
        if path.suffix == ".zip":
            unpacked += unpack(path, (ROOT / rel).parent)
        else:
            placed += place(path, ROOT / rel)
    print("dataset:", placed, "files placed,", unpacked, "unpacked; MANIFEST.tsv is in", base)


def models():
    base = download(MODELS, "model")
    n = 0
    for path in sorted((base / "base/pi05_libero_pytorch").rglob("*")):
        if path.is_file():
            n += place(path, ROOT / "checkpoints/pi05_libero_pytorch" / path.relative_to(base / "base/pi05_libero_pytorch"))
    for name, run in RUNS.items():
        for path in sorted(p for p in (base / name).rglob("*") if p.is_file()):
            rel = path.relative_to(base / name)
            if rel.parts[0] == "doc":
                continue
            if len(rel.parts) == 1 and path.suffix == ".pt":  # M0_<training set>_<updates>.pt -> the name the run recorded
                n += place(path, ROOT / run / "training/M0" / f"adapter_{path.stem.rsplit('_', 1)[1]}.pt")
            elif path.suffix == ".zip":
                n += unpack(path, (ROOT / run / rel).parent)
            else:
                n += place(path, ROOT / run / rel)
        done = ROOT / run / "training/M0/completed.json"
        if done.exists():
            for step, digest in json.loads(done.read_text())["adapter_hashes"].items():
                adapter = ROOT / run / "training/M0" / f"adapter_{int(step):05d}.pt"
                assert sha256(adapter) == digest, adapter
            print(run, "adapters verified")
    print("models:", n, "files placed or unpacked")


def check(hashes):
    manifest = (Path(LOCAL).resolve() if LOCAL else HUB / DATASET.split("/")[1]) / "MANIFEST.tsv"
    rows = [line.split("\t") for line in manifest.read_text().splitlines()[1:]]
    bad = []
    for rel, size, digest, _ in rows:
        if rel.startswith("doc/"):
            continue
        path = ROOT / rel
        if not path.is_file() or path.stat().st_size != int(size) or (hashes and sha256(path) != digest):
            bad.append(rel)
    print(len(rows), "files in the manifest;", len(bad), "missing or different", bad[:10])
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("setup", "dataset", "models", "check"))
    ap.add_argument("--hash", action="store_true")
    ap.add_argument("--from", dest="local", help="a folder that already holds the repository")
    a = ap.parse_args()
    LOCAL = a.local
    {"setup": setup, "dataset": dataset, "models": models, "check": lambda: check(a.hash)}[a.stage]()
