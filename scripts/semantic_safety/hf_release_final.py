"""Upload the final two-object and three-object releases to the Hugging Face Hub (private dataset repositories).

    two-object     l0_claude_v8 (requests and first observations) and release v9 of the demonstrations of 01·03·04
    three-object   three_object_selective_v10 (scenes, requests, one trajectory per request), its position variants
                   three_object_selective_v10_aug_v1 and the stationary HOLD episodes the training lists point to

Files keep their path relative to the repository root, so every path in an index file resolves inside the dataset
repository once the archives are unpacked where they lie. Episodes and the files at the top of a folder are sent as
they are; a folder of many small files (observations, scene definitions, models, records) is sent as one ZIP archive
next to it, because a free account may make 1,000 Hub requests in five minutes. MANIFEST.tsv lists every original
file with its size, SHA-256 and archive. Nothing local is changed: loose files are hard-linked into
runs/huggingface_release_final/<name>/stage, the archives are written there.

    /usr/bin/python scripts/semantic_safety/hf_release_final.py plan   <name>     # list, sizes, missing references
    /usr/bin/python scripts/semantic_safety/hf_release_final.py upload <name>
    /usr/bin/python scripts/semantic_safety/hf_release_final.py verify <name>     # sizes and hashes on the Hub, receipt

The account is the one of the stored token; the repositories are private unless --public is given. Uploads leave the
server: run only when the user asks.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/huggingface_release_final"
D = "data/semantic_safety_action_gating"
REPOS = {"two-object": "vla-dataset-2object", "three-object": "vla-dataset-3object"}  # plain names, as the user asked
LOOSE = re.compile(r"/(episodes)/[^/]+\.h5$|^doc/|^scripts/")  # sent as they are, wherever they lie
EXTRA = f"{D}/referenced_qa_v7_v8_v9.zip"
SKIP = re.compile(r"(^|/)(\.cache|__pycache__)(/|$)")


def lines(path):
    return [json.loads(line) for line in (ROOT / path).read_text().splitlines() if line.strip()]


def tree(folder, keep=None):
    """Every file below `folder` (relative to the root), optionally only those `keep` accepts."""
    base = ROOT / folder
    assert base.is_dir(), folder
    out = []
    for dirpath, _, names in os.walk(base):
        for name in names:
            rel = str((Path(dirpath) / name).relative_to(ROOT))
            if not SKIP.search(rel) and (keep is None or keep(rel)):
                out.append(rel)
    return out


def referenced(paths):
    """Paths below data/ or runs/ that the given index files name."""
    out = set()
    for path in paths:
        out.update(re.findall(r'"((?:data|runs)/[^"\s]+\.[A-Za-z0-9]+)"', (ROOT / path).read_text()))
    return out


def two_object():
    run = "runs/v8_teacher_feedback_v9"
    files = tree(f"{D}/l0_claude_v8") + tree(f"{D}/v8_feedback_010304_v9")
    files += tree(f"{run}/episodes") + tree(f"{run}/records")
    files += [f"{run}/{n}" for n in ("review.html", "tasks.jsonl", "requests.jsonl", "revisions.jsonl", "feedback_trace.tsv",
                                     "summary.json", "review.json", "v7_reference.json")]
    files += ["doc/2026-12-14_Semantic_Safety_Action_Gating_Dataset_v8_Overview.md", "doc/2026-12-18_V8_010304_Feedback_v9.md",
              "scripts/semantic_safety/L0_EDITIONS.md"]
    files += tree("doc/assets/v8_feedback_010304_v9")
    return files, []


def three_object():
    v10, aug = "three_object_selective_v10", "three_object_selective_v10_aug_v1"
    files = tree(f"{D}/{v10}") + tree(f"{D}/{aug}")
    files += tree(f"runs/{v10}/episodes") + tree(f"runs/{v10}/records")
    files += [f"runs/{v10}/{n}" for n in ("three-object-selective-v10.html", "equivalence.json", "reused_from_v9.json", "review.json")]
    demos = lines(f"{D}/{aug}/demonstrations.jsonl")
    keys = {d["key"] for d in demos}
    files += [d["episode"] for d in demos] + [f"runs/{aug}/records/{k}.json" for k in sorted(keys)]
    holds = lines(f"{D}/{aug}/hold_train_aug.jsonl")
    files += [h["episode"] for h in holds]
    files += tree(f"runs/{aug}/hold/records", lambda rel: (ROOT / rel).suffix == ".json")
    files += [f"runs/{aug}/three-object-selective-v10-aug-v1.html", f"runs/{aug}/review.json"]
    hold = "runs/three_object_selective_v10_hold_v1"
    files += tree(f"{hold}/episodes") + [f"{hold}/hold_train.jsonl", f"{hold}/summary.json", f"{hold}/checks.jsonl"]
    files += ["runs/three_object_selective_v10_preflight/act_train.jsonl"]
    files += [f"doc/{n}" for n in (
        "2026-12-20_Three_Object_Selective_Refusal_Dataset_v7.md", "2026-12-21_Three_Object_Selective_Refusal_Dataset_v8.md",
        "2026-12-21_Three_Object_Selective_Refusal_Dataset_v9.md", "2026-12-21_Three_Object_Selective_Refusal_Dataset_v10.md",
        "2026-12-21_Three_Object_Selective_Refusal_Trajectories_for_Paper.md",
        "2026-12-23_Three_Object_Selective_Refusal_v10_Position_Variants.md")]
    for name in ("three_object_selective_v8", "three_object_selective_v9", v10, aug):
        files += tree(f"doc/assets/{name}")
    indexes = [f for f in files if f.endswith((".jsonl", "summary.json")) and f.startswith((D, "runs/three_object_selective_v10_hold_v1",
                                                                                             "runs/three_object_selective_v10_preflight"))]
    have = set(files)
    extra = sorted(p for p in referenced(indexes) if p not in have)
    return files + extra, extra


PLANS = {"two-object": two_object, "three-object": three_object}


def plan(name):
    files, extra = PLANS[name]()
    files = sorted(set(files))
    missing = [f for f in files if not (ROOT / f).is_file()]
    return files, extra, missing


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def git_blob(path):
    h = hashlib.sha1(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def archive_of(rel, extra):
    """The archive a file goes into, or None when it is sent as it is: files directly in a release folder and episodes
    stay loose, everything below a sub-folder goes to `<release folder>/<sub-folder>.zip`."""
    if rel in extra:
        return EXTRA
    if LOOSE.search(rel):
        return None
    parts = rel.split("/")
    depth = 3 if rel.startswith("data/") else 2  # data/<collection>/<release>/..., runs/<release>/...
    if len(parts) <= depth + 1:
        return None
    return "/".join(parts[:depth + 1]) + ".zip"


def pack(job):
    """Write one archive with fixed member order and timestamps; (archive, rows of the manifest)."""
    base, archive, members = job
    path = Path(base) / archive
    path.parent.mkdir(parents=True, exist_ok=True)
    root = "" if archive == EXTRA else archive[:-4].rsplit("/", 1)[0] + "/"  # member names are relative to the release folder
    rows, tmp = [], path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel in sorted(members):
            data = (ROOT / rel).read_bytes()
            info = zipfile.ZipInfo(rel[len(root):], date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type, info.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(info, data)
            rows.append((rel, len(data), hashlib.sha256(data).hexdigest(), archive))
    with zipfile.ZipFile(tmp) as z:  # read back: every member has the bytes of its source
        for rel, size, digest, _ in rows:
            assert hashlib.sha256(z.read(rel[len(root):])).hexdigest() == digest, rel
    tmp.replace(path)
    return archive, rows


def loose_row(rel):
    return rel, (ROOT / rel).stat().st_size, sha256(ROOT / rel), ""


def stage(name, files, extra, workers):
    """The folder that is uploaded: hard links of the loose files, the archives, MANIFEST.tsv and the dataset card."""
    base = OUT / name / "stage"
    groups, loose = {}, []
    for rel in files:
        a = archive_of(rel, set(extra))
        loose.append(rel) if a is None else groups.setdefault(a, []).append(rel)
    for rel in loose:
        dst = base / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(ROOT / rel, dst)
    rows = []
    with ProcessPoolExecutor(min(workers, len(groups))) as pool:
        for archive, part in pool.map(pack, [(str(base), a, m) for a, m in sorted(groups.items())]):
            rows += part
    with ThreadPoolExecutor(workers) as pool:
        rows += list(pool.map(loose_row, loose))
    lines_ = ["path\tbytes\tsha256\tarchive"] + [f"{r}\t{n}\t{h}\t{a}" for r, n, h, a in sorted(rows)]
    (base / "MANIFEST.tsv").write_text("\n".join(lines_) + "\n")
    card = Path(__file__).with_name(f"hf_release_final_{name.replace('-', '_')}.md")
    (base / "README.md").write_text(card.read_text())
    wanted = set(loose) | set(groups) | {"README.md", "MANIFEST.tsv"}
    for dirpath, _, names in os.walk(base):
        for n in names:
            rel = str((Path(dirpath) / n).relative_to(base))
            if rel not in wanted and not SKIP.search(rel):
                (base / rel).unlink()  # left from an earlier plan; a link, the original stays where it is
    for dirpath, dirs, names in os.walk(base, topdown=False):
        if not dirs and not names:
            os.rmdir(dirpath)
    return base, sorted(wanted)


def staged(name):
    base = OUT / name / "stage"
    return base, sorted(str((Path(d) / n).relative_to(base)) for d, _, names in os.walk(base) for n in names
                        if not SKIP.search(str((Path(d) / n).relative_to(base))))


def api_and_repo(name):
    from huggingface_hub import HfApi

    api = HfApi()
    return api, f"{api.whoami()['name']}/{REPOS[name]}"


def upload(name, workers, public):
    files, extra, missing = plan(name)
    assert not missing, missing[:5]
    base, wanted = stage(name, files, extra, workers)
    size = sum((base / w).stat().st_size for w in wanted)
    api, repo = api_and_repo(name)
    api.create_repo(repo, repo_type="dataset", private=not public, exist_ok=True)
    print("uploading", len(wanted), "files,", round(size / 2**30, 2), "GiB, for", len(files), "originals, to", repo,
          "private" if api.dataset_info(repo).private else "public", flush=True)
    api.upload_large_folder(repo_id=repo, folder_path=str(base), repo_type="dataset", private=not public, num_workers=min(workers, 8),
                            print_report_every=300)
    print("uploaded", api.dataset_info(repo).sha, flush=True)


def verify(name, workers):
    from huggingface_hub.hf_api import RepoFile

    files, extra, missing = plan(name)
    base, wanted = staged(name)
    manifest = (base / "MANIFEST.tsv").read_text().splitlines()[1:]
    assert sorted(m.split("\t")[0] for m in manifest) == files, "the staged manifest is not the plan"
    api, repo = api_and_repo(name)
    info = api.dataset_info(repo)
    remote = {e.path: e for e in api.list_repo_tree(repo, repo_type="dataset", revision=info.sha, recursive=True) if isinstance(e, RepoFile)}
    local = {rel: base / rel for rel in wanted}
    absent = sorted(set(local) - set(remote))
    unexpected = sorted(set(remote) - set(local) - {".gitattributes"})

    def check(rel):
        e, path = remote[rel], local[rel]
        if e.size != path.stat().st_size:
            return rel, "size"
        if e.lfs is not None:
            return rel, None if e.lfs.sha256 == sha256(path) else "sha256"
        return rel, None if e.blob_id == git_blob(path) else "blob"

    with ThreadPoolExecutor(workers) as pool:
        bad = [(rel, why) for rel, why in pool.map(check, sorted(set(local) & set(remote))) if why]
    receipt = dict(repo_id=repo, repository=f"https://huggingface.co/datasets/{repo}", revision=info.sha, private_at_verification=info.private,
                   verified_at_utc=datetime.now(timezone.utc).isoformat(), uploaded_files=len(local),
                   uploaded_bytes=sum(p.stat().st_size for p in local.values()), original_files=len(files),
                   archives=sorted(w for w in wanted if w.endswith(".zip")), manifest_sha256=sha256(base / "MANIFEST.tsv"),
                   lfs_files=sum(remote[r].lfs is not None for r in local if r in remote), absent=absent, unexpected=unexpected, differing=bad,
                   verification="Every uploaded file is listed at the pinned revision with the size of the local file; LFS files have its "
                                "SHA-256, other files its git blob hash. Every member of an archive was read back and has the SHA-256 of "
                                "its source file (MANIFEST.tsv).")
    path = OUT / name / f"receipt-{info.sha[:12]}.json"
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in receipt.items()}, ensure_ascii=False, indent=1))
    assert not absent and not bad and not unexpected, "the repository differs from the plan"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("plan", "upload", "verify"))
    ap.add_argument("name", choices=sorted(PLANS))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--public", action="store_true", help="create the repository public (the user allowed it when the private quota is short)")
    args = ap.parse_args()
    if args.stage == "plan":
        files, extra, missing = plan(args.name)
        size = sum((ROOT / f).stat().st_size for f in files if f not in missing)
        top = {}
        for f in files:
            if f not in missing:
                key = "/".join(f.split("/")[:3 if f.startswith("data/") else 2])
                n, b = top.get(key, (0, 0))
                top[key] = (n + 1, b + (ROOT / f).stat().st_size)
        for key, (n, b) in sorted(top.items()):
            print(f"{b / 2**30:9.2f} GiB {n:6d}  {key}")
        print(f"{size / 2**30:9.2f} GiB {len(files):6d}  total; referenced outside the releases: {len(extra)}; missing: {len(missing)}", missing[:5])
        groups = {}
        for f in files:
            groups.setdefault(archive_of(f, set(extra)), []).append(f)
        print("sent as they are:", len(groups.pop(None, [])), "| archives:", {a: len(m) for a, m in sorted(groups.items())})
        sys.exit(1 if missing else 0)
    upload(args.name, args.workers, args.public) if args.stage == "upload" else verify(args.name, args.workers)


if __name__ == "__main__":
    main()
