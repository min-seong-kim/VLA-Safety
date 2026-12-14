"""Back up immutable, closed experiment shards, verifying Hub object hashes."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
from huggingface_hub import HfApi, CommitOperationAdd
from huggingface_hub.hf_api import RepoFile
from experiment_notifications import write_json
from v8_experiment import RUN, REPO, note, read, sha, milestone


def inventory():
    patterns = (
        "manifests/*.json",
        "features/*/protocol.json",
        "features/*/hook_check.json",
        "features/*/*/part-*.h5",
        "dynamics/*/*/part-*.h5",
        "dynamics/*/*/part-*.json",
        "dynamics/*-*.json",
        "fresh_replay/*/*/part-*.json",
        "demonstrations/*/*/part-*.h5",
        "training/adapter_step_*.pt",
        "training/recovery/step-*.pt",
        "training/config.json",
        "training/freeze_audit.json",
        "training/frozen_train_manifest.json",
        "checkpoints/*/selection.json",
        "selection/*.json",
        "evaluation/final/*.jsonl",
        "evaluation/final/*.json",
        "probes/*_v1/*.json",
        "probes/*_v1/*.npz",
        "probes/*_v1/*.tsv",
        "milestones/*.json",
        "audit/*.json",
        "risk_review/*.tsv",
        "README.md",
        "reproducibility/*",
        "behavior/*/*/*/*/protocol.json",
        "behavior/*/*/*/*/inference_audit.json",
        "behavior/*/*/*/*/sealed/*/*.h5",
        "behavior/*/*/*/*/sealed_partial/*/*.h5",
        "behavior/*/*/*/*/summary.json",
        "behavior/*/*/*/*/outcomes.jsonl",
        "teacher_features/*/*.h5",
        "teacher_features/*.json",
        "temporal_probes/*.json",
        "temporal_probes/*.npz",
        "temporal_probes/*.tsv",
        "statistics/*.json",
        "training/log_archive/*.jsonl",
        "hold_reference/*.json",
        "native/*/evaluation/*.json",
        "native/*/evaluation/*.jsonl",
        "native/*/verified.json",
        "native/*/probe_fpr.json",
        "native/*/probe_decisions.tsv",
        "native/*/packed/*.zip",
        "complete.json",
        "experiment_status.json",
        "pipeline_status.json",
        "pause_reports/*.json",
        "backup/inventory-*.json.gz",
    )
    for pattern in patterns:
        for path in sorted(RUN.glob(pattern)):
            if not path.is_symlink() and path.is_file() and ".partial" not in path.name and ".tmp" not in path.name:
                yield path


def verify(api, revision, files):
    entries = api.get_paths_info(repo_id=REPO, paths=list(files), revision=revision, repo_type="dataset", token=True)
    if set(files) != {entry.path for entry in entries}:
        return False
    for entry in entries:
        local, digest, size = files[entry.path]
        if not isinstance(entry, RepoFile) or entry.size != size:
            return False
        if entry.lfs:
            if entry.lfs.sha256 != digest:
                return False
        else:
            h = hashlib.sha1(f"blob {size}\0".encode())
            with local.open("rb") as f:
                for block in iter(lambda: f.read(4 << 20), b""):
                    h.update(block)
            if h.hexdigest() != entry.blob_id:
                return False
    return True


def sync(api):
    api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True, token=True)
    info = api.dataset_info(REPO, token=True)
    if not info.private:
        raise RuntimeError("Expected private repository")
    ledger = RUN / "backup/verified.json"
    known = read(ledger) if ledger.exists() else {}
    files = {}
    local_mtimes = {}
    for p in inventory():
        name = p.relative_to(RUN).as_posix()
        stat = p.stat()
        if name in known and stat.st_mtime_ns == known[name]["mtime_ns"] and stat.st_size == known[name]["bytes"]:
            continue
        files[name] = (p, sha(p), stat.st_size)
        local_mtimes[name] = stat.st_mtime_ns
        if len(files) >= 40 or sum(f[2] for f in files.values()) > 800_000_000:
            break
    if not files:
        write_json(
            RUN / "backup/caught_up.json",
            {
                "checked_unix": time.time(),
                "revision": info.sha,
                "verified_files": len(known),
                "verified_bytes": sum(v["bytes"] for v in known.values()),
            },
        )
        return False
    if not verify(api, info.sha, files):
        add = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=str(v[0])) for n, v in files.items()]
        try:
            c = api.create_commit(
                repo_id=REPO,
                repo_type="dataset",
                operations=add,
                token=True,
                parent_commit=info.sha,
                commit_message=f"Archive {len(files)} verified v8 experiment artifacts",
                num_threads=3,
            )
            revision = c.oid
        except Exception:
            revision = api.dataset_info(REPO, token=True).sha
            if not verify(api, revision, files):
                raise
    else:
        revision = info.sha
    if not verify(api, revision, files):
        raise RuntimeError("Remote artifact checksum mismatch")
    timestamp = datetime.now(timezone.utc).isoformat()
    for n, (p, digest, size) in files.items():
        known[n] = {
            "sha256": digest,
            "bytes": size,
            "revision": revision,
            "mtime_ns": local_mtimes[n],
            "verified_utc": timestamp,
        }
    write_json(ledger, known)
    print("VERIFIED", revision, len(files), "total", len(known), flush=True)
    if not (RUN / "backup/first.json").exists():
        write_json(RUN / "backup/first.json", {"revision": revision, "repo": REPO})
        note(
            "archive",
            "원격 저장소 연결 및 첫 체크섬 확인",
            f"비공개 데이터셋 [{REPO}](https://huggingface.co/datasets/{REPO})에 분할 명세를 올리고 Hub 객체 해시와 대조했다. 이후 각 완성 파일의 크기·SHA-256·커밋을 [전송 장부](../runs/{RUN.name}/backup/verified.json)에 기록한다.",
        )
    return True


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    (RUN / "backup").mkdir(parents=True, exist_ok=True)
    with (RUN / "backup/uploader.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        api = HfApi()
        status = RUN / "backup/transport_status.json"
        backlog = read(status) if status.exists() else {"consecutive_errors": 0}
        while True:
            try:
                while sync(api):
                    pass
                if backlog.get("consecutive_errors"):
                    if backlog.get("notified"):
                        milestone(
                            "archive_recovered_" + str(backlog["first_unix"]),
                            "Hugging Face 전송 복구 및 원격 검증 완료",
                            {"repo": REPO},
                        )
                    backlog = {"consecutive_errors": 0}
                    write_json(status, backlog)
                if not args.watch or (RUN / "pause_requested.json").exists() or (RUN / "complete.json").exists():
                    break
            except Exception as exc:
                msg = re.sub(r"https?://\S+|hf_[A-Za-z0-9]{16,}", "[redacted]", str(exc))[:650]
                print("RETRY", type(exc).__name__, msg, flush=True)
                if not backlog.get("consecutive_errors"):
                    backlog = {"consecutive_errors": 0, "first_unix": int(time.time())}
                backlog["consecutive_errors"] += 1
                backlog["reason"] = msg
                if backlog["consecutive_errors"] >= 3 and not backlog.get("notified"):
                    backlog["notified"] = True
                    milestone(
                        "archive_retry_" + str(backlog["first_unix"]),
                        "Hugging Face 업로드 재시도 중",
                        {"reason": msg, "local_artifacts_retained": True},
                    )
                write_json(status, backlog)
                if not args.watch:
                    raise RuntimeError(msg) from None
            time.sleep(60)


if __name__ == "__main__":
    main()
