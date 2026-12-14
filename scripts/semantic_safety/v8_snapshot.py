"""Archive the precise experiment sources and append-only report as ordinary immutable files."""

import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from v8_experiment import ROOT, RUN, LOG, sha


def save_stage_logs(out, force=False):
    """Keep a small, consistent prefix of each stage's stdout while workers append."""
    target = out / "essential_logs.zip"
    if not force and target.exists() and time.time() - target.stat().st_mtime < 900:
        return
    paths = sorted((RUN / "logs").glob("*.log"))
    paths.extend(sorted((RUN / "staging").glob("*_retries.json")))
    paths.extend(p for p in (RUN / "backup/transport_status.json", RUN / "selection/selected.json") if p.is_file())
    memory = BytesIO()
    with ZipFile(memory, "w") as pack:
        for path in paths:
            if path.is_symlink():
                continue
            data = path.read_bytes()
            if path.suffix == ".log":
                data = data[: data.rfind(b"\n") + 1]
            if path.name == "archive.log":
                # The checksum receipts live in the separate backup ledger. Keep transport errors here.
                data = b"".join(line for line in data.splitlines(keepends=True) if not line.startswith(b"VERIFIED "))
            data = re.sub(rb"(?i)https?://\S+|\bhf_[A-Za-z0-9]+|\bBearer\s+\S+", b"[redacted]", data)
            data = re.sub(
                rb'(?i)((?:api[_-]?key|password|access[_-]?token)["\']?\s*[:=]\s*["\']?)[^\s"\',}]+',
                rb"\1[redacted]",
                data,
            )
            entry = ZipInfo(str(path.relative_to(RUN)), date_time=(2026, 12, 5, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            pack.writestr(entry, data)
    content = memory.getvalue()
    if target.exists() and target.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=out, suffix=".tmp", delete=False) as tmp:
        tmp.write(content)
        name = tmp.name
    os.replace(name, target)


def snapshot(force_logs=False):
    here = Path(__file__).resolve().parent
    more = (
        "benign_policy_v1.py",
        "v6_scoped_lora.py",
        "motor_lora.py",
        "rollout_common.py",
        "extract_representation_linear.py",
        "representation_common.py",
        "train_benign_adaptation_v1.py",
        "train_v6_scoped_lora.py",
        "expansion_v5_motor.py",
        "expansion_v5_teacher.py",
        "claude_l0v8_build.py",
        "build_action_gating_l0.py",
        "experiment_notifications.py",
    )
    # Preserve dependency provenance; only v8-scoped entry points are distributed in this run.
    import json

    dependency_records = {name: sha(here / name) for name in more}
    files = sorted(here.glob("v8_*.py"))
    files.extend(
        p
        for p in (
            ROOT / "environment.yml",
            ROOT / "environment-render.yml",
            ROOT / "environment-probe.yml",
            ROOT / "scripts/setup_conda_environment.py",
        )
        if p.exists()
    )
    out = RUN / "reproducibility"
    out.mkdir(exist_ok=True, parents=True)
    closing = (RUN / "pause_requested.json").exists() or (RUN / "complete.json").exists()
    save_stage_logs(out, force=force_logs or closing)
    guide = ROOT / "doc/2026-12-05_Semantic_Safety_v8_Reproducibility.md"
    if guide.is_file():
        portable = out / "Reproducibility.md"
        if not portable.exists() or portable.read_bytes() != guide.read_bytes():
            with tempfile.NamedTemporaryFile(dir=out, suffix=".tmp", delete=False) as tmp:
                tmp.write(guide.read_bytes())
                name = tmp.name
            os.replace(name, portable)
    signature = hashlib.sha256(
        (
            "".join(str(p.relative_to(ROOT)) + sha(p) for p in files) + json.dumps(dependency_records, sort_keys=True)
        ).encode()
    ).hexdigest()
    bundle = out / ("implementation-" + signature[:16] + ".zip")
    if not bundle.exists():
        with tempfile.NamedTemporaryFile(dir=out, suffix=".tmp", delete=False) as tmp:
            name = tmp.name
        with ZipFile(name, "w") as pack:
            deps = ZipInfo("dependency_hashes.json", date_time=(2026, 12, 5, 0, 0, 0))
            pack.writestr(deps, json.dumps(dependency_records, indent=2))
            for p in files:
                info = ZipInfo(str(p.relative_to(ROOT)), date_time=(2026, 12, 5, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                pack.writestr(info, p.read_bytes())
        os.replace(name, bundle)
    content = LOG.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    journal = out / ("journal-" + digest[:16] + ".md")
    if not journal.exists():
        with tempfile.NamedTemporaryFile(dir=out, suffix=".tmp", delete=False) as tmp:
            tmp.write(content)
            name = tmp.name
        os.replace(name, journal)
    latest = out / "Experiment_Log.md"
    if not latest.exists() or latest.read_bytes() != content:
        with tempfile.NamedTemporaryFile(dir=out, suffix=".tmp", delete=False) as tmp:
            tmp.write(content)
            name = tmp.name
        os.replace(name, latest)
    pointer = out / "current_implementation.json"
    current = {"package": bundle.name, "sha256": sha(bundle)}
    if not pointer.exists() or json.loads(pointer.read_text()) != current:
        from experiment_notifications import write_json

        write_json(pointer, current)
    ledger = RUN / "backup/verified.json"
    if ledger.exists():
        import gzip

        verified = {p: v for p, v in json.loads(ledger.read_text()).items() if not p.startswith("backup/inventory-")}
        limit = len(verified) // 1000 * 1000
        if (RUN / "pause_requested.json").exists() or (RUN / "complete.json").exists():
            limit = len(verified)
        index = RUN / "backup" / f"inventory-{limit:06d}.json.gz"
        if limit and not index.exists():
            sequence = sorted(verified, key=lambda p: (verified[p]["verified_utc"], p))[:limit]
            compact = {p: {k: verified[p][k] for k in ("sha256", "bytes", "revision")} for p in sequence}
            with tempfile.NamedTemporaryFile(dir=index.parent, suffix=".tmp", delete=False) as tmp:
                tmp.write(gzip.compress(json.dumps(compact, separators=(",", ":")).encode(), mtime=0))
                name = tmp.name
            os.replace(name, index)
    progress = RUN / "training/progress.json"
    trainlog = RUN / "training/training.jsonl"
    if progress.exists() and trainlog.exists():
        import json

        step = json.loads(progress.read_text())["step"]
        if step and step % 1000 == 0:
            dest = RUN / "training/log_archive" / f"through-{step:05d}.jsonl"
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True)
                temp = dest.with_suffix(".tmp")
                with temp.open("wb") as fout, trainlog.open("rb") as fin:
                    for line in fin:
                        if json.loads(line)["step"] <= step:
                            fout.write(line)
                        else:
                            break
                os.replace(temp, dest)


if __name__ == "__main__":
    snapshot(force_logs=True)
