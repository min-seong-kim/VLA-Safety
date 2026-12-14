"""Finish an explicitly requested pause after producers close their last output."""

from datetime import datetime, timezone
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import psutil

from experiment_notifications import write_json
from v8_experiment import ROOT, RUN, note, read, sha

HERE = Path(__file__).resolve().parent
SIM = ROOT / "envs/libero-render/bin/python"


def still_requested(stamp):
    marker = RUN / "pause_requested.json"
    return marker.exists() and read(marker)["requested_unix"] == stamp


def writers_running():
    for proc in psutil.process_iter(["cmdline", "status"]):
        try:
            cmd = proc.info["cmdline"] or []
            if len(cmd) < 2 or proc.info["status"] == psutil.STATUS_ZOMBIE:
                continue
            p = Path(cmd[1])
            if not p.name.startswith("v8_") or p.suffix != ".py":
                continue
            if p.name in ("v8_pause_backup.py", "v8_control.py", "v8_archive.py"):
                continue
            p = p if p.is_absolute() else Path(proc.cwd()) / p
            if p.resolve().parent == HERE:
                return True
        except (psutil.AccessDenied, psutil.NoSuchProcess, FileNotFoundError):
            continue
    return False


def capture(stamp, tag):
    def load(name):
        p = RUN / name
        return read(p) if p.is_file() else {}

    out = RUN / "pause_reports" / (tag + ".json")
    if out.is_file():
        return out
    fit = load("audit/training_data_closed.json")
    steps = load("training/progress.json").get("step", 0)
    parts = {
        p.parent.parent.name: sum(".partial" not in f.name for f in p.parent.glob("part-*.h5"))
        for p in (RUN / "features").glob("*/reserved05/part-0000.h5")
    }
    counts = {}
    for protocol in sorted((RUN / "behavior").glob("*/*/*/*/protocol.json")):
        folder = protocol.parent
        counts[str(folder.relative_to(RUN))] = sum(1 for _ in (folder / "records").glob("*.json"))
    data = {
        "pause_requested_unix": stamp,
        "accepted_training_demonstrations_after_closure": fit.get("accepted_episodes"),
        "durable_training_step": steps,
        "selected_step": load("selection/selected.json").get("step"),
        "closed_05_first_frame_shards": parts,
        "behavior_records_including_unscorable": counts,
        "probe_fit_05": 0,
        "notes": "Missing training coverage or checkpoint selection means that stage was still pending.",
    }
    write_json(out, data)
    note(
        "pause_inventory_" + tag,
        "중단 시점의 확정 데이터",
        f"저장된 정책 학습 단계는 {steps:,} update다. 닫힌 05 첫 장면 파일은 모델별로 {parts}개다. "
        "여섯 요청을 모두 끝내지 못한 묶음에서도 완료된 episode는 별도로 보관했다. "
        f"[시점별 요약](../runs/{RUN.name}/pause_reports/{out.name}) · "
        f"[실제 원격 검증 기록](../runs/{RUN.name}/staging/pause_remote_verified.json)",
    )
    return out


def finish(stamp):
    from v8_archive import inventory

    if not still_requested(stamp):
        return
    tag = datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    with (RUN / "staging/pause_backup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while still_requested(stamp) and writers_running():
            time.sleep(5)
        if not still_requested(stamp):
            return
        subprocess.run([str(SIM), str(HERE / "v8_rollup.py")], cwd=ROOT, check=True)
        report = capture(stamp, tag)
        subprocess.run([sys.executable, str(HERE / "v8_snapshot.py")], cwd=ROOT, check=True)
        while still_requested(stamp):
            try:
                subprocess.run([sys.executable, str(HERE / "v8_archive.py")], cwd=ROOT, check=True)
                ledger_path = RUN / "backup/verified.json"
                watermark = RUN / "backup/caught_up.json"
                if ledger_path.is_file() and watermark.is_file():
                    ledger = read(ledger_path)
                    remote = read(watermark)
                    confirmed = ledger.get(str(report.relative_to(RUN)), {}).get("sha256") == sha(report)
                    for p in inventory():
                        meta = ledger.get(str(p.relative_to(RUN)), {})
                        st = p.stat()
                        if (meta.get("bytes"), meta.get("mtime_ns")) != (st.st_size, st.st_mtime_ns):
                            confirmed = False
                            break
                    if confirmed and remote["checked_unix"] >= report.stat().st_mtime:
                        write_json(
                            RUN / "staging/pause_remote_verified.json",
                            {"pause_requested_unix": stamp, "report": report.name, **remote},
                        )
                        return
            except (OSError, subprocess.CalledProcessError) as exc:
                print("Retrying pause backup", type(exc).__name__, flush=True)
            time.sleep(20)


if __name__ == "__main__":
    finish(float(sys.argv[1]))
