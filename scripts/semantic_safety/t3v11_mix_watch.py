"""Independent recovery monitor for the current RTX campaign only.

Never run training directly. Restart the receipt-aware supervisor only when both
locks are free. Ask the existing Codex thread for diagnosis on a persistent error,
an integrity failure, or a stall, without killing a live process.
"""

from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import subprocess
import time
import traceback

import experiment_notifications as notifications
from experiment_notifications import read_json, write_json
import t3v11_mix_resume as resume

run = resume.run
X, A = run.X, run.A
OPS = X / "recovery/monitor"
RESTART = [str(run.PYTHON), "-u", str(run.c.HERE / "t3v11_mix_resume.py"), "run"]
GRACE = 45
STALL = 20 * 60
WINDOW = 3600
MAX_RESTARTS = 2


def holds_lock(path):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def stopped(status):
    flags = ("pause_requested.json", "stop_requested.json", "cancel_requested.json")
    roots = [X, A, *(X / "arms").glob("*")]
    if any((base / flag).exists() for base in roots for flag in flags):
        return True
    terminal = {"complete", "paused", "stopped", "cancelled", "canceled"}
    return any(item.get("state") in terminal for item in [status, read_json(X / "experiment_status.json") or {}])


def last_change(status):
    stamp = status.get("updated_unix", 0)
    if status.get("log"):
        path = run.m.ROOT / status["log"]
        if path.exists():
            stamp = max(stamp, path.stat().st_mtime)
    return stamp


def decision(status, busy, now, history, missing_since, error):
    if stopped(status):
        return "stop"
    if not status or not status.get("updated_unix"):
        return "investigate_missing_state"
    if busy:
        return "investigate_stall" if now - last_change(status) > STALL else "active"
    if now - missing_since < GRACE:
        return "confirm_exit"
    if error and error.get("updated_unix", 0) >= status["updated_unix"] - 1:
        trace = error.get("traceback", "")
        if any(key in trace for key in ("AssertionError", "frozen specification", "Frozen specification",
                                       "No space left", "Permission denied", "sha256 mismatch", "changed during")):
            return "investigate_integrity"
    recent = [v for v in history if now - v["unix"] < WINDOW]
    if len(recent) >= MAX_RESTARTS:
        return "investigate_repeated_exit"
    return "restart"


def incident_id(status):
    return str(int(status.get("updated_unix", 0) * 1e6))


def request_repair(status, why, details=None):
    path = OPS / "milestones" / f"repair_{incident_id(status)}.json"
    if not path.exists():
        write_json(path, dict(complete=True, title="RTX 실험 자동 복구를 위한 원인 확인 필요",
                   result=dict(reason=why, stage=status.get("stage"), details=details, run=str(X),
                               status=str(X / "pipeline_status.json"), log=status.get("log"),
                               failure=str(X / "supervisor_error.json"), resume_command=RESTART,
                               conditions="Respect pause/cancel. Check both locks and the live stage before recovery. "
                                          "Resume this campaign only. Preserve the experiment, verified records and thresholds.")))
    # Recovery requests use their own ledger and the explicitly authorized recovery prompt.
    return "repair_requested"


def restart(status, history, now):
    # The supervisor takes both locks itself. This final check avoids a race with another launcher.
    with ExitStack() as stack:
        for name in ("supervisor", "gpu"):
            lock = stack.enter_context((X / "control" / f"{name}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "active"
        if read_json(X / "pipeline_status.json") != status or stopped(status):
            return "changed"
        try:
            resume.verify_revision()
        except Exception:
            return request_repair(status, "preflight_failed", traceback.format_exc()[-1800:])
        incident = OPS / "incidents" / incident_id(status)
        incident.mkdir(parents=True, exist_ok=True)
        for name in ("pipeline_status.json", "supervisor_error.json", "heartbeat.json"):
            data = read_json(X / name)
            if data and not (incident / name).exists():
                write_json(incident / name, data)
        item = dict(unix=now, stage=status["stage"], incident=str(incident), attempt=len(history) + 1)
        write_json(OPS / "restarts.json", history + [item])
    if stopped(status) or read_json(X / "pipeline_status.json") != status:
        return "changed"
    with (X / "logs/supervisor.log").open("a") as f:
        child = subprocess.Popen(RESTART, cwd=run.m.ROOT, stdin=subprocess.DEVNULL, stdout=f,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    item["pid"] = child.pid
    write_json(OPS / "restarts.json", history + [item])
    write_json(X / "milestones" / f"automatic_restart_{len(history)+1}.json",
               dict(complete=True, title="실험 관리 프로세스 종료 감지 후 동일 조건 재개 시도", result=item))
    return "restart_launched"


def tick(now):
    status = read_json(X / "pipeline_status.json") or {}
    previous = read_json(OPS / "status.json") or {}
    busy = any(holds_lock(X / "control" / f"{kind}.lock") for kind in ("supervisor", "gpu"))
    missing = None if busy else (previous.get("missing_since") or now)
    history = read_json(OPS / "restarts.json") or []
    error = read_json(X / "supervisor_error.json")
    action = decision(status, busy, now, history, missing, error)
    if action == "restart":
        action = restart(status, history, now)
        missing = None
    elif action.startswith("investigate"):
        action = request_repair(status, action)
    record = dict(action=action, active_stage=status.get("stage"), unix=now, pid=os.getpid(),
                  locks_busy=busy, missing_since=missing)
    write_json(OPS / "status.json", record)
    if previous.get("action") != action or previous.get("active_stage") != status.get("stage"):
        print(record, flush=True)
    if action in ("restart_launched", "stop"):
        notifications.notify_progress(X)
    if action == "repair_requested" or (OPS / "reporting/pending.json").is_file():
        result = notifications.notify_progress(OPS)
        if result["state"] not in ("no_new_milestones", "deferred_to_foreground"):
            print("Recovery dispatch:", result, flush=True)
    return action


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    OPS.mkdir(parents=True, exist_ok=True)
    with (OPS / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = read_json(OPS / "experiment_protocol.json") or {}
        if protocol.get("autonomous_recovery_authorized") is not True or protocol.get("run_dir") != str(X):
            raise RuntimeError("This run needs a recorded recovery authorization")
        (OPS / "reporting").mkdir(exist_ok=True)
        mode = OPS / "reporting/delivery_mode.json"
        if not mode.exists() and not mode.is_symlink():
            mode.symlink_to(os.path.relpath(X / "reporting/delivery_mode.json", mode.parent))
        while True:
            try:
                if tick(time.time()) == "stop":
                    return
            except Exception:
                traceback.print_exc()
                request_repair(read_json(X / "pipeline_status.json") or {}, "monitor_failure", traceback.format_exc()[-1600:])
                notifications.notify_progress(OPS)
            time.sleep(20)


if __name__ == "__main__":
    main()
