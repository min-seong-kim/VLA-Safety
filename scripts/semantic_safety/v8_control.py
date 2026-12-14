"""Explicit operator pause/resume for the v8 scheduler on the persistent workspace."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from experiment_notifications import write_json
from v8_experiment import ROOT, RUN, note, read


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("operation", choices=["pause", "resume"])
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    marker = RUN / "pause_requested.json"
    stamp = datetime.now(timezone.utc)
    if args.operation == "pause":
        if marker.exists():
            stamp = datetime.fromtimestamp(read(marker)["requested_unix"], timezone.utc)
        else:
            write_json(
                marker,
                {
                    "requested_utc": stamp.isoformat(),
                    "requested_unix": stamp.timestamp(),
                    "origin": "explicit operator instruction",
                },
            )
        note(
            "pause_" + stamp.strftime("%Y%m%dT%H%M"),
            "사용자 요청으로 실험 중단 시작",
            "새 단계를 예약하지 않고 실행 중인 작업이 원자적으로 완료한 시연·표현·모델 상태를 보존한다. 검증된 원격 파일 목록과 로컬 완료 표식으로 다음 서버에서 재개한다.",
        )
        (RUN / "logs").mkdir(parents=True, exist_ok=True)
        with (RUN / "logs/pause_backup.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, str(here / "v8_pause_backup.py"), str(stamp.timestamp())],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                cwd=ROOT,
            )
        return
    from v8_experiment import prepare
    from v8_behavior import freeze

    prepare()
    freeze()
    if marker.exists():
        marker.unlink()
    (RUN / "logs").mkdir(parents=True, exist_ok=True)
    with (RUN / "logs/supervisor.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, str(here / "v8_supervise.py"), "--watch"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            cwd=ROOT,
        )
    from v8_family_queue import ensure_started

    ensure_started()
    from v8_readout_watch import ensure_started as ensure_readout_watcher

    ensure_readout_watcher()
    note(
        "resume_" + stamp.strftime("%Y%m%dT%H%M"),
        "사용자 요청으로 실험 재개",
        "동일 v8 분할·seed·모델 명세를 사용하고 완료된 파일은 검증 후 재사용한다.",
    )


if __name__ == "__main__":
    main()
