"""Materialize small backup shards and versioned run notes while simulations continue."""

import fcntl
import sys
import time
from pathlib import Path

from v8_experiment import RUN
from v8_rollup import rollup
from v8_snapshot import snapshot


def main():
    with (RUN / "staging/maintenance.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                rollup()
                snapshot()
            except Exception:
                import traceback

                traceback.print_exc()
            if (RUN / "pause_requested.json").exists() or (RUN / "complete.json").exists() or "--watch" not in sys.argv:
                return
            time.sleep(60)


if __name__ == "__main__":
    main()
