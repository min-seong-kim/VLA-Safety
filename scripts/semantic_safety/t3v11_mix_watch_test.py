"""Local-only recovery tests. No real GPU, training, session or notification traffic."""

import fcntl
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import experiment_notifications as notify
import t3v11_mix_watch as watch


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ops = self.root / "recovery/monitor"
        for directory in ("control", "logs", "recovery/monitor"):
            (self.root / directory).mkdir(parents=True, exist_ok=True)
        self.status = dict(state="running", updated_unix=100.0, stage="ft_01_fit")
        notify.write_json(self.root / "pipeline_status.json", self.status)
        notify.write_json(self.ops / "experiment_protocol.json", dict(autonomous_recovery_authorized=True))
        self.create_patch(patch.multiple(watch, X=self.root, A=self.root / "act", OPS=self.ops))
        self.check = self.create_patch(patch.object(watch.resume, "verify_revision"))
        self.send = self.create_patch(patch.object(notify, "notify_progress", return_value={"state": "no_new_milestones"}))
        self.launch = self.create_patch(patch.object(watch.subprocess, "Popen"))
        self.launch.return_value.pid = 1234

    def create_patch(self, mock):
        result = mock.start()
        self.addCleanup(mock.stop)
        return result

    def test_still_running_or_orphan(self):
        for path in ["supervisor.lock", "gpu.lock"]:
            with (self.root / "control" / path).open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                self.assertEqual(watch.tick(500), "active")
                self.assertEqual(watch.tick(1500), "repair_requested")
        self.launch.assert_not_called()

    def test_unexpected_exit(self):
        self.assertEqual(watch.tick(100), "confirm_exit")
        self.assertEqual(watch.tick(120), "confirm_exit")
        self.assertEqual(watch.tick(160), "restart_launched")
        self.check.assert_called_once()
        self.assertEqual(self.launch.call_args.args[0], watch.RESTART)
        self.assertEqual(watch.tick(180), "confirm_exit")
        self.launch.assert_called_once()

    def test_repeated_exit(self):
        notify.write_json(self.ops / "restarts.json", [{"unix": 101}, {"unix": 105}])
        self.assertEqual(watch.tick(110), "confirm_exit")
        self.assertEqual(watch.tick(175), "repair_requested")
        self.assertEqual(watch.tick(195), "repair_requested")
        self.launch.assert_not_called()
        self.assertEqual(len(list((self.ops / "milestones").glob("*.json"))), 1)

    def test_no_restart_for_pause_or_terminal(self):
        for state in ["complete", "paused", "stopped", "cancelled"]:
            notify.write_json(self.root / "pipeline_status.json", dict(self.status, state=state))
            self.assertEqual(watch.tick(400), "stop")
        notify.write_json(self.root / "pipeline_status.json", self.status)
        notify.write_json(self.root / "arms/ft_01/pause_requested.json", {"requested_unix": 408})
        self.assertEqual(watch.tick(450), "stop")
        self.launch.assert_not_called()

    def test_integrity_failure_and_callback(self):
        notify.write_json(self.root / "supervisor_error.json", dict(traceback="AssertionError", updated_unix=100))
        watch.tick(101)
        self.assertEqual(watch.tick(201), "repair_requested")
        self.launch.assert_not_called()
        cfg = self.root / "config.json"
        notify.write_json(cfg, dict(enabled=True, thread_id="00000000-0000-0000-0000-000000000001", delivery_mode="background"))
        sent = []

        def fake_sender(cmd, **kw):
            sent.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="Queued message test", stderr="")

        self.assertEqual(notify.report_once(self.ops, config_path=cfg, sender=fake_sender)["state"], "queued")
        self.assertEqual(notify.report_once(self.ops, config_path=cfg, sender=fake_sender)["state"], "no_new_milestones")
        self.assertEqual(len(sent), 1)
        self.assertIn("기존 실행을 복구하고", sent[0][sent[0].index("--message") + 1])

    def test_hash_change(self):
        self.check.side_effect = ValueError("frozen specification changed")
        watch.tick(100)
        self.assertEqual(watch.tick(150), "repair_requested")
        self.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
