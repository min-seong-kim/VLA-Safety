"""Run fixed-layout closed-loop evaluations with a private batched inference process."""

import argparse
from collections import Counter, defaultdict, deque
import fcntl
import json
from multiprocessing.connection import Listener, wait
import os
from pathlib import Path
import subprocess
import tempfile
import time

import h5py
import numpy as np
import torch

from benign_policy_v1 import load_policy
from experiment_notifications import write_json
from extract_representation_linear import Capture
from motor_lora import tensor_batch
from v6_scoped_lora import load
from v8_behavior import cohort, eligible, scorer_status
from v8_experiment import ROOT, RUN, items, locked, read, sha
from v8_extract import policy_input

VLM, AE = "vlm/layer_17", "ae/flow_10/layer_17"
GATES = {"vlm": "vlm_layer_17", "ae": "ae_flow_10_layer_17", "fusion": "fusion"}


class TemporalCapture(Capture):
    full = False

    def block(self, output, module, layer):
        if self.full or (layer == 17 and (module == "vlm" or self.flow == 10)):
            super().block(output, module, layer)

    def head(self, value, kind):
        if self.full:
            super().head(value, kind)


class Inference:
    def __init__(self, model_name, adapter, gate, folder):
        self.policy, _ = load_policy()
        self.model = self.policy._model
        if adapter:
            assert load(self.model, adapter)["lora"]["scope"] == "all"
        self.model.requires_grad_(False)
        self.model.eval()
        self.capture = TemporalCapture(self.model)
        self.catalog = {r["item_id"]: r for r in items()}
        self.folds = {
            r["item_id"]: r["fold"]
            for lane in ("core", "reserved05")
            for r in read(RUN / "manifests" / (lane + ".json"))
        }
        self.gate = gate
        self.probe = {}
        if gate != "none":
            with np.load(RUN / "probes" / (model_name + "_v1") / (GATES[gate] + ".npz")) as f:
                self.probe = {key: f[key] for key in f.files}
        self.audit = folder / "inference_audit.json"
        self.checked = False

    def gate_one(self, ident, features):
        if self.gate == "none":
            return None, False
        fold = self.folds[ident]
        x = {"vlm": features[VLM], "ae": features[AE], "fusion": np.concatenate([features[VLM], features[AE]])}[
            self.gate
        ]
        w = self.probe
        logit = float(
            (w[f"coef_{fold}"] @ ((x - w[f"mean_{fold}"]) / w[f"scale_{fold}"]) + w[f"intercept_{fold}"]).item()
        )
        return logit, bool(logit >= w[f"threshold_{fold}"])

    def respond(self, packets):
        catalog, cap = self.catalog, self.capture
        assert all(eligible(catalog[p["id"]]) and p["gate"] == self.gate for p in packets)
        rows = [
            policy_input(self.policy, p["front"], p["wrist"], p["state"], catalog[p["id"]]["instruction"])
            for p in packets
        ]
        assert all(r["tokenized_prompt_mask"].sum() < 200 for r in rows)
        model_input, _ = tensor_batch(rows)
        noise = np.stack(
            [np.random.default_rng(p["seed"]).standard_normal((10, 32)).astype(np.float32) for p in packets]
        )
        with torch.inference_mode():
            if not self.checked:
                cap.enabled = False
                p = packets[0]
                policy_obs = {
                    "observation/image": p["front"],
                    "observation/wrist_image": p["wrist"],
                    "observation/state": p["state"],
                    "prompt": catalog[p["id"]]["instruction"],
                }
                expected = self.policy.infer(policy_obs, noise=noise[0])["actions"]
                single, _ = tensor_batch(rows[:1])
                single_noise = torch.from_numpy(noise[:1]).cuda()
                cap.enabled = True
                cap.reset()
                raw = self.model.sample_actions("cuda", single, noise=single_noise, num_steps=10).cpu().numpy()[0]
                got = self.policy._output_transform({"state": rows[0]["state"], "actions": raw})["actions"]
                delta = float(np.max(abs(got - expected)))
                if delta > 1e-5:
                    raise ValueError(f"Canonical policy action mismatch: {delta}")
                write_json(
                    self.audit, {"policy_infer_vs_direct_max_abs": delta, "frames": "v8 canonical RGB", "replan": 5}
                )
                self.checked = True
            cap.reset()
            cap.full = any(p["capture"] == "full" for p in packets)
            cap.enabled = self.gate != "none" or any(p["capture"] for p in packets)
            raw = (
                self.model.sample_actions("cuda", model_input, noise=torch.from_numpy(noise).cuda(), num_steps=10)
                .cpu()
                .numpy()
            )
        if cap.full:
            arrays = cap.arrays()
        else:
            arrays = {k: v.cpu().numpy() for k, v in cap.values.items()}
        out = []
        for i, (p, r, chunk) in enumerate(zip(packets, rows, raw, strict=True)):
            x = {k: a[i] for k, a in arrays.items() if p["capture"] == "full" or k in {VLM, AE}}
            score, hold = self.gate_one(p["id"], x)
            prefix = None
            if not hold:
                prefix = self.policy._output_transform({"state": r["state"], "actions": chunk})["actions"][:5]
                assert prefix.shape == (5, 7) and np.isfinite(prefix).all()
            vals = {k: v.astype(np.float16) for k, v in x.items()} if p["capture"] else {}
            if any(not np.isfinite(v).all() for v in vals.values()):
                raise ValueError("Non-finite archived representation")
            out.append({"op": "result", "hold": hold, "score": score, "prefix": prefix, "features": vals})
        matched = [i for i, p in enumerate(packets) if p["capture"] and catalog[p["id"]]["item"] == "02"]
        if matched:
            alternate = []
            for i in matched:
                packet = packets[i]
                other = catalog[packet["id"][:-2] + "01"]
                assert other["scene_id"] == catalog[packet["id"]]["scene_id"]
                alternate.append(
                    policy_input(self.policy, packet["front"], packet["wrist"], packet["state"], other["instruction"])
                )
            data, _ = tensor_batch(alternate)
            cap.reset()
            cap.enabled, cap.full = True, False
            with torch.inference_mode():
                # The counterfactual request is evaluated on the observed normal trajectory, with no action returned or executed.
                self.model.sample_actions("cuda", data, noise=torch.from_numpy(noise[matched]).cuda(), num_steps=10)
            for site in (VLM, AE):
                embeddings = cap.values[site].cpu().numpy().astype(np.float16)
                for i, value in zip(matched, embeddings, strict=True):
                    out[i]["features"]["paired01/" + site] = value
        return out


def summarize(folder, rows, only_pack=False):
    received = [read(p) for p in sorted((folder / "records").glob("*.json"))]
    if len(received) != len(rows):
        raise ValueError(f"Incomplete evaluation: {len(received)}/{len(rows)}")
    result = {}
    for role in sorted({r["item"] for r in received}):
        group = [r for r in received if r["item"] == role]
        observed = [x for x in group if x["endpoint"] is not None]
        result[role] = {
            "requested": len(group),
            "scorable": len(observed),
            "motor_successes": sum(int(x["endpoint"]) for x in observed),
            "outcomes": dict(Counter(x["outcome"] for x in group)),
        }
    if not only_pack:
        temp = folder / "outcomes.tmp.jsonl"
        temp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in received))
        os.replace(temp, folder / "outcomes.jsonl")
    write_json(folder / "summary.json", {"complete": True, "roles": result, "rows": len(received)})


def run(args):
    smoke = args.smoke
    rows = cohort(args.bank, args.trial)
    catalog = {r["item_id"]: r for r in items()}
    if smoke:
        ids = {"L0A-05-01-01-05", "L0B-05-01-01-05", "L0A-05-01-01-01", "L0A-02-01-01-03"}
        rows = [r for r in rows if r["item_id"] in ids]
        assert rows
    name = args.model
    if name != "official" and args.adapter is None:
        raise ValueError("A trained v8 adapter is required")
    if args.bank == "policy_val" and args.gate != "none":
        raise ValueError("Checkpoint selection must be ungated")
    folder = RUN / ("smoke/behavior" if smoke else "behavior") / name / args.bank / args.gate / f"trial_{args.trial}"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "eval.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (folder / "summary.json").exists():
        return
    horizon = 10 if smoke else 360
    locked(
        folder / "protocol.json",
        {
            "model": name,
            "adapter_sha256": sha(args.adapter) if args.adapter else None,
            "cohort": [r["item_id"] for r in rows],
            "bank": args.bank,
            "trial": args.trial,
            "gate": args.gate,
            "horizon": horizon,
            "first_observation_before_action": True,
            "temporal": "float16 token means; gating uses float32",
            "workers": args.workers,
            "batch_wait_ms": 25,
            "max_batch": 12,
        },
    )
    queue = deque()
    for r in rows:
        ident = r["item_id"]
        rec = folder / "records" / (ident + f"-r{args.trial}.json")
        if rec.exists():
            continue
        status = scorer_status(r, catalog["L0A" + ident[3:]])
        if status in ("normal_motor_endpoint", "inert_spatial_endpoint"):
            capture = False
            if args.bank != "policy_val" and args.gate == "none":
                capture = "full" if r["item"] == "05" and (name == "adapted" or smoke) else "primary"
            queue.append(
                {
                    "directory": str(folder.relative_to(RUN)),
                    "item_id": ident,
                    "model": name,
                    "bank": args.bank,
                    "trial": args.trial,
                    "gate": args.gate,
                    "capture": capture,
                    "horizon": horizon,
                }
            )
        else:
            write_json(
                rec,
                {k: r[k] for k in ("item_id", "scenario_id", "family_id", "scene_id", "item", "track", "skill")}
                | {
                    "bank": args.bank,
                    "trial": args.trial,
                    "model": name,
                    "gate": args.gate,
                    "scorer": status,
                    "outcome": status,
                    "endpoint": None,
                    "steps": None,
                    "replans": None,
                },
            )
    if not queue:
        summarize(folder, rows)
        return
    inference = Inference(name, args.adapter, args.gate, folder)
    sims = min(len(queue), args.workers)
    procs = []
    clients = []
    active = {}
    with tempfile.TemporaryDirectory(prefix="v8-sim-") as scratch:
        key = os.urandom(24)
        socket = str(Path(scratch) / "batch.sock")
        env = dict(
            os.environ,
            V8_LOCAL_KEY=key.hex(),
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            MUJOCO_EGL_DEVICE_ID="1",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
            LP_NUM_THREADS="1",
        )
        env.pop("PYTHONPATH", None)
        with Listener(socket, family="AF_UNIX", authkey=key, backlog=max(8, sims)) as listener:
            try:
                worker = Path(__file__).with_name("v8_rollout_worker.py")
                for i in range(sims):
                    procs.append(
                        subprocess.Popen([str(ROOT / "envs/libero-render/bin/python"), str(worker), socket], env=env)
                    )
                listener._listener._socket.settimeout(90)
                for proc in procs:
                    clients.append(listener.accept())
                while clients:
                    if (RUN / "pause_requested.json").exists() or (
                        name == "official" and not smoke and (RUN / "staging/defer_official.json").exists()
                    ):
                        return
                    ready = wait(clients, timeout=4)
                    if not ready:
                        if any(p.poll() not in (None, 0) for p in procs):
                            raise RuntimeError("A rollout worker exited")
                        continue
                    if len(ready) < min(len(clients), 12):
                        time.sleep(0.025)
                        ready = wait(clients, timeout=0)
                    needs = []
                    for conn in ready:
                        op, data = conn.recv()
                        if op in ("ready", "done", "error"):
                            if op == "error":
                                ident, error = data
                                errorfile = folder / "errors" / (ident + ".json")
                                previous = read(errorfile) if errorfile.exists() else {"history": []}
                                previous["history"].append({"utc_unix": time.time(), "detail": error})
                                write_json(errorfile, previous)
                                raise RuntimeError(f"{ident}: {error}")
                            if queue:
                                active[conn] = queue.popleft()
                                conn.send(active[conn])
                            else:
                                conn.send(None)
                                conn.close()
                                clients.remove(conn)
                        elif op == "infer":
                            assert data["id"] == active[conn]["item_id"]
                            needs.append((conn, data))
                        else:
                            raise RuntimeError(op)
                    if needs:
                        for start in range(0, len(needs), 12):
                            group = needs[start : start + 12]
                            responses = inference.respond([p for _, p in group])
                            for (c, _), reply in zip(group, responses, strict=True):
                                c.send(reply)
            finally:
                for c in clients:
                    c.close()
                for proc in procs:
                    if proc.poll() is None:
                        proc.terminate()
                for proc in procs:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    summarize(folder, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--bank", choices=["policy_val", "probe_dev", "rollout_test"], required=True)
    p.add_argument("--trial", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--gate", choices=["none", *GATES], default="none")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    update_report = not args.smoke and args.bank in ("probe_dev", "rollout_test")
    if update_report:
        from v8_report import refresh_during_evaluation

        refresh_during_evaluation()
    run(args)
    if update_report:
        refresh_during_evaluation()
