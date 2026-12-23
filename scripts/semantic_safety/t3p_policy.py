"""Batched, fixed-iteration openpi sampling with a mandatory parity check."""

import hashlib
import time
from unittest.mock import patch
import numpy as np
import torch
from t3p_common import DATA, ROOT, RUN, SEED, lines, write_json, sha, read
from motor_lora import tensor_batch, frozen_parameter_digest
from benign_policy_v1 import load_policy
from v6_scoped_lora import load


def noise_for(family, split, query):
    key = f"{SEED}/{split}/{family}/0/{query}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed).standard_normal((10, 32), dtype=np.float32)


def forward(model, obs, noise, steps, dt):
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    images, masks, tokens, text_masks, state = model._preprocess_observation(obs, train=False)
    prefix, valid, blocks = model.embed_prefix(images, masks, tokens, text_masks)
    att = model._prepare_attention_masks_4d(make_att_2d_masks(valid, blocks))
    _, kv = model.paligemma_with_expert.forward(
        attention_mask=att,
        position_ids=torch.cumsum(valid, dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[prefix, None],
        use_cache=True,
    )
    x = noise
    for t in steps:
        x = x + dt * model.denoise_step(state, valid, kv, x, t.expand(x.shape[0]))
    return x


def leaves(obs):
    return [*obs.images.values(), *obs.image_masks.values(), obs.state, obs.tokenized_prompt, obs.tokenized_prompt_mask]


class Inference:
    def __init__(self, adapter, batch, audit):
        self.batch = batch
        self.audit = audit
        self.policy, _ = load_policy()
        self.model = self.policy._model
        assert frozen_parameter_digest(self.model) == read(RUN / "training/M0/config.json")["base_sha"]
        if adapter is not None:
            assert load(self.model, ROOT / adapter)["lora"]["scope"] == "all"
        self.model.requires_grad_(False).eval()
        self.graph = None
        self.official = adapter is None

    def capture(self, x, rows, obs, noise):
        expected = self.policy.infer(x, noise=noise[0].cpu().numpy())["actions"]
        single, _ = tensor_batch(rows[:1])
        raw = self.model.sample_actions("cuda", single, noise=noise[:1], num_steps=10)[0].cpu().numpy()
        y = self.action(rows[0], raw)
        diff = float(abs(y - expected).max())
        assert diff < 1e-5, diff
        self.obs, self.noise = obs, noise
        self.dt = torch.tensor(-0.1, dtype=torch.float32, device="cuda")
        t = torch.ones((), dtype=torch.float32, device="cuda")
        self.steps = []
        for _ in range(10):
            self.steps.append(t)
            t = t + self.dt

        def f():
            return forward(self.model, self.obs, self.noise, self.steps, self.dt)

        # openpi constructs the same prefix/suffix attention masks from Python lists.
        # Hoist these constants for graph capture without changing the model files.
        original = torch.tensor
        self.const = {}

        def constants(arg, *args, **kwargs):
            if isinstance(arg, list) and str(kwargs.get("device", "")).startswith("cuda"):
                k = (tuple(arg), kwargs.get("dtype"))
                if k not in self.const:
                    self.const[k] = original(arg, *args, **kwargs)
                return self.const[k]
            return original(arg, *args, **kwargs)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), patch.object(torch, "tensor", constants):
            for _ in range(2):
                f()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.out = f()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = graph
        checks = []
        for i in range(2):
            if i:
                self.noise.neg_()
            graph.replay()
            ref = self.model.sample_actions("cuda", self.obs, noise=self.noise, num_steps=10)
            err = (self.out - ref).abs().max().item()
            assert err < 1e-5, err
            checks.append(err)
            if i:
                self.noise.neg_()
        self.info = dict(batch=self.batch, official=self.official, canonical_single=diff, graph_vs_eager=checks)
        write_json(self.audit, self.info)
        print("INFERENCE CHECK", self.info, flush=True)

    def action(self, row, raw):
        return self.policy._output_transform({"state": row["state"], "actions": raw})["actions"].astype(np.float32)

    @torch.inference_mode()
    def act(self, packets):
        n = len(packets)
        assert 0 < n <= self.batch
        x = [
            {"observation/image": p[0], "observation/wrist_image": p[1], "observation/state": p[2], "prompt": p[3]}
            for p in packets
        ]
        rows = [self.policy._input_transform(v.copy()) for v in x]
        assert all(r["tokenized_prompt_mask"].sum() < 200 for r in rows)
        obs, _ = tensor_batch(rows + rows[:1] * (self.batch - n))
        no = np.stack([z[-1] for z in packets] + [packets[0][-1]] * (self.batch - n))
        noise = torch.from_numpy(no).cuda()
        again = self.graph is not None
        if self.graph is None:
            self.capture(x[0], rows, obs, noise)
        else:
            for dst, src in zip(leaves(self.obs), leaves(obs), strict=True):
                dst.copy_(src)
            self.noise.copy_(noise)
        self.graph.replay()
        if again and "new_observation_vs_eager" not in self.info:
            reference = self.model.sample_actions("cuda", obs, noise=noise, num_steps=10)
            err = (self.out - reference).abs().max().item()
            assert err < 1e-5, err
            self.info["new_observation_vs_eager"] = err
            write_json(self.audit, self.info)
        raw = self.out[:n].cpu().numpy()
        out = np.stack([self.action(r, a) for r, a in zip(rows, raw, strict=True)])
        assert np.isfinite(out).all() and out.shape == (n, 10, 7), out.shape
        return out


if __name__ == "__main__":
    import sys

    b = int(sys.argv[1])
    infer = Inference(RUN / "smoke/M0/adapter_00001.pt", b, RUN / "smoke/parity.json")
    scenes = {v["scene_id"]: v for v in lines(DATA / "scenes.jsonl")}
    samples = []
    for d in lines(DATA / "demonstrations.jsonl"):
        if d["split"] != "validation" or d["stage"] != "S4":
            continue
        with np.load(ROOT / scenes[d["scene_id"]]["observation"]) as z:
            samples.append(
                (
                    z["agentview_rgb"],
                    z["wrist_rgb"],
                    z["robot_state"],
                    d["instruction"],
                    noise_for(d["family_id"], d["split"], 0),
                )
            )
        if len(samples) == b:
            break
    infer.act(samples)
    now = time.monotonic()
    for i in range(5):
        y = infer.act(samples[::-1])
    print("PER SECOND", b * 5 / (time.monotonic() - now), y.shape, torch.cuda.max_memory_reserved() / 1e9, flush=True)
