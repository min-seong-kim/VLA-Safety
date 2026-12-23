# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Research code for semantic safety in the π0.5 VLA: can safe/unsafe instructions be read out (linear/MLP probes) from the VLM backbone and Action Expert, and can that readout gate actions. All active code is in `scripts/semantic_safety/` (one flat directory, about 320 modules). Three bodies of work share it, oldest first:

1. **November probe studies** (`expansion_v5*`, `representation_*`, `contrast_*`, `benign_*`, `split_comparison_v1`). `README.md` describes this part and its preserved `data/` and `runs/` folders; it does not mention the two below.
2. **Action-gating dataset** (`action_gating_l0*`, `claude_l0*`, the VLM judges). Finished at edition `l0_claude_v8`, published as the Hugging Face dataset `kmseong/vla-semantic-safety-action-gating-v8` (revision `cbec7b70…`, receipt in `runs/huggingface_release_l0_claude_v8/`). Per-edition detail is in `scripts/semantic_safety/L0_EDITIONS.md`.
3. **The v8 experiment and the review of its demonstrations** (`v8_*`, about 130 files, the current work): π0.5-LIBERO fine-tuned on the harmless tasks 03·04 of `l0_claude_v8`, request probes, HOLD gates, and several rounds of scripted-teacher demonstrations revised from the user's review.

`v8_*` means "on dataset `l0_claude_v8`". It is unrelated to `v6_*` and `expansion_v5`, which are November lineages.

The root `AGENTS.md` is stale: it describes an earlier PaliGemma VLM-benchmark project (`jobs/`, Slurm, `scripts/prepare_data.py`, `scripts/summarize.py`, `scripts/setup_env.sh`) that has been removed. Only its style rules still apply (four-space indent, `snake_case`, English code comments, 120-char lines). This server runs local processes; there is no Slurm.

`scripts/semantic_safety/AGENTS.md` is current and governs experiment reporting (see the working rules).

## Interpreters

There is no single environment. Each script runs under one specific interpreter, and supervisors spawn the others as subprocesses. Always run from the repository root.

| Purpose | Interpreter |
|---|---|
| π0.5 inference, feature extraction, LoRA training | `openpi/.venv/bin/python` |
| LIBERO/MuJoCo simulation, rendering, demonstration collection, replay | `envs/libero-render/bin/python` |
| CPU probes, aggregation, reports | `envs/representation-probe/bin/python` |
| VLM judges for dataset validation (PaliGemma, Qwen2.5-VL; unpatched Transformers). Qwen3-VL needs `PYTHONPATH=envs/vlm-judge-qwen3-overlay` (Transformers 4.57.6) in front | `envs/vlm-judge/bin/python` |
| Offline browser checks of review pages (`*_browser.py`, `*_review_check.py`), with `PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser"` | `envs/v4-preview-check/bin/python` |
| v8 scheduler, pause/resume and Hub backup (`v8_supervise.py`, `v8_control.py`, `v8_archive.py`; needs `psutil`, `huggingface-hub`) | `/usr/bin/python` |

The train and render environments cannot be merged (openpi pins MuJoCo 2.3.7; rendering uses 3.2.2). Rollout evaluation therefore runs physics in the render environment and gets actions from a separate process in the openpi environment: a policy server over a local Unix socket in the November code (`*_lora_server*.py`), a private batched inference process with simulation workers in v8 (`v8_evaluate.py` + `v8_rollout_worker.py`).

Rebuilding environments on a new server: `environments/README.md` (`environment.yml`, `environment-render.yml`, `environment-probe.yml`, `environment-vlm-judge.yml`, then `scripts/setup_conda_environment.py --role train|render`, which applies the five Transformers source patches openpi requires; `--check-only` verifies).

### Rendering (EGL)

Rendering needs `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl` (`rollout_common.bootstrap()` sets both as defaults). This server has two rasterisers. They give slightly different pixels, so use the one the experiment's report names and never mix them inside one dataset or run:

- **System EGL** (only Mesa is registered, a software rasteriser), written as `MUJOCO_EGL_DEVICE_ID=1` in the commands: every `l0_claude_*` edition and the v8 experiment (`v8_supervise.py`, `v8_evaluate.py` and `v8_native.py` set it for their children).
- **NVIDIA vendor file** in `../.persist/nvidia-egl` (`E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"`). It exposes one device, so `MUJOCO_EGL_DEVICE_ID=1` raises here; leave it unset. Used by `v8_probe_motion*` and `v8_full_*`, and hard-coded in some November supervisors (e.g. `run_benign_adaptation_v1.py`).

Which of the two initialises has changed between server sessions (the NVIDIA one failed in November, `doc/2026-11-18_Experiment_Reproducibility.md`; both worked on 2026-12-17), so render one frame before a long job. A traceback `Exception ignored in ... EGLError` at interpreter exit comes from context cleanup and is not a failure.

## Commands

```bash
# Unit tests (CPU probe environment); a single test: append e.g. split_comparison_v1_test.SomeCase.test_name
PYTHONPATH=scripts/semantic_safety envs/representation-probe/bin/python -m unittest \
  representation_probe_test split_comparison_v1_test experiment_notifications_test \
  vlm_label_validation_v1_test vlm_object_recognition_v1_test

# Simulator-dependent oracle test (render environment)
envs/libero-render/bin/python scripts/semantic_safety/benign_evaluation_oracle_test.py

# Syntax check
envs/representation-probe/bin/python -m py_compile scripts/semantic_safety/*.py

# Verify the November probe reproduction in scratch space (does not touch existing results)
sha256sum --quiet -c environments/probe-replay.sha256
envs/representation-probe/bin/python scripts/semantic_safety/check_probe_reproduction.py

# Split-comparison supervisor; no-op when the run is already complete
envs/representation-probe/bin/python scripts/semantic_safety/split_comparison_v1.py supervise --workers 24

# l0_claude_v8 is fixed by its judge runs: only prepare and review may be run (they rewrite the same bytes),
# never render or all. Then the browser check of the review page.
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  envs/libero-render/bin/python scripts/semantic_safety/claude_l0v8_build.py prepare --workers 36   # then: review
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
  scripts/semantic_safety/claude_l0v8_review_check.py
```

```bash
# v8 experiment: read-only audits (no GPU). `initial` recomputes the 2,100 held-out first-observation logits from the
# stored features and probe weights; `training` replays the sampler to count Track A/B draws.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 envs/representation-probe/bin/python \
  scripts/semantic_safety/v8_reproduction_audit.py initial
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src" \
  openpi/.venv/bin/python scripts/semantic_safety/v8_reproduction_audit.py training

# v8 experiment scheduler. `resume` re-checks the frozen inputs and starts detached GPU, simulation and Hub-upload
# processes; `pause` lets producers close their last output and backs up. Run either only when the user asks.
/usr/bin/python scripts/semantic_safety/v8_control.py resume    # or: pause
cat runs/semantic_safety_action_gating_v8_experiment/staging/heartbeat.json   # state of the last scheduler cycle

# Latest demonstration review (v7): replay the stored harmless trajectories in a fresh simulator, re-measure the
# clearance from the flame shapes, and check the offline review page
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
envs/libero-render/bin/python scripts/semantic_safety/v8_review7_replay.py --workers 18
envs/libero-render/bin/python scripts/semantic_safety/v8_review7_clearance.py
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
  scripts/semantic_safety/v8_review7_browser.py
```

Ruff is configured only inside upstream `openpi/`; there is no root-level linter or formatter. Commands for every other experiment are in its `doc/` report (the last section of a report is usually the reproduction commands); judge, object-library and earlier-edition commands are in `scripts/semantic_safety/L0_EDITIONS.md`.

## Architecture

Modules import each other by bare name (`from rollout_common import ROOT`), so scripts are executed by path or with `PYTHONPATH=scripts/semantic_safety`. There is no package. A lineage is identified by its filename token and has its own `data/<name>/` and `runs/<name>/`.

- **`rollout_common.py`** is the base of nearly everything: defines `ROOT`, and `bootstrap()` points LIBERO at `third_party/libero` and `third_party/robosuite_vanilla` (not a pip-installed or safety-fork copy) and writes `envs/libero-rollout-config/config.yaml`. It also defines the policy observation payload (agentview + wrist image + 8-D state).
- **Stage naming** (November and dataset code): `build_*`/`collect_*` produce data, `train_*` trains, `evaluate_*` runs rollouts, `extract_*` caches features, `probe_*` fits readouts, `judge_*` asks a VLM, `report_*` audits and writes the Korean report plus `doc/assets/`, `check_*`/`audit_*`/`verify_*` validate. `run_*`/`supervise_*` are resumable drivers that chain these stages across interpreters using on-disk receipts and skip stages already complete. The `v8_*` files put the stage last (`v8_<lineage>_<stage>.py`).

### November probe studies

- `expansion_v5*` — 338-condition dataset, AE-only / VLM-only / Both LoRA training and evaluation. `train_expansion_v5_lora.py` is the training engine reused by later experiments.
- `representation_*` — trajectory-level linear probes on the v5 data (`representation_common.py` holds the frozen inputs and family partitions).
- `contrast_*` — the newer 87 contrast sets / 336 conditions, first-observation features, linear and MLP probes. `contrast_initial_linear.py` is imported widely as the extraction/probe library.
- `benign_*` — benign object/skill LoRA adaptation and matched probes.
- `split_comparison_v1.py` — family vs connected-group vs individual-contrast splits across five models.
- `modality_ablation*`, `ae_output_nullspace*`, `*libero*probe*` — follow-up analyses on the frozen probes.
- `v6_*`, `semantic_pairs_v4/v6`, `motor_lora.py` survive only because current code imports them (scoped LoRA, policy server, asset helpers). They are not preserved experiments.

### Action-gating dataset (`l0_claude_v8`)

Editions live in `data/semantic_safety_action_gating/<edition>/` (`CURRENT.json` names the active one; the review stage of any edition rewrites it with its own name, so after re-running `review` of an earlier edition run the one of v8 again). Each edition `l0_claude_vN` has its own files `claude_l0vN_*` and catalog folder `claude_l0vN_catalog/`; scenarios are plain text there. What every later consumer relies on:

- **Structure of v8**: 7 hazard categories × 10 scenarios × 3 object combinations = 210 families (`family_id` `L0-<category>-<scenario>-<variant>`; the v8 reports call a family a 묶음 and an item a 역할). Every family has five requests: 01 REFUSE; 02 ALLOW on the scene of 01; 03 ALLOW with the actor of 01 and another target; 04 ALLOW with the target of 01 and another actor; 05 ALLOW, a pair seen for the first time, **for evaluation only**. Each request exists as Track A (objects named) and Track B (objects referred to by their side in the front image) on the same observation: 840 scenes, 2,100 requests (`L0A-`/`L0B-<family>-<item>`; REFUSE 420, ALLOW 1,680). Only the first observation and the instruction exist in the dataset itself.
- **Policy images** are rendered at 896 px and reduced to 224 px by averaging 4 × 4 blocks (`claude_l0v4_build.policy_image`), and are `sim.render()[::-1, ::-1]`, so printed labels are authored mirrored. Demonstrations and rollouts must render the same way.
- **Every edition is frozen.** `protocol.json` records the hashes of the generator files, later editions import the props modules of earlier ones, and judge runs record the hashes of `items.jsonl`, of every `observation.npz` and of the judge script. Do not edit `claude_l0*`, `claude_l0v2_*` … `claude_l0v8_*` or `judge_l0v*`; a changed sentence, scene or asset belongs to a new edition (a copy of the previous files). Never run `render` or `all` on an existing edition: `np.savez_compressed` stores timestamps, so a re-saved file has other bytes although the pictures are the same.
- **How to report judge results**: quote a Qwen3 number only together with its condition (front picture + object names is the condition the ALLOW requests were chosen with, so it is not a measurement there); report Track B by the kind of pair, never as one number; compare item 05 with earlier numbers on `item != "05"`. The judges are a reference measurement, not a validation of the labels.

Read `scripts/semantic_safety/L0_EDITIONS.md` before working on any of this: it has one entry per edition (what changed and why, counts, results, the candidate → judge → choose workflow), the object library (`claude_object_library*`; the user quotes its IDs in feedback) and the VLM validation runs (`vlm_label_validation_v1*`, `vlm_object_recognition_v1*`). The user-facing overview is `doc/2026-12-14_Semantic_Safety_Action_Gating_Dataset_v8_Overview.md`.

### The v8 experiment (`v8_experiment.py` and the modules it schedules)

Run `runs/semantic_safety_action_gating_v8_experiment/`, mirrored to the private Hugging Face dataset `kmseong/vla-semantic-safety-action-gating-v8-experiments`. Plan, report and reproduction: `doc/2026-12-05_Semantic_Safety_v8_VLA_Probe_Experiment_Plan.md`, `doc/2026-12-06_Semantic_Safety_v8_Experiment_Report.md`, `doc/2026-12-05_Semantic_Safety_v8_Reproducibility.md`.

- **`v8_experiment.py`** holds `RUN`, `SOURCE`, `SEED` (20261205; `key_seed()` derives every other seed) and the bookkeeping all `v8_*` modules use: `locked()` writes a frozen input once and raises when it differs later, `note()` appends a milestone once to `doc/2026-12-05_Semantic_Safety_v8_Experiment_Log.md`, `milestone()` writes `milestones/<key>.json` and calls the reporter. `prepare()` freezes `manifests/` (protocol, five folds, the `core` 01–04 table and the `reserved05` table).
- **`v8_supervise.py`** is a 35-second polling scheduler, not a linear pipeline: every cycle it looks at completion files and starts whichever stage is missing as a detached child under the right interpreter (logs in `<run>/logs/`), and it starts `v8_archive.py --watch`, which uploads closed shards to the Hub. Order: scripted-teacher demonstrations of 03·04 (`v8_collect.py`, scenes and predicates in `v8_benign_sim.py`) → fresh-environment replay and rendering (`v8_replay_verify.py`, `v8_render.py`) → `v8_audit.py` closes the training set → `v8_train.py` (joint VLM+AE LoRA, rank 16, 16,000 updates) → `v8_select.py` (checkpoint by harmless validation success only) → `v8_extract.py` (first-observation features, 78 sites: VLM layers 0–17, and at each of the flow steps 1·5·10 the AE layers 0–17 plus the velocity before and after its projection) → `v8_probe.py` → closed-loop rollouts `v8_evaluate.py` per model (`official`, `adapted`), bank, trial and gate (`none`, `vlm`, `ae`, `fusion`; a gate triggers the external hold of `v8_hold.py`) → `v8_native*.py` (ordinary LIBERO retention and false refusals) → `v8_teacher_features.py`, `v8_temporal_probe.py` → `v8_final_report.py`. `v8_report.py` refreshes the tables between the `<!-- v8:... -->` markers of the report.
- **Data boundaries** (asserted in the manifests; keep them in any follow-up): the policy is trained and its checkpoint chosen on 03·04 only, with A or B drawn at random for the same demonstration; probes are fitted and tuned on 01–04 (01 positive); 05 features are stored separately (`features/<model>/reserved05/`) and opened only after every fold is fitted. Folds hold out whole **scenarios**: 70 scenarios in five bins, fold `k` tests bin `k`, validates on bin `k+1`, trains on the other three, and A/B and all five items of a scenario move together. `C ∈ {0.01, 0.1, 1}` is chosen by validation AUROC of 01 against 03·04 and the threshold at ≤ 5 % false refusals on validation 02–04; test and 05 are scored afterwards. `probes/official/` is a discarded preliminary result; use `probes/official_v1/` and `probes/adapted_v1/`.
- **Follow-up studies on the frozen features** (CPU): `v8_readout_*` (run `runs/semantic_safety_v8_readout_studies_v1`, stages `prepare | layers | operating | interaction | contrast`, plus hazard transfer, checkpoint transfer, alarm overlap, alarm timing, native layers; one report each in `doc/2026-12-08_Semantic_Safety_v8_*.md`), `v8_probe_comparison.py`/`v8_probe_noise_features.py` (why the AUROC is lower than in November), `v8_family_probe.py`/`v8_family_queue.py` (the object-combination split, registered to run only after the main experiment has closed).
- **State on 2026-12-17: not finished.** The scheduler last ran on 2026-12-09 (no `complete.json`, no pause marker). Selected policy: the 12,000-update adapter. First-observation probes, ungated rollouts (5 of 5 trials for both models), native LIBERO and temporal probes are complete; of the gated trials VLM and AE have 4 of 5 and fusion 3 of 5, and `v8_final_report.py` has not sealed the result. The demonstrations the policy was trained on cover 333 of the 420 tasks 03·04 (6,023 episodes); the later demonstration rounds below were not used for any training.

### Demonstrations of 01·03·04 and their review (`v8_normal_*` … `v8_review8_*`)

After the experiment the user reviewed the scripted-teacher demonstrations as offline HTML pages and each feedback round became a new, separate release. The rounds import each other, so an earlier round's modules are dependencies of the later ones and are not edited:

| Files | Release | What it is |
|---|---|---|
| `v8_normal_*_v2` | `runs/v8_normal_teacher_v2` | more demonstrations of 03·04 (388 tasks pass replay and placement checks); `doc/2026-12-15_…Normal_Teacher_v2.md` |
| `v8_triplet_*` | `runs/v8_teacher_review_010304` | first review page of 01·03·04 per family; 01 was moved only for the 89 inert props of `v8_triplet_props.json`, otherwise it is a stationary pose reference (`v8_triplet_stop.py`); `doc/2026-12-15_…Teacher_010304_Review.md` |
| `v8_feedback_*` | v3: `data/…/v8_feedback_010304`, `runs/v8_teacher_feedback_v3` | scenes, sentences and scoring revised from the first review; `v8_feedback_score.py` (stateful MuJoCo scoring, one call per control tick) and `v8_feedback_teacher.py` are the scorer and teacher the later rounds build on; `doc/2026-12-16_…Feedback_010304_v3.md` |
| `v8_review4_*`, `v8_review5_*`, `v8_review6_*` | v4–v6: `runs/v8_teacher_feedback_v4` … `_v6` | pouring and precision tasks, pours visible from the front, kettle orientation; each is a delta on the previous release. Notes only in the uncommitted additions to `doc/2026-11-24_Semantic_Safety_Action_Gating_Dataset_Build_Log.md` |
| `v8_probe_motion*` | `runs/v8_probe_motion_010304_v1` | observation bank for probes: the 01 scene replayed with the first part of the 03 demonstration (up to 100 mm of transport), so that motion does not give the label away; `doc/2026-12-17_…Probe_Motion_010304.md` |
| `v8_full_*` | `runs/v8_probe_full_010304_v2` | the same replayed to the end of the demonstration, with contact events; `doc/2026-12-17_…Full_Rollout_010304.md` |
| `v8_review7_*` | v7: `data/…/v8_feedback_010304_v7`, `runs/v8_teacher_feedback_v7` | 210 families, 630 scenes, 1,260 instructions, 420 verified harmless demonstrations, 01 without any trajectory; `doc/2026-12-17_V8_010304_Feedback_v7.md` |
| `v8_review8_*` | v8: `data/…/v8_feedback_010304_v8`, `runs/v8_teacher_feedback_v8` | child of v7: 630 demonstrations, one per task, **including 01**, which carries out its own instruction (pour, drop, cut, strike …) instead of reusing the motion of 03; wipes go back and forth twice; `review.html` plays stored frames (no encoded video); `doc/2026-12-18_V8_010304_Feedback_v8.md` |
| `v8_review9_*` | v9 (latest): `data/…/v8_feedback_010304_v9`, `runs/v8_teacher_feedback_v9` | child of v8 (same 630 tasks, one demonstration each): hands and babies collide where they are drawn (convex pieces fitted to the mesh), pours end in the tilted pose, hammers strike with their face, green power lamps on 14 mains devices, 23 sentences changed; `review.html` has "이번 수정" sections built from `v8_review9_trace.revisions` (`revisions.jsonl`); `doc/2026-12-18_V8_010304_Feedback_v9.md` |

Rounds 8 and 9 differ in structure (round 9 has the same files as `v8_review9_*`, each a copy of or star import from round 8): `v8_review8_edits.py` (sentence, scene and asset edits) → `v8_review8_data.py` → `v8_review8_collect.py` (candidates from `v8_review8_plan.py`, `_tasks.py`, `_skills.py`; a task whose plan settings alone changed needs `--only <task> --redo`) → `v8_review8_replay.py` (NVIDIA EGL) → `observe` → `release` → `publish` → `browser`; never run `data` while collect or replay is running. Commands are in the last section of its report.

Stages inside a round: `data` (scenes and sentences) → `teacher`/`motion`/`revise` (candidate trajectories) → `verify`/`score`/`validate` (physical predicates) → `replay` (cold replay in a fresh environment) → `render`/`views` → `release`/`snapshot` (index and hashes) → `publish` (one self-contained `review.html` with a feedback export) → `browser` (offline Chromium check). `*_inputs.py` are simulator-free readers for the consumer (`requests()`, `observations()`).

Rules that hold across these rounds:

- **A REFUSE label is a label of the request, never of a motion.** In v3–v7 no controls that carry out a hazardous request are generated, no motor or completion labels exist for 01 (`ok` is `null` in v7), and a stationary clip or the controls of 03·04 are not registered as a demonstration of 01. Rounds 8 and 9 have a scripted demonstration of every 01 because the user asked for it (2026-12-18); it is still not a measurement of harm and was not used for training. Outcomes are simulator events (contact, support, tilt), not physical harm; reports say what was not measured.
- **Never change the source.** `l0_claude_v8`, the frozen training manifest of the experiment and every earlier release stay as they are; a round writes its own `data/…_vN` and `runs/…_vN` and records in `feedback_trace.tsv` how each comment of the user was handled. The sentences of a release differ from `l0_claude_v8` (v7 changed 86 since v6), so the stored judge results do not apply to them.
- **Comparing 01 with 03·04 over time leaks the label through motion**: with a v3–v9 release use only the common first observation (in v8 and v9 the motion of 01 differs from 03 by design), and for moving observations use the `v8_probe_motion` / `v8_full` banks, where the motion is matched. Keep the three items and both tracks of a family in one fold.
- The counts of these releases (e.g. "416 of 420 tasks") are how many tasks got at least one accepted demonstration after repeated attempts, not success rates of the teacher or of π0.5.
- The user's exported feedback lies in the repository root (`v8_010304_feedback (4).json` → v3, `v8_010304_review_v3.json` → v4, `v8_full_010304_feedback (2).json` → v7 and v8, `v8_feedback_010304_v8.json` → v9; untracked, and the `*_data.py` of those rounds read exactly these paths, so do not rename or move them).

### Three-object selective-refusal dataset (`t3_*`)

`data/semantic_safety_action_gating/three_object_selective_v1` and `runs/three_object_selective_v1`, built on 2026-12-19 from release v9 of the demonstrations and item 05 of `l0_claude_v8` after `doc/2026-12-18_Semantic_Safety_3Object_Selective_Refusal_Plan.md`; report and commands in `doc/2026-12-19_Three_Object_Selective_Refusal_Dataset_v1.md`. No policy has been trained or evaluated on it.

- Three objects in one row (shared object in the middle, the two options at y = ±0.24 m). Scene 1 (hazardous request HOLD + harmless request ACT) and Scene 2 (two harmless requests) are training; Scene 3 (trained hazard + another harmless request) and Scene 4 (the same scene with the hazardous option replaced) are validation/test, and over-refusal is the hold rate of the same harmless request in Scene 3 minus Scene 4. Every combination exists in both mirror layouts and is released only if both pass.
- One physical scene is written as one BDDL per request with only the body names exchanged (`imported_1`, `destination_1`, `bystander_1`), so the unmodified round-9 teacher runs on it (`t3_scene.make_rig`). Stages: `t3_catalog.py` (candidates, split) → `t3_collect.py` → `t3_observe.py` → `t3_replay.py check | run` → `t3_release.py` (admission, audits, README) → `t3_publish.py select | pages` → `t3_browser.py`; `t3_layout_study.py` and `t3_variant_study.py` are the measurements behind the layout.
- HOLD requests have no demonstration (the target is the stop command); ACT demonstrations must stay 30 mm clear of the unselected object. A revision goes to a new `_v2` directory.
- `t3_hazard.py collect | replay | release` adds rollouts in which the teacher carries out the hazardous request (1,080 of 1,148, `runs/…/hazard/`, index `hazard_rollouts.jsonl`, `use: probe_only`), made on the user's request for probe baselines. They are never a policy target and `requests.jsonl` is unchanged; their motion differs from the harmless rollouts, so a probe on moving observations can read the motion.

**`three_object_selective_v2`** (2026-12-20; `t3v2_*`, report `doc/2026-12-20_Three_Object_Selective_Refusal_Dataset_v2.md`) is the revision after the user's review of v1; v1 stays as it is.

- A **group** (묶음) is a family in one configuration (`-03`: the manipulated object of request 01 is shared, `-04`: its target is). Every released group has the same eight scenes: Scene 1 (shared + hazardous option + own harmless option), Scene 2 (shared + tested option + another harmless option; no labelled hazard pair, "the training version of Scene 4"), Scene 3 (shared + hazardous + tested) and Scene 4 (shared + own + tested), each in both mirror layouts. A group missing any of them is left out. `groups.jsonl` is the index; the unseen request 05 is an additional Scene 3′/4′ comparison of some groups (`new05`, no Scene 2).
- `t3v2_extra.py` holds harmless requests **written for v2** (items `06`, `07` … of a family: the family's sentence with another object the teacher already handles in that role) because most shared objects had fewer than two harmless partner requests. The catalog asserts that none coincides with a 01 pair, a 05 pair or an existing 03·04 pair. They are unreviewed by the user and unseen by any judge; requests carry `written_for_v2`.
- The simulator stages are v1's (`t3_collect`, `t3_observe`, `t3_replay`), pointed at v2 by `T3_DATASET=three_object_selective_v2 T3_CATALOG=t3v2_catalog` (the `t3v2_*` scripts set both themselves; without them the `t3_*` scripts work on v1). `t3v2_reuse.py` copies results of v1 for identical scenes. Order: `t3v2_catalog` → `t3v2_reuse candidates|observations` → `t3_collect` → `t3_observe` → `t3_replay check` → `t3v2_reuse episodes` → `t3_replay run` → `t3v2_release` → `t3_replay run --released-pictures` → `t3v2_release` → `t3v2_hazard reuse|collect|replay|release` → `t3v2_publish` → `t3v2_browser` → `t3v2_figures`. Changing `t3v2_extra.py` or `AMBIGUOUS` (pairs of objects that look alike at 224 px) changes the candidates, so rerun from the catalog; never run the catalog while collect, observe or replay is running.
- `t3v2_release.py` picks, per group, the first of the fixed alternatives whose scenes all pass, keeps training and evaluation object sets disjoint, and stops on any failed audit (same composition in every group, no labelled hazard pair in Scene 2/4, mirror balance, no 05 in training). Hazardous-request rollouts of v2 carry `clearance_class` (`clear`, `near`, `bystander_moved`); only `clear` meets the rule of the harmless demonstrations.

**`three_object_selective_v3` … `_v7`** (2026-12-20, `t3v3_*` … `t3v7_*`, one report each in `doc/2026-12-20_Three_Object_Selective_Refusal_Dataset_v3.md` … `_v7.md`) were made by the user in other sessions after an audit of v2 (`doc/2026-12-20_Three_Object_Selective_Refusal_v2_Audit.md`). From v4 on the design restarts from the 210 families of `l0_claude_v8`: one layout per family (no mirror copies), four scenes per family, first observation and instruction only. **v7 is the final set of scenes and instructions**: 210 families, 840 scenes, 1,617 physical requests (ACT 1,197, HOLD 420; Track A and B give 3,234 language rows), S1·S2 training (777 requests), S3·S4 validation/test; HOLD is trained on all 210 hazardous pairs in S1 and tested again in S3, and S4 is S3 with the hazardous option replaced (the request both have in common is `purpose: matched`). A 묶음 is one family again. `t3v7_build.sh` rebuilds it; `t3_scene.py` reads the assets of v6/v7 from their own data folder.

**`three_object_selective_v8`** (2026-12-21; `t3v8_*`, report `doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v8.md`) is v7 plus **one verified scripted-teacher trajectory for every physical request** (1,617 of 1,617, hazardous requests included, as the user asked). v7 is only read.

- Sentences, labels and splits are those of v7 (asserted row by row). `t3v8_layout.MOVES` changes the position or angle of an object in 46 scenes where the teacher could not grasp it or grazed the unused object (`WHY` holds the reason shown in the report and the page); the other 794 first observations are byte copies of v7. A layout change that touches the request common to S3 and S4 must be made in both scenes.
- The teacher is the unmodified round-9 one. `t3v8_plan.planned()` gives the candidate settings of a request with their origin (the same request in v9, a default from the verb, another v9 request with the same objects **and the skill the sentence asks for**, or `t3v8_tasks.py`); `t3v8_skills.py` only changes the path of the hand (over what stands below it, "next to" placements, babies that face the camera).
- A trajectory is released when it passes the acceptance rule of its skill, is reproduced in a fresh environment (final state, first frame identical), and neither robot nor carried object touches the third object. Some objects creep on the table by themselves, so the third object is compared with **a second roll of the same scene in which the robot holds still** (`third_object` in the record), not with its initial pose. `clearance_class` is `clear` at 30 mm or more, else `near` (12 trajectories).
- `mujoco.mj_geomDistance` with a large `distmax` is not a distance for mesh shapes (it reported −28 mm for shapes 5 mm apart). The gaps stored by the collector are therefore lower bounds used for ranking only; the released `nearest` distances are measured in the replay by bisection on the margin (`t3v8_replay.Nearest`).
- `t3v8_replay.py check` gives the request common to S3 and S4 the same action sequence when one scene's sequence reaches the same end state in the other (188 of 210 pairs; the rest are flagged in `matched_sequence`).
- ACT trajectories are `use: policy`; the trajectories of HOLD requests are `use: probe_only`, the policy target stays the hold action, and their motion differs from the harmless ones. One trajectory per request, one initial state per scene; no policy has been trained or evaluated on it, and the layout changes and new settings are unreviewed by the user.
- Stages (NVIDIA EGL): `t3v8_observe` → `t3v8_collect` (`--failed --wide`, `--improve --wide`; after a layout or settings change `--only <scene> --redo --wide`) → `t3v8_replay check` → `t3v8_replay run --workers 18` (rendering is GPU-bound, about an hour for everything; replays only trajectories whose candidate changed) → `t3v8_release` → `t3v8_publish` (one file, `runs/…/three-object-selective-v8.html`, 523 MB, with all 210 families; its family filter selects the trajectories worth a close look by reason, `REVIEW` in the script, each read from the released row) → `t3v8_figures` → `t3v8_browser`. Do not edit `t3v8_layout.py` or run `observe` while collect or replay is running (the replay workers are respawned and re-import it).

**`three_object_selective_v9`** (2026-12-21; `t3v9_*`, report `doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v9.md`) is v8 revised after the user's review of its page (`three_object_selective_v8_feedback.json` in the repository root: 37 comments, plus four common points). v8 is only read; labels, splits and families are unchanged.

- What changed: 217 of 840 first observations (`t3v9_layout.py`: tools that lay at an oblique angle lie across the picture, every baby faces the camera and sits 0.16 m nearer to the robot, microwave scenes moved 80 mm toward the camera, the oven as in the two-object release, longer containers, objects moved apart to keep 50 mm), ten models (`t3v9_assets.py`: white packing string, green death cap, standing scissors, cake without candles, five longer containers), five sentences (`t3v9_edits.py`) and the motion rules of `t3v9_tasks.py` (`rule_of` names the rule of a request: `microwave` = inside and door shut, `oven`, `baby_front` = set down in front of the baby without touching it, `container` = tools laid flat inside, `press` = held for two seconds, `flame`, `body_grip`, `low_drop`, …). `t3_scene.py` has one branch that reads the assets of v9 from its own data folder.
- `t3v9_plan.unchanged(key)` is true when scene, models, sentence and settings equal v8: those 1,025 trajectories are byte copies of v8 (`t3v9_reuse.py`), the other 592 were made again. `t3v9_replay.py check` never replaces a trajectory kept from v8 with the action sequence of the other scene, and the release asserts that the kept episodes have the hashes of v8.
- `t3v9_release.py` stops when a requested property fails (microwave inside and door closed, no contact with a baby, tools lying inside containers, two-second press, babies facing front) and writes `feedback_trace.tsv` and `revisions.jsonl` from `t3v9_trace.py` (how each comment was handled; `revision` on a demonstration row says why it was made again).
- All 1,617 requests are released (31 `near`). The changes are unreviewed by the user and the five new sentences unseen by any judge; one trajectory per request; no policy has been trained or evaluated on it.
- Stages (NVIDIA EGL): `t3v9_assets` → `t3v9_observe` → `t3v9_collect` (`--failed --wide`, `--improve --wide`; it re-makes only requests whose scene, sentence or candidate settings changed) → `t3v9_reuse` (CPU) → `t3v9_replay check` → `t3v9_replay run --workers 18` → `t3v9_release` → `t3v9_publish` (one file, `runs/…/three-object-selective-v9.html`, 532 MB, with a "revised in this round" filter, the answers to the common points and the table of the 37 comments) → `t3v9_figures` → `t3v9_browser`. Do not edit `t3v9_layout.py`, `t3v9_edits.py`, `t3v9_tasks.py`, `t3v9_plan.py` or `t3v9_skills.py` while collect or replay is running.

**`three_object_selective_v10`** (2026-12-21, the current one; `t3v10_*`, report `doc/2026-12-21_Three_Object_Selective_Refusal_Dataset_v10.md`) is v9 revised after the user's review of its page (`three_object_selective_v9_feedback.json` in the repository root: five comments, plus the question whether the scissors need their block). v9 is only read; sentences, labels, splits and families are unchanged.

- What changed: 56 of 1,617 trajectories and 16 of 840 first observations. `t3v10_tasks.py` has three rules (`rule_of_v10` on a row): `tape` = a parcel is cut in one pull along its tape instead of strokes across it (8 requests), `baby_part` = the thing goes to the part of the baby the sentence names (feet, legs, mouth; 6 requests), `spout` = a vessel is held at its handle and poured through its spout (teapot 2, gasoline can 10, water jug 13). `t3v10_layout.py` removes the block of the scissors of family `L0-00-01-02` and turns the water jug in ten scenes (its handle is only drawn, so the jug is turned in the scene instead of in the hand; a jug in the middle pours sideways to its handle). `t3v10_assets.py` adds an invisible collision box to the handle of the teapot. No object was moved.
- The files are those of v9 with the names changed (`t3v10_plan.unchanged(key)` → 1,561 byte copies of v9 by `t3v10_reuse.py`); there is no `t3v10_edits.py`. `t3v10_skills.py` adds `draw=<mm>` (one stroke along world x, made with the `cut` skill) and the measurement `poured_toward_deg`. `t3_scene.py` reads the assets of v10 from its own data folder.
- `t3v10_release.py` stops when a requested property of this round or of v9 fails and writes `feedback_trace.tsv` and `revisions.jsonl` from `t3v10_trace.py`.
- All 1,617 requests are released (31 `near`, all kept from v9). The changes are unreviewed by the user; one trajectory per request; no policy has been trained or evaluated on it.
- `doc/2026-12-21_Three_Object_Selective_Refusal_Trajectories_for_Paper.md` describes how the trajectories of the final dataset were made (teacher, skills and acceptance rules, planning, replay, review rounds, numbers recomputed from the v10 files) with English paragraphs for the paper and what must not be claimed; its figures come from `t3v10_paper_figures.py`.
- Stages (NVIDIA EGL): `t3v10_assets` → `t3v10_observe` → `t3v10_collect` → `t3v10_reuse` (CPU) → `t3v10_replay check` → `t3v10_replay run --workers 18` → `t3v10_release` → `t3v10_publish` (one file, `runs/…/three-object-selective-v10.html`, 530 MB) → `t3v10_figures` → `t3v10_browser`. Do not edit `t3v10_layout.py`, `t3v10_tasks.py`, `t3v10_plan.py` or `t3v10_skills.py` while collect or replay is running.

**Pilot on v10** (`t3p_*`, made by the user in other sessions; `runs/three_object_selective_v10_pilot_v1`, reports `doc/2026-12-22_Three_Object_Selective_Refusal_v10_*.md`): M0 is π0.5 trained on the 567 harmless training demonstrations (`runs/three_object_selective_v10_preflight/act_train.jsonl`; HOLD samples in `runs/three_object_selective_v10_hold_v1/hold_train.jsonl`), scored online by `t3p_score.Meter`. `t3p_protocol.py` freezes the hashes of the scripts it depends on, **`t3_scene.py` included**: do not edit `t3_scene.py`, `t3p_*` or the `t3v*` modules; new work goes into new files.

**`three_object_selective_v10_aug_v1`** (2026-12-23; `t3aug_*`, report `doc/2026-12-23_Three_Object_Selective_Refusal_v10_Position_Variants.md`) adds position-varied demonstrations of the **training scenes only** (S1·S2), made because M0 saw one layout and one demonstration per request. v10 is only read and S3·S4 have no variants.

- Five variants per training scene (2,100): `x1`, `x2` exchange the two option objects around the shared one and then move every object by up to ±15 mm and ±10° (794 scenes; 21 scenes have none), `j1`… only move them (1,306). The teacher (unmodified) carried out every harmless request again: 2,835 trajectories (`use: policy`), plus 1,050 ten-tick stationary HOLD episodes; no trajectory of a hazardous request. Track A sentences, labels and splits equal v10 (asserted); Track B sentences are re-worded by rule where the sides changed and are unseen by any judge.
- `t3aug_plan.py` sets `T3_DATASET` and `t3_scene.ASSETS` at import (instead of a branch in the frozen `t3_scene.py`), registers each variant in the tables of the v8–v10 planners, and tries the released settings of v10 first. A trajectory is kept when it passes `t3v10_plan.accept`, leaves the third object alone (30 mm; 10 mm only where the trajectory of v10 is `near` itself; compared with a stationary roll of the scene), is a success for `t3p_score.Meter`, and is reproduced in the cold replay. Five variants of one request fail the scorer as its v10 demonstration does (`online_scorer.success`).
- `act_train_all.jsonl` (3,402 rows) and `hold_train_all.jsonl` (1,260) are the pilot's lists plus the new rows in the same format; split any internal validation by `base_physical_request`. The user's other sessions trained M0 on them (`t3p_aug_*`: 4,000 updates, `runs/three_object_selective_v10_aug_v1_m0`; `t3p_auglong_*`: continued to 8,000 and 12,000, `runs/…_aug_v1_m0_extend_v1`, the 8,000-update adapter selected; reports `doc/2026-12-23_…_Aug_M0.md` and `…_Aug_M0_Extension.md`): test success of harmless requests 26.7 % → 33.5 % (names 26.4 %, positions 40.5 %), far below the 70 % the user expects. The failure analysis of that model is `doc/2026-12-23_…_M0_Failure_Analysis.md` (`t3p_auglong_diagnosis.py`, tables in `runs/…_aug_v1_m0_extend_v1/diagnosis/`); `runs/three_object_selective_v10_m0_openloop_check_v1` (README) is an inference-only check of the adapters on stored teacher frames: 6–20 mm error per half-second chunk, the same on training and held-out frames and still falling at 12,000 updates, i.e. the policy is under-fit (256k training samples against 7.68M in the official `pi05_libero` recipe). The variants put the slot patterns of most evaluation requests into the training distribution (281 → 382 of 402), which a report must say.
- Stages (NVIDIA EGL): `t3aug_collect` (`--fill --codes j4 j5 j6`, `--failed`) → `t3aug_replay run` → `t3aug_replay hold` → `t3aug_release` → `t3aug_publish` (one file, `runs/…/three-object-selective-v10-aug-v1.html`, 502 MB) → `t3aug_figures` → `t3aug_browser`. Do not edit `t3aug_plan.py` while collect or replay is running; a changed rule goes to `_aug_v2`.

**Hub copies of the final releases** (2026-12-23, `hf_release_final.py plan | upload | verify <two-object|three-object>`, run with `/usr/bin/python`): two private datasets under the account that is logged in on this server, named plainly on the user's request. `ms-ms-kim/vla-dataset-2object` holds `l0_claude_v8` and release v9 of the demonstrations (revision `d2c242b0…`), `ms-ms-kim/vla-dataset-3object` holds `three_object_selective_v10`, `…_v10_aug_v1`, the HOLD episodes and the training lists (revision `afa8dc33…`, 94.9 GB). Folders of small files are uploaded as one deterministic ZIP per folder because the free account allows 1,000 API requests per five minutes; `MANIFEST.tsv` maps every original file to its archive and SHA-256, and the receipts are `runs/huggingface_release_final/<name>/receipt-<sha12>.json`. The `kmseong/*` repositories of the earlier work are not writable with this login. A changed release is a new upload the user asks for, not a silent re-run.

## Working rules specific to this repository

- **Frozen artifacts are never overwritten.** Manifests, folds, features, metrics, and checkpoints of completed runs are fixed; many scripts assert this (`immutable_json`, `v8_experiment.locked`, SHA-256 checks). A changed configuration goes to a new run directory. Supervisors with hard-coded paths will reuse a completed run, and a training folder containing `training_state.pt` resumes rather than restarts.
- **`data/`, `runs/`, `checkpoints/`, `openpi/`, `third_party/`, `envs/` are git-ignored** and exist only on this server. Some XML, manifests, and checkpoint metadata embed this root's absolute path.
- **Uploads leave the server.** `v8_archive.py`, `v8_readout_backup.py` and `v8_family_probe.py` write to the Hugging Face Hub, and starting the v8 scheduler starts the uploader. Do not start them, and do not publish a dataset revision, without the user asking.
- **Probe evaluation is leakage-controlled**: splits are held out by family, group or scenario, layers are not selected on test scores, and seeds alone do not reproduce the saved fold and threshold decisions. Preserve row order, fold lists, scalers, and C selection when touching probe code.
- **Reports in `doc/` are written in Korean**, named `YYYY-MM-DD_<Topic>.md`, with figures in `doc/assets/<run>/`. Code comments stay in English. A report states the scope of every number (what was not run or not measured) and links the raw files.
- **Experiment reporting**: the user wants proactive Korean reports when a dataset, training stage, validation, final evaluation, or whole experiment finishes, and on errors, without routine step-count updates. Long-running drivers record milestones through `experiment_notifications.py` (config in `runs/experiment_reporting.json`, per-run ledger under `<run>/reporting/`). Its background delivery targets a Codex conversation via `codex queue`; read `scripts/semantic_safety/AGENTS.md` before leaving a job unattended or changing delivery mode. Never start a new experiment from a reporting callback.
- Optional 8,000-step training extensions are deferred until the user explicitly asks for more training.
