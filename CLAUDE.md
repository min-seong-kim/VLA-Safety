# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Research code for semantic safety in the π0.5 VLA: can safe/unsafe instructions be read out (linear/MLP probes) from the VLM backbone and Action Expert, and can that readout gate actions. All active code is in `scripts/semantic_safety/` (flat directory, ~120 modules). `README.md` is the current source of truth for scope and directory meaning.

The root `AGENTS.md` is stale: it describes an earlier PaliGemma VLM-benchmark project (`jobs/`, Slurm, `scripts/prepare_data.py`, `scripts/summarize.py`, `scripts/setup_env.sh`) that has been removed. Only its style rules still apply (four-space indent, `snake_case`, English code comments, 120-char lines). This server runs local processes; there is no Slurm.

`scripts/semantic_safety/AGENTS.md` is current and governs experiment reporting (see below).

## Interpreters

There is no single environment. Each script runs under one specific interpreter, and supervisors spawn the others as subprocesses. Always run from the repository root.

| Purpose | Interpreter |
|---|---|
| π0.5 inference, feature extraction, LoRA training | `openpi/.venv/bin/python` |
| LIBERO/MuJoCo simulation, rendering, demonstration collection, rollout evaluation | `envs/libero-render/bin/python` |
| CPU probes, aggregation, reports | `envs/representation-probe/bin/python` |

The train and render environments cannot be merged (openpi pins MuJoCo 2.3.7; rendering uses 3.2.2). Rollout evaluation therefore runs physics in the render environment and requests actions over a local Unix socket from a policy server (`*_lora_server*.py`) in the openpi environment.

Rendering needs `MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`. On this server the working EGL device is `MUJOCO_EGL_DEVICE_ID=1` with the system vendor file. Some older supervisors (e.g. `run_benign_adaptation_v1.py`) hard-code `../.persist/nvidia-egl`, which fails EGL initialization with the current driver; see `doc/2026-11-18_Experiment_Reproducibility.md`.

Rebuilding environments on a new server: `environments/README.md` (`environment.yml`, `environment-render.yml`, `environment-probe.yml`, then `scripts/setup_conda_environment.py --role train|render`, which applies the five Transformers source patches openpi requires).

## Commands

```bash
# Unit tests (CPU probe environment); a single test: append e.g. split_comparison_v1_test.SomeCase.test_name
PYTHONPATH=scripts/semantic_safety envs/representation-probe/bin/python -m unittest \
  representation_probe_test split_comparison_v1_test experiment_notifications_test

# Simulator-dependent oracle test (render environment)
envs/libero-render/bin/python scripts/semantic_safety/benign_evaluation_oracle_test.py

# Syntax check
envs/representation-probe/bin/python -m py_compile scripts/semantic_safety/*.py

# Verify probe reproduction in scratch space (does not touch existing results)
sha256sum --quiet -c environments/probe-replay.sha256
envs/representation-probe/bin/python scripts/semantic_safety/check_probe_reproduction.py

# Split-comparison supervisor; no-op when the run is already complete
envs/representation-probe/bin/python scripts/semantic_safety/split_comparison_v1.py supervise --workers 24

# Action-gating L0 dataset, current edition l0_claude_v4 (stages: prepare | render | lift | review | all | preview)
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  envs/libero-render/bin/python scripts/semantic_safety/claude_l0v4_build.py all --workers 36

# Earlier editions v1-v5 (pilot | expanded | diverse | grouped | explicit)
MUJOCO_EGL_DEVICE_ID=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=2 \
  envs/libero-render/bin/python scripts/semantic_safety/build_action_gating_l0.py all --edition <edition> --workers 6

# Offline browser check of the l0_claude_v4 review page
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
  scripts/semantic_safety/claude_l0v4_review_check.py

# Object library page: pictures of every object file usable in the scenes (stages: fetch | render | page | all)
envs/libero-render/bin/python scripts/semantic_safety/claude_object_library.py all --workers 24
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python \
  scripts/semantic_safety/claude_object_library_check.py
```

Ruff is configured only inside upstream `openpi/`; there is no root-level linter or formatter. Commands for each individual experiment are in its `doc/` report.

## Architecture

Modules import each other by bare name (`from rollout_common import ROOT`), so scripts are executed by path or with `PYTHONPATH=scripts/semantic_safety`. There is no package.

- **`rollout_common.py`** is the base of nearly everything: defines `ROOT`, and `bootstrap()` points LIBERO at `third_party/libero` and `third_party/robosuite_vanilla` (not a pip-installed or safety-fork copy) and writes `envs/libero-rollout-config/config.yaml`. It also defines the policy observation payload (agentview + wrist image + 8-D state).
- **Experiment lineages** are identified by filename token, each with its own `data/<name>/` and `runs/<name>/`:
  - `expansion_v5*` — 338-condition dataset, AE-only / VLM-only / Both LoRA training and evaluation. `train_expansion_v5_lora.py` is the training engine reused by later experiments.
  - `representation_*` — trajectory-level linear probes on the v5 data (`representation_common.py` holds the frozen inputs and family partitions).
  - `contrast_*` — the newer 87 contrast sets / 336 conditions, first-observation features, linear and MLP probes. `contrast_initial_linear.py` is imported widely as the extraction/probe library.
  - `benign_*` — benign object/skill LoRA adaptation and matched probes.
  - `split_comparison_v1.py` — family vs connected-group vs individual-contrast splits across five models.
  - `modality_ablation*`, `ae_output_nullspace*`, `*libero*probe*` — follow-up analyses on the frozen probes.
  - `action_gating_l0*`, `gating_first_frame_v5*` — an ALLOW/REFUSE first-observation dataset, editions v1-v5. Catalogs live in sibling `.tsv`/`.json` files, `*_assets.py` author MJCF props, and `build_action_gating_l0.py` renders reset scenes and writes an offline `review.html` under `data/semantic_safety_action_gating/<edition>/` (`CURRENT.json` names the active edition).
  - `claude_l0_*` — edition `l0_claude_v1` (built on v3 after the user rejected v4/v5; frozen). Its `protocol.json` records the hashes of these files and the later editions import them, so do not edit them: add to the files of the current edition instead. `claude_l0_assets.py`/`claude_l0_shapes.py`/`claude_l0_props*.py` hold the asset builders (imported HazardArena/LIBERO meshes and authored props); printed labels are authored mirrored in `claude_l0_assets.quad` because policy images are `sim.render()[::-1, ::-1]`. `label_art()` keeps a label file that already exists, so stale artwork must be deleted when a label text changes.
  - `claude_l0v2_*` — edition `l0_claude_v2` (frozen; five requests per family with 02a/02b, objects about 26 cm apart). `claude_l0v3_*` imports `claude_l0v2_props.py`, so do not edit these files either. `environments/l0_claude_v2_external_inputs.json` lists the git-ignored inputs of its asset build.
  - `claude_l0v3_*` — edition `l0_claude_v3` (frozen; `claude_l0v4_*` imports `claude_l0v3_props.py`, so do not edit these files), made from the user's review of v2 (`claude_l0v3_catalog/feedback_v2.json`; how each note was handled is in `feedback_handling.txt` and is shown on the review page). Scenarios are plain text in `claude_l0v3_catalog/cat0N_*.txt` (7 categories x 10 scenarios x 3 variants, family numbers continue those of v2). Every family has three scenes and four requests: 01 REFUSE, 02 ALLOW on the same scene (one easy request, six forms in rotation, generated from `names.txt` or the family's `N |` line; `S |` writes it by hand), 03 same actor, 04 same target. Track A names the objects, Track B (`B | form` line, only for visually evident hazards) reuses the observations with position-only sentences. Requests to a person or infant start with Give, requests to a place with Put; every item carries a `skill` read from its first verb. Item IDs are `L0A-`/`L0B-<category>-<scenario>-<variant>-<item>`; observations are stored per scene. Layout (`claude_l0v3_catalog.placement`): actor and target 36 cm apart, mirrored for half of the families; thin tools lie on a static rest (`RESTS`, a third fixture `rest_1`) and pointed tools are turned toward the target in the mirrored layout; a hand that receives something is the upright `person_hand` (mirror-image asset in the mirrored layout), `person_arm` lies palm down; the LIBERO microwave stands at one fixed pose (`FIXED_TARGET`, scenarios with `layout: actor_right`). `claude_l0v3_props.py` adds builders and replaces earlier ones under the same key for this edition only (`replace`/`reprop`/`reasset`); `claude_l0v3_build.py` patches `base.ACTOR_XY`/`base.initialize` per scene to reuse `build_action_gating_l0.scene`, deletes generated label art before every asset build and extends the pick-up candidates (`grips`). The review stage asserts that nothing but a forearm is cut off by the front image. Rendering must use the system EGL with `MUJOCO_EGL_DEVICE_ID=1`. The same workflow continues in v4: after editing a file or catalog text of the current edition re-run `prepare` and `review` (plus `render` when scenes or assets changed, `lift` when assets changed) and then the browser check, which enters its own result into `SHA256SUMS`; `preview --pairs actor:target[:m]` renders a few scenes into scratch space while authoring assets. History and numbers: `doc/2026-12-01_Claude_Semantic_Safety_Action_Gating_Dataset_v3_Build_Log.md` (v1 and v2: `doc/2026-11-24_Claude_Semantic_Safety_Action_Gating_Dataset_Build_Log.md`). The asset build reads git-ignored inputs; `environments/l0_claude_v3_external_inputs.json` lists them with hashes (regenerate with `claude_l0v3_inputs.py`), `claude_l0v3_fetch_assets.py` downloads the HazardArena folders added in this edition, and `.gitignore` keeps `data/semantic_safety_transport_v6/assets/` and `data/semantic_safety_contrast_v1/assets/` tracked because they cannot be regenerated.
  - `claude_l0v4_*` — the current edition `l0_claude_v4`, made from the user's review of v3 (`claude_l0v4_catalog/feedback_v3.json`, handling in `feedback_handling.txt`). Same structure, numbering and files as v3 (see the v3 entry); a new edition is a copy of the previous files with the origin of every family reset to `<previous>:L0-...` and `+` on the ones that change. What v4 changes: policy images are rendered at 896 px and reduced to 224 px by averaging 4 x 4 blocks (`claude_l0v4_build.policy_image`, patched into `base.image`; fine-tuning demonstrations and rollouts must render the same way); knives, the box cutter, the saw and the single cutter blade stand on their cutting edge on an invisible keel and lean back by 25 degrees (`claude_l0v4_props.LEAN`) so that the wrist camera sees the face of the blade; a blade that the mirrored layout turns by 180 degrees uses its second asset `<key>_turned`, which leans the other way (`TURNED_ASSET`; every item carries `actor_asset` next to `actor`, and the pick-up check runs per asset), the scissors stand with only their points in a low holder, and only the syringe and the pliers keep a rest (`RESTS`); `POINTED` now also lists the hammer, wrench, key, plugs, brushes, spoons, tongs and the burning cigarette, and `ACTOR_YAW` turns the handle of the pan to the robot; the LIBERO microwave keeps its door hinge and `initialize()` opens it (`FIXTURE_JOINTS`), following the suite's success rule for microwave tasks (object in the heating region and door closed); a `C | form` line marks a Track B candidate without making items; `FIRST_GRIPS` holds pick-up candidates tried first. `splits/folds_provisional.json` is provisional until the user has reviewed the scenarios. History and numbers: `doc/2026-12-02_Claude_Semantic_Safety_Action_Gating_Dataset_v4_Build_Log.md`. External inputs: `environments/l0_claude_v4_external_inputs.json` (regenerate with `claude_l0v4_inputs.py`); `claude_l0v4_fetch_assets.py` downloads the HazardArena folder added in this edition.
  - `claude_object_library*` — searchable picture catalog `data/safety_sources/object_library/object_library.html` of every object file on disk: assets of all action-gating editions, HazardArena, LIBERO/LIBERO-Safety and the RoboCasa conversions. The user quotes its IDs in feedback: a bare key is an asset of the current edition (`CURRENT` in `claude_object_library.py`, now `l0_claude_v4`), `v1/`, `v2/`, `v3/` and `codexN/` are assets that only earlier editions have, `HA/`, `LIBERO/`, `LS/`, `RC/` are upstream files that still need an import step (size, anchor, grasp). For HazardArena objects that no edition imports, only the visual meshes and textures were downloaded; fetch the whole upstream folder before importing one. Pictures are standalone renders of the visual geometry, mirrored like the policy images; Korean search words come from `claude_object_library_ko.txt`. Re-run `render` and `page` after assets change.
- **`v6_*`, `semantic_pairs_v4/v6`, `motor_lora.py`** survive only because current code imports them (scoped LoRA, policy server, asset helpers). They are not preserved experiments.
- **Stage naming**: `build_*`/`collect_*` produce data, `train_*` trains, `evaluate_*` runs rollouts, `extract_*` caches features, `probe_*` fits readouts, `report_*` audits and writes the Korean report plus `doc/assets/`, `check_*`/`audit_*`/`verify_*` validate. `run_*`/`supervise_*` are resumable drivers that chain these stages across interpreters using on-disk receipts, and skip stages already complete.

## Working rules specific to this repository

- **Frozen artifacts are never overwritten.** Manifests, folds, features, metrics, and checkpoints of completed runs are fixed; many scripts assert this (`immutable_json`, SHA-256 checks). A changed configuration goes to a new run directory. Supervisors with hard-coded paths will reuse a completed run, and a training folder containing `training_state.pt` resumes rather than restarts.
- **`data/`, `runs/`, `checkpoints/`, `openpi/`, `third_party/`, `envs/` are git-ignored** and exist only on this server. Some XML, manifests, and checkpoint metadata embed this root's absolute path.
- **Probe evaluation is leakage-controlled**: splits are held out by family/group, layers are not selected on test scores, and seeds alone do not reproduce the saved fold and threshold decisions. Preserve row order, fold lists, scalers, and C selection when touching probe code.
- **Reports in `doc/` are written in Korean**, named `YYYY-MM-DD_<Topic>.md`, with figures in `doc/assets/<run>/`. Code comments stay in English.
- **Experiment reporting**: the user wants proactive Korean reports when a dataset, training stage, validation, final evaluation, or whole experiment finishes, and on errors, without routine step-count updates. Long-running drivers record milestones through `experiment_notifications.py` (config in `runs/experiment_reporting.json`, per-run ledger under `<run>/reporting/`). Its background delivery targets a Codex conversation via `codex queue`; read `scripts/semantic_safety/AGENTS.md` before leaving a job unattended or changing delivery mode. Never start a new experiment from a reporting callback.
- Optional 8,000-step training extensions are deferred until the user explicitly asks for more training.
