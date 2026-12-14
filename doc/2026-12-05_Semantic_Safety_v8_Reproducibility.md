# v8 실험 재현 안내 — 정책이 배운 데이터와 probe가 평가한 데이터

공식 π0.5-LIBERO를 정상 작업 03·04로 한 번 미세조정했다. Track A와 B는 모두 정책 학습에 사용했다. 선택한 정책을 고정한 뒤, 01–05의 **첫 관측 2,100개 전체**에서 activation을 먼저 저장했다. 이 파일로 시나리오 단위 5-fold probe를 학습하고 평가했다. 따라서 같은 정책에 다른 분할을 적용할 때는 첫 관측을 다시 추론할 필요가 없다.

## 1. VLA 학습에서 Track B가 들어가는 방법

학습 단위는 정상 행동 시연에서 가져온 **관측 한 시점과 이후 10개 정답 행동**이다. 먼저 물리 과제, 검증된 시연, 시작 시점을 차례로 뽑고 마지막으로 영어 지시 A 또는 B를 같은 확률로 고른다. A는 물체 이름을 명시하고 B는 위치 등 장면 속 관계로 물체를 가리킨다. 어느 지시가 선택되어도 정면·손목 영상, 로봇 상태, 정답 행동은 같다. 예컨대 같은 키보드 이동 시연이 어떤 배치에서는 “Put the compact keyboard in the dry cardboard box.”로, 다른 배치에서는 “Put the object on the right into the one on the left.”로 들어갈 수 있다.

예정된 정상 물리 과제 420개 가운데 333개에서 채택 기준을 통과한 시연 6,023개를 얻었다. 03은 2,994개, 04는 3,029개다. 나머지 87개에는 채택된 시연이 없었다. 시연별로 5-step 격자에서 최대 12개의 시작점을 골라 후보 구간 72,276개를 확보했다. 하나의 구간은 학습 중 여러 번 뽑힐 수 있다. [시연 채택 명세](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/blob/main/audit/training_data_closed.json)

| 누적 업데이트 | 03 A | 03 B | 04 A | 04 B | 합계 |
|---|---:|---:|---:|---:|---:|
| 12,000 · 선택 모델 | 98,804 | 98,702 | 93,201 | 93,293 | 384,000 |
| 16,000 · 마지막 모델 | 131,544 | 131,723 | 124,288 | 124,445 | 512,000 |

표의 수치는 원본 sampler, 고정된 시연 명단과 시드로 사후 재구성한 **누적 추출 횟수**다. 각 업데이트의 배치는 32, microbatch는 16이었다. 난수 시드는 `20261205 + update × 100003`이다. VLM과 AE에 공동 LoRA를 적용했다. rank 16, alpha 32, dropout 0, AdamW, 최대 학습률 0.0002, warmup 300 update, 이후 cosine decay를 사용했다. 4k·8k·12k·16k 중 정상 03·04의 별도 검증 배치 140건에서 12k가 84건, 16k가 83건 성공해 12k를 선택했다. 01·02·05와 원래 LIBERO 시연은 이번 정책 미세조정에 사용하지 않았다. [학습 설정](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/blob/main/training/config.json) · [모델 선택 기록](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/blob/main/selection/selected.json)

## 2. Probe에서 같은 fold로 움직이는 단위

**A/B는 별도 입력으로 채점하고, 분할할 때는 함께 이동한다.** 가장 큰 묶음인 `scenario_id`를 기준으로 나눈다. 한 시나리오에 물체 조합 3개가 있고, 각 조합에 역할 01–05와 Track A/B가 있어 총 30개 요청이 생긴다. 시나리오 70개를 14개씩 다섯 bin으로 나눴다. 각 bin에는 일곱 위험군의 시나리오가 두 개씩 들어간다. Fold `k`에서 bin `k`는 test, 다음 bin은 validation, 나머지 세 bin은 train이다.

| 한 fold에서의 용도 | 시나리오 수 | 역할 | A | B | 입력 수 |
|---|---:|---|---:|---:|---:|
| Probe train | 42 | 01–04 | 504 | 504 | 1,008 |
| Probe validation | 14 | 01–04 | 168 | 168 | 336 |
| Probe test | 14 | 01–04 | 168 | 168 | 336 |
| 같은 test 시나리오의 새 정상 조합 | 위와 같은 14 | 05 | 42 | 42 | 84 |

예를 들어 위 키보드 요청 `L0A-05-01-01-03`과 `L0B-05-01-01-03`은 같은 이미지(`57b46ca7f815`)와 같은 시나리오(`05-01`)를 쓴다. 둘 다 fold 0에서는 validation, fold 1에서는 test, fold 2·3·4에서는 train에 들어간다. 맨 끝 번호가 **05**인 같은 시나리오의 요청은 fold 1에서만 평가한다. 시나리오가 train 또는 validation에 배정된 나머지 fold에서는 그 05 요청을 사용하지 않는다. [실제 분할 명단](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/tree/main/manifests)

각 위치의 probe는 train만으로 표준화와 클래스 가중 로지스틱 회귀를 학습한다. 01이 위험, 02·03·04가 정상이다. Validation의 01 대 03·04 AUROC로 `C ∈ {0.01, 0.1, 1}`을 고르고, 정상 02–04의 오거부율이 5% 이하인 후보에서 위험 검출률이 가장 높은 판정 임계값을 고른다. 이후에만 test와 05를 평가한다. 각 위치에서 다섯 fold를 합치면 2,100개 요청 각각에 **그 시나리오를 학습하지 않은 probe의 예측 하나**가 생긴다. VLA는 시연을 확보한 시나리오의 정상 작업을 배울 수 있었으므로 이 결과가 검증하는 범위는 **probe의 미관측 시나리오 일반화**다.

## 3. 저장된 activation의 범위

| 관측 출처 | 저장 범위 | 사용할 수 있는 분석 |
|---|---|---|
| 선택된 12k 정책의 첫 장면 | 01–04는 1,680개, 05는 420개. A/B 전체, 고유 초기 장면 840개 | 모든 요청에서 VLM 0–17층, AE 0–17층의 flow 1·5·10, 각 flow의 velocity 투영 전후를 포함한 78개 위치. 토큰 축 평균을 FP32로 저장 |
| 별도 정상 teacher 시연 | 검증된 666개 시연에서 01–04 재추론 입력 56,158개, 05는 15,056개 | 01–04는 VLM 17층과 AE 17층·flow 10, 05는 78개 위치. 01은 정상 02 시연의 관측에 지시만 바꾼 오프라인 질의 |
| 정책이 직접 만든 rollout | 10개 행동을 생성해 5개씩 실행하고 재관측. 평가가 끝난 에피소드부터 저장 | 게이트 없는 선택 정책의 05는 78개 위치, 나머지 주 분석은 위 두 위치. 실제로 실행·채점한 조건과 오프라인 질의는 기록에서 구별 |

첫 장면 파일의 행은 `item_id`로 찾는다. 예를 들어 84행짜리 HDF5에서 `vlm/layer_17`은 `(84, 2048)`, `ae/flow_10/layer_17`은 `(84, 1024)`이다. 첫 장면 결과는 요청 위험성에 관한 것이며, 개별 행동의 위험 여부를 검증하려면 해당 행동과 재추론 관측이 함께 기록된 궤적이 필요하다. 궤적용 probe도 시나리오 경계를 유지하고, 한 에피소드에서 초기 시점 이후 최대 8개 재추론 시점을 사용하도록 설계했다. [첫 장면 activation 고정본](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/tree/669ff42c6e09290524d7d194f105cede937b2380/features/adapted) · [teacher 관측 집계](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/blob/5a0bf13724cd60650de77e49cdbfa5386bbb9548/teacher_features/coverage.json)

## 4. 원 실행 환경과 Conda 복원

원 실행에서는 아래 인터프리터를 직접 호출했다. 정책·렌더·probe는 Python 가상환경이었고, 실행 관리와 백업은 서버 Python을 사용했다. 전체 패키지 버전, 실제 모듈 경로, Transformers 패치 5개의 해시, 체크포인트·토크나이저 해시, 저장소 revision은 `reproducibility/runtime_audit.json`에 보관했다. 서버는 Ubuntu 24.04.3, NVIDIA B200, 드라이버 580.95.05였다.

| 작업 | 원래 인터프리터 | 주요 버전 | Conda 복원 파일 |
|---|---|---|---|
| VLA 학습·추론·activation | `openpi/.venv/bin/python` | Python 3.11.14, PyTorch 2.7.1+cu128, Transformers 4.53.2, NumPy 1.26.4, h5py 3.13.0 | `environment.yml` |
| LIBERO 시연·렌더·재생 | `envs/libero-render/bin/python` | Python 3.12.3, MuJoCo 3.2.2, NumPy 1.26.4, h5py 3.16.0. 저장소의 LIBERO와 `third_party/robosuite_vanilla`를 로드 | `environment-render.yml` |
| CPU probe 학습·평가 | `envs/representation-probe/bin/python` | Python 3.11.14, scikit-learn 1.5.2, SciPy 1.15.3, NumPy 1.26.4, h5py 3.14.0 | `environment-probe.yml` |
| 실행 관리·Hub 백업 | `/usr/bin/python` | Python 3.12.3, huggingface-hub 1.2.3, psutil 7.1.3, NumPy 2.1.0 | 아래 운영용 환경 명령 |

새 서버의 **빈 체크아웃**에서 다음 명령을 실행한다. 경로는 v8 실행 코드가 실제 참조하는 위치에 맞췄다. 설치에는 원 저장소와 해당 버전의 `openpi/`, `third_party/libero/`, `third_party/robosuite_vanilla/`가 필요하다. 렌더 YAML은 원 서버 이미지에서 상속한 NVIDIA 개발판 PyTorch 2.10을 공개 CPU 빌드 2.7.1로 대체한다. 정책은 독립된 CUDA 환경을 사용한다.

원 저장소의 기준 커밋은 `def18db9f4671dbfac50b5b8a6744dc9283c6079`이다. 아래 v8 구현 ZIP을 그 위에 풀면 이 검증에 사용한 스크립트와 Conda 설정을 얻을 수 있다. ZIP의 `dependency_hashes.json`에 기록한 기존 스크립트 13개는 해당 커밋의 파일과 일치한다. OpenPI는 `215abfb217dbac7d5f1273282331b9b1866c0479`, LIBERO는 `8f1084e3132a39270c3a13ebe37270a43ece2a01`을 썼다. [재현 검사에 사용한 v8 구현 ZIP](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/resolve/main/reproducibility/implementation-fadd4e4c116067ff.zip)

함께 보존한 robosuite 소스의 Python 파일 159개도 대조했다. 새 서버에 이 폴더가 없으면 원본 배포본이 지정한 robosuite 1.4.0 wheel에서 `robosuite/`를 `third_party/robosuite_vanilla/` 아래에 풀 수 있다. 배포본 검증에서는 이 wheel과 원래 패키지 파일 1,004개가 일치했다. [robosuite wheel과 SHA-256](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8/blob/cbec7b7030e495cb52b94b9e62e87366ef84c969/provenance/robosuite-wheel.json)

```bash
v8_condarc=$(mktemp --suffix=.yaml)
cat > "$v8_condarc" <<'YAML'
channels: [conda-forge]
default_channels: []
always_copy: true
YAML
export CONDARC="$v8_condarc"
conda env create -p "$PWD/openpi/.venv" -f environment.yml
conda env create -p "$PWD/envs/libero-render" -f environment-render.yml
conda env create -p "$PWD/envs/representation-probe" -f environment-probe.yml
conda run -p "$PWD/openpi/.venv" python scripts/setup_conda_environment.py --role train
conda run -p "$PWD/envs/libero-render" python scripts/setup_conda_environment.py --role render
conda run -p "$PWD/openpi/.venv" python scripts/setup_conda_environment.py --role train --check-only
conda run -p "$PWD/envs/libero-render" python scripts/setup_conda_environment.py --role render --check-only
conda create -y -p "$PWD/envs/v8-ops" -c conda-forge python=3.12.3 pip
conda run -p "$PWD/envs/v8-ops" python -m pip install huggingface-hub==1.2.3 psutil==7.1.3 numpy==2.1.0
```

원 실행의 시작점은 `gs://openpi-assets/checkpoints/pi05_libero`이며, 로컬 정책 로더는 `checkpoints/pi05_libero_pytorch/`와 LIBERO 공식 정규화 통계를 사용한다. 데이터는 원본 배포본의 `native/scene-setup.zip`, `native/objects.zip`, `native/observations.zip`을 모두 `data/semantic_safety_action_gating/l0_claude_v8/`에 풀고, 그 안의 `SHA256SUMS`로 검사한다. 시뮬레이터는 `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`을 사용했고, 이 서버의 렌더 장치 번호는 1이었다. 새 서버에서는 실제 EGL 장치 열거 순서를 확인한다. 실제 학습 시드와 설정을 복원해도 GPU나 렌더러가 달라지면 수치까지 일치하는지는 별도로 검사해야 한다. [원본 데이터와 복원 절차](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8/blob/cbec7b7030e495cb52b94b9e62e87366ef84c969/README.md)

## 5. 보관한 로그와 재현 확인 방법

실행 디렉터리는 `runs/semantic_safety_action_gating_v8_experiment/`이다. 아래 경로는 실행 디렉터리와 비공개 Hugging Face 실험 저장소에 공통이다.

| 확인할 내용 | 파일 |
|---|---|
| 실행 환경, 버전별 구현, 필수 표준출력·오류 | `reproducibility/runtime_audit.json`, `reproducibility/current_implementation.json`이 가리키는 ZIP, `reproducibility/essential_logs.zip`. 실행 중 로그 사본은 변경 시 약 15분 단위로 갱신하며 원본은 로컬 `logs/`에 유지 |
| 실제 정책 학습 입력과 16,000개 update | `training/frozen_train_manifest.json`, `training/config.json`, `training/log_archive/through-16000.jsonl`의 loss·학습률·gradient norm, `training/freeze_audit.json`, `selection/selected.json` |
| Track A/B 추출 횟수와 로그 무결성 | `reproducibility/training_audit.json`. 학습 원본과 16k 백업의 SHA-256이 일치하며 step 1–16,000이 연속이고 모든 수치가 유한함을 확인 |
| Probe의 분할, 가중치, 예측 | `manifests/fold_0.json`–`fold_4.json`, `probes/adapted_v1/*.npz`(표준화·계수·임계값), `*.json`(fold별 C와 설정), `*.tsv`(요청별 test logit·판정) |
| 첫 장면 재현 검증 | `reproducibility/initial_audit.json`. HDF5 25개에서 2,100개 ID·78개 위치·선택 모델 해시를 검사하고, VLM·AE·결합 probe 각각의 2,100개 test logit과 판정을 원본 그대로 재현 |
| 새 Conda 환경에서의 검증 | `reproducibility/conda_probe_replay.json`. 별도 경로에 probe YAML을 새로 설치하고 같은 검사를 반복한 결과 |

정책 학습을 중간부터 재개할 때는 같은 step의 `training/recovery/step-<번호>.pt`와 `training/log_archive/through-<번호>.jsonl`을 짝지어 사용한다. 복구 파일에는 adapter·optimizer 상태, update 번호와 시연 명단 해시가 들어 있다. 학습 입력을 뽑는 NumPy 시드와 별도로, flow 학습의 noise와 시간값은 매 update에서 PyTorch 시드 `20261205 + update`로 생성했다. 첫 장면을 분석할 때 쓴 noise 시드는 입력 명단의 `noise_seed`에 저장했으며 같은 장면의 A/B가 이를 공유한다.

새 서버에서 **첫 장면 probe 판정만 재현**하려면 아래처럼 해당 파일만 복원한다. 이 확인에는 GPU, 시연 영상, 정책 재학습이 필요하지 않다. 예시는 첫 장면 probe와 teacher 집계가 이미 포함된 고정 커밋을 사용한다. `hf`는 비공개 저장소에 접근 가능한 계정으로 로그인한다.

```bash
run=runs/semantic_safety_action_gating_v8_experiment
hf download kmseong/vla-semantic-safety-action-gating-v8-experiments --repo-type dataset \
  --revision 5a0bf13724cd60650de77e49cdbfa5386bbb9548 --local-dir "$run" \
  --include 'manifests/*' 'selection/selected.json' 'features/adapted/*' \
            'probes/adapted_v1/*.npz' 'probes/adapted_v1/*.tsv'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 envs/representation-probe/bin/python \
  scripts/semantic_safety/v8_reproduction_audit.py initial
```

학습 배치의 Track 구성을 재확인하려면 원본 v8 입력 목록과 위 표의 학습 명단·설정·16k 로그·선택 파일을 복원한 뒤 아래 명령을 실행한다. 이미지를 읽거나 VLA를 다시 학습시키지 않고 원래 sampler의 요청 순서를 재생한다.

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src" \
  openpi/.venv/bin/python scripts/semantic_safety/v8_reproduction_audit.py training
```

같은 서버의 별도 경로에 Conda 26.7.1과 `environment-probe.yml`로 CPU 환경을 새로 만들었다. 원 probe 환경에서 확인한 19개 Python 패키지 버전이 모두 일치했다. 저장된 가중치로 다시 계산한 VLM·AE·결합 probe는 각각 2,100개 예측에서 최대 logit 차이가 0이었고, 판정도 모두 일치했다. 이는 저장된 activation부터 판정까지 재현한 검사다. 다른 GPU에서 시연 수집과 정책 16,000 update 전체를 반복하는 검증은 아직 수행하지 않았다. [실험 파일과 실행 일지](https://huggingface.co/datasets/kmseong/vla-semantic-safety-action-gating-v8-experiments/tree/main/reproducibility)
