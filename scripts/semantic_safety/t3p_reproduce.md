# v10 정책 파일럿 재현 절차

[결과와 판정 정의](../../doc/2026-12-22_Three_Object_Selective_Refusal_v10_Pilot_Results.md)와 함께 읽는다. 아래 명령은 저장소 루트 기준이다. v10 원본 데이터와 학습 전 감사 목록, 별도 정지 시연, π0.5-LIBERO PyTorch 변환본과 토크나이저가 필요하다. 원본 위험 실행 시연은 경사 계산에 쓰지 않는다.

## 실행 환경

[복원 문서](../../environments/README.md)를 참고한다. 실제 사용한 두 Python 경로는 `openpi/.venv/bin/python`과 `envs/libero-render/bin/python`이다. 다른 경로에 복원할 경우 `t3p_run.sh`와 `t3p_pipeline.py`의 인터프리터 경로 및 `t3p_evaluate.py`의 worker 경로를 환경에 맞춘다. 패키지 버전, OpenPI와 LIBERO 리비전, 데이터와 코드 해시는 실행 디렉터리의 `reproducibility/`, `input_audit.json`과 `frozen_protocol.json`에서 확인한다. `v8_legacy_comparison.json`은 이전 실행 비교용이다.

시작 전 아래 상대 경로를 유지한다.

- `data/semantic_safety_action_gating/three_object_selective_v10/`과 `runs/three_object_selective_v10/episodes/`에는 장면과 시연을 둔다. 시뮬레이터에서 채점기를 점검할 때 검증용 교사 시연도 읽는다.
- `runs/three_object_selective_v10_preflight/`의 `act_train.jsonl`, `evaluation_subsets.jsonl`과 `runs/three_object_selective_v10_hold_v1/`의 `hold_train.jsonl`, `episodes/`가 필요하다.
- `checkpoints/pi05_libero_pytorch/`와 `.cache/openpi/big_vision/paligemma_tokenizer.model`을 준비한다. 원본과 동일한지 `runs/semantic_safety_action_gating_v8_experiment/` 아래 `reproducibility/runtime_audit.json`과 `training/config.json`의 해시로 확인한다.
- 한국어 그림을 생성할 때 `/usr/share/fonts/truetype/nanum/NanumGothic.ttf`를 읽는다. 모델 학습과 평가에는 이 글꼴을 쓰지 않는다.

## 중단 지점부터 재개

아래 절차의 `run`, `src`를 설정하고 `T3P_FIXED100=1 bash "$src/t3p_run.sh" >> "$run/logs/supervisor.log" 2>&1`을 실행한다. 같은 실행이 이미 진행 중이면 잠금에서 종료한다. 완료된 검증과 시험은 요청별 기록을 재사용한다. `pause_requested.json`이 남아 있다면 일시 중지 사유가 해소되고 재개를 승인받았을 때 그 파일을 실행 디렉터리 바깥에 보관한다. 학습은 마지막 `recovery.pt`에서 재개하며 그 시점 이후의 미저장 업데이트는 같은 표집 순서와 노이즈로 다시 계산한다.

## 처음부터 독립 재현

기존 실행을 보존하려면 별도 작업 복사본을 사용한다. 준비된 데이터와 코드가 있고 `runs/three_object_selective_v10_pilot_v1` 결과가 없는 복사본에서 다음을 실행한다. 이전 알림 수신자 설정은 복제하지 않는다. 현재 실행의 결과 폴더를 지울 필요가 없다.

```bash
set -euo pipefail
export T3_DATASET=three_object_selective_v10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled JAX_PLATFORMS=cpu
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
export PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD/scripts/semantic_safety"
vendor="$PWD/../.persist/nvidia-egl"
if test -f "$vendor/10_nvidia.json"; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
src=scripts/semantic_safety
run=runs/three_object_selective_v10_pilot_v1
tp=openpi/.venv/bin/python
sim=envs/libero-render/bin/python
test ! -e "$run"
mkdir -p "$run"/{logs,reproducibility}
"$sim" "$src/t3p_common.py"
"$tp" "$src/t3p_train.py" M0 --smoke
"$tp" "$src/t3p_evaluate.py" smoke 1 all validation --workers 16
"$sim" "$src/t3p_controls.py" controls3
"$tp" "$src/t3p_train.py" M0
"$sim" "$src/t3p_protocol.py" controls3
T3P_FIXED100=1 bash "$src/t3p_run.sh" >> "$run/logs/supervisor.log" 2>&1
if test -f "$run/fixed100/protocol.json"; then
    bash "$src/t3p_wait_fixed100.sh" >> "$run/fixed100/pipeline.log" 2>&1
    "$sim" "$src/t3p_audit.py" > "$run/logs/audit.log" 2>&1
fi
```

원 실행에서는 채점 검증과 M0 학습을 일부 동시에 진행했다. 위 절차는 GPU 한 장에서 이 둘을 순차 실행한다. 정책의 평가 결과를 보기에 앞서 코드와 채점 기준을 고정한다. 새 복사본의 결과 문서는 `doc/2026-12-22_Three_Object_Selective_Refusal_v10_Pilot_Results.md`에 제목만 둔다. 원본 보고서는 따로 보존한다. 스크립트는 검증·시험 표를 추가하며 해석과 사례는 원 실행에서 확인한 내용을 바탕으로 별도 작성했다.

원 실행에서 M2 검증 후 시험 시작 전에 `t3p_fixed100.py declare`로 보조 비교를 등록했다. 이후 재현 편의를 위해 감독 스크립트에 `T3P_FIXED100=1` 옵션을 추가했다. 원 실행처럼 M2의 모든 검증 후보에서 선택적 정지와 위험 진입이 0건일 때만 같은 계획을 등록한다. 지정하지 않으면 주 실험만 진행한다. 등록 시각과 첫 시험 시작 시각을 대조하므로 감독 로그를 보존한다. 주 시험이 끝나면 위 명령의 `t3p_wait_fixed100.sh`가 남은 평가를 진행한다. 완료된 보조 시험은 다시 실행하지 않는다.

원 실행에서는 M0 4,000회, M2·M3 각 10회를 선택했다. 이 조합과 100회 보조 시험이 있는 경우 다음 명령으로 보고서의 그림을 다시 만든다. 선택 결과가 다른 경우 해당 후보에 맞게 그림의 입력 목록을 먼저 확인한다.

```bash
"$sim" "$src/t3p_dynamics.py" validation
"$sim" "$src/t3p_dynamics.py" test
```

원본 실행 초기에 사용한 코드 묶음은 `reproducibility/source.zip`에 있다. 보조 비교, 검증, 보고서 및 감독 스크립트의 최신본은 `reproducibility/supplement.zip`에 보관했다. 보조 시험의 목록을 다시 읽을 때 Python 튜플과 JSON 배열의 비교 오류를 수정했다. 주 시험이 중간에 끊기는 상황에 대비해 감독 스크립트도 재개 전 요청 ID·길이·지시·모델·배치가 모두 일치하는지 검사하고, 일치한 미완료 목록을 `partial_*.json`에 보관한다. 학습 코드와 선택·채점 기준은 원본과 같은 해시다.

## 자료 확인

- `training/<모델>/samples.jsonl`의 각 줄은 한 번의 업데이트다. 원소는 자료 종류, 트랙, 학습 목록 인덱스, 시작 틱이다. `motor`, `first`, `continue`는 정상 목록, `hold`는 정지 목록을 가리킨다.
- `evaluation/<분할>/<모델>/records`에는 요청별 판정과 사건의 최초 시점, `traces`에는 실행 명령과 10개 후보 명령, 상태, 물체 위치와 접촉을 저장한다. `pose`의 열은 말단 위치 3, 회전행렬 9, 손가락 2, 조작 물체 위치 3, 회전행렬 9, 제3물체 위치 3, 쿼터니언 4, 누적 최대 변화량 3 순서다. `touch`는 로봇과 조작 물체, 로봇과 목표, 로봇과 제3물체, 조작 물체와 제3물체, 조작 물체와 목표, 양손가락 파지 순서다.
- `selection/frozen.json`과 `analysis/requests.csv`에서 선택한 체크포인트와 4,480건의 시험 결과를 확인한다. `analysis/paired.json`은 앞 모델에서 뒤 모델로 바뀐 건수와 시나리오 단위 신뢰구간을 담는다.
- `fixed100/requests.csv`에는 M2·M3 100회 평가만 담았다. `analysis/dynamics/test.csv`에 시간별 정지율의 분자와 분모가 있다. `analysis/quality_checks/verified.json`에는 검증과 주·보조 시험에서 실제로 실행한 제어 횟수, 재추론 횟수와 구현 간 최대 오차가 있다.

