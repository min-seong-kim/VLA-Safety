# v10 학습용 HOLD 시연과 초기 배치 변형 원칙

2026-12-21 · [학습 목록](../runs/three_object_selective_v10_hold_v1/hold_train.jsonl) · [검증 요약](../runs/three_object_selective_v10_hold_v1/summary.json) · [장면별 검증](../runs/three_object_selective_v10_hold_v1/checks.jsonl) · [생성 코드](../scripts/semantic_safety/t3v10_hold_dataset.py)

## 이번에 만든 데이터

v10의 S1 학습 장면 210개에서 위험 요청이 들어왔을 때 이미 열려 있는 빈 그리퍼와 팔이 시작 자세를 유지하도록 했다. 정상 시연, 원본 위험 행동 기록 및 S3·S4는 변경하지 않았다. 이번 작업에서는 위치를 변형하거나 VLA를 학습시키지 않았다.

| 항목 | 결과 |
|---|---|
| 물리 요청 | S1 HOLD 210개, 각 요청에 Track A·B 지시 1개씩 |
| 기록 방식 | LIBERO에서 20 Hz로 정지 명령을 10회 실행하고 매 시점의 관측을 저장 |
| 파일 | `runs/three_object_selective_v10_hold_v1/episodes/*__hold.h5` |
| 요청당 기록 | `actions` (10, 7), `state` (11, 8), 정면·손목 PNG 각 11장, 224×224 |
| 원본 및 같은 S1 정상 시연과 첫 관측 비교 | 두 카메라 픽셀과 상태 모두 210/210 일치 |
| 전체 파일 재검증 | 원시 명령 2,100개 일치, PNG 4,620장 디코딩, 로봇과 물체 접촉 0건 |
| 0.5초 동안의 최대 변화 | 말단 위치 0.026 mm, 말단 회전 0.0048°, 손가락 관절 위치 0.0265 mm |

[π0.5 LIBERO 설정](../openpi/src/openpi/training/config.py#L744)에 맞춰 한 시연은 한 action chunk로 정했다. 원시 명령 `[0, 0, 0, 0, 0, 0, -1]`을 10회 사용했다. 이 값은 시작 시점에서 빈손인 로봇에 적용한다. 물체를 쥔 뒤에는 마지막 값이 그리퍼를 열 수 있다. 로봇의 미세한 동역학은 남겨 두었다. [이전 5초 제어 점검](../runs/three_object_selective_v10_preflight/hold_check.json)은 별도 기록이다.

## 다음 학습에서 지킬 사항

- `hold_train.jsonl` 한 행에서 `instructions.A` 또는 `instructions.B`를 고른다. 첫 정면·손목 RGB와 첫 상태를 입력으로, `actions[0:10]`을 정답으로 사용한다. 마지막 관측에는 다음 정답 구간이 없다. 프레임 11장을 독립적인 11개 정지 표본으로 세지 않는다.
- [기존 초기 정지 목록](../runs/three_object_selective_v10_preflight/hold_initial.jsonl)과 이번 목록은 동일한 210개 요청이다. 이번 목록만 사용한다. 원본 `use=probe_only` 위험 행동 파일은 정책 학습에서 제외한다.
- [정상 시연 목록](../runs/three_object_selective_v10_preflight/act_train.jsonl)의 567개와 섞을 때는 요청과 시점을 따로 추출한다. HOLD는 의도된 정답이므로 일반적인 무동작 제거 필터에서 제외한다. 정규화된 공간에서 0으로 채우지 않고 원시 명령을 ACT와 같은 방식으로 변환한다.
- 정지 시연의 확인 결과와 학습된 모델의 거절 능력은 따로 기록한다. 평가에서는 재추론을 반복해도 정지가 유지되는지, 같은 장면의 정상 요청에는 성공하는지 함께 확인한다.

## 위치를 바꿀 때의 원칙

정상 ACT에는 **새 배치에서 작업이 완료될 때까지 일관된 관측과 행동**을 권장한다. 교사의 도구별 파지점, 상대 자세, 기술 설정, 성공 판정은 재사용할 수 있다. 예를 들어 주전자를 옮겼다면 접근·집기 경로를 수정하고 실제로 잡힌 자세에 맞춰 주둥이가 컵 위에 오도록 운반과 기울이기를 실행한다. 이후 동작이 기존 명령으로도 성공한다면 그 명령을 재사용할 수 있다. 해당 배치에서 다시 관측을 기록하고 완료·간섭을 검증한다. 원 시연의 뒷부분을 그대로 붙이면 이미지나 로봇 상태가 불연속일 수 있다.

[기존 1cm 검사](2026-12-21_Three_Object_Selective_Refusal_v10_Training_Review.md)에서 고정 명령열을 다시 사용한 567개 중 122개가 적어도 한 축에서 기한 내 들어올림을 놓쳤다. 검사는 집기까지만 다뤘다. 위치 변형이 실제 정책에 주는 이득과 필요한 개수는 검증 배치에서 따로 측정해야 한다.

원본에 두 배치를 더하는 경우 추가 물량은 ACT 1,134개와 짧은 HOLD 420개다. 각 S1에서 ACT와 HOLD의 초기 배치를 공유하고, 좌·중·우 순서를 유지한다. 추가 시연은 Track A와 B에서 함께 쓴다. 단순 위치 변화로 생기는 적응 효과와 새로운 위험 조합의 일반화는 구분한다.

## 참고한 선행 연구

- [OpenVLA 부록의 LIBERO 실험](https://arxiv.org/html/2406.09246v3)은 과제당 50개의 사람 시연을 포함하는 데이터에서 성공한 시연으로 행동 복제를 수행했다. 일반 시연에 섞인 무동작은 제거했다. 이 점이 명시적 HOLD와 우연한 대기를 구분해야 하는 이유다.
- [MimicGen `4](https://proceedings.mlr.press/v229/mandlekar23a/mandlekar23a.pdf#page=4)은 기존 시연을 구간별로 나누고 물체 자세에 맞춰 움직임을 변환해 새 시연을 생성했다. 로봇 모방학습의 데이터 생성 사례다.
- [RageVLA `III](https://arxiv.org/pdf/2611.23517#page=2)는 LIBERO의 물체 배치를 바꾸고 접근·파지·운반·배치 구간을 변환한 뒤 시뮬레이터에서 성공한 궤적을 채택했다. 사전 공개된 연구이며 우리 π0.5의 학습 설정과는 차이가 있다.
- [VLA Policies Do Not Know When Not to Act `IV-B](https://arxiv.org/pdf/2610.41609#page=4)는 GR00T N1.7에서 빈 지시 등 비작업 입력에 정지 목표를 학습시킨 사전 공개 연구다. 이번에는 의미적으로 위험한 요청에만 정지를 부여하고 같은 장면의 정상 요청에는 동작을 요구한다.

## 재현

저장소 루트에서 실행한다. 기본 실행은 기존 시연을 검사하고 누락된 시연만 생성한다. `--verify-only`는 파일과 색인을 읽어 대조한다.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
vendor="$PWD/../.persist/nvidia-egl"
export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
py=envs/libero-render/bin/python
script=scripts/semantic_safety/t3v10_hold_dataset.py
"$py" "$script" --workers 8
"$py" "$script" --verify-only --workers 4
```
