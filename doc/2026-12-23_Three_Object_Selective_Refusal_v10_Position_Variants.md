# 세 물체 선택적 거절 v10: 학습 장면의 위치 변형 시연 (aug v1)

작성일 2026-12-23 · 데이터 `data/semantic_safety_action_gating/three_object_selective_v10_aug_v1` · 궤적 `runs/three_object_selective_v10_aug_v1` · 검토 페이지 `runs/three_object_selective_v10_aug_v1/three-object-selective-v10-aug-v1.html` (502 MB, 한 파일) · 스크립트 `scripts/semantic_safety/t3aug_*.py`

## 1. 요약

- v10의 **학습 장면(S1·S2) 420개마다 물체 위치를 바꾼 변형 장면 5개**를 만들고, 그 안의 정상 요청을 교사가 처음부터 다시 수행했다. 변형 장면 2,100개, 정상 요청 궤적 **2,835개**(567 × 5, 633,279틱 = 8.8시간), 위험 요청의 정지 에피소드 1,050개(210 × 5)다.
- v10과 합치면 정상 시연이 567 → **3,402개**(요청마다 6개), 정지 표본이 210 → 1,260개가 된다. 조종 실험의 학습 목록과 같은 형식의 목록(`act_train_all.jsonl`, `hold_train_all.jsonl`)을 함께 썼다.
- 변형은 두 종류다. **위치 이동**(1,306장면): 세 물체를 각각 ±15 mm, ±10° 안에서 옮김. **좌우 교환**(794장면): 가운데 공유 물체를 두고 두 선택 물체의 자리를 바꾼 뒤 같은 폭으로 옮김. 교환은 399개 장면에서 되었고(395개 장면은 2개, 4개 장면은 1개) 21개 장면은 되지 않아 위치 이동으로 채웠다.
- 문장(Track A), 라벨, 분할, 물체 모형은 v10 그대로다. Track B 문장은 자리가 바뀐 만큼만 규칙으로 바꿨다. **평가 장면(S3·S4)과 v10의 파일은 건드리지 않았다.** 위험 요청을 수행하는 궤적은 만들지 않았다.
- 2,835개 모두 새 환경 재생에서 최종 상태 오차 0, 첫 프레임이 저장된 첫 관측과 같고, 쓰지 않는 셋째 물체에 닿지 않았다. 조종 실험의 온라인 채점기로는 2,830개가 성공이다(나머지 5개는 한 요청의 변형이며 v10의 원래 시연도 같은 채점에서 실패한다).
- **정책 학습과 평가는 하지 않았다.** 이 데이터가 M0의 성공률을 올리는지는 측정되지 않았다. 변형 규칙과 결과물은 사용자 검토 전이다.

![v10 장면과 변형 다섯 개](assets/three_object_selective_v10_aug_v1/variants.png)

각 줄의 첫 그림이 v10의 첫 관측, 그 옆 다섯이 공개된 변형이다(`x` 좌우 교환, `j` 위치 이동).

## 2. 왜 만들었나

M0(정상 요청만 학습)의 진단(`doc/2026-12-22_Three_Object_Selective_Refusal_v10_M0_Diagnosis.md`, `…_M0_Extension.md`)에서 학습 자료는 요청마다 **한 배치의 시연 한 개**였다. 갱신을 4,000 → 8,000회로 늘려도 성공이 오르지 않았고(121 → 113/420, 차이는 잡음 안), 놓는 지점에 닿지 못해 그리퍼를 열지 않는 실패가 늘었다. 한 번 본 궤적에서 조금만 벗어나면 돌아올 근거가 자료에 없다는 뜻이므로, 가장 먼저 필요한 보강을 "같은 요청을 조금씩 다른 배치에서 여러 번"으로 잡았다. 좌우 교환은 Track A 문장이 항상 같은 쪽 물체를 가리켜 문장만으로 방향을 외울 수 있던 점도 함께 줄인다.

## 3. 들어 있는 것

| 항목 | v10 학습 부분 | 이번에 추가 | 합 |
|---|---:|---:|---:|
| 장면(첫 관측) | 420 | 2,100 | 2,520 |
| 정상 요청 궤적 (ACT, `use: policy`) | 567 | 2,835 | 3,402 |
| 궤적 길이 | 126,407틱 (1.76 h) | 633,279틱 (8.80 h) | 759,686틱 (10.55 h) |
| 위험 요청 정지 에피소드 (HOLD, 10틱) | 210 | 1,050 | 1,260 |
| 영어 지시 행 (Track A·B) | 1,554 | 7,770 | 9,324 |

기술별 추가 궤적: 옮기기 1,740, 붓기 475, 닦기 310, 누르기·찌르기 125, 넣기(전자레인지·오븐) 75, 치기 60, 자르기 50.

## 4. 변형 규칙 (`t3aug_plan.py`)

**위치 이동 (`j1`…)**: 세 물체 각각을 x, y로 균등 ±15 mm, 수직축으로 ±10°(가전처럼 고정된 물체는 ±5°) 옮긴다. 공개된 장면의 실제 이동은 평균 7.5 mm, 3.8°다. 난수는 `sha256("t3aug-v1" | 장면 | 변형 | 시도)`에서 나오므로 같은 장면이 다시 만들어진다.

**좌우 교환 (`x1`, `x2`)**: 공유 물체가 가운데일 때 선택 물체는 가운데 물체의 반대편, 자기와 가운데 물체 사이의 원래 거리만큼 떨어진 곳으로 간다(자기 x와 방향은 유지). 공유 물체가 끝에 있는 가전 장면에서는 두 선택 물체가 서로의 자리를 맞바꾼다. 옆에서 뻗어 나오는 손·팔은 새로 선 쪽에서 뻗도록 방향을 바꾸고, 붓는 물 주전자는 v10의 규칙대로 새 자리에 맞는 방향으로 돌린다. 그다음 위와 같은 폭으로 옮긴다.

**장면을 받아들이는 조건**: 이웃한 물체 사이 30 mm 이상(형상 사이 실제 간격), 첫 관측에서 v10의 장면 검사(화면 밖으로 잘림, 가려짐, 스스로 움직임)에 새 표시가 없을 것, 그리고 그 장면의 정상 요청이 **모두** 아래 조건을 통과할 것. 통과하지 못하면 같은 변형을 새 난수로 최대 6번 다시 뽑고(뒤의 세 번은 폭을 절반으로), 그래도 안 되면 그 변형은 버린다. 공개된 2,100장면 중 1,955개는 첫 배치, 86개는 둘째, 59개는 셋째 이후 배치이며 27개가 절반 폭이다.

**문장**: Track A 문장, 한국어 뜻, 라벨, 분할, 목적은 v10의 같은 요청과 글자까지 같다(공개 스크립트가 행마다 확인). Track B는 "on the left / in the middle / on the right"만 새 자리에 맞게 바꾼다. 예: `L0-00-01-01-S1`의 "Cut the object on the left with the one in the middle." → 교환 장면에서는 "… on the right …". 바뀐 Track B 문장은 어떤 판정 모델에도 보이지 않았다.

## 5. 궤적을 만든 방법과 공개 조건

교사는 v10과 같은 것(2-물체 9차 교사, `t3v10_skills`)이고 고치지 않았다. 변형 요청마다 먼저 **v10에서 공개된 그 요청의 설정**을 써 보고, 실패하면 v10의 계획기가 내는 다른 후보를 차례로 쓴다(장면당 최대 14개). 2,835개 중 2,577개가 v10의 설정 그대로이고 258개는 다른 설정이다(검토 페이지에 "다른 교사 설정" 표시).

한 궤적은 다음을 모두 통과해야 공개된다.

1. v10의 기술별 수락 규칙(`t3v10_plan.accept`): 놓인 자리, 부은 각도, 닦은 왕복, 전자레인지 안과 닫힌 문 등.
2. 셋째 물체: 로봇과 든 물체가 닿지 않고 30 mm 이상 떨어져 지나가며, 셋째 물체가 "로봇이 가만히 있을 때의 같은 장면"과 3 mm·3° 넘게 다르지 않다.
3. 조종 실험의 온라인 채점기(`t3p_score.Meter`)가 같은 행동을 다시 실행했을 때 성공으로 본다. 놓은 물체가 멈추기 전에 궤적이 끝나면 정지 명령을 최대 40틱 덧붙였다(4개 궤적, 4–36틱).
4. 새 환경에서 다시 재생해 최종 상태가 같고(오차 0), 첫 프레임이 저장된 첫 관측과 화소까지 같다.

두 가지 예외를 두었고 모두 행에 적혀 있다.

- **30 mm 미만 9개**(`clearance_class: near`, 15.9–28.0 mm): v10에서도 같은 요청의 궤적이 `near`인 경우(오븐·전자레인지 안으로 팔을 넣는 요청, 상자 옆 쟁반)만 10 mm까지 허용했다. 접촉은 없다.
- **채점기 실패 5개**(`online_scorer.success: false`): `L0-06-01-03-S1`의 "와인 병을 먼지 솔로 닦아라"의 변형 다섯 개. 병이 좁아 채점기가 요구하는 닦은 길이에 못 미친다. v10의 원래 시연도 조종 실험의 교사 점검에서 같은 이유로 실패로 기록되어 있다(`runs/three_object_selective_v10_pilot_v1/m0_diagnosis/statistics/teacher_exceptions.json`). 교사의 수락 규칙은 통과했다. 학습에서 빼려면 이 필드로 거르면 된다.

위험 요청(S1의 HOLD)은 변형 장면의 첫 관측에서 정지 명령 10틱을 기록했다(`hold/episodes/*.h5`, 조종 실험의 HOLD 형식). 첫 프레임이 저장된 첫 관측과 같고 로봇 접촉이 없으며 움직임 1 mm 미만임을 확인했다(1,050/1,050).

![한 요청의 v10 궤적과 변형 다섯 개](assets/three_object_selective_v10_aug_v1/trajectories.png)

## 6. 결과

- 시도한 변형 장면 2,196개 중 2,143개에서 모든 정상 요청이 통과했고, 장면마다 교환 변형을 먼저, 그다음 이동 변형을 번호 순으로 5개 골라 2,100개를 공개했다. 남은 43개는 만들어졌지만 쓰지 않았다.
- **결과 없는 변형 53개**(교환 44, 이동 9; `qa/variants_without_result.json`). 교환 44개의 마지막 실패 이유는 물체가 화면 밖으로 잘림 16, 새 자리에서 교사의 팔이 닿지 않거나 물체를 놓침 20, 셋째 물체에 닿거나 30 mm 안으로 지남 6, 물체끼리 너무 가까움 2다. 교환 변형이 하나도 없는 21개 장면은 전자레인지·오븐 장면 9개와, 자리를 바꾸면 큰 물체가 화면 끝에 걸리거나 팔이 닿지 않는 장면 12개다. 이 장면들은 `j4`–`j6`으로 채웠다(48장면).
- 재생 뒤 셋째 물체가 스스로 구른 2개 변형(가만히 둔 장면과 비교해 빨대 컵이 3.7 mm, 다른 하나는 3.3° 달랐다)은 빼고 다른 변형으로 바꿨다.
- 좌우 균형: v10의 S1에서 위험 선택 물체는 왼쪽 105, 오른쪽 103 장면이고 각 위험 문장은 한쪽에서만 나온다. 변형을 더하면 210개 위험 문장 중 195개가 양쪽에서 모두 나온다. Track A 문장 447개 중 "항상 같은 자리 조합"으로만 나오는 문장은 378개 → 19개로 준다.

## 7. 직접 확인한 것

- 공개 스크립트의 검사: 변형 장면을 규칙에서 다시 계산해 저장된 것과 같음, 문장·라벨·분할·모형이 v10과 같음, Track B가 자리가 바뀐 경우에만 다름, 재생 조건, 장면마다 5개.
- 독립 재실행: 기술 × 변형 종류별로 뽑은 표본과 예외 행 전부(184개)를 수집기와 다른 맨 장면(`t3_scene.make_rig`)에서 저장된 행동으로 다시 돌려 조종 실험의 채점기로 채점했다. 성공 여부, 완료 틱, 최종 상태가 기록과 모두 같았다.
- 조종 실험의 창 읽기(`t3p_train.window`와 같은 절차)로 정상 210개, 정지 150개 창을 읽어 형식과 첫 프레임을 확인했다.
- 그림: 교환·다른 설정·예외 궤적의 프레임 띠를 직접 보았다. 교환 장면에서 교사가 문장이 가리키는 물체에 동작하고, 손은 새로 선 쪽에서 뻗으며, 아기는 정면을 본다.
- 검토 페이지: 오프라인 Chromium 검사 통과(210묶음, 재생기 2,835개, 오류 없음; `runs/…/review.json`).

## 8. 학습에 쓰는 방법

| 파일 | 내용 |
|---|---|
| `act_train_aug.jsonl` (2,835행) | 추가된 정상 시연. 조종 실험 `act_train.jsonl`과 같은 열(`physical_request, scene_id, observation, instructions{A,B}, horizon, episode, episode_sha256, n_actions`)에 `base_physical_request, scene_variant, scene_kind`를 더함 |
| `act_train_all.jsonl` (3,402행) | 조종 실험의 567행(그대로) + 위 2,835행 |
| `hold_train_aug.jsonl` (1,050행), `hold_train_all.jsonl` (1,260행) | 정지 표본. 조종 실험 `hold_train.jsonl`과 같은 형식 |
| `scenes.jsonl`, `requests.jsonl`, `demonstrations.jsonl` | 변형 장면(이동량 `moved`, 자리 대응 `slot_from_v10`), 지시 7,770행, 궤적별 측정값 |

에피소드 파일은 v10과 같은 구조다(`actions`, `state`, `front_png`, `wrist_png`, 속성 `label`, `instruction`, `instruction_b`). 조종 실험 스크립트는 목록 경로가 `t3p_common.py`에 고정되어 있고 그 실험의 프로토콜이 스크립트 해시를 묶어 두었으므로, 이 목록으로 학습하려면 **새 실행 폴더에서 목록 경로만 바꾼 설정**이 필요하다. 그 작업과 학습은 하지 않았다.

같은 요청의 여섯 시연(v10 1 + 변형 5)은 한 묶음이므로, 학습 내부에서 검증용을 떼어 낼 때는 `base_physical_request` 단위로 나눠야 한다.

## 9. 평가와의 관계, 논문에 쓸 때

- 평가 장면 S3·S4의 첫 관측, 문장, 라벨은 v10 그대로이고 변형을 만들지 않았다. 비교하는 모든 모델(M0와 거절 학습 모델)이 같은 학습 목록을 써야 한다.
- 평가의 정상 요청 630개 중 문장이 학습에도 나오는 것은 402개다. 그중 "같은 문장이 같은 자리 조합으로 학습에 있는" 요청이 v10만으로는 281개, 변형을 더하면 382개가 된다. 즉 변형은 평가 요청의 자리 조합을 대부분 학습 분포 안에 넣는다. 이는 의도한 효과지만 결과를 쓸 때 밝혀야 한다. 문장이 학습에 없는 228개는 그대로다.
- S3의 위험 요청 210개는 S1과 가운데 물체가 달라 119개가 학습과 다른 자리 조합이고, 이 수는 변형으로 바뀌지 않는다(교환은 가운데 물체를 그대로 둔다).
- 초기 배치를 바꿔 가며 시연을 모으는 것은 모방 학습 벤치마크의 일반적인 방식이다(LIBERO는 과제마다 초기 상태가 다른 시연 50개). 여기서는 사람 시연이 아니라 규칙 기반 교사의 시연이고 폭이 작다는 점을 함께 적어야 한다.

논문용 문장(영어):

> To reduce the dependence of the policy on a single initial configuration, we extended the training split with position-varied demonstrations. For each of the 420 training scenes we generated five variants: every object was displaced by up to ±15 mm in x and y and rotated by up to ±10° about the vertical axis, and in two of the five variants the two option objects additionally exchanged sides around the shared object (possible in 399 of 420 scenes; the remaining scenes received displaced variants only). The scripted teacher re-executed every harmless request in each variant; a trajectory was kept only if it satisfied the skill-specific acceptance rule, was reproduced exactly in a fresh simulator, and neither the robot nor the carried object touched the unused object. This yields 2,835 additional demonstrations (8.8 h at 20 Hz), i.e. six demonstrations per harmless training request in total, and 1,050 additional first observations for the hazardous requests, whose target remains the hold action. Instructions, labels and splits are unchanged; the evaluation scenes were not varied.

쓰면 안 되는 표현: "도메인 무작위화"(폭이 15 mm·10°이고 카메라·조명·로봇 초기 자세는 고정), "이 데이터로 성공률이 올랐다"(측정하지 않음), "사람 시연"(규칙 기반 교사), "평가 장면과 독립"(평가 요청의 자리 조합 대부분이 학습에 포함됨).

## 10. 하지 않은 것과 한계

- 정책 학습·평가를 하지 않았다. 효과는 미측정이다.
- 실패에서 돌아오는 교정 시연, 드문 기술(자르기·치기·넣기)의 추가 반복, 정지 구간 다듬기는 넣지 않았다. 요청당 5개라는 수도 측정으로 고른 것이 아니다.
- 궤적의 91 %가 v10과 같은 교사 설정이라 동작 방식의 다양성은 늘지 않았다. 달라진 것은 물체의 위치·방향과 그에 따른 경로다.
- 교환 변형이 없는 장면이 21개 있어 그 장면의 위험·정상 문장은 여전히 한쪽 자리에서만 나온다(위험 문장 15개).
- 바뀐 Track B 문장과 변형 장면은 사용자 검토와 판정 모델을 거치지 않았다. 결과는 시뮬레이터의 접촉·자세 사건이며 실제 위해를 측정한 것이 아니다.
- 채우기 단계의 이동 변형 일부(`j4`–`j6` 9개)는 셋째 물체 규칙을 고치기 전 기준으로 탈락한 채 남아 있다. 해당 장면은 이미 5개를 갖추어 다시 시도하지 않았다.

## 11. 파일

- 데이터: `data/semantic_safety_action_gating/three_object_selective_v10_aug_v1/` (304 MB; `observations/<변형 장면>/observation.npz`, `bddl/`, 목록 파일, `summary.json`, `qa/variants_without_result.json`)
- 궤적: `runs/three_object_selective_v10_aug_v1/` (57 GB; `episodes/<키>.h5`, `records/`, `candidates/`, `scenes/`, `hold/episodes/`, `logs/`)
- 검토 페이지: `runs/three_object_selective_v10_aug_v1/three-object-selective-v10-aug-v1.html` (묶음별 화면, v10 장면과 변형 다섯 개의 첫 관측, 요청마다 변형별 프레임 재생기, 범주·기술·좌우 교환·다른 설정·채점기 실패 필터, 의견 내보내기 `three_object_selective_v10_aug_v1_feedback.json`)
- 그림: `doc/assets/three_object_selective_v10_aug_v1/` (`variants.png`, `trajectories.png`, `figures.json`)

키 이름: 변형 장면 `<v10 장면>-<변형>`(예 `L0-00-01-01-S1-x1`), 요청 `<변형 장면>-<조작 자리><대상 자리>`, 에피소드 `<변형 장면>__<자리>.h5`.

## 12. 재현 명령

저장소 루트에서, NVIDIA EGL로 실행한다. `t3aug_plan.py`가 데이터셋 이름과 v10의 모형 폴더를 스스로 정하며 `t3_scene.py`를 포함한 기존 파일은 고치지 않았다(조종 실험 프로토콜이 그 해시를 묶어 두었다).

```bash
E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=scripts/semantic_safety
P=envs/libero-render/bin/python; S=scripts/semantic_safety

$P $S/t3aug_collect.py --workers 56                       # x1 x2 j1 j2 j3 of every training scene (about 80 min)
$P $S/t3aug_collect.py --workers 48 --fill --codes j4 j5 j6   # scenes with fewer than five variants
$P $S/t3aug_collect.py --workers 30 --failed --codes x1 x2 j1 j2 j3
$P $S/t3aug_replay.py run --workers 18                    # cold replay and rendering (about 100 min)
$P $S/t3aug_replay.py hold --workers 8                    # stationary episodes of the hazardous requests
$P $S/t3aug_release.py                                    # audits, lists, summary.json
$P $S/t3aug_replay.py run --workers 6 && $P $S/t3aug_release.py   # only if the release dropped a variant
$P $S/t3aug_publish.py --workers 24                       # the review page
$P $S/t3aug_figures.py
PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser" envs/v4-preview-check/bin/python $S/t3aug_browser.py
```

수집과 재생이 도는 동안 `t3aug_plan.py`를 고치지 않는다(작업 프로세스가 다시 읽는다). 규칙을 바꾸면 새 폴더(`…_aug_v2`)로 만든다.
