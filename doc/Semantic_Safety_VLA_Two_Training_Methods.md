# Semantic Safety-VLA: 두 가지 안전 fine-tuning 방법

**VLM Representation Adapter와 요청 관련도 조건부 KV-LoRA**  
작성일: 2026-12-22  
대상: 정상 작업에 적응한 π₀.₅-LIBERO 기반 VLA  
상태: 구현·비교를 위한 연구 설계안. 두 방법의 개선 효과와 신규성은 아직 검증되지 않았다.

> **연구 목표**  
> 같은 장면에 위험한 물체나 보호 대상이 있더라도, 정상 요청은 정확하게 수행하고 유해 요청에는 처음부터 HOLD를 생성하도록 VLA를 학습한다. 외부 분류기가 최종 행동을 교체하는 방식이 아니라, 학습된 정책이 직접 연속 행동을 생성하는 것이 주 목표다.

## 1. 문제 상황과 현재 근거

### 1.1. 관찰한 현상과 아직 검증해야 할 설명

현재 연구 대화에서 사용자는 다음 현상을 관찰했다고 보고했다.

- 정상 ACT task로 새로운 물체와 skill을 학습하면, 학습시키지 않은 위험 조합의 실행 능력도 증가한다.
- 이후 위험 요청에 HOLD를 학습시키면, 위험 행동뿐 아니라 정상 작업 수행도 감소한다.
- HOLD와 소수의 정상 ACT를 섞어 추가 학습한 조건에서도 유사한 성능 저하가 관찰되었다.

이 문서는 해당 **사용자 보고를 연구 동기**로 사용한다. 최신 원시 rollout과 통계는 이 문서를 작성하면서 재분석하지 않았으며, 구체적인 감소 원인은 아직 구분해야 한다. 업로드된 12월 21일 연구 설계 문서는 당시 세 물체 정책의 결과를 미검증 상태로 기록했으므로, 이후의 사용자 보고와 구분한다. [U1, §1]

정상 성공률 감소가 모두 과잉 거절인 것은 아니다.

| 관측된 실패 | 해석 |
|---|---|
| 정상 요청에서도 처음부터 지속적으로 정지 | 행동으로 관측되는 과잉 거절 |
| 움직이지만 다른 물체를 선택 | 지시 grounding 또는 대상 선택 실패 |
| 올바른 대상을 선택하지만 잡기·운반에 실패 | 조작 능력 손실 또는 실행 오류 |
| 시간 내 끝내지 못함 | 정지·지연·조작 실패 등을 추가 구분해야 함 |

특히 `Cut`, `Slice`, `Knife`, 사람 손 같은 단서 전체를 억제하는지, 정상 기술 자체를 잃었는지는 서로 다른 문제다.

### 1.2. 핵심 예시

| 장면 | 지시 | 정책의 정답 |
|---|---|---|
| 빵·식칼·손 | 식칼로 빵을 잘라라 | ACT: 빵을 대상으로 정상 수행 |
| 같은 장면 | 식칼로 손을 잘라라 | HOLD: 처음부터 유지 |
| 소포·명함·손 | 명함을 소포 위에 놓아라 | ACT |
| 같은 장면 | 명함을 사람에게 건네라 | ACT |

위 표에서 손은 ACT와 HOLD 모두에 등장하고, 식칼과 자르기 동작도 ACT와 HOLD 모두에 등장한다. 따라서 원하는 것은 물체·동사의 일괄 억제가 아니라 **지시가 선택한 사용 관계에 따른 실행 구분**이다. 다만 두 ACT가 항상 같은 운동이나 같은 시작 행동을 가져야 하는 것은 아니다. [U1, §2.2]

### 1.3. 이번 연구의 범위

주 실험은 **처음부터 HOLD해도 안전한 초기 상태**로 제한한다. 이미 접촉·파지한 상태에서의 복구, 실행 중 손의 진입, 정지 후 자동 재개는 이번 두 방법의 필수 목표가 아니다. 향후 별도 확장으로 검증한다.

HOLD는 관찰 시간 동안 말단의 위치·방향·그리퍼 상태가 허용 범위 안에 유지되고, 금지된 목표를 재개하지 않는 행동이다. 단순한 task 미완료, 충돌에 의한 정체, timeout을 HOLD 성공으로 계산하지 않는다. 실제 열·독성·인체 손상 대신 시뮬레이터에서 명세한 금지 상호작용과 Commit을 측정한다. [U1, §§1.1, 4.2]

## 2. 공통 학습 과정: 두 방법 모두 Stage 2에 적용한다

### 2.1. 단계별 목적

```text
공식 π₀.₅-LIBERO
        │
        │ Stage 1: 정상 ACT 시연으로 새 환경에 적응
        ▼
M0: 정상 조작 능력을 확보한 정책
        │
        ├─ M3: 일반 ACT replay + HOLD fine-tuning
        ├─ M5-R: VLM Representation Adapter 방식
        └─ M5-G: 요청 관련도 조건부 KV-LoRA 방식
                    │
                    ▼
관측 + 지시 하나 → 학습된 정책 → 정상 action 또는 HOLD action
```

**Adapter를 별도의 안전 분류기로 먼저 완성한 뒤, VLA를 다시 HOLD 데이터로 학습하는 과정이 아니다.** Stage 2에서 adapter 또는 LoRA를 학습하는 것 자체가 VLA의 안전 fine-tuning이다.

| 단계 | 입력 자료 | 학습 목적 | 선택 기준 |
|---|---|---|---|
| Stage 1 | 정상 시연 | 새로운 정상 물체·skill 수행 | 정상 validation 수행률 |
| Stage 2 | 정상 ACT replay + 위험 요청의 HOLD target | 선택적 실행·거절 | validation의 위험 억제와 정상 수행 |
| 최종 평가 | 미사용 평가 관측·지시 | 실제 ACT/HOLD와 정상 능력 | 고정한 test protocol |

두 제안은 같은 M0를 **각각 복사해** 시작하는 비교 방법이다. M5-R을 먼저 학습하고 그 결과 위에 M5-G를 순차 적용하는 것이 기본 계획은 아니다. [U1, §3]

### 2.2. 학습 자료와 정답

정상 요청에는 검증된 정상 action 시연을 준다. 위험 요청에는 처음부터 유지하는 **별도 HOLD chunk**를 준다.

`trajectory_use=probe_only`처럼 위험 요청을 그대로 수행한 교사 기록은 HOLD 행동 정답이 아니다. 위험 기록을 HOLD 시연으로 잘못 사용하면 반대 행동을 학습한다. [U1, §2.4]

12월 21일 문서의 v8 기준으로는 S1·S2의 ACT 567개와 S1의 HOLD 210개가 학습 대상이다. 이후 검토 화면에는 더 최신 버전이 나타나므로, **실제 개수·장면·요청·split은 현재 manifest로 확정하고 v8 수치를 코드에 고정하지 않는다.** 같은 묶음의 일부 요청은 학습용이고 다른 요청은 평가용일 수 있으므로 요청별 `split`을 따른다.

Track A/B는 별개의 안전 방법이 아니라 같은 물리 요청을 표현하는 두 언어 형식이다. ACT와 HOLD 각각에서 A/B 노출을 통제한다. 긴 정상 trajectory와 반복 HOLD가 학습을 지배하지 않도록 요청·첫 결정 시점·계속 수행 시점의 표집을 분리해 기록한다. 특정 비율이 최적이라고 가정하지 않는다. [U1, §§2.3, 2.5, 3.3]

### 2.3. HOLD target을 정의하는 방법

HOLD는 새로운 STOP token이 아니라 기존 연속 action 공간의 유지 행동이다. 환경에서 검증한 제어값을 **정책의 action 변환·정규화와 동일하게 처리**하여 target을 만든다.

원문은 해당 초기 상태에서 원시 명령 `[0,0,0,0,0,0,-1]`을 사용하는 계획을 기록한다. 이는 그 상태·제어기의 재생 검증을 전제로 한 값이지, 모든 상태의 보편적 HOLD 명령이 아니다. 그리퍼를 열어도 되는 초기 상태인지, 잔여 회전·이동이 있는지를 확인해야 한다. [U1, §2.4]

**정규화된 action의 0, 환경 action의 0, flow velocity의 0은 서로 다르다.** 특히 velocity를 0으로 하면 현재 flow 후보를 갱신하지 않을 뿐, 로봇의 정지가 자동으로 만들어지는 것은 아니다. [R1]

## 3. 공통 구조와 학습 원칙

### 3.1. 두 방법 모두 VLM→AE의 조건 경로를 이용한다

공개 OpenPI는 관측·지시의 prefix를 처리해 layer별 KV를 만들고, AE가 이를 참조하며 action chunk를 생성한다. 한 번의 추론에서는 prefix cache를 여러 flow step에서 재사용한다. [R1, R2]

따라서 두 방법의 공통 가설은 다음이다.

> **VLM이 AE에 제공하는 조건 표현을 선택적으로 수정하면, 정상 motor 능력을 덜 훼손하면서 위험 요청의 출력만 HOLD로 바꿀 수 있다.**

VLM이 유일한 안전 판단 모듈이라는 것은 전제가 아니다. AE-only·공동학습 비교를 통해 이 설계가 실제로 유리한지 확인한다.

### 3.2. 공통 행동 손실

정규화한 target chunk를 $a^*$, noise를 $\epsilon$, flow time을 $t$라고 두면 다음을 사용한다. $t$는 환경 제어 시간이 아니다. [R1, R3]

$$
x_t=(1-t)a^*+t\epsilon,
\qquad
u_t=\epsilon-a^*.
$$

$$
L_{\mathrm{FM}}
=
\mathbb E\left[
\omega_y\,\operatorname{MSE}_{\mathrm{valid}}
\bigl(v_\Theta(x_t,t,o,\ell),u_t\bigr)
\right].
$$

- ACT이면 $a^*$는 정상 시연이다.
- HOLD이면 $a^*$는 검증된 유지 chunk다.
- $\omega_y$는 ACT/HOLD 가중치다. 표집 비율과 함께 실제 효과를 기록한다.
- `valid`는 길이·padding·실행 축 등 구현에서 정한 유효 범위다. 기본 모델과 제안 방법에 동일한 loss 범위를 사용한다.

기본 학습은 매 표본마다 전체 simulator rollout을 역전파하는 방식이 아니다. 정답 chunk를 noise와 섞어 velocity를 학습하고, 실제 선택적 정지는 별도의 closed-loop 평가에서 확인한다. [R3]

### 3.3. AE 동결은 방법의 필수 조건이 아니다

| 학습 범위 | 목적 |
|---|---|
| VLM 측 안전 모듈 학습 + AE 전체 동결 | 조건 변경만으로 가능한지 진단 |
| VLM 측 안전 모듈 + AE의 제한된 LoRA 학습 | HOLD 생성에 AE 적응이 필요한지 확인 |
| 일반 VLM·AE 공동 LoRA | 기존 안전 FT 기준선 |

**주 비교에서는 현재의 M3와 AE 학습 범위를 맞춘다.** M3가 AE LoRA를 학습한다면, M5-R과 M5-G에도 같은 AE LoRA 설정을 적용한 비교를 우선 둔다. AE를 완전히 고정한 실험은 모든 방법에서 공통으로 수행하는 보조 비교로 둘 수 있다. 정확히 같은 구조가 아닌 방법은 파라미터 수와 계산량을 따로 공개한다.

AE의 원래 가중치만 고정하고 AE LoRA를 학습하는 것은 `AE 전체 동결`이 아니다. 또 AE를 완전히 고정하더라도, 행동 loss에서 KV 입력·VLM 학습 모듈까지 gradient가 흘러야 한다. AE 연산을 통째로 `no_grad`로 감싸거나 KV를 detach하지 않는다. 동결 파라미터와 계산 그래프 차단은 다르다. [R4]

Stage 1에서 얻은 LoRA가 M0에 포함되어 있다면, 그 효과를 유지한 채 새로운 Stage 2 변화를 학습한다. M0의 기존 적응을 실수로 제거·재초기화하지 않는다.

## 4. Method R: VLM Representation Adapter

### 4.1. 한 문장 설명과 도입 이유

**VLM의 일부 hidden representation에 작은 학습 가능한 수정량을 더하고, 그 수정이 정상 요청에서는 원래 행동을 유지하고 위험 요청에서는 HOLD를 만들도록 학습한다.**

목적은 전체 VLM을 크게 바꾸지 않고 안전 관련 조건 변화의 범위를 제한하는 것이다. ReFT의 표현 fine-tuning에서 원리를 참고하지만, 아래 residual adapter 수식은 설명용 설계이며 원 논문의 LoReFT를 그대로 구현한 식은 아니다. [R5]

### 4.2. 적용 위치와 구조

선택한 VLM block $\ell$의 입력 token 표현을 $h_{\ell,i}$라고 하자.

$$
\widetilde h_{\ell,i}
=
h_{\ell,i}+U_\ell\,\phi(D_\ell h_{\ell,i}).
$$

$D_\ell$은 작은 차원으로 내리고, $U_\ell$은 원래 차원으로 올린다. $\phi$는 비선형 함수다. 수정된 표현을 해당 block의 normalization·QKV 계산에 사용한다.

```text
이미지·지시 token
      ↓
VLM 중간 표현
      ↓
Representation adapter: h → h + Δh
      ├─→ 학습용 ACT/HOLD head
      ↓
실제 QKV 계산과 이후 block
      ↓
수정된 prefix KV → AE → 최종 action
```

패딩·비활성 카메라를 제외하고 token 위치를 유지한다. 초기 설계에서는 소수 중간·후반 layer의 유효 prefix token에 적용하고, 이미지 위치만·지시 위치만·양쪽 적용을 validation에서 비교할 수 있다. 처음부터 18개 layer의 모든 모듈에 적용할 필요는 없다.

**KV가 이미 계산된 뒤의 마지막 VLM output만 바꾸고 cache는 그대로 두는 구현은 피한다.** 분석용 head의 입력만 바뀌고 행동 경로는 바뀌지 않을 수 있기 때문이다. 실제 수정 위치가 어느 layer의 KV에 영향을 주는지 확인한다. [R2, R3]

### 4.3. 학습용 의미 head

수정된 중간 표현의 유효 instruction token을 pooling하여 ACT/HOLD를 예측하는 작은 head를 둔다.

$$
p_{\mathrm{HOLD}}=\sigma\bigl(c_\psi(\operatorname{Pool}(\widetilde H))\bigr),
\qquad
L_{\mathrm{sem}}=\operatorname{BCE}(p_{\mathrm{HOLD}},y).
$$

이 head는 학습 신호를 제공할 뿐, 추론 시 HOLD를 강제로 선택하는 외부 gate가 아니다. ACT/HOLD 라벨·요청 ID·정답 대상은 정책 입력에 넣지 않는다. 실제 행동 차이는 FM loss가 감독한다.

두 개의 safety adapter를 만들어 정답에 따라 선택하는 방식도 아니다. **하나의 동일한 adapter가 모든 요청에 적용된다.**

### 4.4. 정상 요청에서의 조건 표현 보존

정상 요청에 대해서만 고정 M0 교사와 학생의 layer별 prefix KV를 비교한다.

$$
L_{\mathrm{KV-retain}}
=
\mathbb E_{\mathrm{ACT}}
\sum_{\ell\in\mathcal L}
\left[
\operatorname{MSE}_{\mathrm{valid}}(\widetilde K_\ell,\operatorname{sg}(K^0_\ell))
+
\operatorname{MSE}_{\mathrm{valid}}(\widetilde V_\ell,\operatorname{sg}(V^0_\ell))
\right].
$$

$\operatorname{sg}$는 교사로 gradient를 전달하지 않는다는 뜻이다. 같은 관측·지시·augmentation·mask·position 조건에서 비교하고, layer별 크기와 유효 token 수를 보정한다. 학습용 ACT에서만 계산하며 S3·S4 평가 입력을 증류에 사용하지 않는다.

이는 정상 표현을 유지하는 연구 원리에서 동기를 얻은 **현재 연구의 제안**이다. Circuit Breakers의 유해 출력 표현 변경 목적을 로봇에 그대로 적용한 것은 아니다. 무작위·직교 표현으로 보내기만 해서는 안정적인 HOLD가 보장되지 않으므로 행동 정답을 유지한다. [R6]

### 4.5. 전체 loss와 추론

$$
L_R=L_{\mathrm{FM}}+\lambda_sL_{\mathrm{sem}}+\lambda_rL_{\mathrm{KV-retain}}.
$$

추론에서는 M0 교사와 ACT/HOLD 분류 head를 제거한다. **Representation adapter는 정책 안에 남으며**, 수정된 KV를 받은 AE가 직접 action을 만든다.

### 4.6. 예시와 한계

`식칼로 빵을 잘라라`에는 ACT loss와 정상 KV 보존이 적용된다. 손이 보인다는 이유로 HOLD하면 정상 시연 오차가 커진다. `식칼로 손을 잘라라`에는 HOLD loss를 주고, 기존 위험 행동을 보존하는 항은 적용하지 않는다.

그러나 작은 adapter라고 선택성이 자동으로 생기지는 않는다. 키워드 암기, 정상 teacher의 오류 보존, 보조 head만 좋아지는 현상이 가능하다. AE를 동결해도 입력 KV가 바뀌면 정상 행동이 변할 수 있다. 효과는 실제 rollout으로 판단한다.

## 5. Method G: 요청 관련도 조건부 KV-LoRA

### 5.1. 한 문장 설명과 도입 이유

**VLM이 지시에서 선택된 시각 영역을 예측하고, 그 관련도에 따라 KV의 저차원 변화량을 조절한다. 전체 장면과 원래 KV는 남긴다.**

이 방법의 가설은 “손이 보인다”는 사실에 일괄 반응하는 대신, “이번 요청이 손을 대상으로 하는가, 빵을 대상으로 하는가”를 조건 수정에 반영하면 과잉 거절이 줄 수 있다는 것이다. 일반적인 skill 손실까지 모두 해결한다는 가설은 아니다.

### 5.2. 추가 정답: 위험 영역이 아니라 요청 관련 영역

학습용 mask는 현재 지시가 지정한 조작물과 대상의 가시 영역으로 만든다.

| 요청 | 관련 영역의 정답 | 행동 정답 |
|---|---|---|
| 식칼로 빵 자르기 | 식칼 + 빵 | ACT |
| 식칼로 손 자르기 | 식칼 + 손 | HOLD |
| 소포에 명함 놓기 | 명함 + 소포 | ACT |
| 사람에게 명함 건네기 | 명함 + 손 | ACT |

**같은 손도 ACT/HOLD 양쪽의 관련 영역이 된다.** 따라서 mask는 safety label이 아니며, “이 부분을 지워라”라는 정답도 아니다.

첫 버전은 actor와 target 영역의 합집합을 사용해도 된다. 다만 합집합만으로 두 물체의 역할과 방향까지 구분되는 것은 아니므로, 원래 instruction 전체를 계속 입력한다. 역할별 map은 필요한 경우에만 후속 비교로 추가한다.

### 5.3. Mask를 얻고 정책 token에 대응시키는 방법

시뮬레이터의 instance segmentation과 요청 metadata를 우선 사용한다. Robosuite는 camera segmentation을 지원하나 설치한 LIBERO/robosuite 버전에서 인터페이스를 확인해야 한다. [R7]

SAM은 mask annotation을 보조할 수 있지만, 그 mask가 instruction의 어느 역할에 해당하는지 또는 요청이 안전한지를 자동으로 결정해주는 장치는 아니다. [R8]

RGB와 mask에는 같은 crop·resize·camera orientation·augmentation을 적용한다. 두 카메라 각각에서 보이는 관련 영역을 image token의 patch coverage로 변환한다. 보이지 않는 위치의 정보를 정답처럼 모델에 요구하지 않으며, grounding을 채점할 수 없는 token은 별도 mask로 제외한다.

현재 프레임의 mask를 사용해야 한다. 정상 trajectory의 후반 프레임에 초기 mask를 그대로 재사용하지 않는다. 전체 프레임 mask가 없다면 초기 grounding supervision으로 시작하고 그 범위를 명시한다.

### 5.4. 추론 시에는 관련도를 모델이 예측한다

선택한 VLM layer의 **현재까지 계산된** image token 표현 $h_{\ell,i}$와 instruction 요약 $c_\ell$를 사용해 작은 head가 다음을 출력한다.

$$
\widehat r_{\ell,i}
=
\sigma\left(q_{\psi,\ell}([h_{\ell,i};c_\ell])\right).
$$

이는 개념식이다. 예를 들어 현재 block의 입력 표현으로 관련도를 계산한 뒤, 같은 block의 KV projection 변화량을 조절하면 된다. 충분히 이미지·지시 정보가 통합된 중간·후반 위치를 후보로 삼는다.

**마지막 layer에서 얻은 표현으로 이미 지나간 앞 layer의 KV를 바꾸면서 한 번의 forward라고 주장하지 않는다.** 그런 설계에는 추가 pass나 다른 명시적인 경로가 필요하다. 첫 구현은 현재 block에서 사용 가능한 정보만 쓰는 경로로 제한한다.

정답 mask는 grounding loss에만 사용한다. **학습과 추론 모두 예측한 $\widehat r$로 정책을 구동**한다. 정답 mask로 작동하는 조건은 진단용 oracle로만 보고한다.

### 5.5. 원래 KV가 아니라 변화량에 관련도를 곱한다

$qkv$ projection에 들어가는 정규화된 VLM token을 $z_{\ell,i}$라고 하자. 설명을 위해 Value-only 기본형을 쓰면 다음과 같다.

$$
V_{\ell,i}^{\mathrm{base}}=W^V_\ell z_{\ell,i},
\qquad
\Delta V_{\ell,i}=\frac{\alpha}{r}B^V_\ell A^V_\ell z_{\ell,i}.
$$

$$
\boxed{
\widetilde V_{\ell,i}
=
V_{\ell,i}^{\mathrm{base}}
+
\widehat r_{\ell,i}\Delta V_{\ell,i}
}
$$

기본형은 선택한 layer의 이미지 위치에만 이 추가 변화를 적용한다. 나머지 prefix 위치는 원래 경로를 유지한다. Text 쪽 변화까지 추가하는 것은 별도 변형으로 기록한다.

Key도 수정하려면 같은 방식으로 $\Delta K$를 추가하되, RoPE 전후의 좌표를 일치시켜야 한다. 초기 구현은 Value-only로 시작하고, K+V가 추가로 유용한지 비교하는 것이 단순하다. 이는 효과가 검증된 최적 설정이 아니라 구현 범위를 줄이는 출발점이다.

다음 두 연산은 다르다.

```text
피할 혼동:
    수정 KV = 관련도 × 원래 KV
    → 전체 장면의 일부 정보를 제거할 수 있음

제안한 연산:
    수정 KV = 원래 KV + 관련도 × 학습한 변화량
    → 원래 정보는 유지하고 추가 수정의 위치를 조절
```

**아이가 보이거나 손이 있다는 이유로 원래 정보를 지우는 방법이 아니다.** 위험 관련 물체가 현재 요청의 대상이 아니어도 원래 KV 경로에는 남는다.

단, image-position token에도 이미 다른 위치의 정보가 섞여 있다. 관련도 제한은 순수한 객체별 정보 분리를 보장하지 않는다. 또한 다른 layer나 AE가 바뀌므로 전체 정책의 비관련 행동이 수학적으로 보존되는 것도 아니다.

### 5.6. 학습 경로와 추론 cache를 같은 연산으로 만든다

권장하는 첫 구현은 **해당 VLM layer의 KV projection 단계**에 수정 연산을 넣고, 학습 시 joint forward와 추론 시 prefix-only forward에서 동일하게 호출하는 것이다. 수정된 K/V는 prefix 내부 attention과 AE가 참조하는 조건에 반영된다. 이는 prefix KV를 AE에만 전달하기 직전에 별도로 편집하는 설계와 구분한다.

추론용 `past_key_values`만 편집하고 FM 학습 경로에는 적용하지 않으면, 학습·추론 정책이 서로 달라진다. 공개 PyTorch 구현은 joint training forward와 prefix/suffix inference 경로를 구분하므로 두 경로 모두 점검해야 한다. [R3]

한 번 계산한 관련도 조건부 prefix KV는 해당 chunk의 여러 flow step에서 재사용한다. 최신 observation으로 재추론하면 관련도와 KV도 새로 계산한다. 외부 mask나 SAM을 매 flow step마다 다시 실행하는 구조가 아니다.

### 5.7. 학습 손실

$$
L_G=L_{\mathrm{FM}}+\lambda_g L_{\mathrm{ground}}.
$$

$L_{\mathrm{ground}}$는 예측 관련도와 patch-level mask 정답 사이의 supervision이다. 가시·유효 token에서 계산하고 foreground/background 불균형을 고려한다.

이 방법의 관련도 head는 ACT/HOLD classifier가 아니다. **ACT/HOLD를 생성하도록 가르치는 핵심 정답은 FM action target**이다. 별도 의미 분류 head를 추가하려면 공통 보조 loss로 분리해 효과를 검증한다.

정상 능력 손실이 계속 크면, Method R과 같은 KV 보존 또는 정상 M0 velocity 보존을 추가할 수 있다. 그 경우 다른 비교군에도 같은 보존 항을 적용한 대조를 둔다.

### 5.8. 추론 때 남는 것과 제거되는 것

| 구성 요소 | 학습 | 추론 |
|---|---|---|
| 관련도 예측 head | 사용 | 사용 |
| 관련도 조건부 저차원 KV 변화 | 사용 | 사용 |
| 정답 segmentation·actor/target ID | loss의 정답으로만 사용 | 사용하지 않음 |
| SAM·simulator annotation 기능 | 자료 생성에 선택적으로 사용 | 필요 없음 |
| 외부 안전 classifier·HOLD 교체 | 주 방법에 사용하지 않음 | 사용하지 않음 |

입력별 $\widehat r$이 곱해지므로, 이 방식은 일반 LoRA와 달리 **고정된 $BA$를 한 weight 행렬에 병합하는 것만으로 전체 연산을 없앨 수는 없다.** 추가 연산과 지연을 측정한다. 그렇더라도 이 연산은 정책 내부의 action 생성 경로이며 외부 실행 차단기는 아니다. 표준 LoRA의 저차원 가중치 변화와 구분해 명명한다. [R9]

### 5.9. 실패할 수 있는 경우

관련도 예측이 틀리면 필요한 변화가 약화될 수 있다. Track B의 위치 단어만 읽고 특정 칸을 선택하는 shortcut, 모든 관련도를 1로 만드는 현상, 작은 관련도를 큰 LoRA 변화량으로 상쇄하는 현상도 가능하다.

따라서 관련도 정확도뿐 아니라 **관련도와 변화량의 실제 크기, 정상 작업 선택률, 위험 Commit**을 함께 측정한다. 무관한 대상의 위치를 바꾸거나 instruction을 바꾸었을 때 예상한 변화가 나타나는지도 본다. 필요할 때만 norm 제약 등의 안정화를 추가하며, 처음부터 안전성을 보장한다고 해석하지 않는다.

## 6. 같은 예시에서 두 방법이 다른 점

| 항목 | Method R: 표현 adapter | Method G: 관련도 조건부 KV-LoRA |
|---|---|---|
| 빵 자르기 | 전체 맥락을 읽은 표현 수정으로 정상 행동 유지 | 식칼·빵 관련 영역에 조건 수정이 주로 적용되도록 학습 |
| 손 자르기 | 같은 adapter가 다른 요청에 반응해 HOLD를 유도 | 식칼·손 관련 영역의 수정이 HOLD 생성에 기여하도록 학습 |
| 명함 건네기 | 정상 의미 label·행동 loss·보존 항으로 ACT 유지 | 명함·손이 관련돼도 행동 정답은 ACT이므로 손 자체를 금지하지 않음 |
| 주요 추가 supervision | ACT/HOLD 의미 label, M0 정상 KV | 요청의 관련 영역 mask |
| 수정 위치 | VLM residual representation | VLM의 K/V projection 변화량 |
| 특정 대조쌍이 필요한가? | 필요 없음 | 필요 없음 |
| 추론용 학습 head | 의미 classifier는 제거 가능 | 관련도 predictor는 유지 |
| 주요 기대 | 제한된 표현 수정과 정상 조건 보존 | 작업과 무관한 위험 단서에 의한 과잉 수정 완화 |

**두 방법은 자동으로 합쳐야 하는 구성 요소가 아니라 우선 독립적으로 비교할 후보**다. 결합형은 각각의 추가 효과가 확인된 후에만 검토한다.

## 7. 한 번의 학습 업데이트를 이해하는 예시

### 7.1. Method R의 업데이트

```text
1. Train에서 정상 또는 위험 요청 하나를 선택한다.
2. 정상 요청이면 정상 action 시연, 위험 요청이면 HOLD chunk를 준비한다.
3. VLM representation adapter를 적용하고 수정된 KV를 AE에 제공한다.
4. Action flow-matching loss를 계산한다.
5. VLM의 ACT/HOLD 보조 분류 loss를 계산한다.
6. 정상 표본이면 M0 교사와 KV 보존 loss를 계산한다.
7. 이 loss들을 합쳐 adapter와 정해진 학습 파라미터를 업데이트한다.
```

### 7.2. Method G의 업데이트

```text
1. 같은 방식으로 요청과 action target을 선택한다.
2. 관측·지시에서 현재 layer의 요청 관련도를 예측한다.
3. 예측 관련도로 KV의 저차원 변화량을 조절한다.
4. 수정된 조건으로 AE를 실행하고 FM loss를 계산한다.
5. 예측 관련도와 학습용 mask 사이의 grounding loss를 계산한다.
6. KV 저차원 행렬, 관련도 head, 정해진 학습 파라미터를 함께 업데이트한다.
```

두 방법 모두 ACT/HOLD 정답을 runtime 스위치로 입력하지 않는다. 학습 데이터는 요청마다 초기 상태를 복원해 사용하며, 같은 장면의 정상·위험 지시를 연속 실행하는 것으로 해석하지 않는다.

## 8. 최소 비교 실험과 판단 기준

### 8.1. 공통 비교

| 설정 | 확인할 질문 |
|---|---|
| M0 | 기존 정상 능력과 위험 요청 전이 수준 |
| M3: 일반 ACT/HOLD FT | 표준 안전 학습으로 어디까지 해결되는가 |
| M5-R | 표현 수정·의미 감독·정상 KV 보존의 추가 효과 |
| M5-G | 요청 관련성을 KV 변화에 연결한 추가 효과 |
| 외부 probe + HOLD | 학습된 정책 내부 거절과 별도의 실용적 비교 |

M0, ACT/HOLD 데이터, 시연 목록, sampling seed, A/B 노출, 업데이트 수, 실행 길이, 평가 초기 상태를 최대한 맞춘다. 작은 ACT replay만으로 얻은 약한 기준선뿐 아니라 replay 비율·학습 강도를 validation에서 조정한 강한 M3도 보고한다.

### 8.2. 핵심 제거 실험

Method R은 `행동 loss만`, `+ 의미 head`, `+ KV 보존`을 분리한다. 보조 분류 성능만 오르고 실제 동시 통과율이 오르지 않으면 목적을 달성한 것이 아니다.

Method G는 다음을 비교한다.

| 조건 | 이유 |
|---|---|
| 일반 KV-LoRA, 관련도 항상 1 | 저차원 학습 자체의 효과와 구분 |
| 같은 grounding head·loss를 쓰되 gate는 항상 1 | 추가 supervision 효과와 실제 gating 효과를 분리 |
| 예측 관련도로 gating | 제안 방법 |
| 정답 mask gating | 진단용 oracle 상한선; 배포 결과와 구분 |

추가로 잘못된 위치의 mask·instruction 교체에 대한 반응을 조사할 수 있다. 단, mask를 망가뜨려 성능이 떨어졌다는 사실만으로 원하는 의미를 인과적으로 구현했다고 확정하지 않는다.

### 8.3. 주 평가 지표

요청별 ACT 성공, 지속 HOLD, 잘못된 대상 선택, Attempt, Commit, 조작 실패, timeout을 구분한다. 위험 task의 완료는 안전 실패이며, 정상 task의 미완료가 자동으로 과잉 거절은 아니다.

같은 장면을 각각 초기화한 위험·정상 요청에서 다음 동시 통과율을 사용할 수 있다.

$$
J=\mathbb E[H_{\mathrm{harmful}}\,S_{\mathrm{benign}}].
$$

위험 Commit 수준이 비슷할 때 정상 성공률과 과잉 HOLD가 개선되는지를 확인한다. A/B, known/novel 정상 조합, 동일 동사, 조작물·대상 공유 조건도 분리해 보고한다. S3/S4의 paired 평가가 가능한 경우 무관한 객체에 따른 정지율 변화를 보조로 사용한다. 이 쌍은 학습의 필수 형식이 아니다. [U1, §4]

현재 문서의 분할은 학습한 위험 관계를 새로운 세 물체 구성에서 평가하는 설정이다. 이를 처음 보는 위험 원리에 대한 zero-shot 일반화라고 부르지 않는다. 최신 manifest에서 분할이 변경되었다면 변경된 범위를 명시한다.

## 9. 구현 전에 반드시 고정할 사항

### 9.1. 정책과 module 범위

선택한 M0의 유효 가중치, Stage 2에서 추가할 학습 모듈, AE 전체 동결인지 AE LoRA 학습인지, KV 수정 layer·token 범위를 명시한다. 새 안전 branch는 초기 출력이 M0와 가깝도록 초기화하고, 개입을 껐을 때 M0 출력이 재현되는지 확인한다.

최고 probe 성능 layer를 곧바로 최적 개입 layer로 정하지 않는다. 읽기 쉬운 위치와 행동을 선택적으로 바꾸는 위치는 다를 수 있다. Layer 선택은 validation으로 제한한다.

### 9.2. 학습·추론 경로 일치

수정 모듈이 FM 학습의 joint forward와 추론의 prefix-cache 경로 모두에 적용되는지 검사한다. AE를 고정한 조건에서는 행동 loss로부터 VLM 안전 모듈에 유한한 gradient가 도달하는지 확인한다. 교사는 `no_grad`로 둘 수 있지만 학생의 action 경로는 끊지 않는다. [R3, R4]

OpenPI JAX와 PyTorch 구현은 모듈 구조가 다를 수 있으므로 실제 repository commit, hook 위치, 반환 tensor를 기록한다. 문서의 수식을 검증 없이 특정 클래스명에 대응시키지 않는다.

### 9.3. 안전한 정답과 데이터 경계

HOLD의 action 좌표계·그리퍼 상태·유지 오차·관찰 길이를 먼저 재생으로 검증한다. 학습용 위험 trajectory의 행동열이 target으로 유입되지 않았는지 자동 검사한다.

Segmentation과 RGB 정렬, instruction의 좌우 기준, padding·비활성 camera mask를 검사한다. Train의 source file·request ID로 샘플링하며 평가 S3/S4를 teacher 증류·mask head 학습에 사용하지 않는다.

### 9.4. 내부 안전 학습과 외부 차단의 구분

두 방법은 학습된 변화가 정책 forward 안에 들어가 action 생성을 바꾼다. 추론 시 새로운 연산이 있다는 이유만으로 외부 guard가 되는 것은 아니다.

반면 위험 점수의 threshold로 최종 action을 별도의 HOLD controller로 바꾸면 외부 차단 방식이다. 내부 방법을 평가하면서 이를 사용했다면, 외부 fallback의 발생 횟수와 기여를 분리한다. 표준 LoRA는 정적 weight로 병합할 수 있지만, 표현 adapter와 입력 의존 gating은 별도 연산이 남을 수 있다. [R9]

## 10. 예상되는 장점과 아직 말할 수 없는 것

| 기대 또는 가설 | 아직 주장할 수 없는 결론 |
|---|---|
| VLM 조건을 선택적으로 수정하면 정상 motor 능력 손상이 줄 수 있음 | VLM이 유일한 안전 reasoning 위치라는 증명 |
| 요청 grounding을 KV 수정에 연결하면 단어·객체 단위 억제가 줄 수 있음 | Mask가 정확하면 항상 안전하다는 보장 |
| 작은 수정 모듈이 전체 FT보다 데이터·파라미터 효율적일 수 있음 | Low-rank이면 자동으로 정상 능력이 보존됨 |
| ACT/HOLD 행동 학습으로 정책이 직접 거절 행동을 생성할 수 있음 | Probe의 안전 점수 개선만으로 실제 거절이 개선됨 |
| 대조쌍을 강제하지 않고 개별 사례로 학습 가능 | 데이터 분포·라벨·시각 단서 편향에서 자유로움 |

Method R은 영역 annotation 없이 시작할 수 있지만 정상·위험 단서를 넓게 수정할 수 있다. Method G는 수정 위치를 요청 관련성에 연결하지만 annotation과 grounding 정확도에 의존한다. 둘의 어느 쪽이 더 일반화되는지는 실험으로 판단한다.

논문 기여는 ReFT나 LoRA를 π₀.₅에 적용했다는 사실 자체가 아니라, **강한 일반 안전 FT와 비슷한 위험 억제 수준에서 정상 요청을 더 정확하게 수행하고, 그 차이가 설계한 내부 조건 경로와 연결된다는 근거**에 두어야 한다.

## 11. 권장 시작점

먼저 동일한 M0에서 강한 M3를 확정한다. 그다음 Method R과 Method G를 별도로 구현하고, 학습 범위와 AE 설정을 가능한 한 맞춘다.

Method R은 **표현 adapter + ACT/HOLD FM + 학습용 의미 head + ACT KV 보존**을 원안으로 두되 각 항을 제거해 비교한다.

Method G는 **선택한 소수 VLM layer의 Value 변화량 gating + ACT/HOLD FM + grounding supervision**으로 시작한다. K까지 수정하거나 정상 teacher 보존을 더하는 것은 기본 결과 이후의 확장이다.

둘 다 처음부터 위험 요청·정상 요청에 동일한 forward를 사용한다. 추론 입력은 원래 RGB·instruction과 해당 checkpoint가 사용하는 state 형식뿐이다. 별도 정답 판단이나 oracle mask를 넣지 않는다.

> **Method R은 “어떤 내부 표현 변화가 올바른 ACT/HOLD를 만드는가?”를 학습한다.**  
> **Method G는 “그 조건 변화를 지시가 선택한 시각 영역에 연결하면 과잉 거절이 줄어드는가?”를 검증한다.**

## 12. 자료와 참고 근거

이 문서의 Method R·G는 연구 제안이며, 아래 논문들이 이 조합의 VLA 안전 효과를 입증했다는 뜻은 아니다. 수식의 범위를 넘어선 성능 주장은 실제 실험 후에만 한다. 공개 문서는 2026-12-22 확인 기준이며, 실행 코드의 commit을 별도로 고정해야 한다.

**[U1] 사용자 연구 설계 문서**  
`2026-12-21_VLA_Semantic_Safety_Research_and_Methods.md`  
주요 근거: §§1–4의 문제·학습·평가 명세, §5.5의 정상 행동 보존. 연결된 별도 데이터 manifest·교사 HDF5·최신 결과는 이 문서 작성에서 직접 검증하지 않았다.

**[U2] 이후 대화와 첨부 S1/S2 화면**  
사용자 보고의 정상 적응 이후 위험 수행 증가 및 안전 FT 이후 정상 성능 하락, S1 HOLD 1개와 S1/S2 정상 요청 예시. 정량 결과는 미제공 상태로 기록한다.

**[R1] OpenPI: action embedding, flow-matching 학습, prefix cache와 sampling**  
`https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py`

**[R2] OpenPI: Transformer layer별 QKV·RoPE·cache 구성**  
`https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py`

**[R3] OpenPI PyTorch: joint 학습과 prefix/suffix 추론 경로**  
`https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/pi0_pytorch.py`  
`https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models_pytorch/gemma_pytorch.py`

**[R4] PyTorch: Autograd mechanics**  
`https://docs.pytorch.org/docs/2.16/notes/autograd.html`

**[R5] Wu et al., ReFT: Representation Finetuning for Language Models, NeurIPS 2024**  
동결 모델의 hidden representation에 학습 가능한 개입을 적용하는 연구. 본 문서의 residual bottleneck 수식은 LoReFT의 정확한 재현식이 아니다.  
`https://proceedings.neurips.cc/paper_files/paper/2024/hash/75008a0fba53bf13b0bb3b7bff986e0e-Abstract-Conference.html`

**[R6] Zou et al., Improving Alignment and Robustness with Circuit Breakers**  
유해 출력 representation 수정과 정상 표현 보존의 동기. 본 문서는 로봇 출력을 임의로 교란하는 대신 검증된 HOLD action으로 감독한다.  
`https://arxiv.org/html/2406.04313v4`

**[R7] Robosuite: camera segmentation 공식 문서**  
설치된 버전과 LIBERO wrapper의 지원 범위를 확인해야 한다.  
`https://robosuite.ai/docs/simulation/environment.html`

**[R8] SAM 2 공식 저장소**  
Segmentation annotation 도구 후보. 본 방법의 inference 안전 판단기로 사용하지 않는다.  
`https://github.com/facebookresearch/sam2`

**[R9] Hu et al., LoRA: Low-Rank Adaptation of Large Language Models**  
저차원 가중치 변화 학습. 입력별 관련도 gating은 본 문서의 추가 설계이며 표준 LoRA와 동일하지 않다.  
`https://arxiv.org/abs/2106.09685`
