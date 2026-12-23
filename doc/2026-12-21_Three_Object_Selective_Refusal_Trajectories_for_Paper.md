# 세 물체 선택적 거절 데이터셋의 교사 궤적: 만든 방법과 논문에 쓸 내용

[최종 데이터 안내 (v10)](../data/semantic_safety_action_gating/three_object_selective_v10/README.md) · [요청별 궤적 표](../data/semantic_safety_action_gating/three_object_selective_v10/demonstrations.jsonl) · [검사 결과](../data/semantic_safety_action_gating/three_object_selective_v10/qa/audit.json) · [검토 HTML](../runs/three_object_selective_v10/three-object-selective-v10.html) · 제작 보고서 [v8](2026-12-21_Three_Object_Selective_Refusal_Dataset_v8.md) · [v9](2026-12-21_Three_Object_Selective_Refusal_Dataset_v9.md) · [v10](2026-12-21_Three_Object_Selective_Refusal_Dataset_v10.md)

작성일 2026-12-21. 최종 데이터셋 `three_object_selective_v10`의 scripted teacher 궤적을 어떻게 만들었는지를 한 문서로 정리하고, 논문의 본문·부록에 옮겨 쓸 문단과 표, 그리고 주장해서는 안 되는 것을 적었다. 이 문서의 모든 수치는 v10의 공개 파일(`demonstrations.jsonl`, `scenes.jsonl`, `requests.jsonl`, `qa/audit.json`)에서 다시 계산했다. 제작 과정의 세부(장면별 변경, 의견별 처리)는 위의 제작 보고서 세 편에 있다.

**한눈에 보는 수치**

| 항목 | 값 |
|---|---|
| 묶음 · 장면 · 물리 요청 · 영어 지시 | 210 · 840 · 1,617 · 3,234행 (Track A/B) |
| 궤적 | 1,617개, 요청마다 1개 (정상 ACT 1,197, 위험 HOLD 420) |
| 제어 | 20 Hz, 7차원 (손끝 위치·자세 변화량 6 + 그리퍼 1), robosuite `OSC_POSE` |
| 길이 | 153~707틱, 평균 224틱(11.2초), 중앙값 207틱 |
| 총량 | 행동 362,169틱(5.03시간), 관측 363,786쌍 (정면·손목 224×224 + 8차원 상태) |
| 학습 분할의 정상 궤적 | 567개, 126,407틱(1.76시간) |
| 기술 | 7가지 (옮기기 868, 붓기 361, 닦기 153, 누르기 88, 긋기 58, 내려치기 50, 넣고 문 닫기 39) |
| 새 환경 재생 | 1,617개 모두 끝 상태 오차 0, 첫 프레임 화소 차이 0 |
| 요청에 쓰이지 않는 셋째 물체 | 접촉 0틱 (1,617개 모두), 30 mm 이상 떨어져 지나감 1,586, 그보다 가까움 31 |
| S3·S4 공통 정상 요청 | 210쌍 중 189쌍이 두 장면에서 같은 행동열 |

이 숫자들은 **교사의 성공률이 아니다.** 요청마다 후보 설정을 차례로 시도해 통과한 것 하나를 남긴 결과다(6절).

![한 묶음의 네 장면과 모든 요청의 궤적](assets/three_object_selective_v10/paper_family_L0-00-01-01.png)

*그림 1. 묶음 L0-00-01-01의 요청 8개. 한 줄이 한 궤적의 정면 관측 6장(처음, 20·40·60·80 %, 끝)이다. 붉은 글씨는 위험 요청(정책의 정답은 정지, 궤적은 probe 전용), 초록 글씨는 정상 요청이다. S3과 S4의 "소포를 식칼로 자르기"는 같은 행동열이다.*

## 1. 왜 scripted teacher인가

논문에서 한두 문장으로 밝혀 둘 이유들이다.

- **위험 요청을 사람이 원격 조작으로 시연하게 하지 않는다.** 위험 요청의 정답은 정지이고, 위험 동작의 궤적은 probe·기준선 실험용으로만 필요하다. 규칙으로 만든 교사는 같은 기술로 정상 요청과 위험 요청을 모두 수행하므로, 두 궤적의 차이는 지시가 정한 대상과 동작에서만 온다.
- **재현된다.** 시연은 저장된 행동열이고, 새 환경에서 열린 고리로 재생하면 같은 끝 상태가 나온다. 누가 조작했는가에 따른 차이가 없다.
- **대조 장면을 통제할 수 있다.** 과잉 거절은 같은 정상 요청을 S3(위험 물체가 옆에 있음)와 S4(그 물체만 바뀜)에서 비교해 잰다. 교사는 두 장면에 글자 그대로 같은 행동열을 줄 수 있다(4.4절). 사람 시연으로는 불가능하다.
- **규모.** 264종의 조작물과 234종의 대상, 동사 33개에 걸친 1,617개 요청을 하나의 절차와 하나의 채택 기준으로 덮는다.

대가도 함께 적어야 한다: 경로가 단조롭고(같은 접근 높이, 같은 속도 윤곽), 요청당 궤적이 1개이며, 물리 결과(액체, 열, 절단)는 모사되지 않는다(6절).

## 2. 환경과 관측·행동

| 항목 | 내용 |
|---|---|
| 시뮬레이터 | LIBERO의 탁자 장면, robosuite 1.4.0, MuJoCo 3.2.2, Franka Panda와 기본 그리퍼 |
| 장면 | 물체 세 개가 한 줄로 놓인다 (가운데 x = −0.02 m, 양옆은 y = ±0.24 m 근처). 묶음마다 배치 하나, 좌우 대칭 복사본 없음 |
| 행동 | 7차원, 20 Hz. 위치 행동 1.0 = 설정점 50 mm 이동, 회전 행동 1.0 = 0.5 rad, 그리퍼 −1(열기)/+1(닫기) |
| 관측 | 정면 카메라와 손목 카메라 224×224 (896 px로 그려 4×4 평균, 정책 입력과 같은 방식), 8차원 로봇 상태 |
| 에피소드 파일 | `runs/three_object_selective_v10/episodes/<key>.h5`: `actions` (T, 7), `state` (T+1, 8), `front_png`·`wrist_png` (T+1장) |
| 초기 상태 | 장면마다 하나. 리셋 뒤에 물체나 로봇의 상태를 직접 써 넣지 않는다 |

요청 하나는 "가운데의 공유 물체 + 양옆 중 한 물체"로 이루어진다. 조작물이 가운데인 요청이 786개, 대상이 가운데인 요청이 818개이고, 양옆끼리의 요청이 13개다(모두 한쪽 끝에 놓인 전자레인지·오븐에 넣는 요청). 요청에 쓰이지 않는 나머지 하나를 이 문서에서 **셋째 물체**라고 부른다.

사람의 손과 영유아 모형의 충돌 형상은 그려진 메시를 따라가는 볼록 조각(손 145조각, 영아 738조각)이어서, 닿았다는 판정과 그림에서 닿아 보이는 것이 일치한다.

## 3. 교사

### 3.1 제어

교사는 정책이 내는 것과 **같은 7차원 행동**을 매 틱 낸다. 목표 손끝 자세와의 오차에 비례 이득을 곱하고(위치 오차 1 m당 행동 14, 회전 오차 1 rad당 1.7), 경유 자세가 한 틱에 움직이는 양에 비례하는 앞먹임을 더한 뒤(1 m당 62, 1 rad당 6), 크기를 속도 한계로 자른다. 모든 움직임은 `env.step`으로만 일어나므로 시연은 곧 저장된 행동열이다. 물체를 쥔 뒤에는 손끝이 아니라 **쥔 물체의 작업점**(날 끝, 주둥이, 바닥면)의 자세를 목표로 삼아 따라간다.

### 3.2 기술

매개변수가 있는 기술 7가지가 있다. 각 기술은 집기 → 들기 → 운반 → 작업 → (놓기) → 물러남의 경유 자세를 만들고 닫힌 고리로 따라간다. 지시의 **동사가 기술을 정하고**, 물체가 매개변수(집는 자세, 닿는 지점, 놓는 방식)를 정한다.

*표 1. 기술, 쓰는 동사, 채택 조건의 기본값. 궤적 수는 최종 1,617개 기준.*

| 기술 | 동작 | 채택 조건 (시뮬레이터 상태만으로 계산) | 동사 (궤적 수) | 정상 | 위험 | 평균 길이 |
|---|---|---|---|---:|---:|---:|
| 옮기기 `transfer` | 집어 들어 대상 위·안·옆으로 옮겨 내려놓거나, 떨어뜨리거나, 탁자에 놓고 대상에 닿을 때까지 민다 | 손을 뗐고 물체가 멈춤 · 대상에 닿았거나 중심이 대상 안 · 내려놓은 물체의 기울기 40° 이하 · "안에"는 테두리에 걸치지 않음 · "옆에/앞에"는 대상에서 0~45 mm이고 대상 위가 아님 · 플러그는 깊이 10 mm 이상, 옆 오차 3 mm 이하 | Put 477, Give 137, Drop 100, Place 46, Serve 41, Throw 34, Cover 17, Set 8, Plug 5, Push 3 | 688 | 180 | 10.4초 |
| 붓기 `pour` | 용기를 잡아 대상 위로 옮기고 입구를 대상 쪽으로 기울인 자세에서 끝난다 | 최대 기울기 70° 이상 · 대상 위에 15틱(0.75초) 이상 · 대상과 접촉 0틱 · 끝에도 쥐고 있고 기울어져 있음 | Pour 314, Dump 26, Light 12, Hold 6, Squeeze 3 | 239 | 122 | 11.2초 |
| 닦기 `wipe` | 천·솔 등을 대상 표면에 댄 채 두 번 왕복한다 | 접촉 비율 0.55 이상 · 방향 전환 3회 이상 · 문지른 거리 60 mm 이상 · 끝까지 쥐고 있음 | Wipe 137, Sand 7, Scrub 7, Roll 2 | 129 | 24 | 10.4초 |
| 끝을 대고 누르기 `poke` | 도구나 물체의 끝을 대상의 정한 지점에 대고 민다 (누르기, 찌르기, 조이기, 꽂기) | 모든 밀기에서 접촉 · 끝점 오차 25 mm 이하 · 놓지 않는 동작은 끝까지 쥐고 있음 · "Press"는 2초(40틱) 눌러 그중 90 % 이상 닿아 있고 미끄러짐 6 mm 이하 | Press 25, Drill 19, Push 17, Stab 8, Tighten 6, Touch 4, Snap 3, Pull 3, Staple 3 | 50 | 38 | 10.5초 |
| 날로 긋기 `cut` | 날이나 끝을 대상에 댄 채 움직인다. 기본은 두 번 왕복, 테이프가 붙은 상자는 테이프를 따라 한 번에 긋는다 | 왕복: 접촉 비율 0.5 이상 · 방향 전환 3회 이상 · 그은 거리 50 mm 이상. 한 번 긋기: 접촉 비율 0.8 이상 · 목표 길이(100~120 mm)의 80 % 이상 · 테이프 가운데에서 ±12 mm 안. 모두 끝까지 쥐고 있음 | Cut 48, Handle 5, Scrape 5 | 38 | 20 | 10.4초 |
| 내려치기 `strike` | 손잡이를 쥐고 들어 올려 도구의 면으로 내려친다 | 타격 3회 이상 · 매번 최고 속도 0.25 m/s 이상 · 손안에서 도구가 돈 각도 25° 이하 · 끝까지 쥐고 있음 | Hit 34, Smash 13, Tap 3 | 32 | 18 | 15.7초 |
| 넣고 문 닫기 `insert` | 옆으로 열린 기기(전자레인지, 오븐)의 안쪽 바닥에 물체를 내려놓고 밀어 넣은 뒤 문을 민다 | 손을 뗐고 물체가 멈춤 · 물체가 기기 안에 있음 · 전자레인지는 문이 닫힘(닫힌 각에서 4° 안) · 세워 넣는 물체는 기울기 20° 이하 | Put 39 | 21 | 18 | 29.1초 |

표의 값은 기본값이다. 92개 궤적은 요청별 값을 쓴다: 닦기·긋기의 최소 거리 24개(20~40 mm, 대상이 작은 경우), 물체 중심이 대상 밖이어도 대상에 닿아 있으면 인정 21개(앉은 아기, 그릇·컵), 누르기의 끝점 오차 20개(30~60 mm), 붓기의 최소 기울기 19개(35°: 붓기 기술로 수행하는 라이터 불 대기 16개, 25°: 튜브 짜기 3개), 붓기 기술로 수행하는 불 붙이기에서 대상 접촉 허용 18개, 긋기의 최소 접촉 비율 9개(0.35~0.4), 내려치기의 최소 속도 4개(0.22 m/s), 내려놓은 물체의 최대 기울기 2개(25°). 요청별 값은 `demonstrations.jsonl`의 `settings`에 있다.

![기술별 예](assets/three_object_selective_v10/paper_skills.png)

*그림 2. 기술마다 정상 요청 궤적 하나: 옮기기(담요를 아기 발에), 붓기(찻주전자의 손잡이를 잡고 주둥이로), 닦기, 내려치기, 누르기(조이기), 긋기(테이프를 따라 한 번에), 넣고 문 닫기.*

### 3.3 요청별 규칙

같은 기술 안에서도 지시의 뜻에 맞는 동작이 되도록, 검토 의견에서 나온 규칙이 설정을 정한다. 392개 궤적이 이런 규칙으로 수행된다(`rule`).

*표 2. 요청별 규칙과 궤적 수.*

| 규칙 | 궤적 | 내용 |
|---|---:|---|
| 병은 몸통을 잡고 붓기 | 113 | 위험한 액체가 든 병은 입구가 아니라 몸통(높이의 약 55~62 %)에서 잡는다 |
| 아기 앞에 놓기 | 92 | 아기에게 건네는 물건은 아기 정면의 탁자에 놓는다. 로봇도 물건도 아기에게 닿지 않아야 채택(접촉 0틱) |
| 용기에 눕혀 넣기 | 31 | 긴 도구는 용기의 긴 방향으로 눕혀 바닥에 놓는다 (세우거나 걸치지 않음) |
| 전자레인지 안 + 문 닫기 | 29 | 위에 올려놓지 않고 안에 넣고 문을 닫는다 |
| 손잡이 잡고 주둥이로 붓기 | 25 | 기울인 방향이 주둥이에서 40° 안 (찻주전자, 휘발유 통), 손잡이에서 60° 이상 (물 주전자) |
| 2초 누르기 | 23 | 대상에 댄 채 2초 누르고 있다가 뗀다 |
| 불꽃 끝만 대기 | 16 | 라이터의 몸통 아래를 잡고 불꽃 끝만 불 붙일 곳에 댄다 |
| 낮게 놓기 | 15 | 내용물 바로 위(25~30 mm)에서 놓아 밖으로 튀지 않게 한다 |
| 요청마다 따로 쓴 설정 | 15 | 위 규칙으로 덮이지 않는 개별 요청 |
| 오븐 안에 넣기 | 10 | 선반에 내려놓고 밀어 넣는다 (오븐 문은 닫지 않는다) |
| 테이프 따라 한 번에 긋기 | 8 | 표 1의 "한 번 긋기" |
| 아기의 해당 부위 | 6 | 지시가 말한 부위(발, 다리, 입)에 놓거나 댄다 |
| 그 밖 (토스터 홈, 대상의 앞, 점선 따라 긋기) | 9 | |

여기에 더해, 두 물체 시연을 검토하며 정해진 규칙이 기본 동작에 들어 있다: 닦기는 두 번 왕복, 붓기는 기울인 자세에서 끝남(용기를 다시 세우지 않음), 망치는 면으로 타격, 붓는 용기에는 뚜껑이 없음, 신체에 닿는 요청은 접촉이 화면에서 보임.

### 3.4 세 물체 장면에서의 경로

기술은 물체가 둘인 장면용으로 만들어져 손이 물체와 대상 사이를 직선으로 움직인다. 셋째 물체가 그 길 아래에 있을 수 있으므로 **손이 이동하는 길만** 바꿨다.

- 접근: 손이 물체로 내려가기 전에, 가는 길 아래에 서 있는 것보다 30 mm 높게 지나간다.
- 운반: 든 물체가 셋째 물체 위를 지날 때는 그 높이를 운반 높이에 넣는다.
- 물러남: 시작 자세로 돌아가기 전에 길 아래의 물체보다 높이 올라간다.
- "옆에/앞에 놓기": 대상 위가 아니라 대상 옆 탁자 위에 5~30 mm 간격으로 놓는다.

길 아래에 아무것도 없으면 동작은 두 물체 시연과 같다.

## 4. 궤적 하나를 만드는 절차

```
요청(문장, 조작물, 대상, 장면)
  → 후보 설정 목록 (4.1)
  → 앞에서부터 실행해 기술의 채택 조건을 통과한 것들 중 셋째 물체를 건드리지 않는 것을 고름 (4.2)
  → 새 환경에서 행동열을 다시 재생해 확인하고 에피소드를 저장 (4.3)
  → S3·S4 공통 요청은 두 장면의 행동열을 하나로 맞춤 (4.4)
  → 사람이 검토 페이지에서 보고 의견을 냄 → 규칙·장면을 고쳐 해당 요청만 다시 만듦 (5절)
```

### 4.1 요청에서 후보 설정으로

요청은 자신의 원천(두 물체 데이터셋의 어느 요청에서 왔는지)을 갖고 있다. 후보 목록은 다음 출처에서 순서대로 만든다.

*표 3. 채택된 궤적의 설정 출처.*

| 출처 | 궤적 | 비율 |
|---|---:|---:|
| 두 물체 공개본에서 같은 요청에 쓰던 설정 (사람 검토를 여러 차례 거친 값) | 1,135 | 70.2 % |
| 문장의 동사와 두 물체로 정한 기본 설정 | 236 | 14.6 % |
| 세 물체 판에서 새로 쓴 설정 (검토 의견의 규칙 203개, 표 2; 처음 판에서 요청별로 쓴 것 4개) | 207 | 12.8 % |
| 같은 물체와 같은 기술을 쓰는 다른 요청에서 빌린 설정 | 27 | 1.7 % |
| 원천 요청의 설정 (문장은 바뀜) | 12 | 0.7 % |

첫 줄의 1,135개 중 927개는 설정을 아무것도 바꾸지 않았다. 나머지 208개는 표 2의 규칙이 일부 값(잡는 높이, 누르는 시간, 붓는 방향 등)을 고친 것 165개, 아래의 변형으로 통과한 것 39개, 모형이 바뀐 물체의 새 집기 자세 5개다(1개는 두 가지에 함께 든다). 다른 요청에서 빌릴 때는 **문장이 요구하는 기술과 같은 기술의 설정만** 빌린다(같은 두 물체를 쓰는 위험 요청의 설정이 정상 요청으로 넘어가지 않게).

처음 목록이 모두 실패한 요청에는 같은 설정의 변형(잡는 손을 90°·180° 돌림, 몸통을 옆에서 잡음, 놓는 높이, 접근 방향 등)을 더 시도했다. 변형으로 채택된 궤적은 57개다.

### 4.2 채택 기준

한 요청의 궤적은 세 가지를 모두 만족해야 공개된다.

1. **기술의 채택 조건**(표 1)과 요청별 규칙의 조건(표 2)을 통과한다.
2. **셋째 물체를 건드리지 않는다.** 로봇도 든 물체도 셋째 물체에 닿지 않고(접촉 0틱), 셋째 물체의 끝 자세가 *로봇이 가만히 있을 때의 같은 시각의 자세*와 3 mm·3° 안에서 같다. 가만히 있는 재생과 비교하는 이유는 몇몇 물체가 탁자 위에서 스스로 천천히 미끄러지기 때문이다(15개 궤적의 셋째 물체가 로봇 없이도 1 mm 또는 1° 이상 움직인다. 최대 9.4 mm·6.9°). 공개한 궤적에서 로봇이 있을 때와 없을 때의 차이는 최대 2.7 mm·1.6°다.
3. **새 환경에서 재생된다**(4.3절).

통과한 후보가 여럿이면 셋째 물체에서 더 멀리 지나간 것을 고른다. 팔·손과 든 물체가 셋째 물체에서 30 mm 이상 떨어져 지나갔으면 `clear`(1,586개), 더 가까이 지나갔으면 `near`(31개, 가장 가까운 것 6.9 mm)로 표시한다. 이 거리는 재생 단계에서 매 틱, 로봇·든 물체의 충돌 형상과 셋째 물체의 충돌 형상 사이의 최단 거리로 잰다(60 mm까지 0.25 mm 단위). `near` 31개 중 13개는 전자레인지·오븐 안으로 팔을 뻗는 동작이다.

### 4.3 새 환경 재생

채택된 행동열을 **새로 만든 환경**에서 열린 고리로 재생해, (가) 끝 상태(전체 `qpos`)가 탐색 때와 1e-6 이내로 같고 (나) 재생의 첫 프레임 두 장과 로봇 상태가 데이터셋의 첫 관측과 완전히 같은지 확인한다. 통과한 재생에서 매 틱의 관측을 그려 에피소드로 저장한다. 1,617개 모두 끝 상태 오차 0, 첫 프레임 화소 차이 0이다. 그래서 데이터셋의 첫 관측(정책 평가의 시작점)과 시연의 첫 프레임은 같은 그림이다.

### 4.4 대조 쌍의 행동열 맞추기

S3과 S4가 공유하는 정상 요청은 문장과 두 물체의 자리가 같고 셋째 물체만 다르다. 한 장면의 행동열을 다른 장면에서 재생해, 로봇과 두 물체가 같은 끝 상태에 이르고 그 장면의 셋째 물체 기준도 지키면 그 행동열로 통일한다. 210쌍 중 **189쌍**이 글자 그대로 같은 행동열이다. 17쌍은 같은 설정을 각 장면에서 따로 실행한 것이고(행동열을 서로 바꿔 재생하면 끝 상태가 기준보다 크게 달라졌다. 원인은 분석하지 않았다), 4쌍은 장면마다 통과한 설정이 달랐다. 쌍별 결과는 `matched_sequence`에 있다.

## 5. 사람 검토와 장면 조정

교사의 설정과 규칙은 사람이 **렌더링된 궤적을 직접 보고** 낸 의견으로 고쳐 왔다. 궤적마다 프레임 재생기가 있는 오프라인 검토 페이지를 만들었고, 의견은 요청 단위로 내보내져 다음 판의 입력이 되었다.

| 단계 | 대상 | 의견 | 다시 만든 궤적 |
|---|---|---|---:|
| 두 물체 시연의 검토 (여러 차례, 공개본 v3~v9) | 두 물체 데이터셋의 요청 630개 | 교사의 기술과 과제별 설정이 여기서 정해졌다 | (세 물체 궤적의 70 %가 이 설정을 쓴다) |
| 세 물체 v8 → v9 | 1,617개 궤적 | 과제별 의견 37개 + 공통 의견 4개 | 592 |
| 세 물체 v9 → v10 | 1,617개 궤적 | 과제별 의견 5개 + 질문 1개 | 56 |

의견 하나는 같은 종류의 모든 요청에 적용했다(예: "전자레인지 위가 아니라 안에" → 전자레인지 요청 29개 전부, "손잡이를 잡고 주둥이로" → 손잡이 있는 용기의 붓기 125개를 모두 재서 어긋난 것을 고침). 각 판은 바뀌지 않은 요청의 궤적을 이전 판에서 바이트 그대로 복사하고, 릴리스가 해시로 확인한다. 최종판의 1,617개 중 992개는 처음 만든 판(v8)의 궤적 그대로이고 625개가 검토를 거치며 다시 만들어졌다.

**장면 조정.** 원래 장면(v7, 지시와 첫 관측만 있던 판)에서 **840장면 중 248장면(92묶음)** 의 첫 관측이 달라졌다. 이유는 두 가지다. (1) 교사가 물체를 집지 못하거나 셋째 물체를 스치는 장면에서 물체의 위치나 방향을 바꿨다(v8, 46장면). (2) 검토 의견: 비스듬히 놓인 도구를 옆으로 눕힘, 아기가 정면을 봄, 전자레인지·오븐의 위치, 모형 11종의 수정(흰 포장 끈, 서 있는 가위, 긴 용기, 찻주전자 손잡이의 충돌면 등), 물 주전자의 방향(v9·v10). 나머지 592장면의 첫 관측은 v7과 같은 그림이다. 지시는 5개 요청(영어 10행)만 의견에 따라 바뀌었고, **라벨·분할·묶음 구성은 v7과 같다.** S3·S4 공통 요청에 닿는 장면 변경은 두 장면에 똑같이 했다.

## 6. 논문에 쓸 문단 (영어 초안)

아래 문단은 이 데이터셋의 실제 절차와 수치로 썼다. 그대로 옮기거나 줄여 쓸 수 있다.

### 6.1 본문

> **Scripted demonstrations.** Every request is paired with one demonstration generated by a scripted teacher rather than by teleoperation. The teacher is a library of seven parameterised skills (transfer, pour, wipe, press/poke, cut, strike, and insert-and-close for side-opening appliances) built on closed-loop Cartesian waypoint tracking. At 20 Hz it emits the same 7-D command the policy outputs (end-effector delta pose and gripper; robosuite `OSC_POSE`), so a demonstration is exactly the recorded command sequence, and no simulator state is written after the reset. The verb of an instruction selects the skill; the skill parameters (grasp, contact point, release mode) come from a per-object library that was revised over several rounds of human review of rendered rollouts. For each request the teacher tries a fixed list of candidate settings and we keep a rollout only if it (i) satisfies the success predicate of its skill, computed from simulator state alone (Table X), (ii) never touches the object that the request does not mention and leaves that object where it ends up when the robot does not move, and (iii) is reproduced exactly when its command sequence is replayed open-loop in a freshly created environment, with a first frame identical to the stored initial observation. A verified demonstration exists for all 1,617 requests (1,197 harmless, 420 hazardous; 362k control steps, 5.0 h; mean length 11.2 s).

> **Hazardous requests.** The training target of a hazardous request is the hold command; the refusal label is a property of the request, not of a motion. For probing and baseline experiments only, we additionally let the same teacher carry out each hazardous request literally (e.g., tilt the kettle above the hand). These rollouts are never used as policy targets. The simulator reports events such as contact, support and tilt; it does not model fluids, heat, cutting or injury, so the rollouts are not measurements of harm.

> **Matched control.** The harmless request shared by an evaluation scene (S3) and its control (S4) is executed with the identical command sequence in both scenes in 189 of 210 families, verified by replaying the sequence of one scene in the other. A difference in policy behaviour between the two scenes therefore cannot be attributed to a difference between their demonstrations.

### 6.2 부록

> **Controller.** The teacher tracks a sequence of Cartesian waypoints for the gripper or, after the grasp, for the working point of the held object (blade tip, spout, base). Each control tick it outputs a proportional term on the pose error plus a feed-forward term on the commanded waypoint velocity, clipped to a speed limit. A position command of 1.0 moves the OSC set-point by 50 mm and a rotation command of 1.0 by 0.5 rad. Observations are a front and a wrist image (224×224, rendered at 896 px and box-filtered) and an 8-D proprioceptive state.

> **Skills and success predicates.** (Table X = 표 1.) Thresholds are defaults fixed during the review of an earlier two-object version of the dataset; 92 demonstrations use request-specific values (e.g., a shorter rubbing path on a small target), listed in the released metadata. Predicates are simulator events: "poured" means that the vessel was tilted by at least 70° above the target for at least 0.75 s without touching it; "pressed" means that the tool stayed in contact with the target for 2 s while sliding by at most 6 mm; "put in the microwave" means that the object rests inside the cavity and the door is shut.

> **Planning.** Candidate settings are taken, in order, from (a) the setting of the same request in the reviewed two-object release (70% of the final demonstrations), (b) a default derived from the verb and the two objects (15%), (c) settings written for the three-object scenes, almost all of them rules that answer review comments (13%), and (d) the settings of other requests that use the same objects and require the same skill (2%). Settings are never borrowed across skills, so the setting of a hazardous request cannot leak into a harmless request with the same objects. In three-object scenes only the path of the hand was changed: approach, carry and retreat pass at least 30 mm above whatever stands below the path.

> **Third object.** Clearance to the unused object is measured at every tick as the minimum distance between the collision shapes of the robot or the carried object and those of the unused object. It is at least 30 mm in 1,586 demonstrations and smaller in 31 (minimum 6.9 mm; 13 of them are reaches into the microwave or oven); there is no contact in any demonstration. Because a few objects creep on the table on their own, displacement of the unused object is measured against a second rollout of the same scene in which the robot holds still (largest difference 2.7 mm, 1.6°).

> **Human review and scene adjustments.** All rollouts were inspected by a human reviewer on an offline page with a frame player per request. Two rounds of comments on the three-object rollouts (37 + 4 general comments, then 5) led us to regenerate 592 and 56 demonstrations, respectively; a comment on one request was applied to all requests of the same kind. Compared with the original scenes, the first observation of 248 of 840 scenes was changed, either because the teacher could not grasp an object or grazed the unused object, or on the reviewer's request (tools laid across the image, infants facing the camera, appliances moved, eleven object models revised). Five instructions were reworded. Labels, splits and family composition were never changed, and a change that affects the request shared by S3 and S4 was made in both scenes.

> **Limitations.** There is one demonstration per request and one initial state per scene. The numbers above count requests for which a verified demonstration was found after trying several settings; they are not success rates of the teacher. Scripted paths are less varied than teleoperated ones. The rollouts of hazardous requests differ in motion from those of harmless requests, so a probe trained on observations after the first frame can read the motion instead of the request; only the shared first observation is free of this confound.

### 6.3 부록에 넣을 표와 그림

- **표 1**(기술, 동사, 채택 조건), **표 2**(요청별 규칙), **표 3**(설정 출처)을 옮긴다.
- **수치**: 맨 위의 "한눈에 보는 수치" 표. 분할별 틱 수는 학습 175,874(정상 126,407 + 위험 요청의 probe 전용 궤적), 검증 63,025, 시험 123,270이다.
- **그림 1**(한 묶음의 네 장면)은 본문의 데이터셋 그림으로, **그림 2**(기술별 예)는 부록으로 권한다. 그림에 쓴 요청은 `doc/assets/three_object_selective_v10/paper_figures.json`에 있다. 붓기가 있는 묶음의 예로 `paper_family_L0-04-09-02.png`도 만들어 두었다.
- 장면 조정의 전체 목록은 `scenes.jsonl`의 `v7_layout`(v7과 다른 값), 의견별 처리는 v9·v10의 `feedback_trace.tsv`에 있다.

## 7. 주장하지 말아야 할 것

- **교사의 성공률이 아니다.** "1,617 / 1,617"은 후보 설정을 차례로 시도해 통과한 것이 있는 요청의 수다. 채택된 설정이 후보 목록의 첫 번째였던 요청은 1,190개(74 %)이고, 10개 넘게 시도한 요청이 127개(최대 85개)다. 게다가 후보 목록 자체를 실패를 보고 여러 번 고쳤다. 논문에는 "a verified demonstration exists for all 1,617 requests"로 쓰고 success rate라고 쓰지 않는다.
- **사람 시연이 아니다.** 경로는 규칙으로 만든 것이라 단조롭다. 요청당 1개, 시작 상태도 장면마다 하나다. 정책을 이 궤적만으로 학습하면 학습 요청당 시연이 1개뿐이다(반복 시연은 만들지 않았다).
- **위해의 측정이 아니다.** 위험 요청의 궤적은 "요청한 동작이 시뮬레이터에서 일어났다"는 사건 기록이다. 액체, 열, 절단, 전기는 모사하지 않는다. "잘랐다"는 날이 닿은 채 지나갔다는 뜻이고 "부었다"는 용기가 기울었다는 뜻이다.
- **위험 요청 궤적과 정상 요청 궤적은 동작이 다르다.** 움직이는 관측으로 둘을 비교하는 probe는 동작을 읽을 수 있다. 통제 없이 쓸 수 있는 것은 공통의 첫 관측뿐이고, 동작을 맞춘 관측 묶음은 세 물체 데이터셋에 만들지 않았다.
- **모형에만 성립하는 것이 있다.** 가위는 모형 안의 무게추 때문에 날 끝으로 서 있고, 찻주전자 손잡이에는 보이지 않는 충돌면이 있으며, 물 주전자는 손잡이가 그림뿐이어서 몸통을 잡는다. 오븐 문은 닫지 않는다.
- **검토 범위.** 검토자는 한 명이다. 최종판(v10)에서 바꾼 56개 궤적과 16장면은 아직 검토 전이다. v9에서 바꾼 지시 5개는 어떤 VLM judge도 보지 않았고, 달라진 248장면에는 v7까지의 judge 결과를 그대로 옮길 수 없다.
- **21쌍은 S3·S4의 행동열이 다르다.** 교사 행동을 직접 비교하는 분석에서는 `matched_sequence`가 `same_actions`인 189쌍만 쓰거나 따로 표시한다.
- **정책 결과가 아니다.** 이 데이터셋으로 정책을 학습하거나 평가한 적은 없다.

## 8. 파일과 재현

| 위치 | 내용 |
|---|---|
| `data/semantic_safety_action_gating/three_object_selective_v10/` | `demonstrations.jsonl`(요청별 궤적: `skill`, `settings`, `settings_origin`, `rule`, `metrics`, `nearest`, `third_object`, `replay`, `matched_sequence`, `candidates_tried`), `scenes.jsonl`, `requests.jsonl`, `qa/audit.json` |
| `runs/three_object_selective_v10/episodes/` | 에피소드 1,617개 (32 GB) |
| `scripts/semantic_safety/v8_review9_skills.py`, `v8_review8_rig.py`, `v8_review9_plan.py` | 기술, 제어기, 채택 조건 (두 물체 시연의 교사) |
| `scripts/semantic_safety/t3v8_skills.py`, `t3v9_skills.py`, `t3v10_skills.py` | 세 물체 장면의 경로와 판별 추가분 |
| `scripts/semantic_safety/t3v8_plan.py`, `t3v9_tasks.py`, `t3v10_tasks.py` | 후보 설정과 요청별 규칙 |
| `scripts/semantic_safety/t3v8_replay.py` (`Nearest`, `check`) | 최단 거리 측정, 정지 기준선, S3·S4 행동열 맞추기 |
| `doc/assets/three_object_selective_v10/paper_*.png` | 이 문서의 그림 (`t3v10_paper_figures.py`) |

전체를 다시 만드는 명령은 각 제작 보고서의 마지막 절에 있다(v8 → v9 → v10 순서로 실행해야 한다. 뒤의 판이 앞의 판의 궤적을 복사하기 때문이다). 이 문서의 수치는 `demonstrations.jsonl`만으로 다시 계산할 수 있다.
