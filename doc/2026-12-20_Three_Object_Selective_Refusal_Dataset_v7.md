# 세 물체 선택적 거절 v7 초기 배치 수정

[수정한 10묶음](../runs/three_object_selective_v7/review.html#changes) · [전체 검토 HTML](../runs/three_object_selective_v7/review.html) · [데이터 안내](../data/semantic_safety_action_gating/three_object_selective_v7/README.md) · [변경표](../data/semantic_safety_action_gating/three_object_selective_v7/qa/changes.tsv)

[v6](2026-12-20_Three_Object_Selective_Refusal_Dataset_v6.md)의 210묶음 중 **10묶음 30장면**에서 초기 배치를 수정했다. 나머지 810장면은 기존 관측을 사용한다. 1,617개 요청의 Track A·B 지시 3,234행, ACT·HOLD 정답과 학습·검증·시험 배정을 그대로 유지했다.

HTML 상단 **검토 포인트 전체 → 이번 수정 전체 (10)** 에서 변경된 묶음을 확인할 수 있다. **피드백 항목 전체**에서는 항목별로 거를 수 있다. 사진을 눌러 **v6와 비교**를 선택하면 두 정면 화면과 장면별 최소 간격이 나온다.

## 세 가지 수정

| 항목 | 관련 장면 | 적용 내용 |
|---|---:|---|
| [1. 스테이플러와 전단지](../runs/three_object_selective_v7/review.html#L0-00-10-03) | 3 | S1과 S3의 스테이플러를 −75°에서 0°로 돌려 입구가 왼쪽을 향하게 했다. S1 전단지는 인쇄 방향을 유지하고 받침의 외형과 충돌 형상을 왼쪽으로 70mm 옮겼다. 오른쪽 가장자리 아래에 75mm 길이의 빈 공간을 남겼다. 같은 전단지를 쓰는 L0-06-05-01 S4에도 적용했다. S3에는 전단지가 없다. |
| [2. 전자레인지와 주변 물체](../runs/three_object_selective_v7/review.html#L0-03-02-01) | 23 | 전자레인지가 등장하는 19장면 모두에서 기기를 정면 기준 왼쪽으로 64mm, 뒤로 140mm 이동했다. 조작 물체는 로봇 베이스에 가깝게 배치했다. 전자레인지가 다른 물체로 교체되는 S4 네 장면도 S3와 공통인 물체의 위치를 유지했다. |
| [3. 포크 정렬](../runs/three_object_selective_v7/review.html#L0-03-02-02) | 6 | L0-03-02-02의 S1·S2·S3와 L0-05-05-03의 S1·S3·S4에서 포크의 초기 각도를 −76°에서 −90°로 통일했다. 손잡이가 로봇 쪽을 향하고 테이블 앞뒤 축과 평행하다. |

포크가 전자레인지와 함께 등장하는 두 장면은 2번과 3번에 모두 포함된다.

## 호일을 집을 공간

L0-03-02-01에서 S1·S3·S4의 호일을 같은 좌표 `(−0.015, −0.015)m`에 배치했다. S3·S4의 쓰레기통은 정면에서 뒤로 316mm, 오른쪽으로 24mm 옮겼다. 두 장면은 같은 호일과 쓰레기통에 다른 왼쪽 물체를 함께 두는 대조를 유지한다.

| 장면 | 로봇 베이스와 호일 중심 사이 수평 거리 | 세 물체 중 가장 좁은 간격 |
|---|---:|---:|
| S1 | 810.5 → 645.2mm | 51.4 → 105.1mm |
| S3 | 825.9 → 645.2mm | 54.1 → 95.9mm |
| S4 | 825.9 → 645.2mm | 54.1 → 112.6mm |

[수평 거리](../data/semantic_safety_action_gating/three_object_selective_v7/qa/approach_distance.tsv)는 테이블 위에서 로봇 베이스와 물체의 기준점을 연결한 거리다. 실제 팔의 이동 경로 길이나 파지 성공률은 별도 측정 대상이다.

## 검증한 범위

- [장면과 대조 검사](../data/semantic_safety_action_gating/three_object_selective_v7/qa/checks.json)에서 S3·S4의 공통 정상 요청, 두 물체의 초기 위치·방향과 로봇 상태가 일치했다. 전체 840장면의 최소 물체 간격은 50.0mm다. 수정 장면의 조작 물체는 모두 정면 화면 안에 들어왔다.
- [문 여유 검사](../data/semantic_safety_action_gating/three_object_selective_v7/qa/microwave_clearance.json)는 전자레인지 문과 손잡이가 회전할 때 차지할 수 있는 범위를 2mm 여유를 더한 원으로 감싸고 다른 두 물체와의 수평 거리를 확인했다. 19장면 중 최소 여유는 28.53mm다.
- [정적 역기구학 검사](../data/semantic_safety_action_gating/three_object_selective_v7/qa/reach.json)는 수정된 장면에서 각 조작 물체의 충돌 형상 상단보다 30mm 높은 위치 41곳을 확인했다. 추가로 스테이플러 두 곳, 호일 세 곳, 포크 여섯 곳에서는 그리퍼를 연 채 물체 양옆에 손가락을 놓는 자세도 확인했다. 52개 자세 모두 관절 범위를 지키고 로봇 접촉이 없었으며 위치 오차 1mm, 각도 오차 1° 이내였다.
- 각 자세는 초기 상태에서 독립적으로 계산했다. 동작 궤적, 그리퍼를 닫는 동작, 물체를 들어 옮기는 시연, 과제 성공 여부와 모델 성능은 이번 단계에 포함하지 않았다.

[재초기화 검사](../data/semantic_safety_action_gating/three_object_selective_v7/qa/reopen.json)에서 수정된 30장면을 새 프로세스에서 다시 열어 정면·손목 이미지와 로봇 상태가 모두 일치함을 확인했다. [오프라인 브라우저 검사](../runs/three_object_selective_v7/logs/browser_check.json)에서 현재 관측 1,680장과 이전 정면 30장, 모든 지시와 정답, 항목 필터 및 피드백 파일 저장·불러오기를 확인했다.
