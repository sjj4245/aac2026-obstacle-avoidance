# obstacle_avoidance_node

LiDAR로 정적 장애물을 인식해 회피하고, 장애물이 없는 구간에서는 인코스(안쪽) 라인을
주행하도록 `pure_pursuit_node`에 경로를 보내는 Python 노드다. 기존 패키지와 설정
(Pure Pursuit 속도·가속, `/path/center`, local planner)은 수정하지 않는다.

## 실행

```bash
# AAC Container
cd /ros_ws && colcon build --base-paths src/aac_2026/planning/obstacle_avoidance_node
source /ros_ws/install/setup.bash

cd /ros_ws/src/aac_2026
./stop.sh
./start.sh --obstacles --controller-path /avoidance/local_path/body
# 다른 터미널
ros2 launch obstacle_avoidance_node obstacle_avoidance.launch.py
```

RViz: `Student Avoidance Path`(= `/avoidance/local_path/global`)를 켜고, 필요하면
`/avoidance/predicted_path`(Path, 예측 주행 궤적)와 `/avoidance/obstacles`(MarkerArray)를 추가한다.

## 입출력

| 방향 | 토픽 | 비고 |
|---|---|---|
| 입력 | `/scan` | SensorDataQoS. frame → `base_footprint`는 TF(정적)로 변환 |
| 입력 | `/odom_gt` | 차량 pose. scan 시각의 pose를 보간해 사용 |
| 입력 | `/path/left`, `/path/center`, `/path/right` | Transient Local. 시작 시 1회 기준 라인 생성 |
| 입력 | `/local_path/body` | 100 Hz 발행 트리거(제어 주기를 기본 주행과 동일하게 유지) |
| 출력 | `/avoidance/local_path/body` | Pure Pursuit 입력(전방 5 m, 0.2 m 간격) |
| 출력 | `/avoidance/local_path/global` | 같은 점/순서의 map 경로 |
| 출력 | `/avoidance/predicted_path`, `/avoidance/obstacles` | 시각화 |

## 알고리즘

1. **기준 라인(시작 시 1회)** — 중심선을 Frenet 축(s, d)으로 삼고 도로 폭 `lo(s)..hi(s)`를
   계산한다. 안쪽 경계에서 `차폭/2 + boundary_margin + inside_margin` 떨어진 인코스 라인
   `d_line`을 매끄럽게 만든다.
2. **Pure Pursuit 보정** — Pure Pursuit는 2 m 앞 점을 보고 따라가므로 경로와 실제 궤적이
   다르다(보정 전 인코스 라인은 안쪽 경계를 최대 0.33 m 침범하는 것으로 예측). 그래서
   `tracking.py`에서 같은 제어 법칙과 자전거 모델(후륜축 = base_footprint − 0.40 m)로
   주행을 예측하고, 두 가지를 반복한다.
   - 예측 궤적이 `d_line`을 따르도록 명령 라인 `d_cmd`를 사전 보정한다.
   - 예측 차체가 경계에 너무 가까운 구간은 `d_line`을 바깥쪽으로 민다.
3. **온바디 인식(매 scan)** — scan을 `base_footprint` 좌표로 변환한다. NaN/Inf와 범위 밖
   값은 제거한다. 그다음 scan 시각의 pose로 map에 놓고, 도로 경계 안쪽
   (`road_edge_margin`) 점만 남긴다. 벽은 경계 밖 0.25 m 이상에 있으므로 제외된다.
   각도 순서 기반으로 군집화하고 추적하며, 2회 연속 검출되면 확정한다. 차량 뒤로
   지나간 장애물은 해제한다. 보이는 면만 관측되므로 최소 길이·폭을 가정한다(폭은 양방향).
4. **회피 후보(20 Hz)** — 장애물마다 좌/우 통과를 고른다. 전환 길이 `ramp_lengths`와
   오버슈트 `overshoot_offsets` 조합으로 `d_cmd`에 raised-cosine 이동을 더한다. 각 후보는
   **현재 pose에서 Pure Pursuit 주행을 예측**하고, 차체 둘레 10점과 장애물 모서리로
   경계·장애물 간격을 검사한다.
   - 경계 침범 또는 장애물 간격 < 0.05 m: 불가
   - 0.05 / 0.10 m 미만: 비용 증가
   - 비용이 가장 작은 후보를 고르며, 이전에 고른 통과 방향을 바꾸면 비용을 준다.
5. **안전** — 기준 라인 없음, odom 0.5 s 또는 scan 1.0 s 초과, 가능한 후보 없음 중 하나라도
   해당하면 **빈 Path**를 발행해 Pure Pursuit가 정지하게 한다. 트리거가 끊겨도 watchdog이
   10 Hz로 발행을 이어간다.

## 주요 파라미터 (`config/obstacle_avoidance.yaml`)

| 파라미터 | 기본값 | 의미 |
|---|---|---|
| `line_type` / `inside_ratio` | inside / 1.0 | `center`, 또는 중심선과 인코스 사이 비율 |
| `inside_margin` | 0.10 | 안쪽 경계와의 추가 여유 |
| `boundary_margin` | 0.05 | 경계 여유(목표). 침범(0 m 미만)은 불가 |
| `obstacle_clearance` / `obstacle_hard_clearance` | 0.10 / 0.05 | 장애물 여유 목표 / 최소 |
| `pp_*`, `rear_axle_offset` | 2.0, 0.80, 0.524, 0.05, 0.40 | `pure_pursuit.yaml` 값의 **복사본**(예측용). PP 설정을 바꾸면 같이 바꾼다 |
| `ramp_lengths`, `overshoot_offsets` | [3.0, 2.4, 1.8, 1.4], [0, 0.1, 0.2, 0.3] | 회피 후보 |

## 검증 결과 (Gazebo, 기본 장애물 배치)

| 실행 | 랩타임 | 충돌 | 경계 침범 | 최소 간격 |
|---|---|---|---|---|
| 기본 주행(중심선, 장애물 없는 월드) | 35.0 s | (같은 위치에 장애물이 있었다면 왼쪽 장애물과 충돌) | 0 | 경계 0.118 m |
| 본 노드(장애물 월드, 인코스) | 41.1 s(정지 출발 포함), 37.8 s, 37.7 s | 0 | 0 | 왼쪽 장애물 0.162 m, 오른쪽 장애물 0.254 m, 안쪽 경계 0.081 m |

- 왼쪽(안쪽 차로) 장애물은 안쪽 벽에 가려 약 3.7–4.3 m 앞에서 처음 검출된다.
  오프라인 폐루프 시험에서는 검출 거리가 3.0 m까지 줄어도 0.13 m 이상의 간격으로 회피했다.
- 회피 1회 계획 시간은 평균 3–16 ms다.

## 한계 및 랩타임 작업

- `pure_pursuit_node`의 곡률 추정(`pointCurvature`)은 실제 곡률의 약 절반이다.
  그래서 실제 곡률이 약 0.5 이하이면 항상 1.0 m/s로 달린다. 중심선은 거의 전 구간이
  최고 속도인 반면, 본 노드의 명령 라인(`d_cmd`)은 보정으로 생긴 굴곡 때문에 일부 구간에서
  감속한다(평균 0.90 m/s). 랩타임을 개선하려면 명령 라인의 곡률을 이 기준 아래로 제한하고,
  `planner.plan`의 후보 비용(proxy)에 예측 구간 시간을 추가한다.
- 장애물 검출이 매우 늦어 가능한 후보가 없으면 정지하고, 그 자리에서 재출발하지 못할 수 있다.
- 장애물 크기 가정(`min_obstacle_length/width`)은 보이지 않는 면을 보수적으로 메우기 위한
  것으로, 장애물 위치를 외우는 것이 아니다.

## 테스트

```bash
cd /ros_ws/src/aac_2026/planning/obstacle_avoidance_node && python3 -m pytest -q test/
```
