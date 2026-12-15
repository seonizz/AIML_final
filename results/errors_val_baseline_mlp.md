# 오답 분석: baseline_mlp (검증 영상 6개, 윈도우 109개)

설정: mlp, 좌표 clean, 특징 raw, 윈도우 1.0초

윈도우 정확도 0.514

## 가장 많이 헷갈린 클래스 쌍

| 정답 | 예측 | 윈도우 수 | 그 정답 클래스 윈도우 중 비율 |
|---|---|---|---|
| squat_half | squat_ok | 17 | 68.0% |
| lunge_half | lunge_ok | 16 | 100.0% |
| squat_half | lunge_ok | 6 | 24.0% |
| squat_ok | lunge_ok | 4 | 13.8% |
| squat_ok | squat_half | 4 | 13.8% |
| jack_half | lunge_ok | 3 | 37.5% |
| jack_ok | lunge_ok | 2 | 28.6% |
| jack_half | jack_ok | 1 | 12.5% |

## 클래스별 recall (그 클래스의 윈도우 중 맞힌 비율)

| 클래스 | recall | 윈도우 수 |
|---|---|---|
| jack_half | 0.500 | 8 |
| jack_ok | 0.714 | 7 |
| lunge_half | 0.000 | 16 |
| lunge_ok | 1.000 | 24 |
| squat_half | 0.080 | 25 |
| squat_ok | 0.724 | 29 |

## 카메라 각도별 윈도우 정확도

| 카메라 각도 | 정확도 | 윈도우 수 |
|---|---|---|
| front | 0.617 | 47 |
| mix | 0.435 | 62 |

## 사람별 윈도우 정확도

| 사람 | 정확도 | 윈도우 수 |
|---|---|---|
| s1 | 0.658 | 76 |
| s2 | 0.182 | 33 |

## 촬영 조건별 윈도우 정확도

| 촬영 조건 | 정확도 | 윈도우 수 |
|---|---|---|
| d0 | 0.617 | 47 |
| d1 | 0.724 | 29 |
| d2 | 0.182 | 33 |

## 영상별 윈도우 정확도 (낮은 순)

| 영상 | 정답 | 정확도 | 윈도우 수 | 정답 클래스 확률 평균 |
|---|---|---|---|---|
| lunge_half/s1_front_d0_01 | lunge_half | 0.00 | 16 | 0.36 |
| squat_half/s2_mix_d2_01 | squat_half | 0.08 | 25 | 0.26 |
| jack_half/s2_mix_d2_01 | jack_half | 0.50 | 8 | 0.29 |
| jack_ok/s1_front_d0_01 | jack_ok | 0.71 | 7 | 0.37 |
| squat_ok/s1_mix_d1_01 | squat_ok | 0.72 | 29 | 0.54 |
| lunge_ok/s1_front_d0_01 | lunge_ok | 1.00 | 24 | 0.60 |

## 틀린 구간 (원본 영상에서 다시 볼 부분)

- `jack_half/s2_mix_d2_01` 0.0~1.0초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.62)
- `jack_half/s2_mix_d2_01` 1.5~2.5초: 정답 jack_half → 예측 jack_ok (윈도우 1개, 확신도 평균 0.57)
- `jack_half/s2_mix_d2_01` 3.0~4.5초: 정답 jack_half → 예측 lunge_ok (윈도우 2개, 확신도 평균 0.62)
- `jack_ok/s1_front_d0_01` 0.0~1.0초: 정답 jack_ok → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.60)
- `jack_ok/s1_front_d0_01` 3.0~4.0초: 정답 jack_ok → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.49)
- `lunge_half/s1_front_d0_01` 0.0~8.5초: 정답 lunge_half → 예측 lunge_ok (윈도우 16개, 확신도 평균 0.60)
- `squat_half/s2_mix_d2_01` 0.0~2.0초: 정답 squat_half → 예측 lunge_ok (윈도우 3개, 확신도 평균 0.62)
- `squat_half/s2_mix_d2_01` 1.5~7.0초: 정답 squat_half → 예측 squat_ok (윈도우 10개, 확신도 평균 0.64)
- `squat_half/s2_mix_d2_01` 6.5~8.0초: 정답 squat_half → 예측 lunge_ok (윈도우 2개, 확신도 평균 0.49)
- `squat_half/s2_mix_d2_01` 7.5~9.5초: 정답 squat_half → 예측 squat_ok (윈도우 3개, 확신도 평균 0.59)
- `squat_half/s2_mix_d2_01` 10.0~12.5초: 정답 squat_half → 예측 squat_ok (윈도우 4개, 확신도 평균 0.69)
- `squat_half/s2_mix_d2_01` 12.0~13.0초: 정답 squat_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.56)
- `squat_ok/s1_mix_d1_01` 0.0~2.5초: 정답 squat_ok → 예측 lunge_ok (윈도우 4개, 확신도 평균 0.52)
- `squat_ok/s1_mix_d1_01` 7.5~10.0초: 정답 squat_ok → 예측 squat_half (윈도우 4개, 확신도 평균 0.55)
