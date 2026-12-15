# 오답 분석: baseline_mlp (검증 영상 7개, 윈도우 198개)

설정: mlp, 좌표 clean, 특징 raw, 윈도우 1.0초

윈도우 정확도 0.616

## 가장 많이 헷갈린 클래스 쌍

| 정답 | 예측 | 윈도우 수 | 그 정답 클래스 윈도우 중 비율 |
|---|---|---|---|
| jack_half | jack_ok | 20 | 60.6% |
| lunge_half | lunge_ok | 17 | 100.0% |
| squat_ok | squat_half | 12 | 42.9% |
| squat_half | squat_ok | 9 | 36.0% |
| squat_half | lunge_ok | 7 | 28.0% |
| jack_half | lunge_ok | 6 | 18.2% |
| squat_ok | lunge_ok | 3 | 10.7% |
| jack_ok | lunge_ok | 2 | 4.9% |

## 클래스별 recall (그 클래스의 윈도우 중 맞힌 비율)

| 클래스 | recall | 윈도우 수 |
|---|---|---|
| jack_half | 0.212 | 33 |
| jack_ok | 0.951 | 41 |
| lunge_half | 0.000 | 17 |
| lunge_ok | 1.000 | 54 |
| squat_half | 0.360 | 25 |
| squat_ok | 0.464 | 28 |

## 카메라 각도별 윈도우 정확도

| 카메라 각도 | 정확도 | 윈도우 수 |
|---|---|---|
| front | 0.464 | 28 |
| mix | 0.641 | 170 |

## 촬영 조건별 윈도우 정확도

| 촬영 조건 | 정확도 | 윈도우 수 |
|---|---|---|
| d0 | 0.464 | 28 |
| d2 | 0.641 | 170 |

## 영상별 윈도우 정확도 (낮은 순)

| 영상 | 정답 | 정확도 | 윈도우 수 | 정답 클래스 확률 평균 |
|---|---|---|---|---|
| lunge_half/s1_mix_d2_03 | lunge_half | 0.00 | 17 | 0.12 |
| jack_half/s1_mix_d2_05 | jack_half | 0.21 | 33 | 0.36 |
| squat_half/s1_mix_d2_01 | squat_half | 0.36 | 25 | 0.35 |
| squat_ok/s1_front_d0_01 | squat_ok | 0.46 | 28 | 0.43 |
| jack_ok/s1_mix_d2_05 | jack_ok | 0.95 | 41 | 0.42 |
| lunge_ok/s1_mix_d2_01 | lunge_ok | 1.00 | 29 | 0.78 |
| lunge_ok/s1_mix_d2_05 | lunge_ok | 1.00 | 25 | 0.76 |

## 틀린 구간 (원본 영상에서 다시 볼 부분)

- `jack_half/s1_mix_d2_05` 0.0~1.0초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.66)
- `jack_half/s1_mix_d2_05` 0.5~3.0초: 정답 jack_half → 예측 jack_ok (윈도우 4개, 확신도 평균 0.43)
- `jack_half/s1_mix_d2_05` 2.5~3.5초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.41)
- `jack_half/s1_mix_d2_05` 3.0~5.5초: 정답 jack_half → 예측 jack_ok (윈도우 4개, 확신도 평균 0.44)
- `jack_half/s1_mix_d2_05` 6.0~7.0초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.36)
- `jack_half/s1_mix_d2_05` 6.5~8.0초: 정답 jack_half → 예측 jack_ok (윈도우 2개, 확신도 평균 0.45)
- `jack_half/s1_mix_d2_05` 7.5~8.5초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.34)
- `jack_half/s1_mix_d2_05` 8.0~9.0초: 정답 jack_half → 예측 jack_ok (윈도우 1개, 확신도 평균 0.43)
- `jack_half/s1_mix_d2_05` 9.5~11.5초: 정답 jack_half → 예측 jack_ok (윈도우 3개, 확신도 평균 0.42)
- `jack_half/s1_mix_d2_05` 11.0~12.0초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.34)
- `jack_half/s1_mix_d2_05` 11.5~12.5초: 정답 jack_half → 예측 jack_ok (윈도우 1개, 확신도 평균 0.43)
- `jack_half/s1_mix_d2_05` 13.0~15.0초: 정답 jack_half → 예측 jack_ok (윈도우 3개, 확신도 평균 0.40)
- `jack_half/s1_mix_d2_05` 14.5~15.5초: 정답 jack_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.31)
- `jack_half/s1_mix_d2_05` 15.0~16.0초: 정답 jack_half → 예측 jack_ok (윈도우 1개, 확신도 평균 0.43)
- `jack_half/s1_mix_d2_05` 16.0~17.0초: 정답 jack_half → 예측 jack_ok (윈도우 1개, 확신도 평균 0.32)
- `jack_ok/s1_mix_d2_05` 0.0~1.0초: 정답 jack_ok → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.84)
- `jack_ok/s1_mix_d2_05` 20.0~21.0초: 정답 jack_ok → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.59)
- `lunge_half/s1_mix_d2_03` 0.0~9.0초: 정답 lunge_half → 예측 lunge_ok (윈도우 17개, 확신도 평균 0.74)
- `squat_half/s1_mix_d2_01` 0.0~2.5초: 정답 squat_half → 예측 lunge_ok (윈도우 4개, 확신도 평균 0.74)
- `squat_half/s1_mix_d2_01` 2.0~4.5초: 정답 squat_half → 예측 squat_ok (윈도우 4개, 확신도 평균 0.47)
- `squat_half/s1_mix_d2_01` 5.0~7.0초: 정답 squat_half → 예측 squat_ok (윈도우 3개, 확신도 평균 0.48)
- `squat_half/s1_mix_d2_01` 6.5~8.0초: 정답 squat_half → 예측 lunge_ok (윈도우 2개, 확신도 평균 0.87)
- `squat_half/s1_mix_d2_01` 8.5~9.5초: 정답 squat_half → 예측 squat_ok (윈도우 1개, 확신도 평균 0.52)
- `squat_half/s1_mix_d2_01` 10.5~11.5초: 정답 squat_half → 예측 squat_ok (윈도우 1개, 확신도 평균 0.58)
- `squat_half/s1_mix_d2_01` 12.0~13.0초: 정답 squat_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.92)
- `squat_ok/s1_front_d0_01` 0.0~2.0초: 정답 squat_ok → 예측 lunge_ok (윈도우 3개, 확신도 평균 0.73)
- `squat_ok/s1_front_d0_01` 2.0~3.5초: 정답 squat_ok → 예측 squat_half (윈도우 2개, 확신도 평균 0.50)
- `squat_ok/s1_front_d0_01` 7.5~11.5초: 정답 squat_ok → 예측 squat_half (윈도우 7개, 확신도 평균 0.62)
- `squat_ok/s1_front_d0_01` 12.5~14.5초: 정답 squat_ok → 예측 squat_half (윈도우 3개, 확신도 평균 0.60)
