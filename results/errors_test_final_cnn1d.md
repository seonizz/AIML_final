# 오답 분석: final_cnn1d (테스트 영상 7개, 윈도우 116개)

설정: cnn1d, 좌표 clean, 특징 angle+arm, 윈도우 2.9초

윈도우 정확도 0.819

## 가장 많이 헷갈린 클래스 쌍

| 정답 | 예측 | 윈도우 수 | 그 정답 클래스 윈도우 중 비율 |
|---|---|---|---|
| lunge_half | lunge_ok | 13 | 59.1% |
| squat_ok | squat_half | 3 | 12.0% |
| squat_half | squat_ok | 2 | 10.5% |
| jack_half | jack_ok | 1 | 50.0% |
| squat_ok | jack_half | 1 | 4.0% |
| squat_ok | lunge_ok | 1 | 4.0% |

## 클래스별 recall (그 클래스의 윈도우 중 맞힌 비율)

| 클래스 | recall | 윈도우 수 |
|---|---|---|
| jack_half | 0.500 | 2 |
| jack_ok | 1.000 | 3 |
| lunge_half | 0.409 | 22 |
| lunge_ok | 1.000 | 45 |
| squat_half | 0.895 | 19 |
| squat_ok | 0.800 | 25 |

## 영상별 윈도우 정확도 (낮은 순)

| 영상 | 정답 | 정확도 | 윈도우 수 | 정답 클래스 확률 평균 |
|---|---|---|---|---|
| lunge_half/s1_mix_d1_01 | lunge_half | 0.41 | 22 | 0.50 |
| jack_half/s1_mix_d1_01 | jack_half | 0.50 | 2 | 0.56 |
| squat_ok/s1_mix_d1_01 | squat_ok | 0.80 | 25 | 0.79 |
| squat_half/s1_mix_d1_01 | squat_half | 0.89 | 19 | 0.88 |
| lunge_ok/s1_mix_d1_01 | lunge_ok | 1.00 | 23 | 1.00 |
| jack_ok/s1_mix_d1_01 | jack_ok | 1.00 | 3 | 0.81 |
| lunge_ok/s1_mix_d1_02 | lunge_ok | 1.00 | 22 | 1.00 |

## 틀린 구간 (원본 영상에서 다시 볼 부분)

- `jack_half/s1_mix_d1_01` 0.0~2.9초: 정답 jack_half → 예측 jack_ok (윈도우 1개, 확신도 평균 0.34)
- `lunge_half/s1_mix_d1_01` 0.0~2.9초: 정답 lunge_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.53)
- `lunge_half/s1_mix_d1_01` 5.0~13.4초: 정답 lunge_half → 예측 lunge_ok (윈도우 12개, 확신도 평균 0.80)
- `squat_half/s1_mix_d1_01` 0.0~3.4초: 정답 squat_half → 예측 squat_ok (윈도우 2개, 확신도 평균 0.69)
- `squat_ok/s1_mix_d1_01` 0.0~2.9초: 정답 squat_ok → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.57)
- `squat_ok/s1_mix_d1_01` 0.5~3.4초: 정답 squat_ok → 예측 jack_half (윈도우 1개, 확신도 평균 0.59)
- `squat_ok/s1_mix_d1_01` 7.0~10.9초: 정답 squat_ok → 예측 squat_half (윈도우 3개, 확신도 평균 0.94)
