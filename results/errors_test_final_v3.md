# 오답 분석: final_v3 (테스트 영상 7개, 윈도우 100개)

설정: cnn1d_max, 좌표 clean, 특징 leg+arm, 윈도우 2.9초

윈도우 정확도 0.990

## 가장 많이 헷갈린 클래스 쌍

| 정답 | 예측 | 윈도우 수 | 그 정답 클래스 윈도우 중 비율 |
|---|---|---|---|
| squat_ok | squat_half | 1 | 5.0% |

## 클래스별 recall (그 클래스의 윈도우 중 맞힌 비율)

| 클래스 | recall | 윈도우 수 |
|---|---|---|
| jack_half | 1.000 | 2 |
| jack_ok | 1.000 | 3 |
| lunge_half | 1.000 | 19 |
| lunge_ok | 1.000 | 38 |
| squat_half | 1.000 | 18 |
| squat_ok | 0.950 | 20 |

## 영상별 윈도우 정확도 (낮은 순)

| 영상 | 정답 | 정확도 | 윈도우 수 | 정답 클래스 확률 평균 |
|---|---|---|---|---|
| squat_ok/s1_mix_d1_01 | squat_ok | 0.95 | 20 | 0.87 |
| jack_half/s1_mix_d1_01 | jack_half | 1.00 | 2 | 0.79 |
| lunge_half/s1_mix_d1_01 | lunge_half | 1.00 | 19 | 0.97 |
| jack_ok/s1_mix_d1_01 | jack_ok | 1.00 | 3 | 0.85 |
| lunge_ok/s1_mix_d1_01 | lunge_ok | 1.00 | 20 | 1.00 |
| lunge_ok/s1_mix_d1_02 | lunge_ok | 1.00 | 18 | 1.00 |
| squat_half/s1_mix_d1_01 | squat_half | 1.00 | 18 | 0.98 |

## 틀린 구간 (원본 영상에서 다시 볼 부분)

- `squat_ok/s1_mix_d1_01` 7.0~9.9초: 정답 squat_ok → 예측 squat_half (윈도우 1개, 확신도 평균 0.80)
