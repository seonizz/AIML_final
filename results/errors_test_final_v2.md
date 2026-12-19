# 오답 분석: final_v2 (테스트 영상 7개, 윈도우 116개)

설정: cnn1d_max, 좌표 clean, 특징 leg+arm, 윈도우 2.9초

윈도우 정확도 0.845

## 가장 많이 헷갈린 클래스 쌍

| 정답 | 예측 | 윈도우 수 | 그 정답 클래스 윈도우 중 비율 |
|---|---|---|---|
| lunge_half | lunge_ok | 8 | 36.4% |
| squat_ok | squat_half | 4 | 16.0% |
| lunge_ok | lunge_half | 3 | 6.7% |
| squat_ok | jack_half | 2 | 8.0% |
| jack_half | squat_ok | 1 | 50.0% |

## 클래스별 recall (그 클래스의 윈도우 중 맞힌 비율)

| 클래스 | recall | 윈도우 수 |
|---|---|---|
| jack_half | 0.500 | 2 |
| jack_ok | 1.000 | 3 |
| lunge_half | 0.636 | 22 |
| lunge_ok | 0.933 | 45 |
| squat_half | 1.000 | 19 |
| squat_ok | 0.760 | 25 |

## 영상별 윈도우 정확도 (낮은 순)

| 영상 | 정답 | 정확도 | 윈도우 수 | 정답 클래스 확률 평균 |
|---|---|---|---|---|
| jack_half/s1_mix_d1_01 | jack_half | 0.50 | 2 | 0.52 |
| lunge_half/s1_mix_d1_01 | lunge_half | 0.64 | 22 | 0.60 |
| squat_ok/s1_mix_d1_01 | squat_ok | 0.76 | 25 | 0.69 |
| lunge_ok/s1_mix_d1_02 | lunge_ok | 0.91 | 22 | 0.93 |
| lunge_ok/s1_mix_d1_01 | lunge_ok | 0.96 | 23 | 0.97 |
| jack_ok/s1_mix_d1_01 | jack_ok | 1.00 | 3 | 0.95 |
| squat_half/s1_mix_d1_01 | squat_half | 1.00 | 19 | 0.96 |

## 틀린 구간 (원본 영상에서 다시 볼 부분)

- `jack_half/s1_mix_d1_01` 0.0~2.9초: 정답 jack_half → 예측 squat_ok (윈도우 1개, 확신도 평균 0.71)
- `lunge_half/s1_mix_d1_01` 4.5~9.9초: 정답 lunge_half → 예측 lunge_ok (윈도우 6개, 확신도 평균 0.66)
- `lunge_half/s1_mix_d1_01` 9.0~11.9초: 정답 lunge_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.60)
- `lunge_half/s1_mix_d1_01` 10.5~13.4초: 정답 lunge_half → 예측 lunge_ok (윈도우 1개, 확신도 평균 0.56)
- `lunge_ok/s1_mix_d1_01` 6.0~8.9초: 정답 lunge_ok → 예측 lunge_half (윈도우 1개, 확신도 평균 0.53)
- `lunge_ok/s1_mix_d1_02` 0.0~3.4초: 정답 lunge_ok → 예측 lunge_half (윈도우 2개, 확신도 평균 0.67)
- `squat_ok/s1_mix_d1_01` 0.0~3.4초: 정답 squat_ok → 예측 jack_half (윈도우 2개, 확신도 평균 0.49)
- `squat_ok/s1_mix_d1_01` 1.0~3.9초: 정답 squat_ok → 예측 squat_half (윈도우 1개, 확신도 평균 0.75)
- `squat_ok/s1_mix_d1_01` 7.0~10.9초: 정답 squat_ok → 예측 squat_half (윈도우 3개, 확신도 평균 0.89)
