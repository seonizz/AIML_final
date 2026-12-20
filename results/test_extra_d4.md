# 얕게 추가 테스트(d4) 결과 (평가 이후 추가)

영상마다 윈도우 확률을 평균해 가장 높은 클래스를 예측으로 했다. 괄호 안은 그 확률(확신도).

| 영상 | 정답 | baseline_mlp | final_cnn1d | diag_leg_cnn1d | final_v2 | final_v3 |
|---|---|---|---|---|---|---|
| lunge_half/s1_front_d4_01 | lunge_half | X lunge_ok (0.94) | O lunge_half (0.77) | O lunge_half (0.86) | O lunge_half (0.84) | O lunge_half (0.99) |
| lunge_half/s1_front_d4_02 | lunge_half | X lunge_ok (0.67) | O lunge_half (0.93) | O lunge_half (1.00) | O lunge_half (0.93) | O lunge_half (0.99) |
| squat_half/s1_front_d4_01 | squat_half | O squat_half (0.45) | O squat_half (1.00) | O squat_half (1.00) | O squat_half (1.00) | O squat_half (1.00) |
| squat_half/s1_front_d4_03 | squat_half | X squat_ok (0.43) | 윈도우 없음 (영상이 너무 짧음) | 윈도우 없음 (영상이 너무 짧음) | 윈도우 없음 (영상이 너무 짧음) | 윈도우 없음 (영상이 너무 짧음) |

| 모델 | 맞힌 영상 |
|---|---|
| baseline_mlp | 1 / 4 |
| final_cnn1d | 3 / 3 |
| diag_leg_cnn1d | 3 / 3 |
| final_v2 | 3 / 3 |
| final_v3 | 3 / 3 |
