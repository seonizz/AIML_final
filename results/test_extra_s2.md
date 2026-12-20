# 다른 사람(s2) 테스트 결과 (평가 이후 추가)

영상마다 윈도우 확률을 평균해 가장 높은 클래스를 예측으로 했다. 괄호 안은 그 확률(확신도).

| 영상 | 정답 | baseline_mlp | final_cnn1d | diag_leg_cnn1d | final_v2 | final_v3 |
|---|---|---|---|---|---|---|
| lunge_half/s2_mix_d3_01 | lunge_half | X jack_ok (0.32) | X lunge_ok (0.97) | O lunge_half (1.00) | O lunge_half (0.96) | O lunge_half (0.99) |
| lunge_ok/s2_mix_d3_01 | lunge_ok | O lunge_ok (0.84) | O lunge_ok (1.00) | O lunge_ok (0.99) | O lunge_ok (1.00) | O lunge_ok (1.00) |
| lunge_ok/s2_mix_d3_02 | lunge_ok | O lunge_ok (0.33) | O lunge_ok (1.00) | O lunge_ok (0.88) | O lunge_ok (1.00) | O lunge_ok (1.00) |
| squat_half/s2_mix_d3_01 | squat_half | X lunge_ok (0.52) | X squat_ok (1.00) | X squat_ok (1.00) | X squat_ok (1.00) | X squat_ok (0.65) |
| squat_ok/s2_mix_d3_01 | squat_ok | O squat_ok (0.51) | O squat_ok (1.00) | O squat_ok (1.00) | O squat_ok (1.00) | O squat_ok (1.00) |

| 모델 | 맞힌 영상 |
|---|---|
| baseline_mlp | 3 / 5 |
| final_cnn1d | 3 / 5 |
| diag_leg_cnn1d | 4 / 5 |
| final_v2 | 4 / 5 |
| final_v3 | 4 / 5 |
