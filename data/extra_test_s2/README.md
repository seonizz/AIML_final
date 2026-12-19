# 다른 사람 테스트 (평가 이후 추가, 12/19)

- 사람 s2: 학습·검증·기존 테스트에 없는 사람. 관절 좌표 공개에 동의함. 원본 영상은 올리지 않는다
- 장소: 학습(방)·기존 테스트(d1)와 다른 실내 공간. 촬영 세션 d3
- 한 번 녹화한 영상을 동작별로 6개 구간으로 나눈 것이다
- 라벨은 `config.LABEL_RULES` 기준으로 측정값(무릎 굽힘의 95 백분위수)에서 정했다

| 파일 | 측정값 | 라벨 |
|---|---|---|
| squat_ok/s2_mix_d3_01 | 125° | squat_ok |
| squat_half/s2_mix_d3_01 | 63° | squat_half (2.8초. 3초 윈도우보다 짧아 마지막 자세를 이어 붙여 윈도우 1개를 만든다) |
| lunge_ok/s2_mix_d3_01 | 117° | lunge_ok |
| lunge_ok/s2_mix_d3_02 | 124° | lunge_ok |
| lunge_half/s2_mix_d3_01 | 51° | lunge_half |
| _borderline/s2_mix_d3_lunge | 90° | 기준 사이(80~90°)라 정답을 정할 수 없어 점수에서 뺌 |

평가: `python scripts/eval_extra_test.py` → `results/test_extra_s2.md`

이 영상들은 `final_cnn1d` 의 실패 원인을 찾는 데 썼다(실험 E6). 그래서 여기서 나온 결과는 독립된 테스트 점수가 아니다.
학습(`raw_keypoints/`)과 기존 테스트(`test_keypoints/`)에는 넣지 않았다.
