# 얕게 추가 테스트 (평가 이후 추가, 12/20)

- 사람 s1(본인), 촬영 세션 d4. 장소는 학습 데이터(d2)와 같은 방이고 날짜와 옷이 다르다. 원본 영상은 올리지 않는다
- 얕게 클래스의 테스트 영상이 운동마다 1개뿐이어서 얕게만 더 찍었다
- 영상 하나에 1~2회만 담은 짧은 구간(1.3~4.0초)이다
- 라벨은 `config.LABEL_RULES` 기준으로 측정값(무릎 굽힘의 95 백분위수)에서 정했다

| 파일 | 길이 | 측정값 | 라벨 |
|---|---|---|---|
| lunge_half/s1_front_d4_01 | 4.0초 | 78° | lunge_half |
| lunge_half/s1_front_d4_02 | 3.5초 | 42° | lunge_half |
| squat_half/s1_front_d4_01 | 2.5초 | 49° | squat_half (3초 윈도우보다 짧아 마지막 자세를 이어 붙여 윈도우 1개를 만든다) |
| squat_half/s1_front_d4_03 | 1.3초 | 37° | squat_half (2초보다 짧아 3초 윈도우 모델은 판정하지 못한다) |
| _borderline/s1_diag_d4_squat | 1.5초 | 81° | 기준 사이(80~90°)라 정답을 정할 수 없어 점수에서 뺌. 몸을 45° 돌린 구간 |

평가: `python scripts/eval_extra_test.py --dir data/extra_test_d4 --out results/test_extra_d4.md --title "얕게 추가 테스트(d4) 결과"` → `results/test_extra_d4.md`

학습(`raw_keypoints/`)과 기존 테스트(`test_keypoints/`)에는 넣지 않았다. 모델과 실험 결과는 이 영상을 보기 전에 정한 그대로다.
같은 방에서 찍었으므로 장소는 학습과 독립이 아니다.
