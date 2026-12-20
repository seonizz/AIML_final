"""실험 목록. 실험 하나 = 앞 실험의 결과에서 찾은 문제 하나에 대해 한 가지만 바꾼 것.

실험을 추가하는 순서
  1) 앞 실험의 결과(results/experiments.md, 혼동 행렬, scripts/analyze_errors.py 출력)에서 문제를 찾는다.
  2) 아래 목록 끝에 항목을 추가한다. diagnosis 에 찾은 문제를, change 에 그래서 바꾼 한 가지를 적는다.
     Exp(...) 의 설정은 앞 실험과 그 한 가지만 다르게 한다.
  3) python scripts/run_experiments.py 를 실행한다 (새로 추가했거나 설정이 바뀐 실험만 돈다).
  4) 결과를 보고 interpretation 에 왜 그렇게 나왔는지와 다음에 할 일을 적은 뒤 3) 을 다시 실행해 표를 갱신한다.

Exp 의 설정값 (har/pipeline.py)
  model       mlp | cnn1d | lstm
  keypoints   raw | provided | clean | target     입력 좌표의 후처리 종류 (har/postprocess.py)
  features    raw | norm | angle | vel 의 조합     예) "norm+vel"  (har/features.py)
  frame_step  몇 프레임마다 하나씩 쓸지. 윈도우가 덮는 시간 = seq_len * frame_step / 30 초
  standardize 학습 세트의 평균·표준편차로 특징별 표준화
"""
from har.pipeline import Exp

EXPERIMENTS = [
    {
        "exp": Exp("E0_baseline"),
        "diagnosis": "기준점 (앞 실험 없음)",
        "change": "제공 베이스라인 MLP 를 제공 하이퍼파라미터 그대로 학습 (좌표 99차원, 1초 윈도우)",
        "interpretation": "운동 종류는 대체로 맞히지만 같은 운동의 ok 와 half 를 헷갈린다 (lunge_half recall 0.26). "
                          "윈도우를 '극점(가장 깊이 앉은 순간, 팔이 가장 올라간 순간)을 담았는가'로 나눠 보니 "
                          "담은 윈도우는 66%, 못 담은 윈도우는 45%를 맞혔고, 극점을 담은 윈도우는 전체의 38%뿐이었다.",
    },
    {
        "exp": Exp("E1_window3s", frame_step=3),
        "diagnosis": "1초 윈도우의 62%가 극점을 담지 못한다. ok 와 half 는 극점에서만 다르므로 그런 윈도우는 구분할 정보가 없다",
        "change": "윈도우가 덮는 시간을 1초 → 3초 (3프레임마다 하나씩 30개. 입력 크기는 그대로)",
        "interpretation": "극점을 담은 윈도우가 38% → 67% 로 늘었고 정확도가 올랐다. "
                          "대신 윈도우 수가 554 → 158 개로 줄었고 lunge_half recall 은 0.12 로 여전히 낮다.",
    },
    {
        "exp": Exp("E2_stride5", frame_step=3, stride=5),
        "diagnosis": "3초 윈도우로 바꾸면서 학습 윈도우가 158개로 줄었다. 짧은 영상(4초)은 윈도우가 1개뿐이다",
        "change": "윈도우를 자르는 간격을 15 → 5 (샘플 기준. 윈도우 수 158 → 448)",
        "interpretation": "정확도가 조금 올랐지만 lunge_half 0.38, squat_half 0.60 으로 ok/half 혼동은 남았다. "
                          "데이터 양만으로는 해결되지 않는다.",
    },
    {
        "exp": Exp("E3_angle", frame_step=3, stride=5, features="angle", standardize=True),
        "diagnosis": "좌표 99차원에는 카메라 방향(정면·사선)과 몸의 위치가 섞여 있고, ok 와 half 의 차이(무릎이 굽은 정도)는 그 안에서 작은 변화다",
        "change": "입력을 좌표 99차원 → 하체·몸통 관절 각도 9차원 (무릎 굽힘, 고관절 굽힘, 몸통 기울기 등. 표준화 포함)",
        "interpretation": "스쿼트와 런지의 ok/half 가 해결됐다 (recall 0.87~0.90). "
                          "반대로 팔 벌려 뛰기는 0.23~0.26 으로 떨어졌다. 각도 9개가 전부 하체와 몸통이라 팔 높이 정보가 없기 때문이다.",
    },
    {
        "exp": Exp("E4_angle_arm", frame_step=3, stride=5, features="angle+arm", standardize=True),
        "diagnosis": "E3 의 입력에는 팔 정보가 없어 jack_ok 와 jack_half 를 구분할 수 없다 (둘 다 recall 0.25 안팎)",
        "change": "팔 특징 6차원 추가 (손목 높이, 위팔이 벌어진 각, 팔꿈치 굽힘. 입력 15차원)",
        "interpretation": "팔 벌려 뛰기가 0.45~0.51 로 올랐지만 여전히 가장 낮다. "
                          "팔 벌려 뛰기는 1회가 1초라 3초 윈도우 안에 3회가 들어가고, 윈도우마다 팔이 올라간 시점의 위치가 다르다.",
    },
    {
        "exp": Exp("E5_cnn1d", model="cnn1d", frame_step=3, stride=5, features="angle+arm", standardize=True),
        "diagnosis": "MLP 는 30개 시점을 한 줄로 펴서 보므로 '몇 번째 시점에 팔이 올라갔는가'가 달라지면 다른 입력으로 본다. 빠르게 반복되는 팔 벌려 뛰기에서 불리하다",
        "change": "모델을 MLP → 1D-CNN (시간축으로 같은 필터를 밀어 가며 보므로 패턴이 윈도우 안 어디에 있어도 같게 잡는다)",
        "interpretation": "jack_half 0.84, jack_ok 0.67 로 올랐다. squat_ok 는 0.70 으로 남아 squat_half 와의 혼동이 가장 큰 남은 문제다.",
    },
    {
        # 평가 이후 변경 사항 (12/19): 최종 모델은 E5 그대로 두고, 다른 사람 테스트에서 찾은 실패의 원인을 확인하는 진단 실험
        "exp": Exp("E6_leg_posture_free", model="cnn1d", frame_step=3, stride=5, features="leg+arm", standardize=True),
        "diagnosis": "[평가 이후] 학습에 없는 사람(s2)의 런지 얕게(무릎 52°)를 E5 가 확신도 0.97 로 lunge_ok 로 예측했다. "
                     "s2 는 상체를 앞으로 숙이고 런지를 해서 몸통 기울기·고관절 굽힘·골반 높이가 학습 데이터의 lunge_ok 보다도 '깊은' 값이었다. "
                     "모델이 무릎 각도보다 사람마다 다른 자세 습관 값에 기댔다고 보았다",
        "change": "angle 9개에서 고관절 굽힘(좌우)·몸통 기울기·골반 높이 4개를 뺀 leg 5개 + arm 6개 (입력 11차원)",
        "interpretation": "본인 데이터의 교차검증은 떨어지지 않았고(E5 81.8 → 83.3), s2 의 런지 얕게를 lunge_half 로 맞혔다 (s2 영상 4개 중 3개 → 4개). "
                          "자세 습관 값 4개는 한 사람 안에서는 무릎 각도와 같이 움직여 단서가 됐지만 다른 사람에게는 틀린 단서였다. "
                          "단, s2 는 원인을 찾는 데 쓴 영상이라 이 4/4 는 독립된 테스트 결과가 아니다. "
                          "남은 문제: _ok 클래스가 _half 로 가는 혼동 (squat_ok 0.67, jack_ok 0.73).",
    },
    {
        "exp": Exp("E7_maxpool", model="cnn1d_max", frame_step=3, stride=5, features="leg+arm", standardize=True),
        "diagnosis": "[평가 이후] ok 와 half 는 가장 깊이 내려간(팔이 가장 올라간) 순간에만 다른데, 1D-CNN 의 마지막 단계가 시간축 평균이라 "
                     "그 순간의 반응이 서 있는 구간과 섞여 약해진다. 그래서 _ok 가 _half 로 예측된다고 보았다 (squat_ok 0.67, jack_ok 0.73)",
        "change": "시간축 평균(global average pooling) → 시간축 최댓값(global max pooling). 합성곱 층과 파라미터 수는 그대로",
        "interpretation": "jack_ok 0.73 → 0.83, squat_ok 0.67 → 0.70, squat_half 0.83 → 0.86. 가장 강하게 반응한 한 순간만 남기는 쪽이 이 문제에 맞았다. "
                          "평균과 최댓값을 함께 쓰는 것(85.3 ± 1.5)은 차이가 편차 안이라 더 단순한 최댓값만 쓰기로 했다. "
                          "남은 문제: 학습 윈도우가 448개뿐이고 한 사람의 한쪽 방향 동작만 있다.",
    },
    {
        "exp": Exp("E8_mirror", model="cnn1d_max", frame_step=3, stride=5, features="leg+arm", standardize=True, augment="mirror"),
        "diagnosis": "[평가 이후] 학습 데이터가 한 사람이 찍은 영상 28개(윈도우 448개)뿐이고 몸을 돌린 방향이 한쪽으로 치우쳐 있다. "
                     "골반 좌우 축의 방향을 재 보니 한쪽으로 25° 넘게 돈 영상이 19개, 반대쪽은 4개(모두 런지)였다",
        "change": "학습 윈도우에 좌우 반전 복사본 추가 (x 좌표 부호를 바꾸고 좌우 관절 번호를 맞바꿈. 검증·테스트에는 적용하지 않음)",
        "interpretation": "84.8 → 87.1, 시드 간 편차도 1.1 → 0.6 으로 줄었다. lunge_ok 0.94 → 0.98, jack_ok 0.83 → 0.88. "
                          "squat_half 는 0.86 → 0.81 로 조금 내려갔다. 새 영상을 찍지 않고 얻을 수 있는 변화는 좌우 방향뿐이라 깊이의 다양성은 늘지 않는다. "
                          "남은 문제: 클래스마다 윈도우 수가 다르다 (lunge_ok 147개, lunge_half 55개, 팔 벌려 뛰기는 더 적다).",
    },
    {
        "exp": Exp("E9_class_weight", model="cnn1d_max", frame_step=3, stride=5, features="leg+arm", standardize=True,
                   augment="mirror", class_weight=True),
        "diagnosis": "[평가 이후] lunge_ok 는 영상 8개, 나머지 클래스는 4개씩이고 팔 벌려 뛰기는 영상이 짧아 윈도우가 가장 적다. "
                     "손실을 윈도우 수대로 더하면 lunge_ok 를 맞히는 쪽으로 학습이 기운다 (테스트에서 lunge_half 를 lunge_ok 로 예측한 방향과 같다)",
        "change": "학습 손실에 클래스 가중치 적용 (가중치 = 전체 윈도우 수 / (클래스 수 × 그 클래스의 윈도우 수))",
        "interpretation": "87.1 → 88.2, macro-F1 85.7 → 87.6. jack_half 0.91 → 0.95, jack_ok 0.88 → 0.93, lunge_half 0.86 → 0.88. "
                          "squat_ok 는 0.73 으로 그대로여서 squat_half 와의 혼동이 끝까지 남았다. "
                          "E6~E9 는 영상 28개의 교차검증으로 고른 것이라 차이 일부는 우연일 수 있다 (실험 간 차이 1~2점, 편차 약 1점).",
    },
    {
        "exp": Exp("E10_view", model="cnn1d_max", frame_step=3, stride=5, features="leg+arm+view", standardize=True,
                   augment="mirror", class_weight=True),
        "diagnosis": "[평가 이후, 12/20] 같은 영상 안에서 정면 구간의 무릎 굽힘이 45° 구간보다 약 21° 작게 측정된다 "
                     "(squat_ok 90° 대 112°, squat_half 60° 대 81°). squat_ok recall 0.73 의 원인이 이것이라고 가정했다",
        "change": "입력에 몸이 돌아선 방향 2개 값 추가 (골반 좌우 축 방향각의 cos, sin). 11 → 13차원",
        "interpretation": "88.2 → 89.3 으로 차이가 시드 편차(약 1점) 수준이고 squat_ok recall 은 0.73 → 0.72 로 그대로였다. "
                          "squat_ok 가 낮은 이유는 촬영 방향이 아니었다. 채택하지 않음. 다음: E9 가 틀린 squat_ok 윈도우를 하나씩 확인한다",
    },
    {
        "exp": Exp("E11_rep_eval", model="cnn1d_max", frame_step=3, stride=5, features="leg+arm", standardize=True,
                   augment="mirror", class_weight=True, windows="rep_eval"),
        "diagnosis": "[평가 이후, 12/20] E9 교차검증에서 squat_ok 를 틀린 윈도우 82개(시드 3개 합) 중 75개(91%)는 반복의 극점이 담기지 않은 윈도우였다. "
                     "영상 앞에서 5~8초 서 있거나 정면에서 45° 로 방향을 바꾸는 구간이다. 전체로는 448개 중 54개(12%: squat_ok 28, lunge_ok 22, squat_half 4)가 그런 윈도우이고 "
                     "E9 의 정확도는 극점이 담긴 윈도우 94.8%, 담기지 않은 윈도우 40.1% 였다. 영상의 라벨이 운동을 하지 않는 구간에도 그대로 붙어 있었다",
        "change": "채점 대상을 반복의 극점이 담긴 윈도우로 한정 (모델과 학습은 E9 그대로). 극점 = 그 클래스의 라벨 기준 측정값이 "
                  "영상 전체 움직임 폭의 30% 이상 솟은 봉우리 (har/reps.py)",
        "interpretation": "같은 모델인데 88.2 → 94.8. squat_ok recall 0.73 → 0.97, lunge_ok 0.97 → 1.00. squat_ok 의 낮은 recall 은 깊게와 얕게를 헷갈린 것이 아니라 "
                          "깊이를 알 수 없는 윈도우에 라벨이 붙어 있던 것이었다. 남은 오답은 lunge_half → lunge_ok (0.88), squat_half → squat_ok (0.89), 팔 벌려 뛰기끼리",
    },
    {
        "exp": Exp("E12_rep_train", model="cnn1d_max", frame_step=3, stride=5, features="leg+arm", standardize=True,
                   augment="mirror", class_weight=True, windows="rep"),
        "diagnosis": "[평가 이후, 12/20] 채점에서 뺀 그 54개 윈도우가 학습에는 그대로 들어가 있다. 서 있는 자세(무릎 굽힘 30~40°)가 squat_ok, lunge_ok 라벨로 학습되므로 "
                     "모델이 얕은 굽힘을 깊게로 예측하는 쪽으로 기운다 (남은 오답이 lunge_half → lunge_ok, squat_half → squat_ok 방향)",
        "change": "학습에서도 반복의 극점이 담기지 않은 윈도우를 뺀다 (E11 과 같은 윈도우로 채점)",
        "interpretation": "94.8 → 96.6 (편차 0.9~1.3 보다 조금 큰 차이), macro-F1 94.2 → 96.5. lunge_half 0.88 → 0.95, squat_half 0.89 → 0.97, squat_ok 0.99, lunge_ok 는 1.00 → 0.96. "
                          "서 있는 자세에 깊게 라벨이 붙은 윈도우가 빠지자 얕게를 깊게로 틀리는 일이 줄었다. 최종 모델 final_v3. "
                          "남은 한계: 반복이 담기지 않은 구간(운동 전, 방향을 바꾸는 사이)에서는 모델이 여전히 여섯 클래스 중 하나를 출력한다. '동작 없음' 판정은 만들지 못했다",
    },
]
