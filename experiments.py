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
]
