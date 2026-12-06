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
        "change": "제공 베이스라인 MLP 를 제공 하이퍼파라미터 그대로 학습",
        "interpretation": "",
    },
]
