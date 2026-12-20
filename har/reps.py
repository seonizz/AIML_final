"""반복 동작의 극점(가장 깊이 앉은 순간, 팔이 가장 올라간 순간)을 찾는다.

라벨 기준 확인(scripts/check_labels.py)과, 반복이 담기지 않은 윈도우를 가려내는 데(har/pipeline.py) 쓴다.
"""
import numpy as np
from scipy.signal import find_peaks

import config
from har.features import joint_angles

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24


def signal(motion, metric):
    """프레임별 측정값 (T,)."""
    if metric == "knee":
        a = joint_angles(motion[None])[0]                    # (T, 9): 0, 1 = 왼쪽·오른쪽 무릎 굽힘 (라디안)
        return np.degrees(np.maximum(a[:, 0], a[:, 1]))
    if metric == "wrist_up":
        sh = (motion[:, L_SH] + motion[:, R_SH]) / 2
        hip = (motion[:, L_HIP] + motion[:, R_HIP]) / 2
        torso = np.median(np.linalg.norm(sh - hip, axis=1))
        wrist_y = (motion[:, L_WR, 1] + motion[:, R_WR, 1]) / 2
        return (wrist_y - sh[:, 1]) / torso
    raise ValueError(metric)


def rep_frames(x, fps=config.FPS):
    """반복마다의 극점 프레임 번호. 영상 전체 움직임 폭의 30% 이상 솟고 서로 0.4초 이상 떨어진 봉우리."""
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    idx, _ = find_peaks(x, prominence=max(0.3 * (hi - lo), 1e-6), distance=int(0.4 * fps))
    return idx


def windows_with_rep(motion, cls, n_windows, seq_len, stride, frame_step):
    """윈도우마다 반복의 극점이 하나라도 담겼는지 (n_windows,) bool.

    영상의 라벨은 영상 전체에 붙어 있어서, 운동을 시작하기 전에 서 있는 구간이나 반복 사이에 쉬는 구간만 담긴
    윈도우도 '스쿼트 깊게' 같은 라벨을 물려받는다. 그런 윈도우에는 깊이를 알 수 있는 정보가 없다.
    측정값은 그 클래스의 라벨 기준(config.LABEL_RULES)이 쓰는 값이다. 기준이 없는 클래스는 모두 True.
    """
    rule = config.LABEL_RULES.get(cls)
    if rule is None or n_windows == 0:
        return np.ones(n_windows, dtype=bool)
    peaks = rep_frames(signal(motion, rule[0]))
    span, step = seq_len * frame_step, stride * frame_step
    return np.array([np.any((peaks >= k * step) & (peaks < k * step + span)) for k in range(n_windows)], dtype=bool)
