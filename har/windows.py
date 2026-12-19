"""긴 키포인트 시퀀스를 고정 길이 윈도우로 자르기."""
import numpy as np


def make_windows(motion: np.ndarray, seq_len: int = 30, stride: int = 15, frame_step: int = 1) -> np.ndarray:
    """(T, 33, 3) → (N, seq_len, 33, 3).

    frame_step: 몇 프레임마다 하나씩 쓸지. 1 이면 제공 코드와 동일하다.
      30fps 에서 seq_len=30, frame_step=1 → 윈도우 하나가 1초를 덮는다.
      30fps 에서 seq_len=30, frame_step=3 → 입력 크기는 그대로인데 윈도우 하나가 3초를 덮는다.
    반복 동작 1회가 1초보다 길면, 1초짜리 윈도우에는 동작의 일부(예: 준비 자세로 서 있는 구간)만 담길 수 있다.
    그런 윈도우는 클래스를 구분할 정보가 부족한데도 영상의 라벨을 그대로 물려받는다.
    """
    m = motion[::frame_step]
    # 윈도우 길이보다 조금 짧은 영상(길이의 2/3 이상)은 마지막 자세를 이어 붙여 윈도우 1개를 만든다.
    # 3초 윈도우를 쓰면 3초가 안 되는 영상은 예측을 낼 수 없었다 (다른 사람 테스트의 2.8초 영상).
    if seq_len * 2 // 3 <= len(m) < seq_len:
        m = np.concatenate([m, np.repeat(m[-1:], seq_len - len(m), axis=0)])
    starts = range(0, len(m) - seq_len + 1, stride)
    if len(starts) == 0:
        return np.empty((0, seq_len, 33, 3), dtype=np.float32)
    return np.stack([m[s:s + seq_len] for s in starts]).astype(np.float32)


# MediaPipe Pose 33개 관절의 좌우 짝 (왼쪽 번호, 오른쪽 번호)
_LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
             (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
_MIRROR_IDX = np.arange(33)
for _l, _r in _LR_PAIRS:
    _MIRROR_IDX[_l], _MIRROR_IDX[_r] = _r, _l


def mirror(w: np.ndarray) -> np.ndarray:
    """좌우를 뒤집은 동작을 만든다 (거울에 비친 영상에서 뽑은 좌표와 같다). (..., 33, 3) → (..., 33, 3)

    x 좌표의 부호를 바꾸고 왼쪽 관절과 오른쪽 관절의 번호를 맞바꾼다. 학습 데이터에만 쓴다.
    """
    out = w[..., _MIRROR_IDX, :].copy()
    out[..., 0] *= -1
    return out
