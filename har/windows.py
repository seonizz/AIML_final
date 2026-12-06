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
    starts = range(0, len(m) - seq_len + 1, stride)
    if len(starts) == 0:
        return np.empty((0, seq_len, 33, 3), dtype=np.float32)
    return np.stack([m[s:s + seq_len] for s in starts]).astype(np.float32)
