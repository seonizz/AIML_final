"""프레임을 하나씩 받아 예측하는 실시간(스트리밍) 분류기."""
from collections import deque

import numpy as np

from har.features import build_features
from har.pipeline import load_checkpoint, predict_proba


class StreamingClassifier:
    """최근 프레임들을 버퍼에 쌓아 두고, 버퍼가 윈도우 하나 분량이 되면 예측한다.

    학습 때 윈도우는 '영상에서 frame_step 프레임마다 하나씩 뽑은 것 중 연속 seq_len 개'였다.
    원본 프레임 수로는 span = (seq_len - 1) * frame_step + 1 프레임에 해당한다.
    여기서도 최근 span 프레임을 모아 frame_step 간격으로 뽑으므로 학습 때와 같은 모양의 입력이 된다.
    특징 계산(build_features)과 표준화(mu, sd)도 체크포인트에 저장된 것을 그대로 쓴다.
    """

    def __init__(self, ckpt_path, every: int = 5):
        self.model, self.exp, self.mu, self.sd, self.classes = load_checkpoint(ckpt_path)
        self.span = (self.exp.seq_len - 1) * self.exp.frame_step + 1
        self.every = every            # 몇 프레임마다 다시 예측할지
        self.buf = deque(maxlen=self.span)
        self.n_pushed = 0
        self.last_world = None
        self.proba = None             # 가장 최근 예측 (C,) — 버퍼가 차기 전에는 None

    def push(self, world):
        """프레임 하나의 world 좌표 (33, 3) 를 넣고, 현재 시점의 클래스 확률을 돌려준다.

        world 가 None(포즈 미검출)이면 직전 프레임 값을 다시 쓴다 (후처리 없는 raw 입력과 같은 규칙).
        """
        if world is None:
            world = self.last_world
        if world is None:             # 아직 한 번도 검출된 적이 없음
            return None
        self.last_world = world
        self.buf.append(world)
        self.n_pushed += 1
        if len(self.buf) == self.span and (self.n_pushed - self.span) % self.every == 0:
            window = np.stack(self.buf)[::self.exp.frame_step][None]       # (1, seq_len, 33, 3)
            feats = build_features(window.astype(np.float32), self.exp.features)
            self.proba = predict_proba(self.model, feats, self.mu, self.sd)[0]
        return self.proba
