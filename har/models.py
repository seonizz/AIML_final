"""분류 모델. 모든 모델의 입력은 (B, L, D), 출력은 (B, num_classes) logits."""
import torch
import torch.nn as nn


class ActionMLP(nn.Module):
    """제공 베이스라인 MLP (Week 10 슬라이드 p.30 과 동일한 구조).

    (B, L, D) 를 한 줄로 펴서 (B, L*D) 로 만든 뒤 완전연결층 3개를 통과시킨다.
    펴는 순간 '몇 번째 프레임의 값인지'는 입력 위치로만 구분되므로,
    같은 동작이 윈도우 안에서 몇 프레임 밀려 들어오면 완전히 다른 입력이 된다.
    """

    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class CNN1D(nn.Module):
    """시간축 1차원 합성곱. 커널이 시간축을 따라 미끄러지며 '짧은 구간의 변화 패턴'을 찾는다.

    같은 커널을 모든 시점에 쓰므로 동작이 윈도우 안에서 앞뒤로 밀려도 같은 패턴으로 잡힌다.
    마지막에 시간축 평균(global average pooling)을 내서 길이와 무관한 벡터로 만든다.
    """

    def __init__(self, feat_dim, num_classes, channels=64, dropout=0.0, pool="avg"):
        super().__init__()
        self.pool = pool                  # avg: 시간축 평균 | max: 시간축 최댓값 | avgmax: 둘을 이어 붙임
        self.conv = nn.Sequential(
            nn.Conv1d(feat_dim, channels, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels * (2 if pool == "avgmax" else 1), num_classes))

    def forward(self, x):                 # x: (B, L, D)
        h = self.conv(x.transpose(1, 2))  # Conv1d 는 (B, 채널, 길이) 를 받는다 → (B, D, L)
        # 시간축을 하나의 벡터로 줄인다. 평균은 윈도우 전체의 분위기를, 최댓값은 '가장 강하게 반응한 한 순간'을 남긴다.
        # ok 와 half 는 가장 깊이 내려간 순간에만 다르므로, 평균만 쓰면 그 순간의 반응이 서 있는 구간에 묻힌다.
        if self.pool == "max":
            return self.head(h.amax(dim=2))
        if self.pool == "avgmax":
            return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))
        return self.head(h.mean(dim=2))   # 시간축 평균 → (B, channels)


class LSTMClassifier(nn.Module):
    """LSTM 이 프레임을 순서대로 읽고, 마지막 시점의 hidden state 로 분류한다."""

    def __init__(self, feat_dim, num_classes, hidden=64, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):                 # x: (B, L, D)
        _, (h_n, _) = self.lstm(x)        # h_n: (층 수, B, hidden)
        return self.head(h_n[-1])


def build_model(name: str, seq_len: int, feat_dim: int, num_classes: int, dropout: float = 0.0) -> nn.Module:
    if name == "mlp":
        return ActionMLP(input_size=seq_len * feat_dim, num_classes=num_classes)
    if name in ("cnn1d", "cnn1d_max", "cnn1d_avgmax"):
        return CNN1D(feat_dim, num_classes, dropout=dropout, pool=name.split("_")[1] if "_" in name else "avg")
    if name == "lstm":
        return LSTMClassifier(feat_dim, num_classes, dropout=dropout)
    raise ValueError(f"알 수 없는 모델: {name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
