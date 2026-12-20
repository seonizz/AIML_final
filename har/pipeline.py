"""실험 하나를 정의하고(Exp), 데이터를 나누고, 학습하고, 채점하는 공통 코드.

스크립트(p3_train, run_experiments, p4_evaluate)는 전부 이 파일의 함수만 조합해서 쓴다.
같은 코드로 학습·평가하므로 스크립트마다 전처리가 달라지는 실수가 생기지 않는다.
"""
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

import config
from har.features import build_features
from har.io import load_keypoints
from har.models import build_model, count_params
from har.reps import windows_with_rep
from har.windows import make_windows, mirror


@dataclass
class Exp:
    """실험 조건 한 벌. 이 값들만 알면 같은 실험을 다시 돌릴 수 있다."""
    name: str
    model: str = "mlp"            # mlp | cnn1d | lstm
    features: str = "raw"         # raw | norm | angle | 조합 ("norm+angle+vel")
    seq_len: int = config.SEQ_LENGTH
    stride: int = config.STRIDE
    frame_step: int = 1           # 윈도우가 덮는 시간 = seq_len * frame_step / fps
    standardize: bool = False     # 학습 세트의 평균·표준편차로 특징별 z-score
    epochs: int = config.EPOCHS
    lr: float = config.LEARNING_RATE
    batch_size: int = config.BATCH_SIZE
    dropout: float = 0.0
    weight_decay: float = 0.0
    keypoints: str = config.KEYPOINTS   # raw | provided | clean | target (어떤 후처리를 거친 좌표를 쓸지)
    note: str = ""                # 메모 (결과에 영향 없음)
    augment: str = ""             # "" | "mirror"  학습 윈도우에 좌우를 뒤집은 복사본을 더한다 (검증·테스트에는 쓰지 않음)
    class_weight: bool = False    # 학습 손실에서 윈도우가 적은 클래스의 가중치를 높인다 (가중치 = 전체 / (클래스 수 × 그 클래스 윈도우 수))
    windows: str = "all"          # all | rep_eval | rep.  rep_eval: 채점할 때만 반복의 극점이 담긴 윈도우를 쓴다 (학습은 전체)
                                  #                        rep: 학습과 채점 모두 극점이 담긴 윈도우만 쓴다 (har/reps.py)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── 데이터 ───────────────────────────────────────────────────────────────────
def featurize(videos: list[dict], exp: Exp, mirrored: bool = False, split: str = "eval") -> list[np.ndarray]:
    """영상마다 윈도우 특징 (N_i, L, D) 를 만든다. 윈도우가 하나도 안 나오는 짧은 영상은 N_i = 0.

    mirrored=True 면 좌우를 뒤집은 동작의 특징을 만든다 (학습 데이터 증강용).
    split: 이 특징을 학습("train")에 쓸지 채점("eval")에 쓸지. exp.windows 가 rep_eval 이면 채점용에서만,
           rep 이면 둘 다에서 반복의 극점이 담기지 않은 윈도우를 뺀다.
    """
    rep_only = exp.windows == "rep" or (exp.windows == "rep_eval" and split == "eval")
    feats = []
    for v in videos:
        motion = load_keypoints(v["path"], exp.keypoints)
        w = make_windows(motion, exp.seq_len, exp.stride, exp.frame_step)
        if rep_only and len(w):
            keep = windows_with_rep(motion, v.get("cls"), len(w), exp.seq_len, exp.stride, exp.frame_step)
            if keep.any() or split == "train":    # 채점용인데 극점이 잡힌 윈도우가 없는 짧은 영상은 그대로 둔다 (영상마다 예측은 내야 하므로)
                w = w[keep]
        if len(w) == 0:
            if not mirrored:
                print(f"  [경고] {v['video_id']}: 너무 짧아 윈도우 0개 (필요 프레임 {exp.seq_len * exp.frame_step})")
            feats.append(np.empty((0, exp.seq_len, 0), dtype=np.float32))
        else:
            feats.append(build_features(mirror(w) if mirrored else w, exp.features))
    return feats


def train_stack(videos, feats, idx, exp: Exp, feats_mirrored=None):
    """학습용 X, y. exp.augment 에 "mirror" 가 있으면 같은 영상의 좌우 반전 윈도우를 더한다.

    증강은 학습 쪽 영상(idx)에만 적용하므로 검증 영상의 정보가 학습에 섞이지 않는다.
    """
    X, y, _ = stack(videos, feats, idx)
    if "mirror" in exp.augment.split("+"):
        if feats_mirrored is None:
            raise ValueError("mirror 증강에는 featurize(..., mirrored=True) 결과가 필요하다")
        Xm, ym, _ = stack(videos, feats_mirrored, idx)
        X, y = np.concatenate([X, Xm]), np.concatenate([y, ym])
    return X, y


def stack(videos, feats, idx):
    """선택한 영상(idx)의 윈도우를 이어 붙인다 → X (N, L, D), y (N,), vid (N,) = 윈도우가 나온 영상 번호."""
    idx = [i for i in idx if len(feats[i]) > 0]
    X = np.concatenate([feats[i] for i in idx])
    y = np.concatenate([np.full(len(feats[i]), videos[i]["label"]) for i in idx]).astype(np.int64)
    vid = np.concatenate([np.full(len(feats[i]), i) for i in idx]).astype(np.int64)
    return X, y, vid


# ── 분할: 항상 '영상 단위'로 나눈다 ────────────────────────────────────────────
# 한 영상에서 나온 윈도우들은 서로 15프레임씩 겹치고 같은 사람·같은 촬영 조건이다.
# 윈도우 단위로 섞어 나누면 거의 같은 데이터가 학습과 검증 양쪽에 들어가 정확도가 부풀려진다(데이터 누수).
def split_holdout(videos, val_ratio=config.VAL_RATIO, seed=config.SEED):
    """클래스별로 영상을 섞어 val_ratio 만큼을 검증으로 뗀다.

    제공 p2_create_dataset.py 의 split_video_paths 와 같은 규칙·같은 난수 순서라서
    (난수 생성기 하나를 클래스 순서대로 이어서 사용) 같은 폴더에 대해 같은 분할이 나온다.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for label in sorted({v["label"] for v in videos}):
        idx = [i for i, v in enumerate(videos) if v["label"] == label]
        if len(idx) < 2:
            raise ValueError(f"클래스 {videos[idx[0]]['cls']}: 영상이 2개 이상 필요")
        rng.shuffle(idx)
        n_val = min(max(1, round(len(idx) * val_ratio)), len(idx) - 1)
        val_idx += idx[:n_val]
        train_idx += idx[n_val:]
    return train_idx, val_idx       # 순서를 정렬하지 않는다: 제공 코드와 윈도우가 쌓이는 순서까지 같게


def split_kfold(videos, n_folds=config.N_FOLDS, seed=0):
    """영상 단위 층화 K-fold. 모든 영상이 정확히 한 번씩 검증에 쓰인다."""
    labels = np.array([v["label"] for v in videos])
    n_folds = min(n_folds, np.bincount(labels).min())
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(tr.tolist(), va.tolist()) for tr, va in skf.split(labels, labels)]


def split_where(videos, key, value):
    """특정 조건(예: subject=s2, view=side)의 영상을 통째로 검증으로 뺀다 → 처음 보는 사람/각도에 대한 일반화."""
    val_idx = [i for i, v in enumerate(videos) if v[key] == value]
    train_idx = [i for i, v in enumerate(videos) if v[key] != value]
    if not val_idx or not train_idx:
        raise ValueError(f"{key}={value} 로 나눌 수 없음")
    return train_idx, val_idx


# ── 학습 ─────────────────────────────────────────────────────────────────────
def fit(exp: Exp, Xtr, ytr, Xva, yva, num_classes, seed, device="cpu", verbose=False):
    """모델 하나를 학습한다. 반환: {model(마지막 에폭), best_state, mu, sd, history}"""
    set_seed(seed)
    D = Xtr.shape[-1]
    if exp.standardize:   # 평균·표준편차는 학습 세트에서만 계산한다 (검증 세트 통계를 쓰면 누수)
        mu = Xtr.reshape(-1, D).mean(0)
        sd = Xtr.reshape(-1, D).std(0) + 1e-6
    else:
        mu, sd = np.zeros(D, np.float32), np.ones(D, np.float32)
    to_t = lambda X: torch.tensor((X - mu) / sd, dtype=torch.float32)
    Xtr_t, Xva_t = to_t(Xtr), to_t(Xva)
    ytr_t, yva_t = torch.tensor(ytr), torch.tensor(yva)

    # 학습 루프의 구조와 난수 사용 순서(시드 고정 → 모델 초기화 → 에폭마다 train/val 로더 순회)를
    # 제공 p3_train_mlp.py 와 같게 둔다. 그래야 같은 데이터·같은 시드에서 에폭별 수치까지 똑같이 나온다.
    model = build_model(exp.model, exp.seq_len, D, num_classes, exp.dropout).to(device)
    train_loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=exp.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(Xva_t, yva_t), batch_size=exp.batch_size)
    criterion = nn.CrossEntropyLoss()         # 검증 손실은 항상 가중치 없이 계산해 실험끼리 비교할 수 있게 한다
    train_criterion = criterion
    if exp.class_weight:
        cnt = np.bincount(ytr, minlength=num_classes).astype(np.float32)
        wgt = len(ytr) / (num_classes * np.maximum(cnt, 1))
        train_criterion = nn.CrossEntropyLoss(weight=torch.tensor(wgt, dtype=torch.float32).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=exp.lr, weight_decay=exp.weight_decay)

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1.0, None
    for epoch in range(exp.epochs):
        model.train()
        tl, tc = 0.0, 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)                 # 순전파
            loss = train_criterion(logits, y) # 손실 계산
            loss.backward()                   # 역전파
            optimizer.step()                  # 가중치 갱신
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()

        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                logits = model(X)
                vl += criterion(logits, y).item() * len(y)
                vc += (logits.argmax(1) == y).sum().item()
        tl, ta, vl, va = tl / len(ytr), tc / len(ytr), vl / len(yva), vc / len(yva)
        hist["train_loss"].append(tl); hist["train_acc"].append(ta)
        hist["val_loss"].append(vl); hist["val_acc"].append(va)
        if va > best_acc:                     # 검증 정확도가 가장 높았던 에폭의 가중치를 따로 보관
            best_acc = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"Epoch {epoch + 1:02d}/{exp.epochs} | Train Loss: {tl:.4f} | Train Acc: {ta:.3f} | "
                  f"Val Loss: {vl:.4f} | Val Acc: {va:.3f}")
    return {"model": model, "best_state": best_state, "mu": mu, "sd": sd, "history": hist}


@torch.no_grad()
def predict_proba(model, X, mu, sd, device="cpu") -> np.ndarray:
    """(N, L, D) → 윈도우별 클래스 확률 (N, C)"""
    model.eval()
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32).to(device)
    return torch.softmax(model(Xt), dim=1).cpu().numpy()


# ── 채점 ─────────────────────────────────────────────────────────────────────
def video_level(proba, y, vid):
    """같은 영상의 윈도우 확률을 평균해 영상 하나당 예측 하나를 만든다 (제공 p4_predict.py 와 같은 방식)."""
    ids = np.unique(vid)
    p = np.stack([proba[vid == i].mean(0) for i in ids])
    t = np.array([y[vid == i][0] for i in ids])
    return ids, p, t


def score(proba, y, vid, num_classes) -> dict:
    """윈도우 단위와 영상 단위 지표를 함께 계산한다.

    정확도만 쓰면 클래스별 윈도우 수가 다를 때 많은 클래스에 끌려가므로 macro-F1(클래스별 F1 의 단순 평균)을 같이 본다.
    """
    labels = list(range(num_classes))
    pred = proba.argmax(1)
    _, vp, vt = video_level(proba, y, vid)
    return {
        "win_acc": float((pred == y).mean()),
        "win_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "vid_acc": float((vp.argmax(1) == vt).mean()),
        "vid_f1": float(f1_score(vt, vp.argmax(1), labels=labels, average="macro", zero_division=0)),
        "cm_win": confusion_matrix(y, pred, labels=labels),
        "cm_vid": confusion_matrix(vt, vp.argmax(1), labels=labels),
    }


def latency_ms(model, seq_len, feat_dim, n=200) -> float:
    """윈도우 1개를 CPU 에서 추론하는 평균 시간(ms). 온디바이스 실시간성 확인용."""
    model = model.cpu().eval()
    x = torch.randn(1, seq_len, feat_dim)
    with torch.no_grad():
        for _ in range(20):          # 첫 호출들은 초기화 비용이 섞이므로 버린다
            model(x)
        t0 = time.perf_counter()
        for _ in range(n):
            model(x)
    return (time.perf_counter() - t0) / n * 1000


# ── 체크포인트 ────────────────────────────────────────────────────────────────
def save_checkpoint(path, exp: Exp, state_dict, mu, sd, classes, val_videos=None):
    """가중치와 함께 '어떤 전처리로 학습했는지'까지 저장한다. 추론 때 같은 조건을 그대로 복원하기 위함.

    val_videos: 학습에 쓰지 않고 검증으로 떼어 둔 영상의 video_id 목록 (오답 분석에서 같은 영상을 다시 고를 때 쓴다).
    """
    torch.save({"state_dict": state_dict, "exp": asdict(exp), "classes": list(classes),
                "mu": torch.tensor(mu), "sd": torch.tensor(sd), "val_videos": list(val_videos or [])}, path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    exp = Exp(**ck["exp"])
    mu, sd = ck["mu"].numpy(), ck["sd"].numpy()
    model = build_model(exp.model, exp.seq_len, len(mu), len(ck["classes"]), exp.dropout).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, exp, mu, sd, ck["classes"]


def checkpoint_val_videos(path) -> list:
    """체크포인트를 학습할 때 검증으로 떼어 둔 영상 목록. 전체 영상으로 학습한 모델(--full)이면 빈 목록."""
    return list(torch.load(path, map_location="cpu", weights_only=True).get("val_videos", []))
