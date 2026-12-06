"""보고서에 넣을 그림. 그림 안 글자는 영어로 쓴다. 클래스(폴더) 이름만 한글일 수 있어 한글 글꼴을 찾아 둔다."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# 한글 글꼴이 있으면 등록한다 (Windows: 맑은 고딕, macOS: Apple SD Gothic Neo, Linux: Noto Sans CJK).
# 없으면 한글 클래스 이름이 빈 네모로 나오므로 클래스 폴더 이름은 영어로 짓는 것이 안전하다.
for _f in ("C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
           "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    if Path(_f).exists():
        font_manager.fontManager.addfont(_f)
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=_f).get_name(), "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False


def plot_curves(history: dict, path, title=""):
    """에폭별 loss / accuracy 곡선. train 과 val 이 벌어지는 지점이 과적합 시작점이다."""
    ep = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ep, history["train_loss"], label="train"); ax[0].plot(ep, history["val_loss"], label="val")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(ep, history["train_acc"], label="train"); ax[1].plot(ep, history["val_acc"], label="val")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].set_ylim(0, 1.02); ax[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, classes, path, title=""):
    """혼동 행렬. 행 = 정답, 열 = 예측. 칸 안 숫자는 개수, 색은 행 기준 비율."""
    ratio = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(classes) + 1.6, 1.0 * len(classes) + 1.2))
    ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if ratio[i, j] > 0.5 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_summary(path, title, classes, metrics, y_pred, y_true, video_ids, info=None):
    """정확도와 클래스별 precision / recall / F1 을 마크다운(.md)과 같은 이름의 .json 으로 남긴다.

    .md 는 사람이 읽는 용도, .json 은 scripts/update_readme.py 가 README 의 결과 요약을 만드는 데 쓴다.
    """
    import json

    from sklearn.metrics import classification_report, precision_recall_fscore_support
    labels = list(range(len(classes)))
    report = classification_report(y_true, y_pred, labels=labels, target_names=list(classes), digits=3, zero_division=0)
    lines = [f"# {title}", ""]
    lines += [f"- {k}: {v}" for k, v in (info or {}).items()]
    lines += [f"- videos: {len(video_ids)}, windows: {len(y_true)}",
              f"- window accuracy: {metrics['win_acc']:.3f}",
              f"- window macro-F1: {metrics['win_f1']:.3f}",
              f"- video accuracy (window probabilities averaged per video): {metrics['vid_acc']:.3f}",
              "", "Per-class report (window level):", "", "```", report.rstrip(), "```", "",
              "Videos: " + ", ".join(video_ids), ""]
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    data = {**(info or {}), "classes": list(classes), "n_videos": len(video_ids), "n_windows": int(len(y_true)),
            "win_acc": metrics["win_acc"], "win_f1": metrics["win_f1"], "vid_acc": metrics["vid_acc"],
            "vid_f1": metrics["vid_f1"],
            "per_class": {c: {"precision": float(pr[i]), "recall": float(rc[i]), "f1": float(f1[i]), "support": int(sup[i])}
                          for i, c in enumerate(classes)},
            "confusion_matrix_window": metrics["cm_win"].tolist(), "videos": list(video_ids)}
    path.with_suffix(".json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def plot_quality(df, path):
    """영상별 후처리 전후 떨림(평균 가속도). 점 하나 = 영상 하나. 대각선 아래에 있으면 후처리로 떨림이 줄어든 것이다."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    cls = df["video_id"].str.split("/").str[1]
    for name in sorted(cls.unique()):
        d = df[cls == name]
        ax.scatter(d["jitter_raw"], d["jitter_clean"], s=28, label=name, alpha=0.85)
    lim = float(np.nanmax([df["jitter_raw"].max(), df["jitter_clean"].max(), 1.0])) * 1.08
    ax.plot([0, lim], [0, lim], color="gray", lw=1, ls="--")
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel("before: mean acceleration (m/s^2)"); ax.set_ylabel("after post-processing (m/s^2)")
    ax.set_title("Jitter per video, before vs after", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
