"""보고서에 넣은 그림을 results/report/ 에 다시 만든다. 레포의 키포인트와 results/ 의 결과 파일만 쓴다.

python scripts/report_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import config  # noqa: E402
from check_labels import signal  # noqa: E402
from har.io import list_videos, load_keypoints  # noqa: E402
from har.pipeline import featurize, load_checkpoint, predict_proba  # noqa: E402
from har.reps import rep_frames, windows_with_rep  # noqa: E402

OUT = ROOT / "results" / "report"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "results"

for name in ("Pretendard", "Malgun Gothic", "Noto Sans CJK KR", "AppleGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = [name, "DejaVu Sans"]
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "savefig.dpi": 220,
                     "savefig.bbox": "tight", "axes.edgecolor": "#5B6472", "xtick.color": "#3A4350", "ytick.color": "#3A4350"})
BLUE, NAVY, GRAY, LIGHT, TEAL, RED = "#006CB8", "#12305A", "#9AA3AF", "#D9E6F3", "#49A09A", "#D1495B"
KO = {"squat_ok": "스쿼트 깊게", "squat_half": "스쿼트 얕게", "lunge_ok": "런지 깊게", "lunge_half": "런지 얕게",
      "jack_ok": "팔 벌려 뛰기 크게", "jack_half": "팔 벌려 뛰기 작게"}
ORDER = ["squat_ok", "squat_half", "lunge_ok", "lunge_half", "jack_ok", "jack_half"]
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30)]
EXPS = ["E0_baseline", "E1_window3s", "E2_stride5", "E3_angle", "E4_angle_arm", "E5_cnn1d",
        "E6_leg_posture_free", "E7_maxpool", "E8_mirror", "E9_class_weight"]
CHANGE = ["제공 MLP", "윈도우 3초", "간격 5", "관절 각도", "팔 특징", "1D-CNN", "자세 특징 제외", "최댓값 풀링", "좌우 반전", "클래스 가중치"]

root = config.set_data_root(str(config.DATA_ROOT))
CLASSES = config.CLASSES
train = list_videos(root / "raw_keypoints", CLASSES)
test = list_videos(root / "test_keypoints", CLASSES)
extra = list_videos(root / "extra_test_s2", CLASSES)


def measure(v):
    m = load_keypoints(v["path"], "clean")
    kind = "wrist_up" if v["cls"].startswith("jack") else "knee"
    return m, signal(m, kind), kind


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("저장:", OUT / name)


def fig_label():
    lc = pd.read_csv(root / "label_check.csv")
    ex = pd.read_csv(root / "excluded.csv")
    s2 = [(v["cls"], np.percentile(measure(v)[1], 95)) for v in extra]
    bl = [np.percentile(signal(load_keypoints(p, "clean"), "knee"), 95) for p in sorted((root / "extra_test_s2" / "_borderline").glob("*.npz"))]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.5), gridspec_kw={"width_ratios": [2, 1]})
    rng = np.random.default_rng(0)
    for ax, group, lo, hi, unit in ((axes[0], ["squat_ok", "squat_half", "lunge_ok", "lunge_half"], 80, 90, "무릎 굽힘의 95 백분위수 (°)"),
                                    (axes[1], ["jack_ok", "jack_half"], 0.5, 0.65, "손목 높이의 95 백분위수")):
        ax.axhspan(lo, hi, color="#F1D9DD", zorder=0)
        ax.axhline(hi, color=RED, lw=1, ls="--"); ax.axhline(lo, color=RED, lw=1, ls="--")
        for i, c in enumerate(group):
            d = lc[lc["class"] == c]
            tr = d[d.video_id.str.startswith("raw_")]["top"].values
            te = d[d.video_id.str.startswith("test_")]["top"].values
            ax.scatter(i + rng.uniform(-0.13, 0.13, len(tr)), tr, s=46, color=BLUE, alpha=0.85, label="학습·검증 (s1)" if i == 0 else None, zorder=3)
            ax.scatter(i + rng.uniform(-0.05, 0.05, len(te)) + 0.22, te, s=62, marker="D", color=NAVY, label="테스트 (s1, 다른 장소)" if i == 0 else None, zorder=3)
            e = ex[ex.video_id.str.startswith(c + "/")]["value"].values
            ax.scatter(i + rng.uniform(-0.1, 0.1, len(e)), e, s=62, marker="x", color=RED, lw=2, label="제외" if (len(e) and unit.startswith("무릎")) else None, zorder=4)
            sv = [x for cc, x in s2 if cc == c]
            ax.scatter(np.full(len(sv), i - 0.25), sv, s=62, marker="^", color=TEAL, label="다른 사람 (s2)" if i == 0 else None, zorder=3)
        if unit.startswith("무릎") and bl:
            ax.scatter([3 - 0.25] * len(bl), bl, s=62, marker="^", facecolor="white", edgecolor=TEAL, lw=1.6, label="다른 사람, 기준 사이라 제외", zorder=4)
        ax.set_xticks(range(len(group))); ax.set_xticklabels([KO[c] for c in group]); ax.set_ylabel(unit)
        ax.text(-0.55, (lo + hi) / 2, "기준 사이 (어느 라벨도 아님)", color=RED, fontsize=9, va="center", ha="left")
        ax.set_xlim(-0.6, len(group) - 0.4)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.2))
    save(fig, "fig_label.png")


def fig_preproc():
    pl = pd.read_csv(root / "postprocess_log.csv")
    v = next(x for x in train if x["video_id"] == "jack_half/s1_front_d0_01")
    raw, clean = load_keypoints(v["path"], "raw"), load_keypoints(v["path"], "clean")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.1), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.plot(np.arange(len(raw)) / 24.0, raw[:, 16, 1], color=GRAY, lw=1.4, label="후처리 전 (24fps)")
    ax.plot(np.arange(len(clean)) / 30.0, clean[:, 16, 1], color=BLUE, lw=2, label="후처리 뒤 (튐 제거, 스무딩, 30fps)")
    ax.set_xlabel("시간 (초)"); ax.set_ylabel("오른 손목 높이 (m)"); ax.set_title("팔 벌려 뛰기 영상 하나의 손목 높이"); ax.legend(frameon=False, fontsize=9.5)
    ax = axes[1]
    b = ax.bar(["후처리 전", "후처리 뒤"], [pl.jitter_raw.mean(), pl.jitter_clean.mean()], color=[GRAY, BLUE], width=0.55)
    ax.bar_label(b, fmt="%.1f", fontsize=11); ax.set_title("프레임 사이 떨림 (영상 35개 평균)"); ax.set_ylabel("가속도 크기 평균")
    save(fig, "fig_preproc.png")
    return {"jitter_raw": float(pl.jitter_raw.mean()), "jitter_clean": float(pl.jitter_clean.mean()), "spikes": int(pl.spikes_removed.sum()),
            "resampled": int(pl.resampled_to_30fps.sum()), "n": len(pl), "missing": int(pl.missing.sum())}


def fig_window():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.2), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axes[0]
    for c, col in (("squat_ok", BLUE), ("squat_half", NAVY)):
        v = next(x for x in train if x["cls"] == c and "d2_03" in x["video_id"])
        _, s, _ = measure(v)
        ax.plot(np.arange(len(s)) / 30.0, s, color=col, lw=2, label=KO[c])
    ax.axhline(90, color=RED, ls="--", lw=1); ax.axhline(80, color=RED, ls="--", lw=1)
    ax.axvspan(0.4, 1.4, color=GRAY, alpha=0.35); ax.text(0.9, 4, "1초 윈도우", ha="center", fontsize=9.5, color="#3A4350")
    ax.axvspan(2.2, 5.2, color=LIGHT, alpha=0.9); ax.text(3.7, 4, "3초 윈도우", ha="center", fontsize=9.5, color=NAVY)
    ax.set_xlim(0, 13.5); ax.set_ylim(0, 135); ax.set_xlabel("시간 (초)"); ax.set_ylabel("무릎 굽힘 (°)")
    ax.set_title("깊게와 얕게는 가장 깊이 앉은 순간에만 다르다"); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    ax = axes[1]
    b = ax.bar(["극점을 담은\n윈도우", "극점이 없는\n윈도우"], [66.2, 44.6], color=[BLUE, GRAY], width=0.55)
    ax.bar_label(b, fmt="%.1f%%", fontsize=11); ax.set_ylim(0, 80); ax.set_ylabel("정확도 (%)"); ax.set_title("베이스라인의 윈도우 정확도")
    save(fig, "fig_window.png")


def load_exp(name):
    d = json.loads((RES / "experiments" / f"kfold__{name}.json").read_text(encoding="utf-8"))
    acc = np.array([r["win_acc"] for r in d["rows"] if r["fold"] == "all"]) * 100
    f1 = np.array([r["win_f1"] for r in d["rows"] if r["fold"] == "all"]) * 100
    cm = np.array(d["cm"], dtype=float)
    return acc, f1, cm, d["params"]


def fig_progress():
    E = [load_exp(n) for n in EXPS]
    fig, ax = plt.subplots(figsize=(11.5, 3.6))
    m = [e[0].mean() for e in E]; s = [e[0].std() for e in E]
    col = [GRAY] + [BLUE] * 5 + [TEAL] * 4
    b = ax.bar(range(10), m, yerr=s, color=col, width=0.62, error_kw={"ecolor": "#3A4350", "capsize": 3, "lw": 1})
    for i, (mm, ss) in enumerate(zip(m, s)):
        ax.text(i, mm + ss + 1.2, f"{mm:.1f}", ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xticks(range(10)); ax.set_xticklabels([f"E{i}\n{c}" for i, c in enumerate(CHANGE)], fontsize=9.5)
    ax.set_ylim(40, 96); ax.set_ylabel("윈도우 정확도 (%)\n영상 단위 5-fold, 시드 3개")
    ax.axvline(5.5, color="#3A4350", ls=":", lw=1.2); ax.text(5.58, 94, "서술형 평가 이후", fontsize=9.5, color=TEAL, va="top")
    ax.text(5.42, 94, "서술형 평가 시점까지", fontsize=9.5, color=BLUE, va="top", ha="right")
    save(fig, "fig_progress.png")
    return {n: (float(e[0].mean()), float(e[0].std()), float(e[1].mean()), float(e[1].std()), e[3]) for n, e in zip(EXPS, E)}


def fig_recall():
    R = np.array([(lambda cm: cm.diagonal() / cm.sum(1))(load_exp(n)[2]) for n in EXPS])   # (10, 6) CLASSES 순서
    idx = [CLASSES.index(c) for c in ORDER]
    R = R[:, idx].T
    fig, ax = plt.subplots(figsize=(11.5, 3.0))
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(6):
        for j in range(10):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=10, color="white" if R[i, j] > 0.6 else NAVY)
    ax.set_xticks(range(10)); ax.set_xticklabels([f"E{i} {c}" for i, c in enumerate(CHANGE)], fontsize=9, rotation=18, ha="right")
    ax.set_yticks(range(6)); ax.set_yticklabels([KO[c] for c in ORDER], fontsize=10)
    ax.axvline(5.5, color="white", lw=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_recall.png")
    return R


def fig_cm():
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    out = {}
    for ax, (name, title) in zip(axes, (("baseline_mlp", "베이스라인 MLP"), ("final_cnn1d", "평가 시점 모델 (E5)"), ("final_v3", "최종 모델 (E12), 반복이 담긴 윈도우"))):
        d = json.loads((RES / f"summary_test_{name}.json").read_text(encoding="utf-8"))
        cls = d["classes"]; idx = [cls.index(c) for c in ORDER]
        cm = np.array(d["confusion_matrix_window"], dtype=float)[np.ix_(idx, idx)]
        n = cm / cm.sum(1, keepdims=True)
        ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if cm[i, j]:
                    ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=10.5, color="white" if n[i, j] > 0.55 else NAVY,
                            fontweight="bold" if i != j else "normal")
        short = ["스쿼트\n깊게", "스쿼트\n얕게", "런지\n깊게", "런지\n얕게", "뛰기\n크게", "뛰기\n작게"]
        ax.set_xticks(range(6)); ax.set_xticklabels(short, fontsize=8.8); ax.set_yticks(range(6)); ax.set_yticklabels(short if ax is axes[0] else [], fontsize=8.8)
        ax.set_title(f"{title}\n윈도우 정확도 {d['win_acc'] * 100:.1f}%, 영상 {round(d['vid_acc'] * d['n_videos'])}/{d['n_videos']}", fontsize=11)
        ax.set_xlabel("예측"); ax.tick_params(length=0)
        if ax is axes[0]:
            ax.set_ylabel("정답")
        for sp in ax.spines.values():
            sp.set_visible(False)
        out[name] = d
    save(fig, "fig_cm_test.png")
    return out


def window_table(name, v):
    """한 영상의 모든 윈도우에 대한 예측. 열: center(초), correct, has_rep, conf"""
    from dataclasses import replace
    model, exp, mu, sd, classes = load_checkpoint(ROOT / "checkpoints" / f"{name}.pth")
    exp = replace(exp, windows="all")
    f = featurize([v], exp)[0]
    p = predict_proba(model, f, mu, sd)
    has = windows_with_rep(load_keypoints(v["path"], exp.keypoints), v["cls"], len(f), exp.seq_len, exp.stride, exp.frame_step)
    start = np.arange(len(f)) * exp.stride * exp.frame_step / 30.0
    return pd.DataFrame({"center": start + exp.seq_len * exp.frame_step / 60.0, "correct": p.argmax(1) == v["label"],
                         "has_rep": has, "conf": p.max(1), "pred": [classes[k] for k in p.argmax(1)]})


def window_strip(ax, w, label):
    for _, r in w.iterrows():
        ax.barh(0, 0.46, left=r.center - 0.23, color=BLUE if r.correct else RED, height=0.8, alpha=1.0 if r.has_rep else 0.28)
    k = w[w.has_rep]
    ax.set_yticks([0]); ax.set_yticklabels([f"{label}\n{int(k.correct.sum())} / {len(k)}"], fontsize=9.5); ax.set_ylim(-0.6, 0.6)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)


def fig_fail_lunge():
    v = next(x for x in test if x["cls"] == "lunge_half")
    _, s, _ = measure(v)
    t = np.arange(len(s)) / 30.0
    fig, axes = plt.subplots(4, 1, figsize=(11.5, 4.7), sharex=True, gridspec_kw={"height_ratios": [3.0, 0.5, 0.5, 0.5], "hspace": 0.12})
    ax = axes[0]
    ax.plot(t, s, color=NAVY, lw=1.8)
    ax.axhspan(80, 90, color="#F1D9DD"); ax.axhline(80, color=RED, ls="--", lw=1)
    ax.text(t[-1], 85, "기준 사이 (80~90°)", color=RED, fontsize=9, ha="right", va="center")
    ax.set_ylabel("무릎 굽힘 (°)"); ax.set_title("테스트의 런지 얕게 영상: 무릎 각도와 윈도우별 예측")
    out = {}
    for ax, name, lab in ((axes[1], "final_cnn1d", "평가 시점 (E5)"), (axes[2], "final_v2", "E9"), (axes[3], "final_v3", "최종 (E12)")):
        w = window_table(name, v)
        window_strip(ax, w, lab)
        k = w[w.has_rep]
        out[name] = {"all": [int(w.correct.sum()), len(w)], "rep": [int(k.correct.sum()), len(k)],
                     "conf_wrong": float(k.conf[~k.correct].mean()) if (~k.correct).any() else None, "conf_right": float(k.conf[k.correct].mean())}
    axes[3].set_xlabel("시간 (초). 막대는 윈도우 가운데 시각, 파랑은 맞힘, 빨강은 런지 깊게로 틀림, 옅은 막대는 반복이 담기지 않은 윈도우 (왼쪽 숫자에서 제외)")
    save(fig, "fig_fail_lunge.png")
    return out


def fig_rep():
    """반복이 담기지 않은 윈도우: 학습 영상 하나의 예와 클래스별 수, 그 윈도우에서의 E9 정확도."""
    v = next(x for x in train if x["video_id"] == "squat_ok/s1_mix_d2_01")
    motion = load_keypoints(v["path"], "clean")
    s = signal(motion, "knee"); t = np.arange(len(s)) / 30.0
    peaks = rep_frames(s)
    n = (len(s) // 3 - 30) // 5 + 1
    has = windows_with_rep(motion, v["cls"], n, 30, 5, 3)
    fig = plt.figure(figsize=(12.5, 3.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.5, 1], height_ratios=[3.2, 0.6], hspace=0.12, wspace=0.2)
    ax = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[1, 0], sharex=ax); bx = fig.add_subplot(gs[:, 1])
    ax.plot(t, s, color=NAVY, lw=1.8); ax.plot(t[peaks], s[peaks], "o", color=RED, ms=6, label="반복의 극점")
    ax.set_ylabel("무릎 굽힘 (°)"); ax.set_title("스쿼트 깊게 학습 영상 하나: 앞 8초는 서 있는 구간", loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); plt.setp(ax.get_xticklabels(), visible=False)
    for k in range(n):
        c = k * 0.5 + 1.5
        ax2.barh(0, 0.46, left=c - 0.23, color=BLUE if has[k] else GRAY, height=0.8)
    ax2.set_yticks([0]); ax2.set_yticklabels(["3초 윈도우"], fontsize=9.5); ax2.set_ylim(-0.6, 0.6)
    ax2.spines["left"].set_visible(False); ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("시간 (초). 파랑은 극점이 담긴 윈도우, 회색은 담기지 않은 윈도우 (라벨은 둘 다 스쿼트 깊게)")
    a = np.array(json.loads((RES / "experiments" / "kfold__E9_class_weight.json").read_text(encoding="utf-8"))["cm"], dtype=float)
    b = np.array(json.loads((RES / "experiments" / "kfold__E11_rep_eval.json").read_text(encoding="utf-8"))["cm"], dtype=float)
    acc_rep = np.trace(b) / b.sum() * 100; acc_no = (np.trace(a) - np.trace(b)) / (a.sum() - b.sum()) * 100
    bars = bx.bar(["극점이 담긴\n윈도우 (394개)", "담기지 않은\n윈도우 (54개)"], [acc_rep, acc_no], color=[BLUE, GRAY], width=0.55)
    bx.bar_label(bars, fmt="%.1f%%", fontsize=11, fontweight="bold", color=NAVY)
    bx.set_ylim(0, 110); bx.set_ylabel("E9 의 윈도우 정확도 (%)"); bx.set_title("같은 모델(E9)의 정확도", fontsize=11)
    save(fig, "fig_rep.png")
    per = {c: [int(a[i].sum() / 3), int(b[i].sum() / 3), int(a[i].sum() - a[i, i]), int(b[i].sum() - b[i, i])] for i, c in enumerate(CLASSES)}
    return {"acc_rep": float(acc_rep), "acc_norep": float(acc_no), "per_class_all_rep_wrongall_wrongrep": per,
            "E9_wrong": int(a.sum() - np.trace(a)), "E9_wrong_rep": int(b.sum() - np.trace(b))}


def fig_s2():
    _, exp, _, _, classes = load_checkpoint(ROOT / "checkpoints" / "final_cnn1d.pth")
    names = ["무릎 굽힘 최대 (°)", "몸통 기울기 (°)", "고관절 굽힘 최대 (°)", "골반 높이"]

    def stat(vs):
        W = np.concatenate([f for f in featurize(vs, exp) if len(f)])
        return [np.degrees(np.median(np.maximum(W[:, :, 0], W[:, :, 1]).max(1))), np.degrees(np.median(W[:, :, 4])),
                np.degrees(np.median(np.maximum(W[:, :, 2], W[:, :, 3]).max(1))), np.median(W[:, :, 8])]
    groups = [("본인 런지 깊게 (학습)", [v for v in train if v["cls"] == "lunge_ok"], BLUE),
              ("본인 런지 얕게 (학습)", [v for v in train if v["cls"] == "lunge_half"], NAVY),
              ("다른 사람 런지 얕게", [v for v in extra if v["cls"] == "lunge_half"], TEAL)]
    S = [stat(g[1]) for g in groups]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.0))
    for k, ax in enumerate(axes):
        b = ax.bar(range(3), [s[k] for s in S], color=[g[2] for g in groups], width=0.62)
        ax.bar_label(b, fmt="%.2f" if k == 3 else "%.0f", fontsize=10.5)
        ax.set_xticks([]); ax.set_title(names[k], fontsize=11)
        if k == 3:
            ax.set_ylim(0.6, 0.95)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=g[2]) for g in groups], [g[0] for g in groups], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.08))
    save(fig, "fig_s2.png")
    return {g[0]: [float(x) for x in st] for g, st in zip(groups, S)}


def fig_view():
    """같은 영상 안에서 정면으로 선 구간과 45° 로 돌아선 구간의 무릎 굽힘 최댓값(97 백분위수)을 따로 잰다."""
    res = {}
    for c in ("squat_ok", "squat_half"):
        F, D = [], []
        for v in train + test:
            if v["cls"] != c:
                continue
            m, s, _ = measure(v)
            h = m[:, 23] - m[:, 24]
            yaw = np.abs(np.degrees(np.arctan2(h[:, 2], h[:, 0]))); yaw = np.minimum(yaw, 180 - yaw)
            if (yaw < 25).sum() > 30 and (yaw > 45).sum() > 30:
                F.append(np.percentile(s[yaw < 25], 97)); D.append(np.percentile(s[yaw > 45], 97))
        res[c] = (float(np.mean(F)), float(np.std(F)), float(np.mean(D)), float(np.std(D)), len(F))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = np.arange(2)
    b1 = ax.bar(x - 0.19, [res["squat_ok"][0], res["squat_half"][0]], 0.36, yerr=[res["squat_ok"][1], res["squat_half"][1]], color=GRAY, label="정면으로 선 구간", error_kw={"capsize": 3, "lw": 1})
    b2 = ax.bar(x + 0.19, [res["squat_ok"][2], res["squat_half"][2]], 0.36, yerr=[res["squat_ok"][3], res["squat_half"][3]], color=BLUE, label="45° 로 돌아선 구간", error_kw={"capsize": 3, "lw": 1})
    ax.bar_label(b1, fmt="%.0f°", fontsize=11, padding=4); ax.bar_label(b2, fmt="%.0f°", fontsize=11, padding=4)
    ax.axhspan(80, 90, color="#F1D9DD", zorder=0)
    ax.set_xticks(x); ax.set_xticklabels(["스쿼트 깊게", "스쿼트 얕게"]); ax.set_ylim(0, 135); ax.set_ylabel("측정된 무릎 굽힘 최대 (°)")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "fig_view.png")
    return res


def fig_arch():
    fig, ax = plt.subplots(figsize=(12, 3.3))
    ax.set_xlim(0, 12); ax.set_ylim(0, 3.3); ax.axis("off")

    def row(y, label, boxes, color):
        ax.text(0.0, y + 0.42, label, fontsize=11, fontweight="bold", color=color, va="center")
        x = 1.75
        for i, (txt, w) in enumerate(boxes):
            ax.add_patch(FancyBboxPatch((x, y), w, 0.84, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white" if i else LIGHT, ec=color, lw=1.5))
            ax.text(x + w / 2, y + 0.42, txt, ha="center", va="center", fontsize=9.6, color=NAVY)
            if i < len(boxes) - 1:
                ax.annotate("", xy=(x + w + 0.26, y + 0.42), xytext=(x + w + 0.04, y + 0.42), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
            x += w + 0.3
    row(2.2, "베이스라인 MLP", [("입력 (30, 99)\n1초, 좌표", 1.5), ("Flatten\n2,970", 1.2), ("Linear 128\nReLU", 1.4), ("Linear 64\nReLU", 1.4), ("Linear 6", 1.2)], GRAY)
    row(1.1, "평가 시점 (E5)", [("입력 (30, 15)\n3초, 각도 9 + 팔 6", 1.9), ("Conv1d 15→64\nk=5, ReLU", 1.6), ("Conv1d 64→64\nk=5, ReLU", 1.6), ("시간축 평균", 1.4), ("Linear 6", 1.2)], BLUE)
    row(0.0, "최종 (E12)", [("입력 (30, 11)\n3초, 다리 5 + 팔 6", 1.9), ("Conv1d 11→64\nk=5, ReLU", 1.6), ("Conv1d 64→64\nk=5, ReLU", 1.6), ("시간축 최댓값", 1.4), ("Linear 6", 1.2)], TEAL)
    save(fig, "fig_arch.png")


if __name__ == "__main__":
    fig_label(); info = {"preproc": fig_preproc()}; fig_window()
    info["exp"] = fig_progress(); info["recall"] = fig_recall().round(3).tolist(); fig_cm(); info["fail_lunge"] = fig_fail_lunge(); info["rep"] = fig_rep(); info["s2"] = fig_s2(); info["view"] = fig_view(); fig_arch()
    (OUT / "numbers.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False)[:1500])
