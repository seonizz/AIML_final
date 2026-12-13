"""영상마다 라벨 기준(config.LABEL_RULES)에 맞게 찍혔는지 키포인트로 확인한다.

    python scripts/check_labels.py

반복마다 무릎이 가장 많이 굽은 각도(스쿼트, 런지)나 손목이 가장 높이 올라간 높이(팔 벌려 뛰기)를 재고,
그 영상의 반복들 중앙값을 기준과 비교한다. 기준에 맞지 않는 영상은 다시 찍거나 제외한다.
촬영 직후에 실행해 그 자리에서 다시 찍을 영상을 고르는 용도다.

출력: data/label_check.csv (영상별 반복 수, 1회 소요 시간, 측정값, 판정), results/label_check.png (클래스별 분포)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har.features import joint_angles  # noqa: E402
from har.io import list_videos, load_keypoints  # noqa: E402

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24
OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b}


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


def rep_peaks(x, fps=config.FPS):
    """반복마다의 최댓값. 봉우리는 전체 움직임 폭의 30% 이상 솟고 서로 0.4초 이상 떨어진 것만 센다."""
    span = np.percentile(x, 98) - np.percentile(x, 2)
    idx, _ = find_peaks(x, prominence=max(0.3 * span, 1e-6), distance=int(0.4 * fps))
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    a = ap.parse_args()
    root = config.set_data_root(a.data_root)

    rows = []
    for sub in ("raw_keypoints", "test_keypoints"):
        for v in list_videos(root / sub, config.CLASSES):
            rule = config.LABEL_RULES.get(v["cls"])
            if rule is None:
                continue
            metric, op, thr = rule
            x = signal(load_keypoints(v["path"], "clean"), metric)
            peaks = rep_peaks(x)
            if len(peaks) == 0:
                rows.append({"video_id": f"{sub}/{v['video_id']}", "class": v["cls"], "metric": metric, "reps": 0,
                             "sec_per_rep": np.nan, "median": np.nan, "min": np.nan, "max": np.nan,
                             "rule": f"{op} {thr:g}", "ok": False, "reps_off": 0})
                continue
            vals = x[peaks]
            good = OPS[op](vals, thr)
            rows.append({"video_id": f"{sub}/{v['video_id']}", "class": v["cls"], "metric": metric, "reps": len(peaks),
                         "sec_per_rep": round(float(np.median(np.diff(peaks))) / config.FPS, 2) if len(peaks) > 1 else np.nan,
                         "median": round(float(np.median(vals)), 2), "min": round(float(vals.min()), 2),
                         "max": round(float(vals.max()), 2), "rule": f"{op} {thr:g}",
                         "ok": bool(OPS[op](np.median(vals), thr)), "reps_off": int((~good).sum())})
    if not rows:
        sys.exit("확인할 영상이 없습니다. 클래스 폴더 이름이 config.LABEL_RULES 의 이름과 같은지 확인하세요: "
                 + ", ".join(config.LABEL_RULES))
    df = pd.DataFrame(rows)
    df.to_csv(root / "label_check.csv", index=False)
    print(df.to_string(index=False))

    print("\n[클래스별 요약] 영상 중앙값의 범위, 1회 소요 시간")
    for cls, g in df.groupby("class"):
        print(f"  {cls:11s} 영상 {len(g):2d}개 | {g['metric'].iloc[0]} {g['median'].min():.1f} ~ {g['median'].max():.1f} "
              f"(기준 {g['rule'].iloc[0]}) | 1회 {g['sec_per_rep'].median():.1f}초 | 기준 밖 영상 {int((~g['ok']).sum())}개")
    bad = df[~df["ok"]]
    if len(bad):
        print(f"\n[다시 찍거나 제외할 영상 {len(bad)}개] " + ", ".join(bad["video_id"]))
    part = df[df["ok"] & (df["reps_off"] > 0)]
    if len(part):
        print(f"[참고] 영상 전체로는 기준에 맞지만 일부 반복이 기준 밖인 영상 {len(part)}개: " + ", ".join(part["video_id"]))

    # 같은 운동의 _ok 와 _half 는 속도가 같아야 한다 (다르면 모델이 깊이 대신 속도로 구분할 수 있다)
    for ex in sorted({c.rsplit("_", 1)[0] for c in df["class"]}):
        t = {q: df.loc[df["class"] == f"{ex}_{q}", "sec_per_rep"].median() for q in ("ok", "half")}
        if all(np.isfinite(list(t.values()))) and abs(t["ok"] - t["half"]) > 0.25 * max(t.values()):
            print(f"[주의] {ex}: 1회 소요 시간이 ok {t['ok']:.1f}초, half {t['half']:.1f}초로 25% 넘게 다릅니다.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = list(dict.fromkeys(df["metric"]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.8 * len(metrics), 3.6), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        d = df[df["metric"] == m].dropna(subset=["median"])
        classes = list(dict.fromkeys(d["class"]))
        for i, c in enumerate(classes):
            g = d[d["class"] == c]
            ax.scatter(np.full(len(g), i) + np.linspace(-0.15, 0.15, len(g)), g["median"], s=22, alpha=0.8)
            op, thr = config.LABEL_RULES[c][1], config.LABEL_RULES[c][2]
            ax.hlines(thr, i - 0.35, i + 0.35, color="gray", ls="--", lw=1)
        ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=20, fontsize=8)
        ax.set_ylabel("knee flexion at rep peak (deg)" if m == "knee" else "wrist height above shoulder / torso length")
        ax.set_title("per-video median, dashed = label threshold", fontsize=9)
    fig.tight_layout()
    config.RESULT_DIR.mkdir(exist_ok=True)
    fig.savefig(config.RESULT_DIR / "label_check.png", dpi=150)
    print(f"\n저장: {root / 'label_check.csv'}, {config.RESULT_DIR / 'label_check.png'}")


if __name__ == "__main__":
    main()
