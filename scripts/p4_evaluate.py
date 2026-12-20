"""학습에 한 번도 쓰지 않은 테스트 영상(data/test_keypoints)으로 최종 평가한다.

    python scripts/p4_evaluate.py                                  # checkpoints/baseline_mlp.pth
    python scripts/p4_evaluate.py --ckpt checkpoints/<이름>.pth

출력 (results/)
  test_<이름>.csv       영상별 정답·예측·확신도·윈도우 정답률 (실패 사례 찾기용)
  cm_test_<이름>.png    혼동 행렬
"""
import argparse
from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har.io import list_videos  # noqa: E402
from har.pipeline import featurize, load_checkpoint, predict_proba, score, stack  # noqa: E402
from har.plots import plot_confusion, write_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--ckpt", default=None, help="기본: <체크포인트 폴더>/baseline_mlp.pth")
    ap.add_argument("--rep-only", action="store_true",
                    help="반복의 극점이 담긴 윈도우만 채점한다 (전체 윈도우로 학습한 모델을 같은 기준으로 비교할 때). 결과 이름에 _rep 이 붙는다")
    a = ap.parse_args()
    root = config.set_data_root(a.data_root)
    a.ckpt = a.ckpt or str(config.CKPT_DIR / "baseline_mlp.pth")

    model, exp, mu, sd, classes = load_checkpoint(a.ckpt)
    if a.rep_only and exp.windows == "all":
        exp = replace(exp, windows="rep_eval", name=exp.name + "_rep")
    videos = list_videos(root / "test_keypoints", classes)
    if not videos:
        sys.exit("test_keypoints 에 파일이 없습니다.")
    feats = featurize(videos, exp)                 # 체크포인트에 저장된 조건(exp)으로 똑같이 전처리
    X, y, vid = stack(videos, feats, range(len(videos)))
    proba = predict_proba(model, X, mu, sd)
    m = score(proba, y, vid, len(classes))

    print(f"모델: {exp.name} ({exp.model}, {exp.features}, 좌표 {exp.keypoints}) | 테스트 영상 {len(videos)}개, 윈도우 {len(y)}개")
    print(f"윈도우 정확도 {m['win_acc']:.3f} | 윈도우 macro-F1 {m['win_f1']:.3f} | "
          f"영상 정확도 {m['vid_acc']:.3f} | 영상 macro-F1 {m['vid_f1']:.3f}")

    rows = []
    for i, v in enumerate(videos):
        p = proba[vid == i]
        if len(p) == 0:
            continue
        avg = p.mean(0)
        rows.append({"video_id": v["video_id"], "subject": v["subject"], "view": v["view"], "true": v["cls"],
                     "pred": classes[int(avg.argmax())], "confidence": round(float(avg.max()), 3),
                     "window_acc": round(float((p.argmax(1) == v["label"]).mean()), 3), "n_windows": len(p)})
    df = pd.DataFrame(rows)
    df["correct"] = df["true"] == df["pred"]
    config.RESULT_DIR.mkdir(exist_ok=True)
    df.to_csv(config.RESULT_DIR / f"test_{exp.name}.csv", index=False)

    print("\n[조건별 영상 정확도]")
    for key in ("view", "subject", "true"):
        if (df[key] == "na").all():
            continue
        print(f"  {key}: " + ", ".join(f"{k} {g.mean():.2f} (n={len(g)})" for k, g in df.groupby(key)["correct"]))
    wrong = df[~df["correct"]]
    print(f"\n[틀린 영상 {len(wrong)}개]")
    if len(wrong):
        print(wrong[["video_id", "true", "pred", "confidence", "window_acc"]].to_string(index=False))
    plot_confusion(m["cm_win"], classes, config.RESULT_DIR / f"cm_test_{exp.name}.png",
                   f"{exp.name} (test, window-level) acc {m['win_acc']:.3f}")
    write_summary(config.RESULT_DIR / f"summary_test_{exp.name}.md", f"{exp.name}: test (videos never used in training)",
                  classes, m, proba.argmax(1), y, [v["video_id"] for i, v in enumerate(videos) if len(feats[i])],
                  info={"model": exp.model, "features": exp.features, "keypoints": exp.keypoints})


if __name__ == "__main__":
    main()
