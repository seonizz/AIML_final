"""학습한 모델이 어디서 틀리는지 찾는다: 헷갈린 클래스 쌍, 정확도가 낮은 영상, 틀린 구간의 시각.

    python scripts/analyze_errors.py                              # baseline_mlp, 검증 영상
    python scripts/analyze_errors.py --ckpt checkpoints/<이름>.pth
    python scripts/analyze_errors.py --split test                 # 테스트 영상 (최종 평가 뒤에만)

출력 (results/)
  errors_<val|test>_<이름>.md    헷갈린 쌍, 조건별 정확도, 영상별 정확도, 틀린 구간 목록
  windows_<val|test>_<이름>.csv  윈도우마다 영상, 시작·끝 시각(초), 정답, 예측, 확신도

틀린 구간의 시각은 원본 영상에서 그 부분을 다시 볼 때 쓴다. 다음 실험은 여기서 찾은 문제 하나를 골라 정한다.
검증 영상은 체크포인트에 기록된 목록을 쓴다. 그 모델이 학습 때 한 번도 보지 않은 영상이다.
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
from har.io import list_videos, load_keypoints  # noqa: E402
from har.reps import windows_with_rep  # noqa: E402
from har.pipeline import checkpoint_val_videos, featurize, load_checkpoint, predict_proba, stack  # noqa: E402


def wrong_spans(g):
    """한 영상의 윈도우 표에서, 같은 클래스로 연달아 틀린 윈도우를 하나의 구간으로 묶는다."""
    spans, cur = [], None
    for r in g.itertuples():
        if r.correct:
            cur = None
        elif cur and cur["pred"] == r.pred:
            cur["end_s"], cur["n"] = r.end_s, cur["n"] + 1
            cur["conf"].append(r.confidence)
        else:
            cur = {"start_s": r.start_s, "end_s": r.end_s, "pred": r.pred, "n": 1, "conf": [r.confidence]}
            spans.append(cur)
    return spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--ckpt", default=None, help="기본: <체크포인트 폴더>/baseline_mlp.pth")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    root = config.set_data_root(a.data_root)
    a.ckpt = a.ckpt or str(config.CKPT_DIR / "baseline_mlp.pth")

    model, exp, mu, sd, classes = load_checkpoint(a.ckpt)
    if a.split == "val":
        keep = set(checkpoint_val_videos(a.ckpt))
        if not keep:
            sys.exit("이 체크포인트에는 검증 영상 목록이 없습니다 (--full 로 학습했거나 예전 버전). p3_train.py 로 다시 학습하세요.")
        videos = [v for v in list_videos(root / "raw_keypoints", classes) if v["video_id"] in keep]
    else:
        videos = list_videos(root / "test_keypoints", classes)
    if not videos:
        sys.exit(f"{a.split} 영상이 없습니다.")

    rep_model = exp.windows != "all"                     # 반복의 극점이 담긴 윈도우로 학습한 모델
    exp = replace(exp, windows="all")                    # 윈도우 번호와 시각이 맞도록 전체 윈도우로 예측한 뒤 has_rep 으로 가린다
    feats = featurize(videos, exp)
    X, y, vid = stack(videos, feats, range(len(videos)))
    proba = predict_proba(model, X, mu, sd)
    pred = proba.argmax(1)

    # 윈도우 i 의 시작 프레임 = i × stride × frame_step (30fps 기준). 길이 = (seq_len - 1) × frame_step + 1 프레임
    span = ((exp.seq_len - 1) * exp.frame_step + 1) / config.FPS
    rows = []
    for i, v in enumerate(videos):
        has_rep = windows_with_rep(load_keypoints(v["path"], exp.keypoints), v["cls"], int((vid == i).sum()),
                                   exp.seq_len, exp.stride, exp.frame_step)
        for k, j in enumerate(np.flatnonzero(vid == i)):
            start = k * exp.stride * exp.frame_step / config.FPS
            rows.append({"video_id": v["video_id"], "subject": v["subject"], "view": v["view"], "cond": v["cond"],
                         "window": k, "start_s": round(start, 2), "end_s": round(start + span, 2), "has_rep": bool(has_rep[k]),
                         "true": v["cls"], "pred": classes[int(pred[j])], "confidence": round(float(proba[j].max()), 3),
                         "p_true": round(float(proba[j, v["label"]]), 3)})
    df = pd.DataFrame(rows)
    df["correct"] = df["true"] == df["pred"]
    config.RESULT_DIR.mkdir(exist_ok=True)
    df.to_csv(config.RESULT_DIR / f"windows_{a.split}_{exp.name}.csv", index=False)
    if rep_model:                                        # 아래 요약은 그 모델을 채점한 윈도우(극점이 담긴 것)로만 만든다
        df = df[df["has_rep"]].reset_index(drop=True)

    out = [f"# 오답 분석: {exp.name} ({'검증' if a.split == 'val' else '테스트'} 영상 {len(videos)}개, 윈도우 {len(df)}개)", "",
           f"설정: {exp.model}, 좌표 {exp.keypoints}, 특징 {exp.features}, 윈도우 {span:.1f}초", "",
           f"윈도우 정확도 {df['correct'].mean():.3f}", ""]

    out += ["## 가장 많이 헷갈린 클래스 쌍", ""]
    wrong = df[~df["correct"]]
    if len(wrong) == 0:
        out += ["틀린 윈도우가 없다.", ""]
    else:
        pairs = wrong.groupby(["true", "pred"]).size().sort_values(ascending=False)
        n_true = df.groupby("true").size()
        out += ["| 정답 | 예측 | 윈도우 수 | 그 정답 클래스 윈도우 중 비율 |", "|---|---|---|---|"]
        out += [f"| {t} | {p} | {n} | {n / n_true[t]:.1%} |" for (t, p), n in pairs.items()]
        out.append("")

    out += ["## 클래스별 recall (그 클래스의 윈도우 중 맞힌 비율)", "", "| 클래스 | recall | 윈도우 수 |", "|---|---|---|"]
    out += [f"| {c} | {g.mean():.3f} | {len(g)} |" for c, g in df.groupby("true")["correct"]]
    out.append("")

    for key, title in (("view", "카메라 각도"), ("subject", "사람"), ("cond", "촬영 조건")):
        if df[key].nunique() > 1:
            out += [f"## {title}별 윈도우 정확도", "", f"| {title} | 정확도 | 윈도우 수 |", "|---|---|---|"]
            out += [f"| {k} | {g.mean():.3f} | {len(g)} |" for k, g in df.groupby(key)["correct"]]
            out.append("")

    per_video = df.groupby("video_id").agg(true=("true", "first"), acc=("correct", "mean"), n=("correct", "size"),
                                           p_true=("p_true", "mean")).sort_values("acc")
    out += ["## 영상별 윈도우 정확도 (낮은 순)", "", "| 영상 | 정답 | 정확도 | 윈도우 수 | 정답 클래스 확률 평균 |", "|---|---|---|---|---|"]
    out += [f"| {vid_} | {r.true} | {r.acc:.2f} | {r.n} | {r.p_true:.2f} |" for vid_, r in per_video.iterrows()]
    out.append("")

    out += ["## 틀린 구간 (원본 영상에서 다시 볼 부분)", ""]
    listed = 0
    for vid_, g in df.groupby("video_id", sort=False):
        for s in wrong_spans(g):
            out.append(f"- `{vid_}` {s['start_s']:.1f}~{s['end_s']:.1f}초: 정답 {g['true'].iloc[0]} → 예측 {s['pred']} "
                       f"(윈도우 {s['n']}개, 확신도 평균 {np.mean(s['conf']):.2f})")
            listed += 1
    if not listed:
        out.append("없음")
    path = config.RESULT_DIR / f"errors_{a.split}_{exp.name}.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    print(f"\n저장: {path}, {config.RESULT_DIR / f'windows_{a.split}_{exp.name}.csv'}")


if __name__ == "__main__":
    main()
