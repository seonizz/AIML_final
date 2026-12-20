"""학습에 없는 사람(s2)의 영상으로 여러 체크포인트를 비교한다. (평가 이후 추가)

python scripts/eval_extra_test.py
python scripts/eval_extra_test.py --dir data/extra_test_s2 --ckpts checkpoints/final_cnn1d.pth,checkpoints/final_v2.pth
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har.io import list_videos  # noqa: E402
from har.pipeline import featurize, load_checkpoint, predict_proba  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "extra_test_s2"))
    ap.add_argument("--ckpts", default="checkpoints/baseline_mlp.pth,checkpoints/final_cnn1d.pth,checkpoints/diag_leg_cnn1d.pth,checkpoints/final_v2.pth,checkpoints/final_v3.pth")
    ap.add_argument("--out", default="results/test_extra_s2.md")
    ap.add_argument("--title", default="다른 사람(s2) 테스트 결과 (평가 이후 추가)")
    a = ap.parse_args()
    lines = [f"# {a.title}", "",
             "영상마다 윈도우 확률을 평균해 가장 높은 클래스를 예측으로 했다. 괄호 안은 그 확률(확신도).", ""]
    ckpts = [ROOT / c for c in a.ckpts.split(",")]
    names = [c.stem for c in ckpts]
    lines += ["| 영상 | 정답 | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    rows, correct = {}, {n: [0, 0] for n in names}
    for ck, name in zip(ckpts, names):
        model, exp, mu, sd, classes = load_checkpoint(ck)
        videos = list_videos(Path(a.dir), classes)
        feats = featurize(videos, exp)
        for v, f in zip(videos, feats):
            key = (v["video_id"], v["cls"])
            if len(f) == 0:
                rows.setdefault(key, {})[name] = "윈도우 없음 (영상이 너무 짧음)"
                continue
            avg = predict_proba(model, f, mu, sd).mean(0)
            pred = classes[int(avg.argmax())]
            ok = pred == v["cls"]
            correct[name][0] += ok
            correct[name][1] += 1
            rows.setdefault(key, {})[name] = f"{'O' if ok else 'X'} {pred} ({avg.max():.2f})"
    for (vid, cls), r in rows.items():
        lines.append(f"| {vid} | {cls} | " + " | ".join(r.get(n, "") for n in names) + " |")
    lines += ["", "| 모델 | 맞힌 영상 |", "|---|---|"]
    lines += [f"| {n} | {c[0]} / {c[1]} |" for n, c in correct.items()]
    out = ROOT / a.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
