"""키포인트 폴더를 훑어 (1) 데이터셋 통계와 metadata.csv 를 만들고 (2) 베이스라인용 npy 를 저장한다.

    python scripts/p2_build_dataset.py [--data-root data]

출력
  <data-root>/metadata.csv            영상별 클래스·피험자·각도·프레임 수·분할(train/val/test)
  <data-root>/dataset/X_train.npy 등  제공 p3_train_mlp.py 가 읽는 형식 (N, 30, 99) 그대로
  <data-root>/labels.json             클래스 이름 → 정수 라벨

p3_train.py 는 dataset/ 의 npy 를 읽지 않고 키포인트 파일에서 같은 함수로 다시 만든다 (특징·윈도우 길이를
실험마다 바꾸기 때문). dataset/ 은 제공 p3_train_mlp.py 로도 같은 데이터를 학습해 볼 수 있게 남기는 것이다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har.io import list_videos, load_keypoints, load_raw  # noqa: E402
from har.pipeline import Exp, featurize, split_holdout, stack  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--keypoints", default=config.KEYPOINTS, choices=["raw", "provided", "clean", "target"],
                    help="입력 좌표 종류 (har/postprocess.py). raw 는 제공 p2 가 npz 를 바로 읽을 때와 같다")
    args = ap.parse_args()
    root = config.set_data_root(args.data_root)

    videos = list_videos(root / "raw_keypoints", config.CLASSES)
    tests = list_videos(root / "test_keypoints", config.CLASSES)
    if not videos:
        sys.exit(f"{root / 'raw_keypoints'} 에 키포인트 파일이 없습니다.")
    try:
        train_idx, val_idx = split_holdout(videos)
    except ValueError as e:
        sys.exit(f"[중단] {e}. 영상 단위로 학습/검증을 나누려면 클래스마다 영상이 2개 이상 있어야 합니다.")

    # ── metadata.csv ─────────────────────────────────────────────────────────
    rows = []
    for split, group in (("pool", videos), ("test", tests)):
        for i, v in enumerate(group):
            T = len(load_keypoints(v["path"], args.keypoints))          # 학습에 실제로 들어가는 프레임 수
            if v["path"].suffix == ".npz":
                seq, _, _, info = load_raw(v["path"])
                seconds, fps = len(seq) / info["fps"], info["fps"]
            else:
                seconds, fps = T / config.FPS, float(config.FPS)
            s = split if split == "test" else ("val" if i in val_idx else "train")
            rows.append({"video_id": v["video_id"], "class": v["cls"], "subject": v["subject"], "view": v["view"],
                         "cond": v["cond"], "take": v["take"], "frames": T, "src_fps": round(fps, 2),
                         "seconds": round(seconds, 1), "split": s})
    meta = pd.DataFrame(rows)
    meta.to_csv(root / "metadata.csv", index=False)

    print("\n[영상 수] 클래스 × 분할")
    print(pd.crosstab(meta["class"], meta["split"], margins=True).to_string())
    pool = meta[meta["split"] != "test"]
    for key, title in (("view", "카메라 각도"), ("subject", "사람")):
        if (pool[key] != "na").any():                 # 파일명 규칙을 따른 영상이 있을 때만
            print(f"\n[영상 수] 클래스 × {title} (학습 풀)")
            print(pd.crosstab(pool["class"], pool[key]).to_string())
    print("\n[총 길이(초)] 클래스별")
    print(meta.groupby("class")["seconds"].sum().to_string())

    # ── 베이스라인 형식 npy ───────────────────────────────────────────────────
    base = Exp("baseline", keypoints=args.keypoints)      # 좌표 99차원, 30프레임, stride 15
    feats = featurize(videos, base)
    Xtr, ytr, _ = stack(videos, feats, train_idx)
    Xva, yva, _ = stack(videos, feats, val_idx)
    out = root / "dataset"
    out.mkdir(exist_ok=True)
    np.save(out / "X_train.npy", Xtr); np.save(out / "y_train.npy", ytr)
    np.save(out / "X_val.npy", Xva); np.save(out / "y_val.npy", yva)
    (out / "labels.json").write_text(json.dumps({c: i for i, c in enumerate(config.CLASSES)}, indent=2))
    (root / "labels.json").write_text(json.dumps({c: i for i, c in enumerate(config.CLASSES)}, indent=2))   # 클래스 이름 → 정수 라벨
    print(f"\n[윈도우 수] train {Xtr.shape}, val {Xva.shape} (입력 좌표: {args.keypoints}) -> {out}")
    print("클래스별 train 윈도우:", dict(zip(config.CLASSES, np.bincount(ytr, minlength=len(config.CLASSES)).tolist())))


if __name__ == "__main__":
    main()
