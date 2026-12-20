"""모델 하나를 학습해 체크포인트로 저장한다.

    python scripts/p3_train.py                                   # 제공 베이스라인 MLP (좌표 99차원, 30프레임)
    python scripts/p3_train.py --name baseline_raw --keypoints raw   # 후처리 없는 좌표 = 제공 p2 → p3 와 같은 결과
    python scripts/p3_train.py --name lstm_v1 --model lstm --features norm+angle+vel --frame-step 3 --standardize
    python scripts/p3_train.py --name final --model lstm ... --full   # 학습 풀 전체로 최종 모델 학습

기본: 영상 단위 8:2 로 나눠 검증 정확도가 가장 높은 에폭의 가중치를 저장 (제공 코드와 같은 규칙).
--full: 검증 없이 학습 풀 전체로 학습하고 마지막 에폭 가중치를 저장. 모델·설정을 교차검증으로 이미
        정한 뒤, 테스트 세트에 내보낼 최종 모델을 만들 때 쓴다.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har.io import list_videos  # noqa: E402
from har.models import count_params  # noqa: E402
from har.pipeline import (Exp, featurize, fit, predict_proba, save_checkpoint, score,  # noqa: E402
                               split_holdout, stack, train_stack)
from har.plots import plot_confusion, plot_curves, write_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--name", default="baseline_mlp")
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn1d", "cnn1d_max", "cnn1d_avgmax", "lstm"])
    ap.add_argument("--features", default="raw")
    ap.add_argument("--keypoints", default=config.KEYPOINTS, choices=["raw", "provided", "clean", "target"],
                    help="입력 좌표 종류 (har/postprocess.py)")
    ap.add_argument("--seq-len", type=int, default=config.SEQ_LENGTH)
    ap.add_argument("--stride", type=int, default=config.STRIDE)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--standardize", action="store_true")
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--augment", default="", choices=["", "mirror"], help="학습 윈도우에 좌우 반전 복사본을 더한다")
    ap.add_argument("--class-weight", action="store_true", help="윈도우가 적은 클래스의 손실 가중치를 높인다")
    ap.add_argument("--windows", default="all", choices=["all", "rep"],
                    help="rep: 반복의 극점이 담기지 않은 윈도우(서 있는 구간)를 학습과 검증에서 뺀다")
    a = ap.parse_args()

    exp = Exp(a.name, a.model, a.features, a.seq_len, a.stride, a.frame_step, a.standardize,
              a.epochs, a.lr, dropout=a.dropout, keypoints=a.keypoints, augment=a.augment, class_weight=a.class_weight, windows=a.windows)
    root = config.set_data_root(a.data_root)          # 여기서 config.CLASSES 가 폴더 이름으로 채워진다
    videos = list_videos(root / "raw_keypoints", config.CLASSES)
    if not videos:
        sys.exit(f"{root / 'raw_keypoints'} 에 키포인트 파일이 없습니다.")
    feats = featurize(videos, exp)
    feats_m = featurize(videos, exp, mirrored=True, split="train") if exp.augment else None
    C = len(config.CLASSES)
    config.CKPT_DIR.mkdir(exist_ok=True); config.RESULT_DIR.mkdir(exist_ok=True)

    val_ids = []
    if a.full:
        X, y = train_stack(videos, feats, range(len(videos)), exp, feats_m)
        out = fit(exp, X, y, X, y, C, a.seed, verbose=True)      # 검증 자리에 학습 데이터를 넣은 것이라 val 값은 의미 없음
        state = out["model"].state_dict()
        print(f"\n학습 풀 전체 {len(videos)}개 영상, 윈도우 {len(y)}개로 학습 (마지막 에폭 저장)")
    else:
        try:
            tr, va = split_holdout(videos, seed=config.SEED)
        except ValueError as e:
            sys.exit(f"[중단] {e}. 영상 단위로 학습/검증을 나누려면 클래스마다 영상이 2개 이상 있어야 합니다.")
        Xtr, ytr = train_stack(videos, feats, tr, exp, feats_m)
        Xva, yva, vva = stack(videos, feats, va)
        val_ids = [videos[i]["video_id"] for i in va]
        print(f"train: 영상 {len(tr)}개 / 윈도우 {len(ytr)}개,  val: 영상 {len(va)}개 / 윈도우 {len(yva)}개,  "
              f"입력 {Xtr.shape[1:]} (좌표: {exp.keypoints})")
        out = fit(exp, Xtr, ytr, Xva, yva, C, a.seed, verbose=True)
        state = out["best_state"]
        out["model"].load_state_dict(state)
        m = score(predict_proba(out["model"], Xva, out["mu"], out["sd"]), yva, vva, C)
        print(f"\n[검증] 윈도우 정확도 {m['win_acc']:.3f} | 윈도우 macro-F1 {m['win_f1']:.3f} | "
              f"영상 정확도 {m['vid_acc']:.3f}  (best epoch 기준)")
        plot_curves(out["history"], config.RESULT_DIR / f"curve_{a.name}.png", a.name)
        plot_confusion(m["cm_win"], config.CLASSES, config.RESULT_DIR / f"cm_val_{a.name}.png",
                       f"{a.name} (val, window-level) acc {m['win_acc']:.3f}")
        write_summary(config.RESULT_DIR / f"summary_val_{a.name}.md", f"{a.name}: validation (held-out videos)",
                      config.CLASSES, m, predict_proba(out["model"], Xva, out["mu"], out["sd"]).argmax(1), yva,
                      [videos[i]["video_id"] for i in va],
                      info={"model": exp.model, "features": exp.features, "keypoints": exp.keypoints,
                            "best_epoch": int(max(range(len(out["history"]["val_acc"])),
                                                  key=lambda e: out["history"]["val_acc"][e])) + 1})

    path = config.CKPT_DIR / f"{a.name}.pth"
    save_checkpoint(path, exp, state, out["mu"], out["sd"], config.CLASSES, val_ids)
    print(f"파라미터 {count_params(out['model']):,}개 -> {path}")


if __name__ == "__main__":
    main()
