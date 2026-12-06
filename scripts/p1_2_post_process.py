"""키포인트 후처리 (과제 3 의 p1_2_post_processing 을 이 프로젝트 폴더 구조에 맞춘 것).

    python scripts/p1_2_post_process.py

입력   data/raw_keypoints/<클래스>/*.npz, data/test_keypoints/<클래스>/*.npz
출력   data/processed/<raw_keypoints|test_keypoints>/<클래스>/<이름>_clean.npy    S1~S3 결과 (T, 33, 3). 학습 입력과 같은 배열
                                                                 <이름>_target.npy   S1~S4 결과 (바닥 보정 포함. 과제 3 의 _target 과 같은 것)
       data/postprocess_log.csv   영상별 미검출 프레임 수, 제거한 튐 수, 후처리 전후 품질 지표
       results/postprocess_quality.png   후처리 전후 떨림(평균 가속도) 비교

후처리 방법과 근거는 har/postprocess.py 에 있다.
학습(p2~p4)은 이 npy 를 읽지 않고 npz 에서 같은 함수로 다시 계산한다. 이 스크립트는
후처리 결과를 파일로 남겨 눈으로 확인하고, 영상별 품질을 표로 보기 위한 단계다.
npy 는 제공 p2_create_dataset.py 에 그대로 넣을 수 있는 형식이다.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har import postprocess as pp  # noqa: E402
from har.io import list_videos, load_raw  # noqa: E402
from har.plots import plot_quality  # noqa: E402


def longest_gap(missing) -> int:
    """연속으로 미검출된 프레임 수의 최댓값."""
    best = run = 0
    for m in missing:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    a = ap.parse_args()
    root = config.set_data_root(a.data_root)

    rows = []
    for sub in ("raw_keypoints", "test_keypoints"):
        for v in list_videos(root / sub, config.CLASSES):
            if v["path"].suffix != ".npz":
                continue
            seq, vis, img, meta = load_raw(v["path"])
            fps = meta["fps"]
            r = pp.proposed_pipeline(seq, vis, img, meta)
            out_dir = root / "processed" / sub / v["cls"]
            out_dir.mkdir(parents=True, exist_ok=True)
            for tag, arr in (("clean", r["s3"]), ("target", r["s4"])):
                arr = pp.resample_time(arr, fps) if pp.needs_resample(fps) else arr     # 학습에 들어가는 것과 같은 배열
                np.save(out_dir / f"{v['path'].stem}_{tag}.npy", arr.astype(np.float32))

            q_raw = pp.quality(pp.compact(seq), fps)          # 제공 로더가 읽는 그대로 (검출 프레임만 이어 붙임)
            q_prov = pp.quality(pp.provided_height_correction(pp.compact(seq)), fps)
            q_cln = pp.quality(r["s3"], fps)
            rows.append({"video_id": f"{sub}/{v['video_id']}", "frames": len(seq), "fps": round(fps, 2),
                         "resampled_to_30fps": pp.needs_resample(fps),
                         "missing": meta["n_missing"], "longest_gap": longest_gap(np.isnan(seq[:, 0, 0])),
                         "spikes_removed": r["n_spike"],
                         "implausible": r["n_implausible"], "implausible_dropped": r["n_dropped"],
                         "has_image_xy": img is not None, "max_lift_cm": round(float(np.max(r["lift"]) * 100), 1),
                         "jitter_raw": round(q_raw["jitter"], 2), "jitter_provided": round(q_prov["jitter"], 2),
                         "jitter_clean": round(q_cln["jitter"], 2),
                         "bone_cv_raw": round(q_raw["bone_cv"], 2), "bone_cv_provided": round(q_prov["bone_cv"], 2),
                         "bone_cv_clean": round(q_cln["bone_cv"], 2)})
    if not rows:
        sys.exit(f"{root / 'raw_keypoints'} 에 npz 파일이 없습니다.")

    df = pd.DataFrame(rows)
    df.to_csv(root / "postprocess_log.csv", index=False)
    config.RESULT_DIR.mkdir(exist_ok=True)
    plot_quality(df, config.RESULT_DIR / "postprocess_quality.png")

    print(df[["video_id", "frames", "missing", "longest_gap", "spikes_removed", "implausible",
              "jitter_raw", "jitter_clean", "bone_cv_raw", "bone_cv_provided", "bone_cv_clean"]].to_string(index=False))
    print(f"\n영상 {len(df)}개 | 미검출 프레임 합계 {int(df['missing'].sum())} | 제거한 튐 합계 {int(df['spikes_removed'].sum())}")
    print(f"평균 가속도(떨림, m/s^2) 중앙값: 후처리 전 {df['jitter_raw'].median():.1f} -> 후 {df['jitter_clean'].median():.1f}")
    print(f"뼈 길이 변동계수(%) 중앙값: 원본 {df['bone_cv_raw'].median():.1f}, 제공 보정 {df['bone_cv_provided'].median():.1f}, "
          f"제안(S1~S3) {df['bone_cv_clean'].median():.1f}")
    long_gap = df[df["longest_gap"] / df["fps"] > 0.5]
    if len(long_gap):
        print(f"[주의] 0.5초 넘게 연속으로 사람이 검출되지 않은 영상 {len(long_gap)}개: {', '.join(long_gap['video_id'])}\n"
              "       그 구간은 앞뒤 자세를 직선으로 이은 값이라 실제 동작이 아닙니다. 다시 촬영하거나 데이터에서 빼는 것이 좋습니다.")
    if df["implausible"].sum() and not config.PP_DROP_IMPLAUSIBLE:
        print(f"[참고] 발이 엉덩이보다 위에 있는 프레임이 {int(df['implausible'].sum())}개 있습니다. "
              "그런 자세가 없는 동작이라면 config.PP_DROP_IMPLAUSIBLE = True 로 지울 수 있습니다.")
    print(f"저장: {root / 'processed'}, {root / 'postprocess_log.csv'}, {config.RESULT_DIR / 'postprocess_quality.png'}")


if __name__ == "__main__":
    main()
