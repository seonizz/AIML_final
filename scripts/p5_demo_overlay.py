"""영상 위에 예측 라벨과 확신도를 표시한 데모 영상을 만든다.

    # (A) 키포인트만 입력: 원본 영상 없이 뼈대 애니메이션으로 재현 (레포만 받은 사람도 실행 가능)
    python scripts/p5_demo_overlay.py --keypoints data/test_keypoints/<클래스>/<파일>.npz

    # (B) 원본 영상 입력: 영상 위에 뼈대와 예측을 그린다 (제출용 데모 영상)
    python scripts/p5_demo_overlay.py --video data/test_videos/<클래스>/<파일>.mp4

--ckpt 를 생략하면 checkpoints/baseline_mlp.pth 를 쓴다.
정답 클래스는 --true 로 주거나, 안 주면 파일이 들어 있는 폴더 이름에서 가져온다.
출력: results/demo/<이름>__<모델>.mp4 와 프레임별 예측 .csv (예측 타임라인 그림의 원본)

화면의 예측은 그 시점까지의 최근 프레임(윈도우 하나 분량)만 써서 계산한다.
입력 좌표는 학습 때와 같은 후처리(체크포인트에 기록된 종류)를 거친다. 후처리의 스무딩은 앞뒤 4프레임을 쓰므로,
clean·target 입력으로 학습한 모델의 화면 예측은 실시간보다 4프레임(약 0.13초) 뒤의 정보까지 본 값이다.
raw 입력으로 학습한 모델은 미래 프레임을 전혀 보지 않는다.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har import postprocess as pp  # noqa: E402
from har.io import load_raw  # noqa: E402
from har.overlay import draw_panel, draw_skeleton, head_box, mosaic, world_to_canvas  # noqa: E402
from har.stream import StreamingClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--ckpt", default=None, help="기본: <체크포인트 폴더>/baseline_mlp.pth")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--keypoints")
    ap.add_argument("--true", default=None, help="정답 클래스 (기본: 폴더 이름)")
    ap.add_argument("--every", type=int, default=5, help="몇 프레임마다 다시 예측할지")
    ap.add_argument("--complexity", type=int, default=config.POSE_COMPLEXITY, choices=[0, 1, 2])
    ap.add_argument("--max-height", type=int, default=1080)
    ap.add_argument("--canvas", type=int, default=720, help="--keypoints 일 때 화면 한 변의 픽셀 수")
    ap.add_argument("--mosaic-face", action="store_true", help="--video 일 때 얼굴을 모자이크로 가린다 (포즈 키포인트의 머리 위치 사용)")
    a = ap.parse_args()
    config.set_data_root(a.data_root)

    clf = StreamingClassifier(a.ckpt or config.CKPT_DIR / "baseline_mlp.pth", every=a.every)
    classes = clf.classes
    path = Path(a.video or a.keypoints)
    true_cls = a.true or (path.parent.name if path.parent.name in classes else None)

    # 1) 영상 전체의 키포인트를 얻는다 (영상이면 MediaPipe 로 추출, 키포인트 파일이면 읽기만)
    if a.video:
        from har.pose import VideoFrames, read_clip
        print("포즈 추출 중...")
        seq, vis, img, meta = read_clip(path, a.complexity)
    elif path.suffix == ".npy":                                # 이미 후처리된 (T, 33, 3)
        seq, vis, img, meta = np.load(path).astype(np.float64), None, None, {"fps": float(config.FPS)}
    else:
        seq, vis, img, meta = load_raw(path)
    if len(seq) == 0 or np.isnan(seq[:, 0, 0]).all():
        sys.exit("포즈가 한 프레임도 검출되지 않았습니다.")
    detected = ~np.isnan(seq[:, 0, 0])
    fps = meta["fps"]

    # 2) 학습 때와 같은 후처리. 화면의 프레임 번호와 맞아야 하므로 길이는 유지한다.
    motion = seq.astype(np.float32) if path.suffix == ".npy" else \
        pp.apply(clf.exp.keypoints, seq, vis, img, meta, keep_length=True)
    shown = pp.forward_fill(seq)                               # 뼈대 애니메이션용 (후처리 전 좌표)
    # 학습 때 30fps 로 다시 샘플링했다면 여기서도 같게 한다. 화면 프레임 t 의 시각까지에 해당하는 샘플을 분류기에 넣는다.
    resampled = clf.exp.keypoints in ("clean", "target") and path.suffix != ".npy" and pp.needs_resample(fps)
    feed = pp.resample_time(motion, fps).astype(np.float32) if resampled else motion
    feed_fps = float(config.FPS) if resampled else fps

    # 3) 프레임마다 예측하고 그린다
    out_dir = config.RESULT_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}__{clf.exp.name}.mp4"
    tmp_dir = Path(tempfile.mkdtemp())                         # OpenCV 가 한글 경로에 못 쓰는 경우를 피해 임시 파일에 쓴 뒤 옮긴다
    tmp_path = tmp_dir / "demo.mp4"

    def frames():
        if a.video:
            for frame in VideoFrames(path).frames():
                if frame.shape[0] > a.max_height:              # 4K 등 큰 영상은 줄여서 저장
                    r = a.max_height / frame.shape[0]
                    frame = cv2.resize(frame, (int(frame.shape[1] * r) // 2 * 2, a.max_height))
                yield frame
        else:
            for _ in range(len(seq)):
                yield np.full((a.canvas, a.canvas, 3), 24, dtype=np.uint8)

    writer, rows, k, proba, face = None, [], 0, None, None
    for t, frame in enumerate(frames()):
        if t >= len(motion):
            break
        if writer is None:
            writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                sys.exit("결과 영상을 쓸 수 없습니다 (mp4v 코덱을 열지 못함).")
        while k < len(feed) and k / feed_fps <= t / fps + 1e-9:
            proba = clf.push(feed[k])
            k += 1
        if a.video:
            pts = None if not detected[t] else img[t] * [frame.shape[1], frame.shape[0]]
        else:
            pts = world_to_canvas(shown[t], a.canvas)
        if a.video and a.mosaic_face:
            if pts is not None:
                face = head_box(pts, frame.shape)
            if face is not None:                               # 포즈를 못 찾은 프레임은 직전 위치를 그대로 가린다
                mosaic(frame, face)
        if pts is not None:
            draw_skeleton(frame, pts)
        draw_panel(frame, classes, proba, true_cls, note="" if detected[t] else "no pose")
        writer.write(frame)
        row = {"frame": t, "time_s": round(t / fps, 3), "pose": bool(detected[t]),
               "pred": None if proba is None else classes[int(proba.argmax())]}
        row.update({f"p_{c}": (np.nan if proba is None else round(float(proba[i]), 4)) for i, c in enumerate(classes)})
        rows.append(row)
    if writer is None:
        sys.exit("프레임을 하나도 읽지 못했습니다.")
    writer.release()
    shutil.move(str(tmp_path), str(out_path))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_path.with_suffix(".csv"), index=False)
    judged = df.dropna(subset=["pred"])
    print(f"모델 {clf.exp.name} (입력 {clf.exp.keypoints}) | 윈도우 {clf.span / config.FPS:.1f}초 | "
          f"프레임 {len(df)}개 중 예측 표시 {len(judged)}개 (앞 {len(df) - len(judged)}프레임은 윈도우 하나가 찰 때까지 기다리는 구간)")
    if len(judged):
        share = judged["pred"].value_counts(normalize=True)
        print("예측 비율: " + ", ".join(f"{c} {share.get(c, 0):.0%}" for c in classes))
        if true_cls:
            print(f"정답 {true_cls} -> 프레임 기준 정답률 {(judged['pred'] == true_cls).mean():.1%}")
    print(f"저장: {out_path}")


if __name__ == "__main__":
    main()
