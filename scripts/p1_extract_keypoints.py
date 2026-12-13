"""직접 촬영한 영상에서 MediaPipe 3D 키포인트를 뽑는다 (제공 p1 의 로컬 영상 버전).

    python scripts/p1_extract_keypoints.py            # 아직 안 뽑은 영상만
    python scripts/p1_extract_keypoints.py --force    # 전부 다시

입력                                   출력 (제공 p1 과 같은 npz 형식 + 후처리용 정보)
  data/raw_videos/<클래스>/*.mp4   →   data/raw_keypoints/<클래스>/<같은 이름>.npz    학습·검증용
  data/test_videos/<클래스>/*.mp4  →   data/test_keypoints/<클래스>/<같은 이름>.npz   테스트용 (학습에 안 씀)

data/extract_log.csv 에 영상별 fps, 프레임 수, 검출률을 남긴다 (데이터셋 품질 표의 원본).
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
from har.io import parse_name, save_keypoints  # noqa: E402
from har.pose import PoseReader  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
BODY = list(range(11, 33))                # 얼굴(0~10)을 뺀 몸 관절


def extract(video: Path, out: Path, complexity: int, trim: bool = True) -> dict:
    reader = PoseReader(video, complexity=complexity)
    worlds, vises, images = [], [], []
    for _, world, vis, img_xy in reader:
        worlds.append(world)
        vises.append(vis)
        images.append(img_xy)
    if not any(v is not None for v in vises):
        raise RuntimeError("포즈가 한 프레임도 검출되지 않음")
    total = len(worlds)
    start, end = 0, total
    if trim:                                   # 자리로 걸어가는 장면, 끄러 오는 장면을 잘라 낸다
        seq = np.full((total, 33, 3), np.nan)
        img = np.full((total, 33, 2), np.nan)
        for t in range(total):
            if worlds[t] is not None:
                seq[t], img[t] = worlds[t], images[t]
        start, end = pp.stay_range(seq, img, {"fps": reader.fps, "width": reader.width, "height": reader.height})
        worlds, vises, images = worlds[start:end], vises[start:end], images[start:end]
    detected = [v for v in vises if v is not None]
    out.parent.mkdir(parents=True, exist_ok=True)
    save_keypoints(out, worlds, vises, images, fps=reader.fps, width=reader.width, height=reader.height)
    return {"src_fps": round(reader.src_fps, 2), "frame_step": reader.step, "frames": len(worlds),
            "seconds": round(len(worlds) / reader.fps, 1), "detect_rate": round(len(detected) / len(worlds), 3),
            "body_vis": round(float(np.mean([v[BODY].mean() for v in detected])), 3),   # 몸 관절 평균 visibility
            "width": reader.width, "height": reader.height, "rotation": reader.rotation,
            "video_seconds": round(total / reader.fps, 1),                              # 자르기 전 길이
            "trim_start_s": round(start / reader.fps, 1), "trim_end_s": round((total - end) / reader.fps, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    ap.add_argument("--force", action="store_true", help="이미 뽑은 영상도 다시 뽑는다")
    ap.add_argument("--no-trim", action="store_true", help="영상 앞뒤(걸어 들어오고 나가는 장면)를 자르지 않는다")
    ap.add_argument("--complexity", type=int, default=config.POSE_COMPLEXITY, choices=[0, 1, 2])
    a = ap.parse_args()
    root = config.set_data_root(a.data_root)

    log_path = root / "extract_log.csv"
    log = pd.read_csv(log_path).set_index("video_id").to_dict("index") if log_path.exists() else {}
    n_new, n_fail, short = 0, 0, []
    for split, vdir, kdir in (("pool", "raw_videos", "raw_keypoints"), ("test", "test_videos", "test_keypoints")):
        for cls in config.CLASSES:                 # 클래스 = 영상 폴더 이름
            videos = sorted(p for p in (root / vdir / cls).glob("*") if p.suffix.lower() in VIDEO_EXT)
            for video in videos:
                out = root / kdir / cls / f"{video.stem}.npz"
                vid = f"{split}/{cls}/{video.stem}"
                if out.exists() and not a.force:
                    continue
                try:
                    info = extract(video, out, a.complexity, trim=not a.no_trim)
                except (RuntimeError, FileNotFoundError) as e:
                    print(f"  [실패] {vid}: {e}")
                    n_fail += 1
                    continue
                n_new += 1
                log[vid] = {"split": split, "class": cls, **parse_name(video.stem), **info}
                flag = ""
                if info["detect_rate"] < 0.95:
                    flag = "   <- 검출률 낮음: 전신이 화면에 들어왔는지 확인"
                elif info["body_vis"] < 0.5:
                    flag = "   <- 몸 관절 visibility 낮음: 몸이 가려졌거나 일부만 찍혔는지 확인"
                print(f"{vid}: {info['frames']}프레임 ({info['seconds']}초, 원본 {info['src_fps']}fps, "
                      f"앞 {info['trim_start_s']}초·뒤 {info['trim_end_s']}초 잘라 냄), "
                      f"검출률 {info['detect_rate']:.1%}{flag}")
                if info["frames"] < config.SEQ_LENGTH:
                    short.append(vid)

    if not log:
        sys.exit(f"기록된 영상이 없습니다 (영상이 없거나 전부 실패). 영상 위치: {root / 'raw_videos'}/<클래스>/")
    df = pd.DataFrame.from_dict(log, orient="index").rename_axis("video_id").reset_index()
    df.to_csv(log_path, index=False)
    print(f"\n새로 추출 {n_new}개, 실패 {n_fail}개, 기록 합계 {len(df)}개 -> {log_path}")
    print(df.groupby(["split", "class"]).size().unstack(fill_value=0).to_string())
    if short:
        print(f"\n[주의] {config.SEQ_LENGTH}프레임보다 짧아 윈도우를 만들 수 없는 영상: {', '.join(short)}")
    if (df[["subject", "view", "cond", "take"]] == "na").any(axis=None):
        print("\n[참고] 파일명이 <사람>_<카메라각도>_<조건>_<번호> 형식이 아닌 영상이 있습니다. 학습은 그대로 되고,\n"
              "       사람별·각도별 분석(run_experiments.py --leave-out)에서만 빠집니다.")


if __name__ == "__main__":
    main()
