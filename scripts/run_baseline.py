"""영상에서 베이스라인 결과까지 한 번에 실행한다.

    python scripts/run_baseline.py                      # data/ 사용
    python scripts/run_baseline.py --data-root data_synth

순서
  1) p1_extract_keypoints.py   영상 → 키포인트 (영상 폴더가 있을 때만. 키포인트만 받은 사람은 건너뛴다)
  2) p1_2_post_process.py      키포인트 후처리, 영상별 품질 표
     check_labels.py           영상마다 라벨 기준(무릎 각도, 손목 높이)에 맞는지 확인
  3) p2_build_dataset.py       영상 단위 train/val 분할, 윈도우 데이터셋
  4) p3_train.py               제공 베이스라인 MLP 학습 → 학습 곡선, 검증 혼동 행렬
  5) p4_evaluate.py            테스트 영상 평가 → 테스트 혼동 행렬 (test_keypoints 가 있을 때만)
  6) update_readme.py          README 의 결과 요약을 방금 나온 수치로 갱신 (기본 data/ 일 때만)
결과는 results/ 에 그림(png)과 요약(md, json)으로 남는다.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def has_files(folder: Path, exts) -> bool:
    return folder.is_dir() and any(p.suffix.lower() in exts for p in folder.rglob("*"))


def run(script, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / script), *args]
    shown = [x for x in args if x != "--data-root" and x != str(config.DATA_ROOT)] if config.DATA_ROOT == config.ROOT / "data" else args
    print(f"\n{'=' * 70}\n$ python scripts/{script} {' '.join(shown)}\n{'=' * 70}", flush=True)
    if subprocess.run(cmd).returncode != 0:  # 한 단계가 실패하면 거기서 멈춘다
        sys.exit(f"\n[중단] {script} 단계에서 멈췄습니다. 바로 위의 메시지를 확인하세요.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(config.DATA_ROOT))
    a = ap.parse_args()
    root = config.set_data_root(a.data_root)
    dr = ["--data-root", str(root)]

    if has_files(root / "raw_videos", VIDEO_EXT) or has_files(root / "test_videos", VIDEO_EXT):
        run("p1_extract_keypoints.py", *dr)
    else:
        print("영상 폴더가 비어 있어 키포인트 추출(p1)은 건너뜁니다.")
    run("p1_2_post_process.py", *dr)
    config.set_data_root(a.data_root)
    if set(config.CLASSES) & set(config.LABEL_RULES):
        run("check_labels.py", *dr)                # 라벨 기준 확인 (기준 밖 영상이 있어도 멈추지 않고 알려 주기만 한다)
    run("p2_build_dataset.py", *dr)
    run("p3_train.py", *dr)
    if has_files(root / "test_keypoints", {".npz", ".npy"}):
        run("p4_evaluate.py", *dr)
    else:
        print("\ntest_keypoints 가 비어 있어 테스트 평가(p4)는 건너뜁니다. 검증 결과만 저장됐습니다.")

    config.set_data_root(a.data_root)
    if config.DATA_ROOT == config.ROOT / "data":
        run("update_readme.py")
    print(f"\n완료. 결과 폴더: {config.RESULT_DIR}")
    for p in sorted(config.RESULT_DIR.glob("*")):
        if p.is_file() and p.name != ".gitkeep":
            print("  ", p.name)


if __name__ == "__main__":
    main()
