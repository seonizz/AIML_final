"""깃허브 웹 화면에 끌어다 올릴 폴더를 따로 만든다.

    python scripts/make_upload_folder.py

웹 업로드는 .gitignore 를 적용하지 않고 끌어온 파일을 전부 올린다. 원본 영상이 섞여 올라가지 않도록,
올려도 되는 파일만 복사한 폴더 <레포 폴더 이름>_github/ 를 레포 옆에 만든다.
git push 로 올리는 경우에는 .gitignore 가 같은 일을 하므로 이 스크립트가 필요 없다.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402,F401

SKIP_DIRS = {"__pycache__", ".vscode", ".git", ".idea", "raw_videos", "test_videos", "processed", "demo", "data_synth"}
SKIP_PREFIX = ("results_", "checkpoints_")     # --data-root 로 다른 데이터를 돌렸을 때 생기는 폴더
SKIP_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".pyc"}
SKIP_NAMES = {"tempCodeRunnerFile.py", ".DS_Store", "Thumbs.db"}
LIMIT_MB = 25                                  # 깃허브 웹 업로드의 파일당 한도


def main():
    dst = ROOT.parent / f"{ROOT.name}_github"
    if dst.exists():
        shutil.rmtree(dst)
    n, total, big = 0, 0, []
    for src in sorted(ROOT.rglob("*")):
        rel = src.relative_to(ROOT)
        if not src.is_file() or SKIP_DIRS & set(rel.parts[:-1]) or rel.parts[0].startswith(SKIP_PREFIX):
            continue
        if src.suffix.lower() in SKIP_EXT or src.name in SKIP_NAMES:
            continue
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst / rel)
        size = src.stat().st_size
        n += 1
        total += size
        if size > LIMIT_MB * 1024 * 1024:
            big.append((rel, size))
    print(f"복사한 파일 {n}개, 합계 {total / 1e6:.1f} MB -> {dst}")
    for top in sorted(p for p in dst.iterdir()):
        files = [f for f in top.rglob("*") if f.is_file()] if top.is_dir() else [top]
        print(f"  {top.name + ('/' if top.is_dir() else ''):<20} 파일 {len(files):>3}개  {sum(f.stat().st_size for f in files) / 1e6:6.2f} MB")
    for rel, size in big:
        print(f"[주의] {rel} 는 {size / 1e6:.0f} MB 로 웹 업로드 한도({LIMIT_MB} MB)를 넘습니다. git push 로 올리거나 이 파일을 빼야 합니다.")
    print("\n이 폴더 '안의' 파일과 폴더를 전부 선택해 깃허브의 Add file > Upload files 화면에 끌어다 놓으면 됩니다.")


if __name__ == "__main__":
    main()
