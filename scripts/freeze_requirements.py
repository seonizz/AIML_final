"""지금 실행 중인 환경의 패키지 버전을 requirements.txt 에 적는다.

    python scripts/freeze_requirements.py

이 프로젝트 코드가 import 하는 패키지만 적는다 (pip freeze 처럼 관계없는 패키지가 섞이지 않게).
설치되어 있지 않은 패키지는 기존 requirements.txt 의 줄을 그대로 둔다.
"""
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402,F401  (출력 인코딩 설정)

# 패키지 이름: 쓰는 곳
PACKAGES = {
    "torch": "모델 학습·추론",
    "mediapipe": "영상 → 3D 키포인트 (p1, p5 --video 에서만 필요)",
    "opencv-python": "영상 읽기·쓰기",
    "numpy": "",
    "pandas": "",
    "scipy": "후처리 (Savitzky-Golay)",
    "matplotlib": "그림",
    "scikit-learn": "지표, 교차검증 분할",
    "tabulate": "표를 마크다운으로 저장",
}


def main():
    path = ROOT / "requirements.txt"
    old = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*([A-Za-z0-9_.-]+)\s*(==|>=|<=|<|>|~=)", line)
            if m:
                old[m.group(1).lower()] = line.split("#")[0].strip()
    lines = [f"# Python {platform.python_version()}", "# 설치: pip install -r requirements.txt"]
    for name, use in PACKAGES.items():
        try:
            spec = f"{name}=={version(name).split('+')[0]}"       # torch 의 '+cpu', '+cu121' 같은 꼬리표는 뺀다
        except PackageNotFoundError:
            spec = old.get(name, name)
            print(f"  (설치되어 있지 않아 기존 줄 유지) {spec}")
        lines.append(f"{spec:<28}# {use}".rstrip() if use else spec)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"저장: {path}")
    print("\n".join("  " + s for s in lines))


if __name__ == "__main__":
    main()
