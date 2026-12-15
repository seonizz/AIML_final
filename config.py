"""프로젝트 전체에서 공유하는 경로와 기본 하이퍼파라미터.

값을 바꿀 때는 이 파일 한 곳만 고친다. (재현성: 실험 조건이 코드 여러 곳에 흩어지지 않게 한다.)
"""
import sys
from pathlib import Path

# 출력 창의 인코딩이 한글 완성형(cp949)일 때 표현할 수 없는 문자가 섞여도 실행이 멈추지 않게 한다.
# (예: VS Code 의 Code Runner 출력 창, 결과를 파일로 넘길 때)
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data"          # --data-root 인자로 바꿀 수 있다 (예: 합성 데이터 data_synth)
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

# 폴더 이름 = 클래스 이름. set_data_root() 가 데이터 폴더를 훑어 채운다 (아래 find_classes 참고).
# 클래스를 바꾸거나 늘릴 때 코드는 고치지 않고 폴더만 만들면 된다.
CLASSES = []

# ── 제공 베이스라인과 동일한 값 (Week 10 슬라이드 p.28) ─────────────────────────
SEQ_LENGTH = 30      # 윈도우 하나의 프레임 수
STRIDE = 15          # 윈도우를 옮기는 간격
VAL_RATIO = 0.2      # 영상 단위 검증 비율
SEED = 42

# ── 학습 설정: 제공 p3_train_mlp.py 와 동일한 값 ──────────────────────────────
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 0.001

# 교차검증·반복 설정 (결과를 평균 ± 표준편차로 보고하기 위함)
N_FOLDS = 5
SEEDS = [0, 1, 2]

# 키포인트의 기준 프레임레이트. 속도(vel) 특징은 프레임 간 차분이라 fps 가 다르면 값의 의미가 달라진다.
# 60fps 로 찍힌 영상은 추출 단계에서 한 프레임씩 건너뛰어 30fps 로 맞춘다 (har/pose.py).
FPS = 30

# MediaPipe Pose 설정: 제공 p1_create_raw_keypoints.py 와 동일 (2 = 가장 크고 정확한 모델)
POSE_COMPLEXITY = 2

# ── 키포인트 후처리 (har/postprocess.py) ──────────────────────────────────────
# 학습·평가·데모에 쓰는 입력 종류의 기본값.
#   raw      후처리 없음 (제공 p2 가 npz 를 바로 읽을 때와 같은 입력)
#   provided 제공 p1_2 후처리 (발끝 기준 높이 보정 + clamp)
#   clean    과제 3 에서 만든 후처리 중 S1~S3 (빈 프레임 보간, 튐 제거, 스무딩). 좌표 원점은 골반 중심 그대로
#   target   S1~S4 (S4 = 바닥 보정: 가장 낮은 관절을 y=0 으로 옮김. Unity 등에서 바닥 위에 세워 보여 줄 때 필요)
# 기본을 clean 으로 둔 이유: 합성 데이터에서 제공 MLP 로 비교했을 때 높이 보정이 들어간 입력(provided, target)의
# 정확도가 raw·clean 보다 낮았다 (run_experiments.py --only P). 실제 데이터에서도 같은 비교로 다시 확인해야 한다.
KEYPOINTS = "clean"
# S2 에서 '발이 엉덩이보다 10 cm 이상 위에 있는 프레임'을 추정 실패로 보고 지울지 여부.
# 서거나 앉아서 하는 동작만 있을 때는 켜도 되지만, 누워서 다리를 드는 동작처럼 실제로 그런 자세가 나오는
# 클래스가 있으면 정상 프레임을 지우게 된다. 그래서 기본은 끄고, 해당 프레임 수만 로그에 남긴다.
PP_DROP_IMPLAUSIBLE = False


def find_classes(root: Path) -> list:
    """데이터 폴더의 하위 폴더 이름을 클래스 목록으로 읽는다 (이름순 = 정수 라벨 순서).

    제공 p2_create_dataset.py 도 폴더명을 정렬한 순서로 라벨 번호를 매기므로 같은 번호가 나온다.
    키포인트 폴더와 영상 폴더를 모두 보고, 파일이 하나도 없는 빈 폴더는 클래스로 세지 않는다.
    """
    names = set()
    for sub in ("raw_keypoints", "test_keypoints", "raw_videos", "test_videos"):
        d = Path(root) / sub
        if d.is_dir():
            names |= {p.name for p in d.iterdir()
                      if p.is_dir() and any(f.is_file() and not f.name.startswith(".") for f in p.iterdir())}
    return sorted(names)


def set_data_root(path) -> Path:
    """데이터 폴더를 정하고(--data-root), 그 안의 폴더 이름으로 CLASSES 를 채운다.

    기본 data/ 가 아니면 체크포인트·결과도 별도 폴더(checkpoints_<이름>, results_<이름>)에 저장한다.
    합성 데이터로 돌린 결과가 실제 데이터 결과와 섞이지 않게 하기 위함이다.
    """
    global DATA_ROOT, CKPT_DIR, RESULT_DIR, CLASSES
    DATA_ROOT = Path(path).resolve()
    if DATA_ROOT != ROOT / "data":
        CKPT_DIR = ROOT / f"checkpoints_{DATA_ROOT.name}"
        RESULT_DIR = ROOT / f"results_{DATA_ROOT.name}"
    CLASSES = find_classes(DATA_ROOT)
    return DATA_ROOT


# ── 라벨 기준 (scripts/check_labels.py 가 영상마다 확인) ─────────────────────────
# 운동마다 '제대로 한 반복(_ok)'과 '대충 한 반복(_half)'을 나눈다. 기준은 키포인트에서 잰 값이다.
#   knee      한 반복에서 무릎이 가장 많이 굽은 각도(도). 서 있으면 0, 깊이 앉을수록 커진다. 좌우 중 큰 쪽
#   wrist_up  한 반복에서 손목이 어깨보다 가장 높이 올라간 높이 / 몸통 길이. 양 손목 평균. 0 = 어깨 높이
# (측정값, 비교, 기준값). 두 기준 사이에 걸친 영상은 어느 쪽도 아니므로 다시 찍거나 제외한다.
# 2026-12-15 에 촬영분 40개에서 잰 값을 보고 확정했다 (처음 잡은 값: 스쿼트 90/70, 런지 80/55, 팔 벌려 뛰기 0.9/0.3).
# 서 있을 때도 무릎 굽힘이 20~30도로 측정되고, 손이 머리 위에서 만나도 손목 높이가 0.8~0.9 로 나와 처음 값이 실제와 맞지 않았다.
LABEL_RULES = {
    "squat_ok":   ("knee", ">=", 90.0),
    "squat_half": ("knee", "<=", 80.0),
    "lunge_ok":   ("knee", ">=", 90.0),
    "lunge_half": ("knee", "<=", 80.0),
    "jack_ok":    ("wrist_up", ">=", 0.65),
    "jack_half":  ("wrist_up", "<=", 0.5),
}
# 인정된 반복(_ok)이 올려 주는 능력치. 데모 화면 표시에만 쓰며 분류에는 영향이 없다.
STATS = {"squat": ("HP", "DEF"), "lunge": ("ATK", "SP.ATK"), "jack": ("SPD", "SP.DEF")}
