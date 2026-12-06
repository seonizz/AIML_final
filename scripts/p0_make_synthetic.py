"""합성 키포인트 생성기 (스쿼트 4클래스를 흉내 낸 예시). 코드가 끝까지 도는지 확인하는 용도다.

실제 촬영 데이터가 없어도 파이프라인 전체를 실행해 볼 수 있게 한다.
여기서 나온 정확도는 사람이 만든 규칙으로 생성한 가짜 데이터에 대한 값이므로 보고서 결과로 쓰지 않는다.

    python scripts/p0_make_synthetic.py            # data_synth/ 아래에 생성
    python scripts/run_experiments.py --data-root data_synth
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from har.io import save_keypoints  # noqa: E402

# 클래스별 (최대 무릎 굽힘 rad, 최대 상체 기울기 rad, 1회 소요 시간 s) 범위
CLASS_PARAMS = {
    "correct":      dict(depth=(1.75, 2.10), lean=(0.45, 0.70), rep=(2.6, 3.6)),
    "shallow":      dict(depth=(0.80, 1.25), lean=(0.25, 0.50), rep=(2.2, 3.4)),
    "forward_lean": dict(depth=(1.60, 2.10), lean=(0.95, 1.30), rep=(2.6, 3.6)),
    "bounce":       dict(depth=(1.70, 2.10), lean=(0.45, 0.75), rep=(1.0, 1.5)),
}
VIEWS = {"front": 0.0, "diag": 45.0, "side": 90.0}
SUBJECT_SCALE = {"s1": 1.00, "s2": 0.90, "s3": 1.08}


def phase_curve(cls, rng, rep_range, n_reps=6, fps=config.FPS):
    """시간에 따른 앉은 정도 s(t) ∈ [0, 1] (0 = 서 있음, 1 = 최저점)."""
    chunks = []
    for _ in range(n_reps):
        n = int(rng.uniform(*rep_range) * fps)
        u = np.linspace(0, 1, n, endpoint=False)
        if cls == "bounce":   # 빠르게 떨어졌다가 바닥에서 튕겨 올라옴: 하강이 전체의 35%
            s = np.where(u < 0.35, (u / 0.35) ** 2, 0.5 * (1 + np.cos(np.pi * (u - 0.35) / 0.65)))
            pause = rng.uniform(0.1, 0.3)
        else:                 # 통제된 하강·상승
            s = 0.5 * (1 - np.cos(2 * np.pi * u))
            pause = rng.uniform(0.3, 0.8)
        chunks += [s, np.zeros(int(pause * fps))]
    return np.concatenate(chunks)


def skeleton(s, depth, lean, scale, yaw_deg, rng):
    """앉은 정도 s(t) 로부터 (T, 33, 3) world 키포인트를 만든다 (원점 = 골반 중심, y 위쪽)."""
    T = len(s)
    thigh, shin, torso = 0.42 * scale, 0.42 * scale, 0.50 * scale
    hip_w, sh_w, stance = 0.10 * scale, 0.18 * scale, 0.14 * scale

    k = depth * s                      # 무릎 굽힘
    phi_s = 0.35 * k                   # 정강이 기울기
    phi_t = k - phi_s                  # 허벅지 기울기
    tau = 0.05 + lean * s              # 상체 기울기
    # 시상면 (f = 앞쪽, y = 위쪽), 발목이 (0, 0)
    knee = np.stack([shin * np.sin(phi_s), shin * np.cos(phi_s)], -1)
    hip = knee + np.stack([-thigh * np.sin(phi_t), thigh * np.cos(phi_t)], -1)
    sho = hip + np.stack([torso * np.sin(tau), torso * np.cos(tau)], -1)
    head = sho + 0.20 * scale * np.stack([np.sin(tau), np.cos(tau)], -1)
    beta = 0.2 + 1.2 * s               # 팔을 앞으로 드는 각
    elbow = sho + 0.28 * scale * np.stack([np.sin(beta), -np.cos(beta)], -1)
    wrist = elbow + 0.25 * scale * np.stack([np.sin(beta + 0.2), -np.cos(beta + 0.2)], -1)
    ankle = np.zeros((T, 2))

    J = np.zeros((T, 33, 3))           # 몸 좌표 (왼쪽, 위쪽, 앞쪽)

    def put(idx, fy, left, df=0.0, dy=0.0):
        J[:, idx, 0] = left
        J[:, idx, 1] = fy[:, 1] + dy
        J[:, idx, 2] = fy[:, 0] + df

    for i in range(11):                # 얼굴 0~10
        put(i, head, (i % 3 - 1) * 0.03 * scale, df=0.08 * scale)
    for side, sign in ((0, +1), (1, -1)):   # 0 = 왼쪽(+), 1 = 오른쪽(-)
        put(11 + side, sho, sign * sh_w)
        put(13 + side, elbow, sign * sh_w * 1.1)
        put(15 + side, wrist, sign * sh_w * 1.0)
        for h in (17, 19, 21):
            put(h + side, wrist, sign * sh_w, df=0.05 * scale)
        put(23 + side, hip, sign * hip_w)
        put(25 + side, knee, sign * stance * 1.1)
        put(27 + side, ankle, sign * stance)
        put(29 + side, ankle, sign * stance, df=-0.05 * scale, dy=-0.05 * scale)
        put(31 + side, ankle, sign * stance, df=0.15 * scale, dy=-0.07 * scale)

    J -= J[:, [23, 24]].mean(1, keepdims=True)     # MediaPipe world 좌표처럼 골반 중심을 원점으로

    # 몸 좌표 → 카메라 좌표. 정면(yaw=0)에서 x = 왼쪽, z = -앞쪽(카메라 쪽이 음수)
    psi = np.deg2rad(yaw_deg + rng.uniform(-10, 10))
    Lft, Up, Fwd = J[..., 0], J[..., 1], J[..., 2]
    W = np.stack([Lft * np.cos(psi) + Fwd * np.sin(psi), Up, Lft * np.sin(psi) - Fwd * np.cos(psi)], -1)

    # 추정 잡음: 깊이(z) 방향이 더 크다 (단안 카메라의 깊이 추정이 부정확한 것을 흉내)
    W += rng.normal(0, [0.010, 0.010, 0.030], size=W.shape) * scale
    return W.astype(np.float32)


def make_video(cls, subject, view, rng):
    p = CLASS_PARAMS[cls]
    s = phase_curve(cls, rng, p["rep"])
    s = s * rng.uniform(0.92, 1.0, size=1)          # 영상마다 깊이를 조금씩 다르게
    return skeleton(s, rng.uniform(*p["depth"]), rng.uniform(*p["lean"]),
                    SUBJECT_SCALE[subject], VIEWS[view], rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data_synth"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)

    n = 0
    for cls in sorted(CLASS_PARAMS):
        # 학습 풀: s1, s2 × 3각도 × 2테이크 = 12개 / 테스트: s1 × 3각도 + 처음 보는 s3 × 3각도 = 6개
        plan = [("raw_keypoints", sub, view, take) for sub in ("s1", "s2") for view in VIEWS for take in ("01", "02")]
        plan += [("test_keypoints", sub, view, "09") for sub in ("s1", "s3") for view in VIEWS]
        for folder, sub, view, take in plan:
            d = out / folder / cls
            d.mkdir(parents=True, exist_ok=True)
            motion = make_video(cls, sub, view, rng)
            save_keypoints(d / f"{sub}_{view}_a_{take}.npz", list(motion), [np.ones(33)] * len(motion))   # 제공 형식 그대로
            n += 1
    print(f"합성 키포인트 {n}개 생성 → {out}")


if __name__ == "__main__":
    main()
