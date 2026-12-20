"""윈도우 (N, L, 33, 3) 에서 모델 입력 특징 (N, L, D) 을 만든다.

특징 조합은 문자열로 지정한다. 예) "raw", "norm", "norm+angle", "norm+angle+vel"
  raw   : MediaPipe world 좌표 그대로 (99차원)      ← 제공 베이스라인의 입력
  norm  : 몸 크기와 카메라 방향을 제거한 좌표 (99차원)
  angle : 하체·상체 기울기를 직접 나타내는 관절 각도·비율 (9차원). 스쿼트처럼 하체를 굽히는 동작을 염두에 둔 값
  arm   : 팔이 올라간 정도를 나타내는 손목 높이·위팔 각도·팔꿈치 굽힘 (6차원)
  vel   : 앞에서 고른 특징의 프레임 간 변화량 (차원 2배)

모든 계산은 윈도우 안에서만 한다. 학습할 때와 실시간 추론할 때 같은 함수가 같은 입력 단위(윈도우)를
받으므로, 학습/추론 사이에 전처리 불일치가 생기지 않는다.
"""
import numpy as np

# MediaPipe Pose 관절 번호
L_SH, R_SH = 11, 12
L_ELB, R_ELB = 13, 14
L_WR, R_WR = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28

ANGLE_NAMES = ["knee_flex_L", "knee_flex_R", "hip_flex_L", "hip_flex_R", "torso_incl",
               "shin_incl_L", "shin_incl_R", "knee_sep_ratio", "hip_height"]
LEG_IDX = [0, 1, 5, 6, 7]   # knee_flex L/R, shin_incl L/R, knee_sep_ratio
_EPS = 1e-6


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _angle_between(u, v):
    """두 벡터 사이의 각도(라디안). u, v: (..., 3)"""
    cos = (u * v).sum(-1) / (_norm(u) * _norm(v) + _EPS)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def normalize(w: np.ndarray) -> np.ndarray:
    """몸 크기와 카메라 방향(수직축 회전)을 제거한다. (N, L, 33, 3) → 같은 모양.

    world 좌표는 MediaPipe 가 매 프레임 골반 중심을 원점으로 잡아 주므로 위치 이동은 이미 제거돼 있다.
    남는 차이는 (1) 사람마다 다른 몸 크기, (2) 카메라를 정면/사선/측면 어디에 뒀는지에 따른 좌표축 방향이다.
      (1) 윈도우 안 몸통 길이(어깨 중점–골반 중점)의 중앙값으로 나눈다.
      (2) 골반 좌→우 벡터가 +x 축을 향하도록 y 축(수직축) 둘레로 회전한다.
    골반 중점을 한 번 더 빼는 것은 raw 파일에서는 값이 거의 변하지 않지만,
    후처리 파일(_target.npy, 발바닥을 y=0 으로 옮긴 것)처럼 원점이 다른 입력이 들어와도 같은 결과를 내기 위함이다.
    """
    mid_hip = (w[:, :, L_HIP] + w[:, :, R_HIP]) / 2            # (N, L, 3)
    mid_sh = (w[:, :, L_SH] + w[:, :, R_SH]) / 2
    scale = np.median(_norm(mid_sh - mid_hip), axis=1)          # (N,)
    out = (w - mid_hip[:, :, None, :]) / (scale[:, None, None, None] + _EPS)

    hip_vec = np.median(w[:, :, L_HIP] - w[:, :, R_HIP], axis=1)   # (N, 3) 윈도우 대표 골반 방향
    theta = np.arctan2(hip_vec[:, 2], hip_vec[:, 0])               # xz 평면에서 +x 축과 이루는 각
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    x, z = out[..., 0], out[..., 2]
    rotated = np.stack([x * c + z * s, out[..., 1], -x * s + z * c], axis=-1)
    return rotated.astype(np.float32)


def joint_angles(w: np.ndarray) -> np.ndarray:
    """하체 굽힘과 상체 기울기를 나타내는 9개 값. (N, L, 33, 3) → (N, L, 9)

    각도는 두 뼈 벡터 사이의 3차원 각도라서 카메라 방향과 몸 크기에 영향을 받지 않는다.
      knee_flex  : 무릎 굽힘 = π − (골반-무릎-발목 각).  서 있으면 0, 깊이 앉을수록 커진다 → 깊이 부족
      hip_flex   : 고관절 굽힘 = π − (어깨-골반-무릎 각)
      torso_incl : 몸통(골반→어깨)이 수직축에서 기운 각 → 상체 과도 숙임
      shin_incl  : 정강이(발목→무릎)가 수직축에서 기운 각
      knee_sep_ratio : 무릎 사이 거리 / 발목 사이 거리 (무릎이 안으로 모이면 작아진다)
      hip_height : 골반 높이 / 다리 길이 (서 있으면 약 1, 앉으면 작아진다)
    """
    P = lambda i: w[:, :, i]
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    feats = []
    for sh, hip, knee, ank in ((L_SH, L_HIP, L_KNEE, L_ANK), (R_SH, R_HIP, R_KNEE, R_ANK)):
        feats.append(np.pi - _angle_between(P(hip) - P(knee), P(ank) - P(knee)))    # knee_flex
    for sh, hip, knee, ank in ((L_SH, L_HIP, L_KNEE, L_ANK), (R_SH, R_HIP, R_KNEE, R_ANK)):
        feats.append(np.pi - _angle_between(P(sh) - P(hip), P(knee) - P(hip)))      # hip_flex

    mid_hip = (P(L_HIP) + P(R_HIP)) / 2
    mid_sh = (P(L_SH) + P(R_SH)) / 2
    mid_ank = (P(L_ANK) + P(R_ANK)) / 2
    feats.append(_angle_between(mid_sh - mid_hip, up))                              # torso_incl
    feats.append(_angle_between(P(L_KNEE) - P(L_ANK), up))                          # shin_incl_L
    feats.append(_angle_between(P(R_KNEE) - P(R_ANK), up))                          # shin_incl_R
    feats.append(_norm(P(L_KNEE) - P(R_KNEE)) / (_norm(P(L_ANK) - P(R_ANK)) + _EPS))  # knee_sep_ratio

    leg = (_norm(P(L_HIP) - P(L_KNEE)) + _norm(P(L_KNEE) - P(L_ANK))
           + _norm(P(R_HIP) - P(R_KNEE)) + _norm(P(R_KNEE) - P(R_ANK))) / 2
    leg_len = np.median(leg, axis=1, keepdims=True)                                 # (N, 1)
    feats.append((mid_hip[..., 1] - mid_ank[..., 1]) / (leg_len + _EPS))            # hip_height
    return np.stack(feats, axis=-1).astype(np.float32)


def arm_features(w: np.ndarray) -> np.ndarray:
    """팔이 얼마나 올라갔는지를 나타내는 6개 값. (N, L, 33, 3) → (N, L, 6)

    angle 특징 9개는 전부 하체와 몸통이라 팔 벌려 뛰기의 팔 높이를 담지 못한다.
      wrist_up  : (손목 높이 − 어깨 높이) / 몸통 길이. 0 이면 어깨 높이, 팔을 내리면 음수   (좌, 우)
      arm_raise : 위팔(어깨→팔꿈치)이 아래 방향에서 벌어진 각. 팔을 내리면 0, 수평이면 π/2, 머리 위면 π에 가까움 (좌, 우)
      elbow_flex: 팔꿈치 굽힘 = π − (어깨-팔꿈치-손목 각)   (좌, 우)
    """
    P = lambda i: w[:, :, i]
    down = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    torso = np.median(_norm((P(L_SH) + P(R_SH)) / 2 - (P(L_HIP) + P(R_HIP)) / 2), axis=1, keepdims=True)   # (N, 1)
    feats = []
    for sh, el, wr in ((L_SH, L_ELB, L_WR), (R_SH, R_ELB, R_WR)):
        feats.append((P(wr)[..., 1] - P(sh)[..., 1]) / (torso + _EPS))
    for sh, el, wr in ((L_SH, L_ELB, L_WR), (R_SH, R_ELB, R_WR)):
        feats.append(_angle_between(P(el) - P(sh), down))
    for sh, el, wr in ((L_SH, L_ELB, L_WR), (R_SH, R_ELB, R_WR)):
        feats.append(np.pi - _angle_between(P(sh) - P(el), P(wr) - P(el)))
    return np.stack(feats, axis=-1).astype(np.float32)


def view_features(w: np.ndarray) -> np.ndarray:
    """몸이 카메라에 대해 돌아선 방향을 나타내는 2개 값. (N, L, 33, 3) → (N, L, 2)

    같은 깊이로 앉아도 정면에서는 무릎 굽힘이 작게 측정된다 (깊이 방향 좌표가 작게 추정되기 때문).
    모델이 방향에 따라 다른 기준을 배울 수 있도록 방향 자체를 입력에 넣는다.
      골반 오른쪽→왼쪽 벡터를 위에서 내려다본 방향각 θ 의 (cos θ, sin θ).
      정면이면 (1, 0) 근처, 45° 돌면 (0.7, ±0.7) 근처. 윈도우 안의 중앙값 하나를 모든 시점에 넣는다.
    """
    hip_vec = np.median(w[:, :, L_HIP] - w[:, :, R_HIP], axis=1)      # (N, 3)
    theta = np.arctan2(hip_vec[:, 2], hip_vec[:, 0])
    f = np.stack([np.cos(theta), np.sin(theta)], axis=-1)             # (N, 2)
    return np.repeat(f[:, None, :], w.shape[1], axis=1).astype(np.float32)


def velocity(f: np.ndarray) -> np.ndarray:
    """프레임 간 차분. (N, L, D) → (N, L, D). 첫 프레임은 이전 값이 없으므로 0."""
    v = np.zeros_like(f)
    v[:, 1:] = f[:, 1:] - f[:, :-1]
    return v


def build_features(w: np.ndarray, spec: str = "raw") -> np.ndarray:
    """spec 문자열에 따라 특징을 이어 붙인다. (N, L, 33, 3) → (N, L, D)"""
    parts = spec.split("+")
    unknown = set(parts) - {"raw", "norm", "angle", "leg", "arm", "view", "vel"}
    if unknown:
        raise ValueError(f"알 수 없는 특징: {unknown}")
    N, L = w.shape[:2]
    blocks = []
    if "raw" in parts:
        blocks.append(w.reshape(N, L, 99))
    if "norm" in parts:
        blocks.append(normalize(w).reshape(N, L, 99))
    if "angle" in parts:
        blocks.append(joint_angles(w))
    if "leg" in parts:
        # angle 9개 중 사람마다 자세 습관에 따라 달라지는 값(고관절 굽힘 2, 몸통 기울기, 골반 높이)을 뺀 5개.
        # 상체를 숙이고 런지를 하는 사람에서 이 값들 때문에 얕은 런지를 깊게 예측한 것을 확인하려는 진단용
        blocks.append(joint_angles(w)[..., LEG_IDX])
    if "arm" in parts:
        blocks.append(arm_features(w))
    if "view" in parts:
        blocks.append(view_features(w))
    if not blocks:
        raise ValueError("raw / norm / angle / leg / arm 중 하나는 있어야 한다")
    f = np.concatenate(blocks, axis=-1)
    if "vel" in parts:
        f = np.concatenate([f, velocity(f)], axis=-1)
    return f.astype(np.float32)
