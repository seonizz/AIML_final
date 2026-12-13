"""키포인트 후처리 (Assignment 3 에서 만든 코드를 그대로 옮긴 것).

MediaPipe 가 내놓는 3D 키포인트에는 세 가지 문제가 있다 (과제 3 에서 수치로 확인).
  1) 사람이 검출되지 않은 프레임은 행이 아예 없다. 그대로 이어 붙이면 그 구간의 시간이 압축된다.
  2) 관절이 한 프레임만 튀었다 돌아오는 순간 오차와, 프레임마다 흔들리는 떨림이 있다.
  3) 제공 높이 보정은 음수 높이를 0 으로 잘라(clamp) 뼈 길이가 변한다.

세 가지 입력 종류를 만든다. 어떤 것을 쓸지는 실험 조건(Exp.keypoints)으로 정한다.
  raw       후처리 없음. 빈 프레임만 직전 값으로 채운다.
  provided  제공 p1_2_post_processing.py 그대로: 검출된 프레임만 이어 붙이고 발끝을 y=0 에 맞춘 뒤 clamp.
  clean     제안 후처리 S1~S3. 좌표 원점은 골반 중심 그대로다.
  target    제안 후처리 S1~S4. 과제 3 의 _target.npy 와 같다.
              S1 시간축 복원   빈 프레임을 프레임 번호 기준으로 선형 보간
              S2 튐 제거       들어오는 속도와 나가는 속도가 모두 크고 방향이 반대인 (관절, 프레임)을 지우고 보간
              S3 스무딩        Savitzky-Golay (창 9, 3차)
              S4 바닥 보정     몸 관절 중 가장 낮은 점을 바닥으로. clamp 없음. 2D 좌표가 있으면 발이 뜬 높이를 복원
            마지막으로 영상 fps 가 기준(config.FPS=30)과 2% 넘게 다르면 시간축을 30fps 로 다시 샘플링한다.
            24fps 영상과 30fps 영상이 섞이면 같은 30프레임 윈도우가 덮는 시간이 1.25초와 1초로 달라지고,
            같은 동작의 프레임 간 이동량도 달라져 모델이 동작이 아니라 촬영 기기를 구분하게 될 수 있다.
"""
import numpy as np
from scipy.signal import savgol_filter

import config

LEFT_FOOT, RIGHT_FOOT = 31, 32           # 제공 코드가 쓰는 관절 = 발끝(foot index)
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]   # 발목, 뒤꿈치, 발끝
BODY = list(range(11, 33))               # 얼굴(0~10)을 뺀 몸 관절
BONES = [(11, 12), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]
SPEED_LIMIT = 4.0                        # m/s. 이 속도를 넘는 관절 이동은 '순간 튐'으로 센다 (품질 지표용)


def compact(seq):
    """제공 코드와 같은 결과: 검출된 프레임만 이어 붙인다 (시간 압축)."""
    return seq[~np.isnan(seq[:, 0, 0])]


def forward_fill(seq):
    """빈 프레임을 직전 검출 프레임 값으로 채운다. 맨 앞이 비어 있으면 첫 검출 프레임 값을 쓴다."""
    missing = np.isnan(seq[:, 0, 0])
    if not missing.any():
        return seq.copy()
    src = np.where(missing, -1, np.arange(len(seq)))
    src = np.maximum.accumulate(src)
    src[src < 0] = np.flatnonzero(~missing)[0]
    return seq[src]


# ── 제공 방법 (원본 그대로) ────────────────────────────────────────────────────
def provided_height_correction(raw_seq):
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# ── S1 시간축 복원 ────────────────────────────────────────────────────────────
def interp_gaps(seq):
    out = seq.copy()
    T = len(seq)
    t = np.arange(T)
    flat = out.reshape(T, -1)
    for c in range(flat.shape[1]):
        m = ~np.isnan(flat[:, c])
        if m.sum() >= 2:
            flat[:, c] = np.interp(t, t[m], flat[m, c])
        elif m.sum() == 1:
            flat[:, c] = flat[m, c][0]
    return flat.reshape(seq.shape)


# ── S2 이상치 제거 ────────────────────────────────────────────────────────────
def remove_spikes(seq, fps, k=6.0, v_min=1.5):
    """들어오는 속도와 나가는 속도가 모두 임계값보다 크고 방향이 반대인 (관절, 프레임)을 튐으로 판단한다."""
    if len(seq) < 3:
        return seq.copy(), 0
    out = seq.copy()
    v = np.diff(seq, axis=0) * fps                       # (T-1, 33, 3) m/s
    s = np.linalg.norm(v, axis=2)                        # (T-1, 33)
    med = np.median(s, axis=0)
    mad = np.median(np.abs(s - med), axis=0) + 1e-9
    thr = np.maximum(med + k * 1.4826 * mad, v_min)      # 관절마다 다른 임계값 (손목은 원래 빠르다)
    vin, vout = v[:-1], v[1:]
    cos = np.sum(vin * vout, axis=2) / (np.linalg.norm(vin, axis=2) * np.linalg.norm(vout, axis=2) + 1e-9)
    spike = (s[:-1] > thr) & (s[1:] > thr) & (cos < -0.5)
    tt, jj = np.nonzero(spike)
    out[tt + 1, jj] = np.nan
    return interp_gaps(out), len(tt)


def implausible_frames(seq, margin=0.10):
    """발(6개 관절 평균)이 엉덩이보다 10 cm 이상 위에 있는 프레임. 서거나 앉아서 하는 동작에서는 나올 수 없는 자세다."""
    hip = (seq[:, 23, 1] + seq[:, 24, 1]) / 2
    feet = seq[:, FOOT_JOINTS, 1].mean(1)
    return feet > hip + margin


def remove_implausible(seq, margin=0.10):
    """위 조건에 걸린 프레임을 추정 실패로 보고 통째로 지운 뒤 보간한다."""
    bad = implausible_frames(seq, margin)
    if bad.all():
        return seq.copy(), 0
    out = seq.copy()
    out[bad] = np.nan
    return interp_gaps(out), int(bad.sum())


# ── S3 스무딩 ────────────────────────────────────────────────────────────────
def smooth_savgol(seq, win=9, order=3):
    if len(seq) < win:                                   # 창보다 짧은 영상은 스무딩하지 않는다
        return seq.copy()
    return savgol_filter(seq, win, order, axis=0, mode="interp")


# ── S4 바닥 보정 ─────────────────────────────────────────────────────────────
def foot_lift_from_image(seq, img, meta, vis=None, contact_eps=0.03, vis_min=0.5):
    """2D 이미지에서 '가장 낮은 발이 바닥선보다 몇 m 떠 있는가'를 프레임마다 계산한다 (고정 카메라 가정).

    world 좌표는 매 프레임 엉덩이가 원점이라 몸 전체가 위로 뜬 높이(점프)가 사라진다. 그 높이를 2D 좌표에서 되살린다.
      바닥선: 발이 잘 보이는 프레임에서 가장 낮은 발 높이(픽셀)의 중앙값
      축척  : 프레임마다 몸통 길이(m) / 몸통 길이(px)
      발이 화면 밖이거나 가려진 프레임(visibility < 0.5)은 판단하지 않고 0 으로 둔다.
    """
    if img is None:
        return np.zeros(len(seq))
    H, W = meta["height"], meta["width"]
    img = interp_gaps(img)
    v_low = np.nanmax(img[:, FOOT_JOINTS, 1], axis=1) * H                     # 가장 낮은 발 (픽셀, 아래로 증가)
    feet_ok = np.ones(len(seq), bool) if vis is None else (np.min(vis[:, FOOT_JOINTS], axis=1) >= vis_min)
    feet_ok &= ~np.isnan(v_low) & (v_low < 0.98 * H)                           # 화면 아래로 잘린 발 제외
    if feet_ok.sum() < 10:
        return np.zeros(len(seq))
    ground_px = np.median(v_low[feet_ok])
    sh = (img[:, 11] + img[:, 12]) / 2
    hp = (img[:, 23] + img[:, 24]) / 2
    torso_px = np.hypot((sh[:, 0] - hp[:, 0]) * W, (sh[:, 1] - hp[:, 1]) * H)
    torso_m = np.linalg.norm((seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2, axis=1)
    m_per_px = np.nanmedian(torso_m) / np.maximum(torso_px, 1e-6)
    lift = np.where(feet_ok, (ground_px - v_low) * m_per_px, 0.0)
    lift = np.nan_to_num(np.where(lift < contact_eps, 0.0, lift))              # 3 cm 미만은 접지로 본다 (2D 잡음)
    if len(lift) >= 9:
        lift = savgol_filter(lift, 9, 2, mode="interp")
    return lift.clip(0)


def proposed_height_correction(seq, img=None, meta=None, vis=None):
    out = seq.copy()
    y_low = np.min(out[:, BODY, 1], axis=1)              # 몸 관절 중 가장 낮은 점 = 바닥에 닿은 곳
    lift = foot_lift_from_image(seq, img, meta, vis) if img is not None else np.zeros(len(seq))
    out[:, :, 1] -= (y_low - lift)[:, None]              # clamp 없음 → 뼈 길이가 유지된다
    return out, lift


# ── 시간축 다시 샘플링 ─────────────────────────────────────────────────────────
def needs_resample(fps, target=None, tol=0.02):
    target = target or config.FPS
    return abs(fps / target - 1) > tol


def resample_time(seq, fps_in, fps_out=None):
    """(T, ...) 를 fps_in 에서 fps_out 으로 선형 보간해 다시 샘플링한다. 영상의 전체 길이(초)는 유지된다."""
    fps_out = fps_out or config.FPS
    T = len(seq)
    if T < 2:
        return seq.copy()
    n = int(np.floor((T - 1) / fps_in * fps_out + 1e-6)) + 1
    pos = np.arange(n) / fps_out * fps_in                 # 새 샘플이 원래 프레임 축에서 놓이는 위치
    i0 = np.minimum(np.floor(pos).astype(int), T - 2)
    frac = (pos - i0).reshape((n,) + (1,) * (seq.ndim - 1))
    return seq[i0] * (1 - frac) + seq[i0 + 1] * frac


# ── 전체 ─────────────────────────────────────────────────────────────────────
def proposed_pipeline(seq, vis, img, meta, drop_implausible=None):
    """S1~S4 를 차례로 적용한다. 반환: {s1, s2, s3, s4, n_spike, n_implausible, n_dropped, lift}"""
    if drop_implausible is None:
        drop_implausible = config.PP_DROP_IMPLAUSIBLE
    fps = meta["fps"]
    s1 = interp_gaps(seq)
    s2, n_spike = remove_spikes(s1, fps)
    n_implausible = int(implausible_frames(s2).sum())    # 지우지 않더라도 몇 프레임인지는 항상 센다
    n_dropped = 0
    if drop_implausible:
        s2, n_dropped = remove_implausible(s2)
    s3 = smooth_savgol(s2)
    s4, lift = proposed_height_correction(s3, img, meta, vis)
    return dict(s1=s1, s2=s2, s3=s3, s4=s4, n_spike=n_spike, n_implausible=n_implausible,
                n_dropped=n_dropped, lift=lift)


def apply(kind, seq, vis=None, img=None, meta=None, keep_length=False):
    """입력 종류(raw | provided | clean | target)에 따라 (T', 33, 3) float32 를 만든다.

    provided 는 제공 코드대로 미검출 프레임을 버리므로 길이가 줄어든다 (T' <= T).
    clean, target 은 fps 가 기준과 다르면 30fps 로 다시 샘플링하므로 길이가 달라진다.
    keep_length=True 면 프레임을 버리거나 다시 샘플링하지 않고 원래 길이를 유지한다
    (데모 영상에서 화면 프레임 번호와 맞출 때. 다시 샘플링은 p5 가 따로 한다).
    """
    meta = meta or {"fps": float(config.FPS), "width": 1080, "height": 1920}
    if kind == "raw":
        out = forward_fill(seq)
    elif kind == "provided":
        out = provided_height_correction(forward_fill(seq) if keep_length else compact(seq))
    elif kind in ("clean", "target"):
        out = proposed_pipeline(seq, vis, img, meta)["s3" if kind == "clean" else "s4"]
        if not keep_length and needs_resample(meta["fps"]):
            out = resample_time(out, meta["fps"])
    else:
        raise ValueError(f"알 수 없는 입력 종류: {kind} (raw | provided | clean | target)")
    return out.astype(np.float32)


# ── 품질 지표 (과제 3 과 같은 정의) ─────────────────────────────────────────────
def quality(seq, fps):
    """평균 가속도(m/s², 떨림), 4 m/s 초과 이동 수(순간 튐), 뼈 길이 변동계수(%)."""
    if len(seq) < 3:
        return {"jitter": np.nan, "spikes": 0, "bone_cv": np.nan}
    s = seq[:, BODY]
    v = np.diff(s, axis=0) * fps
    a = np.diff(s, n=2, axis=0) * fps ** 2
    bl = np.stack([np.linalg.norm(seq[:, i] - seq[:, j], axis=1) for i, j in BONES], 1)
    return {"jitter": float(np.nanmean(np.linalg.norm(a, axis=2))),
            "spikes": int(np.nansum(np.linalg.norm(v, axis=2) > SPEED_LIMIT)),
            "bone_cv": float(np.nanmean(np.nanstd(bl, 0) / np.nanmean(bl, 0)) * 100)}


# ── 촬영 앞뒤 자르기 ──────────────────────────────────────────────────────────
def stay_range(seq, img, meta, lo=0.6, hi=1.3, gap_s=0.3):
    """혼자 촬영하면 녹화를 누르고 자리로 걸어가는 장면과 끄러 오는 장면이 영상 앞뒤에 들어간다.
    제자리에서 동작하는 구간 [start, end) 만 찾는다. (프레임 번호, 미검출 프레임 포함 기준)

    판단 기준
      화면 축척 = (화면에서 잰 뼈 길이의 합, 픽셀) / (3D 좌표로 잰 뼈 길이의 합, 미터). 카메라에 다가오면 커진다.
      축척이 영상 중앙값의 lo ~ hi 배 안에 있고 발이 화면 안에 있는 프레임을 '제자리'로 본다.
      깊이 앉으면 화면에 보이는 뼈 길이가 줄어 축척이 내려가므로 아래쪽 한계는 넉넉히 둔다.
      gap_s 초 이하로 끊긴 것은 이어 붙이고, 가장 긴 구간 하나를 고른다.
    """
    if img is None:
        return 0, len(seq)
    px = img * [meta["width"], meta["height"]]
    num = sum(np.linalg.norm(px[:, i] - px[:, j], axis=1) for i, j in BONES)
    den = sum(np.linalg.norm(seq[:, i] - seq[:, j], axis=1) for i, j in BONES)
    scale = num / den
    if np.isnan(scale).all():
        return 0, len(seq)
    med = np.nanmedian(scale)
    with np.errstate(invalid="ignore"):
        feet_in = np.nan_to_num(np.max(np.nan_to_num(img[:, 27:33, 1], nan=9.0), axis=1), nan=9.0) <= 1.02
        ok = (scale > lo * med) & (scale < hi * med) & feet_in
    gap = int(gap_s * meta["fps"])
    best, start, last = (0, 0), None, None
    for t in np.flatnonzero(ok):
        if start is None or t - last > gap:
            start = t
        last = t
        if last + 1 - start > best[1] - best[0]:
            best = (start, last + 1)
    return (int(best[0]), int(best[1])) if best[1] > best[0] else (0, len(seq))
