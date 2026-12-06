"""키포인트 파일 읽기/쓰기와 영상 목록 만들기.

파일 형식은 제공 p1_create_raw_keypoints.py 와 같다.
  <이름>.npz  안의 "data" 배열, 모양 (검출된 프레임 수 × 33, 6)
  열 = [frame, landmark, x, y, z, visibility]
  포즈가 검출되지 않은 프레임은 행 자체가 없다 (frame 번호가 건너뛴다).
"""
from pathlib import Path

import numpy as np

import config


def save_keypoints(path, worlds, visibilities, images=None, fps=None, width=None, height=None):
    """프레임별 world 좌표 리스트를 npz 로 저장한다.

    worlds[t]       : (33, 3) 또는 None (그 프레임에서 포즈 미검출)
    visibilities[t] : (33,)   또는 None
    images[t]       : (33, 2) 또는 None   화면 좌표 (0~1, v 는 아래로 증가)

    "data" 배열은 제공 p1 과 같은 형식이라 제공 p1_2 / p2 / p4 에서 그대로 읽힌다.
    후처리에 필요한 정보는 별도 키로 덧붙인다 (과제 3 의 추출 코드와 같은 키).
      image (N, 4) = [frame, landmark, u, v],  fps,  n_frames (미검출 프레임을 포함한 전체 프레임 수),  width,  height
    """
    rows, img_rows = [], []
    for t, (w, v) in enumerate(zip(worlds, visibilities)):
        if w is None:
            continue
        for i in range(33):
            rows.append([t, i, w[i, 0], w[i, 1], w[i, 2], v[i]])
            if images is not None and images[t] is not None:
                img_rows.append([t, i, images[t][i, 0], images[t][i, 1]])
    extra = {"n_frames": len(worlds)}
    if images is not None:
        extra["image"] = np.asarray(img_rows, dtype=np.float32).reshape(-1, 4)
    for key, val in (("fps", fps), ("width", width), ("height", height)):
        if val is not None:
            extra[key] = val
    np.savez(path, data=np.asarray(rows, dtype=np.float64).reshape(-1, 6), **extra)


def load_raw(path):
    """npz → (seq, vis, img, meta). 시간축은 원본 그대로이고 미검출 프레임은 NaN 이다.

    seq (T, 33, 3) world 좌표 [미터, 골반 중심 원점, y 위쪽 +]
    vis (T, 33)    visibility (미검출 프레임은 0)
    img (T, 33, 2) 화면 좌표 또는 None (제공 p1 로 뽑은 파일에는 없다)
    meta           {fps, width, height, n_missing}
    """
    path = Path(path)
    z = np.load(path, allow_pickle=True)                 # 과제 3 추출 파일은 object 배열이라 allow_pickle 필요
    data = z["data"]
    if data.ndim != 2 or data.shape[1] != 6 or len(data) == 0:
        raise ValueError(f"{path.name}: 포즈가 한 프레임도 검출되지 않았거나 형식이 다름 → {data.shape}")
    data = data.astype(np.float64)
    frame, lm = data[:, 0].astype(int), data[:, 1].astype(int)
    T = int(z["n_frames"]) if "n_frames" in z.files else frame.max() + 1
    seq = np.full((T, 33, 3), np.nan)
    vis = np.zeros((T, 33))
    seq[frame, lm] = data[:, 2:5]
    vis[frame, lm] = data[:, 5]
    img = None
    if "image" in z.files and len(z["image"]):
        im = z["image"].astype(np.float64)
        img = np.full((T, 33, 2), np.nan)
        img[im[:, 0].astype(int), im[:, 1].astype(int)] = im[:, 2:4]
    meta = {"fps": float(z["fps"]) if "fps" in z.files else float(config.FPS),
            "width": int(z["width"]) if "width" in z.files else 1080,
            "height": int(z["height"]) if "height" in z.files else 1920,
            "n_missing": int(np.isnan(seq[:, 0, 0]).sum())}
    return seq, vis, img, meta


def load_keypoints(path, kind: str = "raw", return_info: bool = False):
    """키포인트 파일 하나를 (T, 33, 3) float32 로 읽는다.

    kind = 어떤 후처리를 거친 좌표를 쓸지 (har/postprocess.py 참고)
      raw       후처리 없음. 미검출 프레임은 직전 프레임 값으로 채운다.
                제공 로더는 미검출 프레임을 건너뛰어 이어 붙이는데, 그러면 그 자리에서 시간이 압축된다.
                미검출이 하나도 없으면 제공 로더와 결과가 완전히 같다.
      provided  제공 p1_2 후처리 (검출 프레임만 이어 붙임 + 발끝 기준 높이 보정 + clamp)
      clean     제안 후처리 S1~S3 (기본)
      target    제안 후처리 S1~S4
    후처리는 파일을 읽을 때마다 npz 에서 다시 계산한다 (영상 하나에 수 ms). 중간 파일이 오래된 채 남아
    학습에 섞이는 일을 막기 위함이다. p1_2_post_process.py 가 저장하는 _clean.npy, _target.npy 는 확인·시각화용이다.

    .npy 파일은 이미 후처리된 (T, 33, 3) 으로 보고 그대로 돌려준다.
    return_info=True 면 (motion, {"visibility": (T, 33), "n_missing": 미검출 프레임 수}) 를 돌려준다.
    """
    from har import postprocess as pp

    path = Path(path)
    if path.suffix == ".npy":
        motion = np.load(path).astype(np.float32)
        vis, n_missing = np.ones(motion.shape[:2], np.float32), 0
    else:
        seq, vis, img, meta = load_raw(path)
        motion = pp.apply(kind, seq, vis, img, meta)
        n_missing = meta["n_missing"]
        vis = vis[~np.isnan(seq[:, 0, 0])] if kind == "provided" else vis
        vis = vis.astype(np.float32)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"{path.name}: (T, 33, 3) 이 아님 → {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError(f"{path.name}: NaN 또는 Inf 포함")
    if return_info:
        return motion, {"visibility": vis, "n_missing": n_missing}
    return motion


def parse_name(stem: str) -> dict:
    """파일명 규칙 `<사람>_<카메라각도>_<조건>_<번호>` 에서 메타데이터를 꺼낸다.

    예) s1_front_a_01  →  subject=s1, view=front, cond=a, take=01
    밑줄로 나눈 조각이 정확히 4개일 때만 규칙을 따른 이름으로 본다. 그 밖의 이름(IMG_1234 등)은 전부 'na' 로 둔다.
    학습에는 영향이 없고, 사람별·각도별 분석에서만 빠진다.
    """
    stem = stem.removesuffix("_target").removesuffix("_clean")   # 후처리 스크립트가 붙이는 접미사
    tok = stem.split("_")
    keys = ("subject", "view", "cond", "take")
    if len(tok) != 4 or not all(tok):
        return dict.fromkeys(keys, "na")
    return dict(zip(keys, tok))


def list_videos(kp_dir, classes) -> list[dict]:
    """`kp_dir/<클래스>/*.npz|npy` 를 훑어 영상(=키포인트 파일) 목록을 만든다.

    반환: [{path, video_id, cls, label, subject, view, cond, take}, ...]
    순서는 클래스 순 → 경로 정렬 순으로 고정한다 (분할 결과가 실행할 때마다 같도록).
    """
    kp_dir = Path(kp_dir)
    videos = []
    for label, cls in enumerate(classes):
        files = sorted(p for p in (kp_dir / cls).glob("*") if p.suffix in (".npy", ".npz"))
        for p in files:
            videos.append({"path": p, "video_id": f"{cls}/{p.stem}", "cls": cls, "label": label,
                           **parse_name(p.stem)})
    return videos
