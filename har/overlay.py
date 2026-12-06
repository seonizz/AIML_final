"""데모 영상에 뼈대와 예측 결과를 그린다. (OpenCV 는 한글을 못 그리므로 화면 글자는 영어)"""
import cv2
import numpy as np

# 관절 연결선: 제공 utils/viser_test.py 의 POSE_CONNECTIONS 와 동일
POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]
GREEN, RED, WHITE, GRAY, DARK = (80, 200, 80), (70, 70, 230), (255, 255, 255), (170, 170, 170), (30, 30, 30)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def world_to_canvas(world: np.ndarray, size: int) -> np.ndarray:
    """world 좌표 (33, 3) 를 정사각 캔버스 픽셀 좌표로 옮긴다 (x→오른쪽, y→위쪽, 깊이 z 는 버림).

    원본 영상 없이 키포인트만으로 데모를 재현할 때 쓴다.
    """
    world = world - (world[23] + world[24]) / 2      # 골반 중점을 원점으로 (후처리로 원점이 옮겨진 좌표도 같은 자리에 그린다)
    px_per_m = size * 0.40
    u = size / 2 + world[:, 0] * px_per_m
    v = size * 0.47 - world[:, 1] * px_per_m
    return np.stack([u, v], axis=1)


def draw_skeleton(frame, pts_px, color=(60, 200, 255)):
    pts = np.round(pts_px).astype(int)
    t = max(2, frame.shape[0] // 240)
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, t, cv2.LINE_AA)
    for i in range(11, 33):
        cv2.circle(frame, tuple(pts[i]), t + 1, WHITE, -1, cv2.LINE_AA)


def draw_panel(frame, classes, proba, true_cls=None, note=""):
    """왼쪽 위에 예측 라벨, 확신도, 클래스별 확률 막대를 그린다.

    proba 가 None 이면 아직 윈도우가 차지 않은 것이므로 'buffering' 으로 표시한다.
    정답(true_cls)을 알면 예측이 맞을 때 초록, 틀릴 때 빨강으로 칠한다.
    """
    H = frame.shape[0]
    s = H / 720                                           # 해상도에 따라 글자 크기 조절
    x0, y0, w, row = int(16 * s), int(16 * s), int(330 * s), int(26 * s)
    h = int(86 * s) + row * len(classes)
    roi = frame[y0:y0 + h, x0:x0 + w]
    roi[:] = (roi * 0.35 + np.array(DARK) * 0.65).astype(np.uint8)   # 반투명 배경

    def text(msg, x, y, scale, color, thick=1):
        cv2.putText(frame, msg, (x0 + int(x * s), y0 + int(y * s)), FONT, scale * s, color,
                    max(1, int(thick * s)), cv2.LINE_AA)

    if proba is None:
        text("buffering...", 12, 34, 0.8, GRAY, 2)
    else:
        k = int(np.argmax(proba))
        color = WHITE if true_cls is None else (GREEN if classes[k] == true_cls else RED)
        text(classes[k].upper(), 12, 34, 0.9, color, 2)
        text(f"{proba[k]:.2f}", 262, 34, 0.8, color, 2)
        for i, c in enumerate(classes):
            y = 82 + i * 26
            text(c, 12, y, 0.5, WHITE if i == k else GRAY)
            bx, by = x0 + int(140 * s), y0 + int((y - 12) * s)
            cv2.rectangle(frame, (bx, by), (bx + int(170 * s), by + int(12 * s)), (70, 70, 70), -1)
            cv2.rectangle(frame, (bx, by), (bx + int(170 * s * float(proba[i])), by + int(12 * s)),
                          color if i == k else GRAY, -1)
    if true_cls is not None:
        text(f"GT: {true_cls}", 12, 58, 0.5, GRAY)
    if note:
        text(note, 170, 58, 0.5, GRAY)
    return frame
