"""영상 읽기와 MediaPipe Pose 호출을 한 곳에 모은다.

키포인트 추출(p1)과 데모 영상(p5)이 이 파일의 클래스를 같이 쓴다.
학습 데이터를 만들 때와 데모에서 추론할 때 프레임 간격이나 포즈 추정 설정이 달라지는 일을 막기 위함이다.
MediaPipe 설정값은 제공 p1_create_raw_keypoints.py 와 같다.
"""
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

import config


class VideoFrames:
    """영상을 한 프레임씩 읽는다.

    영상 fps 가 기준(config.FPS=30)의 배수면 프레임을 건너뛰어 맞춘다. 예) 60fps → 2프레임마다 1개.
    속도와 '윈도우가 덮는 시간'이 영상마다 달라지지 않게 하기 위함이다.
    """

    def __init__(self, video_path, target_fps=config.FPS):
        self._tmp = None
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened() and not str(video_path).isascii() and Path(video_path).is_file():
            # Windows 의 OpenCV 는 경로에 한글이 있으면 영상을 못 여는 경우가 있다. 영문 이름의 임시 파일로 복사해 연다.
            self._tmp = Path(tempfile.mkdtemp()) / f"video{Path(video_path).suffix}"
            shutil.copyfile(video_path, self._tmp)
            self.cap = cv2.VideoCapture(str(self._tmp))
        if not self.cap.isOpened():
            self._cleanup()
            raise FileNotFoundError(f"영상을 열 수 없음: {video_path}")
        # 세로로 찍은 휴대폰 영상은 가로로 저장되고 '몇 도 돌려서 보여 줄지'만 메타데이터에 적혀 있다.
        # OpenCV 가 이 회전을 자동으로 적용하는지는 버전마다 다르다 (4.11 은 적용하지 않고 5.0 은 적용한다).
        # 적용되지 않으면 사람이 옆으로 누운 채 MediaPipe 에 들어가므로, 자동 회전을 끄고 여기서 직접 돌린다.
        self.cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        auto = self.cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) > 0
        self.rotation = int(round(self.cap.get(cv2.CAP_PROP_ORIENTATION_META))) % 360
        self._rotate = None if auto else {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
                                          270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(self.rotation)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.src_fps = fps if fps and fps == fps and fps > 1 else float(target_fps)   # fps 를 못 읽으면 기준값으로 본다
        self.step = max(1, round(self.src_fps / target_fps))
        self.fps = self.src_fps / self.step                    # 건너뛴 뒤의 실제 fps
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _cleanup(self):
        if self._tmp is not None:
            shutil.rmtree(self._tmp.parent, ignore_errors=True)
            self._tmp = None

    def frames(self):
        """건너뛰기를 적용한 프레임을 차례로 내놓는다. (H, W, 3) BGR"""
        i = 0
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                if i % self.step == 0:
                    if self._rotate is not None:
                        frame = cv2.rotate(frame, self._rotate)
                    self.height, self.width = frame.shape[:2]      # 회전 뒤의 실제 크기 (화면 좌표를 픽셀로 바꿀 때 쓴다)
                    yield frame
                i += 1
        finally:
            self.cap.release()
            self._cleanup()

    __iter__ = frames


class PoseReader(VideoFrames):
    """영상을 한 프레임씩 읽으며 포즈를 추정한다.

    for frame, world, vis, img_xy in PoseReader("a.mp4"):
        frame  : (H, W, 3) BGR 원본 프레임
        world  : (33, 3) world 좌표 [미터, 골반 중심 원점, y 위쪽 +]   ← 모델 입력
        vis    : (33,)   관절별 visibility (0~1)
        img_xy : (33, 2) 화면 좌표 (0~1 로 정규화, v 는 아래로 증가)
      포즈가 검출되지 않은 프레임은 world, vis, img_xy 가 None.
    """

    def __init__(self, video_path, complexity=config.POSE_COMPLEXITY, target_fps=config.FPS):
        super().__init__(video_path, target_fps)
        self.complexity = complexity

    def __iter__(self):
        import mediapipe as mp                                 # p2~p4 는 mediapipe 없이도 돌도록 여기서 import

        # 영상마다 Pose 객체를 새로 만든다. static_image_mode=False 는 이전 프레임의 추적 결과를 이어 쓰기 때문에,
        # 객체를 여러 영상에 재사용하면 앞 영상의 마지막 자세가 다음 영상 첫 프레임들에 영향을 준다.
        with mp.solutions.pose.Pose(static_image_mode=False, model_complexity=self.complexity,
                                    smooth_landmarks=True, enable_segmentation=False,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            for frame in self.frames():
                res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if res.pose_world_landmarks:
                    lm = res.pose_world_landmarks.landmark
                    world = np.array([[p.x, -p.y, p.z] for p in lm], dtype=np.float32)   # y 부호 뒤집기: 제공 p1 과 동일
                    vis = np.array([p.visibility for p in lm], dtype=np.float32)
                    img_xy = np.array([[p.x, p.y] for p in res.pose_landmarks.landmark], dtype=np.float32)
                    yield frame, world, vis, img_xy
                else:
                    yield frame, None, None, None


def read_clip(video_path, complexity=config.POSE_COMPLEXITY):
    """영상 하나를 끝까지 읽어 har.io.load_raw 와 같은 모양으로 돌려준다: (seq, vis, img, meta).

    seq (T, 33, 3), vis (T, 33), img (T, 33, 2). 미검출 프레임은 seq·img 가 NaN, vis 가 0.
    """
    reader = PoseReader(video_path, complexity=complexity)
    worlds, vises, images = [], [], []
    for _, world, vis, img_xy in reader:
        worlds.append(world); vises.append(vis); images.append(img_xy)
    T = len(worlds)
    seq = np.full((T, 33, 3), np.nan)
    vis = np.zeros((T, 33))
    img = np.full((T, 33, 2), np.nan)
    for t in range(T):
        if worlds[t] is not None:
            seq[t], vis[t], img[t] = worlds[t], vises[t], images[t]
    meta = {"fps": reader.fps, "width": reader.width, "height": reader.height,
            "n_missing": int(np.isnan(seq[:, 0, 0]).sum())}
    return seq, vis, img, meta
