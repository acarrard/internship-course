"""
hand_helper.py — couche d'abstraction au-dessus de l'API MediaPipe Tasks.
Les stagiaires n'ont pas besoin de lire ou modifier ce fichier.
"""

import os
import sys

# MediaPipe's C++ runtime writes logs directly to file descriptor 2, bypassing
# Python's stderr. We save a copy of real stderr for Python exceptions, then
# point fd 2 to /dev/null so only the C++ noise is silenced.
_real_stderr_fd = os.dup(2)
_devnull_fd = os.open(os.devnull, os.O_WRONLY)
os.dup2(_devnull_fd, 2)
os.close(_devnull_fd)
sys.stderr = os.fdopen(_real_stderr_fd, 'w', 1)

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
import time  # noqa: E402
import urllib.request  # noqa: E402

_MODEL_PATH = "hand_landmarker.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        print("Téléchargement du modèle de détection de mains...")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("Modèle téléchargé !")


class DrawingSpec:
    def __init__(self, color=(0, 255, 0), thickness=2, circle_radius=4):
        self.color = color
        self.thickness = thickness
        self.circle_radius = circle_radius


class _LandmarkList:
    def __init__(self, landmarks):
        self.landmark = landmarks


class _Results:
    def __init__(self, detection_result):
        if detection_result.hand_landmarks:
            self.multi_hand_landmarks = [
                _LandmarkList(lm) for lm in detection_result.hand_landmarks
            ]
        else:
            self.multi_hand_landmarks = None


class HandDetector:
    def __init__(self, max_num_hands=2, min_detection_confidence=0.7):
        _ensure_model()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH),
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def process(self, rgb_frame):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect_for_video(mp_image, int(time.time() * 1000))
        return _Results(result)

    def close(self):
        self._landmarker.close()

    def __del__(self):
        try:
            self._landmarker.close()
        except Exception:
            pass


def draw_landmarks(image, hand_landmarks, connections, landmark_spec=None, connection_spec=None):
    if landmark_spec is None:
        landmark_spec = DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4)
    if connection_spec is None:
        connection_spec = DrawingSpec(color=(255, 255, 255), thickness=2)

    height, width, _ = image.shape
    landmarks = hand_landmarks.landmark

    for conn in connections:
        start = landmarks[conn[0]]
        end = landmarks[conn[1]]
        cv2.line(image,
                 (int(start.x * width), int(start.y * height)),
                 (int(end.x * width), int(end.y * height)),
                 connection_spec.color, connection_spec.thickness)

    for lm in landmarks:
        cv2.circle(image,
                   (int(lm.x * width), int(lm.y * height)),
                   landmark_spec.circle_radius, landmark_spec.color, -1)
