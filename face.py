"""Encontra o rosto na imagem e calcula para onde a cabeça aponta."""

import sys
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np

# O MediaPipe importa o matplotlib só para desenhar gráficos, que este programa
# não usa. Este substituto vazio deixa a abertura mais rápida e o executável menor.
for name in ("matplotlib", "matplotlib.pyplot"):
    sys.modules.setdefault(name, ModuleType(name))

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# Pontos que quase não se mexem quando você fala, sorri ou pisca. Boca e queixo
# ficam de fora de propósito. Cada item é o índice do ponto no MediaPipe e sua
# posição x, y, z em cm no rosto médio do próprio MediaPipe
# (canonical_face_model.obj, licença Apache 2.0).
RIGID_POINTS = np.array([
    # nariz
    (1, 0.00, -1.13, 7.48), (4, 0.00, -0.46, 7.59), (5, 0.00, 0.37, 7.24),
    (195, 0.00, 1.06, 6.77), (197, 0.00, 1.73, 6.32), (6, 0.00, 2.47, 5.79),
    (168, 0.00, 3.27, 5.24), (98, -1.41, -1.71, 5.24), (327, 1.41, -1.71, 5.24),
    (2, 0.00, -2.09, 6.06),
    # testa
    (8, 0.00, 4.02, 5.28), (9, 0.00, 4.89, 5.39), (151, 0.00, 6.55, 5.03),
    (10, 0.00, 8.26, 4.48), (109, -1.89, 8.24, 4.27), (338, 1.89, 8.24, 4.27),
    (67, -3.52, 8.01, 3.73), (297, 3.52, 8.01, 3.73), (103, -5.13, 7.49, 2.66),
    (332, 5.13, 7.49, 2.66), (54, -6.28, 6.62, 1.43), (284, 6.28, 6.62, 1.43),
    (21, -7.09, 5.43, 0.10), (251, 7.09, 5.43, 0.10),
    # cantos dos olhos
    (33, -4.45, 2.66, 3.17), (133, -1.86, 2.59, 3.76), (362, 1.86, 2.59, 3.76),
    (263, 4.45, 2.66, 3.17),
    # maçãs do rosto
    (50, -4.77, -0.70, 3.53), (280, 4.77, -0.70, 3.53), (101, -3.33, 0.10, 4.11),
    (330, 3.33, 0.10, 4.11), (117, -5.26, 0.95, 2.97), (346, 5.26, 0.95, 2.97),
    (116, -6.47, 0.94, 1.69), (345, 6.47, 0.94, 1.69), (123, -6.34, -0.53, 1.88),
    (352, 6.34, -0.53, 1.88),
    # laterais do rosto
    (162, -7.56, 4.11, -0.99), (389, 7.56, 4.11, -0.99), (127, -7.74, 2.36, -2.01),
    (356, 7.74, 2.36, -2.01), (234, -7.66, 0.67, -2.44), (454, 7.66, 0.67, -2.44),
    (93, -7.54, -1.05, -2.43), (323, 7.54, -1.05, -2.43),
])
POINT_IDS = RIGID_POINTS[:, 0].astype(int)
# No OpenCV o y aponta para baixo e o z para dentro da cena. Com essa troca de
# sinais, um rosto de frente para a câmera tem rotação zero, longe de +-180 graus.
MODEL = RIGID_POINTS[:, 1:] * (1, -1, -1)

FRAMES_TO_CENTER = 20  # quadros seguidos com rosto antes de adotar o centro


class FaceTracker:
    """Pose da cabeça em relação à posição central."""

    def __init__(self, model_path):
        # Ler o modelo aqui evita problemas do MediaPipe com acentos no caminho.
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = 0
        self._rotation = None
        self._translation = None
        self._neutral = None
        self._frames_seen = 0
        self.points = []  # pontos usados no último quadro, em pixels

    def read(self, frame, now):
        """Devolve yaw, pitch, roll (graus) e x, y, z (cm), ou None sem rosto.

        Mesma convenção do OpenTrack: yaw positivo para a direita, pitch para
        cima, roll para a esquerda, x para a esquerda, y para cima, z para trás.
        """
        self._last_ms = max(self._last_ms + 1, int(now * 1000))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        faces = self._landmarker.detect_for_video(image, self._last_ms).face_landmarks
        if not faces:
            self._rotation = None
            self._frames_seen = 0
            self.points = []
            return None

        height, width = frame.shape[:2]
        self.points = np.array([(faces[0][i].x * width, faces[0][i].y * height) for i in POINT_IDS])
        self._solve(width, height)

        self._frames_seen += 1
        if self._neutral is None:
            if self._frames_seen < FRAMES_TO_CENTER:
                return None
            self.recenter()
        return self._relative_pose()

    def recenter(self):
        """Adota a posição atual da cabeça como centro."""
        if self._rotation is not None:
            self._neutral = cv2.Rodrigues(self._rotation)[0], self._translation.copy()

    def close(self):
        self._landmarker.close()

    def _solve(self, width, height):
        # Webcams comuns têm distância focal perto de 0,85 da largura da imagem.
        focal = 0.85 * max(width, height)
        camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        # Partir da pose do quadro anterior impede a solução de "virar" o rosto.
        if self._rotation is None:
            self._rotation = np.zeros((3, 1))
            self._translation = np.array([[0.0], [0.0], [60.0]])
        _, self._rotation, self._translation = cv2.solvePnP(
            MODEL, self.points, camera, None,
            self._rotation, self._translation, useExtrinsicGuess=True,
        )

    def _relative_pose(self):
        neutral_rotation, neutral_translation = self._neutral
        r = neutral_rotation.T @ cv2.Rodrigues(self._rotation)[0]
        yaw = np.degrees(np.arctan2(r[0, 2], r[2, 2]))
        pitch = np.degrees(np.arcsin(np.clip(r[1, 2], -1, 1)))
        roll = np.degrees(np.arctan2(r[1, 0], r[1, 1]))
        x, y, z = (neutral_rotation.T @ (self._translation - neutral_translation)).ravel()
        return float(yaw), float(pitch), float(roll), float(x), float(-y), float(z)
