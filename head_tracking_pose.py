"""Headtracker para simuladores de corrida: a webcam vê o rosto e move a câmera do jogo."""

import configparser
import ctypes
import re
import shutil
import sys
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from face import FaceTracker
from filters import View
from outputs import GameOutput, UdpOutput

# Num executável (PyInstaller), os dados ficam na pasta interna dele e o
# config.ini fica ao lado, onde dá para editar.
FROZEN = getattr(sys, "frozen", False)
APP_DIR = Path(sys.executable if FROZEN else __file__).resolve().parent
DATA_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))
CONFIG_PATH = APP_DIR / "config.ini"
MODEL_PATH = DATA_DIR / "face_landmarker_v2_with_blendshapes.task"
DLL_DIR = DATA_DIR / "bin"

AXES = ("yaw", "pitch", "roll", "x", "y", "z")
WINDOW = "Webcam Headtracker"
MAX_CAMERAS = 6

# Códigos do Windows para as teclas aceitas em "centralizar".
HOTKEYS = {f"F{n}": 0x6F + n for n in range(1, 13)}
HOTKEYS.update(SCROLLLOCK=0x91, PAUSE=0x13, INSERT=0x2D, HOME=0x24, END=0x23)


class Camera:
    """Webcam que tenta reabrir sozinha se cair, como o iPhone por Wi-Fi."""

    def __init__(self, index):
        self.index = index
        self._capture = None
        self._failures = 0
        self._next_try = 0.0
        self._find(index)

    def read(self):
        """Devolve um quadro, ou None se a câmera não respondeu."""
        if self._capture is None:
            time.sleep(0.03)
            if time.perf_counter() >= self._next_try:
                self._capture = open_capture(self.index)
                self._next_try = time.perf_counter() + 2
            return None
        ok, frame = self._capture.read()
        if ok:
            self._failures = 0
            return frame
        time.sleep(0.01)
        self._failures += 1
        if self._failures >= 50:
            self.close()
        return None

    def next(self):
        """Passa para a próxima câmera que funcionar."""
        self.close()
        self._find(self.index + 1)

    def close(self):
        if self._capture is not None:
            self._capture.release()
        self._capture = None
        self._failures = 0

    def _find(self, first):
        for offset in range(MAX_CAMERAS):
            index = (first + offset) % MAX_CAMERAS
            self._capture = open_capture(index)
            if self._capture is not None:
                self.index = index
                return


def open_capture(index):
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened() and capture.read()[0]:
            return capture
        capture.release()
    return None


def load_config():
    if not CONFIG_PATH.exists():  # primeira abertura do executável
        shutil.copy(DATA_DIR / "config.ini", CONFIG_PATH)
    config = configparser.ConfigParser(interpolation=None)
    config.read(CONFIG_PATH, encoding="utf-8-sig")
    return config


def save_camera(index):
    """Grava só o número da câmera, sem perder os comentários do arquivo."""
    text = CONFIG_PATH.read_text(encoding="utf-8-sig")
    text = re.sub(r"(?m)^indice\s*=.*$", f"indice = {index}", text)
    CONFIG_PATH.write_text(text, encoding="utf-8")


def create(config):
    """Monta a saída e a resposta da câmera a partir do config.ini."""
    movement = {key: float(value.replace(",", ".")) for key, value in config["movimento"].items()}
    if config["saida"]["modo"].strip().lower() == "udp":
        output = UdpOutput(config["saida"]["udp_ip"].strip(), int(config["saida"]["udp_porta"]))
        # Aqui o ganho e a zona morta são da curva do OpenTrack: envia 1 para 1.
        return output, View([1.0] * 6, movement["suavizacao"], 0)
    gains = [movement[axis] for axis in AXES]
    return GameOutput(DLL_DIR), View(gains, movement["suavizacao"], movement["zona_morta"])


def hotkey_pressed(code):
    """Lê a tecla mesmo com o jogo em foco."""
    return sys.platform == "win32" and bool(ctypes.windll.user32.GetAsyncKeyState(code) & 0x8001)


def draw(frame, points, lines):
    if frame is None:
        frame = np.full((480, 640, 3), 60, np.uint8)
    scale = 640 / max(frame.shape[:2])
    image = cv2.resize(frame, None, fx=scale, fy=scale)
    for x, y in points:
        cv2.circle(image, (int(x * scale), int(y * scale)), 2, (0, 255, 0), -1)
    image[:92] //= 3  # faixa escura para o texto ficar legível
    for row, text in enumerate(lines):
        cv2.putText(image, text, (12, 28 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, image)


def run(tracker, camera, view, output, recenter_key):
    last = time.perf_counter()
    while True:
        frame = camera.read()
        now = time.perf_counter()
        interval = min(max(now - last, 0.001), 0.1)
        last = now

        head = None if frame is None else tracker.read(frame, now)
        pose = view.update(head, interval)
        output.send(pose, interval)

        if frame is None:
            state = f"Camera {camera.index} nao responde"
        elif head is not None:
            state = "Yaw {:+.0f}  Pitch {:+.0f}  Roll {:+.0f}".format(*pose)
        elif len(tracker.points):
            state = "Olhe para a tela: centralizando"
        else:
            state = "Rosto nao detectado"
        points = [] if frame is None else tracker.points
        draw(frame, points, (state, output.status, "C centraliza   N troca a camera   Q sai"))

        key = chr(cv2.pollKey() & 0xFF).lower()
        if key == "q" or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return
        if key == "c" or hotkey_pressed(recenter_key):
            tracker.recenter()
        if key == "n":
            camera.next()
            save_camera(camera.index)


def already_open():
    """Duas cópias abertas disputariam a câmera e a pose enviada ao jogo."""
    if sys.platform != "win32":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # O nome é o da versão 1.0, para que ela e as novas também não abram juntas.
    kernel32.CreateMutexW(None, False, "headtracker4sims")  # some quando o programa fecha
    return ctypes.get_last_error() == 183  # ERROR_ALREADY_EXISTS


def fail(message):
    """Encerra com uma mensagem na tela: o executável não tem janela de console."""
    if FROZEN and sys.platform == "win32":
        ctypes.windll.user32.MessageBoxW(None, message, WINDOW, 0x10)
    sys.exit(message)


def main():
    if already_open():
        fail("O headtracker já está aberto.")
    try:
        config = load_config()
        recenter_key = HOTKEYS[config["teclas"]["centralizar"].strip().upper()]
        camera_index = int(config["camera"]["indice"])
        output, view = create(config)
    except (KeyError, ValueError, configparser.Error) as error:
        fail(f"Erro no config.ini: {error}")

    try:
        with closing(output), closing(FaceTracker(MODEL_PATH)) as tracker, closing(Camera(camera_index)) as camera:
            run(tracker, camera, view, output, recenter_key)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
