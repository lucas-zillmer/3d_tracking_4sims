"""Para onde a pose vai: direto para o jogo ou para o OpenTrack por UDP."""

import ctypes
import math
import mmap
import socket
import struct
import threading
import time

try:
    import winreg
except ImportError:  # fora do Windows só existe a saída UDP
    winreg = None


class UdpOutput:
    """Envia ao OpenTrack (entrada "UDP over network"), neste PC ou em outro."""

    def __init__(self, ip, port):
        self._address = ip, port
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.status = f"UDP {ip}:{port}"

    def send(self, pose, interval):
        yaw, pitch, roll, x, y, z = pose
        self._socket.sendto(struct.pack("<6d", x, y, z, yaw, pitch, roll), self._address)

    def close(self):
        self._socket.close()


class GameOutput:
    """Entrega a pose ao jogo pela interface do TrackIR, sem o OpenTrack aberto.

    Jogos com suporte a TrackIR procuram no registro a pasta da NPClient64.dll e
    a carregam. A DLL lê a pose de um bloco de memória compartilhada, que é o que
    esta classe escreve. Formato: opentrack/freetrackclient/fttypes.h.
    """

    REGISTRY_KEY = r"Software\NaturalPoint\NATURALPOINT\NPClient Location"
    SIZE = 108
    POSE, GAME_ID, KEY_TABLE = 12, 92, 96  # posição de cada campo no bloco

    def __init__(self, dll_dir):
        if winreg is None:
            raise RuntimeError("A saída direta para o jogo só funciona no Windows. Use modo = udp.")
        self._memory = mmap.mmap(-1, self.SIZE, tagname="FT_SharedMem")
        # O campo GAME_ID fica como está: um jogo já aberto pode ter escrito nele.
        self._memory[:self.GAME_ID] = struct.pack("<3i", 1, 100, 250).ljust(self.GAME_ID, b"\0")
        self._previous_dir = self._set_dll_dir(dll_dir.as_posix() + "/")
        self._counter = 1
        self._game_id = 0
        # Trecho em andamento: pose inicial, pose final, instante inicial, duração.
        self._segment = (0.0,) * 6, (0.0,) * 6, time.perf_counter(), 0.03
        ctypes.windll.winmm.timeBeginPeriod(1)
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def status(self):
        return "Jogo conectado" if self._game_id else "Esperando o jogo"

    def send(self, pose, interval):
        """Leva a câmera do jogo até a pose no tempo de um quadro da webcam."""
        now = time.perf_counter()
        self._segment = self._position(now), tuple(pose), now, interval

    def close(self):
        self._running = False
        self._thread.join()
        self._write((0.0,) * 6)
        self._memory.close()
        self._set_dll_dir(self._previous_dir)
        ctypes.windll.winmm.timeEndPeriod(1)

    def _run(self):
        # O jogo desenha mais quadros por segundo do que a webcam captura. Sem os
        # pontos intermediários, a câmera do jogo andaria aos trancos.
        while self._running:
            self._write(self._position(time.perf_counter()))
            time.sleep(0.004)

    def _position(self, now):
        start, end, since, duration = self._segment
        done = min(1.0, (now - since) / duration)
        return tuple(a + (b - a) * done for a, b in zip(start, end))

    def _write(self, pose):
        yaw, pitch, roll, x, y, z = pose
        self._memory[self.POSE:self.POSE + 24] = struct.pack(
            "<6f", math.radians(-yaw), math.radians(-pitch), math.radians(roll),
            x * 10, y * 10, z * 10,
        )
        game_id, = struct.unpack_from("<i", self._memory, self.GAME_ID)
        if game_id != self._game_id:  # um jogo acabou de se identificar
            self._memory[self.KEY_TABLE:] = struct.pack("<8xi", game_id)
            self._game_id = game_id
        self._counter = (self._counter + 1) & 0xFFFFFFFF
        self._memory[:4] = struct.pack("<I", self._counter)

    def _set_dll_dir(self, path):
        """Troca a pasta da DLL no registro do usuário e devolve a anterior."""
        with winreg.CreateKeyEx(
            winreg.HKEY_CURRENT_USER, self.REGISTRY_KEY, access=winreg.KEY_READ | winreg.KEY_WRITE
        ) as key:
            try:
                previous, _ = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                previous = ""
            winreg.SetValueEx(key, "Path", 0, winreg.REG_SZ, path)
        return previous
