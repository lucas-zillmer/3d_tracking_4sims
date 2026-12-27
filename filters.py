"""Transforma a pose da cabeça no movimento da câmera do jogo."""

import math

HOLD_SECONDS = 2.0    # segura a última posição por esse tempo quando o rosto some
RETURN_SECONDS = 0.5  # depois disso, ritmo da volta suave ao centro
BLEND_SECONDS = 0.3   # tempo para alcançar a cabeça quando o rosto reaparece


class OneEuro:
    """Filtro One Euro (Casiez, Roussel e Vogel, 2012).

    Suaviza muito com a cabeça parada e quase nada em movimento rápido. Assim
    tira o tremor sem atrasar as viradas.
    """

    def __init__(self, min_cutoff, beta):
        self._min_cutoff = min_cutoff  # Hz com a cabeça parada: menor = mais suave
        self._beta = beta              # quanto a velocidade libera o filtro
        self._value = None
        self._speed = 0.0

    def __call__(self, value, dt):
        if self._value is None:
            self._value = value
        speed = (value - self._value) / dt
        self._speed += _alpha(1.0, dt) * (speed - self._speed)
        cutoff = self._min_cutoff + self._beta * abs(self._speed)
        self._value += _alpha(cutoff, dt) * (value - self._value)
        return self._value


def _alpha(cutoff, dt):
    return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))


def soft_center(angle, width):
    """Zona morta sem degrau: quase zero perto do centro, normal longe dele."""
    return angle * angle * angle / (angle * angle + width * width) if width else angle


class View:
    """Câmera do jogo: suaviza, aplica o ganho de cada eixo e trata a perda do rosto."""

    def __init__(self, gains, smoothing, dead_zone):
        self._gains = gains
        self._dead_zone = dead_zone
        self._smoothing = smoothing
        self._filters = self._new_filters()
        self._lost = HOLD_SECONDS
        self._blend = 0.0
        self.pose = [0.0] * 6

    def update(self, head, dt):
        """Recebe a pose da cabeça (ou None sem rosto) e devolve a pose da câmera."""
        if head is None:
            self._lost += dt
            if self._lost > HOLD_SECONDS:
                keep = math.exp(-dt / RETURN_SECONDS)
                self.pose = [value * keep for value in self.pose]
            return self.pose

        if self._lost:
            self._blend = max(0.0, 1.0 - self._lost / BLEND_SECONDS)
            self._filters = self._new_filters()
            self._lost = 0.0
        self._blend = min(1.0, self._blend + dt / BLEND_SECONDS)

        pose = []
        for axis, value in enumerate(head):
            if self._filters:
                value = self._filters[axis](value, dt)
            if axis < 3:
                value = soft_center(value, self._dead_zone)
            target = value * self._gains[axis]
            pose.append(self.pose[axis] + self._blend * (target - self.pose[axis]))
        self.pose = pose
        return pose

    def _new_filters(self):
        if not self._smoothing:
            return None
        # Suavização 5 dá 0,8 Hz com a cabeça parada e uns 25 ms de atraso nas viradas.
        min_cutoff = 4.0 * 0.72 ** self._smoothing
        beta = 0.2 * 0.76 ** self._smoothing
        return [OneEuro(min_cutoff, beta) for _ in range(6)]
