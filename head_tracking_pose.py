import os
import socket
import struct
import time

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options as mp_base_options
from mediapipe.tasks.python.vision.core import image as mp_image

UDP_IP = os.environ.get("UDP_IP", "127.0.0.1")
UDP_PORT = int(os.environ.get("UDP_PORT", "4242"))
SEND_ZERO_TRANSLATION = os.environ.get("SEND_ZERO_TRANSLATION", "0").lower() in ("1", "true", "yes")
MODEL_PATH = os.environ.get("MEDIAPIPE_FACE_LANDMARKER_MODEL", "face_landmarker_v2_with_blendshapes.task")

# Quais eixos devem ser sempre enviados como 0.0 (nulo), independente do
# valor calculado. Controlável por variável de ambiente, ex:
#   NULL_AXES=x,y,z,pitch,roll python head_tracking_udp.py
_default_null_axes = "x,y,z,pitch,roll"
NULL_AXES = {
    axis.strip().lower()
    for axis in os.environ.get("NULL_AXES", _default_null_axes).split(",")
    if axis.strip()
}

_udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def send_pose_udp(
    x: float,
    y: float,
    z: float,
    yaw: float,
    pitch: float | None,
    roll: float | None,
) -> None:
    # Zera os eixos marcados em NULL_AXES antes de empacotar o pacote.
    if "x" in NULL_AXES:
        x = 0.0
    if "y" in NULL_AXES:
        y = 0.0
    if "z" in NULL_AXES:
        z = 0.0
    if "yaw" in NULL_AXES:
        yaw = 0.0
    if "pitch" in NULL_AXES:
        pitch = 0.0
    if "roll" in NULL_AXES:
        roll = 0.0

    pitch = 0.0 if pitch is None else pitch
    roll = 0.0 if roll is None else roll
    packet = struct.pack('<6d', x, y, z, yaw, pitch, roll)
    _udp_socket.sendto(packet, (UDP_IP, UDP_PORT))


class Kalman1D:
    def __init__(self, q: float = 0.01, r: float = 1.0, p: float = 1.0, x: float = 0.0):
        self.q = float(q)
        self.r = float(r)
        self.p = float(p)
        self.x = float(x)
        self.initialized = False

    def update(self, measurement: float) -> float:
        if not self.initialized:
            self.x = float(measurement)
            self.p = 1.0
            self.initialized = True
            return self.x

        self.p += self.q
        k = self.p / (self.p + self.r)
        self.x += k * (measurement - self.x)
        self.p *= (1 - k)
        return self.x


def find_first_working_camera(max_index: int = 6) -> int:
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, frame = cap.read()
            cap.release()
            if ok and frame is not None:
                return index
        else:
            cap.release()
    return 0


MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -63.6, -12.5),
    (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0),
    (-28.9, -28.9, -24.1),
    (28.9, -28.9, -24.1),
], dtype=np.float64)

LANDMARK_IDS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_outer": 33,
    "right_eye_outer": 263,
    "left_mouth": 61,
    "right_mouth": 291,
}


def get_camera_matrix(frame_w: int, frame_h: int) -> np.ndarray:
    focal_length = float(frame_w)
    center = (frame_w / 2.0, frame_h / 2.0)
    return np.array([
        [focal_length, 0.0, center[0]],
        [0.0, focal_length, center[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def rotation_vector_to_euler(rotation_vector: np.ndarray):
    rmat, _ = cv2.Rodrigues(rotation_vector)
    sy = np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = np.arctan2(rmat[2, 1], rmat[2, 2])
        yaw = np.arctan2(-rmat[2, 0], sy)
        roll = np.arctan2(rmat[1, 0], rmat[0, 0])
    else:
        pitch = np.arctan2(-rmat[1, 2], rmat[1, 1])
        yaw = np.arctan2(-rmat[2, 0], sy)
        roll = 0.0

    return np.degrees(pitch), np.degrees(yaw), np.degrees(roll)


def extract_image_points(landmarks, w: int, h: int) -> np.ndarray:
    return np.array(
        [
            (landmarks[LANDMARK_IDS[key]].x * w, landmarks[LANDMARK_IDS[key]].y * h)
            for key in (
                "nose_tip",
                "chin",
                "left_eye_outer",
                "right_eye_outer",
                "left_mouth",
                "right_mouth",
            )
        ],
        dtype=np.float64,
    )


def try_open_camera(index: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        try:
            cap = cv2.VideoCapture(index, backend)
        except TypeError:
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
    return None


def create_face_landmarker(model_path: str):
    options = vision.FaceLandmarkerOptions(
        base_options=mp_base_options.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return vision.FaceLandmarker.create_from_options(options)


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        return

    camera_index = find_first_working_camera()
    cap = try_open_camera(camera_index)
    if cap is None or not cap.isOpened():
        print("Could not open a camera.")
        return

    with create_face_landmarker(MODEL_PATH) as face_landmarker:
        camera_matrix = None
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        offset = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        kalman_q = 0.01
        kalman_r = 1.0
        kalman = {
            "pitch": Kalman1D(q=kalman_q, r=kalman_r),
            "yaw": Kalman1D(q=kalman_q, r=kalman_r),
            "roll": Kalman1D(q=kalman_q, r=kalman_r),
        }
        dead_zone = {"pitch": 0.5, "yaw": 0.5, "roll": 0.5}
        last_output = {"pitch": None, "yaw": None, "roll": None}
        pre_filter_pose = {"pitch": None, "yaw": None, "roll": None}

        timestamp_ms = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            h, w = frame.shape[:2]
            if camera_matrix is None:
                camera_matrix = get_camera_matrix(w, h)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp_image.Image(mp_image.ImageFormat.SRGB, rgb)
            results = face_landmarker.detect_for_video(mp_img, timestamp_ms)
            timestamp_ms += 33

            send_x = 0.0
            send_y = 0.0
            send_z = 0.0
            send_yaw = 0.0
            send_pitch = 0.0
            send_roll = 0.0

            if results.face_landmarks:
                landmarks = results.face_landmarks[0]
                image_points = extract_image_points(landmarks, w, h)
                success, rotation_vector, translation_vector = cv2.solvePnP(
                    MODEL_POINTS_3D,
                    image_points,
                    camera_matrix,
                    dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )

                if success:
                    pitch, yaw, roll = rotation_vector_to_euler(rotation_vector)
                    pre_filter_pose["pitch"] = pitch
                    pre_filter_pose["yaw"] = yaw
                    pre_filter_pose["roll"] = roll

                    pitch -= offset["pitch"]
                    yaw -= offset["yaw"]
                    roll -= offset["roll"]

                    pitch = kalman["pitch"].update(pitch)
                    yaw = kalman["yaw"].update(yaw)
                    roll = kalman["roll"].update(roll)

                    for name, value in (("pitch", pitch), ("yaw", yaw), ("roll", roll)):
                        if last_output[name] is None or abs(value - last_output[name]) > dead_zone[name]:
                            last_output[name] = value

                    display_pitch = last_output["pitch"]
                    display_yaw = last_output["yaw"]
                    display_roll = last_output["roll"]

                    if SEND_ZERO_TRANSLATION:
                        send_x = send_y = send_z = 0.0
                    else:
                        send_x = float(translation_vector[0])
                        send_y = float(translation_vector[1])
                        send_z = float(translation_vector[2])

                    send_yaw = display_yaw if display_yaw is not None else 0.0
                    send_pitch = display_pitch if display_pitch is not None else 0.0
                    send_roll = display_roll if display_roll is not None else 0.0

                    for px, py in image_points:
                        cv2.circle(frame, (int(px), int(py)), 3, (0, 255, 0), -1)

                    pitch_text = f"{display_pitch:6.1f}" if display_pitch is not None else "   N/A"
                    yaw_text = f"{display_yaw:6.1f}" if display_yaw is not None else "   N/A"
                    roll_text = f"{display_roll:6.1f}" if display_roll is not None else "   N/A"

                    cv2.putText(
                        frame,
                        f"Pitch: {pitch_text}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Yaw:   {yaw_text}",
                        (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"Roll:  {roll_text}",
                        (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )
                else:
                    last_output = {"pitch": None, "yaw": None, "roll": None}
                    cv2.putText(
                        frame,
                        "Rosto nao detectado",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
            else:
                last_output = {"pitch": None, "yaw": None, "roll": None}
                cv2.putText(
                    frame,
                    "Rosto nao detectado",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            send_pose_udp(send_x, send_y, send_z, send_yaw, send_pitch, send_roll)

            cv2.imshow("Head Tracking", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

            if key == ord('c') and pre_filter_pose["pitch"] is not None:
                offset["pitch"] = pre_filter_pose["pitch"]
                offset["yaw"] = pre_filter_pose["yaw"]
                offset["roll"] = pre_filter_pose["roll"]
                camera_matrix = None
                kalman = {
                    "pitch": Kalman1D(q=kalman_q, r=kalman_r),
                    "yaw": Kalman1D(q=kalman_q, r=kalman_r),
                    "roll": Kalman1D(q=kalman_q, r=kalman_r),
                }
                last_output = {"pitch": None, "yaw": None, "roll": None}

            try:
                if cv2.getWindowProperty("Head Tracking", cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                pass

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()