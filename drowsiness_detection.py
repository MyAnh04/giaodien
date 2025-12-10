# drowsiness_detection.py
import imutils
from imutils import face_utils
import dlib
import cv2
from hammiu import calculate_EAR, draw_contours, config
from threading import Thread
import numpy as np
import datetime
import pygame
import os

# ================== HÀM TÍNH MAR ==================
def mouth_aspect_ratio(mouth):
    def dist(a, b):
        return np.linalg.norm(a - b)
    A = dist(mouth[13], mouth[19])
    B = dist(mouth[14], mouth[18])
    C = dist(mouth[15], mouth[17])
    D = dist(mouth[12], mouth[16]) + 1e-6
    return float((A + B + C) / (2.0 * D))

# ================== BIẾN TRẠNG THÁI ==================
total = 0
total_yawn = 0
on_alarm = False  # cờ âm thanh đang phát

YAWN_MAR_THRESHOLD = 0.60
YAWN_CONSEC_FRAMES = 15

history = []
MAX_HISTORY = 5

prev_drowsy = False
prev_yawn_flag = False

LOG_FILE = "history_log.txt"

def write_log(text):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")

# ================== LANDMARKS ==================
(left_start, left_end)   = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mouth_start, mouth_end) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# ================== DLIB ==================
detector = dlib.get_frontal_face_detector()
predictor = None

# ================== HÀM PHÁT MP3 ==================
def sound_alarm(alarm_path=None):
    global on_alarm
    if on_alarm:
        return
    if alarm_path is None:
        alarm_path = os.path.join(os.path.dirname(__file__), "preview.mp3")
    if not os.path.exists(alarm_path):
        print(f"File âm thanh {alarm_path} không tồn tại")
        return

    def play_sound():
        global on_alarm
        on_alarm = True
        pygame.mixer.init()
        pygame.mixer.music.load(alarm_path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            pygame.time.Clock().tick(10)
        on_alarm = False

    Thread(target=play_sound, daemon=True).start()

# ================== HÀM KHỞI TẠO PREDICTOR ==================
def init_predictor(predictor_path):
    global predictor
    predictor = dlib.shape_predictor(predictor_path)

# ================== HÀM XỬ LÝ FRAME ==================
def process_frame(frame, alarm_func):
    global total, total_yawn, on_alarm, prev_drowsy, prev_yawn_flag, history

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray, 1)

    drowsy = False
    yawn_flag = False
    EAR_val = 0
    MAR_val = 0

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        left_eye  = shape[left_start:left_end]
        right_eye = shape[right_start:right_end]

        left_EAR  = calculate_EAR(left_eye)
        right_EAR = calculate_EAR(right_eye)
        EAR_val = (left_EAR + right_EAR) / 2.0

        draw_contours(frame, left_eye)
        draw_contours(frame, right_eye)

        mouth = shape[mouth_start:mouth_end]
        MAR_val = mouth_aspect_ratio(mouth)
        mouth_hull = cv2.convexHull(mouth)
        cv2.drawContours(frame, [mouth_hull], -1, (0,255,255), 1)

        if EAR_val > config.EAR_THRESHOLD:
            total = 0
            cv2.putText(frame, "Eyes open", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 1)
        else:
            total += 1

        if MAR_val > YAWN_MAR_THRESHOLD:
            total_yawn += 1
        else:
            total_yawn = 0

        if total_yawn > YAWN_CONSEC_FRAMES:
            yawn_flag = True
            cv2.putText(frame, "Yawn detected", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        if total > config.EAR_CONSEC_FRAMES or yawn_flag:
            drowsy = True

        if drowsy or yawn_flag:
            alarm_func()

        now = datetime.datetime.now().strftime("%H:%M:%S")
        if yawn_flag and not prev_yawn_flag:
            msg = f"{now} - Yawn detected"
            history.append(msg)
            write_log(msg)
        if drowsy and not prev_drowsy:
            msg = f"{now} - Drowsiness detected"
            history.append(msg)
            write_log(msg)

        prev_yawn_flag = yawn_flag
        prev_drowsy = drowsy

        break

    h, w = frame.shape[:2]
    base_y = h - 20
    for i, msg in enumerate(reversed(history[-MAX_HISTORY:])):
        y = base_y - i * 20
        cv2.putText(frame, msg, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255,255,255), 1)

    return frame, EAR_val, MAR_val, drowsy, yawn_flag
