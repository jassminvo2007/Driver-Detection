# USAGE
# python drowsiness_detection.py --shape_predictor shape_predictor_68_face_landmarks.dat --alarm preview.mp3

import imutils
from imutils import face_utils
import argparse
import dlib
import cv2
import numpy as np
import datetime
from threading import Thread

from hammiu import calculate_EAR, sound_alarm, draw_contours
from hammiu import config
from remove_contours import remove_colored_contours  # <- filter xóa viền

# ================== HÀM TÍNH MAR ==================
def mouth_aspect_ratio(mouth):
    def dist(a, b):
        return np.linalg.norm(a - b)

    A = dist(mouth[13], mouth[19])
    B = dist(mouth[14], mouth[18])
    C = dist(mouth[15], mouth[17])
    D = dist(mouth[12], mouth[16]) + 1e-6

    return float((A + B + C) / (2.0 * D))


# ================== ARG PARSER ==================
parser = argparse.ArgumentParser()
parser.add_argument("-p", "--shape_predictor", required=True)
parser.add_argument("-a", "--alarm", required=True)
parser.add_argument("-w", "--webcam", type=int, default=0)
args = vars(parser.parse_args())

# ================== BIẾN TRẠNG THÁI ==================
total = 0
total_yawn = 0
alarm_on = False

YAWN_MAR_THRESHOLD = 0.60
YAWN_CONSEC_FRAMES = 15

history = []
MAX_HISTORY = 5

prev_drowsy = False
prev_yawn_flag = False

LOG_FILE = "history_log.txt"

def write_log(text):
    """Ghi sự kiện vào file .txt"""
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# ================== LANDMARKS ==================
(left_start, left_end)   = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(right_start, right_end) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
(mouth_start, mouth_end) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]

# ================== DLIB ==================
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(args["shape_predictor"])

video = cv2.VideoCapture(args["webcam"])

print("Nhấn Q để thoát...")

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=500)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    rects = detector(gray, 1)

    drowsy = False
    yawn_flag = False

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)

        # ===== EAR =====
        left_eye  = shape[left_start:left_end]
        right_eye = shape[right_start:right_end]

        left_EAR  = calculate_EAR(left_eye)
        right_EAR = calculate_EAR(right_eye)
        EAR = (left_EAR + right_EAR) / 2.0

        cv2.putText(frame, f"EAR: {EAR:.2f}", (300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 1)

        # VẼ VIỀN MẮT (code gốc)
        #draw_contours(frame, left_eye)
        #draw_contours(frame, right_eye)

        # ===== MAR =====
        mouth = shape[mouth_start:mouth_end]
        MAR = mouth_aspect_ratio(mouth)

        cv2.putText(frame, f"MAR: {MAR:.2f}", (300, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 1)

        # VẼ VIỀN MIỆNG (code gốc)
        #mouth_hull = cv2.convexHull(mouth)
        #cv2.drawContours(frame, [mouth_hull], -1, (0,255,255), 1)

        # ===== LOGIC MẮT NHẮM =====
        if EAR > config.EAR_THRESHOLD:
            total = 0
            cv2.putText(frame, "Eyes open", (2, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 1)
        else:
            total += 1

        # ===== LOGIC NGÁP =====
        if MAR > YAWN_MAR_THRESHOLD:
            total_yawn += 1
        else:
            total_yawn = 0

        if total_yawn > YAWN_CONSEC_FRAMES:
            yawn_flag = True
            cv2.putText(frame, "Yawn detected", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

        # ===== GỘP =====
        if total > config.EAR_CONSEC_FRAMES:
            drowsy = True

        if yawn_flag:
            drowsy = True

        # ===== CẢNH BÁO =====
        if drowsy:
            cv2.putText(frame, "Drowsiness detect", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            if not alarm_on:
                alarm_on = True
                t = Thread(target=sound_alarm, args=(args["alarm"],))
                t.daemon = True
                t.start()
        else:
            alarm_on = False

        # ===== GHI LỊCH SỬ (CHỈ 2 LOẠI) =====
        now = datetime.datetime.now().strftime("%H:%M:%S")

        # ---- Chỉ lưu YAWN ----
        if yawn_flag and not prev_yawn_flag:
            msg = f"{now} - Yawn detected"
            history.append(msg)
            write_log(msg)

        # ---- Chỉ lưu DROWSINESS ----
        if drowsy and not prev_drowsy:
            msg = f"{now} - Drowsiness detected"
            history.append(msg)
            write_log(msg)

        # Giữ lịch sử không quá dài
        if len(history) > 50:
            history = history[-50:]

        prev_yawn_flag = yawn_flag
        prev_drowsy = drowsy

        break  # xử lý 1 mặt

    # ===== HIỆN 5 SỰ KIỆN GẦN NHẤT =====
    h, w = frame.shape[:2]
    base_y = h - 20

    for i, msg in enumerate(reversed(history[-MAX_HISTORY:])):
        y = base_y - i * 20
        cv2.putText(frame, msg, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255,255,255), 1)

    # 🔥 XÓA VIỀN MẮT + MIỆNG SAU KHI VẼ
    frame = remove_colored_contours(frame)

    cv2.imshow("Output", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
