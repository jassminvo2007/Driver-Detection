import cv2
import numpy as np

def remove_colored_contours(frame):
    """
    Xóa các viền màu xanh lá (0,255,0) và màu vàng (0,255,255)
    khỏi frame. Làm việc trực tiếp trên BGR cho chắc.
    """

    img = frame.copy()

    # ---------- MASK MÀU XANH LÁ (viền mắt) ----------
    # BGR ~ (0, 255, 0)
    lower_green = np.array([0, 140, 0], dtype=np.uint8)
    upper_green = np.array([120, 255, 120], dtype=np.uint8)
    mask_green = cv2.inRange(img, lower_green, upper_green)

    # ---------- MASK MÀU VÀNG (viền miệng) ----------
    # BGR ~ (0, 255, 255)
    lower_yellow = np.array([0, 140, 140], dtype=np.uint8)
    upper_yellow = np.array([120, 255, 255], dtype=np.uint8)
    mask_yellow = cv2.inRange(img, lower_yellow, upper_yellow)

    # Gộp 2 mask
    mask = cv2.bitwise_or(mask_green, mask_yellow)

    # Nở mask ra chút để che hết viền mỏng
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # Làm mờ ảnh
    blurred = cv2.medianBlur(img, 7)

    # Thay những pixel thuộc mask bằng pixel đã làm mờ
    img[mask > 0] = blurred[mask > 0]

    return img
