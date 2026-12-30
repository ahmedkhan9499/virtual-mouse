import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    MODEL = hf_hub_download(
        repo_id="litert-community/MediaPipe-HandLandmarker-Full",
        filename="hand_landmarker.task",
    )

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

pyautogui.PAUSE = 0
screen_w, screen_h = pyautogui.size()
mouse_x, mouse_y = pyautogui.position()
last_gesture = None
paused = False
message, message_until = "", 0.0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Camera not found. Close other camera apps and try again.")
start = time.monotonic()


def write(frame, text, y, color=(255, 255, 255)):
    """Draw readable text: black outline first, then colour."""
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(frame, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # HCI: natural mapping (mirror view)
        h, w, _ = frame.shape
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(
            image, int((time.monotonic() - start) * 1000))

        left, top, right, bottom = 100, 80, w - 100, h - 120
        cv2.rectangle(frame, (left, top), (right, bottom), (255, 255, 255), 2)
        status, color = "No hand - show your hand", (0, 0, 255)

        if paused:
            status, color = "PAUSED - press p to resume", (0, 200, 255)
            last_gesture = None
        elif result.hand_landmarks:
            hand = result.hand_landmarks[0]
            tip = {i: (hand[i].x * w, hand[i].y * h) for i in (4, 8, 12, 16)}
            status, color = "Hand detected", (0, 255, 0)

            tx = np.interp(tip[8][0], [left, right], [5, screen_w - 5])
            ty = np.interp(tip[8][1], [top, bottom], [5, screen_h - 5])
            mouse_x += (tx - mouse_x) * 0.3  # HCI: smooth, less shaking
            mouse_y += (ty - mouse_y) * 0.3
            pyautogui.moveTo(mouse_x, mouse_y)

            gesture = None
            if math.dist(tip[4], tip[12]) < 35:
                gesture = "left"
            elif math.dist(tip[4], tip[16]) < 35:
                gesture = "right"

            # HCI: error prevention (one pinch = one click)
            if gesture and gesture != last_gesture:
                pyautogui.click(button=gesture)
                message = gesture.upper() + " CLICK"  # HCI: feedback
                message_until = time.monotonic() + 1
            last_gesture = gesture

            for x, y in tip.values():
                cv2.circle(frame, (int(x), int(y)), 9, (0, 255, 120), -1)
        else:
            last_gesture = None

        write(frame, status, 30, color)  # HCI: visibility of system status
        if time.monotonic() < message_until:
            write(frame, message, 60, (0, 255, 255))
        # HCI: recognition rather than recall (help always on screen)
        write(frame, "Index: move | Thumb+Middle: left click", h - 70)
        write(frame, "Thumb+Ring: right click", h - 45)
        write(frame, "p: pause | q: quit", h - 20)  # HCI: user control

        cv2.imshow("Virtual Mouse", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("p"):
            paused = not paused
        elif key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
