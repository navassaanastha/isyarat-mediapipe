import cv2
import mediapipe as mp
import math

# MediaPipe
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

# Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Webcam tidak dapat dibuka")
    exit()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    jumlah_jari = 0
    gesture = "-"

    if result.multi_hand_landmarks:

        hand_landmarks = result.multi_hand_landmarks[0]

        lm_list = []

        for idx, lm in enumerate(hand_landmarks.landmark):
            cx = int(lm.x * w)
            cy = int(lm.y * h)
            lm_list.append((idx, cx, cy))

        # ======================
        # DETEKSI JARI
        # ======================

        fingers = []

        is_right_hand = lm_list[4][1] < lm_list[17][1]

        # Ibu jari
        if is_right_hand:
            fingers.append(
                1 if lm_list[4][1] < lm_list[3][1] else 0
            )
        else:
            fingers.append(
                1 if lm_list[4][1] > lm_list[3][1] else 0
            )

        # Empat jari lain
        tip_ids = [8, 12, 16, 20]

        for tip in tip_ids:
            if lm_list[tip][2] < lm_list[tip - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        jumlah_jari = fingers.count(1)

        # ======================
        # DETEKSI GESTURE
        # ======================

        # Vektor ibu jari
        dx = lm_list[4][1] - lm_list[2][1]
        dy = lm_list[4][2] - lm_list[2][2]

        # Jarak ibu jari dan telunjuk
        jarak_ok = math.hypot(
            lm_list[8][1] - lm_list[4][1],
            lm_list[8][2] - lm_list[4][2]
        )

        # 👌 OK
        if jarak_ok < 35:
            gesture = "OK"

        # ✌️ DUA
        elif fingers == [0, 1, 1, 0, 0]:
            gesture = "DUA"

        # 👍 YA
        elif (
            dy < -50 and
            fingers[1] == 0 and
            fingers[2] == 0 and
            fingers[3] == 0 and
            fingers[4] == 0
        ):
            gesture = "YA"

        # 👎 TIDAK
        elif (
            dy > 50 and
            fingers[1] == 0 and
            fingers[2] == 0 and
            fingers[3] == 0 and
            fingers[4] == 0
        ):
            gesture = "TIDAK"

        # Gambar landmark
        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Titik ibu jari
        cv2.circle(
            frame,
            (lm_list[4][1], lm_list[4][2]),
            8,
            (255, 0, 0),
            -1
        )

        # Titik telunjuk
        cv2.circle(
            frame,
            (lm_list[8][1], lm_list[8][2]),
            8,
            (0, 255, 0),
            -1
        )

        # Debug nilai dy
        cv2.putText(
            frame,
            f"dy={dy}",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

    # ======================
    # TAMPILKAN HASIL
    # ======================

    cv2.putText(
        frame,
        f"Jumlah Jari: {jumlah_jari}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Gesture: {gesture}",
        (30, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("Bahasa Isyarat Sederhana", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()