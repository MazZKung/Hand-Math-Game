import cv2
import mediapipe as mp

# เรียกใช้งาน MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# เปิดกล้อง
cap = cv2.VideoCapture(0)

# ตั้งค่าการตรวจจับมือ
with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:
        ret, frame = cap.read()

        if not ret:
            print("ไม่สามารถเปิดกล้องได้")
            break

        # แปลงภาพจาก BGR → RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ประมวลผลภาพ
        result = hands.process(rgb_frame)

        # ถ้ามีการตรวจจับมือ
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:

                # วาดจุดและเส้น
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # แสดงผล
        cv2.imshow("Hand Detection", frame)

        # กด q เพื่อออก
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()