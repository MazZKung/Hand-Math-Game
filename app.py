from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import random
import json
import time

app = Flask(__name__)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.6
)

camera = None

# ====== Game State ======
game_state = {
    "num1": 0,
    "num2": 0,
    "operator": "+",
    "answer": 0,
    "score": 0,
    "total": 0,
    "result_text": "",
    "result_color": (255, 255, 255),
    "answered": False,
    "last_answer_time": 0,
    "current_fingers": 0,
    "stable_fingers": 0,
    "stable_count": 0,
    "cooldown": False,
    "cooldown_start": 0,
    "question_start": 0,
}

QUESTION_SEC = 10    # นับถอยหลังกี่วินาทีก่อนรับคำตอบ
COOLDOWN_SEC = 2.5   # รอกี่วินาทีก่อนขึ้นโจทย์ใหม่


def generate_question():
    """สุ่มโจทย์บวก/ลบ ให้คำตอบอยู่ใน 0-10"""
    operator = random.choice(["+", "-"])
    if operator == "+":
        num1 = random.randint(0, 10)
        num2 = random.randint(0, 10 - num1)
        answer = num1 + num2
    else:
        num1 = random.randint(0, 10)
        num2 = random.randint(0, num1)
        answer = num1 - num2

    game_state["num1"] = num1
    game_state["num2"] = num2
    game_state["operator"] = operator
    game_state["answer"] = answer
    game_state["answered"] = False
    game_state["result_text"] = ""
    game_state["stable_fingers"] = -1
    game_state["stable_count"] = 0
    game_state["current_fingers"] = -1
    game_state["question_start"] = time.time()


# ====== นับนิ้ว (ปรับปรุง) ======
def count_fingers(hand_landmarks, hand_label):
    fingers = 0
    lm = hand_landmarks.landmark

    # --- นิ้วหัวแม่มือ ---
    # ใช้แกน x เปรียบเทียบกับข้อมือ (landmark 0) และข้อปลาย (landmark 3)
    wrist_x = lm[0].x
    thumb_tip_x = lm[4].x
    thumb_ip_x = lm[3].x

    # กำหนดว่ามือหันซ้ายหรือขวาโดยเทียบกับข้อมือ
    # mediapipe label: "Right" = มือขวาของคน (ในภาพที่ flip แล้ว = ซ้ายของภาพ)
    if hand_label == "Right":
        if thumb_tip_x > thumb_ip_x:
            fingers += 1
    else:
        if thumb_tip_x < thumb_ip_x:
            fingers += 1

    # --- 4 นิ้วที่เหลือ ---
    # tip landmarks: 8, 12, 16, 20 | pip landmarks: 6, 10, 14, 18
    tips_pips = [(8, 6), (12, 10), (16, 14), (20, 18)]
    for tip, pip in tips_pips:
        # นิ้วตั้ง = tip อยู่สูงกว่า (y น้อยกว่า) pip
        if lm[tip].y < lm[pip].y:
            fingers += 1

    return fingers


# ====== Video Stream ======
def generate_frames():
    global camera
    camera = cv2.VideoCapture(0)
    generate_question()

    finger_history = []  # rolling buffer (ใช้ smooth display เท่านั้น)

    while True:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        now = time.time()
        total_fingers = 0

        # ---- ประมวลผลมือ ----
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                hand_label = results.multi_handedness[idx].classification[0].label

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                fingers = count_fingers(hand_landmarks, hand_label)
                total_fingers += fingers

        game_state["current_fingers"] = total_fingers

        # ---- Cooldown (หลังตอบแล้ว) ----
        if game_state["cooldown"]:
            if now - game_state["cooldown_start"] >= COOLDOWN_SEC:
                game_state["cooldown"] = False
                generate_question()

        # ---- นับถอยหลัง 10 วินาที ----
        elapsed = now - game_state["question_start"]
        remaining_q = max(0.0, QUESTION_SEC - elapsed)

        # ---- ตรวจคำตอบเมื่อหมดเวลา ----
        if (not game_state["answered"]
                and not game_state["cooldown"]
                and elapsed >= QUESTION_SEC):

            answer_given = total_fingers if results.multi_hand_landmarks else -1

            if answer_given == game_state["answer"]:
                game_state["result_text"] = f"CORRECT!  {answer_given} = {game_state['answer']}"
                game_state["result_color"] = (0, 220, 80)
                game_state["score"] += 1
            elif answer_given == -1:
                game_state["result_text"] = f"TIMEOUT!  No hand detected"
                game_state["result_color"] = (0, 150, 255)
            else:
                game_state["result_text"] = f"WRONG!  You: {answer_given}  Ans: {game_state['answer']}"
                game_state["result_color"] = (0, 60, 220)

            game_state["total"] += 1
            game_state["answered"] = True
            game_state["cooldown"] = True
            game_state["cooldown_start"] = now

        # ======= วาด UI บน frame =======

        # พื้นหลังโปร่งใสด้านบน
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 130), (20, 20, 40), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # โจทย์
        question_text = f"{game_state['num1']} {game_state['operator']} {game_state['num2']} = ?"
        cv2.putText(frame, question_text,
                    (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.6,
                    (255, 230, 80), 3)

        # คะแนน
        score_text = f"Score: {game_state['score']}/{game_state['total']}"
        cv2.putText(frame, score_text,
                    (w - 280, 50), cv2.FONT_HERSHEY_DUPLEX, 1.0,
                    (180, 240, 255), 2)

        # นิ้วปัจจุบัน
        finger_display = str(total_fingers) if results.multi_hand_landmarks else "-"
        cv2.putText(frame, f"Fingers: {finger_display}",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                    (200, 200, 255), 2)

        # ---- นับถอยหลัง ----
        if not game_state["answered"] and not game_state["cooldown"]:
            # แถบ progress
            bar_w = w - 40
            filled = int(bar_w * (remaining_q / QUESTION_SEC))
            bar_color = (0, 200, 80) if remaining_q > 4 else (0, 140, 255) if remaining_q > 2 else (0, 50, 220)
            cv2.rectangle(frame, (20, h - 25), (20 + bar_w, h - 10), (50, 50, 70), -1)
            cv2.rectangle(frame, (20, h - 25), (20 + filled, h - 10), bar_color, -1)
            # ตัวเลข
            cv2.putText(frame, f"{remaining_q:.1f}s",
                        (w // 2 - 35, h - 30), cv2.FONT_HERSHEY_DUPLEX, 1.1,
                        bar_color, 2)

        # ผลลัพธ์
        if game_state["result_text"]:
            result_overlay = frame.copy()
            cv2.rectangle(result_overlay, (0, h - 80), (w, h), (20, 20, 40), -1)
            cv2.addWeighted(result_overlay, 0.7, frame, 0.3, 0, frame)
            cv2.putText(frame, game_state["result_text"],
                        (20, h - 30), cv2.FONT_HERSHEY_DUPLEX, 0.9,
                        game_state["result_color"], 2)

            # นับถอยหลัง cooldown
            cd_remain = COOLDOWN_SEC - (now - game_state["cooldown_start"])
            if cd_remain > 0:
                cv2.putText(frame, f"Next in {cd_remain:.1f}s",
                            (w - 220, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (200, 200, 200), 1)

        # แนะนำ
        if not results.multi_hand_landmarks and not game_state["cooldown"]:
            cv2.putText(frame, "ยกมือขึ้นมาในกล้อง",
                        (w // 2 - 160, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (120, 200, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

    camera.release()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/state')
def state():
    now = time.time()
    elapsed = now - game_state["question_start"]
    remaining = max(0.0, QUESTION_SEC - elapsed) if not game_state["answered"] and not game_state["cooldown"] else 0.0
    return jsonify({
        "score": game_state["score"],
        "total": game_state["total"],
        "question": f"{game_state['num1']} {game_state['operator']} {game_state['num2']} = ?",
        "result": game_state["result_text"],
        "remaining": round(remaining, 1),
    })


@app.route('/new_question')
def new_question():
    generate_question()
    game_state["cooldown"] = False
    return jsonify({"status": "ok"})


@app.route('/reset_score')
def reset_score():
    game_state["score"] = 0
    game_state["total"] = 0
    generate_question()
    game_state["cooldown"] = False
    return jsonify({"status": "ok"})


@app.route('/stop')
def stop():
    global camera
    if camera:
        camera.release()
        camera = None
    return "Stopped"


if __name__ == '__main__':
    app.run(debug=True)