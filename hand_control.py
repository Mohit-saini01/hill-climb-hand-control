import cv2
import mediapipe as mp
from pynput.keyboard import Controller

# Initialize keyboard controller
keyboard = Controller()

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Open webcam
cap = cv2.VideoCapture(0)

# Tip landmark IDs: Thumb, Index, Middle, Ring, Pinky
tip_ids = [4, 8, 12, 16, 20]

print("Hand gesture control started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    gesture = "Idle"
    fingers = [0, 0, 0, 0, 0]  # default state

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Thumb logic (optional)
            if lm_list[tip_ids[0]][0] > lm_list[tip_ids[0] - 1][0]:
                fingers[0] = 1
            else:
                fingers[0] = 0

            # Other 4 fingers
            for i in range(1, 5):
                if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i] - 2][1]:
                    fingers[i] = 1
                else:
                    fingers[i] = 0

            print("Fingers up:", fingers)

            # Gesture logic (ignore thumb for more reliable recognition)
            if fingers[1:] == [0, 0, 0, 0]:
                keyboard.press('w')
                keyboard.release('s')
                gesture = "Accelerate"
            elif fingers[1:] == [1, 1, 1, 1]:
                keyboard.press('s')
                keyboard.release('w')
                gesture = "Brake"
            else:
                keyboard.release('w')
                keyboard.release('s')
                gesture = "Idle"

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Display gesture and finger status
    cv2.putText(frame, f"Gesture: {gesture}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)

    cv2.putText(frame, f"Fingers: {fingers}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam and close windows
cap.release()
cv2.destroyAllWindows()
