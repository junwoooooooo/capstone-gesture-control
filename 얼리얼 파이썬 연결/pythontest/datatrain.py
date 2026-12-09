import cv2
import mediapipe as mp
import numpy as np
import csv
import time

# MediaPipe hands 모델 설정
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 웹캠 캡처 시작
cap = cv2.VideoCapture(0)

# 현재 수집할 제스처 설정
current_gesture = 'nervous'  # 수집할 제스처 이름
gesture_id = 7               # 'thumbs_up'의 인덱스

# 데이터 저장 파일 열기 (추가 모드)
with open('data/gesture_train.csv', 'a', newline='') as f:
    writer = csv.writer(f)
    
    print(f"데이터 수집을 시작합니다. '{current_gesture}' 제스처를 100번 인식하세요.")
    collected = 0
    required = 100  # 수집할 데이터 수

    while collected < required:
        ret, img = cap.read()
        if not ret:
            continue

        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(img_rgb)
        img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        if result.multi_hand_landmarks:
            for res in result.multi_hand_landmarks:
                joint = np.zeros((21, 3))
                for j, lm in enumerate(res.landmark):
                    joint[j] = [lm.x, lm.y, lm.z]

                # 각도 계산
                v1 = joint[[0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19],:]
                v2 = joint[[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],:]
                v = v2 - v1
                v = v / np.linalg.norm(v, axis=1)[:, np.newaxis]

                angle = np.arccos(np.einsum('nt,nt->n',
                    v[[0,1,2,4,5,6,8,9,10,12,13,14,16,17,18],:], 
                    v[[1,2,3,5,6,7,9,10,11,13,14,15,17,18,19],:]))
                angle = np.degrees(angle)

                # 데이터 저장
                data = list(angle) + [gesture_id]
                writer.writerow(data)
                collected += 1
                print(f"수집된 데이터 수: {collected}/{required}")
                
                # 시각화
                mp_drawing.draw_landmarks(img, res, mp_hands.HAND_CONNECTIONS)
        
        # 현재 수집 상태 표시
        cv2.putText(img, f'Collecting: {current_gesture} ({collected}/{required})', 
                    org=(50, 50), 
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                    fontScale=1, color=(0, 255, 0), thickness=2)
        
        cv2.imshow('Collect Gesture Data', img)
        if cv2.waitKey(1) == ord('q'):
            break

    print("데이터 수집이 완료되었습니다.")

cap.release()
cv2.destroyAllWindows()
