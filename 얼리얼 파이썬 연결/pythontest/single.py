import cv2
import mediapipe as mp
import numpy as np
from pythonosc import udp_client  # OSC 라이브러리 추가

max_num_hands = 1
gesture = {
    0:'fist', 1:'one', 2:'two', 3:'three', 4:'four', 5:'five',
    6:'six', 7:'rock', 8:'spiderman', 9:'yeah', 10:'ok',
}
rps_gesture = {0:'rock', 5:'paper', 9:'scissors'}

# MediaPipe hands model
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=max_num_hands,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Gesture recognition model
file = np.genfromtxt('data/gesture_train.csv', delimiter=',')
angle = file[:,:-1].astype(np.float32)
label = file[:, -1].astype(np.float32)
knn = cv2.ml.KNearest_create()
knn.train(angle, cv2.ml.ROW_SAMPLE, label)

# OSC 클라이언트 설정
ip = "192.168.219.103"  # 언리얼 엔진의 IP 주소
port = 8001  # 언리얼 엔진에서 수신하는 포트 번호
client = udp_client.SimpleUDPClient(ip, port)

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, img = cap.read()
    if not ret:
        continue

    img = cv2.flip(img, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = hands.process(img)

    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    if result.multi_hand_landmarks is not None:
        for res in result.multi_hand_landmarks:
            joint = np.zeros((21, 3))
            for j, lm in enumerate(res.landmark):
                joint[j] = [lm.x, lm.y, lm.z]

            # 각도 계산
            v1 = joint[[0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15,0,17,18,19],:]  # 부모 노드
            v2 = joint[[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],:]  # 자식 노드
            v = v2 - v1  # [20,3]
            v = v / np.linalg.norm(v, axis=1)[:, np.newaxis]  # 정규화

            angle = np.arccos(np.einsum('nt,nt->n',
                v[[0,1,2,4,5,6,8,9,10,12,13,14,16,17,18],:], 
                v[[1,2,3,5,6,7,9,10,11,13,14,15,17,18,19],:]))  # [15,]
            angle = np.degrees(angle)  # 라디안을 도로 변환

            # 제스처 인식
            data = np.array([angle], dtype=np.float32)
            ret, results, neighbours, dist = knn.findNearest(data, 3)
            idx = int(results[0][0])

            # 결과 표시 및 OSC 메시지 전송
            if idx in rps_gesture.keys():
                gesture_name = rps_gesture[idx].upper()
                cv2.putText(img, text=gesture_name, org=(int(res.landmark[0].x * img.shape[1]), 
                            int(res.landmark[0].y * img.shape[0] + 20)), fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                            fontScale=1, color=(255, 255, 255), thickness=2)
                
                # 언리얼 엔진으로 숫자 전송
                client.send_message("/test", idx)  # OSC 주소와 전송할 값
                
            # 다른 제스처를 보내고 싶을 때
            # else:
            #     gesture_name = gesture[idx].upper()
            #     cv2.putText(img, text=gesture_name, org=(int(res.landmark[0].x * img.shape[1]), 
            #                 int(res.landmark[0].y * img.shape[0] + 20)), fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
            #                 fontScale=1, color=(255, 255, 255), thickness=2)
            #     client.send_message("/test", idx)

            mp_drawing.draw_landmarks(img, res, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Game', img)
    if cv2.waitKey(1) == ord('q'):
        break
