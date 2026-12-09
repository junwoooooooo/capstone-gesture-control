import cv2
import mediapipe as mp
import numpy as np
from pythonosc import udp_client
import time
from collections import Counter

# 손동작과 해당 인덱스 매핑
gesture = {
    1: 'shakehand',
    2: 'point',
    3: 'eye',
    4: 'half', 
    5: 'heart',
    6: 'nail',
    7: 'punch',
    8: 'ok',
    9: 'tired' # 기존에 추가된 제스처
        # 새로 추가된 제스처
}

# MediaPipe hands 모델 설정
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 제스처 인식 모델 로드
file = np.genfromtxt('data/gesture_train.csv', delimiter=',')
angle = file[:, :-1].astype(np.float32)
label = file[:, -1].astype(np.float32)
knn = cv2.ml.KNearest_create()
knn.train(angle, cv2.ml.ROW_SAMPLE, label)

# OSC 클라이언트 설정
ip = "192.168.219.103"  # 언리얼 엔진이 실행 중인 컴퓨터의 IP 주소로 변경하세요
port = 8001  # 언리얼 엔진에서 수신하는 포트 번호로 변경하세요
client = udp_client.SimpleUDPClient(ip, port)

# 웹캠 캡처 시작
cap = cv2.VideoCapture(0)

# 타이머 및 제스처 리스트 초기화
start_time = time.time()
recognized_gestures = []
current_gesture_name = ''  # 화면에 표시될 제스처 이름 초기화

while cap.isOpened():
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

            # 제스처 인식
            data = np.array([angle], dtype=np.float32)
            ret, results, neighbours, dist = knn.findNearest(data, 3)
            idx = int(results[0][0])

            # 인식된 제스처 저장
            recognized_gestures.append(idx)

            # 손 랜드마크 그리기
            mp_drawing.draw_landmarks(img, res, mp_hands.HAND_CONNECTIONS)

    # 2초마다 가장 많이 인식된 제스처를 전송하고 화면에 표시
    if time.time() - start_time >= 2.0:
        if recognized_gestures:
            # 가장 많이 인식된 제스처 선택
            gesture_counts = Counter(recognized_gestures)
            most_common_gesture, count = gesture_counts.most_common(1)[0]
            # OSC 메시지 전송
            if most_common_gesture in gesture:
                if most_common_gesture == 11:
                    # 'half' 제스처에 대한 OSC 메시지
                    client.send_message("/half", 1.0)
                    print(f"Sending OSC message: Address=/half, Value=1.0")
                elif most_common_gesture == 12:
                    # 'peace' 제스처에 대한 OSC 메시지
                    client.send_message("/peace", 1.0)
                    print(f"Sending OSC message: Address=/peace, Value=1.0")
                else:
                    client.send_message("/test", float(most_common_gesture))
                    print(f"Sending OSC message: Address=/test, Value={float(most_common_gesture)}")
                # 화면에 표시될 제스처 이름 업데이트
                current_gesture_name = gesture.get(most_common_gesture, 'Unknown').upper()
            else:
                print("인식된 제스처가 없습니다.")
                current_gesture_name = ''
        else:
            print("2초 동안 인식된 제스처가 없습니다.")
            current_gesture_name = ''

        # 다음 인터벌을 위해 초기화
        start_time = time.time()
        recognized_gestures = []

    # 화면에 제스처 이름 표시
    if current_gesture_name != '':
        cv2.putText(img, text=current_gesture_name, 
                    org=(50, 100), 
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                    fontScale=2, color=(255, 255, 255), thickness=3)

    cv2.imshow('Game', img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
