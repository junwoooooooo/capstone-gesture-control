import argparse
import time
from collections import Counter

import cv2
import mediapipe as mp
import numpy as np
from pythonosc import udp_client

from gestures import GESTURES, TRAIN_CSV, hand_angles

OSC_ADDRESS = '/test'  # 언리얼에서 받는 OSC 주소


def parse_args():
    parser = argparse.ArgumentParser(
        description='웹캠으로 손 제스처를 인식해 OSC로 전송한다.')
    parser.add_argument('--ip', default='127.0.0.1',
                        help='OSC를 받을 PC의 IP. 언리얼이 다른 PC면 그 IP (기본값: 127.0.0.1)')
    parser.add_argument('--port', type=int, default=8001,
                        help='OSC 수신 포트 (기본값: 8001)')
    parser.add_argument('--camera', type=int, default=0,
                        help='웹캠 번호 (기본값: 0)')
    parser.add_argument('--interval', type=float, default=2.0,
                        help='몇 초마다 한 번 전송할지 (기본값: 2.0)')
    return parser.parse_args()


def load_knn():
    """학습 데이터로 KNN 분류기를 만든다."""
    data = np.genfromtxt(TRAIN_CSV, delimiter=',')
    angle = data[:, :-1].astype(np.float32)
    label = data[:, -1].astype(np.float32)
    knn = cv2.ml.KNearest_create()
    knn.train(angle, cv2.ml.ROW_SAMPLE, label)
    return knn


def main():
    args = parse_args()

    # MediaPipe hands 모델 설정
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    knn = load_knn()
    client = udp_client.SimpleUDPClient(args.ip, args.port)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f'웹캠 {args.camera}번을 열 수 없습니다. --camera 로 다른 번호를 지정해 보세요.')
        return

    print(f'OSC 전송 대상: {args.ip}:{args.port} {OSC_ADDRESS}')
    print(f'{args.interval}초마다 가장 많이 인식된 제스처를 보냅니다. 종료는 q.')

    start_time = time.time()
    recognized = []  # interval 동안 인식된 제스처 ID
    current_name = ''  # 화면에 표시할 제스처 이름

    while cap.isOpened():
        ret, img = cap.read()
        if not ret:
            continue

        img = cv2.flip(img, 1)  # 거울처럼 보이게
        result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if result.multi_hand_landmarks:
            for res in result.multi_hand_landmarks:
                data = np.array([hand_angles(res)], dtype=np.float32)
                _, results, _, _ = knn.findNearest(data, 3)
                recognized.append(int(results[0][0]))

                mp_drawing.draw_landmarks(img, res, mp_hands.HAND_CONNECTIONS)

        # interval 초마다 가장 많이 인식된 제스처 하나만 전송
        if time.time() - start_time >= args.interval:
            if recognized:
                gesture_id = Counter(recognized).most_common(1)[0][0]
                name = GESTURES.get(gesture_id, f'id {gesture_id}')
                client.send_message(OSC_ADDRESS, float(gesture_id))
                current_name = name.upper()
                print(f'{OSC_ADDRESS} {float(gesture_id)}  ({name})')
            else:
                current_name = ''
                print('인식된 제스처가 없습니다.')

            start_time = time.time()
            recognized = []

        if current_name:
            cv2.putText(img, text=current_name,
                        org=(50, 100),
                        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale=2, color=(255, 255, 255), thickness=3)

        cv2.imshow('gesture', img)
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
