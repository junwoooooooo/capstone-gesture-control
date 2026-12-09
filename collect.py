import argparse
import csv

import cv2
import mediapipe as mp

from gestures import GESTURES, TRAIN_CSV, hand_angles

# 이름으로 ID를 찾기 위한 역방향 표
GESTURE_IDS = {name: gesture_id for gesture_id, name in GESTURES.items()}


def parse_args():
    parser = argparse.ArgumentParser(
        description='웹캠으로 제스처 학습 데이터를 모아 data/gesture_train.csv 에 추가한다.')
    parser.add_argument('gesture', choices=sorted(GESTURE_IDS),
                        metavar='gesture',
                        help='수집할 제스처 이름: ' + ', '.join(sorted(GESTURE_IDS)))
    parser.add_argument('--count', type=int, default=100,
                        help='수집할 샘플 수 (기본값: 100)')
    parser.add_argument('--camera', type=int, default=0,
                        help='웹캠 번호 (기본값: 0)')
    return parser.parse_args()


def main():
    args = parse_args()
    gesture_id = GESTURE_IDS[args.gesture]

    # MediaPipe hands 모델 설정
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f'웹캠 {args.camera}번을 열 수 없습니다. --camera 로 다른 번호를 지정해 보세요.')
        return

    print(f"'{args.gesture}'(ID {gesture_id}) 제스처를 {args.count}번 인식시키세요. 중단은 q.")

    collected = 0
    with open(TRAIN_CSV, 'a', newline='') as f:
        writer = csv.writer(f)

        while collected < args.count:
            ret, img = cap.read()
            if not ret:
                continue

            img = cv2.flip(img, 1)  # 거울처럼 보이게
            result = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

            if result.multi_hand_landmarks:
                for res in result.multi_hand_landmarks:
                    writer.writerow(list(hand_angles(res)) + [gesture_id])
                    collected += 1

                    mp_drawing.draw_landmarks(img, res, mp_hands.HAND_CONNECTIONS)

            cv2.putText(img, text=f'{args.gesture} {collected}/{args.count}',
                        org=(50, 50),
                        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale=1, color=(0, 255, 0), thickness=2)

            cv2.imshow('collect', img)
            if cv2.waitKey(1) == ord('q'):
                break

    print(f'{collected}개를 {TRAIN_CSV.name} 에 추가했습니다.')

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
