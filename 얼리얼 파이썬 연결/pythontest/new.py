import cv2
import mediapipe as mp
import numpy as np

# 미디어파이프 모델 초기화
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# 비디오 입력 설정
cap = cv2.VideoCapture(0)

# 손 흔들기 관련 변수 초기화
prev_wrist_x = None
shake_count = 0
SHAKE_THRESHOLD = 0.05  # 손 흔들기 민감도 설정
SHAKE_COUNT_THRESHOLD = 10  # 손 흔들기로 인식하기 위한 횟수

# 고개 끄덕이기 관련 변수 초기화
prev_nose_y = None
nod_count = 0
NOD_THRESHOLD = 0.01  # 고개 끄덕이기 민감도 설정
NOD_COUNT_THRESHOLD = 10  # 고개 끄덕이기로 인식하기 위한 횟수

# 팔꿈치로 화면 치기 기준값
ELBOW_THRESHOLD = -0.2  # 팔꿈치 z축 위치 기준값

# 손 하트 인식 거리 기준값
HEART_THRESHOLD = 0.1  # 손 하트 인식 거리 기준값

def is_pointing_finger(hand_landmarks):
    fingers = [mp_hands.HandLandmark.INDEX_FINGER_TIP,
               mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
               mp_hands.HandLandmark.RING_FINGER_TIP,
               mp_hands.HandLandmark.PINKY_TIP]
    finger_states = []
    for finger in fingers:
        tip = hand_landmarks.landmark[finger]
        pip = hand_landmarks.landmark[finger - 2]
        finger_states.append(tip.y < pip.y)  # 펴져 있으면 True
    # 검지만 펴져 있으면 손가락질로 인식
    return finger_states == [True, False, False, False]

with mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5, max_num_hands=2) as hands, \
     mp_pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.5) as pose:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 이미지 반전 (미러 효과)
        frame = cv2.flip(frame, 1)

        # 이미지 전처리
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # 모델 적용
        hand_results = hands.process(image)
        pose_results = pose.process(image)

        # 결과를 다시 BGR로 변환
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 동작 인식 로직

        # 1. 손 흔들기 인식
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]
                current_wrist_x = wrist.x

                if prev_wrist_x is not None:
                    if abs(current_wrist_x - prev_wrist_x) > SHAKE_THRESHOLD:
                        shake_count += 1
                    else:
                        shake_count = max(0, shake_count - 1)
                prev_wrist_x = current_wrist_x

                if shake_count > SHAKE_COUNT_THRESHOLD:
                    cv2.putText(image, '1', (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    shake_count = 0  # 카운트 초기화

                # 손가락질 하기 인식
                if is_pointing_finger(hand_landmarks):
                    cv2.putText(image, '2', (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 손 하트 인식
            if len(hand_results.multi_hand_landmarks) == 2:
                hand1 = hand_results.multi_hand_landmarks[0]
                hand2 = hand_results.multi_hand_landmarks[1]

                thumb_tip_1 = hand1.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index_tip_1 = hand1.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                thumb_tip_2 = hand2.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index_tip_2 = hand2.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

                # 엄지와 검지 끝 좌표의 평균 계산
                hand1_center = np.array([(thumb_tip_1.x + index_tip_1.x) / 2, (thumb_tip_1.y + index_tip_1.y) / 2])
                hand2_center = np.array([(thumb_tip_2.x + index_tip_2.x) / 2, (thumb_tip_2.y + index_tip_2.y) / 2])

                # 두 손의 중심 간 거리 계산
                distance = np.linalg.norm(hand1_center - hand2_center)

                if distance < HEART_THRESHOLD:
                    cv2.putText(image, '3', (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 3. 고개 끄덕이기 인식
        if pose_results.pose_landmarks:
            nose = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            current_nose_y = nose.y

            if prev_nose_y is not None:
                if abs(current_nose_y - prev_nose_y) > NOD_THRESHOLD:
                    nod_count += 1
                else:
                    nod_count = max(0, nod_count - 1)
            prev_nose_y = current_nose_y

            if nod_count > NOD_COUNT_THRESHOLD:
                cv2.putText(image, '4', (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                nod_count = 0  # 카운트 초기화

            # 4. 팔꿈치로 화면 치기 인식
            left_elbow = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ELBOW]
            right_elbow = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_ELBOW]

            if left_elbow.visibility > 0.5 and left_elbow.z < ELBOW_THRESHOLD:
                cv2.putText(image, '5', (50, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if right_elbow.visibility > 0.5 and right_elbow.z < ELBOW_THRESHOLD:
                cv2.putText(image, '5', (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 랜드마크 그리기
        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        if pose_results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # 결과 이미지 표시
        cv2.imshow('MediaPipe Gesture Recognition', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
