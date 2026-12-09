from pathlib import Path

import numpy as np

# 제스처 ID와 이름. ID는 data/gesture_train.csv 의 마지막 열 값과 같다.
# 언리얼 쪽이 이 숫자를 그대로 받으므로 번호를 바꾸면 안 된다.
GESTURES = {
    1: 'shakehand',
    2: 'point',
    3: 'eye',
    4: 'half',
    5: 'heart',
    6: 'nail',
    7: 'punch',
    8: 'ok',
    9: 'tired',
}

# 학습 데이터 경로. 실행 위치와 상관없이 이 파일 기준으로 찾는다.
TRAIN_CSV = Path(__file__).parent / 'data' / 'gesture_train.csv'

# 손목에서 각 손가락 끝까지 뼈 20개를 만들고(_PARENT -> _CHILD),
# 그중 이어진 뼈 15쌍(_BONE_A, _BONE_B)의 사이각을 특징으로 쓴다.
_PARENT = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
_CHILD = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
_BONE_A = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18]
_BONE_B = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]


def hand_angles(hand_landmarks):
    """손 랜드마크 21개에서 관절각 15개(도)를 뽑는다.

    수집(collect.py)과 인식(recognize.py)이 똑같은 값을 써야 KNN이 맞으므로
    계산은 이 함수 하나에서만 한다.
    """
    joint = np.zeros((21, 3))
    for j, lm in enumerate(hand_landmarks.landmark):
        joint[j] = [lm.x, lm.y, lm.z]

    v = joint[_CHILD, :] - joint[_PARENT, :]  # 뼈 벡터 [20,3]
    v = v / np.linalg.norm(v, axis=1)[:, np.newaxis]  # 정규화

    angle = np.arccos(np.einsum('nt,nt->n', v[_BONE_A, :], v[_BONE_B, :]))
    return np.degrees(angle)  # [15,]
