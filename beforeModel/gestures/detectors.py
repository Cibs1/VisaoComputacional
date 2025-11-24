import math
from config import THRESHOLD_FIST_DISTANCE
from .utils import distance

def is_open_hand(landmarks):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    extended = 0
    for tip, pip in zip(tips, pips):
        if landmarks[tip][1] < landmarks[pip][1]:
            extended += 1
    return extended >= 4


def is_closed_fist(landmarks):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]

    wrist = landmarks[0]

    folded = 0
    for tip, pip in zip(tips, pips):
        if landmarks[tip][1] > landmarks[pip][1]:
            folded += 1

    if folded < 4:
        return False

    # Compactness check
    dists = [distance(landmarks[tip], wrist) for tip in tips]
    avg_dist = sum(dists) / len(dists)

    return avg_dist < THRESHOLD_FIST_DISTANCE


def is_pinch(landmarks):
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    d = distance(thumb_tip, index_tip)
    return d < 35  # will adjust later

def is_pointing(landmarks):
    # Landmark indices
    index_tip = landmarks[8]
    index_pip = landmarks[6]

    middle_tip = landmarks[12]
    middle_pip = landmarks[10]

    ring_tip = landmarks[16]
    ring_pip = landmarks[14]

    pinky_tip = landmarks[20]
    pinky_pip = landmarks[18]

    # Index must be extended
    index_extended = index_tip[1] < index_pip[1]

    # Others must be folded
    middle_folded = middle_tip[1] > middle_pip[1]
    ring_folded   = ring_tip[1] > ring_pip[1]
    pinky_folded  = pinky_tip[1] > pinky_pip[1]

    return index_extended and middle_folded and ring_folded and pinky_folded
