import math

def distance(p1, p2):
    return math.dist(p1, p2)

def normalize_landmarks(landmarks):
    wrist_x, wrist_y = landmarks[0]

    # Relative positions
    rel = [(x - wrist_x, y - wrist_y) for (x, y) in landmarks]

    # Scale normalization
    max_val = max(max(abs(x), abs(y)) for x, y in rel)
    if max_val == 0:
        max_val = 1
    
    norm = [(x / max_val, y / max_val) for (x, y) in rel]
    return norm
